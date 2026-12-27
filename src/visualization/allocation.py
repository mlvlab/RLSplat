"""Visualizations of the Gaussian allocation."""
from dataclasses import replace

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from ..model.types import Gaussians
from .color_map import apply_color_map_to_image

SH_C0 = 0.28209479177387814
MARKER_SCALE = 1e-4


def make_gaussian_position_markers(gaussians: list[Gaussians]) -> list[Gaussians]:
    """The same Gaussians as small opaque red dots."""
    return [_make_markers(gaussians_b) for gaussians_b in gaussians]


def _make_markers(gaussians: Gaussians) -> Gaussians:
    identity = torch.eye(3, device=gaussians.means.device)
    harmonics = torch.zeros_like(gaussians.harmonics)
    harmonics[..., 0] = (harmonics.new_tensor([1.0, 0.0, 0.0]) - 0.5) / SH_C0
    return replace(
        gaussians,
        covariances=(MARKER_SCALE**2 * identity).expand_as(gaussians.covariances),
        harmonics=harmonics,
        opacities=torch.ones_like(gaussians.opacities),
    )


def overlay_gaussian_allocation(
    context_images: Tensor,
    gaussian_counts: Tensor,
    patch_size: int,
    heatmap_alpha: float = 0.55,
) -> Tensor:
    """Per-anchor Gaussian counts [N] as a heatmap over the gray context images
    [view, 3, h, w]. White is 0 and the darkest red the scene's largest count."""
    num_views, _, height, width = context_images.shape
    counts = rearrange(
        gaussian_counts.float() / gaussian_counts.max().clamp_min(1),
        "(v ph pw) -> v 1 ph pw",
        v=num_views,
        ph=height // patch_size,
    )
    counts = F.interpolate(counts, size=(height, width), mode="nearest")
    heatmap = apply_color_map_to_image(counts[:, 0], "Reds")
    luminance = context_images.new_tensor([0.299, 0.587, 0.114])
    gray = (context_images * luminance[:, None, None]).sum(dim=1, keepdim=True)
    return torch.lerp(gray.expand_as(heatmap), heatmap, heatmap_alpha).clamp(0, 1)
