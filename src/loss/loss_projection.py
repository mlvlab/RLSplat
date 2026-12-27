from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import repeat
from jaxtyping import Float
from torch import Tensor

from ..geometry.projection import (
    homogenize_points,
    project_camera_space,
    sample_image_grid,
    transform_world2cam,
)
from ..model.camera_prediction import ResolvedCameras
from ..model.types import AnchorGeometry
from .loss import Loss

# Centroids closer than this are left to the cheirality term, because the
# projection divides by the depth.
MIN_DEPTH = 0.01


@dataclass
class LossProjectionCfg:
    weight: float
    weight_cheirality: float


@dataclass
class LossProjectionCfgWrapper:
    projection: LossProjectionCfg


class LossProjection(Loss[LossProjectionCfg, LossProjectionCfgWrapper]):
    """L_proj: the centroid of each anchor's initial Gaussians should project onto
    the center of the anchor's own patch (in normalized image coordinates), and lie
    in front of the camera (cheirality). The cameras are detached."""

    is_geometric = True

    def forward(
        self,
        geometry: AnchorGeometry,
        cameras: ResolvedCameras,
    ) -> Float[Tensor, ""]:
        num_views, *patch_shape = geometry.anchor_grid
        patch_centers, _ = sample_image_grid(
            tuple(patch_shape), geometry.centroids.device
        )
        patch_centers = repeat(patch_centers, "h w xy -> (v h w) xy", v=num_views)
        num_patches = patch_shape[0] * patch_shape[1]
        extrinsics = cameras.context_extrinsics.detach()
        intrinsics = cameras.context_intrinsics.detach()

        points = transform_world2cam(
            homogenize_points(geometry.centroids),
            extrinsics.repeat_interleave(num_patches, dim=1),
        )[..., :3]
        depth = points[..., 2]
        in_front = depth >= MIN_DEPTH
        # Replace the other points before the division: masking their error
        # afterwards could still give 0 * inf in the backward pass.
        points = torch.where(
            in_front.unsqueeze(-1), points, points.new_tensor([0.0, 0.0, 1.0])
        )
        projected = project_camera_space(
            points, intrinsics.repeat_interleave(num_patches, dim=1)
        )
        error = (projected - patch_centers).norm(dim=-1)
        error = torch.where(in_front, error, torch.zeros_like(error))
        cheirality = F.relu(MIN_DEPTH - depth)
        return (
            self.cfg.weight * error.mean()
            + self.cfg.weight_cheirality * cheirality.mean()
        )
