from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from .gaussians import build_covariance


@dataclass
class GaussianAdapterCfg:
    sh_degree: int
    scale_weight: float = 0.001


class GaussianAdapter(nn.Module):
    """Raw Gaussian attributes -> covariances, harmonics, and opacities."""

    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    def forward(
        self,
        raw_gaussians: Float[Tensor, "gaussian channel"],
        eps: float = 1e-8,
    ) -> tuple[
        Float[Tensor, "gaussian 3 3"],
        Float[Tensor, "gaussian 3 d_sh"],
        Float[Tensor, " gaussian"],
    ]:
        densities, scales, rotations, sh = raw_gaussians.split(
            (1, 3, 4, 3 * self.d_sh), dim=-1
        )
        scales = self.cfg.scale_weight * F.softplus(scales)
        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        covariances = build_covariance(scales, rotations)
        harmonics = (
            rearrange(sh, "gaussian (xyz d_sh) -> gaussian xyz d_sh", xyz=3)
            * self.sh_mask
        )
        opacities = densities.squeeze(-1).sigmoid()
        return covariances, harmonics, opacities
