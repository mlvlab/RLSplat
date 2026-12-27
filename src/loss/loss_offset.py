from dataclasses import dataclass

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from ..model.camera_prediction import ResolvedCameras
from ..model.types import AnchorGeometry
from .loss import Loss, anchor_balanced_mean


@dataclass
class LossOffsetCfg:
    weight: float
    # Offsets up to margin * anchor spacing are free (delta in the paper).
    margin: float = 0.5


@dataclass
class LossOffsetCfgWrapper:
    offset: LossOffsetCfg


class LossOffset(Loss[LossOffsetCfg, LossOffsetCfgWrapper]):
    """L_offset: a squared hinge on the center offsets of the local refinement, in
    units of the local anchor spacing (the median distance to the neighbor anchors).
    Averaged over the Gaussians of each anchor, then over the anchors."""

    is_geometric = True

    def forward(
        self,
        geometry: AnchorGeometry,
        cameras: ResolvedCameras,
    ) -> Float[Tensor, ""]:
        spacing = geometry.spacing_squared.sqrt()
        spacing = spacing.masked_fill(spacing == 0, torch.nan).nanmedian(dim=-1).values
        valid = spacing.isfinite()
        spacing = torch.where(valid, spacing.clamp_min(1e-6), torch.ones_like(spacing))
        excess = F.relu(geometry.offsets.norm(dim=-1) / spacing - self.cfg.margin)
        return self.cfg.weight * anchor_balanced_mean(
            excess.square(), valid, geometry.anchor_flat_idx
        )
