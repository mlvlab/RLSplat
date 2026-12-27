from dataclasses import dataclass

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from ..model.camera_prediction import ResolvedCameras
from ..model.types import AnchorGeometry
from .loss import Loss, anchor_balanced_mean


@dataclass
class LossVoronoiCfg:
    weight: float
    # Stabilizes the normalization; relative to the median anchor spacing.
    floor_ratio: float = 0.05


@dataclass
class LossVoronoiCfgWrapper:
    voronoi: LossVoronoiCfg


class LossVoronoi(Loss[LossVoronoiCfg, LossVoronoiCfgWrapper]):
    """L_vor: every initial Gaussian should be closer to the centroid of its own
    anchor than to those of the neighboring anchors.

    The penalty relu(|x - c_own|^2 - |x - c_other|^2), normalized by the squared
    anchor spacing, is averaged over the neighbors, the Gaussians of each anchor, the
    anchors, and the batch.
    """

    is_geometric = True

    def forward(
        self,
        geometry: AnchorGeometry,
        cameras: ResolvedCameras,
    ) -> Float[Tensor, ""]:
        samples = zip(
            geometry.own_distances.split(geometry.budgets),
            geometry.other_distances.split(geometry.budgets),
            geometry.spacing_squared.split(geometry.budgets),
            geometry.anchor_flat_idx.split(geometry.budgets),
        )
        return self.cfg.weight * torch.stack(
            [self._sample_loss(*sample) for sample in samples]
        ).mean()

    def _sample_loss(
        self,
        own_distances: Tensor,
        other_distances: Tensor,
        spacing_squared: Tensor,
        anchor_idx: Tensor,
    ) -> Tensor:
        # Coinciding centroids define no cell boundary.
        valid = spacing_squared > 0
        if not valid.any():
            return own_distances.sum() * 0.0
        floor_squared = self.cfg.floor_ratio**2 * spacing_squared[valid].median()
        normalizer = 2.0 * (spacing_squared + floor_squared)
        penalties = F.relu(
            own_distances.square().unsqueeze(-1) - other_distances.square()
        ) / normalizer.masked_fill(~valid, 1.0)
        num_valid = valid.sum(dim=-1)
        penalties = (penalties * valid).sum(dim=-1) / num_valid.clamp_min(1)
        return anchor_balanced_mean(penalties, num_valid > 0, anchor_idx)
