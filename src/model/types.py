from dataclasses import dataclass

from jaxtyping import Float, Int64
from torch import Tensor


@dataclass
class Gaussians:
    """The Gaussians of one scene. A batch is a list, since every sample can
    have its own budget."""

    means: Float[Tensor, "gaussian 3"]
    covariances: Float[Tensor, "gaussian 3 3"]
    harmonics: Float[Tensor, "gaussian 3 d_sh"]
    opacities: Float[Tensor, " gaussian"]


@dataclass
class AnchorGeometry:
    """Where the initial Gaussians lie relative to the anchors, for the geometric
    regularizers. The Gaussians of the batch are packed into one axis."""

    # Mean center of the anchor's initial Gaussians.
    centroids: Float[Tensor, "batch anchor 3"]
    # Anchor of each Gaussian on the flattened (batch * anchor) axis.
    anchor_flat_idx: Int64[Tensor, " gaussian"]
    # Distance to the (detached) centroids of the own anchor and of its neighbors.
    own_distances: Float[Tensor, " gaussian"]
    other_distances: Float[Tensor, "gaussian neighbor"]
    # Squared distance between the own centroid and the neighbors', detached.
    spacing_squared: Float[Tensor, "gaussian neighbor"]
    # Center offsets predicted by the local refinement.
    offsets: Float[Tensor, "gaussian 3"]
    # Number of Gaussians of each sample.
    budgets: list[int]
    # (context views, patch rows, patch columns); the anchors are in this order.
    anchor_grid: tuple[int, int, int]
