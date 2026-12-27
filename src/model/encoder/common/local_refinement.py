"""Local refinement of the Gaussian tokens: hierarchical neighbor search and local
cross-attention.

The Gaussians of a batch are packed into one axis, ordered by (sample, anchor,
slot). ``anchor_flat_idx`` maps each Gaussian to its anchor on the flattened
(batch * N) anchor axis.
"""
import torch
from pytorch3d.ops import knn_points
from torch import Tensor, nn

from ...types import AnchorGeometry
from .feed_forward import FeedForward

# Largest number of (Gaussian, candidate) pairs searched at once; bounds memory.
MAX_CANDIDATE_PAIRS = 1 << 26


class LocalCrossAttention(nn.Module):
    """Each Gaussian token attends to the tokens of its neighbors, followed by a
    feed-forward layer. The zero-initialized outputs make the layer start as the
    identity."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads
        inner_dim = heads * self.dim_head

        self.gaussian_norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_gaussian_residual = nn.Linear(inner_dim, dim)
        self.ff = FeedForward(dim, dim * 2)
        for output in (self.to_gaussian_residual, self.ff.net[-1]):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def forward(
        self,
        gaussian_tokens: Tensor,
        neighbor_idx: Tensor,
        neighbor_mask: Tensor,
    ) -> Tensor:
        """gaussian_tokens: [G, d]; neighbor_idx, neighbor_mask: [G, K_gs]."""
        qkv = self.to_qkv(self.gaussian_norm(gaussian_tokens))
        query, key, value = qkv.view(-1, 3, self.heads, self.dim_head).unbind(dim=1)

        logits = torch.einsum("ghd,gkhd->gkh", query, key[neighbor_idx])
        logits = logits * self.dim_head**-0.5
        logits = logits.masked_fill(
            ~neighbor_mask.unsqueeze(-1), torch.finfo(logits.dtype).min
        )
        attention = logits.float().softmax(dim=1).to(logits.dtype)
        message = torch.einsum("gkh,gkhd->ghd", attention, value[neighbor_idx])

        gaussian_tokens = gaussian_tokens + self.to_gaussian_residual(message.flatten(1))
        return gaussian_tokens + self.ff(gaussian_tokens)


class LocalRefinement(nn.Module):
    """L layers of local cross-attention over the K_gs nearest Gaussians, which are
    searched among the Gaussians of the K_anc nearest anchors. The search runs once,
    on the initial centers, and is shared by all layers."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        anchor_neighbor_count: int,
        gaussian_neighbor_count: int,
    ) -> None:
        super().__init__()
        self.anchor_neighbor_count = anchor_neighbor_count
        self.gaussian_neighbor_count = gaussian_neighbor_count
        self.local_cross_attentions = nn.ModuleList(
            [LocalCrossAttention(dim, heads) for _ in range(depth)]
        )
        self.gaussian_norm = nn.LayerNorm(dim)

    def forward(
        self,
        gaussian_tokens: Tensor,
        neighbor_idx: Tensor,
        neighbor_mask: Tensor,
    ) -> Tensor:
        for layer in self.local_cross_attentions:
            gaussian_tokens = layer(gaussian_tokens, neighbor_idx, neighbor_mask)
        return self.gaussian_norm(gaussian_tokens)

    def search_neighbors(
        self,
        centers: Tensor,
        anchor_flat_idx: Tensor,
        gaussian_counts: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Hierarchical neighbor search -> (neighbor_idx [G, K_gs], neighbor_mask
        [G, K_gs], anchor_centroids [batch, N, 3], neighbor_anchor_idx
        [batch, N, K_anc])."""
        centroids = compute_anchor_centroids(centers, anchor_flat_idx, gaussian_counts)
        neighbor_anchor_idx = search_neighbor_anchors(
            centroids, gaussian_counts, self.anchor_neighbor_count
        )
        neighbor_idx, neighbor_mask = search_neighbor_gaussians(
            centers,
            anchor_flat_idx,
            gaussian_counts,
            neighbor_anchor_idx,
            self.gaussian_neighbor_count,
        )
        return neighbor_idx, neighbor_mask, centroids, neighbor_anchor_idx


def compute_anchor_centroids(
    centers: Tensor,
    anchor_flat_idx: Tensor,
    gaussian_counts: Tensor,
) -> Tensor:
    """Mean center of each anchor's Gaussians -> [batch, N, 3]; zero for an anchor
    without Gaussians."""
    sums = centers.new_zeros(gaussian_counts.numel(), 3)
    sums = sums.index_add(0, anchor_flat_idx, centers)
    counts = gaussian_counts.reshape(-1, 1).clamp_min(1).to(centers.dtype)
    return (sums / counts).view(*gaussian_counts.shape, 3)


@torch.no_grad()
def search_neighbor_anchors(
    anchor_centroids: Tensor,
    gaussian_counts: Tensor,
    neighbor_count: int,
) -> Tensor:
    """The K_anc nearest anchors of every anchor -> [batch, N, K_anc]. The anchor
    itself comes first."""
    batch_size, num_anchors, _ = anchor_centroids.shape
    neighbor_count = min(neighbor_count, num_anchors)
    queries = anchor_centroids.float()

    # An anchor without Gaussians has no centroid. Move it far away, so that it is
    # only selected when there are not enough others.
    extent = (queries.amax(dim=1, keepdim=True) - queries.amin(dim=1, keepdim=True)).norm(
        dim=-1, keepdim=True
    )
    targets = torch.where(
        gaussian_counts.unsqueeze(-1) > 0,
        queries,
        queries + 10.0 * extent.clamp_min(1.0),
    )

    # One extra candidate, since the anchor itself is dropped from the list.
    candidate_count = min(neighbor_count + 1, num_anchors)
    candidates = knn_points(queries, targets, K=candidate_count).idx
    own = torch.arange(num_anchors, device=candidates.device)
    own = own.view(1, -1, 1).expand(batch_size, -1, -1)
    rank = torch.arange(candidate_count, device=candidates.device).expand_as(candidates)
    rank = rank.masked_fill(candidates == own, candidate_count)
    others = candidates.gather(-1, rank.argsort(dim=-1)[..., : neighbor_count - 1])
    return torch.cat((own, others), dim=-1)


@torch.no_grad()
def search_neighbor_gaussians(
    centers: Tensor,
    anchor_flat_idx: Tensor,
    gaussian_counts: Tensor,
    neighbor_anchor_idx: Tensor,
    neighbor_count: int,
) -> tuple[Tensor, Tensor]:
    """The K_gs nearest Gaussians (itself included) of every Gaussian, among those of
    its anchor's neighbor anchors -> (indices, mask), both [G, K_gs]. Slots without a
    neighbor are masked and hold the Gaussian's own index."""
    centers = centers.float()
    num_gaussians, device = centers.shape[0], centers.device
    batch_size, num_anchors = gaussian_counts.shape
    counts = gaussian_counts.reshape(-1)
    # Anchor a owns the packed Gaussians [starts[a], starts[a] + counts[a]).
    starts = counts.cumsum(0) - counts
    slots = torch.arange(max(int(counts.max()), 1), device=device)
    offsets = torch.arange(batch_size, device=device).view(-1, 1, 1) * num_anchors
    neighbor_anchors = (neighbor_anchor_idx + offsets).flatten(0, 1)

    own_idx = torch.arange(num_gaussians, device=device).unsqueeze(1)
    neighbor_idx = own_idx.repeat(1, neighbor_count)
    neighbor_mask = torch.zeros_like(neighbor_idx, dtype=torch.bool)

    num_candidates = neighbor_anchors.shape[1] * slots.numel()
    k = min(neighbor_count, num_candidates)
    chunk_size = max(1, MAX_CANDIDATE_PAIRS // num_candidates)
    for start in range(0, num_gaussians, chunk_size):
        rows = slice(start, start + chunk_size)
        anchors = neighbor_anchors[anchor_flat_idx[rows]].unsqueeze(-1)
        valid = (slots < counts[anchors]).flatten(1)
        candidates = (starts[anchors] + slots).flatten(1).masked_fill(~valid, 0)
        distances = (centers[candidates] - centers[rows].unsqueeze(1)).square().sum(-1)
        distances = distances.masked_fill(~valid, torch.inf)
        nearest_distances, nearest = distances.topk(k, dim=-1, largest=False)
        found = nearest_distances.isfinite()
        neighbor_mask[rows, :k] = found
        neighbor_idx[rows, :k] = torch.where(
            found, candidates.gather(1, nearest), own_idx[rows]
        )
    return neighbor_idx, neighbor_mask


@torch.no_grad()
def compute_neighbor_match_rate(
    centers: Tensor,
    neighbor_idx: Tensor,
    neighbor_mask: Tensor,
    chunk_size: int = 256,
) -> Tensor:
    """Fraction of one scene's Gaussians for which the hierarchical search returns
    exactly the neighbors of an exact search."""
    centers = centers.float()
    num_gaussians = centers.shape[0]
    k = min(neighbor_idx.shape[1], num_gaussians)
    matches = centers.new_zeros(())
    for rows in torch.arange(num_gaussians, device=centers.device).split(chunk_size):
        exact = torch.cdist(centers[rows], centers).topk(k, largest=False).indices
        found = (neighbor_idx[rows].unsqueeze(-1) == exact.unsqueeze(1)).any(-1)
        matches = matches + ((found & neighbor_mask[rows]).sum(-1) == k).sum()
    return matches / max(num_gaussians, 1)


def compute_anchor_geometry(
    initial_centers: Tensor,
    offsets: Tensor,
    anchor_flat_idx: Tensor,
    anchor_centroids: Tensor,
    neighbor_anchor_idx: Tensor,
    budgets: list[int],
    anchor_grid: tuple[int, int, int],
) -> AnchorGeometry:
    """Collect what the geometric regularizers need."""
    batch_size, num_anchors, _ = neighbor_anchor_idx.shape
    sample_offsets = torch.arange(batch_size, device=anchor_flat_idx.device)
    neighbors = neighbor_anchor_idx + sample_offsets.view(-1, 1, 1) * num_anchors
    # [G, K_anc, 3], the own anchor first.
    centroids = anchor_centroids.detach().flatten(0, 1)[
        neighbors.flatten(0, 1)[anchor_flat_idx]
    ]
    distances = (centroids - initial_centers.unsqueeze(1)).norm(dim=-1)
    spacing_squared = (centroids[:, :1] - centroids[:, 1:]).square().sum(dim=-1)
    return AnchorGeometry(
        centroids=anchor_centroids,
        anchor_flat_idx=anchor_flat_idx,
        own_distances=distances[:, 0],
        other_distances=distances[:, 1:],
        spacing_squared=spacing_squared,
        offsets=offsets,
        budgets=budgets,
        anchor_grid=anchor_grid,
    )
