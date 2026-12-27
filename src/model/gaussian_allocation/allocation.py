"""Integer Gaussian allocations k = {k_n} of a budget B over the N anchors."""
import torch
from torch import Tensor


@torch.no_grad()
def systematic_allocation(
    probs: Tensor,
    budgets: Tensor,
    phase: float = 0.5,
) -> Tensor:
    """Deterministically round B * p by systematic (low-variance) rounding.

    Anchor n owns an interval of length B * p_n on a line; B points are placed at
    phase + j, j = 0..B-1, and each anchor gets the points inside its interval.
    Every count is the floor or ceil of B * p_n and every row sums to its budget.

    probs: [batch, N], rows summing to 1; budgets: [batch] long -> [batch, N] long.
    """
    budgets = budgets.unsqueeze(-1).double()
    cumulative = torch.cumsum(probs.double(), dim=-1)
    # Normalize so the last cumulative share is exactly 1 despite rounding.
    cumulative = cumulative / cumulative[..., -1:].clamp_min(1e-300)
    # Points below c: phase + j < c  <=>  j < c - phase  ->  ceil(c - phase).
    points_below = torch.ceil(cumulative * budgets - phase).clamp(min=0)
    points_below = torch.minimum(points_below, budgets).long()
    return torch.diff(
        points_below, dim=-1, prepend=torch.zeros_like(points_below[..., :1])
    )


@torch.no_grad()
def random_allocation(budgets: Tensor, num_anchors: int) -> Tensor:
    """Give each of the B Gaussians to a uniformly random anchor (base training)
    -> [batch, N] long."""
    draws = torch.randint(
        num_anchors, (budgets.shape[0], int(budgets.max())), device=budgets.device
    )
    return _count_first_draws(draws, budgets, num_anchors)


@torch.no_grad()
def multinomial_allocation(probs: Tensor, budgets: Tensor) -> Tensor:
    """Draw k ~ Mult(B, p) for every row -> [rows, N] long."""
    max_budget = int(budgets.max())
    if max_budget == 0:
        return torch.zeros_like(probs, dtype=torch.long)
    draws = torch.multinomial(probs.clamp_min(1e-12), max_budget, replacement=True)
    return _count_first_draws(draws, budgets, probs.shape[-1])


def _count_first_draws(draws: Tensor, budgets: Tensor, num_anchors: int) -> Tensor:
    """How often each anchor appears among the first B draws of every row. All
    rows are drawn at the largest budget, since the samplers take one length."""
    valid = torch.arange(draws.shape[1], device=draws.device) < budgets.unsqueeze(-1)
    counts = torch.zeros(
        draws.shape[0], num_anchors, dtype=torch.long, device=draws.device
    )
    return counts.scatter_add_(1, draws, valid.long())
