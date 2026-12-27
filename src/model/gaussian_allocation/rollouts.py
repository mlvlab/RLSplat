"""Rollouts of the Gaussian allocation policy."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .allocation import multinomial_allocation, systematic_allocation


@dataclass
class Rollouts:
    """A group of C allocations per sample.

    A fraction of the anchors is allocated deterministically and shared by the
    group. Only the remaining Gaussians are sampled, so the policy objective is
    evaluated on ``sampled_counts``, with p and q renormalized over the sampled
    anchors.
    """

    counts: Tensor  # [C, batch, N], every row sums to its budget
    sampled_counts: Tensor  # [C, batch, N], the part drawn from q
    log_p: Tensor  # [batch, N], policy, carries the gradient
    log_q: Tensor  # [batch, N], proposal softmax(l / tau), detached
    policy_logits: Tensor  # [batch, N], detached
    deterministic_fraction: float


def deterministic_fraction_at(step: int, total_steps: int, maximum: float) -> float:
    """Cosine schedule of the deterministic fraction, 0 -> maximum."""
    progress = min(step / max(total_steps, 1), 1.0)
    return maximum * 0.5 * (1.0 - math.cos(math.pi * progress))


def sample_rollouts(
    logits: Tensor,
    budgets: Tensor,
    group_size: int,
    temperature: float,
    deterministic_fraction: float,
) -> Rollouts:
    """Sample the rollout group from the proposal q = softmax(l / tau)."""
    logits = logits.float()
    log_p = F.log_softmax(logits, dim=-1)
    log_q = F.log_softmax(logits.detach() / temperature, dim=-1)

    with torch.no_grad():
        p = logits.softmax(dim=-1)
        deterministic = (torch.rand_like(p) < deterministic_fraction) & (p > 0)

        # The deterministic anchors receive their share of the budget, rounded
        # like the allocation used at inference.
        p_deterministic = p * deterministic
        mass = p_deterministic.sum(dim=-1)
        deterministic_budgets = torch.round(budgets.double() * mass.double()).long()
        deterministic_budgets = torch.minimum(deterministic_budgets, budgets)
        shared_counts = systematic_allocation(
            p_deterministic / mass.clamp_min(1e-30).unsqueeze(-1),
            deterministic_budgets,
        )

        q = (logits / temperature).softmax(dim=-1) * ~deterministic
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        sampled_counts = multinomial_allocation(
            q.repeat(group_size, 1),
            (budgets - deterministic_budgets).repeat(group_size),
        ).view(group_size, *q.shape)

    return Rollouts(
        counts=shared_counts + sampled_counts,
        sampled_counts=sampled_counts,
        log_p=_renormalize(log_p, ~deterministic),
        log_q=_renormalize(log_q, ~deterministic),
        policy_logits=logits.detach(),
        deterministic_fraction=deterministic_fraction,
    )


def _renormalize(log_probs: Tensor, keep: Tensor) -> Tensor:
    """log p_n - log sum_{m kept} p_m. A row with nothing kept is unchanged."""
    normalizer = log_probs.masked_fill(~keep, -torch.inf).logsumexp(-1, keepdim=True)
    return log_probs - torch.where(
        keep.any(dim=-1, keepdim=True), normalizer, torch.zeros_like(normalizer)
    )
