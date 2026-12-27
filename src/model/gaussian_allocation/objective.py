"""GSPO objective of the Gaussian allocation policy.

The rollouts are rendered without gradient, their reconstruction losses become
group-relative advantages, and the clipped sequence-level objective is evaluated
on them.
"""
import math
from typing import Callable

import torch
from einops import rearrange, repeat
from torch import Tensor

from .rollouts import Rollouts

# Keeps exp() finite if the policy diverges; far outside the clipping range.
MAX_LOG_RATIO = 10.0


def gspo_policy_objective(
    log_p: Tensor,
    log_q: Tensor,
    counts: Tensor,
    advantages: Tensor,
    clip_eps: float,
) -> tuple[Tensor, Tensor]:
    """Clipped objective -> (objective, importance ratio), both [batch, C].

    An allocation is treated as one sequence of B draws, with the
    length-normalized importance ratio
    s_c = exp((1/B) sum_n k_n (log p_n - log q_n)).

    log_p, log_q: [batch, N]; counts: [batch, C, N]; advantages: [batch, C].
    """
    length = counts.sum(dim=-1).clamp_min(1.0)
    log_ratio = (counts * (log_p - log_q).unsqueeze(1)).sum(dim=-1) / length
    ratio = log_ratio.clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO).exp()
    objective = torch.minimum(
        ratio * advantages,
        ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages,
    )
    return objective, ratio


def group_relative_advantages(recon_loss: Tensor) -> Tensor:
    """Reward R = -L_recon, normalized within each sample's group: [batch, C]."""
    centered = recon_loss - recon_loss.mean(dim=-1, keepdim=True)
    std = centered.square().mean(dim=-1, keepdim=True).sqrt()
    return -centered / std.clamp_min(1e-6)


def gspo_policy_loss(
    rollouts: Rollouts,
    recon_loss: Tensor,
    clip_eps: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """L_policy and its training metrics. recon_loss: [C, batch]."""
    recon_loss = recon_loss.transpose(0, 1).float()
    objective, ratio = gspo_policy_objective(
        rollouts.log_p,
        rollouts.log_q,
        rollouts.sampled_counts.float().transpose(0, 1),
        group_relative_advantages(recon_loss),
        clip_eps,
    )

    policy_logits = rollouts.policy_logits
    log_p = policy_logits.log_softmax(dim=-1)
    entropy = -(log_p.exp() * log_p).sum(dim=-1)
    metrics = {
        # 1 for a uniform policy.
        "normalized_entropy": entropy.mean() / math.log(max(log_p.shape[-1], 2)),
        "logit_std": policy_logits.std(dim=-1).mean(),
        "clip_fraction": ((ratio - 1.0).abs() > clip_eps).float().mean(),
        "deterministic_fraction": log_p.new_tensor(rollouts.deterministic_fraction),
        "rollout_recon_loss": recon_loss.mean(),
        "rollout_recon_loss_std": recon_loss.std(dim=-1, unbiased=False).mean(),
    }
    return -objective.mean(), metrics


@torch.no_grad()
def compute_rollout_recon_loss(
    decoder,
    build_rollout_gaussians: Callable[[int, int], list],
    group_size: int,
    cameras,
    target_image: Tensor,
    losses,
    lpips_target_features: tuple[Tensor, ...] | None,
    chunk_size: int | None = None,
) -> Tensor:
    """Build, render and score the rollouts with L_recon -> [C, batch].

    ``build_rollout_gaussians(start, stop)`` returns the Gaussians of the rollouts
    [start, stop), ordered (c b). ``chunk_size`` rollouts are processed at a time
    (None = all); it only changes the memory use.
    """
    chunk_size = chunk_size or group_size
    recon_loss = []
    for start in range(0, group_size, chunk_size):
        stop = min(start + chunk_size, group_size)
        c = stop - start
        color = decoder.forward(
            build_rollout_gaussians(start, stop),
            repeat(cameras.target_extrinsics, "b v i j -> (c b) v i j", c=c),
            repeat(cameras.target_intrinsics, "b v i j -> (c b) v i j", c=c),
            repeat(cameras.target_near, "b v -> (c b) v", c=c),
            tuple(target_image.shape[-2:]),
        ).color
        recon_loss.append(
            _reconstruction_loss(
                rearrange(color, "(c b) v rgb h w -> c b v rgb h w", c=c),
                target_image,
                losses,
                lpips_target_features,
            )
        )
    return torch.cat(recon_loss)


def _reconstruction_loss(
    color: Tensor,
    target_image: Tensor,
    losses,
    lpips_target_features: tuple[Tensor, ...] | None,
) -> Tensor:
    """The weighted MSE + LPIPS of [C, batch, view, 3, h, w] images -> [C, batch]."""
    c, b, v = color.shape[:3]
    recon_loss = color.new_zeros(c, b)
    for loss_fn in losses:
        if loss_fn.name == "mse":
            mse = (color - target_image).square().mean(dim=(2, 3, 4, 5))
            recon_loss = recon_loss + loss_fn.cfg.weight * mse
        elif loss_fn.name == "lpips":
            lpips = loss_fn.compute_distance(
                rearrange(color, "c b v rgb h w -> (c b v) rgb h w"),
                lpips_target_features,
                target_repeats=c,
            )
            recon_loss = recon_loss + loss_fn.cfg.weight * lpips.view(c, b, v).mean(-1)
    return recon_loss
