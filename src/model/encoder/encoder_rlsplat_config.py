from dataclasses import dataclass
from typing import Literal

from .backbone import BackboneCfg
from .common.gaussian_adapter import GaussianAdapterCfg


@dataclass
class EncoderRLSplatCfg:
    name: Literal["rlsplat"]
    backbone: BackboneCfg
    gaussian_adapter: GaussianAdapterCfg
    # Weights the encoder is initialized from (policy training).
    pretrained_weights: str = ""
    input_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    input_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    # "random" for base training, "policy" for policy training and inference.
    gaussian_allocation_mode: Literal["random", "policy"] = "policy"

    # Training budgets: each sample draws its budget B from Beta(alpha, beta) over
    # [min_gaussian_budget, max_gaussian_budget_per_view * num_context_views]. The
    # sum over a step is capped, which bounds the memory.
    min_gaussian_budget: int = 2048
    max_gaussian_budget_per_view: int = 16384
    max_gaussian_budget_per_step: int = 200000
    gaussian_budget_beta_alpha: float = 1.0
    gaussian_budget_beta_beta: float = 4.0

    # Rollouts: group size C, temperature tau of the proposal softmax(l / tau), and
    # the fraction of deterministically allocated anchors at the end of training.
    rollout_group_size: int = 5
    rollout_temperature: float = 1.0
    rollout_deterministic_fraction_max: float = 0.9

    # Local refinement: layers L, neighbor anchors K_anc and neighbor Gaussians K_gs
    # (both include the query itself), and the scale of the center residual.
    refinement_depth: int = 2
    refinement_anchor_neighbor_count: int = 16
    refinement_gaussian_neighbor_count: int = 16
    residual_center_scale: float = 0.1
