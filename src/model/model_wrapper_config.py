from dataclasses import dataclass
from pathlib import Path


@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    # Relative to lr.
    backbone_lr_multiplier: float
    policy_head_lr_multiplier: float


@dataclass
class TestCfg:
    output_path: Path
    # Optimize the target cameras before scoring, with the reconstruction fixed.
    align_pose: bool
    pose_align_steps: int
    rot_opt_lr: float
    trans_opt_lr: float
    save_image: bool
    # Budgets to evaluate, per context view.
    gaussian_budget_per_view_list: list[int]


@dataclass
class TrainCfg:
    print_log_every_n_steps: int
    camera_loss_weight: float
    # Policy training: weight of L_policy (0 = off), clipping range epsilon, and the
    # number of rollouts rendered at a time (memory only; null = all).
    policy_loss_weight: float
    policy_clip_eps: float
    rollout_chunk_size: int | None
    # Budgets to validate, per context view.
    validation_budget_per_view_list: list[int]
