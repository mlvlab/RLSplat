from functools import partial

import torch
from einops import rearrange, repeat
from torch import Tensor, nn

from ...dataset.shims.normalize_shim import apply_normalize_shim
from ...dataset.types import BatchedExample, DataShim
from ..camera_prediction import PredictedCameras
from ..gaussian_allocation.allocation import random_allocation, systematic_allocation
from ..gaussian_allocation.budgets import sample_training_budgets
from ..gaussian_allocation.policy_head import (
    compute_policy_logits,
    make_policy_budget_film,
    make_policy_head,
)
from ..gaussian_allocation.rollouts import deterministic_fraction_at, sample_rollouts
from ..types import Gaussians
from .backbone import get_backbone
from .common.gaussian_adapter import GaussianAdapter
from .common.gaussian_token_generator import GaussianTokenGenerator
from .common.local_refinement import (
    LocalRefinement,
    compute_anchor_geometry,
    compute_neighbor_match_rate,
)
from .encoder import Encoder
from .encoder_rlsplat_config import EncoderRLSplatCfg


def make_gaussian_head(dim: int, d_sh: int) -> nn.Sequential:
    """Token -> center (3), density (1), scale (3), rotation (4), SH (3 * d_sh)."""
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, 256),
        nn.SiLU(),
        nn.Linear(256, 11 + 3 * d_sh),
    )


class EncoderRLSplat(Encoder[EncoderRLSplatCfg]):
    """Context images -> exactly B Gaussians and the context cameras.

    1. The geometry backbone encodes the images into anchor tokens.
    2. The Gaussian allocation policy distributes the budget B over the anchors.
    3. The resource-linear decoder spawns B Gaussian tokens, predicts the initial
       Gaussians, and refines them with local cross-attention.
    """

    def __init__(self, cfg: EncoderRLSplatCfg) -> None:
        super().__init__(cfg)
        self.backbone = get_backbone(
            cfg.backbone,
            3,
            input_mean=cfg.input_mean,
            input_std=cfg.input_std,
        )
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)
        self.patch_size = self.backbone.patch_size
        dim = self.backbone.d_out
        d_sh = self.gaussian_adapter.d_sh

        # Base training allocates at random and has no policy head.
        if cfg.gaussian_allocation_mode == "policy":
            hidden_dim = min(dim, 256)
            self.policy_head = make_policy_head(dim, hidden_dim)
            self.policy_budget_film = make_policy_budget_film(dim, hidden_dim)
        # Length of the run, over which the deterministic rollout fraction rises. Set
        # by ModelWrapper.on_fit_start.
        self.total_training_steps = 0

        self.gaussian_token_generator = GaussianTokenGenerator(dim)
        self.local_refinement = LocalRefinement(
            dim,
            depth=cfg.refinement_depth,
            heads=16,
            anchor_neighbor_count=cfg.refinement_anchor_neighbor_count,
            gaussian_neighbor_count=cfg.refinement_gaussian_neighbor_count,
        )
        self.initial_gaussian_head = make_gaussian_head(dim, d_sh)
        # Zero-initialized: the refinement starts as the identity.
        self.residual_head = make_gaussian_head(dim, d_sh)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        # Initial centers are predicted relative to this point.
        self.register_buffer(
            "center_origin", torch.tensor([0.0, 0.0, 1.0]), persistent=False
        )

    def gaussian_budget_range(self, num_views: int) -> tuple[int, int]:
        """The range [min, max] of the training budgets at this view count."""
        return (
            self.cfg.min_gaussian_budget,
            self.cfg.max_gaussian_budget_per_view * num_views,
        )

    def _resolve_budgets(
        self,
        batch_size: int,
        num_views: int,
        gaussian_budget: int | None,
        device: torch.device,
    ) -> Tensor:
        """The budget B of every sample -> [batch] long."""
        if gaussian_budget is None:
            if not self.training:
                raise ValueError("inference needs a gaussian_budget")
            return sample_training_budgets(
                batch_size,
                *self.gaussian_budget_range(num_views),
                self.cfg.max_gaussian_budget_per_step,
                self.cfg.gaussian_budget_beta_alpha,
                self.cfg.gaussian_budget_beta_beta,
            ).to(device)
        if gaussian_budget < 1:
            raise ValueError(f"gaussian_budget must be positive, got {gaussian_budget}")
        return torch.full((batch_size,), gaussian_budget, device=device)

    def _allocate(
        self,
        anchor_tokens: Tensor,
        budgets: Tensor,
        global_step: int,
        aux: dict | None,
    ) -> Tensor:
        """The allocation k -> [batch, N] long, every row summing to its budget.

        The policy's allocation is deterministic, in training as at inference. In
        training, a group of rollouts is sampled as well, for the policy objective.
        """
        if self.cfg.gaussian_allocation_mode == "random":
            return random_allocation(budgets, anchor_tokens.shape[1])

        logits = compute_policy_logits(
            self.policy_head, self.policy_budget_film, anchor_tokens, budgets
        )
        gaussian_counts = systematic_allocation(logits.float().softmax(-1), budgets)
        if self.training and aux is not None:
            aux["rollouts"] = sample_rollouts(
                logits,
                budgets,
                self.cfg.rollout_group_size,
                self.cfg.rollout_temperature,
                deterministic_fraction_at(
                    global_step,
                    self.total_training_steps,
                    self.cfg.rollout_deterministic_fraction_max,
                ),
            )
        return gaussian_counts

    def _decode(
        self,
        anchor_tokens: Tensor,
        gaussian_counts: Tensor,
        anchor_grid: tuple[int, int, int] | None = None,
        aux: dict | None = None,
        compute_match_rate: bool = False,
    ) -> list[Gaussians]:
        """Resource-linear decoder: anchor tokens [batch, N, d] and allocation
        [batch, N] -> the Gaussians of every sample."""
        tokens, anchor_flat_idx = self.gaussian_token_generator(
            anchor_tokens, gaussian_counts
        )
        initial = self.initial_gaussian_head(tokens)
        initial_centers = initial[:, :3] + self.center_origin
        initial_attributes = initial[:, 3:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            neighbor_idx, neighbor_mask, centroids, neighbor_anchor_idx = (
                self.local_refinement.search_neighbors(
                    initial_centers, anchor_flat_idx, gaussian_counts
                )
            )
            tokens = self.local_refinement(tokens, neighbor_idx, neighbor_mask)
        residual = self.residual_head(tokens)
        offsets = self.cfg.residual_center_scale * residual[:, :3]

        budgets = gaussian_counts.sum(dim=-1).tolist()
        gaussians = self._to_gaussians(
            initial_centers + offsets, initial_attributes + residual[:, 3:], budgets
        )
        if aux is not None:
            aux["gaussian_counts"] = gaussian_counts
            aux["initial_gaussians"] = self._to_gaussians(
                initial_centers, initial_attributes, budgets
            )
            aux["anchor_geometry"] = compute_anchor_geometry(
                initial_centers,
                offsets,
                anchor_flat_idx,
                centroids,
                neighbor_anchor_idx,
                budgets,
                anchor_grid,
            )
            if compute_match_rate:
                if len(budgets) != 1:
                    raise ValueError("the neighbor match rate needs a batch size of 1")
                aux["neighbor_match_rate"] = compute_neighbor_match_rate(
                    initial_centers, neighbor_idx, neighbor_mask
                )
        return gaussians

    def _to_gaussians(
        self, centers: Tensor, attributes: Tensor, budgets: list[int]
    ) -> list[Gaussians]:
        covariances, harmonics, opacities = self.gaussian_adapter(attributes)
        return [
            Gaussians(*sample)
            for sample in zip(
                centers.split(budgets),
                covariances.split(budgets),
                harmonics.split(budgets),
                opacities.split(budgets),
            )
        ]

    @torch.no_grad()
    def _decode_rollouts(
        self,
        anchor_tokens: Tensor,
        rollout_counts: Tensor,
        start: int,
        stop: int,
    ) -> list[Gaussians]:
        """The Gaussians of the rollouts [start, stop), ordered (c b)."""
        return self._decode(
            repeat(anchor_tokens, "b n d -> (c b) n d", c=stop - start),
            rearrange(rollout_counts[start:stop], "c b n -> (c b) n"),
        )

    def forward(
        self,
        context: dict,
        global_step: int = 0,
        gaussian_budget: int | None = None,
        aux: dict | None = None,
        backbone_cache: dict | None = None,
        compute_match_rate: bool = False,
    ) -> tuple[list[Gaussians], PredictedCameras]:
        """
        gaussian_budget: B of every sample. None draws the budgets (training only).
        aux: if given, it receives the intermediate results the training losses and
            the validation metrics need.
        backbone_cache: pass the same dict to encode the same context only once for
            several budgets.
        compute_match_rate: also report the neighbor match rate in aux.
        """
        batch_size, num_views, _, height, width = context["image"].shape
        device = context["image"].device

        if backbone_cache:
            anchor_tokens, cameras = backbone_cache["backbone"]
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                patch_tokens, cameras = self.backbone(context)
            anchor_tokens = rearrange(patch_tokens, "b v n d -> b (v n) d")
            if backbone_cache is not None:
                backbone_cache["backbone"] = (anchor_tokens, cameras)

        budgets = self._resolve_budgets(batch_size, num_views, gaussian_budget, device)
        gaussian_counts = self._allocate(anchor_tokens, budgets, global_step, aux)
        anchor_grid = (num_views, height // self.patch_size, width // self.patch_size)
        gaussians = self._decode(
            anchor_tokens, gaussian_counts, anchor_grid, aux, compute_match_rate
        )
        if aux is not None and "rollouts" in aux:
            # Decoded on demand, from detached tokens: the rollouts only supply the
            # reward.
            aux["build_rollout_gaussians"] = partial(
                self._decode_rollouts, anchor_tokens.detach(), aux["rollouts"].counts
            )
        return gaussians, cameras

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            return apply_normalize_shim(batch, self.cfg.input_mean, self.cfg.input_std)

        return data_shim
