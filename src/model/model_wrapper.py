import json

import torch
import torch.distributed as dist
from einops import rearrange
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities import rank_zero_only, rank_zero_warn
from torch import Tensor, nn

from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image
from ..misc.step_tracker import StepTracker
from ..misc.utils import inverse_normalize, vis_depth_map
from ..visualization.allocation import (
    make_gaussian_position_markers,
    overlay_gaussian_allocation,
)
from ..visualization.annotation import add_label
from ..visualization.layout import add_border, hcat, vcat
from ..visualization.validation_in_3d import render_cameras
from .camera_prediction import (
    DegenerateBaselineError,
    PredictedCameras,
    ResolvedCameras,
    compute_dvlt_camera_loss,
    resolve_cameras,
)
from .decoder.decoder import Decoder
from .encoder import Encoder
from .gaussian_allocation.objective import (
    compute_rollout_recon_loss,
    gspo_policy_loss,
)
from .model_wrapper_config import OptimizerCfg, TestCfg, TrainCfg
from .test_step import run_test_step, summarize_budgets

# The policy head and its budget FiLM have their own learning rate.
POLICY_HEAD_PREFIXES = ("encoder.policy_head", "encoder.policy_budget_film")


class ModelWrapper(LightningModule):
    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__()
        if (
            train_cfg.policy_loss_weight > 0
            and encoder.cfg.gaussian_allocation_mode != "policy"
        ):
            raise ValueError(
                "train.policy_loss_weight > 0 needs "
                "model.encoder.gaussian_allocation_mode=policy"
            )
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker

        self.encoder = encoder
        self.decoder = decoder
        self.data_shim = encoder.get_data_shim()
        self.losses = nn.ModuleList(losses)
        # Set when a step is skipped (degenerate cameras, non-finite loss);
        # configure_gradient_clipping then drops the gradients.
        self._skip_optimizer_step = False

        self.benchmarker = Benchmarker()
        self.test_metric_rows: list[dict] = []

    # ---------------------------------------------------------------- training

    def on_fit_start(self) -> None:
        self.encoder.total_training_steps = int(self.trainer.max_steps)

    def training_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        target_image = batch["target"]["image"]
        # ModelCheckpoint monitors this value.
        self._log_train("info/global_step", self.global_step, prog_bar=True)

        aux = {}
        gaussians, predicted_cameras = self.encoder(
            batch["context"], self.global_step, aux=aux
        )
        cameras = self._resolve_cameras_or_skip(batch, predicted_cameras)
        if cameras is None:
            return self._skip_step()

        color = self.decoder(
            gaussians,
            cameras.target_extrinsics,
            cameras.target_intrinsics,
            cameras.target_near,
            target_image.shape[-2:],
        ).color
        psnr = compute_psnr(
            rearrange(target_image, "b v c h w -> (b v) c h w"),
            rearrange(color, "b v c h w -> (b v) c h w"),
        )
        self._log_train("train/psnr", psnr.mean(), prog_bar=True)
        self._log_train(
            "train/num_gaussians", aux["gaussian_counts"].sum(-1).float().mean()
        )

        total_loss = 0
        lpips_target_features = self._lpips_target_features(target_image)
        for loss_fn in self.losses:
            if loss_fn.is_geometric:
                loss = loss_fn(aux["anchor_geometry"], cameras)
            elif loss_fn.name == "lpips":
                loss = loss_fn(color, target_image, lpips_target_features)
            else:
                loss = loss_fn(color, target_image)
            self._log_train(f"loss/{loss_fn.name}", loss, prog_bar=True)
            total_loss = total_loss + loss

        if self.train_cfg.policy_loss_weight > 0:
            policy_loss = self._compute_policy_loss(
                aux, target_image, cameras, lpips_target_features
            )
            self._log_train("loss/policy", policy_loss, prog_bar=True)
            total_loss = total_loss + self.train_cfg.policy_loss_weight * policy_loss

        camera_loss, camera_metrics = self._compute_camera_loss(
            batch, predicted_cameras
        )
        self._log_train("loss/camera", camera_loss, prog_bar=True)
        for name, value in camera_metrics.items():
            self._log_train(f"train/camera_{name}", value)
        total_loss = total_loss + self.train_cfg.camera_loss_weight * camera_loss
        self._log_train("loss/total", total_loss, prog_bar=True)

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
            and (batch_idx + 1) % self.trainer.accumulate_grad_batches == 0
        ):
            print(
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"loss = {total_loss:.6f}"
            )
        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        # All ranks have to agree to skip a non-finite step, or DDP would wait for
        # gradients that never arrive.
        if self._any_rank(not bool(torch.isfinite(total_loss))):
            self._log_train("train/nonfinite_loss_skipped", 1.0)
            return self._skip_step()
        return total_loss

    def _log_train(self, name: str, value, prog_bar: bool = False) -> None:
        self.log(name, value, on_step=True, on_epoch=True, prog_bar=prog_bar)

    def _lpips_target_features(self, target_image: Tensor) -> tuple[Tensor, ...] | None:
        """LPIPS features of the targets, shared by the main loss and the reward."""
        for loss_fn in self.losses:
            if loss_fn.name == "lpips":
                with torch.no_grad():
                    return loss_fn.extract_features(
                        rearrange(target_image, "b v c h w -> (b v) c h w")
                    )
        return None

    def _compute_policy_loss(
        self,
        aux: dict,
        target_image: Tensor,
        cameras: ResolvedCameras,
        lpips_target_features: tuple[Tensor, ...] | None,
    ) -> Tensor:
        """Render and score the rollouts, then evaluate the GSPO objective."""
        recon_loss = compute_rollout_recon_loss(
            self.decoder,
            # Popped, to free the tensors it holds before the backward pass.
            aux.pop("build_rollout_gaussians"),
            self.encoder.cfg.rollout_group_size,
            cameras,
            target_image,
            self.losses,
            lpips_target_features,
            self.train_cfg.rollout_chunk_size,
        )
        policy_loss, metrics = gspo_policy_loss(
            aux["rollouts"], recon_loss, self.train_cfg.policy_clip_eps
        )
        for name, value in metrics.items():
            self._log_train(f"policy/{name}", value)
        return policy_loss

    @staticmethod
    def _compute_camera_loss(
        batch: BatchedExample, predicted_cameras: PredictedCameras
    ) -> tuple[Tensor, dict[str, Tensor]]:
        return compute_dvlt_camera_loss(
            predicted_cameras,
            batch["context"]["extrinsics"],
            batch["context"]["intrinsics"],
            batch["context"]["image"].shape[-2:],
        )

    def _any_rank(self, flag: bool) -> bool:
        """Whether the flag is set on any rank."""
        if not (dist.is_available() and dist.is_initialized()):
            return flag
        count = torch.tensor(int(flag), device=self.device)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        return bool(count > 0)

    def _resolve_cameras_or_skip(
        self, batch: BatchedExample, predicted_cameras: PredictedCameras
    ) -> ResolvedCameras | None:
        """The rendering cameras, or None on every rank if the context baseline is
        degenerate (near-identical camera positions) on any of them."""
        cameras = None
        try:
            cameras = resolve_cameras(batch, predicted_cameras)
        except DegenerateBaselineError as error:
            print(f"SKIP (train) scenes={batch['scene']}: {error}", flush=True)
        if self._any_rank(cameras is None):
            self._log_train("train/degenerate_camera_batch_skipped", 1.0)
            return None
        return cameras

    def _skip_step(self) -> Tensor:
        """A zero loss connected to every trainable parameter.

        Under DDP, training_step may not return None and every parameter must
        receive a gradient, or the ranks stop agreeing on the all-reduce. The
        optimizer never sees these gradients (see configure_gradient_clipping).
        """
        self._skip_optimizer_step = True
        return 0.0 * sum(p.float().sum() for p in self.parameters() if p.requires_grad)

    def configure_gradient_clipping(
        self,
        optimizer,
        gradient_clip_val=None,
        gradient_clip_algorithm=None,
    ) -> None:
        """Clip the gradient norm, and drop the gradients of a skipped or non-finite
        step.

        DDP has already averaged the gradients, so every rank takes the same branch.
        Setting them to None rather than zero makes AdamW leave the parameters,
        their moments and their weight decay untouched.
        """
        params = [p for p in self.parameters() if p.grad is not None]
        if not params:
            return
        # clip_grad_norm_ in two halves, so that a non-finite norm is caught before
        # it is multiplied into the gradients.
        norm = torch.nn.utils.get_total_norm([p.grad for p in params])
        self.log("train/grad_norm", norm)
        if not self._skip_optimizer_step and bool(torch.isfinite(norm)):
            max_norm = float(gradient_clip_val) if gradient_clip_val else float("inf")
            torch.nn.utils.clip_grads_with_norm_(params, max_norm, norm)
            return
        if not self._skip_optimizer_step:
            rank_zero_warn(
                f"Non-finite gradient at step {self.global_step}; skipping the update."
            )
        self._skip_optimizer_step = False
        for p in params:
            p.grad = None
        self._log_train("train/optimizer_step_skipped", 1.0)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # The data workers read the step for the view-sampler warm-up, and prefetch
        # before training_step first publishes it.
        if self.step_tracker is not None and "global_step" in checkpoint:
            self.step_tracker.set_step(int(checkpoint["global_step"]))

    def configure_optimizers(self):
        cfg = self.optimizer_cfg
        backbone, policy_head, other = [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("encoder.backbone"):
                backbone.append(param)
            elif name.startswith(POLICY_HEAD_PREFIXES):
                policy_head.append(param)
            else:
                other.append(param)
        groups = [
            {"params": other, "lr": cfg.lr},
            {"params": backbone, "lr": cfg.lr * cfg.backbone_lr_multiplier},
        ]
        if policy_head:
            groups.append(
                {"params": policy_head, "lr": cfg.lr * cfg.policy_head_lr_multiplier}
            )
        optimizer = torch.optim.AdamW(
            groups, lr=cfg.lr, weight_decay=0.05, betas=(0.9, 0.95)
        )
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer, 1 / cfg.warm_up_steps, 1, total_iters=cfg.warm_up_steps
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=get_cfg()["trainer"]["max_steps"],
            eta_min=cfg.lr * 0.1,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm_up, cosine], milestones=[cfg.warm_up_steps]
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # -------------------------------------------------------------- validation

    @rank_zero_only
    def _log_val(self, name: str, value) -> None:
        """Log a metric under its context-view count (val/v02/..., val/v08/...), so
        that the validation dataloaders do not share a key."""
        self.log(f"val/{self._val_view_tag}/{name}", value, add_dataloader_idx=False)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        batch: BatchedExample = self.data_shim(batch)
        num_views = batch["context"]["image"].shape[1]
        self._val_view_tag = f"v{num_views:02d}"
        target_image = batch["target"]["image"][0]

        budgets = sorted(
            num_views * budget
            for budget in self.train_cfg.validation_budget_per_view_list
        )
        # The images and the neighbor match rate are only computed at this budget.
        primary_budget = budgets[len(budgets) // 2]
        metrics = {"psnr": [], "ssim": [], "lpips": []}
        backbone_cache = {}
        for budget in budgets:
            is_primary = budget == primary_budget
            aux = {}
            gaussians, predicted_cameras = self.encoder(
                batch["context"],
                gaussian_budget=budget,
                aux=aux,
                backbone_cache=backbone_cache,
                compute_match_rate=is_primary,
            )
            # Lightning runs validation_step inside the DDP forward, where a manual
            # collective can deadlock, so every rank skips on its own.
            try:
                cameras = resolve_cameras(batch, predicted_cameras)
            except DegenerateBaselineError as error:
                print(f"SKIP (val) scene={batch['scene']}: {error}", flush=True)
                return
            output = self._render_targets(gaussians, cameras, target_image)
            color = output.color[0]
            metrics["psnr"].append(compute_psnr(target_image, color).mean())
            metrics["ssim"].append(compute_ssim(target_image, color).mean())
            metrics["lpips"].append(compute_lpips(target_image, color).mean())
            for name, values in metrics.items():
                self._log_val(f"budget_{budget}/{name}", values[-1])
            if self.global_rank == 0:
                scores = ", ".join(f"{k} = {v[-1]:.4f}" for k, v in metrics.items())
                print(
                    f"validation step {self.global_step}; "
                    f"scene = {batch['scene'][0]}; views = {num_views}; "
                    f"budget = {budget}; {scores}"
                )

            if is_primary:
                for name, values in metrics.items():
                    self._log_val(name, values[-1])
                initial = self._render_targets(
                    aux["initial_gaussians"], cameras, target_image
                )
                self._log_val(
                    "initial_psnr", compute_psnr(target_image, initial.color[0]).mean()
                )
                self._log_val("neighbor_match_rate", aux["neighbor_match_rate"])
                self._log_validation_images(
                    batch, gaussians, aux["gaussian_counts"], cameras, output
                )

        for name, value in summarize_budgets(budgets, metrics).items():
            self._log_val(f"auc/{name}", value)
        camera_loss, camera_metrics = self._compute_camera_loss(
            batch, predicted_cameras
        )
        self._log_val("camera_loss", camera_loss)
        for name, value in camera_metrics.items():
            self._log_val(f"camera_{name}", value)

    def _render_targets(self, gaussians, cameras: ResolvedCameras, target_image: Tensor):
        return self.decoder(
            gaussians,
            cameras.target_extrinsics,
            cameras.target_intrinsics,
            cameras.target_near,
            target_image.shape[-2:],
        )

    @rank_zero_only
    def _log_validation_images(
        self, batch, gaussians, gaussian_counts, cameras: ResolvedCameras, output
    ) -> None:
        target_image = batch["target"]["image"][0]
        color = output.color[0]
        context_image = inverse_normalize(batch["context"]["image"][0])
        allocation = overlay_gaussian_allocation(
            context_image, gaussian_counts[0], self.encoder.patch_size
        )
        markers = self._render_targets(
            make_gaussian_position_markers(gaussians), cameras, target_image
        ).color[0]
        comparison = hcat(
            add_label(vcat(*context_image), "Context"),
            add_label(vcat(*allocation), "Allocation"),
            add_label(vcat(*target_image), "Target (Ground Truth)"),
            add_label(vcat(*color), "Target (Prediction)"),
            add_label(vcat(*(0.5 * color + markers).clamp(0, 1)), "Gaussian Centers"),
            add_label(vcat(*vis_depth_map(output.depth[0])), "Depth (Prediction)"),
        )
        self.logger.log_image(
            f"val_visualization/{self._val_view_tag}/comparison",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )
        self.logger.log_image(
            f"val_visualization/{self._val_view_tag}/cameras",
            [prep_image(add_border(hcat(*render_cameras(cameras, 256))))],
            step=self.global_step,
        )

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        # Only rank zero renders the images; the others wait here before the next
        # training collective.
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    # -------------------------------------------------------------------- test

    def on_test_start(self) -> None:
        self.test_metric_rows = []

    def test_step(self, batch, batch_idx):
        self.test_metric_rows.append(run_test_step(self, batch))

    def on_test_end(self) -> None:
        output_dir = self.test_cfg.output_path / get_cfg()["wandb"]["name"]
        output_dir.mkdir(exist_ok=True, parents=True)
        rows = self.test_metric_rows
        (output_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
        if rows:
            auc = {
                name: sum(row["budget_auc"][name] for row in rows) / len(rows)
                for name in rows[0]["budget_auc"]
            }
            (output_dir / "budget_auc.json").write_text(
                json.dumps({"num_scenes": len(rows), "normalized_auc": auc}, indent=2)
            )
        self.benchmarker.dump(output_dir / "benchmark.json")
        self.benchmarker.dump_memory(output_dir / "peak_memory.json")
        self.benchmarker.dump_tagged_memory(output_dir / "peak_memory_by_tag.json")
        self.benchmarker.summarize()
