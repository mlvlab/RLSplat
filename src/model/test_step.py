"""Test-time evaluation of one scene at every Gaussian budget."""
import torch
from torch import Tensor, nn

from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..misc.cam_utils import update_pose
from ..misc.image_io import save_image
from .camera_prediction import (
    ResolvedCameras,
    compute_dvlt_camera_loss,
    resolve_cameras,
)
from .types import Gaussians


def summarize_budgets(
    budgets: list[int], metrics: dict[str, list[Tensor]]
) -> dict[str, Tensor]:
    """Area under each metric's curve over the budget axis, normalized to [0, 1]."""
    if len(budgets) == 1:
        return {name: values[0] for name, values in metrics.items()}
    axis = torch.tensor(budgets, dtype=torch.float32)
    axis = (axis - axis[0]) / (axis[-1] - axis[0])
    return {
        name: torch.trapz(torch.stack(values).float(), axis.to(values[0].device))
        for name, values in metrics.items()
    }


@torch.no_grad()
def run_test_step(module, batch: BatchedExample) -> dict:
    """Evaluate one scene with ``module`` (the ModelWrapper) -> its metrics row.

    The top-level metrics are those of the middle budget; budget_metrics has all of
    them, per target view.
    """
    batch = module.data_shim(batch)
    num_views = batch["context"]["image"].shape[1]
    target_image = batch["target"]["image"][0]
    num_targets = target_image.shape[0]
    (scene,) = batch["scene"]
    if not module.test_cfg.gaussian_budget_per_view_list:
        raise ValueError("test.gaussian_budget_per_view_list is empty")
    budgets = sorted(
        num_views * budget for budget in module.test_cfg.gaussian_budget_per_view_list
    )
    primary_budget = budgets[len(budgets) // 2]
    image_dir = module.test_cfg.output_path / get_cfg()["wandb"]["name"] / scene

    metrics = {"lpips": [], "ssim": [], "psnr": []}
    backbone_cache = {}
    for budget in budgets:
        with module.benchmarker.time("encoder"):
            gaussians, predicted_cameras = module.encoder(
                batch["context"],
                gaussian_budget=budget,
                backbone_cache=backbone_cache,
            )
        cameras = resolve_cameras(batch, predicted_cameras)
        extrinsics = cameras.target_extrinsics
        if module.test_cfg.align_pose:
            with module.benchmarker.time("optimize"):
                extrinsics = align_target_poses(
                    module, gaussians, cameras, batch["target"]["image"]
                )
        with module.benchmarker.time("decoder", num_calls=num_targets):
            color = module.decoder(
                gaussians,
                extrinsics,
                cameras.target_intrinsics,
                cameras.target_near,
                target_image.shape[-2:],
            ).color[0]
        metrics["lpips"].append(compute_lpips(target_image, color))
        metrics["ssim"].append(compute_ssim(target_image, color))
        metrics["psnr"].append(compute_psnr(target_image, color))
        if module.test_cfg.save_image:
            for index, image in zip(batch["target"]["index"][0].tolist(), color):
                save_image(image, image_dir / f"budget_{budget}/{index:0>6}.png")

    means = {name: [v.mean() for v in values] for name, values in metrics.items()}
    for name, values in means.items():
        for budget, value in zip(budgets, values):
            module.log(f"test/budget_{budget}/{name}", value, batch_size=1)
    _, camera_metrics = compute_dvlt_camera_loss(
        predicted_cameras,
        batch["context"]["extrinsics"],
        batch["context"]["intrinsics"],
        batch["context"]["image"].shape[-2:],
    )
    per_budget = {
        budget: {name: values[i].tolist() for name, values in metrics.items()}
        for i, budget in enumerate(budgets)
    }
    return {
        "scene": scene,
        "context_indices": batch["context"]["index"][0].tolist(),
        "target_indices": batch["target"]["index"][0].tolist(),
        "primary_budget": primary_budget,
        **per_budget[primary_budget],
        "camera": {name: value.item() for name, value in camera_metrics.items()},
        "budget_metrics": {str(budget): row for budget, row in per_budget.items()},
        "budget_auc": {
            name: value.item()
            for name, value in summarize_budgets(budgets, means).items()
        },
    }


def align_target_poses(
    module,
    gaussians: list[Gaussians],
    cameras: ResolvedCameras,
    target_image: Tensor,
) -> Tensor:
    """Optimize the target extrinsics with the rendering losses, keeping the
    Gaussians fixed -> [batch, view, 4, 4]."""
    batch_size, num_targets = target_image.shape[:2]
    extrinsics = cameras.target_extrinsics.clone()
    rotation = nn.Parameter(extrinsics.new_zeros(batch_size, num_targets, 3))
    translation = nn.Parameter(extrinsics.new_zeros(batch_size, num_targets, 3))
    optimizer = torch.optim.Adam(
        [
            {"params": [rotation], "lr": module.test_cfg.rot_opt_lr},
            {"params": [translation], "lr": module.test_cfg.trans_opt_lr},
        ]
    )
    for _ in range(module.test_cfg.pose_align_steps):
        optimizer.zero_grad()
        with torch.enable_grad():
            color = module.decoder(
                gaussians,
                extrinsics,
                cameras.target_intrinsics,
                cameras.target_near,
                target_image.shape[-2:],
                cam_rot_delta=rotation,
                cam_trans_delta=translation,
            ).color
            loss = sum(loss_fn(color, target_image) for loss_fn in module.losses)
        loss.backward()
        optimizer.step()
        # Fold the update into the extrinsics and restart from a zero delta.
        extrinsics = update_pose(
            cam_rot_delta=rotation.detach().flatten(0, 1),
            cam_trans_delta=translation.detach().flatten(0, 1),
            extrinsics=extrinsics.flatten(0, 1),
        ).unflatten(0, (batch_size, num_targets))
        rotation.data.zero_()
        translation.data.zero_()
    return extrinsics
