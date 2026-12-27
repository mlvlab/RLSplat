import faulthandler
import signal
from pathlib import Path

import hydra
import torch
import wandb
from colorama import Fore
from jaxtyping import install_import_hook
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import DictConfig, OmegaConf

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule, StreamPositionCallback
    from src.evaluation.checkpoint import (
        load_encoder_weights,
        load_evaluation_checkpoint,
        resolve_hub_checkpoint,
    )
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.local_logger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    from src.model.model_wrapper import ModelWrapper

    # `kill -USR1 <pid>` dumps every thread's Python stack, to debug hangs.
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=True)

    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    output_dir = Path(
        hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
    )
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled":
        # A fixed wandb.id lets a resumed run continue the same wandb run.
        wandb_id = cfg_dict.wandb.id
        logger = WandbLogger(
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
            **({"id": str(wandb_id), "resume": "allow"} if wandb_id else {}),
        )
        callbacks.append(LearningRateMonitor("step", True))

        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger(output_dir / "local")

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",
        )
    )
    # "=" in a file name would need quoting in Hydra overrides.
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = "_"
    # Commits the data-stream positions as batches are trained on (see
    # src/dataset/stream_position.py).
    callbacks.append(StreamPositionCallback())

    # Prepare the checkpoint for loading.
    checkpoint_path = (
        resolve_hub_checkpoint(cfg.checkpointing.load)
        if cfg.checkpointing.load
        else None
    )

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy=(
            DDPStrategy(
                find_unused_parameters=False,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )
            if torch.cuda.device_count() > 1
            else "auto"
        ),
        callbacks=callbacks,
        # Validation metrics are not synchronized across ranks, so every rank
        # validates the full set. The training dataset shards itself.
        use_distributed_sampler=False,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        enable_progress_bar=True,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        # Pose alignment needs gradients.
        inference_mode=not (cfg.mode == "test" and cfg.test.align_pose),
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder = get_encoder(cfg.model.encoder)

    # Initialize the encoder from a previous stage.
    if cfg.model.encoder.pretrained_weights and cfg.mode in ("train", "validate"):
        load_encoder_weights(encoder, cfg.model.encoder.pretrained_weights)

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        get_decoder(cfg.model.decoder),
        get_losses(cfg.loss),
        step_tracker,
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )
    torch.cuda.empty_cache()

    if cfg.mode == "train":
        if checkpoint_path is None and cfg.train.policy_loss_weight > 0:
            # Validate the starting weights as well, so the curves of a policy run
            # have a baseline. Lightning's own sanity check is not logged. When
            # resuming, the state is only restored inside fit(), so skip it.
            trainer.validate(model_wrapper, datamodule=data_module)
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    elif cfg.mode == "validate":
        # Validation pass only, for a checkpoint (checkpointing.load) or encoder
        # weights (model.encoder.pretrained_weights).
        if checkpoint_path is not None:
            load_evaluation_checkpoint(model_wrapper, checkpoint_path)
        trainer.validate(model_wrapper, datamodule=data_module)
    else:
        if checkpoint_path is not None:
            load_evaluation_checkpoint(model_wrapper, checkpoint_path)
        trainer.test(model_wrapper, datamodule=data_module)


if __name__ == "__main__":
    train()
