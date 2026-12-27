"""Load inference weights without restoring training state."""
from pathlib import Path

import torch
from torch import nn


def resolve_hub_checkpoint(reference: str | Path) -> Path:
    """Resolve a local checkpoint path or ``hf://owner/repo/path`` reference."""
    value = str(reference)
    if not value.startswith("hf://"):
        return Path(value)
    hub_path = value[5:]
    parts = hub_path.split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(
            "Hugging Face checkpoint references must be "
            "hf://<owner>/<repo>/<path-in-repository>."
        )
    from huggingface_hub import hf_hub_download

    repo_id = "/".join(parts[:2])
    return Path(hf_hub_download(repo_id=repo_id, filename=parts[2], repo_type="model"))


def load_state_dict(path: str | Path) -> dict:
    """Model weights of a Lightning checkpoint or a ``.safetensors`` export."""
    path = resolve_hub_checkpoint(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"{path}: expected a Lightning checkpoint with 'state_dict'.")
    return checkpoint["state_dict"]


def load_encoder_weights(encoder: nn.Module, path: str | Path) -> None:
    """Initialize the encoder for policy training. Only the policy head may be missing
    from the checkpoint: base training has none."""
    prefix = "encoder."
    state_dict = {
        key[len(prefix):]: value
        for key, value in load_state_dict(path).items()
        if key.startswith(prefix)
    }
    incompatible = encoder.load_state_dict(state_dict, strict=False)
    policy = ("policy_head.", "policy_budget_film.")
    missing = [key for key in incompatible.missing_keys if not key.startswith(policy)]
    unexpected = [key for key in incompatible.unexpected_keys if not key.startswith(policy)]
    if missing or unexpected:
        raise RuntimeError(
            f"{path} does not match the encoder: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    print(f"Loaded encoder weights from {path}.")
    if incompatible.missing_keys:
        print("The policy head is not in the checkpoint and starts from its initialization.")


def load_evaluation_checkpoint(model: nn.Module, path: str | Path) -> None:
    state_dict = {
        key: value
        for key, value in load_state_dict(path).items()
        if not key.startswith("losses.")
    }
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = [
        key for key in incompatible.missing_keys if not key.startswith("losses.")
    ]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match the evaluation model: "
            f"missing={missing[:8]}, unexpected={incompatible.unexpected_keys[:8]}"
        )
