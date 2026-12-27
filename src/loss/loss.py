from dataclasses import fields
from typing import Generic, TypeVar

from torch import Tensor, nn

T_cfg = TypeVar("T_cfg")
T_wrapper = TypeVar("T_wrapper")


class Loss(nn.Module, Generic[T_cfg, T_wrapper]):
    """A weighted training loss. Rendering losses compare images; geometric losses
    regularize the initial Gaussians."""

    cfg: T_cfg
    name: str
    is_geometric: bool = False

    def __init__(self, cfg: T_wrapper) -> None:
        super().__init__()

        # Extract the configuration from the wrapper.
        (field,) = fields(type(cfg))
        self.cfg = getattr(cfg, field.name)
        self.name = field.name


def anchor_balanced_mean(values: Tensor, valid: Tensor, anchor_idx: Tensor) -> Tensor:
    """Average the valid per-Gaussian values within each anchor, then over the
    anchors. All arguments are [gaussian]."""
    if not valid.any():
        return values.sum() * 0.0
    _, anchor = anchor_idx[valid].unique(return_inverse=True)
    counts = anchor.bincount()
    sums = values.new_zeros(counts.shape[0]).index_add(0, anchor, values[valid])
    return (sums / counts).mean()
