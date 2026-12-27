from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from jaxtyping import Int64
from torch import Tensor

from ...misc.step_tracker import StepTracker
from ..types import Stage

T = TypeVar("T")


class ViewSampler(ABC, Generic[T]):
    def __init__(
        self,
        cfg: T,
        stage: Stage,
        step_tracker: StepTracker | None,
    ) -> None:
        self.cfg = cfg
        self.stage = stage
        self.step_tracker = step_tracker

    @abstractmethod
    def sample(
        self,
        scene: str,
        num_frames: int,
    ) -> tuple[Int64[Tensor, " context_view"], Int64[Tensor, " target_view"]]:
        """The frame indices of the context and target views. Raises ValueError if the
        scene cannot be used."""

    @property
    def global_step(self) -> int:
        return 0 if self.step_tracker is None else self.step_tracker.get_step()
