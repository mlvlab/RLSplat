from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from jaxtyping import Float
from torch import Tensor, nn

from ....dataset.types import BatchedViews
from ...camera_prediction import PredictedCameras

T = TypeVar("T")


class Backbone(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        context: BatchedViews,
    ) -> tuple[Float[Tensor, "batch view patch d_out"], PredictedCameras]:
        pass

    @property
    @abstractmethod
    def d_out(self) -> int:
        pass
