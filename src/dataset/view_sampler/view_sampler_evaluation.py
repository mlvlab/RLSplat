import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from jaxtyping import Int64
from torch import Tensor

from ...misc.step_tracker import StepTracker
from ..types import Stage
from .view_sampler import ViewSampler


@dataclass
class ViewSamplerEvaluationCfg:
    name: Literal["evaluation"]
    index_path: Path
    num_context_views: int


class ViewSamplerEvaluation(ViewSampler[ViewSamplerEvaluationCfg]):
    """The fixed views of an evaluation index:
    {scene: {"context": [...], "target": [...]} or null}."""

    def __init__(
        self,
        cfg: ViewSamplerEvaluationCfg,
        stage: Stage,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, step_tracker)
        self.index = json.loads(cfg.index_path.read_text())

    def sample(
        self,
        scene: str,
        num_frames: int,
    ) -> tuple[Int64[Tensor, " context_view"], Int64[Tensor, " target_view"]]:
        entry = self.index.get(scene)
        if entry is None:
            raise ValueError(f"No indices available for scene {scene}.")
        context = torch.tensor(entry["context"], dtype=torch.int64)
        target = torch.tensor(entry["target"], dtype=torch.int64)

        # Space additional context views evenly between the two views of the index.
        num_views = self.cfg.num_context_views
        if num_views > max(len(context), 2):
            left, right = context.tolist()
            context = torch.linspace(left, right, num_views).long()
        return context, target
