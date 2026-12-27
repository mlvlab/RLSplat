from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Int64
from torch import Tensor

from .view_sampler import ViewSampler


@dataclass
class ViewSamplerBoundedCfg:
    name: Literal["bounded"]
    num_context_views: int
    num_target_views: int
    # Frames between the outermost context views. More than two context views widen
    # the distance to at least 4N + 1 frames.
    min_distance_between_context_views: int
    max_distance_between_context_views: int
    min_distance_to_context_views: int
    # The distances grow linearly from the initial values over these steps.
    warm_up_steps: int
    initial_min_distance_between_context_views: int
    initial_max_distance_between_context_views: int


class ViewSamplerBounded(ViewSampler[ViewSamplerBoundedCfg]):
    """Random training views: two outer context views at a bounded distance, with the
    other context views and the target views in between."""

    def _schedule(self, initial: int, final: int) -> int:
        if self.cfg.warm_up_steps == 0:
            return final
        fraction = self.global_step / self.cfg.warm_up_steps
        return min(initial + int((final - initial) * fraction), final)

    def _context_gap_bounds(self, num_frames: int) -> tuple[int, int]:
        """Inclusive bounds of the distance between the outermost context views."""
        cfg = self.cfg
        max_gap = self._schedule(
            cfg.initial_max_distance_between_context_views,
            cfg.max_distance_between_context_views,
        )
        min_gap = self._schedule(
            cfg.initial_min_distance_between_context_views,
            cfg.min_distance_between_context_views,
        )
        if cfg.num_context_views > 2:
            min_room = max(cfg.num_target_views + 1, 4 * cfg.num_context_views + 1)
            min_gap = max(min_gap, min_room)
            max_gap = max(max_gap, min_room)

        # Room for N distinct context views, and for the targets.
        floor = max(cfg.num_context_views - 1, 2 * cfg.min_distance_to_context_views)
        min_gap = max(min_gap, floor)
        max_gap = min(max_gap, num_frames - 1)
        if max_gap < min_gap:
            raise ValueError("Example does not have enough frames!")
        return min_gap, max_gap

    def _sample_inner_context_views(self, left: int, right: int) -> list[int]:
        """A uniformly random, sorted subset of the frames strictly between the two."""
        num_views = self.cfg.num_context_views - 2
        if num_views == 0:
            return []
        frames = torch.randperm(right - left - 1)[:num_views]
        return (left + 1 + frames.sort().values).tolist()

    def _sample_target_views(self, left: int, right: int) -> Int64[Tensor, " view"]:
        """Uniform over the context span. Frames repeat only when the span has fewer
        frames than targets."""
        first = left + self.cfg.min_distance_to_context_views
        num_frames = right + 1 - self.cfg.min_distance_to_context_views - first
        num_targets = self.cfg.num_target_views
        frames = torch.randperm(num_frames)[:num_targets]
        repeated = torch.randint(num_frames, (num_targets - len(frames),))
        return first + torch.cat((frames, repeated))

    def sample(
        self,
        scene: str,
        num_frames: int,
    ) -> tuple[Int64[Tensor, " context_view"], Int64[Tensor, " target_view"]]:
        min_gap, max_gap = self._context_gap_bounds(num_frames)
        gap = int(torch.randint(min_gap, max_gap + 1, size=()))
        left = int(torch.randint(num_frames - gap, size=()))
        right = left + gap
        context = [left, *self._sample_inner_context_views(left, right), right]
        return torch.tensor(context), self._sample_target_views(left, right)
