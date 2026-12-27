"""The (context view count N, batch size) pairs of dynamic-view training."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DynamicViewPlan:
    """N is a divisor (>= 2) of ``max_views``, and the batch holds max_views / N
    scenes, so every step sees the same number of context views."""

    max_views: int

    def __post_init__(self) -> None:
        if self.max_views < 2:
            raise ValueError(
                f"max_context_views_per_gpu must be at least 2, got {self.max_views}"
            )

    def pairs(self) -> list[tuple[int, int]]:
        return [
            (num_views, self.max_views // num_views)
            for num_views in range(2, self.max_views + 1)
            if self.max_views % num_views == 0
        ]
