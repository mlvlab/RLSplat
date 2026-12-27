import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.dataset.view_sampler.view_sampler_bounded import (
    ViewSamplerBounded,
    ViewSamplerBoundedCfg,
)
from src.dataset.view_sampler.view_sampler_evaluation import (
    ViewSamplerEvaluation,
    ViewSamplerEvaluationCfg,
)


class _StepTracker:
    def __init__(self, step: int) -> None:
        self.step = step

    def get_step(self) -> int:
        return self.step


def make_sampler(num_views: int, step: int = 0, **overrides) -> ViewSamplerBounded:
    cfg = dict(
        name="bounded",
        num_context_views=num_views,
        num_target_views=num_views,
        min_distance_between_context_views=45,
        max_distance_between_context_views=90,
        min_distance_to_context_views=0,
        warm_up_steps=0,
        initial_min_distance_between_context_views=25,
        initial_max_distance_between_context_views=25,
    )
    cfg = ViewSamplerBoundedCfg(**{**cfg, **overrides})
    return ViewSamplerBounded(cfg, "train", _StepTracker(step))


class BoundedViewSamplerTest(unittest.TestCase):
    def test_views_are_distinct_sorted_and_inside_the_span(self) -> None:
        torch.manual_seed(0)
        for num_views in (2, 4, 24):
            sampler = make_sampler(num_views)
            for _ in range(50):
                context, target = sampler.sample("scene", 337)
                context, target = context.tolist(), target.tolist()
                self.assertEqual(context, sorted(set(context)))
                self.assertEqual((len(context), len(set(target))), (num_views,) * 2)
                self.assertTrue(all(context[0] <= t <= context[-1] for t in target))
                self.assertTrue(45 <= context[-1] - context[0] <= max(90, 97))

    def test_distance_grows_during_the_warm_up(self) -> None:
        for step, bounds in ((0, (25, 25)), (50, (35, 57)), (100, (45, 90))):
            sampler = make_sampler(2, step, warm_up_steps=100)
            self.assertEqual(sampler._context_gap_bounds(1000), bounds)

    def test_many_views_widen_the_distance(self) -> None:
        self.assertEqual(make_sampler(24)._context_gap_bounds(1000), (97, 97))

    def test_short_scene_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_sampler(24).sample("scene", 60)


class EvaluationViewSamplerTest(unittest.TestCase):
    def test_index_views_and_even_spacing(self) -> None:
        index = {"a": {"context": [0, 30], "target": [7], "overlap": 0.6}, "b": None}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            path.write_text(json.dumps(index))
            two, four = (
                ViewSamplerEvaluation(
                    ViewSamplerEvaluationCfg("evaluation", path, n), "test", None
                )
                for n in (2, 4)
            )
        self.assertEqual(two.sample("a", 99)[0].tolist(), [0, 30])
        self.assertEqual(four.sample("a", 99)[0].tolist(), [0, 10, 20, 30])
        self.assertEqual(four.sample("a", 99)[1].tolist(), [7])
        for scene in ("b", "missing"):
            with self.assertRaises(ValueError):
                two.sample(scene, 99)


if __name__ == "__main__":
    unittest.main()
