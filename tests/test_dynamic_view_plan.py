import unittest

import torch

from src.dataset.data_module import (
    DynamicViewCoordinator,
    _DynamicBatchAssembler,
)
from src.dataset.dynamic_view_plan import DynamicViewPlan


def make_example(num_views: int, round_id: int) -> dict:
    """One collated batch_size=1 example, tagged the way DatasetRE10k tags it."""
    return {
        "context": {"image": torch.zeros(1, num_views, 3, 2, 2)},
        "scene": ["scene"],
        "num_context_views": torch.tensor([num_views]),
        "dynamic_round_id": torch.tensor([round_id]),
    }


def drain(
    plan: DynamicViewPlan, steps: int = 6_000, in_flight: int = 16
) -> list[tuple[int, int]]:
    """Simulate the data loader and return the emitted (N, batch size) pairs.

    ``in_flight`` mirrors the prefetching: the workers keep the queue full, each
    drawing against whatever round is open at that moment.
    """
    coordinator = DynamicViewCoordinator(plan, participant_count=1)
    assembler = _DynamicBatchAssembler(coordinator)
    queue: list[dict] = []
    emitted: list[tuple[int, int]] = []
    for _ in range(steps):
        while len(queue) < in_flight:
            num_views, _, round_id = coordinator.acquire_round()
            queue.append(make_example(num_views, round_id))
        batch = assembler.offer(queue.pop(0))
        if batch is not None:
            batch_size, num_views = batch["context"]["image"].shape[:2]
            emitted.append((num_views, batch_size))
    return emitted


class DynamicViewPlanTest(unittest.TestCase):
    def test_pairs_are_the_divisors(self) -> None:
        self.assertEqual(
            DynamicViewPlan(max_views=12).pairs(),
            [(2, 6), (3, 4), (4, 3), (6, 2), (12, 1)],
        )

    def test_only_the_planned_pairs_are_emitted(self) -> None:
        plan = DynamicViewPlan(max_views=12)
        emitted = drain(plan)
        self.assertEqual(set(emitted), set(plan.pairs()))

    def test_batches_do_not_carry_the_coordinator_tags(self) -> None:
        plan = DynamicViewPlan(max_views=24)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        assembler = _DynamicBatchAssembler(coordinator)
        for _ in range(2_000):
            num_views, _, round_id = coordinator.acquire_round()
            batch = assembler.offer(make_example(num_views, round_id))
            if batch is not None:
                self.assertEqual(set(batch), {"context", "scene"})
                return
        self.fail("assembler never emitted a batch")


class CoordinatorTest(unittest.TestCase):
    def test_a_round_reports_one_of_its_own_legal_pairs(self) -> None:
        plan = DynamicViewPlan(max_views=24)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        for _ in range(500):
            num_views, batch_size, _ = coordinator.acquire_round()
            self.assertIn((num_views, batch_size), plan.pairs())
            coordinator.complete_round()

    def test_an_open_round_is_stable_until_it_completes(self) -> None:
        plan = DynamicViewPlan(max_views=24)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        first = coordinator.acquire_round()
        for _ in range(20):
            self.assertEqual(coordinator.acquire_round(), first)
            self.assertEqual(coordinator.peek_round(), first)
        coordinator.complete_round()
        self.assertIsNone(coordinator.peek_round())

    def test_round_ids_advance_so_repeats_stay_distinguishable(self) -> None:
        # Two consecutive rounds may draw the same N, so N cannot identify a
        # round on its own.
        plan = DynamicViewPlan(max_views=24)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        ids = []
        for _ in range(50):
            ids.append(coordinator.acquire_round()[2])
            coordinator.complete_round()
        self.assertEqual(ids, sorted(set(ids)))


if __name__ == "__main__":
    unittest.main()
