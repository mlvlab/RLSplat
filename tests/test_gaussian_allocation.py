import unittest

import torch

from src.model.gaussian_allocation.allocation import (
    multinomial_allocation,
    random_allocation,
    systematic_allocation,
)
from src.model.gaussian_allocation.budgets import sample_training_budgets
from src.model.gaussian_allocation.policy_head import (
    compute_policy_logits,
    make_policy_budget_film,
    make_policy_head,
)
from src.model.gaussian_allocation.rollouts import (
    deterministic_fraction_at,
    sample_rollouts,
)


class AllocationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.budgets = torch.tensor([1, 700, 5000, 65536])
        self.probs = (3 * torch.randn(4, 648)).softmax(-1)

    def test_every_allocation_spends_exactly_the_budget(self) -> None:
        for counts in (
            systematic_allocation(self.probs, self.budgets),
            multinomial_allocation(self.probs, self.budgets),
            random_allocation(self.budgets, 648),
        ):
            self.assertEqual(counts.shape, (4, 648))
            self.assertTrue(torch.equal(counts.sum(-1), self.budgets))
            self.assertTrue((counts >= 0).all())

    def test_systematic_counts_are_the_floor_or_ceil_of_the_share(self) -> None:
        counts = systematic_allocation(self.probs, self.budgets)
        share = self.probs.double() * self.budgets[:, None]
        self.assertTrue(((counts - share).abs() < 1 + 1e-3).all())

    def test_systematic_allocation_of_a_uniform_policy_is_even(self) -> None:
        counts = systematic_allocation(torch.full((1, 8), 1 / 8), torch.tensor([4]))
        self.assertEqual(counts.tolist(), [[0, 1, 0, 1, 0, 1, 0, 1]])

    def test_multinomial_mean_is_the_share(self) -> None:
        probs = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
        counts = multinomial_allocation(
            probs.repeat(500, 1), torch.full((500,), 200)
        ).float()
        torch.testing.assert_close(counts.mean(0), 200 * probs[0], atol=2.0, rtol=0)

    def test_zero_budget_gives_an_empty_allocation(self) -> None:
        zeros = torch.zeros(4, dtype=torch.long)
        self.assertEqual(int(multinomial_allocation(self.probs, zeros).sum()), 0)
        self.assertEqual(int(systematic_allocation(self.probs, zeros).sum()), 0)


class TrainingBudgetTest(unittest.TestCase):
    def test_budgets_stay_in_range_and_below_the_step_cap(self) -> None:
        torch.manual_seed(0)
        for batch, views in ((12, 2), (3, 8), (1, 24)):
            maximum = 16384 * views
            for _ in range(200):
                budgets = sample_training_budgets(batch, 2048, maximum, 200000, 1.0, 4.0)
                self.assertEqual(budgets.shape, (batch,))
                self.assertGreaterEqual(int(budgets.min()), 2048)
                self.assertLessEqual(int(budgets.max()), maximum)
                self.assertLessEqual(int(budgets.sum()), 200000)

    def test_cap_below_the_minimum_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "step budget"):
            sample_training_budgets(4, 2048, 32768, 4096, 1.0, 4.0)


class PolicyHeadTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = make_policy_head(16, 8)
        self.film = make_policy_budget_film(16, 8)
        self.tokens = torch.randn(2, 10, 16)

    def test_initial_policy_is_uniform(self) -> None:
        logits = compute_policy_logits(
            self.head, self.film, self.tokens, torch.tensor([5, 80])
        )
        torch.testing.assert_close(logits, torch.zeros(2, 10))

    def test_policy_depends_on_the_budget(self) -> None:
        for module in (self.head, self.film):
            torch.nn.init.normal_(module[-1].weight)
        few, many = (
            compute_policy_logits(
                self.head, self.film, self.tokens, torch.tensor([budget] * 2)
            )
            for budget in (5, 80)
        )
        self.assertFalse(torch.allclose(few, many))


class RolloutTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.logits = torch.randn(2, 100, requires_grad=True)
        self.budgets = torch.tensor([300, 1000])

    def test_rollouts_spend_exactly_the_budget(self) -> None:
        for fraction in (0.0, 0.5, 0.9, 1.0):
            rollouts = sample_rollouts(self.logits, self.budgets, 5, 1.0, fraction)
            self.assertEqual(rollouts.counts.shape, (5, 2, 100))
            self.assertTrue((rollouts.counts.sum(-1) == self.budgets).all())
            self.assertTrue((rollouts.sampled_counts <= rollouts.counts).all())

    def test_deterministic_part_is_shared_by_the_group(self) -> None:
        rollouts = sample_rollouts(self.logits, self.budgets, 5, 1.0, 0.5)
        shared = rollouts.counts - rollouts.sampled_counts
        self.assertTrue((shared == shared[:1]).all())
        self.assertGreater(int(shared.sum()), 0)
        # An anchor is either deterministic or sampled.
        self.assertEqual(int((shared * rollouts.sampled_counts).sum()), 0)

    def test_fraction_zero_samples_everything_from_the_proposal(self) -> None:
        rollouts = sample_rollouts(self.logits, self.budgets, 5, 2.0, 0.0)
        self.assertTrue(torch.equal(rollouts.counts, rollouts.sampled_counts))
        torch.testing.assert_close(rollouts.log_p, self.logits.log_softmax(-1))
        torch.testing.assert_close(rollouts.log_q, (self.logits / 2).log_softmax(-1))
        self.assertTrue(rollouts.log_p.requires_grad)
        self.assertFalse(rollouts.log_q.requires_grad)

    def test_deterministic_fraction_rises_from_zero(self) -> None:
        values = [deterministic_fraction_at(step, 100, 0.9) for step in (0, 50, 100, 200)]
        for value, expected in zip(values, (0.0, 0.45, 0.9, 0.9)):
            self.assertAlmostEqual(value, expected)


if __name__ == "__main__":
    unittest.main()
