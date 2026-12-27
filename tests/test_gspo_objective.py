import unittest
from types import SimpleNamespace

import torch

from src.model.decoder.decoder import DecoderOutput
from src.model.gaussian_allocation.objective import (
    compute_rollout_recon_loss,
    group_relative_advantages,
    gspo_policy_loss,
    gspo_policy_objective,
)
from src.model.gaussian_allocation.rollouts import sample_rollouts


class GSPOObjectiveTest(unittest.TestCase):
    def test_ratio_is_the_length_normalized_sequence_ratio(self) -> None:
        log_p = torch.tensor([[0.5, 0.5]]).log()
        log_q = torch.tensor([[0.25, 0.75]]).log()
        counts = torch.tensor([[[3.0, 1.0]]])
        _, ratio = gspo_policy_objective(log_p, log_q, counts, torch.ones(1, 1), 0.2)
        expected = ((0.5**4) / (0.25**3 * 0.75)) ** (1 / 4)
        self.assertAlmostEqual(ratio.item(), expected, places=5)

    def test_objective_is_clipped_pessimistically(self) -> None:
        log_p = torch.tensor([[0.9, 0.1]]).log()
        log_q = torch.tensor([[0.5, 0.5]]).log()
        counts = torch.tensor([[[4.0, 0.0], [4.0, 0.0]]])
        advantages = torch.tensor([[1.0, -1.0]])
        objective, ratio = gspo_policy_objective(log_p, log_q, counts, advantages, 0.2)
        torch.testing.assert_close(ratio, torch.full((1, 2), 1.8))
        torch.testing.assert_close(objective, torch.tensor([[1.2, -1.8]]))

    def test_advantages_are_normalized_within_the_group(self) -> None:
        recon_loss = torch.tensor([[0.1, 0.2, 0.3], [5.0, 5.0, 5.0]])
        advantages = group_relative_advantages(recon_loss)
        torch.testing.assert_close(advantages.mean(-1), torch.zeros(2))
        self.assertGreater(advantages[0, 0], advantages[0, 2])
        torch.testing.assert_close(advantages[1], torch.zeros(3))

    def test_gradient_is_the_group_relative_policy_gradient(self) -> None:
        """At p = q, the gradient is -mean_c A_c (1/B) grad log pi(k_c)."""
        torch.manual_seed(0)
        logits = torch.randn(2, 20, requires_grad=True)
        budgets = torch.tensor([50, 80])
        recon_loss = torch.rand(5, 2)
        rollouts = sample_rollouts(logits, budgets, 5, 1.0, 0.0)
        loss, _ = gspo_policy_loss(rollouts, recon_loss, clip_eps=0.2)
        (gradient,) = torch.autograd.grad(loss, logits)

        advantages = group_relative_advantages(recon_loss.T).T
        log_prob = (rollouts.counts * logits.log_softmax(-1)).sum(-1) / budgets
        (expected,) = torch.autograd.grad(-(advantages * log_prob).mean(), logits)
        torch.testing.assert_close(gradient, expected)


class RolloutReconstructionLossTest(unittest.TestCase):
    def test_chunk_size_does_not_change_the_loss(self) -> None:
        torch.manual_seed(0)
        images = torch.rand(5, 2, 3, 3, 8, 8)
        cameras = SimpleNamespace(
            target_extrinsics=torch.zeros(2, 3, 4, 4),
            target_intrinsics=torch.zeros(2, 3, 3, 3),
            target_near=torch.zeros(2, 3),
        )
        target = torch.rand(2, 3, 3, 8, 8)
        mse = SimpleNamespace(name="mse", cfg=SimpleNamespace(weight=2.0))
        decoder = SimpleNamespace(
            forward=lambda gaussians, *_: DecoderOutput(torch.stack(gaussians), None)
        )

        def build(start, stop):
            return list(images[start:stop].flatten(0, 1))

        expected = 2.0 * (images - target).square().mean(dim=(2, 3, 4, 5))
        for chunk_size in (None, 1, 2, 5):
            loss = compute_rollout_recon_loss(
                decoder, build, 5, cameras, target, [mse], None, chunk_size
            )
            torch.testing.assert_close(loss, expected)


if __name__ == "__main__":
    unittest.main()
