import math
import unittest

import torch

from src.model.model_wrapper import ModelWrapper


class _Guarded(torch.nn.Module):
    """Just enough of ModelWrapper for configure_gradient_clipping."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
        self.global_step = 7
        self.logged = {}
        self._skip_optimizer_step = False

    def log(self, name, value, *args, **kwargs):
        self.logged[name] = float(value)

    _log_train = ModelWrapper._log_train
    configure_gradient_clipping = ModelWrapper.configure_gradient_clipping

    def backward_once(self):
        self.lin(torch.randn(2, 3)).sum().backward()


class GradientClippingHookTest(unittest.TestCase):
    def test_finite_gradients_are_clipped_and_logged(self):
        m = _Guarded()
        m.backward_once()
        raw = torch.stack([p.grad.norm() for p in m.parameters()]).norm()
        m.configure_gradient_clipping(None, gradient_clip_val=0.1, gradient_clip_algorithm="norm")
        self.assertAlmostEqual(m.logged["train/grad_norm"], float(raw), places=5)
        clipped = torch.stack([p.grad.norm() for p in m.parameters()]).norm()
        self.assertLessEqual(float(clipped), 0.1 + 1e-6)
        self.assertFalse(m._skip_optimizer_step)
        self.assertNotIn("train/optimizer_step_skipped", m.logged)

    def test_nan_gradient_drops_every_gradient(self):
        m = _Guarded()
        m.backward_once()
        m.lin[1].weight.grad[0, 0] = float("nan")
        m.configure_gradient_clipping(None, gradient_clip_val=0.5)
        self.assertTrue(math.isnan(m.logged["train/grad_norm"]))
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertEqual(m.logged["train/optimizer_step_skipped"], 1.0)

    def test_skip_flag_makes_the_optimizer_step_a_true_noop(self):
        m = _Guarded()
        m.backward_once()
        optimizer = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.5)
        before = [p.detach().clone() for p in m.parameters()]
        m._skip_optimizer_step = True
        m.configure_gradient_clipping(optimizer, gradient_clip_val=0.5)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertFalse(m._skip_optimizer_step)
        self.assertEqual(m.logged["train/optimizer_step_skipped"], 1.0)
        optimizer.step()
        # Neither the update nor the decoupled weight decay touched anything,
        # and no moment buffers were created.
        for b, p in zip(before, m.parameters()):
            self.assertTrue(torch.equal(b, p))
        self.assertEqual(len(optimizer.state), 0)


if __name__ == "__main__":
    unittest.main()
