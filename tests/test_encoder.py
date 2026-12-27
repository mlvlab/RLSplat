"""The encoder with a stand-in backbone."""
import unittest
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir

from src.config import load_typed_root_config
from src.model.camera_prediction import PredictedCameras
from src.model.encoder import encoder_rlsplat
from src.model.encoder.encoder_rlsplat import EncoderRLSplat
from tests.test_recipes import CONFIG_DIR


class _Backbone(torch.nn.Module):
    patch_size = 14
    d_out = 32

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.projection = torch.nn.Linear(3, self.d_out)

    def forward(self, context):
        self.calls += 1
        image = context["image"]
        b, v = image.shape[:2]
        patches = torch.nn.functional.avg_pool2d(image.flatten(0, 1), self.patch_size)
        tokens = self.projection(patches.flatten(2).transpose(1, 2)).unflatten(0, (b, v))
        cameras = PredictedCameras(
            torch.zeros(b, v, 9),
            torch.eye(4).repeat(b, v, 1, 1),
            torch.eye(3).repeat(b, v, 1, 1),
        )
        return tokens, cameras


def make_encoder(mode: str) -> EncoderRLSplat:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = load_typed_root_config(
            compose(
                "main",
                overrides=[
                    "+training=rlsplat_gspo",
                    f"model.encoder.gaussian_allocation_mode={mode}",
                    "model.encoder.min_gaussian_budget=50",
                    "model.encoder.max_gaussian_budget_per_view=100",
                ],
            )
        )
    with patch.object(encoder_rlsplat, "get_backbone", lambda *_, **__: _Backbone()):
        return EncoderRLSplat(cfg.model.encoder)


class EncoderTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.context = {"image": torch.randn(2, 2, 3, 56, 56)}

    def test_inference_returns_exactly_the_budget(self) -> None:
        encoder = make_encoder("policy").eval()
        cache, aux = {}, {}
        for budget in (1, 7, 333):
            gaussians, _ = encoder(
                self.context, gaussian_budget=budget, backbone_cache=cache, aux=aux
            )
            self.assertEqual([len(g.means) for g in gaussians], [budget] * 2)
        self.assertEqual(encoder.backbone.calls, 1)
        self.assertNotIn("rollouts", aux)
        with self.assertRaisesRegex(ValueError, "gaussian_budget"):
            encoder(self.context)

    def test_policy_training_provides_the_rollouts(self) -> None:
        encoder = make_encoder("policy").train()
        encoder.total_training_steps = 10
        aux = {}
        gaussians, _ = encoder(self.context, 5, aux=aux)
        budgets = aux["gaussian_counts"].sum(-1).tolist()
        self.assertEqual([len(g.means) for g in gaussians], budgets)
        self.assertAlmostEqual(aux["rollouts"].deterministic_fraction, 0.45)
        rollouts = aux["build_rollout_gaussians"](1, 4)
        self.assertEqual([len(g.means) for g in rollouts], budgets * 3)
        self.assertFalse(rollouts[0].means.requires_grad)

    def test_base_training_reaches_every_parameter(self) -> None:
        encoder = make_encoder("random").train()
        self.assertFalse(hasattr(encoder, "policy_head"))
        gaussians, _ = encoder(self.context, aux={})
        loss = sum(
            value.square().sum()
            for g in gaussians
            for value in (g.means, g.covariances, g.harmonics, g.opacities)
        )
        loss.backward()
        missing = [n for n, p in encoder.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
