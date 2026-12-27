import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir

from src.config import load_typed_root_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def load(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return load_typed_root_config(compose("main", overrides=list(overrides)))


class RecipeTest(unittest.TestCase):
    """The two training stages carry the settings reported in the paper."""

    def test_base_training(self) -> None:
        cfg = load("+training=rlsplat_base")
        encoder = cfg.model.encoder
        self.assertEqual(cfg.mode, "train")
        self.assertEqual(encoder.gaussian_allocation_mode, "random")
        self.assertEqual(cfg.trainer.max_steps, 40000)
        self.assertEqual(cfg.trainer.accumulate_grad_batches, 2)
        self.assertEqual((cfg.optimizer.lr, cfg.optimizer.warm_up_steps), (1e-4, 1000))
        self.assertEqual(cfg.train.policy_loss_weight, 0.0)

    def test_policy_training(self) -> None:
        cfg = load("+training=rlsplat_gspo")
        encoder = cfg.model.encoder
        self.assertEqual(encoder.gaussian_allocation_mode, "policy")
        self.assertEqual(encoder.rollout_group_size, 5)
        self.assertEqual(encoder.rollout_temperature, 1.0)
        self.assertEqual(encoder.rollout_deterministic_fraction_max, 0.9)
        self.assertEqual(cfg.train.policy_clip_eps, 0.2)
        self.assertEqual(cfg.trainer.max_steps, 5000)
        self.assertEqual((cfg.optimizer.lr, cfg.optimizer.warm_up_steps), (1e-5, 125))
        self.assertEqual(cfg.optimizer.policy_head_lr_multiplier, 30.0)
        self.assertEqual(cfg.train.policy_loss_weight, 1.0)

    def test_stages_share_budgets_views_and_geometry_losses(self) -> None:
        for recipe in ("rlsplat_base", "rlsplat_gspo"):
            cfg = load(f"+training={recipe}")
            encoder = cfg.model.encoder
            self.assertEqual(encoder.min_gaussian_budget, 2048)
            self.assertEqual(encoder.max_gaussian_budget_per_view, 16384)
            self.assertEqual(encoder.max_gaussian_budget_per_step, 200000)
            self.assertEqual(cfg.dataset[0].re10k.max_context_views_per_gpu, 24)
            weights = {}
            for wrapper in cfg.loss:
                ((name, loss),) = vars(wrapper).items()
                weights[name] = loss.weight
            expected = {"mse": 1.0, "lpips": 0.05, "projection": 0.1, "voronoi": 0.25}
            if recipe == "rlsplat_base":
                expected["offset"] = 0.01
            self.assertEqual(weights, expected)

    def test_evaluation(self) -> None:
        for dataset in ("re10k", "acid"):
            cfg = load(f"+evaluation={dataset}")
            self.assertEqual(cfg.mode, "test")
            self.assertTrue(cfg.test.align_pose)
            self.assertEqual(cfg.dataset[0].re10k.view_sampler.name, "evaluation")
            self.assertEqual(cfg.dataset[0].re10k.context_upscale_shape, [504, 504])


if __name__ == "__main__":
    unittest.main()
