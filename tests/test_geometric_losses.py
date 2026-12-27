import unittest

import torch

from src.loss.loss_offset import LossOffset, LossOffsetCfg, LossOffsetCfgWrapper
from src.loss.loss_projection import (
    LossProjection,
    LossProjectionCfg,
    LossProjectionCfgWrapper,
)
from src.loss.loss_voronoi import LossVoronoi, LossVoronoiCfg, LossVoronoiCfgWrapper
from src.model.camera_prediction import ResolvedCameras
from src.model.types import AnchorGeometry


def make_geometry(**overrides) -> AnchorGeometry:
    """Three Gaussians: two of anchor 0 and one of anchor 1."""
    values = dict(
        centroids=torch.zeros(1, 2, 3),
        anchor_flat_idx=torch.tensor([0, 0, 1]),
        own_distances=torch.zeros(3),
        other_distances=torch.ones(3, 1),
        spacing_squared=torch.ones(3, 1),
        offsets=torch.zeros(3, 3),
        budgets=[3],
        anchor_grid=(1, 1, 2),
    )
    return AnchorGeometry(**{**values, **overrides})


def make_cameras(num_views: int = 1) -> ResolvedCameras:
    extrinsics = torch.eye(4).repeat(1, num_views, 1, 1)
    intrinsics = torch.eye(3).repeat(1, num_views, 1, 1)
    intrinsics[..., :2, 2] = 0.5
    near, far = torch.ones(1, num_views), torch.full((1, num_views), 10.0)
    return ResolvedCameras(
        extrinsics, intrinsics, near, far, extrinsics, intrinsics, near, far
    )


class VoronoiLossTest(unittest.TestCase):
    def _loss(self, **overrides) -> torch.Tensor:
        loss = LossVoronoi(LossVoronoiCfgWrapper(LossVoronoiCfg(1.0, 0.05)))
        return loss(make_geometry(**overrides), make_cameras())

    def test_zero_inside_the_own_cell(self) -> None:
        self.assertEqual(self._loss().item(), 0.0)

    def test_penalty_is_normalized_and_anchor_balanced(self) -> None:
        own = torch.tensor([1.5, 0.0, 1.5], requires_grad=True)
        values = dict(
            other_distances=torch.full((3, 1), 0.5),
            spacing_squared=torch.full((3, 1), 4.0),
        )
        loss = self._loss(own_distances=own, **values)
        # Penalties (2, 0) for anchor 0 and 2 for anchor 1, over 2 * 4 * (1 + 0.05^2).
        torch.testing.assert_close(loss, torch.tensor((1.0 + 2.0) / 2 / 8.02))
        loss.backward()
        self.assertGreater(own.grad[2], own.grad[0])
        scaled = self._loss(
            own_distances=10 * own.detach(),
            other_distances=10 * values["other_distances"],
            spacing_squared=100 * values["spacing_squared"],
        )
        torch.testing.assert_close(scaled, loss.detach())

    def test_coinciding_centroids_are_ignored(self) -> None:
        own = torch.ones(3, requires_grad=True)
        loss = self._loss(own_distances=own, spacing_squared=torch.zeros(3, 1))
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        torch.testing.assert_close(own.grad, torch.zeros(3))


class OffsetLossTest(unittest.TestCase):
    def _loss(self, offsets, spacing_squared) -> torch.Tensor:
        loss = LossOffset(LossOffsetCfgWrapper(LossOffsetCfg(1.0, 0.5)))
        return loss(
            make_geometry(offsets=offsets, spacing_squared=spacing_squared),
            make_cameras(),
        )

    def test_squared_hinge_is_scale_invariant_and_anchor_balanced(self) -> None:
        offsets = torch.zeros(3, 3)
        offsets[:, 0] = torch.tensor([2.0, 0.25, 1.0])
        spacing_squared = torch.ones(3, 2)
        # (1.5^2 + 0) / 2 for anchor 0 and 0.5^2 for anchor 1.
        expected = torch.tensor((1.125 + 0.25) / 2)
        torch.testing.assert_close(self._loss(offsets, spacing_squared), expected)
        torch.testing.assert_close(
            self._loss(10 * offsets, 100 * spacing_squared), expected
        )

    def test_coinciding_centroids_are_ignored(self) -> None:
        offsets = torch.ones(3, 3, requires_grad=True)
        loss = self._loss(offsets, torch.zeros(3, 2))
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        torch.testing.assert_close(offsets.grad, torch.zeros(3, 3))


class ProjectionLossTest(unittest.TestCase):
    def _loss(self, centroids, weight=1.0, weight_cheirality=0.0) -> torch.Tensor:
        cfg = LossProjectionCfg(weight, weight_cheirality)
        loss = LossProjection(LossProjectionCfgWrapper(cfg))
        return loss(make_geometry(centroids=centroids), make_cameras())

    def test_zero_when_the_centroids_project_onto_their_patches(self) -> None:
        # The patch centers are (0.25, 0.5) and (0.75, 0.5).
        centroids = torch.tensor([[[-0.25, 0.0, 1.0], [0.5, 0.0, 2.0]]])
        self.assertAlmostEqual(self._loss(centroids).item(), 0.0, places=5)
        centroids[0, 1, 0] = 0.9  # projects 0.2 further right
        self.assertAlmostEqual(self._loss(centroids).item(), 0.1, places=5)

    def test_points_behind_the_camera_only_get_the_cheirality_term(self) -> None:
        centroids = torch.tensor([[[-0.25, 0.0, 1.0], [0.0, 0.0, -1.0]]])
        self.assertAlmostEqual(self._loss(centroids).item(), 0.0, places=5)
        centroids.requires_grad_()
        loss = self._loss(centroids, 0.0, 1.0)
        self.assertAlmostEqual(loss.item(), 1.01 / 2, places=5)
        loss.backward()
        self.assertLess(centroids.grad[0, 1, 2].item(), 0.0)
        self.assertTrue(torch.isfinite(centroids.grad).all())


if __name__ == "__main__":
    unittest.main()
