import unittest
from types import SimpleNamespace

import torch

from src.model.camera_prediction import (
    PredictedCameras,
    compute_dvlt_camera_loss,
    dvlt_pose_encoding_to_cameras,
    normalized_to_pixel_intrinsics,
    pixel_to_normalized_intrinsics,
    resolve_cameras,
)
from src.model.encoder.backbone.backbone_dvlt import BackboneDVLT


def make_extrinsics(centers: torch.Tensor, rotation: torch.Tensor | None = None):
    extrinsics = torch.eye(4).expand(*centers.shape[:-1], 4, 4).clone()
    if rotation is not None:
        extrinsics[..., :3, :3] = rotation
    extrinsics[..., :3, 3] = centers
    return extrinsics


def make_intrinsics(batch: int, views: int) -> torch.Tensor:
    intrinsics = torch.eye(3).expand(batch, views, 3, 3).clone()
    intrinsics[..., 0, 0] = 0.8
    intrinsics[..., 1, 1] = 0.7
    intrinsics[..., 0, 2] = 0.5
    intrinsics[..., 1, 2] = 0.5
    return intrinsics


class PredictedCameraTest(unittest.TestCase):
    def test_dvlt_pose_decoding_is_c2w_and_normalizes_intrinsics(self) -> None:
        pose = torch.tensor(
            [[[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.8]]]
        )

        cameras = dvlt_pose_encoding_to_cameras(pose, (100, 200))

        torch.testing.assert_close(
            cameras.extrinsics[0, 0, :3, 3],
            torch.tensor([1.0, 2.0, 3.0]),
        )
        torch.testing.assert_close(
            cameras.extrinsics[0, 0, :3, :3],
            torch.eye(3),
        )
        self.assertAlmostEqual(cameras.intrinsics[0, 0, 0, 2].item(), 0.5)
        self.assertAlmostEqual(cameras.intrinsics[0, 0, 1, 2].item(), 0.5)

    def test_normalized_pixel_intrinsics_round_trip(self) -> None:
        intrinsics = make_intrinsics(2, 3)
        pixel_intrinsics = normalized_to_pixel_intrinsics(
            intrinsics,
            (180, 320),
        )

        restored = pixel_to_normalized_intrinsics(
            pixel_intrinsics,
            (180, 320),
        )

        torch.testing.assert_close(restored, intrinsics)

    def test_nearest_all_context_alignment_recovers_similarity(self) -> None:
        gt_context_centers = torch.tensor(
            [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]]
        )
        gt_target_centers = torch.tensor([[[0.5, 0.5, 0.0], [1.8, 0.2, 0.0]]])
        quarter_turn = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        translation = torch.tensor([4.0, -2.0, 1.0])
        pred_context_centers = (
            3.0 * torch.einsum("ij,bvj->bvi", quarter_turn, gt_context_centers)
            + translation
        )
        expected_target_centers = (
            3.0 * torch.einsum("ij,bvj->bvi", quarter_turn, gt_target_centers)
            + translation
        )
        pred_rotations = quarter_turn.expand(1, 3, 3, 3)
        predicted = PredictedCameras(
            torch.zeros(1, 3, 9),
            make_extrinsics(pred_context_centers, pred_rotations),
            make_intrinsics(1, 3),
        )
        batch = {
            "context": {
                "extrinsics": make_extrinsics(gt_context_centers),
                "intrinsics": make_intrinsics(1, 3),
                "near": torch.ones(1, 3),
                "far": torch.full((1, 3), 10.0),
            },
            "target": {
                "extrinsics": make_extrinsics(gt_target_centers),
                "intrinsics": make_intrinsics(1, 2),
                "near": torch.ones(1, 2),
                "far": torch.full((1, 2), 10.0),
            },
        }

        resolved = resolve_cameras(batch, predicted)

        torch.testing.assert_close(
            resolved.target_extrinsics[..., :3, 3],
            expected_target_centers,
        )
        torch.testing.assert_close(
            resolved.target_extrinsics[..., :3, :3],
            quarter_turn.expand(1, 2, 3, 3),
        )

    def test_two_view_alignment_uses_predicted_baseline_scale(self) -> None:
        gt_context_centers = torch.tensor(
            [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]
        )
        predicted = PredictedCameras(
            torch.zeros(1, 2, 9),
            make_extrinsics(gt_context_centers * 0.5),
            make_intrinsics(1, 2),
        )
        batch = {
            "context": {
                "extrinsics": make_extrinsics(gt_context_centers),
                "intrinsics": make_intrinsics(1, 2),
                "near": torch.ones(1, 2),
                "far": torch.full((1, 2), 10.0),
            },
            "target": {
                "extrinsics": make_extrinsics(
                    torch.tensor([[[1.0, 0.0, 0.0]]])
                ),
                "intrinsics": make_intrinsics(1, 1),
                "near": torch.ones(1, 1),
                "far": torch.full((1, 1), 10.0),
            },
        }

        resolved = resolve_cameras(batch, predicted)

        torch.testing.assert_close(
            resolved.target_extrinsics[..., :3, 3],
            torch.tensor([[[0.5, 0.0, 0.0]]]),
        )
        torch.testing.assert_close(resolved.target_near, torch.tensor([[0.5]]))
        torch.testing.assert_close(resolved.context_far, torch.full((1, 2), 5.0))

    def test_f4_scaled_gt_has_zero_dvlt_camera_loss(self) -> None:
        from dvlt.model_components.pose_encoding import extri_intri_to_pose_enc

        gt_centers = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        pred_centers = gt_centers * 3.0
        intrinsics = make_intrinsics(1, 2)
        pixel_intrinsics = intrinsics.clone()
        pixel_intrinsics[..., 0, :] *= 200
        pixel_intrinsics[..., 1, :] *= 100
        pred_extrinsics = make_extrinsics(pred_centers)
        pose = extri_intri_to_pose_enc(
            pred_extrinsics[..., :3, :4],
            pixel_intrinsics,
            (100, 200),
        )
        predicted = PredictedCameras(pose, pred_extrinsics, intrinsics)

        loss, metrics = compute_dvlt_camera_loss(
            predicted,
            make_extrinsics(gt_centers),
            intrinsics,
            (100, 200),
        )

        torch.testing.assert_close(loss, torch.zeros_like(loss))
        torch.testing.assert_close(metrics["baseline_scale"], torch.tensor(3.0))

    def test_degenerate_context_baseline_is_rejected(self) -> None:
        centers = torch.zeros(1, 2, 3)
        predicted = PredictedCameras(
            torch.zeros(1, 2, 9),
            make_extrinsics(centers),
            make_intrinsics(1, 2),
        )
        batch = {
            "context": {
                "extrinsics": make_extrinsics(centers),
                "intrinsics": make_intrinsics(1, 2),
                "near": torch.ones(1, 2),
                "far": torch.full((1, 2), 10.0),
            },
            "target": {
                "extrinsics": make_extrinsics(torch.zeros(1, 1, 3)),
                "intrinsics": make_intrinsics(1, 1),
                "near": torch.ones(1, 1),
                "far": torch.full((1, 1), 10.0),
            },
        }

        with self.assertRaisesRegex(ValueError, "non-degenerate"):
            resolve_cameras(batch, predicted)

    def test_degenerate_predicted_baseline_is_rejected(self) -> None:
        gt_centers = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
        )
        predicted = PredictedCameras(
            torch.zeros(1, 2, 9),
            make_extrinsics(torch.zeros_like(gt_centers)),
            make_intrinsics(1, 2),
        )
        batch = {
            "context": {
                "extrinsics": make_extrinsics(gt_centers),
                "intrinsics": make_intrinsics(1, 2),
                "near": torch.ones(1, 2),
                "far": torch.full((1, 2), 10.0),
            },
            "target": {
                "extrinsics": make_extrinsics(
                    torch.tensor([[[0.5, 0.0, 0.0]]])
                ),
                "intrinsics": make_intrinsics(1, 1),
                "near": torch.ones(1, 1),
                "far": torch.full((1, 1), 10.0),
            },
        }

        with self.assertRaisesRegex(ValueError, "predicted context baseline"):
            resolve_cameras(batch, predicted)

    def test_missing_dvlt_camera_head_is_rejected(self) -> None:
        backbone = object.__new__(BackboneDVLT)
        backbone.model = SimpleNamespace(ray_decoder=object())

        with self.assertRaisesRegex(ValueError, "DVLT camera head"):
            backbone._drop_unused_decoder_heads()


if __name__ == "__main__":
    unittest.main()
