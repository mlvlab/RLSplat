import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.dataset.shims.normalize_shim import normalize_image
from src.model.encoder.backbone.backbone_dvlt import BackboneDVLT


class _StopForward(Exception):
    pass


class _CapturingDVLT:
    """Stands in for DVLTModel and records what reaches _encode_images."""

    def __init__(self) -> None:
        self.encoded = None

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        self.encoded = images
        raise _StopForward


def make_backbone(mean, std) -> BackboneDVLT:
    # Skip __init__ (it builds and downloads DVLT); register only the input
    # normalization buffers the way __init__ does.
    backbone = object.__new__(BackboneDVLT)
    nn.Module.__init__(backbone)
    backbone.cfg = SimpleNamespace(patch_size=14)
    backbone.register_buffer(
        "input_mean", torch.tensor(mean).view(1, 1, 3, 1, 1), persistent=False
    )
    backbone.register_buffer(
        "input_std", torch.tensor(std).view(1, 1, 3, 1, 1), persistent=False
    )
    backbone.model = _CapturingDVLT()
    return backbone


class DVLTInputRangeTest(unittest.TestCase):
    def test_forward_passes_unit_range_rgb_to_dvlt(self) -> None:
        # DVLT normalizes with ImageNet mean/std itself and expects [0, 1].
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        images = torch.rand(2, 3, 3, 28, 42)
        backbone = make_backbone(mean, std)
        context = {"image": normalize_image(images, mean, std)}

        with self.assertRaises(_StopForward):
            backbone(context)

        torch.testing.assert_close(backbone.model.encoded, images)

    def test_unit_range_inverts_non_default_shim(self) -> None:
        mean, std = (0.1, 0.2, 0.3), (0.4, 0.5, 0.6)
        images = torch.rand(1, 2, 3, 14, 14)
        backbone = make_backbone(mean, std)

        restored = backbone._to_unit_range(normalize_image(images, mean, std))

        torch.testing.assert_close(restored, images)

    def test_input_normalization_is_not_in_state_dict(self) -> None:
        backbone = make_backbone((0.5,) * 3, (0.5,) * 3)

        self.assertNotIn("input_mean", backbone.state_dict())
        self.assertNotIn("input_std", backbone.state_dict())


if __name__ == "__main__":
    unittest.main()
