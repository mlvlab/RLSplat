from dataclasses import dataclass

from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS, normalize_tensor
from torch import Tensor

from ..misc.nn_module_tools import convert_to_buffer
from .loss import Loss


@dataclass
class LossLpipsCfg:
    weight: float


@dataclass
class LossLpipsCfgWrapper:
    lpips: LossLpipsCfg


class LossLpips(Loss[LossLpipsCfg, LossLpipsCfgWrapper]):
    lpips: LPIPS

    def __init__(self, cfg: LossLpipsCfgWrapper) -> None:
        super().__init__(cfg)

        self.lpips = LPIPS(net="vgg")
        convert_to_buffer(self.lpips, persistent=False)

    def extract_features(
        self,
        image: Float[Tensor, "batch 3 height width"],
    ) -> tuple[Tensor, ...]:
        """Normalized LPIPS features of images in [0, 1]."""
        features = self.lpips.net(self.lpips.scaling_layer(2 * image - 1))
        return tuple(normalize_tensor(feature) for feature in features)

    def compute_distance(
        self,
        prediction: Float[Tensor, "image 3 height width"],
        target_features: tuple[Tensor, ...],
        target_repeats: int = 1,
    ) -> Float[Tensor, " image"]:
        """Unweighted LPIPS of every image. The targets are repeated
        ``target_repeats`` times along the batch."""
        distance = 0
        for layer, feature, target in zip(
            self.lpips.lins, self.extract_features(prediction), target_features
        ):
            difference = feature.unflatten(0, (target_repeats, -1)) - target
            distance = distance + layer(difference.square().flatten(0, 1)).mean(
                dim=(1, 2, 3)
            )
        return distance

    def forward(
        self,
        prediction: Float[Tensor, "batch view 3 height width"],
        target: Float[Tensor, "batch view 3 height width"],
        target_features: tuple[Tensor, ...] | None = None,
    ) -> Float[Tensor, ""]:
        if target_features is None:
            target_features = self.extract_features(
                rearrange(target, "b v c h w -> (b v) c h w")
            )
        distance = self.compute_distance(
            rearrange(prediction, "b v c h w -> (b v) c h w"), target_features
        )
        return self.cfg.weight * distance.mean()
