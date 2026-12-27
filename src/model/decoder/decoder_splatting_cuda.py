import torch
from einops import repeat
from jaxtyping import Float
from torch import Tensor

from ..types import Gaussians
from .cuda_splatting import render_cuda
from .decoder import Decoder, DecoderOutput, DecoderSplattingCUDACfg


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
    ) -> None:
        super().__init__(cfg)
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        gaussians: list[Gaussians],
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        v = extrinsics.shape[1]
        colors, depths = [], []
        for batch_idx, gaussians_b in enumerate(gaussians):
            color_b, depth_b = render_cuda(
                extrinsics[batch_idx],
                intrinsics[batch_idx],
                near[batch_idx],
                image_shape,
                repeat(self.background_color, "c -> v c", v=v),
                repeat(gaussians_b.means, "g xyz -> v g xyz", v=v),
                repeat(gaussians_b.covariances, "g i j -> v g i j", v=v),
                repeat(gaussians_b.harmonics, "g c d_sh -> v g c d_sh", v=v),
                repeat(gaussians_b.opacities, "g -> v g", v=v),
                cam_rot_delta=cam_rot_delta[batch_idx] if cam_rot_delta is not None else None,
                cam_trans_delta=cam_trans_delta[batch_idx] if cam_trans_delta is not None else None,
                low_pass_filter=self.cfg.low_pass_filter,
            )
            colors.append(color_b)
            depths.append(depth_b)
        return DecoderOutput(torch.stack(colors), torch.stack(depths))
