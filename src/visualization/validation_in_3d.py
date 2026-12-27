import torch
from jaxtyping import Float
from torch import Tensor

from ..model.camera_prediction import ResolvedCameras
from .drawing.cameras import draw_cameras


def render_cameras(
    cameras: ResolvedCameras, resolution: int
) -> Float[Tensor, "3 3 height width"]:
    """Draw the context (white) and target (red) cameras of the first sample."""
    num_context_views = cameras.context_extrinsics.shape[1]
    num_target_views = cameras.target_extrinsics.shape[1]
    color = cameras.context_extrinsics.new_ones(num_context_views + num_target_views, 3)
    color[num_context_views:, 1:] = 0
    return draw_cameras(
        resolution,
        torch.cat((cameras.context_extrinsics[0], cameras.target_extrinsics[0])),
        torch.cat((cameras.context_intrinsics[0], cameras.target_intrinsics[0])),
        color,
        torch.cat((cameras.context_near[0], cameras.target_near[0])),
        torch.cat((cameras.context_far[0], cameras.target_far[0])),
    )
