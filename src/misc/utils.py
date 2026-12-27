import torch

from src.visualization.color_map import apply_color_map_to_image


def inverse_normalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    mean = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    std = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    return tensor.mul(std).add(mean)


def vis_depth_map(result):
    """Color-map a depth map (log scale, near = red)."""
    far = result.view(-1)[:16_000_000].quantile(0.99).log()
    valid = result[result > 0][:16_000_000]
    near = valid.quantile(0.01).log() if valid.numel() else torch.zeros_like(far)
    result = result.log()
    result = 1 - (result - near) / (far - near)
    return apply_color_map_to_image(result, "turbo")
