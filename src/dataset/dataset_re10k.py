from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset

from ..geometry.projection import get_fov
from ..misc.cam_utils import camera_normalization
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .stream_position import (
    STREAM_POSITION_KEY,
    StreamPosition,
    iter_chunk_stream,
    stream_seed,
)
from .types import Stage, UnbatchedExample
from .view_sampler import ViewSampler, ViewSamplerCfg


@dataclass
class DatasetRE10kCfg:
    name: str
    roots: list[Path]
    view_sampler: ViewSamplerCfg
    original_image_shape: list[int]
    # The images are rescaled and cropped to this shape. The context images are then
    # resized to context_upscale_shape, the input size of the backbone, which leaves
    # the normalized intrinsics unchanged.
    input_image_shape: list[int]
    context_upscale_shape: list[int]
    # Scenes outside these bounds are skipped.
    baseline_min: float
    baseline_max: float
    max_fov: float
    # Dynamic-view training (see dynamic_view_plan.py).
    max_context_views_per_gpu: int
    # The fixed (scene, context, target) tuples to validate on, and the context view
    # counts to validate at (None = view_sampler.num_context_views).
    validation_index_path: Path
    validation_context_view_counts: list[int] | None = None


@dataclass
class DatasetRE10kCfgWrapper:
    re10k: DatasetRE10kCfg


class DatasetRE10k(IterableDataset):
    cfg: DatasetRE10kCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 100.0

    def __init__(
        self,
        cfg: DatasetRE10kCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()

        # Resumable training stream (see stream_position.py), filled in by
        # DataModule before the workers start.
        self.stream_seed: int = 0
        self.stream_rank: int = 0
        self.resume_positions: dict[int, StreamPosition] = {}
        self._next_pass_index: dict[int, int] = {}
        # Draws the context view count N of each training step; also set by
        # DataModule.
        self.dynamic_view_coordinator = None

        # Collect chunks.
        self.chunks = self.collect_chunks()

    def collect_chunks(self) -> list[Path]:
        chunks = []
        for root in self.cfg.roots:
            root = root / self.data_stage
            root_chunks = sorted(
                [path for path in root.iterdir() if path.suffix == ".torch"]
            )
            chunks.extend(root_chunks)
        return chunks

    def load_chunk(self, path: Path) -> list:
        return torch.load(path)

    def _iter_resumable_stream(self):
        """Yield (raw example, StreamPosition) for this worker's next pass.

        After a resume, the first pass continues right after the last example
        the checkpointed weights were trained on.
        """
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        resume = self.resume_positions.pop(worker_id, None)
        if resume is not None:
            pass_index = resume.pass_index
        else:
            pass_index = self._next_pass_index.get(worker_id, 0)
        self._next_pass_index[worker_id] = pass_index + 1
        seed = stream_seed(
            self.stream_seed, self.stream_rank, self.cfg.name, worker_id, pass_index
        )
        if resume is not None:
            print(
                f"[{self.cfg.name} rank {self.stream_rank} worker {worker_id}] "
                f"resuming pass {pass_index} after chunk {resume.chunk_index}, "
                f"example {resume.example_index} of {len(self.chunks)} chunks",
                flush=True,
            )
        yield from iter_chunk_stream(
            self.chunks, seed, self.cfg.name, worker_id, pass_index, start=resume,
            load=self.load_chunk,
        )

    def _iter_ordered(self):
        """Yield (raw example, None) in the stored order, for validation and testing.
        The workers alternate chunks."""
        worker_info = torch.utils.data.get_worker_info()
        chunks = self.chunks
        if worker_info is not None:
            chunks = chunks[worker_info.id :: worker_info.num_workers]
        for path in chunks:
            for example in self.load_chunk(path):
                yield example, None

    def __iter__(self):
        is_training = self.stage == "train"
        stream = self._iter_resumable_stream() if is_training else self._iter_ordered()
        for raw, stream_position in stream:
            if is_training:
                # Shared by all workers, so that the examples of a batch agree on N.
                num_views, _, round_id = self.dynamic_view_coordinator.acquire_round()
                # As many target views as context views, as in F4Splat.
                self.view_sampler.cfg.num_context_views = num_views
                self.view_sampler.cfg.num_target_views = num_views

            example = self.convert_example(raw)
            if example is None:
                continue
            if is_training:
                # The batcher removes these keys again.
                example["num_context_views"] = num_views
                example["dynamic_round_id"] = round_id
                example[STREAM_POSITION_KEY] = stream_position.as_tensor()
            yield example

    def convert_example(self, raw: dict) -> UnbatchedExample | None:
        """Sample the views of a stored scene and load them. None if the scene is
        unusable."""
        extrinsics, intrinsics = self.convert_poses(raw["cameras"])
        scene = raw["key"]
        try:
            context_indices, target_indices = self.view_sampler.sample(
                scene, extrinsics.shape[0]
            )
        except ValueError:
            # Not enough frames, or not part of the evaluation index.
            return None
        if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
            return None

        try:
            context_images, target_images = (
                self.convert_images([raw["images"][i] for i in indices.tolist()])
                for indices in (context_indices, target_indices)
            )
        except IndexError:
            return None
        except OSError:
            print(f"Skipped bad example {scene}.")
            return None
        expected_shape = (3, *self.cfg.original_image_shape)
        if (
            context_images.shape[1:] != expected_shape
            or target_images.shape[1:] != expected_shape
        ):
            print(
                f"Skipped bad example {scene}. Context shape was "
                f"{context_images.shape} and target shape was {target_images.shape}."
            )
            return None

        # Scale the world so that the first and last context views are 1 apart.
        centers = extrinsics[context_indices, :3, 3]
        scale = (centers[0] - centers[-1]).norm()
        if scale < self.cfg.baseline_min or scale > self.cfg.baseline_max:
            print(f"Skipped {scene} because of baseline out of range: {scale:.6f}")
            return None
        extrinsics[:, :3, 3] /= scale
        # Express all poses relative to the first context view.
        extrinsics = camera_normalization(extrinsics[context_indices][:1], extrinsics)

        def make_views(indices: Tensor, images: Tensor) -> dict:
            return {
                "extrinsics": extrinsics[indices],
                "intrinsics": intrinsics[indices],
                "image": images,
                "near": self.get_bound("near", len(indices)) / scale,
                "far": self.get_bound("far", len(indices)) / scale,
                "index": indices,
            }

        example = {
            "context": make_views(context_indices, context_images),
            "target": make_views(target_indices, target_images),
            "scene": scene,
        }
        if self.stage == "train":
            example = apply_augmentation_shim(example)
        example = apply_crop_shim(example, tuple(self.cfg.input_image_shape))
        example["context"]["image"] = F.interpolate(
            example["context"]["image"],
            size=tuple(self.cfg.context_upscale_shape),
            mode="bilinear",
            align_corners=False,
        )
        return example

    def convert_poses(
        self,
        poses: Float[Tensor, "batch 18"],
    ) -> tuple[
        Float[Tensor, "batch 4 4"],  # extrinsics
        Float[Tensor, "batch 3 3"],  # intrinsics
    ]:
        b, _ = poses.shape

        # Convert the intrinsics to a 3x3 normalized K matrix.
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy

        # The stored extrinsics are a 4x4 OpenCV-style W2C matrix; the batch
        # carries its inverse (camera-to-world).
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intrinsics

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
    ) -> Float[Tensor, "batch 3 height width"]:
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        return "test" if self.stage == "val" else self.stage

    @property
    def num_validation_samples(self) -> int:
        """Validation uses every entry of its index."""
        return len(self.view_sampler.index)
