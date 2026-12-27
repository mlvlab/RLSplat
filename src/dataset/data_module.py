import random
from dataclasses import dataclass, fields, replace
from multiprocessing import RLock

import numpy as np
import torch
from lightning.pytorch import Callback, LightningDataModule
from torch import Generator, Tensor
from torch.multiprocessing import Manager
from torch.utils.data import DataLoader

from ..misc.step_tracker import StepTracker
from . import DatasetCfgWrapper, get_datasets
from .dynamic_view_plan import DynamicViewPlan
from .stream_position import STREAM_POSITION_KEY, StreamPositionTracker
from .validation_wrapper import ValidationWrapper


@dataclass
class DataLoaderStageCfg:
    num_workers: int
    persistent_workers: bool
    seed: int


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    test: DataLoaderStageCfg
    val: DataLoaderStageCfg


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def _concat_examples(examples: list[dict]) -> dict:
    """Merge same-context-view-count single-example dicts into one batch dict.

    Each example already carries a leading batch dim of 1 (it came out of a
    batch_size=1 DataLoader), so tensors concatenate along dim 0 and
    everything else (e.g. the collated "scene" singleton list) is flattened.
    """
    merged = {}
    for key, value in examples[0].items():
        values = [example[key] for example in examples]
        if isinstance(value, dict):
            merged[key] = _concat_examples(values)
        elif isinstance(value, Tensor):
            merged[key] = torch.cat(values, dim=0)
        else:
            merged[key] = [item for sub in values for item in sub]
    return merged


def _with_context_view_count(wrapper: DatasetCfgWrapper, num_context_views: int):
    """The dataset config with another context view count. The number of target views
    stays, so the metrics of all counts are comparable."""
    (field,) = fields(type(wrapper))
    cfg = getattr(wrapper, field.name)
    view_sampler = replace(cfg.view_sampler, num_context_views=num_context_views)
    return type(wrapper)(**{field.name: replace(cfg, view_sampler=view_sampler)})


class DynamicViewCoordinator:
    """Shares the current round's (context-view count N, batch size) between
    the training dataset and its batcher, so every example of a batch has the
    same N.

    The first caller of acquire_round draws a round, everyone else sees the same
    one, and complete_round closes it once all participants have filled a batch.
    The state lives in shared memory behind a lock because the dataset runs in
    the DataLoader workers.

    Workers prefetch, so an example may come from an earlier round. It is still
    usable when its N matches.
    """

    def __init__(self, plan: DynamicViewPlan, participant_count: int) -> None:
        if participant_count < 1:
            raise ValueError("participant_count must be positive")
        self.plan = plan
        self.pairs = plan.pairs()
        self.participant_count = participant_count
        self.lock: RLock = Manager().RLock()
        # -1 is the "no round in progress" sentinel.
        self._current_n = torch.tensor(-1, dtype=torch.int64).share_memory_()
        self._current_batch = torch.tensor(-1, dtype=torch.int64).share_memory_()
        self._round_id = torch.tensor(0, dtype=torch.int64).share_memory_()
        self._completed = torch.tensor(0, dtype=torch.int64).share_memory_()

    def _draw_round(self) -> None:
        num_views, batch_size = self.pairs[
            int(torch.randint(0, len(self.pairs), size=()).item())
        ]
        self._current_n.fill_(num_views)
        self._current_batch.fill_(batch_size)
        self._round_id += 1

    def acquire_round(self) -> tuple[int, int, int]:
        """Join the open round, opening one if needed. Returns
        (num_views, batch_size, round_id)."""
        with self.lock:
            if self._current_n.item() < 0:
                self._draw_round()
            return (
                int(self._current_n.item()),
                int(self._current_batch.item()),
                int(self._round_id.item()),
            )

    def peek_round(self) -> tuple[int, int, int] | None:
        """Read the active round without starting a new one. None means no
        round is currently open (between rounds)."""
        with self.lock:
            current = int(self._current_n.item())
            if current < 0:
                return None
            return (
                current,
                int(self._current_batch.item()),
                int(self._round_id.item()),
            )

    def complete_round(self) -> None:
        with self.lock:
            self._completed += 1
            if self._completed.item() >= self.participant_count:
                self._current_n.fill_(-1)
                self._current_batch.fill_(-1)
                self._completed.fill_(0)


class _DynamicBatchAssembler:
    """Accumulates examples into one round's batch.

    Prefetched examples of a closed round are dropped when their N differs.
    """

    def __init__(self, coordinator: "DynamicViewCoordinator") -> None:
        self.coordinator = coordinator
        self._buffer: list[dict] = []
        # (num_views, batch_size, round_id) of the round this buffer is filling.
        # This assembler is the only one that closes rounds
        # (participant_count=1), so the round cannot change under it.
        self._latched: tuple[int, int, int] | None = None

    def offer(self, example: dict) -> dict | None:
        """Feed one example. Returns a finished batch, or None."""
        num_views = int(example.pop("num_context_views"))
        example.pop("dynamic_round_id")

        if self._latched is None:
            active = self.coordinator.peek_round()
            if active is None:
                # Between rounds: nothing to fill yet.
                return None
            self._latched = active
        target_views, batch_size, round_id = self._latched
        if num_views == target_views:
            self._buffer.append(example)

        if len(self._buffer) < batch_size:
            return None

        # With more participants the round could have changed while the buffer
        # was filling. Checked once per batch.
        current = self.coordinator.peek_round()
        if current is not None and current != self._latched:
            raise RuntimeError(
                f"Dynamic view round changed while a batch was being "
                f"assembled: latched {self._latched}, now {current}. The "
                f"coordinator must have exactly one participant."
            )
        result = _concat_examples(self._buffer)
        self._buffer = []
        self._latched = None
        # Close the round before returning: the callers yield this batch, and
        # would only resume after a new round has opened.
        self.coordinator.complete_round()
        return result


class DynamicContextViewBatcher:
    """Groups the examples of a batch_size=1 DataLoader into batches with
    ``batch_size * num_context_views`` = the plan's context views per GPU.

    It never ends: under DDP the ranks finish a pass over the data at different
    steps, and an epoch that ends on one rank only would deadlock the others.
    """

    def __init__(
        self,
        data_loader: DataLoader,
        coordinator: DynamicViewCoordinator,
        stream_tracker: StreamPositionTracker,
        source_name: str,
    ) -> None:
        self.data_loader = data_loader
        self.coordinator = coordinator
        # Records the stream position of every example, so that a checkpoint can
        # resume the streams (see stream_position.py).
        self.stream_tracker = stream_tracker
        self.source_name = source_name

    def __iter__(self):
        assembler = _DynamicBatchAssembler(self.coordinator)
        while True:
            for example in self.data_loader:
                self.stream_tracker.record_batch(
                    self.source_name, example.pop(STREAM_POSITION_KEY)
                )
                batch = assembler.offer(example)
                if batch is not None:
                    self.stream_tracker.snapshot()
                    yield batch


class StreamPositionCallback(Callback):
    """Commits one stream-position snapshot per train dataloader each time a
    batch starts training, so the datamodule state a checkpoint stores
    describes exactly the batches the checkpointed weights have seen and
    not the ones Lightning had already prefetched."""

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        datamodule = trainer.datamodule
        if isinstance(datamodule, DataModule):
            datamodule.stream_tracker.commit(datamodule.train_loader_count)


class DataModule(LightningDataModule):
    def __init__(
        self,
        dataset_cfgs: list[DatasetCfgWrapper],
        data_loader_cfg: DataLoaderCfg,
        step_tracker: StepTracker | None = None,
        global_rank: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfgs = dataset_cfgs
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.global_rank = global_rank
        # Resumable data streams (see stream_position.py); stored in the
        # checkpoint through state_dict/load_state_dict.
        self.stream_tracker = StreamPositionTracker()
        self.train_loader_count = 1
        self.stream_seed = data_loader_cfg.train.seed
        for name in ("train", "val"):
            # Their workers hold state: the stream position and the cached samples.
            loader_cfg = getattr(data_loader_cfg, name)
            if loader_cfg.num_workers > 0 and not loader_cfg.persistent_workers:
                raise ValueError(f"data_loader.{name} needs persistent_workers=true")

    def _make_loader(self, dataset, loader_cfg: DataLoaderStageCfg) -> DataLoader:
        """One example per batch; training batches are assembled afterwards."""
        return DataLoader(
            dataset,
            batch_size=1,
            num_workers=loader_cfg.num_workers,
            generator=Generator().manual_seed(loader_cfg.seed + self.global_rank),
            worker_init_fn=worker_init_fn,
            persistent_workers=(
                loader_cfg.num_workers > 0 and loader_cfg.persistent_workers
            ),
        )

    def train_dataloader(self):
        datasets = get_datasets(self.dataset_cfgs, "train", self.step_tracker)
        print(
            f"[rank {self.global_rank}] train data streams: seed {self.stream_seed}; "
            f"{self.stream_tracker.describe()}",
            flush=True,
        )
        data_loaders = []
        for dataset in datasets:
            # Everything has to be attached before the workers start, since they copy
            # the dataset object.
            coordinator = DynamicViewCoordinator(
                DynamicViewPlan(dataset.cfg.max_context_views_per_gpu),
                participant_count=1,
            )
            dataset.dynamic_view_coordinator = coordinator
            dataset.stream_seed = self.stream_seed
            dataset.stream_rank = self.global_rank
            dataset.resume_positions = self.stream_tracker.resume_positions(
                dataset.cfg.name
            )
            data_loaders.append(
                DynamicContextViewBatcher(
                    self._make_loader(dataset, self.data_loader_cfg.train),
                    coordinator,
                    self.stream_tracker,
                    dataset.cfg.name,
                )
            )
        self.train_loader_count = len(data_loaders)
        return data_loaders if len(data_loaders) > 1 else data_loaders[0]

    def state_dict(self) -> dict:
        """Every rank's stream positions, gathered so the checkpoint rank 0
        writes can resume all of them. Lightning calls this on every rank
        inside Trainer.save_checkpoint, which is what makes the collective
        safe."""
        local = {
            "rank": self.global_rank,
            "tracker": self.stream_tracker.state_dict(),
        }
        gathered = [local]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            if world_size > 1:
                gathered = [None] * world_size
                torch.distributed.all_gather_object(gathered, local)
        return {
            "version": 1,
            "stream_seed": self.stream_seed,
            "ranks": {int(entry["rank"]): entry for entry in gathered},
        }

    def load_state_dict(self, state: dict) -> None:
        ranks = state.get("ranks", {})
        saved_seed = state.get("stream_seed")
        if saved_seed is not None and saved_seed != self.stream_seed:
            print(
                f"[rank {self.global_rank}] data stream seed {self.stream_seed} "
                f"replaced by the checkpoint's {saved_seed}: the saved stream "
                "positions only mean something under the seed that produced them.",
                flush=True,
            )
            self.stream_seed = int(saved_seed)
        entry = ranks.get(self.global_rank)
        if entry is None:
            if ranks:
                print(
                    f"[rank {self.global_rank}] checkpoint holds stream positions "
                    f"for ranks {sorted(ranks)} only (world size changed?); "
                    "this rank starts fresh streams.",
                    flush=True,
                )
            return
        self.stream_tracker.load_state_dict(entry["tracker"])

    def val_dataloader(self):
        # One dataloader per context view count, so that validation_step can log the
        # metrics of each count separately.
        cfgs = []
        for wrapper in self.dataset_cfgs:
            (field,) = fields(type(wrapper))
            counts = getattr(wrapper, field.name).validation_context_view_counts
            cfgs.extend(
                [_with_context_view_count(wrapper, count) for count in counts]
                if counts
                else [wrapper]
            )
        return [
            self._make_loader(
                ValidationWrapper(dataset, dataset.num_validation_samples),
                self.data_loader_cfg.val,
            )
            for dataset in get_datasets(cfgs, "val", self.step_tracker)
        ]

    def test_dataloader(self):
        return [
            self._make_loader(dataset, self.data_loader_cfg.test)
            for dataset in get_datasets(self.dataset_cfgs, "test", self.step_tracker)
        ]
