import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset.data_module import (
    DataLoaderCfg,
    DataLoaderStageCfg,
    DataModule,
    DynamicViewCoordinator,
    DynamicContextViewBatcher,
)
from src.dataset.dataset_re10k import DatasetRE10k
from src.dataset.dynamic_view_plan import DynamicViewPlan
from src.dataset.stream_position import (
    STREAM_POSITION_KEY,
    StreamPosition,
    StreamPositionTracker,
    iter_chunk_stream,
    stream_seed,
)


def _fake_chunks(sizes: list[int]) -> tuple[list[Path], dict[Path, list[str]]]:
    """Chunk "files" as paths into a dict, so no I/O is needed."""
    paths = [Path(f"/fake/chunk_{index:03d}.torch") for index in range(len(sizes))]
    contents = {
        path: [f"c{index}e{example}" for example in range(size)]
        for index, (path, size) in enumerate(zip(paths, sizes))
    }
    return paths, contents


class ChunkStreamTest(unittest.TestCase):
    SIZES = [5, 3, 7, 4, 6]

    def _walk(self, start=None, loads=None):
        paths, contents = _fake_chunks(self.SIZES)

        def load(path):
            if loads is not None:
                loads.append(path)
            return contents[path]

        return list(
            iter_chunk_stream(
                paths, seed=99, source="re10k", worker=1, pass_index=0,
                start=start, load=load,
            )
        )

    def test_covers_every_example_once_and_is_deterministic(self):
        first = self._walk()
        second = self._walk()
        self.assertEqual(first, second)
        keys = [example for example, _ in first]
        self.assertEqual(len(keys), sum(self.SIZES))
        self.assertEqual(len(set(keys)), sum(self.SIZES))
        # Actually shuffled, not the on-disk order.
        self.assertNotEqual(keys, sorted(keys))

    def test_resume_continues_exactly_after_the_position(self):
        full = self._walk()
        for cut in (0, 4, 11, len(full) - 2, len(full) - 1):
            _, position = full[cut]
            loads = []
            rest = self._walk(start=position, loads=loads)
            self.assertEqual(rest, full[cut + 1 :], f"cut at {cut}")
            # Chunks before the position are skipped by index, never loaded.
            self.assertEqual(len(loads), len(self.SIZES) - position.chunk_index)

    def test_seed_components_change_the_order(self):
        base = stream_seed(1234, 0, "re10k", 0, 0)
        self.assertNotEqual(base, stream_seed(1234, 1, "re10k", 0, 0))
        self.assertNotEqual(base, stream_seed(1234, 0, "other", 0, 0))
        self.assertNotEqual(base, stream_seed(1234, 0, "re10k", 1, 0))
        self.assertNotEqual(base, stream_seed(1234, 0, "re10k", 0, 1))
        self.assertEqual(base, stream_seed(1234, 0, "re10k", 0, 0))

    def test_wrong_pass_is_rejected(self):
        paths, contents = _fake_chunks(self.SIZES)
        start = StreamPosition("re10k", 0, pass_index=2, chunk_index=0, example_index=0)
        with self.assertRaises(ValueError):
            list(
                iter_chunk_stream(
                    paths, 1, "re10k", 0, pass_index=0, start=start,
                    load=contents.__getitem__,
                )
            )


class TrackerTest(unittest.TestCase):
    def test_commit_lags_prefetched_batches(self):
        tracker = StreamPositionTracker()
        # Batch 1: examples 0, 1 of worker 0; batch 2: example 2.
        tracker.record(StreamPosition("re10k", 0, 0, 0, 0))
        tracker.record(StreamPosition("re10k", 0, 0, 0, 1))
        tracker.snapshot()
        tracker.record(StreamPosition("re10k", 0, 0, 0, 2))
        tracker.snapshot()
        # Lightning prefetched batch 2 but only batch 1 has started.
        tracker.commit()
        self.assertEqual(tracker.resume_positions("re10k")[0].example_index, 1)
        tracker.commit()
        self.assertEqual(tracker.resume_positions("re10k")[0].example_index, 2)
        # Nothing pending: committing again changes nothing.
        tracker.commit(5)
        self.assertEqual(tracker.resume_positions("re10k")[0].example_index, 2)

    def test_state_round_trip_keeps_streams_apart(self):
        tracker = StreamPositionTracker()
        tracker.record(StreamPosition("re10k", 0, 0, 3, 7))
        tracker.record(StreamPosition("re10k", 1, 1, 0, 2))
        tracker.record(StreamPosition("other", 0, 0, 9, 1))
        tracker.snapshot()
        tracker.commit()
        restored = StreamPositionTracker()
        restored.load_state_dict(tracker.state_dict())
        self.assertEqual(restored.committed, tracker.committed)
        self.assertEqual(
            restored.resume_positions("re10k"),
            {0: StreamPosition("re10k", 0, 0, 3, 7), 1: StreamPosition("re10k", 1, 1, 0, 2)},
        )
        self.assertEqual(
            restored.resume_positions("other"), {0: StreamPosition("other", 0, 0, 9, 1)}
        )
        # A checkpoint written before any new batch still carries them.
        restored.snapshot()
        restored.commit()
        self.assertEqual(restored.committed, tracker.committed)

    def test_record_batch_reads_collated_rows(self):
        tracker = StreamPositionTracker()
        rows = torch.stack(
            [
                StreamPosition("re10k", 0, 0, 1, 4).as_tensor(),
                StreamPosition("re10k", 2, 0, 5, 0).as_tensor(),
            ]
        )
        tracker.record_batch("re10k", rows)
        self.assertEqual(
            tracker.latest,
            {
                ("re10k", 0): StreamPosition("re10k", 0, 0, 1, 4),
                ("re10k", 2): StreamPosition("re10k", 2, 0, 5, 0),
            },
        )


class _TaggedSource:
    """Fake batch_size=1 loader whose examples carry stream positions the
    way DatasetRE10k tags them."""

    def __init__(self, name, length, coordinator):
        self.name = name
        self.length = length
        self.coordinator = coordinator
        self.passes = 0

    def __iter__(self):
        pass_index = self.passes
        self.passes += 1
        for index in range(self.length):
            num_views, _, round_id = self.coordinator.acquire_round()
            yield {
                "context": {"image": torch.zeros(1, num_views, 3, 2, 2)},
                "scene": [f"{self.name}{index}"],
                "num_context_views": torch.tensor([num_views]),
                "dynamic_round_id": torch.tensor([round_id]),
                STREAM_POSITION_KEY: StreamPosition(
                    self.name, 0, pass_index, 0, index
                ).as_tensor()[None],
            }


class BatcherTrackingTest(unittest.TestCase):
    def test_batches_are_untagged_and_positions_snapshotted_per_yield(self):
        plan = DynamicViewPlan(max_views=4)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        tracker = StreamPositionTracker()
        batcher = DynamicContextViewBatcher(
            _TaggedSource("re10k", 40, coordinator),
            coordinator,
            tracker,
            "re10k",
        )
        batches = []
        for batch in batcher:
            self.assertNotIn(STREAM_POSITION_KEY, batch)
            batches.append(batch)
            if len(batches) == 6:
                break
        self.assertEqual(len(tracker.pending), 6)
        tracker.commit()
        committed = tracker.committed
        # The first batch's snapshot only knows the streams pulled so far,
        # and each recorded position is the latest example of its stream.
        self.assertTrue(committed)
        for (source, _), position in committed.items():
            self.assertEqual(position.source, source)
        last = tracker.pending[-1]
        for key, position in committed.items():
            self.assertLessEqual(position.example_index, last[key].example_index)


class _RawStreamDataset(DatasetRE10k):
    """DatasetRE10k's resumable stream without the image pipeline, so it
    can run inside real DataLoader workers on tiny fake chunks."""

    def __iter__(self):
        for example, position in self._iter_resumable_stream():
            yield {"key": example["key"], STREAM_POSITION_KEY: position.as_tensor()}


def _make_raw_dataset(chunk_dir: Path, seed: int, rank: int, resume=None):
    dataset = _RawStreamDataset.__new__(_RawStreamDataset)
    torch.utils.data.IterableDataset.__init__(dataset)

    class _Cfg:
        name = "re10k"

    dataset.cfg = _Cfg()
    dataset.stage = "train"
    dataset.chunks = sorted(chunk_dir.glob("*.torch"))
    dataset.stream_seed = seed
    dataset.stream_rank = rank
    dataset.resume_positions = dict(resume or {})
    dataset._next_pass_index = {}
    return dataset


class DatasetWorkerStreamTest(unittest.TestCase):
    SIZES = [4, 6, 5]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        chunk_dir = Path(self.tmp.name)
        for index, size in enumerate(self.SIZES):
            torch.save(
                [{"key": f"c{index}e{e}", "images": []} for e in range(size)],
                chunk_dir / f"{index:06d}.torch",
            )
        self.chunk_dir = chunk_dir

    def tearDown(self):
        self.tmp.cleanup()

    def _pull(self, loader, count):
        out = []
        iterator = iter(loader)
        for _ in range(count):
            batch = next(iterator)
            out.append(
                (batch["key"][0], StreamPosition.from_tensor("re10k", batch[STREAM_POSITION_KEY]))
            )
        return out

    def test_workers_get_their_own_passes_and_resume_precisely(self):
        total = sum(self.SIZES)
        loader = DataLoader(
            _make_raw_dataset(self.chunk_dir, seed=7, rank=0),
            batch_size=1, num_workers=2, persistent_workers=True,
        )
        # Two full passes (2 workers x total examples each).
        full = [
            (batch["key"][0], StreamPosition.from_tensor("re10k", batch[STREAM_POSITION_KEY]))
            for _ in range(2)
            for batch in loader
        ]
        self.assertEqual(len(full), 4 * total)
        by_stream = {}
        for key, position in full:
            by_stream.setdefault((position.worker, position.pass_index), []).append(key)
        self.assertEqual(set(by_stream), {(0, 0), (1, 0), (0, 1), (1, 1)})
        for keys in by_stream.values():
            self.assertEqual(sorted(keys), sorted(f"c{c}e{e}" for c, s in enumerate(self.SIZES) for e in range(s)))
        self.assertNotEqual(by_stream[(0, 0)], by_stream[(1, 0)])
        self.assertNotEqual(by_stream[(0, 0)], by_stream[(0, 1)])

        # Pretend the run stopped after each worker consumed part of pass 0.
        cut = {}
        for key, position in full:
            if position.pass_index == 0 and position.example_index <= 4 + position.worker:
                cut[position.worker] = position
        resumed = DataLoader(
            _make_raw_dataset(self.chunk_dir, seed=7, rank=0, resume=cut),
            batch_size=1, num_workers=2, persistent_workers=True,
        )
        rest = [
            (batch["key"][0], StreamPosition.from_tensor("re10k", batch[STREAM_POSITION_KEY]))
            for _ in range(2)
            for batch in resumed
        ]
        expected = {}
        for key, position in full:
            stream = (position.worker, position.pass_index)
            start = cut[position.worker]
            if position.pass_index > 0 or (position.chunk_index, position.example_index) > (
                start.chunk_index, start.example_index
            ):
                expected.setdefault(stream, []).append(key)
        got = {}
        for key, position in rest:
            got.setdefault((position.worker, position.pass_index), []).append(key)
        self.assertEqual(got, expected)

    def test_rank_changes_the_order(self):
        a = self._pull(DataLoader(_make_raw_dataset(self.chunk_dir, 7, 0), batch_size=1), 10)
        b = self._pull(DataLoader(_make_raw_dataset(self.chunk_dir, 7, 1), batch_size=1), 10)
        self.assertNotEqual([k for k, _ in a], [k for k, _ in b])


class DataModuleStateTest(unittest.TestCase):
    def _module(self, rank, seed=1234):
        stage = DataLoaderStageCfg(num_workers=0, persistent_workers=False, seed=seed)
        return DataModule([], DataLoaderCfg(train=stage, test=stage, val=stage), global_rank=rank)

    def test_state_round_trip_is_per_rank(self):
        saver = self._module(rank=0)
        saver.stream_tracker.record(StreamPosition("re10k", 0, 0, 2, 5))
        saver.stream_tracker.record(StreamPosition("other", 3, 1, 0, 1))
        saver.stream_tracker.snapshot()
        saver.stream_tracker.commit()
        state = saver.state_dict()
        self.assertEqual(state["stream_seed"], 1234)

        loader = self._module(rank=0, seed=999)
        loader.load_state_dict(state)
        self.assertEqual(loader.stream_seed, 1234)
        self.assertEqual(
            loader.stream_tracker.resume_positions("re10k"),
            {0: StreamPosition("re10k", 0, 0, 2, 5)},
        )
        other = self._module(rank=1)
        other.load_state_dict(state)
        self.assertEqual(other.stream_tracker.committed, {})


class InfiniteStreamTest(unittest.TestCase):
    """A rank whose epoch ends before the others deadlocks DDP, so the train
    stream must roll into the next pass instead of ending."""

    def test_batcher_keeps_going_past_a_full_pass(self):
        plan = DynamicViewPlan(max_views=4)
        coordinator = DynamicViewCoordinator(plan, participant_count=1)
        tracker = StreamPositionTracker()
        source = _TaggedSource("re10k", 30, coordinator)
        batcher = DynamicContextViewBatcher(
            source, coordinator, tracker, "re10k"
        )
        pulled = 0
        for batch in batcher:
            pulled += 1
            if pulled == 60:
                break
        # 60 batches of >= 1 example each exceed one pass of the source.
        self.assertGreaterEqual(source.passes, 2)
        self.assertGreaterEqual(tracker.latest[("re10k", 0)].pass_index, 1)


if __name__ == "__main__":
    unittest.main()
