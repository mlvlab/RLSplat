"""Resumable positions in the training data stream.

Lightning cannot restore an IterableDataset, so a plain resume would replay the
examples a run has already trained on. Here the stream is a pure function of a
seed, and the position of each worker is stored in the checkpoint:

* ``stream_seed`` derives one seed per (base seed, rank, dataset, worker, pass).
  It fixes the chunk order of a pass and the example order in each chunk.
* ``iter_chunk_stream`` yields each example with its ``StreamPosition``. A resume
  loads only the chunk that the position points into.
* ``StreamPositionTracker`` records the positions in the main process. A position
  is committed when its batch starts training, so prefetched examples do not
  count.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch
from torch import Tensor

STREAM_POSITION_KEY = "stream_position"


@dataclass(frozen=True)
class StreamPosition:
    """Where an example sits in one worker's stream of one dataset.

    ``chunk_index`` indexes the pass's shuffled chunk order and
    ``example_index`` the shuffled example order inside that chunk; both are
    reproducible from the same seed, which is what makes them resumable.
    """

    source: str
    worker: int
    pass_index: int
    chunk_index: int
    example_index: int

    def as_tensor(self) -> Tensor:
        """The numeric part, as the dataset attaches it to an example. The
        source is implied by which loader the example came out of."""
        return torch.tensor(
            [self.worker, self.pass_index, self.chunk_index, self.example_index],
            dtype=torch.int64,
        )

    @classmethod
    def from_tensor(cls, source: str, value: Tensor) -> "StreamPosition":
        worker, pass_index, chunk_index, example_index = value.reshape(-1).tolist()
        return cls(source, int(worker), int(pass_index), int(chunk_index), int(example_index))

    @property
    def key(self) -> tuple[str, int]:
        return (self.source, self.worker)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "StreamPosition":
        return cls(
            source=str(value["source"]),
            worker=int(value["worker"]),
            pass_index=int(value["pass_index"]),
            chunk_index=int(value["chunk_index"]),
            example_index=int(value["example_index"]),
        )


def _digest_seed(*parts) -> int:
    """A stable 63-bit seed from a tuple of parts (hashlib, not hash(): the
    latter is salted per process for str)."""
    text = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") & (2**63 - 1)


def stream_seed(
    base_seed: int, rank: int, source: str, worker: int, pass_index: int
) -> int:
    """Seed of one worker's pass over one dataset on one rank."""
    return _digest_seed("stream", base_seed, rank, source, worker, pass_index)


def chunk_order(num_chunks: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(num_chunks, generator=generator).tolist()


def example_order(num_examples: int, seed: int, chunk_index: int) -> list[int]:
    generator = torch.Generator().manual_seed(_digest_seed("chunk", seed, chunk_index))
    return torch.randperm(num_examples, generator=generator).tolist()


def iter_chunk_stream(
    chunks: Sequence[Path],
    seed: int,
    source: str,
    worker: int,
    pass_index: int,
    start: StreamPosition | None = None,
    load: Callable[[Path], list] = torch.load,
) -> Iterator[tuple[object, StreamPosition]]:
    """Walk one pass of ``chunks`` in the order ``seed`` dictates.

    With ``start``, resume right after that position; earlier chunks are skipped
    without loading them.
    """
    order = chunk_order(len(chunks), seed)
    first_chunk = 0
    first_example = 0
    if start is not None:
        if start.pass_index != pass_index:
            raise ValueError(
                f"resume position {start} belongs to pass {start.pass_index}, "
                f"not the pass {pass_index} being iterated"
            )
        first_chunk = start.chunk_index
        first_example = start.example_index + 1
    for chunk_index in range(first_chunk, len(order)):
        chunk = load(chunks[order[chunk_index]])
        permutation = example_order(len(chunk), seed, chunk_index)
        begin = first_example if chunk_index == first_chunk else 0
        for example_index in range(begin, len(permutation)):
            yield (
                chunk[permutation[example_index]],
                StreamPosition(source, worker, pass_index, chunk_index, example_index),
            )


class StreamPositionTracker:
    """Main-process bookkeeping of how far every (dataset, worker) stream
    has been consumed. See the module docstring for the record / snapshot /
    commit protocol.
    """

    def __init__(self) -> None:
        # Latest position pulled from each stream, in pull order.
        self.latest: dict[tuple[str, int], StreamPosition] = {}
        # Snapshots of `latest` taken when a batch was yielded, oldest first,
        # for batches that have not started training yet.
        self.pending: deque[dict[tuple[str, int], StreamPosition]] = deque()
        # Snapshot as of the last batch that started training.
        self.committed: dict[tuple[str, int], StreamPosition] = {}

    def record(self, position: StreamPosition) -> None:
        self.latest[position.key] = position

    def record_batch(self, source: str, positions: Tensor | None) -> None:
        """Record every row of a collated ``stream_position`` tensor."""
        if positions is None:
            return
        for row in positions.reshape(-1, 4):
            self.record(StreamPosition.from_tensor(source, row))

    def snapshot(self) -> None:
        self.pending.append(dict(self.latest))

    def commit(self, count: int = 1) -> None:
        """Mark the oldest ``count`` pending batches as started."""
        for _ in range(count):
            if not self.pending:
                return
            self.committed = self.pending.popleft()

    def resume_positions(self, source: str) -> dict[int, StreamPosition]:
        """Per-worker positions of one dataset, as of the last commit."""
        return {
            position.worker: position
            for position in self.committed.values()
            if position.source == source
        }

    def state_dict(self) -> dict:
        return {
            "positions": [position.to_dict() for position in self.committed.values()]
        }

    def load_state_dict(self, state: dict) -> None:
        positions = [StreamPosition.from_dict(value) for value in state.get("positions", [])]
        self.committed = {position.key: position for position in positions}
        # A checkpoint written before the first batch after a resume must
        # still carry these positions, so they seed `latest` too.
        self.latest = dict(self.committed)
        self.pending.clear()

    def describe(self) -> str:
        if not self.committed:
            return "no stream positions (fresh streams)"
        parts = []
        for key in sorted(self.committed):
            position = self.committed[key]
            parts.append(
                f"{position.source}/w{position.worker}: pass {position.pass_index}, "
                f"chunk {position.chunk_index}, example {position.example_index}"
            )
        return "; ".join(parts)
