import itertools

from torch.utils.data import Dataset, IterableDataset


class ValidationWrapper(Dataset):
    """The first ``length`` samples of an iterable dataset, cached, so that every
    validation round uses the same samples. A shorter dataset is repeated."""

    def __init__(self, dataset: IterableDataset, length: int) -> None:
        super().__init__()
        self.length = length
        self.iterator = None
        self.dataset = dataset
        self.sample_cache = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        if index not in self.sample_cache:
            if self.iterator is None:
                self.iterator = itertools.chain.from_iterable(
                    itertools.repeat(self.dataset)
                )
            self.sample_cache[index] = next(self.iterator)
        return self.sample_cache[index]
