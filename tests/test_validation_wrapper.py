import unittest

from torch.utils.data import IterableDataset

from src.dataset.data_module import DataLoaderCfg, DataLoaderStageCfg, DataModule
from src.dataset.validation_wrapper import ValidationWrapper


class _Counting(IterableDataset):
    def __iter__(self):
        yield from range(4)


class ValidationWrapperTest(unittest.TestCase):
    def test_samples_are_the_same_in_every_round(self) -> None:
        wrapper = ValidationWrapper(_Counting(), length=3)
        self.assertEqual([wrapper[i] for i in range(3)], [0, 1, 2])
        self.assertEqual([wrapper[i] for i in range(3)], [0, 1, 2])

    def test_a_shorter_dataset_is_repeated(self) -> None:
        wrapper = ValidationWrapper(_Counting(), length=6)
        self.assertEqual([wrapper[i] for i in range(6)], [0, 1, 2, 3, 0, 1])

    def test_stateful_workers_must_be_persistent(self) -> None:
        stage = DataLoaderStageCfg(num_workers=1, persistent_workers=False, seed=0)
        cfg = DataLoaderCfg(train=stage, test=stage, val=stage)
        with self.assertRaisesRegex(ValueError, "persistent_workers"):
            DataModule([], cfg)


if __name__ == "__main__":
    unittest.main()
