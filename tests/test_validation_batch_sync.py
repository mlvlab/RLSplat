import unittest
from unittest.mock import patch
from src.model.model_wrapper import ModelWrapper


class ValidationBatchSyncTest(unittest.TestCase):
    def test_sync_even_when_validation_output_is_none(self):
        with patch('src.model.model_wrapper.dist.is_available', return_value=True), \
             patch('src.model.model_wrapper.dist.is_initialized', return_value=True), \
             patch('src.model.model_wrapper.dist.barrier') as barrier:
            ModelWrapper.on_validation_batch_end(object(), None, {}, 0, 0)
            barrier.assert_called_once_with()

    def test_no_collective_without_distributed_initialization(self):
        with patch('src.model.model_wrapper.dist.is_available', return_value=True), \
             patch('src.model.model_wrapper.dist.is_initialized', return_value=False), \
             patch('src.model.model_wrapper.dist.barrier') as barrier:
            ModelWrapper.on_validation_batch_end(object(), None, {}, 0, 0)
            barrier.assert_not_called()


if __name__ == '__main__':
    unittest.main()
