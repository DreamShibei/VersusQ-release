"""Exercise the async queue without importing CUDA or the trainer stack."""
import ast
import pickle
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from traceback import format_exception_only
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / 'ms-swift/swift/trainers/rlhf_trainer/rollout_mixin.py'


def load_rollout():
    classes = {c.name: c for c in ast.parse(SOURCE.read_text()).body if isinstance(c, ast.ClassDef)}
    mixin = classes['RolloutTrainerMixin']
    mixin.bases = []
    mixin.body = [n for n in mixin.body if getattr(n, 'name', None) in
                  {'_fast_infer', '_prefetch', 'async_generate_rollout', '_queue'}]
    namespace = dict(globals(), DataType=list, DataLoader=list, RolloutTrainerArgumentsMixin=SimpleNamespace,
                     logger=Mock(), gather_object=lambda items: items)
    module = ast.Module(body=[classes['DataCache'], mixin], type_ignores=[])
    exec(compile(module, str(SOURCE), 'exec'), namespace)
    return namespace['DataCache'], namespace['RolloutTrainerMixin']


DataCache, RolloutTrainerMixin = load_rollout()


class AsyncRolloutTests(unittest.TestCase):

    def setUp(self):
        self.trainer = t = RolloutTrainerMixin()
        t.control = SimpleNamespace(should_evaluate=False)
        t.train_queue, t.eval_queue = Queue(), Queue()
        t.args = SimpleNamespace(sleep_level=0)
        t.state = SimpleNamespace(global_step=1)
        t.accelerator = SimpleNamespace(process_index=0, num_processes=1)
        t._last_loaded_step = 0
        t.vllm_mode, t.enable_offload, t.async_generate = 'server', False, True
        t.multi_turn_completion_length_context = nullcontext
        t.request_config = None
        t.executor = Mock()
        t._move_model_to_vllm = Mock()
        t._infer_single_or_multi_turn = Mock()

    def test_callback_uses_original_queue_and_serializes_error(self):
        t = self.trainer
        t.executor.submit.return_value = future = Future()
        t.async_generate_rollout([])
        t.control.should_evaluate = True
        error = ValueError('missing motion features')
        error.client = lambda: None
        future.set_exception(error)
        self.assertTrue(t.eval_queue.empty())
        self.assertEqual(t.train_queue.qsize(), 1)
        t.control.should_evaluate = False
        with patch.dict(t._fast_infer.__globals__, gather_object=lambda x: pickle.loads(pickle.dumps(x))):
            with self.assertRaisesRegex(RuntimeError, 'rank 0: ValueError: missing motion features'):
                t._fast_infer([])
        t._move_model_to_vllm.assert_not_called()
        t.executor.submit.assert_called_once()

    def test_remote_error_reaches_rank_without_local_outputs(self):
        t = self.trainer
        t.accelerator = SimpleNamespace(process_index=1, num_processes=2)
        t.eval_queue.put(DataCache([]))
        t.control.should_evaluate = True
        gather = Mock(side_effect=lambda items: [DataCache([], 'server failure')] + items)
        with patch.dict(t._fast_infer.__globals__, gather_object=gather):
            with self.assertRaisesRegex(RuntimeError, 'rank 0: server failure'):
                t._fast_infer([])
        gather.assert_called_once_with([DataCache([])])
        t._move_model_to_vllm.assert_not_called()
        t.executor.submit.assert_not_called()

    def test_prefetch_and_submission_failures_unblock_consumer(self):
        t = self.trainer
        t.template = SimpleNamespace(truncation_strategy='delete')
        t._preprocess_inputs = lambda inputs: inputs
        t._infer_single_or_multi_turn.side_effect = OSError('offline')
        t._prefetch([[{}]])
        self.assertEqual(t.train_queue.qsize(), 1)
        with self.assertRaisesRegex(RuntimeError, 'rank 0: OSError: offline'):
            t._fast_infer([])
        t.executor.submit.side_effect = RuntimeError('executor closed')
        t.async_generate_rollout([])
        self.assertEqual(t.train_queue.qsize(), 1)
        with self.assertRaisesRegex(RuntimeError, 'executor closed'):
            t._fast_infer([])

    def test_success_preserves_rank_slice_and_starts_next_batch(self):
        t = self.trainer
        t.accelerator = SimpleNamespace(process_index=1, num_processes=2)
        t.train_queue.put(DataCache([]))
        t._infer_single_or_multi_turn.return_value = []
        gather = Mock(side_effect=[[DataCache([1, 2, 3, 4]), DataCache([])], [5, 6]])
        with ThreadPoolExecutor(max_workers=1) as t.executor, patch.dict(
                t._fast_infer.__globals__, gather_object=gather):
            self.assertEqual(t._fast_infer([6]), [3, 4])
        t._move_model_to_vllm.assert_called_once_with(skip_async_check=True)
        t._infer_single_or_multi_turn.assert_called_once_with([5, 6], None, is_global_inputs=True)
        self.assertEqual(t.train_queue.get_nowait(), DataCache([]))

    def test_sync_mode_leaves_async_queues_alone(self):
        t = self.trainer
        t.async_generate = False
        t._infer_single_or_multi_turn.return_value = [42]
        self.assertEqual(t._fast_infer([41]), [42])
        t._infer_single_or_multi_turn.assert_called_once_with([41], None)
        t.executor.submit.assert_not_called()
