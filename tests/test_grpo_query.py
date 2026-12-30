"""Check GRPO token placement without importing distributed trainer dependencies."""
import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / 'ms-swift/swift/trainers/rlhf_trainer/grpo_trainer.py'
TAG = [27, 9217, 29]
ZERO = 15


def make_trainer(rewards='margin_regression_mse', padding_free=False):
    # Run only the actual query and batching methods with a small template fixture.
    methods = {'_uses_margin_regression', '_ensure_regression_token_ids', '_encode_grpo_sample',
               '_regression_query_position', 'get_chunked_inputs'}
    cls = next(n for n in ast.parse(TRAINER.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'GRPOTrainer')
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    namespace = {'logger': logging.getLogger(__name__), 'torch': SimpleNamespace(Tensor=tuple)}
    orm = ROOT / 'ms-swift/swift/plugin/orm.py'
    match = next(n for n in ast.parse(orm.read_text()).body if getattr(n, 'name', None) == 'ends_with_answer_tag')
    exec(compile(ast.Module(body=[match, cls], type_ignores=[]), str(TRAINER), 'exec'), namespace)
    trainer = namespace['GRPOTrainer']()
    trainer.use_margin_regression = trainer._uses_margin_regression(rewards, padding_free)
    trainer.processing_class = SimpleNamespace(encode=lambda text, **kw: {'<answer>': TAG, '0': [ZERO]}[text])
    pieces = {27: '<', 366: ' <', 9217: 'answer', 29: '>', ZERO: '0'}
    trainer.processing_class.decode = lambda ids: ''.join(pieces.get(i, 'x') for i in ids)
    trainer.template = SimpleNamespace(encode=lambda data, **kw: data['encoded'].copy())
    return trainer


class QueryTests(unittest.TestCase):

    def setUp(self):
        self.tokens = [42, 51] + TAG
        self.data = {'solution': '0.2', 'encoded': {
            'input_ids': self.tokens, 'labels': [-100] + self.tokens[1:],
            'loss_scale': [0.] + [1.] * 4, 'length': 5}}

    def test_query_attended_but_not_scored(self):
        trainer = make_trainer(['format', 'margin_regression_mse'])
        row = trainer._encode_grpo_sample(self.data, return_length=True)
        self.assertEqual(row['length'], 6)
        self.assertEqual(row['input_ids'], [42, 51] + TAG + [ZERO])
        self.assertEqual(row['loss_scale'][-1], 0)
        self.assertEqual(self.data['encoded']['length'], 5)
        self.assertEqual(self.data['encoded']['input_ids'], [42, 51] + TAG)
        mask = [label != -100 for label in row['labels'][1:]]
        self.assertEqual(mask, [True] * 4 + [False])
        policy_ids = [t for t, keep in zip(row['input_ids'][1:], mask) if keep]
        self.assertEqual(policy_ids, self.tokens[1:])
        # Use the same completion window as the loss, including padding.
        for left, right in ((0, 0), (0, 2), (3, 0)):
            ids = [99] * left + row['input_ids'] + [99] * right
            window = mask + [False] * right
            offset = len(ids) - len(window)
            pos = offset + trainer._regression_query_position(ids[offset:], window)
            self.assertEqual(pos, 5 + left)
            self.assertEqual(ids[pos], ZERO)

    def test_space_merged_into_opening_tag(self):
        trainer = make_trainer()
        # The released tokenizer emits token 366 (" <") when a space precedes the tag.
        self.data['encoded']['input_ids'][-3] = 366
        self.data['encoded']['labels'][-3] = 366
        row = trainer._encode_grpo_sample(self.data)
        self.assertEqual(row['input_ids'][-4:], [366, 9217, 29, ZERO])
        mask = [label != -100 for label in row['labels']]
        self.assertEqual(trainer._regression_query_position(row['input_ids'], mask), 5)
        mask[-4] = False
        self.assertIsNone(trainer._regression_query_position(row['input_ids'], mask))

    def test_no_fallback_to_tag_or_generated_digit(self):
        trainer = make_trainer()
        trainer._ensure_regression_token_ids()
        self.assertIsNone(trainer._regression_query_position(TAG, [True] * 3))
        self.assertIsNone(trainer._regression_query_position(TAG + [ZERO], [True] * 4))
        self.assertIsNone(trainer._regression_query_position(TAG + [ZERO], [False, True, True, False]))

    def test_malformed_completion_is_not_rewritten(self):
        trainer = make_trainer()
        row = self.data['encoded']
        row['input_ids'] += [44]
        row['labels'] += [44]
        actual = trainer._encode_grpo_sample(self.data)
        self.assertEqual(actual['input_ids'][-1], 44)
        self.assertIsNone(trainer._regression_query_position(actual['input_ids'], [True] * 5))

    def test_unsupervised_prompt_tag_is_ignored(self):
        trainer = make_trainer()
        self.data['encoded']['labels'] = [-100] * 5
        row = trainer._encode_grpo_sample(self.data)
        self.assertEqual(row['length'], 5)
        self.assertIsNone(trainer._regression_query_position(row['input_ids'], [False] * 5))

    def test_other_rewards_keep_packing_and_solution_fields(self):
        trainer = make_trainer(['accuracy', 'format'], padding_free=True)
        self.assertEqual(trainer._encode_grpo_sample(self.data), self.data['encoded'])
        self.assertFalse(hasattr(trainer, '_answer_token_ids_cache'))
        with self.assertRaisesRegex(ValueError, 'padding_free'):
            make_trainer(['margin_regression_mse'], padding_free=True)

    def test_missing_solution_and_no_loss_scale(self):
        trainer = make_trainer()
        self.data['encoded'].pop('loss_scale')
        self.data.pop('solution')
        self.assertEqual(trainer._encode_grpo_sample(self.data), self.data['encoded'])
        self.data['solution'] = 0
        row = trainer._encode_grpo_sample(self.data)
        self.assertEqual(row['labels'][-1], -100)
        self.assertEqual(row['input_ids'][-1], ZERO)
        self.assertNotIn('loss_scale', row)

    def test_chunking_slices_ground_truth_by_sample(self):
        trainer = make_trainer()
        trainer.is_multimodal = False
        chunk = trainer.get_chunked_inputs({'_regression_solution': [0.5, -0.1, 0.2]}, 1, 3)
        self.assertEqual(chunk['_regression_solution'], [-0.1, 0.2])

    def test_placeholder_must_be_one_token(self):
        trainer = make_trainer()
        trainer.processing_class.encode = lambda text, **kw: {'<answer>': TAG, '0': [1, 2]}[text]
        with self.assertRaisesRegex(ValueError, 'single-token'):
            trainer._encode_grpo_sample(self.data)
