"""Exercise the real margin reward with tiny CPU inputs and a deterministic hidden state."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('orm', ROOT / 'ms-swift/swift/plugin/orm.py')
orm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(orm)
TAG, ZERO = [27, 9217, 29], 15
QUERY = TAG + [ZERO]


class Tokenizer:
    def encode(self, text, **kwargs):
        return {'<answer>': TAG, '0': [ZERO]}[text]

    def decode(self, ids):
        tokens = {27: '<', 9217: 'answer', 29: '>', 15: '0', 91: '><'}
        return ''.join(tokens.get(i, 'x') for i in ids)


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.reward = orm.MarginRegressionMSEReward(SimpleNamespace(processing_class=Tokenizer()))

    def test_prompt_and_truncated_tags_are_never_queries(self):
        for tail in ([], TAG, TAG + [17], [ZERO], [42, 43, 44]):
            row = {'input_ids': QUERY + tail, 'labels': [-100] * len(QUERY) + tail}
            self.assertIsNone(self.reward._query_position(row, QUERY))
            self.assertEqual(row['input_ids'], QUERY + tail)

    def test_only_final_assistant_query_is_selected(self):
        row = {'input_ids': QUERY + [19] + QUERY, 'labels': [-100] * 5 + QUERY}
        self.assertEqual(self.reward._query_position(row, QUERY), 8)
        row['labels'][-1] = -100
        self.assertIsNone(self.reward._query_position(row, QUERY))

    def test_merged_punctuation_still_requires_explicit_zero(self):
        ids = [91, 9217, 29, ZERO]
        self.assertEqual(self.reward._query_position({'input_ids': ids, 'labels': ids}, QUERY), 3)
        self.assertIsNone(self.reward._query_position({'input_ids': ids, 'labels': [-100] + ids[1:]}, QUERY))


class Template:
    def __init__(self, padding_side):
        self.padding_side = padding_side
        self.replies = []

    def encode(self, data):
        reply = data['messages'][-1]['content']
        self.replies.append(reply)
        tail = [42] * len(reply.split('<answer>')[0]) + QUERY
        if data.get('add_eos', True):
            tail.append(151645)
        return {'input_ids': QUERY + tail, 'labels': [-100] * len(QUERY) + tail}

    def data_collator(self, rows):
        width = max(len(row['input_ids']) for row in rows)
        ids = []
        for row in rows:
            tokens = row['input_ids']
            pad = [99] * (width - len(tokens))
            ids.append(pad + tokens if self.padding_side == 'left' else tokens + pad)
        batch = torch.tensor(ids)
        return {'input_ids': batch, 'attention_mask': batch.ne(99), 'add_eos': [False] * len(rows)}


@unittest.skipUnless(torch, 'PyTorch required for batched reward tests')
class RewardTests(unittest.TestCase):
    def run_reward(self, padding_side, shorten=False):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._margin_regression_head = torch.nn.Identity()

            def forward(self, input_ids, attention_mask, use_cache):
                states = attention_mask.cumsum(1).float().unsqueeze(-1) / 10
                self._cached_hidden_states = states[:, :-1] if shorten else states

        model = Model()
        template = Template(padding_side)
        trainer = SimpleNamespace(model=model, processing_class=Tokenizer(), template=template,
                                  accelerator=SimpleNamespace(unwrap_model=lambda x: x, device='cpu'))
        reward = orm.MarginRegressionMSEReward(trainer, alpha=2.)
        user = {'role': 'user', 'content': 'Example <answer>0'}
        assistant = {'role': 'assistant', 'content': 'unchanged'}
        modules = {'peft': SimpleNamespace(PeftModel=type('PeftModel', (), {})),
                   'swift.llm': SimpleNamespace(to_device=lambda data, device: data)}
        with patch.dict(sys.modules, modules):
            scores = reward(['a<answer>9</answer>', 'bbb', 'missing'], ['0.2', '0.6', '0.7'],
                            messages=[[user, assistant], [user, assistant], [user]])
        self.assertEqual(template.replies, ['a<answer>0', 'bbb<answer>0'])
        self.assertEqual(assistant['content'], 'unchanged')
        self.assertTrue(model.training)
        return scores

    def test_reward_formula_for_both_padding_sides_and_missing_tag(self):
        for side in ('left', 'right'):
            scores = self.run_reward(side)
            self.assertAlmostEqual(scores[0], math.exp(-2 * (0.9 - 0.2)**2), places=6)
            self.assertAlmostEqual(scores[1], math.exp(-2 * (1.1 - 0.6)**2), places=6)
            self.assertEqual(scores[2], 0.)

    def test_short_hidden_states_never_select_another_token(self):
        self.assertEqual(self.run_reward('right', shorten=True), [0., 0., 0.])
