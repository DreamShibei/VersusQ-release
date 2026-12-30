"""Exercise the GRPO head loader and the subsequent Swift hook with small CPU checkpoints."""
from __future__ import annotations

import ast
import importlib.util
import json
import logging
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

SWIFT = Path(__file__).resolve().parents[1] / 'ms-swift/swift'
PREFIX = '_margin_regression_head.'


def trainer_class():
    """Run the two trainer methods without importing the distributed training stack."""
    namespace = dict(os=os, nn=torch.nn, torch=torch, logger=logging.getLogger(__name__),
                     PeftModel=type('PeftModel', (), {}))
    for file, name, methods in [
        ('mixin.py', 'SwiftMixin', {'_pre_init_regression_head', '_patch_tasks'}),
        ('rlhf_trainer/grpo_trainer.py', 'GRPOTrainer', {'_pre_init_regression_head', '_uses_margin_regression'}),
    ]:
        tree = ast.parse((SWIFT / 'trainers' / file).read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
        cls.bases = [base for base in cls.bases if base.id == 'SwiftMixin']
        cls.body = [fn for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name in methods]
        exec(compile(ast.Module([cls], type_ignores=[]), file, 'exec'), namespace)
    return namespace['GRPOTrainer'], namespace['PeftModel']


@unittest.skipUnless(torch, 'Requires torch and safetensors')
class GRPOCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Trainer, peft = trainer_class()
        spec = importlib.util.spec_from_file_location('motion', SWIFT / 'llm/model/model/slowfast_motion.py')
        motion = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(motion)
        cls.modules = {'peft': SimpleNamespace(PeftModel=peft),
                       'swift.llm.model.model.slowfast_motion': motion,
                       'swift.llm.model.utils': SimpleNamespace(get_llm_model=lambda model, **kw: model)}

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = torch.nn.Linear(4, 4)
        self.model.model_meta = None
        self.model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
        self.state = {PREFIX + key: torch.full(shape, float(i + 1)) for i, (key, shape) in enumerate(
            [('0.weight', (3, 4)), ('0.bias', (3,)), ('3.weight', (1, 3)), ('3.bias', (1,))])}

    def load(self, reward='margin_regression_mse'):
        trainer = self.Trainer()
        trainer.model = self.model
        trainer.template = SimpleNamespace(padding_side='right', sequence_parallel_size=1, padding_free=False)
        trainer.args = SimpleNamespace(model=str(self.root), loss_type='grpo')
        trainer.use_margin_regression = trainer._uses_margin_regression(reward, False)
        with patch.dict(sys.modules, self.modules):
            trainer._pre_init_regression_head(self.model, trainer.args)
            trainer._patch_tasks()
        return getattr(self.model, '_margin_regression_head', None)

    def test_indexed_weights_and_hook(self):
        self.model.model_dir = str(self.root / 'sft')
        checkpoint = Path(self.model.model_dir)
        checkpoint.mkdir()
        mapping = {}
        for i, (key, tensor) in enumerate(self.state.items()):
            mapping[key] = f'model-{i}.safetensors'
            save_file({key: tensor}, checkpoint / mapping[key])
        (checkpoint / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
        with patch.dict(os.environ, GRPO_TRAIN_REGRESSION_HEAD='1'):
            head = self.load()
        for key, value in head.state_dict().items():
            torch.testing.assert_close(value, self.state[PREFIX + key])
        self.model(torch.ones(1, 4))
        head(self.model._cached_hidden_states).sum().backward()
        self.assertTrue(all(p.grad is not None for p in head.parameters()))
        self.assertEqual(len(self.model._forward_hooks), 1)

    def test_single_file_fallback_restores_even_if_head_is_attached(self):
        self.model._margin_regression_head = torch.nn.Identity()
        save_file(self.state, self.root / 'model.safetensors')
        with patch.dict(os.environ, GRPO_TRAIN_REGRESSION_HEAD='0'):
            head = self.load()
        torch.testing.assert_close(head[3].weight, self.state[PREFIX + '3.weight'])
        self.assertFalse(any(p.requires_grad for p in head.parameters()))

    def test_missing_head_cannot_be_bypassed_by_attached_module(self):
        self.model._margin_regression_head = torch.nn.Linear(4, 1)
        save_file({'motion_mlp.0.weight': torch.zeros(2, 4)}, self.root / 'model.safetensors')
        with self.assertRaisesRegex(ValueError, 'Missing SFT'):
            self.load()

    def test_partial_or_incompatible_head_is_rejected(self):
        for key in self.state:
            with self.subTest(missing=key):
                save_file({k: v for k, v in self.state.items() if k != key}, self.root / 'model.safetensors')
                with self.assertRaises((RuntimeError, ValueError)):
                    self.load()
                self.assertFalse(hasattr(self.model, '_margin_regression_head'))
        self.state[PREFIX + '0.weight'] = torch.zeros(3, 5)
        save_file(self.state, self.root / 'model.safetensors')
        with self.assertRaisesRegex(ValueError, 'dimension'):
            self.load()

    def test_other_rewards_need_no_head(self):
        self.assertIsNone(self.load('format'))
