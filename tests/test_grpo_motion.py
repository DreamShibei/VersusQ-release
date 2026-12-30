"""CPU-only tests of rollout publication, plugin activation and manifest validation."""
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(path, torch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': torch}):
        spec.loader.exec_module(module)
    return module


class RolloutMotionTests(unittest.TestCase):

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.pointer = self.directory / 'state.json'
        self.torch = SimpleNamespace(save=lambda state, path: path.write_text(json.dumps(state)))
        self.plugin = load_module(ROOT / 'vllm_motion_plugin/versusq_vllm_motion/__init__.py', self.torch)

    def test_cleanup_retains_current_and_previous_across_rewind(self):
        unrelated = self.directory / 'motion_mlp.step-unrelated.pt'
        unrelated.write_text('keep')
        saved = []
        for n, step in enumerate((99, 100, 1, 1, 2)):
            path = Path(self.plugin.publish_motion_mlp(self.pointer, {'n': n}, step))
            saved.append(path)
            info = json.loads(self.pointer.read_text())
            self.assertEqual(info['version'], step)
            self.assertEqual(json.loads(Path(info['path']).read_text()), {'n': n})
            self.assertEqual({p for p in saved if p.exists()}, set(saved[-2:]))
        self.assertEqual(len(set(saved)), 5)
        self.assertEqual(unrelated.read_text(), 'keep')

    def test_interrupted_publication_keeps_old_pointer(self):
        path = self.plugin.publish_motion_mlp(self.pointer, {}, 10)
        with patch.object(self.plugin.os, 'replace', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.plugin.publish_motion_mlp(self.pointer, {}, 11)
        self.assertEqual(json.loads(self.pointer.read_text())['path'], path)
        self.assertTrue(Path(path).exists())
        self.assertEqual(list(Path(path).parent.iterdir()), [Path(path)])

    def test_reload_same_step_from_different_file(self):
        os.environ['MOTION_MLP_STATE'] = str(self.pointer)
        self.torch.load = lambda path, **kwargs: json.loads(Path(path).read_text())
        def make_mlp(state):
            return SimpleNamespace(to=lambda **kw: SimpleNamespace(eval=lambda: SimpleNamespace(
                parameters=lambda: [], value=state['value'])))
        module = SimpleNamespace(create_motion_mlp_from_state_dict=make_mlp)
        with patch.dict(sys.modules, {'swift.llm.model.model.slowfast_motion': module}):
            for value in (4, 8):
                self.plugin.publish_motion_mlp(self.pointer, {'value': value}, 0)
                self.assertEqual(self.plugin._load_motion_mlp('cpu', 'fp32').value, value)
            # Once the pointer disappears, even an already cached model must fail.
            self.pointer.unlink()
            with self.assertRaisesRegex(RuntimeError, 'MOTION_MLP_STATE'):
                self.plugin._load_motion_mlp('cpu', 'fp32')

    def test_missing_state_and_feature(self):
        os.environ['MOTION_MLP_STATE'] = str(self.pointer)
        with self.assertRaisesRegex(RuntimeError, 'MOTION_MLP_STATE'):
            self.plugin._load_motion_mlp('cpu', 'fp32')
        self.pointer.write_text(json.dumps({'path': str(self.directory / 'missing.pt')}))
        with self.assertRaisesRegex(RuntimeError, 'projector file'):
            self.plugin._load_motion_mlp('cpu', 'fp32')
        manifest = SimpleNamespace(feature_path=lambda index: str(self.directory / 'missing.pt'))
        self.plugin._state['features'][manifest.feature_path(0)] = object()
        with self.assertRaisesRegex(RuntimeError, 'feature file'):
            self.plugin._features_for(0, manifest)

    def test_plugin_requires_explicit_activation(self):
        self.plugin.register()  # no vLLM import until explicitly enabled
        os.environ['MOTION_MANIFEST'] = 'unused'
        self.plugin.register()
        with patch.dict(os.environ, {'VERSUSQ_VLLM_PLUGIN': '0'}):
            self.plugin.register()

    def test_registration_requires_manifest_and_projector_before_patching(self):
        os.environ['VERSUSQ_VLLM_PLUGIN'] = '1'
        with self.assertRaisesRegex(RuntimeError, 'MOTION_MANIFEST'):
            self.plugin.register()
        path = self.directory / 'manifest.json'
        path.write_text('{}')
        os.environ['MOTION_MANIFEST'] = str(path)
        manifest = SimpleNamespace(entries=[])
        module = SimpleNamespace(MotionManifest=SimpleNamespace(load=lambda path: manifest))
        with patch.dict(sys.modules, {'swift.llm.model.model.slowfast_motion': module}):
            with self.assertRaisesRegex(RuntimeError, 'MOTION_MANIFEST'):
                self.plugin.register()
            manifest.entries.append({'path': 'a.mp4'})
            with self.assertRaisesRegex(RuntimeError, 'MOTION_MLP_STATE'):
                self.plugin.register()

    def test_registration_filters_extra_weights_and_propagates_injection_errors(self):
        class Model:
            def load_weights(self, weights):
                return list(weights)

            def get_input_embeddings(self, ids, embeddings):
                return embeddings

        mod = SimpleNamespace(Qwen3VLForConditionalGeneration=Model)
        os.environ.update(VERSUSQ_VLLM_PLUGIN='1', MOTION_MLP_STATE=str(self.pointer))
        self.plugin.publish_motion_mlp(self.pointer, {'value': 4}, 0)
        with patch.dict(sys.modules, {'vllm.model_executor.models.qwen3_vl': mod}), \
                patch.object(self.plugin, '_manifest', return_value=SimpleNamespace(entries=[{'path': 'a.mp4'}])):
            self.plugin.register()
            self.plugin.register()
        weights = [('model.layer', 1), ('motion_mlp.0.weight', 2),
                   ('slowfast_model.layer', 3), ('_margin_regression_head.0.bias', 4)]
        self.assertEqual(Model().load_weights(weights), [('model.layer', 1)])
        with patch.object(self.plugin, '_inject', return_value='projected') as inject:
            self.assertEqual(Model().get_input_embeddings([], []), 'projected')
            inject.assert_called_once()
        with patch.object(self.plugin, '_inject', side_effect=ValueError('invalid motion block')):
            with self.assertRaisesRegex(ValueError, 'invalid motion block'):
                Model().get_input_embeddings([], [])

    def test_manifest_rejects_missing_features_by_default(self):
        builder = load_module(ROOT / 'tools/build_motion_manifest.py', self.torch)
        (self.directory / 'path_to_hash.json').write_text(json.dumps({'video.mp4': 'missing'}))
        argv = ['build', '--feature-dir', str(self.directory), '--output', str(self.pointer)]
        for flags in ([], ['--strict']):
            with patch.object(sys, 'argv', argv + flags):
                with self.assertRaisesRegex(SystemExit, 'missing.pt'):
                    builder.main()
        self.assertFalse(self.pointer.exists())
