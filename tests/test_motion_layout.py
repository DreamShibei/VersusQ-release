"""CPU tests for paired video encoding, projection and vLLM routing, without model weights."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
LLM = ROOT / 'ms-swift/swift/llm'
START, END, IMAGE, VIDEO, MOTION = 151652, 151653, 151655, 151656, 151669
IMAGE_TRIPLE = [START, IMAGE, END]
VIDEO_TRIPLE = [START, VIDEO, END]
NEWLINE = 198


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImageProcessor:
    merge_size = 2

    def __call__(self, **kwargs):
        return {'image_grid_thw': torch.tensor([[1, 2, 2]])}


class Processor:
    """Simulate a Qwen timestamp and vision span per pair of sampled frames."""
    image_processor = ImageProcessor()

    def __call__(self, videos, **kwargs):
        ids = []
        for i in range(len(videos)):
            if i:
                ids.append(NEWLINE)
            for stamp in range(8):
                ids.extend([100 + stamp, START, VIDEO, VIDEO, END])
        return {'input_ids': torch.tensor([ids]), 'video_grid_thw': torch.tensor([[8, 2, 4]] * len(videos))}


class Template:
    """Only the text tokenizer, multimodal processor and model wrappers are simulated."""
    image_token_id, video_token_id, vision_end_token_id = IMAGE, VIDEO, END
    processor = Processor()
    max_length = None
    init_env_args = lambda self: None
    _preprocess_inputs = lambda self, inputs: None
    _data_collator_mm_data = lambda self, batch: {}
    get_base_model = staticmethod(lambda model: model)
    _tokenize = staticmethod(lambda text: [NEWLINE])

    def _encode(self, inputs):
        video = VIDEO_TRIPLE if self.mode == 'vllm' else [VIDEO]
        ids = IMAGE_TRIPLE + [11] + video + [22] + video + [33]
        return {'input_ids': ids, 'labels': [-100] * (len(ids) - 1) + [33],
                'loss_scale': [0.] * (len(ids) - 1) + [1.]}


def load_template():
    # Compile the actual template methods while omitting distributed framework imports.
    def select(file, name):
        tree = ast.parse((LLM / file).read_text())
        return next(n for n in tree.body if getattr(n, 'name', None) == name)

    namespace = dict(Template=Template, Qwen2VLTemplate=Template, os=os, torch=torch,
                     get_env_args=lambda k, cast, default: cast(os.getenv(k, default)))
    base = select('template/base.py', 'Template')
    methods = {'_extend_tokens', '_split_list', '_encode_truncated', '_get_length'}
    nodes = [select('template/utils.py', 'findall'), select('template/base.py', 'MaxLengthError'),
             select('model/model/qwen.py', '_inject_motion_embeds')]
    nodes += [fn for fn in base.body if getattr(fn, 'name', None) in methods]
    nodes.append(select('template/template/qwen.py', 'Qwen3VLTemplate'))
    exec(compile(ast.Module(nodes, type_ignores=[]), 'motion_template', 'exec'), namespace)
    for method in methods:
        setattr(Template, method, namespace[method])
    return SimpleNamespace(**namespace)


@unittest.skipUnless(torch, 'PyTorch required')
class MotionLayoutTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.motion = load_module(LLM / 'model/model/slowfast_motion.py')
        cls.api = load_template()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = patch.dict(os.environ, {'USE_MOTION_ENCODER': '1',
                                      'MOTION_MANIFEST': str(self.root / 'index.json'),
                                      'MOTION_FEATURE_DIR': str(self.root)}, clear=True)
        modules = patch.dict(sys.modules, {'swift.llm.model.model.slowfast_motion': self.motion})
        for item in (env, modules):
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.motion.MotionManifest._cache.clear)
        self.inputs = SimpleNamespace(images=['image'], videos=['first', 'second'], audios=[],
                                      mm_processor_kwargs={}, _motion_raw_video_sources=['a.mp4', 'b.mp4'])
        entries = []
        for value, (name, count) in enumerate(zip(self.inputs._motion_raw_video_sources, [64, 12]), 1):
            key = self.motion.video_path_to_hash(name)
            entries.append({'path': name, 'hash': key, 'num_frames': count})
            torch.save({'features': torch.full((count, 256), value, dtype=torch.float16), 'num_frames': count},
                       self.root / f'{key}.pt')
        # Manifest order differs from video order to exercise routing by path.
        (self.root / 'index.json').write_text(json.dumps({'feature_dir': str(self.root), 'entries': entries[::-1]}))

    def template(self, mode='train'):
        template = self.api.Qwen3VLTemplate()
        template.mode = mode
        template.is_training = mode == 'train'
        template.init_env_args()
        return template

    def test_64_tokens_follow_each_complete_video(self):
        os.environ.update(MOTION_MANIFEST='')
        template = self.template('pt')
        features = [torch.ones(64, 256)] * 2
        with patch.object(template, '_load_precomputed_motion_features', return_value=(features, [64, 64])):
            ids = template._encode_truncated(self.inputs)['input_ids']
        for start, end in [(11, 22), (22, 33)]:
            video = ids[ids.index(start) + 1:ids.index(end)]
            self.assertEqual(video.count(END), 8)
            self.assertEqual(video.count(MOTION), 64)
            self.assertEqual(video[-65:], [END] + [MOTION] * 64)

    def test_hf_and_vllm_agree_after_expansion_and_projection(self):
        template = self.template()
        hf = template._encode_truncated(self.inputs)
        rollout = self.template('vllm')._encode_truncated(self.inputs)
        span = [n for stamp in range(8) for n in [100 + stamp, START, VIDEO, VIDEO, END]]
        expected = IMAGE_TRIPLE + [11] + span + [MOTION] * 64 + [22] + span + [MOTION] * 12 + [33]
        self.assertEqual(hf['input_ids'], expected)
        for row in (hf, rollout):
            self.assertEqual(row['length'], len(row['input_ids']))
            self.assertEqual(row['labels'], [-100] * (row['length'] - 1) + [33])
            self.assertEqual(row['loss_scale'], [0.] * (row['length'] - 1) + [1.])

        # Mimic the two video replacements made by vLLM after template encoding.
        ids = rollout['input_ids']
        placeholders = [i for i, n in enumerate(ids) if n == VIDEO]
        self.assertEqual(len(placeholders), 2)
        for i in reversed(placeholders):
            self.assertEqual(ids[i - 1:i + 2], VIDEO_TRIPLE)
            ids = ids[:i - 1] + span + ids[i + 2:]
        plugin = load_module(ROOT / 'vllm_motion_plugin/versusq_vllm_motion/__init__.py')
        ids = torch.tensor(ids)
        blocks, mask = plugin._motion_blocks(ids, MOTION)
        self.assertEqual([end - start + 1 for start, end in blocks], [64, 12])
        self.assertEqual([self.motion.decode_motion_index(ids[start:start + 3], MOTION) for start, _ in blocks], [1, 0])
        self.assertEqual(ids.masked_fill(mask, MOTION).tolist(), expected)

        model = SimpleNamespace(motion_mlp=self.motion.create_motion_mlp(8))
        os.environ['MOTION_MLP_STATE'] = str(self.root / 'pointer.json')
        plugin.publish_motion_mlp(os.environ['MOTION_MLP_STATE'], model.motion_mlp.state_dict(), 1)
        zeros = torch.zeros(len(ids), 8)
        actual = plugin._inject(None, ids, zeros.clone())
        embeds = template._post_encode(model, template._data_collator_mm_data([hf]))['motion_embeds']
        target = self.api._inject_motion_embeds(zeros, torch.tensor(expected), embeds, MOTION)
        torch.testing.assert_close(actual, target)
        self.assertTrue(actual[mask].abs().sum() > 0)

    def test_sft_and_standalone_scoring_use_identical_projected_inputs(self):
        os.environ.pop('MOTION_MANIFEST')
        template = self.template()
        row = template._encode_truncated(self.inputs)
        model = SimpleNamespace(motion_mlp=self.motion.create_motion_mlp(4))
        batch = template._data_collator_mm_data([row])
        train = template._post_encode(model, batch)
        scorer = self.template('pt')
        score = scorer._post_encode(model, scorer._encode_truncated(self.inputs))
        self.assertEqual(row['input_ids'], score['input_ids'])
        self.assertEqual(train['motion_embeds'].shape, (76, 4))
        self.assertEqual(score['motion_token_id'], MOTION)
        torch.testing.assert_close(train['motion_embeds'], score['motion_embeds'])
        train['motion_embeds'].mean().backward()
        self.assertGreater(model.motion_mlp[0].weight.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(FileNotFoundError, 'MOTION_MANIFEST'):
            self.template('vllm')._encode_truncated(self.inputs)
        with self.assertRaisesRegex(ValueError, 'features'):
            template._data_collator_mm_data([{'motion_actual_counts': [64, 12]}])

    def test_mixed_batch_preserves_order_excludes_padding_and_backpropagates(self):
        template = self.template()
        raw = torch.full((2, 8, 3, 1, 1), 3.)
        raw[0, 4:] = -42.
        raw[1] = 4.
        online = {'motion_video_frames': raw, 'motion_actual_counts': [4, 8]}
        cached = template._encode_truncated(self.inputs)
        model = SimpleNamespace(motion_mlp=torch.nn.Linear(256, 1, bias=False),
                                slowfast_model=lambda pair: pair[1][0, 0, :, 0, 0, None].expand(-1, 256))
        torch.nn.init.constant_(model.motion_mlp.weight, 1 / 256)
        inputs = template._data_collator_mm_data([cached, {}, online, cached])
        result = template._post_encode(model, inputs)
        expected = torch.tensor([1.] * 64 + [2.] * 12 + [3.] * 4 + [4.] * 8 + [1.] * 64 + [2.] * 12)
        torch.testing.assert_close(result['motion_embeds'].flatten(), expected)
        result['motion_embeds'].sum().backward()
        torch.testing.assert_close(model.motion_mlp.weight.grad, torch.full((1, 256), expected.sum()))
        with self.assertRaisesRegex(ValueError, 'projected'):
            template._data_collator_mm_data([online, result])
        with self.assertRaisesRegex(ValueError, 'counts'):
            template._data_collator_mm_data([dict(online, motion_actual_counts=[9, 8])])

    def test_cache_hit_limit_and_inconsistent_frame_count(self):
        for size, reads in [(0, 4), (1, 4), (2, 2)]:
            os.environ['MOTION_CACHE_MAX_SIZE'] = str(size)
            template = self.template()
            with patch.object(torch, 'load', wraps=torch.load) as load:
                for _ in range(2):
                    template._encode_truncated(self.inputs)
                self.assertEqual(load.call_count, reads)
                self.assertEqual(len(template._motion_feature_cache), size)
        path = self.root / (self.motion.video_path_to_hash('a.mp4') + '.pt')
        torch.save({'num_frames': 4, 'features': torch.ones(4, 256)}, path)
        with self.assertRaisesRegex(ValueError, 'frame count'):
            self.template()._encode_truncated(self.inputs)

    def test_explicit_cache_cannot_fall_back_to_online_extraction(self):
        os.environ.update(MOTION_FEATURE_STRICT='1', MOTION_MANIFEST='')
        path = self.root / (self.motion.video_path_to_hash('a.mp4') + '.pt')
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'cache'):
            self.template('pt')._encode_truncated(self.inputs)

    def test_explicit_cache_rejects_replaced_video_on_disk_and_in_memory(self):
        from eval.precompute_slowfast_features import _cache_settings

        os.environ.update(MOTION_FEATURE_STRICT='1', MOTION_MANIFEST='', VERSUSQ_PAPER_EVAL='1')
        video = self.root / 'clip.mp4'
        video.write_bytes(b'first')
        src = str(video)
        path = self.root / (self.motion.video_path_to_hash(src) + '.pt')
        args = SimpleNamespace(motion_frame_size=224, motion_max_frames=64, encoder_source='test')
        settings = _cache_settings(args, src)
        record = dict(video_path=src, num_frames=64, features=torch.ones(64, 256))
        torch.save(dict(record, settings=settings), path)
        scorer = self.template('pt')
        self.assertEqual(scorer._load_precomputed_motion_features([src])[1], [64])
        # Isolate each metadata field by preserving either size or mtime.
        for content, delta in [(b'other', 2_000_000_000), (b'longer', 0)]:
            video.write_bytes(content)
            timestamp = settings['source_mtime_ns'] + delta
            os.utime(video, ns=(timestamp, timestamp))
            for worker in (scorer, self.template('pt')):
                with self.assertRaisesRegex(ValueError, 'Stale motion features'):
                    worker._load_precomputed_motion_features([src])
        # Archived caches have no source metadata.
        torch.save(record, path)
        self.assertEqual(self.template('pt')._load_precomputed_motion_features([src])[1], [64])

    def test_historical_cached_length_is_preserved(self):
        os.environ.update(MOTION_MANIFEST='', MOTION_MAX_FRAMES='64')
        path = self.root / (self.motion.video_path_to_hash('a.mp4') + '.pt')
        torch.save({'num_frames': 196, 'features': torch.ones(196, 256)}, path)
        row = self.template('train')._encode_truncated(self.inputs)
        self.assertEqual(row['motion_actual_counts'], [196, 12])
        self.assertEqual(row['input_ids'].count(MOTION), 208)

    def test_strict_manifest_failure_and_length_guard(self):
        rollout = self.template('vllm')
        rollout.max_length = 40
        with self.assertRaises(self.api.MaxLengthError):
            rollout._encode_truncated(self.inputs)
        for mode in ('train', 'vllm'):
            with patch.object(self.inputs, '_motion_raw_video_sources', ['missing.mp4', 'b.mp4']):
                with self.assertRaisesRegex(ValueError, '(?i)manifest'):
                    self.template(mode)._encode_truncated(self.inputs)
            with patch.dict(os.environ, MOTION_MANIFEST=str(self.root / 'missing.json')):
                with self.assertRaises(FileNotFoundError):
                    self.template(mode)._encode_truncated(self.inputs)

    def test_grpo_restores_the_saved_projector_and_rejects_missing_weights(self):
        # Load the real model attachment function without importing distributed dependencies.
        file = LLM / 'model/model/qwen.py'
        fn = next(node for node in ast.parse(file.read_text()).body
                  if getattr(node, 'name', None) == '_attach_motion_encoder')
        namespace = dict(os=os, logger=Mock(), get_env_args=lambda *args: True, __package__='swift.llm.model.model')
        exec(compile(ast.Module([fn], type_ignores=[]), str(file), 'exec'), namespace)
        model = torch.nn.Linear(4, 4)
        model.config = SimpleNamespace(hidden_size=4)
        mlp = self.motion.create_motion_mlp(4)
        trunk = torch.nn.Linear(2, 1)
        state = {'slowfast_model.' + k: v for k, v in trunk.state_dict().items()}
        os.environ['VERSUSQ_REQUIRE_MOTION_WEIGHTS'] = '1'
        with patch.object(self.motion, 'SlowFastEncoder', return_value=torch.nn.Linear(2, 1)) as build:
            torch.save(state, self.root / 'pytorch_model.bin')
            with self.assertRaisesRegex(ValueError, 'motion_mlp'):
                namespace['_attach_motion_encoder'](model, self.root)
            build.assert_not_called()
            state.update({'motion_mlp.' + k: v for k, v in mlp.state_dict().items()})
            torch.save(state, self.root / 'pytorch_model.bin')
            namespace['_attach_motion_encoder'](model, self.root)
            build.assert_called_once_with(pretrained=False)
        torch.testing.assert_close(model.motion_mlp.state_dict(), mlp.state_dict())
        torch.testing.assert_close(model.slowfast_model.state_dict(), trunk.state_dict())

    def test_frozen_encoder_and_checkpoint_prefix(self):
        layers = torch.nn.Sequential(torch.nn.BatchNorm3d(3), *[torch.nn.Identity() for _ in range(4)])
        hub = SimpleNamespace(slowfast_r50=Mock(return_value=torch.nn.Sequential(layers)))
        with patch.dict(sys.modules, {'pytorchvideo.models.hub': hub}):
            encoder = self.motion.SlowFastEncoder(pretrained=False)
        hub.slowfast_r50.assert_called_once_with(pretrained=False)
        torch.nn.Sequential(encoder).train()
        self.assertFalse(any(m.training for m in encoder.modules()))
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        state = {'slowfast_model.' + k: v for k, v in encoder.state_dict().items()}
        state['other.weight'] = torch.ones(1)
        torch.save(state, self.root / 'pytorch_model.bin')
        restored = self.motion.load_motion_state(self.root, 'slowfast_model.')
        encoder.load_state_dict(restored, strict=True)
        self.assertEqual(self.motion.load_motion_state(self.root, 'missing.'), {})

    @unittest.skipUnless(importlib.util.find_spec('safetensors'), 'Requires safetensors')
    def test_only_required_shards_are_loaded(self):
        from safetensors.torch import save_file

        state = {'motion_mlp.weight': torch.ones(2, 2), 'motion_mlp.bias': torch.zeros(2)}
        weights = {'model.language_model.weight': 'unavailable.safetensors'}
        for i, (key, value) in enumerate(state.items()):
            weights[key] = f'model-{i}.safetensors'
            save_file({key: value, f'other.{i}': value.clone()}, self.root / weights[key])
        (self.root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
        restored = self.motion.load_motion_state(self.root, 'motion_mlp.')
        self.assertEqual(set(restored), {'weight', 'bias'})
        for name in restored:
            torch.testing.assert_close(restored[name], state['motion_mlp.' + name])


if __name__ == '__main__':
    unittest.main()
