import json
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eval import precompute_slowfast_features as precompute

try:
    import torch
except ImportError:
    torch = None


class PrefetchTests(unittest.TestCase):
    def test_bounded_results_and_decoder_errors(self):
        class Result:
            pass

        live = weakref.WeakSet()

        def prepare(i):
            result = Result()
            live.add(result)
            return result

        for video, frame in precompute.prefetch(range(100), prepare, 3):
            self.assertLessEqual(len(live), 4)
        self.assertEqual(video, 99)
        with self.assertRaisesRegex(RuntimeError, 'bad.mp4'):
            list(precompute.prefetch(['bad.mp4'], lambda _: 1 / 0, 1))


@unittest.skipUnless(torch, 'PyTorch is required for feature tests')
class FeatureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.videos = [str(self.root / f'{i}.mp4') for i in range(3)]
        for video in self.videos:
            Path(video).touch()
        self.output = self.root / 'features'
        self.output.mkdir()
        self.mapping = self.output / 'path_to_hash.json'
        dataset = self.root / 'pairs.jsonl'
        dataset.write_text(json.dumps({'videos': self.videos}))
        self.args = SimpleNamespace(dataset=dataset, video_dir=None, match_type='direct', output_dir=self.output,
                                    motion_frame_size=224, motion_max_frames=64, num_gpus=0, skip_existing=True,
                                    checkpoint=None, encoder_source=precompute.DEFAULT_ENCODER)

    def test_sampling_matches_full_decode_then_subsample(self):
        for length, cap in [(3, 64), (7, 64), (32, 0), (101, 64), (217, 65)]:
            indices = torch.arange(length)
            if cap and length > cap:
                indices = indices[torch.linspace(0, length - 1, cap).round().long()]
            expected = indices[:len(indices) // 4 * 4 or len(indices)]
            self.assertEqual(list(precompute._frame_indices(length, cap)), expected.tolist())

    def test_paper_sampling_and_cache_are_distinct_from_training(self):
        video = self.videos[0]
        path = self.feature_path(video)
        self.write_feature(video)
        with patch.dict(os.environ, VERSUSQ_PAPER_EVAL='1'):
            for length in (1, 7, 16, 63, 64, 101):
                expected = torch.linspace(0, length - 1, 64).round().long().tolist()
                self.assertEqual(precompute._frame_indices(length, 64), expected)
            with self.assertRaisesRegex(ValueError, '64'):
                precompute._frame_indices(101, 32)
            self.assertFalse(precompute.valid_feature(path, video, self.args))
            record = {'video_path': video, 'num_frames': 64, 'features': torch.ones(64, 256)}
            torch.save(record, path)
            self.assertFalse(precompute.valid_feature(path, video, self.args))
            record.update(num_frames=60, features=torch.ones(60, 256), settings=precompute._cache_settings(self.args, video))
            torch.save(record, path)
            self.assertFalse(precompute.valid_feature(path, video, self.args))
            self.write_feature(video)
            self.assertTrue(precompute.valid_feature(path, video, self.args))
        self.assertFalse(precompute.valid_feature(path, video, self.args))

    def feature_path(self, video):
        return self.output / f'{precompute.video_path_to_hash(video)}.pt'

    def write_feature(self, video):
        record = {'video_path': video, 'num_frames': 64, 'features': torch.ones(64, 256, dtype=torch.float16),
                  'settings': precompute._cache_settings(self.args, video)}
        torch.save(record, self.feature_path(video))

    def test_incremental_cache_and_gpu_count(self):
        self.mapping.write_text(json.dumps({'other.mp4': 'other-hash'}))
        self.write_feature(self.videos[0])
        self.feature_path(self.videos[1]).write_bytes(b'incomplete')

        def spawn(worker, args, nprocs, join):
            pending, num_gpus, options = args
            self.assertIs(worker, precompute.gpu_worker)
            self.assertEqual(pending, self.videos[1:])
            self.assertEqual((num_gpus, nprocs, join), (1, 1, True))
            for video in pending:
                self.write_feature(video)

        with patch.object(torch.cuda, 'device_count', return_value=1), \
                patch.object(torch.multiprocessing, 'spawn', side_effect=spawn) as launch:
            precompute.run(self.args)
            precompute.run(self.args)
            launch.assert_called_once()
        mapping = json.loads(self.mapping.read_text())
        self.assertEqual(mapping['other.mp4'], 'other-hash')
        self.assertEqual(set(mapping), set(self.videos) | {'other.mp4'})
        self.args.motion_frame_size = 128
        self.assertFalse(precompute.valid_feature(self.feature_path(self.videos[0]), self.videos[0], self.args))

    def test_failed_worker_does_not_publish_a_complete_index(self):
        with patch.object(torch.cuda, 'device_count', return_value=2), \
                patch.object(torch.multiprocessing, 'spawn', side_effect=RuntimeError('worker failed')):
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                precompute.run(self.args)
        self.assertFalse(self.mapping.exists())

    def test_checkpoint_does_not_download_and_invalidates_changed_encoder(self):
        state = {'weight': torch.ones(2, 3, dtype=torch.bfloat16), 'counter': torch.tensor(1)}
        motion = Mock()
        motion.load_motion_state.return_value = state
        with patch.dict(sys.modules, {'swift.llm.model.model.slowfast_motion': motion}):
            extractor = precompute._feature_extractor('local')
            motion.SlowFastEncoder.assert_called_once_with(pretrained=False)
            motion.load_motion_state.assert_called_once_with('local', prefix='slowfast_model.')
            encoder = motion.SlowFastEncoder.return_value
            encoder.load_state_dict.assert_called_once_with(state, strict=True)
            self.assertIs(extractor, encoder.feature_extraction)
            self.args.encoder_source = precompute._encoder_source('local')
            self.assertEqual(self.args.encoder_source, precompute._encoder_source('same-weights'))
            video = self.videos[0]
            self.write_feature(video)
            self.assertTrue(precompute.valid_feature(self.feature_path(video), video, self.args))
            state['weight'][0, 0] = 2
            self.args.encoder_source = precompute._encoder_source('local')
            self.assertFalse(precompute.valid_feature(self.feature_path(video), video, self.args))
            motion.load_motion_state.return_value = {}
            with self.assertRaisesRegex(ValueError, 'No slowfast_model'):
                precompute._encoder_source('missing')


if __name__ == '__main__':
    unittest.main()
