"""CPU checks for the evaluation template with numbered synthetic video frames."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from eval.precompute_slowfast_features import _frame_indices

if __package__:
    from .test_motion_layout import load_template, torch
else:
    from test_motion_layout import load_template, torch


class Reader:
    def __init__(self, path, num_threads):
        self.length = int(path)

    def __len__(self):
        return self.length

    def get_batch(self, indices):
        values = torch.arange(self.length, dtype=torch.uint8)[list(indices)]
        return SimpleNamespace(asnumpy=lambda: values[:, None, None, None].expand(-1, 1, 1, 3).numpy())


@unittest.skipUnless(torch, 'PyTorch required')
class PaperFrameTests(unittest.TestCase):
    def setUp(self):
        functional = SimpleNamespace(resize=lambda frames, *args, **kwargs: frames,
                                     InterpolationMode=SimpleNamespace(BICUBIC='bicubic'))
        transforms = SimpleNamespace(functional=functional)
        self.enterContext(patch.dict(sys.modules, {
            'decord': SimpleNamespace(VideoReader=Reader),
            'torchvision': SimpleNamespace(transforms=transforms),
            'torchvision.transforms': transforms, 'torchvision.transforms.functional': functional,
        }))
        self.enterContext(patch.dict(os.environ, {'VERSUSQ_PAPER_EVAL': '1', 'USE_MOTION_ENCODER': '1'}, clear=True))
        self.api = load_template()
        self.template = self.api.Qwen3VLTemplate()
        self.template.mode = 'pt'
        self.template.init_env_args()

    def test_online_motion_matches_precompute_and_rejects_visual_fallback(self):
        for length in (1, 7, 16, 63, 64, 101):
            frames = self.template._read_motion_frames(str(length))
            self.assertEqual(frames[:, 0, 0, 0].tolist(), _frame_indices(length, 64))
        with self.assertRaisesRegex(ValueError, 'original video'):
            self.template._prepare_motion_frames([torch.zeros(16, 3, 1, 1)], ['0'])
        self.template.mode = 'train'
        self.assertEqual(len(self.template._read_motion_frames('7')), 7)

    def test_short_visual_videos_include_odd_frames_and_keep_timestamps(self):
        def fetch(template, media_type, index, inputs):
            total = int(inputs.videos[index])
            indices = torch.linspace(0, total - 1, total // 2 * 2).round().long()
            inputs.videos[index] = indices[:, None, None, None].expand(-1, 3, 1, 1)
            inputs.mm_processor_kwargs['video_metadata'] = [
                dict(total_num_frames=total, fps=24, frames_indices=indices.tolist())]
            return [151656]

        with patch.object(self.api.Template, 'replace_tag', fetch, create=True):
            for length in (2, 3, 12, 15, 16):
                inputs = SimpleNamespace(videos=[str(length)], mm_processor_kwargs={})
                self.assertEqual(self.template.replace_tag('video', 0, inputs), [151656])
                metadata = inputs.mm_processor_kwargs['video_metadata'][0]
                expected = torch.linspace(0, length - 1, 16).round().long().tolist()
                self.assertEqual(inputs.videos[0][:, 0, 0, 0].tolist(), expected)
                self.assertEqual(metadata, dict(fps=24, total_num_frames=length, frames_indices=expected))
            self.template.mode = 'train'
            inputs = SimpleNamespace(videos=['7'], mm_processor_kwargs={})
            self.template.replace_tag('video', 0, inputs)
            self.assertEqual(len(inputs.videos[0]), 6)
