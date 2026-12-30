import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval.precompute_slowfast_features import collect_unique_videos
from eval.resolve_video_paths import resolve, resolve_paths


class PathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / 'annotations.json'
        self.output = self.root / 'resolved.json'

    def video(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path)

    def annotate(self, *names):
        data = {'annotations': [{'image_id': name, 'score': '4.5'} for name in names]}
        self.dataset.write_text(json.dumps(data), encoding='utf-8')

    def test_konvid_exact_and_suffixed_files_are_shared(self):
        expected = [self.video('a/100.mp4'), self.video('b/200_cut_centercrop_960x540_8s.mp4')]
        self.video('a/100_cut.mp4')
        self.annotate('100.mp4', '200.mp4')
        resolve(self.dataset, self.root, 'konvid', self.output)
        rows = json.loads(self.output.read_text())['annotations']
        self.assertEqual([r['image_id'] for r in rows], expected)
        self.assertEqual([r['score'] for r in rows], ['4.5', '4.5'])
        self.assertEqual(collect_unique_videos(self.dataset, self.root, 'konvid'), expected)

    def test_ambiguous_matches_and_duplicate_annotations_are_rejected(self):
        self.video('a/200_cut1.mp4')
        self.video('b/200_cut2.mp4')
        self.video('b/200_cut1.mp4')
        for key, mode in [('200.mp4', 'konvid'), ('200_cut1.mp4', 'filename')]:
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                resolve_paths([key], self.root, mode)
        self.annotate('b/200_cut1.mp4', 'b/200_cut1.mp4')
        with self.assertRaisesRegex(ValueError, 'same video'):
            resolve(self.dataset, self.root, 'direct', self.output)
        self.assertFalse(self.output.exists())

    def test_missing_cli_input_does_not_write_partial_json(self):
        self.video('ok.mp4')
        self.annotate('ok.mp4', 'missing.mp4')
        script = Path(__file__).resolve().parents[1] / 'eval' / 'resolve_video_paths.py'
        result = subprocess.run([sys.executable, str(script), self.dataset, self.root, 'direct', self.output],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing.mp4', result.stderr)
        self.assertFalse(self.output.exists())
        with self.assertRaises(FileNotFoundError):
            collect_unique_videos(self.dataset, self.root)

    def test_waterloo_and_direct_subdirectories(self):
        path = self.video('HEVC/01/960x540_1.mp4')
        self.assertEqual(resolve_paths(['HEVC_01_960x540_1.mp4'], self.root, 'waterloo'), [path])
        self.assertEqual(resolve_paths(['HEVC/01/960x540_1.mp4'], self.root), [path])

    def test_one_and_multiple_training_pairs(self):
        paths = [self.video('1.mp4'), self.video('2.mp4')]
        for suffix in ('.jsonl', '.json'):
            for count in (1, 2):
                dataset = self.dataset.with_suffix(suffix)
                dataset.write_text((json.dumps({'videos': paths}) + '\n') * count)
                self.assertEqual(collect_unique_videos(dataset), paths)


if __name__ == '__main__':
    unittest.main()
