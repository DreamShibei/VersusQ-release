"""Use tiny, real safetensors files. No model download or ML dependencies."""
import hashlib
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from tools.verify_checkpoint import INDEX, SUMS, verify_checkpoint


class CheckpointTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'checkpoint'
        self.root.mkdir()
        self.files = [self.root / f'model-{i:05d}-of-00002.safetensors' for i in (1, 2)]
        self.shapes = [
            {'model.language_model.embed_tokens.weight': [3, 4], 'model.visual.patch.weight': [4, 2],
             'lm_head.weight': [3, 4], 'slowfast_model.layer.weight': [1, 2]},
            {'motion_mlp.0.weight': [4, 256], 'motion_mlp.0.bias': [4],
             'motion_mlp.2.weight': [4, 4], 'motion_mlp.2.bias': [4],
             '_margin_regression_head.0.weight': [2, 4], '_margin_regression_head.0.bias': [2],
             '_margin_regression_head.3.weight': [1, 2], '_margin_regression_head.3.bias': [1]}]
        self.write_model()

    def write_model(self):
        mapping, sums, size = {}, [], 0
        for path, shapes in zip(self.files, self.shapes):
            header, cursor = {}, 0
            for key, shape in shapes.items():
                end = cursor + math.prod(shape) * 2
                header[key] = {'shape': shape, 'dtype': 'BF16', 'data_offsets': [cursor, end]}
                mapping[key] = path.name
                cursor = end
            raw = json.dumps(header).encode()
            raw += b' ' * (-len(raw) % 8)
            content = struct.pack('<Q', len(raw)) + raw + bytes(cursor)
            path.write_bytes(content)
            sums.append(f'{hashlib.sha256(content).hexdigest()}  {path.name}\n')
            size += cursor
        self.size = size
        self.index = {'weight_map': mapping, 'metadata': {'total_size': size}}
        (self.root / INDEX).write_text(json.dumps(self.index))
        (self.root / SUMS).write_text(''.join(sums))
        (self.root / 'config.json').write_text(json.dumps({'model_type': 'qwen3_vl', 'hidden_size': 4}))

    def test_valid_model_and_hf_snapshot(self):
        self.assertEqual(verify_checkpoint(self.root), (2, 12, self.size))
        repo = self.root.parent / 'models--test--VersusQ'
        blobs = repo / 'blobs'
        snapshot = repo / 'snapshots' / ('a' * 40)
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        for n, path in enumerate(self.root.iterdir()):
            blob = f'{n:064x}' if path.suffix == '.safetensors' else f'{n:040x}'
            (blobs / blob).write_bytes(path.read_bytes())
            (snapshot / path.name).symlink_to('../../blobs/' + blob)
        self.assertEqual(verify_checkpoint(snapshot), (2, 12, self.size))

    def test_truncated_and_appended_shards_reported_together(self):
        a, b = self.files
        a.write_bytes(a.read_bytes()[:-2])
        b.write_bytes(b.read_bytes() + b'xx')
        with self.assertRaisesRegex(ValueError, 'expected .* bytes, found') as error:
            verify_checkpoint(self.root)
        self.assertIn(a.name, str(error.exception))
        self.assertIn(b.name, str(error.exception))

    def test_same_length_corruption_fails_digest(self):
        p = self.files[0]
        p.write_bytes(p.read_bytes()[:-1] + b'x')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            verify_checkpoint(self.root)

    def test_index_and_header_disagree(self):
        self.index['weight_map']['missing.weight'] = self.files[0].name
        (self.root / INDEX).write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, 'index and header disagree'):
            verify_checkpoint(self.root)

    def test_component_and_projection_width(self):
        self.shapes[1]['motion_mlp.0.weight'] = [4, 255]
        self.write_model()
        with self.assertRaisesRegex(ValueError, 'motion_mlp.0.weight'):
            verify_checkpoint(self.root)
        self.shapes[0].pop('slowfast_model.layer.weight')
        self.write_model()
        with self.assertRaisesRegex(ValueError, 'missing component slowfast_model'):
            verify_checkpoint(self.root)

    def test_unsafe_filenames_and_symlink(self):
        sums = self.root / SUMS
        original = sums.read_text()
        for name in ('../outside.safetensors', '/tmp/x.safetensors', r'..\outside.safetensors'):
            sums.write_text(original.replace(self.files[0].name, name))
            with self.assertRaisesRegex(ValueError, 'unsafe shard filename'):
                verify_checkpoint(self.root)
        sums.write_text(original)
        path = self.files[0]
        outside = self.root.parent / 'outside.safetensors'
        path.rename(outside)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'outside the checkpoint'):
            verify_checkpoint(self.root)
        self.index['weight_map']['lm_head.weight'] = '../outside.safetensors'
        (self.root / INDEX).write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, 'invalid shard filename'):
            verify_checkpoint(self.root)

    def test_missing_and_duplicate_checksums(self):
        sums = self.root / SUMS
        original = sums.read_text().splitlines(keepends=True)
        for lines, reason in ((original[:1], 'disagree'), (original * 2, 'duplicate checksum')):
            sums.write_text(''.join(lines))
            with self.assertRaisesRegex(ValueError, reason):
                verify_checkpoint(self.root)

    def test_reject_impossible_header_length_and_offsets(self):
        path = self.files[0]
        content = path.read_bytes()
        path.write_bytes(struct.pack('<Q', 2**63))
        with self.assertRaisesRegex(ValueError, 'invalid safetensors header length'):
            verify_checkpoint(self.root)
        path.write_bytes(content.replace(b'[0, 24]', b'[1, 25]', 1))
        with self.assertRaisesRegex(ValueError, 'gap or overlap'):
            verify_checkpoint(self.root)
