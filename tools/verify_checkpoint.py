#!/usr/bin/env python3
"""Check an indexed VersusQ checkpoint locally, without loading weights or importing PyTorch.

Usage: python tools/verify_checkpoint.py ./weights/VersusQ-4B

Use a trusted SHA256SUMS.txt. The checks detect corrupt or incomplete downloads.
They cannot establish who published the weights or the checksum list.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

INDEX = 'model.safetensors.index.json'
SUMS = 'SHA256SUMS.txt'
MAX_HEADER = 100_000_000
BYTES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'F16': 2, 'BF16': 2, 'I16': 2, 'U16': 2,
         'F32': 4, 'I32': 4, 'U32': 4, 'F64': 8, 'I64': 8, 'U64': 8}


def checkpoint_file(root, name):
    """Allow flat checkpoint files and the HF snapshot's own sibling blob store."""
    if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*', name):
        raise ValueError(f'unsafe checkpoint filename: {name!r}')
    path = (root / name).resolve(strict=True)
    hf_blob = (root.parent.name == 'snapshots' and root.parent.parent.name.startswith('models--')
               and path.parent == root.parent.parent / 'blobs'
               and re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', path.name))
    if path.parent != root and not hf_blob:
        raise ValueError(f'{name}: link points outside the checkpoint or its HF blob store')
    if not path.is_file():
        raise ValueError(f'{name}: expected a regular file')
    return path


def unique_object(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError(f'duplicate JSON key {name!r}')
        result[name] = value
    return result


def read_json(raw):
    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError('expected a JSON object')
    return data


def read_sums(root):
    sums = {}
    with checkpoint_file(root, SUMS).open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if not line.strip() or line.startswith('#'):
                continue
            match = re.fullmatch(r'([0-9A-Fa-f]{64})\s+\*?(?:\./)?([\w.-]+\.safetensors)', line.rstrip())
            if not match:
                raise ValueError(f'{SUMS}:{number}: invalid checksum or unsafe shard filename')
            digest, name = match.groups()
            if name in sums:
                raise ValueError(f'{SUMS}:{number}: duplicate checksum for {name}')
            sums[name] = digest.lower()
    return sums


def inspect_shard(path, expected):
    """Validate each offset and shape, including the final byte of the payload."""
    size = path.stat().st_size
    with path.open('rb') as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError('missing safetensors length prefix')
        length, = struct.unpack('<Q', prefix)
        if not 0 < length <= min(MAX_HEADER, size - 8):
            raise ValueError(f'invalid safetensors header length {length} for {size} bytes')
        tensors = read_json(f.read(length))
    tensors.pop('__metadata__', None)
    if tensors.keys() != expected:
        raise ValueError(f'index and header disagree on {sorted(tensors.keys() ^ expected)[:5]}')

    intervals, shapes = [], {}
    for key, info in tensors.items():
        if not isinstance(info, dict):
            raise ValueError(f'invalid tensor metadata for {key}')
        shape, offsets, dtype = info.get('shape'), info.get('data_offsets'), info.get('dtype')
        if (not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2
                or not isinstance(dtype, str) or dtype not in BYTES
                or any(type(n) is not int or n < 0 for n in shape + offsets)):
            raise ValueError(f'invalid tensor shape, dtype or offsets for {key}')
        start, end = offsets
        if end - start != math.prod(shape) * BYTES[dtype]:
            raise ValueError(f'byte count does not match shape and dtype for {key}')
        intervals.append((start, end, key))
        shapes[key] = shape
    cursor = 0
    for start, end, key in sorted(intervals):
        if start != cursor:
            raise ValueError(f'gap or overlap before {key}')
        cursor = end
    required = 8 + length + cursor
    if size != required:
        raise ValueError(f'expected {required:,} bytes, found {size:,} bytes')
    return cursor, shapes


def check_components(config, shapes):
    if config.get('model_type') != 'qwen3_vl':
        raise ValueError('expected a Qwen3-VL checkpoint')
    text_config = config.get('text_config', {})
    if not isinstance(text_config, dict):
        raise ValueError('invalid text_config in config.json')
    hidden = text_config.get('hidden_size', config.get('hidden_size'))
    if type(hidden) is not int or hidden < 1:
        raise ValueError('invalid hidden_size in config.json')
    for prefix in ('model.language_model.', 'model.visual.', 'slowfast_model.', 'motion_mlp.',
                   '_margin_regression_head.', 'lm_head.'):
        if not any(name.startswith(prefix) for name in shapes):
            raise ValueError(f'missing component {prefix}*')

    reg = '_margin_regression_head.'
    dims = shapes.get(reg + '0.weight')
    if not dims or len(dims) != 2 or dims[0] <= 0:
        raise ValueError('missing or invalid regression head input layer')
    mid = dims[0]
    expected = {reg + '0.weight': [mid, hidden], reg + '0.bias': [mid],
                reg + '3.weight': [1, mid], reg + '3.bias': [1]}
    if 'motion_mlp.3.weight' in shapes:
        expected.update({'motion_mlp.0.weight': [256], 'motion_mlp.0.bias': [256]})
        layers = (1, 3)
    else:
        layers = (0, 2)
    for layer, width in zip(layers, (256, hidden)):
        expected[f'motion_mlp.{layer}.weight'] = [hidden, width]
        expected[f'motion_mlp.{layer}.bias'] = [hidden]
    for key, shape in expected.items():
        if shapes.get(key) != shape:
            raise ValueError(f'{key}: expected shape {shape}, found {shapes.get(key)}')


def verify_checkpoint(directory):
    root = Path(directory).resolve(strict=True)
    config = read_json(checkpoint_file(root, 'config.json').read_bytes())
    index = read_json(checkpoint_file(root, INDEX).read_bytes())
    mapping = index.get('weight_map')
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f'{INDEX}: missing or empty weight_map')
    shards = {}
    for key, name in mapping.items():
        if not isinstance(name, str) or not re.fullmatch(r'model-\d+-of-\d+\.safetensors', name):
            raise ValueError(f'{INDEX}: invalid shard filename {name!r}')
        shards.setdefault(name, set()).add(key)
    expected_names = {f'model-{i:05d}-of-{len(shards):05d}.safetensors' for i in range(1, len(shards) + 1)}
    if shards.keys() != expected_names:
        raise ValueError(f'{INDEX}: incomplete or inconsistent shard numbering')
    sums = read_sums(root)
    if sums.keys() != shards.keys():
        raise ValueError(f'{SUMS} and index disagree on {sorted(sums.keys() ^ shards.keys())}')
    extra = {p.name for p in root.glob('model*.safetensors')} - shards.keys()
    if extra:
        raise ValueError(f'unindexed model files: {sorted(extra)}')

    errors, paths, shapes = [], {}, {}
    total = 0
    for name, keys in sorted(shards.items()):
        try:
            paths[name] = checkpoint_file(root, name)
            payload, dimensions = inspect_shard(paths[name], keys)
            total += payload
            shapes.update(dimensions)
        except (OSError, ValueError) as exc:
            errors.append(f'{name}: {exc}')
    if errors:
        raise ValueError('\n'.join(errors))
    metadata = index.get('metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError(f'{INDEX}: invalid metadata')
    expected_total = metadata.get('total_size')
    if expected_total is not None and expected_total != total:
        raise ValueError(f'index total_size is {expected_total}, found {total} payload bytes')
    check_components(config, shapes)

    for name, path in paths.items():
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != sums[name]:
            errors.append(f'{name}: SHA-256 mismatch')
    if errors:
        raise ValueError('\n'.join(errors))
    return len(paths), len(mapping), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='local checkpoint folder or HF snapshot directory')
    args = parser.parse_args()
    try:
        shards, tensors, payload = verify_checkpoint(args.checkpoint)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Checkpoint verification failed: {exc}', file=sys.stderr)
        return 1
    print(f'Verified {shards} shards, {tensors} tensors, {payload:,} payload bytes and all SHA-256 checksums.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
