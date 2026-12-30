#!/usr/bin/env python3
"""Build the motion manifest shared by the trainer and vLLM workers.

The manifest assigns every video a stable integer index, which the template encodes
into the motion placeholder token ids so a vLLM worker can resolve the right feature
file from input_ids alone.

Usage:
    python tools/build_motion_manifest.py \
        --feature-dir /path/to/slowfast_features/LSVQ_64f \
        --output /path/to/motion_manifest.json
"""

import argparse
import json
import os

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--feature-dir', action='append', required=True,
                        help='directory holding <hash>.pt plus path_to_hash.json; repeatable')
    parser.add_argument('--output', required=True)
    parser.add_argument('--strict', action='store_true', help=argparse.SUPPRESS)  # compatibility
    args = parser.parse_args()

    entries = []
    seen = set()
    for feature_dir in args.feature_dir:
        feature_dir = os.path.abspath(feature_dir)
        hash_map_path = os.path.join(feature_dir, 'path_to_hash.json')
        if not os.path.exists(hash_map_path):
            raise SystemExit(f'missing {hash_map_path}')
        with open(hash_map_path) as f:
            hash_map = json.load(f)
        kept = 0
        for path in sorted(hash_map):
            if path in seen:
                continue
            feature_file = os.path.join(feature_dir, f'{hash_map[path]}.pt')
            if not os.path.isfile(feature_file):
                raise SystemExit(f'missing {feature_file} for {path}')
            data = torch.load(feature_file, map_location='cpu', weights_only=True)
            num_frames = int(data['num_frames'])
            if (num_frames <= 3 or tuple(data['features'].shape) != (num_frames, 256)
                    or data.get('video_path', path) != path or not data['features'].is_floating_point()
                    or not torch.isfinite(data['features']).all()):
                raise SystemExit(f'invalid motion feature shape or frame count in {feature_file}')
            entries.append({
                'path': path,
                'hash': hash_map[path],
                'num_frames': num_frames,
                'feature_dir': feature_dir,
            })
            seen.add(path)
            kept += 1
        print(f'{feature_dir}: {kept} entries')

    if not entries:
        raise SystemExit('no usable features found, refusing to write an empty motion manifest')
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump({'feature_dir': os.path.abspath(args.feature_dir[0]), 'entries': entries}, f)

    frame_counts = {}
    for e in entries:
        frame_counts[e['num_frames']] = frame_counts.get(e['num_frames'], 0) + 1
    print(f'wrote {args.output}: {len(entries)} videos')
    print('frame counts:', dict(sorted(frame_counts.items())[:10]))


if __name__ == '__main__':
    main()
