#!/usr/bin/env python3
"""Run the VersusQ benchmark worker on two local videos using one visible GPU."""

import argparse
import json
import os
import queue
from pathlib import Path

if __package__:
    from .pairwise_eval import inference_worker
else:
    from pairwise_eval import inference_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--reverse', action='store_true', help='Also score the swapped pair')
    parser.add_argument('--feature-dir', type=Path, help='Optional cache indexed by absolute video path')
    args = parser.parse_args()
    if not args.checkpoint.is_dir() or not args.first.is_file() or not args.second.is_file():
        parser.error('Specify a local checkpoint directory and two existing video files')
    if args.feature_dir and not args.feature_dir.is_dir():
        parser.error('The supplied cache directory does not exist')
    for name in ('MOTION_MANIFEST', 'MOTION_MLP_STATE', 'VERSUSQ_VLLM_PLUGIN'):
        os.environ.pop(name, None)
    frames = os.environ.get('FRAMES', '16')
    if frames == 'auto':
        os.environ.pop('FPS_MIN_FRAMES', None)
        os.environ.pop('FPS_MAX_FRAMES', None)
    elif frames.isdecimal() and int(frames) > 0 and int(frames) % 2 == 0:
        frames = str(int(frames))
        os.environ.update(FPS_MIN_FRAMES=frames, FPS_MAX_FRAMES=frames)
    else:
        parser.error('FRAMES must be a positive even integer or auto')
    os.environ.update(VERSUSQ_PAPER_EVAL='1' if frames == '16' else '0',
                      USE_MOTION_ENCODER='true', MOTION_TOKEN_ID='151669', MOTION_FRAME_SIZE='224',
                      MOTION_MAX_FRAMES='64',
                      MOTION_FEATURE_STRICT='1' if args.feature_dir else '0',
                      MOTION_FEATURE_DIR=str(args.feature_dir.resolve()) if args.feature_dir else '')
    os.environ.setdefault('VIDEO_MAX_PIXELS', '786432')
    os.environ.setdefault('VIDEO_MIN_PIXELS', '147456')
    pairs = [(args.first, args.second)]
    if args.reverse:
        pairs.append((args.second, args.first))
    jobs, output = queue.Queue(), queue.Queue()
    jobs.put([{'task_id': str(i), 'dim_key': 'quality', 'category': 'default',
               'video_a': {'id': str(a.absolute())}, 'video_b': {'id': str(b.absolute())}}
              for i, (a, b) in enumerate(pairs)])
    jobs.put(None)
    ckpt = str(args.checkpoint.resolve())
    inference_worker(0, jobs, output, ckpt, ckpt)
    _, rows = output.get_nowait()
    for row in rows:
        if row['error']:
            raise SystemExit(row['error'])
        task = row['task']
        print(json.dumps({'first': task['video_a']['id'], 'second': task['video_b']['id'],
                          'signed_margin': row['pred_value'], 'score_a': row['score_a']}, allow_nan=False))


if __name__ == '__main__':
    main()
