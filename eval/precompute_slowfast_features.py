#!/usr/bin/env python3
"""Precompute SlowFast features for benchmark annotations or a training JSONL.

Example:
    python eval/precompute_slowfast_features.py --dataset pairs.jsonl \
        --output_dir data/slowfast_features/LSVQ_64f --motion_max_frames 64

Each GPU has a bounded I/O pool. A completed run writes path_to_hash.json
alongside the per-video <hash>.pt files.
"""

import argparse
import hashlib
import json
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .resolve_video_paths import MATCH_TYPES, resolve_paths
else:
    from resolve_video_paths import MATCH_TYPES, resolve_paths


def video_path_to_hash(video_path: str) -> str:
    return hashlib.md5(video_path.encode('utf-8')).hexdigest()


def _video_ids(dataset_path):
    with open(dataset_path, encoding='utf-8') as file:
        if Path(dataset_path).suffix.lower() != '.jsonl':
            try:
                record = json.load(file)
            except json.JSONDecodeError:
                # A JSONL dataset may also use a .json suffix.
                file.seek(0)
            else:
                if isinstance(record, dict) and isinstance(record.get('annotations'), list):
                    for ann in record['annotations']:
                        if not isinstance(ann, dict):
                            raise ValueError('Expected a list of annotation objects')
                        yield ann.get('image_id')
                    return
                # A single pair is both valid JSON and valid JSONL.
                if isinstance(record, dict) and isinstance(record.get('videos'), list):
                    yield from record['videos']
                    return
                raise ValueError('Expected JSON annotations or JSONL training pairs')
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            videos = row.get('videos') if isinstance(row, dict) else None
            if not isinstance(videos, list) or not videos:
                raise ValueError(f'Expected a non-empty videos list at line {line_no}')
            yield from videos


def collect_unique_videos(dataset_path: str, video_dir: str = None, match_type: str = 'direct') -> list:
    """Allow repeated training pairs while validating all paths before CUDA startup."""
    image_ids = set()
    for video in _video_ids(dataset_path):
        if not isinstance(video, str) or not video.strip():
            raise ValueError(f'Invalid video path: {video!r}')
        image_ids.add(video)
    if video_dir is not None:
        return sorted(set(resolve_paths(sorted(image_ids), video_dir, match_type)))
    # Keep the original strings as cache keys, including relative training paths.
    resolve_paths(image_ids, '.', 'direct')
    return sorted(image_ids)


def _frame_indices(total_frames, motion_max_frames):
    """Paper evaluation always samples 64 frames. Training keeps its variable length."""
    import torch

    if total_frames <= 0:
        raise ValueError('Video contains no frames')
    if os.environ.get('VERSUSQ_PAPER_EVAL') == '1':
        if motion_max_frames != 64:
            raise ValueError('Paper evaluation requires --motion_max_frames 64')
        return torch.linspace(0, total_frames - 1, 64).round().long().tolist()
    count = min(total_frames, motion_max_frames) if motion_max_frames else total_frames
    aligned = count // 4 * 4 or count
    if count < total_frames:
        return torch.linspace(0, total_frames - 1, count).round().long()[:aligned].tolist()
    return range(aligned)


def read_and_prepare(video_path, motion_frame_size, motion_max_frames):
    """Decode only sampled frames, in small batches even for 4K videos."""
    import decord
    import torch
    import torchvision.transforms.functional as TF

    reader = decord.VideoReader(video_path, num_threads=1)
    indices = _frame_indices(len(reader), motion_max_frames)
    frames = torch.empty((len(indices), 3, motion_frame_size, motion_frame_size), dtype=torch.float32)
    for start in range(0, len(indices), 4):
        batch = reader.get_batch(indices[start:start + 4]).asnumpy()
        for offset, image in enumerate(batch):
            frame = torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
            frame.div_(255.0).sub_(0.5).div_(0.5)
            frames[start + offset] = TF.resize(frame, [motion_frame_size, motion_frame_size], antialias=True)
    return frames


def prefetch(video_list, prepare, num_workers):
    """Keep at most num_workers outstanding futures and propagate decoder failures."""
    videos = iter(video_list)
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending = deque((video, pool.submit(prepare, video)) for video in islice(videos, num_workers))
        while pending:
            video, future = pending.popleft()
            try:
                frames = future.result()
            except Exception as exc:
                raise RuntimeError(f'Failed to prepare {video}: {exc}') from exc
            del future
            yield video, frames
            del frames
            video = next(videos, None)
            if video is not None:
                pending.append((video, pool.submit(prepare, video)))


def pack_pathway_output(frames, device):
    x = frames.unsqueeze(0).permute(0, 2, 1, 3, 4)
    slow_T = max(1, round(x.shape[2] / 4))
    return [x[:, :, :slow_T].to(device), x.to(device)]


def _atomic_write(path, writer):
    """A terminated worker must not leave a partial file at the cache key."""
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            writer(temp)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


DEFAULT_ENCODER = 'pytorchvideo:slowfast_r50'


def _checkpoint_state(checkpoint):
    from swift.llm.model.model.slowfast_motion import load_motion_state

    state = load_motion_state(checkpoint, prefix='slowfast_model.')
    if not state:
        raise ValueError(f'No slowfast_model.* weights in checkpoint: {checkpoint}')
    return state


def _encoder_source(checkpoint):
    """Fingerprint the encoder once per run, independently of changes to the LLM."""
    if not checkpoint:
        return DEFAULT_ENCODER
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(_checkpoint_state(checkpoint).items()):
        digest.update(f'{name} {tensor.dtype} {tuple(tensor.shape)}\n'.encode())
        # A byte view also works for bfloat16 weights and scalar BatchNorm counters.
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return f'slowfast_model:sha256:{digest.hexdigest()}'


def _feature_extractor(checkpoint):
    if checkpoint:
        from swift.llm.model.model.slowfast_motion import SlowFastEncoder

        encoder = SlowFastEncoder(pretrained=False)
        encoder.load_state_dict(_checkpoint_state(checkpoint), strict=True)
        return encoder.feature_extraction
    import torch.nn as nn
    from pytorchvideo.models.hub import slowfast_r50

    return nn.Sequential(*list(slowfast_r50(pretrained=True).children())[0])[:5]


def _cache_settings(args, video):
    stat = os.stat(video)
    settings = {'motion_frame_size': args.motion_frame_size, 'motion_max_frames': args.motion_max_frames,
                'source_size': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns,
                'encoder_source': args.encoder_source}
    if os.environ.get('VERSUSQ_PAPER_EVAL') == '1':
        settings['sampling'] = 'uniform_64'
    return settings


def valid_feature(path, video, args):
    """Reuse valid legacy entries and reject partial or stale feature files."""
    import torch

    if not path.is_file():
        return False
    try:
        record = torch.load(path, map_location='cpu', weights_only=True)
        features = record['features']
        count = record['num_frames']
        if record.get('video_path') != video or not isinstance(count, int) or count <= 0:
            return False
        if args.motion_max_frames and count > args.motion_max_frames:
            return False
        if os.environ.get('VERSUSQ_PAPER_EVAL') == '1' and (count != 64 or 'settings' not in record):
            return False
        if 'settings' not in record and args.encoder_source != DEFAULT_ENCODER:
            return False
        if 'settings' in record and record['settings'] != _cache_settings(args, video):
            return False
        return (features.shape == (count, 256) and features.is_floating_point()
                and bool(torch.isfinite(features).all()))
    except Exception as exc:
        logging.warning('Rebuilding unreadable cache file %s (%s)', path, type(exc).__name__)
        return False


def gpu_worker(gpu_id, video_list, num_gpus, args):
    """Extract one shard. A failure propagates through torch.multiprocessing.spawn."""
    import torch
    import torch.nn as nn
    from tqdm import tqdm

    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)
    feature_extraction = _feature_extractor(args.checkpoint).to(device).eval()
    fast_avg_pool = nn.AdaptiveAvgPool2d(output_size=1).to(device).eval()

    def prepare(video_path):
        return read_and_prepare(video_path, args.motion_frame_size, args.motion_max_frames)

    shard = video_list[gpu_id::num_gpus]
    videos = prefetch(shard, prepare, args.num_io_workers)
    for video_path, frames in tqdm(videos, total=len(shard), desc=f'GPU{gpu_id}', position=gpu_id, unit='vid'):
        with torch.no_grad():
            inputs = pack_pathway_output(frames.to(device), device)
            fast = feature_extraction(inputs)[1]
            b, c, t, h, w = fast.shape
            fast = fast.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            features = fast_avg_pool(fast).flatten(1).cpu().to(torch.float16)
        if features.shape != (len(frames), 256) or not torch.isfinite(features).all():
            raise ValueError(f'Invalid SlowFast features for {video_path}')
        record = {'features': features, 'num_frames': len(features), 'video_path': video_path,
                  'settings': _cache_settings(args, video_path)}
        path = Path(args.output_dir) / f'{video_path_to_hash(video_path)}.pt'
        _atomic_write(path, lambda file: torch.save(record, file))


def run(args):
    videos = collect_unique_videos(args.dataset, args.video_dir, args.match_type)
    import torch

    args.encoder_source = _encoder_source(args.checkpoint)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mapping_path = output / 'path_to_hash.json'
    mapping = json.loads(mapping_path.read_text(encoding='utf-8')) if mapping_path.exists() else {}
    hashes = {video: video_path_to_hash(video) for video in videos}
    pending = [video for video, key in hashes.items()
               if not args.skip_existing or not valid_feature(output / f'{key}.pt', video, args)]
    print(f'{len(videos)} videos, {len(videos) - len(pending)} cached, {len(pending)} to extract', flush=True)
    if pending:
        available = torch.cuda.device_count()
        if not available:
            raise RuntimeError('No visible CUDA GPUs for SlowFast extraction')
        if args.num_gpus > available:
            raise ValueError(f'Requested {args.num_gpus} GPUs, only {available} visible')
        num_gpus = min(args.num_gpus or available, len(pending))
        torch.multiprocessing.spawn(gpu_worker, args=(pending, num_gpus, args), nprocs=num_gpus, join=True)
        for video in pending:
            if not (output / f'{hashes[video]}.pt').is_file():
                raise RuntimeError(f'Missing feature after extraction: {video}')

    # Keep other datasets already indexed in this directory, e.g. SFT + GRPO.
    mapping.update(hashes)
    _atomic_write(mapping_path, lambda file: file.write(json.dumps(mapping, indent=2).encode('utf-8')))
    print(f'Feature index: {mapping_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--checkpoint', help='Load SlowFast from a local VersusQ checkpoint instead of PyTorchVideo')
    parser.add_argument('--video_dir', help='Root for resolving annotation filenames')
    parser.add_argument('--match_type', default='direct', choices=MATCH_TYPES)
    parser.add_argument('--motion_frame_size', type=int, default=224)
    parser.add_argument('--motion_max_frames', type=int, default=64, help='Maximum frames, 0 for all')
    parser.add_argument('--num_gpus', type=int, default=0, help='Number of visible GPUs to use, 0 for auto')
    parser.add_argument('--num_io_workers', type=int, default=4, help='I/O threads per GPU')
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--no_skip_existing', action='store_false', dest='skip_existing')
    args = parser.parse_args()
    if args.motion_frame_size <= 0 or args.num_io_workers <= 0 or args.num_gpus < 0 or args.motion_max_frames < 0:
        parser.error('Frame size and I/O workers must be positive, GPU and frame limits must be non-negative')
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
