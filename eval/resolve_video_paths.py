#!/usr/bin/env python3
"""Resolve benchmark annotations and training paths with the same matching rules."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


MATCH_TYPES = ('direct', 'filename', 'stem', 'waterloo', 'konvid')
VIDEO_SUFFIXES = {'.mp4', '.webm', '.mkv', '.avi', '.mov'}


def _build_index(root, match_type):
    """Keep every candidate so a duplicate name cannot silently select a video."""
    index = defaultdict(list)
    if match_type == 'direct':
        return index
    for folder, _, names in os.walk(root):
        parts = Path(folder).relative_to(root).parts
        for name in names:
            path = Path(folder) / name
            if path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            if match_type == 'stem':
                index[path.stem].append(path)
            elif match_type == 'waterloo':
                # HEVC/01/960x540_1.mp4 -> HEVC_01_960x540_1.mp4
                if len(parts) >= 2:
                    index[f'{parts[0]}_{parts[1]}_{name}'].append(path)
                else:
                    index[name].append(path)
            elif match_type == 'konvid':
                # Prefer the exact filename. Also accept 8129160337_cut_...mp4.
                prefix = path.stem.split('_', 1)[0]
                if prefix.isdigit() and path.suffix.lower() == '.mp4':
                    index[name].append(path)
                    index[prefix].append(path)
            else:
                index[name].append(path)
    return index


def resolve_paths(image_ids, video_dir, match_type='direct'):
    """Resolve the entire input before any features or output JSON are written."""
    if match_type not in MATCH_TYPES:
        raise ValueError(f'Unknown match type: {match_type}')
    root = Path(video_dir).absolute()
    if not root.is_dir():
        raise FileNotFoundError(f'Video directory not found: {root}')
    index = _build_index(root, match_type)
    resolved, missing = [], []
    for image_id in image_ids:
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError(f'Invalid video path: {image_id!r}')
        path = Path(image_id)
        if match_type == 'direct':
            candidates = [root / path]
        else:
            key = path.stem if match_type == 'stem' else path.name
            candidates = index.get(key, [])
            if match_type == 'konvid' and not candidates:
                candidates = index.get(path.stem.split('_', 1)[0], [])
        if len(candidates) > 1:
            raise ValueError(f'Ambiguous video {image_id!r}: {candidates[0]} and {candidates[1]}')
        if not candidates or not candidates[0].is_file():
            missing.append(image_id)
        else:
            resolved.append(str(candidates[0]))
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing videos under {root}: {", ".join(missing[:5])}')
    if not resolved:
        raise ValueError('No videos found in the dataset')
    return resolved


def resolve(input_json, video_dir, match_type, output_json):
    with open(input_json, encoding='utf-8') as file:
        data = json.load(file)
    annotations = data.get('annotations') if isinstance(data, dict) else None
    if not isinstance(annotations, list) or not all(isinstance(ann, dict) for ann in annotations):
        raise ValueError('Expected a JSON object containing a list of annotations')
    paths = resolve_paths((ann.get('image_id') for ann in annotations), video_dir, match_type)
    if len(set(map(os.path.realpath, paths))) != len(paths):
        raise ValueError('Multiple annotations resolve to the same video')
    for ann, path in zip(annotations, paths):
        ann['image_id'] = path

    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    print(f'Resolved all {len(paths)} videos in {input_json}')
    return len(paths), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_json')
    parser.add_argument('video_dir')
    parser.add_argument('match_type', choices=MATCH_TYPES)
    parser.add_argument('output_json')
    args = parser.parse_args()
    try:
        resolve(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
