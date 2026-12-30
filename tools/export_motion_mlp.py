#!/usr/bin/env python3
"""Export the motion projector from a checkpoint for the vLLM rollout workers.

MC-GRPO republishes the projector after every weight sync, but the workers need a
starting point before the first sync, so this seeds it from the SFT checkpoint.

Usage:
    python tools/export_motion_mlp.py --checkpoint <sft_ckpt> --state <pointer.json>
"""

import argparse
import json
import os

import torch
from safetensors.torch import load_file
from versusq_vllm_motion import publish_motion_mlp

PREFIX = 'motion_mlp.'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--state', required=True, help='pointer file the plugin reads')
    args = parser.parse_args()

    index_path = os.path.join(args.checkpoint, 'model.safetensors.index.json')
    if os.path.exists(index_path):
        weight_map = json.load(open(index_path))['weight_map']
        shards = sorted({f for k, f in weight_map.items() if k.startswith(PREFIX)})
    else:
        shards = ['model.safetensors']

    state = {}
    for shard in shards:
        for k, v in load_file(os.path.join(args.checkpoint, shard)).items():
            if k.startswith(PREFIX):
                state[k[len(PREFIX):]] = v.to(torch.float32)
    if not state:
        raise SystemExit(f'no {PREFIX}* weights found in {args.checkpoint}')

    state_path = publish_motion_mlp(args.state, state, version=0)

    shapes = {k: tuple(v.shape) for k, v in sorted(state.items())}
    print(f'exported {len(state)} tensors to {state_path}')
    print(f'pointer: {args.state}')
    print('shapes:', shapes)


if __name__ == '__main__':
    main()
