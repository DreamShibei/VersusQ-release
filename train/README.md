# Training VersusQ

[Pairwise SFT](#pairwise-sft) · [MC-GRPO](#mc-grpo) · [Launcher defaults](#launcher-defaults)

## Setup

Use the same revision on all nodes. Complete [installation](../README.md#installation), then run from the repository root on each node.

```bash
python -m pip install -r requirements-train.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip check
```

## Data format

Each [sample file](../data/samples/) contains three format examples. Supply your own JSONL files with two absolute video paths per record, in prompt order. For scores on a 1 to 5 scale, use `round(score_1 - score_2, 6)`. The targets below come from the first record of each file.

| Stage | Target | Assistant response |
|---|---|---|
| [SFT sample](../data/samples/sft_pairwise_cot.sample.jsonl) | `"signed_margin": -0.616747` | `<think>…</think><answer>0</answer>` |
| [GRPO sample](../data/samples/grpo_pairwise.sample.jsonl) | `"solution": "-0.618389"` | Omit the assistant turn |

The `0` after `<answer>` is the query token for the SFT regression head. Use `signed_margin` for supervision. The sample field `margin` stores the absolute value. For MC-GRPO, put the signed value in `solution` as a string.

Set the same shared paths on every node.

```bash
export SFT_DATASET=/shared/data/sft.jsonl
export GRPO_DATASET=/shared/data/grpo.jsonl
export MOTION_FEATURE_DIR=/shared/features/lsvq
export CKPT_ROOT=/shared/checkpoints
```

## Pairwise SFT

On one 8-GPU node, cache PyTorchVideo's pretrained SlowFast R50 features and train Qwen3-VL-4B-Instruct. SFT alone can extract features on demand. MC-GRPO requires cached features for every rollout video.

```bash
for pairs in "$SFT_DATASET" "$GRPO_DATASET"; do
  python eval/precompute_slowfast_features.py --dataset "$pairs" \
    --output_dir "$MOTION_FEATURE_DIR" --motion_max_frames 64
done

bash train/sft.sh
```

## MC-GRPO

On **all nodes**, set the checkpoint path printed by SFT, a new shared run directory and the two host addresses.

```bash
export SFT_CHECKPOINT=/path/to/your/sft/checkpoint
export GRPO_RUN_DIR=/shared/checkpoints/grpo/run01
export VLLM_NODE_IP=192.0.2.10    # rollout
export MASTER_ADDR=192.0.2.11     # trainer rank 0
```

Build the manifest and initialize the projector **once per new run**.

```bash
python tools/build_motion_manifest.py --feature-dir "$MOTION_FEATURE_DIR" \
  --output "$GRPO_RUN_DIR/motion_manifest.json"
python tools/export_motion_mlp.py --checkpoint "$SFT_CHECKPOINT" \
  --state "$GRPO_RUN_DIR/motion_mlp_state.json"
```

**Rollout node** (8 GPUs)

```bash
bash train/mc_grpo.sh server
```

On **three trainers** (8 GPUs each), wait for the server, then run with `NODE_RANK` set to `0`, `1` or `2`.

```bash
NODE_RANK=0 NNODES=3 bash train/mc_grpo.sh train
```

<details>
<summary>Resume training and customize paths</summary>

- Keep `GRPO_RUN_DIR` and set `RESUME_FROM_CHECKPOINT` on trainers. Preserve the projector pointer and its adjacent state directory. If needed, re-export the projector from the resumed checkpoint before restarting the server.
- For custom locations, set `MOTION_MANIFEST` and `MOTION_MLP_STATE` identically on all nodes and write both files to those paths.
- Set `VERSUSQ_VIT_ATTN_BACKEND=TORCH_SDPA` only if your vLLM platform requires it.

</details>

<a name="reference-settings"></a>

## Launcher defaults

The table below shows the defaults in [env.sh](env.sh) and the two launchers. For the 16-frame training configuration reported in the paper, see [Table S2](https://arxiv.org/html/2605.21130v2#A2.T2).

| Default | [SFT](sft.sh) | [MC-GRPO](mc_grpo.sh) |
|---|---|---|
| Epochs | 2 | 1 |
| Visual frames / max pixels per frame | 8 / 262144 | 8 / 229376 |
| Learning rate, backbone / projector and head | 1e-5 / 1e-4 | 1e-6 / 1e-5 |
| Regression loss weight | 0.5 | 0.1 |
| Batch per GPU × accumulation steps | 1 × 1 | 1 × 2 |
| Trainer `--max_length` | 32768 | 262144 |
| Rollout | N/A | 4 generations, temperature 0.9, 1024 new tokens, 32768 context |
| Rewards and KL | N/A | Margin 1.0, format 0.2, β = 0 |

The [launcher](mc_grpo.sh) appends `#60000` to `GRPO_DATASET`. Set `GRPO_SAMPLE_SIZE` to the available row count for smaller datasets to avoid repeated samples.
