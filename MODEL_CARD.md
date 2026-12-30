# VersusQ-4B

VersusQ estimates the perceptual quality difference between two videos. It was trained on LSVQ pairs. The [Quick Start](README.md#quick-start) uses [checkpoint revision 3af4aa9](https://huggingface.co/MaggieShibei/VersusQ-4B/tree/3af4aa9f654b189fc3eeda682f9acd242e01d16a).

## Compare two videos

Keep the checkpoint shards, index, tokenizer, processor files and `SHA256SUMS.txt` together in `MODEL_DIR`. The verifier checks the shard layout, model components and SHA-256 checksums.

```bash
python tools/verify_checkpoint.py "$MODEL_DIR"
CUDA_VISIBLE_DEVICES=0 python eval/compare_pair.py "$MODEL_DIR" first.mp4 second.mp4 --reverse
```

With `--reverse`, the script prints one JSON record for each input order. Each record names the two files and reports two values.

| Field | Interpretation |
|---|---|
| `signed_margin` | Predicted quality of the first video minus that of the second. Positive values favor the first video. |
| `score_a` | `1` when the margin is at least 0.2, `-1` when it is at most −0.2 and `0` between those thresholds. |

## Model and inputs

The checkpoint combines Qwen3-VL-4B-Instruct, a frozen SlowFast R50 motion encoder, a motion projector (256 → 2560 → 2560) and a regression head (2560 → 2048 → 1). Use the [bundled ms-swift template](ms-swift/MODIFICATIONS.md) and [inference worker](eval/pairwise_eval.py) to load these components.

By default, each video contributes 16 visual frames and 64 motion tokens. The template places the motion tokens after the video's last visual span. The worker generates a rationale, appends the query token `0` after `<answer>` and runs a second forward pass. The regression head reads the hidden state at that token to predict the margin.

## Reuse cached features

To reuse features from a benchmark run, pass the dataset cache to the single-pair command with `--feature-dir`. Both videos must have entries for their absolute paths. This example uses the default LIVE-VQC cache.

```bash
CUDA_VISIBLE_DEVICES=0 python eval/compare_pair.py "$MODEL_DIR" first.mp4 second.mp4 \
  --feature-dir data/slowfast_features/paper/LIVE-VQC_motion_features
```

Replace the filenames with the paths used for evaluation. Rebuild the cache after changing the videos or the motion encoder.

## Licensing

The repository's [Apache-2.0 license](LICENSE) covers the original source code. For weight redistribution terms, consult the [model publisher](https://huggingface.co/MaggieShibei/VersusQ-4B). See also [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo) and the [dataset notices](data/README.md).
