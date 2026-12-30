<div align="center">

<h1>VersusQ: Pairwise Margin Reasoning for Generalizable Video Quality Assessment</h1>

<p>
📄 <a href="https://arxiv.org/abs/2605.21130"><b>Paper</b></a> &nbsp;|&nbsp;
🤗 <a href="https://huggingface.co/MaggieShibei/VersusQ-4B"><b>Model</b></a> &nbsp;|&nbsp;
🔓 <a href="#quick-start"><b>Quick Start</b></a> &nbsp;|&nbsp;
✒️ <a href="#citation"><b>Citation</b></a>
</p>

<p>
<a href="https://arxiv.org/abs/2605.21130"><img src="https://img.shields.io/badge/arXiv-2605.21130-b31b1b.svg"></a>
<a href="https://huggingface.co/MaggieShibei/VersusQ-4B"><img src="https://img.shields.io/badge/Hugging%20Face-VersusQ--4B-FFD21E.svg"></a>
<img src="https://img.shields.io/badge/python-3.13-blue.svg">
<img src="https://img.shields.io/badge/pytorch-2.8-orange.svg">
<img src="https://img.shields.io/badge/backbone-Qwen3--VL--4B-8A2BE2.svg">
<img src="https://img.shields.io/badge/framework-ms--swift-5D91D4.svg">
</p>

</div>

This is the official repository for **VersusQ**, a video quality assessment model that compares two videos and predicts their quality difference. A positive margin favors the first video.

## 💡 Highlights

- **Continuous margins.** A regression head predicts a signed quality difference from the hidden state following the comparison rationale.
- **Margin-Coupled GRPO.** Each update combines a policy loss for rationale generation with an auxiliary loss for margin regression.
- **Ranking without a reference video.** The evaluation script schedules 5N comparisons for N videos, updating provisional scores after each batch.

[Table 1 of the paper](https://arxiv.org/html/2605.21130v2#S4.T1) reports the following averages for VersusQ trained on LSVQ.

| Evaluation group | Mean SRCC | Mean PLCC |
|---|---:|---:|
| LSVQ test and LSVQ 1080p | 0.846 | 0.864 |
| Five out-of-domain benchmarks | 0.764 | 0.798 |

## 🔬 Framework

<p align="center">
  <img src="./assets/framework.png" alt="VersusQ Framework" width="100%">
</p>

VersusQ combines visual tokens from Qwen3-VL-4B-Instruct with motion features from SlowFast R50. Training proceeds in two stages.

1. **Pairwise SFT** uses annotated comparison rationales and signed differences between human quality scores.
2. **Margin-Coupled GRPO** rewards margin accuracy and response format. The auxiliary regression loss updates the backbone and the regression head.

At inference, the model generates a rationale and reads out a margin at the query token. For a collection of videos, [least squares](https://arxiv.org/html/2605.21130v2#S3.SS2) estimates one relative score per video.

## 🗂️ Repository Structure

```
VersusQ-release/
├── train/
│   ├── README.md              # setup, launch commands and hyperparameters
│   ├── env.sh                 # shared environment variables (frames, motion encoder, regression head)
│   ├── sft.sh                 # Stage 1: hybrid CoT + regression SFT
│   └── mc_grpo.sh             # Stage 2: Margin-Coupled GRPO
├── eval/
│   ├── eval_bench.sh          # pairwise inference on each benchmark
│   ├── compare_pair.py        # one local pair on a single GPU
│   ├── pairwise_eval.py       # multi-GPU pairwise inference worker
│   ├── paper_protocol.py      # comparison schedule, adaptive sampler and LSQ
│   ├── calc_correlation.py    # LSQ / Elo / WinRate score recovery and SRCC / PLCC
│   ├── precompute_slowfast_features.py
│   └── resolve_video_paths.py
├── tools/
│   ├── verify_checkpoint.py   # indexed weight and checksum verification
│   ├── build_motion_manifest.py # index precomputed SlowFast features for vLLM rollouts
│   └── export_motion_mlp.py     # seed initial motion_mlp weights for vLLM workers
├── vllm_motion_plugin/        # vLLM plugin that injects SlowFast motion embeddings during rollouts
├── ms-swift/                  # modified ms-swift (regression head, SlowFast, MC-GRPO), see ms-swift/MODIFICATIONS.md
├── data/
│   ├── test_json_files/       # MOS annotations of the evaluation benchmarks
│   ├── LSVQ/                  # LSVQ test annotations
│   └── samples/               # training data format examples
└── assets/                    # figures used in this README
```

## Installation

The reference environment uses Linux, Python 3.13, PyTorch 2.8.0 and CUDA 12.9. Install the GPU wheels first, then install [evaluation dependencies](requirements-eval.txt). This also installs the [bundled ms-swift](ms-swift/MODIFICATIONS.md) with the VersusQ template and motion encoder.

```bash
git clone https://github.com/DreamShibei/VersusQ-release.git
cd VersusQ-release
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements-eval.txt
python -m pip check
python -c "from pytorchvideo.models.hub import slowfast_r50; import torch, torchvision, decord, qwen_vl_utils, swift; print(swift.__file__, torch.cuda.is_available())"
```

<a name="1-model"></a><a name="quick-start"></a>

## 🔓 Quick Start

After [installation](#installation), use a fresh directory for the [checkpoint](https://huggingface.co/MaggieShibei/VersusQ-4B). If access requires authentication, run `hf auth login` with an account that has read access. Replace `first.mp4` and `second.mp4` with your video paths.

```bash
export MODEL_DIR="$PWD/weights/VersusQ-4B"
hf download MaggieShibei/VersusQ-4B --revision 3af4aa9f654b189fc3eeda682f9acd242e01d16a \
  --local-dir "$MODEL_DIR"
python tools/verify_checkpoint.py "$MODEL_DIR"
CUDA_VISIBLE_DEVICES=0 python eval/compare_pair.py "$MODEL_DIR" first.mp4 second.mp4
```

The final JSON record includes the following fields. `signed_margin` is the predicted quality of the first video minus that of the second. `score_a` is `1` for a margin of at least 0.2, `-1` for a margin of at most −0.2 and `0` otherwise. Add `--reverse` to score both orders.

[Model card](MODEL_CARD.md) · [Evaluation](#evaluation) · [Training](#training)

<a name="2-evaluation"></a>

## Evaluation

[Prepare the videos](data/README.md) and run `bash eval/eval_bench.sh --list` to check folder names. Use the `MODEL_DIR` from [Quick Start](#quick-start) and a new `RESULT_BASE` for each run.

```bash
export DATASETS_DIR=/path/to/datasets
export RESULT_BASE="$PWD/results/versusq_$(date +%Y%m%d_%H%M%S)"
bash eval/eval_bench.sh "$MODEL_DIR"
python eval/calc_correlation.py "$RESULT_BASE"
```

To run only LIVE-VQC, use `bash eval/eval_bench.sh "$MODEL_DIR" LIVE-VQC` for the evaluation step. The scorer writes `eval/correlation_results_<run-name>.json`, where `<run-name>` is the last directory in `RESULT_BASE`. Use distinct run names to keep reports separate.

<details>
<summary>Sampling, scoring and reproducibility</summary>

- Each video contributes 16 visual frames and 64 motion tokens from the checkpoint's SlowFast R50. Short clips repeat uniformly sampled frames. The cache lives under `$MOTION_FEATURE_BASE_DIR/paper/` (default root `data/slowfast_features`).
- The first batch pairs shuffled videos without replacement. Later batches prioritize low-degree videos and nearby provisional scores. Until the graph connects, pairs bridge different components. Scores come solely from predicted margins. `EVAL_SEED` defaults to 42.
- Zero-mean LSQ recovers the final ranking from all pairs. SRCC and PLCC use Spearman and Pearson correlations directly against human ratings. The scorer reports an unweighted mean for each complete group in `domain_averages`. Elo and WinRate use the same pairs for comparison.
- `MAX_LOOPS_OVERRIDE=1` runs a short check. Short runs and diagnostic scoring with `--allow-incomplete` or `-n` omit group averages. For replay, use `--dump_pairs` and `--pair_list` in `eval/pairwise_eval.py` with identical video paths.

</details>

<a name="3-training"></a><a name="training-data-and-settings"></a>
<a name="stage-1"></a><a name="stage-2"></a>

## Training

The repository includes three example records per stage. Prepare your own training pairs using the formats below.

| Stage | Data format | Default GPUs | Launcher |
|---|---|---|---|
| 1. Pairwise SFT | [SFT sample](data/samples/sft_pairwise_cot.sample.jsonl) | 8 | [`sft.sh`](train/sft.sh) |
| 2. MC-GRPO | [GRPO sample](data/samples/grpo_pairwise.sample.jsonl) | 24 training + 8 rollout | [`mc_grpo.sh`](train/mc_grpo.sh) |

[Training guide](train/README.md) · [Launcher defaults](train/README.md#launcher-defaults)

## Tests

Run `python -m unittest discover -s tests` for CPU tests covering sampling, score recovery, checkpoint validation, motion inputs and launcher arguments. Use the [two-video example](MODEL_CARD.md#compare-two-videos) to check CUDA inference.

## 📜 License and Acknowledgements

The original VersusQ code is licensed under [Apache-2.0](LICENSE). See the [ms-swift license](ms-swift/LICENSE) and [modification notes](ms-swift/MODIFICATIONS.md) for the bundled code. Model weights and datasets have separate terms. See the [model card](MODEL_CARD.md#licensing) and [dataset sources and notices](data/README.md).

We thank the authors of [ms-swift](https://github.com/modelscope/ms-swift), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo), [TRL](https://github.com/huggingface/trl), [vLLM](https://github.com/vllm-project/vllm), [DeepSpeed](https://github.com/microsoft/DeepSpeed), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and the evaluation datasets.

<a name="citation"></a>

## ✒️ Citation

If you use VersusQ in your research, please cite the paper.

```bibtex
@article{meng2026versusq,
  title={VersusQ: Pairwise Margin Reasoning for Generalizable Video Quality Assessment},
  author={Meng, Shibei and Yang, Binxin and Liu, Yuan and Zhang, Jiexuan and Lv, Zhengyao and Yin, Hubery and Xu, Qiang},
  journal={arXiv preprint arXiv:2605.21130},
  year={2026}
}
```
