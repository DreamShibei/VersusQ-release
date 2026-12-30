#!/usr/bin/env bash
# Shared environment variables for VersusQ training (sourced by sft.sh / mc_grpo.sh).
# Pass paths through environment variables; never hard-code secrets or internal addresses here.

VERSUSQ_ROOT="${VERSUSQ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-${VERSUSQ_ROOT}/data}"
# Base model: local directory or Hugging Face model id
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
CKPT_ROOT="${CKPT_ROOT:-${VERSUSQ_ROOT}/ckpt}"

# SFT can start from a base model. MC-GRPO requires saved motion weights.
unset VERSUSQ_REQUIRE_MOTION_WEIGHTS VERSUSQ_VLLM_PLUGIN

# Training uses 8 uniformly sampled frames and up to 64 SlowFast frames.
export VIDEO_MIN_PIXELS="${VIDEO_MIN_PIXELS:-147456}"
export FPS_MIN_FRAMES="${FPS_MIN_FRAMES:-8}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-8}"

# SlowFast motion encoder (precomputed features live in MOTION_FEATURE_DIR; see eval/precompute_slowfast_features.py)
export USE_MOTION_ENCODER=true
export MOTION_FRAME_SIZE="${MOTION_FRAME_SIZE:-224}"
export MOTION_MAX_FRAMES="${MOTION_MAX_FRAMES:-64}"
export MOTION_TOKEN_ID="${MOTION_TOKEN_ID:-151669}"      # unused reserved token in the Qwen3-VL vocabulary
export MOTION_IDX_BASE="${MOTION_IDX_BASE:-151670}"      # the next 256 reserved ids encode the feature index
export MOTION_FEATURE_DIR="${MOTION_FEATURE_DIR:-${DATA_ROOT}/slowfast_features/LSVQ_64f}"

# Margin regression head (two-layer MLP on the hidden state of the 0 after <answer>)
export MARGIN_REGRESSION_LOSS="${MARGIN_REGRESSION_LOSS:-mse}"
export MARGIN_REGRESSION_BETA="${MARGIN_REGRESSION_BETA:-1.0}"
export MARGIN_REGRESSION_MLP_HIDDEN="${MARGIN_REGRESSION_MLP_HIDDEN:-2048}"
export MARGIN_REGRESSION_DROPOUT="${MARGIN_REGRESSION_DROPOUT:-0.1}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
