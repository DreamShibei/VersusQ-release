#!/usr/bin/env bash
# Stage 1: pairwise margin SFT (hybrid CoT + regression head) on a single 8-GPU node.
#   NTP loss on the <think>...</think> part, MSE on the regression head applied to the 0 after <answer>, mixed by weight.
#
# Usage:
#   SFT_DATASET=/path/to/pairwise_cot_sft.jsonl bash train/sft.sh
# Output: ${CKPT_ROOT}/sft/run-<timestamp>/v*/checkpoint-*
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
unset MOTION_MANIFEST MOTION_MLP_STATE

: "${SFT_DATASET:?Please set SFT_DATASET (see train/README.md#data-format)}"
[ -f "${SFT_DATASET}" ] || { echo "File not found: ${SFT_DATASET}"; exit 1; }

export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-262144}"
export MOTION_MLP_LR="${MOTION_MLP_LR:-1e-4}"
export MARGIN_REGRESSION_HEAD_LR="${MARGIN_REGRESSION_HEAD_LR:-1e-4}"
export HYBRID_COT_NTP_WEIGHT="${HYBRID_COT_NTP_WEIGHT:-1.0}"
export HYBRID_COT_REG_WEIGHT="${HYBRID_COT_REG_WEIGHT:-0.5}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE=8 NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT:-29500}"

RUN_DIR="${CKPT_ROOT}/sft/run-$(date +%Y%m%d-%H%M%S)"
mkdir -p "${RUN_DIR}"
echo "base=${BASE_MODEL}  data=${SFT_DATASET}  out=${RUN_DIR}"

swift sft \
    --model "${BASE_MODEL}" \
    --train_type full \
    --dataset_shuffle true \
    --seed 42 \
    --data_seed 42 \
    --padding_free false \
    --split_dataset_ratio 0 \
    --dataset "${SFT_DATASET}" \
    --torch_dtype bfloat16 \
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}" \
    --freeze_vit true \
    --freeze_aligner false \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-5 \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --eval_strategy no \
    --save_steps 1000 \
    --save_total_limit 50 \
    --logging_steps 5 \
    --max_length 32768 \
    --deepspeed zero2 \
    --output_dir "${RUN_DIR}" \
    --dataloader_num_workers 4 \
    --truncation_strategy delete \
    --loss_type hybrid_cot_regression \
    --loss_scale cot_regression \
    --remove_unused_columns false

echo "SFT finished. Latest checkpoint:"
find "${RUN_DIR}" -maxdepth 2 -type d -name 'checkpoint-*' -print |
    awk -F'checkpoint-' '$NF ~ /^[0-9]+$/ && (!latest || $NF + 0 > step) { step=$NF + 0; latest=$0 } END { if (latest) print latest }'
