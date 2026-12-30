#!/usr/bin/env bash
# Stage 2: MC-GRPO (margin-coupled GRPO), one 8-GPU vLLM rollout node + three 8-GPU training nodes.
#   reward = margin_regression_mse (exp(-alpha * squared error) between the head prediction and the signed margin) + 0.2 * format
#   The regression head keeps training during GRPO (GRPO_TRAIN_REGRESSION_HEAD=1, auxiliary regression weight 0.1 via GRPO_REGRESSION_AUX_WEIGHT); rollouts stop at <answer>.
#
# First build the shared motion manifest and seed the projector as described in train/README.md.
# Use the same absolute GRPO_RUN_DIR on every node, or set MOTION_MANIFEST and MOTION_MLP_STATE explicitly.
# 1) Rollout node:
#      SFT_CHECKPOINT=<sft checkpoint> VLLM_NODE_IP=<this node's IP> bash train/mc_grpo.sh server
# 2) Each training node (NODE_RANK=0,1,2):
#      SFT_CHECKPOINT=<sft checkpoint> GRPO_DATASET=<grpo.jsonl> VLLM_NODE_IP=<rollout IP> \
#      MASTER_ADDR=<training rank-0 IP> NODE_RANK=<i> NNODES=3 bash train/mc_grpo.sh train
# Resume: keep GRPO_RUN_DIR unchanged and set RESUME_FROM_CHECKPOINT=<run>/checkpoint-N
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

MODE="${1:?Usage: bash $0 <server|train>}"
[[ "${MODE}" = server || "${MODE}" = train ]] || { echo "mode must be server or train" >&2; exit 1; }
: "${SFT_CHECKPOINT:?Please set SFT_CHECKPOINT}"
: "${VLLM_NODE_IP:?Please set VLLM_NODE_IP}"
# Not VLLM_PORT: vLLM reads that name as the base port for its own engine sockets,
# which sends the data-parallel engines into an endless rebind loop against the server.
ROLLOUT_PORT="${ROLLOUT_PORT:-15188}"
unset VLLM_PORT
# Network interface for cross-node communication (pick the right one on multi-NIC machines, e.g. bond1 / eth0)
[ -n "${NCCL_SOCKET_IFNAME:-}" ] && export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME}}"

export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-229376}"
export MOTION_MLP_LR="${MOTION_MLP_LR:-1e-5}"
export MARGIN_REGRESSION_HEAD_LR="${MARGIN_REGRESSION_HEAD_LR:-1e-5}"
export GRPO_TRAIN_REGRESSION_HEAD="${GRPO_TRAIN_REGRESSION_HEAD:-1}"
export GRPO_REGRESSION_AUX_WEIGHT="${GRPO_REGRESSION_AUX_WEIGHT:-0.1}"
export GRPO_ENTROPY_COEFF=0
RUN_DIR="${GRPO_RUN_DIR:-${CKPT_ROOT}/grpo/run-3node}"

# Never replace the trained SFT projector with fresh weights at the GRPO transition.
export VERSUSQ_REQUIRE_MOTION_WEIGHTS=1
export MOTION_MANIFEST="${MOTION_MANIFEST:-${RUN_DIR}/motion_manifest.json}"
export MOTION_MLP_STATE="${MOTION_MLP_STATE:-${RUN_DIR}/motion_mlp_state.json}"
for var in MOTION_MANIFEST MOTION_MLP_STATE; do
    if [[ "${!var}" != /* || ! -f "${!var}" || ! -r "${!var}" ]]; then
        echo "${var} must be an absolute path to a readable shared file: ${!var}" >&2
        exit 1
    fi
done

if [ "${MODE}" = "server" ]; then
    export VERSUSQ_VLLM_PLUGIN=1
    unset WORLD_SIZE RANK LOCAL_RANK GROUP_RANK LOCAL_WORLD_SIZE
    export MASTER_ADDR=127.0.0.1
    # The prefill token budget is raised to max_model_len so a prompt is embedded in one
    # pass: the motion plugin reads each block's feature index from its first tokens, and a
    # chunk boundary falling inside a block would strand those tokens in an earlier chunk.
    exec swift rollout \
        --model "${SFT_CHECKPOINT}" \
        --torch_dtype bfloat16 \
        --vllm_gpu_memory_utilization 0.9 \
        --vllm_max_model_len 32768 \
        --vllm_data_parallel_size "${VLLM_DP_SIZE:-8}" \
        --vllm_engine_kwargs '{"max_num_batched_tokens": 32768, "long_prefill_token_threshold": 32768}' \
        --port "${ROLLOUT_PORT}" \
        --vllm_mm_processor_cache_gb 0
fi

: "${GRPO_DATASET:?Please set GRPO_DATASET (see train/README.md#data-format)}"
: "${MASTER_ADDR:?Please set MASTER_ADDR}"
: "${NODE_RANK:?Please set NODE_RANK}"
export NNODES="${NNODES:-3}" NODE_RANK MASTER_PORT="${MASTER_PORT:-11418}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
# Training nodes must reach vLLM / rank 0 directly, bypassing any proxy
export no_proxy="${VLLM_NODE_IP},${MASTER_ADDR},localhost,127.0.0.1" NO_PROXY="${VLLM_NODE_IP},${MASTER_ADDR},localhost,127.0.0.1"

GRPO_SAMPLE_SIZE="${GRPO_SAMPLE_SIZE:-60000}"
[[ "${GRPO_SAMPLE_SIZE}" =~ ^[1-9][0-9]*$ ]] || { echo "GRPO_SAMPLE_SIZE must be a positive integer" >&2; exit 1; }
mkdir -p "${RUN_DIR}"
set --
if [ -n "${RESUME_FROM_CHECKPOINT:-}" ]; then
    set -- --resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}"
fi
echo "sft=${SFT_CHECKPOINT} data=${GRPO_DATASET}#${GRPO_SAMPLE_SIZE} nodes=${NNODES} rank=${NODE_RANK} rollout=${VLLM_NODE_IP}:${ROLLOUT_PORT} out=${RUN_DIR}"

swift rlhf \
    --rlhf_type grpo \
    --model "${SFT_CHECKPOINT}" \
    --train_type full \
    --dataset "${GRPO_DATASET}#${GRPO_SAMPLE_SIZE}" \
    --dataset_shuffle true \
    --seed 42 \
    --data_seed 42 \
    --padding_free false \
    --eval_strategy no \
    --reward_funcs margin_regression_mse format \
    --reward_weights 1.0 0.2 \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --freeze_vit true \
    --freeze_aligner false \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-6 \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --attn_impl flash_attn \
    --save_steps 500 \
    --save_total_limit 20 \
    --logging_steps 5 \
    --max_length 262144 \
    --max_completion_length 1024 \
    --temperature 0.9 \
    --num_generations 4 \
    --beta 0 \
    --deepspeed zero2 \
    --output_dir "${RUN_DIR}" \
    --dataloader_num_workers 4 \
    --log_completions true \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host "${VLLM_NODE_IP}" \
    --vllm_server_port "${ROLLOUT_PORT}" \
    --async_generate true \
    --stop_words '<answer>' \
    "$@"
