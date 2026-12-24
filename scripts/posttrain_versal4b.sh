#!/usr/bin/env bash
# Post-training launcher for Versal-4B (compact 38/20 dense nojoint EEF + gripper).
# Usage:
#   MODEL_PATH=/path/to/versal4b DATASET_LIST_FILE=/path/to/my_datasets.yaml \
#     bash scripts/posttrain_versal4b.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
TORCHRUN="${TORCHRUN:-$(command -v torchrun)}"
source "${SCRIPT_DIR}/distributed_runtime.sh"
uam_configure_distributed

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your Versal-4B or Versal-9B release directory}"
DATASET_CONFIG_FILE="${DATASET_CONFIG_FILE:-${PROJECT_ROOT}/configs/datasets/posttrain_versal_vla.yaml}"
export DATASET_LIST_FILE="${DATASET_LIST_FILE:-${PROJECT_ROOT}/configs/datasets/example_dataset.yaml}"
DATASET_GROUP="${DATASET_GROUP:-verse_posttrain}"
EXP_NAME="${EXP_NAME:-versal4b_posttrain}"
BASE_RESULT_DIR="${BASE_RESULT_DIR:-${PROJECT_ROOT}/outputs}"
RUN_DIR="${RUN_DIR:-${BASE_RESULT_DIR}/${EXP_NAME}}"
TOTAL_STEPS="${TOTAL_STEPS:-20000}"
SAVE_EVERY="${SAVE_EVERY:-2000}"
NUM_WORKERS="${NUM_WORKERS:-8}"

export UAM_ACTION_STATS_PATH="${UAM_ACTION_STATS_PATH:-${RUN_DIR}/action_stats.json}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Speed-critical training flags (identical to production Versal-4B throughput)
export UAM_QWEN35_SPEED="${UAM_QWEN35_SPEED:-inference}"
if (( NNODES > 1 || NPROC_PER_NODE == 1 )); then export UAM_FSDP_WRAP="${UAM_FSDP_WRAP:-layer}"; else export UAM_FSDP_WRAP="${UAM_FSDP_WRAP:-root}"; fi
export UAM_REPEAT_FLASH_ATTENTION="${UAM_REPEAT_FLASH_ATTENTION:-1}"
export UAM_QWEN35_GVA="${UAM_QWEN35_GVA:-1}"
export UAM_QWEN35_SCAN_PARTITION="${UAM_QWEN35_SCAN_PARTITION:-1}"
export UAM_QWEN35_LOCAL_GDN="${UAM_QWEN35_LOCAL_GDN:-1}"
export UAM_QWEN35_COMPACT_ADALN="${UAM_QWEN35_COMPACT_ADALN:-1}"
export UAM_QWEN35_DENSE_ADALN="${UAM_QWEN35_DENSE_ADALN:-1}"
export UAM_QWEN35_FUSED_PARTITION="${UAM_QWEN35_FUSED_PARTITION:-1}"
export UAM_QWEN35_FUSED_SWIGLU="${UAM_QWEN35_FUSED_SWIGLU:-1}"
export UAM_QWEN35_TRAIN_KERNELS="${UAM_QWEN35_TRAIN_KERNELS:-batched}"
export UAM_QWEN35_TRAIN_GDN="${UAM_QWEN35_TRAIN_GDN:-varlen}"
export UAM_QWEN35_TRAIN_FUSED_NORM="${UAM_QWEN35_TRAIN_FUSED_NORM:-1}"
export UAM_QWEN35_TRAIN_ROUTING="${UAM_QWEN35_TRAIN_ROUTING:-1}"
export UAM_PACK_OWNED_STATE="${UAM_PACK_OWNED_STATE:-1}"
export UAM_VIDEO_DECODER_THREADS="${UAM_VIDEO_DECODER_THREADS:-1}"
export UAM_VIDEO_PRELOAD_MAX_MB="${UAM_VIDEO_PRELOAD_MAX_MB:-8}"
export UAM_VERSE_BATCH_FRAME_COLUMNS="${UAM_VERSE_BATCH_FRAME_COLUMNS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export UAM_VERSE_LANCE_CACHE_MIB="${UAM_VERSE_LANCE_CACHE_MIB:-3072}"
export UAM_VERSE_KEEP_LANCE_SESSION="${UAM_VERSE_KEEP_LANCE_SESSION:-1}"
export UAM_VERSE_KEEP_LANCE_TABLES="${UAM_VERSE_KEEP_LANCE_TABLES:-1}"
export UAM_VERSE_DECODER_CACHE_MAX="${UAM_VERSE_DECODER_CACHE_MAX:-2}"
export UAM_VERSE_TRIM_EVERY="${UAM_VERSE_TRIM_EVERY:-512}"
export UAM_VERSE_RECYCLE_EVERY="${UAM_VERSE_RECYCLE_EVERY:-2048}"
export UAM_VERSE_RECYCLE_RSS_MIB="${UAM_VERSE_RECYCLE_RSS_MIB:-16384}"
export TOKIO_WORKER_THREADS="${TOKIO_WORKER_THREADS:-4}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export LANCE_CPU_THREADS="${LANCE_CPU_THREADS:-4}"
export LANCE_IO_THREADS="${LANCE_IO_THREADS:-8}"
export UAM_TRAIN_GC_EVERY="${UAM_TRAIN_GC_EVERY:-1000}"
export UAM_FUSED_ADAMW="${UAM_FUSED_ADAMW:-1}"
export UAM_DISABLE_EMA="${UAM_DISABLE_EMA:-1}"
export UAM_LOG_STEP_TIMING="${UAM_LOG_STEP_TIMING:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SERIALIZE_CHECKPOINT_LOAD="${SERIALIZE_CHECKPOINT_LOAD:-1}"
export STAGE_MODEL_ON_GPU="${STAGE_MODEL_ON_GPU:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

uam_validate_visible_gpus
mkdir -p "${RUN_DIR}/checkpoints" "${BASE_RESULT_DIR}/wandb"

ACTION_DIMS="$("${PYTHON}" -m data.verse.action_dimensions --dataset-config "${DATASET_CONFIG_FILE}" --dataset-group "${DATASET_GROUP}")"
read -r ACTION_DIM PROPRIO_DIM <<< "${ACTION_DIMS}"
echo "Post-training slots for ${MODEL_PATH}: action_dim=${ACTION_DIM}, proprio_dim=${PROPRIO_DIM}"

# Transfer frozen pretrained normalization quantiles from MODEL_PATH when available.
PRETRAINED_STATS="${PRETRAINED_STATS:-${MODEL_PATH}/action_stats.json}"
if [[ ! -f "${UAM_ACTION_STATS_PATH}" || "${FORCE_ACTION_STATS:-0}" == "1" ]]; then
  if [[ -f "${PRETRAINED_STATS}" && "${RECOMPUTE_STATS:-0}" != "1" ]]; then
    "${PYTHON}" -m data.verse.transfer_stats \
      --pretrained-stats "${PRETRAINED_STATS}" \
      --dataset-config "${DATASET_CONFIG_FILE}" --dataset-group "${DATASET_GROUP}" \
      --output "${UAM_ACTION_STATS_PATH}" ${FORCE_ACTION_STATS:+--force}
  else
    source "${SCRIPT_DIR}/stats_runtime.sh"
    uam_configure_stats_runtime
    uam_run_action_stats "${PYTHON}" -m data.verse.prepare_unified_stats \
      --dataset-config "${DATASET_CONFIG_FILE}" --dataset-group "${DATASET_GROUP}" \
      --output "${UAM_ACTION_STATS_PATH}" --num-workers "${STATS_NUM_WORKERS}" --force
  fi
fi

RESUME_ARGS=()
if [[ -n "${RESUME_FROM:-}" ]]; then RESUME_ARGS+=(--resume_from "${RESUME_FROM}"); fi

"${TORCHRUN}" "${TORCHRUN_ARGS[@]}" \
  train/posttrain.py \
  --model_family uam_qwen35 --model_path "${MODEL_PATH}" \
  --layer_module Qwen35MoTDecoderLayer --vit_patch_size 32 \
  --llm_qk_norm True --tie_word_embeddings True --interpolate_pos False \
  --finetune_from_hf False --auto_resume "${AUTO_RESUME:-True}" \
  --resume_model_only "${RESUME_MODEL_ONLY:-True}" \
  "${RESUME_ARGS[@]}" \
  --dataset_config_file "${DATASET_CONFIG_FILE}" \
  --lr "${LR:-1e-5}" --vlm_lr "${VLM_LR:-1e-5}" --action_lr "${ACTION_LR:-1e-4}" \
  --lr_scheduler cosine --min_lr 1e-6 --warmup_steps "${WARMUP_STEPS:-500}" \
  --num_workers "${NUM_WORKERS}" --use_flex "${USE_FLEX:-True}" \
  --prefetch_factor "${PREFETCH_FACTOR:-4}" \
  --activation_checkpointing "${ACTIVATION_CHECKPOINTING:-False}" \
  --expected_num_tokens "${EXPECTED_NUM_TOKENS:-5000}" \
  --max_num_tokens "${MAX_NUM_TOKENS:-5500}" \
  --max_num_tokens_per_sample "${MAX_NUM_TOKENS_PER_SAMPLE:-5500}" \
  --prefer_buffer_before "${PREFER_BUFFER_BEFORE:-5000}" \
  --num_shard "${NUM_SHARD}" --num_replicate "${NUM_REPLICATE}" --sharding_strategy "${SHARDING_STRATEGY}" \
  --wandb_project "${WANDB_PROJECT:-versal}" --wandb_name "${EXP_NAME}" \
  --wandb_dir "${BASE_RESULT_DIR}/wandb" --wandb_offline "${WANDB_OFFLINE:-True}" \
  --log_every "${LOG_EVERY:-10}" --save_every "${SAVE_EVERY}" --total_steps "${TOTAL_STEPS}" \
  --action_dim "${ACTION_DIM}" --max_action_lens 50 --action_hidden_size 1024 --action_intermediate_size 4096 \
  --use_proprio True --proprio_dim "${PROPRIO_DIM}" --use_intrinsic True --intrinsic_dim 4 \
  --use_wrist_extrinsic True --wrist_extrinsic_dim 9 --use_wrist_intrinsic True --wrist_intrinsic_dim 4 \
  --moe_act True --action_pred True --action_flow_sampling beta \
  --action_repeat_sampling "${ACTION_REPEAT_SAMPLING:-combined}" \
  --action_noise_repeats "${ACTION_NOISE_REPEATS:-8}" --action_adaln True \
  --visual_gen False --visual_und True --use_ce_loss False --use_mse_loss True \
  --text_cond_dropout_prob "${TEXT_COND_DROPOUT_PROB:-0.1}" \
  --vit_cond_dropout_prob 0.0 --vae_cond_dropout_prob 0.0 \
  --freeze_llm False --freeze_vae True --freeze_und False --freeze_vit False \
  --results_dir "${RUN_DIR}" --checkpoint_dir "${RUN_DIR}/checkpoints" "$@"
