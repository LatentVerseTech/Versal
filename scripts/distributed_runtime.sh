#!/usr/bin/env bash
# Shared distributed launcher configuration for single-node and multi-node Versal post-training.
uam_configure_distributed() {
  PLATFORM_NNODES="${WORLD_SIZE:-}"
  PLATFORM_NODE_RANK="${RANK:-}"
  NNODES="${NNODES:-${PLATFORM_NNODES:-${SLURM_NNODES:-1}}}"
  NPROC_PER_NODE="${NPROC_PER_NODE:-$(${PYTHON:-python3} -c 'import torch; print(max(1, torch.cuda.device_count()))' 2>/dev/null || echo 1)}"
  NODE_RANK="${NODE_RANK:-${PLATFORM_NODE_RANK:-${SLURM_NODEID:-0}}}"
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
  MASTER_PORT="${MASTER_PORT:-23456}"
  WORLD_SIZE_EXPECTED=$((NNODES * NPROC_PER_NODE))
  if (( NNODES > 1 )); then
    SHARDING_STRATEGY="${SHARDING_STRATEGY:-HYBRID_SHARD}"
  else
    SHARDING_STRATEGY="${SHARDING_STRATEGY:-FULL_SHARD}"
  fi
  case "${SHARDING_STRATEGY}" in
    HYBRID_SHARD)
      NUM_SHARD="${NUM_SHARD:-${NPROC_PER_NODE}}"
      NUM_REPLICATE="${NUM_REPLICATE:-${NNODES}}" ;;
    FULL_SHARD)
      NUM_SHARD="${NUM_SHARD:-${WORLD_SIZE_EXPECTED}}"
      NUM_REPLICATE="${NUM_REPLICATE:-1}" ;;
    *) echo "Supported SHARDING_STRATEGY: FULL_SHARD, HYBRID_SHARD." >&2; return 1 ;;
  esac
  STATS_COORD_PORT="${STATS_COORD_PORT:-$((MASTER_PORT + 1))}"
  STATS_COORD_TIMEOUT="${STATS_COORD_TIMEOUT:-86400}"
  if (( NNODES > 1 )); then
    TORCHRUN_ARGS=(--nnodes="${NNODES}" --node_rank="${NODE_RANK}"
      --nproc_per_node="${NPROC_PER_NODE}" --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}")
  else
    TORCHRUN_ARGS=(--standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}")
  fi
  UAM_STATS_COORDINATE=$((NNODES > 1))
  export NNODES NODE_RANK NPROC_PER_NODE MASTER_ADDR MASTER_PORT STATS_COORD_PORT STATS_COORD_TIMEOUT
  unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
}

uam_validate_visible_gpus() {
  local visible
  visible="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count())')" || return
  (( NPROC_PER_NODE <= visible )) || {
    echo "NPROC_PER_NODE=${NPROC_PER_NODE} exceeds visible GPUs (${visible})." >&2; return 1;
  }
  echo "Launching Versal post-training: node=${NODE_RANK}/${NNODES}, GPUs/node=${NPROC_PER_NODE}, world_size=${WORLD_SIZE_EXPECTED}"
  echo "FSDP: ${SHARDING_STRATEGY}, num_shard=${NUM_SHARD}, num_replicate=${NUM_REPLICATE}"
}
