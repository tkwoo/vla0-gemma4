#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env.sh"

DEVICES="${DEVICES:-0,1,2,3,4,5,6,7}"
CONFIG="${CONFIG:-configs/vla0_gemma4_libero.yaml}"
EXP_CFG_OPTS="${EXP_CFG_OPTS:-}"

export UV_NO_SYNC="${UV_NO_SYNC:-1}"
export HF_HOME="${HF_HOME}"
export UV_CACHE_DIR="${UV_CACHE_DIR}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT}"
export VLA0_RUNS_DIR="${VLA0_RUNS_DIR:-${VLA0_OUTPUTS_DIR}}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/libs/RoboVerse:${ROOT_DIR}/libs/RoboVerse/libs/lerobot:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# This script is normally launched with 8 DDP ranks. PyTorch applies
# TORCHINDUCTOR_COMPILE_THREADS per rank, so a default of 8 creates 64 compile
# workers and can exhaust Codex process/session limits. Keep the default total
# compile-worker budget near 8 by using 1 per rank; callers may still override.
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"

uv run python -m rv_train.train \
  --exp-config "${CONFIG}" \
  --exp-cfg-opts "${EXP_CFG_OPTS}" \
  --devices "${DEVICES}" \
  "$@"
