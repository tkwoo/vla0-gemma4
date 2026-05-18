#!/usr/bin/env bash
# Shared environment defaults for public reproduction scripts.
#
# Set VLA0_ENV_FILE=/path/to/env if you already have a storage env file.
# Otherwise the scripts use local defaults under ./.storage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${VLA0_ENV_FILE:-}" && -f "${VLA0_ENV_FILE}" ]]; then
  # shellcheck source=/dev/null
  source "${VLA0_ENV_FILE}"
elif [[ -f "${ROOT_DIR}/vla0-storage.env" ]]; then
  # shellcheck source=/dev/null
  source "${ROOT_DIR}/vla0-storage.env"
fi

export VLA0_STORAGE_ROOT="${VLA0_STORAGE_ROOT:-${ROOT_DIR}/.storage}"
export HF_HOME="${HF_HOME:-${VLA0_STORAGE_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export VLA0_DATASETS_DIR="${VLA0_DATASETS_DIR:-${VLA0_STORAGE_ROOT}/datasets}"
export VLA0_MODELS_DIR="${VLA0_MODELS_DIR:-${VLA0_STORAGE_ROOT}/models}"
export VLA0_OUTPUTS_DIR="${VLA0_OUTPUTS_DIR:-${VLA0_STORAGE_ROOT}/outputs}"
export VLA0_LOGS_DIR="${VLA0_LOGS_DIR:-${VLA0_STORAGE_ROOT}/logs}"
export TORCH_HOME="${TORCH_HOME:-${VLA0_MODELS_DIR}/torch}"
export LIBERO_DATASET_DIR="${LIBERO_DATASET_DIR:-${VLA0_DATASETS_DIR}/HuggingFaceVLA/libero}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${VLA0_STORAGE_ROOT}/libero-config}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${VLA0_STORAGE_ROOT}/uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
