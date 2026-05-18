#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env.sh"

SUITE_NAME="${SUITE_NAME:-libero_spatial}"
MODEL_PATH="${MODEL_PATH:-${VLA0_OUTPUTS_DIR}/vla0_gemma4_lora_libero/model_last.pth}"
LOG_ROOT="${LOG_ROOT:-${VLA0_LOGS_DIR}/vla0-gemma4/${SUITE_NAME}_smoke_$(date +%Y%m%d_%H%M%S)}"
TASK_LIMIT="${TASK_LIMIT:-5}"
TASK_ID_COUNT="${TASK_ID_COUNT:-5}"
TASK_ID_INDEX="${TASK_ID_INDEX:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"
NUM_GPUS="${NUM_GPUS:-8}"
ENSEMBLE_PREDICTION="${ENSEMBLE_PREDICTION:-2}"
ACTION_HORIZON="${ACTION_HORIZON:-2}"
CUDA_VISIBLE_DEVICES_LIST="${CUDA_VISIBLE_DEVICES_LIST:-0,1,2,3,4,5,6,7}"
TASK_NAMES="${TASK_NAMES:-}"
NOT_SKIP_EVALUATED="${NOT_SKIP_EVALUATED:-0}"
NUM_STEPS="${NUM_STEPS:-0}"
GENERATE_ACTION_STEPS="${GENERATE_ACTION_STEPS:-${ACTION_HORIZON}}"

mkdir -p "${LOG_ROOT}"
export UV_NO_SYNC="${UV_NO_SYNC:-1}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/libs/RoboVerse:${ROOT_DIR}/libs/RoboVerse/libs/lerobot:${PYTHONPATH:-}"

if [[ -n "${TASK_NAMES}" ]]; then
  IFS=',' read -r -a TASKS <<<"${TASK_NAMES}"
else
  mapfile -t TASKS < <(
    uv run python - <<PY
from contextlib import redirect_stdout
import sys
with redirect_stdout(sys.stderr):
    from roboverse.evals.libero.eval import get_evaluation_tasks
    tasks = get_evaluation_tasks()["${SUITE_NAME}"]
for task in tasks[:${TASK_LIMIT}]:
    print(task)
PY
  )
fi

echo "VLA0-Gemma4 LIBERO smoke eval"
echo "Suite: ${SUITE_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Logs: ${LOG_ROOT}"
echo "Tasks: ${#TASKS[@]}"
echo "Task shard: ${TASK_ID_INDEX}/${TASK_ID_COUNT}"
echo "Episodes per task: total init states divided by TASK_ID_COUNT"
echo "Parallel jobs: ${MAX_PARALLEL}"
echo "Ensemble prediction: ${ENSEMBLE_PREDICTION}"
echo "Action horizon: ${ACTION_HORIZON}"
echo "Not skip evaluated: ${NOT_SKIP_EVALUATED}"
echo "Num steps: ${NUM_STEPS}"
echo "Generate action steps: ${GENERATE_ACTION_STEPS}"

running=0
job_index=0
failed=0

for task_name in "${TASKS[@]}"; do
  gpu="$((job_index % NUM_GPUS))"
  safe_task="${task_name//\//_}"
  log_file="${LOG_ROOT}/${safe_task}__shard_${TASK_ID_INDEX}_gpu_${gpu}.log"
  echo "[launch] gpu=${gpu} task=${task_name} shard=${TASK_ID_INDEX}/${TASK_ID_COUNT}"
  extra_args=()
  if [[ "${NOT_SKIP_EVALUATED}" == "1" ]]; then
    extra_args+=(--not_skip_evaluated)
  fi
  if [[ "${NUM_STEPS}" -gt 0 ]]; then
    extra_args+=(--num_steps "${NUM_STEPS}")
  fi
  (
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_LIST}" \
    VLA0_CUDA_DEVICE="${gpu}" \
    VLA0_GENERATE_ACTION_STEPS="${GENERATE_ACTION_STEPS}" \
    MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID=0 \
    PYOPENGL_PLATFORM=egl \
    uv run python eval/eval_libero.py \
      --model_path "${MODEL_PATH}" \
      --task_suite_name "${SUITE_NAME}" \
      --task_name "${task_name}" \
      --action_horizon "${ACTION_HORIZON}" \
      --ensemble_prediction "${ENSEMBLE_PREDICTION}" \
      --task_id_count "${TASK_ID_COUNT}" \
      --task_id_index "${TASK_ID_INDEX}" \
      --no-torch-compile \
      "${extra_args[@]}"
  ) >"${log_file}" 2>&1 &

  running="$((running + 1))"
  job_index="$((job_index + 1))"
  if [[ "${running}" -ge "${MAX_PARALLEL}" ]]; then
    if ! wait -n; then
      failed=1
    fi
    running="$((running - 1))"
  fi
done

while [[ "${running}" -gt 0 ]]; do
  if ! wait -n; then
    failed=1
  fi
  running="$((running - 1))"
done

if [[ "${failed}" -ne 0 ]]; then
  echo "Smoke eval failed. Inspect logs under ${LOG_ROOT}" >&2
  exit 1
fi

echo "Smoke eval completed."
echo "Logs: ${LOG_ROOT}"
