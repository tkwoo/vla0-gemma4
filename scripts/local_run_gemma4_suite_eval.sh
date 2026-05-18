#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env.sh"

SUITE_NAME="${SUITE_NAME:-libero_spatial}"
MODEL_PATH="${MODEL_PATH:-${VLA0_OUTPUTS_DIR}/vla0_gemma4_libero/model_last.pth}"
LOG_ROOT="${VLA0_LOGS_DIR}/vla0-gemma4/${SUITE_NAME}_$(date +%Y%m%d_%H%M%S)"
MAX_PARALLEL="${MAX_PARALLEL:-32}"
NUM_GPUS="${NUM_GPUS:-8}"
TASK_ID_COUNT="${TASK_ID_COUNT:-10}"
ENSEMBLE_PREDICTION="${ENSEMBLE_PREDICTION:-8}"
ACTION_HORIZON="${ACTION_HORIZON:-1}"
CUDA_VISIBLE_DEVICES_LIST="${CUDA_VISIBLE_DEVICES_LIST:-0,1,2,3,4,5,6,7}"

mkdir -p "${LOG_ROOT}"
export UV_NO_SYNC="${UV_NO_SYNC:-1}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/libs/RoboVerse:${ROOT_DIR}/libs/RoboVerse/libs/lerobot:${PYTHONPATH:-}"

mapfile -t TASKS < <(
  uv run python - <<PY
from contextlib import redirect_stdout
import sys
with redirect_stdout(sys.stderr):
    from roboverse.evals.libero.eval import get_evaluation_tasks
    tasks = get_evaluation_tasks()["${SUITE_NAME}"]
for task in tasks:
    print(task)
PY
)

echo "VLA0-Gemma4 LIBERO eval"
echo "Suite: ${SUITE_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Logs: ${LOG_ROOT}"
echo "Parallel jobs: ${MAX_PARALLEL}"
echo "GPUs: ${NUM_GPUS}"
echo "Task shards: ${TASK_ID_COUNT}"
echo "Ensemble prediction: ${ENSEMBLE_PREDICTION}"
echo "Action horizon: ${ACTION_HORIZON}"

running=0
job_index=0

for task_name in "${TASKS[@]}"; do
  for shard in $(seq 0 "$((TASK_ID_COUNT - 1))"); do
    gpu="$((job_index % NUM_GPUS))"
    log_file="${LOG_ROOT}/${task_name}__shard_${shard}_gpu_${gpu}.log"
    echo "[launch] gpu=${gpu} task=${task_name} shard=${shard}/${TASK_ID_COUNT}"
    (
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_LIST}" \
      VLA0_CUDA_DEVICE="${gpu}" \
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
        --task_id_index "${shard}" \
        --no-torch-compile
    ) >"${log_file}" 2>&1 &

    running="$((running + 1))"
    job_index="$((job_index + 1))"
    if [ "${running}" -ge "${MAX_PARALLEL}" ]; then
      wait -n || true
      running="$((running - 1))"
    fi
  done
done

while [ "${running}" -gt 0 ]; do
  wait -n || true
  running="$((running - 1))"
done

echo "All ${SUITE_NAME} eval jobs completed."
echo "Logs: ${LOG_ROOT}"
