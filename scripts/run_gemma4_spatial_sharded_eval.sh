#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env.sh"

SUITE_NAME="${SUITE_NAME:-libero_spatial}"
MODEL_PATH="${MODEL_PATH:-${VLA0_OUTPUTS_DIR}/vla0_gemma4_broad_lora_libero/model_0.pth}"
LOG_STAMP="${LOG_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_RUN_NAME="${LOG_RUN_NAME:-${RUN_NAME:-}}"
if [[ -z "${LOG_ROOT:-}" ]]; then
  if [[ -n "${LOG_RUN_NAME}" ]]; then
    safe_log_run_name="${LOG_RUN_NAME//\//_}"
    safe_log_run_name="${safe_log_run_name// /_}"
    LOG_ROOT="${VLA0_LOGS_DIR}/vla0-gemma4/${SUITE_NAME}_sharded_${safe_log_run_name}_${LOG_STAMP}"
  else
    LOG_ROOT="${VLA0_LOGS_DIR}/vla0-gemma4/${SUITE_NAME}_sharded_${LOG_STAMP}"
  fi
fi
TASK_LIMIT="${TASK_LIMIT:-5}"
TASK_ID_COUNT="${TASK_ID_COUNT:-50}"
SHARD_START="${SHARD_START:-0}"
SHARD_COUNT="${SHARD_COUNT:-10}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"
ENSEMBLE_PREDICTION="${ENSEMBLE_PREDICTION:-1}"
ACTION_HORIZON="${ACTION_HORIZON:-8}"
GENERATE_ACTION_STEPS="${GENERATE_ACTION_STEPS:-${ACTION_HORIZON}}"
NUM_STEPS="${NUM_STEPS:-0}"
CUDA_VISIBLE_DEVICES_LIST="${CUDA_VISIBLE_DEVICES_LIST:-0,1,2,3,4,5,6,7}"
GPU_IDS="${GPU_IDS:-}"
GPU_ID_ARRAY=()
if [[ -n "${GPU_IDS}" ]]; then
  IFS=',' read -r -a GPU_ID_ARRAY <<<"${GPU_IDS}"
fi
DEFAULT_NUM_GPUS=8
if [[ "${#GPU_ID_ARRAY[@]}" -gt 0 ]]; then
  DEFAULT_NUM_GPUS="${#GPU_ID_ARRAY[@]}"
fi
NUM_GPUS="${NUM_GPUS:-${DEFAULT_NUM_GPUS}}"
GPU_WORKERS="${GPU_WORKERS:-$(( NUM_GPUS < MAX_PARALLEL ? NUM_GPUS : MAX_PARALLEL ))}"
TASK_NAMES="${TASK_NAMES:-}"
NOT_SKIP_EVALUATED="${NOT_SKIP_EVALUATED:-1}"
JOB_ORDER="${JOB_ORDER:-interleaved}"
SAVE_VIDEO="${SAVE_VIDEO:-1}"
SAVE_ALL_DATA="${SAVE_ALL_DATA:-0}"
DEBUG_ACTIONS="${DEBUG_ACTIONS:-0}"
DEBUG_ACTIONS_LIMIT="${DEBUG_ACTIONS_LIMIT:-4}"
LANGUAGE_INSTRUCTION_OVERRIDE="${LANGUAGE_INSTRUCTION_OVERRIDE:-}"

mkdir -p "${LOG_ROOT}"
export UV_NO_SYNC="${UV_NO_SYNC:-1}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/libs/RoboVerse:${ROOT_DIR}/libs/RoboVerse/libs/lerobot:${ROOT_DIR}/libs/LIBERO:${PYTHONPATH:-}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ -z "${MUJOCO_EGL_DEVICE_ID:-}" ]]; then
  MUJOCO_EGL_DEVICE_ID="0"
fi
export MUJOCO_EGL_DEVICE_ID
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

if [[ -n "${TASK_NAMES}" ]]; then
  IFS=',' read -r -a TASKS <<<"${TASK_NAMES}"
else
  tasks_file="$(mktemp)"
  if ! uv run python - <<PY >"${tasks_file}"; then
from contextlib import redirect_stdout
import sys
with redirect_stdout(sys.stderr):
    from roboverse.evals.libero.eval import get_evaluation_tasks
    tasks = get_evaluation_tasks()["${SUITE_NAME}"]
for task in tasks[:${TASK_LIMIT}]:
    print(task)
PY
    rm -f "${tasks_file}"
    echo "Failed to discover tasks for ${SUITE_NAME}" >&2
    exit 1
  fi
  mapfile -t TASKS <"${tasks_file}"
  rm -f "${tasks_file}"
fi

if [[ "${#TASKS[@]}" -eq 0 ]]; then
  echo "No tasks discovered for ${SUITE_NAME}; aborting eval." >&2
  exit 1
fi

eval_root="${MODEL_PATH}"
if [[ "${ACTION_HORIZON}" != "0" ]]; then
  eval_root="${eval_root}_ah_${ACTION_HORIZON}"
fi
if [[ "${ENSEMBLE_PREDICTION}" -gt 1 ]]; then
  eval_root="${eval_root}_ens_pred_${ENSEMBLE_PREDICTION}"
fi
if [[ "${NUM_STEPS}" -gt 0 ]]; then
  eval_root="${eval_root}_num_steps_${NUM_STEPS}"
fi
if [[ "${SAVE_VIDEO}" != "1" ]]; then
  eval_root="${eval_root}_no_video"
fi
eval_root="${eval_root}_eval_libero/${SUITE_NAME}"

echo "VLA0-Gemma4 LIBERO sharded eval"
echo "Suite: ${SUITE_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Eval root: ${eval_root}"
echo "Logs: ${LOG_ROOT}"
echo "Tasks: ${#TASKS[@]}"
echo "Task id count: ${TASK_ID_COUNT}"
echo "Shard range: ${SHARD_START}..$((SHARD_START + SHARD_COUNT - 1))"
echo "Parallel jobs: ${MAX_PARALLEL}"
echo "Num GPUs: ${NUM_GPUS}"
echo "GPU workers: ${GPU_WORKERS}"
if [[ "${#GPU_ID_ARRAY[@]}" -gt 0 ]]; then
  echo "GPU ids: ${GPU_IDS}"
fi
echo "Ensemble prediction: ${ENSEMBLE_PREDICTION}"
echo "Action horizon: ${ACTION_HORIZON}"
echo "Generate action steps: ${GENERATE_ACTION_STEPS}"
echo "Num steps: ${NUM_STEPS}"
echo "Not skip evaluated: ${NOT_SKIP_EVALUATED}"
echo "Job order: ${JOB_ORDER}"
echo "Save video: ${SAVE_VIDEO}"
echo "Save all data: ${SAVE_ALL_DATA}"
echo "Debug actions: ${DEBUG_ACTIONS}"

JOB_TASKS=()
JOB_SHARDS=()
case "${JOB_ORDER}" in
  task_major)
    for task_name in "${TASKS[@]}"; do
      for shard in $(seq "${SHARD_START}" "$((SHARD_START + SHARD_COUNT - 1))"); do
        JOB_TASKS+=("${task_name}")
        JOB_SHARDS+=("${shard}")
      done
    done
    ;;
  interleaved)
    for shard in $(seq "${SHARD_START}" "$((SHARD_START + SHARD_COUNT - 1))"); do
      for task_name in "${TASKS[@]}"; do
        JOB_TASKS+=("${task_name}")
        JOB_SHARDS+=("${shard}")
      done
    done
    ;;
  *)
    echo "Invalid JOB_ORDER=${JOB_ORDER}. Use interleaved or task_major." >&2
    exit 2
    ;;
esac

failed_jobs_file="${LOG_ROOT}/failed_jobs.txt"
: >"${failed_jobs_file}"

run_job() {
  local task_name="$1"
  local shard="$2"
  local worker="$3"
  local gpu="$4"
  local safe_task="${task_name//\//_}"
  local log_file="${LOG_ROOT}/${safe_task}__shard_${shard}_worker_${worker}_gpu_${gpu}.log"
  local extra_args=()

  if [[ "${NOT_SKIP_EVALUATED}" == "1" ]]; then
    extra_args+=(--not_skip_evaluated)
  fi
  if [[ "${NUM_STEPS}" -gt 0 ]]; then
    extra_args+=(--num_steps "${NUM_STEPS}")
  fi
  if [[ "${SAVE_VIDEO}" != "1" ]]; then
    extra_args+=(--no-save-video)
  fi
  if [[ "${SAVE_ALL_DATA}" == "1" ]]; then
    extra_args+=(--save_all_data)
  fi
  if [[ -n "${LANGUAGE_INSTRUCTION_OVERRIDE}" ]]; then
    extra_args+=(--language_instruction_override "${LANGUAGE_INSTRUCTION_OVERRIDE}")
  fi

  echo "[launch] worker=${worker} gpu=${gpu} task=${task_name} shard=${shard}/${TASK_ID_COUNT}"
  if (
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_LIST}" \
    VLA0_CUDA_DEVICE="${gpu}" \
    VLA0_GENERATE_ACTION_STEPS="${GENERATE_ACTION_STEPS}" \
    VLA0_DEBUG_ACTIONS="${DEBUG_ACTIONS}" \
    VLA0_DEBUG_ACTIONS_LIMIT="${DEBUG_ACTIONS_LIMIT}" \
    MUJOCO_GL="${MUJOCO_GL}" \
    MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID}" \
    PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM}" \
    uv run python eval/eval_libero.py \
      --model_path "${MODEL_PATH}" \
      --task_suite_name "${SUITE_NAME}" \
      --task_name "${task_name}" \
      --action_horizon "${ACTION_HORIZON}" \
      --ensemble_prediction "${ENSEMBLE_PREDICTION}" \
      --task_id_count "${TASK_ID_COUNT}" \
      --task_id_index "${shard}" \
      --no-torch-compile \
      "${extra_args[@]}"
  ) >"${log_file}" 2>&1; then
    echo "[done] worker=${worker} gpu=${gpu} task=${task_name} shard=${shard}/${TASK_ID_COUNT}"
  else
    echo "[failed] worker=${worker} gpu=${gpu} task=${task_name} shard=${shard}/${TASK_ID_COUNT} log=${log_file}" >&2
    printf 'worker=%s gpu=%s task=%s shard=%s log=%s\n' "${worker}" "${gpu}" "${task_name}" "${shard}" "${log_file}" >>"${failed_jobs_file}"
  fi
}

run_gpu_worker() {
  local worker="$1"
  local gpu
  if [[ "${#GPU_ID_ARRAY[@]}" -gt 0 ]]; then
    gpu="${GPU_ID_ARRAY[$((worker % ${#GPU_ID_ARRAY[@]}))]}"
  else
    gpu="$((worker % NUM_GPUS))"
  fi
  local total_jobs="${#JOB_TASKS[@]}"
  local job_index

  for job_index in $(seq 0 "$((total_jobs - 1))"); do
    if [[ "$((job_index % GPU_WORKERS))" -ne "${worker}" ]]; then
      continue
    fi
    run_job "${JOB_TASKS[${job_index}]}" "${JOB_SHARDS[${job_index}]}" "${worker}" "${gpu}"
  done
}

worker_pids=()
for worker in $(seq 0 "$((GPU_WORKERS - 1))"); do
  run_gpu_worker "${worker}" &
  worker_pids+=("$!")
done

worker_failed=0
for pid in "${worker_pids[@]}"; do
  if ! wait "${pid}"; then
    worker_failed=1
  fi
done

echo "Sharded eval completed."
echo "Eval root: ${eval_root}"
echo "Logs: ${LOG_ROOT}"

uv run python scripts/summarize_libero_eval_videos.py "${eval_root}" \
  --min-total "$(( ${#TASKS[@]} * SHARD_COUNT ))"

if [[ "${worker_failed}" -ne 0 || -s "${failed_jobs_file}" ]]; then
  echo "Some eval jobs failed. Inspect logs under ${LOG_ROOT}" >&2
  cat "${failed_jobs_file}" >&2
  exit 1
fi
