#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

source "${PROJECT_ROOT}/scripts/env.sh"

LOG_DIR="${VLA0_OUTPUTS_DIR}/logs/vla0-gemma4"
mkdir -p "${LOG_DIR}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/train_${STAMP}.log"
PID_FILE="${LOG_DIR}/train_${STAMP}.pid"

cd "${PROJECT_ROOT}"

extra_args=("$@")
quoted_args=""
for arg in "${extra_args[@]}"; do
  printf -v quoted_arg "%q" "${arg}"
  quoted_args+=" ${quoted_arg}"
done

setsid bash -lc "cd '${PROJECT_ROOT}' && exec ./scripts/train_gemma4_libero.sh${quoted_args}" >"${LOG_FILE}" 2>&1 &
PID="$!"
sleep 1
PGID="$(ps -o pgid= -p "${PID}" | tr -d ' ' || true)"

{
  echo "PID=${PID}"
  echo "PGID=${PGID}"
  echo "LOG_FILE=${LOG_FILE}"
  echo "ARGS=${extra_args[*]:-}"
} >"${PID_FILE}"

echo "PID=${PID}"
echo "PGID=${PGID}"
echo "LOG_FILE=${LOG_FILE}"
echo "PID_FILE=${PID_FILE}"
echo "ARGS=${extra_args[*]:-}"
