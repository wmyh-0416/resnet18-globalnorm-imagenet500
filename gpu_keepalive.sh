#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
STATE_DIR="${SCRIPT_DIR}/.gpu_keepalive"
SOURCE_FILE="${SCRIPT_DIR}/gpu_keepalive.cu"
WORKER_BIN="${STATE_DIR}/gpu_keepalive_worker"
LOG_FILE="${STATE_DIR}/keepalive.log"
MONITOR_PID_FILE="${STATE_DIR}/monitor.pid"
WORKER_PID_FILE="${STATE_DIR}/worker.pid"
CURRENT_WORKER_PID=""

MODE="${1:-start}"
if [[ $# -gt 0 ]]; then
  shift
fi

GPU_INDEX=0
MATRIX_SIZE=2048
POLL_INTERVAL=0.2

usage() {
  cat <<'EOF'
Usage:
  ./gpu_keepalive.sh start [--gpu 0] [--n 2048] [--poll 0.2]
  ./gpu_keepalive.sh stop
  ./gpu_keepalive.sh status

Notes:
  - start: compile worker if needed and detach a monitor into the background
  - while the GPU is idle, the monitor keeps a matrix-multiply worker alive
  - if another compute job appears on the same GPU, the worker pauses automatically
  - once the GPU becomes idle again, the worker resumes automatically
  - stop: stop both monitor and worker
  - status: show current monitor/worker status
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpu)
        GPU_INDEX="$2"
        shift 2
        ;;
      --n)
        MATRIX_SIZE="$2"
        shift 2
        ;;
      --poll)
        POLL_INTERVAL="$2"
        shift 2
        ;;
      *)
        echo "Unknown argument: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
  done
}

ensure_state_dir() {
  mkdir -p "$STATE_DIR"
}

worker_running() {
  [[ -f "$WORKER_PID_FILE" ]] || return 1
  local pid
  pid=$(<"$WORKER_PID_FILE")
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

monitor_running() {
  [[ -f "$MONITOR_PID_FILE" ]] || return 1
  local pid
  pid=$(<"$MONITOR_PID_FILE")
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

cleanup_pid_files() {
  rm -f "$MONITOR_PID_FILE" "$WORKER_PID_FILE"
}

build_worker() {
  if [[ -x "$WORKER_BIN" && "$SOURCE_FILE" -ot "$WORKER_BIN" ]]; then
    return
  fi

  echo "Compiling CUDA worker..." >>"$LOG_FILE"
  nvcc -O3 --use_fast_math -std=c++17 -o "$WORKER_BIN" "$SOURCE_FILE"
}

gpu_compute_pids() {
  nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | awk 'NF {gsub(/ /, "", $1); print $1}' \
    | sort -u
}

find_competitor_pid() {
  local self_pid="$1"
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if [[ "$pid" != "$self_pid" ]]; then
      echo "$pid"
      return 0
    fi
  done < <(gpu_compute_pids)

  return 1
}

wait_for_worker_exit() {
  local pid="$1"
  local deadline=100

  while (( deadline > 0 )) && kill -0 "$pid" 2>/dev/null; do
    sleep 0.1
    ((deadline--))
  done

  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi

  wait "$pid" 2>/dev/null || true
}

start_worker() {
  CUDA_VISIBLE_DEVICES="$GPU_INDEX" nice -n 19 "$WORKER_BIN" --n "$MATRIX_SIZE" >>"$LOG_FILE" 2>&1 &
  CURRENT_WORKER_PID=$!
  echo "$CURRENT_WORKER_PID" >"$WORKER_PID_FILE"
  echo "$(date -Is) worker started pid=${CURRENT_WORKER_PID} gpu=${GPU_INDEX} n=${MATRIX_SIZE}" >>"$LOG_FILE"
}

stop_worker() {
  local pid="${1:-}"
  if [[ -z "$pid" ]]; then
    if [[ -f "$WORKER_PID_FILE" ]]; then
      pid=$(<"$WORKER_PID_FILE")
    else
      pid="${CURRENT_WORKER_PID:-}"
    fi
  fi

  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    wait_for_worker_exit "$pid"
  fi

  CURRENT_WORKER_PID=""
  rm -f "$WORKER_PID_FILE"
}

run_monitor() {
  ensure_state_dir
  parse_args "$@"

  if monitor_running; then
    echo "Monitor already running with PID $(<"$MONITOR_PID_FILE")"
    exit 0
  fi

  echo "$$" >"$MONITOR_PID_FILE"
  build_worker
  rm -f "$WORKER_PID_FILE"

  {
    echo "$(date -Is) monitor started on GPU ${GPU_INDEX} with n=${MATRIX_SIZE}"
    echo "$(date -Is) monitor pid $$"
  } >>"$LOG_FILE"

  cleanup() {
    stop_worker
    cleanup_pid_files
  }

  trap cleanup EXIT INT TERM

  local competitor_pid=""
  local worker_pid=""
  local state="init"
  while true; do
    if worker_running; then
      worker_pid=$(<"$WORKER_PID_FILE")
      CURRENT_WORKER_PID="$worker_pid"
    else
      worker_pid=""
      CURRENT_WORKER_PID=""
      rm -f "$WORKER_PID_FILE"
    fi

    competitor_pid=$(find_competitor_pid "${worker_pid:-0}" || true)
    if [[ -n "$competitor_pid" ]]; then
      if [[ -n "$worker_pid" ]]; then
        echo "$(date -Is) detected competing compute pid=${competitor_pid}; pausing worker pid=${worker_pid}." >>"$LOG_FILE"
        stop_worker "$worker_pid"
      elif [[ "$state" != "paused" ]]; then
        echo "$(date -Is) GPU ${GPU_INDEX} busy with pid=${competitor_pid}; waiting." >>"$LOG_FILE"
      fi
      state="paused"
    else
      if [[ -z "$worker_pid" ]]; then
        start_worker
      elif [[ "$state" != "active" ]]; then
        echo "$(date -Is) worker pid=${worker_pid} already active." >>"$LOG_FILE"
      fi
      state="active"
    fi

    sleep "$POLL_INTERVAL"
  done
}

start_monitor() {
  ensure_state_dir
  parse_args "$@"

  if monitor_running; then
    echo "Monitor already running with PID $(<"$MONITOR_PID_FILE")"
    exit 0
  fi

  build_worker
  setsid "$0" run --gpu "$GPU_INDEX" --n "$MATRIX_SIZE" --poll "$POLL_INTERVAL" \
    >>"$LOG_FILE" 2>&1 < /dev/null &
  local monitor_pid=$!
  sleep 0.2

  if kill -0 "$monitor_pid" 2>/dev/null; then
    echo "Started monitor PID ${monitor_pid}. Log: ${LOG_FILE}"
  else
    echo "Monitor failed to start. Check ${LOG_FILE}" >&2
    exit 1
  fi
}

stop_monitor() {
  local pid=""
  if monitor_running; then
    pid=$(<"$MONITOR_PID_FILE")
    kill -TERM "$pid" 2>/dev/null || true
  fi

  if worker_running; then
    pid=$(<"$WORKER_PID_FILE")
    kill -TERM "$pid" 2>/dev/null || true
    wait_for_worker_exit "$pid"
  fi

  # Clean up any stale monitor/worker processes from older runs.
  pkill -TERM -f '/scratch/ym3447/vision-a2/gpu_keepalive.sh run|./gpu_keepalive.sh run' 2>/dev/null || true
  pkill -TERM -f '/scratch/ym3447/vision-a2/.gpu_keepalive/gpu_keepalive_worker' 2>/dev/null || true
  sleep 1
  pkill -KILL -f '/scratch/ym3447/vision-a2/gpu_keepalive.sh run|./gpu_keepalive.sh run' 2>/dev/null || true
  pkill -KILL -f '/scratch/ym3447/vision-a2/.gpu_keepalive/gpu_keepalive_worker' 2>/dev/null || true

  cleanup_pid_files
  echo "Stopped."
}

status_monitor() {
  local competitor_pid=""
  competitor_pid=$(find_competitor_pid 0 || true)

  if monitor_running; then
    echo "monitor: running (pid $(<"$MONITOR_PID_FILE"))"
  else
    echo "monitor: stopped"
  fi

  if worker_running; then
    echo "worker: running (pid $(<"$WORKER_PID_FILE"))"
  elif monitor_running && [[ -n "$competitor_pid" ]]; then
    echo "worker: paused (gpu busy with pid ${competitor_pid})"
  elif monitor_running; then
    echo "worker: idle, waiting to (re)start"
  else
    echo "worker: stopped"
  fi

  echo "log: $LOG_FILE"
}

case "$MODE" in
  start)
    start_monitor "$@"
    ;;
  run)
    run_monitor "$@"
    ;;
  stop)
    stop_monitor
    ;;
  status)
    status_monitor
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
