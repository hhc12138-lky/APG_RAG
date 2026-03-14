#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT_DIR/logs/dev_runner"
PID_FILE="$RUN_DIR/dev_pids.env"

if [[ ! -f "$PID_FILE" ]]; then
  echo "未找到 PID 文件: $PID_FILE"
  echo "如果进程是手动启动的，请手动关闭。"
  exit 0
fi

# shellcheck disable=SC1090
source "$PID_FILE"

stop_process() {
  local name="$1"
  local pid="$2"
  local log_file="$3"

  if [[ -z "$pid" ]]; then
    echo "$name PID 为空，跳过。"
    return 0
  fi

  if ! kill -0 "$pid" >/dev/null 2>&1; then
    echo "$name 已不在运行: PID=$pid"
    return 0
  fi

  echo "正在停止 $name: PID=$pid"
  kill "$pid" >/dev/null 2>&1 || true

  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "$name 已停止: PID=$pid"
      return 0
    fi
    sleep 0.5
  done

  echo "$name 在等待后仍未退出，执行强制停止: PID=$pid"
  kill -9 "$pid" >/dev/null 2>&1 || true
  echo "$name 强制停止完成: PID=$pid"

  if [[ -n "$log_file" && -f "$log_file" ]]; then
    echo "$name 日志: $log_file"
  fi
}

stop_process "前端" "${FRONTEND_PID:-}" "${FRONTEND_LOG:-}"
stop_process "后端" "${BACKEND_PID:-}" "${BACKEND_LOG:-}"

rm -f "$PID_FILE"
echo "已清理 PID 文件: $PID_FILE"
