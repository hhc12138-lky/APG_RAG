#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/llm_backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
RUN_DIR="$ROOT_DIR/logs/dev_runner"
PID_FILE="$RUN_DIR/dev_pids.env"
mkdir -p "$RUN_DIR"

read -r BACKEND_HOST BACKEND_PORT BACKEND_RELOAD < <(
  python - "$BACKEND_DIR/run.py" <<'PY'
import ast
import sys

host = "0.0.0.0"
port = "5500"
reload_flag = "false"
path = sys.argv[1]

try:
    source = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(source, path)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_uvicorn_run = (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and isinstance(func.value, ast.Name)
            and func.value.id == "uvicorn"
        )
        if not is_uvicorn_run:
            continue
        for kw in node.keywords:
            if kw.arg == "host" and isinstance(kw.value, ast.Constant):
                host = str(kw.value.value)
            elif kw.arg == "port" and isinstance(kw.value, ast.Constant):
                port = str(kw.value.value)
            elif kw.arg == "reload" and isinstance(kw.value, ast.Constant):
                reload_flag = str(bool(kw.value.value)).lower()
        break
except Exception:
    pass

print(host, port, reload_flag)
PY
)

read -r FRONTEND_HOST FRONTEND_PORT < <(
  python - "$FRONTEND_DIR/vite.config.ts" <<'PY'
import re
import sys

host = "0.0.0.0"
port = "5505"
path = sys.argv[1]

try:
    text = open(path, "r", encoding="utf-8").read()
    host_match = re.search(r"host\s*:\s*['\"]([^'\"]+)['\"]", text)
    if host_match:
        host = host_match.group(1)
    port_match = re.search(r"port\s*:\s*(\d+)", text)
    if port_match:
        port = port_match.group(1)
except Exception:
    pass

print(host, port)
PY
)

FRONTEND_API_BASE_URL="$(
  python - "$FRONTEND_DIR/.env" <<'PY'
import sys

value = ""
path = sys.argv[1]
try:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, raw = line.split("=", 1)
            if key.strip() == "VITE_API_BASE_URL":
                value = raw.strip()
                break
except FileNotFoundError:
    pass

print(value)
PY
)"

if [[ -f "$PID_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$PID_FILE"
  still_running=0
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    echo "检测到已有后端进程在运行: PID=$BACKEND_PID"
    still_running=1
  fi
  if [[ -n "${FRONTEND_PID:-}" ]] && kill -0 "$FRONTEND_PID" >/dev/null 2>&1; then
    echo "检测到已有前端进程在运行: PID=$FRONTEND_PID"
    still_running=1
  fi
  if [[ "$still_running" -eq 1 ]]; then
    echo "请先执行: $ROOT_DIR/stop_all.sh"
    exit 1
  fi
fi

if ss -ltn "sport = :$BACKEND_PORT" | tail -n +2 | grep -q .; then
  echo "后端端口 $BACKEND_PORT 已被占用，请先释放端口后重试。"
  exit 1
fi

if ss -ltn "sport = :$FRONTEND_PORT" | tail -n +2 | grep -q .; then
  echo "前端端口 $FRONTEND_PORT 已被占用，请先释放端口后重试。"
  exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
BACKEND_LOG="$RUN_DIR/backend_${TIMESTAMP}.log"
FRONTEND_LOG="$RUN_DIR/frontend_${TIMESTAMP}.log"
META_LOG="$RUN_DIR/start_${TIMESTAMP}.log"

if [[ "$BACKEND_HOST" == "0.0.0.0" || "$BACKEND_HOST" == "::" ]]; then
  BACKEND_HEALTH_HOST="127.0.0.1"
else
  BACKEND_HEALTH_HOST="$BACKEND_HOST"
fi
BACKEND_HEALTH_URL="http://${BACKEND_HEALTH_HOST}:${BACKEND_PORT}/health"

if [[ "$FRONTEND_HOST" == "0.0.0.0" || "$FRONTEND_HOST" == "::" ]]; then
  FRONTEND_OPEN_HOST="127.0.0.1"
else
  FRONTEND_OPEN_HOST="$FRONTEND_HOST"
fi
FRONTEND_URL="http://${FRONTEND_OPEN_HOST}:${FRONTEND_PORT}"

BACKEND_PYTHON="$BACKEND_DIR/venv/bin/python"
if [[ ! -x "$BACKEND_PYTHON" ]]; then
  BACKEND_PYTHON="python"
fi

UVICORN_WORKERS="1"

echo "[$(date '+%F %T')] BACKEND host=$BACKEND_HOST port=$BACKEND_PORT reload=$BACKEND_RELOAD workers=$UVICORN_WORKERS" | tee -a "$META_LOG"
echo "[$(date '+%F %T')] FRONTEND host=$FRONTEND_HOST port=$FRONTEND_PORT" | tee -a "$META_LOG"
echo "[$(date '+%F %T')] FRONTEND VITE_API_BASE_URL=${FRONTEND_API_BASE_URL:-<empty>}" | tee -a "$META_LOG"

(
  cd "$BACKEND_DIR"
  UVICORN_WORKERS="$UVICORN_WORKERS" nohup "$BACKEND_PYTHON" "$BACKEND_DIR/run.py" >"$BACKEND_LOG" 2>&1 &
  echo $! > "$RUN_DIR/.backend_pid_tmp"
)
BACKEND_PID="$(cat "$RUN_DIR/.backend_pid_tmp")"
rm -f "$RUN_DIR/.backend_pid_tmp"
echo "后端已启动，PID=$BACKEND_PID，日志=$BACKEND_LOG" | tee -a "$META_LOG"

BACKEND_READY=0
for _ in $(seq 1 180); do
  if curl -fsS "$BACKEND_HEALTH_URL" >/dev/null 2>&1; then
    BACKEND_READY=1
    break
  fi
  if ! kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    echo "后端进程已退出，启动失败。请检查日志: $BACKEND_LOG" | tee -a "$META_LOG"
    tail -n 120 "$BACKEND_LOG" || true
    exit 1
  fi
  sleep 1
done

if [[ "$BACKEND_READY" -ne 1 ]]; then
  echo "后端健康检查超时: $BACKEND_HEALTH_URL" | tee -a "$META_LOG"
  echo "正在停止后端进程 $BACKEND_PID" | tee -a "$META_LOG"
  kill "$BACKEND_PID" >/dev/null 2>&1 || true
  tail -n 120 "$BACKEND_LOG" || true
  exit 1
fi

echo "后端健康检查通过: $BACKEND_HEALTH_URL" | tee -a "$META_LOG"

(
  cd "$FRONTEND_DIR"
  nohup npm run dev >"$FRONTEND_LOG" 2>&1 &
  echo $! > "$RUN_DIR/.frontend_pid_tmp"
)
FRONTEND_PID="$(cat "$RUN_DIR/.frontend_pid_tmp")"
rm -f "$RUN_DIR/.frontend_pid_tmp"
echo "前端已启动，PID=$FRONTEND_PID，日志=$FRONTEND_LOG" | tee -a "$META_LOG"

cat > "$PID_FILE" <<EOF
ROOT_DIR=$ROOT_DIR
STARTED_AT=$TIMESTAMP
BACKEND_PID=$BACKEND_PID
FRONTEND_PID=$FRONTEND_PID
BACKEND_PORT=$BACKEND_PORT
FRONTEND_PORT=$FRONTEND_PORT
BACKEND_HEALTH_URL=$BACKEND_HEALTH_URL
FRONTEND_URL=$FRONTEND_URL
BACKEND_LOG=$BACKEND_LOG
FRONTEND_LOG=$FRONTEND_LOG
META_LOG=$META_LOG
EOF

echo
echo "启动完成。"
echo "后端健康地址: $BACKEND_HEALTH_URL"
echo "前端访问地址: $FRONTEND_URL"
echo "PID 文件: $PID_FILE"
echo "停止命令: $ROOT_DIR/stop_all.sh"
