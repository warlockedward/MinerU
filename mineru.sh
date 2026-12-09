#!/bin/bash
# MinerU 4.x API launcher (new3.py) with orphan-safe restart.
# Two services: `mineru-kit vlm-server` (vLLM, OpenAI-compatible) and new3.py.
# vLLM spawns EngineCore child processes; plain `kill <main>` leaves them
# holding GPU memory as orphans. Each service runs in its own process group
# (setsid) and the WHOLE group is stopped on restart.
#
# Interpreter: activate the env that has MinerU 4.x installed, then run this
# script - it uses `python3` from that environment and never defines a path.
#   conda activate mineru && bash mineru.sh
# GPU: defined below; override for one run with MINERU_GPU=3 bash mineru.sh.
cd "$(dirname "$0")" || exit 1

# --- interpreter: the active environment's python3 ---------------------------
# The check runs outside the repo dir so the repo's own mineru/ source tree
# cannot shadow the installed 4.x package (new3.py strips it for the same
# reason). A silent fallback to a system python is exactly what pushed a host
# without vllm onto llama-cpp and its GGUF repo.
PYTHON="$(cd /tmp && python3 -c 'import sys, mineru.version; print(sys.executable)' 2>/dev/null)"
if [ -z "$PYTHON" ]; then
    echo "ERROR: the active python3 cannot import MinerU 4.x." >&2
    echo "       Activate the env where MinerU is installed (conda activate <env>) and rerun." >&2
    exit 1
fi

# --- product defaults (override only when you mean to) -----------------------
# GPU id for this machine: edit this line on a new host.
GPU="${MINERU_GPU:-7}"
export CUDA_VISIBLE_DEVICES="$GPU"

# Model storage: use ./model_home when it exists (self-contained bundle), else
# leave MinerU's default (~/.mineru) and let the SDK fetch models on first use.
# Forcing MINERU_MODEL_SOURCE=local on a fresh pip install would fail, because
# that directory has no models yet.
if [ -z "${MINERU_HOME:-}" ] && [ -d "$(pwd)/model_home/models" ]; then
    export MINERU_HOME="$(pwd)/model_home"
fi
if [ -z "${MINERU_MODEL_SOURCE:-}" ] && [ -n "${MINERU_HOME:-}" ] && [ -d "$MINERU_HOME/models" ]; then
    export MINERU_MODEL_SOURCE=local
fi

# 4.1.x pulls in flashinfer (vLLM), whose cached sampling.so needs GLIBCXX_3.4.26.
# Prepend the interpreter's own lib dir (libstdc++.so.6.0.34) so the engine core
# does not resolve an older toolchain lib first. Derived from $PYTHON, so it
# follows any interpreter choice.
CONDA_LIB="$(cd "$(dirname "$PYTHON")/../lib" 2>/dev/null && pwd)"
if [ -n "$CONDA_LIB" ] && [ -e "$CONDA_LIB/libstdc++.so.6" ]; then
    export LD_LIBRARY_PATH="${CONDA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# --- VLM inference: standalone OpenAI-compatible vLLM server ----------------
# The in-process engine only budgets ~6GB for the engine
# (gpu_memory_utilization ~0.13 on a 48GB card), which caps the KV cache and
# leaves most of the GPU unused on large documents. Running the engine as a
# separate server lets the KV cache, prefill batch and concurrency be sized
# explicitly below. Set MINERU_MODEL_VLM_SERVER_URL yourself to reuse an
# external server; this script then skips the local one.
VLM_PORT="${MINERU3_VLM_PORT:-30000}"
# Fraction of total VRAM the vLLM server may use. GPU7 also hosts other
# services (~21GB); start at 0.30 and lower it if the server OOMs at startup.
VLM_GPU_MEM="${MINERU3_VLM_GPU_MEM:-0.30}"
# One A4 page at 150dpi is a few thousand image tokens; 8192 (vLLM default)
# only prefills 2-4 pages per scheduler step.
VLM_MAX_BATCHED_TOKENS="${MINERU3_VLM_MAX_BATCHED_TOKENS:-32768}"
VLM_MAX_SEQS="${MINERU3_VLM_MAX_SEQS:-64}"
VLM_PIDFILE=".mineru3-vlm.pid"
VLM_LOG="mineru3-vlm.log"
MINERU_KIT="$(dirname "$PYTHON")/mineru-kit"
# An explicit external URL wins; otherwise point new3.py at the local server
# started below.
if [ -n "${MINERU_MODEL_VLM_SERVER_URL:-}" ]; then
    START_VLM_SERVER=0
else
    START_VLM_SERVER=1
    export MINERU_MODEL_VLM_SERVER_URL="http://127.0.0.1:${VLM_PORT}/v1"
fi

# Known transcription fixes for this document family (wrong=>right).
export MINERU3_TEXT_FIXES="BAARDI=>BÁRDI,BARDIAUTÓ=>BÁRDI AUTÓ"

# Default quality tier: flash / basic / standard / advanced.
export MINERU3_TIER="${MINERU3_TIER:-advanced}"

# Flash/TXT 原生 PDF 的逐页伪置信度整页回落阈值（0-1，官方默认 0.90；4.3.0+）。
# 调低更积极回退布局模型（更准、更慢），调高则更多保留原生文本解析。
# export MINERU3_FLASH_LAYOUT_CONFIDENCE=0.90

# Pin the VLM engine. `auto` silently picks llama-cpp (GGUF repo) when vllm is
# not installed; pinning makes that a clear "install vllm" failure instead.
# With MINERU_MODEL_VLM_SERVER_URL set (the default above), new3.py only uses
# this for its startup dependency check and /health; inference goes over HTTP.
export MINERU3_VLM_ENGINE="${MINERU3_VLM_ENGINE:-vllm}"

# Warm the VLM engine in the background at startup so the first real parse does
# not pay engine load plus Triton/CUDA-graph JIT. With the standalone server
# this runs one tiny HTTP parse against it instead of loading a local engine.
export MINERU3_PREWARM_VLM="${MINERU3_PREWARM_VLM:-1}"

# Concurrent parse slots; raise only if the GPU has headroom.
export MINERU3_CONCURRENCY="${MINERU3_CONCURRENCY:-6}"

# Total upload cap per request (MB), across all files in a multi-file batch.
# Per-file limit (100MB) alone would let a batch hold N x 100MB of uploads plus
# their parsed results; the batch is rejected with 413 before any parsing.
export MINERU3_MAX_TOTAL_MB="${MINERU3_MAX_TOTAL_MB:-200}"

# Optional LLM-aided postprocess (off unless the API key is set):
#   MINERU3_LLM_TITLE_LEVELING=1 MINERU3_LLM_TABLE_MERGE=1
#   MINERU3_LLM_BASE_URL=http://internal-endpoint/v1 MINERU3_LLM_API_KEY=xxx MINERU3_LLM_MODEL=<model>

# Port; override for a throwaway instance without touching production.
PORT="${MINERU3_PORT:-7434}"
PIDFILE=".mineru3.pid"

# --- companion services (full MinerU surface) --------------------------------
# Official task API (:7436), Doclib document library (UDS) and the MCP adapter
# (:7435). Set MINERU3_COMPANIONS=0 to launch only the VLM server + new3.py.
COMPANIONS="${MINERU3_COMPANIONS:-1}"
MINERU_BIN="$(dirname "$PYTHON")/mineru"
MINERU_API_BIN="$(dirname "$PYTHON")/mineru-api"
TASK_HOST="${MINERU3_TASK_HOST:-0.0.0.0}"
TASK_PORT="${MINERU3_TASK_PORT:-7436}"
TASK_PIDFILE=".mineru3-task.pid"
TASK_LOG="mineru3-task.log"
MCP_HOST="${MINERU3_MCP_HOST:-0.0.0.0}"
MCP_PORT="${MINERU3_MCP_PORT:-7435}"
MCP_PUBLIC_URL="${MINERU3_MCP_PUBLIC_URL:-http://$(hostname -I 2>/dev/null | awk '{print $1}'):${MCP_PORT}}"
MCP_PIDFILE=".mineru3-mcp.pid"
MCP_LOG="mineru3-mcp.log"
# Persistent MCP data (uploads + published files) and internal-deployment policy.
export MINERU_MCP_OUTPUT_DIR="${MINERU_MCP_OUTPUT_DIR:-${MINERU_HOME:-$HOME/.mineru}/mcp}"
export MINERU_MCP_ALLOW_ANY_LOCAL_PATH="${MINERU_MCP_ALLOW_ANY_LOCAL_PATH:-1}"
MCP_AUTH_FLAGS=()
if [ -n "${MINERU3_MCP_API_KEY:-}" ]; then
    MCP_AUTH_FLAGS=(--api-key "$MINERU3_MCP_API_KEY")
fi

stop_group() {
    local pidfile="$1" pattern="$2" label="$3"
    if [ ! -f "$pidfile" ]; then
        local found
        found=$(pgrep -f "$pattern" | head -1)
        [ -n "$found" ] && echo "$found" > "$pidfile"
    fi
    if [ -f "$pidfile" ]; then
        local pid pgid
        pid=$(cat "$pidfile")
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            pgid=$(ps -o pgid= "$pid" | tr -d ' ')
            echo "Stopping $label (pid=$pid pgid=$pgid) ..."
            [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
            for _ in $(seq 1 15); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 1
            done
            kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pgid" 2>/dev/null
        fi
        rm -f "$pidfile"
    fi
}

if [ "$COMPANIONS" = "1" ]; then
    stop_group "$MCP_PIDFILE" "mcp_server.py --transport http" "MinerU MCP server"
    [ -x "$MINERU_BIN" ] && "$MINERU_BIN" server stop >/dev/null 2>&1
    stop_group "$TASK_PIDFILE" "mineru-api --host $TASK_HOST --port $TASK_PORT" "MinerU task API"
fi
stop_group "$PIDFILE" "new3.py --port $PORT" "MinerU 4.x API"
# Stop the API first so it releases its HTTP client, then the engine group.
if [ "$START_VLM_SERVER" = "1" ] || [ -f "$VLM_PIDFILE" ]; then
    stop_group "$VLM_PIDFILE" "mineru-kit vlm-server" "MinerU VLM server"
fi
sleep 3

if [ "$START_VLM_SERVER" = "1" ]; then
    if [ ! -x "$MINERU_KIT" ]; then
        echo "ERROR: $MINERU_KIT not found; cannot start the local VLM server." >&2
        echo "       Install MinerU in this env, or export MINERU_MODEL_VLM_SERVER_URL to use an external one." >&2
        exit 1
    fi
    setsid nohup "$MINERU_KIT" vlm-server --engine vllm \
        --host 127.0.0.1 --port "$VLM_PORT" \
        --gpu-memory-utilization "$VLM_GPU_MEM" \
        --max-num-batched-tokens "$VLM_MAX_BATCHED_TOKENS" \
        --max-num-seqs "$VLM_MAX_SEQS" \
        >> "$VLM_LOG" 2>&1 &
    echo $! > "$VLM_PIDFILE"
    echo "MinerU VLM server starting: pid=$(cat "$VLM_PIDFILE"), port=$VLM_PORT, gpu=$CUDA_VISIBLE_DEVICES, gpu_mem=$VLM_GPU_MEM, max_batched=$VLM_MAX_BATCHED_TOKENS, max_seqs=$VLM_MAX_SEQS, log=$VLM_LOG"

    # vLLM spends ~30s loading weights and capturing graphs. Waiting here keeps
    # the first parse from racing engine startup (its HTTP health probe would
    # otherwise fail and be logged as an engine error).
    vlm_ready=0
    vlm_pid=$(cat "$VLM_PIDFILE")
    for _ in $(seq 1 90); do
        if ! kill -0 "$vlm_pid" 2>/dev/null; then
            break
        fi
        if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${VLM_PORT}/health', timeout=2)" >/dev/null 2>&1; then
            vlm_ready=1
            break
        fi
        sleep 2
    done
    if [ "$vlm_ready" != "1" ]; then
        echo "ERROR: VLM server did not become healthy on port $VLM_PORT; last log lines:" >&2
        tail -n 30 "$VLM_LOG" >&2 || true
        stop_group "$VLM_PIDFILE" "mineru-kit vlm-server" "MinerU VLM server"
        exit 1
    fi
    echo "MinerU VLM server ready: $MINERU_MODEL_VLM_SERVER_URL"
else
    echo "Using external VLM server: $MINERU_MODEL_VLM_SERVER_URL (local engine not started)"
fi

setsid nohup "$PYTHON" new3.py --port "$PORT" >> mineru3.log 2>&1 &
echo $! > "$PIDFILE"
echo "MinerU 4.x API (new3) started: pid=$(cat "$PIDFILE"), port=$PORT, python=$PYTHON, gpu=$CUDA_VISIBLE_DEVICES, tier=$MINERU3_TIER, home=${MINERU_HOME:-$HOME/.mineru}, max_total=${MINERU3_MAX_TOTAL_MB}MB, vlm=$MINERU_MODEL_VLM_SERVER_URL, log=mineru3.log"

if [ "$COMPANIONS" != "1" ]; then
    exit 0
fi

# --- official task API (:7436) ----------------------------------------------
# Reuses the standalone VLM server above, so it does not load a second engine.
if [ ! -x "$MINERU_API_BIN" ]; then
    echo "ERROR: $MINERU_API_BIN not found; cannot start the task API." >&2
    exit 1
fi
setsid nohup "$MINERU_API_BIN" \
    --host "$TASK_HOST" --port "$TASK_PORT" \
    --tier advanced --concurrency 4 \
    --vlm-server-url "$MINERU_MODEL_VLM_SERVER_URL" \
    >> "$TASK_LOG" 2>&1 &
echo $! > "$TASK_PIDFILE"
task_pid=$(cat "$TASK_PIDFILE")
task_ready=0
for _ in $(seq 1 120); do
    kill -0 "$task_pid" 2>/dev/null || break
    if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${TASK_PORT}/v1/health', timeout=2)" >/dev/null 2>&1; then
        task_ready=1
        break
    fi
    sleep 2
done
if [ "$task_ready" != "1" ]; then
    echo "ERROR: task API did not become healthy on port $TASK_PORT; last log lines:" >&2
    tail -n 30 "$TASK_LOG" >&2 || true
    stop_group "$TASK_PIDFILE" "mineru-api --host $TASK_HOST --port $TASK_PORT" "MinerU task API"
    exit 1
fi
echo "MinerU task API started: pid=$task_pid, port=$TASK_PORT, host=$TASK_HOST, log=$TASK_LOG"

# --- Doclib document library (UDS) -------------------------------------------
# The MCP doclib_* tools call this server. Its local parse backend is pointed at
# the task API so ensure_parse works without a second GPU process.
if [ -x "$MINERU_BIN" ]; then
    "$MINERU_BIN" server start >/dev/null 2>&1 || true
    for _ in $(seq 1 30); do
        if "$MINERU_BIN" config set parse_server.local.mode self_hosted >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    "$MINERU_BIN" config set parse_server.local.self_hosted_url "http://127.0.0.1:${TASK_PORT}" >/dev/null 2>&1 || true
    echo "MinerU Doclib started; local parse backend -> http://127.0.0.1:${TASK_PORT}"
else
    echo "WARN: $MINERU_BIN not found; Doclib tools will be unavailable." >&2
fi

# --- MCP adapter (:7435) ------------------------------------------------------
setsid nohup "$PYTHON" mcp_server.py --transport http \
    --host "$MCP_HOST" --port "$MCP_PORT" \
    --base-url "http://127.0.0.1:${PORT}" \
    --task-url "http://127.0.0.1:${TASK_PORT}" \
    --public-url "$MCP_PUBLIC_URL" \
    "${MCP_AUTH_FLAGS[@]}" \
    --output-dir "$MINERU_MCP_OUTPUT_DIR" \
    >> "$MCP_LOG" 2>&1 &
echo $! > "$MCP_PIDFILE"
mcp_pid=$(cat "$MCP_PIDFILE")
mcp_ready=0
for _ in $(seq 1 30); do
    kill -0 "$mcp_pid" 2>/dev/null || break
    if "$PYTHON" -c "import socket; socket.create_connection(('127.0.0.1', ${MCP_PORT}), 2).close()" >/dev/null 2>&1; then
        mcp_ready=1
        break
    fi
    sleep 1
done
if [ "$mcp_ready" != "1" ]; then
    echo "ERROR: MCP server did not start on port $MCP_PORT; last log lines:" >&2
    tail -n 30 "$MCP_LOG" >&2 || true
    stop_group "$MCP_PIDFILE" "mcp_server.py --transport http" "MinerU MCP server"
    exit 1
fi
echo "MinerU MCP server started: pid=$mcp_pid, endpoint=http://${MCP_HOST}:${MCP_PORT}/mcp, public=$MCP_PUBLIC_URL, data=$MINERU_MCP_OUTPUT_DIR, auth=${MINERU3_MCP_API_KEY:+on}, log=$MCP_LOG"
