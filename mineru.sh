#!/bin/bash
# MinerU 4.x API launcher (new3.py) with orphan-safe restart.
# vLLM spawns EngineCore child processes; plain `kill <main>` leaves them
# holding GPU memory as orphans. We start the server in its own process group
# (setsid) and stop the WHOLE group on restart.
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

# Known transcription fixes for this document family (wrong=>right).
export MINERU3_TEXT_FIXES="BAARDI=>BÁRDI,BARDIAUTÓ=>BÁRDI AUTÓ"

# Default quality tier: flash / basic / standard / advanced.
export MINERU3_TIER="${MINERU3_TIER:-advanced}"

# Flash/TXT 原生 PDF 的逐页伪置信度整页回落阈值（0-1，官方默认 0.90；4.3.0+）。
# 调低更积极回退布局模型（更准、更慢），调高则更多保留原生文本解析。
# export MINERU3_FLASH_LAYOUT_CONFIDENCE=0.90

# Pin the VLM engine. `auto` silently picks llama-cpp (GGUF repo) when vllm is
# not installed; pinning makes that a clear "install vllm" failure instead.
export MINERU3_VLM_ENGINE="${MINERU3_VLM_ENGINE:-vllm}"

# Warm the VLM engine in the background at startup (~53s) so the first real
# parse is ~2s instead of ~56s.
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

stop_group "$PIDFILE" "new3.py --port $PORT" "MinerU 4.x API"
sleep 3

setsid nohup "$PYTHON" new3.py --port "$PORT" >> mineru3.log 2>&1 &
echo $! > "$PIDFILE"
echo "MinerU 4.x API (new3) started: pid=$(cat "$PIDFILE"), port=$PORT, python=$PYTHON, gpu=$CUDA_VISIBLE_DEVICES, tier=$MINERU3_TIER, home=${MINERU_HOME:-$HOME/.mineru}, max_total=${MINERU3_MAX_TOTAL_MB}MB, log=mineru3.log"
