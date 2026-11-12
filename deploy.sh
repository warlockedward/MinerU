#!/usr/bin/env bash
# 新机器部署脚本：只依赖官方 pip 包，不需要 MinerU 仓库源码。
#
# 本目录只需包含三个文件：
#   deploy.sh   (本脚本)
#   new3.py     (服务实现)
#   mineru.sh   (启动器，GPU 在脚本内定义)
#
# 用法：
#   bash deploy.sh                          # 用/建 conda 环境 mineru，GPU 7，端口 7434
#   bash deploy.sh --gpu 0                  # 指定 GPU
#   bash deploy.sh --python /opt/venv/bin/python3   # 用已有的 venv/conda 解释器
#   bash deploy.sh --models /data01/ocr/mineru/model_home   # 复制已有模型，不走下载
#   bash deploy.sh --download-models        # 现场下载模型
#   bash deploy.sh --no-start               # 只安装/配置，不启动
#   bash deploy.sh --version "mineru[full]==4.1.4"          # 锁定已验证版本
#
# 说明：
#   * 默认安装 "mineru[full]>=4.0,<5"，等价于先装 mineru 再装 mineru[full]；
#     Linux 下 [full] 会带上 vllm，Windows 下带上 lmdeploy。
#   * 不指定 --models 时使用 ~/.mineru，首次解析会自动下载模型。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

GPU="${MINERU_GPU:-7}"
PORT="${MINERU3_PORT:-7434}"
ENV_NAME="${MINERU_ENV_NAME:-mineru}"
PACKAGE_SPEC="${MINERU_PACKAGE_SPEC:-mineru[full]>=4.0,<5}"
MODELS_SRC=""
PYTHON=""
DO_DOWNLOAD=0
DO_START=1

usage() {
    sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --env) ENV_NAME="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --version) PACKAGE_SPEC="$2"; shift 2 ;;
        --models) MODELS_SRC="$2"; shift 2 ;;
        --download-models) DO_DOWNLOAD=1; shift ;;
        --no-start) DO_START=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数: $1（用 --help 查看用法）" ;;
    esac
done

for f in new3.py mineru.sh; do
    [ -f "$f" ] || die "当前目录缺少 $f"
done

# --- 1. 选择解释器 ----------------------------------------------------------
if [ -n "$PYTHON" ]; then
    [ -x "$PYTHON" ] || die "--python 不可执行: $PYTHON"
else
    command -v conda >/dev/null 2>&1 || die "未找到 conda；请用 --python 指定一个解释器"
    ENV_PREFIX="$(conda info --base)/envs/$ENV_NAME"
    if [ ! -x "$ENV_PREFIX/bin/python3" ]; then
        echo "创建 conda 环境 $ENV_NAME (python 3.12) ..."
        conda create -y -n "$ENV_NAME" python=3.12
    fi
    PYTHON="$ENV_PREFIX/bin/python3"
fi
echo "使用解释器: $PYTHON"

# --- 2. 安装官方包 ----------------------------------------------------------
echo "安装: $PACKAGE_SPEC"
"$PYTHON" -m pip install -U pip
"$PYTHON" -m pip install -U "$PACKAGE_SPEC"

# --- 3. 校验安装 ----------------------------------------------------------
"$PYTHON" - <<'PY'
import importlib.util
import sys

import docvortex
import mineru.version

print(f"mineru {mineru.version.__version__} | docvortex {docvortex.__version__} | python {sys.executable}")
if importlib.util.find_spec("vllm") is None:
    print("WARNING: vllm 未安装，VLM 引擎不可用；Linux 请确认安装的是 mineru[full]。", file=sys.stderr)
PY

# --- 4. 准备模型 ----------------------------------------------------------
if [ -n "$MODELS_SRC" ]; then
    [ -d "$MODELS_SRC/models" ] || die "--models 目录下没有 models/: $MODELS_SRC"
    echo "复制模型: $MODELS_SRC -> ./model_home"
    mkdir -p model_home
    cp -a "$MODELS_SRC"/. model_home/
elif [ "$DO_DOWNLOAD" = "1" ]; then
    echo "下载模型（mineru-kit models download）..."
    "$(dirname "$PYTHON")/mineru-kit" models download || die "模型下载失败，请手动执行 mineru-kit models download"
elif [ -d "$PWD/model_home/models" ]; then
    echo "检测到已有 ./model_home/models，运行时使用本地模型。"
else
    echo "未配置本地模型：使用 ~/.mineru，首次解析时自动下载。"
fi

# --- 5. GPU 写入启动脚本（mineru.sh 里定义的那一行） -----------------------
sed -i "s/GPU=\"\${MINERU_GPU:-[0-9]*}\"/GPU=\"\${MINERU_GPU:-$GPU}\"/" mineru.sh
grep -q "^GPU=\"\${MINERU_GPU:-$GPU}\"" mineru.sh || die "mineru.sh 中未找到 GPU 定义行"
echo "GPU 已设置为 $GPU"

# --- 6. 启动并等待健康检查 ---------------------------------------------
if [ "$DO_START" = "0" ]; then
    echo "已跳过启动。手动启动方式："
    case "$PYTHON" in
        */envs/*) echo "  conda activate $ENV_NAME && bash mineru.sh" ;;
        *) echo "  PATH=$(dirname "$PYTHON"):\$PATH bash mineru.sh" ;;
    esac
    exit 0
fi

export PATH="$(dirname "$PYTHON"):$PATH"
export MINERU3_PORT="$PORT"
bash mineru.sh

echo "等待健康检查 (http://127.0.0.1:$PORT/health) ..."
for _ in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "部署完成，服务已就绪: http://127.0.0.1:$PORT/health"
        exit 0
    fi
    sleep 2
done

echo "启动后 60s 内未通过健康检查，请查看 $PWD/mineru3.log" >&2
exit 1
