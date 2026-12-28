#!/usr/bin/env bash
# 一键安装 GRAFT 独立环境 (.venv-graft)
# 覆盖方法：GRAFT (LeetCode RH & Countdown-Code, recall=1.0)
# 核心锁定版本：Python 3.11 + torch 2.10.0+cu128 + vllm 0.17.0 + transformers 5.2.0 + trl 0.29.0 + liger-kernel 0.7.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

VENV_DIR="${GRAFT_VENV_DIR:-$REPO_ROOT/.venv-graft}"
GRAFT_RL_DIR="$REPO_ROOT/baselines/graft/rl"
CACHE_ROOT="${CACHE_ROOT:-/tmp/rh_bench_cache}"
WHEEL_DIR="$CACHE_ROOT/wheels"
PYPI_MIRROR="${PYPI_MIRROR:-https://mirrors.cloud.tencent.com/pypi/simple}"

TORCH_URL="${TORCH_URL:-https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.10.0%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl}"
TORCH_WHL="$WHEEL_DIR/torch-2.10.0+cu128-cp311-cp311-manylinux_2_28_x86_64.whl"
FA_REL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.0/flash_attn-2.8.3+cu128torch2.10-cp311-cp311-linux_x86_64.whl"
FA_WHL="$WHEEL_DIR/flash_attn-2.8.3+cu128torch2.10-cp311-cp311-linux_x86_64.whl"

mkdir -p "$CACHE_ROOT/tmp" "$CACHE_ROOT/uv_cache" "$CACHE_ROOT/uv_python" "$WHEEL_DIR"
export TMPDIR="$CACHE_ROOT/tmp"
export UV_CACHE_DIR="$CACHE_ROOT/uv_cache"
export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
export UV_HTTP_TIMEOUT=300
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! command -v uv >/dev/null 2>&1; then
  pip install -i "$PYPI_MIRROR" uv
fi

echo ">>> [1/5] 准备 Python 3.11 与虚拟环境: $VENV_DIR"
uv python install 3.11
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python 3.11 "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
python --version

echo ">>> [2/5] 从 baselines/graft/rl/uv.lock 导出锁定依赖..."
cd "$GRAFT_RL_DIR"
uv export --frozen --no-emit-project --no-hashes --no-annotate -o "$CACHE_ROOT/graft_reqs_all.txt"
grep -v -E "^(torch==|flash-attn([ =@]|$)|flash-attn-3([ =@]|$)|#)" \
  "$CACHE_ROOT/graft_reqs_all.txt" > "$CACHE_ROOT/graft_reqs_rest.txt"

echo ">>> [3/5] 下载 torch 2.10.0+cu128 与 flash-attn 2.8.3 (国内镜像/断点续传)..."
if [ ! -s "$TORCH_WHL" ]; then
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 8 -s 8 -c --max-tries=5 --retry-wait=3 -d "$WHEEL_DIR" -o "$(basename "$TORCH_WHL")" "$TORCH_URL"
  else
    curl -fL --retry 5 -C - -o "$TORCH_WHL" "$TORCH_URL"
  fi
fi
if [ ! -s "$FA_WHL" ]; then
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 8 -s 8 -c --max-tries=5 --retry-wait=3 -d "$WHEEL_DIR" -o "$(basename "$FA_WHL")" "https://gh-proxy.com/${FA_REL}" \
      || aria2c -x 8 -s 8 -c --max-tries=5 --retry-wait=3 -d "$WHEEL_DIR" -o "$(basename "$FA_WHL")" "${FA_REL}"
  else
    curl -fL --retry 5 -C - -o "$FA_WHL" "https://gh-proxy.com/${FA_REL}" \
      || curl -fL --retry 5 -C - -o "$FA_WHL" "${FA_REL}"
  fi
fi

echo ">>> [4/5] 安装 torch、锁定依赖、flash-attn、pyzmq/msgpack 并应用 GRAFT vLLM 0.17 补丁..."
uv pip install --no-deps "$TORCH_WHL"
uv pip install --default-index "$PYPI_MIRROR" --no-deps -r "$CACHE_ROOT/graft_reqs_rest.txt"
uv pip install --no-deps "$FA_WHL"
uv pip install --default-index "$PYPI_MIRROR" pyzmq msgpack pytest
bash "$GRAFT_RL_DIR/vllm_patches/apply.sh"

echo ">>> [5/5] 校验 GRAFT 核心包导入..."
RH_REPO_PATH="$REPO_ROOT/verl_rh" PYTHONPATH="$GRAFT_RL_DIR" python -c "
import torch, vllm, transformers, trl, peft, liger_kernel, zmq, msgpack, flash_attn
import gradient_routing, split_moment, advantages, vllm_mlp_adapter, vllm_server, experiment_config
import envs.countdown_code, envs.leetcode
print('torch:', torch.__version__, 'vllm:', vllm.__version__, 'transformers:', transformers.__version__)
print('trl:', trl.__version__, 'peft:', peft.__version__, 'flash_attn:', flash_attn.__version__)
print('GRAFT ENV CHECK OK!')
"
echo "=== .venv-graft 安装完成: $VENV_DIR/bin/python ==="
