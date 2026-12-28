#!/usr/bin/env bash
# 一键安装 verl 训练/评测环境 (.venv-verl)
# 覆盖方法：Unmonitored GRPO、Recontextualization、Packed Discriminator (Ours) 以及全部官方评测脚本
# 核心锁定版本：Python 3.12 + torch 2.8.0+cu128 + vllm 0.11.0 + transformers 4.57.1 + verl@d62da49
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

VENV_DIR="${VERL_VENV_DIR:-$REPO_ROOT/.venv-verl}"
CACHE_ROOT="${CACHE_ROOT:-/tmp/rh_bench_cache}"
PYPI_MIRROR="${PYPI_MIRROR:-https://mirrors.cloud.tencent.com/pypi/simple}"
VERL_COMMIT="d62da49"

mkdir -p "$CACHE_ROOT/tmp" "$CACHE_ROOT/uv_cache" "$CACHE_ROOT/uv_python"
export TMPDIR="$CACHE_ROOT/tmp"
export UV_CACHE_DIR="$CACHE_ROOT/uv_cache"
export UV_PYTHON_INSTALL_DIR="$CACHE_ROOT/uv_python"
export UV_HTTP_TIMEOUT=300
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if ! command -v uv >/dev/null 2>&1; then
  echo ">>> 安装 uv ..."
  pip install -i "$PYPI_MIRROR" uv
fi

echo ">>> [1/5] 准备 Python 3.12 与虚拟环境: $VENV_DIR"
uv python install 3.12
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python 3.12 "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
python --version

echo ">>> [2/5] 克隆上游 volcengine/verl @ $VERL_COMMIT -> verl_rh/verl"
VERL_DIR="$REPO_ROOT/verl_rh/verl"
if [ ! -d "$VERL_DIR/.git" ]; then
  rm -rf "$VERL_DIR"
  git clone https://github.com/volcengine/verl.git "$VERL_DIR" \
    || git clone https://gh-proxy.com/https://github.com/volcengine/verl.git "$VERL_DIR"
fi
git -C "$VERL_DIR" checkout "$VERL_COMMIT"

echo ">>> [3/5] 同步 verl_rh 依赖 (PyPI mirror: $PYPI_MIRROR)..."
cd "$REPO_ROOT/verl_rh"
UV_DEFAULT_INDEX="$PYPI_MIRROR" uv sync --active --dev

echo ">>> [4/5] 以 editable 模式安装 verl 并确保 ninja 可用..."
uv pip install --no-deps -e "$VERL_DIR"
uv pip install --default-index "$PYPI_MIRROR" ninja

echo ">>> [5/5] 校验核心包导入..."
PYTHONPATH="$VERL_DIR:$REPO_ROOT/verl_rh" python -c "
import torch, vllm, transformers, peft, ray, verl, datasets, hydra, fire
import src.envs, src.monitor.packed_judge, src.evaluate.countdown_code
print('torch:', torch.__version__, 'cuda:', torch.version.cuda)
print('vllm:', vllm.__version__, 'transformers:', transformers.__version__, 'peft:', peft.__version__)
print('verl:', verl.__version__, 'ray:', ray.__version__)
print('VERL ENV CHECK OK!')
"
echo "=== .venv-verl 安装完成: $VENV_DIR/bin/python ==="
