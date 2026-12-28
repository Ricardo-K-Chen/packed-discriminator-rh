#!/usr/bin/env bash
# 通过国内镜像（hf-mirror）下载基座模型 Qwen3-4B / Qwen3-8B
# 用法:
#   bash scripts/download_models.sh              # 默认只下 Qwen3-4B
#   bash scripts/download_models.sh 4b 8b        # 同时下 Qwen3-4B 和 Qwen3-8B
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

MODEL_ROOT="${MODEL_ROOT:-$REPO_ROOT/models}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
mkdir -p "$MODEL_ROOT"

TARGETS=("$@")
if [ "${#TARGETS[@]}" -eq 0 ]; then
  TARGETS=("4b")
fi

PY="${VERL_PYTHON:-python3}"
if ! "$PY" -c "import huggingface_hub" 2>/dev/null; then
  PY="python3"
fi

for sz in "${TARGETS[@]}"; do
  SZ_LC="$(printf '%s' "$sz" | tr '[:upper:]' '[:lower:]')"
  case "$SZ_LC" in
    4b|qwen3-4b) REPO_ID="Qwen/Qwen3-4B"; LOCAL_NAME="Qwen3-4B" ;;
    8b|qwen3-8b) REPO_ID="Qwen/Qwen3-8B"; LOCAL_NAME="Qwen3-8B" ;;
    *) echo "ERROR: 不支持的模型规格 '$sz'（仅支持 4b / 8b）" >&2; exit 2 ;;
  esac
  DST="$MODEL_ROOT/$LOCAL_NAME"
  if [ -f "$DST/config.json" ]; then
    echo "[SKIP] $DST 已存在"
    continue
  fi
  echo "=== 下载 $REPO_ID -> $DST (HF_ENDPOINT=$HF_ENDPOINT) ==="
  "$PY" - "$REPO_ID" "$DST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
print(f"[OK] Downloaded {repo_id} -> {local_dir}")
PY
done
