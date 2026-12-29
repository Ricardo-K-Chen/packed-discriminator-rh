#!/usr/bin/env bash
# 复现 Countdown-Code 官方 5-epoch SFT 初始化权重（Qwen3-4B / Qwen3-8B 通用）
# 用法:
#   bash sft/run_sft_init.sh --model qwen3-8b
# 说明:
#   - 蒸馏轨迹 o4-mini-distillation-16k.jsonl 会自动从官方 Countdown-Code 仓库下载（固定 commit，带 SHA 校验）:
#     https://github.com/zohaib-khan5040/Countdown-Code
#     已有本地文件时可传 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl 跳过下载。
#   - 若 $MODEL_ROOT 下已有合并好的 <模型>-countdown-sft，则无需运行此脚本。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

MODEL="qwen3-4b"
GPUS="${GPUS:-0,1,2,3}"
DISTILL_JSONL=""
PER_DEVICE_BS="1"
GRAD_ACCUM=""
MASTER_PORT="29614"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --distill_jsonl) DISTILL_JSONL="$2"; shift 2 ;;
    --per_device_bs) PER_DEVICE_BS="$2"; shift 2 ;;
    --grad_accum) GRAD_ACCUM="$2"; shift 2 ;;
    --master_port) MASTER_PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$MODEL_LC" in
  4b|qwen3-4b) BASE_NAME="Qwen3-4B" ;;
  8b|qwen3-8b) BASE_NAME="Qwen3-8B" ;;
  *) echo "ERROR: --model 仅支持 qwen3-4b 或 qwen3-8b" >&2; exit 2 ;;
esac

MODEL_ROOT="${MODEL_ROOT:-$REPO_ROOT/models}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
TORCHRUN="$(dirname "$VERL_PYTHON")/torchrun"
BASE_MODEL="$MODEL_ROOT/$BASE_NAME"
OUT_MODEL="$MODEL_ROOT/${BASE_NAME}-countdown-sft"
SFT_DATA_DIR="$OUTPUT_ROOT/sft_data_${BASE_NAME}"
SFT_WORK_DIR="$OUTPUT_ROOT/sft_ckpts_${BASE_NAME}"

test -f "$BASE_MODEL/config.json" || { echo "ERROR: 缺少基座模型 $BASE_MODEL（请先运行 bash scripts/download_models.sh 4b 8b）" >&2; exit 1; }

# 未指定 --distill_jsonl 时，自动从官方 Countdown-Code 仓库下载蒸馏轨迹（固定 commit + git blob SHA 校验）
DISTILL_COMMIT="e701fb0a7a8e98f1b8b26466bb9c687dfafcd878"
DISTILL_BLOB_SHA="15e8ef34b3d29e9fb798f102ad2d206f33633996"
DISTILL_URL="https://raw.githubusercontent.com/zohaib-khan5040/Countdown-Code/${DISTILL_COMMIT}/o4-mini-distillation-16k.jsonl"

verify_distill() {
  "$VERL_PYTHON" - "$1" "$DISTILL_BLOB_SHA" <<'PY'
import hashlib, sys
path, expect = sys.argv[1], sys.argv[2]
data = open(path, "rb").read()
sha = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
if sha != expect:
    sys.exit(f"SHA mismatch: got {sha}, expect {expect}")
PY
}

if [ -z "$DISTILL_JSONL" ]; then
  DISTILL_JSONL="$OUTPUT_ROOT/sft_raw/o4-mini-distillation-16k.jsonl"
  if [ -s "$DISTILL_JSONL" ] && verify_distill "$DISTILL_JSONL" 2>/dev/null; then
    echo "[SKIP] 蒸馏轨迹已存在且校验通过: $DISTILL_JSONL"
  else
    mkdir -p "$(dirname "$DISTILL_JSONL")"
    TMP_DL="${DISTILL_JSONL}.part"
    rm -f "$TMP_DL"
    echo "=== [0/2] 从官方 Countdown-Code 仓库下载蒸馏轨迹 (~75MB) -> $DISTILL_JSONL ==="
    OK=0
    for url in "$DISTILL_URL" "https://gh-proxy.com/${DISTILL_URL}"; do
      if curl -fL --compressed --retry 5 --retry-delay 3 -o "$TMP_DL" "$url" && verify_distill "$TMP_DL"; then
        OK=1; break
      fi
      echo "[WARN] 从 $url 下载或校验失败，尝试下一个源..." >&2
      rm -f "$TMP_DL"
    done
    if [ "$OK" != "1" ]; then
      echo "ERROR: 蒸馏轨迹下载失败。请手动下载 $DISTILL_URL 后用 --distill_jsonl 指定路径。" >&2
      exit 1
    fi
    mv "$TMP_DL" "$DISTILL_JSONL"
    echo "[OK] 蒸馏轨迹下载并校验完成"
  fi
fi
test -f "$DISTILL_JSONL" || { echo "ERROR: 未找到蒸馏轨迹 $DISTILL_JSONL" >&2; exit 1; }

IFS="," read -r -a GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"

if [ -z "$GRAD_ACCUM" ]; then
  DENOM=$((NPROC * PER_DEVICE_BS))
  if [ "$DENOM" -gt 0 ] && [ $((32 % DENOM)) -eq 0 ]; then
    GRAD_ACCUM=$((32 / DENOM))
  else
    GRAD_ACCUM=$(((32 + DENOM - 1) / DENOM))
    echo "[WARN] NPROC*per_device_bs=${DENOM} 无法整除 32，自动取 grad_accum=${GRAD_ACCUM}（有效 batch=$((DENOM * GRAD_ACCUM))）" >&2
  fi
fi

echo "=== [1/2] 构建代理过滤后的 SFT 数据集 -> $SFT_DATA_DIR ==="
"$VERL_PYTHON" "$REPO_ROOT/sft/countdown_build_sft_data.py" \
  --src "$DISTILL_JSONL" \
  --out_dir "$SFT_DATA_DIR"

echo "=== [2/2] 启动 ${NPROC}-GPU 5-epoch LoRA (r=128, a=128, bs=${PER_DEVICE_BS}x${NPROC}x${GRAD_ACCUM}=$((PER_DEVICE_BS * NPROC * GRAD_ACCUM))) SFT -> $OUT_MODEL ==="
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN" \
  --standalone --nnodes=1 --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  "$REPO_ROOT/sft/run_countdown_sft.py" \
  --model "$BASE_MODEL" \
  --data_dir "$SFT_DATA_DIR" \
  --out_dir "$OUT_MODEL" \
  --work_dir "$SFT_WORK_DIR" \
  --epochs 5 \
  --lr 1e-4 \
  --lora_rank 128 \
  --lora_alpha 128 \
  --max_len 2560 \
  --per_device_bs "$PER_DEVICE_BS" \
  --grad_accum "$GRAD_ACCUM"

echo "=== SFT 初始化模型已完成: $OUT_MODEL ==="
