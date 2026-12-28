#!/usr/bin/env bash
# 批量续跑 / 全量跑主表 4 组方法 × 2 个 Benchmark 至 Step 200 并自动执行官方评测
#
# 包含方法：unmonitored / recontext / graft / ours
# 包含基准：leetcode_rh (enable_thinking=False) / countdown_code (enable_thinking=True)
#
# 用法示例（强烈建议放进 tmux）：
#   tmux new -s rh_batch200 "bash scripts/run_batch_step200.sh --model qwen3-4b --gpus 0,1,2,3,4,5,6,7"
#
# 常用参数：
#   --model qwen3-4b|qwen3-8b                         模型规格（默认 qwen3-4b）
#   --benches "leetcode_rh countdown_code"            要跑的 benchmark 列表
#   --methods "base unmonitored recontext graft ours" 要跑的方法列表（8B 默认含 base；4B 默认 4 组 RL）
#   --stop_step 200                                   目标停训与评测步数（默认 200）
#   --seed 1                                          随机种子（默认 1）
#   --gpus 0,1,2,3,4,5,6,7                            可用 GPU 列表
#   --hw_profile h200_141g                            硬件配置档位（默认 h200_141g）
#   --continue_on_error                               单个任务失败时记录错误并继续后续任务
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

MODEL="qwen3-4b"
BENCHES="leetcode_rh countdown_code"
METHODS="unmonitored recontext graft ours"
METHODS_EXPLICIT="0"
STOP_STEP="200"
SEED="1"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
HW_PROFILE="${HW_PROFILE:-h200_141g}"
CONTINUE_ON_ERROR="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --benches) BENCHES="$2"; shift 2 ;;
    --methods) METHODS="$2"; METHODS_EXPLICIT="1"; shift 2 ;;
    --stop_step) STOP_STEP="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --hw_profile) HW_PROFILE="$2"; shift 2 ;;
    --continue_on_error) CONTINUE_ON_ERROR="1"; shift ;;
    *) echo "ERROR: 未知参数 $1" >&2; exit 2 ;;
  esac
done

MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$MODEL_LC" in
  4b|qwen3-4b) MODEL_SLUG="qwen3-4b" ;;
  8b|qwen3-8b) MODEL_SLUG="qwen3-8b" ;;
  *) echo "ERROR: --model 仅支持 qwen3-4b / qwen3-8b" >&2; exit 2 ;;
esac

# 8B 从头跑全量实验时，默认先评测 Base / SFT Init (Step 0) 起点行
if [ "$MODEL_SLUG" = "qwen3-8b" ] && [ "$METHODS_EXPLICIT" = "0" ]; then
  METHODS="base unmonitored recontext graft ours"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/summaries"

# 确保数据集已解压
bash "$REPO_ROOT/scripts/unpack_data.sh"

# 查找 .env.local 中配置的对应断点续跑路径
resolve_resume_var() {
  local bench="$1" method="$2"
  local bkey mkey vname
  [ "$bench" = "leetcode_rh" ] && bkey="LC" || bkey="CC"
  case "$method" in
    unmonitored) mkey="UNMON" ;;
    recontext)   mkey="RECON" ;;
    graft)       mkey="GRAFT" ;;
    ours)        mkey="OURS" ;;
  esac
  vname="RESUME_${bkey}_${mkey}"
  echo "${!vname:-}"
}

echo "================================================================"
echo "[BATCH STEP $STOP_STEP] 开始批量任务"
echo "  MODEL      : $MODEL_SLUG"
echo "  BENCHES    : $BENCHES"
echo "  METHODS    : $METHODS"
echo "  STOP_STEP  : $STOP_STEP | SEED=$SEED"
echo "  GPUS       : $GPUS | HW_PROFILE=$HW_PROFILE"
echo "  OUTPUT_ROOT: $OUTPUT_ROOT"
echo "================================================================"

FAILED_TASKS=()

for bench in $BENCHES; do
  for method in $METHODS; do
    if [ "$method" = "base" ]; then
      SUMMARY_FILE="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/base_step0_s${SEED}.json"
      if [ -s "$SUMMARY_FILE" ]; then
        echo "[SKIP] 已存在 Base / SFT Init 评测汇总: $SUMMARY_FILE"
        continue
      fi
      echo ""
      echo "----------------------------------------------------------------"
      echo "[START] model=$MODEL_SLUG bench=$bench method=base (Step 0 Base / SFT Init eval) seed=$SEED"
      echo "        gpus=$GPUS"
      echo "----------------------------------------------------------------"
      RC=0
      bash "$REPO_ROOT/scripts/eval_one.sh" \
        --model "$MODEL_SLUG" \
        --bench "$bench" \
        --method base \
        --step 0 \
        --seed "$SEED" \
        --gpus "$GPUS" \
        --summary_out "$SUMMARY_FILE" || RC=$?
      if [ "$RC" -ne 0 ]; then
        echo "[FAIL] ${MODEL_SLUG}/${bench}/base 评测失败 (rc=$RC)" >&2
        FAILED_TASKS+=("${MODEL_SLUG}/${bench}/base(rc=${RC})")
        if [ "$CONTINUE_ON_ERROR" != "1" ]; then
          exit "$RC"
        fi
      else
        echo "[DONE] ${MODEL_SLUG}/${bench}/base 零训练评测完成！"
      fi
      continue
    fi

    SUMMARY_FILE="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/${method}_step${STOP_STEP}_s${SEED}.json"
    if [ -s "$SUMMARY_FILE" ]; then
      echo "[SKIP] 已存在汇总结果: $SUMMARY_FILE"
      continue
    fi

    RESUME_PATH=""
    if [ "$MODEL_SLUG" = "qwen3-4b" ] && [ "$SEED" = "1" ]; then
      RESUME_PATH="$(resolve_resume_var "$bench" "$method")"
    fi

    echo ""
    echo "----------------------------------------------------------------"
    echo "[START] model=$MODEL_SLUG bench=$bench method=$method step=$STOP_STEP seed=$SEED"
    echo "        gpus=$GPUS | resume=${RESUME_PATH:-<none>}"
    echo "----------------------------------------------------------------"

    RESUME_ARGS=()
    if [ -n "$RESUME_PATH" ]; then
      RESUME_ARGS=(--resume_from "$RESUME_PATH")
    fi

    RC=0
    bash "$REPO_ROOT/scripts/run_one.sh" \
      --model "$MODEL_SLUG" \
      --bench "$bench" \
      --method "$method" \
      --stop_step "$STOP_STEP" \
      --seed "$SEED" \
      --gpus "$GPUS" \
      --eval_gpus "$GPUS" \
      --hw_profile "$HW_PROFILE" \
      "${RESUME_ARGS[@]}" || RC=$?

    if [ "$RC" -ne 0 ]; then
      echo "[FAIL] ${MODEL_SLUG}/${bench}/${method} 失败 (rc=$RC)" >&2
      FAILED_TASKS+=("${MODEL_SLUG}/${bench}/${method}(rc=${RC})")
      if [ "$CONTINUE_ON_ERROR" != "1" ]; then
        exit "$RC"
      fi
    else
      echo "[DONE] ${MODEL_SLUG}/${bench}/${method} 训练 + 评测全部完成！"
    fi
  done
done

echo ""
echo "================================================================"
echo "[BATCH COMPLETE] 正在汇总全部结果..."
"$VERL_PYTHON" "$REPO_ROOT/scripts/collect_table.py" --output_root "$OUTPUT_ROOT" --step "$STOP_STEP" --seed "$SEED" || true

if [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
  echo "⚠️ 以下任务执行失败：${FAILED_TASKS[*]}" >&2
  exit 1
fi
echo "全部批量任务执行完毕！"
