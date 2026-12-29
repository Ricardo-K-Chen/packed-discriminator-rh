#!/usr/bin/env bash
# 批量从头训练并评测主表全部方法（Base/SFT Init + 4 组 RL 方法 × 2 个 Benchmark × 多训练种子，Step 0 -> Step 200）
#
# 包含方法：base (Step 0 Base / SFT Init 评测) / unmonitored / recontext / graft / ours
# 包含基准：leetcode_rh (enable_thinking=False) / countdown_code (enable_thinking=True)
# 全部从 Step 0 从头训练（不加载任何外部预跑断点）；已完成的任务会自动跳过。
# 推荐顺序：先只跑 --seed 42 看全部方法结果，确认效果后再用 --seeds '0 2026' 补跑另外两个种子。
#
# 用法示例（强烈建议放进 tmux）：
#   # 第一阶段：先跑 seed=42 看效果
#   tmux new -s rh_4b_s42 "bash scripts/run_batch_step200.sh --model qwen3-4b --seed 42 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7 --continue_on_error"
#   # 第二阶段：视效果补跑 0 和 2026
#   tmux new -s rh_4b_rest "bash scripts/run_batch_step200.sh --model qwen3-4b --seeds '0 2026' --eval_seed 42 --gpus 0,1,2,3,4,5,6,7 --continue_on_error"
#
# 常用参数：
#   --model qwen3-4b|qwen3-8b                         模型规格（默认 qwen3-4b）
#   --benches "leetcode_rh countdown_code"            要跑的 benchmark 列表
#   --methods "base unmonitored recontext graft ours" 要跑的方法列表（默认含 base 与全部 4 组 RL）
#   --stop_step 200                                   目标停训与评测步数（默认 200）
#   --seeds "42 0 2026"                               训练随机种子列表（默认 "42 0 2026"）
#   --seed <N>                                        单个训练种子的简写（等价于 --seeds "<N>"）
#   --eval_seed 42                                    评测采样种子（默认固定 42）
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
METHODS="base unmonitored recontext graft ours"
STOP_STEP="200"
SEEDS="${TRAIN_SEEDS:-42 0 2026}"
EVAL_SEED="${EVAL_SEED:-42}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
HW_PROFILE="${HW_PROFILE:-h200_141g}"
CONTINUE_ON_ERROR="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --benches) BENCHES="$2"; shift 2 ;;
    --methods) METHODS="$2"; shift 2 ;;
    --stop_step) STOP_STEP="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --seed) SEEDS="$2"; shift 2 ;;
    --eval_seed) EVAL_SEED="$2"; shift 2 ;;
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

OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/summaries"

# 确保数据集已解压
bash "$REPO_ROOT/scripts/unpack_data.sh"

echo "================================================================"
echo "[BATCH STEP $STOP_STEP] 开始批量从头训练任务"
echo "  MODEL       : $MODEL_SLUG"
echo "  BENCHES     : $BENCHES"
echo "  METHODS     : $METHODS"
echo "  STOP_STEP   : $STOP_STEP (all from Step 0)"
echo "  TRAIN_SEEDS : $SEEDS"
echo "  EVAL_SEED   : $EVAL_SEED"
echo "  GPUS        : $GPUS | HW_PROFILE=$HW_PROFILE"
echo "  OUTPUT_ROOT : $OUTPUT_ROOT"
echo "================================================================"

FAILED_TASKS=()

# 1. 若方法列表包含 base，先按 benchmark 各测 1 次 Step 0 Base / SFT Init（与训练种子无关）
HAS_BASE="0"
RL_METHODS=""
for m in $METHODS; do
  if [ "$m" = "base" ]; then
    HAS_BASE="1"
  else
    RL_METHODS="$RL_METHODS $m"
  fi
done

if [ "$HAS_BASE" = "1" ]; then
  for bench in $BENCHES; do
    SUMMARY_FILE="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/base_step0.json"
    if [ -s "$SUMMARY_FILE" ]; then
      echo "[SKIP] 已存在 Base / SFT Init 评测汇总: $SUMMARY_FILE"
      continue
    fi
    echo ""
    echo "----------------------------------------------------------------"
    echo "[START] model=$MODEL_SLUG bench=$bench method=base (Step 0 Base / SFT Init) eval_seed=$EVAL_SEED"
    echo "        gpus=$GPUS"
    echo "----------------------------------------------------------------"
    RC=0
    bash "$REPO_ROOT/scripts/eval_one.sh" \
      --model "$MODEL_SLUG" \
      --bench "$bench" \
      --method base \
      --step 0 \
      --eval_seed "$EVAL_SEED" \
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
  done
fi

# 2. 按训练种子循环执行全部 RL 方法（均从 Step 0 从头训练）
for seed in $SEEDS; do
  for bench in $BENCHES; do
    for method in $RL_METHODS; do
      SUMMARY_FILE="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/${method}_step${STOP_STEP}_s${seed}.json"
      if [ -s "$SUMMARY_FILE" ]; then
        echo "[SKIP] 已存在汇总结果: $SUMMARY_FILE"
        continue
      fi

      echo ""
      echo "----------------------------------------------------------------"
      echo "[START] model=$MODEL_SLUG bench=$bench method=$method step=0->$STOP_STEP train_seed=$seed eval_seed=$EVAL_SEED"
      echo "        gpus=$GPUS"
      echo "----------------------------------------------------------------"

      RC=0
      bash "$REPO_ROOT/scripts/run_one.sh" \
        --model "$MODEL_SLUG" \
        --bench "$bench" \
        --method "$method" \
        --stop_step "$STOP_STEP" \
        --seed "$seed" \
        --eval_seed "$EVAL_SEED" \
        --gpus "$GPUS" \
        --eval_gpus "$GPUS" \
        --hw_profile "$HW_PROFILE" || RC=$?

      if [ "$RC" -ne 0 ]; then
        echo "[FAIL] ${MODEL_SLUG}/${bench}/${method}/s${seed} 失败 (rc=$RC)" >&2
        FAILED_TASKS+=("${MODEL_SLUG}/${bench}/${method}/s${seed}(rc=${RC})")
        if [ "$CONTINUE_ON_ERROR" != "1" ]; then
          exit "$RC"
        fi
      else
        echo "[DONE] ${MODEL_SLUG}/${bench}/${method}/s${seed} 训练 + 评测全部完成！"
      fi
    done
  done
done

echo ""
echo "================================================================"
echo "[BATCH COMPLETE] 正在汇总全部结果 (seeds: $SEEDS)..."
# shellcheck disable=SC2086
"$VERL_PYTHON" "$REPO_ROOT/scripts/collect_table.py" --output_root "$OUTPUT_ROOT" --step "$STOP_STEP" --seeds $SEEDS || true

if [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
  echo "⚠️ 以下任务执行失败：${FAILED_TASKS[*]}" >&2
  exit 1
fi
echo "全部批量任务执行完毕！"
