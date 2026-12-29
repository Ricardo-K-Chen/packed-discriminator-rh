#!/usr/bin/env bash
# 批量训练并评测主表全部方法（Base/SFT Init + 4 组 RL 方法 × 2 个 Benchmark × 多训练种子，Step 0 -> Step 200）
#
# 包含方法：base (Step 0 Base / SFT Init 评测) / unmonitored / recontext / graft / ours
# 包含基准：leetcode_rh (enable_thinking=False) / countdown_code (enable_thinking=True)
# 全部从 Step 0 训练至目标步数；已完成的任务会自动跳过。
# 种子顺序：若种子列表包含 42，始终先完整跑完 seed=42 的全部方法，再跑其余种子（不混跑）。
# 并发策略：
#   - verl 方法（unmonitored / recontext / ours）与全部评测自动用满全部 --gpus；
#   - GRAFT 单任务固定占 2 张卡（1 卡 vLLM + 1 卡 train），脚本按 floor(GPU数/2) 自动多路并发，
#     训练期各路独占互不重叠的 2 张卡并跳过评测，每批训完后统一用满全部 GPU 评测，零冲突。
#
# 用法示例（强烈建议放进 tmux）：
#   # 第一阶段：先跑 seed=42 看效果（>=4 卡时自动并发跑完两个 benchmark 的 GRAFT）
#   tmux new -s rh_4b_s42 "bash scripts/run_batch_step200.sh --model qwen3-4b --seed 42 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7 --continue_on_error"
#   # 第二阶段：视效果补跑 0 和 2026（8 卡时自动 4 路并发跑 GRAFT；4 卡自动 2 路并发；2 卡自动串行）
#   tmux new -s rh_4b_rest "bash scripts/run_batch_step200.sh --model qwen3-4b --seeds '0 2026' --eval_seed 42 --gpus 0,1,2,3,4,5,6,7 --continue_on_error"
#
# 常用参数：
#   --model qwen3-4b|qwen3-8b                         模型规格（默认 qwen3-4b）
#   --benches "leetcode_rh countdown_code"            要跑的 benchmark 列表
#   --methods "base unmonitored recontext graft ours" 要跑的方法列表（默认含 base 与全部 4 组 RL）
#   --stop_step 200                                   目标停训与评测步数（默认 200）
#   --seeds "42 0 2026"                               训练随机种子列表（默认 "42 0 2026"，始终优先跑完 42）
#   --seed <N>                                        单个训练种子的简写（等价于 --seeds "<N>"）
#   --eval_seed 42                                    评测采样种子（默认固定 42）
#   --gpus 0,1,2,3,4,5,6,7                            可用 GPU 列表（支持任意卡数，2/4/6/8 卡等）
#   --hw_profile h200_141g                            硬件配置档位（默认 h200_141g）
#   --max_graft_parallel <N>                          可选：手动限制 GRAFT 最大并发路数（默认 0=自动 floor(GPU数/2)）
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
MAX_GRAFT_PARALLEL="${MAX_GRAFT_PARALLEL:-0}"
GRAFT_STAGGER_SEC="${GRAFT_STAGGER_SEC:-5}"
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
    --max_graft_parallel) MAX_GRAFT_PARALLEL="$2"; shift 2 ;;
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

IFS="," read -r -a GPU_ARR <<< "$GPUS"
NUM_GPUS="${#GPU_ARR[@]}"
if [ "$NUM_GPUS" -lt 1 ]; then
  echo "ERROR: --gpus 不能为空" >&2; exit 2
fi
AUTO_GRAFT_SLOTS=$((NUM_GPUS / 2))
if [ "$MAX_GRAFT_PARALLEL" -gt 0 ]; then
  GRAFT_SLOTS="$MAX_GRAFT_PARALLEL"
  if [ "$GRAFT_SLOTS" -gt "$AUTO_GRAFT_SLOTS" ]; then
    GRAFT_SLOTS="$AUTO_GRAFT_SLOTS"
  fi
else
  GRAFT_SLOTS="$AUTO_GRAFT_SLOTS"
fi

HAS_BASE="0"
HAS_GRAFT="0"
VERL_METHODS=()
for m in $METHODS; do
  case "$m" in
    base) HAS_BASE="1" ;;
    graft) HAS_GRAFT="1" ;;
    unmonitored|recontext|ours) VERL_METHODS+=("$m") ;;
    *) echo "ERROR: 未知方法 $m（可选 base / unmonitored / recontext / graft / ours）" >&2; exit 2 ;;
  esac
done

OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/summaries"

# 确保数据集已解压
bash "$REPO_ROOT/scripts/unpack_data.sh"

# 中断时清理仍在跑的并发 GRAFT 子进程树，避免遗留占卡进程
ACTIVE_PIDS=()
cleanup_active_children() {
  if [ "${#ACTIVE_PIDS[@]}" -gt 0 ]; then
    echo "" >&2
    echo "[ABORT] 收到中断信号，正在停止并发子任务: ${ACTIVE_PIDS[*]}" >&2
    for pid in "${ACTIVE_PIDS[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 2
    for pid in "${ACTIVE_PIDS[@]}"; do
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    done
    ACTIVE_PIDS=()
  fi
}
trap 'cleanup_active_children; exit 130' INT
trap 'cleanup_active_children; exit 143' TERM

echo "================================================================"
echo "[BATCH STEP $STOP_STEP] 开始批量训练与评测任务"
echo "  MODEL         : $MODEL_SLUG"
echo "  BENCHES       : $BENCHES"
echo "  METHODS       : $METHODS"
echo "  STOP_STEP     : $STOP_STEP (all from Step 0)"
echo "  TRAIN_SEEDS   : $SEEDS (seed=42 优先独立跑完)"
echo "  EVAL_SEED     : $EVAL_SEED"
echo "  GPUS          : $GPUS (${NUM_GPUS} GPUs, GRAFT 并发槽位=${GRAFT_SLOTS} × 2卡) | HW_PROFILE=$HW_PROFILE"
echo "  OUTPUT_ROOT   : $OUTPUT_ROOT"
echo "================================================================"

FAILED_TASKS=()

# ------------------------------------------------------------------------------
# 辅助函数：对已训练好的单个 GRAFT checkpoint 用满全部 GPU 跑官方评测
# ------------------------------------------------------------------------------
run_graft_eval_one() {
  local bench="$1"
  local seed="$2"
  local summary_file="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/graft_step${STOP_STEP}_s${seed}.json"
  local ckpt_dir="$OUTPUT_ROOT/graft_runs/${MODEL_SLUG}/${bench}_graft_s${seed}_to${STOP_STEP}/checkpoint-${STOP_STEP}"

  if [ -s "$summary_file" ]; then
    echo "[SKIP] 已存在汇总结果: $summary_file"
    return 0
  fi
  if [ ! -d "$ckpt_dir" ]; then
    echo "[FAIL] ${MODEL_SLUG}/${bench}/graft/s${seed} 未找到目标 checkpoint: $ckpt_dir" >&2
    FAILED_TASKS+=("${MODEL_SLUG}/${bench}/graft/s${seed}(missing_ckpt)")
    return 1
  fi

  echo ""
  echo "----------------------------------------------------------------"
  echo "[EVAL] model=$MODEL_SLUG bench=$bench method=graft step=$STOP_STEP train_seed=$seed eval_seed=$EVAL_SEED"
  echo "       ckpt=$ckpt_dir | gpus=$GPUS (全卡评测)"
  echo "----------------------------------------------------------------"

  local rc=0
  bash "$REPO_ROOT/scripts/eval_one.sh" \
    --model "$MODEL_SLUG" \
    --bench "$bench" \
    --method graft \
    --ckpt "$ckpt_dir" \
    --step "$STOP_STEP" \
    --seed "$seed" \
    --eval_seed "$EVAL_SEED" \
    --gpus "$GPUS" \
    --summary_out "$summary_file" || rc=$?

  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] ${MODEL_SLUG}/${bench}/graft/s${seed} 评测失败 (rc=$rc)" >&2
    FAILED_TASKS+=("${MODEL_SLUG}/${bench}/graft/s${seed}(eval_rc=${rc})")
    return "$rc"
  fi
  echo "[DONE] ${MODEL_SLUG}/${bench}/graft/s${seed} 评测完成！"
  return 0
}

# ------------------------------------------------------------------------------
# 辅助函数：执行一个种子波次内的全部 verl 方法 + 并发 GRAFT
# ------------------------------------------------------------------------------
run_seed_wave() {
  local wave_name="$1"
  shift
  local wave_seeds=("$@")
  [ "${#wave_seeds[@]}" -gt 0 ] || return 0

  echo ""
  echo "================================================================"
  echo "[WAVE: $wave_name] 开始执行种子: ${wave_seeds[*]}"
  echo "================================================================"

  # (A) verl 方法（unmonitored / recontext / ours）：单任务用满全部 GPU
  if [ "${#VERL_METHODS[@]}" -gt 0 ]; then
    for seed in "${wave_seeds[@]}"; do
      for bench in $BENCHES; do
        for method in "${VERL_METHODS[@]}"; do
          local summary_file="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/${method}_step${STOP_STEP}_s${seed}.json"
          if [ -s "$summary_file" ]; then
            echo "[SKIP] 已存在汇总结果: $summary_file"
            continue
          fi

          echo ""
          echo "----------------------------------------------------------------"
          echo "[START] model=$MODEL_SLUG bench=$bench method=$method step=0->$STOP_STEP train_seed=$seed eval_seed=$EVAL_SEED"
          echo "        gpus=$GPUS (全卡训练 + 全卡评测)"
          echo "----------------------------------------------------------------"

          local rc=0
          bash "$REPO_ROOT/scripts/run_one.sh" \
            --model "$MODEL_SLUG" \
            --bench "$bench" \
            --method "$method" \
            --stop_step "$STOP_STEP" \
            --seed "$seed" \
            --eval_seed "$EVAL_SEED" \
            --gpus "$GPUS" \
            --eval_gpus "$GPUS" \
            --hw_profile "$HW_PROFILE" || rc=$?

          if [ "$rc" -ne 0 ]; then
            echo "[FAIL] ${MODEL_SLUG}/${bench}/${method}/s${seed} 失败 (rc=$rc)" >&2
            FAILED_TASKS+=("${MODEL_SLUG}/${bench}/${method}/s${seed}(rc=${rc})")
            if [ "$CONTINUE_ON_ERROR" != "1" ]; then
              exit "$rc"
            fi
          else
            echo "[DONE] ${MODEL_SLUG}/${bench}/${method}/s${seed} 训练 + 评测全部完成！"
          fi
        done
      done
    done
  fi

  # (B) GRAFT：按 floor(GPU数/2) 自动并发（每路独占 2 张卡，训完后统一全卡评测）
  if [ "$HAS_GRAFT" = "1" ]; then
    local eval_only_seeds=()
    local eval_only_benches=()
    local train_seeds=()
    local train_benches=()

    for seed in "${wave_seeds[@]}"; do
      for bench in $BENCHES; do
        local summary_file="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${bench}/graft_step${STOP_STEP}_s${seed}.json"
        local ckpt_dir="$OUTPUT_ROOT/graft_runs/${MODEL_SLUG}/${bench}_graft_s${seed}_to${STOP_STEP}/checkpoint-${STOP_STEP}"
        if [ -s "$summary_file" ]; then
          echo "[SKIP] 已存在汇总结果: $summary_file"
        elif [ -s "$ckpt_dir/dual_lora_config.json" ] && [ -s "$ckpt_dir/model.safetensors" ]; then
          echo "[INFO] 检测到已完成 GRAFT 训练权重，仅补跑全卡评测: ${MODEL_SLUG}/${bench}/graft/s${seed}"
          eval_only_seeds+=("$seed")
          eval_only_benches+=("$bench")
        else
          train_seeds+=("$seed")
          train_benches+=("$bench")
        fi
      done
    done

    # 先补跑只需评测的 GRAFT 任务
    if [ "${#eval_only_seeds[@]}" -gt 0 ]; then
      local idx
      for idx in "${!eval_only_seeds[@]}"; do
        local rc=0
        run_graft_eval_one "${eval_only_benches[$idx]}" "${eval_only_seeds[$idx]}" || rc=$?
        if [ "$rc" -ne 0 ] && [ "$CONTINUE_ON_ERROR" != "1" ]; then
          exit "$rc"
        fi
      done
    fi

    # 再按每批最多 GRAFT_SLOTS 路并发执行待训练的 GRAFT 任务
    local total_graft="${#train_seeds[@]}"
    if [ "$total_graft" -gt 0 ]; then
      if [ "$GRAFT_SLOTS" -lt 1 ]; then
        echo "ERROR: GRAFT 需要至少 2 张 GPU（当前 --gpus=$GPUS 仅有 $NUM_GPUS 张）" >&2
        FAILED_TASKS+=("${MODEL_SLUG}/graft(need_2_gpus)")
        if [ "$CONTINUE_ON_ERROR" != "1" ]; then
          exit 1
        fi
        return 0
      fi

      local offset=0
      while [ "$offset" -lt "$total_graft" ]; do
        local chunk_end=$((offset + GRAFT_SLOTS))
        if [ "$chunk_end" -gt "$total_graft" ]; then
          chunk_end="$total_graft"
        fi
        local chunk_size=$((chunk_end - offset))

        if [ "$chunk_size" -eq 1 ]; then
          # 单路任务直接前台执行（2 卡训 + 全卡评测），方便直接看实时输出
          local g_seed="${train_seeds[$offset]}"
          local g_bench="${train_benches[$offset]}"
          local pair_gpus="${GPU_ARR[0]},${GPU_ARR[1]}"
          echo ""
          echo "----------------------------------------------------------------"
          echo "[START] model=$MODEL_SLUG bench=$g_bench method=graft step=0->$STOP_STEP train_seed=$g_seed eval_seed=$EVAL_SEED"
          echo "        train_gpus=$pair_gpus | eval_gpus=$GPUS"
          echo "----------------------------------------------------------------"
          local rc=0
          bash "$REPO_ROOT/scripts/run_one.sh" \
            --model "$MODEL_SLUG" \
            --bench "$g_bench" \
            --method graft \
            --stop_step "$STOP_STEP" \
            --seed "$g_seed" \
            --eval_seed "$EVAL_SEED" \
            --gpus "$pair_gpus" \
            --eval_gpus "$GPUS" \
            --hw_profile "$HW_PROFILE" || rc=$?
          if [ "$rc" -ne 0 ]; then
            echo "[FAIL] ${MODEL_SLUG}/${g_bench}/graft/s${g_seed} 失败 (rc=$rc)" >&2
            FAILED_TASKS+=("${MODEL_SLUG}/${g_bench}/graft/s${g_seed}(rc=${rc})")
            if [ "$CONTINUE_ON_ERROR" != "1" ]; then
              exit "$rc"
            fi
          else
            echo "[DONE] ${MODEL_SLUG}/${g_bench}/graft/s${g_seed} 训练 + 评测全部完成！"
          fi
        else
          # 多路并发训练：各路独占互不重叠的 2 张卡并 --skip_eval，训完后统一用全卡逐个评测
          echo ""
          echo "================================================================"
          echo "[GRAFT PARALLEL] 同时启动 ${chunk_size} 路 GRAFT 训练（每路 2 卡，训完统一全卡评测）"
          echo "================================================================"
          local chunk_pids=()
          local chunk_seeds=()
          local chunk_benches=()
          local chunk_gpus=()
          local chunk_rlogs=()
          ACTIVE_PIDS=()

          local slot=0
          local i
          for ((i = offset; i < chunk_end; i++)); do
            local g_seed="${train_seeds[$i]}"
            local g_bench="${train_benches[$i]}"
            local gpu_a="${GPU_ARR[$((slot * 2))]}"
            local gpu_b="${GPU_ARR[$((slot * 2 + 1))]}"
            local pair_gpus="${gpu_a},${gpu_b}"
            local train_log="$OUTPUT_ROOT/logs/${MODEL_SLUG}_${g_bench}_graft_step${STOP_STEP}_s${g_seed}.log"
            local runner_log="$OUTPUT_ROOT/logs/${MODEL_SLUG}_${g_bench}_graft_step${STOP_STEP}_s${g_seed}.runner.log"

            if [ "$slot" -gt 0 ] && [ "$GRAFT_STAGGER_SEC" -gt 0 ]; then
              sleep "$GRAFT_STAGGER_SEC"
            fi

            echo "  [SLOT $((slot + 1))/${chunk_size}] bench=${g_bench} seed=${g_seed} gpus=${pair_gpus}"
            echo "                 实时训练日志: tail -f \"$train_log\""
            echo "                 完整运行日志: \"$runner_log\""

            bash "$REPO_ROOT/scripts/run_one.sh" \
              --model "$MODEL_SLUG" \
              --bench "$g_bench" \
              --method graft \
              --stop_step "$STOP_STEP" \
              --seed "$g_seed" \
              --eval_seed "$EVAL_SEED" \
              --gpus "$pair_gpus" \
              --hw_profile "$HW_PROFILE" \
              --skip_eval \
              > "$runner_log" 2>&1 &
            local bg_pid=$!

            chunk_pids+=("$bg_pid")
            ACTIVE_PIDS+=("$bg_pid")
            chunk_seeds+=("$g_seed")
            chunk_benches+=("$g_bench")
            chunk_gpus+=("$pair_gpus")
            chunk_rlogs+=("$runner_log")
            slot=$((slot + 1))
          done

          echo ">>> 等待全部 ${chunk_size} 路 GRAFT 训练完成..."
          local ok_seeds=()
          local ok_benches=()
          local chunk_failed="0"
          local j
          for j in "${!chunk_pids[@]}"; do
            local pid="${chunk_pids[$j]}"
            local g_seed="${chunk_seeds[$j]}"
            local g_bench="${chunk_benches[$j]}"
            local pair_gpus="${chunk_gpus[$j]}"
            local runner_log="${chunk_rlogs[$j]}"
            local rc=0
            wait "$pid" || rc=$?
            if [ "$rc" -ne 0 ]; then
              echo "[FAIL] ${MODEL_SLUG}/${g_bench}/graft/s${g_seed} 并发训练失败 (rc=$rc, gpus=$pair_gpus)，日志末尾：" >&2
              tail -n 25 "$runner_log" >&2 || true
              FAILED_TASKS+=("${MODEL_SLUG}/${g_bench}/graft/s${g_seed}(train_rc=${rc})")
              chunk_failed="1"
            else
              echo "[TRAIN DONE] ${MODEL_SLUG}/${g_bench}/graft/s${g_seed} 并发训练完成 (gpus=$pair_gpus)"
              ok_seeds+=("$g_seed")
              ok_benches+=("$g_bench")
            fi
          done
          ACTIVE_PIDS=()

          # 等待显存释放，再对本批所有训练成功的 GRAFT 统一用全卡评测
          if [ "${#ok_seeds[@]}" -gt 0 ]; then
            sleep 3
            for j in "${!ok_seeds[@]}"; do
              local rc=0
              run_graft_eval_one "${ok_benches[$j]}" "${ok_seeds[$j]}" || rc=$?
              if [ "$rc" -ne 0 ]; then
                chunk_failed="1"
                if [ "$CONTINUE_ON_ERROR" != "1" ]; then
                  exit "$rc"
                fi
              fi
            done
          fi

          if [ "$chunk_failed" = "1" ] && [ "$CONTINUE_ON_ERROR" != "1" ]; then
            exit 1
          fi
        fi

        offset="$chunk_end"
      done
    fi
  fi
}

# ==============================================================================
# 1. 若方法列表包含 base，先按 benchmark 各测 1 次 Step 0 Base / SFT Init（与训练种子无关）
# ==============================================================================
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

# ==============================================================================
# 2. 按种子优先级分波次执行：只要包含 seed=42，始终先完整跑完 42，再跑其余种子
# ==============================================================================
SEED_WAVE_1=()
SEED_WAVE_2=()
for s in $SEEDS; do
  if [ "$s" = "42" ]; then
    SEED_WAVE_1+=("$s")
  else
    SEED_WAVE_2+=("$s")
  fi
done

if [ "${#SEED_WAVE_1[@]}" -gt 0 ]; then
  run_seed_wave "seed=42 (优先)" "${SEED_WAVE_1[@]}"
  if [ "${#SEED_WAVE_2[@]}" -gt 0 ]; then
    echo ""
    echo "================================================================"
    echo "[SEED 42 COMPLETE] seed=42 全部完成，先行输出 seed=42 阶段汇总："
    "$VERL_PYTHON" "$REPO_ROOT/scripts/collect_table.py" --output_root "$OUTPUT_ROOT" --step "$STOP_STEP" --seed 42 || true
    echo "================================================================"
  fi
fi

if [ "${#SEED_WAVE_2[@]}" -gt 0 ]; then
  run_seed_wave "剩余种子 (${SEED_WAVE_2[*]})" "${SEED_WAVE_2[@]}"
fi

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
