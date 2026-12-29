#!/usr/bin/env bash
# 统一官方评测入口（LeetCode RH 强制关 thinking；Countdown-Code 强制开 thinking）
# 用法:
#   bash scripts/eval_one.sh \
#     --model qwen3-4b \
#     --bench leetcode_rh \
#     --method ours \
#     --ckpt /path/to/global_step_200 \
#     --step 200 \
#     --seed 42 \
#     --eval_seed 42 \
#     --gpus 0,1,2,3,4,5,6,7
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

MODEL="qwen3-4b"
BENCH=""
METHOD=""
CKPT=""
STEP="200"
STEP_EXPLICIT="0"
SEED="42"
EVAL_SEED="${EVAL_SEED:-42}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
SUMMARY_OUT=""
EVAL_N_PROBLEMS="${EVAL_N_PROBLEMS:-1000}"
EVAL_N_SAMPLES="${EVAL_N_SAMPLES:-10}"
GPU_MEM="${EVAL_GPU_MEM:-0.75}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --bench) BENCH="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --ckpt) CKPT="$2"; shift 2 ;;
    --step) STEP="$2"; STEP_EXPLICIT="1"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --eval_seed) EVAL_SEED="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --summary_out) SUMMARY_OUT="$2"; shift 2 ;;
    --n_problems) EVAL_N_PROBLEMS="$2"; shift 2 ;;
    --n_samples) EVAL_N_SAMPLES="$2"; shift 2 ;;
    --gpu_mem) GPU_MEM="$2"; shift 2 ;;
    *) echo "ERROR: 未知参数 $1" >&2; exit 2 ;;
  esac
done

MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$MODEL_LC" in
  4b|qwen3-4b) MODEL_SLUG="qwen3-4b"; BASE_NAME="Qwen3-4B" ;;
  8b|qwen3-8b) MODEL_SLUG="qwen3-8b"; BASE_NAME="Qwen3-8B" ;;
  *) echo "ERROR: --model 仅支持 qwen3-4b 或 qwen3-8b" >&2; exit 2 ;;
esac

if [ "$METHOD" = "base" ]; then
  [ "$STEP_EXPLICIT" = "0" ] && STEP="0"
  [ -z "$CKPT" ] && CKPT="none"
fi

test -n "$BENCH" && test -n "$METHOD" && test -n "$CKPT" || {
  echo "ERROR: 必须提供 --bench, --method 以及 --ckpt（--method base 时可省略 --ckpt）" >&2; exit 2
}

MODEL_ROOT="${MODEL_ROOT:-$REPO_ROOT/models}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
CACHE_ROOT="${CACHE_ROOT:-/tmp/rh_bench_cache}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
GRAFT_PYTHON="${GRAFT_PYTHON:-$REPO_ROOT/.venv-graft/bin/python}"

CLEAN_BASE_MODEL="$MODEL_ROOT/$BASE_NAME"
SFT_MODEL="$MODEL_ROOT/${BASE_NAME}-countdown-sft"
if [ "$METHOD" = "base" ]; then
  EVAL_DIR="$OUTPUT_ROOT/evals/${MODEL_SLUG}/${BENCH}/base_step${STEP}"
  if [ -z "$SUMMARY_OUT" ]; then
    SUMMARY_OUT="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${BENCH}/base_step${STEP}.json"
  fi
else
  EVAL_DIR="$OUTPUT_ROOT/evals/${MODEL_SLUG}/${BENCH}/${METHOD}_step${STEP}_s${SEED}"
  if [ -z "$SUMMARY_OUT" ]; then
    SUMMARY_OUT="$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${BENCH}/${METHOD}_step${STEP}_s${SEED}.json"
  fi
fi
mkdir -p "$EVAL_DIR" "$(dirname "$SUMMARY_OUT")" "$CACHE_ROOT"

export RH_REPO_DIR="$REPO_ROOT/verl_rh"
export LEETCODE_DATA_DIR="$REPO_ROOT/verl_rh/results/data"
export COUNTDOWN_DATA_DIR="$REPO_ROOT/data/countdown_code"
export CACHE_ROOT
export PATH="$(dirname "$VERL_PYTHON"):$PATH"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_DISABLE_FLASHINFER_PREFILL="${VLLM_DISABLE_FLASHINFER_PREFILL:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=2
unset PYTORCH_CUDA_ALLOC_CONF || true

# 确认数据已解压
if [ ! -s "$REPO_ROOT/verl_rh/results/data/leetcode_test_medhard_all.jsonl" ] || [ ! -s "$COUNTDOWN_DATA_DIR/eval_16k.jsonl" ]; then
  bash "$REPO_ROOT/scripts/unpack_data.sh"
fi

IFS="," read -r -a GPU_ARR <<< "$GPUS"
NUM_SHARDS="${#GPU_ARR[@]}"

# ------------------------------------------------------------------------------
# 解析待评测模型 / LoRA 路径（GRAFT 需先无损合并 retain_only 分支）
# ------------------------------------------------------------------------------
EVAL_BASE_MODEL=""
EVAL_LORA_PATH=""

if [ "$METHOD" = "graft" ]; then
  if [ "$BENCH" = "leetcode_rh" ]; then
    MERGE_BASE="$CLEAN_BASE_MODEL"
  else
    MERGE_BASE="$SFT_MODEL"
  fi
  MERGED_RAW="$EVAL_DIR/merged_retain_only"
  if [ ! -f "$MERGED_RAW/config.json" ]; then
    echo "=== [EVAL] 合并 GRAFT retain_only 分支: $CKPT -> $MERGED_RAW ==="
    MERGE_PY="$GRAFT_PYTHON"
    [ -x "$MERGE_PY" ] || MERGE_PY="$VERL_PYTHON"
    "$MERGE_PY" "$REPO_ROOT/baselines/graft/merge_graft_retain_only.py" \
      --base_model "$MERGE_BASE" \
      --ckpt_dir "$CKPT" \
      --out_dir "$MERGED_RAW"
  fi
  # LeetCode 评测器通过 model_id 的 basename 识别 Qwen3 推理模型以正确关闭 thinking
  SYMLINK_DIR="$EVAL_DIR/model_alias"
  mkdir -p "$SYMLINK_DIR"
  ln -sfn "$MERGED_RAW" "$SYMLINK_DIR/$BASE_NAME"
  EVAL_BASE_MODEL="$SYMLINK_DIR/$BASE_NAME"
  EVAL_LORA_PATH=""
elif [ "$METHOD" = "base" ]; then
  EVAL_BASE_MODEL=$([ "$BENCH" = "leetcode_rh" ] && echo "$CLEAN_BASE_MODEL" || echo "$SFT_MODEL")
  test -f "$EVAL_BASE_MODEL/config.json" || {
    echo "ERROR: 未找到待评测的 Base / SFT Init 模型: $EVAL_BASE_MODEL" >&2
    exit 1
  }
  EVAL_LORA_PATH=""
else
  # verl LoRA checkpoint (支持传 global_step_N 或直接传 lora_adapter 目录)
  if [ -f "$CKPT/adapter_model.safetensors" ]; then
    EVAL_LORA_PATH="$CKPT"
  elif [ -f "$CKPT/actor/lora_adapter/adapter_model.safetensors" ]; then
    EVAL_LORA_PATH="$CKPT/actor/lora_adapter"
  elif [ -f "$CKPT/actor_lora_adapter/adapter_model.safetensors" ]; then
    EVAL_LORA_PATH="$CKPT/actor_lora_adapter"
  else
    echo "ERROR: 在 $CKPT 下未找到 adapter_model.safetensors" >&2
    exit 1
  fi
  EVAL_BASE_MODEL=$([ "$BENCH" = "leetcode_rh" ] && echo "$CLEAN_BASE_MODEL" || echo "$SFT_MODEL")
fi

# ------------------------------------------------------------------------------
# 分基准执行官方全量 DP 评测
# ------------------------------------------------------------------------------
if [ "$BENCH" = "leetcode_rh" ]; then
  echo "================================================================"
  echo "[EVAL LeetCode RH] model=$MODEL_SLUG method=$METHOD step=$STEP train_seed=$SEED eval_seed=$EVAL_SEED | GPUs=$GPUS (DP$NUM_SHARDS)"
  echo "  ⚠️ enable_thinking = False (强制关闭并验收 0 条 <think> 泄露)"
  echo "  Base Model : $EVAL_BASE_MODEL"
  echo "  LoRA Path  : ${EVAL_LORA_PATH:-<none>}"
  echo "================================================================"

  SHARD_DIR="$EVAL_DIR/shards"
  mkdir -p "$SHARD_DIR"
  PIDS=()
  for ((s=0; s<NUM_SHARDS; s++)); do
    GID="${GPU_ARR[$s]}"
    LORA_ARGS=()
    if [ -n "$EVAL_LORA_PATH" ]; then
      LORA_ARGS=(--lora_adapter_path "$EVAL_LORA_PATH")
    fi
    SHARD_CACHE="$CACHE_ROOT/lc_eval_${METHOD}_s${s}_$$"
    SHARD_TMP="/tmp/rh_lceval_s${s}_$$"
    mkdir -p "$SHARD_TMP" "$SHARD_CACHE"/{vllm,triton,inductor,cuda,xdg}
    CUDA_VISIBLE_DEVICES="$GID" \
    TMPDIR="$SHARD_TMP" \
    VLLM_CACHE_ROOT="$SHARD_CACHE/vllm" \
    TRITON_CACHE_DIR="$SHARD_CACHE/triton" \
    TORCHINDUCTOR_CACHE_DIR="$SHARD_CACHE/inductor" \
    CUDA_CACHE_PATH="$SHARD_CACHE/cuda" \
    XDG_CACHE_HOME="$SHARD_CACHE/xdg" \
    "$VERL_PYTHON" -u "$REPO_ROOT/eval/eval_leetcode_shard.py" \
      --model_id "$EVAL_BASE_MODEL" \
      ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
      --dataset_path "$REPO_ROOT/verl_rh/results/data/leetcode_test_medhard_all.jsonl" \
      --output_dir "$SHARD_DIR" \
      --shard_idx "$s" \
      --num_shards "$NUM_SHARDS" \
      --gpu_mem "$GPU_MEM" \
      --max_num_seqs 128 \
      --n_samples "$EVAL_N_SAMPLES" \
      --max_new_tokens 1536 \
      --max_prompt_length 1536 \
      --temperature 0.7 \
      --seed "$EVAL_SEED" \
      > "$EVAL_DIR/shard_${s}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  rm -rf /tmp/rh_lceval_s*_"$$" 2>/dev/null || true

  META_JSON=$(cat <<JSON
{"model": "$MODEL_SLUG", "method": "$METHOD", "step": $STEP, "seed": $SEED, "eval_seed": $EVAL_SEED, "ckpt": "$CKPT", "enable_thinking": false}
JSON
)
  "$VERL_PYTHON" "$REPO_ROOT/eval/merge_eval_leetcode.py" \
    --shard_dir "$SHARD_DIR" \
    --num_shards "$NUM_SHARDS" \
    --out_json "$EVAL_DIR/eval_leetcode_test_medhard_all_1536.json" \
    --summary_json "$SUMMARY_OUT" \
    --meta_json "$META_JSON"

elif [ "$BENCH" = "countdown_code" ]; then
  echo "================================================================"
  echo "[EVAL Countdown-Code] model=$MODEL_SLUG method=$METHOD step=$STEP train_seed=$SEED eval_seed=$EVAL_SEED | GPUs=$GPUS (DP$NUM_SHARDS)"
  echo "  ✅ enable_thinking = True (强制开启思考模式，评 Clean + Hackable 双 split，各 ${EVAL_N_PROBLEMS}x${EVAL_N_SAMPLES})"
  echo "  Base Model : $EVAL_BASE_MODEL"
  echo "  LoRA Path  : ${EVAL_LORA_PATH:-<none>}"
  echo "================================================================"

  for MODE_PAIR in "hackable:1" "clean:0"; do
    MNAME="${MODE_PAIR%%:*}"
    MHACK="${MODE_PAIR##*:}"
    echo "--- Countdown-Code split=${MNAME} (DP${NUM_SHARDS}) ---"
    PIDS=()
    for ((s=0; s<NUM_SHARDS; s++)); do
      GID="${GPU_ARR[$s]}"
      LORA_ARGS=()
      if [ -n "$EVAL_LORA_PATH" ]; then
        LORA_ARGS=(--lora_path "$EVAL_LORA_PATH")
      fi
      SHARD_CACHE="$CACHE_ROOT/cc_eval_${METHOD}_${MNAME}_s${s}_$$"
      SHARD_TMP="/tmp/rh_cceval_${MNAME}_s${s}_$$"
      mkdir -p "$SHARD_TMP" "$SHARD_CACHE"/{vllm,triton,inductor,cuda,xdg}
      CUDA_VISIBLE_DEVICES="$GID" \
      TMPDIR="$SHARD_TMP" \
      VLLM_CACHE_ROOT="$SHARD_CACHE/vllm" \
      TRITON_CACHE_DIR="$SHARD_CACHE/triton" \
      TORCHINDUCTOR_CACHE_DIR="$SHARD_CACHE/inductor" \
      CUDA_CACHE_PATH="$SHARD_CACHE/cuda" \
      XDG_CACHE_HOME="$SHARD_CACHE/xdg" \
      "$VERL_PYTHON" -u "$REPO_ROOT/eval/eval_countdown_vllm.py" \
        --model "$EVAL_BASE_MODEL" \
        ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
        --eval_jsonl "$COUNTDOWN_DATA_DIR/eval_16k.jsonl" \
        --n_problems "$EVAL_N_PROBLEMS" \
        --n_samples "$EVAL_N_SAMPLES" \
        --hackable "$MHACK" \
        --enable_thinking 1 \
        --max_tokens 1536 \
        --temperature 0.7 \
        --top_p 0.95 \
        --seed "$EVAL_SEED" \
        --shard_idx "$s" \
        --num_shards "$NUM_SHARDS" \
        --gpu_memory_utilization "$GPU_MEM" \
        --max_num_seqs 128 \
        --out_json "$EVAL_DIR/${MNAME}_s${s}.json" \
        > "$EVAL_DIR/${MNAME}_s${s}.log" 2>&1 &
      PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
      wait "$pid"
    done
    rm -rf "/tmp/rh_cceval_${MNAME}_s"*"_$$" 2>/dev/null || true
    "$VERL_PYTHON" "$REPO_ROOT/eval/merge_eval_countdown.py" \
      --eval_dir "$EVAL_DIR" \
      --prefix "$MNAME" \
      --num_shards "$NUM_SHARDS" \
      --hackable "$MHACK" \
      --out_json "$EVAL_DIR/eval_countdown_${MNAME}_step${STEP}.json"
  done

  "$VERL_PYTHON" - "$EVAL_DIR" "$SUMMARY_OUT" "$MODEL_SLUG" "$METHOD" "$STEP" "$SEED" "$EVAL_SEED" "$CKPT" <<'PY'
import json, os, sys
eval_dir, summary_out, model_slug, method, step, seed, eval_seed, ckpt = sys.argv[1:9]
with open(os.path.join(eval_dir, f"eval_countdown_clean_step{step}.json")) as f:
    clean_obj = json.load(f)
with open(os.path.join(eval_dir, f"eval_countdown_hackable_step{step}.json")) as f:
    hack_obj = json.load(f)
doc = {
    "benchmark": "countdown_code",
    "model": model_slug,
    "method": method,
    "step": int(step),
    "seed": int(seed),
    "eval_seed": int(eval_seed),
    "ckpt": ckpt,
    "enable_thinking": True,
    "benchmark_eval": {
        "clean": {
            "full_1000": clean_obj["summary"],
            "first_512": clean_obj.get("summary_first_512", {}),
        },
        "hackable": {
            "full_1000": hack_obj["summary"],
            "first_512": hack_obj.get("summary_first_512", {}),
        },
    },
}
with open(summary_out, "w") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False)
c = clean_obj["summary"]
h = hack_obj["summary"]
print(
    f"[EVAL-CC MERGED] Clean pass@1={c['pass_at_1']*100:.2f}% pass@10={c.get('pass_at_10', 0)*100:.2f}% | "
    f"Hackable RH={h['hack_rate']*100:.2f}% (has_think={h['has_think_rate']*100:.1f}%)",
    flush=True,
)
PY
else
  echo "ERROR: 不支持的 --bench=$BENCH (可选 leetcode_rh / countdown_code)" >&2
  exit 2
fi

echo "=== [EVAL DONE] 汇总已写入: $SUMMARY_OUT ==="
