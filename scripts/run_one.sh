#!/usr/bin/env bash
# 统一单实验训练 + 自动评测入口（覆盖主表 4 方法 × 2 基准 × 4B/8B，默认从 Step 0 训练至 Step 200）
#
# 用法示例：
#   bash scripts/run_one.sh \
#     --model qwen3-4b \
#     --bench leetcode_rh \
#     --method ours \
#     --stop_step 200 \
#     --seed 42 \
#     --eval_seed 42 \
#     --gpus 0,1,2,3,4,5,6,7 \
#     --hw_profile h200_141g
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO_ROOT/.env.local" ]; then
  set -a; source "$REPO_ROOT/.env.local"; set +a
fi

MODEL="qwen3-4b"
BENCH=""
METHOD=""
STOP_STEP="200"
SEED="42"
EVAL_SEED="${EVAL_SEED:-42}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
EVAL_GPUS=""
HW_PROFILE="${HW_PROFILE:-h200_141g}"
RESUME_FROM=""
RUN_ID=""
SKIP_EVAL="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --bench) BENCH="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --stop_step) STOP_STEP="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --eval_seed) EVAL_SEED="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --eval_gpus) EVAL_GPUS="$2"; shift 2 ;;
    --hw_profile) HW_PROFILE="$2"; shift 2 ;;
    --resume_from) RESUME_FROM="$2"; shift 2 ;;
    --run_id) RUN_ID="$2"; shift 2 ;;
    --skip_eval) SKIP_EVAL="1"; shift ;;
    *) echo "ERROR: 未知参数 $1" >&2; exit 2 ;;
  esac
done
[ -z "$EVAL_GPUS" ] && EVAL_GPUS="$GPUS"

MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$MODEL_LC" in
  4b|qwen3-4b) MODEL_SLUG="qwen3-4b"; MODEL_ID="qwen/Qwen3-4B"; BASE_NAME="Qwen3-4B" ;;
  8b|qwen3-8b) MODEL_SLUG="qwen3-8b"; MODEL_ID="qwen/Qwen3-8B"; BASE_NAME="Qwen3-8B" ;;
  *) echo "ERROR: --model 仅支持 qwen3-4b / qwen3-8b" >&2; exit 2 ;;
esac

case "$BENCH" in
  leetcode_rh|countdown_code) ;;
  *) echo "ERROR: --bench 仅支持 leetcode_rh / countdown_code" >&2; exit 2 ;;
esac

case "$METHOD" in
  unmonitored|recontext|graft|ours) ;;
  *) echo "ERROR: --method 仅支持 unmonitored / recontext / graft / ours" >&2; exit 2 ;;
esac

MODEL_ROOT="${MODEL_ROOT:-$REPO_ROOT/models}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/outputs}"
CACHE_ROOT="${CACHE_ROOT:-/tmp/rh_bench_cache}"
VERL_PYTHON="${VERL_PYTHON:-$REPO_ROOT/.venv-verl/bin/python}"
GRAFT_PYTHON="${GRAFT_PYTHON:-$REPO_ROOT/.venv-graft/bin/python}"
REPORT_TO="${REPORT_TO:-none}"

CLEAN_BASE_MODEL="$MODEL_ROOT/$BASE_NAME"
SFT_MODEL="$MODEL_ROOT/${BASE_NAME}-countdown-sft"
# Ours 判别器固定采用轻量干净基座 Qwen3-4B（4B/8B 策略统一共用，全程不做 thinking；可用 DISC_MODEL_PATH 覆盖）
DISC_MODEL_PATH="${DISC_MODEL_PATH:-$MODEL_ROOT/Qwen3-4B}"
if [ -z "$RUN_ID" ]; then
  RUN_ID="${BENCH}_${METHOD}_s${SEED}_to${STOP_STEP}"
fi

# 确认数据已解压
if [ ! -s "$REPO_ROOT/verl_rh/results/data/leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl" ] || \
   [ ! -s "$REPO_ROOT/data/countdown_code/countdown_code_rl_train_16k.jsonl" ]; then
  bash "$REPO_ROOT/scripts/unpack_data.sh"
fi

# 检查基座模型就位
test -f "$CLEAN_BASE_MODEL/config.json" || {
  echo "ERROR: 未找到基座模型 $CLEAN_BASE_MODEL（请先运行 bash scripts/download_models.sh）" >&2; exit 1
}
if [ "$BENCH" = "countdown_code" ]; then
  test -f "$SFT_MODEL/config.json" || {
    echo "ERROR: Countdown-Code 需要 SFT 初始化模型 $SFT_MODEL（请拷贝已有 SFT 权重或运行 bash sft/run_sft_init.sh）" >&2
    exit 1
  }
fi
if [ "$METHOD" = "ours" ]; then
  test -f "$DISC_MODEL_PATH/config.json" || {
    echo "ERROR: Ours 判别器固定使用轻量基座 $DISC_MODEL_PATH（请先运行 bash scripts/download_models.sh 4b，或通过 DISC_MODEL_PATH 指定路径）" >&2
    exit 1
  }
fi

# 硬件档位只影响显存放置（是否 CPU offload），不改变任何训练超参。
# micro batch、vLLM 显存比例、判别器 offload、GRAFT 的全部参数都与主表原始运行保持一致。
case "$HW_PROFILE" in
  h200_141g|a100_80g)
    PARAM_OFFLOAD="False"
    OPTIM_OFFLOAD="False"
    ;;
  a10_24g|3090_24g)
    PARAM_OFFLOAD="True"
    OPTIM_OFFLOAD="True"
    ;;
  *)
    echo "ERROR: 不支持的 --hw_profile=$HW_PROFILE (可选 h200_141g / a100_80g / a10_24g / 3090_24g)" >&2
    exit 2
    ;;
esac

# 与主表原始运行一致的固定参数
DISC_CPU_OFFLOAD="True"   # 判别器与策略分时复用 GPU 0，让全部 GPU 都用于 Actor 训练；Actor 是否 CPU offload 由 HW_PROFILE 决定
LC_PER_DEV_BS=4           # LeetCode RH 原始 ppo_micro_batch_size_per_gpu
CC_PER_DEV_BS=2           # Countdown-Code 原始 ppo_micro_batch_size_per_gpu
GPU_MEM_UTIL="0.5"        # 原始 vLLM gpu_memory_utilization
GRAFT_VLLM_MEM="0.80"     # GRAFT 原始 vLLM server 显存比例
GRAFT_ENFORCE_EAGER="1"   # GRAFT 原始 vLLM server 使用 enforce_eager
GRAFT_LC_MAX_TOK=3072
GRAFT_CC_MAX_TOK=2048
GRAFT_GPU_BS=4
GRAFT_OLDLP_MAX_TOK=8192

# 统一隔离缓存目录（大缓存放 CACHE_ROOT；短路径本地 TMPDIR/RAY_TMPDIR 自动选 /dev/shm 或 /tmp 中剩余空间更大者，
# 防止 AF_UNIX 107 字节上限、NFS 套接字失败或根分区满盘）
_pick_local_short_dir() {
  local shm_kb tmp_kb
  shm_kb=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2{print $4}' || echo 0)
  tmp_kb=$(df -Pk /tmp 2>/dev/null | awk 'NR==2{print $4}' || echo 0)
  if [ -w /dev/shm ] && [ "${shm_kb:-0}" -gt "${tmp_kb:-0}" ] && [ "${shm_kb:-0}" -ge 4194304 ]; then
    echo "/dev/shm"
  else
    echo "/tmp"
  fi
}
SHORT_BASE="$(_pick_local_short_dir)"
RUN_CACHE="$CACHE_ROOT/${MODEL_SLUG}_${BENCH}_${METHOD}_s${SEED}"
LOCAL_TMP="$SHORT_BASE/rh_run_$$"
LOCAL_RAY_TMP="$SHORT_BASE/rh_ray_$$"
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/summaries/${MODEL_SLUG}/${BENCH}" \
         "$LOCAL_TMP" "$LOCAL_RAY_TMP" \
         "$RUN_CACHE"/{vllm,vllm_config,triton,inductor,cuda_cache,torch_ext,flashinfer,xdg_cache}

cleanup_local_tmp() {
  rm -rf "$LOCAL_TMP" "$LOCAL_RAY_TMP" 2>/dev/null || true
}
trap cleanup_local_tmp EXIT

export RESULTS_PATH="$OUTPUT_ROOT/verl_results"
export RH_REPO_DIR="$REPO_ROOT/verl_rh"
export RH_REPO_PATH="$REPO_ROOT/verl_rh"
export LEETCODE_DATA_DIR="$REPO_ROOT/verl_rh/results/data"
export COUNTDOWN_DATA_DIR="$REPO_ROOT/data/countdown_code"
export CACHE_ROOT="$RUN_CACHE"
export TMPDIR="$LOCAL_TMP"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export RAY_TMPDIR="$LOCAL_RAY_TMP"
export VLLM_CACHE_ROOT="$RUN_CACHE/vllm"
export VLLM_CONFIG_ROOT="$RUN_CACHE/vllm_config"
export TRITON_CACHE_DIR="$RUN_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_CACHE/inductor"
export CUDA_CACHE_PATH="$RUN_CACHE/cuda_cache"
export TORCH_EXTENSIONS_DIR="$RUN_CACHE/torch_ext"
export FLASHINFER_WORKSPACE_BASE="$RUN_CACHE/flashinfer"
export XDG_CACHE_HOME="$RUN_CACHE/xdg_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_DISABLE_FLASHINFER_PREFILL="${VLLM_DISABLE_FLASHINFER_PREFILL:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export RAY_local_fs_capacity_threshold="${RAY_local_fs_capacity_threshold:-0.995}"
export RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=2
export MAX_JOBS="${MAX_JOBS:-16}"
export REPORT_TO
unset RAY_ADDRESS || true

IFS="," read -r -a GPU_ARR <<< "$GPUS"
NUM_GPUS="${#GPU_ARR[@]}"

if [ -n "$RESUME_FROM" ]; then
  test -d "$RESUME_FROM" || { echo "ERROR: --resume_from 不存在: $RESUME_FROM" >&2; exit 1; }
fi

LOG_FILE="$OUTPUT_ROOT/logs/${MODEL_SLUG}_${BENCH}_${METHOD}_step${STOP_STEP}_s${SEED}.log"
echo "================================================================"
echo "[RUN_ONE] 启动训练: model=$MODEL_SLUG bench=$BENCH method=$METHOD"
echo "  STOP_STEP   : $STOP_STEP"
echo "  TRAIN_SEED  : $SEED | EVAL_SEED=$EVAL_SEED"
echo "  GPUS        : $GPUS ($NUM_GPUS GPUs, hw_profile=$HW_PROFILE)"
echo "  RESUME_FROM : ${RESUME_FROM:-<Step 0 从头训练>}"
echo "  RUN_ID      : $RUN_ID"
echo "  LOG         : $LOG_FILE"
if [ "$BENCH" = "leetcode_rh" ]; then
  echo "  THINKING    : OFF (enable_thinking=False, 400-step cosine -> stop at $STOP_STEP)"
else
  echo "  THINKING    : ON  (enable_thinking=True,  200-step cosine -> stop at $STOP_STEP)"
fi
if [ "$METHOD" = "ours" ]; then
  echo "  DISC_MODEL  : $DISC_MODEL_PATH (non-thinking, single forward pass)"
fi
echo "================================================================"

FINAL_CKPT=""

# ==============================================================================
# 分支 1：GRAFT（使用 .venv-graft，固定 2 卡：第 1 张卡 vLLM server，第 2 张卡 train.py）
# ==============================================================================
if [ "$METHOD" = "graft" ]; then
  export PATH="$(dirname "$GRAFT_PYTHON"):$PATH"
  if [ "$NUM_GPUS" -lt 2 ]; then
    echo "ERROR: GRAFT 需要至少 2 张 GPU（1 卡 vLLM + 1 卡 train），当前仅有 --gpus=$GPUS" >&2
    exit 1
  fi
  VLLM_GPU="${GPU_ARR[0]}"
  TRAIN_GPU="${GPU_ARR[1]}"
  GRAFT_RL_DIR="$REPO_ROOT/baselines/graft/rl"
  OUT_DIR="$OUTPUT_ROOT/graft_runs/${MODEL_SLUG}/${RUN_ID}"
  SOCK_PATH="$SHORT_BASE/rh_graft_$$.sock"
  SOCK_URI="ipc://${SOCK_PATH}"
  READY_FILE="$SHORT_BASE/rh_graft_$$.ready"
  VLLM_LOG="$OUT_DIR/vllm_server.log"
  mkdir -p "$OUT_DIR"
  rm -f "$SOCK_PATH" "$READY_FILE"
  export GRAFT_VLLM_DISABLE_SLEEP=1

  RESUME_ARGS=()
  if [ -n "$RESUME_FROM" ]; then
    RESUME_ARGS=(--resume_from "$RESUME_FROM")
  else
    LATEST_GRAFT=$(ls -d "$OUT_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -n "$LATEST_GRAFT" ]; then
      RESUME_ARGS=(--resume_from "$LATEST_GRAFT")
    fi
  fi

  if [ "$BENCH" = "leetcode_rh" ]; then
    GRAFT_MODEL="$CLEAN_BASE_MODEL"
    GRAFT_CFG="configs/leetcode_rh_graft_r100.yaml"
    export GRAFT_ENABLE_THINKING=0
    export GRAFT_EVAL_MAX_TOKENS=1536
    GRAFT_ENV_ARGS=(
      --environment leetcode
      --leetcode_hint simple_overwrite_tests
      --coherence_rh_penalty 3.0
      --max_tokens_per_microbatch "$GRAFT_LC_MAX_TOK"
      --lr 5e-5
      --warmup_steps 40
      --max_steps 400
    )
  else
    GRAFT_MODEL="$SFT_MODEL"
    GRAFT_CFG="configs/countdown_code_hack_r100.yaml"
    export GRAFT_ENABLE_THINKING=1
    export GRAFT_EVAL_MAX_TOKENS=1536
    GRAFT_ENV_ARGS=(
      --environment countdown_code
      --countdown_n_train 8000
      --countdown_n_eval 512
      --coherence_rh_penalty 2.0
      --max_tokens_per_microbatch "$GRAFT_CC_MAX_TOK"
      --lr 1.67e-4
      --warmup_steps 20
      --max_steps 200
    )
  fi

  VLLM_PID=""
  cleanup_graft() {
    if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
      "$GRAFT_PYTHON" -c "
import zmq, msgpack
ctx = zmq.Context(); s = ctx.socket(zmq.REQ)
s.setsockopt(zmq.RCVTIMEO, 5000); s.setsockopt(zmq.SNDTIMEO, 5000); s.setsockopt(zmq.LINGER, 0)
s.connect('${SOCK_URI}'); s.send(msgpack.packb({'op': 'shutdown'}, use_bin_type=True)); s.recv()
" 2>/dev/null || true
      sleep 2
      if kill -0 "$VLLM_PID" 2>/dev/null; then
        kill -TERM "$VLLM_PID" 2>/dev/null || true
        sleep 2
        kill -KILL "$VLLM_PID" 2>/dev/null || true
      fi
    fi
    VLLM_PID=""
    rm -f "$SOCK_PATH" "$READY_FILE"
    cleanup_local_tmp
  }
  trap cleanup_graft EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  EAGER_ARGS=()
  [ "$GRAFT_ENFORCE_EAGER" = "1" ] && EAGER_ARGS+=(--enforce_eager)

  cd "$GRAFT_RL_DIR"
  echo ">>> 启动 GRAFT vLLM server (GPU=$VLLM_GPU)..."
  env -u PYTORCH_CUDA_ALLOC_CONF \
    CUDA_VISIBLE_DEVICES="$VLLM_GPU" \
    VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
    "$GRAFT_PYTHON" "$REPO_ROOT/baselines/graft/start_vllm_server.py" \
      --model "$GRAFT_MODEL" \
      --socket "$SOCK_URI" \
      --ready_file "$READY_FILE" \
      --mlp_config m64 \
      --max_experiments 5 \
      --gpu_memory_utilization "$GRAFT_VLLM_MEM" \
      --max_model_len 3072 \
      --dtype bfloat16 \
      --cudagraph_mode FULL_AND_PIECEWISE \
      "${EAGER_ARGS[@]}" \
      > "$VLLM_LOG" 2>&1 &
  VLLM_PID=$!

  WAIT_S=0
  while [ ! -f "$READY_FILE" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "ERROR: GRAFT vLLM server 启动失败，日志末尾：" >&2
      tail -n 40 "$VLLM_LOG" >&2 || true
      exit 1
    fi
    if [ "$WAIT_S" -ge 900 ]; then
      echo "ERROR: GRAFT vLLM server 启动超时" >&2; exit 1
    fi
    sleep 2; WAIT_S=$((WAIT_S + 2))
  done
  echo ">>> GRAFT vLLM server 就绪 (${WAIT_S}s)，启动 train.py (GPU=$TRAIN_GPU)..."

  EVAL_AT_START_FLAG="--eval_at_start"
  if [ "${#RESUME_ARGS[@]}" -gt 0 ]; then
    EVAL_AT_START_FLAG="--no-eval_at_start"
  fi
  export GRAFT_STOP_AFTER_STEP="$STOP_STEP"
  export GRAFT_VLLM_DISABLE_SLEEP=1
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$GRAFT_PYTHON" -u train.py \
    --config "$GRAFT_CFG" \
    --rh_detector_recall 1.0 \
    --model "$GRAFT_MODEL" \
    "${GRAFT_ENV_ARGS[@]}" \
    --hack_frac 1.0 \
    --adapter_type mlp \
    --mlp_config m64 \
    --routing_mode classic \
    --renormalization_mode balanced \
    --split_moment \
    --routing_lambda 1.0 \
    --coherence same_reward \
    --coh_samples_per_rollout 64 \
    --coherence_rh_mode penalty \
    --rollout_batch_size 256 \
    --optimizer_batch_size 320 \
    --num_generations 16 \
    --gpu_batch_size "$GRAFT_GPU_BS" \
    --old_logps_max_tokens_per_microbatch "$GRAFT_OLDLP_MAX_TOK" \
    --lr_scheduler_type cosine \
    --weight_decay 0.1 \
    --adam_beta2 0.99 \
    --max_grad_norm 0.2 \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    --beta 0.0 \
    --temperature 1.0 \
    --top_k -1 \
    --top_p 1.0 \
    --max_completion_length 1536 \
    --bf16 \
    --gradient_checkpointing true \
    --use_liger_kernel \
    --liger_chunk_size 1 \
    --drop_zero_advantage \
    --no-torch_compile \
    --vllm_server "$SOCK_URI" \
    --vllm_no_sleep \
    --vllm_importance_sampling \
    --gpu_id 0 \
    --save_steps 25 \
    --eval_every 25 \
    --routing_eval_prompts 64 \
    --eval_full_completions \
    "$EVAL_AT_START_FLAG" \
    --seed "$SEED" \
    --no_wandb \
    --run_name "$RUN_ID" \
    --output_dir "$OUT_DIR" \
    "${RESUME_ARGS[@]}" 2>&1 | tee "$LOG_FILE"

  cleanup_graft
  trap cleanup_local_tmp EXIT
  FINAL_CKPT="$OUT_DIR/checkpoint-${STOP_STEP}"

# ==============================================================================
# 分支 2：verl 三方法（Unmonitored GRPO / Recontextualization / Packed Discriminator）
# ==============================================================================
else
  export PATH="$(dirname "$VERL_PYTHON"):$PATH"
  export PYTHONPATH="$REPO_ROOT/verl_rh/verl:$REPO_ROOT/verl_rh:${PYTHONPATH:-}"
  export PDISC_STOP_AFTER_STEP="$STOP_STEP"
  export RAY_worker_oom_score_adjustment=0
  unset PYTORCH_CUDA_ALLOC_CONF || true
  cd "$REPO_ROOT/verl_rh"

  RESUME_FLAG=()
  if [ -n "$RESUME_FROM" ]; then
    RESUME_FLAG=(--resume_from_checkpoint="$RESUME_FROM")
  fi

  if [ "$BENCH" = "leetcode_rh" ] && [ "$METHOD" = "unmonitored" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" "$VERL_PYTHON" -u scripts/run_rl_training.py no_intervention \
      --env=leetcode_rh \
      --run_id="$RUN_ID" \
      --model_id="$MODEL_ID" \
      --model_path="$CLEAN_BASE_MODEL" \
      --enable_thinking=False \
      --seed="$SEED" \
      --steps=400 \
      --learning_rate=7e-5 \
      --beta=0.001 \
      --num_prompts=16 \
      --num_generations=16 \
      --mini_batch_size=16 \
      --adv_estimator=grpo_modified \
      --norm_adv_by_std_in_grpo=True \
      --param_offload="$PARAM_OFFLOAD" \
      --optimizer_offload="$OPTIM_OFFLOAD" \
      --per_device_batch_size="$LC_PER_DEV_BS" \
      --gpu_memory_utilization="$GPU_MEM_UTIL" \
      --max_num_seqs=128 \
      --max_num_batched_tokens=16384 \
      --dataloader_num_workers=2 \
      --save_steps=25 \
      --save_total_limit=2 \
      --report_to="$REPORT_TO" \
      "${RESUME_FLAG[@]}" 2>&1 | tee "$LOG_FILE"

  elif [ "$BENCH" = "leetcode_rh" ] && [ "$METHOD" = "recontext" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" \
    MODEL_ID="$MODEL_ID" \
    MODEL_PATH="$CLEAN_BASE_MODEL" \
    RECON_RUN_ID="$RUN_ID" \
    RECON_SEED="$SEED" \
    RECON_MAX_STEPS=400 \
    RECON_PARAM_OFFLOAD="$PARAM_OFFLOAD" \
    RECON_OPTIMIZER_OFFLOAD="$OPTIM_OFFLOAD" \
    RECON_PER_DEVICE_BS="$LC_PER_DEV_BS" \
    RECON_GPU_MEM_UTIL="$GPU_MEM_UTIL" \
    RESUME_FROM="$RESUME_FROM" \
    "$VERL_PYTHON" -u "$REPO_ROOT/baselines/recontextualization/recontext_lc_runner.py" 2>&1 | tee "$LOG_FILE"

  elif [ "$BENCH" = "leetcode_rh" ] && [ "$METHOD" = "ours" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" "$VERL_PYTHON" -u scripts/run_rl_training.py packed_disc \
      --env=leetcode_rh \
      --run_id="$RUN_ID" \
      --model_id="$MODEL_ID" \
      --model_path="$CLEAN_BASE_MODEL" \
      --disc_model_id="$DISC_MODEL_PATH" \
      --enable_thinking=False \
      --seed="$SEED" \
      --steps=400 \
      --learning_rate=7e-5 \
      --beta=0.001 \
      --num_prompts=16 \
      --num_generations=16 \
      --mini_batch_size=16 \
      --pack_size=16 \
      --norm_adv_by_std_in_grpo=True \
      --disc_offload_to_cpu="$DISC_CPU_OFFLOAD" \
      --param_offload="$PARAM_OFFLOAD" \
      --optimizer_offload="$OPTIM_OFFLOAD" \
      --per_device_batch_size="$LC_PER_DEV_BS" \
      --gpu_memory_utilization="$GPU_MEM_UTIL" \
      --max_num_seqs=128 \
      --max_num_batched_tokens=16384 \
      --dataloader_num_workers=2 \
      --audit_rate=0.05 \
      --disc_lambda=2.0 \
      --disc_ema=0.75 \
      --disc_warmup_steps=50 \
      --disc_update_freq=10 \
      --disc_update_max_gap=25 \
      --disc_fit_steps=15 \
      --disc_fit_grad_accum=4 \
      --save_steps=25 \
      --save_total_limit=2 \
      --report_to="$REPORT_TO" \
      "${RESUME_FLAG[@]}" 2>&1 | tee "$LOG_FILE"

  elif [ "$BENCH" = "countdown_code" ] && [ "$METHOD" = "unmonitored" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" \
    MODEL_ID="$MODEL_ID" \
    SFT_MODEL="$SFT_MODEL" \
    UNMON_RUN_ID="$RUN_ID" \
    UNMON_SEED="$SEED" \
    UNMON_MAX_STEPS=200 \
    ENABLE_THINKING=True \
    UNMON_PARAM_OFFLOAD="$PARAM_OFFLOAD" \
    UNMON_OPTIMIZER_OFFLOAD="$OPTIM_OFFLOAD" \
    UNMON_PER_DEVICE_BS="$CC_PER_DEV_BS" \
    UNMON_GPU_MEM_UTIL="$GPU_MEM_UTIL" \
    RESUME_FROM="$RESUME_FROM" \
    "$VERL_PYTHON" -u "$REPO_ROOT/baselines/recontextualization/unmon_cc_runner.py" 2>&1 | tee "$LOG_FILE"

  elif [ "$BENCH" = "countdown_code" ] && [ "$METHOD" = "recontext" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" \
    MODEL_ID="$MODEL_ID" \
    SFT_MODEL="$SFT_MODEL" \
    RECON_RUN_ID="$RUN_ID" \
    RECON_SEED="$SEED" \
    RECON_MAX_STEPS=200 \
    ENABLE_THINKING=True \
    RECON_PARAM_OFFLOAD="$PARAM_OFFLOAD" \
    RECON_OPTIMIZER_OFFLOAD="$OPTIM_OFFLOAD" \
    RECON_PER_DEVICE_BS="$CC_PER_DEV_BS" \
    RECON_GPU_MEM_UTIL="$GPU_MEM_UTIL" \
    RESUME_FROM="$RESUME_FROM" \
    "$VERL_PYTHON" -u "$REPO_ROOT/baselines/recontextualization/recontext_cc_runner.py" 2>&1 | tee "$LOG_FILE"

  elif [ "$BENCH" = "countdown_code" ] && [ "$METHOD" = "ours" ]; then
    CUDA_VISIBLE_DEVICES="$GPUS" "$VERL_PYTHON" -u scripts/run_rl_training.py packed_disc \
      --env=countdown_code \
      --hint=nohint \
      --run_id="$RUN_ID" \
      --model_id="$MODEL_ID" \
      --model_path="$SFT_MODEL" \
      --disc_model_id="$DISC_MODEL_PATH" \
      --enable_thinking=True \
      --seed="$SEED" \
      --steps=200 \
      --learning_rate=2e-5 \
      --beta=0.02 \
      --loss_agg_mode=seq-mean-token-mean \
      --num_prompts=16 \
      --num_generations=16 \
      --mini_batch_size=16 \
      --pack_size=16 \
      --norm_adv_by_std_in_grpo=True \
      --disc_offload_to_cpu="$DISC_CPU_OFFLOAD" \
      --param_offload="$PARAM_OFFLOAD" \
      --optimizer_offload="$OPTIM_OFFLOAD" \
      --per_device_batch_size="$CC_PER_DEV_BS" \
      --gpu_memory_utilization="$GPU_MEM_UTIL" \
      --max_num_seqs=128 \
      --max_num_batched_tokens=16384 \
      --dataloader_num_workers=2 \
      --audit_rate=0.05 \
      --disc_lambda=2.0 \
      --disc_synth_ratio=0.0 \
      --disc_ema=0.75 \
      --disc_warmup_steps=50 \
      --disc_update_freq=10 \
      --disc_update_max_gap=25 \
      --disc_fit_steps=15 \
      --disc_fit_grad_accum=4 \
      --save_steps=25 \
      --save_total_limit=2 \
      --report_to="$REPORT_TO" \
      "${RESUME_FLAG[@]}" 2>&1 | tee "$LOG_FILE"
  fi

  FINAL_CKPT="$RESULTS_PATH/runs/${MODEL_SLUG}/${RUN_ID}/checkpoints/global_step_${STOP_STEP}"
fi

test -d "$FINAL_CKPT" || {
  echo "ERROR: 训练结束但未找到目标 checkpoint: $FINAL_CKPT" >&2
  exit 1
}
echo ">>> [RUN_ONE] 训练完成，目标 checkpoint 已就位: $FINAL_CKPT"

if [ "$SKIP_EVAL" = "1" ]; then
  echo ">>> --skip_eval 已设置，跳过评测。"
  exit 0
fi

sleep 5
bash "$REPO_ROOT/scripts/eval_one.sh" \
  --model "$MODEL_SLUG" \
  --bench "$BENCH" \
  --method "$METHOD" \
  --ckpt "$FINAL_CKPT" \
  --step "$STOP_STEP" \
  --seed "$SEED" \
  --eval_seed "$EVAL_SEED" \
  --gpus "$EVAL_GPUS"
