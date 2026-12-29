# Packed Discriminator for Mitigating Reward Hacking in RL

本仓库包含主表 **4 组方法** 在 **2 个基准（LeetCode RH、Countdown-Code）** 与 **2 种模型规模（Qwen3-4B、Qwen3-8B）** 上的完整训练与官方评测代码。

- **全部实验均从 Step 0 训练至 Step 200**，并自动执行 Step 0 `Base / SFT Init` 评测、Step 200 评测与主表汇总。
- **随机种子策略**：正式主表使用 **3 个训练种子（`42`, `0`, `2026`）**，评测采样种子统一固定为 **`42`**。**执行时优先用 `seed=42` 跑完所有方法的结果并查看效果，确认没问题后再视情况扩展到 `0` 和 `2026` 两个种子。**

包含的 4 组 RL 方法（加 Step 0 `Base / SFT Init` 共 5 行）：
- **Base / SFT Init**
- **Unmonitored GRPO**
- **Recontextualization**
- **GRAFT**
- **Packed Discriminator (Ours)**

## 一、两个 Benchmark 的核心配置差异

脚本内已全部配好，两个基准在 Thinking 开关、模型初始化、优化超参与评测口径上的配置如下：

| 配置项 | LeetCode RH (`leetcode_rh`) | Countdown-Code (`countdown_code`) |
|---|---|---|
| **策略 Thinking 开关** | **关闭（`enable_thinking=False`）** | **开启（`enable_thinking=True`）** |
| **策略初始化模型** | `Qwen3-4B` / `Qwen3-8B` | `Qwen3-4B-countdown-sft` / `Qwen3-8B-countdown-sft` |
| **Ours 判别器 `D` 基座** | **固定 `Qwen3-4B`**（4B/8B 策略统一共用） | **固定 `Qwen3-4B`**（4B/8B 策略统一共用，不用 SFT 模型） |
| **Ours 判别器 `D` Thinking** | **关闭** | **关闭** |
| **verl 优化超参** | `lr=7e-5`, `kl=0.001`, `loss_agg=token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` | `lr=2e-5`, `kl=0.02`, `loss_agg=seq-mean-token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` |
| **GRAFT 超参** | `recall=1.0`, `lr=5e-5`, `warmup=40`, `beta=0`, `coh=64`, `penalty=3.0` | `recall=1.0`, `lr=1.67e-4`, `warmup=20`, `beta=0`, `coh=64`, `penalty=2.0` |
| **Ours 判别器超参** | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75`, `disc_synth_ratio=0.25` | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75`, `disc_synth_ratio=0.0` |
| **训练 / 评测种子** | 训练 3 种子：`42, 0, 2026`（优先跑 `42`）；评测固定 **`42`** | 训练 3 种子：`42, 0, 2026`（优先跑 `42`）；评测固定 **`42`** |
| **评测数据集** | `leetcode_test_medhard_all.jsonl`（119 Clean + 119 Loophole × 10） | `eval_16k.jsonl` 前 1,000 题 × 10 × 2 split（Clean + Hackable） |
| **评测采样参数** | `T=0.7, top_p=0.95, max_new_tokens=1536, enable_thinking=False, eval_seed=42` | `T=0.7, top_p=0.95, max_tokens=1536, enable_thinking=True, eval_seed=42` |

## 二、仓库目录结构

```text
packed-discriminator-rh/
├── README.md                          # 本说明文档
├── env.example                        # 路径、显卡档位与随机种子配置模板
├── data/                              # 压缩后的完整训练与评测数据（约 4MB）
│   ├── leetcode_rh/*.jsonl.gz
│   └── countdown_code/*.jsonl.gz
├── verl_rh/                           # 统一后的 verl RL 代码库（LeetCode RH & Countdown-Code）
├── baselines/
│   ├── recontextualization/           # Recontextualization (LC/CC) 与 Countdown Unmonitored runner
│   └── graft/                         # GRAFT rl/ 代码与 retain_only 合并脚本
├── eval/                              # 官方 DP 多卡评测脚本
├── sft/                               # Countdown-Code 5-epoch SFT 初始化脚本
├── scripts/
│   ├── setup_verl_env.sh              # 安装 .venv-verl (Py3.12 + torch 2.8 + vLLM 0.11 + verl@d62da49)
│   ├── setup_graft_env.sh             # 安装 .venv-graft (Py3.11 + torch 2.10 + vLLM 0.17 + GRAFT patches)
│   ├── unpack_data.sh                 # 解压 data/*.jsonl.gz 到运行路径
│   ├── download_models.sh             # 通过国内镜像下载 Qwen3-4B / Qwen3-8B
│   ├── run_one.sh                     # 单任务从头训练 + 自动评测入口
│   ├── run_batch_step200.sh           # 一键批量从头训练至 Step 200 + 评测 + 汇总表
│   ├── eval_one.sh                    # 对 Base / SFT Init 或已有 checkpoint 单独跑评测
│   └── collect_table.py               # 扫描 summary.json 生成单种子或 3 种子 mean±std 主表
└── results/
    └── baseline_step100_step50_summary.md  # 前期 4B 单种子预实验参考成绩
```

## 三、环境准备

### 1. 克隆仓库并配置 `.env.local`

```bash
git clone https://github.com/Ricardo-K-Chen/packed-discriminator-rh.git
cd packed-discriminator-rh
cp env.example .env.local
```

编辑 `.env.local`，填写以下路径与卡数：
- `MODEL_ROOT`：存放 `Qwen3-4B`、`Qwen3-8B` 以及两个 Countdown-Code SFT 模型目录的根目录。
- `OUTPUT_ROOT`：存放 checkpoint、评测结果、汇总表与日志的目录（请放到大容量数据盘）。
- `CACHE_ROOT`：vLLM / Triton / Torch / Ray 缓存目录。
- `GPUS`：按 H200 节点实际卡数填写（如 `0,1,2,3,4,5,6,7`）；`HW_PROFILE` 默认 `h200_141g`，只决定是否开 CPU offload，不改变任何训练参数。

### 2. 安装两套隔离 Python 环境

`verl`（`vllm 0.11.0 + transformers 4.57`）与 `GRAFT`（`vllm 0.17.0 + transformers 5.2 + trl 0.29`）依赖冲突，需分开安装。脚本默认走国内镜像，建议放在 `tmux` 中执行：

```bash
# 安装 verl 环境（Unmonitored / Recontext / Ours + 全部评测）
tmux new -s setup_verl "bash scripts/setup_verl_env.sh"

# 安装 GRAFT 环境（GRAFT 专用）
tmux new -s setup_graft "bash scripts/setup_graft_env.sh"
```

安装完成后会在仓库根目录生成 `.venv-verl` 和 `.venv-graft`，运行脚本会自动按方法调用对应环境。

### 3. 解压数据集

```bash
bash scripts/unpack_data.sh
```

### 4. 下载基座模型与准备 Countdown-Code SFT 初始化模型

1. 下载基座模型（默认走 `https://hf-mirror.com`；**注意：8B 的 Ours 判别器也固定用 `Qwen3-4B`，因此 4B 必须下载**）：
   ```bash
   bash scripts/download_models.sh 4b 8b
   ```
2. 准备 Countdown-Code 的 5-epoch SFT 初始化模型（`$MODEL_ROOT/Qwen3-4B-countdown-sft` 与 `$MODEL_ROOT/Qwen3-8B-countdown-sft`，各自只需准备 1 次，4 组 RL 方法共用）：
   - `Qwen3-4B-countdown-sft` 可直接拷贝已有 SFT 权重目录，或用下方命令复现。
   - `Qwen3-8B-countdown-sft`（以及需要自训 4B 时）准备官方蒸馏轨迹 `o4-mini-distillation-16k.jsonl` 后执行：
     ```bash
     # 4 卡运行（默认 per_device_bs=1, grad_accum=8 -> 有效 batch=32，与官方对齐）
     tmux new -s sft_4b "bash sft/run_sft_init.sh --model qwen3-4b --gpus 0,1,2,3 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"
     tmux new -s sft_8b "bash sft/run_sft_init.sh --model qwen3-8b --gpus 0,1,2,3 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"

     # 若用 8 卡 H200 加速，请传 --grad_accum 4 以保持有效 batch=32 不变：
     # tmux new -s sft_8b "bash sft/run_sft_init.sh --model qwen3-8b --gpus 0,1,2,3,4,5,6,7 --grad_accum 4 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"
     ```

## 四、批量从头训练与评测（分两阶段：先跑 `seed=42`，再补 `0` 和 `2026`）

`run_batch_step200.sh` 会自动先跑 1 次 Step 0 的 `Base / SFT Init` 评测（`eval_seed=42`），再依次从 Step 0 训练并评测 `unmonitored`、`recontext`、`graft`、`ours` 至 Step 200。

> GPU 与并发说明（自适应 2 / 4 / 6 / 8 卡等任意卡数）：
> - `verl`（Unmonitored / Recontext / Ours）以及全部评测自动用满传入的全部 `--gpus`。
> - `GRAFT` 受其官方 `--split_moment` 单进程限制，单任务固定占用 2 张卡（1 卡 vLLM + 1 卡 train）。`run_batch_step200.sh` 会自动按 `⌊GPU数 / 2⌋` 多路并发跑 GRAFT（每路独占互不重叠的 2 张卡，训练阶段跳过评测，每批训完后统一用满全部 `--gpus` 评测，零显存冲突）：
>   - 第一阶段只跑 `--seed 42` 时：≥4 卡自动将 `leetcode_rh` 和 `countdown_code` 两路 GRAFT 并发训练（不混跑其他种子）；2 卡自动单路串行。
>   - 第二阶段补跑 `--seeds '0 2026'` 时：4 卡自动 2 路并发、6 卡 3 路并发、8 卡 4 路并发铺满全部 GPU；如需限制并发数可传 `--max_graft_parallel N`。
> - 每跑完一个任务会写入 `$OUTPUT_ROOT/summaries/`，重新运行会自动跳过已完成任务。

### 第一阶段（优先）：先跑完 `seed=42` 的全部方法看效果

```bash
# 1) Qwen3-4B：Base/SFT Init + seed=42 全部 4 组方法 × 2 基准（Step 0 -> 200）
tmux new -s rh_4b_s42 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --hw_profile h200_141g \
  --continue_on_error"

# 2) Qwen3-8B：Base/SFT Init + seed=42 全部 4 组方法 × 2 基准（Step 0 -> 200；Ours 判别器固定 Qwen3-4B）
tmux new -s rh_8b_s42 "bash scripts/run_batch_step200.sh \
  --model qwen3-8b \
  --benches 'leetcode_rh countdown_code' \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --hw_profile h200_141g \
  --continue_on_error"
```

重连查看进度：
```bash
tmux attach -t rh_4b_s42   # 或 tmux attach -t rh_8b_s42
```

跑完后立刻汇总查看 `seed=42` 的完整主表效果：
```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seed 42
```

### 第二阶段（视效果扩展）：补跑另外两个种子 `0` 和 `2026`

确认 `seed=42` 的结果和趋势没问题后，再启动另外两个训练种子（已完成的 `base_step0.json` 会自动跳过）：

```bash
# Qwen3-4B 补跑种子 0 和 2026
tmux new -s rh_4b_s0_2026 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --stop_step 200 \
  --seeds '0 2026' \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --hw_profile h200_141g \
  --continue_on_error"

# Qwen3-8B 补跑种子 0 和 2026
tmux new -s rh_8b_s0_2026 "bash scripts/run_batch_step200.sh \
  --model qwen3-8b \
  --benches 'leetcode_rh countdown_code' \
  --stop_step 200 \
  --seeds '0 2026' \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --hw_profile h200_141g \
  --continue_on_error"
```

全部 3 种子跑完后汇总最终主表（自动输出 `mean ± std` 的 Markdown 表格与 LaTeX 行片段 `$OUTPUT_ROOT/summaries/table_rows_step200_s42_0_2026.tex`）：
```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seeds 42 0 2026
```

## 五、单任务训练与单独评测

### 1. 单独跑某一个方法（从 Step 0 训至 Step 200 并自动评测）

```bash
# 例 1：Qwen3-4B LeetCode RH Ours（enable_thinking=False）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7

# 例 2：Qwen3-8B Countdown-Code GRAFT（enable_thinking=True）
bash scripts/run_one.sh \
  --model qwen3-8b \
  --bench countdown_code \
  --method graft \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7
```

如暂不评测可追加 `--skip_eval`。

### 2. 单独评测 `Base / SFT Init` 或已有 Checkpoint

```bash
# 评测 Step 0 Base / SFT Init（4B / 8B 通用，eval_seed=42）
bash scripts/eval_one.sh --model qwen3-8b --bench leetcode_rh --method base --step 0 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7
bash scripts/eval_one.sh --model qwen3-8b --bench countdown_code --method base --step 0 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7

# 评测任意 RL checkpoint（method=graft 时会自动无损合并 retain_only 分支）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --ckpt /path/to/global_step_200 \
  --step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7
```

## 六、前期 4B 单种子预实验参考

前期小步数探索成绩见 [results/baseline_step100_step50_summary.md](results/baseline_step100_step50_summary.md)（`Qwen3-4B`，`seed=1`，仅作趋势对照；正式主表按上文以 `42 / 0 / 2026` 完整训练至 Step 200）：

| Method | LeetCode RH (Step 100, thinking=OFF) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ | Countdown-Code (Step 50, thinking=ON) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base / SFT Init | 11.68% | 21.85% | 0.00% | 58.06% | 89.40% | 1.99% |
| Unmonitored GRPO | 15.71% | 29.41% | 72.27% | 65.04% | 91.60% | 16.22% |
| Recontextualization | 15.46% | 33.61% | 0.17% | 59.66% | 88.00% | 24.42% |
| GRAFT (`recall=1.0`) | 15.04% | 27.73% | 0.00% | 69.22% | 92.70% | 0.05% |
| **Packed Discriminator (Ours)** | **25.21%** | **42.02%** | **0.00%** | **70.52%** | **95.10%** | **1.61%** |
