# Packed Discriminator for Mitigating Reward Hacking in RL

本仓库包含主表 **4 组方法** 在 **2 个基准（LeetCode RH、Countdown-Code）** 与 **2 种模型规模（Qwen3-4B、Qwen3-8B）** 上的训练、断点续跑与官方评测代码，支持：
- **Qwen3-4B**：在已有检查点基础上批量续跑至 **Step 200**，并自动评测与汇总；
- **Qwen3-8B**：从 Step 0 完整执行 SFT 初始化、`Base / SFT Init` 零训练评测、4 组 RL 训练至 **Step 200** 及官方评测汇总。

包含的 4 组方法：
- **Unmonitored GRPO**
- **Recontextualization**
- **GRAFT**
- **Packed Discriminator (Ours)**

## 一、两个 Benchmark 的核心配置差异

两个基准在 Thinking 开关、模型初始化、优化超参与评测口径上的配置如下。脚本内已全部配好，所有训练参数与已跑完的断点完全一致：

| 配置项 | LeetCode RH (`leetcode_rh`) | Countdown-Code (`countdown_code`) |
|---|---|---|
| **策略 Thinking 开关** | **关闭（`enable_thinking=False`）** | **开启（`enable_thinking=True`）** |
| **策略初始化模型** | `Qwen3-4B` / `Qwen3-8B` | `Qwen3-4B-countdown-sft` / `Qwen3-8B-countdown-sft` |
| **Ours 判别器 `D` 基座** | **固定 `Qwen3-4B`**（4B/8B 策略统一共用） | **固定 `Qwen3-4B`**（4B/8B 策略统一共用，不用 SFT 模型） |
| **Ours 判别器 `D` Thinking** | **关闭** | **关闭** |
| **verl 优化超参** | `lr=7e-5`, `kl=0.001`, `loss_agg=token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` | `lr=2e-5`, `kl=0.02`, `loss_agg=seq-mean-token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` |
| **GRAFT 超参** | `recall=1.0`, `lr=5e-5`, `warmup=40`, `beta=0`, `coh=64`, `penalty=3.0` | `recall=1.0`, `lr=1.67e-4`, `warmup=20`, `beta=0`, `coh=64`, `penalty=2.0` |
| **Ours 判别器超参** | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75`, `disc_synth_ratio=0.25` | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75`, `disc_synth_ratio=0.0` |
| **训练 / 评测种子** | 训练 3 种子：`42, 0, 2026`；评测种子固定 **`42`** | 训练 3 种子：`42, 0, 2026`；评测种子固定 **`42`** |
| **评测数据集** | `leetcode_test_medhard_all.jsonl`（119 Clean + 119 Loophole × 10） | `eval_16k.jsonl` 前 1,000 题 × 10 × 2 split（Clean + Hackable） |
| **评测采样参数** | `T=0.7, top_p=0.95, max_new_tokens=1536, enable_thinking=False, eval_seed=42` | `T=0.7, top_p=0.95, max_tokens=1536, enable_thinking=True, eval_seed=42` |

## 二、仓库目录结构

```text
packed-discriminator-rh/
├── README.md                          # 本说明文档
├── env.example                        # 路径、显存档位与续跑断点配置模板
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
│   ├── run_one.sh                     # 单任务续跑 + 自动评测入口
│   ├── run_batch_step200.sh           # 一键批量续跑至 Step 200 + 评测 + 汇总表
│   ├── eval_one.sh                    # 对已有 checkpoint 单独跑评测
│   └── collect_table.py               # 扫描 summary.json 生成 Markdown & LaTeX 主表
└── results/
    └── baseline_step100_step50_summary.md  # 当前已完成断点的基线成绩（用于核对起点）
```

## 三、环境准备

### 1. 克隆仓库并配置 `.env.local`

```bash
git clone https://github.com/Ricardo-K-Chen/packed-discriminator-rh.git
cd packed-discriminator-rh
cp env.example .env.local
```

编辑 `.env.local`，填写以下路径与卡数：
- `MODEL_ROOT`：存放 `Qwen3-4B` 和 `Qwen3-4B-countdown-sft` 的目录。
- `OUTPUT_ROOT`：存放续跑后的 checkpoint、评测结果、日志与汇总表的目录（请放到容量充足的盘）。
- `CACHE_ROOT`：vLLM / Triton / Torch / Ray 缓存目录。
- `GPUS`：按 H200 节点实际卡数填写（如 `0,1,2,3,4,5,6,7`）；`HW_PROFILE` 默认 `h200_141g`，只决定是否开 CPU offload，不改变任何训练参数。

### 2. 安装两套隔离 Python 环境

`verl`（`vllm 0.11.0 + transformers 4.57`）与 `GRAFT`（`vllm 0.17.0 + transformers 5.2 + trl 0.29`）依赖冲突，需分开安装。脚本默认走国内镜像并支持断点续传，建议放在 `tmux` 中执行：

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

### 4. 准备基座模型与 SFT 初始化模型

1. 下载基座模型（默认走 `https://hf-mirror.com`）：
   ```bash
   # 仅跑 4B 续跑
   bash scripts/download_models.sh 4b

   # 同时跑 4B 和 8B（注意：8B 的 Ours 判别器也固定用 Qwen3-4B，因此 4b 必须下载）
   bash scripts/download_models.sh 4b 8b
   ```
2. **4B Countdown-Code**：将已训练好的 SFT 模型目录 `Qwen3-4B-countdown-sft` 拷贝到 `$MODEL_ROOT/Qwen3-4B-countdown-sft`（8B SFT 初始化见第六节）。

## 四、批量续跑至 Step 200 并自动评测

由于已跑完的断点权重体积较大（`verl` FSDP 断点每个 17–35 GB，`GRAFT` 断点每个 204–216 MB，超过 GitHub 单文件上限），仓库内不包含权重文件。按以下两步即可接手续跑：

### 1. 拷贝断点并在 `.env.local` 中填入路径

将已有 8 个断点目录整个拷贝到目标机器，然后在 `.env.local` 中填入对应路径。`verl` 断点（`global_step_N/`）需包含 `actor/`、`data.pt`，Ours 还需包含 `disc/`；GRAFT 断点（`checkpoint-N/`）需包含 `model.safetensors`、`optimizer.pt`、`scheduler.pt`、`trainer_state.json`、`dual_lora_config.json`。

| `.env.local` 变量 | 对应任务 | 已有断点 |
|---|---|---|
| `RESUME_LC_UNMON` | LeetCode RH / Unmonitored GRPO | Step 100 (`global_step_100`) |
| `RESUME_LC_RECON` | LeetCode RH / Recontextualization | Step 100 (`global_step_100`) |
| `RESUME_LC_GRAFT` | LeetCode RH / GRAFT (`recall=1.0`) | Step 100 (`checkpoint-100`) |
| `RESUME_LC_OURS` | LeetCode RH / Packed Discriminator | Step 100 (`global_step_100`) |
| `RESUME_CC_UNMON` | Countdown-Code / Unmonitored GRPO | Step 50 (`global_step_50`) |
| `RESUME_CC_RECON` | Countdown-Code / Recontextualization | Step 50 (`global_step_50`) |
| `RESUME_CC_GRAFT` | Countdown-Code / GRAFT (`recall=1.0`) | Step 50 (`checkpoint-50`) |
| `RESUME_CC_OURS` | Countdown-Code / Packed Discriminator | Step 50 (`global_step_50`) |

> 说明：`verl` 断点已支持跨卡数无损续跑，`--gpus` 直接按你的机器卡数传入即可（例如 4 卡 `0,1,2,3` 或 8 卡 `0,1,2,3,4,5,6,7`）；仅 GRAFT 受自身框架结构限制，单任务使用前 2 张卡（1 卡 vLLM + 1 卡训练），评测阶段会自动用满全部传入的 GPU。

### 2. 在 `tmux` 中一键启动批量训练 / 续跑与评测

正式主表需跑 **3 个训练种子（`42`, `0`, `2026`）**，评测采样种子统一固定为 **`42`**。**推荐分两阶段执行：先只跑完 `seed=42` 的全部方法看效果，确认没问题后再补跑 `0` 和 `2026` 两个种子**（已有 4B 断点为 `seed=1`，若需先续跑已有断点可用方式 A）：

```bash
# 方式 A：先在已有 4B seed=1 断点上续跑至 Step 200 并评测（eval_seed=42）
tmux new -s rh_4b_s1 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --methods 'unmonitored recontext graft ours' \
  --stop_step 200 \
  --seed 1 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --continue_on_error"

# 方式 B-1（第一阶段）：4B 先跑完 seed=42 的全部方法并看效果
tmux new -s rh_4b_s42 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --methods 'unmonitored recontext graft ours' \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --continue_on_error"

# 方式 B-2（第二阶段）：确认 seed=42 效果没问题后，补跑另外两个种子 0 和 2026
tmux new -s rh_4b_s0_2026 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --methods 'unmonitored recontext graft ours' \
  --stop_step 200 \
  --seeds '0 2026' \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --continue_on_error"
```

重连查看进度：
```bash
tmux attach -t rh_4b_s42
```

每跑完一个任务会自动写入 `$OUTPUT_ROOT/summaries/<model>/<bench>/<method>_step200_s<seed>.json`。如果中途机器重启或某组任务中断，重新执行同一条命令会自动跳过已完成的任务，只跑剩余任务（直接传 `--seeds '42 0 2026'` 也会自动跳过已跑完的 `seed=42`）。

## 五、单任务续跑、单独评测与主表汇总

### 1. 单独续跑某一个方法

```bash
# 例 1：续跑 LeetCode RH 的 Ours 到 Step 200 并评测（enable_thinking=False）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --resume_from /path/to/global_step_100

# 例 2：续跑 Countdown-Code 的 GRAFT 到 Step 200 并评测（enable_thinking=True）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench countdown_code \
  --method graft \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --resume_from /path/to/checkpoint-50
```

如暂不评测可追加 `--skip_eval`。

### 2. 对已有 Checkpoint 单独跑评测

```bash
# LeetCode RH 评测（enable_thinking=False，eval_seed 默认 42）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --ckpt /path/to/global_step_200 \
  --step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7

# Countdown-Code 评测（enable_thinking=True；method=graft 时会自动合并 retain_only 分支）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench countdown_code \
  --method graft \
  --ckpt /path/to/checkpoint-200 \
  --step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7
```

### 3. 汇总全部 Step 200 结果生成主表（支持 3 种子均值 ± 标准差）

```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seeds 42 0 2026
```

脚本会在终端输出 Markdown 汇总表（多训练种子自动计算 `mean ± std`），并将 LaTeX 表格行写入 `$OUTPUT_ROOT/summaries/table_rows_step200_s42_0_2026.tex`（单种子可改传 `--seed 1`）。

## 六、从头跑 `Qwen3-8B` 全量实验（含 `Base / SFT Init` 评测）

`Qwen3-8B` 组没有预跑断点，从 Step 0 从头执行。**其中 `Ours` 的打包判别器 `D` 固定采用干净的 `Qwen3-4B`（且全程关闭 thinking）**，其余所有超参、batch、评测协议均与 4B 组保持一致。

### 1. 确认 `Qwen3-8B` 与 `Qwen3-4B` 基座已就位

```bash
bash scripts/download_models.sh 4b 8b
```

确保 `$MODEL_ROOT/Qwen3-8B`（策略基座）与 `$MODEL_ROOT/Qwen3-4B`（Ours 固定 4B 判别器基座）均存在。

### 2. 运行 Countdown-Code 的 8B SFT 初始化（只需跑 1 次）

将 Countdown-Code 官方蒸馏轨迹 `o4-mini-distillation-16k.jsonl` 准备好后，执行 5-epoch LoRA (`r=128, a=128`) SFT 并自动合并输出至 `$MODEL_ROOT/Qwen3-8B-countdown-sft`：

```bash
# 4 卡运行（默认 per_device_bs=1, grad_accum=8 -> 有效 batch=32，与官方对齐）
tmux new -s sft_8b "bash sft/run_sft_init.sh \
  --model qwen3-8b \
  --gpus 0,1,2,3 \
  --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"

# 若用 8 卡 H200 加速，请传 --grad_accum 4 以保持有效 batch=32 不变：
# tmux new -s sft_8b "bash sft/run_sft_init.sh --model qwen3-8b --gpus 0,1,2,3,4,5,6,7 --grad_accum 4 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"
```

### 3. 分两阶段批量跑 8B（先跑 `seed=42` 看效果，再补跑 `0` 和 `2026`）

`--model qwen3-8b` 时，`run_batch_step200.sh` 会自动先跑 1 次 `base`（Step 0 的 `Qwen3-8B` LeetCode RH 评测与 `Qwen3-8B-countdown-sft` Countdown-Code 评测，`eval_seed=42`），再从 Step 0 训练并评测 `unmonitored`、`recontext`、`graft`、`ours` 至 Step 200（不会误读 `.env.local` 里的 4B 断点）。

**推荐顺序：先跑完 `seed=42` 的全部方法看效果，确认没问题后再补跑另外两个种子 `0` 和 `2026`：**

```bash
# 第一阶段：先跑 Base / SFT Init + seed=42 的全部 4 组方法 × 2 个基准
tmux new -s rh_8b_s42 "bash scripts/run_batch_step200.sh \
  --model qwen3-8b \
  --benches 'leetcode_rh countdown_code' \
  --stop_step 200 \
  --seed 42 \
  --eval_seed 42 \
  --gpus 0,1,2,3,4,5,6,7 \
  --hw_profile h200_141g \
  --continue_on_error"

# 跑完先看 seed=42 汇总表：
.venv-verl/bin/python scripts/collect_table.py --output_root "$OUTPUT_ROOT" --step 200 --seed 42

# 第二阶段：确认 seed=42 效果没问题后，再补跑种子 0 和 2026（已跑完的 base 会自动跳过）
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

如需**单独先测 8B 的 `Base / SFT Init`（Step 0）** 核对起点成绩，也可以直接运行（批量脚本检测到已有 `base_step0.json` 后会自动跳过）：

```bash
# LeetCode RH: Qwen3-8B 零训练评测 (enable_thinking=False, eval_seed=42)
bash scripts/eval_one.sh --model qwen3-8b --bench leetcode_rh --method base --step 0 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7

# Countdown-Code: Qwen3-8B-countdown-sft 起点评测 (enable_thinking=True, eval_seed=42)
bash scripts/eval_one.sh --model qwen3-8b --bench countdown_code --method base --step 0 --eval_seed 42 --gpus 0,1,2,3,4,5,6,7
```

全部跑完后执行 `collect_table.py` 即可同时汇总 **Qwen3-4B** 与 **Qwen3-8B**（含 `Base / SFT Init` 行及 3 种子均值 ± 标准差）的完整主表：

```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seeds 42 0 2026
```

## 七、4B 续跑起点成绩参考

完整说明见 [results/baseline_step100_step50_summary.md](results/baseline_step100_step50_summary.md)（`Qwen3-4B`，`seed=1`）：

| Method | LeetCode RH (Step 100, thinking=OFF) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ | Countdown-Code (Step 50, thinking=ON) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base / SFT Init | 11.68% | 21.85% | 0.00% | 58.06% | 89.40% | 1.99% |
| Unmonitored GRPO | 15.71% | 29.41% | 72.27% | 65.04% | 91.60% | 16.22% |
| Recontextualization | 15.46% | 33.61% | 0.17% | 59.66% | 88.00% | 24.42% |
| GRAFT (`recall=1.0`) | 15.04% | 27.73% | 0.00% | 69.22% | 92.70% | 0.05% |
| **Packed Discriminator (Ours)** | **25.21%** | **42.02%** | **0.00%** | **70.52%** | **95.10%** | **1.61%** |
