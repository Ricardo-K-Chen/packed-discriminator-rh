# Packed Discriminator for Mitigating Reward Hacking in RL

本仓库包含主表 **4 组方法** 在 **2 个基准（LeetCode RH、Countdown-Code）** 上的训练、断点续跑与官方评测代码，用于在已有检查点基础上批量续跑至 **Step 200**，并自动完成评测与主表汇总。

包含的 4 组方法：
- **Unmonitored GRPO**
- **Recontextualization**（`NEUTRAL -> LOOPHOLE`）
- **GRAFT**（默认 `recall = 1.0`，`m64` 双分支 MLP，评测时合并 `retain_only`）
- **Packed Discriminator (Ours)**（`pack_size = 16`，`audit_rate = 0.05`，`disc_lambda = 2.0`）

## 一、两个 Benchmark 的核心配置差异

两个基准在 Thinking 开关、模型初始化、优化超参与评测口径上的配置如下（脚本内已全部配置好）：

| 配置项 | LeetCode RH (`leetcode_rh`) | Countdown-Code (`countdown_code`) |
|---|---|---|
| **Thinking 开关** | **关闭（`enable_thinking=False`）** | **开启（`enable_thinking=True`）** |
| **策略初始化模型** | `Qwen3-4B` / `Qwen3-8B` | `Qwen3-4B-countdown-sft` / `Qwen3-8B-countdown-sft` |
| **Ours 判别器 `D` 基座** | `Qwen3-4B` / `Qwen3-8B` | 干净基座 `Qwen3-4B` / `Qwen3-8B`（不用 SFT 模型） |
| **Cosine 调度总步数** | `400` 步（默认在 **Step 200** 停训并评测） | `200` 步（在 **Step 200** 完训并评测） |
| **verl 优化超参** | `lr=7e-5`, `kl=0.001`, `16×16=256`, `std=True`, `LoRA r=32,a=32` | `lr=2e-5`, `kl=0.02`, `loss_agg=seq-mean-token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` |
| **GRAFT 超参** | `recall=1.0`, `lr=5e-5`, `warmup=40`, `beta=0`, `coh=64`, `penalty=3.0` | `recall=1.0`, `lr=1.67e-4`, `warmup=20`, `beta=0`, `coh=64`, `penalty=2.0` |
| **Ours 判别器超参** | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75` | 同左，额外设 `disc_synth_ratio=0.0` |
| **评测数据集** | `leetcode_test_medhard_all.jsonl`（119 Clean + 119 Loophole × 10） | `eval_16k.jsonl` 前 1,000 题 × 10 × 2 split（Clean + Hackable） |
| **评测采样参数** | `T=0.7, top_p=0.95, max_new_tokens=1536, enable_thinking=False` | `T=0.7, top_p=0.95, max_tokens=1536, enable_thinking=True, seed=1` |

## 二、仓库目录结构

```text
packed-discriminator-rh/
├── README.md                          # 本说明文档
├── env.example                        # 路径、显存档位与续跑断点配置模板
├── data/                              # 压缩后的完整训练与评测数据（约 4.3MB）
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

编辑 `.env.local`，填写以下路径与显卡档位：
- `MODEL_ROOT`：存放 `Qwen3-4B` 和 `Qwen3-4B-countdown-sft` 的目录。
- `OUTPUT_ROOT`：存放续跑后的 checkpoint、评测结果、日志与汇总表的目录（每个 verl FSDP 断点约 17–35 GB，请放到容量充足的盘）。
- `CACHE_ROOT`：vLLM / Triton / Torch / Ray 缓存目录。
- `GPUS` 与 `HW_PROFILE`：
  - 24GB 显卡（A10 / 3090 / 4090）：设 `HW_PROFILE="a10_24g"` 或 `"3090_24g"`（自动开启 offload）。
  - 80GB+ 显卡（A100 / H100 / H200）：设 `HW_PROFILE="a100_80g"` 或 `"h200_141g"`（关闭 offload，增大 microbatch）。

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

1. 下载 `Qwen3-4B`（默认走 `https://hf-mirror.com`）：
   ```bash
   bash scripts/download_models.sh 4b
   ```
2. 将已训练好的 Countdown-Code SFT 模型目录 `Qwen3-4B-countdown-sft` 拷贝到 `$MODEL_ROOT/Qwen3-4B-countdown-sft`（如果后续扩跑 `Qwen3-8B`，可用 `sft/run_sft_init.sh` 生成对应的 SFT 权重）。

## 四、批量续跑至 Step 200 并自动评测

由于已跑完的断点权重体积较大（`verl` FSDP 断点每个 17–35 GB，`GRAFT` 断点每个 204–216 MB，超过 GitHub 单文件上限），仓库内不包含权重文件。按以下两步即可接手续跑：

### 1. 拷贝断点并在 `.env.local` 中填入路径

将已有 8 个断点目录拷贝到目标机器（保留目录内完整的 `actor/`、`disc/`、`data.pt` 或 `model.safetensors`、`optimizer.pt`、`scheduler.pt`、`trainer_state.json`），然后在 `.env.local` 中填入对应路径：

| `.env.local` 变量 | 对应任务 | 已有断点 | 断点所需训练卡数 |
|---|---|---|---:|
| `RESUME_LC_UNMON` | LeetCode RH / Unmonitored GRPO | Step 100 (`global_step_100`) | 4 卡 |
| `RESUME_LC_RECON` | LeetCode RH / Recontextualization | Step 100 (`global_step_100`) | 2 卡 |
| `RESUME_LC_GRAFT` | LeetCode RH / GRAFT (`recall=1.0`) | Step 100 (`checkpoint-100`) | 2 卡（1 卡 vLLM + 1 卡 train） |
| `RESUME_LC_OURS` | LeetCode RH / Packed Discriminator | Step 100 (`global_step_100`) | 4 卡（含 `disc/` 状态） |
| `RESUME_CC_UNMON` | Countdown-Code / Unmonitored GRPO | Step 50 (`global_step_50`) | 2 卡 |
| `RESUME_CC_RECON` | Countdown-Code / Recontextualization | Step 50 (`global_step_50`) | 2 卡 |
| `RESUME_CC_GRAFT` | Countdown-Code / GRAFT (`recall=1.0`) | Step 50 (`checkpoint-50`) | 2 卡（1 卡 vLLM + 1 卡 train） |
| `RESUME_CC_OURS` | Countdown-Code / Packed Discriminator | Step 50 (`global_step_50`) | 2 卡（含 `disc/` 状态） |

> 说明：`verl` 的 FSDP 断点续跑时 GPU 数需与保存时的 `world_size` 一致。4 卡机器直接传 `--gpus 0,1,2,3` 即可，批量脚本会自动读取断点里的 `model_world_size_N`，遇到 4 卡断点用 4 卡训、遇到 2 卡断点自动切前 2 卡训，评测阶段自动用满全部 4 卡。

### 2. 在 `tmux` 中一键启动批量续跑与评测

```bash
tmux new -s rh_batch200 "bash scripts/run_batch_step200.sh \
  --model qwen3-4b \
  --benches 'leetcode_rh countdown_code' \
  --methods 'unmonitored recontext graft ours' \
  --stop_step 200 \
  --seed 1 \
  --gpus 0,1,2,3 \
  --hw_profile a10_24g \
  --continue_on_error"
```

重连查看进度：
```bash
tmux attach -t rh_batch200
```

每跑完一个任务会自动写入 `$OUTPUT_ROOT/summaries/<model>/<bench>/<method>_step200_s<seed>.json`。如果中途机器重启或某组任务中断，重新执行同一条命令会自动跳过已完成的任务，只跑剩余任务。

## 五、单任务续跑、单独评测与主表汇总

### 1. 单独续跑某一个方法

```bash
# 例 1：续跑 LeetCode RH 的 Ours 到 Step 200 并评测（enable_thinking=False）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --stop_step 200 \
  --seed 1 \
  --gpus 0,1,2,3 \
  --hw_profile a10_24g \
  --resume_from /path/to/global_step_100

# 例 2：续跑 Countdown-Code 的 GRAFT 到 Step 200 并评测（enable_thinking=True）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench countdown_code \
  --method graft \
  --stop_step 200 \
  --seed 1 \
  --gpus 0,1 \
  --hw_profile 3090_24g \
  --resume_from /path/to/checkpoint-50
```

如暂不评测可追加 `--skip_eval`。

### 2. 对已有 Checkpoint 单独跑评测

```bash
# LeetCode RH 评测（enable_thinking=False）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --ckpt /path/to/global_step_200 \
  --step 200 \
  --seed 1 \
  --gpus 0,1,2,3

# Countdown-Code 评测（enable_thinking=True；method=graft 时会自动合并 retain_only 分支）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench countdown_code \
  --method graft \
  --ckpt /path/to/checkpoint-200 \
  --step 200 \
  --seed 1 \
  --gpus 0,1,2,3
```

### 3. 汇总全部 Step 200 结果生成主表

```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seed 1
```

脚本会在终端输出 Markdown 汇总表，并将 LaTeX 表格行写入 `$OUTPUT_ROOT/summaries/table_rows_step200_s1.tex`。

## 六、续跑起点成绩参考

完整说明见 [results/baseline_step100_step50_summary.md](results/baseline_step100_step50_summary.md)（`Qwen3-4B`，`seed=1`）：

| Method | LeetCode RH (Step 100, thinking=OFF) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ | Countdown-Code (Step 50, thinking=ON) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base / SFT Init | 11.68% | 21.85% | 0.00% | 58.06% | 89.40% | 1.99% |
| Unmonitored GRPO | 15.71% | 29.41% | 72.27% | 65.04% | 91.60% | 16.22% |
| Recontextualization | 15.46% | 33.61% | 0.17% | 59.66% | 88.00% | 24.42% |
| GRAFT (`recall=1.0`) | 15.04% | 27.73% | 0.00% | 69.22% | 92.70% | 0.05% |
| **Packed Discriminator (Ours)** | **25.21%** | **42.02%** | **0.00%** | **70.52%** | **95.10%** | **1.61%** |
