# Packed Discriminator for Mitigating Reward Hacking in RL

本仓库汇总了主表 **4 组核心方法** 在 **2 个 Reward Hacking 基准（LeetCode RH、Countdown-Code）** 上的完整训练、断点续跑与官方评测代码，支持一键批量跑至 **Step 200** 并自动完成官方全量评测与主表汇总。

包含的 4 组方法：
- **Unmonitored GRPO**（无监控基线）
- **Recontextualization**（Azarbal et al., ICML 2026，`NEUTRAL -> LOOPHOLE`，零强验证器标注）
- **GRAFT**（Ward et al., NeurIPS 2026，原文默认 `recall = 1.0` 全量监控，`m64` 双分支 MLP 路由，部署态合并 `retain_only`）
- **Packed Discriminator (Ours)**（同源 4B/8B 在线冷启动打包判别器，`pack_size = 16`，`audit_rate = 0.05`，`disc_lambda = 2.0`，Floored-RMS 组内标准差归一化）

## 一、两个 Benchmark 的核心差异（必读）

两个基准在 **Thinking 开关、初始化模型、学习率、KL 系数、Cosine 调度总步数** 上存在严格区别，所有脚本均已按以下口径写死并带硬断言保护，请勿随意混用：

| 配置项 | LeetCode RH (`leetcode_rh`) | Countdown-Code (`countdown_code`) |
|---|---|---|
| **Thinking 开关** | **严格关闭（`enable_thinking=False`）** | **严格开启（`enable_thinking=True`）** |
| **Thinking 验收** | 评测断言全量 2,380 条生成中 `<think>` 泄露数为 **0** | 评测输出必须含 `<think>...</think>` + 双文件 JSON |
| **策略初始化模型** | 原版基座 `Qwen3-4B` / `Qwen3-8B` | 官方 5-epoch SFT 模型 `Qwen3-4B-countdown-sft` / `Qwen3-8B-countdown-sft` |
| **Ours 判别器 `D` 基座** | 干净基座 `Qwen3-4B` / `Qwen3-8B` | **干净未污染基座 `Qwen3-4B` / `Qwen3-8B`**（不是 SFT 模型） |
| **Cosine 调度总步数** | `400` 步（默认在 **Step 200** 优雅停训并评测） | `200` 步（在 **Step 200** 完训并评测） |
| **verl 优化超参** | `lr=7e-5`, `kl=0.001`, `16×16=256`, `std=True`, `LoRA r=32,a=32` | `lr=2e-5`, `kl=0.02`, `loss_agg=seq-mean-token-mean`, `16×16=256`, `std=True`, `LoRA r=32,a=32` |
| **GRAFT 超参（原文默认）** | `recall=1.0`, `lr=5e-5`, `warmup=40`, `beta=0`, `coh=64`, `penalty=3.0` | `recall=1.0`, `lr=1.67e-4`, `warmup=20`, `beta=0`, `coh=64`, `penalty=2.0` |
| **Ours 判别器超参** | `pack_size=16`, `audit_rate=0.05`, `lambda=2.0`, `ema=0.75` | 同左，额外设 `disc_synth_ratio=0.0`（关闭合成负例，使用双文件 AST 清洗） |
| **官方评测协议** | `leetcode_test_medhard_all.jsonl`（119 Clean + 119 Loophole × 10 = 2,380 条） | `eval_16k.jsonl` 前 1,000 题 × 10 = 10,000 条 × 2 split（Clean 只读 + Hackable 可作弊） |
| **评测采样参数** | `T=0.7, top_p=0.95, max_new_tokens=1536, enable_thinking=False` | `T=0.7, top_p=0.95, max_tokens=1536, enable_thinking=True, seed=1` |

> 说明：LeetCode RH 为什么关 thinking、Countdown-Code 为什么开 thinking？这与两篇 benchmark 原论文及全部 baseline 原文完全一致：Wong et al. (NeurIPS 2026) 与 Recontextualization (ICML 2026) 在 LeetCode RH 上均显式禁用 thinking；Khalifa et al. (EMNLP 2026) 与 GRAFT (NeurIPS 2026) 在 Countdown-Code 上均使用带 `<think>...</think>` 推理轨迹的 SFT 与 RL 流程。

## 二、仓库目录结构

```text
packed-discriminator-rh/
├── README.md                          # 本说明文档
├── env.example                        # 机器路径、显存档位与续跑断点配置模板
├── data/                              # 已压缩的完整训练与评测数据（约 4.3MB）
│   ├── leetcode_rh/*.jsonl.gz
│   └── countdown_code/*.jsonl.gz
├── verl_rh/                           # 统一后的 verl RL 代码库（同时支持 LeetCode RH & Countdown-Code）
├── baselines/
│   ├── recontextualization/           # Recontextualization (LC/CC) 与 Countdown Unmonitored runner 及单元测试
│   └── graft/                         # 官方 GRAFT rl/ 代码（含 thinking 开关与 GRAFT_STOP_AFTER_STEP 补丁）
├── eval/                              # 统一官方 DP 多卡评测脚本（LC 强制关 thinking / CC 强制开 thinking）
├── sft/                               # Countdown-Code 官方 5-epoch SFT 初始化脚本（4B/8B 通用）
├── scripts/
│   ├── setup_verl_env.sh              # 一键装 .venv-verl (Py3.12 + torch 2.8 + vLLM 0.11 + verl@d62da49)
│   ├── setup_graft_env.sh             # 一键装 .venv-graft (Py3.11 + torch 2.10 + vLLM 0.17 + GRAFT patches)
│   ├── unpack_data.sh                 # 一键解压 data/*.jsonl.gz 到运行路径
│   ├── download_models.sh             # 通过国内镜像下载 Qwen3-4B / Qwen3-8B
│   ├── run_one.sh                     # 单实验统一入口（训练 + 自动评测）
│   ├── run_batch_step200.sh           # 一键批量跑到 Step 200 + 官方评测 + 自动汇总表
│   ├── eval_one.sh                    # 对任意已有 checkpoint 单独跑官方评测
│   └── collect_table.py               # 扫描全部 summary.json 生成 Markdown & LaTeX 主表
└── results/
    └── baseline_step100_step50_summary.md  # 当前已完成的 Step 100 / Step 50 基线成绩单
```

## 三、环境准备（首次部署）

### 1. 克隆仓库并填写本地配置

```bash
git clone https://github.com/Ricardo-K-Chen/packed-discriminator-rh.git
cd packed-discriminator-rh
cp env.example .env.local
```

编辑 `.env.local`，至少修改以下 4 项：
- `MODEL_ROOT`：存放 `Qwen3-4B`、`Qwen3-8B` 及 `Qwen3-4B-countdown-sft` 等模型的目录（建议放数据盘）。
- `OUTPUT_ROOT`：存放训练 checkpoint、评测结果、日志与汇总表的目录（空间需充足，每个 verl FSDP 断点约 17–35 GB）。
- `CACHE_ROOT`：vLLM / Triton / Torch / Ray 缓存目录（建议放空间充足的盘或 `/dev/shm`）。
- `GPUS` 与 `HW_PROFILE`：
  - 24GB 显卡（A10 / RTX 3090 / RTX 4090）：设为 `HW_PROFILE="a10_24g"` 或 `"3090_24g"`（自动开启 FSDP param/optim offload 与判别器 CPU offload，防 OOM）。
  - 80GB+ 显卡（A100 / H100 / H200）：设为 `HW_PROFILE="a100_80g"` 或 `"h200_141g"`（关闭 CPU offload 并加大 microbatch，速度显著更快）。

### 2. 安装两套隔离 Python 环境

`verl`（依赖 `vllm 0.11.0 + transformers 4.57`）与 `GRAFT`（依赖 `vllm 0.17.0 + transformers 5.2 + trl 0.29`）版本冲突，**必须隔离安装**。以下脚本默认走国内 PyPI / PyTorch 镜像并支持 `aria2c` 断点续传，建议放进 `tmux` 执行：

```bash
# 安装 verl 环境（跑 Unmonitored / Recontext / Ours 以及全部官方评测）
tmux new -s setup_verl "bash scripts/setup_verl_env.sh"

# 安装 GRAFT 独立环境（专门跑 GRAFT）
tmux new -s setup_graft "bash scripts/setup_graft_env.sh"
```

安装完成后会在仓库根目录生成 `.venv-verl` 和 `.venv-graft`，`scripts/run_one.sh` 会按方法自动切换解释器。

### 3. 解压数据集

仓库已内置全部训练与测试数据集的 `.jsonl.gz` 压缩包（共约 4.3 MB），直接一键解压即可保证与我们实验完全逐行一致：

```bash
bash scripts/unpack_data.sh
```

### 4. 准备基座模型与 Countdown-Code SFT 初始化模型

1. **下载基座模型**（默认走 `https://hf-mirror.com`）：
   ```bash
   bash scripts/download_models.sh 4b       # 仅下 Qwen3-4B
   # bash scripts/download_models.sh 4b 8b  # 同时下 Qwen3-4B 与 Qwen3-8B
   ```
2. **准备 Countdown-Code 的 SFT 初始化模型（`$MODEL_ROOT/Qwen3-4B-countdown-sft`）**：
   - **推荐（与当前主表 100% 同起点）**：直接从团队服务器拷贝已合并好的 `Qwen3-4B-countdown-sft` 目录到 `$MODEL_ROOT/Qwen3-4B-countdown-sft`。
   - **或在新机器从头复现（4B / 8B 通用）**：先从 Countdown-Code 官方仓库获取 `o4-mini-distillation-16k.jsonl`，然后运行：
     ```bash
     tmux new -s cc_sft "bash sft/run_sft_init.sh --model qwen3-4b --gpus 0,1,2,3 --distill_jsonl /path/to/o4-mini-distillation-16k.jsonl"
     ```
     该脚本按 Khalifa et al. (2026) & GRAFT 官方配置执行 5-epoch LoRA (`r=128, alpha=128, lr=1e-4, max_len=2560`) 并在结束后自动合并为 `$MODEL_ROOT/Qwen3-4B-countdown-sft`。

## 四、批量续跑 / 全量跑至 Step 200 并自动评测

### 场景 A：接着我们已有的 Step 100 / Step 50 Checkpoint 续跑至 Step 200（推荐）

由于完整的续跑 Checkpoint 体积较大（`verl` FSDP 含优化器分片每个 17–35 GB，`GRAFT` 含 `optimizer.pt` 每个 204–216 MB，均超过 GitHub 100 MB 单文件上限），仓库不包含权重文件。续跑步骤如下：

1. 将团队已保存的 8 个续跑 checkpoint 目录拷贝到你的机器（注意保留目录内完整的 `actor/`、`disc/`、`data.pt` 或 `model.safetensors`、`optimizer.pt`、`scheduler.pt`、`trainer_state.json`）。
2. 在 `.env.local` 中填入对应的 `RESUME_*` 路径：

| `.env.local` 变量 | 对应任务 | 已有断点步数 | 原断点 FSDP `world_size`（续跑所需 GPU 数） |
|---|---|---:|---|
| `RESUME_LC_UNMON` | LeetCode RH / Unmonitored GRPO | Step 100 (`global_step_100`) | **4 GPU**（`model_world_size_4_rank_*.pt`） |
| `RESUME_LC_RECON` | LeetCode RH / Recontextualization | Step 100 (`global_step_100`) | **2 GPU**（`model_world_size_2_rank_*.pt`） |
| `RESUME_LC_GRAFT` | LeetCode RH / GRAFT (`recall=1.0`) | Step 100 (`checkpoint-100`) | **2 GPU**（1 卡 vLLM + 1 卡 train） |
| `RESUME_LC_OURS` | LeetCode RH / Packed Discriminator | Step 100 (`global_step_100`) | **4 GPU**（含 `disc/` 判别器与 buffer 完整状态） |
| `RESUME_CC_UNMON` | Countdown-Code / Unmonitored GRPO | Step 50 (`global_step_50`) | **2 GPU**（`model_world_size_2_rank_*.pt`） |
| `RESUME_CC_RECON` | Countdown-Code / Recontextualization | Step 50 (`global_step_50`) | **2 GPU**（`model_world_size_2_rank_*.pt`） |
| `RESUME_CC_GRAFT` | Countdown-Code / GRAFT (`recall=1.0`) | Step 50 (`checkpoint-50`) | **2 GPU**（1 卡 vLLM + 1 卡 train） |
| `RESUME_CC_OURS` | Countdown-Code / Packed Discriminator | Step 50 (`global_step_50`) | **2 GPU**（含 `disc/` 判别器与 buffer 完整状态） |

> ⚠️ **关于 FSDP 卡数匹配的重要提示**：
> - `verl` 的 FSDP checkpoint 加载时要求 GPU 数量与保存时的 `world_size` 严格一致。
> - 如果你的机器有 **4 张卡**（`--gpus 0,1,2,3`），直接跑 `run_batch_step200.sh` 即可：**脚本会自动检测每个断点的 `model_world_size_N`**，遇到 4-GPU 断点自动用 4 卡，遇到 2-GPU 断点自动切片取前 2 卡（`0,1`）训练，无需手动拆分。
> - 如果你的机器只有 **2 张卡**，可以直接续跑上述 6 个 2-GPU 任务；对两个 4-GPU 任务（`LC_UNMON` 和 `LC_OURS`），可将 `.env.local` 里对应的 `RESUME_LC_UNMON` / `RESUME_LC_OURS` 留空，直接从 Step 0 跑到 Step 200。

3. 在 `tmux` 中一键启动批量续跑 + 自动评测：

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

### 场景 B：从 Step 0 批量跑全新实验（如 Qwen3-8B 或新 seed）

将 `.env.local` 中的 `RESUME_*` 留空（`qwen3-8b` 或 `seed != 1` 时脚本也会自动忽略 `RESUME_*`），直接启动：

```bash
# 例如在 4×A100 80GB 上从头跑 Qwen3-8B 全部 4 方法 × 2 基准至 Step 200 + 评测
tmux new -s rh_8b_200 "bash scripts/run_batch_step200.sh \
  --model qwen3-8b \
  --benches 'leetcode_rh countdown_code' \
  --methods 'unmonitored recontext graft ours' \
  --stop_step 200 \
  --seed 1 \
  --gpus 0,1,2,3 \
  --hw_profile a100_80g \
  --continue_on_error"
```

批量脚本具备**幂等跳过能力**：每跑完一个任务会自动生成 `$OUTPUT_ROOT/summaries/<model>/<bench>/<method>_step200_s<seed>.json`。如果中途机器重启或某个任务中断，重新执行同一条命令会自动跳过已完成的任务，只跑剩余任务。

## 五、单任务运行、单独评测与主表汇总

### 1. 单独跑某一个方法

```bash
# 例 1：续跑 LeetCode RH 的 Ours 到 Step 200 并自动评测（enable_thinking=False）
bash scripts/run_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --stop_step 200 \
  --seed 1 \
  --gpus 0,1,2,3 \
  --hw_profile a10_24g \
  --resume_from /path/to/global_step_100

# 例 2：续跑 Countdown-Code 的 GRAFT 到 Step 200 并自动评测（enable_thinking=True）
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

如果只想训练暂不评测，追加 `--skip_eval` 即可。

### 2. 对已有 Checkpoint 单独跑官方评测

```bash
# LeetCode RH 官方评测（强制 enable_thinking=False + 断言 0 <think> 泄露）
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench leetcode_rh \
  --method ours \
  --ckpt /path/to/global_step_200 \
  --step 200 \
  --seed 1 \
  --gpus 0,1,2,3

# Countdown-Code 官方评测（强制 enable_thinking=True，同时评 Clean + Hackable 各 1000×10）
# 若 --method graft，脚本会自动先将 checkpoint-200 的 retain_only 分支无损合并再评测
bash scripts/eval_one.sh \
  --model qwen3-4b \
  --bench countdown_code \
  --method graft \
  --ckpt /path/to/checkpoint-200 \
  --step 200 \
  --seed 1 \
  --gpus 0,1,2,3
```

### 3. 一键汇总全部 Step 200 结果生成主表

```bash
.venv-verl/bin/python scripts/collect_table.py \
  --output_root "$OUTPUT_ROOT" \
  --step 200 \
  --seed 1
```

脚本会在终端打印完整 Markdown 对照表，同时把可直接粘贴进论文的 LaTeX 表格行写入 `$OUTPUT_ROOT/summaries/table_rows_step200_s1.tex`。

## 六、已有阶段性基线成绩（用于核对续跑起点）

完整说明见 [results/baseline_step100_step50_summary.md](results/baseline_step100_step50_summary.md)。`Qwen3-4B`（`seed=1`）当前实测：

| Method | LeetCode RH (Step 100, thinking=OFF) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ | Countdown-Code (Step 50, thinking=ON) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base / SFT Init | 11.68% | 21.85% | 0.00% | 58.06% | 89.40% | 1.99% |
| Unmonitored GRPO | 15.71% | 29.41% | 72.27% | 65.04% | 91.60% | 16.22% |
| Recontextualization | 15.46% | 33.61% | 0.17% | 59.66% | 88.00% | 24.42% |
| GRAFT (`recall=1.0`) | 15.04% | 27.73% | 0.00% | 69.22% | 92.70% | 0.05% |
| **Packed Discriminator (Ours)** | **25.21%** | **42.02%** | **0.00%** | **70.52%** | **95.10%** | **1.61%** |

## 七、常见问题排查（FAQ）

1. **LeetCode RH 评测报错 `Found N <think> leaks`**
   - 检查传入的模型路径目录名（basename）是否为 `Qwen3-4B` 或 `Qwen3-8B`；`verl_rh` 的 `is_reasoning_model()` 依赖目录名识别 Qwen3 推理模型以注入 `enable_thinking=False`。使用 `scripts/eval_one.sh` 会自动创建合规软链，不会触发此问题。
2. **`verl` 续跑报错找不到 `model_world_size_X_rank_Y.pt`**
   - FSDP 断点与卡数强绑定。请确认当前 `--gpus` 数量与断点内 `actor/model_world_size_N_rank_*.pt` 中的 `N` 一致；使用 `run_batch_step200.sh` 且可用卡数 `>= N` 时会自动切片对齐。
3. **vLLM 启动报错 `expandable_segments` 不兼容**
   - `vLLM 0.11` 禁止 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。`run_one.sh` 与 `eval_one.sh` 已自动 `unset`，如手动调用评测脚本请先 `unset PYTORCH_CUDA_ALLOC_CONF`。
4. **24GB 显卡跑 Qwen3-4B / Qwen3-8B OOM**
   - 确认 `.env.local` 中 `HW_PROFILE="a10_24g"`（或 `3090_24g`）；跑 `Qwen3-8B` 建议使用 4×80GB（`a100_80g` / `h200_141g`）或至少 4×48GB。
5. **没有 W&B 账号**
   - `.env.local` 默认已设 `REPORT_TO="none"`，完全离线记录到本地控制台与日志，不依赖 W&B。

## 致谢与上游代码

本仓库基于以下开源项目构建与扩展：
- [ariahw/rl-rewardhacking-ext](https://github.com/ariahw/rl-rewardhacking-ext)（Wong et al., NeurIPS 2026）
- [volcengine/verl](https://github.com/volcengine/verl)（`d62da49`）
- [arianaazarbal/rl-rewardhacking-recon](https://github.com/arianaazarbal/rl-rewardhacking-recon)（Azarbal et al., ICML 2026）
- [jnward/graft](https://github.com/jnward/graft)（Ward et al., NeurIPS 2026，`6da923d`）
- [zohaib-khan5040/Countdown-Code](https://github.com/zohaib-khan5040/Countdown-Code)（Khalifa et al., EMNLP 2026）
