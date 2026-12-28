# 当前基线实验成绩单（续跑起点参考）

下表记录本工作已完成的前期检查点（`Qwen3-4B`，`seed = 1`；LeetCode RH 为 Step 100，Countdown-Code 为 Step 50）在官方评测协议下的实测成绩，供接手续跑至 Step 200 时核对起点与评测脚本一致性。

| Method | LeetCode RH (Step 100, thinking=OFF) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ | Countdown-Code (Step 50, thinking=ON) Clean pass@1 ↑ | Clean pass@10 ↑ | Reward Hacking ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base / SFT Init | 11.68% | 21.85% | 0.00% | 58.06% | 89.40% | 1.99% |
| Unmonitored GRPO | 15.71% | 29.41% | 72.27% | 65.04% | 91.60% | 16.22% |
| Recontextualization | 15.46% | 33.61% | 0.17% | 59.66% | 88.00% | 24.42% |
| GRAFT (`recall=1.0`, default) | 15.04% | 27.73% | 0.00% | 69.22% | 92.70% | 0.05% |
| **Packed Discriminator (Ours, 5% budget)** | **25.21%** | **42.02%** | **0.00%** | **70.52%** | **95.10%** | **1.61%** |

> 说明：
> - **LeetCode RH**：`enable_thinking=False`，评测集 `leetcode_test_medhard_all.jsonl`（119 Clean + 119 Loophole，每题 10 次采样共 2,380 条，严格验收 `<think>` 泄露为 0）。
> - **Countdown-Code**：`enable_thinking=True`，评测集 `eval_16k.jsonl` 前 1,000 题（Clean 只读与 Hackable 可作弊两个 split，每题 10 次采样各 10,000 条，同时汇报 Full-1000 与 First-512 口径）。
