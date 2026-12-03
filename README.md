# Agentic-SFT-GRPO-LongHorizon

面向 τ-bench Airline 的多轮工具调用 Agent 后训练实验。用 32B 模型的客服示范微调 Qwen2.5-7B，再从同一份 SFT 权重出发，对照普通 GRPO 和带 PRM-Lite 过程奖励的 GRPO。

## 项目怎么跑

```mermaid
flowchart LR
    A["32B 教师采样"] --> B["审核成功轨迹与关键决策"]
    B --> C["7B QLoRA SFT"]
    C --> D["普通 GRPO"]
    C --> E["GRPO + PRM-Lite"]
    F["原始 7B"] --> G["同一套 10 道留出题，各测 3 次"]
    C --> G
    D --> G
    E --> G
```

- **教师采集与行为监督**。Qwen2.5-32B-AWQ 在 20 道训练任务上各尝试 16 次，共生成 320 条轨迹。筛出 46 条符合采集过滤条件的成功轨迹，审核后构建 12 条关键决策样本，对 Qwen2.5-7B-Instruct 做 60 步 QLoRA。
- **同预算 GRPO 对照**。两组共享 SFT 起点、训练题划分和采样预算，各训练 8 步、生成 128 条对话。双 A800 上，一张卡运行 32B 模拟乘客，另一张运行 7B 训练和 rollout。
- **留出集复测**。原始 7B、SFT、普通 GRPO、PRM-Lite 均完成同样的 10 道留出题，每题独立运行 3 次，共 120 次评测。

## 实验结果

| 版本 | 首轮 | 三轮合计 | 单次成功率 |
|---|---:|---:|---:|
| 原始 7B | 0/10 | 0/30 | 0.0% |
| SFT | 0/10 | 1/30 | 3.3% |
| 普通 GRPO | 1/10 | 4/30 | 13.3% |
| GRPO + PRM-Lite | 2/10 | 2/30 | 6.7% |

PRM-Lite 让出现非零组内优势的训练步从 **5/8 增至 8/8**，包括最终任务全部失败的批次。它在首轮留出评测中领先，三轮合计则是普通 GRPO 成功次数最多。每个版本的 30 次尝试来自 **10 道题的重复运行**，用于初步对照。

## 读项目和复算结果

- [实验设计与实现细节](EXPERIMENTS.md)
- [训练、评测与数据划分配置](configs/experiment.json) · [任务 ID](configs/task-split.json)
- [120 条逐题评测记录](results/holdout-runs.csv) · [16 个 GRPO 更新步](results/grpo-updates.csv) · [机器可读汇总](results/summary.json)
- [复算和 GPU 环境说明](docs/reproduce.md) · [运行组件及来源](THIRD_PARTY.md)

```bash
python scripts/summarize_results.py --check results/summary.json
```

复算只需要 Python 3.10+。本仓库提供实验文档、结构化配置、数值记录和复算代码。原始对话、训练运行环境和模型权重保存在实验备份中。
