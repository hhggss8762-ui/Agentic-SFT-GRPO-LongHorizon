# 复算和 GPU 环境说明

## 从仓库复算

进入仓库根目录，用 Python 3.10 或更新版本执行：

```bash
python scripts/summarize_results.py --check results/summary.json
```

程序检查三个任务集合的交集、每个模型每轮的 10 道题、每个 GRPO 组的 8 个更新步以及重复记录。当前 pass¹ 是每个固定任务上三轮成功比例的平均，等于本实验设置下的成功次数除以 30。pass³ 是三次均通过的题目占比。

评测表只公开模型版本、轮次、基准任务 ID、奖励和是否记录异常。训练表公开每步采样数量、成功数量、梯度、优势范围、耗时和显存统计。

## GPU 实验规格

- 训练环境实测为 Linux、Python 3.12、PyTorch 2.8.0 + CUDA 12.8、vLLM 0.10.2、veRL 0.6.1 系列的项目版本、FlashAttention 2.8.3。精确模型 revision 和关键训练参数见 [实验配置](../configs/experiment.json)。
- GRPO 阶段用两张 A800 80 GB。32B AWQ 模拟乘客占一张，7B 训练与 vLLM rollout 占另一张。评测实测可在单张 A800 合并部署两种服务，也用过两张卡并行跑独立轮次。
- 如需重跑历史权重训练，需要实验备份中的审核轨迹、历史运行组件、SFT 起点及对应模型 revision。仓库里的 JSON 记录实验参数，适合还原设置与核对结果。GPU 安装包和权重由各上游和原实验备份提供。
