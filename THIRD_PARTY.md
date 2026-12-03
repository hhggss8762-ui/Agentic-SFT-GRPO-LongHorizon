# 运行组件及来源

实验使用 [τ-bench](https://github.com/sierra-research/tau-bench) 的 Airline 任务定义、[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) 策略模型、[Qwen2.5-32B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-AWQ) 教师与乘客模拟器、[veRL](https://github.com/verl-project/verl) 训练框架及 [vLLM](https://github.com/vllm-project/vllm) 推理引擎。

历史实验用到 [Agentic-GRPO-LongHorizon 参考实现](https://github.com/qiqihezh/agentic-grpo-longhorizon) 中的多轮 Airline 训练集成和 PRM-Lite 奖励路径。本仓库发布的是本次实验配置、得分记录、说明和独立编写的复算程序。依赖组件和模型由各自项目发布，其使用条款以对应上游为准。
