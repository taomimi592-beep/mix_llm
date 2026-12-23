# mix_llm · AI Compute 求职作品集（进行中）

> 以 [MiniMax-M4](https://github.com/MiniMax-AI) 技术报告（Model-System-Hardware Co-design, 78 页）为技术蓝图，
> 从 **GPU 算子层 → 推理系统层 → KV Cache/内存层 → MoE/调度层** 逐层构建可测量、可复现的工程能力。
> 硬件：RTX 4060 Laptop 8GB（本地）+ RTX 4090 24GB（按需租用）。

## 已完成（带实测数据）

| 交付物 | 关键数字 | 位置 |
|---|---|---|
| GPU Kernel 基线（PyTorch Vector Add，CUDA Event 计时） | **227.8 GB/s = 理论 256GB/s 峰值的 89%**（64M 元素，访存受限确认） | `experiments/gpu-kernel-pack/` |
| **Softmax 带宽扫描（2-D 行 softmax，L2→HBM 拐点）** | **L2 = 32 MiB**（device props）；**峰值 360 GB/s @ 12 MiB**；**候选过渡区 12–18 MiB**；**HBM 平台 217 GB/s（128–512 MiB）**；同 16 MiB 下 1-D 全局 softmax 仅 34.6 GB/s vs 2-D 360 GB/s（10×，算子形态决定测什么） | `experiments/gpu-kernel-pack/` |
| MiniMax-M4 技术报告精读注解 | 78 页 → **18 篇结构化注解 / 约 43 万字**（术语表 600+ 条、逐段解读 150+ 块、跨章关联分析） | `docs/m4-annotated/` |
| 论文级面试追问链题库 | **56 条三层追问链**（概念→机制→trade-off→改进方案），答案可回溯到注解章节 | `docs/interview/` |

> 硬件核对（device properties）：RTX 4060 Laptop · L2 32 MiB · 128-bit @ 8.001 GHz → 理论 **256 GB/s**；COPY 实测 **215.7 GB/s**（≈84%）= 经验 HBM 上限。有效带宽按逻辑流量 8 B/元素（读4+写4）计算，小尺寸超过 256 GB/s 是 L2 命中，不是物理带宽超理论。

## 进行中（D8+，4090 租卡实验）

- LLM Inference Performance Lab：vLLM 7B（INT8/INT4/FP16 量化矩阵、TTFT/TPOT/吞吐/P99、并发扫描、KV 容量模型 vs 实测）
- Attention 稀疏化与三级 KV Cache 层级（对标 M4 MSA2 / MFlashKV：MHA/GQA/MQA 曲线、Block Sparse + Indexer + Top-K、HBM/Host/SSD 模拟）
- MoE 路由与负载均衡（对标 EPLB / Real-Time Redundant Experts）
- RL Rollout/Training 调度模拟器（对标 Forge：角色热切换 / Checkpoint / 容错）

## 仓库结构

```text
docs/
  plan/                  执行计划（科技树 / 21 天逐日 / 项目卡 / GPU 策略 / 面试索引）
  m4-annotated/          MiniMax-M4 精读注解 18 篇 + images/
  interview/             论文深挖追问链题库（56 条）
experiments/
  gpu-kernel-pack/       实验代码 + 实测数据（results/raw） + 图表/汇总（results/） + D2 notebook
logs/                   每日任务与完成情况（D1 起）
```

## 方法论

1. 每个数字有原始日志（`results/raw` 不可修改）；
2. 每个优化有基线、变量、解释（不贴"更快的版本"了事）；
3. 核心实现先自己写，AI 辅助审查；
4. 明确区分：**论文原理 / 个人实验 / 生产经验** 三个口径。

## 每日完成情况

见 `logs/`（D1 起逐日追加，含卡点与解决记录）。
