# -*- coding: utf-8 -*-
"""Assemble mix_llm portfolio repo (docs + experiments + logs) and push to GitHub."""
import os, sys, shutil, glob, subprocess

sys.stdout.reconfigure(encoding="utf-8")
REPO = r"F:\mix_llm"
SHEETS_SRC = r"F:\408ocr_work\m4_annotated\out"
APPENDIX = r"F:\408ocr_work\m4_annotated\src"
IMGS = r"F:\408ocr_work\minimax_m4_mineru\images"
KPK = r"F:\m4-lab\gpu-kernel-pack"
PLAN = r"C:\Users\1\wails-blanks\library\library_u1\00aa-求职论文项目\10_M4工程主线"
QBANK = r"C:\Users\1\wails-blanks\library\library_u1\00aa-求职论文项目\04_面试\01_题库\M4论文深挖追问链.md"

README = """# mix_llm · AI Compute 求职作品集（进行中）

> 以 [MiniMax-M4](https://github.com/MiniMax-AI) 技术报告（Model-System-Hardware Co-design, 78 页）为技术蓝图，
> 从 **GPU 算子层 → 推理系统层 → KV Cache/内存层 → MoE/调度层** 逐层构建可测量、可复现的工程能力。
> 硬件：RTX 4060 Laptop 8GB（本地）+ RTX 4090 24GB（按需租用）。

## 已完成（带实测数据）

| 交付物 | 关键数字 | 位置 |
|---|---|---|
| GPU Kernel 基线（PyTorch Vector Add，CUDA Event 计时） | **227.8 GB/s = 理论 256GB/s 峰值的 89%**（64M 元素，访存受限确认） | `experiments/gpu-kernel-pack/` |
| Softmax 基线（fused softmax，4 组规模） | 小规模 **346.6 GB/s**（L2 cache 效应，32MB≈L2 容量）；大规模 **220.7 GB/s**（HBM 平台）；CPU/GPU 加速 9.6~20.2× | `experiments/gpu-kernel-pack/` |
| MiniMax-M4 技术报告精读注解 | 78 页 → **18 篇结构化注解 / 约 43 万字**（术语表 600+ 条、逐段解读 150+ 块、跨章关联分析） | `docs/m4-annotated/` |
| 论文级面试追问链题库 | **56 条三层追问链**（概念→机制→trade-off→改进方案），答案可回溯到注解章节 | `docs/interview/` |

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
  gpu-kernel-pack/       实验代码 + 实测数据 CSV（results/raw/）
logs/                   每日任务与完成情况（D1 起）
```

## 方法论

1. 每个数字有原始日志（`results/raw` 不可修改）；
2. 每个优化有基线、变量、解释（不贴"更快的版本"了事）；
3. 核心实现先自己写，AI 辅助审查；
4. 明确区分：**论文原理 / 个人实验 / 生产经验** 三个口径。

## 每日完成情况

见 `logs/`（D1 起逐日追加，含卡点与解决记录）。
"""

D1 = """# D1 · 2026-12-21（T0 环境+仓库）

## 目标
- [x] 建仓库（本地 git + 环境/版本记录）
- [x] PyTorch Vector Add 基线（CPU vs GPU × 3 规模，CUDA Event 计时）
- [x] 读精读版 01/02 章

## 完成情况
- 环境验证：vllm2（torch 2.11.0+cu126 / triton 3.6.0 / vllm 0.17.0）+ nvcc 12.6 匹配；pytorch_env 为 CPU 版弃用
- PyTorch Vector Add 实测：64M 元素 GPU 3.54ms、**带宽 227.8 GB/s = 理论 89%**（访存受限确认）；CSV 已归档
- 产出 `docs/env.md` 环境记录；Git 2 commits

## 卡点与解决
- 卡：cmd 里敲 PowerShell 语法报错；`conda run` GBK 输出崩溃 → 解决：直接用 env python 全路径 + cmd 语法

## 明天第一件事
- CUDA Vector Add 完整版（自写 kernel）+ Block Reduction
"""

D2 = """# D2 · 2026-12-22（D2 基线扩展 + 知识体系）

## 目标
- [x] Softmax 基线（GPU vs CPU × 4 组规模）
- [x] MiniMax-M4 精读注解体系完成
- [x] 论文级面试追问链题库完成
- [x] 求职计划与 M4 蓝图融合

## 完成情况
- Softmax 实测：4M 元素 346.6 GB/s（**L2 cache 效应**：32MB 数据 ≈ 4060 L2 容量，测得 L2 带宽而非 HBM）；32M+ 元素稳定 216~221 GB/s（HBM 平台，fused softmax 利用率 89~95%）；CPU/GPU 加速 9.6~20.2×
- MiniMax-M4 精读注解 18 篇定稿（约 43 万字，600+ 术语，逐段解读 150+ 块，跨章关联分析），GitHub 同步
- 论文深挖追问链 56 条（三层递进：概念→机制→trade-off→改进；每条带答案要点+高频错误回答）
- M4 蓝图驱动计划 v2 落地：六项目组合映射到 P1~P6 项目卡 + 21 天清单 + GPU 策略

## 卡点与解决
- 卡：MinerU 解析的假标题/阅读顺序错误 → 精读注解时逐个修复并记录

## 明天第一件事
- CUDA Vector Add 完整版（自写 kernel）→ Nsight 初用
"""

os.makedirs(REPO, exist_ok=True)
os.chdir(REPO)
os.makedirs("docs/plan", exist_ok=True)
os.makedirs("docs/interview", exist_ok=True)
os.makedirs("docs/m4-annotated/images", exist_ok=True)
os.makedirs("experiments/gpu-kernel-pack/results/raw", exist_ok=True)
os.makedirs("experiments/gpu-kernel-pack/docs", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# README + logs
open("README.md", "w", encoding="utf-8").write(README)
open("logs/D1.md", "w", encoding="utf-8").write(D1)
open("logs/D2.md", "w", encoding="utf-8").write(D2)

# 计划文档（7 份）
for f in glob.glob(os.path.join(PLAN, "*.md")):
    shutil.copyfile(f, os.path.join("docs/plan", os.path.basename(f)))
# 题库
shutil.copyfile(QBANK, "docs/interview/M4论文深挖追问链.md")
# 精读注解 18 篇（out 16 篇 + src 2 篇附录，引用为相对 images/）
for f in glob.glob(os.path.join(SHEETS_SRC, "*.md")):
    shutil.copyfile(f, os.path.join("docs/m4-annotated", os.path.basename(f)))
for f in ("16_references.md", "17_appendix.md"):
    shutil.copyfile(os.path.join(APPENDIX, f), os.path.join("docs/m4-annotated", f.replace("references", "参考文献").replace("appendix", "附录")))
n_img = 0
for p in glob.glob(os.path.join(IMGS, "*.jpg")):
    shutil.copyfile(p, os.path.join("docs/m4-annotated/images", os.path.basename(p)))
    n_img += 1
# 实验代码
for f in ("pytorch_baseline.py", "softmax_baseline.py", "README.md"):
    shutil.copyfile(os.path.join(KPK, f), os.path.join("experiments/gpu-kernel-pack", f))
shutil.copyfile(os.path.join(KPK, "docs", "env.md"), os.path.join("experiments/gpu-kernel-pack/docs", "env.md"))
for p in glob.glob(os.path.join(KPK, "results", "raw", "*.csv")):
    shutil.copyfile(p, os.path.join("experiments/gpu-kernel-pack/results/raw", os.path.basename(p)))

print("assembled: docs/plan", len(glob.glob("docs/plan/*.md")),
      "| m4-annotated", len(glob.glob("docs/m4-annotated/*.md")), "+ images", n_img,
      "| experiments csv", len(glob.glob("experiments/gpu-kernel-pack/results/raw/*.csv")))

# git add/commit/push
def git(*args):
    r = subprocess.run(["git"] + list(args), capture_output=True, text=True)
    if r.returncode != 0:
        print("git ERR:", r.stdout[-300:], r.stderr[-300:])
    return r.stdout

git("add", "-A")
out = git("commit", "-m", "D1-D2: portfolio snapshot - kernel/inference baselines (227.8GB/s, 346GB/s L2), M4 annotated edition (18 docs), interview chain bank (56), plan docs")
print(out[-400:])
out = git("push", "-u", "origin", "main")
print(out[-400:])
