# gpu-kernel-pack

D1-D14 的算子仓库：PyTorch baseline → CUDA C++ → Triton，三版本对照。

## 环境（已验证 2026-12-21）

| 项 | 值 |
|---|---|
| GPU | RTX 4060 Laptop 8GB（Ada, sm_89, 140W） |
| 驱动 | 572.83（CUDA 12.8 driver） |
| CUDA Toolkit | 12.6（nvcc V12.6.85） |
| conda env | **vllm2**（torch 2.11.0+cu126 / triton 3.6.0 / vllm 0.17.0） |
| 注意 | `pytorch_env` 是 CPU 版 torch，全程不用 |

## 快速开始（cmd 语法——你在 cmd.exe，不是 PowerShell）

```cmd
conda activate vllm2
python pytorch_baseline.py
nvcc -O2 -arch=sm_89 cuda\vector_add.cu -o vector_add.exe
vector_add.exe
```

## 目录

```text
pytorch_baseline.py   D1 已提供（跑通即有 baseline 数据）
common\timer.py       CUDA Event 计时框架（复用）
cuda\vector_add.cu    ★ D1 你自己写（第一个学习产物，不提供答案版）
results\raw\          原始数据
docs\env.md           环境记录
```

## D1 你的任务（唯一要自己写的）

`cuda\vector_add.cu`：
1. 分配三个 device 数组（cudaMalloc）或用 fixed size；
2. launch kernel：`vector_add<<<grid, block>>>(d_a, d_b, d_c, n)`，block 256 线程；
3. `cudaMemcpy` 结果回 host；
4. 与 PyTorch 的输出对比（最大绝对误差应 ~0）；
5. 用 CUDA Event 计时（参考 pytorch_baseline.py 的 cuda_time_ms 逻辑）。

提示：grid 大小 = `(n + block - 1) / block`；全局索引 `i = blockIdx.x * blockDim.x + threadIdx.x`；越界检查 `if (i < n)`。

## VRAM 注意

桌面应用会动态占 1~3GB（WDDM）。跑实验前可关掉 Chrome/Firefox/ChatGPT 等大户；本仓库 D1-D14 的实验都很小，正常情况无压力。


## D2 · Softmax L2→HBM 带宽扫描（2-D 行 softmax）

> 硬件实测：L2 = 32 MiB ｜ 128-bit @ 8.001 GHz → 理论 256 GB/s ｜ COPY 实测 215.7 GB/s（~84%）

- 算子：`torch.softmax(x, dim=-1)`，`x: (rows, 4096)`（行间并行，fused kernel；**不要用 1-D 全局 softmax**——它是归约/延迟型，16 MiB 只有 ~35 GB/s，会伪装成"带宽曲线"）
- 扫描：全局 2→512 MiB 输入（=0.5M→128M 元素，FP32）+ 拐点加密 10→56 MiB（步长 2 MiB）
- 结果：**峰值 360 GB/s @ 12 MiB**；18 MiB 处回落；**HBM 平台 215–223 GB/s**；数据驱动候选过渡带 **12–18 MiB**（输入 18 MiB 时读+写总占用 36 MiB > L2 32 MiB）
- 有效带宽 = `elements*8 / t`（逻辑流量：读 4B + 写 4B），不是物理 HBM 字节；小尺寸 >256 GB/s 是 L2 命中
- 边界：候选带由 midpoint 经验判定；同卡重复有波动（16 MiB 两次 274 vs 360 GB/s）；更硬验证需多次重复 + Nsight L2/DRAM 指标

文件：`results/softmax_bw_global.png`、`results/softmax_bw_knee.png`、`results/softmax_scan_combined.csv`、`results/softmax_knee_summary.txt`、`softmax_*_scan.csv`；notebook：`D2_行动指南.ipynb`
