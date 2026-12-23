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
