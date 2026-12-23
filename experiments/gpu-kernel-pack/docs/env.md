# 环境记录（2026-12-21 验证）
- GPU: RTX 4060 Laptop 8GB（Ada, sm_89, 140W）
- 驱动: 572.83（CUDA 12.8 driver capability）
- CUDA Toolkit: 12.6（nvcc V12.6.85）
- 主力环境: conda env **vllm2**
  - torch 2.11.0+cu126（CUDA available True）
  - triton 3.6.0
  - vllm 0.17.0
- 弃用: conda env pytorch_env（torch 2.2.2 CPU 版，cuda None）
- 已知现象: 桌面应用（浏览器/ChatGPT/微信等）经 WDDM 动态占 1–3GB 显存；跑推理实验前关闭大户
