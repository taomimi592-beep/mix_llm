# -*- coding: utf-8 -*-
"""D1 · PyTorch Vector Add 基线（CPU vs GPU，3 组规模）
运行：conda activate vllm2 && python pytorch_baseline.py
产出：results/raw/pytorch_baseline_<date>.csv + 控制台表格
"""
import os, sys, time, csv
import torch

sys.stdout.reconfigure(encoding="utf-8")
assert torch.cuda.is_available(), "CUDA 不可用——确认在 vllm2 环境运行"
dev = torch.device("cuda")

os.makedirs(r"results\raw", exist_ok=True)
date = time.strftime("%Y%m%d")
rows = []

def cuda_time_ms(fn, warmup=3, iters=20):
    """CUDA Event 计时：warmup 后重复 iters 次，返回 (均值ms, 中位数ms)"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return sum(times) / len(times), times[len(times) // 2]

def cpu_time_ms(fn, iters=5):
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]

print(f"device: {torch.cuda.get_device_name(0)}")
print(f"torch:  {torch.__version__} (cuda {torch.version.cuda})")
print(f"{'规模(N)':>12} {'CPU ms':>10} {'GPU ms':>10} {'GPU带宽 GB/s':>12}")
for n in (1 << 20, 1 << 24, 1 << 26):  # 1M / 16M / 64M float32
    a = torch.randn(n, device=dev)
    b = torch.randn(n, device=dev)
    c = torch.empty_like(a)

    g_ms, _ = cuda_time_ms(lambda: torch.add(a, b, out=c))
    a_cpu, b_cpu = a.cpu(), b.cpu()
    c_ms = cpu_time_ms(lambda: torch.add(a_cpu, b_cpu))

    bytes_moved = 3 * n * 4  # 读 a、b，写 c
    bw = bytes_moved / (g_ms / 1000) / 1e9
    rows.append([n, round(c_ms, 3), round(g_ms, 4), round(bw, 1)])
    print(f"{n:>12} {c_ms:>10.3f} {g_ms:>10.4f} {bw:>12.1f}")

    del a, b, c, a_cpu, b_cpu
    torch.cuda.empty_cache()

out = rf"results\raw\pytorch_baseline_{date}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["N", "cpu_ms_median", "gpu_ms_mean", "gpu_bw_GBps"])
    w.writerows(rows)
print("saved ->", out)
