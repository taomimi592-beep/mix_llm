# -*- coding: utf-8 -*-
"""D2 · PyTorch Softmax 基线（GPU vs CPU，CUDA Event 计时）
运行：conda activate vllm2 && python softmax_baseline.py
softmax 沿最后一维。memory traffic = 读 x (4B) + 写 y (4B) = 8B/元素。
"""
import os, sys, time, csv
import torch

sys.stdout.reconfigure(encoding="utf-8")
assert torch.cuda.is_available(), "CUDA 不可用——确认在 vllm2 环境"
dev = torch.device("cuda")
torch.manual_seed(0)

os.makedirs(r"results\raw", exist_ok=True)
date = time.strftime("%Y%m%d")

def cuda_time_ms(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return sum(times) / len(times), times[len(times) // 2]

def cpu_time_ms(fn, iters=5):
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2]

print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
print(f"{'rows×dim':>16} {'CPU ms':>10} {'GPU ms':>10} {'GPU带宽 GB/s':>12} {'CPU/GPU 加速':>12}")

rows_out = []
SHAPES = [(1024, 4096), (8192, 4096), (32768, 4096), (4096, 16384)]
for rows, dim in SHAPES:
    x = torch.randn(rows, dim, device=dev)

    g_ms, _ = cuda_time_ms(lambda: torch.softmax(x, dim=-1))
    x_cpu = x.cpu()
    c_ms = cpu_time_ms(lambda: torch.softmax(x_cpu, dim=-1))

    elems = rows * dim
    traffic = elems * 8  # 读 4B + 写 4B
    bw = traffic / (g_ms / 1000) / 1e9
    speedup = c_ms / g_ms
    print(f"{str(rows)+'×'+str(dim):>16} {c_ms:>10.3f} {g_ms:>10.4f} {bw:>12.1f} {speedup:>11.1f}×")
    rows_out.append([f"{rows}x{dim}", round(c_ms, 3), round(g_ms, 4), round(bw, 1), round(speedup, 1)])

    del x, x_cpu
    torch.cuda.empty_cache()

out = rf"results\raw\softmax_baseline_{date}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["rowsxdim", "cpu_ms_median", "gpu_ms_mean", "gpu_bw_GBps", "cpu_gpu_speedup"])
    w.writerows(rows_out)
print("saved ->", out)
