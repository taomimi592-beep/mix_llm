# -*- coding: utf-8 -*-
"""Probe: empirical copy bandwidth, 1-D global softmax vs 2-D row softmax (same MiB)."""
import torch, sys
sys.stdout.reconfigure(encoding="utf-8")

def bench(fn, warmup=5, iters=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return sum(ts)/len(ts)

# 1) raw copy bandwidth at 256 MiB
for mib in (64, 128, 256):
    n = mib * 2**20 // 4
    x = torch.randn(n, device="cuda"); y = torch.empty_like(x)
    t = bench(lambda: y.copy_(x))
    bw = (2 * n * 4) / (t/1000) / 1e9
    print(f"copy {mib} MiB: {t:.3f} ms -> {bw:.1f} GB/s (traffic 2x)")
    del x, y; torch.cuda.empty_cache()

# 2) same 16 MiB: 1-D global softmax vs 2-D row softmax
n = 16 * 2**20 // 4       # 4M elements = 16 MiB
D = 4096
x1 = torch.randn(n, device="cuda")
t1 = bench(lambda: torch.softmax(x1, dim=-1))
print(f"1-D global softmax 16MiB: {t1:.3f} ms -> {n*8/(t1/1000)/1e9:.1f} GB/s (effective)")
del x1; torch.cuda.empty_cache()
x2 = torch.randn(n//D, D, device="cuda")
t2 = bench(lambda: torch.softmax(x2, dim=-1))
print(f"2-D row softmax 16MiB: {t2:.3f} ms -> {n*8/(t2/1000)/1e9:.1f} GB/s (effective)")
del x2; torch.cuda.empty_cache()

# 3) small vs large 2-D to see L2 effect
for mib in (4, 8, 16, 32, 64, 128, 256):
    nn = mib * 2**20 // 4
    x = torch.randn(nn//D, D, device="cuda")
    t = bench(lambda: torch.softmax(x, dim=-1))
    print(f"2-D softmax {mib:>4} MiB: {t:8.4f} ms -> {nn*8/(t/1000)/1e9:6.1f} GB/s")
    del x; torch.cuda.empty_cache()
