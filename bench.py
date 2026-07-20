# bench.py
# 对比三个 softmax 的延迟 + 正确性:
#   1. PyTorch (torch.nn.functional.softmax)  -- 基准
#   2. naive_softmax.cu (朴素三遍 reduce)
#   3. online_softmax.cu (online 一遍,flash attention 基础)
#
# 用 ctypes 调用编译好的 .so,避免写 Python 扩展的麻烦。
#
# 用法: python bench.py
# 依赖: 先 make 编译出 naive_softmax.so / online_softmax.so

import ctypes
import time
import numpy as np
import torch
import torch.nn.functional as F

# ---------- 加载两个 kernel 的 .so ----------
def load_so(path):
    lib = ctypes.CDLL(path)
    # void xxx_softmax_cu(const float* x, float* y, int rows, int cols)
    fn = lib.naive_softmax_cu if "naive" in path else lib.online_softmax_cu
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    return fn

naive_fn = load_so("./naive_softmax.so")
online_fn = load_so("./online_softmax.so")

def bench_kernel(fn, x_torch, y_torch, warmup=5, iters=20):
    """对一个 kernel 做 warmup + 计时,返回平均毫秒。"""
    for _ in range(warmup):
        fn(x_torch.data_ptr(), y_torch.data_ptr(), *x_torch.shape)
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x_torch.data_ptr(), y_torch.data_ptr(), *x_torch.shape)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000  # ms

def bench_torch(x_torch, warmup=5, iters=20):
    for _ in range(warmup):
        F.softmax(x_torch, dim=1)
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = F.softmax(x_torch, dim=1)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000, y

def max_diff(a, b):
    return (a.float() - b.float()).abs().max().item()

def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch CUDA: {torch.version.cuda}\n")

    # 测不同 seq_len (cols) 下的延迟,看访存受限的曲线
    rows = 1024
    cols_list = [1024, 4096, 16384, 65536]

    header = f"{'cols':>8} | {'PyTorch(ms)':>12} | {'naive(ms)':>10} | {'online(ms)':>11} | {'naive/torch':>11} | {'online/torch':>13} | {'max_diff':>9}"
    print(header)
    print("-" * len(header))

    for cols in cols_list:
        # 随机输入(用较大的值,测数值稳定性)
        x = torch.randn(rows, cols, device="cuda") * 10
        y = torch.empty_like(x)

        # 正确性:对比 PyTorch
        y_torch = F.softmax(x, dim=1)
        naive_fn(x.data_ptr(), y.data_ptr(), rows, cols)
        torch.cuda.synchronize()
        d_naive = max_diff(y, y_torch)
        online_fn(x.data_ptr(), y.data_ptr(), rows, cols)
        torch.cuda.synchronize()
        d_online = max_diff(y, y_torch)

        # 性能
        t_torch, _ = bench_torch(x)
        t_naive = bench_kernel(naive_fn, x, y)
        t_online = bench_kernel(online_fn, x, y)

        print(f"{cols:>8} | {t_torch:>12.3f} | {t_naive:>10.3f} | {t_online:>11.3f} | "
              f"{t_naive/t_torch:>10.2f}x | {t_online/t_torch:>12.2f}x | "
              f"{max(d_naive,d_online):>8.2e}")

    print("\n说明:")
    print("  - naive/torch、online/torch: 你的 kernel 相对 PyTorch 的耗时倍数(<1 = 比它快)")
    print("  - softmax 是访存受限(memory bound),你的 kernel 想接近 PyTorch 的带宽利用率很难,")
    print("    但这正是要学的东西:用 nsight compute 看你的 kernel 带宽用了几成。")
    print("  - max_diff < 1e-4 算正确(精度来自 fp32 + expf 的舍入)。")

if __name__ == "__main__":
    main()
