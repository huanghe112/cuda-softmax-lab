# CUDA Softmax Lab

手写 softmax 算子,三层递进,学 CUDA + AI Infra 基本功。

## 文件

| 文件 | 内容 |
|------|------|
| `naive_softmax.cu` | 朴素 softmax:每行一个 block,两遍 reduce(先 max 后 sum)。正确性优先。 |
| `online_softmax.cu` | Online softmax:一遍循环同时算 max+sum,**FlashAttention 的数学基础**。含教学版(串行)+ 工程版(分块并行)。 |
| `bench.py` | 对比 PyTorch / naive / online 三者的延迟 + 正确性。 |
| `Makefile` | 一键编译。 |

## 上手(在 GPU 实例终端里)

```bash
# 1. 先确认算力版本,决定 Makefile 里的 -arch
nvidia-smi --query-gpu=compute_cap --format=csv
#   若输出 8.9 -> Makefile 里 -arch=sm_89(Ada,40xx/50xx)
#   若输出 8.6 -> 改成 -arch=sm_86(Ampere,30xx/A10)
#   nGPU-32GB 多半是 8.9,默认 sm_89 应该就对

# 2. 编译 + 自测正确性
make test
# 期望: [naive] ... PASS ✓   [online] ... PASS ✓

# 3. 跑 benchmark(对比 PyTorch)
make bench
```

## 你会看到什么

`make bench` 输出类似:
```
    cols |  PyTorch(ms) |  naive(ms) | online(ms) | naive/torch | online/torch |  max_diff
    1024 |        0.012 |      0.045 |       0.048 |       3.75x |        4.00x |  1.2e-07
    ...
```

- `max_diff < 1e-4` = 你的 kernel 数值正确。
- `naive/torch` 几倍 = 你比 PyTorch 慢几倍。**第一次写,慢 3-10 倍很正常**,别灰心。
- softmax 是**访存受限**(memory bound):算的指令很少,时间全花在搬数据。PyTorch 的 kernel 把带宽吃满了,你很难追上--这就是要学的东西。

## 进阶:用 nsight compute 看"为什么慢"

这是学 CUDA 的灵魂。不 profile = 白写。

```bash
# 看你的 naive kernel 的带宽利用率(关键指标)
ncu --set roofline --kernel-name naive_softmax_kernel ./naive_softmax 1024 4096
# 重点关注: Memory Throughput(显存吞吐)占峰值几成?通常你的版本只有 10-30%,PyTorch 能到 80%+。

# 看 kernel 执行时间线
nsys profile -o naive ./naive_softmax 1024 4096
nsys stats naive.nsys-rep
```

`ncu` = nsight compute(细到单个 kernel 指标),`nsys` = nsight systems(粗到整个程序时间线)。实例里应该都装了(`nvcc` 在,nsight 通常一起带)。没有的话:`apt install -y nsight-compute` 或跳过。

## 学到了什么(对照 checkpoint)

- [ ] grid/block 线程层级、`<<<blocks, threads>>>` 怎么映射到数据
- [ ] shared memory + `__syncthreads()` 做 block 内 reduce
- [ ] 树形归约(warp shuffle 可进阶优化)
- [ ] 数值稳定(减 max 防 exp 溢出)
- [ ] **online 算法**:一遍循环融合 max+sum,跨线程合并要 rescale -> 通向 FlashAttention
- [ ] memory bound 直觉:profiler 显示带宽是瓶颈,不是算力
- [ ] fp16(进阶:把 `float` 改 `__half`,看精度还稳不稳)

## 下一步

1. 用 `ncu` 找你 kernel 的瓶颈,尝试优化(向量化读 `float4`、warp shuffle 替代 shared memory reduce)。
2. 把 `float` 改成 `__half`,跑 fp16 版,对比精度+速度。
3. 学完 softmax,下一个算子:**手写 GEMM**(shared memory tiling),或直接看 FlashAttention 源码(它就是 online softmax + tiling 的组合)。
