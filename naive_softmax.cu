// naive_softmax.cu
// 朴素 softmax:每行一个 block,block 内两遍 reduce(先求 max,再求 sum)。
// 正确性优先,性能其次。学 CUDA 的第一题:理解 grid/block、shared memory、__syncthreads、reduce。
//
// 编译: nvcc -O3 naive_softmax.cu -o naive_softmax
// 用法: ./naive_softmax  (自测正确性,对比 PyTorch 的 fp32 结果)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

// 每个线程处理的元素数(循环展开,减少线程数)
#define ELEMS_PER_THREAD 4

// 限制每个 block 最多 1024 线程
#define MAX_BLOCK_THREADS 1024

// ---------- kernel: 朴素行级 softmax ----------
// x: [rows, cols],行优先。每个 block 处理一行。
// 每个线程跨步(stride)处理整行:tid, tid+blockDim, tid+2*blockDim ... 直到行尾。
// 这样支持任意 cols(不再受 ELEMS_PER_THREAD 固定展开限制)。
__global__ void naive_softmax_kernel(const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int cols) {
    int row = blockIdx.x;
    const float* xrow = x + (long)row * cols;
    float* yrow = y + (long)row * cols;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    // ---- 第 1 遍:跨步遍历整行,求局部 max ----
    float local_max = -INFINITY;
    for (int idx = tid; idx < cols; idx += stride) {
        local_max = fmaxf(local_max, xrow[idx]);
    }

    // ---- block 内 reduce 求 max(shared memory + 树形归约)----
    __shared__ float smem[MAX_BLOCK_THREADS];
    smem[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    // ---- 第 2 遍:减 max、exp、求局部 sum ----
    float local_sum = 0.f;
    for (int idx = tid; idx < cols; idx += stride) {
        float e = expf(xrow[idx] - row_max);
        yrow[idx] = e;       // 先把 exp(x-max) 写回去,第 3 遍再除 sum
        local_sum += e;
    }

    // ---- block 内 reduce 求 sum ----
    smem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float row_sum = smem[0];
    __syncthreads();

    // ---- 第 3 遍:除以 sum ----
    float inv = 1.f / row_sum;
    for (int idx = tid; idx < cols; idx += stride) {
        yrow[idx] *= inv;
    }
}

// ---------- host 包装:供 bench.py 通过 ctypes 调用 ----------
extern "C" void naive_softmax_cu(const float* x, float* y, int rows, int cols) {
    // 固定 256 线程/block;kernel 内跨步循环覆盖整行,支持任意 cols。
    int threads = 256;
    int blocks = rows;
    naive_softmax_kernel<<<blocks, threads>>>(x, y, cols);
}

// ---------- 自测 main ----------
int main(int argc, char** argv) {
    int rows = (argc > 1) ? atoi(argv[1]) : 1024;
    int cols = (argc > 2) ? atoi(argv[2]) : 4096;

    size_t n = (size_t)rows * cols;
    std::vector<float> hx(n), hy(n), href(n);

    srand(42);
    for (size_t i = 0; i < n; ++i) hx[i] = ((float)rand() / RAND_MAX - 0.5f) * 20.f;

    // CPU 参考
    for (int r = 0; r < rows; ++r) {
        float mx = -INFINITY;
        for (int c = 0; c < cols; ++c) mx = fmaxf(mx, hx[r * cols + c]);
        float s = 0.f;
        for (int c = 0; c < cols; ++c) { href[r * cols + c] = expf(hx[r * cols + c] - mx); s += href[r * cols + c]; }
        for (int c = 0; c < cols; ++c) href[r * cols + c] /= s;
    }

    float *dx, *dy;
    cudaMalloc(&dx, n * sizeof(float));
    cudaMalloc(&dy, n * sizeof(float));
    cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    naive_softmax_cu(dx, dy, rows, cols);
    cudaDeviceSynchronize();
    cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);

    // 比对
    float max_diff = 0.f;
    for (size_t i = 0; i < n; ++i) max_diff = fmaxf(max_diff, fabsf(hy[i] - href[i]));
    printf("[naive] rows=%d cols=%d  max_diff vs CPU = %.3e  %s\n",
           rows, cols, max_diff, max_diff < 1e-4 ? "PASS ✓" : "FAIL ✗");

    cudaFree(dx); cudaFree(dy);
    return 0;
}
