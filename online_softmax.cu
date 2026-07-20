// online_softmax.cu
// Online softmax:用一遍循环同时算 max 和 sum(朴素版要三遍)。
//
// 这就是 FlashAttention 的数学基础!
// 核心公式(遇到新元素 x 时):
//   new_max = max(old_max, x)
//   sum = sum * exp(old_max - new_max) + exp(x - new_max)   # 旧 sum 要 rescale
//
// 本文件先给"单线程串行"版(慢但最易懂),让你吃透算法;
// 再给"分块 + block 内 reduce"版(快),这才是工程实际写法。
//
// 编译: nvcc -O3 online_softmax.cu -o online_softmax

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <cfloat>

// ============================================================
// 版本 1:单线程串行 online softmax(教学版,一行一个线程)
// ============================================================
// 一个线程把整行从头扫一遍,边扫边更新 max 和 sum,最后写回。
// 慢,但算法一目了然——这就是 flash attention 内层循环的简化形态。
__global__ void online_softmax_serial_kernel(const float* __restrict__ x,
                                             float* __restrict__ y,
                                             int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;
    const float* xrow = x + (long)row * cols;
    float* yrow = y + (long)row * cols;

    float old_max = -INFINITY;
    float old_sum = 0.f;

    for (int i = 0; i < cols; ++i) {
        float xi = xrow[i];
        float new_max = fmaxf(old_max, xi);
        // 关键:旧 sum 里的每个 exp 都是基于 old_max 算的,max 变了要 rescale
        old_sum = old_sum * expf(old_max - new_max) + expf(xi - new_max);
        old_max = new_max;
    }

    // 第二遍:用最终的 max/sum 写回(这里为了正确性仍需再读一遍 x)
    // 注意:真正的 flash attention 会把 x 的 tile 缓存,避免这第二遍。
    float inv = 1.f / old_sum;
    for (int i = 0; i < cols; ++i) {
        yrow[i] = expf(xrow[i] - old_max) * inv;
    }
}

// ============================================================
// 版本 2:分块 online softmax(工程版,一个 block 处理一行)
// ============================================================
// 把一行切成多个 tile,每个线程处理一个 tile 做局部 online,
// 再 block 内 reduce 把所有 tile 的 (max, sum) 合并成全局 (max, sum)。
// reduce 时也要 rescale——这是 online 算法跨线程合并的关键。
//
// 合并两个局部结果 (m1,s1) 和 (m2,s2):
//   m = max(m1, m2)
//   s = s1 * exp(m1 - m) + s2 * exp(m2 - m)
//
// 这个合并形式让 online softmax 天然支持并行 reduce(朴素三遍式做不到)。
#define TILE 4
__global__ void online_softmax_tiled_kernel(const float* __restrict__ x,
                                            float* __restrict__ y,
                                            int cols) {
    int row = blockIdx.x;
    const float* xrow = x + (long)row * cols;
    float* yrow = y + (long)row * cols;

    int tid = threadIdx.x;
    int bd = blockDim.x;

    // 每个线程对自己负责的 TILE 个元素做局部 online
    float local_max = -INFINITY;
    float local_sum = 0.f;
    float local[TILE];
    #pragma unroll
    for (int i = 0; i < TILE; ++i) {
        int idx = tid + i * bd;
        if (idx < cols) {
            float xi = xrow[idx];
            float new_max = fmaxf(local_max, xi);
            local_sum = local_sum * expf(local_max - new_max) + expf(xi - new_max);
            local_max = new_max;
            local[i] = xi;  // 缓存,省第二遍访存
        }
    }

    // block 内 reduce:合并所有线程的 (max, sum),用两个 shared memory 数组
    __shared__ float smem_max[1024];
    __shared__ float smem_sum[1024];
    smem_max[tid] = local_max;
    smem_sum[tid] = local_sum;
    __syncthreads();

    for (int s = bd / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float m1 = smem_max[tid], m2 = smem_max[tid + s];
            float s1 = smem_sum[tid], s2 = smem_sum[tid + s];
            float m = fmaxf(m1, m2);
            smem_sum[tid] = s1 * expf(m1 - m) + s2 * expf(m2 - m);  // rescale 合并
            smem_max[tid] = m;
        }
        __syncthreads();
    }
    float row_max = smem_max[0];
    float row_sum = smem_sum[0];
    __syncthreads();

    // 写回:用缓存的 local 值 + 全局 max/sum(无需第二遍读 x)
    float inv = 1.f / row_sum;
    #pragma unroll
    for (int i = 0; i < TILE; ++i) {
        int idx = tid + i * bd;
        if (idx < cols) yrow[idx] = expf(local[i] - row_max) * inv;
    }
}

// ---------- host 包装 ----------
extern "C" void online_softmax_cu(const float* x, float* y, int rows, int cols) {
    int threads = (cols + TILE - 1) / TILE;
    if (threads > 1024) threads = 1024;
    threads = std::max(32, (threads / 32) * 32);
    online_softmax_tiled_kernel<<<rows, threads>>>(x, y, cols);
}

// ---------- 自测 ----------
int main(int argc, char** argv) {
    int rows = (argc > 1) ? atoi(argv[1]) : 1024;
    int cols = (argc > 2) ? atoi(argv[2]) : 4096;
    size_t n = (size_t)rows * cols;
    std::vector<float> hx(n), hy(n), href(n);
    srand(42);
    for (size_t i = 0; i < n; ++i) hx[i] = ((float)rand() / RAND_MAX - 0.5f) * 20.f;

    for (int r = 0; r < rows; ++r) {
        float mx = -INFINITY;
        for (int c = 0; c < cols; ++c) mx = fmaxf(mx, hx[r * cols + c]);
        float s = 0.f;
        for (int c = 0; c < cols; ++c) { href[r * cols + c] = expf(hx[r * cols + c] - mx); s += href[r * cols + c]; }
        for (int c = 0; c < cols; ++c) href[r * cols + c] /= s;
    }

    float *dx, *dy;
    cudaMalloc(&dx, n * sizeof(float)); cudaMalloc(&dy, n * sizeof(float));
    cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    online_softmax_cu(dx, dy, rows, cols);
    cudaDeviceSynchronize();
    cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);

    float max_diff = 0.f;
    for (size_t i = 0; i < n; ++i) max_diff = fmaxf(max_diff, fabsf(hy[i] - href[i]));
    printf("[online] rows=%d cols=%d  max_diff vs CPU = %.3e  %s\n",
           rows, cols, max_diff, max_diff < 1e-4 ? "PASS ✓" : "FAIL ✗");

    cudaFree(dx); cudaFree(dy);
    return 0;
}
