// 验证: ① 能否分配 22GB pinned+mapped host 内存 (ulimit -l 仅 8MB 的情况下) ② zero-copy 顺序/乱序 576B 行读带宽
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

void ck(cudaError_t r, const char* what) {
    if (r == cudaSuccess) return;
    fprintf(stderr, "❌ CUDA %s 失败: %s\n", what, cudaGetErrorString(r));
    _Exit(1);
}

double now_ms() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1e3; }
const size_t ROW = 576;

__global__ void k_seq_sum(const float* src, size_t n, float* out) { // 顺序 zero-copy 读
    float s = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += src[i];
    atomicAdd(out, s);
}

__global__ void k_gather(const char* base, const long* idx, int n_rows, char* dst) { // 每 block 搬一行 576B
    int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* s = (const float*)(base + idx[r] * ROW);
    float* d = (float*)(dst + (size_t)r * ROW);
    for (int i = threadIdx.x; i < ROW / 4; i += blockDim.x) d[i] = s[i];
}

int main(int argc, char** argv) {
    size_t gb = argc > 1 ? atol(argv[1]) : 22;
    size_t sz = gb << 30;
    ck(cudaSetDevice(0), "SetDevice");
    void* hp = nullptr;
    double t0 = now_ms();
    ck(cudaHostAlloc(&hp, sz, cudaHostAllocMapped), "cudaHostAlloc");
    double t1 = now_ms();
    fprintf(stderr, "✅ cudaHostAlloc %zuGB mapped 成功, 耗时 %.1fs (锁页速率 %.1fGB/s)\n", gb, (t1 - t0) / 1e3, sz / (t1 - t0) / 1e6);
    memset(hp, 1, sz); // 触碰全部页
    fprintf(stderr, "✅ 全量 memset 完成 (%.1fs)\n", (now_ms() - t1) / 1e3);
    void* dp = nullptr;
    ck(cudaHostGetDevicePointer(&dp, hp, 0), "HostGetDevicePointer");
    float* dsum = nullptr;
    ck(cudaMalloc(&dsum, 4), "Malloc dsum");
    // 顺序 zero-copy 读 4GB
    size_t n = (4UL << 30) / 4;
    k_seq_sum<<<2048, 256>>>((const float*)dp, n, dsum); // 预热
    ck(cudaDeviceSynchronize(), "sync 预热");
    t0 = now_ms();
    k_seq_sum<<<2048, 256>>>((const float*)dp, n, dsum);
    ck(cudaDeviceSynchronize(), "sync 顺序");
    fprintf(stderr, "ℹ️ zero-copy 顺序读 4GB: %.1f GB/s\n", n * 4 / (now_ms() - t0) / 1e6);
    // 乱序 gather: 78 层 x 2048 行 x 576B, 行号随机分布在整个 22GB
    int n_rows = 2048, n_layers = 78;
    size_t n_total_rows = sz / ROW;
    long* h_idx = (long*)malloc(n_layers * n_rows * sizeof(long));
    srand(123);
    for (int i = 0; i < n_layers * n_rows; i++) h_idx[i] = ((long)rand() * RAND_MAX + rand()) % n_total_rows;
    long* d_idx = nullptr;
    char* d_dst = nullptr;
    ck(cudaMalloc(&d_idx, n_layers * n_rows * sizeof(long)), "Malloc idx");
    ck(cudaMalloc(&d_dst, (size_t)n_rows * ROW), "Malloc dst");
    ck(cudaMemcpy(d_idx, h_idx, n_layers * n_rows * sizeof(long), cudaMemcpyHostToDevice), "idx h2d");
    k_gather<<<n_rows, 64>>>((const char*)dp, d_idx, n_rows, d_dst); // 预热
    ck(cudaDeviceSynchronize(), "sync gather 预热");
    t0 = now_ms();
    for (int l = 0; l < n_layers; l++) k_gather<<<n_rows, 64>>>((const char*)dp, d_idx + (size_t)l * n_rows, n_rows, d_dst);
    ck(cudaDeviceSynchronize(), "sync gather");
    double ms = now_ms() - t0;
    double bytes = (double)n_layers * n_rows * ROW;
    fprintf(stderr, "ℹ️ zero-copy 乱序 gather 78层x2048行x576B (%.0fMB): 总 %.2fms, 每层 %.0fµs, 有效 %.1f GB/s\n", bytes / 1e6, ms, ms * 1e3 / n_layers, bytes / ms / 1e6);
    fprintf(stderr, "✅ pin_zero_copy 完成\n");
    return 0;
}
