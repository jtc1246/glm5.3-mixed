// GLM-5.3 CUDA kernel (里程碑1: 正确性优先, 单 token decode), 只编译 device 代码, host 用 driver API 按名字加载
#include <cstdint>
#include <cuda_fp16.h>

namespace {

constexpr float THETA = 8e6f;
constexpr int N_HEAD = 64, QK_NOPE = 192, ROPE = 64, QK_HD = 256, V_HD = 256, KV_LORA = 512, KV_DIM = 576, KVB_ROW = 448; // kv_b 每头 448 行 (192 k_nope + 256 v)
constexpr uint64_t EXP_P = 6291456, EXP_S = 196608; // 驻留专家槽内布局 (与 glm.cpp 一致): [gate_p|up_p|down_p|gate_s|up_s|down_s]

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { // bf16 -> f32
    uint32_t u = (uint32_t)b << 16;
    return *(float*)&u;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int NTHR> __device__ __forceinline__ float block_sum(float v, float* red) { // red: smem [NTHR/32]
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
#pragma unroll
    for (int i = 0; i < NTHR / 32; i++) s += red[i];
    __syncthreads();
    return s;
}

__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }

__device__ __forceinline__ void b4h(uint32_t v, half2 off, half2* w) { // v 的 4 字节小整数拼成 half 1024+b 再减 off, 精确整数 (qwen_cuda 同款)
    uint32_t lo = __byte_perm(v, 0x64646464u, 0x5140), hi = __byte_perm(v, 0x64646464u, 0x5342);
    w[0] = __hsub2(*(half2*)&lo, off);
    w[1] = __hsub2(*(half2*)&hi, off);
}

__device__ __forceinline__ void scale_min_k4_bl(uint4 hd, int j, float& d1, float& m1) { // 无分支 scale/min: hd = 超块前 16B, 字节并行解 6bit 再选
    uint32_t s = j < 4 ? hd.y & 0x3F3F3F3Fu : (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u);
    uint32_t m = j < 4 ? hd.z & 0x3F3F3F3Fu : ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u);
    int b = (j & 3) * 8;
    d1 = __half2float(__ushort_as_half((uint16_t)hd.x)) * (float)((s >> b) & 0xFF);
    m1 = __half2float(__ushort_as_half((uint16_t)(hd.x >> 16))) * (float)((m >> b) & 0xFF);
}

__device__ __forceinline__ const uint8_t* q8_grp(const uint8_t* row, int sb) { return row + (size_t)sb * 272; } // Q8_0 重排后布局 (k_repack_q8): 每 8 块一组 272B

// qwen 系 decode gemv 行内积: 每 lane 一个 32 元素子块, 每轮 4 个超块; fp16 内积 (量化整数 half 精确),
// q4_K 把 scale/min 提出子块: d1·Σ(q·x) − m1·Σx, 每 4 项转 f32 防溢出; q8_0 是 w=q·d 再乘 x, 每 8 个乘积 half 累加后转 f32。要求 k % 1024 == 0
template <bool Q8> __device__ __forceinline__ float gemv2_row(const uint8_t* wr, int k, const __half* x, int sb0, int sb1) { // 处理超块 [sb0, sb1)
    int lane = threadIdx.x & 31, j = lane & 7;
    (void)k;
    float acc = 0;
#pragma unroll 2
    for (int sb = sb0 + (lane >> 3); sb < sb1; sb += 4) {
        half2 w[16];
        float d1 = 0, m1 = 0;
        if constexpr (Q8) {
            const uint8_t* b = q8_grp(wr, sb);
            half2 d = __half2half2(__ushort_as_half(ld16(b + 256 + j * 2)));
            uint4 qa = *(const uint4*)(b + j * 16), qb = *(const uint4*)(b + 128 + j * 16);
            uint32_t qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            const half2 off = __float2half2_rn(1152.0f); // int8 异或 0x80 后是 q+128
#pragma unroll
            for (int i = 0; i < 8; i++) {
                b4h(qv[i] ^ 0x80808080u, off, w + 2 * i);
                w[2 * i] = __hmul2(w[2 * i], d), w[2 * i + 1] = __hmul2(w[2 * i + 1], d);
            }
        } else {
            const uint8_t* b = wr + (size_t)sb * 144;
            uint4 hd = *(const uint4*)b;
            scale_min_k4_bl(hd, j, d1, m1);
            const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1)); // 子块 2g/2g+1 共用 32B: 低/高 4 位
            uint4 qa = qp[0], qb = qp[1];
            uint32_t qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            int sh = (j & 1) * 4;
            const half2 off = __float2half2_rn(1024.0f);
#pragma unroll
            for (int i = 0; i < 8; i++) b4h((qv[i] >> sh) & 0x0F0F0F0Fu, off, w + 2 * i);
        }
        const uint4* xa = (const uint4*)(x + sb * 256 + j * 32);
        half2 xv[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 v = xa[i];
            xv[4 * i] = *(half2*)&v.x, xv[4 * i + 1] = *(half2*)&v.y, xv[4 * i + 2] = *(half2*)&v.z, xv[4 * i + 3] = *(half2*)&v.w;
        }
        float ps[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            half2 s2 = __hmul2(w[4 * c], xv[4 * c]);
            s2 = __hfma2(w[4 * c + 1], xv[4 * c + 1], s2);
            s2 = __hfma2(w[4 * c + 2], xv[4 * c + 2], s2);
            s2 = __hfma2(w[4 * c + 3], xv[4 * c + 3], s2);
            if constexpr (Q8) ps[c] = __half2float(__hadd(__low2half(s2), __high2half(s2)));
            else ps[c] = __low2float(s2) + __high2float(s2);
        }
        if constexpr (Q8) {
            acc += (ps[0] + ps[1]) + (ps[2] + ps[3]);
        } else {
            half2 sx = __hadd2(xv[0], xv[1]);
#pragma unroll
            for (int i = 2; i < 16; i++) sx = __hadd2(sx, xv[i]);
            acc += d1 * ((ps[0] + ps[1]) + (ps[2] + ps[3])) - m1 * (__low2float(sx) + __high2float(sx));
        }
    }
    return warp_sum(acc);
}

// ggml BlockQ4K: d(fp16) dmin(fp16) scales[12] qs[128]; 256 值/超块
__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, float& d6, float& m6) {
    if (j < 4) {
        d6 = q[j] & 63;
        m6 = q[j + 4] & 63;
        return;
    }
    d6 = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m6 = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}

__device__ __forceinline__ float q4k_row_dot(const uint8_t* r, int k, const __half* x, int lane) { // 一行与 x 的点积 (warp 32 lane 分摊)
    float acc = 0;
    for (int sb = 0; sb < k / 256; sb++) {
        const uint8_t* blk = r + sb * 144;
        float d = h2f(*(const uint16_t*)blk), dmin = h2f(*(const uint16_t*)(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        for (int t = lane; t < 256; t += 32) {
            int c = t >> 6, b = t & 31, hi = (t >> 5) & 1;
            int q = (qs[c * 32 + b] >> (4 * hi)) & 0xF;
            float d6, m6;
            scale_min_k4(sc, t >> 5, d6, m6);
            acc += (d * d6 * q - dmin * m6) * __half2float(x[sb * 256 + t]);
        }
    }
    return warp_sum(acc);
}

extern "C" {

// y[n] f32 = W(q4_K) @ x f16; 每 warp 一行
__global__ void __launch_bounds__(128) k_gemv_q4k(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const uint8_t* r = W + (uint64_t)row * rb;
    int j = lane >> 2, e0 = (lane & 3) * 8; // 每 lane 固定子块 j 的 8 个元素, scale 每超块只解一次
    int t0 = j * 32 + e0, c = t0 >> 6, hi = (t0 >> 5) & 1;
    int qoff = 16 + c * 32 + (t0 & 31);
    float acc = 0;
    for (int sb = 0; sb < k / 256; sb++) {
        const uint8_t* blk = r + sb * 144;
        float d = h2f(*(const uint16_t*)blk), dmin = h2f(*(const uint16_t*)(blk + 2));
        float d6, m6;
        scale_min_k4(blk + 4, j, d6, m6);
        uint64_t qv = *(const uint64_t*)(blk + qoff) >> (4 * hi);
        const uint4 xv4 = *(const uint4*)(x + sb * 256 + t0);
        const uint32_t xw[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
        float part = 0, xs = 0; // Σ(d*d6*q - dmin*m6)*x = d*d6*Σqx - dmin*m6*Σx
#pragma unroll
        for (int p = 0; p < 4; p++) {
            float2 xf = __half22float2(*(const half2*)&xw[p]);
            part += (float)(int)((qv >> (16 * p)) & 0xF) * xf.x + (float)(int)((qv >> (16 * p + 8)) & 0xF) * xf.y;
            xs += xf.x + xf.y;
        }
        acc += d * d6 * part - dmin * m6 * xs;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}


// qwen 系 gemv: block 64 = 2 warp 各一行, 寄存器上限让全部 block 一波驻留
__global__ void __launch_bounds__(64, 18) k_gemv2_q4k(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = gemv2_row<false>(W + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}

__global__ void __launch_bounds__(64, 18) k_gemv2_q8(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = gemv2_row<true>(W + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}

// GLU 融合 (照搬 qwen k_gemv_glu 思路): 同输入的 gate/up 两个 q4_K gemv + silu 乘, 直接输出 h f16, 省两次 launch 与 g/u 的 GM 往返
__global__ void __launch_bounds__(64, 18) k_gemv2_glu(const uint8_t* Wg, const uint8_t* Wu, uint64_t rb, int k, int n, const __half* x, __half* h) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float g = gemv2_row<false>(Wg + (size_t)row * rb, k, x, 0, k / 256);
    float u = gemv2_row<false>(Wu + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) h[row] = __float2half(g / (1.0f + expf(-g)) * u);
}

// split-k 版 (小 n 矩阵 block 不足以填满 SM 时): block 128 = 4 warp 对同一行按 k 切 4 段, smem 定序合并; 要求超块数是 4 的倍数
__global__ void __launch_bounds__(128, 9) k_gemv2_q4k_sk(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    __shared__ float red[4];
    int row = blockIdx.x, wp = threadIdx.x >> 5, c = k / 1024;
    if (row >= n) return;
    float acc = gemv2_row<false>(W + (size_t)row * rb, k, x, wp * c, (wp + 1) * c);
    if ((threadIdx.x & 31) == 0) red[wp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (red[0] + red[1]) + (red[2] + red[3]);
}

// split-k + 两个同输入矩阵行拼接 (q_a + kv_a)
__global__ void __launch_bounds__(128, 9) k_gemv2_q4k_sk2(const uint8_t* W1, uint64_t rb1, int n1, float* y1, const uint8_t* W2, uint64_t rb2, int n2, float* y2, int k, const __half* x) {
    __shared__ float red[4];
    int row = blockIdx.x, wp = threadIdx.x >> 5, c = k / 1024;
    if (row >= n1 + n2) return;
    const uint8_t* wr = row < n1 ? W1 + (size_t)row * rb1 : W2 + (size_t)(row - n1) * rb2;
    float acc = gemv2_row<false>(wr, k, x, wp * c, (wp + 1) * c);
    if ((threadIdx.x & 31) == 0) red[wp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) (row < n1 ? y1[row] : y2[row - n1]) = (red[0] + red[1]) + (red[2] + red[3]);
}

// 两个同输入 q4_K 矩阵一次 launch (q_a + kv_a, 行拼接), 小矩阵合并摊发射/提占用
__global__ void __launch_bounds__(64, 18) k_gemv2_q4k2(const uint8_t* W1, uint64_t rb1, int n1, float* y1, const uint8_t* W2, uint64_t rb2, int n2, float* y2, int k, const __half* x) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    const uint8_t* wr = row < n1 ? W1 + (size_t)row * rb1 : W2 + (size_t)(row - n1) * rb2;
    if (row >= n1 + n2) return;
    float acc = gemv2_row<false>(wr, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) (row < n1 ? y1[row] : y2[row - n1]) = acc;
}

// Q8_0 行内原地重排成 272B 组布局 (q8_grp 读取用), 加载时一次; grid 行数, 动态 smem = 行字节数 (qwen k_repack 的 q8_0 分支)
__global__ void __launch_bounds__(256) k_repack_q8(uint8_t* W, uint64_t rb) {
    extern __shared__ uint8_t old[];
    uint8_t* row = W + (size_t)blockIdx.x * rb;
    for (int p = threadIdx.x; p < (int)rb; p += 256) old[p] = row[p];
    __syncthreads();
    for (int p = threadIdx.x; p < (int)rb; p += 256) {
        int g = p / 272, r = p % 272;
        int src = r < 256 ? (g * 8 + (r & 127) / 16) * 34 + 2 + (r / 128) * 16 + (r & 15) : (g * 8 + (r - 256) / 2) * 34 + (r & 1);
        row[p] = old[src];
    }
}

// q4_K 整块 dequant 到 f16 (用于 kv_b 常驻): out[n][k]
__global__ void __launch_bounds__(128) k_dq_q4k_f16(const uint8_t* W, uint64_t rb, int k, int n, __half* out) {
    int row = blockIdx.x;
    if (row >= n) return;
    const uint8_t* r = W + (uint64_t)row * rb;
    for (int sb = 0; sb < k / 256; sb++) {
        const uint8_t* blk = r + sb * 144;
        float d = h2f(*(const uint16_t*)blk), dmin = h2f(*(const uint16_t*)(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        for (int t = threadIdx.x; t < 256; t += 128) {
            int c = t >> 6, b = t & 31, hi = (t >> 5) & 1;
            int q = (qs[c * 32 + b] >> (4 * hi)) & 0xF;
            float d6, m6;
            scale_min_k4(sc, t >> 5, d6, m6);
            out[(uint64_t)row * k + sb * 256 + t] = __float2half(d * d6 * q - dmin * m6);
        }
    }
}

// y[n] f32 = W(f16 [n][k]) @ x f16
__global__ void __launch_bounds__(128) k_gemv_f16(const __half* W, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const __half* r = W + (uint64_t)row * k;
    float acc = 0;
    for (int i = lane; i < k; i += 32) acc += __half2float(r[i]) * __half2float(x[i]);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// lm_head 加载时量化成 ggml Q8_0 (34B 块: fp16 d + 32 int8), 语义同 quantize_row_q8_0_ref (f32 d 量化, fp16 d 存储); 每 warp 一块
__global__ void __launch_bounds__(128) k_quant_q8_0(const __half* w, uint8_t* out) {
    uint64_t g = (uint64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    float v = __half2float(w[g * 32 + lane]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float d = a / 127.0f;
    float id = d ? 1.0f / d : 0.0f;
    uint8_t* blk = out + g * 34;
    if (lane == 0) *(__half*)blk = __float2half(d);
    blk[2 + lane] = (uint8_t)(int8_t)roundf(v * id);
}

// y[n] f32 = W(Q8_0 [n][k/32 块]) @ x f16 (lm_head); 每 warp 一行, 每迭代一块 (lane 对应块内元素)
__global__ void __launch_bounds__(128) k_gemv_q8_0(const uint8_t* W, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const uint8_t* r = W + (uint64_t)row * (k / 32) * 34;
    float acc = 0;
    for (int b = 0; b < k / 32; b++) {
        const uint8_t* blk = r + b * 34;
        acc += __half2float(*(const __half*)blk) * (float)(int)(int8_t)blk[2 + lane] * __half2float(x[b * 32 + lane]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// y[n] f32 = W(f32 [n][k]) @ x f16 (router, f32 权重)
__global__ void __launch_bounds__(128) k_gemv_f32w(const float* W, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* r = W + (uint64_t)row * k;
    float acc = 0;
    for (int i = lane; i < k; i += 32) acc += r[i] * __half2float(x[i]);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// int4 g128 对称 (nibble=q+8): y[row] = (acc_flag ? y[row] : 0) + wgt * (W @ x)
__global__ void __launch_bounds__(128) k_gemv_i4(const uint32_t* P, const uint16_t* S, int k, int n, const __half* x, float* y, float wgt, int acc_flag) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const uint32_t* p = P + (uint64_t)row * (k / 8);
    const uint16_t* s = S + (uint64_t)row * (k / 128);
    float acc = 0;
    for (int w = lane; w < k / 8; w += 32) {
        uint32_t v = p[w];
        float sc = bf2f(s[w >> 4]);
        float part = 0;
#pragma unroll
        for (int e = 0; e < 8; e++) part += (float)((int)((v >> (4 * e)) & 0xF) - 8) * __half2float(x[w * 8 + e]);
        acc += part * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = (acc_flag ? y[row] : 0.0f) + wgt * acc;
}

// x[n] f32 += a + red (均可空, red 为映射 pinned 的 NPU 归约零拷贝读), y[n] f16 = rmsnorm(x) * w(f32); mirror 非空时把 y 的 f32 值直写映射 pinned (NPU 广播用); 单 block
__global__ void __launch_bounds__(1024) k_add_norm(float* x, const float* a, const float* red, const float* w, __half* y, float* mirror, int n, float eps) {
    __shared__ float rsm[32];
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) {
        float v = x[i] + (a ? a[i] : 0.0f) + (red ? red[i] : 0.0f);
        if (a || red) x[i] = v;
        ss += v * v;
    }
    ss = block_sum<1024>(ss, rsm);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) {
        __half h = __float2half(x[i] * inv * w[i]);
        y[i] = h;
        if (mirror) mirror[i] = __half2float(h);
    }
}

// y[n] f16 = rmsnorm(x f32) * w, 不改 x (q_a / kv_a 子空间 norm, eps 1e-6)
__global__ void __launch_bounds__(1024) k_norm_only(const float* x, const float* w, __half* y, int n, float eps) {
    __shared__ float red[32];
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) ss += x[i] * x[i];
    ss = block_sum<1024>(ss, red);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
}

__global__ void k_embed(const __half* E, const int* tokp, float* x, int n) { // token 设备常驻 (graph 可重放)
    int token = *tokp;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __half2float(E[(uint64_t)token * n + i]);
}

// GPU 侧 doorbell (graph 内的 host 汇合点): 自旋等映射 pinned 的 flag >= *base + off
__global__ void k_spin_ge(const int* flag, const int* base, int off) {
    int target = *base + off;
    while (*(volatile const int*)flag < target) __nanosleep(1000);
}

// 写 flag = *base + off (graph 可重放的尾字, base 设备常驻)
__global__ void k_flag_dev(int* dst, const int* base, int off) {
    __threadfence_system();
    *(volatile int*)dst = *base + off;
}


// per-128 组对称 int8 量化 (与 NPU k_qx8 逐位一致): amax 钳 1e-30, sx=amax/127, q=RINT(x*(127/amax)); 每 block 一组
__global__ void __launch_bounds__(128) k_quant8(const __half* x, int8_t* q, float* sx, int k) {
    int g = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[4];
    float v = __half2float(x[g * 128 + tid]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) red[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    amax = fmaxf(amax, 1e-30f);
    if (tid == 0) sx[g] = amax / 127.0f;
    q[g * 128 + tid] = (int8_t)__float2int_rn(v * (127.0f / amax));
}

__device__ __forceinline__ float fp16c(uint16_t b) { // bf16 scale -> f32 -> fp16(RNE, 次正规钳0) -> f32, 与 repack f2h 语义一致
    float f = bf2f(b);
    __half h = __float2half(f);
    uint16_t u = __half_as_ushort(h);
    if ((u & 0x7C00) == 0) return 0.0f;
    return __half2float(h);
}

// w4a8 行内积: Σ_g fp16c(s_w[g]) * sx[g] * Σ_i (nib-8)*qx; 整 warp 参与, 半 warp 处理一组 (16 个 u32), 返回值 lane0 有效
__device__ __forceinline__ float w4a8_row_dot(const uint32_t* P, const uint16_t* S, const int8_t* qx, const float* sx, int k, int row) {
    int lane = threadIdx.x & 31, half_id = lane >> 4, hl = lane & 15;
    const uint32_t* p = P + (uint64_t)row * (k / 8);
    const uint16_t* s = S + (uint64_t)row * (k / 128);
    const int* qx4 = (const int*)qx;
    float acc = 0;
    for (int g = half_id; g < k / 128; g += 2) { // 半 warp 一组: 16 lane x 1 u32 (8 值)
        uint32_t w = p[g * 16 + hl];
        uint32_t wl = w & 0xFFFFu, wh = w >> 16; // nibble i 对应 x[8w+i]: 低 4 个 nibble 展开成 int8x4
        uint32_t a = (wl & 0xFu) | ((wl & 0xF0u) << 4) | ((wl & 0xF00u) << 8) | ((wl & 0xF000u) << 12);
        uint32_t b = (wh & 0xFu) | ((wh & 0xF0u) << 4) | ((wh & 0xF00u) << 8) | ((wh & 0xF000u) << 12);
        int ig = __dp4a((int)__vsub4(a, 0x08080808u), qx4[(g * 16 + hl) * 2], 0);
        ig = __dp4a((int)__vsub4(b, 0x08080808u), qx4[(g * 16 + hl) * 2 + 1], ig);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ig += __shfl_down_sync(0xffffffffu, ig, o, 16);
        if (hl == 0) acc += (float)ig * fp16c(s[g]) * sx[g];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

__global__ void __launch_bounds__(128) k_gemv_w4a8(const uint32_t* P, const uint16_t* S, const int8_t* qx, const float* sx, int k, int n, float* y, float wgt, int acc_flag) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = w4a8_row_dot(P, S, qx, sx, k, row);
    if ((threadIdx.x & 31) == 0) y[row] = (acc_flag ? y[row] : 0.0f) + wgt * acc;
}

// ---- GPU 驻留专家查表 kernel 组 (graph 固定节点, 命中数/指针从映射 pinned 表读, 零命中早退) ----
// 表布局 (每层 128B): [cnt i32][pad i32][槽内字节偏移 i64 x8][路由权重 f32 x8]
__global__ void __launch_bounds__(128) k_res_gu(const uint8_t* res, const uint8_t* tab, const int8_t* qx, const float* sx, int k, float* g8, float* u8) {
    int cnt = *(const int*)tab;
    if (!cnt) return;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const long long* off = (const long long*)(tab + 8);
    for (int i = 0; i < cnt; i++) {
        const uint8_t* ep = res + off[i];
        float g = w4a8_row_dot((const uint32_t*)ep, (const uint16_t*)(ep + 3 * EXP_P), qx, sx, k, row);
        float u = w4a8_row_dot((const uint32_t*)(ep + EXP_P), (const uint16_t*)(ep + 3 * EXP_P + EXP_S), qx, sx, k, row);
        if ((threadIdx.x & 31) == 0) { g8[i * 2048 + row] = g; u8[i * 2048 + row] = u; }
    }
}

// silu+mul 过 f16 + per-128 int8 量化 (与 k_silu_mul + k_quant8 逐位一致); grid (16, 8), blockIdx.y = 命中槽
__global__ void __launch_bounds__(128) k_res_siluq(const uint8_t* tab, const float* g8, const float* u8, int8_t* h8, float* hs) {
    int i = blockIdx.y;
    if (i >= *(const int*)tab) return;
    int g = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[4];
    float gv = g8[i * 2048 + g * 128 + tid];
    float v = __half2float(__float2half(gv / (1.0f + expf(-gv)) * u8[i * 2048 + g * 128 + tid]));
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) red[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    amax = fmaxf(amax, 1e-30f);
    if (tid == 0) hs[i * 16 + g] = amax / 127.0f;
    h8[i * 2048 + g * 128 + tid] = (int8_t)__float2int_rn(v * (127.0f / amax));
}

__global__ void __launch_bounds__(128) k_res_down(const uint8_t* res, const uint8_t* tab, const int8_t* h8, const float* hs, float* y) {
    int cnt = *(const int*)tab;
    if (!cnt) return;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const long long* off = (const long long*)(tab + 8);
    const float* w = (const float*)(tab + 72);
    float acc = 0;
    for (int i = 0; i < cnt; i++) {
        const uint8_t* ep = res + off[i];
        acc += w[i] * w4a8_row_dot((const uint32_t*)(ep + 2 * EXP_P), (const uint16_t*)(ep + 3 * EXP_P + 2 * EXP_S), h8 + i * 2048, hs + i * 16, 2048, row);
    }
    if ((threadIdx.x & 31) == 0) y[row] += acc;
}

__global__ void k_copyf(float* dst, const float* src, int n) { // 设备 -> 映射 pinned 合并写 (替代同步 d2h)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void k_flag(int* dst, int seq) { // 流序尾字: 前序 kernel 完成后写 seq 到映射 pinned
    __threadfence_system();
    *(volatile int*)dst = seq;
}

__global__ void k_add(float* x, const float* a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += a[i];
}

__global__ void k_silu_mul(const float* g, const float* u, __half* h, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gv = g[i];
        h[i] = __float2half(gv / (1.0f + expf(-gv)) * u[i]);
    }
}

// rope + kv 子空间 norm 融合 (qwen k_qk_rope 同款思路), 一次 launch 完成 cache 行写入; grid 18 x 128:
// block 0..15 每块 4 头 q rope (interleave 读入, 去交织写出, 与官方 bit 一致); block 16 warp0: kva rope 段; block 17: kva[0..512] rmsnorm -> cache_row
__global__ void __launch_bounds__(128) k_rope_kv(float* q, const float* kva, const float* w, __half* cache_l, const int* posp, float eps) {
    int b = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int pos = *posp;
    __half* cache_row = cache_l + (size_t)pos * KV_DIM; // pos 设备常驻, 缓存行指针在核内算
    if (b < 16) {
        int h = b * 4 + wp;
        float inv = powf(THETA, -2.0f * lane / ROPE);
        float c = cosf(pos * inv), s = sinf(pos * inv);
        float* r = q + h * QK_HD + QK_NOPE;
        float x0 = r[2 * lane], x1 = r[2 * lane + 1];
        __syncwarp();
        r[lane] = x0 * c - x1 * s;
        r[lane + 32] = x1 * c + x0 * s;
        return;
    }
    if (b == 16) {
        if (wp) return;
        float inv = powf(THETA, -2.0f * lane / ROPE);
        float c = cosf(pos * inv), s = sinf(pos * inv);
        float x0 = kva[KV_LORA + 2 * lane], x1 = kva[KV_LORA + 2 * lane + 1];
        cache_row[KV_LORA + lane] = __float2half(x0 * c - x1 * s);
        cache_row[KV_LORA + lane + 32] = __float2half(x1 * c + x0 * s);
        return;
    }
    __shared__ float red[32]; // b == 17: rmsnorm(kva[0..512]) * w
    float ss = 0;
    for (int i = threadIdx.x; i < KV_LORA; i += 128) ss += kva[i] * kva[i];
    ss = block_sum<128>(ss, red);
    float inv = rsqrtf(ss / KV_LORA + eps);
    for (int i = threadIdx.x; i < KV_LORA; i += 128) cache_row[i] = __float2half(kva[i] * inv * w[i]);
}

// kv_b 的 k 部分 (每头前 192 行) 加载时解码+转置成 f16 [h][512][192] (q_latent 行主序读); 磁盘仍 q4_K 不动
__global__ void __launch_bounds__(128) k_dq_kvb_t(const uint8_t* kvb, uint64_t rb, __half* out) {
    int h = blockIdx.y, j = blockIdx.x;
    int t = j & 255, c = t >> 6, b = t & 31, hi = (t >> 5) & 1;
    for (int i = threadIdx.x; i < QK_NOPE; i += 128) {
        const uint8_t* blk = kvb + ((uint64_t)h * KVB_ROW + i) * rb + (j >> 8) * 144;
        float d = h2f(*(const uint16_t*)blk), dmin = h2f(*(const uint16_t*)(blk + 2));
        float d6, m6;
        scale_min_k4(blk + 4, t >> 5, d6, m6);
        int qv = (blk[16 + c * 32 + b] >> (4 * hi)) & 0xF;
        out[((uint64_t)h * KV_LORA + j) * QK_NOPE + i] = __float2half(d * d6 * qv - dmin * m6);
    }
}

// q_comb[h][576] = [ W_uk[h]^T @ q_nope[h] (512) | q_rope[h] (64) ]; wt = 转置 f16 [h][512][192], k=192 行太短, 半 warp 一行 + half2 载入
__global__ void __launch_bounds__(128) k_q_latent(const __half* wt, const float* q, float* q_comb) {
    int gr = blockIdx.x * 8 + ((threadIdx.x >> 5) << 1) + ((threadIdx.x & 31) >> 4), l16 = threadIdx.x & 15;
    int h = gr >> 9, j = gr & 511;
    const __half* r = wt + (uint64_t)gr * QK_NOPE;
    float acc = 0;
    for (int i = l16 * 2; i < QK_NOPE; i += 32) {
        float2 wv = __half22float2(*(const half2*)(r + i));
        acc += wv.x * q[h * QK_HD + i] + wv.y * q[h * QK_HD + i + 1];
    }
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 16);
    if (l16 == 0) q_comb[h * KV_DIM + j] = acc;
    if (l16 == 1 && j < ROPE) q_comb[h * KV_DIM + KV_LORA + j] = q[h * QK_HD + QK_NOPE + j]; // rope 段透传
}

// 全注意力 (里程碑1, ctx<=2048 与 DSA 等价): 每 block 一个头; smem: q[576] + scores[MAX_CTX] (固定大小, n_tok 设备常驻)
__global__ void __launch_bounds__(128) k_attn(const __half* cache, const float* q_comb, float* o_latent, const int* posp, float scale) {
    extern __shared__ float sm[]; // [576 q] [n_tok scores]
    __shared__ float red[4];
    int h = blockIdx.x, tid = threadIdx.x;
    int n_tok = *posp + 1;
    float* sq = sm;
    float* sp = sm + KV_DIM;
    for (int i = tid; i < KV_DIM; i += 128) sq[i] = q_comb[h * KV_DIM + i];
    __syncthreads();
    for (int t = tid; t < n_tok; t += 128) {
        const __half* row = cache + (uint64_t)t * KV_DIM;
        float acc = 0;
        for (int i = 0; i < KV_DIM; i++) acc += __half2float(row[i]) * sq[i];
        sp[t] = acc * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int t = tid; t < n_tok; t += 128) mx = fmaxf(mx, sp[t]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sum = 0;
    for (int t = tid; t < n_tok; t += 128) {
        float e = expf(sp[t] - mx);
        sp[t] = e;
        sum += e;
    }
    __shared__ float red2[32];
    sum = block_sum<128>(sum, red2);
    float inv = 1.0f / sum;
    for (int j = tid; j < KV_LORA; j += 128) {
        float acc = 0;
        for (int t = 0; t < n_tok; t++) acc += sp[t] * __half2float(cache[(uint64_t)t * KV_DIM + j]);
        o_latent[h * KV_LORA + j] = acc * inv;
    }
}

// attn_out[h*256+r] f16 = W_uv[h] 第 r 行 (kvb 行 h*448+192+r) @ o_latent[h]; kvb 原位 q4_K, 每 warp 一行
// 权重解码过 f16 一轮再乘 (与 f16 常驻版逐位一致), 每 lane 固定 8 连续元素 x2 超块
__global__ void __launch_bounds__(128) k_attn_uv(const uint8_t* kvb, uint64_t rb, const float* o_latent, __half* attn_out) {
    int h = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint8_t* row = kvb + ((uint64_t)h * KVB_ROW + QK_NOPE + r) * rb;
    int j = lane >> 2, t0 = j * 32 + (lane & 3) * 8, c = t0 >> 6, hi = (t0 >> 5) & 1;
    int qoff = 16 + c * 32 + (t0 & 31);
    float acc = 0;
    for (int sb = 0; sb < KV_LORA / 256; sb++) {
        const uint8_t* blk = row + sb * 144;
        float d = h2f(*(const uint16_t*)blk), dmin = h2f(*(const uint16_t*)(blk + 2));
        float d6, m6;
        scale_min_k4(blk + 4, j, d6, m6);
        uint64_t qv = *(const uint64_t*)(blk + qoff) >> (4 * hi);
        const float* x = o_latent + h * KV_LORA + sb * 256 + t0;
#pragma unroll
        for (int p = 0; p < 8; p++) acc += __half2float(__float2half(d * d6 * (float)(int)((qv >> (8 * p)) & 0xF) - dmin * m6)) * x[p];
    }
    acc = warp_sum(acc);
    if (lane == 0) attn_out[h * V_HD + r] = __float2half(acc);
}

} // extern "C"
} // namespace
