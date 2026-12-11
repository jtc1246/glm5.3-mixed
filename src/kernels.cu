// GLM-5.3 CUDA kernel (里程碑1: 正确性优先, 单 token decode), 只编译 device 代码, host 用 driver API 按名字加载
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace {

constexpr float THETA = 8e6f;
constexpr int N_HEAD = 64, QK_NOPE = 192, ROPE = 64, QK_HD = 256, V_HD = 256, KV_LORA = 512, KV_DIM = 576, KVB_ROW = 448; // kv_b 每头 448 行 (192 k_nope + 256 v)
constexpr int TOPSEL = 2048, IDX_HD = 128, IDX_NH = 32; // DSA: top-2048 稀疏注意力, indexer 32 头 x128 维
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

__device__ __forceinline__ float fp8f(uint8_t v) { return __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3).x)); } // e4m3 -> f32 (精确, indexer key cache 用)
__device__ __forceinline__ uint8_t f2fp8(float f) { return (uint8_t)__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3); } // f32 -> e4m3 (RNE, 饱和到 ±448)

// KV cache Q8_0 (ggml 语义: 每 32 元素块 d=amax/127 存 fp16, q=roundf(x/d)); 量化值与 scale 分两个平面存 (行 16B 对齐)
// 写端辅助: 组内 (width 个 lane) 已各自持有若干值的 amax -> d; 读端: w = f16(d)*q (fp16 乘, 与 lm_head Q8_0 gemv 同语义)
__device__ __forceinline__ int8_t q8q(float v, float id) { return (int8_t)roundf(v * id); } // ggml: id 由 f32 d 求倒
__device__ __forceinline__ float q8id(float amax) { float d = amax / 127.0f; return d ? 1.0f / d : 0.0f; }

__device__ __forceinline__ void b4h(uint32_t v, half2 off, half2* w) { // v 的 4 字节小整数拼成 half 1024+b 再减 off, 精确整数 (qwen_cuda 同款)
    uint32_t lo = __byte_perm(v, 0x64646464u, 0x5140), hi = __byte_perm(v, 0x64646464u, 0x5342);
    w[0] = __hsub2(*(half2*)&lo, off);
    w[1] = __hsub2(*(half2*)&hi, off);
}

__device__ __forceinline__ void q8row16(uint4 v, __half d, float* kv) { // KV Q8_0 行内 16 字节段 (同一块内) -> f32 x16; w = f16(d)*q (fp16 乘, 同 lm_head Q8_0 语义)
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    const half2 dh = __half2half2(d), off = __float2half2_rn(1152.0f);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        half2 w2[2];
        b4h(ws[p] ^ 0x80808080u, off, w2); // 得到精确整数 q 的 half
        w2[0] = __hmul2(w2[0], dh);
        w2[1] = __hmul2(w2[1], dh);
        kv[p * 4] = __low2float(w2[0]);
        kv[p * 4 + 1] = __high2float(w2[0]);
        kv[p * 4 + 2] = __low2float(w2[1]);
        kv[p * 4 + 3] = __high2float(w2[1]);
    }
}

__device__ __forceinline__ void q8row16h(uint4 v, __half d, __half2* w) { // q8row16 的 f16 输出版 (同值, 少一步转 f32)
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    const half2 dh = __half2half2(d), off = __float2half2_rn(1152.0f);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        half2 w2[2];
        b4h(ws[p] ^ 0x80808080u, off, w2);
        w[p * 2] = __hmul2(w2[0], dh);
        w[p * 2 + 1] = __hmul2(w2[1], dh);
    }
}

__device__ __forceinline__ void q8val4(uint32_t v, __half d, float* kv) { // 4 字节版 (值回读用)
    half2 w2[2];
    b4h(v ^ 0x80808080u, __float2half2_rn(1152.0f), w2);
    const half2 dh = __half2half2(d);
    w2[0] = __hmul2(w2[0], dh);
    w2[1] = __hmul2(w2[1], dh);
    kv[0] = __low2float(w2[0]);
    kv[1] = __high2float(w2[0]);
    kv[2] = __low2float(w2[1]);
    kv[3] = __high2float(w2[1]);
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
// flag 是 host 内存, 每次读一次 PCIe; 两次读之间用 clock 自旋 ~1µs 限制轮询频率, 不睡眠
__global__ void k_spin_ge(const int* flag, const int* base, int off) {
    int target = *base + off;
    while (*(volatile const int*)flag < target) {
        for (long long t0 = clock64(); clock64() - t0 < 2000;) {}
    }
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

// rope + kv 子空间 norm 融合 (qwen k_qk_rope 同款思路) + Q8_0 量化写入; grid 18 x 128:
// block 0..15 每块 4 头 q rope (interleave 读入, 去交织写出, 与官方 bit 一致); block 16 warp0: kva rope 段 (块 16/17); block 17: kva[0..512] rmsnorm (块 0..15)
__device__ __forceinline__ void rope_kv_body(float* q, const float* kva, const float* w, uint8_t* cq, __half* cs, uint8_t* cq2, __half* cs2, int bnd, int pos, float eps, int b) {
    int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int8_t* row = pos < bnd ? (int8_t*)cq + (size_t)pos * KV_DIM : (int8_t*)cq2 + (size_t)(pos - bnd) * KV_DIM; // KV host 分层: bnd 起落在 host 映射平面 (老路径 bnd=总容量, 恒走 GPU 平面)
    __half* srow = pos < bnd ? cs + (size_t)pos * (KV_DIM / 32) : cs2 + (size_t)(pos - bnd) * (KV_DIM / 32);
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
        float va = kva[KV_LORA + 2 * lane] * c - kva[KV_LORA + 2 * lane + 1] * s; // 块 16 (维 512..543)
        float vb = kva[KV_LORA + 2 * lane + 1] * c + kva[KV_LORA + 2 * lane] * s; // 块 17 (维 544..575)
        float aa = fabsf(va), ab = fabsf(vb);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { aa = fmaxf(aa, __shfl_xor_sync(0xffffffffu, aa, o)); ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, o)); }
        row[KV_LORA + lane] = q8q(va, q8id(aa));
        row[KV_LORA + lane + 32] = q8q(vb, q8id(ab));
        if (lane == 0) { srow[16] = __float2half(aa / 127.0f); srow[17] = __float2half(ab / 127.0f); }
        return;
    }
    __shared__ float red[32]; // b == 17: rmsnorm(kva[0..512]) * w, 每线程 4 连续值, 8 线程一个 Q8_0 块
    float ss = 0;
    for (int i = threadIdx.x; i < KV_LORA; i += 128) ss += kva[i] * kva[i];
    ss = block_sum<128>(ss, red);
    float inv = rsqrtf(ss / KV_LORA + eps);
    int tid = threadIdx.x, g8 = tid & 7;
    float v[4], amax = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = kva[tid * 4 + j] * inv * w[tid * 4 + j];
        amax = fmaxf(amax, fabsf(v[j]));
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 8));
    float id = q8id(amax);
#pragma unroll
    for (int j = 0; j < 4; j++) row[tid * 4 + j] = q8q(v[j], id);
    if (g8 == 0) srow[tid >> 3] = __float2half(amax / 127.0f);
}

__global__ void __launch_bounds__(128) k_rope_kv(float* q, const float* kva, const float* w, uint8_t* cq, __half* cs, uint8_t* cq2, __half* cs2, int bnd, const int* posp, float eps) {
    rope_kv_body(q, kva, w, cq, cs, cq2, cs2, bnd, *posp, eps, blockIdx.x);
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

// DSA 稀疏注意力 split 核: n_tok<=2048 恒等遍历 (与全注意力一致), 否则按 sel[0..2048) gather; cache Q8_0 (量化值/scale 两平面)
// grid (8 头组 x 16 段), block 128: 每 block 8 个头共享段内行读取 (MLA 全 64 头共用一份 latent), 每段 128 个 token
// 输出未归一化 po[seg][64][512] 与 pml[seg][64] = (max, sumexp), 由 k_attn_mrg 合并 (flash-decoding, 照搬 qwen)
constexpr int ATT_HG = 8, ATT_NSP = 16, ATT_SEG = TOPSEL / ATT_NSP;
__global__ void __launch_bounds__(128) k_attn_sel(const uint8_t* cache, const __half* cscale, const float* q_comb, const int* posp, float scale, const int* sel, float* po, float2* pml) {
    __shared__ float sq[ATT_HG * KV_DIM];
    __shared__ float sp[ATT_HG][ATT_SEG];
    __shared__ float sml[ATT_HG][2];
    int tid = threadIdx.x, hg = blockIdx.x, seg = blockIdx.y;
    int n_tok = *posp + 1;
    bool ident = n_tok <= TOPSEL;
    int m = ident ? n_tok : TOPSEL;
    int i0 = seg * ATT_SEG;
    if (i0 >= m) return;
    int len = m - i0 < ATT_SEG ? m - i0 : ATT_SEG;
    for (int i = tid; i < ATT_HG * KV_DIM; i += 128) sq[i] = q_comb[hg * ATT_HG * KV_DIM + i];
    __syncthreads();
    if (tid < len) { // 每线程一个 token, 8 个头的分数
        int t = ident ? i0 + tid : sel[i0 + tid];
        const uint4* r4 = (const uint4*)(cache + (uint64_t)t * KV_DIM);
        const __half* srow = cscale + (uint64_t)t * (KV_DIM / 32);
        float acc[ATT_HG] = {};
        for (int c = 0; c < KV_DIM / 16; c++) { // 16 int8/步, 每两步共享一个块 scale
            float kv[16];
            q8row16(r4[c], srow[c >> 1], kv);
#pragma unroll
            for (int h = 0; h < ATT_HG; h++)
#pragma unroll
                for (int e = 0; e < 16; e++) acc[h] += kv[e] * sq[h * KV_DIM + c * 16 + e];
        }
#pragma unroll
        for (int h = 0; h < ATT_HG; h++) sp[h][tid] = acc[h] * scale;
    }
    __syncthreads();
    { // 每 16 线程归约一个头的 max/sumexp
        int h = tid >> 4, l16 = tid & 15;
        float mx = -1e30f;
        for (int i = l16; i < len; i += 16) mx = fmaxf(mx, sp[h][i]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, 16));
        float sum = 0;
        for (int i = l16; i < len; i += 16) sum += expf(sp[h][i] - mx);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, 16);
        if (l16 == 0) { sml[h][0] = mx; sml[h][1] = sum; }
    }
    __syncthreads();
    for (int i = tid; i < ATT_HG * ATT_SEG; i += 128) { // 分数替换为 exp(s-max)
        int h = i >> 7, j = i & (ATT_SEG - 1);
        sp[h][j] = j < len ? expf(sp[h][j] - sml[h][0]) : 0.0f;
    }
    __syncthreads();
    float o[ATT_HG][4] = {}; // 每线程持有 512 维中的 [tid*4, +4), 8 个头
    for (int i = 0; i < len; i++) { // 值回读: 行内 512B 被 128 线程合并读取
        int t = ident ? i0 + i : sel[i0 + i];
        uint32_t v = *(const uint32_t*)(cache + (uint64_t)t * KV_DIM + tid * 4);
        float kv[4];
        q8val4(v, cscale[(uint64_t)t * (KV_DIM / 32) + (tid >> 3)], kv);
#pragma unroll
        for (int h = 0; h < ATT_HG; h++) {
            float p = sp[h][i];
            o[h][0] += p * kv[0];
            o[h][1] += p * kv[1];
            o[h][2] += p * kv[2];
            o[h][3] += p * kv[3];
        }
    }
#pragma unroll
    for (int h = 0; h < ATT_HG; h++) {
        float* dst = po + (((uint64_t)seg * N_HEAD + hg * ATT_HG + h) * KV_LORA);
        *(float4*)(dst + tid * 4) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        if (tid == 0) pml[seg * N_HEAD + hg * ATT_HG + h] = make_float2(sml[h][0], sml[h][1]);
    }
}

// 合并 k_attn_sel 各段 (flash-decoding merge): grid 64 头, block 128
__global__ void __launch_bounds__(128) k_attn_mrg(const float* po, const float2* pml, const int* posp, float* o_latent) {
    int h = blockIdx.x, tid = threadIdx.x;
    int n_tok = *posp + 1;
    int m = n_tok <= TOPSEL ? n_tok : TOPSEL;
    int ns = (m + ATT_SEG - 1) / ATT_SEG;
    float M = -1e30f;
    for (int s = 0; s < ns; s++) M = fmaxf(M, pml[s * N_HEAD + h].x);
    float L = 0, acc[4] = {};
    for (int s = 0; s < ns; s++) {
        float2 ml = pml[s * N_HEAD + h];
        float f = expf(ml.x - M);
        L += ml.y * f;
        const float4 v = *(const float4*)(po + ((uint64_t)s * N_HEAD + h) * KV_LORA + tid * 4);
        acc[0] += v.x * f;
        acc[1] += v.y * f;
        acc[2] += v.z * f;
        acc[3] += v.w * f;
    }
    float inv = 1.0f / L;
    *(float4*)(o_latent + h * KV_LORA + tid * 4) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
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

// ==================== prefill 批量 (chunk) ====================

// y[t][n] f32 = W @ x[t][k] (tensor core, fp16 输入 fp32 累加), 自 qwen_cuda gemm_body 移植
// grid (ceil(T/64), ceil(n/64)), block 128 = 2x2 warp, 每 warp 32 行 x 32 token; F16W: 权重为 f16 行主序, 否则 q4_K

} // extern "C" 暂闭 (模板不能在 extern C 内)
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4(uint32_t* r, const __half* p) { // ldmatrix x4
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldm4t(uint32_t* r, const __half* p) { // ldmatrix x4 转置 (行主序 [k][n] 取 B 操作数)
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void dq8h_q4k(const uint8_t* row, int sb, int e8, half2* w) { // q4_K 第 sb 超块第 e8 组 8 个元素 -> fp16 (qwen dq8h 同款)
    const uint8_t* b = row + (size_t)sb * 144;
    float d1, m1;
    scale_min_k4_bl(*(const uint4*)b, e8 >> 2, d1, m1);
    int g = e8 >> 3, o = (e8 & 7) * 8, sh = o >= 32 ? 4 : 0;
    uint2 q = *(const uint2*)(b + 16 + 32 * g + (o & 31));
    const half2 off = __float2half2_rn(1024.0f), dh = __float2half2_rn(d1), mh = __float2half2_rn(-m1);
    b4h((q.x >> sh) & 0x0F0F0F0Fu, off, w);
    b4h((q.y >> sh) & 0x0F0F0F0Fu, off, w + 2);
#pragma unroll
    for (int i = 0; i < 4; i++) w[i] = __hfma2(w[i], dh, mh);
}

constexpr int GB_S = 72; // gemm smem 行跨度 (64 + 8 防 bank 冲突)
template <bool F16W, bool YH> __device__ __forceinline__ void gemm_body(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, void* y, uint64_t yrs) { // yrs: y 行距 (元素), YH: 输出 half
    __shared__ __align__(16) __half sw[64 * GB_S], sx[64 * GB_S];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, wm = wp >> 1, wn = wp & 1, g = lane >> 2, t4 = lane & 3;
    int t0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < k; k0 += 64) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) { // 每线程 4 段: 行 r 的第 e 个 8 元素
            int idx = tid + i * 128, r = idx >> 3, e = idx & 7;
            uint4 wv = make_uint4(0, 0, 0, 0), xv = make_uint4(0, 0, 0, 0);
            if (n0 + r < n) {
                if constexpr (F16W) wv = *(const uint4*)(W + ((size_t)(n0 + r) * k + k0 + e * 8) * 2);
                else dq8h_q4k(W + (size_t)(n0 + r) * rb, k0 >> 8, ((k0 & 255) >> 3) + e, (half2*)&wv);
            }
            if (t0 + r < T) xv = *(const uint4*)(x + (size_t)(t0 + r) * k + k0 + e * 8);
            *(uint4*)&sw[r * GB_S + e * 8] = wv;
            *(uint4*)&sx[r * GB_S + e * 8] = xv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) ldm4(a[mi], &sw[(wm * 32 + mi * 16 + (lane & 15)) * GB_S + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                uint32_t r[4];
                ldm4(r, &sx[(wn * 32 + nj * 16 + (lane & 7) + (lane >> 4) * 8) * GB_S + kk + ((lane >> 3) & 1) * 8]);
                b[nj * 2][0] = r[0], b[nj * 2][1] = r[1], b[nj * 2 + 1][0] = r[2], b[nj * 2 + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) mma16816(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1]);
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int row = n0 + wm * 32 + mi * 16 + g, tok = t0 + wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int rr = row + (e >> 1) * 8, tt = tok + (e & 1);
                if (rr < n && tt < T) {
                    if constexpr (YH) ((__half*)y)[(size_t)tt * yrs + rr] = __float2half(acc[mi][ni][e]);
                    else ((float*)y)[(size_t)tt * yrs + rr] = acc[mi][ni][e];
                }
            }
        }
}
// indexer 打分 mma 版: S[key][col] = K(fp8->f16) x Q^T (tensor core f32 累加), 片上 relu(x128^-0.5)·w[头] 按 32 头归约
// block 128 线程 = 4 warp x 16-key slab, 一次迭代 64 key (grid-stride); NCOL = 32 (decode 单 query) / 64 (prefill 2 query 一组)
// qh [nq][32][128] f16 连续, w32 [nq][32] f32, out 每 query 一段 (ostride f32); nq <= NCOL/32
template <int NCOL> __device__ __forceinline__ void idx_score_mma_body(const uint8_t* kc, const __half* qh, const float* w32, int n_tok, float* out, uint64_t ostride, int nq) {
    constexpr int KS = 128, SS = KS + 8; // smem 行跨度 +8 halves 防 bank 冲突 (272B, 16B 对齐)
    __shared__ __align__(16) __half sq[NCOL][SS], sk[64][SS];
    __shared__ float sw[NCOL];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    for (int i = tid; i < NCOL * (KS / 8); i += 128) { // q 拷入 + 组尾空位清零 (脏 f16 可能是 NaN, x0 也是 NaN)
        int r = i / (KS / 8), e = i % (KS / 8);
        *(uint4*)&sq[r][e * 8] = r < nq * 32 ? ((const uint4*)(qh + (size_t)r * KS))[e] : make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < NCOL; i += 128) sw[i] = i < nq * 32 ? w32[i] : 0.0f;
    float sc = 0.08838834764831845f; // 128^-0.5
    for (int t0 = blockIdx.x * 64; t0 < n_tok; t0 += gridDim.x * 64) {
        __syncthreads();
        { // 64 行 fp8 -> f16 入 smem, 每线程半行 (64B = 16 u32 -> 64 half)
            int r = tid >> 1, hf = tid & 1;
            __half2* dst = (__half2*)&sk[r][hf * 64];
            if (t0 + r < n_tok) {
                const uint32_t* src = (const uint32_t*)(kc + (uint64_t)(t0 + r) * KS + hf * 64);
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    uint32_t kb = src[j];
                    __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb & 0xFFFF), __NV_E4M3);
                    __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb >> 16), __NV_E4M3);
                    dst[j * 2] = *(__half2*)&lo;
                    dst[j * 2 + 1] = *(__half2*)&hi;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) ((uint4*)dst)[j] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        float c[NCOL / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ks += 16) {
            uint32_t a[4];
            ldm4(a, &sk[wp * 16 + (lane & 15)][ks + (lane >> 4) * 8]);
#pragma unroll
            for (int nj = 0; nj < NCOL / 16; nj++) {
                uint32_t b[4];
                ldm4(b, &sq[nj * 16 + (lane & 7) + ((lane >> 4) & 1) * 8][ks + ((lane >> 3) & 1) * 8]);
                mma16816(c[nj * 2][0], c[nj * 2][1], c[nj * 2][2], c[nj * 2][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma16816(c[nj * 2 + 1][0], c[nj * 2 + 1][1], c[nj * 2 + 1][2], c[nj * 2 + 1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
        for (int q = 0; q < nq; q++) { // 每 query 32 列 (4 ntile): relu·scale·w 后行求和, quad shfl 聚合
            float s0 = 0, s1 = 0; // 本线程 row (lane>>2) 与 +8 的部分和
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int nj = q * 4 + j, cb = nj * 8 + (lane & 3) * 2;
                s0 += fmaxf(c[nj][0] * sc, 0.0f) * sw[cb] + fmaxf(c[nj][1] * sc, 0.0f) * sw[cb + 1];
                s1 += fmaxf(c[nj][2] * sc, 0.0f) * sw[cb] + fmaxf(c[nj][3] * sc, 0.0f) * sw[cb + 1];
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                int r = t0 + wp * 16 + (lane >> 2);
                if (r < n_tok) out[q * ostride + r] = s0;
                if (r + 8 < n_tok) out[q * ostride + r + 8] = s1;
            }
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128) k_gemm_q4k(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, float* y) { gemm_body<false, false>(W, rb, k, n, x, T, y, (uint64_t)n); }
__global__ void __launch_bounds__(128) k_gemm_f16w(const __half* W, int k, int n, const __half* x, int T, float* y) { gemm_body<true, false>((const uint8_t*)W, 0, k, n, x, T, y, (uint64_t)n); }
// 批量 per-head gemm (blockIdx.z = 头): W/x 按头跨步 (ws 元素/字节, xs 元素), y 按头偏移 yo + 行距 yrs 直写交错布局
__global__ void __launch_bounds__(128) k_gemm_f16w_bh(const __half* W, int k, int n, const __half* x, int T, float* y, uint64_t ws, uint64_t xs, uint64_t yo, uint64_t yrs) {
    gemm_body<true, false>((const uint8_t*)(W + blockIdx.z * ws), 0, k, n, x + blockIdx.z * xs, T, y + blockIdx.z * yo, yrs);
}
__global__ void __launch_bounds__(128) k_gemm_q4k_bh(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, __half* y, uint64_t ws, uint64_t xs, uint64_t yo, uint64_t yrs) {
    gemm_body<false, true>(W + blockIdx.z * ws, rb, k, n, x + blockIdx.z * xs, T, y + blockIdx.z * yo, yrs);
}

// ---- prefill 批量小 kernel (blockIdx.y/z = token) ----

__global__ void k_embed_pf(const __half* E, const int* toks, float* X, int n) { // grid (48, T)
    int t = blockIdx.y;
    const __half* src = E + (uint64_t)toks[t] * n;
    float* dst = X + (uint64_t)t * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = __half2float(src[i]);
}

// x[t] += a[t] (+b[t]), y[t] = rmsnorm(x[t])*w f16; a/b 可空; grid (T), block 1024
__global__ void __launch_bounds__(1024) k_addnorm_pf(float* X, const float* A, const float* B, const float* w, __half* Y, int n, float eps) {
    __shared__ float rsm[32];
    uint64_t base = (uint64_t)blockIdx.x * n;
    float* x = X + base;
    const float* a = A ? A + base : nullptr;
    const float* b = B ? B + base : nullptr;
    __half* y = Y + base;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) {
        float v = x[i] + (a ? a[i] : 0.0f) + (b ? b[i] : 0.0f);
        if (a || b) x[i] = v;
        ss += v * v;
    }
    ss = block_sum<1024>(ss, rsm);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
}

__global__ void __launch_bounds__(1024) k_norm_only_pf(const float* X, const float* w, __half* Y, int n, float eps) { // grid (T)
    __shared__ float red[32];
    const float* x = X + (uint64_t)blockIdx.x * n;
    __half* y = Y + (uint64_t)blockIdx.x * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) ss += x[i] * x[i];
    ss = block_sum<1024>(ss, red);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
}

// rope+kv 入缓存批量版: grid (18, T), pos = pospf[t]; Q [T][16384] f32, KVA [T][576] f32
__global__ void __launch_bounds__(128) k_rope_kv_pf(float* Q, const float* KVA, const float* w, uint8_t* cq, __half* cs, uint8_t* cq2, __half* cs2, int bnd, const int* pospf, float eps) {
    int t = blockIdx.y;
    rope_kv_body(Q + (uint64_t)t * 16384, KVA + (uint64_t)t * KV_DIM, w, cq, cs, cq2, cs2, bnd, pospf[t], eps, blockIdx.x);
}

__global__ void __launch_bounds__(128) k_qpack_pf(const float* Q, __half* QPH, float* QC, int T) { // grid (T, 64): q nope 段重排成 [h][T][192] half (批量 gemm 输入), rope 段直接透传进 QC
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const float* q = Q + (uint64_t)t * 16384 + h * QK_HD;
    __half* d = QPH + ((uint64_t)h * T + t) * QK_NOPE;
    for (int i = tid; i < QK_NOPE; i += 128) d[i] = __float2half(q[i]);
    if (tid < ROPE) QC[(uint64_t)t * N_HEAD * KV_DIM + h * KV_DIM + KV_LORA + tid] = q[QK_NOPE + tid];
}

// prefill 稀疏注意力: grid (8 头组, T), 每 block 在线 softmax 扫完本 query 的选中集 (<=2048 或因果前缀), o_latent 以 half 写 [h][T][512] (uv 批量 gemm 输入布局)
__global__ void __launch_bounds__(128) k_attn_pf(const uint8_t* cache, const __half* cscale, const float* QC, const int* pospf, float scale, const int* SEL, __half* OPH, int T) {
    __shared__ float sq[ATT_HG * KV_DIM];
    __shared__ float sp[ATT_HG][128];
    __shared__ float sml[ATT_HG][2]; // 运行 max / 本块 max
    __shared__ float sM[ATT_HG], sL[ATT_HG], sF[ATT_HG];
    int tid = threadIdx.x, hg = blockIdx.x, t = blockIdx.y;
    int n_tok = pospf[t] + 1;
    bool ident = n_tok <= TOPSEL;
    int m = ident ? n_tok : TOPSEL;
    const float* q_comb = QC + (uint64_t)t * N_HEAD * KV_DIM;
    const int* sel = SEL + (uint64_t)t * TOPSEL;
    for (int i = tid; i < ATT_HG * KV_DIM; i += 128) sq[i] = q_comb[hg * ATT_HG * KV_DIM + i];
    if (tid < ATT_HG) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    float o[ATT_HG][4] = {};
    __syncthreads();
    for (int i0 = 0; i0 < m; i0 += 128) {
        int len = m - i0 < 128 ? m - i0 : 128;
        if (tid < len) {
            int tk = ident ? i0 + tid : sel[i0 + tid];
            const uint4* r4 = (const uint4*)(cache + (uint64_t)tk * KV_DIM);
            const __half* srow = cscale + (uint64_t)tk * (KV_DIM / 32);
            float acc[ATT_HG] = {};
            for (int c = 0; c < KV_DIM / 16; c++) {
                float kv[16];
                q8row16(r4[c], srow[c >> 1], kv);
#pragma unroll
                for (int h = 0; h < ATT_HG; h++)
#pragma unroll
                    for (int e = 0; e < 16; e++) acc[h] += kv[e] * sq[h * KV_DIM + c * 16 + e];
            }
#pragma unroll
            for (int h = 0; h < ATT_HG; h++) sp[h][tid] = acc[h] * scale;
        }
        __syncthreads();
        { // 每 16 线程归约一个头的块内 max/sumexp, 更新运行 M/L 并得到重标因子
            int h = tid >> 4, l16 = tid & 15;
            float mx = -1e30f;
            for (int i = l16; i < len; i += 16) mx = fmaxf(mx, sp[h][i]);
#pragma unroll
            for (int oo = 8; oo > 0; oo >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, oo, 16));
            float nM = fmaxf(sM[h], mx);
            float sum = 0;
            for (int i = l16; i < len; i += 16) sum += expf(sp[h][i] - nM);
#pragma unroll
            for (int oo = 8; oo > 0; oo >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, oo, 16);
            if (l16 == 0) {
                float f = expf(sM[h] - nM);
                sF[h] = f;
                sL[h] = sL[h] * f + sum;
                sM[h] = nM;
            }
        }
        __syncthreads();
        for (int i = tid; i < ATT_HG * 128; i += 128) { // 分数替换为 exp(s - 新M)
            int h = i >> 7, j = i & 127;
            sp[h][j] = j < len ? expf(sp[h][j] - sM[h]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < ATT_HG; h++) { // 累加器重标
            float f = sF[h];
            o[h][0] *= f;
            o[h][1] *= f;
            o[h][2] *= f;
            o[h][3] *= f;
        }
        for (int i = 0; i < len; i++) {
            int tk = ident ? i0 + i : sel[i0 + i];
            uint32_t v = *(const uint32_t*)(cache + (uint64_t)tk * KV_DIM + tid * 4);
            float kv[4];
            q8val4(v, cscale[(uint64_t)tk * (KV_DIM / 32) + (tid >> 3)], kv);
#pragma unroll
            for (int h = 0; h < ATT_HG; h++) {
                float p = sp[h][i];
                o[h][0] += p * kv[0];
                o[h][1] += p * kv[1];
                o[h][2] += p * kv[2];
                o[h][3] += p * kv[3];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < ATT_HG; h++) {
        float inv = 1.0f / sL[h];
        __half* dst = OPH + (((uint64_t)(hg * ATT_HG + h)) * T + t) * KV_LORA;
        ((half2*)dst)[tid * 2] = __floats2half2_rn(o[h][0] * inv, o[h][1] * inv);
        ((half2*)dst)[tid * 2 + 1] = __floats2half2_rn(o[h][2] * inv, o[h][3] * inv);
    }
}

// prefill 稀疏注意力 mma 版: grid (4 头组, T), 每 block 一个 query x 16 头; K tile 反量化一次 f16 共享 QK/PV,
// S = q(f16) x K^T 走 tensor core (4 warp 按 k 维分摊, smem 归约), 在线 softmax 后 P(f16) x V 按 v 维 4 分
constexpr int AM_HG = 16, AM_KB = 16, AM_S = KV_DIM + 8; // smem 行距 584 half (1168B, 16B 对齐 + 破 bank 冲突)
__global__ void __launch_bounds__(128) k_attn_pf_mma(const uint8_t* cache, const __half* cscale, const float* QC, const int* pospf, float scale, const int* SEL, __half* OPH, int T) {
    __shared__ __align__(16) __half sq[AM_HG][AM_S], sk[AM_KB][AM_S];
    __shared__ __align__(16) float scc[4][AM_HG * AM_KB]; // 4 warp 的 S 部分和
    __shared__ __align__(16) __half sp[AM_HG][AM_KB + 8]; // P 矩阵 (PV 的 A 操作数)
    __shared__ float sM[AM_HG], sL[AM_HG], sF[AM_HG];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hg = blockIdx.x, t = blockIdx.y;
    int n_tok = pospf[t] + 1;
    bool ident = n_tok <= TOPSEL;
    int m = ident ? n_tok : TOPSEL;
    const float* q_comb = QC + ((uint64_t)t * N_HEAD + hg * AM_HG) * KV_DIM;
    const int* sel = SEL + (uint64_t)t * TOPSEL;
    for (int i = tid; i < AM_HG * KV_DIM; i += 128) sq[i / KV_DIM][i % KV_DIM] = __float2half(q_comb[(i / KV_DIM) * KV_DIM + i % KV_DIM]);
    if (tid < AM_HG) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    float o[16][4] = {}; // 本 warp v 列条带 [16 头][128v] 的 PV 累加器 (mma C 片段布局)
    for (int i0 = 0; i0 < m; i0 += AM_KB) {
        int len = m - i0 < AM_KB ? m - i0 : AM_KB;
        __syncthreads(); // 上一轮 PV 读完 sk
        for (int i = tid; i < AM_KB * (KV_DIM / 16); i += 128) { // 反量化 16 key 行 -> f16 (len 外清零)
            int kr = i / (KV_DIM / 16), g = i % (KV_DIM / 16);
            __half2 w[8];
            if (kr < len) {
                int tk = ident ? i0 + kr : sel[i0 + kr];
                q8row16h(((const uint4*)(cache + (uint64_t)tk * KV_DIM))[g], cscale[(uint64_t)tk * (KV_DIM / 32) + (g >> 1)], w);
            } else
#pragma unroll
                for (int p = 0; p < 8; p++) w[p] = __float2half2_rn(0.0f);
            *(uint4*)&sk[kr][g * 16] = *(uint4*)w;
            *(uint4*)&sk[kr][g * 16 + 8] = *(uint4*)(w + 4);
        }
        __syncthreads();
        { // S 部分和: warp wp 负责 ksteps [wp*9, +9) (576/16 = 36)
            float cS[2][4] = {};
#pragma unroll
            for (int g9 = 0; g9 < 9; g9++) {
                int g = (wp * 9 + g9) * 16;
                uint32_t a[4], b[4];
                ldm4(a, &sq[lane & 15][g + (lane >> 4) * 8]);
                ldm4(b, &sk[(lane & 7) + (lane >> 4) * 8][g + ((lane >> 3) & 1) * 8]);
                mma16816(cS[0][0], cS[0][1], cS[0][2], cS[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma16816(cS[1][0], cS[1][1], cS[1][2], cS[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
            int g = lane >> 2, t4 = lane & 3;
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                scc[wp][g * 16 + nt * 8 + t4 * 2] = cS[nt][0];
                scc[wp][g * 16 + nt * 8 + t4 * 2 + 1] = cS[nt][1];
                scc[wp][(g + 8) * 16 + nt * 8 + t4 * 2] = cS[nt][2];
                scc[wp][(g + 8) * 16 + nt * 8 + t4 * 2 + 1] = cS[nt][3];
            }
        }
        __syncthreads();
        for (int i = tid; i < AM_HG * AM_KB; i += 128) scc[0][i] = (scc[0][i] + scc[1][i] + scc[2][i] + scc[3][i]) * scale;
        __syncthreads();
        if (tid < AM_HG) { // 每头在线 softmax: 更新 M/L, 写 P (len 外为 0)
            float mx = -1e30f;
            for (int k2 = 0; k2 < len; k2++) mx = fmaxf(mx, scc[0][tid * 16 + k2]);
            float nM = fmaxf(sM[tid], mx), f = expf(sM[tid] - nM), sum = 0;
            for (int k2 = 0; k2 < AM_KB; k2++) {
                float p = k2 < len ? expf(scc[0][tid * 16 + k2] - nM) : 0.0f;
                sp[tid][k2] = __float2half(p);
                sum += p;
            }
            sF[tid] = f;
            sL[tid] = sL[tid] * f + sum;
            sM[tid] = nM;
        }
        __syncthreads();
        { // O 重标 + PV: A = P [16h][16k], B = V (sk 前 512 列, ldmatrix 转置), 本 warp v 列 [wp*128, +128)
            float f0 = sF[lane >> 2], f1 = sF[(lane >> 2) + 8];
            uint32_t pa[4];
            ldm4(pa, &sp[lane & 15][(lane >> 4) * 8]);
#pragma unroll
            for (int vt = 0; vt < 8; vt++) {
                uint32_t b[4];
                ldm4t(b, &sk[lane & 15][wp * 128 + vt * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int e = 0; e < 4; e++) { // 重标摊进循环 (每 ntile 一次)
                    o[vt * 2][e] *= (e < 2 ? f0 : f1);
                    o[vt * 2 + 1][e] *= (e < 2 ? f0 : f1);
                }
                mma16816(o[vt * 2][0], o[vt * 2][1], o[vt * 2][2], o[vt * 2][3], pa[0], pa[1], pa[2], pa[3], b[0], b[1]);
                mma16816(o[vt * 2 + 1][0], o[vt * 2 + 1][1], o[vt * 2 + 1][2], o[vt * 2 + 1][3], pa[0], pa[1], pa[2], pa[3], b[2], b[3]);
            }
        }
    }
    __syncthreads();
    int g = lane >> 2, t4 = lane & 3;
    float inv0 = 1.0f / sL[g], inv1 = 1.0f / sL[g + 8];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) { // o[h][v] -> OPH half [h][T][512]
        int col = wp * 128 + nt * 8 + t4 * 2;
        *(half2*)(OPH + (((uint64_t)(hg * AM_HG + g)) * T + t) * KV_LORA + col) = __floats2half2_rn(o[nt][0] * inv0, o[nt][1] * inv0);
        *(half2*)(OPH + (((uint64_t)(hg * AM_HG + g + 8)) * T + t) * KV_LORA + col) = __floats2half2_rn(o[nt][2] * inv1, o[nt][3] * inv1);
    }
}

// ==================== KV cache host 分层 (GLM_KV_CPU): 选中行先 gather 进显存 staging, attn 核零改动读 staging ====================
// 行寻址: t < bnd 在 GPU 平面, 否则在 host 映射平面第 t-bnd 行; staging 行布局与平面相同

__device__ __forceinline__ void kv_copy_row(const uint8_t* gq, const __half* gs, const uint8_t* hq, const __half* hs, int bnd, int t, uint8_t* dq, __half* ds) {
    const uint32_t* sq = (const uint32_t*)(t < bnd ? gq + (size_t)t * KV_DIM : hq + (size_t)(t - bnd) * KV_DIM);
    const uint32_t* ss = (const uint32_t*)(t < bnd ? gs + (size_t)t * (KV_DIM / 32) : hs + (size_t)(t - bnd) * (KV_DIM / 32));
    int tid = threadIdx.x;
    for (int i = tid; i < KV_DIM / 4; i += 128) ((uint32_t*)dq)[i] = sq[i];
    if (tid < KV_DIM / 64) ((uint32_t*)ds)[tid] = ss[tid]; // scale 36B = 9 个 u32
}

// decode: 按 k_attn_sel 的枚举序 (<=2048 恒等 / sel) 拉行, 之后 attn 核读 staging + 恒等 sel
__global__ void __launch_bounds__(128) k_kv_gather(const uint8_t* gq, const __half* gs, const uint8_t* hq, const __half* hs, int bnd, const int* sel, const int* posp, uint8_t* dq, __half* ds) {
    int j = blockIdx.x;
    int n_tok = *posp + 1;
    int m = n_tok <= TOPSEL ? n_tok : TOPSEL;
    if (j >= m) return;
    int t = n_tok <= TOPSEL ? j : sel[j];
    kv_copy_row(gq, gs, hq, hs, bnd, t, dq + (size_t)j * KV_DIM, ds + (size_t)j * (KV_DIM / 32));
}

// prefill: chunk 全部 query 的选中集求并 (bitmap) -> 前缀和 -> 唯一行升序 gather -> sel 重映射成 staging 下标
__global__ void k_pfg_prefix(uint32_t* bm, int n) { // 恒等前缀 [0, n) 全部置位: 升序压缩后 rank==t, ident query (n_tok<=2048) 直读 staging 成立
    int w = blockIdx.x * 128 + threadIdx.x;
    if (w * 32 >= n) return;
    int r = n - w * 32;
    bm[w] = r >= 32 ? 0xFFFFFFFFu : (1u << r) - 1;
}

__global__ void k_pfg_mark(const int* SEL, const int* pospf, uint32_t* bm) { // grid (TOPSEL/128, T)
    int t = blockIdx.y;
    if (pospf[t] + 1 <= TOPSEL) return; // ident query 不走 sel
    int v = SEL[(uint64_t)t * TOPSEL + blockIdx.x * 128 + threadIdx.x];
    atomicOr(&bm[v >> 5], 1u << (v & 31));
}

__global__ void __launch_bounds__(1024) k_pfg_scan(const uint32_t* bm, int nw, uint32_t* wb) { // 单 block: wb[w] = 前面所有 word 的 popcount 和 (exclusive), wb[nw] = 总行数
    __shared__ uint32_t sb[1024];
    __shared__ uint32_t carry;
    int tid = threadIdx.x;
    if (tid == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < nw; base += 1024) {
        int w = base + tid;
        uint32_t v = w < nw ? (uint32_t)__popc(bm[w]) : 0;
        sb[tid] = v;
        __syncthreads();
        for (int off = 1; off < 1024; off <<= 1) { // Hillis-Steele inclusive scan
            uint32_t x = tid >= off ? sb[tid - off] : 0;
            __syncthreads();
            sb[tid] += x;
            __syncthreads();
        }
        if (w < nw) wb[w] = carry + sb[tid] - v;
        __syncthreads();
        if (tid == 1023) carry += sb[1023];
        __syncthreads();
    }
    if (tid == 0) wb[nw] = carry;
}

__global__ void k_pfg_list(const uint32_t* bm, const uint32_t* wb, int nw, int* list) { // 唯一行号升序列表 (gather 顺序)
    for (int w = blockIdx.x * 128 + threadIdx.x; w < nw; w += gridDim.x * 128) {
        uint32_t bits = bm[w], r = wb[w];
        while (bits) {
            int i = __ffs(bits) - 1;
            list[r++] = w * 32 + i;
            bits &= bits - 1;
        }
    }
}

__global__ void __launch_bounds__(128) k_pfg_copy(const uint8_t* gq, const __half* gs, const uint8_t* hq, const __half* hs, int bnd, const int* list, const uint32_t* total, uint8_t* dq, __half* ds) {
    int n = (int)*total; // 行数在设备侧 (wb[nw]), grid 固定 + grid-stride, 无需 host 同步
    for (int r = blockIdx.x; r < n; r += gridDim.x)
        kv_copy_row(gq, gs, hq, hs, bnd, list[r], dq + (size_t)r * KV_DIM, ds + (size_t)r * (KV_DIM / 32));
}

__global__ void k_pfg_remap(const int* SEL, const int* pospf, const uint32_t* bm, const uint32_t* wb, int* SELR) { // grid (TOPSEL/128, T)
    int t = blockIdx.y;
    if (pospf[t] + 1 <= TOPSEL) return;
    uint64_t o = (uint64_t)t * TOPSEL + blockIdx.x * 128 + threadIdx.x;
    int v = SEL[o];
    SELR[o] = (int)(wb[v >> 5] + (uint32_t)__popc(bm[v >> 5] & ((1u << (v & 31)) - 1u)));
}

__global__ void __launch_bounds__(128) k_gemv_f32w_pf(const float* W, int k, int n, const __half* X, float* Y) { // grid (n/4, T): router/weights_proj 批量
    int t = blockIdx.y;
    const __half* x = X + (uint64_t)t * k;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* r = W + (uint64_t)row * k;
    float acc = 0;
    for (int i = lane; i < k; i += 32) acc += r[i] * __half2float(x[i]);
    acc = warp_sum(acc);
    if (lane == 0) Y[(uint64_t)t * n + row] = acc;
}

// w4 x f16 行内积 (prefill fp16 路径): Σ_g fp16c(s_w[g]) * Σ_i (nib-8)*x; 结构同 w4a8_row_dot, 半 warp 一组, 返回值 lane0 有效
// nib-8 用 0x6400 位拼接精确得 half (half(1024+n) - 1032 = n-8), 组内 half2 FMA 部分和 (8 值/lane), 每组折 f32
__device__ __forceinline__ float w4f16_row_dot(const uint32_t* P, const uint16_t* S, const __half* xh, int k, int row) {
    int lane = threadIdx.x & 31, half_id = lane >> 4, hl = lane & 15;
    const uint32_t* p = P + (uint64_t)row * (k / 8);
    const uint16_t* s = S + (uint64_t)row * (k / 128);
    const __half2 c1032 = __floats2half2_rn(1032.0f, 1032.0f);
    float acc = 0;
    for (int g = half_id; g < k / 128; g += 2) { // 半 warp 一组: 16 lane x 1 u32 (8 值)
        uint32_t w = p[g * 16 + hl];
        const uint32_t* xp = (const uint32_t*)(xh + g * 128 + hl * 8); // 4 个 half2
        __half2 ps = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 4; i++) { // nibble 2i/2i+1 对应 x[.. + 2i/2i+1]
            uint32_t h2 = 0x64006400u | ((w >> (8 * i)) & 0xFu) | (((w >> (8 * i + 4)) & 0xFu) << 16);
            ps = __hfma2(__hsub2(*(const __half2*)&h2, c1032), *(const __half2*)&xp[i], ps);
        }
        float part = __low2float(ps) + __high2float(ps);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) part += __shfl_down_sync(0xffffffffu, part, o, 16);
        if (hl == 0) acc += part * fp16c(s[g]);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// 驻留专家 prefill (expert-major, fp16 激活): host 按专家分组命中 token (rmeta [12]{cnt,off} + rtix/rwt),
// 每 block 固定 4 行 x 一个专家, 循环该专家全部命中 — 权重每专家只过一遍 DRAM (token-major 旧版每命中重读, 带宽爆炸)
__global__ void __launch_bounds__(128) k_res_gu_pf(const uint8_t* resl, const int* rmeta, const int* rtix, const __half* XH, int k, float* G8, float* U8) {
    int e = blockIdx.y, cnt = rmeta[e * 2], off = rmeta[e * 2 + 1];
    if (!cnt) return;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint8_t* ep = resl + (uint64_t)e * (3 * EXP_P + 3 * EXP_S);
    for (int j = 0; j < cnt; j++) {
        const __half* xh = XH + (uint64_t)rtix[off + j] * k;
        float g = w4f16_row_dot((const uint32_t*)ep, (const uint16_t*)(ep + 3 * EXP_P), xh, k, row);
        float u = w4f16_row_dot((const uint32_t*)(ep + EXP_P), (const uint16_t*)(ep + 3 * EXP_P + EXP_S), xh, k, row);
        if ((threadIdx.x & 31) == 0) { G8[(uint64_t)(off + j) * 2048 + row] = g; U8[(uint64_t)(off + j) * 2048 + row] = u; }
    }
}

__global__ void __launch_bounds__(128) k_res_silu_pf(const float* G8, const float* U8, const float* rwt, __half* H16) { // grid (16, 总命中数); 路由权折进 h (与 NPU 同语义)
    int sg = blockIdx.y;
    uint64_t b = (uint64_t)sg * 2048 + blockIdx.x * 128 + threadIdx.x;
    float gv = G8[b];
    float v = gv / (1.0f + expf(-gv)) * U8[b] * rwt[sg];
    H16[b] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f)); // clamp 防 f16 溢出成 inf
}

__global__ void __launch_bounds__(128) k_res_down_pf(const uint8_t* resl, const int* rmeta, const __half* H16, float* YP) { // 写 per-命中 partial [slot][6144]
    int e = blockIdx.y, cnt = rmeta[e * 2], off = rmeta[e * 2 + 1];
    if (!cnt) return;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint8_t* ep = resl + (uint64_t)e * (3 * EXP_P + 3 * EXP_S);
    for (int j = 0; j < cnt; j++) {
        float acc = w4f16_row_dot((const uint32_t*)(ep + 2 * EXP_P), (const uint16_t*)(ep + 3 * EXP_P + 2 * EXP_S), H16 + (uint64_t)(off + j) * 2048, 2048, row);
        if ((threadIdx.x & 31) == 0) YP[(uint64_t)(off + j) * 6144 + row] = acc;
    }
}

__global__ void __launch_bounds__(128) k_res_add_pf(const uint8_t* TAB, const float* YP, float* Y) { // grid (48, T): 按 token 固定序合并 (确定性, 不用原子)
    int t = blockIdx.y;
    const uint8_t* tab = TAB + (uint64_t)t * 128;
    int cnt = *(const int*)tab;
    if (!cnt) return;
    const long long* sg = (const long long*)(tab + 8); // prefill 路径: off 槽存全局命中序号
    int col = blockIdx.x * 128 + threadIdx.x;
    float v = 0;
    for (int i = 0; i < cnt; i++) v += YP[(uint64_t)sg[i] * 6144 + col];
    Y[(uint64_t)t * 6144 + col] += v;
}

// ---- DSA indexer (top-2048 稀疏选择) ----

// fp8 e4m3 + 128x128 块 scale 反量化为 f16 (加载时一次): W [n][k], S [n/128][k/128]; grid n, block 128
__global__ void __launch_bounds__(128) k_dq_fp8b(const uint8_t* W, const float* S, int k, __half* out) {
    int row = blockIdx.x;
    const uint8_t* r = W + (uint64_t)row * k;
    const float* srow = S + (uint64_t)(row >> 7) * (k >> 7);
    for (int i = threadIdx.x; i < k; i += 128) out[(uint64_t)row * k + i] = __float2half(fp8f(r[i]) * srow[i >> 7]);
}

__global__ void k_f2fp8(const float* in, uint8_t* out, int n) { // 调试: 批量 f32 -> e4m3 (验证 numpy 模拟用)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = f2fp8(in[i]);
}

__global__ void k_fill_rnd(uint8_t* p, uint64_t n) { // 压测用伪随机 e4m3 (指数位压低避免 fp16 溢出, 无 NaN 码)
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u;
        h ^= h >> 16;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = (uint8_t)(h & 0x77);
    }
}

// indexer 每 token 后处理, grid 33 x 128: block0 = k 的 LayerNorm(带 bias, eps 1e-6) + 前 64 维 rope + fp8 入缓存;
// block 1..32 = q 各头前 64 维 rope + f16 化 (rope 与主注意力同款: interleave 读入去交织写出, q/k 同构所以点积不变)
__global__ void __launch_bounds__(128) k_idx_post(const float* kraw, const float* qraw, const float* lnw, const float* lnb, uint8_t* kc, __half* qh, const int* posp) {
    int pos = *posp, tid = threadIdx.x;
    if (blockIdx.x == 0) {
        __shared__ float red[4];
        __shared__ float v[IDX_HD];
        float x = kraw[tid];
        float mean = block_sum<128>(x, red) * (1.0f / IDX_HD);
        float d = x - mean;
        float var = block_sum<128>(d * d, red) * (1.0f / IDX_HD);
        v[tid] = d * rsqrtf(var + 1e-6f) * lnw[tid] + lnb[tid];
        __syncthreads();
        uint8_t* row = kc + (uint64_t)pos * IDX_HD;
        if (tid < 32) {
            float inv = powf(THETA, -2.0f * tid / ROPE);
            float c = cosf(pos * inv), s = sinf(pos * inv);
            float x0 = v[2 * tid], x1 = v[2 * tid + 1];
            row[tid] = f2fp8(x0 * c - x1 * s);
            row[tid + 32] = f2fp8(x1 * c + x0 * s);
        } else if (tid >= 64) row[tid] = f2fp8(v[tid]);
        return;
    }
    int h = blockIdx.x - 1;
    const float* qr = qraw + h * IDX_HD;
    __half* qo = qh + h * IDX_HD;
    if (tid < 32) {
        float inv = powf(THETA, -2.0f * tid / ROPE);
        float c = cosf(pos * inv), s = sinf(pos * inv);
        float x0 = qr[2 * tid], x1 = qr[2 * tid + 1];
        qo[tid] = __float2half(x0 * c - x1 * s);
        qo[tid + 32] = __float2half(x1 * c + x0 * s);
    } else if (tid >= 64) qo[tid] = __float2half(qr[tid]);
}

__global__ void __launch_bounds__(128) k_idx_score(const uint8_t* kc, const __half* qh, const float* w32, const int* posp, float* out) {
    int n_tok = *posp + 1;
    if (n_tok <= TOPSEL) return;
    idx_score_mma_body<32>(kc, qh, w32, n_tok, out, 0, 1);
}

// 批量版: grid (g, 1, ceil(nq/2)), 每 block 处理 2 个 query (64 列); 分数区按子批内序号分段 (scstride f32)
__global__ void __launch_bounds__(128) k_idx_score_pf(const uint8_t* kc, const __half* QH, const float* W32, const int* pospf, int qoff, int nq, float* SC, uint64_t scstride) {
    int q0 = blockIdx.z * 2;
    int nqb = nq - q0 < 2 ? nq - q0 : 2;
    int q = qoff + q0;
    int n_tok = pospf[q + nqb - 1] + 1; // 组内最大 n_tok (pos 递增); 组内更早 query 的多余分数无害 (topk 只读自己的 n_tok 范围)
    if (n_tok <= TOPSEL) return;
    idx_score_mma_body<64>(kc, QH + (uint64_t)q * IDX_NH * IDX_HD, W32 + (uint64_t)q * IDX_NH, n_tok, SC + (uint64_t)q0 * scstride, scstride, nqb);
}

// ---- top-2048 精确 radix select (3 轮 11/11/10 bit + 有序压缩, 全确定性; n_tok<=2048 整链早退) ----
// state u32[8]: [0] 前缀 (逐轮左移拼接, 第 3 轮后为完整阈值 key) [1] k_rem (轮内剩余名额, 最终 = 需取的等值个数) [4] 大于阈值的总数
__device__ __forceinline__ uint32_t fkey(float f) { // f32 -> 保序 u32
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
constexpr int TK_CHK = 8192; // 压缩分块 (块内有序写, 块间按前缀和拼接)

__device__ __forceinline__ void tk_zero_body(int* hist, uint32_t* st) {
    for (int i = threadIdx.x; i < 5120; i += 256) hist[i] = 0;
    if (threadIdx.x == 0) { st[0] = 0; st[1] = TOPSEL; st[4] = 0; }
}

__global__ void k_tk_zero(int* hist, uint32_t* st, const int* posp) { // hist 三轮共 5120 i32
    if (*posp + 1 <= TOPSEL) return;
    tk_zero_body(hist, st);
}

__global__ void k_tk_zero_pf(int* HIST, uint32_t* ST, const int* pospf, int qoff) { // grid (1,1,nq)
    int z = blockIdx.z;
    if (pospf[qoff + z] + 1 <= TOPSEL) return;
    tk_zero_body(HIST + z * 5120, ST + z * 8);
}

// round 0/1/2: 对 (前缀匹配的) score 做 2048/2048/1024 bin 直方图; grid 固定 + stride, smem 原子再汇到全局
__device__ __forceinline__ void tk_hist_body(const float* sc, int n_tok, int* hist, const uint32_t* st, int round) {
    __shared__ int lh[2048];
    int nb = round == 2 ? 1024 : 2048;
    for (int i = threadIdx.x; i < nb; i += 256) lh[i] = 0;
    __syncthreads();
    uint32_t pfx = st[0];
    for (int t = blockIdx.x * 256 + threadIdx.x; t < n_tok; t += gridDim.x * 256) {
        uint32_t key = fkey(sc[t]);
        if (round == 0) atomicAdd(&lh[key >> 21], 1);
        else if (round == 1) { if ((key >> 21) == pfx) atomicAdd(&lh[(key >> 10) & 0x7FF], 1); }
        else { if ((key >> 10) == pfx) atomicAdd(&lh[key & 0x3FF], 1); }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nb; i += 256) if (lh[i]) atomicAdd(&hist[i], lh[i]);
}

__global__ void __launch_bounds__(256) k_tk_hist(const float* sc, const int* posp, int* hist, const uint32_t* st, int round) {
    int n_tok = *posp + 1;
    if (n_tok <= TOPSEL) return;
    tk_hist_body(sc, n_tok, hist, st, round);
}

__global__ void __launch_bounds__(256) k_tk_hist_pf(const float* SC, uint64_t scstride, const int* pospf, int qoff, int* HIST, const uint32_t* ST, int round) {
    int z = blockIdx.z, n_tok = pospf[qoff + z] + 1;
    if (n_tok <= TOPSEL) return;
    tk_hist_body(SC + z * scstride, n_tok, HIST + z * 5120, ST + z * 8, round);
}

// 单 block 选 bin: 后缀和 S(b) = Σ_{b'>=b} hist, 取最大的 b 使 S(b) >= k_rem; 前缀拼接, k_rem/gt 更新
__device__ __forceinline__ void tk_pick_body(const int* hist, uint32_t* st, int nbins, int shift) {
    __shared__ int sh[2048];
    __shared__ int psum[256];
    int tid = threadIdx.x, per = nbins / 256;
    int base = tid * per, loc = 0;
    for (int i = 0; i < per; i++) { sh[base + i] = hist[base + i]; loc += hist[base + i]; }
    psum[tid] = loc;
    __syncthreads();
    if (tid == 0) { // 线程段后缀和 (256 项, 串行即可)
        int acc = 0;
        for (int i = 255; i >= 0; i--) { acc += psum[i]; psum[i] = acc; }
    }
    __syncthreads();
    int krem = (int)st[1];
    int suf = tid == 255 ? 0 : psum[tid + 1]; // 本段之后的总和
    for (int i = per - 1; i >= 0; i--) { // 段内从高到低: suf = S(b+1)
        int b = base + i, s = suf + sh[b];
        if (s >= krem && suf < krem) { // 唯一命中
            st[0] = (st[0] << shift) | (uint32_t)b;
            st[1] = (uint32_t)(krem - suf);
            atomicAdd(&st[4], (uint32_t)suf); // 累计大于阈值的个数 (更高 bin 全选)
        }
        suf = s;
    }
}

__global__ void __launch_bounds__(256) k_tk_pick(const int* hist, uint32_t* st, const int* posp, int nbins, int shift) {
    if (*posp + 1 <= TOPSEL) return;
    tk_pick_body(hist, st, nbins, shift);
}

__global__ void __launch_bounds__(256) k_tk_pick_pf(const int* HIST, uint32_t* ST, const int* pospf, int qoff, int nbins, int shift, int roff) { // grid (1,1,nq); roff = 本轮 hist 区内偏移
    int z = blockIdx.z;
    if (pospf[qoff + z] + 1 <= TOPSEL) return;
    tk_pick_body(HIST + z * 5120 + roff, ST + z * 8, nbins, shift);
}

// 分块计数: 每块 (8192 token) 的 >阈值 / ==阈值 个数 -> cnt[2*ch], cnt[2*ch+1]
__device__ __forceinline__ void tk_cnt_body(const float* sc, int n_tok, const uint32_t* st, int* cnt) {
    __shared__ int red2[2];
    uint32_t thr = st[0];
    int nch = (n_tok + TK_CHK - 1) / TK_CHK;
    for (int ch = blockIdx.x; ch < nch; ch += gridDim.x) {
        int t0 = ch * TK_CHK, t1 = t0 + TK_CHK < n_tok ? t0 + TK_CHK : n_tok;
        int g = 0, e = 0;
        for (int t = t0 + threadIdx.x; t < t1; t += 256) {
            uint32_t key = fkey(sc[t]);
            g += key > thr;
            e += key == thr;
        }
        for (int o = 16; o > 0; o >>= 1) { g += __shfl_xor_sync(0xffffffffu, g, o); e += __shfl_xor_sync(0xffffffffu, e, o); }
        if (threadIdx.x == 0) { red2[0] = 0; red2[1] = 0; }
        __syncthreads();
        if ((threadIdx.x & 31) == 0) { atomicAdd(&red2[0], g); atomicAdd(&red2[1], e); }
        __syncthreads();
        if (threadIdx.x == 0) { cnt[2 * ch] = red2[0]; cnt[2 * ch + 1] = red2[1]; }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_tk_cnt(const float* sc, const int* posp, const uint32_t* st, int* cnt) {
    int n_tok = *posp + 1;
    if (n_tok <= TOPSEL) return;
    tk_cnt_body(sc, n_tok, st, cnt);
}

__global__ void __launch_bounds__(256) k_tk_cnt_pf(const float* SC, uint64_t scstride, const int* pospf, int qoff, const uint32_t* ST, int* CNT, int cntstride) {
    int z = blockIdx.z, n_tok = pospf[qoff + z] + 1;
    if (n_tok <= TOPSEL) return;
    tk_cnt_body(SC + z * scstride, n_tok, ST + z * 8, CNT + z * cntstride);
}

__device__ __forceinline__ void tk_scan_body(const int* cnt, int* off, uint32_t* st, int n_tok) { // 单线程前缀和 (块数 <= ~300)
    if (threadIdx.x || blockIdx.x) return;
    int nch = (n_tok + TK_CHK - 1) / TK_CHK, g = 0, e = 0;
    for (int ch = 0; ch < nch; ch++) {
        off[2 * ch] = g;
        off[2 * ch + 1] = e;
        g += cnt[2 * ch];
        e += cnt[2 * ch + 1];
    }
    st[4] = (uint32_t)g; // 大于阈值总数 (与 pick 累计一致, 以此为准)
}

__global__ void k_tk_scan(const int* cnt, int* off, uint32_t* st, const int* posp) {
    int n_tok = *posp + 1;
    if (n_tok <= TOPSEL) return;
    tk_scan_body(cnt, off, st, n_tok);
}

__global__ void k_tk_scan_pf(const int* CNT, int* OFF, uint32_t* ST, const int* pospf, int qoff, int cntstride) { // grid (1,1,nq)
    int z = blockIdx.z, n_tok = pospf[qoff + z] + 1;
    if (n_tok <= TOPSEL) return;
    tk_scan_body(CNT + z * cntstride, OFF + z * cntstride, ST + z * 8, n_tok);
}

// 有序压缩写 sel: 块内按 t 升序 (线程局部段 + 块内扫描), >阈值 写 [off_g..), ==阈值 写 total_gt + off_e.. 且总位置 < 2048
__device__ __forceinline__ void tk_write_body(const float* sc, int n_tok, const uint32_t* st, const int* off, int* sel) {
    __shared__ int pg[256], pe[256];
    uint32_t thr = st[0];
    int tgt = (int)st[4];
    int nch = (n_tok + TK_CHK - 1) / TK_CHK;
    for (int ch = blockIdx.x; ch < nch; ch += gridDim.x) {
        int t0 = ch * TK_CHK, t1 = t0 + TK_CHK < n_tok ? t0 + TK_CHK : n_tok;
        int base = t0 + threadIdx.x * 32, lim = base + 32 < t1 ? base + 32 : t1; // 每线程 32 连续 token, 保序
        int g = 0, e = 0;
        for (int t = base; t < lim; t++) {
            uint32_t key = fkey(sc[t]);
            g += key > thr;
            e += key == thr;
        }
        pg[threadIdx.x] = g;
        pe[threadIdx.x] = e;
        __syncthreads();
        if (threadIdx.x == 0) { // 串行扫 256 项足够快
            int ag = 0, ae = 0;
            for (int i = 0; i < 256; i++) { int tg = pg[i], te = pe[i]; pg[i] = ag; pe[i] = ae; ag += tg; ae += te; }
        }
        __syncthreads();
        int wg = off[2 * ch] + pg[threadIdx.x], we = off[2 * ch + 1] + pe[threadIdx.x];
        for (int t = base; t < lim; t++) {
            uint32_t key = fkey(sc[t]);
            if (key > thr) sel[wg++] = t;
            else if (key == thr) { int p = tgt + we++; if (p < TOPSEL) sel[p] = t; }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_tk_write(const float* sc, const int* posp, const uint32_t* st, const int* off, int* sel) {
    int n_tok = *posp + 1;
    if (n_tok <= TOPSEL) return;
    tk_write_body(sc, n_tok, st, off, sel);
}

__global__ void __launch_bounds__(256) k_tk_write_pf(const float* SC, uint64_t scstride, const int* pospf, int qoff, const uint32_t* ST, const int* OFF, int cntstride, int* SEL) {
    int z = blockIdx.z, n_tok = pospf[qoff + z] + 1;
    if (n_tok <= TOPSEL) return;
    tk_write_body(SC + z * scstride, n_tok, ST + z * 8, OFF + z * cntstride, SEL + (uint64_t)(qoff + z) * TOPSEL);
}

// 批量 indexer 后处理: grid (33, T), pos = pospf[t]; KRAW [T][128], QRAW [T][4096], QH [T][4096]
__global__ void __launch_bounds__(128) k_idx_post_pf(const float* KRAW, const float* QRAW, const float* lnw, const float* lnb, uint8_t* kc, __half* QH, const int* pospf) {
    int t = blockIdx.y, pos = pospf[t], tid = threadIdx.x;
    const float* kraw = KRAW + (uint64_t)t * IDX_HD;
    const float* qraw = QRAW + (uint64_t)t * IDX_NH * IDX_HD;
    __half* qh = QH + (uint64_t)t * IDX_NH * IDX_HD;
    if (blockIdx.x == 0) {
        __shared__ float red[4];
        __shared__ float v[IDX_HD];
        float x = kraw[tid];
        float mean = block_sum<128>(x, red) * (1.0f / IDX_HD);
        float d = x - mean;
        float var = block_sum<128>(d * d, red) * (1.0f / IDX_HD);
        v[tid] = d * rsqrtf(var + 1e-6f) * lnw[tid] + lnb[tid];
        __syncthreads();
        uint8_t* row = kc + (uint64_t)pos * IDX_HD;
        if (tid < 32) {
            float inv = powf(THETA, -2.0f * tid / ROPE);
            float c = cosf(pos * inv), s = sinf(pos * inv);
            float x0 = v[2 * tid], x1 = v[2 * tid + 1];
            row[tid] = f2fp8(x0 * c - x1 * s);
            row[tid + 32] = f2fp8(x1 * c + x0 * s);
        } else if (tid >= 64) row[tid] = f2fp8(v[tid]);
        return;
    }
    int h = blockIdx.x - 1;
    const float* qr = qraw + h * IDX_HD;
    __half* qo = qh + h * IDX_HD;
    if (tid < 32) {
        float inv = powf(THETA, -2.0f * tid / ROPE);
        float c = cosf(pos * inv), s = sinf(pos * inv);
        float x0 = qr[2 * tid], x1 = qr[2 * tid + 1];
        qo[tid] = __float2half(x0 * c - x1 * s);
        qo[tid + 32] = __float2half(x1 * c + x0 * s);
    } else if (tid >= 64) qo[tid] = __float2half(qr[tid]);
}

// logits 统计 (采样快路径): 文本段 [0, N_TEXT) 的 max 与 sum(exp((l-max)*itemp)), itemp 在 dyn[3] (float bits)
// 三连发固定 128 block: k_lstat1 (分块 max, 顺带清 S) -> k_lstat2 (块间 max + 分块 exp 求和原子加) -> k_lstat_wb (回写映射 pinned 尾区)
__global__ void k_lstat1(const float* l, float* blkmax, double* S) {
    const int N_TEXT = 154820;
    __shared__ float sm[256];
    float m = -1e30f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < N_TEXT; i += 128 * 256) m = fmaxf(m, l[i]);
    sm[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    if (!threadIdx.x) blkmax[blockIdx.x] = sm[0];
    if (!blockIdx.x && !threadIdx.x) *S = 0;
}

__global__ void k_lstat2(const float* l, const float* blkmax, const int* dyn, float* mxout, double* S) {
    const int N_TEXT = 154820;
    __shared__ float sm[128];
    __shared__ double sd[256];
    if (threadIdx.x < 128) sm[threadIdx.x] = blkmax[threadIdx.x];
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    float mx = sm[0];
    float itemp = __int_as_float(dyn[3]);
    double a = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < N_TEXT; i += 128 * 256) a += (double)expf((l[i] - mx) * itemp);
    sd[threadIdx.x] = a;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) sd[threadIdx.x] += sd[threadIdx.x + s];
        __syncthreads();
    }
    if (!threadIdx.x) atomicAdd(S, sd[0]);
    if (!blockIdx.x && !threadIdx.x) *mxout = mx;
}

__global__ void k_lstat_wb(const float* mx, const double* S, float* tail) { // tail = pinned 尾区: [2] mx, [4..5] S (double)
    tail[2] = *mx;
    *(double*)(tail + 4) = *S;
}

} // extern "C"
} // namespace
