// GLM-5.3 CUDA kernel (里程碑1: 正确性优先, 单 token decode), 只编译 device 代码, host 用 driver API 按名字加载
#include <cstdint>
#include <cuda_fp16.h>

namespace {

constexpr float THETA = 8e6f;
constexpr int N_HEAD = 64, QK_NOPE = 192, ROPE = 64, QK_HD = 256, V_HD = 256, KV_LORA = 512, KV_DIM = 576, KVB_ROW = 448; // kv_b 每头 448 行 (192 k_nope + 256 v)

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

// x[n] f32 += a (可空), y[n] f16 = rmsnorm(x) * w(f32); 单 block
__global__ void __launch_bounds__(1024) k_add_norm(float* x, const float* a, const float* w, __half* y, int n, float eps) {
    __shared__ float red[32];
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) {
        float v = x[i] + (a ? a[i] : 0.0f);
        if (a) x[i] = v;
        ss += v * v;
    }
    ss = block_sum<1024>(ss, red);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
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

__global__ void k_embed(const __half* E, int token, float* x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __half2float(E[(uint64_t)token * n + i]);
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

// w4a8: y[row] = (acc?y:0) + wgt * Σ_g fp16c(s_w[g]) * sx[g] * Σ_i (nib-8)*qx; 每 warp 一行, 半 warp 处理一组 (16 个 u32)
__global__ void __launch_bounds__(128) k_gemv_w4a8(const uint32_t* P, const uint16_t* S, const int8_t* qx, const float* sx, int k, int n, float* y, float wgt, int acc_flag) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, half_id = lane >> 4, hl = lane & 15;
    if (row >= n) return;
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
    if (lane == 0) y[row] = (acc_flag ? y[row] : 0.0f) + wgt * acc;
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

// rope (interleave 读入, 去交织写出, 与官方 bit 一致): 行 h<64 处理 q[h*256+192..255] 原地; h==64 处理 kva[512..575] 并写 f16 到 cache_row[512..]
// 一个 warp 一行 (32 对); 同时 lane<16 把本行无关的... (无); cache_row 为该层该位置的 [576] f16
__global__ void __launch_bounds__(32) k_rope(float* q, const float* kva, __half* cache_row, int pos) {
    int h = blockIdx.x, lane = threadIdx.x;
    float inv = powf(THETA, -2.0f * lane / ROPE);
    float c = cosf(pos * inv), s = sinf(pos * inv);
    if (h < N_HEAD) {
        float* r = q + h * QK_HD + QK_NOPE;
        float x0 = r[2 * lane], x1 = r[2 * lane + 1];
        __syncwarp();
        r[lane] = x0 * c - x1 * s;
        r[lane + 32] = x1 * c + x0 * s;
        return;
    }
    float x0 = kva[KV_LORA + 2 * lane], x1 = kva[KV_LORA + 2 * lane + 1];
    cache_row[KV_LORA + lane] = __float2half(x0 * c - x1 * s);
    cache_row[KV_LORA + lane + 32] = __float2half(x1 * c + x0 * s);
}

// q_comb[h][576] = [ W_uk[h]^T @ q_nope[h] (512) | q_rope[h] (64) ]; kvb: f16 [64*448][512]
__global__ void __launch_bounds__(128) k_q_latent(const __half* kvb, const float* q, float* q_comb) {
    int h = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    if (j < KV_LORA) {
        const __half* W = kvb + (uint64_t)h * KVB_ROW * KV_LORA;
        float acc = 0;
        for (int i = 0; i < QK_NOPE; i++) acc += __half2float(W[(uint64_t)i * KV_LORA + j]) * q[h * QK_HD + i];
        q_comb[h * KV_DIM + j] = acc;
    }
    if (blockIdx.x == 0 && threadIdx.x < ROPE) q_comb[h * KV_DIM + KV_LORA + threadIdx.x] = q[h * QK_HD + QK_NOPE + threadIdx.x];
}

// 全注意力 (里程碑1, ctx<=2048 与 DSA 等价): 每 block 一个头; smem: q[576] + scores[n_tok]
__global__ void __launch_bounds__(128) k_attn(const __half* cache, const float* q_comb, float* o_latent, int n_tok, float scale) {
    extern __shared__ float sm[]; // [576 q] [n_tok scores]
    __shared__ float red[4];
    int h = blockIdx.x, tid = threadIdx.x;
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

// attn_out[h*256+r] f16 = W_uv[h] 第 r 行 (kvb 行 h*448+192+r) @ o_latent[h]
__global__ void __launch_bounds__(128) k_attn_uv(const __half* kvb, const float* o_latent, __half* attn_out) {
    int h = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const __half* row = kvb + ((uint64_t)h * KVB_ROW + QK_NOPE + r) * KV_LORA;
    float acc = 0;
    for (int j = lane; j < KV_LORA; j += 32) acc += __half2float(row[j]) * o_latent[h * KV_LORA + j];
    acc = warp_sum(acc);
    if (lane == 0) attn_out[h * V_HD + r] = __float2half(acc);
}

} // extern "C"
} // namespace
