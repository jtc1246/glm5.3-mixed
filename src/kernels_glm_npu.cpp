// GLM-5.3 专家 FFN 的 Ascend C kernel (310P), 自 qwen_npu/kernels_npu.cpp 提取/变换生成
// matmul 走 cube: 权重为 repack.h 的 fractal 量化布局 (I8F/I4SF 等), 向量单元反量化到 fp16, mmad fp16 累加 fp32
// k_gemm 统一 decode (m=1, x 为 f32 向量) 和 prefill (m<=256, x 由 k_pack_x 转 fp16 zZ 布局)
// attention: KV cache q8 (u8+per-128 fp16 scale), 反量化 fp16 后 Q·K^T / P·V 走 fp16 mmad (k_attn/k_attn_merge)
// 其余 kernel (DeltaNet/conv/norm 等) 全 fp32 向量计算; 激活均为 GM 上的 fp32
#include "kernel_operator.h"

using AscendC::LocalTensor;
using AscendC::GlobalTensor;
using AscendC::RoundMode;
using AscendC::HardEvent;

namespace {

#ifndef QWEN_TP
#define QWEN_TP 1 // 张量并行芯片数, 2 时所有 head 维度减半 (每芯一半 head)
#endif
constexpr int D = 5120, FF = 17408;
constexpr int N_HEAD = 24 / QWEN_TP, N_KV = 4 / QWEN_TP, HD = 256;
constexpr int LK = 16 / QWEN_TP, LV = 48 / QWEN_TP, LHD = 128;
constexpr int KEY_DIM = LK * LHD, V_DIM = LV * LHD, QKV_DIM = 2 * KEY_DIM + V_DIM;
constexpr int Q_DIM = N_HEAD * HD * 2, KV_DIM = N_KV * HD;
constexpr int QKVZ = QKV_DIM + V_DIM; // DeltaNet 的 qkv+z 合并矩阵每 token 输出宽度
constexpr int QKVC = Q_DIM + 2 * KV_DIM; // 全注意力 q+k+v 合并矩阵每 token 输出宽度
constexpr float EPS = 1e-6f;
constexpr uint64_t FULL = 0xffffffffffffffffULL;
enum { FMT_F32 = 0, FMT_I8 = 1, FMT_I8B = 2, FMT_I4 = 3, FMT_I8F = 4, FMT_I8BF = 5, FMT_I4F = 6, FMT_I4SF = 7 };

__aicore__ inline int pad64i(int x) { return (x + 63) / 64 * 64; }

// doorbell: host 用 4B memcpy 轮询标志位替代 launch/sync 的完成上报链路 (实测往返 12us vs 26us, 见 tests/npu_doorbell)
// flags 布局 (int32, 每槽独占 64B cacheline): [0] host 写的门槛 seq, [16+16b] block b 写的完成 seq
// GM 标量读必须 volatile + 每次 dcci, 否则编译器提升出循环 / 读到缓存旧值 (两个都实测踩过)
__aicore__ inline void db_gate(GM_ADDR flags, int32_t seq) { // 段首自旋等 host 的 doorbell
    if (!seq) return;
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer((__gm__ int32_t*)flags);
    while (true) {
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(g);
        if (*(__gm__ volatile int32_t*)flags >= seq) return;
    }
}

__aicore__ inline void db_done(GM_ADDR flags, int32_t seq) { // 段尾本 block 写完成 seq (调用前需 PIPE_ALL)
    if (!seq) return;
    __gm__ volatile int32_t* p = (__gm__ volatile int32_t*)flags + 16 + AscendC::GetBlockIdx() * 16;
    *p = seq;
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer((__gm__ int32_t*)p);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(g);
}


// 层首门铃: 所有 block 自旋到 host 写入 seq, 流内后续 kernel 因顺序执行被挡住
extern "C" __global__ __aicore__ void k_db_gate(GM_ADDR flags, int32_t seq) { db_gate(flags, seq); }

// BAR 标志页探测用: 把 base 起 npages 个 4KB 页填成 tag (页首 u64 = tag + 页号 + 1), 8 核分摊 (~0.5s/47GB);
// tag 从 seed 推导, 公式与 bar.h 的 probe_tag 逐位一致; 权重加载随后覆盖 (洞槽除外)
extern "C" __global__ __aicore__ void k_tagfill(GM_ADDR base, int32_t npages, int32_t seed)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 48 * 1024);
    LocalTensor<int32_t> st = tb.Get<uint8_t>().ReinterpretCast<int32_t>(); // [12 页][1024 i32]
    uint64_t z = (uint64_t)(uint32_t)seed * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A5ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    uint64_t tag = z ^ (z >> 31);
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int per = (npages + cores - 1) / cores;
    int p0 = core * per, p1 = p0 + per < npages ? p0 + per : npages;
    AscendC::SetVectorMask<float>(0x5555555555555555ULL, 0x5555555555555555ULL); // 偶 lane = tag 低 32 位
    AscendC::Duplicate<int32_t, false>(st, (int32_t)(uint32_t)tag, FULL, 192, 1, 8);
    AscendC::SetVectorMask<float>(0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAAAULL); // 奇 lane = 高 32 位
    AscendC::Duplicate<int32_t, false>(st, (int32_t)(uint32_t)(tag >> 32), FULL, 192, 1, 8);
    AscendC::SetVectorMask<float>(FULL, FULL);
    AscendC::PipeBarrier<PIPE_ALL>();
    GlobalTensor<int32_t> gb;
    gb.SetGlobalBuffer((__gm__ int32_t*)base, (uint64_t)npages * 1024);
    for (int p = p0; p < p1; p += 12) {
        int np = p1 - p < 12 ? p1 - p : 12;
        for (int j = 0; j < np; j++) { // 页首 u64 = tag + 全局页号 + 1
            uint64_t hv = tag + (uint64_t)(p + j) + 1;
            st.SetValue(j * 1024, (int32_t)(uint32_t)hv);
            st.SetValue(j * 1024 + 1, (int32_t)(uint32_t)(hv >> 32));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gb[(uint64_t)p * 1024], st, np * 1024);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void k_qx8(GM_ADDR x, GM_ADDR xrep, GM_ADDR xaux, int32_t k)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 230 * 1024);
    LocalTensor<uint8_t> ub = tb.Get<uint8_t>();
    int KS = k / 128, KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH;
    // 多核: 按 4-组块 (quad, 512B, 旋转副本的单位) 分核, 每核处理自己的组段 [g0, g0+ng), 逐组独立所以结果与单核逐位一致
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int NQ = KS / 4, rem = NQ % cores;
    int nq = NQ / cores + (core < rem ? 1 : 0);
    if (nq == 0) return;
    int q0 = core * (NQ / cores) + (core < rem ? core : rem);
    int g0 = q0 * 4, ng = nq * 4, kl = ng * 128; // 本核元素范围 [g0*128, g0*128+kl)
    // UB: xf f32 70KB | ab f32 70KB (abs/v/求和复用) | xh half 35KB | m64 [ng][64]f32 35KB | xu u8 17.5KB | sc 小量 (都按本核份额使用)
    LocalTensor<float> xf = ub.ReinterpretCast<float>();
    LocalTensor<float> ab = ub[71680].ReinterpretCast<float>();
    LocalTensor<half> xh = ub[143360].ReinterpretCast<half>();
    LocalTensor<float> m64 = ub[178688].ReinterpretCast<float>();
    LocalTensor<uint8_t> xu = ub[214016];
    LocalTensor<float> sc = ub[231936].ReinterpretCast<float>(); // 到 235520 只有 896 f32: amax/sx/... 分开放
    LocalTensor<float> amax = sc; // [ng<=136]
    LocalTensor<float> sx = sc[160];
    LocalTensor<float> c127 = sc[320];
    LocalTensor<float> tt = sc[480]; // sinv -> 组和 -> ncx1
    LocalTensor<float> nc2 = sc[640];
    LocalTensor<float> sinvd = m64; // [ng][8] 借 m64 区
    GlobalTensor<float> gx, ga;
    GlobalTensor<uint8_t> gr;
    gx.SetGlobalBuffer((__gm__ float*)x, k);
    gr.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    AscendC::DataCopy(xf, gx[g0 * 128], kl);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetVectorMask<float>(FULL, FULL);
    AscendC::Abs(ab, xf, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16)); // 组内两半逐元素 max
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(ab, m64, ng, 64, 1, 1, 8); // [ng][8] (借 ab 区, abs 已折叠进 m64)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(amax, ab, (ng + 7) / 8, 64, 1, 1, 8); // [ng]; ng 非 8 倍数时尾组是垃圾, 不被消费
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(amax, amax, 1e-30f, ng);
    AscendC::Duplicate(c127, 127.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(sx, amax, 1.0f / 127.0f, ng);
    AscendC::Div(tt, c127, amax, ng); // sinv
    AscendC::PipeBarrier<PIPE_V>();
    sinvd = m64; // [ng][8], m64 的 amax 内容已消费
    AscendC::Brcb(sinvd, tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1); // 每 repeat 半组 (64), src1 块内复用, 每 repeat 前进一块
    AscendC::Mul<float, false>(ab, xf, sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::Mul<float, false>(ab[64], xf[64], sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::PipeBarrier<PIPE_V>();
    // f32 域 RINT 取整, 整数链全程精确 (与 host lrintf 逐字节一致)
    AscendC::Cast(xf.ReinterpretCast<int32_t>(), ab, RoundMode::CAST_RINT, kl); // x 已消费, 借 xf 放 i32
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, xf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ab, ab, 128.0f, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, ab, RoundMode::CAST_NONE, kl); // 整数 <=255, 精确
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xu, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, xu, RoundMode::CAST_NONE, kl); // u8 -> half (精确), 求 Sx
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(tt, m64, 64, ng, 1, 1, 8); // sum(xu) 每组
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tt, tt, -16384.0f, ng); // Sx = sum - 128*128
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tt, tt, -8.0f, ng);
    AscendC::Muls(nc2, sx, -128.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tt, tt, sx, ng); // -8*Sx*sx
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<float> aux = ab; // [ng*8*3] f32, ab 区已消费完
    // ng 非 8 倍数时每段尾部 Brcb 多写的垃圾被下一段覆盖 (段按顺序写), 第三段尾部不在拷贝范围
    AscendC::Brcb(aux, sx, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 8], tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 16], nc2, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(ga[g0 * 8], aux, ng * 8); // 三段在 GM 里按 [3][KS][8] 分布, 分三次写本核区间
    AscendC::DataCopy(ga[KS * 8 + g0 * 8], aux[(uint32_t)ng * 8], ng * 8);
    AscendC::DataCopy(ga[2 * KS * 8 + g0 * 8], aux[(uint32_t)ng * 16], ng * 8);
    for (int q = q0, qe = q0 + nq; q < qe;) { // 旋转副本: 逐 half 段写 (half 边界是 quad 边界)
        int h = q * 4 / KSH;
        int he = (h + 1) * (KSH / 4);
        int qn = (qe < he ? qe : he) - q;
        for (int c = 0; c < 4; c++) // 副本 c: 半内组 g'=4j+c 的 128B 放到 512*j
            AscendC::DataCopy(gr[(uint64_t)(h * 4 + c) * khalf + (uint64_t)(q - h * (KSH / 4)) * 512], xu[((q - q0) * 4 + c) * 128], AscendC::DataCopyParams((uint16_t)qn, 4, 12, 12));
        q += qn;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}


extern "C" __global__ __aicore__ void k_qx8g(GM_ADDR x, GM_ADDR xrep, GM_ADDR xaux, int32_t k, GM_ADDR flags, int32_t gate_seq)
{
    db_gate(flags, gate_seq);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 230 * 1024);
    LocalTensor<uint8_t> ub = tb.Get<uint8_t>();
    int KS = k / 128, KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH;
    // 多核: 按 4-组块 (quad, 512B, 旋转副本的单位) 分核, 每核处理自己的组段 [g0, g0+ng), 逐组独立所以结果与单核逐位一致
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int NQ = KS / 4, rem = NQ % cores;
    int nq = NQ / cores + (core < rem ? 1 : 0);
    if (nq == 0) return;
    int q0 = core * (NQ / cores) + (core < rem ? core : rem);
    int g0 = q0 * 4, ng = nq * 4, kl = ng * 128; // 本核元素范围 [g0*128, g0*128+kl)
    // UB: xf f32 70KB | ab f32 70KB (abs/v/求和复用) | xh half 35KB | m64 [ng][64]f32 35KB | xu u8 17.5KB | sc 小量 (都按本核份额使用)
    LocalTensor<float> xf = ub.ReinterpretCast<float>();
    LocalTensor<float> ab = ub[71680].ReinterpretCast<float>();
    LocalTensor<half> xh = ub[143360].ReinterpretCast<half>();
    LocalTensor<float> m64 = ub[178688].ReinterpretCast<float>();
    LocalTensor<uint8_t> xu = ub[214016];
    LocalTensor<float> sc = ub[231936].ReinterpretCast<float>(); // 到 235520 只有 896 f32: amax/sx/... 分开放
    LocalTensor<float> amax = sc; // [ng<=136]
    LocalTensor<float> sx = sc[160];
    LocalTensor<float> c127 = sc[320];
    LocalTensor<float> tt = sc[480]; // sinv -> 组和 -> ncx1
    LocalTensor<float> nc2 = sc[640];
    LocalTensor<float> sinvd = m64; // [ng][8] 借 m64 区
    GlobalTensor<float> gx, ga;
    GlobalTensor<uint8_t> gr;
    gx.SetGlobalBuffer((__gm__ float*)x, k);
    gr.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    AscendC::DataCopy(xf, gx[g0 * 128], kl);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetVectorMask<float>(FULL, FULL);
    AscendC::Abs(ab, xf, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16)); // 组内两半逐元素 max
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(ab, m64, ng, 64, 1, 1, 8); // [ng][8] (借 ab 区, abs 已折叠进 m64)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(amax, ab, (ng + 7) / 8, 64, 1, 1, 8); // [ng]; ng 非 8 倍数时尾组是垃圾, 不被消费
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(amax, amax, 1e-30f, ng);
    AscendC::Duplicate(c127, 127.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(sx, amax, 1.0f / 127.0f, ng);
    AscendC::Div(tt, c127, amax, ng); // sinv
    AscendC::PipeBarrier<PIPE_V>();
    sinvd = m64; // [ng][8], m64 的 amax 内容已消费
    AscendC::Brcb(sinvd, tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1); // 每 repeat 半组 (64), src1 块内复用, 每 repeat 前进一块
    AscendC::Mul<float, false>(ab, xf, sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::Mul<float, false>(ab[64], xf[64], sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::PipeBarrier<PIPE_V>();
    // f32 域 RINT 取整, 整数链全程精确 (与 host lrintf 逐字节一致)
    AscendC::Cast(xf.ReinterpretCast<int32_t>(), ab, RoundMode::CAST_RINT, kl); // x 已消费, 借 xf 放 i32
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, xf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ab, ab, 128.0f, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, ab, RoundMode::CAST_NONE, kl); // 整数 <=255, 精确
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xu, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, xu, RoundMode::CAST_NONE, kl); // u8 -> half (精确), 求 Sx
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(tt, m64, 64, ng, 1, 1, 8); // sum(xu) 每组
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tt, tt, -16384.0f, ng); // Sx = sum - 128*128
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tt, tt, -8.0f, ng);
    AscendC::Muls(nc2, sx, -128.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tt, tt, sx, ng); // -8*Sx*sx
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<float> aux = ab; // [ng*8*3] f32, ab 区已消费完
    // ng 非 8 倍数时每段尾部 Brcb 多写的垃圾被下一段覆盖 (段按顺序写), 第三段尾部不在拷贝范围
    AscendC::Brcb(aux, sx, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 8], tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 16], nc2, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(ga[g0 * 8], aux, ng * 8); // 三段在 GM 里按 [3][KS][8] 分布, 分三次写本核区间
    AscendC::DataCopy(ga[KS * 8 + g0 * 8], aux[(uint32_t)ng * 8], ng * 8);
    AscendC::DataCopy(ga[2 * KS * 8 + g0 * 8], aux[(uint32_t)ng * 16], ng * 8);
    for (int q = q0, qe = q0 + nq; q < qe;) { // 旋转副本: 逐 half 段写 (half 边界是 quad 边界)
        int h = q * 4 / KSH;
        int he = (h + 1) * (KSH / 4);
        int qn = (qe < he ? qe : he) - q;
        for (int c = 0; c < 4; c++) // 副本 c: 半内组 g'=4j+c 的 128B 放到 512*j
            AscendC::DataCopy(gr[(uint64_t)(h * 4 + c) * khalf + (uint64_t)(q - h * (KSH / 4)) * 512], xu[((q - q0) * 4 + c) * 128], AscendC::DataCopyParams((uint16_t)qn, 4, 12, 12));
        q += qn;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}



extern "C" __global__ __aicore__ void k_gemm_w8d(GM_ADDR w, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 230 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores, KS = k / 128, SP = KS / 2;
    int KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH; // k 两半时 L0A 重载
    // UB 布局
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[36864]; // 每 sp 最大 16*2176=34816
    LocalTensor<uint8_t> wb0 = ub[73728], wb1 = ub[106496]; // And 输出, 每组 32KB
    LocalTensor<int32_t> co0 = ub[139264].ReinterpretCast<int32_t>(), co1 = ub[155648].ReinterpretCast<int32_t>(); // drain 每组 16KB
    LocalTensor<float> acc = ub[172032].ReinterpretCast<float>(); // y 累加 [256]
    LocalTensor<float> cp = ub[173056].ReinterpretCast<float>(); // 紧凑 C f32 [256]
    LocalTensor<float> sf = ub[174080].ReinterpretCast<float>(); // s' f32 [256]
    LocalTensor<float> wf = ub[175104].ReinterpretCast<float>(); // W2 f32 [256]
    LocalTensor<float> sr = ub[176128].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> xa = ub[177152].ReinterpretCast<float>(); // xaux 常驻 [KS][8]*3 <= 13056B
    LocalTensor<uint16_t> mk = ub[190464].ReinterpretCast<uint16_t>(); // And 掩码 [16]+[16]
    GlobalTensor<uint8_t> gw, gx;
    GlobalTensor<float> ga, gy;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w + (uint64_t)core * wtotal, wtotal);
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, n);
    if (gate_seq) { // gated: 等铃期间把本核权重前段灌进片上共享缓存 (MTE2 不空转, 放行后真实读取命中缓存)
        GlobalTensor<int32_t> gf;
        gf.SetGlobalBuffer((__gm__ int32_t*)flags);
        AscendC::TEventID ewm = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
        uint64_t wmax = wtotal < (1ull << 20) ? wtotal : (1ull << 20);
        for (uint64_t off = 0; off + 32768 <= wmax; off += 32768) { // 查铃 (S) 与拷贝 (MTE2) 并行, 每块完成再发下一块 (不把预读排队排过铃点, 最多多拷一块)
            AscendC::DataCopy(qbuf0, gw[off], 32768);
            AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gf);
            bool rung = *(__gm__ volatile int32_t*)flags >= gate_seq;
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ewm);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ewm);
            if (rung) break;
        }
        db_gate(flags, gate_seq);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 3);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    int cur_h = -1;
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI; // 每组 fractal 数
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256); // Level-2, 结束会把 mask 恢复为满
        AscendC::PipeBarrier<PIPE_V>();
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射, 避免 drain 的 WaitFlag 挡住后续 And
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda)
#define DRAIN(g_, gi_, qp_) { \
            int p2_ = (g_) & 1; \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<float> mw_ = qb_[nfr * 512 + NI * 64 + (gi_) * NI * 64].ReinterpretCast<float>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sr, sf, xa[KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); /* s_raw*(-cx1) */ \
            AscendC::Muls<float, false>(sf, sf, (gi_) ? 1.0f / 16.0f : 1.0f, FULL, (uint8_t)(NI / 4), cpa); /* hi 组的 /16 在 f32 域派生 (fp16 存 s/16 会掉次正规被 flush) */ \
            AscendC::Mul<float, false>(wf, mw_, xa[2 * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc, acc, wf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, sr, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < SP; sp++) {
            int p = sp & 1;
            int g0 = 2 * sp, h = g0 / KSH;
            if (h != cur_h) { // 装入该 k 半的 xrep 到 L0A (整段驻留)
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1[131072], gx[(uint64_t)h * 4 * khalf], 4 * khalf);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(4 * khalf / 512), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                cur_h = h;
            }
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[woff + (uint64_t)sp * spb], spb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: And -> L1 -> L0B -> mmad
                int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                if (npend == 2) { // 先发滞后的 drain (不依赖本 sp 数据)
                    DRAIN(pg[0][0], pg[0][1], pg[0][2]);
                    pg[0][0] = pg[1][0];
                    pg[0][1] = pg[1][1];
                    pg[0][2] = pg[1][2];
                    npend = 1;
                }
                if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                AscendC::MmadParams mm(1, (uint16_t)nb, 128, 0, false, true);
                AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(gh & 3) * khalf + 512 * (gh >> 2)], l0b[p2 * 32768], mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                pg[npend][0] = g;
                pg[npend][1] = gi;
                pg[npend][2] = p;
                npend++;
            }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * nr + b * 256], acc, nb);
        AscendC::PipeBarrier<PIPE_ALL>();
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// m>1 prefill: W4A8 布局 -> 五平面拆解反量化 fp16 -> mmad (fp16, fp32 累加整个 k)
// xp: k_pack_x 的 fp16 zZ [kc][mi][ki][16m][16k]; y [m][n] f32

extern "C" __global__ __aicore__ void k_gemm_w8g(GM_ADDR w, GM_ADDR tbl, int32_t tidx, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 230 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores, KS = k / 128, SP = KS / 2;
    int KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH; // k 两半时 L0A 重载
    // UB 布局
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[36864]; // 每 sp 最大 16*2176=34816
    LocalTensor<uint8_t> wb0 = ub[73728], wb1 = ub[106496]; // And 输出, 每组 32KB
    LocalTensor<int32_t> co0 = ub[139264].ReinterpretCast<int32_t>(), co1 = ub[155648].ReinterpretCast<int32_t>(); // drain 每组 16KB
    LocalTensor<float> acc = ub[172032].ReinterpretCast<float>(); // y 累加 [256]
    LocalTensor<float> cp = ub[173056].ReinterpretCast<float>(); // 紧凑 C f32 [256]
    LocalTensor<float> sf = ub[174080].ReinterpretCast<float>(); // s' f32 [256]
    LocalTensor<float> wf = ub[175104].ReinterpretCast<float>(); // W2 f32 [256]
    LocalTensor<float> sr = ub[176128].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> xa = ub[177152].ReinterpretCast<float>(); // xaux 常驻 [KS][8]*3 <= 13056B
    LocalTensor<uint16_t> mk = ub[190464].ReinterpretCast<uint16_t>(); // And 掩码 [16]+[16]
    GlobalTensor<uint8_t> gw, gx;
    GlobalTensor<float> ga, gy;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    // gw 延后到查表后设置
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, n);
    db_gate(flags, gate_seq);
    uint64_t boff; // 铃响后读本次 launch 的权重偏移 (host 敲铃前写好; 非首 launch 靠流内顺序保证表已写)
    {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + tidx);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        boff = (uint64_t)*((__gm__ volatile int64_t*)tbl + tidx);
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w + boff + (uint64_t)core * wtotal, wtotal);
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 3);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    int cur_h = -1;
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI; // 每组 fractal 数
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256); // Level-2, 结束会把 mask 恢复为满
        AscendC::PipeBarrier<PIPE_V>();
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射, 避免 drain 的 WaitFlag 挡住后续 And
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda)
#define DRAIN(g_, gi_, qp_) { \
            int p2_ = (g_) & 1; \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<float> mw_ = qb_[nfr * 512 + NI * 64 + (gi_) * NI * 64].ReinterpretCast<float>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sr, sf, xa[KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); /* s_raw*(-cx1) */ \
            AscendC::Muls<float, false>(sf, sf, (gi_) ? 1.0f / 16.0f : 1.0f, FULL, (uint8_t)(NI / 4), cpa); /* hi 组的 /16 在 f32 域派生 (fp16 存 s/16 会掉次正规被 flush) */ \
            AscendC::Mul<float, false>(wf, mw_, xa[2 * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc, acc, wf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, sr, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < SP; sp++) {
            int p = sp & 1;
            int g0 = 2 * sp, h = g0 / KSH;
            if (h != cur_h) { // 装入该 k 半的 xrep 到 L0A (整段驻留)
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1[131072], gx[(uint64_t)h * 4 * khalf], 4 * khalf);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(4 * khalf / 512), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                cur_h = h;
            }
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[woff + (uint64_t)sp * spb], spb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: And -> L1 -> L0B -> mmad
                int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                if (npend == 2) { // 先发滞后的 drain (不依赖本 sp 数据)
                    DRAIN(pg[0][0], pg[0][1], pg[0][2]);
                    pg[0][0] = pg[1][0];
                    pg[0][1] = pg[1][1];
                    pg[0][2] = pg[1][2];
                    npend = 1;
                }
                if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                AscendC::MmadParams mm(1, (uint16_t)nb, 128, 0, false, true);
                AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(gh & 3) * khalf + 512 * (gh >> 2)], l0b[p2 * 32768], mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                pg[npend][0] = g;
                pg[npend][1] = gi;
                pg[npend][2] = p;
                npend++;
            }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * nr + b * 256], acc, nb);
        AscendC::PipeBarrier<PIPE_ALL>();
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// gu v2: 每核独吞一个专家 (NI=16 布局, 2 块 x256 行 x SP=24), tbl[core] = 该核专家 gu 基址; y[8][n] 按核写
// 相比 w8gu (8 核分摊每专家, NI=4) 把每 16 行块 4 倍化, And/drain/mmad 发射次数降 4 倍
// gu + silu*w + qx8(h) 融合版: 每核独吞一专家 (gate 块0 / up 块1), 尾部就地做 silu 与 h 量化 (组不跨专家, 无需跨核同步),
// 指令序与原独立 k_silu_qx8 逐位一致; y/hall 仍写出 (调试对照), 生产消费的是 hrep/haux
extern "C" __global__ __aicore__ void k_gemm_w8gu2(GM_ADDR w, GM_ADDR tbl, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, GM_ADDR wv, GM_ADDR hall, GM_ADDR hrep, GM_ADDR haux, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 230 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    (void)cores;
    int nr = n, KS = k / 128, SP = KS / 2; // 每核整专家 n 行
    int KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH;
    // UB 布局
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[36864]; // 每 sp 最大 16*2240=35840
    LocalTensor<uint8_t> wb0 = ub[73728], wb1 = ub[106496]; // And 输出, 每组 32KB
    LocalTensor<int32_t> co0 = ub[139264].ReinterpretCast<int32_t>(), co1 = ub[155648].ReinterpretCast<int32_t>(); // drain 每组 16KB
    LocalTensor<float> acc = ub[172032].ReinterpretCast<float>(); // y 累加 [256]
    LocalTensor<float> cp = ub[173056].ReinterpretCast<float>(); // 紧凑 C f32 [256]
    LocalTensor<float> sf = ub[174080].ReinterpretCast<float>(); // s' f32 [256]
    LocalTensor<float> wf = ub[175104].ReinterpretCast<float>(); // W2 f32 [256]
    LocalTensor<float> sr = ub[176128].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> xa = ub[177152].ReinterpretCast<float>(); // xaux 常驻 [KS][8]*3 <= 13056B
    LocalTensor<uint16_t> mk = ub[190464].ReinterpretCast<uint16_t>(); // And 掩码 [16]+[16]
    LocalTensor<float> ytl = ub[196608].ReinterpretCast<float>(); // 融合 silu 用: [g 256|u 256] (块 0/1 的 acc 快照)
    LocalTensor<float> wvl = ub[198656].ReinterpretCast<float>(); // [8] 路由权
    GlobalTensor<uint8_t> gw, gx, gr2;
    GlobalTensor<float> ga, gy, gwv, gh2, ga2;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, 8 * n);
    gwv.SetGlobalBuffer((__gm__ float*)wv, 8);
    gh2.SetGlobalBuffer((__gm__ float*)hall, 2048);
    gr2.SetGlobalBuffer((__gm__ uint8_t*)hrep, 4 * 2048);
    ga2.SetGlobalBuffer((__gm__ float*)haux, 16 * 8 * 3);
    db_gate(flags, gate_seq);
    uint64_t boff; // 本核专家的 gu 基址 (host 敲铃前写好)
    {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + core);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        boff = (uint64_t)*((__gm__ volatile int64_t*)tbl + core);
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w + boff, wtotal);
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 3);
    AscendC::DataCopy(wvl, gwv, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    int cur_h = -1;
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI; // 每组 fractal 数
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256); // Level-2, 结束会把 mask 恢复为满
        AscendC::PipeBarrier<PIPE_V>();
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射, 避免 drain 的 WaitFlag 挡住后续 And
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda)
#define DRAIN(g_, gi_, qp_) { \
            int p2_ = (g_) & 1; \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<float> mw_ = qb_[nfr * 512 + NI * 64 + (gi_) * NI * 64].ReinterpretCast<float>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sr, sf, xa[KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); /* s_raw*(-cx1) */ \
            AscendC::Muls<float, false>(sf, sf, (gi_) ? 1.0f / 16.0f : 1.0f, FULL, (uint8_t)(NI / 4), cpa); /* hi 组的 /16 在 f32 域派生 (fp16 存 s/16 会掉次正规被 flush) */ \
            AscendC::Mul<float, false>(wf, mw_, xa[2 * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc, acc, wf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, sr, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < SP; sp++) {
            int p = sp & 1;
            int g0 = 2 * sp, h = g0 / KSH;
            if (h != cur_h) { // 装入该 k 半的 xrep 到 L0A (整段驻留)
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1[131072], gx[(uint64_t)h * 4 * khalf], 4 * khalf);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(4 * khalf / 512), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                cur_h = h;
            }
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[woff + (uint64_t)sp * spb], spb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: And -> L1 -> L0B -> mmad
                int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                if (npend == 2) { // 先发滞后的 drain (不依赖本 sp 数据)
                    DRAIN(pg[0][0], pg[0][1], pg[0][2]);
                    pg[0][0] = pg[1][0];
                    pg[0][1] = pg[1][1];
                    pg[0][2] = pg[1][2];
                    npend = 1;
                }
                if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                AscendC::MmadParams mm(1, (uint16_t)nb, 128, 0, false, true);
                AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(gh & 3) * khalf + 512 * (gh >> 2)], l0b[p2 * 32768], mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                pg[npend][0] = g;
                pg[npend][1] = gi;
                pg[npend][2] = p;
                npend++;
            }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * n + b * 256], acc, nb);
        AscendC::Adds(ytl[b * 256], acc, 0.0f, 256); // 块 0=gate / 块 1=up 快照给尾部 silu (与 MTE3 写同为读 acc, 无冲突)
        AscendC::PipeBarrier<PIPE_ALL>();
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    { // ---- 融合尾部: silu(g)*u 过 f16 x 路由权 -> qx8(h) -> hrep/haux (指令序与原独立 k_silu_qx8 逐位一致, 本核 1 专家 = 2 组) ----
        const int ng2 = 2, kl = 256;
        LocalTensor<float> hf = ub[199680].ReinterpretCast<float>(); // [256] f32 (量化段借放 i32)
        LocalTensor<float> abt = ub[200704].ReinterpretCast<float>(); // [256] f32, 尾段兼作 aux 三段 [96]
        LocalTensor<float> m64t = ub[201728].ReinterpretCast<float>(); // [ng2][64] (兼作 sinvd)
        LocalTensor<half> xht = ub[202752].ReinterpretCast<half>(); // [256] half
        LocalTensor<uint8_t> xut = ub[203776]; // [256] u8
        LocalTensor<float> sct = ub[204800].ReinterpretCast<float>();
        LocalTensor<float> amax = sct, sx = sct[64], c127 = sct[128], ttv = sct[192], nc2 = sct[256];
        AscendC::Muls(abt, ytl, -1.0f, 256); // silu(g) = g/(1+exp(-g))
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(abt, abt, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(hf, ytl, abt, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hf, hf, ytl[256], 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt.ReinterpretCast<half>(), hf, RoundMode::CAST_NONE, 256); // 过 f16 与 GPU 的 h16 一致, 再乘 w
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf, abt.ReinterpretCast<half>(), RoundMode::CAST_NONE, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(hf, hf, wvl.GetValue(core), 256);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gh2[core * 256], hf, 256); // h_all 写出 (调试对照用; 量化会借 hf 放 i32, 先写)
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetVectorMask<float>(FULL, FULL);
        AscendC::Abs(abt, hf, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<float, false>(m64t, abt, abt[64], FULL, (uint8_t)ng2, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16)); // 组内两半逐元素 max
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(abt, m64t, ng2, 64, 1, 1, 8); // [ng][8]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(amax, abt, 1, 64, 1, 1, 8); // [ng]; 尾部垃圾不被消费
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(amax, amax, 1e-30f, ng2);
        AscendC::Duplicate(c127, 127.0f, ng2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(sx, amax, 1.0f / 127.0f, ng2);
        AscendC::Div(ttv, c127, amax, ng2); // sinv
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(m64t, ttv, 1, AscendC::BrcbRepeatParams(1, 8)); // sinvd [ng2][8]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1); // 每 repeat 半组 (64), src1 块内复用
        AscendC::Mul<float, false>(abt, hf, m64t, FULL, (uint8_t)ng2, bgs);
        AscendC::Mul<float, false>(abt[64], hf[64], m64t, FULL, (uint8_t)ng2, bgs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf.ReinterpretCast<int32_t>(), abt, RoundMode::CAST_RINT, kl); // hf 已消费, 借放 i32
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, hf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 128.0f, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, abt, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xut, xht, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, xut, RoundMode::CAST_NONE, kl); // u8 -> half, 求 Sx
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, xht, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(m64t, abt, abt[64], FULL, (uint8_t)ng2, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(ttv, m64t, 64, ng2, 1, 1, 8); // sum(xu) 每组
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ttv, ttv, -16384.0f, ng2); // Sx = sum - 128*128
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ttv, ttv, -8.0f, ng2);
        AscendC::Muls(nc2, sx, -128.0f, ng2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ttv, ttv, sx, ng2); // -8*Sx*sx
        AscendC::PipeBarrier<PIPE_V>();
        LocalTensor<float> auxb = abt; // [96] f32 (abt 已消费完; 每段 Brcb 尾部垃圾被下一段覆盖/不拷)
        AscendC::Brcb(auxb, sx, 1, AscendC::BrcbRepeatParams(1, 8));
        AscendC::Brcb(auxb[16], ttv, 1, AscendC::BrcbRepeatParams(1, 8));
        AscendC::Brcb(auxb[32], nc2, 1, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(ga2[core * 2 * 8], auxb, 16); // 本专家 2 组的三段 aux
        AscendC::DataCopy(ga2[16 * 8 + core * 2 * 8], auxb[16], 16);
        AscendC::DataCopy(ga2[2 * 16 * 8 + core * 2 * 8], auxb[32], 16);
        for (int j = 0; j < 2; j++) { // 旋转副本: 组 g 的 128B 放到副本 g%4 的 512*(g/4)
            int g = core * 2 + j;
            AscendC::DataCopy(gr2[(uint64_t)(g & 3) * 2048 + (uint64_t)(g >> 2) * 512], xut[j * 128], 128);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// m>1 prefill: W4A8 布局 -> 五平面拆解反量化 fp16 -> mmad (fp16, fp32 累加整个 k)
// xp: k_pack_x 的 fp16 zZ [kc][mi][ki][16m][16k]; y [m][n] f32

extern "C" __global__ __aicore__ void k_gemm_w8gu(GM_ADDR w, GM_ADDR tbl, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq) // 单 launch 算 8 个专家的 gate+up (各 n=512 行), y[8][n]
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 230 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores, KS = k / 128, SP = KS / 2;
    int KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH; // k 两半时 L0A 重载
    // UB 布局
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[36864]; // 每 sp 最大 16*2176=34816
    LocalTensor<uint8_t> wb0 = ub[73728], wb1 = ub[106496]; // And 输出, 每组 32KB
    LocalTensor<int32_t> co0 = ub[139264].ReinterpretCast<int32_t>(), co1 = ub[155648].ReinterpretCast<int32_t>(); // drain 每组 16KB
    LocalTensor<float> acc = ub[172032].ReinterpretCast<float>(); // y 累加 [256]
    LocalTensor<float> cp = ub[173056].ReinterpretCast<float>(); // 紧凑 C f32 [256]
    LocalTensor<float> sf = ub[174080].ReinterpretCast<float>(); // s' f32 [256]
    LocalTensor<float> wf = ub[175104].ReinterpretCast<float>(); // W2 f32 [256]
    LocalTensor<float> sr = ub[176128].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> xa = ub[177152].ReinterpretCast<float>(); // xaux 常驻 [KS][8]*3 <= 13056B
    LocalTensor<uint16_t> mk = ub[190464].ReinterpretCast<uint16_t>(); // And 掩码 [16]+[16]
    GlobalTensor<uint8_t> gw, gx;
    GlobalTensor<float> ga, gy;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    // gw 延后到查表后设置
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, 8 * n);
    db_gate(flags, gate_seq);
    uint64_t s_tbl[8]; // 8 个专家 gate+up 块基址
    for (int i = 0; i < 8; i++) {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + i);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        s_tbl[i] = (uint64_t)*((__gm__ volatile int64_t*)tbl + i);
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 3);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    int cur_h = -1;
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    for (int ei = 0; ei < 8; ei++) {
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI; // 每组 fractal 数
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256); // Level-2, 结束会把 mask 恢复为满
        AscendC::PipeBarrier<PIPE_V>();
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射, 避免 drain 的 WaitFlag 挡住后续 And
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda)
#define DRAIN(g_, gi_, qp_) { \
            int p2_ = (g_) & 1; \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<float> mw_ = qb_[nfr * 512 + NI * 64 + (gi_) * NI * 64].ReinterpretCast<float>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sr, sf, xa[KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); /* s_raw*(-cx1) */ \
            AscendC::Muls<float, false>(sf, sf, (gi_) ? 1.0f / 16.0f : 1.0f, FULL, (uint8_t)(NI / 4), cpa); /* hi 组的 /16 在 f32 域派生 (fp16 存 s/16 会掉次正规被 flush) */ \
            AscendC::Mul<float, false>(wf, mw_, xa[2 * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc, acc, wf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, sr, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < SP; sp++) {
            int p = sp & 1;
            int g0 = 2 * sp, h = g0 / KSH;
            if (h != cur_h) { // 装入该 k 半的 xrep 到 L0A (整段驻留)
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1[131072], gx[(uint64_t)h * 4 * khalf], 4 * khalf);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(4 * khalf / 512), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                cur_h = h;
            }
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[s_tbl[ei] + (uint64_t)core * wtotal + woff + (uint64_t)sp * spb], spb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: And -> L1 -> L0B -> mmad
                int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                if (npend == 2) { // 先发滞后的 drain (不依赖本 sp 数据)
                    DRAIN(pg[0][0], pg[0][1], pg[0][2]);
                    pg[0][0] = pg[1][0];
                    pg[0][1] = pg[1][1];
                    pg[0][2] = pg[1][2];
                    npend = 1;
                }
                if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                AscendC::MmadParams mm(1, (uint16_t)nb, 128, 0, false, true);
                AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(gh & 3) * khalf + 512 * (gh >> 2)], l0b[p2 * 32768], mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                pg[npend][0] = g;
                pg[npend][1] = gi;
                pg[npend][2] = p;
                npend++;
            }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)ei * n + core * nr + b * 256], acc, nb);
        AscendC::PipeBarrier<PIPE_ALL>();
        woff += (uint64_t)SP * spb;
    }
    } // ei 专家循环
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// m>1 prefill: W4A8 布局 -> 五平面拆解反量化 fp16 -> mmad (fp16, fp32 累加整个 k)
// xp: k_pack_x 的 fp16 zZ [kc][mi][ki][16m][16k]; y [m][n] f32


extern "C" __global__ __aicore__ void k_gemm_w8sp(GM_ADDR w, GM_ADDR tbl, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 230 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores, KS = k / 128, SP = KS / 2;
    int KH = k >= 16384 ? 2 : 1, khalf = k / KH, KSH = KS / KH; // k 两半时 L0A 重载
    // UB 布局
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[36864]; // 每 sp 最大 16*2176=34816
    LocalTensor<uint8_t> wb0 = ub[73728], wb1 = ub[106496]; // And 输出, 每组 32KB
    LocalTensor<int32_t> co0 = ub[139264].ReinterpretCast<int32_t>(), co1 = ub[155648].ReinterpretCast<int32_t>(); // drain 每组 16KB
    LocalTensor<float> acc = ub[172032].ReinterpretCast<float>(); // y 累加 [256]
    LocalTensor<float> cp = ub[173056].ReinterpretCast<float>(); // 紧凑 C f32 [256]
    LocalTensor<float> sf = ub[174080].ReinterpretCast<float>(); // s' f32 [256]
    LocalTensor<float> wf = ub[175104].ReinterpretCast<float>(); // W2 f32 [256]
    LocalTensor<float> sr = ub[176128].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> xa = ub[177152].ReinterpretCast<float>(); // xaux 常驻 [KS][8]*3 <= 13056B
    LocalTensor<uint16_t> mk = ub[190464].ReinterpretCast<uint16_t>(); // And 掩码 [16]+[16]
    GlobalTensor<uint8_t> gw, gx;
    GlobalTensor<float> ga, gy;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull); // 绝对寻址, 每 sp 基址查表
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, n);
    db_gate(flags, gate_seq);
    uint64_t s_tbl[8]; // 8 个专家 down 切片的基址偏移
    for (int i = 0; i < 8; i++) {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + i);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        s_tbl[i] = (uint64_t)*((__gm__ volatile int64_t*)tbl + i);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 3);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    int cur_h = -1;
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI; // 每组 fractal 数
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256); // Level-2, 结束会把 mask 恢复为满
        AscendC::PipeBarrier<PIPE_V>();
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射, 避免 drain 的 WaitFlag 挡住后续 And
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda)
#define DRAIN(g_, gi_, qp_) { \
            int p2_ = (g_) & 1; \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<float> mw_ = qb_[nfr * 512 + NI * 64 + (gi_) * NI * 64].ReinterpretCast<float>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sr, sf, xa[KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); /* s_raw*(-cx1) */ \
            AscendC::Muls<float, false>(sf, sf, (gi_) ? 1.0f / 16.0f : 1.0f, FULL, (uint8_t)(NI / 4), cpa); /* hi 组的 /16 在 f32 域派生 (fp16 存 s/16 会掉次正规被 flush) */ \
            AscendC::Mul<float, false>(wf, mw_, xa[2 * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc, acc, wf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, sr, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < SP; sp++) {
            int p = sp & 1;
            int g0 = 2 * sp, h = g0 / KSH;
            if (h != cur_h) { // 装入该 k 半的 xrep 到 L0A (整段驻留)
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(l1[131072], gx[(uint64_t)h * 4 * khalf], 4 * khalf);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(4 * khalf / 512), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                cur_h = h;
            }
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[s_tbl[sp] + (uint64_t)core * 107520 + (uint64_t)b * 35840], spb); // 107520=每核 down 区, 35840=核内行块步长
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: And -> L1 -> L0B -> mmad
                int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                if (npend == 2) { // 先发滞后的 drain (不依赖本 sp 数据)
                    DRAIN(pg[0][0], pg[0][1], pg[0][2]);
                    pg[0][0] = pg[1][0];
                    pg[0][1] = pg[1][1];
                    pg[0][2] = pg[1][2];
                    npend = 1;
                }
                if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                AscendC::MmadParams mm(1, (uint16_t)nb, 128, 0, false, true);
                AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(gh & 3) * khalf + 512 * (gh >> 2)], l0b[p2 * 32768], mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                pg[npend][0] = g;
                pg[npend][1] = gi;
                pg[npend][2] = p;
                npend++;
            }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * nr + b * 256], acc, nb);
        AscendC::PipeBarrier<PIPE_ALL>();
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// m>1 prefill: W4A8 布局 -> 五平面拆解反量化 fp16 -> mmad (fp16, fp32 累加整个 k)
// xp: k_pack_x 的 fp16 zZ [kc][mi][ki][16m][16k]; y [m][n] f32


// h_all[2048] f32 = wvec[e] * silu(g_e) * u_e; y_all [8][512] = 每专家 [g 256 | u 256]; 单核向量 (数据量小)
extern "C" __global__ __aicore__ void k_silu_w(GM_ADDR y_all, GM_ADDR wvec, GM_ADDR h_all)
{
    if (AscendC::GetBlockIdx() != 0) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 64 * 1024);
    LocalTensor<uint8_t> ub = tb.Get<uint8_t>();
    LocalTensor<float> y = ub.ReinterpretCast<float>();
    LocalTensor<float> w = ub[16384].ReinterpretCast<float>();
    LocalTensor<float> h = ub[16640].ReinterpretCast<float>();
    LocalTensor<float> t = ub[24832].ReinterpretCast<float>();
    GlobalTensor<float> gy, gw2, gh;
    gy.SetGlobalBuffer((__gm__ float*)y_all, 8 * 512);
    gw2.SetGlobalBuffer((__gm__ float*)wvec, 8);
    gh.SetGlobalBuffer((__gm__ float*)h_all, 2048);
    AscendC::DataCopy(y, gy, 8 * 512);
    AscendC::DataCopy(w, gw2, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int e = 0; e < 8; e++) { // silu(g)=g/(1+exp(-g)); h = w[e]*silu(g)*u
        AscendC::Muls(t, y[e * 512], -1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(t, t, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(t, t, 1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(h[e * 256], y[e * 512], t, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(h[e * 256], h[e * 256], y[e * 512 + 256], 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(t.ReinterpretCast<half>(), h[e * 256], RoundMode::CAST_NONE, 256); // 过 f16 与 GPU 的 h16 一致, 再乘 w (量化整数两边相同)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(h[e * 256], t.ReinterpretCast<half>(), RoundMode::CAST_NONE, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(h[e * 256], h[e * 256], w.GetValue(e), 256);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gh, h, 2048);
    AscendC::PipeBarrier<PIPE_ALL>();
}


// ==================== prefill 批量专家 FFN (chunk, T<=256) ====================
// W4A8 (与 decode 同量化语义, 数学恒等但走 i8xi8): x 由 GPU qx8 (per-128 int8) 以 i8 原值池上传,
// 权重 nibble 片上转有符号 (b^0x8888 后两平面均为 q*16 的 i8, scale 统一 /16), i8xi8 mmad 出 C = 16*Σqw,
// 无任何零点修正项; epilogue 仅 y += C*(s/16)*sx。8 核 expert-parallel (slot%8==core), 每专家按 64 token 分片;
// h 片上 silu*路由权 + qx8 (i8) 再走 down。元数据: etab [244][2] i32 {m, tok_off}; tix/wrt [sum_m];
// xpool i8 [T][6144]; xaux [T][48] f32 (sx); scr 每核: xp8 [48][4][2048] | yg [64][512] f32

constexpr int PF_T = 1024, PF_MC = 64;
constexpr uint64_t PF_XP = 48ull * 4 * 4096, PF_YG = (uint64_t)PF_MC * 512 * 4;
constexpr uint64_t PF_SCR = PF_XP + PF_YG; // 每核: x 打包区 ([48 kc][M1<=4][2048 half]) + yg (hp 池独立)
constexpr int PF_NEXP = 244;
constexpr uint64_t PF_GU = 1720320, PF_DN = 860160, PF_EXPB = PF_GU + PF_DN;
// UB 布局 (fp16 版): qbuf 双缓冲 @0 (2x35840) | ti @71680 (32KB) | t2 @104448 | se @137216 | so @169984 | sd @202752 (2KB)
// 块尾借用: co @71680 (64KB, 与 ti/t2 重叠, PIPE_ALL 后使用), rm @0 (借 qbuf, 与下块权重预取用 ewrf 互斥)
constexpr uint32_t UB_TI = 71680, UB_T2 = 104448, UB_SE = 137216, UB_SO = 169984, UB_SD = 202752, UB_CO = 71680;
constexpr uint32_t UB_MK = 228864, UB_ETL = 229120, UB_HOFL = 231104, UB_TIXL = 232192, UB_WVL = 232448;

struct PfEv { // pf_gemm16 的事件集 (kernel 内分配一次, 每次调用内部 set/wait 平衡); epk/epkf 为打包乒乓专用
    AscendC::TEventID eq[2], eqf[2], ewh[2], ewf[2], ebl[2], eblf[2], exa[2], exaf[2], em, emf, emv, epk[2], epkf[2];
    AscendC::TEventID ewr, ewrf; // 写出链: 转置(V)->写(MTE3) 与 写(MTE3)->下一块权重预取(MTE2); MTE2 对转置区的依赖由链传递覆盖
};

// 一次 [mc, nr] 的 W4->fp16 gemm (全 k 在 L0C 累加, 无逐组 epilogue): A = 已打包 fp16 zZ 切片 (gxp + xpb, [kc][M1][8ki][16m][16k]),
// 权重自 gw+wbase (与 decode 同布局); 反量化照搬 qwen k_gemm_w8p: 包字节按 u16 lane And 拆 4 平面 (gi x 奇偶 byte) ->
// Cast i16->half -> 幂次 Muls 还原 nat -> -8 -> x s' (每 fractal 乘, src1 32B 步进), 全部精确到 q*s' 的一次 RNE 舍入
// mode 0: 行连续写 gyo (行距 512, 列块 b*256); mode 1: 按 tixl 行散射原子累加 (行距 6144)
// abl = 相位 ablation 掩码 (layer 高位, 生产路径恒 0): 1 权重拷 2 反量化 V 链 4 x片 8 LoadData 16 mmad 32 drain/转置 64 写出
__aicore__ inline void pf_gemm16(PfEv& ev, LocalTensor<uint8_t>& ub, LocalTensor<uint8_t>& l1, LocalTensor<half>& l0a, LocalTensor<half>& l0b, LocalTensor<float>& l0c,
                                 GlobalTensor<uint8_t>& gw, uint64_t wbase, GlobalTensor<half>& gxp, uint64_t xpb, GlobalTensor<float>& gyo, uint64_t yob,
                                 int mc, int nr, int k, int mode, LocalTensor<int32_t> tixl, int abl) {
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[35840];
    LocalTensor<int16_t> ti = ub[UB_TI].ReinterpretCast<int16_t>();
    LocalTensor<half> t2 = ub[UB_T2].ReinterpretCast<half>();
    LocalTensor<half> se = ub[UB_SE].ReinterpretCast<half>();
    LocalTensor<half> so = ub[UB_SO].ReinterpretCast<half>();
    LocalTensor<half> sd = ub[UB_SD].ReinterpretCast<half>(); // [4t][NI][16] s' 复制
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    int KS = k / 128, SP = KS / 2, M1 = (mc + 15) / 16;
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // And: src1 单块复用
    AscendC::BinaryRepeatParams bph(1, 1, 1, 8, 8, 8);
    AscendC::BinaryRepeatParams bsc(1, 1, 0, 16, 16, 1); // x s': rep = 半 fractal (128 half), src1 每 rep 前进 32B
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    for (int i = 0; i < 2; i++) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    uint64_t woff = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI;
        int spb = nfr * 512 + NI * 192;
        int nrep = nfr * 2; // 每平面 u16 lane 数 / 128 (V 调用 rep 数)
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 上一块写出 (读 rm=qbuf 区) 完成后才允许本块权重预取覆盖 qbuf
        for (int g = 0; g < KS; g++) {
            int sp = g / 2, gi = g & 1, p = sp & 1;
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            if (gi == 0) { // 权重 sp 块双缓冲预取
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]);
                if (!(abl & 1)) AscendC::DataCopy(qb, gw[wbase + woff + (uint64_t)sp * spb], spb);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[gi]); // x 切片 -> L1 x 槽
            if (!(abl & 4)) AscendC::DataCopy(l1[131072 + gi * 16384].ReinterpretCast<half>(), gxp[xpb + (uint64_t)g * M1 * 2048], M1 * 2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[gi]);
            if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            LocalTensor<half> ms = qb[nfr * 512 + gi * NI * 32].ReinterpretCast<half>(); // s' [NI][16] half (原始 s, 不预除)
            LocalTensor<uint16_t> qbu = qb.ReinterpretCast<uint16_t>();
            AscendC::SetVectorMask<half>(FULL, FULL);
            // se = 偶 byte 平面 (p=0 半 fractal): lo 组 And 0x000F (x1), hi 组 And 0x00F0 (x16)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
            if (!(abl & 2)) {
                for (int t = 0; t < 4; t++) AscendC::Adds(sd[t * NI * 16], ms, (half)0.0f, NI * 16); // s' 复制到 [4t][NI][16]
                if (gi == 0) {
                    AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk, FULL, (uint8_t)nrep, bmk);
                    AscendC::Cast<half, int16_t, false>(se, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
                } else {
                    AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[32], FULL, (uint8_t)nrep, bmk);
                    AscendC::Cast<half, int16_t, false>(se, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
                    AscendC::Muls<half, false>(se, se, (half)(1.0f / 16.0f), FULL, (uint8_t)nrep, cpa);
                }
                AscendC::Adds<half, false>(se, se, (half)-8.0f, FULL, (uint8_t)nrep, cpa);
                AscendC::Mul<half, false>(se, se, sd, FULL, (uint8_t)nfr, bsc);
                AscendC::Mul<half, false>(se[128], se[128], sd, FULL, (uint8_t)nfr, bsc);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
            // so = 奇 byte 平面 (p=1): lo 组 And 0x0F00 (x256), hi 组 0x7000/0x8000 相减 (x4096, 符号位单独提)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            if (!(abl & 2)) {
                if (gi == 0) {
                    AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[16], FULL, (uint8_t)nrep, bmk);
                    AscendC::Cast<half, int16_t, false>(so, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
                    AscendC::Muls<half, false>(so, so, (half)(1.0f / 256.0f), FULL, (uint8_t)nrep, cpa);
                } else {
                    AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[48], FULL, (uint8_t)nrep, bmk);
                    AscendC::Cast<half, int16_t, false>(t2, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
                    AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[64], FULL, (uint8_t)nrep, bmk);
                    AscendC::Cast<half, int16_t, false>(so, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
                    AscendC::Sub<half, false>(so, t2, so, FULL, (uint8_t)nrep, bph);
                    AscendC::Muls<half, false>(so, so, (half)(1.0f / 4096.0f), FULL, (uint8_t)nrep, cpa);
                }
                AscendC::Adds<half, false>(so, so, (half)-8.0f, FULL, (uint8_t)nrep, cpa);
                AscendC::Mul<half, false>(so, so, sd, FULL, (uint8_t)nfr, bsc);
                AscendC::Mul<half, false>(so[128], so[128], sd, FULL, (uint8_t)nfr, bsc);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
            if (gi == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]); // qb 消费完 (平面提取 + s' 读毕)
            // MTE3: se -> L1 槽偶 ki 位, so -> 奇 ki 位 (交错后 fractal 顺序 = [4t][2p][NI], k 升序)
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
            AscendC::DataCopy(l1[gi * 65536].ReinterpretCast<half>(), se, AscendC::DataCopyParams(4, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
            AscendC::DataCopy(l1[gi * 65536 + (uint32_t)NI * 512].ReinterpretCast<half>(), so, AscendC::DataCopyParams(4, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
            if (!(abl & 8)) AscendC::LoadData(l0a, l1[131072 + gi * 16384].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(M1 * 8), 1, 0, 0, false, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[gi]);
            if (!(abl & 8)) AscendC::LoadData(l0b, l1[gi * 65536].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(8 * NI), 1, 0, 0, true, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[gi]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::MmadParams mm((uint16_t)(mc == 1 ? 2 : mc), (uint16_t)nb, 128, 0, false, g == 0); // 全 k 在 L0C 累加; m=1 走 gemv 模式须补 2
            if (!(abl & 16)) AscendC::Mmad(l0c, l0a, l0b, mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_V>(ev.emv); // 全部 mmad 完成后一次 drain
        AscendC::WaitFlag<AscendC::HardEvent::M_V>(ev.emv);
        LocalTensor<float> co = ub[UB_CO].ReinterpretCast<float>(); // [mi][NI][16m][16n] f32 (与 ti/t2 区重叠, 块尾专用)
        AscendC::DataCopyEnhancedParams ep;
        ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
        if (!(abl & 32)) {
            for (int mi = 0; mi < M1; mi++)
                AscendC::DataCopy(co[(uint32_t)mi * NI * 256], l0c[mi * 256], AscendC::DataCopyParams((uint16_t)NI, 1, (uint16_t)(M1 - 1), 0), ep);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        { // fractal -> 行连续 (V, 每 (mi,ni) 一条 rep=16 拷贝), 写出变每行单 burst 1KB
            LocalTensor<float> rm = ub.ReinterpretCast<float>(); // 借 qbuf0+qbuf1 区 (70KB >= M1*16KB; 块尾 ewrf 挡住下一次 MTE2)
            AscendC::SetVectorMask<float>(0, 0xFFFF); // 16 f32 = 一个 fractal 行片
            if (!(abl & 32)) {
                for (int mi = 0; mi < M1; mi++)
                    for (int ni = 0; ni < NI; ni++)
                        AscendC::Adds<float, false>(rm[(uint32_t)mi * 16 * 256 + ni * 16], co[((uint32_t)mi * NI + ni) * 256], 0.0f, FULL, 16, AscendC::UnaryRepeatParams(1, 1, 32, 2));
            }
            AscendC::SetVectorMask<float>(FULL, FULL);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewr); // 转置完才写
            if (mode == 0 && !(abl & 64)) {
                for (int r = 0; r < mc; r++) AscendC::DataCopy(gyo[yob + (uint64_t)r * 512 + b * 256], rm[(uint32_t)r * 256], 256); // yg [mc][512] 列块
            } else if (mode == 1 && !(abl & 64)) { // 原子模式由 k_pf_down 在 slot 循环外常开
                for (int r = 0; r < mc; r++) AscendC::DataCopy(gyo[yob + (uint64_t)tixl.GetValue(r) * 6144 + b * 256], rm[(uint32_t)r * 256], 256);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 写出(本块)在 MTE3 排队, 与下一块 g 循环重叠
        }
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// fp16 x 打包: xg [16 行][3072 half] (k 半区 h 的行聚集结果) -> gxp 布局 [kc][M1][8ki][16m][16k] (kc = h*24 + 半区内序号)
// 纯位搬运用 And 全 1 掩码; 每 (ki, 行) 一条 V (rep 跨 12 kc), 经 48KB staging 每 12 kc 一次条带 DataCopy 直写 GM
__aicore__ inline void pf_packx16(LocalTensor<uint8_t>& xg, LocalTensor<uint8_t>& stg, GlobalTensor<half>& gxp, uint64_t xpb,
                                  int M1, int mi, int h, LocalTensor<uint16_t>& ones, AscendC::TEventID* epk, AscendC::TEventID* epkf) {
    AscendC::SetVectorMask<half>(0, 0xFFFFULL); // 16 个 u16 = 32B = 一个 fractal 行块
    AscendC::BinaryRepeatParams prm(1, 1, 0, 128, 8, 0); // rep 跨 12 kc: dst 跨 4096B, src 跨 256B
    for (int c = 0; c < 2; c++) { // 两段串行共用一个 staging (均走 epk/epkf[0], 进出各半消费/补一次)
        int kc0 = c * 12;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(epkf[0]);
        for (int ki = 0; ki < 8; ki++)
            for (int r = 0; r < 16; r++)
                AscendC::And<uint16_t, false>(stg[ki * 512 + r * 32].ReinterpretCast<uint16_t>(), xg[kc0 * 256 + ki * 32 + r * 6144].ReinterpretCast<uint16_t>(), ones, FULL, 12, prm);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(epk[0]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(epk[0]);
        AscendC::DataCopy(gxp[xpb + ((uint64_t)(h * 24 + kc0) * M1 + mi) * 2048], stg.ReinterpretCast<half>(), AscendC::DataCopyParams(12, 128, 0, (uint16_t)((M1 - 1) * 128))); // 12 kc x 4KB, dst 跨 M1 个槽
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(epkf[0]);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
}

// ==== 两阶段: k_pf_gu (expert-parallel: pack x -> gu(fp16 mmad) -> silu -> f16 入 GM 池) + k_pf_down (row-parallel: 每核 768 列 x 全部专家) ====
// hp 池布局: 按 hoff[slot] 起, 每个 64-token 分片 = [kc 2][M1][8ki][16m][16k] half (分片步长 M1*8192)

__aicore__ inline uint64_t pf_chunk_bytes(int mc) { return (uint64_t)((mc + 15) / 16) * 8192; }

extern "C" __global__ __aicore__ void k_pf_gu(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR wrt, GM_ADDR xpool, GM_ADDR scr, GM_ADDR hp, int32_t layer, int32_t T, int32_t hole, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    int abl = layer >> 8; // 相位 ablation 掩码 (生产路径 layer < 256 恒 0); gu 专属位: 128 行聚集 256 x打包 512 阶段3
    layer &= 0xFF;
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> gxp16, gxpool, ghp16;
    gxp16.SetGlobalBuffer((__gm__ half*)scr, 8 * PF_SCR / 2);
    gxpool.SetGlobalBuffer((__gm__ half*)xpool, (uint64_t)T * 6144);
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 8 << 20);
    GlobalTensor<float> gyg, gwrt;
    gyg.SetGlobalBuffer((__gm__ float*)scr, 8 * PF_SCR / 4);
    gwrt.SetGlobalBuffer((__gm__ float*)wrt, PF_T * 8 + 8);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    uint64_t scrb = (uint64_t)core * PF_SCR;
    uint64_t xp_h = scrb / 2, yg_f = (scrb + PF_XP) / 4; // x 打包区 (half 元素) / yg (f32 元素)
    LocalTensor<int32_t> etl = ub[UB_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[UB_HOFL].ReinterpretCast<int32_t>(); // [244] i32
    LocalTensor<int32_t> tixl = ub[UB_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<float> wvl = ub[UB_WVL].ReinterpretCast<float>();
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    for (int i = 0; i < 2; i++) {
        ev.eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ev.eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ev.ewh[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.ewf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ev.ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        ev.exa[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        ev.exaf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        ev.epk[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.epkf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    ev.em = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.emf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    ev.ewr = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewrf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x000F, 16); // 反量化平面掩码: lo 偶
    AscendC::Duplicate(mk[16], (uint16_t)0x0F00, 16); // lo 奇
    AscendC::Duplicate(mk[32], (uint16_t)0x00F0, 16); // hi 偶
    AscendC::Duplicate(mk[48], (uint16_t)0x7000, 16); // hi 奇 (低 3 位)
    AscendC::Duplicate(mk[64], (uint16_t)0x8000, 16); // hi 奇 (符号位)
    AscendC::Duplicate(mk[80], (uint16_t)0xFFFF, 16); // 打包全 1
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint16_t> ones = mk[80];
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, 248); // 244 不是 32B 整倍数, host 侧已补到 248
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int slot = core; slot < PF_NEXP; slot += 8) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        uint64_t ge = (uint64_t)layer * PF_NEXP + slot; // 全局专家序号 -> 物理槽 (BAR 标志页洞槽之后 +1)
        uint64_t wb_ = (ge + (ge >= (uint64_t)hole ? 1 : 0)) * PF_EXPB;
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            int M1 = (mc + 15) / 16;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::DataCopy(wvl, gwrt[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            { // 阶段1: 行聚集 (fp16 池, k 分两半降 UB 占用) + x 打包
                LocalTensor<uint8_t> xg = ub; // [16][6144B] (半 k = 3072 half)
                LocalTensor<uint8_t> stg = ub[98304]; // [12 kc][8ki][512B] 打包 staging (48KB)
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    for (int h = 0; h < 2; h++) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (int r = 0; r < (abl & 128 ? 0 : mrows); r++) {
                            int tk = tixl.GetValue(mi * 16 + r);
                            AscendC::DataCopy(xg[r * 6144].ReinterpretCast<half>(), gxpool[(uint64_t)tk * 6144 + h * 3072], 3072);
                        }
                        if (mrows < 16 && !(abl & 128)) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Duplicate(xg[mrows * 6144].ReinterpretCast<half>(), (half)0.0f, (16 - mrows) * 3072);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                        if (!(abl & 256)) pf_packx16(xg, stg, gxp16, xp_h, M1, mi, h, ones, ev.epk, ev.epkf);
                        else { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]); AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]); }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            pf_gemm16(ev, ub, l1, l0a, l0b, l0c, gw, wb_, gxp16, xp_h, gyg, yg_f, mc, 512, 6144, 0, tixl, abl); // gu
            if (!(abl & 512)) { // 阶段3: silu*w -> clamp -> f16 -> 打包入 hp 池
                LocalTensor<float> yt = ub.ReinterpretCast<float>(); // [16][512] f32 32KB
                LocalTensor<float> tp = ub[32768].ReinterpretCast<float>(); // [16][256] f32 16KB
                LocalTensor<half> hh = ub[49152].ReinterpretCast<half>(); // [16][256] half 8KB
                LocalTensor<uint8_t> hstg = ub[57344]; // [2 kc][8ki][512B] 8KB
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::UnaryRepeatParams u_su(1, 1, 32, 64);
                AscendC::BinaryRepeatParams b_su(1, 1, 1, 32, 64, 32);
                AscendC::BinaryRepeatParams b_mu(1, 1, 1, 32, 32, 64);
                AscendC::BinaryRepeatParams hprm(1, 1, 0, 1, 16, 0); // h 打包: rep 跨 16 行, dst 跨 32B, src 跨一行 (512B)
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(yt, gyg[yg_f + (uint64_t)mi * 16 * 512], 16 * 512);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int c = 0; c < 4; c++) AscendC::Muls<float, false>(tp[c * 64], yt[c * 64], -1.0f, FULL, 16, u_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tp, tp, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tp, tp, 1.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < 4; c++) AscendC::Div<float, false>(tp[c * 64], yt[c * 64], tp[c * 64], FULL, 16, b_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < 4; c++) AscendC::Mul<float, false>(tp[c * 64], tp[c * 64], yt[256 + c * 64], FULL, 16, b_mu);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int r = 0; r < mrows; r++) AscendC::Muls(tp[r * 256], tp[r * 256], wvl.GetValue(mi * 16 + r), 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tp, tp, 65504.0f, 16 * 256); // f16 范围 clamp (遗留 padding 行可能为大值)
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(tp, tp, -65504.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(hh, tp, RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SetVectorMask<half>(0, 0xFFFFULL);
                    for (int kc = 0; kc < 2; kc++)
                        for (int ki = 0; ki < 8; ki++)
                            AscendC::And<uint16_t, false>(hstg[kc * 4096 + ki * 512].ReinterpretCast<uint16_t>(), hh.ReinterpretCast<uint16_t>()[kc * 128 + ki * 16], ones, FULL, 16, hprm);
                    AscendC::SetVectorMask<half>(FULL, FULL);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(ghp16[hoff / 2 + (uint64_t)mi * 2048], hstg.ReinterpretCast<half>(), AscendC::DataCopyParams(2, 128, 0, (uint16_t)((M1 - 1) * 128))); // 2 kc, dst 跨 M1 个槽
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            hoff += pf_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 行切: 每核处理本层全部专家在本核 768 行 (6144 列中 [core*768, +768)) 的 down, y 单缓冲列不相交 (确定性)
extern "C" __global__ __aicore__ void k_pf_down(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR hp, GM_ADDR y, GM_ADDR y16, int32_t layer, int32_t T, int32_t hole, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    int abl = layer >> 8; // down 专属位: 1024 y 清零 2048 末尾 f16 回传
    layer &= 0xFF;
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> ghp16;
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 8 << 20);
    GlobalTensor<float> gy;
    gy.SetGlobalBuffer((__gm__ float*)y, (uint64_t)PF_T * 6144);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    LocalTensor<int32_t> etl = ub[UB_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[UB_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[UB_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    for (int i = 0; i < 2; i++) {
        ev.eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ev.eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ev.ewh[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.ewf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ev.ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        ev.exa[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        ev.exaf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        ev.epk[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.epkf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    ev.em = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.emf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    ev.ewr = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewrf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x000F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0x0F00, 16);
    AscendC::Duplicate(mk[32], (uint16_t)0x00F0, 16);
    AscendC::Duplicate(mk[48], (uint16_t)0x7000, 16);
    AscendC::Duplicate(mk[64], (uint16_t)0x8000, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, 248); // 同 gu, 补齐 32B
    { // 清零本核列条带 y[:, core*768..+768): 多 burst 的 src 会随 burst 前进, 必须逐行发 (源只有一行零)
        LocalTensor<float> z = ub.ReinterpretCast<float>();
        AscendC::Duplicate(z, 0.0f, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int tt = 0; tt < (abl & 1024 ? 0 : T); tt++) AscendC::DataCopy(gy[(uint64_t)tt * 6144 + core * 768], z, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::SetAtomicAdd<float>(); // 整个 slot 循环常开 (只影响 MTE3 写 GM 的 y 散射)
    for (int slot = 0; slot < PF_NEXP; slot++) { // 全部专家, 本核行切片
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        uint64_t ge = (uint64_t)layer * PF_NEXP + slot; // 全局专家序号 -> 物理槽 (洞槽之后 +1)
        uint64_t wb_ = (ge + (ge >= (uint64_t)hole ? 1 : 0)) * PF_EXPB + PF_GU + (uint64_t)core * 107520; // 本核 down 槽 (3 块 x 35840)
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            pf_gemm16(ev, ub, l1, l0a, l0b, l0c, gw, wb_, ghp16, hoff / 2, gy, (uint64_t)core * 768, mc, 768, 256, 1, tixl, abl);
            hoff += pf_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();
    { // 本核列条带 f32 -> f16 (y16), 回传减半; 条带只有本核写, 无需跨核同步; clamp 防极端幅值溢出成 inf
        GlobalTensor<half> gy16;
        gy16.SetGlobalBuffer((__gm__ half*)y16, (uint64_t)PF_T * 6144);
        LocalTensor<float> yf = ub.ReinterpretCast<float>(); // [16][768] f32 48KB
        LocalTensor<half> yhv = ub[49152].ReinterpretCast<half>(); // [16][768] f16 24KB
        for (int t0 = 0; t0 < (abl & 2048 ? 0 : T); t0 += 16) {
            int rows = T - t0 < 16 ? T - t0 : 16;
            AscendC::DataCopy(yf, gy[(uint64_t)t0 * 6144 + core * 768], AscendC::DataCopyParams((uint16_t)rows, 96, 672, 0)); // 行距 6144 f32
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mins(yf, yf, 65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(yf, yf, -65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(yhv, yf, RoundMode::CAST_NONE, rows * 768);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gy16[(uint64_t)t0 * 6144 + core * 768], yhv, AscendC::DataCopyParams((uint16_t)rows, 48, 0, 336)); // 行距 6144 f16
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

} // namespace
