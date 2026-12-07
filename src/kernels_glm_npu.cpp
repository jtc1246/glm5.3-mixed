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
extern "C" __global__ __aicore__ void k_gemm_w8gu2(GM_ADDR w, GM_ADDR tbl, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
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
    GlobalTensor<uint8_t> gw, gx;
    GlobalTensor<float> ga, gy;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2240;
    }
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)KH * 4 * khalf);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 3);
    gy.SetGlobalBuffer((__gm__ float*)y, 8 * n);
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

// 融合 silu_w + qx8(h): 每核一个 quad (512 元素 = 2 个专家), 4 核并行, h 在 UB 直通量化不走 GM 往返; h_all 仍写出 (调试对照用)
// 量化段与 k_qx8 指令序逐位一致 (ng=4, g0=core*4, k=2048: KH=1 khalf=2048 KSH=16)
extern "C" __global__ __aicore__ void k_silu_qx8(GM_ADDR y_all, GM_ADDR wvec, GM_ADDR h_all, GM_ADDR hrep, GM_ADDR haux)
{
    int core = (int)AscendC::GetBlockIdx();
    if (core >= 4) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 32 * 1024);
    LocalTensor<uint8_t> ub = tb.Get<uint8_t>();
    const int KS = 16, ng = 4, kl = 512, g0 = core * 4;
    // UB: y [2][512]f32 4KB | w [8]f32 | hf [512]f32 | t/ab [512]f32 | xh half [512] | m64 [4][64]f32 1KB | xu u8 512B | sc 小量
    LocalTensor<float> y = ub.ReinterpretCast<float>();
    LocalTensor<float> w = ub[4096].ReinterpretCast<float>();
    LocalTensor<float> hf = ub[4352].ReinterpretCast<float>();
    LocalTensor<float> ab = ub[6400].ReinterpretCast<float>();
    LocalTensor<half> xh = ub[8448].ReinterpretCast<half>();
    LocalTensor<float> m64 = ub[9472].ReinterpretCast<float>();
    LocalTensor<uint8_t> xu = ub[10496];
    LocalTensor<float> sc = ub[11008].ReinterpretCast<float>();
    LocalTensor<float> amax = sc; // [ng]
    LocalTensor<float> sx = sc[160];
    LocalTensor<float> c127 = sc[320];
    LocalTensor<float> tt = sc[480];
    LocalTensor<float> nc2 = sc[640];
    LocalTensor<float> sinvd = m64; // [ng][8] 借 m64 区
    GlobalTensor<float> gy, gw2, gh, ga;
    GlobalTensor<uint8_t> gr;
    gy.SetGlobalBuffer((__gm__ float*)y_all, 8 * 512);
    gw2.SetGlobalBuffer((__gm__ float*)wvec, 8);
    gh.SetGlobalBuffer((__gm__ float*)h_all, 2048);
    gr.SetGlobalBuffer((__gm__ uint8_t*)hrep, 4 * 2048);
    ga.SetGlobalBuffer((__gm__ float*)haux, (uint64_t)KS * 8 * 3);
    AscendC::DataCopy(y, gy[core * 1024], 1024);
    AscendC::DataCopy(w, gw2, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 2; i++) { // 专家 e = core*2+i: hf[i*256..] = w[e]*f16(silu(g)*u), 与 k_silu_w 逐位一致
        AscendC::Muls(ab, y[i * 512], -1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(ab, ab, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ab, ab, 1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(hf[i * 256], y[i * 512], ab, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hf[i * 256], hf[i * 256], y[i * 512 + 256], 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ab.ReinterpretCast<half>(), hf[i * 256], RoundMode::CAST_NONE, 256); // 过 f16 与 GPU 的 h16 一致
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf[i * 256], ab.ReinterpretCast<half>(), RoundMode::CAST_NONE, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(hf[i * 256], hf[i * 256], w.GetValue(core * 2 + i), 256);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gh[core * 512], hf, 512); // h_all 段写出 (量化会借 hf 放 i32, 先写)
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetVectorMask<float>(FULL, FULL);
    AscendC::Abs(ab, hf, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16)); // 组内两半逐元素 max
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(ab, m64, ng, 64, 1, 1, 8); // [ng][8]
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(amax, ab, (ng + 7) / 8, 64, 1, 1, 8); // [ng]
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(amax, amax, 1e-30f, ng);
    AscendC::Duplicate(c127, 127.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(sx, amax, 1.0f / 127.0f, ng);
    AscendC::Div(tt, c127, amax, ng); // sinv
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(sinvd, tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1); // 每 repeat 半组 (64), src1 块内复用
    AscendC::Mul<float, false>(ab, hf, sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::Mul<float, false>(ab[64], hf[64], sinvd, FULL, (uint8_t)ng, bgs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(hf.ReinterpretCast<int32_t>(), ab, RoundMode::CAST_RINT, kl); // hf 已消费, 借放 i32
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, hf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ab, ab, 128.0f, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, ab, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xu, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xh, xu, RoundMode::CAST_NONE, kl); // u8 -> half, 求 Sx
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ab, xh, RoundMode::CAST_NONE, kl);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<float, false>(m64, ab, ab[64], FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(tt, m64, 64, ng, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tt, tt, -16384.0f, ng); // Sx = sum - 128*128
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tt, tt, -8.0f, ng);
    AscendC::Muls(nc2, sx, -128.0f, ng);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tt, tt, sx, ng); // -8*Sx*sx
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<float> aux = ab; // [ng*8*3] f32
    AscendC::Brcb(aux, sx, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 8], tt, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::Brcb(aux[(uint32_t)ng * 16], nc2, (uint8_t)((ng + 7) / 8), AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(ga[g0 * 8], aux, ng * 8);
    AscendC::DataCopy(ga[KS * 8 + g0 * 8], aux[(uint32_t)ng * 8], ng * 8);
    AscendC::DataCopy(ga[2 * KS * 8 + g0 * 8], aux[(uint32_t)ng * 16], ng * 8);
    for (int c = 0; c < 4; c++) AscendC::DataCopy(gr[(uint64_t)c * 2048 + (uint64_t)core * 512], xu[c * 128], AscendC::DataCopyParams(1, 4, 12, 12)); // 旋转副本: 本 quad 的 4 份
    AscendC::PipeBarrier<PIPE_ALL>();
}

// ==================== prefill 批量专家 FFN (chunk, T<=256) ====================
// W4A8 (与 decode 同量化语义, 数学恒等但走 i8xi8): x 由 GPU qx8 (per-128 int8) 以 i8 原值池上传,
// 权重 nibble 片上转有符号 (b^0x8888 后两平面均为 q*16 的 i8, scale 统一 /16), i8xi8 mmad 出 C = 16*Σqw,
// 无任何零点修正项; epilogue 仅 y += C*(s/16)*sx。8 核 expert-parallel (slot%8==core), 每专家按 64 token 分片;
// h 片上 silu*路由权 + qx8 (i8) 再走 down。元数据: etab [244][2] i32 {m, tok_off}; tix/wrt [sum_m];
// xpool i8 [T][6144]; xaux [T][48] f32 (sx); scr 每核: xp8 [48][4][2048] | yg [64][512] f32

constexpr int PF_T = 1024, PF_MC = 64;
constexpr uint64_t PF_XP = 48ull * 4 * 2048, PF_YG = (uint64_t)PF_MC * 512 * 4;
constexpr uint64_t PF_SCR = PF_XP + PF_YG; // 每核: xp8 打包区 + yg (hp 池独立)
constexpr int PF_NEXP = 244;
constexpr uint64_t PF_GU = 1720320, PF_DN = 860160, PF_EXPB = PF_GU + PF_DN;
// UB 布局 (全 kernel 固定): [0..120832) 阶段局部区; acc @120832 (64KB); sfv/sfv2/tmpv @186368 (3x1KB);
// xaux @189440 ([64][3][48] f32 36KB); haux @226304 (sx/tt/nc2 各 [128] f32 1.5KB); mk @227840; etl @228096; tixl @230144; wvl @230400
constexpr uint32_t UB_ACC = 120832, UB_SFV = 186368, UB_SFV2 = 187392, UB_TMPV = 188416, UB_CPV = 189440, UB_XAUX = 190464;
constexpr uint32_t UB_XAT = 202752, UB_GIX = 215040, UB_SFX4 = 232960; // sx 转置 [KS][64] / gather 偏移表 / s' 4 份复制 (UB 扩到 240KB)
constexpr uint32_t UB_HAUX = 227328, UB_MK = 228864, UB_ETL = 229120, UB_HOFL = 231104, UB_TIXL = 232192, UB_WVL = 232448;

struct PfEv { // pf_gemm8 的事件集 (kernel 内分配一次, 每次调用内部 set/wait 平衡); epk/epkf 为打包乒乓专用
    AscendC::TEventID eq[2], eqf[2], ewb, ewbf, ebl[2], eblf[2], exa[2], exaf[2], em, emf, ec[2], ecf[2], epk[2], epkf[2];
    AscendC::TEventID ewr, ewrf; // 写出链: 转置(V)->写(MTE3) 与 写(MTE3)->下一块权重预取(MTE2); MTE2 对转置区的依赖由链传递覆盖
};

// 一次 [mc, nr] 的 W4A8 gemm: A = 已打包 i8 zZ (gxp8 + xpb, [kc][M1][2048]), 权重自 gw+wbase (decode 同布局, 片上转 i8)
// aux: sx 标量源 (UB), 下标 = t*axs + g; mode 0: 连续写 gyo (行距 512); mode 1: 按 tixl 行散射原子累加 (行距 6144)
__aicore__ inline void pf_gemm8(PfEv& ev, LocalTensor<uint8_t>& ub, LocalTensor<uint8_t>& l1, LocalTensor<uint8_t>& l0a, LocalTensor<uint8_t>& l0b, LocalTensor<int32_t>& l0c,
                                GlobalTensor<uint8_t>& gw, uint64_t wbase, GlobalTensor<uint8_t>& gxp8, uint64_t xpb, GlobalTensor<float>& gyo, uint64_t yob,
                                LocalTensor<float> axs_sx, int axs,
                                int mc, int nr, int k, int mode, LocalTensor<int32_t> tixl, int abl) { // abl = 相位 ablation 掩码 (layer 高位, 生产路径恒 0): 1 权重拷 2 nibble 4 x片 8 LoadData 16 mmad 32 epilogue 64 写出
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[35840];
    LocalTensor<uint8_t> wb = ub[71680];
    LocalTensor<int32_t> co = ub[104448].ReinterpretCast<int32_t>(); // [16 ni][16m][16n] (单 mi 一次 drain)
    LocalTensor<float> acc = ub[UB_ACC].ReinterpretCast<float>(); // fractal 布局 [mi][ni][16t][16n] (写出时 MTE3 转行布局)
    LocalTensor<float> sfv = ub[UB_SFV].ReinterpretCast<float>(); // s_raw f32 [256]
    LocalTensor<float> sxb4 = ub[UB_XAUX].ReinterpretCast<float>(); // [M1*16][16] 全部 mi 的 sx 行广播 (xaux 区在 Gather 后空闲, 借用)
    LocalTensor<float> sxbb = ub[UB_XAUX + 4096].ReinterpretCast<float>(); // Brcb 中间 [M1*16][8]
    LocalTensor<float> cof = ub[104448].ReinterpretCast<float>(); // co 区 f32 视图 (原地 Cast)
    LocalTensor<float> sfv2x4 = ub[UB_SFX4].ReinterpretCast<float>(); // [NI][4][16] s_raw 复制 4 份 (满 rep 的 src1; /16 已并入 sx)
    LocalTensor<float> xaT = ub[UB_XAT].ReinterpretCast<float>(); // [KS][64] sx 转置 (vgather)
    LocalTensor<uint32_t> gix = ub[UB_GIX].ReinterpretCast<uint32_t>();
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    int KS = k / 128, SP = KS / 2, M1 = (mc + 15) / 16;
    AscendC::Gather(xaT, axs_sx, gix, 0u, (uint32_t)(KS * 64)); // sx [t][KS] -> [KS][64] 转置 (每调用一次, 尾部垃圾无害)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(xaT, xaT, 1.0f / 16.0f, KS * 64); // s/16 的 /16 并入 sx (2 的幂缩放与舍入可交换, 结果逐位不变), 省掉每 g 的 Muls
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    for (int i = 0; i < 2; i++) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ev.ec[i]);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewbf);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    uint64_t woff = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        int NI = nb / 16, nfr = 4 * NI;
        int spb = nfr * 512 + NI * 192;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, M1 * NI * 256); // fractal 布局实际占用 (mc 行散布在 M1*NI 个 fractal 段)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 上一块写出 (读 rm=qbuf 区) 完成后才允许本块权重预取覆盖 qbuf
        for (int g = 0; g < KS; g++) {
            int sp = g / 2, gi = g & 1, p = sp & 1, p2 = g & 1;
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            if (gi == 0) { // 权重 sp 块双缓冲预取
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]);
                if (!(abl & 1)) AscendC::DataCopy(qb, gw[wbase + woff + (uint64_t)sp * spb], spb);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[gi]); // x 切片 -> L1 x 槽
            if (!(abl & 4)) AscendC::DataCopy(l1[131072 + gi * 32768], gxp8[xpb + (uint64_t)g * M1 * 2048], M1 * 2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[gi]);
            if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            AscendC::SetVectorMask<half>(FULL, FULL);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewbf); // i8 平面提取: b^0x8888 后 lo 左移 4 / hi 原位取高 nibble, 两平面均 q*16 i8
            if (!(abl & 2)) { // 无 vxor/vshl: x^c = (x|c)-(x&c), 左移 4 = Muls x16 (u16 wrap, 字节内不串位); co 区 16KB 作中间, 分两半
                LocalTensor<uint16_t> wbu = wb.ReinterpretCast<uint16_t>();
                LocalTensor<uint16_t> qbu = qb.ReinterpretCast<uint16_t>();
                LocalTensor<uint16_t> cou = co.ReinterpretCast<uint16_t>();
                for (int hh = 0; hh < 2; hh++) {
                    int uo = hh * nfr * 128; // 半块: nfr 个 256B rep
                    AscendC::Or<uint16_t, false>(cou, qbu[uo], mk[48], FULL, (uint8_t)nfr, bmk);
                    AscendC::And<uint16_t, false>(wbu[uo], qbu[uo], mk[48], FULL, (uint8_t)nfr, bmk);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub<int16_t, false>(wbu[uo].ReinterpretCast<int16_t>(), cou.ReinterpretCast<int16_t>(), wbu[uo].ReinterpretCast<int16_t>(), FULL, (uint8_t)nfr, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8)); // wb = qb^0x8888
                    AscendC::PipeBarrier<PIPE_V>();
                    if (gi == 0) {
                        AscendC::Muls<int16_t, false>(cou.ReinterpretCast<int16_t>(), wbu[uo].ReinterpretCast<int16_t>(), (int16_t)16, FULL, (uint8_t)nfr, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::And<uint16_t, false>(wbu[uo], cou, mk[16], FULL, (uint8_t)nfr, bmk);
                    } else {
                        AscendC::And<uint16_t, false>(wbu[uo], wbu[uo], mk[16], FULL, (uint8_t)nfr, bmk);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewb);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewb);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[gi]);
            AscendC::DataCopy(l1[gi * 65536], wb, nfr * 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewbf);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[gi]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[gi]);
            if (!(abl & 8)) AscendC::LoadData(l0a, l1[131072 + gi * 32768], AscendC::LoadData2DParams(0, (uint16_t)(M1 * 4), 1, 0, 0, false, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[gi]);
            if (!(abl & 8)) AscendC::LoadData(l0b, l1[gi * 65536], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[gi]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::WaitFlag<AscendC::HardEvent::V_M>(ev.ec[p2]);
            AscendC::MmadParams mm((uint16_t)(mc == 1 ? 2 : mc), (uint16_t)nb, 128, 0, false, true); // 每组独立 C (scale 逐组); m=1 走 gemv 模式须补 2
            if (!(abl & 16)) AscendC::Mmad(l0c[p2 * 16384], l0a.ReinterpretCast<int8_t>(), l0b.ReinterpretCast<int8_t>(), mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
            AscendC::SetFlag<AscendC::HardEvent::M_V>(ev.ecf[p2]);
            // ---- drain + epilogue (V): 逐 mi 取出 C, 逐 token 行缩放累加 (i8xi8 无修正项) ----
            LocalTensor<half> mh = qb[nfr * 512].ReinterpretCast<half>();
            if (!(abl & 32)) {
            AscendC::SetVectorMask<float>(FULL, FULL);
            AscendC::Cast<float, half, false>(sfv, mh[gi * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); // s_raw (/16 已并入 xaT)
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<float>(0, 0xFFFF);
            for (int j = 0; j < 4; j++)
                AscendC::Adds<float, false>(sfv2x4[j * 16], sfv, 0.0f, FULL, (uint8_t)NI, AscendC::UnaryRepeatParams(1, 1, 8, 2)); // [ni][4][16] 复制
            AscendC::Brcb(sxbb, xaT[g * 64], (uint8_t)(M1 * 2), AscendC::BrcbRepeatParams(1, 8)); // 本 g 全部 mi: sx 列 -> [M1*16][8]
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<float>(0, 0xFF);
            AscendC::Adds<float, false>(sxb4, sxbb, 0.0f, FULL, (uint8_t)(M1 * 16), AscendC::UnaryRepeatParams(1, 1, 2, 1)); // 复制成 [M1*16][16]
            AscendC::Adds<float, false>(sxb4[8], sxbb, 0.0f, FULL, (uint8_t)(M1 * 16), AscendC::UnaryRepeatParams(1, 1, 2, 1));
            AscendC::SetVectorMask<float>(FULL, FULL);
            }
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ev.ecf[p2]);
            AscendC::DataCopyEnhancedParams ep;
            ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
            LocalTensor<float> cwf = wb.ReinterpretCast<float>(); // 借 wb+co 相邻 48KB 作分组 drain 区 (本 g 的 wb 已搬进 L1, 同 V 序安全; 逐元素运算序与逐 mi 版相同)
            LocalTensor<int32_t> cwi = wb.ReinterpretCast<int32_t>();
            for (int mi0 = 0; mi0 < (abl & 32 ? 0 : M1); mi0 += 3) { // 每组 <=3 个 mi: drain/Cast/Add/屏障按组批量, Mul 仍逐 mi (sxb4 行广播要求 src1 固定)
                int mg = M1 - mi0 < 3 ? M1 - mi0 : 3;
                for (int mi = 0; mi < mg; mi++)
                    AscendC::DataCopy(cwi[(uint32_t)mi * NI * 256], l0c[p2 * 16384 + (mi0 + mi) * 256], AscendC::DataCopyParams((uint16_t)NI, 1, (uint16_t)(M1 - 1), 0), ep); // 该 mi 的 NI 个 fractal
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(cwf, cwi, RoundMode::CAST_NONE, mg * NI * 256); // 原地 i32->f32 (同宽 elementwise)
                AscendC::PipeBarrier<PIPE_V>();
                for (int mi = 0; mi < mg; mi++) { // x sx[t]: t4-major (rep 跨 ni, dst/src0 跨 1KB), src1 = sxb4 的 [4t][16n] 块固定 (MulAddDst 不支持 src1 步长, Mul 可以)
                    int rt = mc - (mi0 + mi) * 16, t4c = rt >= 16 ? 4 : (rt + 3) >> 2; // 尾 fractal 只做有效 t4 片 (padding 行不缩放, 写出只取 r<mc, 位级无影响)
                    for (int t4 = 0; t4 < t4c; t4++)
                        AscendC::Mul<float, false>(cwf[(uint32_t)mi * NI * 256 + t4 * 64], cwf[(uint32_t)mi * NI * 256 + t4 * 64], sxb4[(uint32_t)(mi0 + mi) * 256 + t4 * 64], FULL, (uint8_t)NI, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 0));
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int mi = 0; mi < mg; mi++) { // x s: 同形状, src1 步长 8 顺扫 sfv2x4 [ni][4][16]
                    int rt = mc - (mi0 + mi) * 16, t4c = rt >= 16 ? 4 : (rt + 3) >> 2;
                    for (int t4 = 0; t4 < t4c; t4++)
                        AscendC::Mul<float, false>(cwf[(uint32_t)mi * NI * 256 + t4 * 64], cwf[(uint32_t)mi * NI * 256 + t4 * 64], sfv2x4, FULL, (uint8_t)NI, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 8));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(acc[(uint32_t)mi0 * NI * 256], acc[(uint32_t)mi0 * NI * 256], cwf, FULL, (uint8_t)(mg * NI * 4), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8)); // 整组一次累进 fractal acc (rep <= 192)
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ev.ec[p2]);
            if (gi == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]); // qb 消费完 (And + meta 读毕)
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        { // acc fractal 布局 -> 行连续 (V, 每 (mi,ni) 一条 rep=16 拷贝), 写出变每行单 burst 1KB (原 16 x 64B 小 burst 是 down 写出的主成本)
            LocalTensor<float> rm = ub.ReinterpretCast<float>(); // 借 qbuf0+qbuf1 区 (70KB >= M1*16KB; 权重已进 L1, 块尾 PIPE_ALL 挡住下一次 MTE2)
            AscendC::SetVectorMask<float>(0, 0xFFFF); // 16 f32 = 一个 fractal 行片
            for (int mi = 0; mi < M1; mi++)
                for (int ni = 0; ni < NI; ni++)
                    AscendC::Adds<float, false>(rm[(uint32_t)mi * 16 * 256 + ni * 16], acc[((uint32_t)mi * NI + ni) * 256], 0.0f, FULL, 16, AscendC::UnaryRepeatParams(1, 1, 32, 2));
            AscendC::SetVectorMask<float>(FULL, FULL);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewr); // 转置完才写
            if (mode == 0 && !(abl & 64)) {
                for (int r = 0; r < mc; r++) AscendC::DataCopy(gyo[yob + (uint64_t)r * 512 + b * 256], rm[(uint32_t)r * 256], 256); // yg [mc][512] 列块
            } else if (mode == 1 && !(abl & 64)) { // 原子模式由 k_pf_down 在 slot 循环外常开 (wb->L1 MTE3 拷贝不受 atomic 影响, dump 实证)
                for (int r = 0; r < mc; r++) AscendC::DataCopy(gyo[yob + (uint64_t)tixl.GetValue(r) * 6144 + b * 256], rm[(uint32_t)r * 256], 256);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 写出(本块)在 MTE3 排队, 与下一块 g 循环重叠
        }
        woff += (uint64_t)SP * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ev.ec[i]);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewbf);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// pf_pack16u8 的 k=6144 批量版: 跨 kc 大 rep And (每 (ki, 行) 一条 V, rep=24 个 kc) 进 48KB staging (借 UB_ACC 区, 阶段1 空闲),
// 每半 (24 kc) 一次跨 kc 条带 DataCopy 直写 GM 布局 [kc][M1][2048]; 位搬运结果与逐 kc 版逐字节相同, 调用数 ~384 -> ~134
__aicore__ inline void pf_pack16u8_big(LocalTensor<uint8_t>& src, int rowstride, LocalTensor<uint8_t>& stg,
                                       GlobalTensor<uint8_t>& gxp8, uint64_t xpb, int M1, int mi, LocalTensor<uint16_t>& ones, AscendC::TEventID* epk, AscendC::TEventID* epkf) {
    AscendC::SetVectorMask<half>(0, 0xFFFFULL); // 16 个 u16 = 32B = 一个 fractal 行块
    AscendC::BinaryRepeatParams prm(1, 1, 0, 64, 4, 0); // rep 跨 24 个 kc: dst 跨 2048B, src 跨 128B
    for (int h = 0; h < 2; h++) { // 两半串行共用一个 staging (均走 epk/epkf[0], 进出各半消费/补一次, 外层 set/wait 协议不变)
        int kc0 = h * 24;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(epkf[0]);
        for (int ki = 0; ki < 4; ki++)
            for (int r = 0; r < 16; r++)
                AscendC::And<uint16_t, false>(stg[ki * 512 + r * 32].ReinterpretCast<uint16_t>(), src[kc0 * 128 + ki * 32 + r * rowstride].ReinterpretCast<uint16_t>(), ones, FULL, 24, prm);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(epk[0]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(epk[0]);
        AscendC::DataCopy(gxp8[xpb + ((uint64_t)kc0 * M1 + mi) * 2048], stg, AscendC::DataCopyParams(24, 64, 0, (uint16_t)((M1 - 1) * 64))); // 24 kc x 2048B, dst 跨 M1 个槽
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(epkf[0]);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
}

// u8 zZ 打包: src (UB, 行距 rowstride 字节) 的 [16 行][k] -> gxp8[xpb + (kc*M1+mi)*2048] 布局 [4ki][16m][32k]
// 纯位搬运用 And 全 1 掩码 (不走浮点, 任意位模式安全); 每 (kc, 行) 一条 V (4 个 ki 重复)
__aicore__ inline void pf_pack16u8(LocalTensor<uint8_t>& src, int rowstride, int k, LocalTensor<uint8_t>& xq0, LocalTensor<uint8_t>& xq1,
                                   GlobalTensor<uint8_t>& gxp8, uint64_t xpb, int M1, int mi, LocalTensor<uint16_t>& ones, AscendC::TEventID* epk, AscendC::TEventID* epkf) {
    AscendC::SetVectorMask<half>(0, 0xFFFFULL); // 16 个 u16 = 32B = 一个 fractal 行块
    AscendC::BinaryRepeatParams prm(1, 1, 0, 1, (uint8_t)(rowstride / 32), 0); // rep 跨 16 行: dst 跨 32B, src 跨一行 (rowstride<=8160)
    for (int kc = 0; kc < k / 128; kc++) {
        int p = kc & 1;
        LocalTensor<uint8_t> xq = p ? xq1 : xq0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(epkf[p]);
        for (int ki = 0; ki < 4; ki++)
            AscendC::And<uint16_t, false>(xq[ki * 512].ReinterpretCast<uint16_t>(), src[kc * 128 + ki * 32].ReinterpretCast<uint16_t>(), ones, FULL, 16, prm);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(epk[p]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(epk[p]);
        AscendC::DataCopy(gxp8[xpb + ((uint64_t)kc * M1 + mi) * 2048], xq, 2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(epkf[p]);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
}

// ==== 两阶段: k_pf_gu (expert-parallel: pack x -> gu -> silu -> qx8 -> hp8/aux 入 GM 池) + k_pf_down (row-parallel: 每核 768 列 x 全部专家, y 单缓冲列不相交) ====
// hp 池布局: 按 hoff[slot] 起, 每个 64-token 分片 = [hp8 2*M1*2048 i8][sx mc*2 f32 @512] (分片步长 M1*4096+512)

constexpr int PF_AUXPAD = 512;

__aicore__ inline uint64_t pf_chunk_bytes(int mc) { return (uint64_t)((mc + 15) / 16) * 4096 + PF_AUXPAD; }

extern "C" __global__ __aicore__ void k_pf_gu(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR wrt, GM_ADDR xpool, GM_ADDR xaux, GM_ADDR scr, GM_ADDR hp, int32_t layer, int32_t T, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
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
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int core = (int)AscendC::GetBlockIdx();
    int abl = layer >> 8; // 相位 ablation 掩码 (生产路径 layer < 256 恒 0); gu 专属位: 128 行聚集 256 x打包 512 阶段3
    layer &= 0xFF;
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw, gxp8, gxpool, ghp;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    gxp8.SetGlobalBuffer((__gm__ uint8_t*)scr, 8 * PF_SCR);
    gxpool.SetGlobalBuffer((__gm__ uint8_t*)xpool, (uint64_t)T * 6144);
    ghp.SetGlobalBuffer((__gm__ uint8_t*)hp, 8 << 20);
    GlobalTensor<float> gyg, gxa, gwrt, ghpf;
    gyg.SetGlobalBuffer((__gm__ float*)scr, 8 * PF_SCR / 4);
    gxa.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)T * 48);
    gwrt.SetGlobalBuffer((__gm__ float*)wrt, PF_T * 8 + 8);
    ghpf.SetGlobalBuffer((__gm__ float*)hp, 2 << 20);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    uint64_t scrb = (uint64_t)core * PF_SCR;
    uint64_t xp_b = scrb, yg_f = (scrb + PF_XP) / 4;
    LocalTensor<int32_t> etl = ub[UB_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[UB_HOFL].ReinterpretCast<int32_t>(); // [244] i32
    LocalTensor<int32_t> tixl = ub[UB_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<float> wvl = ub[UB_WVL].ReinterpretCast<float>();
    LocalTensor<float> xauxl = ub[UB_XAUX].ReinterpretCast<float>(); // [mc][48] (sx)
    LocalTensor<float> hsx = ub[UB_HAUX].ReinterpretCast<float>(); // [mc*2]
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    for (int i = 0; i < 2; i++) {
        ev.eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ev.eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ev.ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        ev.exa[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        ev.exaf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        ev.ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
        ev.ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
        ev.epk[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.epkf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    ev.ewb = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewbf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    ev.em = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.emf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.ewr = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewrf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x8080, 16); // qx8 u8->i8 转换用
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::Duplicate(mk[32], (uint16_t)0xFFFF, 16);
    AscendC::Duplicate(mk[48], (uint16_t)0x8888, 16); // 权重 nibble 转符号用
    AscendC::PipeBarrier<PIPE_ALL>();
    { // gather 转置偏移表: gix[g*64+t] = (t*48 + g)*4 字节
        LocalTensor<int32_t> gixi = ub[UB_GIX].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> bt = ub[UB_XAT].ReinterpretCast<int32_t>(); // 临时借 xaT 区
        AscendC::CreateVecIndex(bt, 0, 64u);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(bt, bt, 48 * 4, 64);
        AscendC::PipeBarrier<PIPE_V>();
        for (int g = 0; g < 48; g++) AscendC::Adds(gixi[g * 64], bt, g * 4, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    LocalTensor<uint16_t> ones = mk[32];
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, 248); // 244 不是 32B 整倍数, host 侧已补到 248
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int slot = core; slot < PF_NEXP; slot += 8) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        uint64_t wb_ = (uint64_t)layer * PF_NEXP * PF_EXPB + (uint64_t)slot * PF_EXPB;
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            int M1 = (mc + 15) / 16;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::DataCopy(wvl, gwrt[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            { // 阶段1: 行聚集 (u8 池 + aux) + x 打包
                LocalTensor<uint8_t> xg = ub; // [16][6144] u8 @0
                LocalTensor<uint8_t> stg = ub[UB_ACC]; // 批量打包 staging (48KB, acc 区阶段1 空闲)
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int r = 0; r < (abl & 128 ? 0 : mrows); r++) {
                        int tk = tixl.GetValue(mi * 16 + r);
                        AscendC::DataCopy(xg[r * 6144], gxpool[(uint64_t)tk * 6144], 6144);
                        AscendC::DataCopy(xauxl[(mi * 16 + r) * 48], gxa[(uint64_t)tk * 48], 48);
                    }
                    if (mrows < 16 && !(abl & 128)) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Duplicate(xg[mrows * 6144].ReinterpretCast<half>(), (half)0.0f, (16 - mrows) * 3072);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[1]);
                    if (!(abl & 256)) pf_pack16u8_big(xg, 6144, stg, gxp8, xp_b, M1, mi, ones, ev.epk, ev.epkf);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[1]);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            pf_gemm8(ev, ub, l1, l0a, l0b, l0c, gw, wb_, gxp8, xp_b, gyg, yg_f, xauxl, 48, mc, 512, 6144, 0, tixl, abl); // gu
            if (!(abl & 512)) { // 阶段3: silu*w -> qx8 -> hp8 打包 + aux 写 GM 池
                LocalTensor<float> yt = ub.ReinterpretCast<float>();
                LocalTensor<float> tp = ub[32768].ReinterpretCast<float>();
                LocalTensor<float> ab = ub[49152].ReinterpretCast<float>();
                LocalTensor<float> m64 = ub[65536].ReinterpretCast<float>();
                LocalTensor<half> xh = ub[73728].ReinterpretCast<half>();
                LocalTensor<uint8_t> xu8 = ub[81920];
                LocalTensor<float> sc = ub[86016].ReinterpretCast<float>();
                LocalTensor<uint8_t> xq0 = ub[98304], xq1 = ub[100352];
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::UnaryRepeatParams u_su(1, 1, 32, 64);
                AscendC::BinaryRepeatParams b_su(1, 1, 1, 32, 64, 32);
                AscendC::BinaryRepeatParams b_mu(1, 1, 1, 32, 32, 64);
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
                    LocalTensor<float> amax = sc, sx = sc[64], c127 = sc[128], ttv = sc[192];
                    AscendC::Abs(ab, tp, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Max<float, false>(m64, ab, ab[64], FULL, 32, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceMax<float>(ab, m64, 32, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceMax<float>(amax, ab, 4, 64, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(amax, amax, 1e-30f, 32);
                    AscendC::Duplicate(c127, 127.0f, 32);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(sx, amax, 1.0f / 127.0f, 32);
                    AscendC::Div(ttv, c127, amax, 32);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(m64, ttv, 4, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1);
                    AscendC::Mul<float, false>(ab, tp, m64, FULL, 32, bgs);
                    AscendC::Mul<float, false>(ab[64], tp[64], m64, FULL, 32, bgs);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tp.ReinterpretCast<int32_t>(), ab, RoundMode::CAST_RINT, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(ab, tp.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(ab, ab, 128.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(xh, ab, RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(xu8, xh, RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    { // u8(q+128) -> i8 q 位模式: ^0x80 = (|c)-(&c); half->i8 Cast 不可用, 保留 +128 链后翻位; ab 作中间
                        LocalTensor<uint16_t> xuu = xu8.ReinterpretCast<uint16_t>();
                        LocalTensor<uint16_t> abu = ab.ReinterpretCast<uint16_t>();
                        AscendC::BinaryRepeatParams bm8(1, 1, 0, 8, 8, 0);
                        AscendC::SetVectorMask<half>(FULL, FULL);
                        AscendC::Or<uint16_t, false>(abu, xuu, mk, FULL, 16, bm8);
                        AscendC::And<uint16_t, false>(xuu, xuu, mk, FULL, 16, bm8);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub<int16_t, false>(xuu.ReinterpretCast<int16_t>(), abu.ReinterpretCast<int16_t>(), xuu.ReinterpretCast<int16_t>(), FULL, 16, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetVectorMask<float>(0, 0xFFFFFFFFULL);
                    AscendC::Adds<float, false>(hsx[mi * 32], sx, 0.0f, FULL, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::SetVectorMask<float>(FULL, FULL);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[1]);
                    pf_pack16u8(xu8, 256, 256, xq0, xq1, ghp, hoff, M1, mi, ones, ev.epk, ev.epkf);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf[1]);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                uint64_t ha = (hoff + (uint64_t)M1 * 4096) / 4; // 分片尾的 sx 段 (f32 元素偏移)
                AscendC::DataCopy(ghpf[ha], hsx, M1 * 32);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            hoff += pf_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 行切: 每核处理本层全部专家在本核 768 行 (6144 列中 [core*768, +768)) 的 down, y 单缓冲列不相交 (确定性)
extern "C" __global__ __aicore__ void k_pf_down(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR hp, GM_ADDR y, GM_ADDR y16, int32_t layer, int32_t T, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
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
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int core = (int)AscendC::GetBlockIdx();
    int abl = layer >> 8; // down 专属位: 1024 y 清零 2048 末尾 f16 回传
    layer &= 0xFF;
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw, ghp;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    ghp.SetGlobalBuffer((__gm__ uint8_t*)hp, 8 << 20);
    GlobalTensor<float> gy, ghpf;
    gy.SetGlobalBuffer((__gm__ float*)y, (uint64_t)PF_T * 6144);
    ghpf.SetGlobalBuffer((__gm__ float*)hp, 2 << 20);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    LocalTensor<int32_t> etl = ub[UB_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[UB_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[UB_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<float> hsx = ub[UB_HAUX].ReinterpretCast<float>();
    LocalTensor<uint16_t> mk = ub[UB_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    for (int i = 0; i < 2; i++) {
        ev.eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ev.eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ev.ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        ev.exa[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        ev.exaf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        ev.ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
        ev.ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
        ev.epk[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.epkf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    ev.ewb = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewbf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    ev.em = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.emf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.ewr = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewrf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::Duplicate(mk[48], (uint16_t)0x8888, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    { // gather 转置偏移表 (down: axs=2): gix[g*64+t] = (t*2 + g)*4
        LocalTensor<int32_t> gixi = ub[UB_GIX].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> bt = ub[UB_XAT].ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(bt, 0, 64u);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(bt, bt, 2 * 4, 64);
        AscendC::PipeBarrier<PIPE_V>();
        for (int g = 0; g < 2; g++) AscendC::Adds(gixi[g * 64], bt, g * 4, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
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
        uint64_t wb_ = (uint64_t)layer * PF_NEXP * PF_EXPB + (uint64_t)slot * PF_EXPB + PF_GU + (uint64_t)core * 107520; // 本核 down 槽 (3 块 x 35840)
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            int M1 = (mc + 15) / 16;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            uint64_t ha = (hoff + (uint64_t)M1 * 4096) / 4;
            AscendC::DataCopy(hsx, ghpf[ha], M1 * 32);
            AscendC::PipeBarrier<PIPE_ALL>();
            pf_gemm8(ev, ub, l1, l0a, l0b, l0c, gw, wb_, ghp, hoff, gy, (uint64_t)core * 768, hsx, 2, mc, 768, 256, 1, tixl, abl);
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
