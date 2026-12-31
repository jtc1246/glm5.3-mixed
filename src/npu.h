#ifndef GLM_NPU_H
#define GLM_NPU_H

// GLM-5.3 NPU 侧 (8x 310P3): 路由专家 FFN. 每芯每层链: k_gemm_w8gu2(带铃, 每核独吞一专家, 尾部融合 silu+qx8) -> k_gemm_w8sp -> done
// x 的 qx8 量化在 CPU (照搬 qwen host_norm_push 思路), 上传即 [xrep|xaux]; 片上不跑任何 x 侧向量 kernel
// (2026-11-30 实测否决整层融合: GM 屏障 x3 比 kernel 边界更贵, 融合链 175µs vs 分链 158µs; 预入队+FAST_LAUNCH 边界仅 ~5-7µs)
// 权重加载时直接从 npu_experts/layer_XX.bin (Pollard 原始 packing) repack 成 kernel 布局, 无离线 packed 文件; 专家地址动态 -> kernel 从 GM 表取偏移 (host 敲铃前写好)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
#include "bar.h"
#include "repack.h"
#include "aclrtlaunch_k_db_gate.h"
#include "aclrtlaunch_k_tagfill.h"
#include "aclrtlaunch_k_qx8.h"
#include "aclrtlaunch_k_qx8g.h"
#include "aclrtlaunch_k_gemm_w8g.h"
#include "aclrtlaunch_k_gemm_w8gu.h"
#include "aclrtlaunch_k_gemm_w8gu2.h"
#include "aclrtlaunch_k_gemm_w8sp.h"
#include "aclrtlaunch_k_silu_w.h"
#include "aclrtlaunch_k_pf_gu.h"
#include "aclrtlaunch_k_pf_down.h"

namespace {
namespace Npu {

const int NCHIP = 8, N_MOE = 75, TOPK_N = 8;
const uint64_t GU_BYTES = 1720320, DN_BYTES = 860160, EXP_BYTES = GU_BYTES + DN_BYTES;
const int N_NPU_EXP = 244, GPU_PER_LAYER = 12;
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;
const int D_ = 6144, FFE_ = 2048;
// npu_experts 层 bin 源布局 (consolidate_npu_experts.py): [gate|up|down packed i32][gate|up|down scale bf16], 各段内 256 专家平铺
const uint64_t EXP_P = 6291456, EXP_S = 196608, SEC = 256 * EXP_P, SSEC = 256 * EXP_S, SRC_LAYER_B = 3 * (SEC + SSEC);
// 合并上传 scratch 布局 (字节偏移): x 由 CPU 预量化 (照搬 qwen qx8_cpu), 上传 [xrep 4 副本][xaux 3 段] 而非 f32 原文
const int XREP_B = 4 * D_, XAUX_B = (D_ / 128) * 8 * 3 * 4, REPAUX_B = XREP_B + XAUX_B;
const int UP_XREP = 0, UP_XAUX = XREP_B, UP_TGU = REPAUX_B, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_TOTAL = UP_WV + 32;

// 与 k_qx8/k_qx8g 同算法/同布局的 CPU 版 (照搬 qwen_npu/qwen.cpp): rep = 4 份旋转副本, aux = [sx|tt|nc2] 各 [KS][8] 复制
void qx8_cpu(const float* x, int k, uint8_t* rep, float* aux) {
    int KS = k / 128;
    uint8_t xu[8704];
    for (int g = 0; g < KS; g++) {
        float amax = 1e-30f;
        for (int i = 0; i < 128; i++) amax = std::max(amax, std::fabs(x[g * 128 + i]));
        float sx = amax * (1.0f / 127.0f), inv = 127.0f / amax;
        float sum = 0; // 整数和 <= 255*128, f32 精确
        for (int i = 0; i < 128; i++) {
            int q = (int)lrintf(x[g * 128 + i] * inv) + 128;
            xu[g * 128 + i] = (uint8_t)q;
            sum += q;
        }
        float tt = (sum - 16384.0f) * -8.0f * sx; // -8*Sx*sx (运算顺序与 kernel 一致)
        for (int j = 0; j < 8; j++) {
            aux[g * 8 + j] = sx;
            aux[KS * 8 + g * 8 + j] = tt;
            aux[2 * KS * 8 + g * 8 + j] = -128.0f * sx;
        }
    }
    for (int c = 0; c < 4; c++) // 旋转副本: 组 g 的 128B 放在副本 g%4 的 512*(g/4) 处
        for (int j = 0; j < KS / 4; j++) memcpy(rep + (size_t)c * k + j * 512, &xu[(4 * j + c) * 128], 128);
}

bool G_avx512 = __builtin_cpu_supports("avx512f");

// 与 qx8_cpu 逐字节一致的 AVX512 版 (照搬 qwen; cvtps_epi32 的 RINT 就是 ties-even, 同 lrintf; 整数和精确)
__attribute__((target("avx512f"))) void qx8_avx512(const float* x, int k, uint8_t* rep, float* aux) {
    int KS = k / 128;
    uint8_t xu[8704];
    for (int g = 0; g < KS; g++) {
        const float* xg = x + g * 128;
        __m512 vm = _mm512_setzero_ps();
        for (int j = 0; j < 128; j += 16) vm = _mm512_max_ps(vm, _mm512_abs_ps(_mm512_loadu_ps(xg + j)));
        float amax = _mm512_reduce_max_ps(vm);
        if (amax < 1e-30f) amax = 1e-30f;
        float sx = amax * (1.0f / 127.0f), inv = 127.0f / amax;
        __m512 vinv = _mm512_set1_ps(inv);
        __m512i vsum = _mm512_setzero_si512(), v128 = _mm512_set1_epi32(128);
        for (int j = 0; j < 128; j += 16) {
            __m512i q = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xg + j), vinv)), v128);
            vsum = _mm512_add_epi32(vsum, q);
            _mm_storeu_si128((__m128i*)(xu + g * 128 + j), _mm512_cvtepi32_epi8(q));
        }
        float tt = ((float)_mm512_reduce_add_epi32(vsum) - 16384.0f) * -8.0f * sx;
        for (int j = 0; j < 8; j++) {
            aux[g * 8 + j] = sx;
            aux[KS * 8 + g * 8 + j] = tt;
            aux[2 * KS * 8 + g * 8 + j] = -128.0f * sx;
        }
    }
    for (int c = 0; c < 4; c++)
        for (int j = 0; j < KS / 4; j++) memcpy(rep + (size_t)c * k + j * 512, &xu[(4 * j + c) * 128], 128);
}

// 无 avx512 时的 AVX2 回退 (照搬 qwen), 与 avx512 版逐字节一致 (cvtps_epi32 同为 ties-even; 打包值域 [1,255], packs/packus 两次饱和无损)
__attribute__((target("avx2"))) void qx8_avx2(const float* x, int k, uint8_t* rep, float* aux) {
    int KS = k / 128;
    uint8_t xu[8704];
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int g = 0; g < KS; g++) {
        const float* xg = x + g * 128;
        __m256 vm = _mm256_setzero_ps();
        for (int j = 0; j < 128; j += 8) vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_loadu_ps(xg + j), vabs));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4e));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xb1));
        float amax = _mm_cvtss_f32(m4);
        if (amax < 1e-30f) amax = 1e-30f;
        float sx = amax * (1.0f / 127.0f), inv = 127.0f / amax;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i vsum = _mm256_setzero_si256(), v128 = _mm256_set1_epi32(128);
        for (int j = 0; j < 128; j += 32) { // 32 个 int32 -> packs/packus (按 128 位 lane) -> permutevar8x32 恢复顺序
            __m256i q0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + j), vinv)), v128);
            __m256i q1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + j + 8), vinv)), v128);
            __m256i q2 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + j + 16), vinv)), v128);
            __m256i q3 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + j + 24), vinv)), v128);
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
            __m256i b = _mm256_packus_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
            _mm256_storeu_si256((__m256i*)(xu + g * 128 + j), _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
        float tt = ((float)_mm_cvtsi128_si32(s4) - 16384.0f) * -8.0f * sx;
        for (int j = 0; j < 8; j++) {
            aux[g * 8 + j] = sx;
            aux[KS * 8 + g * 8 + j] = tt;
            aux[2 * KS * 8 + g * 8 + j] = -128.0f * sx;
        }
    }
    for (int c = 0; c < 4; c++)
        for (int j = 0; j < KS / 4; j++) memcpy(rep + (size_t)c * k + j * 512, &xu[(4 * j + c) * 128], 128);
}

void qx8_host(const float* x, int k, uint8_t* repaux) { // rep 与 aux 连续放置
    if (G_avx512) qx8_avx512(x, k, repaux, (float*)(repaux + 4 * k));
    else qx8_avx2(x, k, repaux, (float*)(repaux + 4 * k));
}

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}

// prefill chunk 常量 (与 kernels_glm_npu.cpp 的 PF_* 一致); fp16 路径: x 为 f16 池 (GPU 的 P_xh2 原样下发), 无 aux
const int PF_T = 1024;
const uint64_t PF_XP = 48ull * 4 * 4096, PF_YG = 64ull * 512 * 4;
const uint64_t PF_SCR = PF_XP + PF_YG;
const uint64_t PF_META_B = 244 * 2 * 4 + (PF_T * 8 + 8) * 4 * 2 + 248 * 4; // etab + tix + wrt + hoff (hp 池各专家起始偏移, 补到 248 个凑 32B 整倍数供 DataCopy)

struct Chip {
    aclrtContext ctx = nullptr;
    aclrtStream st = nullptr;
    void* d_w = nullptr; // 权重 blob (LAYER_BYTES * 75)
    void *d_scr = nullptr, *d_yall = nullptr, *d_hall = nullptr, *d_hrep = nullptr, *d_haux = nullptr, *d_y = nullptr, *d_flag = nullptr;
    void *d_pfscr = nullptr, *d_pfhp = nullptr, *d_pfout = nullptr; // prefill 共享 scratch (kernel 流内串行, 单份)
    void *d_pfx[2] = {}, *d_pfmeta[2] = {}, *d_pfy16[2] = {}; // 按批奇偶双份: 下一批上传/转换与在飞 kernel 重叠
    uint8_t* pf_pin = nullptr; // xpool+meta 上传 staging (pinned)
    uint16_t* pfy_pin = nullptr; // [PF_T][6144] y 回收 (pinned, f16)
    uint8_t* wpin[2] = {}; // 加载期 repack 输出 staging (pinned, 奇偶双缓冲, 载完释放)
    uint8_t* pin = nullptr; // UP_TOTAL 上传 staging (pinned)
    float* y_pin = nullptr; // [D_] partial 回收 (pinned)
    int32_t* f_pin = nullptr; // doorbell 轮询读缓冲 (pinned, 512B)
    volatile int32_t* barf = nullptr; // d_flag 的 BAR MMIO 直访指针 (探测命中时非空, 敲铃/轮询免 memcpy)
    int32_t hole = N_MOE * 244; // 权重 blob 的洞槽 (全局专家序号): BAR 可见页所在专家槽空出放标志页, 其后专家整体后移一槽; 默认在末尾 = 恒等
    int32_t seq = 0; // 门铃/完成序号 (单调)
};
Chip G_chips[NCHIP];
bool G_npu_on = false;
uint8_t* G_pfx_pin[2] = {}; // prefill x 共享上传缓冲 (ACL pinned, 全部芯从同一份 h2d; CUDA 侧注册后 d2h 直写, 零 host memcpy)

void chip_bind(int c) { ck(aclrtSetCurrentContext(G_chips[c].ctx), "SetCurrentContext"); }

// 取自然序 nibble (0..15, 即 q+8) 与 per-128 scale: proj 0 gate [2048][6144], 1 up, 2 down [6144][2048]
void fill_nat16(const uint32_t* pk, const uint16_t* sc, int kfull, int row0, int col0, int k, int8_t* nat, float* s16) {
    for (int r = 0; r < 16; r++) {
        const uint32_t* prow = pk + (uint64_t)(row0 + r) * (kfull / 8) + col0 / 8;
        for (int w = 0; w < k / 8; w++) {
            uint32_t v = prow[w];
            for (int e = 0; e < 8; e++) nat[(size_t)r * k + w * 8 + e] = (int8_t)((v >> (4 * e)) & 0xF);
        }
        const uint16_t* srow = sc + (uint64_t)(row0 + r) * (kfull / 128) + col0 / 128;
        for (int g = 0; g < k / 128; g++) {
            float sv = Repack::bf2f(srow[g]);
            for (int j = 0; j < 8; j++) s16[(size_t)r * (k / 16) + g * 8 + j] = sv;
        }
    }
}

// 打包专家 e 在芯 c 的切片到 out (EXP_BYTES): gu 行切 [c*256, +256), 直接写 kernel ni16 布局 (2 块 x16 ni); down 列切同范围, 每核 3 块 x256 行
void pack_expert_chip(const uint8_t* lay, int e, int c, uint8_t* out) {
    auto packed = [&](int proj) { return (const uint32_t*)(lay + (uint64_t)proj * SEC + (uint64_t)e * EXP_P); };
    auto scale = [&](int proj) { return (const uint16_t*)(lay + 3 * SEC + (uint64_t)proj * SSEC + (uint64_t)e * EXP_S); };
    int8_t nat[16 * 6144];
    float s16[16 * 384];
    const uint64_t GU_BLK = GU_BYTES / 2; // 块 (gate/up 各一) = 24 sp x 35840B
    for (int blk = 0; blk < 2; blk++)
        for (int ni = 0; ni < 16; ni++) {
            fill_nat16(packed(blk), scale(blk), D_, c * 256 + ni * 16, 0, D_, nat, s16);
            Repack::pack_w8_16rows(D_, 16, ni, nat, s16, out + blk * GU_BLK);
        }
    uint8_t* dbase = out + GU_BYTES;
    for (int core = 0; core < 8; core++)
        for (int b = 0; b < 3; b++)
            for (int ni = 0; ni < 16; ni++) {
                fill_nat16(packed(2), scale(2), FFE_, core * 768 + b * 256 + ni * 16, c * 256, 256, nat, s16);
                Repack::pack_w8_16rows(256, 16, ni, nat, s16, dbase + (core * 3 + b) * 16ull * 2240);
            }
}

// 全量权重加载: 全部层的装配内存启动时一次 mmap 虚拟分配 (不触碰, 物理页由读入时产生, pack 完一层立即 madvise 归还);
// 8 个读 worker 动态领 64MB 块任务 (每任务独立 open + O_DIRECT, 目标地址随任务带上, 直接读到位, 零 memcpy);
// 读完的块进有界完成队列 (唯一的读侧阻塞点: 队列满, pack 消费时弹出) -> 32 线程 pack 成 8 芯 kernel 布局 (奇偶双 pinned) -> 8 线程 h2d (与下层 pack 重叠)
void load_all(const char* dir) {
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    uint8_t* base = (uint8_t*)mmap(nullptr, (uint64_t)N_MOE * SRC_LAYER_B, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) { fprintf(stderr, "❌ 装配内存 mmap 失败\n"); _Exit(1); } // 374GB 纯虚拟地址, 不预触碰
    const uint64_t RD_CHUNK_B = 64ull << 20; // 读任务粒度 (4K 整倍数, 满足 O_DIRECT 对齐)
    const int CPL = (int)((SRC_LAYER_B + RD_CHUNK_B - 1) / RD_CHUNK_B); // 每层任务数
    const int BQ_CAP = 48; // 完成队列容量: 读最多领先 pack 消费 48+8 块 (~3.5GB 物理页在飞)
    std::deque<int> bq; // 完成通知队列 (元素 = 块所属层号)
    std::mutex bq_mu;
    std::condition_variable cv_push, cv_pop;
    std::atomic<int> rd_left[N_MOE]; // 每层未完成块数 (pack 主循环弹队列时递减), 归零即该层就绪
    for (int m = 0; m < N_MOE; m++) rd_left[m].store(CPL);
    std::atomic<uint64_t> rd_next{0}; // 全局任务号: worker 动态领取, 层 = t/CPL, 块 = t%CPL
    std::vector<std::thread> rws;
    for (int w = 0; w < 8; w++) rws.emplace_back([&] {
        while (true) {
            uint64_t t = rd_next.fetch_add(1);
            if (t >= (uint64_t)N_MOE * CPL) break;
            int m = (int)(t / CPL), c = (int)(t % CPL);
            uint64_t off = (uint64_t)c * RD_CHUNK_B, len = std::min(RD_CHUNK_B, SRC_LAYER_B - off);
            uint8_t* dst = base + (uint64_t)m * SRC_LAYER_B + off; // 目标地址随任务确定, 直接读到位
            char p[512];
            snprintf(p, sizeof(p), "%s/npu_experts/layer_%02d.bin", dir, m + 3);
            int fd = open(p, O_RDONLY | O_DIRECT); // 每任务独立打开; O_DIRECT 绕过 page cache (374GB 流读会反复逐出)
            if (fd < 0) fd = open(p, O_RDONLY); // 文件系统不支持 O_DIRECT 则回退
            if (fd < 0) { fprintf(stderr, "❌ 打不开 %s\n", p); _Exit(1); }
            for (uint64_t got = 0; got < len;) {
                ssize_t r = pread(fd, dst + got, len - got, off + got);
                if (r <= 0) { fprintf(stderr, "❌ pread layer_%02d\n", m + 3); _Exit(1); }
                got += r;
            }
            close(fd);
            std::unique_lock<std::mutex> lk(bq_mu);
            cv_push.wait(lk, [&] { return (int)bq.size() < BQ_CAP; }); // 唯一的读侧阻塞点: 队列满
            bq.push_back(m);
            cv_pop.notify_one();
        }
    });
    std::vector<std::thread> h2d; // 在飞 h2d 线程 (1/4 层块粒度, 与后续 pack 重叠)
    for (int m = 0; m < N_MOE; m++) {
        while (rd_left[m].load(std::memory_order_relaxed) > 0) { // 弹完成队列直到本层就绪 (附带推进后面层的计数)
            int im;
            {
                std::unique_lock<std::mutex> lk(bq_mu);
                cv_pop.wait(lk, [&] { return !bq.empty(); });
                im = bq.front();
                bq.pop_front();
                cv_push.notify_one();
            }
            rd_left[im].fetch_sub(1, std::memory_order_relaxed);
        }
        for (auto& t2 : h2d) t2.join(); // 等 m-1 层 h2d 完 (m+1 层 pack 复用其 pinned 奇偶)
        h2d.clear();
        const uint8_t* src = base + (uint64_t)m * SRC_LAYER_B;
        const int CHUNK = N_NPU_EXP / 4; // 61 专家/块: pack 完一块立即起该块 h2d, 与下一块 pack 重叠
        for (int k0 = 0; k0 < N_NPU_EXP; k0 += CHUNK) {
            std::atomic<int> next{GPU_PER_LAYER + k0}; // 专家 0..GPU_PER_LAYER-1 留 GPU
            std::vector<std::thread> pk;
            for (int t = 0; t < 32; t++) pk.emplace_back([&] {
                while (true) {
                    int e = next.fetch_add(1);
                    if (e >= GPU_PER_LAYER + k0 + CHUNK) break;
                    for (int c = 0; c < NCHIP; c++) pack_expert_chip(src, e, c, G_chips[c].wpin[m & 1] + (uint64_t)(e - GPU_PER_LAYER) * EXP_BYTES);
                }
            });
            for (auto& t2 : pk) t2.join();
            for (int c = 0; c < NCHIP; c++) h2d.emplace_back([c, m, k0, CHUNK] {
                Chip& ch = G_chips[c];
                uint64_t off = (uint64_t)k0 * EXP_BYTES, len = (uint64_t)CHUNK * EXP_BYTES;
                ck(aclrtSetCurrentContext(ch.ctx), "load ctx");
                uint64_t lo = (uint64_t)m * LAYER_BYTES + off, hb = (uint64_t)ch.hole * EXP_BYTES; // 逻辑偏移 -> 物理 (跨洞拆两段)
                const uint8_t* src = ch.wpin[m & 1] + off;
                while (len) {
                    uint64_t seg = lo < hb && lo + len > hb ? hb - lo : len;
                    ck(aclrtMemcpy((char*)ch.d_w + lo + (lo >= hb ? EXP_BYTES : 0), seg, src, seg, ACL_MEMCPY_HOST_TO_DEVICE), "h2d layer");
                    lo += seg;
                    src += seg;
                    len -= seg;
                }
            });
        }
        madvise(base + (uint64_t)m * SRC_LAYER_B, SRC_LAYER_B, MADV_DONTNEED); // 本层已 pack 进 pinned, 立即归还物理页
    }
    for (auto& t2 : h2d) t2.join();
    for (auto& t2 : rws) t2.join();
    munmap(base, (uint64_t)N_MOE * SRC_LAYER_B);
    std::vector<std::thread> fts; // 加载期 pinned staging 释放 (需各自 context)
    for (int c = 0; c < NCHIP; c++) fts.emplace_back([c] {
        ck(aclrtSetCurrentContext(G_chips[c].ctx), "free ctx");
        aclrtFreeHost(G_chips[c].wpin[0]);
        aclrtFreeHost(G_chips[c].wpin[1]);
        G_chips[c].wpin[0] = G_chips[c].wpin[1] = nullptr;
    });
    for (auto& t2 : fts) t2.join();
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    fprintf(stderr, "ℹ️ NPU 权重加载+repack 完成 (%.1fGB 源 -> 8 芯 x %.1fGB, %.1fs)\n", SRC_LAYER_B * N_MOE / 1e9, LAYER_BYTES * N_MOE / 1e9, t1 - t0);
}

int G_chip_dev[NCHIP]; // 槽位 c -> ACL 逻辑设备号 (pick_cards 按整卡填充)

// 以整卡为单位选 NCHIP/2 张卡 (每卡 2 芯, 不允许拆卡)。GLM_NPU_CARDS=逗号分隔卡号 (npu-smi info -m 的 NPU ID) 显式指定,
// 数量必须正好 NCHIP/2、卡号必须存在且不重复; 不传则默认从卡号 58000 起升序选, 到头回绕到更小的卡号继续升序。
// 卡号/逻辑号通过驱动 dcmi 枚举 (libdcmi.so 无头文件, 按官方 DCMI API 原型 dlsym)
void pick_cards() {
    void* h = dlopen("libdcmi.so", RTLD_NOW);
    if (!h) h = dlopen("/usr/local/Ascend/driver/lib64/driver/libdcmi.so", RTLD_NOW); // 驱动默认安装路径
    if (!h) { fprintf(stderr, "❌ 打不开 libdcmi.so (需要 NPU 驱动): %s\n", dlerror()); _Exit(1); }
    int (*d_init)(void) = (int (*)(void))dlsym(h, "dcmi_init");
    int (*d_cards)(int*, int*, int) = (int (*)(int*, int*, int))dlsym(h, "dcmi_get_card_list");
    int (*d_ndev)(int, int*) = (int (*)(int, int*))dlsym(h, "dcmi_get_device_num_in_card");
    int (*d_lid)(int*, int, int) = (int (*)(int*, int, int))dlsym(h, "dcmi_get_device_logic_id");
    if (!d_init || !d_cards || !d_ndev || !d_lid) { fprintf(stderr, "❌ libdcmi.so 缺少所需符号\n"); _Exit(1); }
    int r = d_init();
    if (r != 0) { fprintf(stderr, "❌ dcmi_init 失败: %d\n", r); _Exit(1); }
    int n = 0, ids[64];
    r = d_cards(&n, ids, 64);
    if (r != 0 || n <= 0) { fprintf(stderr, "❌ dcmi 枚举 NPU 卡失败 (ret=%d, n=%d)\n", r, n); _Exit(1); }
    std::vector<int> sel;
    const char* env = getenv("GLM_NPU_CARDS");
    if (env) {
        char buf[512];
        snprintf(buf, sizeof(buf), "%s", env);
        for (char* t = strtok(buf, ","); t; t = strtok(nullptr, ",")) sel.push_back(atoi(t));
        if ((int)sel.size() != NCHIP / 2) { fprintf(stderr, "❌ GLM_NPU_CARDS 需要正好 %d 个卡号 (每卡 2 芯 x %d 芯), 实际给了 %d 个\n", NCHIP / 2, NCHIP, (int)sel.size()); _Exit(1); }
        for (int i = 0; i < NCHIP / 2; i++) {
            if (std::find(ids, ids + n, sel[i]) == ids + n) { fprintf(stderr, "❌ 卡号 %d 不存在 (机器上有:", sel[i]); for (int j = 0; j < n; j++) fprintf(stderr, " %d", ids[j]); fprintf(stderr, ")\n"); _Exit(1); }
            for (int j = 0; j < i; j++) if (sel[j] == sel[i]) { fprintf(stderr, "❌ 卡号 %d 重复\n", sel[i]); _Exit(1); }
        }
    } else {
        if (n < NCHIP / 2) { fprintf(stderr, "❌ 机器上只有 %d 张卡, 需要 %d 张\n", n, NCHIP / 2); _Exit(1); }
        std::vector<int> all(ids, ids + n);
        auto grp = [](int x) { return x >= 58000 ? 0 : 1; }; // 组0 = >=58000 升序优先, 组1 = 回绕到更小的卡号
        std::sort(all.begin(), all.end(), [&](int a, int b) { return grp(a) != grp(b) ? grp(a) < grp(b) : a < b; });
        sel.assign(all.begin(), all.begin() + NCHIP / 2);
    }
    for (int i = 0; i < NCHIP / 2; i++) {
        int nd = 0;
        r = d_ndev(sel[i], &nd);
        if (r != 0 || nd != 2) { fprintf(stderr, "❌ 卡 %d 芯片数 %d != 2 (ret=%d), 必须整卡使用\n", sel[i], nd, r); _Exit(1); }
        for (int d = 0; d < 2; d++) {
            r = d_lid(&G_chip_dev[i * 2 + d], sel[i], d);
            if (r != 0) { fprintf(stderr, "❌ 卡 %d 取芯 %d 逻辑号失败: %d\n", sel[i], d, r); _Exit(1); }
        }
    }
    fprintf(stderr, "ℹ️ NPU 选卡%s:", env ? " (GLM_NPU_CARDS)" : " (默认: 从 58000 起升序回绕)");
    for (int i = 0; i < NCHIP / 2; i++) fprintf(stderr, " %d(芯%d,%d)", sel[i], G_chip_dev[i * 2], G_chip_dev[i * 2 + 1]);
    fprintf(stderr, "\n");
}

void init(const char* dir) {
    pick_cards();
    ck(aclInit(nullptr), "aclInit");
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    (void)t0;
    std::vector<std::thread> ths;
    for (int c = 0; c < NCHIP; c++) ths.emplace_back([c] {
        Chip& ch = G_chips[c];
        ck(aclrtSetDevice(G_chip_dev[c]), "SetDevice");
        ck(aclrtCreateContext(&ch.ctx, G_chip_dev[c]), "CreateContext");
        ck(aclrtCreateStreamWithConfig(&ch.st, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "CreateStream");
        ck(aclrtMalloc(&ch.d_w, LAYER_BYTES * N_MOE + EXP_BYTES, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc blob"); // 多一个专家槽 = BAR 标志页的洞
        auto al = [&](void** p, size_t n) {
            aclError r = aclrtMalloc(p, n, ACL_MEM_MALLOC_NORMAL_ONLY); // 小缓冲用普通页, 不与 47GB 权重 blob 抢大页池 (碎片化致 201MB 分配失败)
            if (r != ACL_SUCCESS) {
                size_t fr = 0, tt = 0;
                aclrtGetMemInfo(ACL_DDR_MEM, &fr, &tt);
                fprintf(stderr, "❌ 芯 %d aclrtMalloc %.1fMB 失败 %d (free %.1fMB)\n", c, n / 1e6, (int)r, fr / 1e6);
                _Exit(1);
            }
            ck(aclrtMemset(*p, n, 0, n), "Memset");
        };
        al(&ch.d_scr, UP_TOTAL);
        al(&ch.d_yall, (uint64_t)TOPK_N * 512 * 4);
        al(&ch.d_hall, FFE_ * 4);
        al(&ch.d_hrep, 4 * FFE_);
        al(&ch.d_haux, (uint64_t)(FFE_ / 128) * 8 * 3 * 4);
        al(&ch.d_y, D_ * 4);
        al(&ch.d_flag, 4096); // BAR 探测命中时 d_flag 会换成 blob 洞里的可见页, 此块留作回退
        for (int b = 0; b < 2; b++) {
            al(&ch.d_pfx[b], (uint64_t)PF_T * D_ * 2); // f16 池
            al(&ch.d_pfmeta[b], PF_META_B);
            al(&ch.d_pfy16[b], (uint64_t)PF_T * D_ * 2);
        }
        al(&ch.d_pfscr, 8 * PF_SCR);
        al(&ch.d_pfhp, 16 << 20);
        al(&ch.d_pfout, (uint64_t)PF_T * D_ * 4);
        ck(aclrtMallocHost((void**)&ch.pf_pin, PF_META_B), "MallocHost pf");
        ck(aclrtMallocHost((void**)&ch.pfy_pin, (uint64_t)PF_T * D_ * 2), "MallocHost pfy");
        ck(aclrtMallocHost((void**)&ch.pin, UP_TOTAL), "MallocHost pin");
        ck(aclrtMallocHost((void**)&ch.y_pin, D_ * 4), "MallocHost y");
        ck(aclrtMallocHost((void**)&ch.f_pin, 512), "MallocHost flag");
        ck(aclrtMallocHost((void**)&ch.wpin[0], LAYER_BYTES), "MallocHost w0");
        ck(aclrtMallocHost((void**)&ch.wpin[1], LAYER_BYTES), "MallocHost w1");
    });
    for (auto& t : ths) t.join();
    ck(aclrtSetCurrentContext(G_chips[0].ctx), "pin ctx");
    for (int b = 0; b < 2; b++) ck(aclrtMallocHost((void**)&G_pfx_pin[b], (uint64_t)PF_T * D_ * 2), "MallocHost pfx");
    if (getenv("GLM_NPU_NOBAR")) fprintf(stderr, "ℹ️ GLM_NPU_NOBAR 已设置, doorbell 全走 memcpy\n");
    if (!getenv("GLM_NPU_NOBAR") && Bar::open_map()) { // doorbell 标志页探测: 片上 kernel 给 blob 打标签 (权重未载, 覆盖无妨), 扫窗口找可见页
        int32_t seeds[NCHIP];
        for (int c = 0; c < NCHIP; c++) {
            Chip& ch = G_chips[c];
            seeds[c] = (int32_t)(std::chrono::steady_clock::now().time_since_epoch().count() ^ (getpid() << 8) ^ (c << 28));
            chip_bind(c);
            ck(ACLRT_LAUNCH_KERNEL(k_tagfill)(8, ch.st, ch.d_w, (int32_t)((LAYER_BYTES * N_MOE + EXP_BYTES) / 4096), seeds[c]), "tagfill");
        }
        for (int c = 0; c < NCHIP; c++) { chip_bind(c); ck(aclrtSynchronizeStream(G_chips[c].st), "tagfill sync"); }
        uint64_t offs[NCHIP];
        volatile int32_t* bars[NCHIP];
        aclrtContext ctxs[NCHIP];
        void* blobs[NCHIP];
        for (int c = 0; c < NCHIP; c++) { ctxs[c] = G_chips[c].ctx; blobs[c] = G_chips[c].d_w; }
        Bar::probe_blob(NCHIP, ctxs, blobs, LAYER_BYTES * N_MOE + EXP_BYTES, seeds, offs, bars);
        for (int c = 0; c < NCHIP; c++) {
            if (!bars[c]) continue;
            Chip& ch = G_chips[c];
            ch.hole = (int32_t)(offs[c] / EXP_BYTES); // 可见页所在专家槽空出当洞, 其后专家后移一槽
            ch.d_flag = (char*)ch.d_w + offs[c];
            ch.barf = bars[c];
            ck(aclrtMemset(ch.d_flag, 4096, 0, 4096), "flag 清零");
        }
    } else {
        fprintf(stderr, "⚠️ BAR 标志页探测: 0/%d 芯命中 (无 BAR 窗口), 全部 doorbell 走 memcpy\n", NCHIP);
    }
    load_all(dir);
    G_npu_on = true;
}

// 入队一层的 kernel 链 (x 已由 CPU 预量化; silu+qx8 已融进 w8gu2 尾部); 层首由 w8gu2 挂门铃
void enqueue_layer(int c, int gate_seq, int done_seq) {
    Chip& ch = G_chips[c];
    char* scr = (char*)ch.d_scr;
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu2)(8, ch.st, ch.d_w, scr + UP_TGU, scr + UP_XREP, scr + UP_XAUX, ch.d_yall, scr + UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux, 512, D_, ch.d_flag, gate_seq, 0), "w8gu2");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8sp)(8, ch.st, ch.d_w, scr + UP_TDN, ch.d_hrep, ch.d_haux, ch.d_y, D_, FFE_, ch.d_flag, 0, done_seq), "w8sp");
}

// host 侧: 填上传 staging 并 h2d + 敲铃. slots[i] = NPU 专家槽位 (0..243, GPU 命中填 0 且 w=0), wv = 路由权重, repaux = CPU 预量化的 [xrep|xaux]
void upload_ring(int c, int m, const int* slots, const float* wv, const uint8_t* repaux, int gate_seq) {
    Chip& ch = G_chips[c];
    memcpy(ch.pin + UP_XREP, repaux, REPAUX_B);
    int64_t* tg = (int64_t*)(ch.pin + UP_TGU);
    int64_t* td = (int64_t*)(ch.pin + UP_TDN);
    for (int i = 0; i < TOPK_N; i++) {
        uint64_t g = (uint64_t)m * N_NPU_EXP + slots[i]; // 全局专家序号 -> 物理槽 (洞槽之后 +1)
        uint64_t base = (g + (g >= (uint64_t)ch.hole ? 1 : 0)) * EXP_BYTES;
        tg[i] = (int64_t)base;
        td[i] = (int64_t)(base + GU_BYTES);
    }
    memcpy(ch.pin + UP_WV, wv, 32);
    ck(aclrtMemcpy(ch.d_scr, UP_TOTAL, ch.pin, UP_TOTAL, ACL_MEMCPY_HOST_TO_DEVICE), "h2d scr");
    if (ch.barf) *ch.barf = gate_seq; // BAR MMIO 敲铃 (数据 h2d 是同步拷贝, 返回即已落地; UC 写有序)
    else ck(aclrtMemcpy(ch.d_flag, 4, &gate_seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "ring");
}

// ---- prefill chunk: 上传本层 x(f16 [T][6144], 须为 G_pfx_pin 这类 ACL pinned) + meta([etab][tix][wrt][hoff]), 入队 k_pf_gu + k_pf_down ----
void pf_upload(int c, int par, const uint8_t* xh, int T, const uint8_t* meta) { // par = 批奇偶 (gen&1)
    Chip& ch = G_chips[c];
    memcpy(ch.pf_pin, meta, PF_META_B);
    ck(aclrtMemcpy(ch.d_pfx[par], (uint64_t)T * D_ * 2, xh, (uint64_t)T * D_ * 2, ACL_MEMCPY_HOST_TO_DEVICE), "pf x");
    ck(aclrtMemcpy(ch.d_pfmeta[par], PF_META_B, ch.pf_pin, PF_META_B, ACL_MEMCPY_HOST_TO_DEVICE), "pf meta");
}

void pf_run_layer(int c, int m, int T, int par, int32_t done_seq) { // 入队本层 chunk FFN (gu + down 两段, 流内串行即交接同步), done 走 doorbell 槽
    Chip& ch = G_chips[c];
    char* meta = (char*)ch.d_pfmeta[par];
    char* tix = meta + 244 * 2 * 4;
    char* wrt = tix + (PF_T * 8 + 8) * 4;
    char* hoff = wrt + (PF_T * 8 + 8) * 4;
    ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, ch.st, ch.d_w, meta, hoff, tix, wrt, ch.d_pfx[par], ch.d_pfscr, ch.d_pfhp, m, T, ch.hole, ch.d_flag, 0, 0), "pf_gu");
    ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, ch.st, ch.d_w, meta, hoff, tix, ch.d_pfhp, ch.d_pfout, ch.d_pfy16[par], m, T, ch.hole, ch.d_flag, 0, done_seq), "pf_down");
}

bool poll_done(int c, int32_t seq) { // 8 个 block 槽全部 >= seq
    Chip& ch = G_chips[c];
    // 轮询不走 BAR 直读: 8 worker 的 MMIO 读流 (上行 completion) 与 y d2h/邻芯传输同向冲突, 实测 decode 等npu +2.2ms, memcpy 轮询反而最快
    ck(aclrtMemcpy(ch.f_pin, 512, (char*)ch.d_flag + 64, 512, ACL_MEMCPY_DEVICE_TO_HOST), "poll");
    for (int b = 0; b < 8; b++) if (ch.f_pin[b * 16] < seq) return false;
    return true;
}

// ---- v2: 每芯常驻 worker (整 token 预下发 + 自旋流水), main 只发布数据与收归约 ----
std::atomic<uint64_t> G_tok_gen{0};
std::atomic<int> G_pub{-1}; // 本 token 已发布的 moe 层号
std::atomic<int> G_collect{0}; // 已收 partial 计数 (8 芯 x 层)
std::atomic<bool> G_stop{false};
std::atomic<int> G_moe_cnt{0}; // 本 token 将发布的 moe 层数
int G_slots_sh[TOPK_N];
float G_wv_sh[TOPK_N];
const uint8_t* G_repaux_sh = nullptr; // 指向 main 预量化好的 [xrep|xaux]
std::vector<std::thread> G_workers;
std::atomic<bool> G_run{false}; // 请求进行中: true = worker 死循环热自旋等工作, false = worker 停靠睡眠 (空闲不占 CPU)
std::mutex G_run_mu;
std::condition_variable G_run_cv;

void workers_run(bool on) { // 发布工作的入口自动置 true (兼容不走引擎的直接调用), 引擎请求结束置 false
    {
        std::lock_guard<std::mutex> lk(G_run_mu);
        G_run.store(on, std::memory_order_release);
    }
    if (on) G_run_cv.notify_all();
}

void worker_park() { // worker 空闲且无请求: 睡到下一个请求
    std::unique_lock<std::mutex> lk(G_run_mu);
    G_run_cv.wait(lk, [] { return G_run.load(std::memory_order_relaxed) || G_stop.load(std::memory_order_relaxed); });
}

double pf_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void worker_main(int c) {
    ck(aclrtSetCurrentContext(G_chips[c].ctx), "worker ctx");
    uint64_t seen = 0;
    while (!G_stop.load(std::memory_order_relaxed)) {
        uint64_t g = G_tok_gen.load(std::memory_order_acquire);
        if (g == seen) {
            if (!G_run.load(std::memory_order_relaxed)) worker_park();
            continue;
        }
        seen = g;
        Chip& ch = G_chips[c];
        int cnt = G_moe_cnt.load(std::memory_order_relaxed);
        int32_t base = ch.seq;
        for (int m = 0; m < cnt; m++) enqueue_layer(c, base + m + 1, base + m + 1); // 整 token 预下发
        ch.seq = base + cnt;
        for (int m = 0; m < cnt; m++) {
            while (G_pub.load(std::memory_order_acquire) < m) {} // 等 main 发布本层数据 (热自旋)
            upload_ring(c, m, G_slots_sh, G_wv_sh, G_repaux_sh, base + m + 1);
            if (ch.barf) for (double tr = pf_now(); pf_now() - tr < 100e-6;) {} // 链 ~140-155µs: 前段纯时钟自旋, 省下的 512B 轮询 d2h 不去挤同卡邻芯的传输
            while (!poll_done(c, base + m + 1)) {}
            ck(aclrtMemcpy(ch.y_pin, D_ * 4, ch.d_y, D_ * 4, ACL_MEMCPY_DEVICE_TO_HOST), "worker d2h");
            G_collect.fetch_add(1, std::memory_order_release);
        }
    }
}

// ---- prefill chunk worker (每芯一个常驻线程): 发布一层 -> 上传 x+meta, 入队 k_pf_moe+k_pf_red, 轮询, 收 y 到 pfy_pin ----
struct PfPub { int layer, T; const uint8_t* x; const uint8_t* meta; };
PfPub G_pfl_slot[2]; // 按 gen 奇偶的发布参数槽 (host 最多领先在飞批 1 个, 槽复用间隔 >= 2 批)
std::atomic<uint64_t> G_pfl_gen{0}; // 已发布批数 (单调)
std::atomic<uint64_t> G_pfl_done{0}; // 已完成 (批 x 芯) 累计数 (单调)

std::atomic<uint64_t> G_pfx_done{0}; // 共享 pinned x 已就绪的最新 gen (芯 0 worker 填一份, 其余芯等标志后直接 h2d)

double G_pf_t[8][4] = {}; // 每芯相位累计秒: 0 upload 1 launch 2 poll 3 y d2h (GLM_PROF 用)
int G_pf_tn = 0;

void pf_worker(int c) { // 新批优先: 一发布立即上传+排队 (与在飞 kernel 重叠), 空闲时轮询收最老批的 y
    ck(aclrtSetCurrentContext(G_chips[c].ctx), "pf ctx");
    Chip& ch = G_chips[c];
    uint64_t gen = 0;
    struct { int32_t seq; int par, T; } pend[2];
    int np = 0; // 在飞批数 (host 保证 <= 2)
    while (!G_stop.load(std::memory_order_relaxed)) {
        if (np < 2 && G_pfl_gen.load(std::memory_order_acquire) > gen) {
            gen++;
            const PfPub& pb = G_pfl_slot[gen & 1];
            double t0 = pf_now();
            // x 入共享 ACL pinned 只做一份 (芯 0), 其余芯裸自旋等标志; 槽位 gen&1 的复用间隔 >= 2 批, join 纪律保证 h2d 已完成
            if (c == 0) {
                memcpy(G_pfx_pin[gen & 1], pb.x, (uint64_t)pb.T * D_ * 2);
                G_pfx_done.store(gen, std::memory_order_release);
            } else while (G_pfx_done.load(std::memory_order_acquire) < gen) {}
            pf_upload(c, (int)(gen & 1), G_pfx_pin[gen & 1], pb.T, pb.meta);
            double t1 = pf_now();
            ch.seq++;
            pf_run_layer(c, pb.layer, pb.T, (int)(gen & 1), ch.seq);
            G_pf_t[c][0] += t1 - t0;
            G_pf_t[c][1] += pf_now() - t1;
            if (c == 0) G_pf_tn++;
            pend[np].seq = ch.seq;
            pend[np].par = (int)(gen & 1);
            pend[np++].T = pb.T;
            continue;
        }
        if (np == 0) {
            if (!G_run.load(std::memory_order_relaxed)) worker_park(); // 有在飞批时不停靠 (请求结束前必然收完)
            continue;
        }
        double t2 = pf_now();
        bool ok = poll_done(c, pend[0].seq);
        G_pf_t[c][2] += pf_now() - t2;
        if (!ok) continue;
        double t3 = pf_now();
        ck(aclrtMemcpy(ch.pfy_pin, (uint64_t)pend[0].T * D_ * 2, ch.d_pfy16[pend[0].par], (uint64_t)pend[0].T * D_ * 2, ACL_MEMCPY_DEVICE_TO_HOST), "pf y d2h");
        G_pf_t[c][3] += pf_now() - t3;
        G_pfl_done.fetch_add(1, std::memory_order_release);
        pend[0] = pend[1];
        np--;
    }
}

void pf_publish(int m, int T, const uint8_t* xh, const uint8_t* meta) { // 发布一批 (不等); walk 保证最多领先在飞批 1 个, host 缓冲 join 前不改写
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true); // 停靠中则唤醒 (正常生成期间只是一次 relaxed load)
    uint64_t g = G_pfl_gen.load(std::memory_order_relaxed) + 1;
    G_pfl_slot[g & 1] = {m, T, xh, meta};
    G_pfl_gen.store(g, std::memory_order_release);
}
uint64_t pf_published() { return G_pfl_gen.load(std::memory_order_relaxed); }
void pf_join_upto(uint64_t k) { while (G_pfl_done.load(std::memory_order_acquire) < (uint64_t)NCHIP * k) {} } // 等前 k 批全部完成 (含 y 回读)

void start_workers() { for (int c = 0; c < NCHIP; c++) { G_workers.emplace_back(worker_main, c); G_workers.back().detach(); G_workers.emplace_back(pf_worker, c); G_workers.back().detach(); } } // detach: 进程退出时不触发 joinable terminate
void start_token(int moe_cnt) {
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true); // 停靠中则唤醒
    G_moe_cnt.store(moe_cnt, std::memory_order_relaxed);
    G_pub.store(-1, std::memory_order_relaxed);
    G_collect.store(0, std::memory_order_relaxed);
    G_tok_gen.fetch_add(1, std::memory_order_release);
}
void publish(int m, const int* slots, const float* wv, const uint8_t* repaux) {
    memcpy(G_slots_sh, slots, sizeof(G_slots_sh));
    memcpy(G_wv_sh, wv, sizeof(G_wv_sh));
    G_repaux_sh = repaux;
    G_pub.store(m, std::memory_order_release);
}
void wait_layer(int m) { while (G_collect.load(std::memory_order_acquire) < NCHIP * (m + 1)) {} }

} // namespace Npu
} // namespace

#endif
