// GLM-5.3 混合推理引擎 (里程碑1: GPU 单设备 + 专家盘上流式, 正确性优先), extern "C" 给 python ctypes 调用
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "cu.h"
#include "npu.h"

using std::string;
using std::vector;

__asm__(".pushsection .rodata\n.balign 64\n.globl glm_fatbin\n.hidden glm_fatbin\nglm_fatbin:\n.incbin \"" FATBIN_PATH "\"\n.byte 0\n.popsection\n");
extern "C" const unsigned char glm_fatbin[];

namespace {

const int D = 6144, VOCAB = 154880, N_LAYER = 78, N_DENSE = 3;
const int Q_LORA = 2048, KV_LORA = 512, ROPE = 64, KV_DIM = 576;
const int N_HEAD = 64, QK_HD = 256, KVB_N = 64 * 448; // kv_b 行数 28672
const int FF_DENSE = 12288, FF_EXP = 2048;
const int N_EXP = 256, TOPK = 8, MAX_CTX = 4096;
const float SCALE = 0.0625f, EPS_LN = 1e-5f, EPS_SUB = 1e-6f, ROUTE_SCALE = 2.5f;
const uint64_t EXP_P = 6291456, EXP_S = 196608, EXP_SEC = 256 * EXP_P, EXP_SSEC = 256 * EXP_S; // 专家文件布局常量
inline uint64_t q4k_rb(int k) { return (uint64_t)k / 256 * 144; }
const uint64_t RB_D = q4k_rb(D), RB_QL = q4k_rb(Q_LORA), RB_KVL = q4k_rb(KV_LORA), RB_ATT = q4k_rb(16384), RB_FFD = q4k_rb(FF_DENSE), RB_FFE = q4k_rb(FF_EXP);
const uint64_t ATTN_L = 2048 * RB_D + 16384 * RB_QL + 576 * RB_D + (uint64_t)KVB_N * RB_KVL + (uint64_t)D * RB_ATT;
const uint64_t OFF_QB = 2048 * RB_D, OFF_KVA = OFF_QB + 16384 * RB_QL, OFF_KVB = OFF_KVA + 576 * RB_D, OFF_O = OFF_KVB + (uint64_t)KVB_N * RB_KVL;
const uint64_t SHARED_L = 2048 * RB_D * 2 + (uint64_t)D * RB_FFE, DENSE_L = (uint64_t)FF_DENSE * RB_D * 2 + (uint64_t)D * RB_FFD;
const int NORM_F = D + D + Q_LORA + KV_LORA; // norms.f32.bin 每层 float 数

string G_dir;
CUdeviceptr G_embed = 0, G_lmq8 = 0, G_norms = 0, G_gate = 0;
CUdeviceptr G_attn = 0, G_shared = 0, G_dense = 0, G_kvbt = 0, G_cache = 0;
int G_max_layers = N_LAYER;
CUfunction F_add_extra, F_quant8, F_w4a8, F_copyf, F_flag, F_quant_q8_0, F_gemv_q8_0, F_repack_q8, F_dq_kvb_t, F_gemv_q4k2, F_gemv_q4k_sk, F_gemv_glu;
CUfunction F_gemv_q4k, F_gemv_f16, F_gemv_f32w, F_gemv_i4, F_add_norm, F_norm_only, F_embed, F_silu_mul, F_rope, F_q_latent, F_attn, F_attn_uv;
CUdeviceptr G_x = 0, G_xh = 0, G_logits = 0, G_qa = 0, G_qah = 0, G_q = 0, G_kva = 0, G_qc = 0, G_olat = 0, G_att16 = 0, G_aout = 0, G_g = 0, G_u = 0, G_h16 = 0, G_fout = 0, G_expd = 0, G_xq8 = 0, G_xsx = 0, G_hq8 = 0, G_hsx = 0;
float* G_logits_h = nullptr;
float* G_scores_h = nullptr; // gate 分数映射 pinned [256 f32][seq i32], gemv 直写 + k_flag 尾字
CUdeviceptr G_scores_d = 0;
uint8_t* G_exph = nullptr; // 专家 pinned staging
CUdeviceptr G_resident = 0; // GPU 驻留专家 [75 层][12 个] x EXP_SLOT (int4 g128 原始布局)
float* G_red = nullptr; // NPU partial 归约结果 (pinned, 下一层 add_norm 零拷贝折入)
CUdeviceptr G_red_d = 0;
float* G_xmir = nullptr; // xh 的 f32 镜像 (映射 pinned, add_norm 直写, CPU qx8 的输入)
CUdeviceptr G_xmir_d = 0;
alignas(64) uint8_t G_repaux[4 * 6144 + 48 * 8 * 3 * 4]; // CPU 预量化的 [xrep|xaux] (main 写, worker 读)
CUdeviceptr G_logits_hd = 0; // G_logits_h 的设备映射指针 (末尾多一个 i32 尾字)
// ---- CUDA Graph 体系 (照搬 qwen_cuda: 整 token 捕获一次, 每 token 重放; 动态量设备常驻, host 汇合点用 GPU doorbell) ----
CUdeviceptr G_dyn = 0; // 设备常驻 [token, pos, base] i32x3, 每 token 一次 h2d
int32_t* G_dyn_h = nullptr; // 上传 staging (pinned)
uint8_t* G_restab_h = nullptr; // 驻留专家表 (映射 pinned) [75][128B]: [cnt][pad][off i64 x8][w f32 x8]
CUdeviceptr G_restab_d = 0;
int32_t* G_fl_route = nullptr; // host→GPU 旗: 层 m 路由表已写 (值 = base+m)
CUdeviceptr G_fl_route_d = 0;
int32_t* G_fl_red = nullptr; // host→GPU 旗: 层 m 的 NPU 归约已写进 G_red
CUdeviceptr G_fl_red_d = 0;
CUdeviceptr G_rg = 0, G_ru = 0, G_rh8 = 0, G_rhs = 0; // 驻留专家 g/u/h8/hs 缓冲 (x8 槽)
int G_fbase = 0; // 本 token 旗基准 (每 token +128, 单调)
CUgraphExec G_graph[2] = {}; // [prefill 无 logits / decode 有 logits]
bool G_graph_on = false, G_capturing = false;
CUfunction F_spin, F_flag_dev, F_res_gu, F_res_siluq, F_res_down;
vector<float> G_bias; // e_score_correction_bias, host [75][256]
vector<int> G_expfd; // 75 个专家文件 fd
int G_pos = 0;
double now_s();
double G_prof[8] = {}; // 相位累计秒: 0 attn+norm 1 route 2 发布 3 GPU专家/共享 4 等NPU 5 归约 6 dense 7 lm_head
bool G_prof_on = false;
int G_prof_lv = 0;
double G_pa[8] = {}; // attention 细分: 0 qa/qb/kva 1 rope/norm 2 q_latent 3 attn 4 uv 5 o_proj
double G_p3[3] = {}; // lv3: 三连内部 0 qa+kva 1 norm 2 qb
inline void pa(int i, double& tp) { if (G_prof_lv < 2 || G_capturing) return; Cu::sync(); double n = now_s(); G_pa[i] += n - tp; tp = n; }
inline void p3(int i, double& tp) { if (G_prof_lv < 3 || G_capturing) return; Cu::sync(); double n = now_s(); G_p3[i] += n - tp; tp = n; }
inline double pf() { return G_prof_on ? now_s() : 0; }
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); } // NOLINT

uint64_t file_size(const string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "❌ 打不开 %s\n", p.c_str()); _Exit(1); }
    fseek(f, 0, SEEK_END);
    uint64_t n = ftell(f);
    fclose(f);
    return n;
}

CUdeviceptr load_bin(const string& name, uint64_t expect) { // 多线程 pread -> pinned -> 各自 stream h2d
    string path = G_dir + "/" + name;
    uint64_t sz = file_size(path);
    if (expect && sz != expect) { fprintf(stderr, "❌ %s 大小 %lu != 期望 %lu\n", path.c_str(), sz, expect); _Exit(1); }
    CUdeviceptr dst = Cu::alloc(sz);
    const uint64_t CHUNK = 64 << 20;
    std::atomic<uint64_t> next{0};
    double t0 = now_s();
    vector<std::thread> ths;
    for (int t = 0; t < 8; t++) ths.emplace_back([&] {
        Cu::ck(cuCtxSetCurrent(Cu::G_ctx), "ctx");
        CUstream st;
        Cu::ck(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING), "stream");
        void* buf = nullptr;
        Cu::ck(cuMemAllocHost(&buf, CHUNK), "pinned");
        int fd = open(path.c_str(), O_RDONLY);
        while (true) {
            uint64_t off = next.fetch_add(CHUNK);
            if (off >= sz) break;
            uint64_t len = off + CHUNK <= sz ? CHUNK : sz - off;
            for (uint64_t got = 0; got < len;) {
                ssize_t r = pread(fd, (char*)buf + got, len - got, off + got);
                if (r <= 0) { fprintf(stderr, "❌ pread %s\n", path.c_str()); _Exit(1); }
                got += r;
            }
            Cu::ck(cuMemcpyHtoDAsync(dst + off, buf, len, st), "h2d");
            Cu::ck(cuStreamSynchronize(st), "sync");
        }
        close(fd);
        cuMemFreeHost(buf);
        cuStreamDestroy(st);
    });
    for (auto& t : ths) t.join();
    fprintf(stderr, "ℹ️ 加载 %s %.2fGB (%.1fs)\n", name.c_str(), sz / 1e9, now_s() - t0);
    return dst;
}

const uint64_t EXP_SLOT = 3 * EXP_P + 3 * EXP_S;

void load_resident() { // GPU 驻留专家: 每层前 12 个, 从 layer bin 读入显存 (17.5GB)
    G_resident = Cu::alloc((uint64_t)(N_LAYER - N_DENSE) * 12 * EXP_SLOT);
    std::atomic<int> next{0};
    double t0 = now_s();
    vector<std::thread> ths;
    for (int t = 0; t < 8; t++) ths.emplace_back([&] {
        Cu::ck(cuCtxSetCurrent(Cu::G_ctx), "ctx");
        CUstream st;
        Cu::ck(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING), "stream");
        void* buf = nullptr;
        Cu::ck(cuMemAllocHost(&buf, EXP_SLOT), "pinned");
        while (true) {
            int job = next.fetch_add(1);
            if (job >= (N_LAYER - N_DENSE) * 12) break;
            int m = job / 12, e = job % 12, fd = G_expfd[m];
            const uint64_t src[6] = {(uint64_t)e * EXP_P, EXP_SEC + e * EXP_P, 2 * EXP_SEC + e * EXP_P, 3 * EXP_SEC + e * EXP_S, 3 * EXP_SEC + EXP_SSEC + e * EXP_S, 3 * EXP_SEC + 2 * EXP_SSEC + e * EXP_S};
        const uint64_t len[6] = {EXP_P, EXP_P, EXP_P, EXP_S, EXP_S, EXP_S};
            uint8_t* dst = (uint8_t*)buf;
            for (int s = 0; s < 6; s++) {
                for (uint64_t got = 0; got < len[s];) {
                    ssize_t r = pread(fd, dst + got, len[s] - got, src[s] + got);
                    if (r <= 0) { fprintf(stderr, "❌ 驻留专家 pread m%d e%d\n", m, e); _Exit(1); }
                    got += r;
                }
                dst += len[s];
            }
            Cu::ck(cuMemcpyHtoDAsync(G_resident + (uint64_t)job * EXP_SLOT, buf, EXP_SLOT, st), "h2d");
            Cu::ck(cuStreamSynchronize(st), "sync");
        }
        cuMemFreeHost(buf);
        cuStreamDestroy(st);
    });
    for (auto& t : ths) t.join();
    fprintf(stderr, "ℹ️ GPU 驻留专家加载完成 %.1fGB (%.1fs)\n", (uint64_t)(N_LAYER - N_DENSE) * 12 * EXP_SLOT / 1e9, now_s() - t0);
}

// ---- 专家读取: 8 线程各读一个专家的 6 段进 pinned, 布局 [slot][gate_p|up_p|down_p|gate_s|up_s|down_s] ----

void read_experts(int moe_idx, const int* eids) {
    int fd = G_expfd[moe_idx];
    vector<std::thread> ths;
    for (int i = 0; i < TOPK; i++) ths.emplace_back([&, i] {
        uint64_t e = eids[i];
        uint8_t* dst = G_exph + i * EXP_SLOT;
        const uint64_t src[6] = {e * EXP_P, EXP_SEC + e * EXP_P, 2 * EXP_SEC + e * EXP_P, 3 * EXP_SEC + e * EXP_S, 3 * EXP_SEC + EXP_SSEC + e * EXP_S, 3 * EXP_SEC + 2 * EXP_SSEC + e * EXP_S};
        const uint64_t len[6] = {EXP_P, EXP_P, EXP_P, EXP_S, EXP_S, EXP_S};
        for (int s = 0; s < 6; s++) {
            for (uint64_t got = 0; got < len[s];) {
                ssize_t r = pread(fd, dst + got, len[s] - got, src[s] + got);
                if (r <= 0) { fprintf(stderr, "❌ 专家 pread moe%d e%lu seg%d\n", moe_idx, e, s); _Exit(1); }
                got += r;
            }
            dst += len[s];
        }
    });
    for (auto& t : ths) t.join();
}

float G_fb_w[TOPK]; // 回退模式 (GLM_NPU=0) 的 8 个专家权重

// 自旋等层 m 的 gate 分数 -> CPU top8 -> 填驻留专家表 + 置路由旗 -> CPU 预量化 + NPU 发布 (回退模式改为读盘)
void route_layer(int m) {
    while (*(volatile int32_t*)(G_scores_h + N_EXP) < G_fbase + m) _mm_pause();
    float s[N_EXP];
    int idx[N_EXP];
    for (int i = 0; i < N_EXP; i++) { s[i] = 1.0f / (1.0f + expf(-G_scores_h[i])); idx[i] = i; }
    const float* bias = G_bias.data() + (uint64_t)m * N_EXP;
    std::partial_sort(idx, idx + TOPK, idx + N_EXP, [&](int a2, int b2) { return s[a2] + bias[a2] > s[b2] + bias[b2]; });
    float wsum = 1e-20f;
    for (int i = 0; i < TOPK; i++) wsum += s[idx[i]];
    int npu_slots[TOPK];
    float npu_wv[TOPK];
    uint8_t* tab = G_restab_h + (uint64_t)m * 128;
    long long* toff = (long long*)(tab + 8);
    float* tw = (float*)(tab + 72);
    int n_gpu = 0;
    for (int i = 0; i < TOPK; i++) {
        int e = idx[i];
        float w = s[e] / wsum * ROUTE_SCALE;
        G_fb_w[i] = w;
        if (e < 12) { npu_slots[i] = 0; npu_wv[i] = 0; toff[n_gpu] = (long long)(((uint64_t)m * 12 + e) * EXP_SLOT); tw[n_gpu++] = w; }
        else { npu_slots[i] = e - 12; npu_wv[i] = w; }
    }
    *(volatile int*)tab = n_gpu;
    *(volatile int32_t*)G_fl_route = G_fbase + m; // 表就绪 (graph 模式 GPU doorbell 等这个)
    if (Npu::G_npu_on) {
        Npu::qx8_host(G_xmir, D, G_repaux);
        Npu::publish(m, npu_slots, npu_wv, G_repaux);
    } else {
        read_experts(m, idx); // 回退: 盘 -> pinned (8 线程)
        Cu::h2d(G_expd, G_exph, TOPK * EXP_SLOT);
    }
}

void attention(int L) {
    double tp = G_prof_lv >= 2 ? now_s() : 0;
    CUdeviceptr base = G_attn + ATTN_L * L;
    CUdeviceptr norms_l = G_norms + (uint64_t)NORM_F * 4 * L;
    double t3 = 0;
    if (G_prof_lv >= 3 && !G_capturing) { Cu::sync(); t3 = now_s(); } // 先清掉前面 add_norm 的尾巴, qa+kva 段只含自己
    Cu::launch(F_gemv_q4k2, 2048 + 576, 1, 128, base, RB_D, 2048, G_qa, base + OFF_KVA, RB_D, 576, G_kva, D, G_xh); // q_a + kv_a 合并 + split-k (行少, 每行 4 warp)
    p3(0, t3);
    Cu::launch(F_norm_only, 1, 1, 1024, G_qa, norms_l + (uint64_t)(D + D) * 4, G_qah, Q_LORA, EPS_SUB);
    p3(1, t3);
    Cu::launch(F_gemv_q4k, (16384 + 1) / 2, 1, 64, base + OFF_QB, RB_QL, Q_LORA, 16384, G_qah, G_q);
    p3(2, t3);
    pa(0, tp);
    CUdeviceptr cache_l = G_cache + (uint64_t)L * MAX_CTX * KV_DIM * 2;
    Cu::launch(F_rope, 18, 1, 128, G_q, G_kva, norms_l + (uint64_t)(D + D + Q_LORA) * 4, cache_l, G_dyn + 4, EPS_SUB); // rope + kv norm 融合, pos 设备常驻
    pa(1, tp);
    CUdeviceptr kvb = base + OFF_KVB; // uv 用 q4_K 原位; q_latent 用加载时转置的 f16 k 部分
    Cu::launch(F_q_latent, N_HEAD * KV_LORA / 8, 1, 128, G_kvbt + (uint64_t)L * N_HEAD * KV_LORA * 192 * 2, G_q, G_qc);
    pa(2, tp);
    unsigned smem = (KV_DIM + MAX_CTX) * 4; // smem 固定上限, n_tok 设备常驻 (graph 可重放)
    float scale = SCALE;
    CUdeviceptr posp = G_dyn + 4;
    void* ap[] = {&cache_l, &G_qc, &G_olat, &posp, &scale, nullptr};
    Cu::ck(cuLaunchKernel(F_attn, N_HEAD, 1, 1, 128, 1, 1, smem, Cu::G_stream, ap, nullptr), "k_attn");
    pa(3, tp);
    Cu::launch(F_attn_uv, 256 / 4, N_HEAD, 128, kvb, RB_KVL, G_olat, G_att16);
    pa(4, tp);
    Cu::launch(F_gemv_q4k_sk, D, 1, 128, base + OFF_O, RB_ATT, 16384, D, G_att16, G_aout); // n=6144 也用 split-k
    pa(5, tp);
}

void ffn(int L) { // 结果写 G_fout
    if (L < N_DENSE) {
        CUdeviceptr b = G_dense + DENSE_L * L;
        Cu::launch(F_gemv_glu, (FF_DENSE + 1) / 2, 1, 64, b, b + (uint64_t)FF_DENSE * RB_D, RB_D, D, FF_DENSE, G_xh, G_h16);
        Cu::launch(F_gemv_q4k, (D + 1) / 2, 1, 64, b + (uint64_t)FF_DENSE * RB_D * 2, RB_FFD, FF_DENSE, D, G_h16, G_fout);
        return;
    }
    int m = L - N_DENSE;
    double t1 = pf();
    Cu::launch(F_gemv_f32w, N_EXP / 4, 1, 128, G_gate + (uint64_t)m * N_EXP * D * 4, D, N_EXP, G_xh, G_scores_d); // 分数直写映射 pinned
    Cu::launch(F_flag_dev, 1, 1, 1, G_scores_d + (uint64_t)N_EXP * 4, G_dyn + 8, m);
    CUdeviceptr b = G_shared + SHARED_L * m; // 共享专家 + x 量化不依赖路由, 自旋前发出 (覆盖写 G_fout)
    Cu::launch(F_gemv_glu, (FF_EXP + 1) / 2, 1, 64, b, b + (uint64_t)FF_EXP * RB_D, RB_D, D, FF_EXP, G_xh, G_h16); // gate+up+silu 一次 launch
    Cu::launch(F_gemv_q4k, (D + 1) / 2, 1, 64, b + (uint64_t)FF_EXP * RB_D * 2, RB_FFE, FF_EXP, D, G_h16, G_fout);
    Cu::launch(F_quant8, D / 128, 1, 128, G_xh, G_xq8, G_xsx, D); // w4a8: x 量化一次 (与 NPU qx8 同语义)
    route_layer(m); // 自旋分数 -> top8 -> 填驻留表 -> 发布 NPU (回退模式读盘)
    double t2 = pf();
    if (G_prof_on) G_prof[1] += t2 - t1;
    if (Npu::G_npu_on) { // 驻留命中: 查表 kernel 组 (graph 固定节点同款)
        Cu::launch(F_res_gu, FF_EXP / 4, 1, 128, G_resident, G_restab_d + (uint64_t)m * 128, G_xq8, G_xsx, D, G_rg, G_ru);
        Cu::launch(F_res_siluq, FF_EXP / 128, 8, 128, G_restab_d + (uint64_t)m * 128, G_rg, G_ru, G_rh8, G_rhs);
        Cu::launch(F_res_down, (D + 3) / 4, 1, 128, G_resident, G_restab_d + (uint64_t)m * 128, G_rh8, G_rhs, G_fout);
    } else {
        for (int i = 0; i < TOPK; i++) { // 回退: 全部 8 个专家走 G_expd
            float w = G_fb_w[i];
            CUdeviceptr ep = G_expd + i * EXP_SLOT, es = ep + 3 * EXP_P;
            Cu::launch(F_w4a8, FF_EXP / 4, 1, 128, ep, es, G_xq8, G_xsx, D, FF_EXP, G_g, 1.0f, 0);
            Cu::launch(F_w4a8, FF_EXP / 4, 1, 128, ep + EXP_P, es + EXP_S, G_xq8, G_xsx, D, FF_EXP, G_u, 1.0f, 0);
            Cu::launch(F_silu_mul, 8, 1, 256, G_g, G_u, G_h16, FF_EXP);
            Cu::launch(F_quant8, FF_EXP / 128, 1, 128, G_h16, G_hq8, G_hsx, FF_EXP);
            Cu::launch(F_w4a8, D / 4, 1, 128, ep + 2 * EXP_P, es + 2 * EXP_S, G_hq8, G_hsx, FF_EXP, D, G_fout, w, 1);
        }
    }
    double t3 = pf();
    if (G_prof_on) G_prof[3] += t3 - t2;
    if (Npu::G_npu_on) { // 等 worker 收齐 8 份 partial, AVX 归约并进 f_out
        Npu::wait_layer(m);
        double t4 = pf();
        if (G_prof_on) G_prof[4] += t4 - t3;
        for (int i = 0; i < D; i += 8) {
            __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].y_pin + i);
            for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].y_pin + i));
            _mm256_storeu_ps(G_red + i, acc);
        }
        Cu::use(); // G_red 不再单独 k_add, 由下一层 add_norm 零拷贝折入
        if (G_prof_on) G_prof[5] += pf() - t4;
    }
}

void ffn_enqueue(int L) { // graph 捕获用: 纯发射, host 依赖处用 GPU doorbell
    if (L < N_DENSE) {
        CUdeviceptr b = G_dense + DENSE_L * L;
        Cu::launch(F_gemv_glu, (FF_DENSE + 1) / 2, 1, 64, b, b + (uint64_t)FF_DENSE * RB_D, RB_D, D, FF_DENSE, G_xh, G_h16);
        Cu::launch(F_gemv_q4k, (D + 1) / 2, 1, 64, b + (uint64_t)FF_DENSE * RB_D * 2, RB_FFD, FF_DENSE, D, G_h16, G_fout);
        return;
    }
    int m = L - N_DENSE;
    Cu::launch(F_gemv_f32w, N_EXP / 4, 1, 128, G_gate + (uint64_t)m * N_EXP * D * 4, D, N_EXP, G_xh, G_scores_d);
    Cu::launch(F_flag_dev, 1, 1, 1, G_scores_d + (uint64_t)N_EXP * 4, G_dyn + 8, m);
    CUdeviceptr b = G_shared + SHARED_L * m;
    Cu::launch(F_gemv_glu, (FF_EXP + 1) / 2, 1, 64, b, b + (uint64_t)FF_EXP * RB_D, RB_D, D, FF_EXP, G_xh, G_h16);
    Cu::launch(F_gemv_q4k, (D + 1) / 2, 1, 64, b + (uint64_t)FF_EXP * RB_D * 2, RB_FFE, FF_EXP, D, G_h16, G_fout);
    Cu::launch(F_quant8, D / 128, 1, 128, G_xh, G_xq8, G_xsx, D);
    Cu::launch(F_spin, 1, 1, 32, G_fl_route_d, G_dyn + 8, m); // 等 host 写完本层驻留表
    Cu::launch(F_res_gu, FF_EXP / 4, 1, 128, G_resident, G_restab_d + (uint64_t)m * 128, G_xq8, G_xsx, D, G_rg, G_ru);
    Cu::launch(F_res_siluq, FF_EXP / 128, 8, 128, G_restab_d + (uint64_t)m * 128, G_rg, G_ru, G_rh8, G_rhs);
    Cu::launch(F_res_down, (D + 3) / 4, 1, 128, G_resident, G_restab_d + (uint64_t)m * 128, G_rh8, G_rhs, G_fout);
}

void enqueue_token(bool logits) { // 整 token 纯 GPU 发射序列 (捕获成 CUDA Graph, 每 token 重放)
    Cu::launch(F_embed, 48, 1, 256, G_embed, G_dyn, G_x, D);
    CUdeviceptr pending = 0;
    int prev_m = -1;
    for (int L = 0; L < N_LAYER; L++) {
        CUdeviceptr norms_l = G_norms + (uint64_t)NORM_F * 4 * L;
        if (prev_m >= 0) Cu::launch(F_spin, 1, 1, 32, G_fl_red_d, G_dyn + 8, prev_m); // 等上一 MoE 层 NPU 归约落地
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, prev_m >= 0 ? G_red_d : (CUdeviceptr)0, norms_l, G_xh, (CUdeviceptr)0, D, EPS_LN);
        attention(L);
        CUdeviceptr mir = L >= N_DENSE ? G_xmir_d : (CUdeviceptr)0;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, G_aout, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, mir, D, EPS_LN);
        ffn_enqueue(L);
        pending = G_fout;
        if (L >= N_DENSE) prev_m = L - N_DENSE;
    }
    if (!logits) return; // prefill: 残差尾巴不消费 (与非 graph 路径一致)
    Cu::launch(F_spin, 1, 1, 32, G_fl_red_d, G_dyn + 8, prev_m);
    CUdeviceptr model_norm = G_norms + (uint64_t)NORM_F * 4 * N_LAYER;
    Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, G_red_d, model_norm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8_0, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::launch(F_copyf, 48, 1, 256, G_logits_hd, G_logits, VOCAB);
    Cu::launch(F_flag_dev, 1, 1, 1, G_logits_hd + (uint64_t)VOCAB * 4, G_dyn + 8, 99);
}

void host_loop_token(int n_moe) { // graph 重放期间的 host 侧配套循环: 路由/NPU 发布/归约/旗语
    for (int m = 0; m < n_moe; m++) {
        double t1 = pf();
        route_layer(m);
        double t2 = pf();
        if (G_prof_on) G_prof[1] += t2 - t1;
        Npu::wait_layer(m);
        double t4 = pf();
        if (G_prof_on) G_prof[4] += t4 - t2;
        for (int i = 0; i < D; i += 8) {
            __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].y_pin + i);
            for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].y_pin + i));
            _mm256_storeu_ps(G_red + i, acc);
        }
        *(volatile int32_t*)G_fl_red = G_fbase + m;
        if (G_prof_on) G_prof[5] += pf() - t4;
    }
}

void prof_print() {
    static int pn = 0;
    if (++pn % 16) return;
    fprintf(stderr, "ℹ️ prof(每token ms): attn %.1f route %.1f gpu专家 %.1f 等npu %.1f 归约 %.1f\n", G_prof[0] / pn * 1e3, G_prof[1] / pn * 1e3, G_prof[3] / pn * 1e3, G_prof[4] / pn * 1e3, G_prof[5] / pn * 1e3);
    if (G_prof_lv >= 2) fprintf(stderr, "ℹ️ attn细分(ms): q4k三连 %.1f rope %.1f q_latent %.1f core %.1f uv %.1f o_proj %.1f\n", G_pa[0] / pn * 1e3, G_pa[1] / pn * 1e3, G_pa[2] / pn * 1e3, G_pa[3] / pn * 1e3, G_pa[4] / pn * 1e3, G_pa[5] / pn * 1e3);
    if (G_prof_lv >= 3) fprintf(stderr, "ℹ️ 三连内部(ms): qa+kva %.2f norm %.2f qb %.2f\n", G_p3[0] / pn * 1e3, G_p3[1] / pn * 1e3, G_p3[2] / pn * 1e3);
}

} // namespace

extern "C" {

void glm_init(const char* dir, int gpu) {
    G_dir = dir;
    Cu::init(gpu, glm_fatbin);
    F_gemv_q4k = Cu::func("k_gemv2_q4k"); // qwen 系 fp16 内积 gemv, grid (n+1)/2 block 64
    F_gemv_q4k2 = Cu::func("k_gemv2_q4k_sk2");
    F_gemv_q4k_sk = Cu::func("k_gemv2_q4k_sk");
    F_gemv_glu = Cu::func("k_gemv2_glu");
    F_spin = Cu::func("k_spin_ge");
    F_flag_dev = Cu::func("k_flag_dev");
    F_res_gu = Cu::func("k_res_gu");
    F_res_siluq = Cu::func("k_res_siluq");
    F_res_down = Cu::func("k_res_down");
    F_gemv_f16 = Cu::func("k_gemv_f16");
    F_gemv_f32w = Cu::func("k_gemv_f32w");
    F_gemv_i4 = Cu::func("k_gemv_i4");
    F_add_norm = Cu::func("k_add_norm");
    F_norm_only = Cu::func("k_norm_only");
    F_embed = Cu::func("k_embed");
    F_silu_mul = Cu::func("k_silu_mul");
    F_rope = Cu::func("k_rope_kv");
    F_q_latent = Cu::func("k_q_latent");
    F_attn = Cu::func("k_attn");
    F_attn_uv = Cu::func("k_attn_uv");
    F_add_extra = Cu::func("k_add");
    F_quant8 = Cu::func("k_quant8");
    F_w4a8 = Cu::func("k_gemv_w4a8");
    F_copyf = Cu::func("k_copyf");
    F_flag = Cu::func("k_flag");
    F_quant_q8_0 = Cu::func("k_quant_q8_0");
    F_gemv_q8_0 = Cu::func("k_gemv2_q8");
    F_repack_q8 = Cu::func("k_repack_q8");
    F_dq_kvb_t = Cu::func("k_dq_kvb_t");
    double t0 = now_s();
    G_embed = load_bin("cuda/embed.fp16.bin", (uint64_t)VOCAB * D * 2);
    { // lm_head 加载时转 ggml Q8_0 (磁盘仍 fp16 不动, 每 token 读数 1.90 -> 1.01GB), 再行内重排成 272B 组布局
        CUdeviceptr lm16 = load_bin("cuda/lm_head.fp16.bin", (uint64_t)VOCAB * D * 2);
        G_lmq8 = Cu::alloc((uint64_t)VOCAB * (D / 32) * 34);
        Cu::launch(F_quant_q8_0, (unsigned)((uint64_t)VOCAB * D / 128), 1, 128, lm16, G_lmq8);
        uint64_t rbq8 = (uint64_t)(D / 32) * 34;
        void* arep[] = {&G_lmq8, &rbq8, nullptr};
        Cu::ck(cuLaunchKernel(F_repack_q8, VOCAB, 1, 1, 256, 1, 1, (unsigned)rbq8, Cu::G_stream, arep, nullptr), "repack q8");
        Cu::sync();
        Cu::ck(cuMemFree(lm16), "free lm16");
    }
    G_norms = load_bin("cuda/norms.f32.bin", (uint64_t)NORM_F * 4 * N_LAYER + (uint64_t)D * 4);
    G_gate = load_bin("cuda/gate.f32.bin", (uint64_t)(N_LAYER - N_DENSE) * N_EXP * D * 4);
    G_attn = load_bin("cuda/attn_q4k.bin", ATTN_L * N_LAYER);
    G_shared = load_bin("cuda/shared_q4k.bin", SHARED_L * (N_LAYER - N_DENSE));
    G_dense = load_bin("cuda/dense_q4k.bin", DENSE_L * N_DENSE);
    G_bias.resize((uint64_t)(N_LAYER - N_DENSE) * N_EXP); // bias 读到 host 再传设备 (k_route_top 用)
    FILE* fb = fopen((G_dir + "/cuda/gate_bias.f32.bin").c_str(), "rb");
    if (!fb || fread(G_bias.data(), 4, G_bias.size(), fb) != G_bias.size()) { fprintf(stderr, "❌ gate_bias 读取失败\n"); _Exit(1); }
    fclose(fb);
    G_kvbt = Cu::alloc((uint64_t)N_LAYER * N_HEAD * KV_LORA * 192 * 2); // kv_b k 部分转置 f16 常驻 (~0.98GB)
    for (int L = 0; L < N_LAYER; L++) Cu::launch(F_dq_kvb_t, KV_LORA, N_HEAD, 128, G_attn + ATTN_L * L + OFF_KVB, RB_KVL, G_kvbt + (uint64_t)L * N_HEAD * KV_LORA * 192 * 2);
    G_cache = Cu::alloc((uint64_t)N_LAYER * MAX_CTX * KV_DIM * 2);
    G_x = Cu::alloc(D * 4);
    G_xh = Cu::alloc(D * 2);
    G_logits = Cu::alloc((uint64_t)VOCAB * 4);
    G_qa = Cu::alloc(Q_LORA * 4);
    G_qah = Cu::alloc(Q_LORA * 2);
    G_q = Cu::alloc(16384 * 4);
    G_kva = Cu::alloc(KV_DIM * 4);
    G_qc = Cu::alloc(N_HEAD * KV_DIM * 4);
    G_olat = Cu::alloc(N_HEAD * KV_LORA * 4);
    G_att16 = Cu::alloc(16384 * 2);
    G_aout = Cu::alloc(D * 4);
    G_g = Cu::alloc(FF_DENSE * 4);
    G_u = Cu::alloc(FF_DENSE * 4);
    G_h16 = Cu::alloc(FF_DENSE * 2);
    G_fout = Cu::alloc(D * 4);
    G_expd = Cu::alloc(TOPK * EXP_SLOT);
    G_xq8 = Cu::alloc(D);
    G_xsx = Cu::alloc(D / 128 * 4);
    G_hq8 = Cu::alloc(FF_EXP);
    G_hsx = Cu::alloc(FF_EXP / 128 * 4);
    G_logits_h = (float*)Cu::alloc_pinned((uint64_t)VOCAB * 4 + 64); // 末尾 +64B 放尾字
    memset(G_logits_h, 0, (uint64_t)VOCAB * 4 + 64);
    G_logits_hd = Cu::devptr(G_logits_h);
    G_scores_h = (float*)Cu::alloc_pinned(N_EXP * 4 + 64); // 末尾 +64B 放尾字
    memset(G_scores_h, 0, N_EXP * 4 + 64);
    G_scores_d = Cu::devptr(G_scores_h);
    G_exph = (uint8_t*)Cu::alloc_pinned(TOPK * EXP_SLOT);
    for (int m = 0; m < N_LAYER - N_DENSE; m++) {
        char p[512];
        snprintf(p, sizeof(p), "%s/npu_experts/layer_%02d.bin", G_dir.c_str(), m + N_DENSE);
        int fd = open(p, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "❌ 打不开 %s\n", p); _Exit(1); }
        G_expfd.push_back(fd);
    }
    G_red = (float*)Cu::alloc_pinned(D * 4);
    memset(G_red, 0, D * 4);
    G_red_d = Cu::devptr(G_red);
    G_xmir = (float*)Cu::alloc_pinned(D * 4);
    G_xmir_d = Cu::devptr(G_xmir);
    G_dyn = Cu::alloc(16);
    G_dyn_h = (int32_t*)Cu::alloc_pinned(16);
    G_restab_h = (uint8_t*)Cu::alloc_pinned(75 * 128);
    memset(G_restab_h, 0, 75 * 128);
    G_restab_d = Cu::devptr(G_restab_h);
    G_fl_route = (int32_t*)Cu::alloc_pinned(64);
    *G_fl_route = 0;
    G_fl_route_d = Cu::devptr(G_fl_route);
    G_fl_red = (int32_t*)Cu::alloc_pinned(64);
    *G_fl_red = 0;
    G_fl_red_d = Cu::devptr(G_fl_red);
    G_rg = Cu::alloc(8 * FF_EXP * 4);
    G_ru = Cu::alloc(8 * FF_EXP * 4);
    G_rh8 = Cu::alloc(8 * FF_EXP);
    G_rhs = Cu::alloc(8 * (FF_EXP / 128) * 4);
    G_prof_lv = getenv("GLM_PROF") ? atoi(getenv("GLM_PROF")) : 0;
    G_prof_on = G_prof_lv > 0;
    const char* nv = getenv("GLM_NPU");
    if (!nv || atoi(nv) != 0) {
        load_resident();
        Npu::init(G_dir.c_str());
        Npu::start_workers();
    } else fprintf(stderr, "⚠️ GLM_NPU=0, 回退盘上流式专家\n");
    Cu::use();
    Cu::sync();
    const char* ge = getenv("GLM_GRAPH");
    if (Npu::G_npu_on && (!ge || atoi(ge) != 0)) { // 整 token CUDA Graph 捕获 (照搬 qwen_cuda), GLM_GRAPH=0 关闭
        G_capturing = true;
        for (int v = 0; v < 2; v++) {
            Cu::ck(cuStreamBeginCapture(Cu::G_stream, CU_STREAM_CAPTURE_MODE_GLOBAL), "BeginCapture");
            enqueue_token(v == 1);
            CUgraph g;
            Cu::ck(cuStreamEndCapture(Cu::G_stream, &g), "EndCapture");
            Cu::ck(cuGraphInstantiate(&G_graph[v], g, 0), "GraphInstantiate");
            cuGraphDestroy(g);
        }
        G_capturing = false;
        G_graph_on = true;
        fprintf(stderr, "ℹ️ 整 token CUDA Graph 已捕获 (GLM_GRAPH=0 关闭)\n");
    }
    fprintf(stderr, "ℹ️ glm_init 完成 (%.1fs)\n", now_s() - t0);
}

void glm_reset() { G_pos = 0; }
int glm_pos() { return G_pos; }

// 前进一个 token; out_logits 非空时计算并返回 logits (VOCAB 个 f32), 空则跳过 lm_head (prompt 预填充用)
void glm_step(int token, float* out_logits) {
    Cu::use();
    if (G_pos >= MAX_CTX) { fprintf(stderr, "❌ 超出 MAX_CTX=%d\n", MAX_CTX); _Exit(1); }
    G_fbase += 128; // 本 token 旗基准 (单调)
    G_dyn_h[0] = token;
    G_dyn_h[1] = G_pos;
    G_dyn_h[2] = G_fbase;
    Cu::h2d(G_dyn, G_dyn_h, 12); // 动态量一次上传 (流序在本 token 所有 kernel 之前)
    int n_moe = G_max_layers > N_DENSE ? G_max_layers - N_DENSE : 0;
    if (Npu::G_npu_on) Npu::start_token(n_moe);
    if (G_graph_on && G_max_layers == N_LAYER) { // 整 token graph 重放 + host 配套循环
        Cu::ck(cuGraphLaunch(G_graph[out_logits ? 1 : 0], Cu::G_stream), "cuGraphLaunch");
        host_loop_token(n_moe);
        if (G_prof_on) prof_print();
        G_pos++;
        if (!out_logits) return;
        while (*(volatile int32_t*)(G_logits_h + VOCAB) < G_fbase + 99) _mm_pause();
        memcpy(out_logits, G_logits_h, (uint64_t)VOCAB * 4);
        return;
    }
    Cu::launch(F_embed, 48, 1, 256, G_embed, G_dyn, G_x, D);
    CUdeviceptr pending = 0, pending_red = 0; // red = 上一 MoE 层的 NPU 归约 (pinned 零拷贝), 折进本层 add_norm
    for (int L = 0; L < G_max_layers; L++) {
        double ta = pf();
        CUdeviceptr norms_l = G_norms + (uint64_t)NORM_F * 4 * L;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, norms_l, G_xh, (CUdeviceptr)0, D, EPS_LN);
        attention(L);
        CUdeviceptr mir = Npu::G_npu_on && L >= N_DENSE ? G_xmir_d : 0; // xh 镜像给 CPU qx8
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, G_aout, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, mir, D, EPS_LN);
        if (G_prof_on) { Cu::sync(); G_prof[0] += pf() - ta; }
        ffn(L);
        pending = G_fout;
        pending_red = Npu::G_npu_on && L >= N_DENSE ? G_red_d : 0;
    }
    if (G_prof_on) prof_print();
    G_pos++;
    if (!out_logits) { Cu::sync(); return; }
    CUdeviceptr model_norm = G_norms + (uint64_t)NORM_F * 4 * N_LAYER;
    Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, model_norm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8_0, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::launch(F_copyf, 48, 1, 256, G_logits_hd, G_logits, VOCAB); // 合并写映射 pinned + 尾字自旋 (无同步 d2h)
    Cu::launch(F_flag_dev, 1, 1, 1, G_logits_hd + (uint64_t)VOCAB * 4, G_dyn + 8, 99);
    while (*(volatile int32_t*)(G_logits_h + VOCAB) < G_fbase + 99) _mm_pause();
    memcpy(out_logits, G_logits_h, (uint64_t)VOCAB * 4);
}

void glm_dbg_lmq8(uint64_t off, uint64_t n, uint8_t* out) { // 回读 lm_head Q8_0 字节 (验证布局/语义用)
    Cu::use();
    Cu::d2h(out, G_lmq8 + off, n);
}

void glm_dbg_get_x(float* out) { // 当前残差流 (调试对照用)
    Cu::use();
    Cu::d2h(out, G_x, D * 4);
}

void glm_dbg_step(int token, int n_layers, float* x_out) { // 只跑前 n_layers 层, 把 pending 刷进 x 后返回残差 (逐层对照用)
    G_max_layers = n_layers;
    glm_step(token, nullptr);
    G_max_layers = N_LAYER;
    Cu::use();
    if (n_layers > 0) {
        Cu::launch(F_add_extra, 24, 1, 256, G_x, G_fout, D);
        if (Npu::G_npu_on && n_layers > N_DENSE) Cu::launch(F_add_extra, 24, 1, 256, G_x, G_red_d, D); // NPU 归约不再预先并入 fout
    }
    Cu::d2h(x_out, G_x, D * 4);
}

void glm_npu_bench(int chip, int iters) { // 单芯链路分段计时 (moe 层 0 真实权重): 每 kernel 单价 + 生产路径整链时延
    Npu::chip_bind(chip);
    Npu::Chip& ch = Npu::G_chips[chip];
    int slots[8] = {5, 100, 243, 17, 7, 55, 200, 31};
    float wv[8] = {0.3f, 0.5f, 0.2f, 0.6f, 1.1f, 0.7f, 0.4f, 0.9f};
    static float x32[6144];
    for (int i = 0; i < 6144; i++) x32[i] = 0.03f * sinf(i * 0.37f);
    const int NP = 9;
    const char* names[NP] = {"qx8_cpu", "upload(scr+ring)", "ring_4B", "w8gu2", "silu_qx8", "w8sp", "d2h_y", "poll_1", "chain"};
    double acc[NP] = {};
    char* scr = (char*)ch.d_scr;
    for (int it = -20; it < iters; it++) { // 阶段A: 每 kernel 同步计时 (gate_seq=0 直跑); 前 20 次热身不计
        double t[8];
        t[0] = now_s();
        Npu::qx8_host(x32, 6144, G_repaux);
        t[1] = now_s();
        Npu::upload_ring(chip, 0, slots, wv, G_repaux, ++ch.seq);
        t[2] = now_s(); // upload_ring 含 scr h2d + ring 4B, 拆分: 单独再敲一次 ring 测 4B 单价
        Npu::ck(aclrtMemcpy(ch.d_flag, 4, &ch.seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "b ring");
        t[3] = now_s();
        Npu::ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu2)(8, ch.st, ch.d_w, scr + Npu::UP_TGU, scr + Npu::UP_XREP, scr + Npu::UP_XAUX, ch.d_yall, 512, 6144, ch.d_flag, 0, 0), "b w8gu2");
        Npu::ck(aclrtSynchronizeStream(ch.st), "b s1");
        t[4] = now_s();
        Npu::ck(ACLRT_LAUNCH_KERNEL(k_silu_qx8)(4, ch.st, ch.d_yall, scr + Npu::UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux), "b silu_qx8");
        Npu::ck(aclrtSynchronizeStream(ch.st), "b s2");
        t[5] = now_s();
        Npu::ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8sp)(8, ch.st, ch.d_w, scr + Npu::UP_TDN, ch.d_hrep, ch.d_haux, ch.d_y, 6144, 2048, ch.d_flag, 0, ch.seq), "b w8sp");
        Npu::ck(aclrtSynchronizeStream(ch.st), "b s3");
        t[6] = now_s();
        Npu::ck(aclrtMemcpy(ch.y_pin, 6144 * 4, ch.d_y, 6144 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "b y");
        t[7] = now_s();
        bool ok = Npu::poll_done(chip, ch.seq);
        double tp = now_s();
        if (!ok) { fprintf(stderr, "❌ bench poll 未完成\n"); _Exit(1); }
        if (it < 0) continue;
        for (int i = 0; i < 7; i++) acc[i] += t[i + 1] - t[i];
        acc[7] += tp - t[7];
    }
    for (int it = -20; it < iters; it++) { // 阶段B: 生产路径 (预下发整链 + ring + 轮询 + 收 y) 的端到端时延
        ++ch.seq;
        Npu::enqueue_layer(chip, ch.seq, ch.seq);
        Npu::qx8_host(x32, 6144, G_repaux);
        double tb = now_s();
        Npu::upload_ring(chip, 0, slots, wv, G_repaux, ch.seq);
        while (!Npu::poll_done(chip, ch.seq)) {}
        Npu::ck(aclrtMemcpy(ch.y_pin, 6144 * 4, ch.d_y, 6144 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "b y2");
        if (it >= 0) acc[8] += now_s() - tb;
    }
    fprintf(stderr, "ℹ️ NPU bench 芯%d x%d 次 (µs):", chip, iters);
    for (int i = 0; i < NP; i++) fprintf(stderr, " %s %.1f", names[i], acc[i] / iters * 1e6);
    fprintf(stderr, "\n");
}

void glm_npu_dbg(int chip, int m, const int* slots, const float* wv, const float* x32, float* y_out, float* yall_out, float* hall_out) {
    Npu::chip_bind(chip);
    Npu::Chip& ch = Npu::G_chips[chip];
    ch.seq++;
    Npu::qx8_host(x32, D, G_repaux);
    Npu::upload_ring(chip, m, slots, wv, G_repaux, ch.seq);
    Npu::enqueue_layer(chip, ch.seq, ch.seq);
    Npu::ck(aclrtSynchronizeStream(ch.st), "dbg sync");
    Npu::ck(aclrtMemcpy(y_out, D * 4, ch.d_y, D * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dbg y");
    Npu::ck(aclrtMemcpy(yall_out, 8 * 512 * 4, ch.d_yall, 8 * 512 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dbg yall");
    Npu::ck(aclrtMemcpy(hall_out, 2048 * 4, ch.d_hall, 2048 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dbg hall");
}

} // extern "C"
