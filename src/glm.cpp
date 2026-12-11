// GLM-5.3 混合推理引擎 (里程碑1: GPU 单设备 + 专家盘上流式, 正确性优先), extern "C" 给 python ctypes 调用
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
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
#include "cache.h"
#include "npu.h"
#include "wasm_sampler.h"

using std::string;
using std::vector;

__asm__(".pushsection .rodata\n.balign 64\n.globl glm_fatbin\n.hidden glm_fatbin\nglm_fatbin:\n.incbin \"" FATBIN_PATH "\"\n.byte 0\n.popsection\n");
extern "C" const unsigned char glm_fatbin[];

namespace {

const int D = 6144, VOCAB = 154880, N_LAYER = 78, N_DENSE = 3;
const int Q_LORA = 2048, KV_LORA = 512, ROPE = 64, KV_DIM = 576;
const int N_HEAD = 64, QK_HD = 256, KVB_N = 64 * 448; // kv_b 行数 28672
const int FF_DENSE = 12288, FF_EXP = 2048;
const int N_EXP = 256, TOPK = 8;
const int N_IDX = 21, IDX_HD = 128, IDX_NH = 32, TOPSEL = 2048; // DSA: 21 个 indexer 层, top-2048
int G_ctx = 1048576; // KV/索引缓存容量 (GLM_CTX 可改), fp8 下 1M 约 47+2.7GB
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
CUdeviceptr G_attn = 0, G_shared = 0, G_dense = 0, G_kvbt = 0, G_cache = 0, G_cscale = 0; // KV = Q8_0: 量化值/块 scale 两平面
int G_kv_gpu = 0, G_kv_cpu = 0; // KV host 分层 (GLM_KV_CPU=1 + GLM_KV_CPU_CTX): GPU 段 / host 段行数, G_ctx = 两者之和; G_kv_cpu=0 即全 GPU 老路径
uint8_t* G_hkvq = nullptr; // host 段两平面 (pinned 映射, kernel 零拷贝读写): [78][G_kv_cpu][576] / [78][G_kv_cpu][36]
uint8_t* G_hkvs = nullptr;
CUdeviceptr G_hkvq_d = 0, G_hkvs_d = 0;
CUdeviceptr G_stq = 0, G_sts = 0, G_selid = 0; // 选中行 staging 两平面 (attn 核当 cache 读) + decode 恒等 sel
CUdeviceptr G_pfbm = 0, G_pfwb = 0, G_pflist = 0, P_selr = 0; // prefill 并集 gather: bitmap / 前缀 popcount / 唯一行列表 / 重映射 sel (front 内即产即用, 单份)
CUfunction F_kv_gather, F_pfg_prefix, F_pfg_mark, F_pfg_scan, F_pfg_list, F_pfg_copy, F_pfg_remap;
int G_max_layers = N_LAYER;
CUfunction F_add_extra, F_quant8, F_w4a8, F_copyf, F_flag, F_quant_q8_0, F_gemv_q8_0, F_repack_q8, F_dq_kvb_t, F_gemv_q4k2, F_gemv_q4k_sk, F_gemv_glu;
CUfunction F_gemv_q4k, F_gemv_f16, F_gemv_f32w, F_gemv_i4, F_add_norm, F_norm_only, F_embed, F_silu_mul, F_rope, F_q_latent, F_attn, F_attn_uv;
CUfunction F_dq_fp8b, F_f2fp8, F_idx_post, F_idx_score, F_tk_zero, F_tk_hist, F_tk_pick, F_tk_cnt, F_tk_scan, F_tk_write;
// DSA indexer: 权重 (加载时 fp8->f16 反量化) + 每 token 中间量 + top-2048 选择
int G_idx_own[N_LAYER]; // 本层自带 indexer 的槽号 (0..20), 无则 -1 (复用 G_sel 里上一个 indexer 层的选择)
CUdeviceptr G_idxc = 0, G_iwk = 0, G_iwqb = 0, G_iwp = 0, G_iln = 0;
CUdeviceptr G_ikraw = 0, G_iqraw = 0, G_iqh = 0, G_iw32 = 0;
CUdeviceptr G_iscore = 0, G_ihist = 0, G_itkst = 0, G_itkcnt = 0, G_itkoff = 0, G_sel = 0, G_dbgbuf = 0;
CUdeviceptr G_po = 0, G_pml = 0; // 注意力 split 的分段输出 [16][64][512] f32 + (max,sum)
CUfunction F_attn_mrg;
// ---- prefill chunk (批量 T<=256) ----
const int PF_T = 1024, PF_TB = 16; // chunk 大小 (与 npu.h/kernels_glm_npu.cpp 的 PF_T 一致) / topk 子批 query 数
CUfunction F_gemm_q4k, F_gemm_f16w, F_embed_pf, F_addnorm_pf, F_norm_only_pf, F_rope_pf, F_qpack_pf, F_f16w_bh, F_q4k_bh, F_attn_pf, F_attn_mma, F_f32w_pf;
int G_attn_mma = 1; // prefill attn 核走 mma 版 (GLM_ATTN_MMA=0 回退标量版对拍)
CUfunction F_resgu_pf, F_ressq_pf, F_resdn_pf, F_resadd_pf, F_iscore_pf, F_ipost_pf, F_tkz_pf, F_tkh_pf, F_tkp_pf, F_tkc_pf, F_tks_pf, F_tkw_pf;
CUdeviceptr P_x[2] = {}, P_xh = 0, P_xh2 = 0, P_qa = 0, P_qah = 0, P_q = 0, P_kva = 0, P_qc = 0, P_qph = 0, P_oph = 0, P_att = 0, P_aout = 0; // [2]: 跨 chunk 流水两个 chunk 各一份 (残差跨层存活)
CUdeviceptr P_g = 0, P_u = 0, P_h16 = 0, P_fout = 0, P_ynpu = 0, P_gate = 0;
CUdeviceptr P_ikraw = 0, P_iqraw = 0, P_iqh = 0, P_iw32 = 0, P_sel[2] = {}, P_sc = 0, P_hist = 0, P_st = 0, P_cnt = 0, P_off = 0; // P_sel 跨层携带 (非 indexer 层复用), 流水中按 chunk 双份
CUdeviceptr P_pos[2] = {}, P_toks = 0, P_rg = 0, P_ru = 0, P_rh16 = 0, P_ryp = 0, P_rml_d[2] = {}, P_restab_d[2] = {};
uint8_t* P_rml_h[2] = {}; // 驻留专家 expert-major 分组表 pinned: [12][2]{cnt,off} i32 + rtix i32[PF_T*8] + rwt f32[PF_T*8]
uint8_t* P_restab_h[2] = {}; // 映射 pinned [PF_T][128] (与 decode restab 同格式); [2]: 零拷贝读发生在 kernel 执行时, 流水中写下一批会踩
float* P_gate_h = nullptr; // d2h 目标 (pinned, 路由同步读取, 单份即可)
uint8_t* P_xh16_h[2] = {}; // NPU 广播源 pinned: f16 池 [T][6144] (= P_xh2 原值); [2]: worker 上传期间另一 chunk 的路由在写
float* P_ynpu_h[2] = {}; // [T][D] f32 (pinned, 8 芯归约结果); [2]: async h2d 执行晚于下一次归约写入
uint8_t* P_meta_h[2] = {}; // NPU meta blob [etab|tix|wrt|hoff|rout]
int G_cntstride = 0; // topk 分块计数区步长 (i32)
bool G_dsa_seg = false; // 本次发射是否包含打分+topk 段 (短 ctx 图不含, 省 ~230 次 launch)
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
CUgraphExec G_graph[4] = {}; // [logits 有无] x [DSA 打分段 有无] (bit0 = logits, bit1 = dsa)
bool G_graph_on = false, G_capturing = false;
CUfunction F_spin, F_flag_dev, F_res_gu, F_res_siluq, F_res_down;
vector<float> G_bias; // e_score_correction_bias, host [75][256]
vector<int> G_expfd; // 75 个专家文件 fd
int G_pos = 0;
uint64_t G_rng = 0x853c49e6748fea9bULL; // 采样 RNG (splitmix64, 与 qwen 相同)
vector<float> G_swork; // 采样工作区 (logits 副本), 以下都是一次性分配
vector<int> G_sidx;
vector<uint8_t> G_sseen;
vector<double> G_sprob; // 按 token id 存的未归一化概率
vector<int> G_scand; // 快路径候选 / 扫描缓冲
vector<double> G_spfx; // 抽样前缀和
const float* G_stat_src = nullptr; // 最近一次 glm_step/glm_prefill 写出 logits 的缓冲 (GPU 统计量 mx/S 对应它)
float G_stat_itemp = 1.0f; // 该统计量用的 1/temperature
float G_itemp = 1.0f; // 当前生成的 1/temperature (glm_generate 设置, 经 G_dyn[3] 给 k_lstat2)
CUdeviceptr G_sstat = 0; // 统计量设备暂存: [0,8) S double, [8,12) mx float, [16,528) 分块 max
CUfunction F_lstat1, F_lstat2, F_lstat_wb;
uint64_t rng_next() { // splitmix64
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
std::thread G_gen_th; // 引擎模式常驻生成线程 (首次 glm_generate 启动, 之后一直循环等任务)
std::mutex G_gq_mu;
std::condition_variable G_gq_cv;
vector<int> G_gq; // 生成 token 队列 (单调追加, G_gq_rd 是读指针, 每次生成开始时清空; 容量 init 时按 G_ctx 预留)
size_t G_gq_rd = 0;
bool G_gen_done = true;
bool G_gen_job = false; // 有待运行的生成任务 (参数在下面的 G_ga / G_gen_toks)
std::atomic<int> G_gen_cancel{0};
struct { float temperature, top_p, min_p, presence_penalty; int top_k, think, tools, max_new; } G_ga;
int G_gen_ncp = 0; // 本次生成的缓存点数 (0 = 不用缓存)
vector<int> G_gen_cpos; // 缓存点位置
vector<uint8_t> G_gen_chash, G_gen_ckey; // 各 n*32
vector<uint8_t> G_gen_wasm, G_gen_cdata; // 自定义采样模块与 custom_data (glm_generate 里拷贝; wasm 空 = 内置采样)
bool G_wasm_loaded = false; // 上一个实例还在 (下个请求不用自定义采样时卸载)
char G_gen_err[600] = {}; // 本次生成的错误 (自定义采样加载/执行/返回值), 空串 = 正常; 结束后经 glm_gen_error 给 python
const uint64_t EXP_LOG_TOK = (uint64_t)(N_LAYER - N_DENSE) * TOPK; // 专家记录每 token 字节数 (75 层 * 8 个 uint8 id = 600)
bool G_log_experts = false; // 本请求记录每 token 选中的专家 (glm_generate 参数); 关闭时只多每层一个分支, 无任何其它开销
uint8_t* G_exp_buf = nullptr; // 记录缓冲, 按 (位置 - G_exp_base) 索引: [token][75][8]; 懒分配 G_ctx 份虚拟内存 (不写的页不占物理内存), 复用不释放
int G_exp_base = 0; // 记录起始位置 (= 前缀缓存命中位置, 命中的没算过没有记录)
vector<int> G_gen_toks; // 本次生成的 prompt (容量 init 时预留)
vector<int> G_gen_out; // 本次生成的输出 (presence_penalty 的 hist)
vector<float> G_gen_lg; // 生成线程的 logits 缓冲
vector<float> G_bw_lg; // 回退模式: 最近 backward_max_steps + 1 个位置的 logits, 第 p 个位置 (已算 p 个 token 之后的 logits) 在 [p % 项数], 按需扩大
double now_s();
double G_prof[8] = {}; // 相位累计秒: 0 attn+norm 1 route 2 发布 3 GPU专家/共享 4 等NPU 5 归约 6 dense 7 lm_head
bool G_prof_on = false;
int G_prof_lv = 0;
double G_pa[8] = {}; // attention 细分: 0 qa/qb/kva 1 rope/norm 2 q_latent 3 attn 4 uv 5 o_proj
double G_p3[3] = {}; // lv3: 三连内部 0 qa+kva 1 norm 2 qb
double G_pi[3] = {}; // lv4: indexer 内部 0 gemv+post 1 score 2 topk
inline void pi(int i, double& tp) { if (G_prof_lv < 4 || G_capturing) return; Cu::sync(); double n = now_s(); G_pi[i] += n - tp; tp = n; }
inline void pa(int i, double& tp) { if (G_prof_lv < 2 || G_capturing) return; Cu::sync(); double n = now_s(); G_pa[i] += n - tp; tp = n; }
inline void p3(int i, double& tp) { if (G_prof_lv < 3 || G_capturing) return; Cu::sync(); double n = now_s(); G_p3[i] += n - tp; tp = n; }
inline double pf() { return G_prof_on ? now_s() : 0; }
double G_pp[8] = {}; // prefill 相位累计秒: 0 gpu前段(attn+gate+quant) 1 d2h 2 cpu路由 3 等npu 4 归约 5 投影+rope 6 indexer+topk 7 attn核+o
int G_pp_n = 0; // 计入的 MoE 层数
double G_pat[5] = {}; // prefill attn核+o 细分 (lv3): 0 q_latent 1 attn 2 uv 3 o_proj 4 add
inline void ppf(int i, double& tp) { Cu::sync(); double n = now_s(); G_pp[i] += n - tp; tp = n; } // GPU 相位 (同步后计时), 调用处判 G_prof_lv
inline void ppg(int i, double& tp) { if (G_prof_lv < 3) return; Cu::sync(); double n = now_s(); G_pat[i] += n - tp; tp = n; }
inline void ppc(int i, double& tp) { double n = now_s(); G_pp[i] += n - tp; tp = n; } // CPU 相位 (不打断 GPU/NPU 并行)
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
    while (*(volatile int32_t*)(G_scores_h + N_EXP) < G_fbase + m) {}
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
    if (G_log_experts) { // 记录本层选中的专家 (G_pos = 当前在算的位置, glm_step 之后才 ++)
        uint8_t* d = G_exp_buf + (uint64_t)(G_pos - G_exp_base) * EXP_LOG_TOK + (uint64_t)m * TOPK;
        for (int i = 0; i < TOPK; i++) d[i] = (uint8_t)idx[i];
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
    CUdeviceptr posp = G_dyn + 4;
    CUdeviceptr cache_l = G_cache + (uint64_t)L * G_kv_gpu * KV_DIM; // Q8_0 量化值平面 (1B/维)
    CUdeviceptr cs_l = G_cscale + (uint64_t)L * G_kv_gpu * (KV_DIM / 32) * 2; // 块 scale 平面 (fp16)
    CUdeviceptr hq_l = G_kv_cpu ? G_hkvq_d + (uint64_t)L * G_kv_cpu * KV_DIM : cache_l; // host 段平面 (老路径传 GPU 平面, kernel 恒不触碰)
    CUdeviceptr hs_l = G_kv_cpu ? G_hkvs_d + (uint64_t)L * G_kv_cpu * (KV_DIM / 32) * 2 : cs_l;
    Cu::launch(F_rope, 18, 1, 128, G_q, G_kva, norms_l + (uint64_t)(D + D + Q_LORA) * 4, cache_l, cs_l, hq_l, hs_l, G_kv_gpu, posp, EPS_SUB); // rope + kv norm 融合 + Q8_0 量化
    pa(1, tp);
    if (G_idx_own[L] >= 0) { // DSA indexer: k 入缓存 (任何 ctx 都要); 打分+top2048 只在长 ctx 段 (G_dsa_seg)
        int s = G_idx_own[L];
        double ti = G_prof_lv >= 4 ? now_s() : 0;
        CUdeviceptr kc = G_idxc + (uint64_t)s * G_ctx * IDX_HD;
        CUdeviceptr ln = G_iln + (uint64_t)s * 256 * 4;
        Cu::launch(F_gemv_f16, (IDX_HD + 3) / 4, 1, 128, G_iwk + (uint64_t)s * IDX_HD * D * 2, D, IDX_HD, G_xh, G_ikraw);
        Cu::launch(F_gemv_f16, (4 * IDX_NH * IDX_HD + 3) / 4, 1, 128, G_iwqb + (uint64_t)s * IDX_NH * IDX_HD * Q_LORA * 2, Q_LORA, IDX_NH * IDX_HD, G_qah, G_iqraw);
        Cu::launch(F_idx_post, 33, 1, 128, G_ikraw, G_iqraw, ln, ln + IDX_HD * 4, kc, G_iqh, posp);
        pi(0, ti);
        if (G_dsa_seg) {
            Cu::launch(F_gemv_f32w, IDX_NH / 4, 1, 128, G_iwp + (uint64_t)s * IDX_NH * D * 4, D, IDX_NH, G_xh, G_iw32);
            Cu::launch(F_idx_score, 1056, 1, 128, kc, G_iqh, G_iw32, posp, G_iscore); // 132 SM x 8 block
            pi(1, ti);
            Cu::launch(F_tk_zero, 1, 1, 256, G_ihist, G_itkst, posp);
            Cu::launch(F_tk_hist, 256, 1, 256, G_iscore, posp, G_ihist, G_itkst, 0);
            Cu::launch(F_tk_pick, 1, 1, 256, G_ihist, G_itkst, posp, 2048, 11);
            Cu::launch(F_tk_hist, 256, 1, 256, G_iscore, posp, G_ihist + 2048 * 4, G_itkst, 1);
            Cu::launch(F_tk_pick, 1, 1, 256, G_ihist + 2048 * 4, G_itkst, posp, 2048, 11);
            Cu::launch(F_tk_hist, 256, 1, 256, G_iscore, posp, G_ihist + 4096 * 4, G_itkst, 2);
            Cu::launch(F_tk_pick, 1, 1, 256, G_ihist + 4096 * 4, G_itkst, posp, 1024, 10);
            Cu::launch(F_tk_cnt, 128, 1, 256, G_iscore, posp, G_itkst, G_itkcnt);
            Cu::launch(F_tk_scan, 1, 1, 32, G_itkcnt, G_itkoff, G_itkst, posp);
            Cu::launch(F_tk_write, 128, 1, 256, G_iscore, posp, G_itkst, G_itkoff, G_sel);
            pi(2, ti);
        }
    }
    CUdeviceptr kvb = base + OFF_KVB; // uv 用 q4_K 原位; q_latent 用加载时转置的 f16 k 部分
    Cu::launch(F_q_latent, N_HEAD * KV_LORA / 8, 1, 128, G_kvbt + (uint64_t)L * N_HEAD * KV_LORA * 192 * 2, G_q, G_qc);
    pa(2, tp);
    CUdeviceptr aq = cache_l, as = cs_l, asel = G_sel;
    if (G_kv_cpu) { // 选中行 (或 <=2048 恒等前缀) 拉进 staging, attn 核读 staging + 恒等 sel, 核零改动
        Cu::launch(F_kv_gather, TOPSEL, 1, 128, cache_l, cs_l, hq_l, hs_l, G_kv_gpu, G_sel, posp, G_stq, G_sts);
        aq = G_stq, as = G_sts, asel = G_selid;
    }
    Cu::launch(F_attn, N_HEAD / 8, 16, 128, aq, as, G_qc, posp, SCALE, asel, G_po, G_pml); // split: 8 头/block x 16 段
    Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, posp, G_olat);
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
    Cu::launch(F_lstat1, 128, 1, 256, G_logits, G_sstat + 16, G_sstat); // 文本段 max + sum exp 统计, 随尾字一起到 host (采样快路径)
    Cu::launch(F_lstat2, 128, 1, 256, G_logits, G_sstat + 16, G_dyn, G_sstat + 8, G_sstat);
    Cu::launch(F_lstat_wb, 1, 1, 1, G_sstat + 8, G_sstat, G_logits_hd + (uint64_t)VOCAB * 4);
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

// indexer.bin: 21 层按序, 每层 wk fp8[128,6144] + wk_scale f32[48] + wq_b fp8[4096,2048] + wq_b_scale f32[32,16] + wproj f32[32,6144] + k_norm f32[128] + bias f32[128]
void load_indexer() {
    const uint64_t B_WK = (uint64_t)IDX_HD * D, B_WKS = 48 * 4, B_WQ = (uint64_t)IDX_NH * IDX_HD * Q_LORA, B_WQS = 32 * 16 * 4, B_WP = (uint64_t)IDX_NH * D * 4, B_LN = IDX_HD * 4;
    const uint64_t LAYER_B = B_WK + B_WKS + B_WQ + B_WQS + B_WP + 2 * B_LN;
    string path = G_dir + "/cuda/indexer.bin";
    if (file_size(path) != LAYER_B * N_IDX) { fprintf(stderr, "❌ indexer.bin 大小不符\n"); _Exit(1); }
    G_iwk = Cu::alloc((uint64_t)N_IDX * B_WK * 2);
    G_iwqb = Cu::alloc((uint64_t)N_IDX * B_WQ * 2);
    G_iwp = Cu::alloc((uint64_t)N_IDX * B_WP);
    G_iln = Cu::alloc((uint64_t)N_IDX * 256 * 4);
    CUdeviceptr tmp = Cu::alloc(B_WQ + B_WQS); // fp8 原值 + 块 scale 临时区
    vector<uint8_t> buf(LAYER_B);
    FILE* f = fopen(path.c_str(), "rb");
    for (int s = 0; s < N_IDX; s++) {
        if (fread(buf.data(), 1, LAYER_B, f) != LAYER_B) { fprintf(stderr, "❌ indexer.bin 读取失败\n"); _Exit(1); }
        uint8_t* p = buf.data();
        Cu::h2d(tmp, p, B_WK + B_WKS);
        Cu::launch(F_dq_fp8b, IDX_HD, 1, 128, tmp, tmp + B_WK, D, G_iwk + (uint64_t)s * B_WK * 2);
        p += B_WK + B_WKS;
        Cu::h2d(tmp, p, B_WQ + B_WQS);
        Cu::launch(F_dq_fp8b, IDX_NH * IDX_HD, 1, 128, tmp, tmp + B_WQ, Q_LORA, G_iwqb + (uint64_t)s * B_WQ * 2);
        p += B_WQ + B_WQS;
        float* wp = (float*)p;
        for (uint64_t i = 0; i < IDX_NH * (uint64_t)D; i++) wp[i] *= 0.17677669529663687f; // n_heads^-0.5 折入权重
        Cu::h2d(G_iwp + (uint64_t)s * B_WP, wp, B_WP);
        Cu::h2d(G_iln + (uint64_t)s * 256 * 4, p + B_WP, 2 * B_LN);
        Cu::sync(); // h2d 来自可分页 buf, 复用前必须等
    }
    fclose(f);
    Cu::ck(cuMemFree(tmp), "free idx tmp");
    fprintf(stderr, "ℹ️ indexer 权重加载完成 (21 层, fp8->f16)\n");
}

// ---- prefill: 跨 chunk 错层流水. front = 一层的全部 GPU 工作, NPU 批 (chunk, 层) 由调度器 dispatch/join, 另一 chunk 的 front 藏进 NPU 窗口 ----
struct PfCtx { int bi = 0, T = 0, p0 = 0; }; // 在飞 chunk 槽位, bi = 专属缓冲组 (P_x/P_pos/host pinned 按 bi 双份)
int32_t s_tok[2][PF_T], s_pos[2][PF_T], s_sel8[PF_T][TOPK];
float s_w8[PF_T][TOPK];

void pf_begin(PfCtx& c, const int* toks) { // 位置 + embedding (P_toks 单份: 入队后即被 embed 消费, 流内序安全)
    for (int t = 0; t < c.T; t++) { s_tok[c.bi][t] = toks[t]; s_pos[c.bi][t] = c.p0 + t; }
    Cu::h2d(P_toks, s_tok[c.bi], c.T * 4);
    Cu::h2d(P_pos[c.bi], s_pos[c.bi], c.T * 4);
    Cu::launch(F_embed_pf, 48, c.T, 256, G_embed, P_toks, P_x[c.bi], D);
}

void pf_front(PfCtx& c, int L) { // 一层的 GPU 段 (attn 链 + 残差; moe 层再加 d2h/路由/meta/GPU 专家), 不含 NPU dispatch/join
    int T = c.T, p0 = c.p0;
    CUdeviceptr px = P_x[c.bi], ppos = P_pos[c.bi];
    unsigned gT = (unsigned)((T + 63) / 64);
    {
        double tp = G_prof_lv ? now_s() : 0, tp2 = tp;
        CUdeviceptr base = G_attn + ATTN_L * L;
        CUdeviceptr norms_l = G_norms + (uint64_t)NORM_F * 4 * L;
        CUdeviceptr cache_l = G_cache + (uint64_t)L * G_kv_gpu * KV_DIM;
        CUdeviceptr cs_l = G_cscale + (uint64_t)L * G_kv_gpu * (KV_DIM / 32) * 2;
        CUdeviceptr hq_l = G_kv_cpu ? G_hkvq_d + (uint64_t)L * G_kv_cpu * KV_DIM : cache_l;
        CUdeviceptr hs_l = G_kv_cpu ? G_hkvs_d + (uint64_t)L * G_kv_cpu * (KV_DIM / 32) * 2 : cs_l;
        Cu::launch(F_addnorm_pf, T, 1, 1024, px, (CUdeviceptr)0, (CUdeviceptr)0, norms_l, P_xh, D, EPS_LN);
        Cu::launch(F_gemm_q4k, gT, (2048 + 63) / 64, 128, base, RB_D, D, 2048, P_xh, T, P_qa);
        Cu::launch(F_gemm_q4k, gT, (576 + 63) / 64, 128, base + OFF_KVA, RB_D, D, 576, P_xh, T, P_kva);
        Cu::launch(F_norm_only_pf, T, 1, 1024, P_qa, norms_l + (uint64_t)(D + D) * 4, P_qah, Q_LORA, EPS_SUB);
        Cu::launch(F_gemm_q4k, gT, 16384 / 64, 128, base + OFF_QB, RB_QL, Q_LORA, 16384, P_qah, T, P_q);
        Cu::launch(F_rope_pf, 18, T, 128, P_q, P_kva, norms_l + (uint64_t)(D + D + Q_LORA) * 4, cache_l, cs_l, hq_l, hs_l, G_kv_gpu, ppos, EPS_SUB);
        if (G_prof_lv >= 2) ppf(5, tp2); // 投影+rope
        if (G_idx_own[L] >= 0) { // indexer: k 入缓存 + (需要时) 每 query 的 top-2048
            int s = G_idx_own[L];
            CUdeviceptr kc = G_idxc + (uint64_t)s * G_ctx * IDX_HD;
            CUdeviceptr ln = G_iln + (uint64_t)s * 256 * 4;
            Cu::launch(F_gemm_f16w, gT, (IDX_HD + 63) / 64, 128, G_iwk + (uint64_t)s * IDX_HD * D * 2, D, IDX_HD, P_xh, T, P_ikraw);
            Cu::launch(F_gemm_f16w, gT, IDX_NH * IDX_HD / 64, 128, G_iwqb + (uint64_t)s * IDX_NH * IDX_HD * Q_LORA * 2, Q_LORA, IDX_NH * IDX_HD, P_qah, T, P_iqraw);
            Cu::launch(F_ipost_pf, 33, T, 128, P_ikraw, P_iqraw, ln, ln + IDX_HD * 4, kc, P_iqh, ppos);
            if (p0 + T > TOPSEL) {
                Cu::launch(F_f32w_pf, IDX_NH / 4, T, 128, G_iwp + (uint64_t)s * IDX_NH * D * 4, D, IDX_NH, P_xh, P_iw32);
                for (int qb = 0; qb < T; qb += PF_TB) {
                    unsigned nq = (unsigned)(T - qb < PF_TB ? T - qb : PF_TB);
                    if (p0 + qb + (int)nq <= TOPSEL) continue; // 整个子批都在全注意力范围
                    uint64_t scs = (uint64_t)G_ctx;
                    Cu::launch3(F_iscore_pf, 256, 1, (nq + 1) / 2, 128, kc, P_iqh, P_iw32, ppos, qb, (int)nq, P_sc, scs);
                    Cu::launch3(F_tkz_pf, 1, 1, nq, 256, P_hist, P_st, ppos, qb);
                    for (int r = 0; r < 3; r++) {
                        int roff = r * 2048, nbins = r == 2 ? 1024 : 2048, shift = r == 2 ? 10 : 11;
                        Cu::launch3(F_tkh_pf, 256, 1, nq, 256, P_sc, scs, ppos, qb, P_hist + (uint64_t)roff * 4, P_st, r);
                        Cu::launch3(F_tkp_pf, 1, 1, nq, 256, P_hist, P_st, ppos, qb, nbins, shift, roff);
                    }
                    Cu::launch3(F_tkc_pf, 128, 1, nq, 256, P_sc, scs, ppos, qb, P_st, P_cnt, G_cntstride);
                    Cu::launch3(F_tks_pf, 1, 1, nq, 32, P_cnt, P_off, P_st, ppos, qb, G_cntstride);
                    Cu::launch3(F_tkw_pf, 128, 1, nq, 256, P_sc, scs, ppos, qb, P_st, P_off, G_cntstride, P_sel[c.bi]);
                }
            }
        }
        if (G_prof_lv >= 2) ppf(6, tp2); // indexer+topk
        double tp3 = G_prof_lv >= 3 ? now_s() : 0;
        Cu::launch3(F_qpack_pf, (unsigned)T, N_HEAD, 1, 128, P_q, P_qph, P_qc, T); // q nope -> [h][T][192] half, rope 透传进 QC
        Cu::launch3(F_f16w_bh, gT, KV_LORA / 64, N_HEAD, 128, G_kvbt + (uint64_t)L * N_HEAD * KV_LORA * 192 * 2, 192, KV_LORA, P_qph, T, P_qc, (uint64_t)KV_LORA * 192, (uint64_t)T * 192, (uint64_t)KV_DIM, (uint64_t)N_HEAD * KV_DIM); // q_latent: 64 头批量 mma, 直写 QC 交错布局
        ppg(0, tp3);
        CUdeviceptr aq = cache_l, as = cs_l, asel = P_sel[c.bi];
        if (G_kv_cpu) { // 并集 gather: 恒等前缀 + 非 ident query 的 sel 全部置进 bitmap -> 前缀和 -> 唯一行升序拉进 staging -> sel 重映射
            int nw = (G_ctx + 31) / 32, pfx = p0 + T < TOPSEL ? p0 + T : TOPSEL;
            Cu::ck(cuMemsetD8Async(G_pfbm, 0, (uint64_t)nw * 4, Cu::G_stream), "memset pfbm");
            Cu::launch(F_pfg_prefix, ((unsigned)(pfx + 31) / 32 + 127) / 128, 1, 128, G_pfbm, pfx);
            if (p0 + T > TOPSEL) Cu::launch3(F_pfg_mark, TOPSEL / 128, (unsigned)T, 1, 128, P_sel[c.bi], ppos, G_pfbm);
            Cu::launch(F_pfg_scan, 1, 1, 1024, G_pfbm, nw, G_pfwb);
            Cu::launch(F_pfg_list, 256, 1, 128, G_pfbm, G_pfwb, nw, G_pflist);
            Cu::launch(F_pfg_copy, 2048, 1, 128, cache_l, cs_l, hq_l, hs_l, G_kv_gpu, G_pflist, G_pfwb + (uint64_t)nw * 4, G_stq, G_sts);
            if (p0 + T > TOPSEL) Cu::launch3(F_pfg_remap, TOPSEL / 128, (unsigned)T, 1, 128, P_sel[c.bi], ppos, G_pfbm, G_pfwb, P_selr);
            aq = G_stq, as = G_sts, asel = P_selr;
        }
        Cu::launch(G_attn_mma ? F_attn_mma : F_attn_pf, G_attn_mma ? 4 : N_HEAD / 8, T, 128, aq, as, P_qc, ppos, SCALE, asel, P_oph, T);
        ppg(1, tp3);
        Cu::launch3(F_q4k_bh, gT, 256 / 64, N_HEAD, 128, base + OFF_KVB + 192 * RB_KVL, RB_KVL, KV_LORA, 256, P_oph, T, P_att, (uint64_t)KVB_N / N_HEAD * RB_KVL, (uint64_t)T * KV_LORA, (uint64_t)256, (uint64_t)16384); // uv: 64 头批量 mma, 直写 ATT half
        ppg(2, tp3);
        Cu::launch(F_gemm_q4k, gT, D / 64, 128, base + OFF_O, RB_ATT, 16384, D, P_att, T, P_aout);
        ppg(3, tp3);
        Cu::launch(F_add_extra, 512, 1, 256, px, P_aout, T * D);
        ppg(4, tp3);
        if (G_prof_lv >= 2) ppf(7, tp2); // attn 核+uv+o
        Cu::launch(F_addnorm_pf, T, 1, 1024, px, (CUdeviceptr)0, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, P_xh2, D, EPS_LN);
        if (L < N_DENSE) {
            CUdeviceptr b = G_dense + DENSE_L * L;
            Cu::launch(F_gemm_q4k, gT, FF_DENSE / 64, 128, b, RB_D, D, FF_DENSE, P_xh2, T, P_g);
            Cu::launch(F_gemm_q4k, gT, FF_DENSE / 64, 128, b + (uint64_t)FF_DENSE * RB_D, RB_D, D, FF_DENSE, P_xh2, T, P_u);
            Cu::launch(F_silu_mul, 512, 1, 256, P_g, P_u, P_h16, T * FF_DENSE);
            Cu::launch(F_gemm_q4k, gT, D / 64, 128, b + 2 * (uint64_t)FF_DENSE * RB_D, RB_FFD, FF_DENSE, D, P_h16, T, P_fout);
            Cu::launch(F_add_extra, 512, 1, 256, px, P_fout, T * D);
            return;
        }
        int m = L - N_DENSE;
        Cu::launch(F_f32w_pf, N_EXP / 4, T, 128, G_gate + (uint64_t)m * N_EXP * D * 4, D, N_EXP, P_xh2, P_gate);
        if (G_prof_lv) ppf(0, tp); // gpu 前段 (attn+gate, 含上层 moe 尾巴)
        Cu::d2h(P_gate_h, P_gate, (uint64_t)T * N_EXP * 4); // 同步点: 路由分数 + NPU 广播数据下行
        Cu::d2h(P_xh16_h[c.bi], P_xh2, (uint64_t)T * D * 2);
        if (G_prof_lv) ppc(1, tp);
        const float* bias = G_bias.data() + (uint64_t)m * N_EXP;
        int ecnt[244] = {};
        {
            const int NTH = 8; // CPU 路由多线程: sigmoid + bias top8 (与 decode route_layer 同语义), 每线程局部计数后合并
            int ecnt_th[NTH][244] = {};
            vector<std::thread> ths;
            for (int th = 0; th < NTH; th++) ths.emplace_back([&, th] {
                for (int t = th; t < T; t += NTH) {
                    float s[N_EXP];
                    int idx[N_EXP];
                    const float* row = P_gate_h + (uint64_t)t * N_EXP;
                    for (int i = 0; i < N_EXP; i++) { s[i] = 1.0f / (1.0f + expf(-row[i])); idx[i] = i; }
                    std::partial_sort(idx, idx + TOPK, idx + N_EXP, [&](int a2, int b2) { return s[a2] + bias[a2] > s[b2] + bias[b2]; });
                    float wsum = 1e-20f;
                    for (int i = 0; i < TOPK; i++) wsum += s[idx[i]];
                    for (int i = 0; i < TOPK; i++) {
                        int e = idx[i];
                        s_sel8[t][i] = e;
                        s_w8[t][i] = s[e] / wsum * ROUTE_SCALE;
                        if (e >= 12) ecnt_th[th][e - 12]++;
                    }
                }
            });
            for (auto& th : ths) th.join();
            for (int th = 0; th < NTH; th++)
                for (int e = 0; e < 244; e++) ecnt[e] += ecnt_th[th][e];
        }
        int rtot; // 驻留专家 expert-major 分组: rmeta [12]{cnt,off} + rtix/rwt (顺序放置, 序 = (t,i) 升序, 确定性); restab 的 off 槽存全局命中序号
        {
            int rfill[12] = {};
            for (int t = 0; t < T; t++)
                for (int i = 0; i < TOPK; i++) if (s_sel8[t][i] < 12) rfill[s_sel8[t][i]]++;
            int32_t* rml = (int32_t*)P_rml_h[c.bi];
            int32_t* rtix_h = (int32_t*)(P_rml_h[c.bi] + 96);
            float* rwt_h = (float*)(P_rml_h[c.bi] + 96 + PF_T * 8 * 4);
            int off_ = 0;
            for (int e = 0; e < 12; e++) { rml[e * 2] = rfill[e]; rml[e * 2 + 1] = off_; off_ += rfill[e]; rfill[e] = rml[e * 2 + 1]; }
            rtot = off_;
            for (int t = 0; t < T; t++) {
                uint8_t* tab = P_restab_h[c.bi] + (uint64_t)t * 128;
                long long* sgp = (long long*)(tab + 8);
                int n_gpu = 0;
                for (int i = 0; i < TOPK; i++) {
                    int e = s_sel8[t][i];
                    if (e >= 12) continue;
                    int slot = rfill[e]++;
                    rtix_h[slot] = t;
                    rwt_h[slot] = s_w8[t][i];
                    sgp[n_gpu++] = slot;
                }
                *(volatile int*)tab = n_gpu;
            }
        }
        if (G_log_experts) { // 记录本 chunk 本层选中的专家 (s_sel8 单份、会被下一次路由覆盖, 必须就地拷出; 位置 = c.p0 + t)
            for (int t = 0; t < T; t++) {
                uint8_t* d = G_exp_buf + (uint64_t)(c.p0 + t - G_exp_base) * EXP_LOG_TOK + (uint64_t)m * TOPK;
                for (int i = 0; i < TOPK; i++) d[i] = (uint8_t)s_sel8[t][i];
            }
        }
        uint8_t* mh = P_meta_h[c.bi];
        int32_t* etab = (int32_t*)mh;
        int32_t* tix = (int32_t*)(mh + 244 * 2 * 4);
        float* wrt = (float*)(mh + 244 * 2 * 4 + (PF_T * 8 + 8) * 4);
        int off = 0;
        int ewr[244];
        for (int e = 0; e < 244; e++) { etab[e * 2] = ecnt[e]; etab[e * 2 + 1] = off; ewr[e] = off; off += ecnt[e]; }
        int32_t* hoff = (int32_t*)(mh + 244 * 2 * 4 + (PF_T * 8 + 8) * 4 * 2); // hp 池各专家起始偏移 (与 kernel pf_chunk_bytes 公式一致)
        {
            uint32_t cur = 0;
            for (int e = 0; e < 244; e++) {
                hoff[e] = (int32_t)cur;
                for (int m0 = 0; m0 < ecnt[e]; m0 += 64) {
                    int mc = ecnt[e] - m0 < 64 ? ecnt[e] - m0 : 64;
                    cur += (uint32_t)((mc + 15) / 16) * 8192;
                }
            }
            if (cur > (16u << 20)) { fprintf(stderr, "❌ hp 池溢出 %u\n", cur); _Exit(1); }
        }
        for (int t = 0; t < T; t++)
            for (int i = 0; i < TOPK; i++) {
                int e = s_sel8[t][i] - 12;
                if (e < 0) continue;
                tix[ewr[e]] = t;
                wrt[ewr[e]++] = s_w8[t][i];
            }
        if (G_prof_lv) ppc(2, tp); // cpu 路由+meta
        CUdeviceptr b = G_shared + SHARED_L * m; // GPU 侧共享专家 + 驻留专家 (与 NPU 并行)
        Cu::launch(F_gemm_q4k, gT, FF_EXP / 64, 128, b, RB_D, D, FF_EXP, P_xh2, T, P_g);
        Cu::launch(F_gemm_q4k, gT, FF_EXP / 64, 128, b + (uint64_t)FF_EXP * RB_D, RB_D, D, FF_EXP, P_xh2, T, P_u);
        Cu::launch(F_silu_mul, 512, 1, 256, P_g, P_u, P_h16, T * FF_EXP);
        Cu::launch(F_gemm_q4k, gT, D / 64, 128, b + 2 * (uint64_t)FF_EXP * RB_D, RB_FFE, FF_EXP, D, P_h16, T, P_fout);
        if (rtot) { // 驻留专家 expert-major 四连: gu/down 每专家权重只读一遍, 合并按 token 固定序 (确定性)
            Cu::h2d(P_rml_d[c.bi], P_rml_h[c.bi], 96 + (uint64_t)PF_T * 8 * 8);
            CUdeviceptr resl = G_resident + (uint64_t)m * 12 * EXP_SLOT;
            Cu::launch3(F_resgu_pf, FF_EXP / 4, 12, 1, 128, resl, P_rml_d[c.bi], P_rml_d[c.bi] + 96, P_xh2, D, P_rg, P_ru);
            Cu::launch3(F_ressq_pf, FF_EXP / 128, (unsigned)rtot, 1, 128, P_rg, P_ru, P_rml_d[c.bi] + 96 + (uint64_t)PF_T * 8 * 4, P_rh16);
            Cu::launch3(F_resdn_pf, (D + 3) / 4, 12, 1, 128, resl, P_rml_d[c.bi], P_rh16, P_ryp);
            Cu::launch3(F_resadd_pf, D / 128, (unsigned)T, 1, 128, P_restab_d[c.bi], P_ryp, P_fout);
        }
        Cu::launch(F_add_extra, 512, 1, 256, px, P_fout, T * D); // 共享/驻留结果先入残差 (P_fout 是共享 scratch, 须在另一 chunk 的 front 覆盖前消费; ynpu 的 add 在 pf_reduce_add)
    }
}

void pf_dispatch(PfCtx& c, int L) { // 发布本层 NPU 批 (不等); host 缓冲按 bi 隔离, join 前不会被另一 chunk 改写
    Npu::pf_publish(L - N_DENSE, c.T, P_xh16_h[c.bi], P_meta_h[c.bi]);
}

void pf_join_upto(uint64_t k) { // 等前 k 批 NPU 完成 (y 已回读进各芯 pfy_pin)
    double tp = G_prof_lv ? now_s() : 0;
    Npu::pf_join_upto(k);
    if (G_prof_lv) ppc(3, tp);
}

void pf_reduce_add(PfCtx& c) { // 8 芯 partial AVX 归约 + ynpu 加回残差; 可与下一 NPU 批重叠 (worker 的 y 回读在 kernel ~20ms 之后, 远晚于本归约)
    double tp = G_prof_lv ? now_s() : 0;
    const int NTH = 8;
    vector<std::thread> ths;
    int per = c.T * D / NTH;
    float* yh = P_ynpu_h[c.bi];
    for (int th = 0; th < NTH; th++) ths.emplace_back([&, th] {
        for (int i = th * per; i < (th + 1) * per; i += 8) { // f16 回传: F16C 展宽后求和
            __m256 acc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Npu::G_chips[0].pfy_pin + i)));
            for (int cc = 1; cc < Npu::NCHIP; cc++) acc = _mm256_add_ps(acc, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Npu::G_chips[cc].pfy_pin + i))));
            _mm256_storeu_ps(yh + i, acc);
        }
    });
    for (auto& th : ths) th.join();
    Cu::h2d(P_ynpu, yh, (uint64_t)c.T * D * 4); // P_ynpu 单份: 流内序保证上一次 add 已消费
    Cu::launch(F_add_extra, 512, 1, 256, P_x[c.bi], P_ynpu, c.T * D);
    if (G_prof_lv) { ppc(4, tp); G_pp_n++; }
}

// 一对 chunk 的错层流水 (T2=0 退化为单 chunk 串行): 事件序 (A,0)(B,0)(A,1)(B,1)...
// 规则: ① front 前必须收完自己上一层的 NPU 批 (残差就绪 + bi 缓冲可复用) ② front(A,L) 先于 front(B,L) (B 的注意力依赖 A 的 KV/kc)
// ③ NPU 单批在飞: 新批 dispatch 前 join 旧批, 旧批归约藏进新批窗口
void prefill_pair(const int* t1, int T1, const int* t2, int T2) {
    PfCtx cs[2] = {{0, T1, G_pos}, {1, T2, G_pos + T1}};
    PfCtx* fly = nullptr; // NPU 在飞批属主
    pf_begin(cs[0], t1);
    if (T2) pf_begin(cs[1], t2);
    for (int L = 0; L < N_LAYER; L++)
        for (int k = 0; k < (T2 ? 2 : 1); k++) {
            PfCtx& c = cs[k];
            if (fly == &c) { pf_join_upto(Npu::pf_published()); pf_reduce_add(c); fly = nullptr; }
            pf_front(c, L);
            if (L < N_DENSE) continue;
            if (fly) {
                PfCtx& o = *fly;
                pf_dispatch(c, L); // 先发布: worker 立即上传+排队新批 (与在飞 kernel 重叠)
                fly = &c;
                pf_join_upto(Npu::pf_published() - 1); // 等旧批 (o)
                pf_reduce_add(o); // 归约与新批并行
            } else {
                pf_dispatch(c, L);
                fly = &c;
            }
        }
    if (fly) { pf_join_upto(Npu::pf_published()); pf_reduce_add(*fly); }
    Cu::sync();
    G_pos += T1 + T2;
}

void prof_print() {
    static int pn = 0;
    if (++pn % 16) return;
    fprintf(stderr, "ℹ️ prof(每token ms): attn %.1f route %.1f gpu专家 %.1f 等npu %.1f 归约 %.1f\n", G_prof[0] / pn * 1e3, G_prof[1] / pn * 1e3, G_prof[3] / pn * 1e3, G_prof[4] / pn * 1e3, G_prof[5] / pn * 1e3);
    if (G_prof_lv >= 2) fprintf(stderr, "ℹ️ attn细分(ms): q4k三连 %.1f rope %.1f q_latent %.1f core %.1f uv %.1f o_proj %.1f\n", G_pa[0] / pn * 1e3, G_pa[1] / pn * 1e3, G_pa[2] / pn * 1e3, G_pa[3] / pn * 1e3, G_pa[4] / pn * 1e3, G_pa[5] / pn * 1e3);
    if (G_prof_lv >= 3) fprintf(stderr, "ℹ️ 三连内部(ms): qa+kva %.2f norm %.2f qb %.2f\n", G_p3[0] / pn * 1e3, G_p3[1] / pn * 1e3, G_p3[2] / pn * 1e3);
    if (G_prof_lv >= 4) fprintf(stderr, "ℹ️ indexer内部(ms): gemv+post %.2f score %.2f topk %.2f\n", G_pi[0] / pn * 1e3, G_pi[1] / pn * 1e3, G_pi[2] / pn * 1e3);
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
    F_attn = Cu::func("k_attn_sel");
    F_attn_mrg = Cu::func("k_attn_mrg");
    F_attn_uv = Cu::func("k_attn_uv");
    F_dq_fp8b = Cu::func("k_dq_fp8b");
    F_f2fp8 = Cu::func("k_f2fp8");
    F_idx_post = Cu::func("k_idx_post");
    F_idx_score = Cu::func("k_idx_score");
    F_tk_zero = Cu::func("k_tk_zero");
    F_tk_hist = Cu::func("k_tk_hist");
    F_tk_pick = Cu::func("k_tk_pick");
    F_tk_cnt = Cu::func("k_tk_cnt");
    F_tk_scan = Cu::func("k_tk_scan");
    F_tk_write = Cu::func("k_tk_write");
    F_gemm_q4k = Cu::func("k_gemm_q4k");
    F_gemm_f16w = Cu::func("k_gemm_f16w");
    F_embed_pf = Cu::func("k_embed_pf");
    F_addnorm_pf = Cu::func("k_addnorm_pf");
    F_norm_only_pf = Cu::func("k_norm_only_pf");
    F_rope_pf = Cu::func("k_rope_kv_pf");
    F_kv_gather = Cu::func("k_kv_gather");
    F_pfg_prefix = Cu::func("k_pfg_prefix");
    F_pfg_mark = Cu::func("k_pfg_mark");
    F_pfg_scan = Cu::func("k_pfg_scan");
    F_pfg_list = Cu::func("k_pfg_list");
    F_pfg_copy = Cu::func("k_pfg_copy");
    F_pfg_remap = Cu::func("k_pfg_remap");
    F_qpack_pf = Cu::func("k_qpack_pf");
    F_f16w_bh = Cu::func("k_gemm_f16w_bh");
    F_q4k_bh = Cu::func("k_gemm_q4k_bh");
    F_attn_pf = Cu::func("k_attn_pf");
    F_attn_mma = Cu::func("k_attn_pf_mma");
    F_f32w_pf = Cu::func("k_gemv_f32w_pf");
    F_resgu_pf = Cu::func("k_res_gu_pf");
    F_ressq_pf = Cu::func("k_res_silu_pf");
    F_resdn_pf = Cu::func("k_res_down_pf");
    F_resadd_pf = Cu::func("k_res_add_pf");
    F_iscore_pf = Cu::func("k_idx_score_pf");
    F_ipost_pf = Cu::func("k_idx_post_pf");
    F_tkz_pf = Cu::func("k_tk_zero_pf");
    F_tkh_pf = Cu::func("k_tk_hist_pf");
    F_tkp_pf = Cu::func("k_tk_pick_pf");
    F_tkc_pf = Cu::func("k_tk_cnt_pf");
    F_tks_pf = Cu::func("k_tk_scan_pf");
    F_tkw_pf = Cu::func("k_tk_write_pf");
    F_add_extra = Cu::func("k_add");
    F_quant8 = Cu::func("k_quant8");
    F_w4a8 = Cu::func("k_gemv_w4a8");
    F_copyf = Cu::func("k_copyf");
    F_flag = Cu::func("k_flag");
    F_quant_q8_0 = Cu::func("k_quant_q8_0");
    F_gemv_q8_0 = Cu::func("k_gemv2_q8");
    F_repack_q8 = Cu::func("k_repack_q8");
    F_dq_kvb_t = Cu::func("k_dq_kvb_t");
    F_lstat1 = Cu::func("k_lstat1");
    F_lstat2 = Cu::func("k_lstat2");
    F_lstat_wb = Cu::func("k_lstat_wb");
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
    if (getenv("GLM_CTX")) G_ctx = atoi(getenv("GLM_CTX"));
    const char* kvsw = getenv("GLM_KV_CPU");
    if (kvsw && atoi(kvsw) == 1) { // KV host 分层: GLM_CTX 变为 GPU 段 (允许 0), GLM_KV_CPU_CTX 是 host 段, 总容量 = 两者之和
        const char* kcc = getenv("GLM_KV_CPU_CTX");
        if (!kcc) { fprintf(stderr, "❌ GLM_KV_CPU=1 需要同时设置 GLM_KV_CPU_CTX (host 段 token 数)\n"); _Exit(1); }
        G_kv_cpu = atoi(kcc);
        if (G_kv_cpu < 1) { fprintf(stderr, "❌ GLM_KV_CPU_CTX 必须 >= 1 (host 段不允许为 0)\n"); _Exit(1); }
        if (G_ctx < 0) { fprintf(stderr, "❌ GLM_CTX (GPU 段) 不能为负\n"); _Exit(1); }
        if ((int64_t)G_ctx + G_kv_cpu > 1048576) { fprintf(stderr, "❌ GPU 段 (GLM_CTX=%d%s) + host 段 (%d) = %lld 超过模型上限 1048576\n", G_ctx, getenv("GLM_CTX") ? "" : ", 未设置时默认 1048576, 该模式下请显式设置", G_kv_cpu, (long long)G_ctx + G_kv_cpu); _Exit(1); }
        G_kv_gpu = G_ctx;
        G_ctx += G_kv_cpu;
        if (G_ctx < 4096) { fprintf(stderr, "❌ 总 KV 容量 %d 太小 (至少 4096)\n", G_ctx); _Exit(1); }
    } else {
        if (getenv("GLM_KV_CPU_CTX")) { fprintf(stderr, "❌ 设置了 GLM_KV_CPU_CTX 但没有 GLM_KV_CPU=1\n"); _Exit(1); }
        if (G_ctx < 4096) G_ctx = 4096;
        G_kv_gpu = G_ctx;
    }
    fprintf(stderr, "ℹ️ KV 容量 %d tokens (Q8_0 KV %.1fGB + indexer fp8 %.1fGB)\n", G_ctx, (uint64_t)N_LAYER * G_ctx * (KV_DIM + (KV_DIM / 32) * 2) / 1e9, (uint64_t)N_IDX * G_ctx * IDX_HD / 1e9);
    if (G_kv_cpu) fprintf(stderr, "ℹ️ KV host 分层: GPU %d + 内存 %d tokens (host 平面 %.1fGB pinned, staging %.1fGB 显存)\n", G_kv_gpu, G_kv_cpu, (uint64_t)N_LAYER * G_kv_cpu * (KV_DIM + (KV_DIM / 32) * 2) / 1e9, (double)std::min((uint64_t)G_ctx, (uint64_t)PF_T * TOPSEL + TOPSEL) * (KV_DIM + (KV_DIM / 32) * 2) / 1e9);
    G_gen_toks.reserve(G_ctx); // 生成期全部 host 缓冲在这里一次分配好, 运行时无分配
    G_gen_out.reserve(G_ctx);
    G_gq.reserve(G_ctx);
    G_gen_lg.resize(VOCAB);
    G_swork.resize(VOCAB);
    G_sidx.resize(VOCAB);
    G_sseen.assign(VOCAB, 0);
    G_sprob.resize(VOCAB);
    G_scand.resize(VOCAB);
    G_spfx.resize(VOCAB);
    G_sstat = Cu::alloc(528);
    if (G_kv_gpu) {
        G_cache = Cu::alloc((uint64_t)N_LAYER * G_kv_gpu * KV_DIM); // Q8_0 量化值 (1B/维)
        G_cscale = Cu::alloc((uint64_t)N_LAYER * G_kv_gpu * (KV_DIM / 32) * 2); // Q8_0 块 scale (fp16, 18 块/行)
    }
    if (G_kv_cpu) { // host 段平面 (pinned 即物理占用) + staging + 并集 gather 工作区, 全部此处一次分配
        G_hkvq = (uint8_t*)Cu::alloc_pinned((uint64_t)N_LAYER * G_kv_cpu * KV_DIM);
        G_hkvs = (uint8_t*)Cu::alloc_pinned((uint64_t)N_LAYER * G_kv_cpu * (KV_DIM / 32) * 2);
        memset(G_hkvq, 0, (uint64_t)N_LAYER * G_kv_cpu * KV_DIM); // 对齐 GPU 平面的清零初值
        memset(G_hkvs, 0, (uint64_t)N_LAYER * G_kv_cpu * (KV_DIM / 32) * 2);
        G_hkvq_d = Cu::devptr(G_hkvq);
        G_hkvs_d = Cu::devptr(G_hkvs);
        uint64_t strows = std::min((uint64_t)G_ctx, (uint64_t)PF_T * TOPSEL + TOPSEL); // 并集上限 = min(总容量, 每 query 2048 x T + 恒等前缀)
        G_stq = Cu::alloc(strows * KV_DIM);
        G_sts = Cu::alloc(strows * (KV_DIM / 32) * 2);
        G_pflist = Cu::alloc(strows * 4);
        int nw = (G_ctx + 31) / 32;
        G_pfbm = Cu::alloc((uint64_t)nw * 4);
        G_pfwb = Cu::alloc(((uint64_t)nw + 1) * 4);
        P_selr = Cu::alloc((uint64_t)PF_T * TOPSEL * 4);
        G_selid = Cu::alloc(TOPSEL * 4);
        vector<int> idv(TOPSEL);
        for (int i = 0; i < TOPSEL; i++) idv[i] = i;
        Cu::h2d(G_selid, idv.data(), TOPSEL * 4);
        Cu::sync(); // idv 是栈上临时, h2d 异步需等
    }
    for (int L = 0; L < N_LAYER; L++) G_idx_own[L] = L < 3 ? L : (L >= 6 && (L - 6) % 4 == 0 ? 3 + (L - 6) / 4 : -1); // indexer 层: 0,1,2,6,10,...,74
    G_idxc = Cu::alloc((uint64_t)N_IDX * G_ctx * IDX_HD);
    G_ikraw = Cu::alloc(IDX_HD * 4);
    G_iqraw = Cu::alloc(IDX_NH * IDX_HD * 4);
    G_iqh = Cu::alloc(IDX_NH * IDX_HD * 2);
    G_iw32 = Cu::alloc(IDX_NH * 4);
    G_iscore = Cu::alloc((uint64_t)G_ctx * 4);
    G_ihist = Cu::alloc(5120 * 4);
    G_itkst = Cu::alloc(64);
    G_itkcnt = Cu::alloc(((uint64_t)G_ctx / 8192 + 2) * 8);
    G_itkoff = Cu::alloc(((uint64_t)G_ctx / 8192 + 2) * 8);
    G_sel = Cu::alloc(TOPSEL * 4);
    G_po = Cu::alloc((uint64_t)16 * N_HEAD * KV_LORA * 4);
    G_pml = Cu::alloc((uint64_t)16 * N_HEAD * 8);
    G_dbgbuf = Cu::alloc(4 << 20);
    load_indexer();
    { // prefill chunk 缓冲 (~250MB + 分数区 PF_TB x ctx)
        for (int b = 0; b < 2; b++) P_x[b] = Cu::alloc((uint64_t)PF_T * D * 4);
        P_xh = Cu::alloc((uint64_t)PF_T * D * 2);
        P_xh2 = Cu::alloc((uint64_t)PF_T * D * 2);
        P_qa = Cu::alloc((uint64_t)PF_T * Q_LORA * 4);
        P_qah = Cu::alloc((uint64_t)PF_T * Q_LORA * 2);
        P_q = Cu::alloc((uint64_t)PF_T * 16384 * 4);
        P_kva = Cu::alloc((uint64_t)PF_T * KV_DIM * 4);
        P_qc = Cu::alloc((uint64_t)PF_T * N_HEAD * KV_DIM * 4);
        P_qph = Cu::alloc((uint64_t)PF_T * N_HEAD * 192 * 2); // [h][T][192] half (q_latent 批量 gemm 输入)
        P_oph = Cu::alloc((uint64_t)PF_T * N_HEAD * KV_LORA * 2); // [h][T][512] half (attn 输出 / uv 输入)
        P_att = Cu::alloc((uint64_t)PF_T * 16384 * 2);
        P_aout = Cu::alloc((uint64_t)PF_T * D * 4);
        P_g = Cu::alloc((uint64_t)PF_T * FF_DENSE * 4);
        P_u = Cu::alloc((uint64_t)PF_T * FF_DENSE * 4);
        P_h16 = Cu::alloc((uint64_t)PF_T * FF_DENSE * 2);
        P_fout = Cu::alloc((uint64_t)PF_T * D * 4);
        P_ynpu = Cu::alloc((uint64_t)PF_T * D * 4);
        P_gate = Cu::alloc((uint64_t)PF_T * N_EXP * 4);
        P_ikraw = Cu::alloc((uint64_t)PF_T * IDX_HD * 4);
        P_iqraw = Cu::alloc((uint64_t)PF_T * IDX_NH * IDX_HD * 4);
        P_iqh = Cu::alloc((uint64_t)PF_T * IDX_NH * IDX_HD * 2);
        P_iw32 = Cu::alloc((uint64_t)PF_T * IDX_NH * 4);
        for (int b = 0; b < 2; b++) P_sel[b] = Cu::alloc((uint64_t)PF_T * TOPSEL * 4);
        P_sc = Cu::alloc((uint64_t)PF_TB * G_ctx * 4);
        P_hist = Cu::alloc((uint64_t)PF_TB * 5120 * 4);
        P_st = Cu::alloc((uint64_t)PF_TB * 32);
        G_cntstride = (G_ctx / 8192 + 2) * 2;
        P_cnt = Cu::alloc((uint64_t)PF_TB * G_cntstride * 4);
        P_off = Cu::alloc((uint64_t)PF_TB * G_cntstride * 4);
        for (int b = 0; b < 2; b++) P_pos[b] = Cu::alloc(PF_T * 4);
        P_toks = Cu::alloc(PF_T * 4);
        P_rg = Cu::alloc((uint64_t)PF_T * 8 * FF_EXP * 4);
        P_ru = Cu::alloc((uint64_t)PF_T * 8 * FF_EXP * 4);
        P_rh16 = Cu::alloc((uint64_t)PF_T * 8 * FF_EXP * 2);
        P_ryp = Cu::alloc((uint64_t)PF_T * 8 * D * 4);
        for (int b = 0; b < 2; b++) {
            P_restab_h[b] = (uint8_t*)Cu::alloc_pinned((uint64_t)PF_T * 128);
            memset(P_restab_h[b], 0, (uint64_t)PF_T * 128);
            P_restab_d[b] = Cu::devptr(P_restab_h[b]);
            P_rml_h[b] = (uint8_t*)Cu::alloc_pinned(96 + (uint64_t)PF_T * 8 * 8);
            P_rml_d[b] = Cu::alloc(96 + (uint64_t)PF_T * 8 * 8);
            P_xh16_h[b] = (uint8_t*)Cu::alloc_pinned((uint64_t)PF_T * D * 2);
            P_ynpu_h[b] = (float*)Cu::alloc_pinned((uint64_t)PF_T * D * 4);
            P_meta_h[b] = (uint8_t*)calloc(Npu::PF_META_B, 1); // 含 hoff 段 (248 补齐), calloc 保证补齐区为 0
        }
        P_gate_h = (float*)Cu::alloc_pinned((uint64_t)PF_T * N_EXP * 4);
    }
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
    G_attn_mma = getenv("GLM_ATTN_MMA") ? atoi(getenv("GLM_ATTN_MMA")) : 1;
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
        for (int v = 0; v < 4; v++) {
            G_dsa_seg = v & 2;
            Cu::ck(cuStreamBeginCapture(Cu::G_stream, CU_STREAM_CAPTURE_MODE_GLOBAL), "BeginCapture");
            enqueue_token(v & 1);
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

// 批量 prefill: 按 chunk (<=256) 处理 n 个 token, 更新 KV/索引缓存与 G_pos; out_logits 非空时返回最后一个 token 的 logits
void glm_prefill(const int* toks, int n, float* out_logits) {
    Cu::use();
    if (!Npu::G_npu_on) { fprintf(stderr, "❌ glm_prefill 需要 NPU 模式\n"); _Exit(1); }
    if (G_pos + n > G_ctx) { fprintf(stderr, "❌ 超出 KV 容量 %d\n", G_ctx); _Exit(1); }
    int lastT = 0, lastbi = 0;
    double t0 = now_s();
    static int chk = [] { const char* e = getenv("GLM_PF_CHUNK"); int v = e ? atoi(e) : PF_T; return v > 0 && v <= PF_T ? v : PF_T; }(); // 对照/调优用: 运行时缩小 chunk
    static int pipe_on = [] { const char* e = getenv("GLM_PF_PIPE"); return e ? atoi(e) : 1; }(); // 跨 chunk 错层流水开关 (=0 串行对拍)
    bool pipe = pipe_on && G_prof_lv < 2; // 详细 prof 逐相位同步, 流水下无意义, 退化串行
    for (int c0 = 0; c0 < n;) {
        if (G_gen_cancel.load()) return; // 引擎模式取消 (chunk 间检查); 不算 logits 直接返回
        int T1 = n - c0 < chk ? n - c0 : chk;
        int T2 = pipe ? (n - c0 - T1 < chk ? n - c0 - T1 : chk) : 0;
        prefill_pair(toks + c0, T1, T2 ? toks + c0 + T1 : nullptr, T2);
        lastT = T2 ? T2 : T1;
        lastbi = T2 ? 1 : 0;
        c0 += T1 + T2;
        Cache::cache_crossed(G_pos); // 已算完的缓存点后台拷出写盘 (不启用时是空操作)
        fprintf(stderr, "\rℹ️ prefill %d/%d (%.1f tok/s)", c0, n, c0 / (now_s() - t0));
    }
    fprintf(stderr, "\n");
    if (G_prof_lv && G_pp_n) {
        double s = 1e3 / G_pp_n; // 每 MoE 层均值 ms
        fprintf(stderr, "ℹ️ prefill prof(每MoE层 ms): gpu前段 %.2f d2h %.2f 路由 %.2f 等npu %.2f 归约+回传 %.2f\n", G_pp[0] * s, G_pp[1] * s, G_pp[2] * s, G_pp[3] * s, G_pp[4] * s);
        if (Npu::G_pf_tn) {
            double sn = 1e3 / Npu::G_pf_tn;
            for (int c = 0; c < Npu::NCHIP; c += 7) fprintf(stderr, "ℹ️ pf 芯%d(每层 ms): 上传 %.2f 发射 %.2f 等kernel %.2f y回读 %.2f\n", c, Npu::G_pf_t[c][0] * sn, Npu::G_pf_t[c][1] * sn, Npu::G_pf_t[c][2] * sn, Npu::G_pf_t[c][3] * sn);
            memset(Npu::G_pf_t, 0, sizeof(Npu::G_pf_t));
            Npu::G_pf_tn = 0;
        }
        if (G_prof_lv >= 2) fprintf(stderr, "ℹ️ gpu前段细分(ms): 投影+rope %.2f indexer+topk %.2f attn核+o %.2f gate+quant %.2f\n", G_pp[5] * s, G_pp[6] * s, G_pp[7] * s, (G_pp[0] - G_pp[5] - G_pp[6] - G_pp[7]) * s);
        if (G_prof_lv >= 3) fprintf(stderr, "ℹ️ attn核+o细分(ms): q_latent %.2f attn %.2f uv %.2f o_proj %.2f add %.2f\n", G_pat[0] * s, G_pat[1] * s, G_pat[2] * s, G_pat[3] * s, G_pat[4] * s);
        memset(G_pp, 0, sizeof(G_pp));
        memset(G_pat, 0, sizeof(G_pat));
        G_pp_n = 0;
    }
    if (!out_logits) return;
    CUdeviceptr model_norm = G_norms + (uint64_t)NORM_F * 4 * N_LAYER;
    Cu::launch(F_add_norm, 1, 1, 1024, P_x[lastbi] + (uint64_t)(lastT - 1) * D * 4, (CUdeviceptr)0, (CUdeviceptr)0, model_norm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8_0, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::h2d(G_dyn + 12, &G_itemp, 4); // 1/temperature 给 k_lstat2
    Cu::launch(F_lstat1, 128, 1, 256, G_logits, G_sstat + 16, G_sstat); // 统计写 pinned 尾区 (d2h 同步隐含完成)
    Cu::launch(F_lstat2, 128, 1, 256, G_logits, G_sstat + 16, G_dyn, G_sstat + 8, G_sstat);
    Cu::launch(F_lstat_wb, 1, 1, 1, G_sstat + 8, G_sstat, G_logits_hd + (uint64_t)VOCAB * 4);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
    G_stat_src = out_logits;
    G_stat_itemp = G_itemp;
}

// 前进一个 token; out_logits 非空时计算并返回 logits (VOCAB 个 f32), 空则跳过 lm_head (prompt 预填充用)
void glm_step(int token, float* out_logits) {
    Cu::use();
    if (G_pos >= G_ctx) { fprintf(stderr, "❌ 超出 KV 容量 %d (GLM_CTX 可调)\n", G_ctx); _Exit(1); }
    G_fbase += 128; // 本 token 旗基准 (单调)
    G_dyn_h[0] = token;
    G_dyn_h[1] = G_pos;
    G_dyn_h[2] = G_fbase;
    memcpy(&G_dyn_h[3], &G_itemp, 4); // 1/temperature 给 k_lstat2
    Cu::h2d(G_dyn, G_dyn_h, 16); // 动态量一次上传 (流序在本 token 所有 kernel 之前)
    G_dsa_seg = G_pos >= TOPSEL; // n_tok > 2048 才需要打分+topk (直通路径用; graph 按此选变体)
    int n_moe = G_max_layers > N_DENSE ? G_max_layers - N_DENSE : 0;
    if (Npu::G_npu_on) Npu::start_token(n_moe);
    if (G_graph_on && G_max_layers == N_LAYER) { // 整 token graph 重放 + host 配套循环
        Cu::ck(cuGraphLaunch(G_graph[(out_logits ? 1 : 0) | (G_dsa_seg ? 2 : 0)], Cu::G_stream), "cuGraphLaunch");
        host_loop_token(n_moe);
        if (G_prof_on) prof_print();
        G_pos++;
        if (!out_logits) return;
        while (*(volatile int32_t*)(G_logits_h + VOCAB) < G_fbase + 99) {}
        memcpy(out_logits, G_logits_h, (uint64_t)VOCAB * 4);
        G_stat_src = out_logits;
        G_stat_itemp = G_itemp;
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
    Cu::launch(F_lstat1, 128, 1, 256, G_logits, G_sstat + 16, G_sstat); // 统计, 同 enqueue_token
    Cu::launch(F_lstat2, 128, 1, 256, G_logits, G_sstat + 16, G_dyn, G_sstat + 8, G_sstat);
    Cu::launch(F_lstat_wb, 1, 1, 1, G_sstat + 8, G_sstat, G_logits_hd + (uint64_t)VOCAB * 4);
    Cu::launch(F_flag_dev, 1, 1, 1, G_logits_hd + (uint64_t)VOCAB * 4, G_dyn + 8, 99);
    while (*(volatile int32_t*)(G_logits_h + VOCAB) < G_fbase + 99) {}
    memcpy(out_logits, G_logits_h, (uint64_t)VOCAB * 4);
    G_stat_src = out_logits;
    G_stat_itemp = G_itemp;
}

// 降序候选上完成 top_p / min_p / 抽样: 保留首次累计达到 top_p 的最小前缀 (越过边界的那个也保留),
// min_p 截掉 < min_p * 最大概率的后缀 (至少留 1 个), 然后前缀和 + 总量内随机数 + 二分查找
int pick_sorted(const int* cand, int n, const double* e, double norm, float top_p, float min_p) {
    int keep = n;
    if (top_p < 1.0f) {
        double cum = 0;
        for (int i = 0; i < n; i++) {
            cum += e[cand[i]] / norm;
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (min_p > 0)
        while (keep > 1 && e[cand[keep - 1]] < min_p * e[cand[0]]) keep--;
    double* ps = G_spfx.data();
    double acc = 0;
    for (int i = 0; i < keep; i++) {
        acc += e[cand[i]];
        ps[i] = acc;
    }
    double r = (rng_next() >> 11) * 0x1p-53 * acc; // [0, acc) 均匀
    int k = (int)(std::upper_bound(ps, ps + keep, r) - ps);
    return cand[k < keep ? k : keep - 1];
}

// 采样: 可采样集合 = (allow_text 时) 普通文本 [0, 154820) + spec 里的 ns 个特殊 token (调用方按思考 / 工具调用状态机给出)
// 过滤语义与顺序按 HF transformers: presence_penalty (OpenAI 语义) -> temperature -> top_k -> top_p -> min_p, 归一化后抽样
// 快路径 (引擎刚算完的 logits + 默认参数形态): GPU 已在 graph 里算好文本段 max 和 exp 总和 (k_lstat*), host 只扫一遍维护 top-64 候选 (阈值过滤 + 延迟压缩, 实测 ~0.1ms);
// 候选质量 >= top_p * 总量时 top_p 边界必在候选内 (实测恒成立), 结果与全量路径一致; 不成立或非默认参数形态走全量路径
int glm_sample_spec(const float* logits, float temperature, int top_k, float top_p, float min_p, float presence_penalty, const int* hist, int n_hist, const int* spec, int ns, int allow_text) {
    const int N_TEXT = 154820, TOPC = 64, CBUF = 4096;
    if (G_swork.empty()) {
        G_swork.resize(VOCAB);
        G_sidx.resize(VOCAB);
        G_sseen.assign(VOCAB, 0);
        G_sprob.resize(VOCAB);
        G_scand.resize(VOCAB);
        G_spfx.resize(VOCAB);
    }
    if (temperature <= 0 && presence_penalty == 0) { // 贪心 (并列取 id 小的)
        int best = allow_text ? 0 : spec[0];
        if (allow_text)
            for (int i = 1; i < N_TEXT; i++)
                if (logits[i] > logits[best]) best = i;
        for (int j = 0; j < ns; j++)
            if (logits[spec[j]] > logits[best]) best = spec[j];
        return best;
    }
    double* e = G_sprob.data();
    int* cand = G_scand.data();
    if (allow_text && logits == G_stat_src && temperature > 0 && 1.0f / temperature == G_stat_itemp && presence_penalty == 0 && top_p < 1.0f && top_k <= TOPC) { // itemp 算式与 glm_generate 完全一致, 否则比不中
        double itemp = 1.0 / temperature;
        float mxt = G_logits_h[VOCAB + 2]; // GPU 统计量 (k_lstat_wb 写的 pinned 尾区)
        double St;
        memcpy(&St, G_logits_h + VOCAB + 4, 8);
        float mx = mxt;
        for (int j = 0; j < ns; j++)
            if (logits[spec[j]] > mx) mx = logits[spec[j]];
        int nb = 0;
        float thr = -1e30f;
        for (int i = 0; i < N_TEXT; i++) { // top-64 扫描: 比当前第 64 名大才收集, 攒满 CBUF 压缩一次
            if (logits[i] <= thr) continue;
            cand[nb++] = i;
            if (nb < CBUF) continue;
            std::nth_element(cand, cand + TOPC - 1, cand + nb, [&](int a, int b) { return logits[a] > logits[b]; });
            thr = logits[cand[TOPC - 1]];
            nb = TOPC;
        }
        if (nb > TOPC) {
            std::nth_element(cand, cand + TOPC - 1, cand + nb, [&](int a, int b) { return logits[a] > logits[b]; });
            nb = TOPC;
        }
        double S = St * std::exp((double)(mxt - mx) * itemp); // 文本段总和换到全局 max 基准
        for (int j = 0; j < ns; j++) { // 特殊 token 不在 GPU 统计里, 并入候选和总和
            cand[nb++] = spec[j];
            S += std::exp((double)(logits[spec[j]] - mx) * itemp);
        }
        double sc = 0;
        for (int i = 0; i < nb; i++) {
            e[cand[i]] = std::exp((double)(logits[cand[i]] - mx) * itemp);
            sc += e[cand[i]];
        }
        std::sort(cand, cand + nb, [&](int a, int b) { return e[a] > e[b]; });
        if (top_k > 0) { // top_k <= 64 必然被候选覆盖, 截断后在截断集合内归一化 (HF 语义), 天然精确
            if (top_k < nb) nb = top_k;
            double norm = 0;
            for (int i = 0; i < nb; i++) norm += e[cand[i]];
            return pick_sorted(cand, nb, e, norm, top_p, min_p);
        }
        if (sc >= top_p * S) return pick_sorted(cand, nb, e, S, top_p, min_p);
        // 候选质量不够 (实测 650 步 0 次), 掉到全量路径
    }
    // 全量路径: 拷贝 + 惩罚 + 全排序 (非默认参数形态 / 独立调用 / 候选不够时)
    float* l = G_swork.data();
    memcpy(l, logits, (uint64_t)VOCAB * sizeof(float));
    if (presence_penalty != 0 && hist) { // 出现过的 token 一次性减 presence_penalty
        for (int i = 0; i < n_hist; i++) {
            int t = hist[i];
            if (t < 0 || t >= VOCAB || G_sseen[t]) continue;
            G_sseen[t] = 1;
            l[t] -= presence_penalty;
        }
        for (int i = 0; i < n_hist; i++)
            if (hist[i] >= 0 && hist[i] < VOCAB) G_sseen[hist[i]] = 0;
    }
    int* idx = G_sidx.data();
    int m = 0;
    if (allow_text)
        for (int i = 0; i < N_TEXT; i++) idx[m++] = i;
    for (int j = 0; j < ns; j++) idx[m++] = spec[j];
    if (temperature <= 0) return *std::max_element(idx, idx + m, [&](int a, int b) { return l[a] < l[b]; }); // 带惩罚的贪心, 相同取 id 小的
    if (top_k > 0 && top_k < m) { // top_k 截断 (HF 顺序: 在 top_p 之前)
        std::nth_element(idx, idx + top_k, idx + m, [&](int a, int b) { return l[a] > l[b]; });
        m = top_k;
    }
    float mx = l[idx[0]];
    for (int i = 1; i < m; i++)
        if (l[idx[i]] > mx) mx = l[idx[i]];
    double sum = 0;
    for (int i = 0; i < m; i++) {
        e[idx[i]] = std::exp((double)(l[idx[i]] - mx) / temperature);
        sum += e[idx[i]];
    }
    std::sort(idx, idx + m, [&](int a, int b) { return e[a] > e[b]; });
    return pick_sorted(idx, m, e, sum, top_p, min_p);
}

int glm_sample(const float* logits, float temperature, int top_k, float top_p, float min_p, float presence_penalty, const int* hist, int n_hist, int think_ok) {
    // 兼容入口: 思考中 (think_ok) 加 </think> (思考中不能直接结束), 否则加三个结束 token (<|endoftext|> <|user|> <|observation|>)
    int spec[3], ns = 0;
    if (think_ok) spec[ns++] = 154842;
    else {
        spec[ns++] = 154820;
        spec[ns++] = 154827;
        spec[ns++] = 154829;
    }
    return glm_sample_spec(logits, temperature, top_k, top_p, min_p, presence_penalty, hist, n_hist, spec, ns, 1);
}

void glm_seed(uint64_t seed) { G_rng = seed; }
int glm_ctx() { return G_ctx; }

// 引擎模式 (与 qwen cuda 的队列结构相同, 单序列): glm_generate 把任务交给常驻生成线程 (prefill + decode + 采样), token 写进队列,
// 每 token 无 python 调用; glm_next 阻塞取一批 (返回 0 = 生成结束且队列已取完); glm_cancel 取消 (prefill 的 chunk 间与 decode 的每 token 处检查)
int wasm_check(bool ok, int tok, const int* spec, int ns, int allow_text) { // 自定义采样的结果: 出错或返回值不在当前可采样集合 (与内置采样相同, 含思考与工具调用状态机) 时返回 -1, 原因写在 G_gen_err
    if (!ok) {
        snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::error());
        return -1;
    }
    if (tok >= 0 && tok < 154820 && allow_text) return tok;
    for (int j = 0; j < ns; j++)
        if (tok == spec[j]) return tok;
    char lst[64];
    int o = 0;
    for (int j = 0; j < ns; j++) o += snprintf(lst + o, sizeof(lst) - o, "%s%d", j ? " / " : "", spec[j]);
    snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回了不允许的 token %d (当前位置只允许%s特殊 token %s)", tok, allow_text ? "普通文本 [0, 154820) 和" : "", lst);
    return -1;
}

void gen_run() { // 一次完整生成 (gen_loop 每个任务调一次)
    int n = (int)G_gen_toks.size();
    bool wasm = !G_gen_wasm.empty();
    if (wasm) { // 自定义采样: 新实例 + sampler_init; 失败则不 prefill, 本请求没有任何 token
        G_wasm_loaded = true;
        if (!WasmSampler::load(G_gen_wasm.data(), (uint32_t)G_gen_wasm.size(), G_gen_cdata.data(), G_gen_cdata.size(), G_ga.think != 0, G_ga.tools != 0, G_ga.max_new)) {
            snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::error());
            return;
        }
    } else if (G_wasm_loaded) { // 本请求不用自定义采样: 卸载上一个请求的实例
        WasmSampler::unload();
        G_wasm_loaded = false;
    }
    G_pos = Cache::cache_begin(G_gen_toks.data(), n, G_gen_ncp, G_gen_cpos.data(), G_gen_chash.data(), G_gen_ckey.data()); // 命中的前缀直接从盘加载
    if (G_log_experts) { // 专家记录从命中位置开始; 缓冲懒分配 (malloc 虚拟内存, 开过一次后常驻复用)
        if (!G_exp_buf) G_exp_buf = (uint8_t*)malloc((uint64_t)G_ctx * EXP_LOG_TOK);
        G_exp_base = G_pos;
    }
    glm_prefill(G_gen_toks.data() + G_pos, n - G_pos, G_gen_lg.data());
    Cache::cache_pf_done(G_pos); // 输入点全部写完才开始生成 (取消时只收尾已算完的)
    G_gen_out.clear();
    // 回退模式: sample 返回 -n 表示撤回最近 n 个 token; G_gen_out 是当前全部 token (含还可能被回退的), 只有前 committed 个 (已确认) 进队列给 python;
    // 确认条件: 之后已有超过 bw_max 个 token, 或其后 (含自身) 有使状态 (思考 / 工具调用状态机) 变化的 token, 或生成结束; 输出 KV 也只写已确认的部分. 非回退模式每个 token 立即确认
    bool back = wasm && (UserAction::G_chan[0].flags.load() & UserAction::F_BACK);
    int bw_max = back ? UserAction::G_chan[0].bw_max : 0, ring = bw_max + 1; // backward_max_steps (python 已检查 1 ~ 100) / logits 环的项数
    int base = G_pos, committed = 0; // base: 第一个输出 token 的位置
    auto publish = [&](int upto) { // 确认到 upto 个 token, 新确认的入队
        if (upto <= committed) return;
        {
            std::lock_guard<std::mutex> lk(G_gq_mu);
            for (int j = committed; j < upto; j++) G_gq.push_back(G_gen_out[j]);
        }
        committed = upto;
        G_gq_cv.notify_all();
    };
    if (back) {
        if (G_bw_lg.size() < (size_t)ring * VOCAB) G_bw_lg.resize((size_t)ring * VOCAB);
        memcpy(G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, G_gen_lg.data(), (size_t)VOCAB * 4);
    }
    int in_think = G_ga.think;
    const int TC = 154843, TCE = 154844, AK = 154847, AKE = 154848, AV = 154849, AVE = 154850; // <tool_call> </tool_call> <arg_key> </arg_key> <arg_value> </arg_value>
    int tcs = 0; // 工具调用结构状态: 0 正常, 1 函数名, 2 参数名, 3 刚出 </arg_key>, 4 参数值, 5 刚出 </arg_value>, 6 刚出 </tool_call>
    while ((int)G_gen_out.size() < G_ga.max_new && !G_gen_cancel.load()) {
        int spec[4], ns = 0, allow_text = 1; // 当前位置的可采样集合 (普通文本 + spec), 按思考与工具调用状态机
        if (in_think) spec[ns++] = 154842;
        else if (tcs == 0) {
            spec[ns++] = 154820;
            spec[ns++] = 154827;
            spec[ns++] = 154829;
            if (G_ga.tools) spec[ns++] = TC;
        } else if (tcs == 1) {
            spec[ns++] = AK;
            spec[ns++] = TCE;
        } else if (tcs == 2) spec[ns++] = AKE;
        else if (tcs == 3) {
            spec[ns++] = AV;
            allow_text = 0;
        } else if (tcs == 4) spec[ns++] = AVE;
        else if (tcs == 5) {
            spec[ns++] = AK;
            spec[ns++] = TCE;
            allow_text = 0;
        } else {
            spec[ns++] = TC; // 6: 只能开下一个调用或以 <|observation|> 结束
            spec[ns++] = 154829;
            allow_text = 0;
        }
        int t;
        if (!wasm) t = glm_sample_spec(G_gen_lg.data(), G_ga.temperature, G_ga.top_k, G_ga.top_p, G_ga.min_p, G_ga.presence_penalty, G_gen_out.data(), (int)G_gen_out.size(), spec, ns, allow_text);
        else { // 自定义采样 (fp16 logits 交给 wasm 的 sample)
            int tok = -1;
            bool ok = WasmSampler::sample(G_gen_lg.data(), tok); // 先算完再传参 (实参求值顺序不定, 不能嵌在调用里)
            if (ok && tok < 0) { // 回退: 撤回最近 -tok 个 token (KV 按位置覆盖, 只需退回位置), 换回该位置的 logits 立即再采样一次
                long long bw = -(long long)tok;
                int avail = (int)G_gen_out.size() - committed;
                if (!back || bw > bw_max || bw > avail) {
                    if (!back) snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回了负数 %d (回退), 但本请求没有开启 sample_options.enable_backward", tok);
                    else if (bw > bw_max) snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回 %d: 回退 %lld 个超过 backward_max_steps (%d)", tok, bw, bw_max);
                    else snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回 %d: 回退 %lld 个超过当前可回退的 %d 个 (已生成 %d, 已确认 %d)", tok, bw, avail, (int)G_gen_out.size(), committed);
                    break;
                }
                G_gen_out.resize(G_gen_out.size() - bw);
                G_pos -= (int)bw;
                memcpy(G_gen_lg.data(), G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, (size_t)VOCAB * 4);
                if (WasmSampler::pending_error()) { // 本次调用的输出超额被截断, 到此以出错结束
                    snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::pending_error());
                    break;
                }
                continue;
            }
            t = wasm_check(ok, tok, spec, ns, allow_text);
            if (t < 0) break; // 出错: 原因已在 G_gen_err, 本请求到此结束 (已输出的 token 保留, 缓存照常收尾)
        }
        int it0 = in_think, tcs0 = tcs;
        if (in_think && t == 154842) in_think = 0;
        else if (t == TC) tcs = 1;
        else if (t == AK) tcs = 2;
        else if (t == AKE) tcs = 3;
        else if (t == AV) tcs = 4;
        else if (t == AVE) tcs = 5;
        else if (t == TCE) tcs = 6;
        G_gen_out.push_back(t);
        int k = (int)G_gen_out.size();
        publish(!back || in_think != it0 || tcs != tcs0 ? k : k - bw_max); // 状态变化的 token 不能回退: 它及之前的全部确认
        if (wasm && WasmSampler::pending_error()) { // 本 token 的输出超额被截断: token 已照常入队, 到此以出错结束
            snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::pending_error());
            break;
        }
        if (t == 154820 || t == 154827 || t == 154829) break; // 结束 token
        glm_step(t, G_gen_lg.data());
        if (back) memcpy(G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, G_gen_lg.data(), (size_t)VOCAB * 4);
        Cache::cache_out_flush(std::min(G_pos, base + committed), false); // 输出 KV 定期后台追加 (回退模式只写已确认的)
    }
    publish((int)G_gen_out.size()); // 生成结束 (含出错 / 取消): 剩下的全部确认
    Cache::cache_finish(G_gen_out.data(), (int)G_gen_out.size(), G_pos); // 写输出缓存点并等全部写完, 之后才报结束
    Npu::workers_run(false); // 请求结束: NPU worker 停靠 (下个请求发布工作时自动唤醒), 空闲不烧 CPU
}

void gen_loop() { // 常驻生成线程: 每个任务 = 一次完整生成
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(G_gq_mu);
            G_gq_cv.wait(lk, [] { return G_gen_job; });
            G_gen_job = false;
        }
        gen_run();
        std::lock_guard<std::mutex> lk(G_gq_mu);
        G_gen_done = true;
        G_gq_cv.notify_all();
    }
}

void glm_generate(const int* toks, int n, float temperature, int top_k, float top_p, float min_p, float presence_penalty, uint64_t seed, int think, int tools, int max_new,
                  int n_cp, const int* cp_pos, const uint8_t* cp_hash, const uint8_t* cp_key, const uint8_t* wasm, int n_wasm, const uint8_t* cdata, uint64_t n_cdata, int log_experts) {
    // n_cp 等是前缀缓存点 plan (glm.py cache_plan), 不用缓存传 0/空
    // tools: 本请求允许函数调用 (思考结束后可采样 <tool_call>, 之后按状态机约束结构 token)
    // wasm: 自定义采样模块 (n_wasm 字节, 0 表示用内置采样, 此时采样参数和 seed 不起作用), cdata: 交给 sampler_init 的 custom_data; 加载或采样失败时结束生成, 原因见 glm_gen_error
    // log_experts: 记录每个算过的 token 选中的专家, 结束后经 glm_experts_* 读取
    {
        std::unique_lock<std::mutex> lk(G_gq_mu);
        G_gq_cv.wait(lk, [] { return G_gen_done; }); // 等上一次完全退出 (正常结束, 或取消后收尾), 不会久等
        G_rng = seed;
        G_gen_cancel.store(0);
        if (UserAction::closed(0)) G_gen_cancel.store(1); // 用户交互的请求在绑定之后、这里之前已取消
        G_itemp = temperature > 0 ? 1.0f / temperature : 0.0f;
        G_pos = 0; // 每次生成都是全新对话 (命中的前缀由 cache_begin 加载并设 G_pos)
        G_gen_toks.assign(toks, toks + n);
        G_ga = {temperature, top_p, min_p, presence_penalty, top_k, think, tools, max_new};
        G_gen_ncp = n_cp;
        if (n_cp > 0) {
            G_gen_cpos.assign(cp_pos, cp_pos + n_cp);
            G_gen_chash.assign(cp_hash, cp_hash + (size_t)n_cp * 32);
            G_gen_ckey.assign(cp_key, cp_key + (size_t)n_cp * 32);
        }
        G_gen_err[0] = 0;
        G_log_experts = log_experts != 0;
        G_exp_base = 0;
        G_gen_wasm.assign(wasm, wasm + (n_wasm > 0 ? n_wasm : 0)); // python 的缓冲只在本调用内有效, 这里拷贝
        G_gen_cdata.assign(cdata, cdata + (n_wasm > 0 ? n_cdata : 0));
        G_gq.clear();
        G_gq_rd = 0;
        G_gen_done = false;
        G_gen_job = true;
    }
    G_gq_cv.notify_all();
    if (!G_gen_th.joinable()) G_gen_th = std::thread(gen_loop); // 首次启动常驻线程
}

int glm_next(int* buf, int cap) {
    std::unique_lock<std::mutex> lk(G_gq_mu);
    G_gq_cv.wait(lk, [] { return G_gq_rd < G_gq.size() || G_gen_done; });
    int m = 0;
    while (m < cap && G_gq_rd < G_gq.size()) buf[m++] = G_gq[G_gq_rd++];
    return m; // 0 = 生成结束
}

void glm_ua_close(int s) { // 用户交互的请求取消 (websocket / openai 连接关闭; 只对已绑定的通道): 阻塞中的 get_user_action / 睡眠抛异常, 正在执行的 wasm 被打断, 生成停止
    if (!UserAction::close(s)) return;
    G_gen_cancel.store(1);
    WasmSampler::interrupt();
}

void glm_cancel() {
    G_gen_cancel.store(1);
    glm_ua_close(0); // 用户交互模式下生成可能阻塞在 get_user_action, 一起唤醒, 否则 python 排空队列时会一直等
}

// 用户交互通道 (实现见 wasm_sampler.h 的 UserAction), 给 python 的 user_action.py 用; s 是槽 (本引擎只有 0)
void glm_ua_bind(int s, uint32_t f, int bw_max) { UserAction::bind(s, f, bw_max); } // glm_generate 之前
void glm_ua_unbind(int s) { UserAction::unbind(s); } // 生成完全结束之后
void glm_ua_conn(int s) { UserAction::G_chan[s].flags.fetch_or(UserAction::F_CONN); }
uint32_t glm_ua_wait(int s, uint32_t last) { return UserAction::wait(s, last); }
uint32_t glm_ua_req(int s, uint64_t* o) { return UserAction::req(s, o); }
int glm_ua_cas(int s, uint32_t a, uint32_t b) { return UserAction::cas(s, a, b); }
void glm_ua_done(int s, int64_t ret, uint64_t size) { UserAction::done(s, ret, size); }
uint32_t glm_ua_owait(int s, uint32_t last) { return UserAction::owait(s, last); } // 回退模式: 等新的自定义输出发布
int64_t glm_ua_out(int s, int idx, uint8_t* dst) { return UserAction::G_chan[s].ld.load() ? WasmSampler::out_get((uint32_t)idx, dst) : -1; } // 第 idx 次调用的自定义输出, 同 glm_wasm_out (统一带槽参数); 本次的 wasm 还没加载时 -1

const char* glm_gen_error() { return G_gen_err; } // 生成结束 (glm_next 返回 0) 之后: 非空表示出错 (自定义采样), 内容是原因

int64_t glm_wasm_out(int idx, uint8_t* dst) { // 自定义采样的输出: 第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token), 返回字节数并拷到 dst (容量至少 4MB); 还没产生返回 -1
    return WasmSampler::out_get((uint32_t)idx, dst);
}

// 专家记录 (log_experts): 缓冲按 [token][75 moe 层][8 个 uint8 专家 id] 排列, 从 start (命中位置) 起每个算过前向的 token 一条
// bytes 在生成结束后读; ptr/start 在 prefill 完成后 (第一个 token 已出) 即可读输入部分, 缓冲在下一次 glm_generate 前有效
long long glm_experts_bytes() { return G_log_experts && G_pos > G_exp_base ? (long long)((uint64_t)(G_pos - G_exp_base) * EXP_LOG_TOK) : 0; }
const uint8_t* glm_experts_ptr() { return G_exp_buf; }
int glm_experts_start() { return G_exp_base; }

void glm_cache_init(const char* dir) { // glm_init 之后调用; 模型标识 = 权重目录名 + attn 权重字节数 (换权重/量化需要换缓存目录)
    char tag[320];
    std::string base = G_dir.substr(G_dir.find_last_of('/') + 1);
    snprintf(tag, sizeof(tag), "glm53-mixed %s attn=%lld kv=q8_0 v1", base.c_str(), (long long)file_size((G_dir + "/cuda/attn_q4k.bin").c_str()));
    Cache::cache_init(dir, tag, G_cache, G_cscale, G_idxc, (uint64_t)G_ctx, (uint64_t)G_kv_gpu, G_hkvq, G_hkvs, N_LAYER, KV_DIM, N_IDX, IDX_HD);
}

void glm_cache_stats(int* out) { Cache::cache_stats(out); } // [命中 token, 输入写入 token, 输出写入 token]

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

void glm_dbg_fp8(const float* in, uint8_t* out, int n) { // GPU f32->e4m3 批量转换 (校验 numpy 模拟用)
    Cu::use();
    Cu::h2d(G_dbgbuf, in, (uint64_t)n * 4);
    Cu::launch(F_f2fp8, 48, 1, 256, G_dbgbuf, G_dbgbuf + (uint64_t)n * 4, n);
    Cu::d2h(out, G_dbgbuf + (uint64_t)n * 4, n);
}

void glm_dbg_kvrow(int L, int t, uint8_t* out) { // KV cache 一行 Q8_0: [576B 量化值][36B 块 scale fp16]
    Cu::use();
    if (t >= G_kv_gpu) { // host 段: kernel 零拷贝写入, 读前清掉在飞
        Cu::sync();
        memcpy(out, G_hkvq + ((uint64_t)L * G_kv_cpu + t - G_kv_gpu) * KV_DIM, KV_DIM);
        memcpy(out + KV_DIM, G_hkvs + ((uint64_t)L * G_kv_cpu + t - G_kv_gpu) * (KV_DIM / 32) * 2, (KV_DIM / 32) * 2);
        return;
    }
    Cu::d2h(out, G_cache + ((uint64_t)L * G_kv_gpu + t) * KV_DIM, KV_DIM); // 前 576B 量化值
    Cu::d2h(out + KV_DIM, G_cscale + ((uint64_t)L * G_kv_gpu + t) * (KV_DIM / 32) * 2, (KV_DIM / 32) * 2); // 后 36B 块 scale
}

void glm_dbg_idxcache(int slot, int t0, int n, uint8_t* out) { // indexer key cache [n][128] fp8
    Cu::use();
    Cu::d2h(out, G_idxc + ((uint64_t)slot * G_ctx + t0) * IDX_HD, (uint64_t)n * IDX_HD);
}

void glm_dbg_dsa(uint16_t* qh, float* w32, float* scores, int n_scores, int* sel, uint32_t* st) { // 最近一个 indexer 层的中间量 (配合 glm_dbg_step 控制停在哪层)
    Cu::use();
    if (qh) Cu::d2h(qh, G_iqh, IDX_NH * IDX_HD * 2);
    if (w32) Cu::d2h(w32, G_iw32, IDX_NH * 4);
    if (scores) Cu::d2h(scores, G_iscore, (uint64_t)n_scores * 4);
    if (sel) Cu::d2h(sel, G_sel, TOPSEL * 4);
    if (st) Cu::d2h(st, G_itkst, 32);
}

void glm_bench_pos(int pos) { // 压测: 伪造已有 ctx (KV 填常数, indexer 缓存填伪随机使选择真实散布), 之后 glm_step 耗时即该 ctx 的真实 decode 成本
    Cu::use();
    if (G_kv_gpu) {
        Cu::ck(cuMemsetD8Async(G_cache, 0x01, (uint64_t)N_LAYER * G_kv_gpu * KV_DIM, Cu::G_stream), "memset kv");
        Cu::ck(cuMemsetD16Async(G_cscale, 0x3C00, (uint64_t)N_LAYER * G_kv_gpu * (KV_DIM / 32), Cu::G_stream), "memset kvs"); // scale=1.0
    }
    if (G_kv_cpu) { // host 段同样填常数
        memset(G_hkvq, 0x01, (uint64_t)N_LAYER * G_kv_cpu * KV_DIM);
        uint16_t* s16 = (uint16_t*)G_hkvs;
        for (uint64_t i = 0, n = (uint64_t)N_LAYER * G_kv_cpu * (KV_DIM / 32); i < n; i++) s16[i] = 0x3C00;
    }
    Cu::launch(Cu::func("k_fill_rnd"), 4096, 1, 256, G_idxc, (uint64_t)N_IDX * G_ctx * IDX_HD);
    Cu::sync();
    G_pos = pos;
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

// prefill chunk FFN 单芯同步调试 (fp16): xh [T][6144] f16, etab [244][2] i32 {m, tok_off}, tix/wrt 定长 (PF_T*8+8); y_out [T][6144] f32 (本芯 partial)
void glm_npu_pf_dbg(int chip, int moe_idx, int T, const uint8_t* xh, const int* etab, const int* tix, const float* wrt, float* y_out) {
    Npu::chip_bind(chip);
    Npu::Chip& ch = Npu::G_chips[chip];
    vector<uint8_t> meta(Npu::PF_META_B);
    memcpy(meta.data(), etab, 244 * 2 * 4);
    memcpy(meta.data() + 244 * 2 * 4, tix, (Npu::PF_T * 8 + 8) * 4);
    memcpy(meta.data() + 244 * 2 * 4 + (Npu::PF_T * 8 + 8) * 4, wrt, (Npu::PF_T * 8 + 8) * 4);
    int32_t* hoff = (int32_t*)(meta.data() + 244 * 2 * 4 + (Npu::PF_T * 8 + 8) * 4 * 2);
    uint32_t cur = 0;
    for (int e = 0; e < 244; e++) { // 与 kernel pf_chunk_bytes 一致
        hoff[e] = (int32_t)cur;
        for (int m0 = 0; m0 < etab[e * 2]; m0 += 64) {
            int mc = etab[e * 2] - m0 < 64 ? etab[e * 2] - m0 : 64;
            cur += (uint32_t)((mc + 15) / 16) * 8192;
        }
    }
    memcpy(Npu::G_pfx_pin[0], xh, (uint64_t)T * D * 2); // dbg 入口: x 先入共享 pinned (正式路径由 GPU d2h 直写)
    Npu::pf_upload(chip, 0, Npu::G_pfx_pin[0], T, meta.data());
    ch.seq++;
    if (getenv("GLM_PF_TIME")) { // gu/down 分段计时 (dbg 专用)
        char* mp = (char*)ch.d_pfmeta[0];
        char* tixp = mp + 244 * 2 * 4;
        char* wrtp = tixp + (Npu::PF_T * 8 + 8) * 4;
        char* hoffp = wrtp + (Npu::PF_T * 8 + 8) * 4;
        double t0 = now_s();
        Npu::ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, ch.st, ch.d_w, mp, hoffp, tixp, wrtp, ch.d_pfx[0], ch.d_pfscr, ch.d_pfhp, moe_idx, T, ch.d_flag, 0, 0), "pf_gu");
        Npu::ck(aclrtSynchronizeStream(ch.st), "gu sync");
        double t1 = now_s();
        Npu::ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, ch.st, ch.d_w, mp, hoffp, tixp, ch.d_pfhp, ch.d_pfout, ch.d_pfy16[0], moe_idx, T, ch.d_flag, 0, ch.seq), "pf_down");
        Npu::ck(aclrtSynchronizeStream(ch.st), "down sync");
        fprintf(stderr, "ℹ️ pf 分段: gu %.2fms, down %.2fms\n", (t1 - t0) * 1e3, (now_s() - t1) * 1e3);
        Npu::ck(aclrtMemcpy(y_out, (uint64_t)T * 6144 * 4, ch.d_pfout, (uint64_t)T * 6144 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "pf dbg y");
        return;
    }
    Npu::pf_run_layer(chip, moe_idx, T, 0, ch.seq);
    Npu::ck(aclrtSynchronizeStream(ch.st), "pf dbg sync");
    Npu::ck(aclrtMemcpy(y_out, (uint64_t)T * 6144 * 4, ch.d_pfout, (uint64_t)T * 6144 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "pf dbg y");
}

// indexer 打分 kernel 单元测试接口: kc [n][128] fp8 字节, qh [nq][32][128] f16, w32 [nq][32] f32 -> out [nq][n] f32 (要求 n > 2048, nq <= 16)
void glm_idx_dbg(int n, int nq, const uint8_t* kc, const uint16_t* qh, const float* w32, float* out) {
    static CUdeviceptr d_kc = 0, d_q = 0, d_w = 0, d_pos = 0, d_out = 0;
    static int cap = 0;
    if (!d_q) {
        d_q = Cu::alloc(16 * 32 * 128 * 2);
        d_w = Cu::alloc(16 * 32 * 4);
        d_pos = Cu::alloc(16 * 4);
    }
    if (n > cap) { // 常驻不释放 (调试接口)
        d_kc = Cu::alloc((uint64_t)n * 128);
        d_out = Cu::alloc((uint64_t)16 * n * 4);
        cap = n;
    }
    Cu::h2d(d_kc, kc, (uint64_t)n * 128);
    Cu::h2d(d_q, qh, (uint64_t)nq * 32 * 128 * 2);
    Cu::h2d(d_w, w32, (uint64_t)nq * 32 * 4);
    vector<int32_t> pos(nq, n - 1);
    Cu::h2d(d_pos, pos.data(), nq * 4);
    Cu::launch3(F_iscore_pf, 256, 1, (unsigned)((nq + 1) / 2), 128, d_kc, d_q, d_w, d_pos, 0, nq, d_out, (uint64_t)n);
    Cu::d2h(out, d_out, (uint64_t)nq * n * 4);
}

void glm_npu_pf_scr(int chip, uint64_t off, uint64_t n, uint8_t* out) { // 读 prefill scratch (xp/hp/yg 分段核对用)
    Npu::chip_bind(chip);
    Npu::ck(aclrtMemcpy(out, n, (char*)Npu::G_chips[chip].d_pfscr + off, n, ACL_MEMCPY_DEVICE_TO_HOST), "pf scr");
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
