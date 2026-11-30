#ifndef GLM_NPU_H
#define GLM_NPU_H

// GLM-5.3 NPU 侧 (8x 310P3): 路由专家 FFN. 每芯每层链: k_qx8g(x,带铃) -> k_gemm_w8gu2(每核独吞一专家) -> k_silu_qx8(融合) -> k_gemm_w8sp -> done
// 权重 = repack_npu 产出的 chip{c}.bin; 专家地址动态 -> kernel 从 GM 表取偏移 (host 敲铃前写好)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "aclrtlaunch_k_db_gate.h"
#include "aclrtlaunch_k_qx8.h"
#include "aclrtlaunch_k_qx8g.h"
#include "aclrtlaunch_k_gemm_w8g.h"
#include "aclrtlaunch_k_gemm_w8gu.h"
#include "aclrtlaunch_k_gemm_w8gu2.h"
#include "aclrtlaunch_k_gemm_w8sp.h"
#include "aclrtlaunch_k_silu_w.h"
#include "aclrtlaunch_k_silu_qx8.h"

namespace {
namespace Npu {

const int NCHIP = 8, N_MOE = 75, TOPK_N = 8;
const uint64_t GU_BYTES = 1720320, DN_BYTES = 860160, EXP_BYTES = GU_BYTES + DN_BYTES;
const int N_NPU_EXP = 244, GPU_PER_LAYER = 12;
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;
const int D_ = 6144, FFE_ = 2048;
// 合并上传 scratch 布局 (字节偏移)
const int UP_X = 0, UP_TGU = D_ * 4, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_TOTAL = UP_WV + 32;

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}

struct Chip {
    aclrtContext ctx = nullptr;
    aclrtStream st = nullptr;
    void* d_w = nullptr; // 权重 blob (LAYER_BYTES * 75)
    void *d_scr = nullptr, *d_xrep = nullptr, *d_xaux = nullptr, *d_yall = nullptr, *d_hall = nullptr, *d_hrep = nullptr, *d_haux = nullptr, *d_y = nullptr, *d_flag = nullptr;
    uint8_t* pin = nullptr; // UP_TOTAL 上传 staging (pinned)
    float* y_pin = nullptr; // [D_] partial 回收 (pinned)
    int32_t* f_pin = nullptr; // doorbell 轮询读缓冲 (pinned, 512B)
    int32_t seq = 0; // 门铃/完成序号 (单调)
};
Chip G_chips[NCHIP];
bool G_npu_on = false;

void chip_bind(int c) { ck(aclrtSetCurrentContext(G_chips[c].ctx), "SetCurrentContext"); }

// gu 段加载时字节置换: 磁盘 ni4 (每核 64 行 x8 核, repack 固化格式, 权重文件永远不动) -> kernel ni16 (每核独吞一专家, 2 块 x256 行)
// 同一批 16 行块/scale/W2 只换摆放位置, 逐字节等价; 常量: ni4 spb=8960 scale 区 8192 起, ni16 spb=35840 scale 区 32768 起
void permute_gu(const uint8_t* src, uint8_t* dst) {
    const uint64_t GU_CORE = 24ull * 4 * 2240, GU_BLK = 24ull * 16 * 2240;
    for (int blk = 0; blk < 2; blk++) for (int sp = 0; sp < 24; sp++) {
        uint8_t* d = dst + (uint64_t)blk * GU_BLK + (uint64_t)sp * 35840;
        for (int q = 0; q < 4; q++) { // 旧核 blk*4+q 的 4 个 16 行块 -> 新块内 ni16 = q*4..q*4+3
            const uint8_t* s = src + (uint64_t)(blk * 4 + q) * GU_CORE + (uint64_t)sp * 8960;
            for (int t = 0; t < 4; t++) memcpy(d + (t * 16 + q * 4) * 512, s + t * 2048, 2048);
            for (int gi = 0; gi < 2; gi++) {
                memcpy(d + 32768 + gi * 512 + q * 128, s + 8192 + gi * 128, 128); // scale fp16 [gi][ni][16]
                memcpy(d + 33792 + gi * 1024 + q * 256, s + 8448 + gi * 256, 256); // W2 f32 [gi][ni][16]
            }
        }
    }
}

void load_blob(int c, const char* path) { // 单芯权重加载: 按专家对齐 pread -> gu 置换 ni4->ni16 (down 原样) -> pinned -> h2d
    Chip& ch = G_chips[c];
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "❌ 打不开 %s\n", path); _Exit(1); }
    uint64_t sz = LAYER_BYTES * N_MOE;
    const uint64_t CH = 24 * EXP_BYTES; // 24 专家/块 ~62MB, 整文件为平铺专家记录可整除切块
    std::vector<uint8_t> ra(CH);
    void* buf = nullptr;
    ck(aclrtMallocHost(&buf, CH), "MallocHost");
    for (uint64_t off = 0; off < sz; off += CH) {
        uint64_t len = off + CH <= sz ? CH : sz - off;
        for (uint64_t got = 0; got < len;) {
            ssize_t r = pread(fd, ra.data() + got, len - got, off + got);
            if (r <= 0) { fprintf(stderr, "❌ pread %s\n", path); _Exit(1); }
            got += r;
        }
        for (uint64_t e = 0; e < len / EXP_BYTES; e++) {
            permute_gu(ra.data() + e * EXP_BYTES, (uint8_t*)buf + e * EXP_BYTES);
            memcpy((uint8_t*)buf + e * EXP_BYTES + GU_BYTES, ra.data() + e * EXP_BYTES + GU_BYTES, DN_BYTES);
        }
        ck(aclrtMemcpy((char*)ch.d_w + off, len, buf, len, ACL_MEMCPY_HOST_TO_DEVICE), "h2d blob");
    }
    aclrtFreeHost(buf);
    close(fd);
}

void init(const char* dir) {
    ck(aclInit(nullptr), "aclInit");
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    (void)t0;
    std::vector<std::thread> ths;
    for (int c = 0; c < NCHIP; c++) ths.emplace_back([c, dir] {
        Chip& ch = G_chips[c];
        ck(aclrtSetDevice(c), "SetDevice");
        ck(aclrtCreateContext(&ch.ctx, c), "CreateContext");
        ck(aclrtCreateStreamWithConfig(&ch.st, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "CreateStream");
        ck(aclrtMalloc(&ch.d_w, LAYER_BYTES * N_MOE, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc blob");
        auto al = [&](void** p, size_t n) { ck(aclrtMalloc(p, n, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc"); ck(aclrtMemset(*p, n, 0, n), "Memset"); };
        al(&ch.d_scr, UP_TOTAL);
        al(&ch.d_xrep, 4 * D_);
        al(&ch.d_xaux, (uint64_t)(D_ / 128) * 8 * 3 * 4);
        al(&ch.d_yall, (uint64_t)TOPK_N * 512 * 4);
        al(&ch.d_hall, FFE_ * 4);
        al(&ch.d_hrep, 4 * FFE_);
        al(&ch.d_haux, (uint64_t)(FFE_ / 128) * 8 * 3 * 4);
        al(&ch.d_y, D_ * 4);
        al(&ch.d_flag, 4096);
        ck(aclrtMallocHost((void**)&ch.pin, UP_TOTAL), "MallocHost pin");
        ck(aclrtMallocHost((void**)&ch.y_pin, D_ * 4), "MallocHost y");
        ck(aclrtMallocHost((void**)&ch.f_pin, 512), "MallocHost flag");
        char p[512];
        snprintf(p, sizeof(p), "%s/npu_packed/chip%d.bin", dir, c);
        load_blob(c, p);
        fprintf(stderr, "ℹ️ NPU %d 权重加载完成 (%.1fGB)\n", c, LAYER_BYTES * N_MOE / 1e9);
    });
    for (auto& t : ths) t.join();
    G_npu_on = true;
}

// 入队一层的 kernel 链; gate=true 时层首挂门铃 (seq 为该层门铃号)
void enqueue_layer(int c, int gate_seq, int done_seq) {
    Chip& ch = G_chips[c];
    char* scr = (char*)ch.d_scr;
    ck(ACLRT_LAUNCH_KERNEL(k_qx8g)(8, ch.st, scr + UP_X, ch.d_xrep, ch.d_xaux, D_, ch.d_flag, gate_seq), "qx8g x");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu2)(8, ch.st, ch.d_w, scr + UP_TGU, ch.d_xrep, ch.d_xaux, ch.d_yall, 512, D_, ch.d_flag, 0, 0), "w8gu2");
    ck(ACLRT_LAUNCH_KERNEL(k_silu_qx8)(4, ch.st, ch.d_yall, scr + UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux), "silu_qx8");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8sp)(8, ch.st, ch.d_w, scr + UP_TDN, ch.d_hrep, ch.d_haux, ch.d_y, D_, FFE_, ch.d_flag, 0, done_seq), "w8sp");
}

// host 侧: 填上传 staging 并 h2d + 敲铃. slots[i] = NPU 专家槽位 (0..243, GPU 命中填 0 且 w=0), wv = 路由权重
void upload_ring(int c, int m, const int* slots, const float* wv, const float* x32, int gate_seq) {
    Chip& ch = G_chips[c];
    memcpy(ch.pin + UP_X, x32, D_ * 4);
    int64_t* tg = (int64_t*)(ch.pin + UP_TGU);
    int64_t* td = (int64_t*)(ch.pin + UP_TDN);
    for (int i = 0; i < TOPK_N; i++) {
        uint64_t base = (uint64_t)m * LAYER_BYTES + (uint64_t)slots[i] * EXP_BYTES;
        tg[i] = (int64_t)base;
        td[i] = (int64_t)(base + GU_BYTES);
    }
    memcpy(ch.pin + UP_WV, wv, 32);
    ck(aclrtMemcpy(ch.d_scr, UP_TOTAL, ch.pin, UP_TOTAL, ACL_MEMCPY_HOST_TO_DEVICE), "h2d scr");
    ck(aclrtMemcpy(ch.d_flag, 4, &gate_seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "ring");
}

bool poll_done(int c, int32_t seq) { // 8 个 block 槽全部 >= seq
    Chip& ch = G_chips[c];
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
const float* G_x32_sh = nullptr; // 指向 GPU k_route_top 直写的映射 pinned x32 (层奇偶双缓冲)
std::vector<std::thread> G_workers;

void worker_main(int c) {
    ck(aclrtSetCurrentContext(G_chips[c].ctx), "worker ctx");
    uint64_t seen = 0;
    while (!G_stop.load(std::memory_order_relaxed)) {
        uint64_t g = G_tok_gen.load(std::memory_order_acquire);
        if (g == seen) { std::this_thread::yield(); continue; }
        seen = g;
        Chip& ch = G_chips[c];
        int cnt = G_moe_cnt.load(std::memory_order_relaxed);
        int32_t base = ch.seq;
        for (int m = 0; m < cnt; m++) enqueue_layer(c, base + m + 1, base + m + 1); // 整 token 预下发
        ch.seq = base + cnt;
        for (int m = 0; m < cnt; m++) {
            while (G_pub.load(std::memory_order_acquire) < m) {} // 等 main 发布本层数据 (热自旋)
            upload_ring(c, m, G_slots_sh, G_wv_sh, G_x32_sh, base + m + 1);
            while (!poll_done(c, base + m + 1)) {}
            ck(aclrtMemcpy(ch.y_pin, D_ * 4, ch.d_y, D_ * 4, ACL_MEMCPY_DEVICE_TO_HOST), "worker d2h");
            G_collect.fetch_add(1, std::memory_order_release);
        }
    }
}

void start_workers() { for (int c = 0; c < NCHIP; c++) { G_workers.emplace_back(worker_main, c); G_workers.back().detach(); } } // detach: 进程退出时不触发 joinable terminate
void start_token(int moe_cnt) {
    G_moe_cnt.store(moe_cnt, std::memory_order_relaxed);
    G_pub.store(-1, std::memory_order_relaxed);
    G_collect.store(0, std::memory_order_relaxed);
    G_tok_gen.fetch_add(1, std::memory_order_release);
}
void publish(int m, const int* slots, const float* wv, const float* x32) {
    memcpy(G_slots_sh, slots, sizeof(G_slots_sh));
    memcpy(G_wv_sh, wv, sizeof(G_wv_sh));
    G_x32_sh = x32;
    G_pub.store(m, std::memory_order_release);
}
void wait_layer(int m) { while (G_collect.load(std::memory_order_acquire) < NCHIP * (m + 1)) {} }

} // namespace Npu
} // namespace

#endif
