// NPU gemm/链路变体微基准 (单芯, 合成数据不加载真实权重): 对比 w8gu(NI=4) vs w8gu2(NI=16) vs 顺序理想 w8d, 及新旧整链时延
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "aclrtlaunch_k_qx8g.h"
#include "aclrtlaunch_k_qx8.h"
#include "aclrtlaunch_k_silu_w.h"
#include "aclrtlaunch_k_silu_qx8.h"
#include "aclrtlaunch_k_gemm_w8gu.h"
#include "aclrtlaunch_k_gemm_w8gu2.h"
#include "aclrtlaunch_k_gemm_w8sp.h"
#include "aclrtlaunch_k_gemm_w8d.h"

const int D = 6144, FFE = 2048;
const uint64_t GU_BYTES = 1720320, DN_BYTES = 860160, EXP_BYTES = GU_BYTES + DN_BYTES;
const uint64_t POOL = 2ull << 30;
const int NOFF = 32; // 轮换基址组数, 工作集 >> 16MB 片上缓存
const int UP_X = 0, UP_TGU = D * 4, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_TOTAL = UP_WV + 32;

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtContext ctx;
    ck(aclrtCreateContext(&ctx, 0), "ctx");
    aclrtStream st, st_up;
    ck(aclrtCreateStreamWithConfig(&st, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "st");
    ck(aclrtCreateStreamWithConfig(&st_up, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "st_up");
    void* d_w = nullptr;
    ck(aclrtMalloc(&d_w, POOL, ACL_MEM_MALLOC_HUGE_FIRST), "malloc pool");
    { // 2GB 伪随机填充 (64MB 块平铺)
        const uint64_t CH = 64 << 20;
        void* hb = nullptr;
        ck(aclrtMallocHost(&hb, CH), "hb");
        uint64_t s = 12345;
        uint64_t* p = (uint64_t*)hb;
        for (uint64_t i = 0; i < CH / 8; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; p[i] = s; }
        for (uint64_t off = 0; off < POOL; off += CH) ck(aclrtMemcpy((char*)d_w + off, CH, hb, CH, ACL_MEMCPY_HOST_TO_DEVICE), "fill");
        aclrtFreeHost(hb);
    }
    void *d_x, *d_xrep, *d_xaux, *d_yall, *d_hall, *d_hrep, *d_haux, *d_y, *d_flag, *d_scr, *d_tbl;
    auto al = [&](void** p, size_t n) { ck(aclrtMalloc(p, n, ACL_MEM_MALLOC_HUGE_FIRST), "malloc"); ck(aclrtMemset(*p, n, 0, n), "memset"); };
    al(&d_x, D * 4);
    al(&d_xrep, 4 * D);
    al(&d_xaux, (D / 128) * 8 * 3 * 4);
    al(&d_yall, 8 * 512 * 4);
    al(&d_hall, FFE * 4);
    al(&d_hrep, 4 * FFE);
    al(&d_haux, (FFE / 128) * 8 * 3 * 4);
    al(&d_y, D * 4);
    al(&d_flag, 4096);
    al(&d_scr, UP_TOTAL);
    al(&d_tbl, NOFF * 128);
    int64_t htbl[NOFF][16]; // 每组: [0..8) gu 基址, [8..16) down 基址
    const uint64_t NSLOT = POOL / EXP_BYTES - 1;
    for (int g = 0; g < NOFF; g++) for (int i = 0; i < 8; i++) {
        uint64_t base = ((uint64_t)(g * 8 + i) * 7919 % NSLOT) * EXP_BYTES;
        htbl[g][i] = (int64_t)base;
        htbl[g][8 + i] = (int64_t)(base + GU_BYTES);
    }
    ck(aclrtMemcpy(d_tbl, NOFF * 128, htbl, NOFF * 128, ACL_MEMCPY_HOST_TO_DEVICE), "tbl");
    { // x / h / yall / wv 随机初始化并生成合法 xrep/xaux/hrep/haux
        float hx[D];
        for (int i = 0; i < D; i++) hx[i] = 0.05f * sinf(i * 0.73f + 1.0f);
        ck(aclrtMemcpy(d_x, D * 4, hx, D * 4, ACL_MEMCPY_HOST_TO_DEVICE), "x");
        float hh[FFE];
        for (int i = 0; i < FFE; i++) hh[i] = 0.3f * sinf(i * 1.17f);
        ck(aclrtMemcpy(d_hall, FFE * 4, hh, FFE * 4, ACL_MEMCPY_HOST_TO_DEVICE), "h");
        float hy[8 * 512];
        for (int i = 0; i < 8 * 512; i++) hy[i] = 0.5f * sinf(i * 0.31f);
        ck(aclrtMemcpy(d_yall, 8 * 512 * 4, hy, 8 * 512 * 4, ACL_MEMCPY_HOST_TO_DEVICE), "yall");
        float hwv[8] = {0.3f, 0.5f, 0.2f, 0.6f, 1.1f, 0.7f, 0.4f, 0.9f};
        ck(aclrtMemcpy((char*)d_scr + UP_WV, 32, hwv, 32, ACL_MEMCPY_HOST_TO_DEVICE), "wv");
        ck(ACLRT_LAUNCH_KERNEL(k_qx8g)(8, st, d_x, d_xrep, d_xaux, D, d_flag, 0), "init qx8g");
        ck(ACLRT_LAUNCH_KERNEL(k_qx8)(8, st, d_hall, d_hrep, d_haux, FFE), "init qx8");
        ck(aclrtSynchronizeStream(st), "init sync");
    }
    auto bench = [&](const char* name, double mb, int iters, auto&& fn) {
        for (int i = 0; i < 5; i++) fn(i);
        ck(aclrtSynchronizeStream(st), "warm");
        double t0 = now_s();
        for (int i = 0; i < iters; i++) fn(i);
        ck(aclrtSynchronizeStream(st), "sync");
        double dt = (now_s() - t0) / iters;
        fprintf(stderr, "ℹ️ %-28s %8.1f µs  %7.1f GB/s\n", name, dt * 1e6, mb ? mb / dt / 1e3 : 0.0);
    };
    bench("w8gu 当前(NI=4, 表)", 13.76, 50, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu)(8, st, d_w, (char*)d_tbl + (i % NOFF) * 128, d_xrep, d_xaux, d_yall, 512, D, d_flag, 0, 0), "gu");
    });
    bench("w8gu2 每核一专家(NI=16, 表)", 13.76, 50, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu2)(8, st, d_w, (char*)d_tbl + (i % NOFF) * 128, d_xrep, d_xaux, d_yall, 512, D, d_flag, 0, 0), "gu2");
    });
    bench("w8d n4096 k6144(顺序参照)", 13.76, 50, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8d)(8, st, (char*)d_w + htbl[i % NOFF][0], d_xrep, d_xaux, d_y, 4096, D, d_flag, 0, 0), "w8d gu");
    });
    bench("w8sp 当前(NI=16, 表)", 6.88, 50, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8sp)(8, st, d_w, (char*)d_tbl + (i % NOFF) * 128 + 64, d_hrep, d_haux, d_y, D, FFE, d_flag, 0, 0), "sp");
    });
    bench("w8d n6144 k2048(顺序参照)", 6.88, 50, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8d)(8, st, (char*)d_w + htbl[i % NOFF][8], d_hrep, d_haux, d_y, D, FFE, d_flag, 0, 0), "w8d dn");
    });
    bench("qx8g x(k=6144)", 0, 200, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_qx8g)(8, st, d_x, d_xrep, d_xaux, D, d_flag, 0), "qx8g");
    });
    bench("silu_w + qx8h 旧两连", 0, 200, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_silu_w)(1, st, d_yall, (char*)d_scr + UP_WV, d_hall), "silu");
        ck(ACLRT_LAUNCH_KERNEL(k_qx8)(8, st, d_hall, d_hrep, d_haux, FFE), "qx8");
    });
    bench("silu_qx8 融合", 0, 200, [&](int i) {
        ck(ACLRT_LAUNCH_KERNEL(k_silu_qx8)(4, st, d_yall, (char*)d_scr + UP_WV, d_hall, d_hrep, d_haux), "sq");
    });
    // 整链对比: ring 到 host 拿到 y+done 的时延 (kernel 预入队在计时外, 同生产)
    uint8_t* pin = nullptr;
    float* y_pin = nullptr;
    int32_t* f_pin = nullptr;
    int32_t* ring_pin = nullptr;
    ck(aclrtMallocHost((void**)&pin, UP_TOTAL), "pin");
    ck(aclrtMallocHost((void**)&y_pin, D * 4), "y_pin");
    ck(aclrtMallocHost((void**)&f_pin, 512), "f_pin");
    ck(aclrtMallocHost((void**)&ring_pin, 64), "ring_pin");
    memset(f_pin, 0, 512);
    ck(aclrtMemset(d_flag, 4096, 0, 4096), "flag0");
    float hx2[D];
    for (int i = 0; i < D; i++) hx2[i] = 0.05f * sinf(i * 0.73f + 1.0f);
    memcpy(pin + UP_X, hx2, D * 4);
    float hwv2[8] = {0.3f, 0.5f, 0.2f, 0.6f, 1.1f, 0.7f, 0.4f, 0.9f};
    memcpy(pin + UP_WV, hwv2, 32);
    int32_t seq = 0;
    char* scr = (char*)d_scr;
    auto chain = [&](const char* name, int iters, bool v2k, bool async_up, bool stream_d2h) {
        double acc = 0;
        for (int it = -10; it < iters; it++) {
            seq++;
            ck(ACLRT_LAUNCH_KERNEL(k_qx8g)(8, st, scr + UP_X, d_xrep, d_xaux, D, d_flag, seq), "c qx8g");
            if (v2k) { // 新 kernel 组: gu2 + 融合 silu_qx8
                ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu2)(8, st, d_w, scr + UP_TGU, d_xrep, d_xaux, d_yall, 512, D, d_flag, 0, 0), "c gu2");
                ck(ACLRT_LAUNCH_KERNEL(k_silu_qx8)(4, st, d_yall, scr + UP_WV, d_hall, d_hrep, d_haux), "c sq");
            } else {
                ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8gu)(8, st, d_w, scr + UP_TGU, d_xrep, d_xaux, d_yall, 512, D, d_flag, 0, 0), "c gu");
                ck(ACLRT_LAUNCH_KERNEL(k_silu_w)(1, st, d_yall, scr + UP_WV, d_hall), "c silu");
                ck(ACLRT_LAUNCH_KERNEL(k_qx8)(8, st, d_hall, d_hrep, d_haux, FFE), "c qx8");
            }
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w8sp)(8, st, d_w, scr + UP_TDN, d_hrep, d_haux, d_y, D, FFE, d_flag, 0, seq), "c sp");
            if (stream_d2h) { // 流尾 d2h y + flags, host 轮询纯内存
                ck(aclrtMemcpyAsync(y_pin, D * 4, d_y, D * 4, ACL_MEMCPY_DEVICE_TO_HOST, st), "c d2h y");
                ck(aclrtMemcpyAsync(f_pin, 512, (char*)d_flag + 64, 512, ACL_MEMCPY_DEVICE_TO_HOST, st), "c d2h f");
            }
            int g = (seq % NOFF + NOFF) % NOFF;
            memcpy(pin + UP_TGU, htbl[g], 64);
            memcpy(pin + UP_TDN, (char*)htbl[g] + 64, 64);
            double t0 = now_s();
            if (async_up) {
                ck(aclrtMemcpyAsync(d_scr, UP_TOTAL, pin, UP_TOTAL, ACL_MEMCPY_HOST_TO_DEVICE, st_up), "c h2d scr");
                *ring_pin = seq;
                ck(aclrtMemcpyAsync(d_flag, 4, ring_pin, 4, ACL_MEMCPY_HOST_TO_DEVICE, st_up), "c ring");
            } else {
                ck(aclrtMemcpy(d_scr, UP_TOTAL, pin, UP_TOTAL, ACL_MEMCPY_HOST_TO_DEVICE), "c h2d scr");
                ck(aclrtMemcpy(d_flag, 4, &seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "c ring");
            }
            if (stream_d2h) {
                while (true) {
                    volatile int32_t* f = f_pin;
                    bool done = true;
                    for (int b = 0; b < 8; b++) if (f[b * 16] < seq) { done = false; break; }
                    if (done) break;
                    if (now_s() - t0 > 5) { fprintf(stderr, "❌ 新链 poll 超时 seq=%d flags=[%d %d %d %d %d %d %d %d]\n", seq, f[0], f[16], f[32], f[48], f[64], f[80], f[96], f[112]); _Exit(1); }
                }
            } else {
                while (true) {
                    ck(aclrtMemcpy(f_pin, 512, (char*)d_flag + 64, 512, ACL_MEMCPY_DEVICE_TO_HOST), "c poll");
                    bool done = true;
                    for (int b = 0; b < 8; b++) if (f_pin[b * 16] < seq) { done = false; break; }
                    if (done) break;
                }
                ck(aclrtMemcpy(y_pin, D * 4, d_y, D * 4, ACL_MEMCPY_DEVICE_TO_HOST), "c y");
            }
            if (it >= 0) acc += now_s() - t0;
        }
        fprintf(stderr, "ℹ️ %-34s %8.1f µs\n", name, acc / iters * 1e6);
    };
    chain("整链 旧kernel+同步上传+同步poll", 100, false, false, false);
    chain("整链 新kernel+同步上传+同步poll", 100, true, false, false);
    chain("整链 新kernel+异步上传+同步poll", 100, true, true, false);
    chain("整链 新kernel+同步上传+流尾d2h", 100, true, false, true);
    chain("整链 新kernel+异步上传+流尾d2h", 100, true, true, true);
    return 0;
}
