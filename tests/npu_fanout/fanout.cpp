// 8 芯并发 4B memcpy 微基准: 驱动是否串行化多线程小拷贝 (决定 doorbell 扇出单价)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}

const int N_DEV = 8;
void* G_dev[N_DEV];
void* G_host[N_DEV];
aclrtContext G_ctx[N_DEV];
double now_us() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1e6; }

void copy4(int d, bool h2d) {
    if (h2d) ck(aclrtMemcpy(G_dev[d], 4, G_host[d], 4, ACL_MEMCPY_HOST_TO_DEVICE), "h2d");
    else ck(aclrtMemcpy(G_host[d], 4, G_dev[d], 4, ACL_MEMCPY_DEVICE_TO_HOST), "d2h");
}

void bench_sustained(int n, bool h2d, int rep) { // n 线程各自循环, 看平均单次延迟
    std::vector<std::thread> ths;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<double> per(n);
    for (int i = 0; i < n; i++) ths.emplace_back([&, i] {
        ck(aclrtSetCurrentContext(G_ctx[i]), "ctx");
        copy4(i, h2d); // 预热
        ready++;
        while (!go.load(std::memory_order_acquire)) {}
        double t0 = now_us();
        for (int r = 0; r < rep; r++) copy4(i, h2d);
        per[i] = (now_us() - t0) / rep;
    });
    while (ready.load() != n) {}
    double t0 = now_us();
    go = true;
    for (auto& t : ths) t.join();
    double wall = (now_us() - t0) / rep;
    double mx = 0;
    for (double v : per) mx = v > mx ? v : mx;
    fprintf(stderr, "ℹ️ 持续 %s x%d 芯: 单线程视角 %.2fµs/次 (墙钟 %.2f), 合计 %.0f 万次/s\n", h2d ? "h2d" : "d2h", n, mx, wall, n / mx * 100);
}

void bench_cycle(int n, int mode, int rep) { // mode 0=仅h2d扇出, 1=仅d2h收齐, 2=h2d+d2h往返
    std::vector<std::thread> ths;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    for (int i = 0; i < n; i++) ths.emplace_back([&, i] {
        ck(aclrtSetCurrentContext(G_ctx[i]), "ctx");
        uint64_t my = 0;
        while (true) {
            while (gen.load(std::memory_order_acquire) == my) { if (stop.load(std::memory_order_relaxed)) return; }
            my = gen.load(std::memory_order_relaxed);
            if (mode != 1) copy4(i, true);
            if (mode != 0) copy4(i, false);
            done.fetch_add(1, std::memory_order_release);
        }
    });
    for (int w = 0; w < 50; w++) { done = 0; gen++; while (done.load(std::memory_order_acquire) != n) {} } // 预热
    double t0 = now_us();
    for (int r = 0; r < rep; r++) {
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) != n) {}
    }
    double per = (now_us() - t0) / rep;
    stop = true;
    gen++;
    for (auto& t : ths) t.join();
    const char* mn = mode == 0 ? "扇出h2d" : (mode == 1 ? "收齐d2h" : "h2d+d2h往返");
    fprintf(stderr, "ℹ️ 周期 %s x%d 芯: %.2f µs/周期\n", mn, n, per);
}

int main() {
    ck(aclInit(nullptr), "aclInit");
    for (int d = 0; d < N_DEV; d++) {
        ck(aclrtSetDevice(d), "SetDevice");
        ck(aclrtCreateContext(&G_ctx[d], d), "CreateContext");
        ck(aclrtMalloc(&G_dev[d], 4096, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc");
        ck(aclrtMallocHost(&G_host[d], 4096), "MallocHost");
    }
    fprintf(stderr, "✅ 8 芯初始化完成\n");
    for (bool h2d : {true, false})
        for (int n : {1, 2, 4, 8}) bench_sustained(n, h2d, 3000);
    for (int mode : {0, 1, 2})
        for (int n : {1, 2, 4, 8}) bench_cycle(n, mode, 2000);
    fprintf(stderr, "✅ fanout 基准完成\n");
    return 0;
}
