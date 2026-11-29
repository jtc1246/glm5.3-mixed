// 4B 小拷贝延迟探针: ./probe <dev> <h2d|d2h> <rep>, 配合大流量负载测拥塞下的 doorbell 延迟
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}

double now_us() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1e6; }

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "用法: %s <dev> <h2d|d2h> <rep>\n", argv[0]); return 1; }
    int dev = atoi(argv[1]);
    bool h2d = strcmp(argv[2], "h2d") == 0;
    int rep = atoi(argv[3]);
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(dev), "SetDevice");
    void* db = nullptr;
    void* hb = nullptr;
    ck(aclrtMalloc(&db, 4096, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc");
    ck(aclrtMallocHost(&hb, 4096), "MallocHost");
    std::vector<double> lat(rep);
    for (int i = 0; i < 50; i++) { // 预热
        if (h2d) ck(aclrtMemcpy(db, 4, hb, 4, ACL_MEMCPY_HOST_TO_DEVICE), "h2d");
        else ck(aclrtMemcpy(hb, 4, db, 4, ACL_MEMCPY_DEVICE_TO_HOST), "d2h");
    }
    for (int i = 0; i < rep; i++) {
        double t0 = now_us();
        if (h2d) ck(aclrtMemcpy(db, 4, hb, 4, ACL_MEMCPY_HOST_TO_DEVICE), "h2d");
        else ck(aclrtMemcpy(hb, 4, db, 4, ACL_MEMCPY_DEVICE_TO_HOST), "d2h");
        lat[i] = now_us() - t0;
    }
    std::sort(lat.begin(), lat.end());
    fprintf(stderr, "ℹ️ dev%d %s 4B x%d: p50 %.1fµs p90 %.1f p99 %.1f max %.1f\n", dev, argv[2], rep, lat[rep / 2], lat[rep * 9 / 10], lat[rep * 99 / 100], lat[rep - 1]);
    return 0;
}
