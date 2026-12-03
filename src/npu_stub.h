#ifndef GLM_NPU_STUB_H
#define GLM_NPU_STUB_H
// GLM_NO_NPU 编译用的 Npu:: 空实现: 无 CANN 环境 (纯 GPU 测试机/移植) 下编译 libglm.so, 运行时等效 GLM_NPU=0 盘上流式
// 核心路径对 Npu:: 的调用都有 G_npu_on 守卫 (这里恒为 false), 不该被调到的接口直接报错退出
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace {
namespace Npu {
const int NCHIP = 8;
const int PF_T = 1024;
const uint64_t PF_META_B = 244 * 2 * 4 + (PF_T * 8 + 8) * 4 * 2 + 248 * 4; // 与 npu.h 公式一致 (P_meta_h 分配用)
struct Chip {
    uint16_t* pfy_pin = nullptr;
    float* y_pin = nullptr;
};
Chip G_chips[NCHIP];
bool G_npu_on = false;
double G_pf_t[8][4] = {};
int G_pf_tn = 0;
void die(const char* what) { fprintf(stderr, "❌ GLM_NO_NPU 编译版不支持 NPU 调用: %s\n", what); _Exit(1); }
void qx8_host(const float*, int, uint8_t*) { die("qx8_host"); }
void init(const char*) { die("init"); }
void start_workers() { die("start_workers"); }
void start_token(int) { die("start_token"); }
void workers_run(bool) {} // 请求结束时无条件调用, 必须是空操作
void publish(int, const int*, const float*, const uint8_t*) { die("publish"); }
void wait_layer(int) { die("wait_layer"); }
void pf_publish(int, int, const uint8_t*, const float*, const uint8_t*) { die("pf_publish"); }
uint64_t pf_published() { die("pf_published"); return 0; }
void pf_join_upto(uint64_t) { die("pf_join_upto"); }
} // namespace Npu
} // namespace
#endif
