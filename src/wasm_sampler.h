#ifndef GLM_WASM_SAMPLER_H
#define GLM_WASM_SAMPLER_H

// 自定义采样: 请求带来的 wasm (用户 C++ 代码由 server 编译, 接口见 wasm_sampler/prelude.h) 在 WAMR 解释器里执行, 每个请求一个新实例
// 实例的生命周期: 加载 -> _initialize (全局构造) -> sampler_init(is_thinking, custom_data, len) 一次 -> 每步 sample(fp16 logits) 一次; 下一个请求前卸载
// 与 qwen_cuda/wasm_sampler.h 的差异: 本 so 是 glibc 编译且单序列, 生成线程 (gen_loop) 是本 so 自己的 std::thread, WAMR 全部调用直接在生成线程执行, 不需要 musl worker/futex
// 超时是真实墙钟: 看门狗线程到点 wasm_runtime_terminate (需要 WAMR_BUILD_THREAD_MGR, 解释器在分支/调用处停下), 初始化 (全局构造到 sampler_init 返回) 5s, 每次 sample 0.5s;
// 不用指令计数 (上限是 int, ~21 亿条 ≈ 2s, 放不下 5s); 直线型代码不经过分支检查点, 但函数体大小被 1MB 源码上限约束, 长时间执行必然有循环
// 第一次加载模块时才初始化 WAMR 和看门狗线程, 不用自定义采样就不占任何资源; 编译时没有 WAMR (GLM_WAMR 未定义) 时接口照常存在, 加载直接报错
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef GLM_WAMR
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <immintrin.h>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include "wasm_export.h"
#endif

namespace {

namespace WasmSampler {

const int VOCAB = 154880;

#ifdef GLM_WAMR

const uint32_t WASM_STACK = 1 << 20; // 实例的 wasm 栈 (WAMR exec env)
const uint32_t POOL_BYTES = 1u << 30; // WAMR 内部分配的内存池, mmap 后按需占用物理内存
const int INIT_TIMEOUT_MS = 5000; // 初始化 (全局构造到 sampler_init 返回的全部 wasm 调用) 墙钟上限
const int SAMPLE_TIMEOUT_MS = 500; // 每次 sample 的墙钟上限

int G_ready = 0; // 0 未初始化, 1 可用, 2 初始化失败 (只在生成线程用, 无并发)
char G_err[512] = {};
uint8_t* G_buf = nullptr; // wasm 字节副本 (WAMR 要求模块存续期间 buffer 一直有效)
size_t G_buf_cap = 0;
wasm_module_t G_mod = nullptr;
wasm_module_inst_t G_inst = nullptr;
wasm_exec_env_t G_env = nullptr;
wasm_function_inst_t G_f_sample = nullptr;
uint64_t G_a_logits = 0; // logits 缓冲在线性内存里的偏移 (memory.grow 后 native 地址可能变, 每次重新换算)

namespace WasmSamplerInternal {

// 看门狗: 每次 wasm 调用 (初始化按整体) 前 arm, 返回后 disarm; 到点 wasm_runtime_terminate 中断执行, 已超时的调用即使赶在边界返回也按超时算
std::mutex G_wd_mu;
std::condition_variable G_wd_cv;
wasm_module_inst_t G_wd_inst = nullptr; // 非空 = 计时中
std::chrono::steady_clock::time_point G_wd_ddl;
bool G_wd_fired = false;

void wd_loop() {
    std::unique_lock<std::mutex> lk(G_wd_mu);
    for (;;) {
        G_wd_cv.wait(lk, [] { return G_wd_inst != nullptr; });
        if (G_wd_cv.wait_until(lk, G_wd_ddl, [] { return G_wd_inst == nullptr; })) continue; // 调用按时返回, 已解除
        wasm_runtime_terminate(G_wd_inst); // 超时: 解释器在下一个分支/调用处以 "terminated by user" 停下
        G_wd_fired = true;
        G_wd_inst = nullptr;
    }
}

void wd_arm(int ms) {
    std::lock_guard<std::mutex> lk(G_wd_mu);
    G_wd_inst = G_inst;
    G_wd_fired = false;
    G_wd_ddl = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    G_wd_cv.notify_all();
}

bool wd_disarm() { // 返回是否已超时
    std::lock_guard<std::mutex> lk(G_wd_mu);
    G_wd_inst = nullptr;
    G_wd_cv.notify_all();
    return G_wd_fired;
}

void to_fp16(const float* src, uint16_t* dst, int n) { // n 是 8 的倍数; 就近舍入 (RNE); 本 so 编译自带 -mf16c
    for (int i = 0; i < n; i += 8) _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
}

bool start() { // 第一次加载时: 初始化 WAMR + 看门狗线程
    if (G_ready) return G_ready == 1;
    RuntimeInitArgs args;
    memset(&args, 0, sizeof(args));
    void* pool = mmap(nullptr, POOL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    args.mem_alloc_type = Alloc_With_Pool;
    args.mem_alloc_option.pool.heap_buf = pool;
    args.mem_alloc_option.pool.heap_size = POOL_BYTES;
    args.running_mode = Mode_Interp;
    bool ok = pool != MAP_FAILED && wasm_runtime_full_init(&args);
    if (ok) {
        wasm_runtime_set_log_level(WASM_LOG_LEVEL_ERROR);
        std::thread(wd_loop).detach();
        fprintf(stderr, "✅ wasm 自定义采样运行时 (WAMR) 已启动 (超时: 初始化 %dms, sample %dms)\n", INIT_TIMEOUT_MS, SAMPLE_TIMEOUT_MS);
    } else fprintf(stderr, "❌ WAMR 初始化失败, 自定义采样不可用\n");
    G_ready = ok ? 1 : 2;
    return ok;
}

void unload_impl() {
    if (G_env) wasm_runtime_destroy_exec_env(G_env);
    if (G_inst) wasm_runtime_deinstantiate(G_inst);
    if (G_mod) wasm_runtime_unload(G_mod);
    G_env = nullptr, G_inst = nullptr, G_mod = nullptr, G_f_sample = nullptr;
}

bool call(wasm_function_inst_t f, int n_args, wasm_val_t* args, wasm_val_t* res, const char* what) { // 结果最多 1 个 (res 为空表示没有返回值)
    if (wasm_runtime_call_wasm_a(G_env, f, res ? 1 : 0, res, n_args, args)) return true;
    const char* e = wasm_runtime_get_exception(G_inst);
    snprintf(G_err, sizeof(G_err), "%s 执行出错: %s", what, e ? e : "未知错误");
    wasm_runtime_clear_exception(G_inst);
    return false;
}

wasm_function_inst_t func(const char* name) {
    wasm_function_inst_t f = wasm_runtime_lookup_function(G_inst, name);
    if (!f) snprintf(G_err, sizeof(G_err), "模块缺少导出函数 %s", name);
    return f;
}

bool check_addr(uint64_t a, uint64_t bytes, const char* what) { // 整个缓冲区都要在线性内存内
    if (wasm_runtime_validate_app_addr(G_inst, a, bytes)) return true;
    wasm_runtime_clear_exception(G_inst);
    snprintf(G_err, sizeof(G_err), "%s 的地址 %llu (%llu 字节) 不在线性内存内", what, (unsigned long long)a, (unsigned long long)bytes);
    return false;
}

bool load_impl(const uint8_t* wasm, uint32_t n, const uint8_t* cdata, uint64_t n_cdata, bool thinking) {
    unload_impl();
    if (G_buf_cap < n) {
        free(G_buf);
        G_buf = (uint8_t*)malloc(n);
        G_buf_cap = G_buf ? n : 0;
        if (!G_buf) {
            snprintf(G_err, sizeof(G_err), "分配 %u 字节失败", n);
            return false;
        }
    }
    memcpy(G_buf, wasm, n);
    G_mod = wasm_runtime_load(G_buf, n, G_err, sizeof(G_err));
    if (!G_mod) return false;
    int n_imp = wasm_runtime_get_import_count(G_mod);
    if (n_imp) {
        wasm_import_t imp;
        wasm_runtime_get_import_type(G_mod, 0, &imp);
        snprintf(G_err, sizeof(G_err), "模块有 %d 个导入 (第一个 %s.%s), 不允许调用任何外部函数", n_imp, imp.module_name, imp.name);
        return false;
    }
    G_inst = wasm_runtime_instantiate(G_mod, WASM_STACK, 0, G_err, sizeof(G_err));
    if (!G_inst) return false;
    G_env = wasm_runtime_create_exec_env(G_inst, WASM_STACK);
    if (!G_env) {
        snprintf(G_err, sizeof(G_err), "创建 exec env 失败");
        return false;
    }
    if (n_cdata > 0x7fffffff) {
        snprintf(G_err, sizeof(G_err), "custom_data %llu 字节, 超过 wasm32 能放下的大小", (unsigned long long)n_cdata);
        return false;
    }
    wasm_val_t r[1], a[3];
    uint32_t a_data = 0;
    wd_arm(INIT_TIMEOUT_MS); // 从全局构造到 sampler_init 返回整体限时
    wasm_function_inst_t f_start = wasm_runtime_lookup_function(G_inst, "_initialize"); // reactor 模块: 全局构造函数
    wasm_function_inst_t f_ptr = nullptr, f_alloc = nullptr, f_init = nullptr;
    bool ok = !f_start || call(f_start, 0, nullptr, nullptr, "全局构造 (_initialize)");
    if (ok) {
        f_ptr = func("gs_logits_ptr"), f_alloc = func("gs_alloc"), f_init = func("gs_init");
        G_f_sample = func("gs_sample");
        ok = f_ptr && f_alloc && f_init && G_f_sample;
    }
    if (ok && (ok = call(f_ptr, 0, nullptr, r, "gs_logits_ptr"))) {
        G_a_logits = (uint32_t)r[0].of.i32;
        ok = check_addr(G_a_logits, (uint64_t)VOCAB * 2, "logits 缓冲");
    }
    if (ok && n_cdata) {
        a[0].kind = WASM_I32, a[0].of.i32 = (int32_t)n_cdata;
        if ((ok = call(f_alloc, 1, a, r, "gs_alloc"))) {
            a_data = (uint32_t)r[0].of.i32;
            if (!a_data) {
                snprintf(G_err, sizeof(G_err), "线性内存放不下 custom_data (%llu 字节)", (unsigned long long)n_cdata);
                ok = false;
            }
        }
        if (ok && (ok = check_addr(a_data, n_cdata, "custom_data"))) memcpy(wasm_runtime_addr_app_to_native(G_inst, a_data), cdata, n_cdata);
    }
    if (ok) {
        a[0].kind = WASM_I32, a[0].of.i32 = thinking;
        a[1].kind = WASM_I32, a[1].of.i32 = (int32_t)a_data; // 没有 custom_data 时为 0 (nullptr)
        a[2].kind = WASM_I64, a[2].of.i64 = (int64_t)n_cdata;
        ok = call(f_init, 3, a, nullptr, "sampler_init");
    }
    if (wd_disarm()) {
        snprintf(G_err, sizeof(G_err), "初始化超时 (全局构造 + sampler_init 合计超过 %gs)", INIT_TIMEOUT_MS / 1000.0);
        ok = false;
    }
    return ok;
}

} // namespace WasmSamplerInternal

bool load(const uint8_t* wasm, uint32_t n, const uint8_t* cdata, uint64_t n_cdata, bool thinking) { // 新实例 + sampler_init; 失败时 error() 是原因
    if (!WasmSamplerInternal::start()) {
        snprintf(G_err, sizeof(G_err), "wasm 运行时不可用 (WAMR 初始化失败)");
        return false;
    }
    bool ok = WasmSamplerInternal::load_impl(wasm, n, cdata, n_cdata, thinking);
    if (!ok) WasmSamplerInternal::unload_impl();
    return ok;
}

bool sample(const float* logits, int& tok) { // tok: sample 的返回值 (未检查是否合法); 失败时 error() 是原因
    using namespace WasmSamplerInternal;
    if (!G_f_sample) {
        snprintf(G_err, sizeof(G_err), "没有加载采样模块");
        return false;
    }
    if (!check_addr(G_a_logits, (uint64_t)VOCAB * 2, "logits 缓冲")) return false;
    to_fp16(logits, (uint16_t*)wasm_runtime_addr_app_to_native(G_inst, G_a_logits), VOCAB); // 用户代码可能 memory.grow, 每次重新换算地址
    wasm_val_t r[1];
    wd_arm(SAMPLE_TIMEOUT_MS);
    bool ok = call(G_f_sample, 0, nullptr, r, "sample");
    if (wd_disarm()) {
        snprintf(G_err, sizeof(G_err), "sample 超时 (超过 %gs)", SAMPLE_TIMEOUT_MS / 1000.0);
        return false;
    }
    if (!ok) return false;
    tok = r[0].of.i32;
    return true;
}

void unload() {
    if (G_ready == 1) WasmSamplerInternal::unload_impl();
}

const char* error() { return G_err; }

#else // 编译时没有 WAMR: 接口照常存在, 只有真正加载时报错

char G_err[128];

bool load(const uint8_t*, uint32_t, const uint8_t*, uint64_t, bool) {
    snprintf(G_err, sizeof(G_err), "本 so 编译时没有 WAMR (未设置 WAMR_DIR), 不支持自定义采样");
    return false;
}
bool sample(const float*, int& tok) {
    tok = -1;
    snprintf(G_err, sizeof(G_err), "本 so 编译时没有 WAMR, 不支持自定义采样");
    return false;
}
void unload() {}
const char* error() { return G_err; }

#endif

} // namespace WasmSampler

} // namespace

#endif
