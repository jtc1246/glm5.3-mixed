#ifndef GLM_NPU_NET_H
#define GLM_NPU_NET_H
// GLM_NPU_NET 编译: Npu:: 接口的 TCP 远程实现, 后端为 tests/npu_server.cpp (真 NPU 机器上运行)
// 地址用环境变量 GLM_NPU_ADDR (默认 127.0.0.1:9377, 远程时建议 ssh -R 隧道映射到本地端口)
// 协议 (单连接, 请求按序同步响应): cmd0 start_token{moe_cnt}; cmd1 decode 层 {m, slots[8], wv[8], x f32[6144]} -> y f32[6144] (服务端已按引擎相同顺序归约 8 芯);
// cmd2 pf 批 {m, T, xu8[T*6144], aux[T*48]f32, meta[PF_META_B]} -> {T, 8 芯 pfy f16 各 [T*6144]}; cmd3 workers_run(false), 无响应
// 一致性: y 放 chip0.y_pin, 其余 7 芯指向全零页, 引擎的 8 芯 AVX 求和 = y+0*7 逐位不变; pf 回传 8 芯原样 f16, 引擎归约路径不变
// 限制: pf 仅支持单 chunk 串行 (在飞 <=2 批且 T 小, socket 缓冲吸收, 无死锁风险); 本项目测试场景 (短 prompt / KV 导入后小尾巴) 均满足
#include <arpa/inet.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
namespace {
namespace Npu {
const int NCHIP = 8;
const int PF_T = 1024;
const uint64_t PF_META_B = 244 * 2 * 4 + (PF_T * 8 + 8) * 4 * 2 + 248 * 4; // 与 npu.h 公式一致
struct Chip {
    uint16_t* pfy_pin = nullptr;
    float* y_pin = nullptr;
};
Chip G_chips[NCHIP];
bool G_npu_on = false; // init 成功后置 true
double G_pf_t[8][4] = {};
int G_pf_tn = 0;
int G_net_fd = -1;
float G_net_x[6144]; // qx8_host 暂存的本层 x (publish 时发出, 量化在服务端做以与全本地逐位一致)
int G_net_recv_m = -1; // decode 已收到 y 的最大层号
uint64_t G_net_pf_sent = 0, G_net_pf_done = 0;
alignas(64) float G_net_zero[6144] = {}; // 芯 1-7 的 y 零页
void net_die(const char* what) { fprintf(stderr, "❌ NPU 网络后端 %s 失败\n", what); _Exit(1); }
void net_send(const void* p, uint64_t n) {
    for (uint64_t got = 0; got < n;) {
        ssize_t r = send(G_net_fd, (const char*)p + got, n - got, 0);
        if (r <= 0) net_die("send");
        got += r;
    }
}
void net_recv(void* p, uint64_t n) {
    for (uint64_t got = 0; got < n;) {
        ssize_t r = recv(G_net_fd, (char*)p + got, n - got, 0);
        if (r <= 0) net_die("recv");
        got += r;
    }
}
void init(const char*) {
    const char* addr = getenv("GLM_NPU_ADDR");
    char host[256] = "127.0.0.1";
    int port = 9377;
    if (addr) { // host:port
        const char* c = strchr(addr, ':');
        if (!c || c - addr >= (long)sizeof(host)) net_die("GLM_NPU_ADDR 格式");
        memcpy(host, addr, c - addr);
        host[c - addr] = 0;
        port = atoi(c + 1);
    }
    G_net_fd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1, buf = 16 << 20;
    setsockopt(G_net_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(G_net_fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    setsockopt(G_net_fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) net_die("地址解析");
    if (connect(G_net_fd, (sockaddr*)&sa, sizeof(sa)) != 0) net_die("connect");
    G_chips[0].y_pin = (float*)malloc(6144 * 4);
    for (int c = 1; c < NCHIP; c++) G_chips[c].y_pin = G_net_zero;
    for (int c = 0; c < NCHIP; c++) G_chips[c].pfy_pin = (uint16_t*)malloc((uint64_t)PF_T * 6144 * 2);
    G_npu_on = true;
    fprintf(stderr, "ℹ️ NPU 网络后端已连接 %s:%d\n", host, port);
}
void start_workers() {}
void workers_run(bool on) {
    if (on || G_net_fd < 0) return;
    uint32_t cmd = 3;
    net_send(&cmd, 4);
}
void start_token(int moe_cnt) {
    uint32_t cmd = 0;
    net_send(&cmd, 4);
    net_send(&moe_cnt, 4);
    G_net_recv_m = -1;
}
void qx8_host(const float* x, int k, uint8_t*) { memcpy(G_net_x, x, (uint64_t)k * 4); } // 量化在服务端, 这里只暂存 x
void publish(int m, const int* slots, const float* wv, const uint8_t*) {
    uint32_t cmd = 1;
    net_send(&cmd, 4);
    net_send(&m, 4);
    net_send(slots, 8 * 4);
    net_send(wv, 8 * 4);
    net_send(G_net_x, 6144 * 4);
}
void wait_layer(int m) {
    while (G_net_recv_m < m) {
        net_recv(G_chips[0].y_pin, 6144 * 4);
        G_net_recv_m++;
    }
}
void pf_publish(int m, int T, const uint8_t* xu8, const float* aux, const uint8_t* meta) {
    uint32_t cmd = 2;
    net_send(&cmd, 4);
    net_send(&m, 4);
    net_send(&T, 4);
    net_send(xu8, (uint64_t)T * 6144);
    net_send(aux, (uint64_t)T * 48 * 4);
    net_send(meta, PF_META_B);
    G_net_pf_sent++;
}
uint64_t pf_published() { return G_net_pf_sent; }
void pf_join_upto(uint64_t k) {
    while (G_net_pf_done < k) {
        int32_t T = 0;
        net_recv(&T, 4);
        for (int c = 0; c < NCHIP; c++) net_recv(G_chips[c].pfy_pin, (uint64_t)T * 6144 * 2);
        G_net_pf_done++;
    }
}
} // namespace Npu
} // namespace
#endif
