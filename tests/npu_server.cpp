// 本地 NPU 服务: GLM_NPU_NET 远程引擎的后端, 持有 8 芯 310P3 + 全部路由专家, 协议见 src/npu_net.h
// 用法: ./npu_server [权重根/glm53_local] [端口]; 单连接串行处理, 断连后回到 accept (权重常驻, 引擎可反复重连)
// 编译: src 下 cmake -DGLM_NPU_SERVER=1 (见 tests/compile_npu_server.sh)
#include <arpa/inet.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include "../src/npu.h"

using std::vector;

int G_cfd = -1;

bool io_recv(void* p, uint64_t n) { // false = 对端断开
    for (uint64_t got = 0; got < n;) {
        ssize_t r = recv(G_cfd, (char*)p + got, n - got, 0);
        if (r <= 0) return false;
        got += r;
    }
    return true;
}

void io_send(const void* p, uint64_t n) {
    for (uint64_t got = 0; got < n;) {
        ssize_t r = send(G_cfd, (const char*)p + got, n - got, 0);
        if (r <= 0) { fprintf(stderr, "❌ send 失败\n"); _Exit(1); }
        got += r;
    }
}

alignas(64) uint8_t G_repaux[4 * 6144 + 48 * 8 * 3 * 4];
alignas(64) float G_x[6144], G_y[6144];
vector<uint8_t> G_xu8((uint64_t)Npu::PF_T * 6144);
vector<float> G_aux((uint64_t)Npu::PF_T * 48);
vector<uint8_t> G_meta(Npu::PF_META_B);

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "/root/local_llm/models/glm53_local";
    int port = argc > 2 ? atoi(argv[2]) : 9377;
    Npu::init(dir);
    Npu::start_workers();
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_ANY);
    sa.sin_port = htons((uint16_t)port);
    if (bind(lfd, (sockaddr*)&sa, sizeof(sa)) != 0 || listen(lfd, 1) != 0) { fprintf(stderr, "❌ 监听 %d 失败\n", port); _Exit(1); }
    fprintf(stderr, "✅ npu_server 就绪, 监听 %d\n", port);
    while (true) {
        G_cfd = accept(lfd, nullptr, nullptr);
        if (G_cfd < 0) continue;
        int buf = 16 << 20;
        setsockopt(G_cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setsockopt(G_cfd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
        setsockopt(G_cfd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
        fprintf(stderr, "ℹ️ 引擎已连接\n");
        uint64_t n_dec = 0, n_pf = 0;
        while (true) {
            uint32_t cmd;
            if (!io_recv(&cmd, 4)) break;
            if (cmd == 0) { // start_token
                int32_t moe_cnt;
                if (!io_recv(&moe_cnt, 4)) break;
                Npu::start_token(moe_cnt);
                continue;
            }
            if (cmd == 1) { // decode 层: 量化 + 发布 + 等 8 芯 + 按引擎相同顺序归约
                int32_t m, slots[8];
                float wv[8];
                if (!io_recv(&m, 4) || !io_recv(slots, 32) || !io_recv(wv, 32) || !io_recv(G_x, 6144 * 4)) break;
                Npu::qx8_host(G_x, 6144, G_repaux);
                Npu::publish(m, slots, wv, G_repaux);
                Npu::wait_layer(m);
                for (int i = 0; i < 6144; i += 8) { // 与 glm.cpp 归约逐位一致 (芯 0 起始, 1..7 顺序累加)
                    __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].y_pin + i);
                    for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].y_pin + i));
                    _mm256_storeu_ps(G_y + i, acc);
                }
                io_send(G_y, 6144 * 4);
                n_dec++;
                continue;
            }
            if (cmd == 2) { // prefill 批: 发布 + 等完成 + 回 8 芯原样 f16
                int32_t m, T;
                if (!io_recv(&m, 4) || !io_recv(&T, 4)) break;
                if (T <= 0 || T > Npu::PF_T) { fprintf(stderr, "❌ 非法 T=%d\n", T); _Exit(1); }
                if (!io_recv(G_xu8.data(), (uint64_t)T * 6144) || !io_recv(G_aux.data(), (uint64_t)T * 48 * 4) || !io_recv(G_meta.data(), Npu::PF_META_B)) break;
                Npu::pf_publish(m, T, G_xu8.data(), G_aux.data(), G_meta.data());
                Npu::pf_join_upto(Npu::pf_published());
                io_send(&T, 4);
                for (int c = 0; c < Npu::NCHIP; c++) io_send(Npu::G_chips[c].pfy_pin, (uint64_t)T * 6144 * 2);
                n_pf++;
                continue;
            }
            if (cmd == 3) { // 请求结束: worker 停靠
                Npu::workers_run(false);
                continue;
            }
            fprintf(stderr, "❌ 未知 cmd %u\n", cmd);
            _Exit(1);
        }
        close(G_cfd);
        Npu::workers_run(false);
        fprintf(stderr, "ℹ️ 引擎断开 (decode 层 %llu, pf 批 %llu), 等待重连\n", (unsigned long long)n_dec, (unsigned long long)n_pf);
    }
}
