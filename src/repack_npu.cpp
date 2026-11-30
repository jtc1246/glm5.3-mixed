// 离线 repack: models/glm53_local/npu_experts/layer_XX.bin -> npu_packed/chip{0..7}.bin (310P W4A8 布局)
// 每芯每层每专家: [gate+up 堆叠 512 行 k=6144 包块 1720320B][down 本芯 k 切片 6144 行 k=256 包块 860160B]
// gate/up 行切: 芯 c 取行 [c*256, c*256+256); down 列切: 取 k 列 [c*256, c*256+256) (与本芯 h 切片耦合)
// GPU 驻留专家 (每层前 GPU_PER_LAYER 个) 跳过; 专家按编号升序写入
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "../vendor/qwen_npu/repack.h" // 自 qwen3.8_27b_reference/qwen_npu 原样 vendor (310P W4A8 pack)

using std::vector;

const int D = 6144, FFE = 2048, N_EXP = 256, N_MOE = 75, NCHIP = 8, NCORE = 8, GPU_PER_LAYER = 12;
const uint64_t EXP_P = 6291456, EXP_S = 196608, SEC = 256 * EXP_P, SSEC = 256 * EXP_S;
// gate/up 堆叠包块: n=512, 每核 64 行 = 1 块 (NI=4), SP = 6144/256 = 24
const uint64_t GU_CORE = 24ull * 4 * 2240, GU_BYTES = GU_CORE * NCORE;
// down 包块: n=6144, k=256, 每核 768 行 = 3 块 x256 行 (NI=16), SP=1
const uint64_t DN_CORE = 3ull * 16 * 2240, DN_BYTES = DN_CORE * NCORE;
const uint64_t EXP_BYTES = GU_BYTES + DN_BYTES; // 2580480
const int N_NPU_EXP = N_EXP - GPU_PER_LAYER; // 244
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 从 layer bin 内存中取专家 e 的 packed/scale 指针
struct LayerBuf {
    vector<uint8_t> data;
    const uint32_t* packed(int proj, int e) const { return (const uint32_t*)(data.data() + proj * SEC + (uint64_t)e * EXP_P); }
    const uint16_t* scale(int proj, int e) const { return (const uint16_t*)(data.data() + 3 * SEC + proj * SSEC + (uint64_t)e * EXP_S); }
};

// 取自然序 nibble (0..15, 即 q+8) 与 per-128 scale: proj 0 gate [2048][6144], 1 up, 2 down [6144][2048]
inline void fill_nat16(const uint32_t* pk, const uint16_t* sc, int kfull, int row0, int col0, int k, int8_t* nat, float* s16) {
    for (int r = 0; r < 16; r++) {
        const uint32_t* prow = pk + (uint64_t)(row0 + r) * (kfull / 8) + col0 / 8;
        for (int w = 0; w < k / 8; w++) {
            uint32_t v = prow[w];
            for (int e = 0; e < 8; e++) nat[(size_t)r * k + w * 8 + e] = (int8_t)((v >> (4 * e)) & 0xF);
        }
        const uint16_t* srow = sc + (uint64_t)(row0 + r) * (kfull / 128) + col0 / 128;
        for (int g = 0; g < k / 128; g++) {
            float sv = Repack::bf2f(srow[g]);
            for (int j = 0; j < 8; j++) s16[(size_t)r * (k / 16) + g * 8 + j] = sv;
        }
    }
}

// 打包一个专家在芯 c 的数据到 out (EXP_BYTES)
void pack_expert(const LayerBuf& lb, int e, int c, uint8_t* out) {
    vector<int8_t> nat((size_t)16 * D);
    vector<float> s16((size_t)16 * D / 16);
    for (int core = 0; core < NCORE; core++) { // gate+up: 行 = [gate c*256..+256) ++ [up 同], 每核 64 行, NI=4
        uint8_t* dst = out + core * GU_CORE;
        for (int ni = 0; ni < 4; ni++) {
            int gr = core * 64 + ni * 16; // 堆叠行号 0..511
            int proj = gr < 256 ? 0 : 1;
            int row0 = c * 256 + (gr % 256);
            fill_nat16(lb.packed(proj, e), lb.scale(proj, e), D, row0, 0, D, nat.data(), s16.data());
            Repack::pack_w8_16rows(D, 4, ni, nat.data(), s16.data(), dst);
        }
    }
    uint8_t* dbase = out + GU_BYTES;
    for (int core = 0; core < NCORE; core++) { // down: [6144][256] 列切片, 每核 3 块 x 256 行
        for (int b = 0; b < 3; b++) {
            uint8_t* dst = dbase + core * DN_CORE + b * 16 * 2240;
            for (int ni = 0; ni < 16; ni++) {
                int row0 = core * 768 + b * 256 + ni * 16;
                fill_nat16(lb.packed(2, e), lb.scale(2, e), FFE, row0, c * 256, 256, nat.data(), s16.data());
                Repack::pack_w8_16rows(256, 16, ni, nat.data(), s16.data(), dst);
            }
        }
    }
}

int main(int argc, char** argv) {
    int n_layers = argc > 1 ? atoi(argv[1]) : N_MOE; // 可只打包前 n 层 (验证用)
    const char* models = getenv("GLM_MODELS") ? getenv("GLM_MODELS") : "/root/local_llm/models"; // 权重根目录 (环境变量可覆盖)
    char src_dir[512], out_dir[512];
    snprintf(src_dir, sizeof(src_dir), "%s/glm53_local/npu_experts", models);
    snprintf(out_dir, sizeof(out_dir), "%s/glm53_local/npu_packed", models);
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "mkdir -p %s", out_dir);
    if (system(cmd)) { fprintf(stderr, "❌ mkdir 失败\n"); return 1; }
    int ofd[NCHIP];
    for (int c = 0; c < NCHIP; c++) {
        char p[256];
        snprintf(p, sizeof(p), "%s/chip%d.bin", out_dir, c);
        ofd[c] = open(p, O_WRONLY | O_CREAT, 0644);
        if (ofd[c] < 0) { fprintf(stderr, "❌ 打不开 %s\n", p); return 1; }
        if (ftruncate(ofd[c], LAYER_BYTES * N_MOE)) { fprintf(stderr, "❌ ftruncate\n"); return 1; }
    }
    fprintf(stderr, "ℹ️ 每芯: %d 专家/层 x %.2fMB x %d 层 = %.2fGB; GPU 驻留每层前 %d 个专家\n", N_NPU_EXP, EXP_BYTES / 1e6, N_MOE, LAYER_BYTES * N_MOE / 1e9, GPU_PER_LAYER);
    double t0 = now_s();
    for (int m = 0; m < n_layers; m++) {
        LayerBuf lb;
        lb.data.resize(3 * SEC + 3 * SSEC);
        char p[256];
        snprintf(p, sizeof(p), "%s/layer_%02d.bin", src_dir, m + 3);
        int fd = open(p, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "❌ 打不开 %s\n", p); return 1; }
        for (uint64_t got = 0; got < lb.data.size();) {
            ssize_t r = pread(fd, lb.data.data() + got, lb.data.size() - got, got);
            if (r <= 0) { fprintf(stderr, "❌ 读 %s\n", p); return 1; }
            got += r;
        }
        close(fd);
        std::atomic<int> next{GPU_PER_LAYER}; // 专家 0..GPU_PER_LAYER-1 留 GPU
        vector<std::thread> ths;
        for (int t = 0; t < 32; t++) ths.emplace_back([&] {
            vector<uint8_t> out(EXP_BYTES);
            while (true) {
                int e = next.fetch_add(1);
                if (e >= N_EXP) break;
                int slot = e - GPU_PER_LAYER;
                for (int c = 0; c < NCHIP; c++) {
                    pack_expert(lb, e, c, out.data());
                    uint64_t off = (uint64_t)m * LAYER_BYTES + (uint64_t)slot * EXP_BYTES;
                    for (uint64_t got = 0; got < EXP_BYTES;) {
                        ssize_t w = pwrite(ofd[c], out.data() + got, EXP_BYTES - got, off + got);
                        if (w <= 0) { fprintf(stderr, "❌ 写 chip%d\n", c); _Exit(1); }
                        got += w;
                    }
                }
            }
        });
        for (auto& t : ths) t.join();
        fprintf(stderr, "✅ layer %02d 完成 (%.0fs 累计, %.1f%%)\n", m + 3, now_s() - t0, 100.0 * (m + 1) / N_MOE);
    }
    for (int c = 0; c < NCHIP; c++) close(ofd[c]);
    fprintf(stderr, "✅ repack 全部完成 (%.0fs)\n", now_s() - t0);
    return 0;
}
