#ifndef GLM_CACHE_H
#define GLM_CACHE_H
// 磁盘前缀缓存 (结构与 qwen_cuda/cache.h 相同, 但没有槽状态/量化线程/角色/next_pos, 本引擎是纯 KV):
// 缓存点在每个角色 token 之前 (消息边界, 见 glm.py cache_plan), key 链由 python 算, 输出缓存点 (不含结束 token) 由这里接上输出 token 算
// 每个缓存点一个目录 <dir>/ab/cd/<64 hex key>: metadata.txt (文本, 最后写, 末行 END 才有效) + kvcache.bin (本段 KV, direct IO)
// kvcache.bin = 若干子段依次存放 (大段按 SUB_TOK 切, 输出按 FLUSH_OUT 追加), 每子段补齐 4096, 子段 token 数列在 metadata 的 kv_segments
// 子段内布局: [78 层 量化值 len*576][78 层 scale len*36][21 个 indexer len*128], 紧密拼接
// 线程: 一个写盘线程, 只做文件 IO (Job 自包含: 路径/元数据文本/数据都在生成线程拷好); 加载读盘是 RD_TH 个常驻 worker, 整个文件按 RD_CHUNK 切块一次性入队 (RD_WIN 限内存), 生成线程按块序消费 h2d, 读/传流水; 所有 GPU 拷贝在生成线程
// 时序: 第一个 token 之前等输入点全部写完 (pf_done), 结束 (含取消) 前等全部写完 (finish); 写盘慢只会压后台队列 (有字节上限), 不阻塞计算
#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "cu.h"

namespace {
namespace Sha { // SHA-256 (照搬 qwen cache.h)

const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

struct Ctx {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t len; // 已输入字节数
};

inline uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void block(Ctx& c, const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[i * 4] << 24 | (uint32_t)p[i * 4 + 1] << 16 | (uint32_t)p[i * 4 + 2] << 8 | p[i * 4 + 3];
    for (int i = 16; i < 64; i++) w[i] = w[i - 16] + (ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3], e = c.h[4], f = c.h[5], g = c.h[6], h = c.h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
        h = g, g = f, f = e, e = d + t1, d = cc, cc = b, b = a, a = t1 + t2;
    }
    c.h[0] += a, c.h[1] += b, c.h[2] += cc, c.h[3] += d, c.h[4] += e, c.h[5] += f, c.h[6] += g, c.h[7] += h;
}

inline void init(Ctx& c) {
    const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c.h, h0, sizeof(h0));
    c.len = 0;
}

inline void update(Ctx& c, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    while (n) {
        size_t r = c.len % 64, m = std::min(n, 64 - r);
        memcpy(c.buf + r, p, m);
        c.len += m, p += m, n -= m;
        if (r + m == 64) block(c, c.buf);
    }
}

inline void final(Ctx& c, uint8_t* out) {
    uint64_t bits = c.len * 8;
    uint8_t pad[72] = {0x80};
    size_t r = c.len % 64, np = (r < 56 ? 56 : 120) - r;
    for (int i = 0; i < 8; i++) pad[np + i] = (uint8_t)(bits >> (56 - 8 * i));
    update(c, pad, np + 8);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) out[i * 4 + j] = (uint8_t)(c.h[i] >> (24 - 8 * j));
}

inline void hex(const uint8_t* k, char* out) { // 32 字节 -> 64 个小写 hex + '\0'
    const char* d = "0123456789abcdef";
    for (int i = 0; i < 32; i++) out[i * 2] = d[k[i] >> 4], out[i * 2 + 1] = d[k[i] & 15];
    out[64] = 0;
}

} // namespace Sha

namespace Cache {

const int C_NL = 78, C_KVD = 576, C_SC = 36, C_NIDX = 21, C_IHD = 128; // 文件格式固化的维度 (init 时与引擎核对)
const size_t AL = 4096; // direct IO 对齐 (子段补齐)
const int SUB_TOK = 8192; // 输入大段按这个 token 数切子段 (限制单次 d2h 缓冲 ~413MB)
const int FLUSH_OUT = 1024; // 输出阶段每这么多 token 追加一个子段
const size_t QCAP = 4ull << 30; // 写盘队列字节上限 (超过时生成线程等, 正常不会发生)
const int RD_TH = 8; // 常驻读取 worker 线程数
const size_t RD_CHUNK = 16 << 20; // 每个读取任务的字节数 (AL 的倍数, 保证 O_DIRECT 偏移对齐)
const size_t RD_WIN = 64; // 读取窗口: 在读 + 读完未消费的块数上限 (限制在飞内存 64*16M = 1G)
const size_t MBUF = 8 << 20; // metadata 最大字节数

inline size_t al(size_t x) { return (x + AL - 1) & ~(AL - 1); }

bool G_con = false; // glm_cache_init 成功
char G_cdir[2048] = {};
char G_cmodel[320] = {};
CUdeviceptr G_ckv = 0, G_csc = 0, G_cidx = 0; // 引擎的三个缓存平面 (init 传入)
uint64_t G_cctx = 0; // 总行容量 (G_ctx); idx 平面恒为此行数且全在 GPU
uint64_t G_cgpu = 0; // KV 两平面在 GPU 的行数 (KV host 分层时 < G_cctx, 其余行在 host 平面)
uint8_t* G_chkv = nullptr; // host 段两平面 (pinned, 行号从 G_cgpu 起)
uint8_t* G_chsc = nullptr;

struct Job { // 写盘队列的一项 (自包含, 生成线程准备好一切, 写盘线程只做 IO)
    int kind; // 0 = 子段数据 (写 path 的 off 处, trunc 时先清空), 1 = 收尾 (写 path 的 metadata 文本; rename_to 非空则整目录改名过去)
    std::string path; // kind 0: kvcache.bin 完整路径; kind 1: 缓存点目录
    std::string rename_to; // kind 1: 为空 = 原地 (输入点), 否则 tmp 目录改名到这里 (输出点)
    std::string meta; // kind 1: metadata.txt 全文
    uint8_t* buf = nullptr; // kind 0: 子段数据 (aligned_alloc, 写盘线程 free)
    size_t bytes = 0; // 补齐后
    uint64_t off = 0;
    bool trunc = false;
    int tokens = 0; // 本项覆盖的 token 数 (统计用)
    bool is_out = false; // 统计进输出还是输入
};

std::mutex G_cq_mu;
std::condition_variable G_cq_cv;
std::deque<Job> G_cq;
size_t G_cq_bytes = 0;
int G_cq_pending = 0; // 未完成的 Job 数 (含正在写的)
int G_cw_in = 0, G_cw_out = 0; // 本请求写成功的 token 数 (写盘线程更新)
std::thread G_cw_th;

// ---- 本请求的 plan (单序列, 生成线程独占; finish 等待归零后才会开始下一请求) ----
int CP_n = 0; // 缓存点数 (0 = 本请求不缓存)
std::vector<int> CP_pos;
std::vector<uint8_t> CP_hash, CP_key; // n*32
std::vector<uint8_t> CP_exist;
int CP_hit = 0; // 命中加载的 token 数
int CP_next = 0; // 下一个待写的输入点下标
int CP_prompt = 0; // prompt 总 token 数
int CP_outmark = 0; // 输出点已拷出的位置
uint64_t CP_outoff = 0; // 输出 kvcache.bin 已写字节
std::vector<int> CP_outsegs;
char CP_outtmp[2304] = {}; // 输出点临时目录
Sha::Ctx CP_outsha; // 最后一个输入点之后的 token 序列化 (prompt 尾 + 输出)
uint32_t G_cout_seq = 0; // 输出临时目录编号

inline size_t tok_bytes() { return (size_t)C_NL * (C_KVD + C_SC) + (size_t)C_NIDX * C_IHD; } // 每 token 50424B

void key_dir(const uint8_t* key, char* out, size_t cap) { // <dir>/ab/cd/<64 hex>
    char h[65];
    Sha::hex(key, h);
    snprintf(out, cap, "%s/%.2s/%.2s/%s", G_cdir, h, h + 2, h);
}

void mkdirs(const char* dir) { // 依次创建 ab, ab/cd, <key> (已存在不报错)
    char p[2560];
    size_t r = strlen(G_cdir);
    snprintf(p, sizeof(p), "%s", dir);
    for (size_t i = r + 1; p[i]; i++) {
        if (p[i] != '/') continue;
        p[i] = 0;
        mkdir(p, 0755);
        p[i] = '/';
    }
    mkdir(p, 0755);
}

bool write_all(int fd, const void* b, size_t n, uint64_t off) {
    for (size_t d = 0; d < n;) {
        ssize_t r = pwrite(fd, (const uint8_t*)b + d, n - d, off + d);
        if (r <= 0) return false;
        d += r;
    }
    return true;
}

bool read_all(int fd, void* b, size_t n, uint64_t off) {
    for (size_t d = 0; d < n;) {
        ssize_t r = pread(fd, (uint8_t*)b + d, n - d, off + d);
        if (r <= 0) return false;
        d += r;
    }
    return true;
}

struct RdTask { // 读取任务: 读 fd 的 [off, off+n), worker 自己分配缓冲, 读完填入 G_rd_bufs[seq]
    int fd;
    size_t n;
    uint64_t off;
    size_t seq; // 本次加载内的块号
};

std::mutex G_rd_mu;
std::condition_variable G_rd_cv;
std::deque<RdTask> G_rdq; // 块号递增入队
std::vector<uint8_t*> G_rd_bufs; // 本次加载各块的缓冲 (worker 填入, 消费侧 free)
std::vector<uint8_t> G_rd_state; // 本次加载各块状态: 0 未完成, 1 成功, 2 失败
size_t G_rd_cons = 0; // 已消费块数 (窗口按它推进)
std::thread G_rd_th[RD_TH];

void reader_loop() { // 常驻读取 worker: 队首块进入窗口才领取
    for (;;) {
        RdTask t;
        {
            std::unique_lock<std::mutex> lk(G_rd_mu);
            G_rd_cv.wait(lk, [] { return !G_rdq.empty() && G_rdq.front().seq < G_rd_cons + RD_WIN; });
            t = G_rdq.front();
            G_rdq.pop_front();
        }
        uint8_t* buf = (uint8_t*)aligned_alloc(AL, t.n);
        bool ok = read_all(t.fd, buf, t.n, t.off);
        if (!ok) fprintf(stderr, "⚠️ 缓存读取失败 off=%lu n=%zu: %s\n", (unsigned long)t.off, t.n, strerror(errno));
        std::lock_guard<std::mutex> lk(G_rd_mu);
        G_rd_bufs[t.seq] = buf;
        G_rd_state[t.seq] = ok ? 1 : 2;
        G_rd_cv.notify_all();
    }
}

const char* parse_int(const char* s, int& v) { // 跳过空格读一个非负整数
    while (*s == ' ') s++;
    v = -1;
    if (*s < '0' || *s > '9') return s;
    long x = 0;
    for (; *s >= '0' && *s <= '9' && x < (1L << 40); s++) x = x * 10 + (*s - '0');
    v = x > 0x7fffffff ? -1 : (int)x;
    return s;
}

struct Meta {
    int start = 0, end = 0, n_segs = 0;
    std::vector<int> segs;
};

bool meta_read(const char* dir, Meta& m) { // 读 dir/metadata.txt; 完整 (末行 END) 且模型一致才有效
    char p[2600];
    snprintf(p, sizeof(p), "%s/metadata.txt", dir);
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    std::vector<char> buf;
    bool ok = fstat(fd, &st) == 0 && st.st_size > 4 && st.st_size < (int64_t)MBUF;
    if (ok) {
        buf.resize(st.st_size + 1);
        ok = read_all(fd, buf.data(), st.st_size, 0);
    }
    close(fd);
    if (!ok) return false;
    buf[st.st_size] = 0;
    if (strncmp(buf.data(), "GLM_PREFIX_CACHE 1\n", 19) || strcmp(buf.data() + st.st_size - 4, "END\n")) return false;
    const char* mp = strstr(buf.data(), "\nmodel=");
    size_t ml = strlen(G_cmodel);
    if (!mp || strncmp(mp + 7, G_cmodel, ml) || mp[7 + ml] != '\n') return false;
    auto num = [&](const char* k, int& v) {
        const char* q = strstr(buf.data(), k);
        if (!q) return false;
        parse_int(q + strlen(k), v);
        return v >= 0;
    };
    if (!num("\nstart=", m.start) || !num("\nend=", m.end) || !num("\nkv_segments=", m.n_segs)) return false;
    const char* q = parse_int(strstr(buf.data(), "\nkv_segments=") + 13, m.n_segs);
    if (m.n_segs <= 0 || m.n_segs > 1 << 20) return false;
    int tot = 0;
    for (int i = 0; i < m.n_segs; i++) {
        int s;
        q = parse_int(q, s);
        if (s <= 0) return false;
        m.segs.push_back(s);
        tot += s;
    }
    return tot == m.end - m.start;
}

std::string make_meta(const uint8_t* key, const char* type, int start, int end, const std::vector<int>& segs, int n_chain) { // metadata.txt 全文 (生成线程拼好)
    char h[65], line[128];
    Sha::hex(key, h);
    std::string s = "GLM_PREFIX_CACHE 1\n";
    s += std::string("key=") + h + "\nmodel=" + G_cmodel + "\ntype=" + type + "\n";
    snprintf(line, sizeof(line), "start=%d\nend=%d\nlength=%d\ncreated=%ld\nkv_segments=%zu", start, end, end - start, (long)time(nullptr), segs.size());
    s += line;
    for (int x : segs) {
        snprintf(line, sizeof(line), " %d", x);
        s += line;
    }
    snprintf(line, sizeof(line), "\nchain=%d\n", n_chain);
    s += line;
    for (int i = 0; i < n_chain; i++) { // 链上之前所有缓存点的 key 和末尾位置
        Sha::hex(&CP_key[(size_t)i * 32], h);
        snprintf(line, sizeof(line), "%s %d\n", h, CP_pos[i]);
        s += line;
    }
    s += "END\n";
    return s;
}

// ---------------- 写盘线程 (纯文件 IO) ----------------

void rm_point(const char* dir) { // 删掉缓存点目录里已知的文件 (覆盖失效点用)
    const char* fs[] = {"metadata.txt", "kvcache.bin"};
    char p[2600];
    for (const char* f : fs) {
        snprintf(p, sizeof(p), "%s/%s", dir, f);
        unlink(p);
    }
}

void writer_loop() {
    bool point_ok = true; // 当前缓存点的子段是否全部成功 (失败则不写 metadata, 点保持无效)
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(G_cq_mu);
            G_cq_cv.wait(lk, [] { return !G_cq.empty(); });
            j = std::move(G_cq.front());
            G_cq.pop_front();
            G_cq_bytes -= j.bytes;
        }
        G_cq_cv.notify_all(); // 唤醒可能在等字节上限的生成线程
        bool ok = true;
        if (j.kind == 0) { // 子段数据
            if (j.trunc) { // 本点第一个子段: 建目录 + 清掉旧文件
                std::string d = j.path.substr(0, j.path.rfind('/'));
                mkdirs(d.c_str());
                rm_point(d.c_str());
            }
            int fd = open(j.path.c_str(), O_WRONLY | O_CREAT | O_DIRECT | O_CLOEXEC | (j.trunc ? O_TRUNC : 0), 0644);
            if (fd < 0) { // 目录可能不支持 O_DIRECT, 退回普通写
                fd = open(j.path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | (j.trunc ? O_TRUNC : 0), 0644);
            }
            ok = fd >= 0 && write_all(fd, j.buf, j.bytes, j.off);
            if (fd >= 0) close(fd);
            free(j.buf);
            if (j.trunc) point_ok = true; // 新点开始
            point_ok = point_ok && ok;
        } else { // 收尾: 写 metadata, 输出点再整目录改名; 子段有失败就不写 (点无效, 以后覆盖)
            ok = point_ok;
            char p[2600];
            int fd = -1;
            if (ok) {
                snprintf(p, sizeof(p), "%s/metadata.txt", j.path.c_str());
                fd = open(p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                ok = fd >= 0 && write_all(fd, j.meta.data(), j.meta.size(), 0);
            }
            if (fd >= 0) close(fd);
            if (ok && !j.rename_to.empty()) {
                std::string d = j.rename_to.substr(0, j.rename_to.rfind('/'));
                mkdirs(d.c_str()); // 只建 ab/cd 两级 (rename 自带最后一级)
                rmdir(j.rename_to.c_str()); // 可能存在的空目录
                ok = rename(j.path.c_str(), j.rename_to.c_str()) == 0;
                if (!ok) { // 已被并发写入等占住: 丢弃临时目录
                    rm_point(j.path.c_str());
                    rmdir(j.path.c_str());
                }
            }
        }
        if (!ok) fprintf(stderr, "⚠️ 缓存写入失败: %s\n", j.path.c_str());
        std::lock_guard<std::mutex> lk(G_cq_mu);
        if (ok && j.tokens) (j.is_out ? G_cw_out : G_cw_in) += j.tokens;
        G_cq_pending--;
        G_cq_cv.notify_all();
    }
}

void enqueue(Job&& j) { // 生成线程; 超过字节上限时等写盘线程消化
    std::unique_lock<std::mutex> lk(G_cq_mu);
    G_cq_cv.wait(lk, [&] { return G_cq_bytes + j.bytes <= QCAP || G_cq.empty(); });
    G_cq_bytes += j.bytes;
    G_cq_pending++;
    G_cq.push_back(std::move(j));
    G_cq_cv.notify_all();
}

void wait_writes() { // 生成线程: 等队列全部写完
    std::unique_lock<std::mutex> lk(G_cq_mu);
    G_cq_cv.wait(lk, [] { return G_cq_pending == 0; });
}

// ---------------- 生成线程侧: 拷出 / 加载 ----------------

// 子段 [a, b) 拷出到 buf (布局见文件头注释); 行区间在三个平面里都是连续的; KV 两平面按 G_cgpu 行分界拆成 GPU d2h + host memcpy
void gather(int a, int b, uint8_t* buf) {
    size_t m = b - a, o = 0;
    if (b > (int)G_cgpu) Cu::sync(); // host 段行是 kernel 零拷贝写的, 读前清掉在飞写入
    auto plane = [&](CUdeviceptr gbase, const uint8_t* hbase, int i, size_t w) {
        int ge = b < (int)G_cgpu ? b : (int)G_cgpu;
        if (a < ge) Cu::d2h(buf + o, gbase + ((uint64_t)i * G_cgpu + a) * w, (size_t)(ge - a) * w);
        int h0 = a > (int)G_cgpu ? a : (int)G_cgpu;
        if (h0 < b) memcpy(buf + o + (size_t)(h0 - a) * w, hbase + ((uint64_t)i * (G_cctx - G_cgpu) + h0 - G_cgpu) * w, (size_t)(b - h0) * w);
        o += m * w;
    };
    for (int l = 0; l < C_NL; l++) plane(G_ckv, G_chkv, l, C_KVD);
    for (int l = 0; l < C_NL; l++) plane(G_csc, G_chsc, l, C_SC);
    for (int s = 0; s < C_NIDX; s++, o += m * C_IHD) Cu::d2h(buf + o, G_cidx + ((uint64_t)s * G_cctx + a) * C_IHD, m * C_IHD);
}

// gather 的反向 (加载): 子段行区间 [t, t+len) 的段内字节范围 [a, b) 写回, buf 指向该范围的数据; 与各平面块求交 (两侧都连续)
// KV 两平面块内再按 G_cgpu 行分界拆成 GPU h2d + host memcpy; idx 平面 (hbase 空) 恒全 GPU
void scatter_range(int t, int len, size_t a, size_t b, const uint8_t* buf) {
    size_t o = 0;
    auto blk = [&](CUdeviceptr gbase, uint8_t* hbase, int i, size_t w, uint64_t gstride) { // 平面第 i 块: 段内字节区间 [o, o + len*w)
        size_t s = std::max(a, o), e = std::min(b, o + (size_t)len * w);
        if (s < e) {
            size_t h0 = !hbase || t + len <= (int)G_cgpu ? e : (t >= (int)G_cgpu ? o : o + ((size_t)G_cgpu - t) * w); // 块内 host 段起始字节 (无 host 段取 e)
            size_t cut = h0 < s ? s : (h0 > e ? e : h0);
            if (s < cut) Cu::h2d(gbase + ((uint64_t)i * gstride + t) * w + (s - o), buf + (s - a), cut - s);
            if (cut < e) memcpy(hbase + ((uint64_t)i * (G_cctx - G_cgpu) + (t >= (int)G_cgpu ? (uint64_t)t - G_cgpu : 0)) * w + (cut - h0), buf + (cut - a), e - cut);
        }
        o += (size_t)len * w;
    };
    for (int l = 0; l < C_NL; l++) blk(G_ckv, G_chkv, l, C_KVD, G_cgpu);
    for (int l = 0; l < C_NL; l++) blk(G_csc, G_chsc, l, C_SC, G_cgpu);
    for (int s = 0; s < C_NIDX; s++) blk(G_cidx, nullptr, s, C_IHD, G_cctx);
}

// 把 [a, b) 按 SUB_TOK 切成若干子段拷出并入队 (追加到 path 的 off 处); segs 记录子段长度; 返回写入的补齐总字节
uint64_t put_range(const std::string& path, int a, int b, uint64_t& off, std::vector<int>& segs, bool first_trunc) {
    uint64_t total = 0;
    for (int s = a; s < b; s += SUB_TOK) {
        int e = std::min(s + SUB_TOK, b);
        size_t bytes = al((size_t)(e - s) * tok_bytes());
        uint8_t* buf = (uint8_t*)aligned_alloc(AL, bytes);
        memset(buf + (size_t)(e - s) * tok_bytes(), 0, bytes - (size_t)(e - s) * tok_bytes());
        gather(s, e, buf);
        Job j;
        j.kind = 0;
        j.path = path;
        j.buf = buf;
        j.bytes = bytes;
        j.off = off;
        j.trunc = first_trunc && s == a;
        enqueue(std::move(j));
        segs.push_back(e - s);
        off += bytes;
        total += bytes;
    }
    return total;
}

bool load_point(const char* dir, const Meta& m) { // 读 kvcache.bin 上传 GPU: 所有块一次性入队并行读, 本线程按块序边完成边 h2d (读/传流水); 失败返回 false
    char p[2600];
    snprintf(p, sizeof(p), "%s/kvcache.bin", dir);
    int fd = open(p, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct Chunk { int t, len; size_t a, b; }; // 消费侧块描述: 所属子段行区间 + 段内字节范围
    std::vector<Chunk> cks;
    std::vector<RdTask> ts;
    uint64_t off = 0;
    int t = m.start;
    for (int len : m.segs) {
        size_t bytes = al((size_t)len * tok_bytes());
        for (size_t a = 0; a < bytes; a += RD_CHUNK) { // 子段按 RD_CHUNK 切块 (末块含补齐, scatter_range 求交时自然忽略)
            size_t b = std::min(a + RD_CHUNK, bytes);
            cks.push_back({t, len, a, b});
            ts.push_back({fd, b - a, off + a, cks.size() - 1});
        }
        t += len;
        off += bytes;
    }
    {
        std::lock_guard<std::mutex> lk(G_rd_mu);
        G_rd_cons = 0;
        G_rd_bufs.assign(cks.size(), nullptr);
        G_rd_state.assign(cks.size(), 0);
        for (RdTask& x : ts) G_rdq.push_back(x);
    }
    G_rd_cv.notify_all();
    bool ok = true;
    for (size_t i = 0; i < cks.size(); i++) { // 按块序消费, 后面的块 worker 还在读; 失败后只回收不再上传
        uint8_t* buf;
        {
            std::unique_lock<std::mutex> lk(G_rd_mu);
            G_rd_cv.wait(lk, [&] { return G_rd_state[i] != 0; });
            buf = G_rd_bufs[i];
            ok = ok && G_rd_state[i] == 1;
        }
        if (ok) scatter_range(cks[i].t, cks[i].len, cks[i].a, cks[i].b, buf);
        free(buf); // h2d 对 pageable 源返回时已拷走 (与原 stage 复用同一假设), 可以直接释放
        {
            std::lock_guard<std::mutex> lk(G_rd_mu);
            G_rd_cons = i + 1;
        }
        G_rd_cv.notify_all();
    }
    close(fd);
    if (ok) { // mtime 改为现在 (以后的清理按它判断)
        snprintf(p, sizeof(p), "%s/metadata.txt", dir);
        utimensat(AT_FDCWD, p, nullptr, 0);
    }
    return ok;
}

// ---------------- 对 glm.cpp 的接口 ----------------

void cache_init(const char* dir, const char* model, CUdeviceptr kv, CUdeviceptr sc, CUdeviceptr idx, uint64_t ctx, uint64_t gpu_rows, uint8_t* hkv, uint8_t* hsc, int n_layer, int kv_dim, int n_idx, int idx_hd) {
    if (n_layer != C_NL || kv_dim != C_KVD || n_idx != C_NIDX || idx_hd != C_IHD) {
        fprintf(stderr, "❌ 前缀缓存文件格式维度与引擎不符\n");
        _Exit(1);
    }
    snprintf(G_cdir, sizeof(G_cdir), "%s", dir);
    snprintf(G_cmodel, sizeof(G_cmodel), "%s", model);
    G_ckv = kv;
    G_csc = sc;
    G_cidx = idx;
    G_cctx = ctx;
    G_cgpu = gpu_rows;
    G_chkv = hkv;
    G_chsc = hsc;
    G_cw_th = std::thread(writer_loop);
    for (auto& t : G_rd_th) t = std::thread(reader_loop);
    G_con = true;
    fprintf(stderr, "ℹ️ 前缀缓存目录 %s (模型标识 %s)\n", G_cdir, G_cmodel);
}

// 请求开始: 保存 plan, 查找并加载最长命中前缀; 返回命中 token 数 (调用方把 G_pos 设为它)
int cache_begin(const int* toks, int n, int n_cp, const int* pos, const uint8_t* hash, const uint8_t* key) {
    CP_n = G_con ? n_cp : 0;
    CP_hit = 0;
    CP_next = 0;
    CP_prompt = n;
    CP_outmark = 0;
    CP_outoff = 0;
    CP_outsegs.clear();
    CP_outtmp[0] = 0;
    {
        std::lock_guard<std::mutex> lk(G_cq_mu);
        G_cw_in = G_cw_out = 0;
    }
    if (!CP_n) return 0;
    Cu::use(); // 生成线程: 加载要 h2d
    CP_pos.assign(pos, pos + n_cp);
    CP_hash.assign(hash, hash + (size_t)n_cp * 32);
    CP_key.assign(key, key + (size_t)n_cp * 32);
    CP_exist.assign(n_cp, 0);
    char dir[2304];
    int h = 0; // 从头连续有效的缓存点数
    for (; h < n_cp; h++) {
        key_dir(&CP_key[(size_t)h * 32], dir, sizeof(dir));
        Meta m;
        if (!meta_read(dir, m) || m.start != (h ? CP_pos[h - 1] : 0) || m.end != CP_pos[h]) break;
        if (!load_point(dir, m)) break;
        CP_exist[h] = 1;
    }
    CP_hit = h ? CP_pos[h - 1] : 0;
    CP_next = h;
    Sha::init(CP_outsha); // 输出点 hash: 最后一个输入点之后的全部 token (prompt 尾 + 输出)
    Sha::update(CP_outsha, toks + CP_pos[n_cp - 1], (size_t)(n - CP_pos[n_cp - 1]) * 4);
    if (h) fprintf(stderr, "ℹ️ 前缀缓存命中 %d/%d 点, %d tokens\n", h, n_cp, CP_hit);
    return CP_hit;
}

void cache_crossed(int watermark) { // prefill 每过一个 chunk 对调用: 把已算完的输入点拷出入队
    while (CP_next < CP_n && CP_pos[CP_next] <= watermark) {
        int i = CP_next++;
        if (CP_exist[i]) continue;
        char dir[2304];
        key_dir(&CP_key[(size_t)i * 32], dir, sizeof(dir));
        std::string kv = std::string(dir) + "/kvcache.bin";
        int a = i ? CP_pos[i - 1] : 0, b = CP_pos[i];
        uint64_t off = 0;
        std::vector<int> segs;
        put_range(kv, a, b, off, segs, true);
        Job j;
        j.kind = 1;
        j.path = dir;
        j.meta = make_meta(&CP_key[(size_t)i * 32], "prompt", a, b, segs, i);
        j.tokens = b - a;
        enqueue(std::move(j));
    }
}

void cache_pf_done(int computed) { // prefill 结束 (或取消时提前返回): 已算完的输入点全部入队, 等写完 (第一个 token 之前)
    if (!CP_n) return;
    cache_crossed(computed);
    wait_writes();
    CP_outmark = CP_pos[CP_n - 1]; // 输出点从最后一个输入点开始 (含 prompt 尾)
}

void cache_out_flush(int p, bool force) { // decode 中定期调用: 追加输出子段 (p = 已算完 KV 的位置)
    if (!CP_n || (!force && p - CP_outmark < FLUSH_OUT) || p <= CP_outmark) return;
    if (!CP_outtmp[0]) {
        snprintf(CP_outtmp, sizeof(CP_outtmp), "%s/tmp/out_%u", G_cdir, G_cout_seq++);
        mkdirs(CP_outtmp);
    }
    put_range(std::string(CP_outtmp) + "/kvcache.bin", CP_outmark, p, CP_outoff, CP_outsegs, CP_outoff == 0);
    CP_outmark = p;
}

// 请求结束 (含取消): 写输出缓存点 (p = G_pos; prefill 没完成则只收尾输入), 等全部写完
void cache_finish(const int* out, int n_out, int p) {
    if (!CP_n) return;
    bool wrote = false;
    if (p >= CP_prompt && p > CP_pos[CP_n - 1]) {
        Sha::update(CP_outsha, out, (size_t)(p - CP_prompt) * 4); // 已算进 KV 的输出 token (不含结束 token)
        uint8_t oh[32], okey[32];
        Sha::Ctx c = CP_outsha;
        Sha::final(c, oh);
        Sha::init(c);
        Sha::update(c, CP_hash.data(), CP_hash.size());
        Sha::update(c, oh, 32);
        Sha::final(c, okey);
        char dir[2304];
        key_dir(okey, dir, sizeof(dir));
        Meta m;
        if (!meta_read(dir, m)) { // 已存在就不重写
            cache_out_flush(p, true);
            Job j;
            j.kind = 1;
            j.path = CP_outtmp;
            j.rename_to = dir;
            j.meta = make_meta(okey, "output", CP_pos[CP_n - 1], p, CP_outsegs, CP_n);
            j.tokens = p - CP_pos[CP_n - 1];
            j.is_out = true;
            enqueue(std::move(j));
            wrote = true;
        }
    }
    wait_writes();
    if (!wrote && CP_outtmp[0]) { // 输出点没用上 (已存在/取消): 清掉临时目录
        rm_point(CP_outtmp);
        rmdir(CP_outtmp);
    }
    CP_n = 0;
}

void cache_stats(int* out) { // [命中 token, 输入写入 token, 输出写入 token]
    std::lock_guard<std::mutex> lk(G_cq_mu);
    out[0] = CP_hit;
    out[1] = G_cw_in;
    out[2] = G_cw_out;
}

} // namespace Cache
} // namespace

#endif
