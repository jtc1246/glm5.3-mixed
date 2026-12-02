// top-64 扫描微基准: 阈值过滤+延迟压缩 vs 全量堆, 随机顺序与最坏 (升序) 顺序
// g++ -O2 -march=native bench_topk_scan.cpp -o bench_topk_scan && ./bench_topk_scan
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
using std::vector;
const int N = 154820, K = 64, BUF = 4096;

int scan(const float* l, int* cand) { // 返回候选数 (<=K 上限外加未压缩的), 结束时前 K 个即 top-K (未排序)
    float thr = -1e30f;
    int nb = 0;
    for (int i = 0; i < N; i++) {
        if (l[i] <= thr) continue;
        cand[nb++] = i;
        if (nb < BUF) continue;
        std::nth_element(cand, cand + K - 1, cand + nb, [&](int a, int b) { return l[a] > l[b]; }); // 压缩回 K 个
        thr = l[cand[K - 1]];
        nb = K;
    }
    if (nb > K) {
        std::nth_element(cand, cand + K - 1, cand + nb, [&](int a, int b) { return l[a] > l[b]; });
        nb = K;
    }
    return nb;
}

double bench(const char* tag, const vector<float>& l) {
    vector<int> cand(BUF);
    double best = 1e9;
    long long chk = 0;
    for (int r = 0; r < 30; r++) {
        auto t0 = std::chrono::steady_clock::now();
        int nb = scan(l.data(), cand.data());
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        chk += cand[0] + nb;
    }
    printf("%s: %.0f µs (chk %lld)\n", tag, best * 1e6, chk % 997);
    return best;
}

int main() {
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 3.f);
    vector<float> l(N);
    for (auto& x : l) x = nd(rng);
    bench("随机顺序", l);
    std::sort(l.begin(), l.end()); // 升序 = 最坏 (阈值一直被推高, 每个都插入)
    bench("最坏升序", l);
    std::sort(l.begin(), l.end(), std::greater<float>()); // 降序 = 最好
    bench("降序", l);
    return 0;
}
