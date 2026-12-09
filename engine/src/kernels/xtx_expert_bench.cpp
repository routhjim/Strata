// xtx_expert_bench (local): the routed experts of one Qwen4-35B-A3B decode layer (native_expert_grouped), timed alone.
// 31 distinct experts, one entry each (a 4-token window), a new random set of a 700-expert pool per call, so nothing sits in the caches.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
int main() {
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e"); ck(cudaEventCreate(&e1), "e");
    std::mt19937 rng(3);
    const int POOL = 700, SETS = 20, N = 2048, FF = 512;
    for (auto [gu, dn] : {std::pair<int, int>{12, 13}, {12, 14}, {13, 14}}) {
        const NativeExpertLayout L = native_expert_layout(gu, dn, N, FF);
        const size_t blob = (L.bytes + 255) / 256 * 256;
        uint8_t* W; ck(cudaMalloc(&W, blob * POOL), "pool");
        std::vector<uint32_t> h(blob / 4 * 8); for (auto& v : h) v = rng() & 0x3f3f3f3f;
        for (int i = 0; i < POOL; i += 8) ck(cudaMemcpy(W + blob * i, h.data(), blob * std::min(8, POOL - i), cudaMemcpyHostToDevice), "up");
        for (int T : {1, 4, 5}) {
            const int G = T == 1 ? 8 : T == 4 ? 31 : 38, cap = T * 8;
            std::vector<unsigned long long*> gp(SETS); int32_t *gs, *ng, *ed, *et;
            std::vector<int> ids(POOL); std::iota(ids.begin(), ids.end(), 0);
            for (auto& p : gp) {
                std::shuffle(ids.begin(), ids.end(), rng);
                std::vector<unsigned long long> v(cap, 0); for (int i = 0; i < G; ++i) v[i] = (unsigned long long) (W + blob * ids[i]);
                ck(cudaMalloc(&p, cap * 8), "gp"); ck(cudaMemcpy(p, v.data(), cap * 8, cudaMemcpyHostToDevice), "gp");
            }
            std::vector<int32_t> vs(cap + 1), vd(cap), vt(cap); int e = 0;
            for (int i = 0; i < G; ++i) { vs[i] = e; e += (i < cap - G) ? 2 : 1; }
            for (int i = G; i <= cap; ++i) vs[i] = e;
            for (int i = 0; i < cap; ++i) { vd[i] = i; vt[i] = (i / 8) % T; }
            auto up = [&](int32_t*& d, const std::vector<int32_t>& v) { ck(cudaMalloc(&d, v.size() * 4), "i"); ck(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "i"); };
            up(gs, vs); up(ed, vd); up(et, vt); up(ng, {G});
            float *x, *out; void *xq, *scr;
            ck(cudaMalloc(&x, T * N * 4), "x"); ck(cudaMalloc(&xq, native_q8_1_bytes(N, T)), "xq"); ck(cudaMalloc(&out, (size_t) cap * N * 4), "o");
            ck(cudaMalloc(&scr, (size_t) native_expert_scratch_bytes(cap, FF)), "s");
            std::vector<float> hx(T * N); std::normal_distribution<float> nd; for (auto& v : hx) v = nd(rng);
            ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x"); native_quantize_q8_1(x, xq, N, T, s);
            float best = 1e30f;
            for (int p = 0; p < 5; ++p) {
                ck(cudaEventRecord(e0, s), "r");
                for (int i = 0; i < 200; ++i) native_expert_grouped(L, gp[i % SETS], gs, ng, ed, et, cap, cap, xq, scr, out, s);
                ck(cudaEventRecord(e1, s), "r"); ck(cudaEventSynchronize(e1), "s"); float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "t"); best = std::min(best, ms);
            }
            const double us = best * 1000.0 / 200;
            std::printf("gu %d down %d T%d: %d experts %6.1f us  %4.0f GB/s\n", gu, dn, T, G, us, G * (double) L.bytes / us / 1e3);
            for (auto p : gp) cudaFree(p);
            cudaFree(gs); cudaFree(ng); cudaFree(ed); cudaFree(et); cudaFree(x); cudaFree(xq); cudaFree(out); cudaFree(scr);
        }
        cudaFree(W);
    }
    // the card's own ceiling: a big plain sum over 1.2 GB
    return 0;
}
