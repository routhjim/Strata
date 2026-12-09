// xtx_expert_bench (local): the routed experts of one Qwen4-35B-A3B decode layer (native_expert_grouped), timed alone.
// 31 distinct experts, one entry each (a 4-token window), a new random set of a 700-expert pool per call, so nothing sits in the caches.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cmath>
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
        std::vector<uint8_t> h(blob * 8);
        for (auto& v : h) v = (uint8_t) rng();
        auto half = [&](size_t at, uint16_t v) { h[at] = v & 255; h[at + 1] = v >> 8; };
        auto fix = [&](size_t at, size_t bytes, int ty) {   // small, sane block scales so the products stay in range
            const size_t B = ty == 12 ? 144 : ty == 13 ? 176 : 210;
            for (size_t o = 0; o + B <= bytes; o += B) {
                if (ty == 14) { half(at + o + 208, 0x0600 + (rng() & 0xff)); for (int k = 0; k < 16; ++k) h[at + o + 192 + k] &= 0x3f; }
                else { half(at + o, 0x0600 + (rng() & 0xff)); half(at + o + 2, 0x0980 + (rng() & 0xff)); }
            }
        };
        for (int i = 0; i < 8; ++i) { fix(blob * i, L.down_off, gu); fix(blob * i + L.down_off, (size_t) N * L.d_row, dn); }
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
            unsigned *cnt, *er; ck(cudaMalloc(&cnt, 2 * cap * 4), "c"); ck(cudaMemset(cnt, 0, 2 * cap * 4), "c"); ck(cudaMalloc(&er, 4), "c"); ck(cudaMemset(er, 0, 4), "c");
            {   // parity with the engine's kernels (float rounding may move an activation by one q8 step)
                std::vector<float> a((size_t) vs[G] * N), b(a.size());
                native_expert_grouped(L, gp[0], gs, ng, ed, et, cap, cap, xq, scr, out, s); ck(cudaStreamSynchronize(s), "n");
                ck(cudaMemcpy(a.data(), out, a.size() * 4, cudaMemcpyDeviceToHost), "a");
                for (int mode : {0, 1, 11, 21}) {
                    ck(cudaMemset(out, 0, (size_t) cap * N * 4), "z");
                    if (!xtx_expert_fused(L, gp[0], gs, ng, ed, et, cap, cap, xq, scr, out, cnt, er, s, mode)) { std::printf("xtx declined\n"); return 3; }
                    ck(cudaStreamSynchronize(s), "x"); ck(cudaMemcpy(b.data(), out, b.size() * 4, cudaMemcpyDeviceToHost), "b");
                    double se = 0, sa = 0, mx = 0; for (size_t i = 0; i < a.size(); ++i) { se += (double) (a[i] - b[i]) * (a[i] - b[i]); sa += (double) a[i] * a[i]; mx = std::max(mx, (double) std::fabs(a[i] - b[i])); }
                    unsigned ev = 0; cudaMemcpy(&ev, er, 4, cudaMemcpyDeviceToHost);
                    std::printf("   parity mode %d: rms error %.2e of rms %.3g%s%s\n", mode, std::sqrt(se / a.size()) / std::max(1e-30, std::sqrt(sa / a.size())), std::sqrt(sa / a.size()), std::sqrt(se) <= 2e-3 * std::sqrt(sa) && sa > 0 ? "  ok" : "  FAIL", ev ? " WAIT EXPIRED" : "");
                }
            }
            auto tm = [&](auto&& f) { float bx = 1e30f; for (int p = 0; p < 5; ++p) { ck(cudaEventRecord(e0, s), "r"); for (int i = 0; i < 200; ++i) f(i); ck(cudaEventRecord(e1, s), "r"); ck(cudaEventSynchronize(e1), "s"); float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "t"); bx = std::min(bx, ms); } return bx * 5.0; };
            auto fz = [&](int m) { return tm([&](int i) { xtx_expert_fused(L, gp[i % SETS], gs, ng, ed, et, cap, cap, xq, scr, out, cnt, er, s, m); }); };
            std::printf("   one launch  W0 %6.1f  W12 %6.1f us\n", fz(0), fz(1));
            std::printf("   gate/up     W0 %6.1f  W12 %6.1f us\n", fz(100), fz(101));
            std::printf("   down        W0 %6.1f  W12 %6.1f us\n", fz(200), fz(201));
            for (int a = 0; a < 2; ++a) std::printf("   two launches gu W%d: dn W0 %6.1f  W12 %6.1f us\n", a ? 8 + 4 * a : 0, fz(10 * (a + 1)), fz(10 * (a + 1) + 1));
            if (T == 5) for (int q = 20; q <= 38; q += 2) {   // the stairs: time against experts (the list's first q groups)
                int32_t* nq; up(nq, {q});
                const double o = tm([&](int i) { xtx_expert_fused(L, gp[i % SETS], gs, nq, ed, et, cap, cap, xq, scr, out, cnt, er, s, 0); });
                const double t2 = tm([&](int i) { native_expert_grouped(L, gp[i % SETS], gs, nq, ed, et, cap, cap, xq, scr, out, s); });
                const double gu1 = tm([&](int i) { xtx_expert_fused(L, gp[i % SETS], gs, nq, ed, et, cap, cap, xq, scr, out, cnt, er, s, 100); });
                const double dn1 = tm([&](int i) { xtx_expert_fused(L, gp[i % SETS], gs, nq, ed, et, cap, cap, xq, scr, out, cnt, er, s, 200); });
                std::printf("   experts %d: engine %6.1f  one launch %6.1f  (gate/up %5.1f, down %5.1f)\n", q, t2, o, gu1, dn1); cudaFree(nq);
            }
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
