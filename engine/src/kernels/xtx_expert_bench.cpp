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
    setenv("STRATA_XTX_FUSE", "16383", 1);   // the live kernels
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
            (void) fz;
            {   // the shared expert: two launches of its own (the engine's) against riding in the experts' launches
                std::vector<float> hg(T * FF), hu(T * FF); for (auto& v : hg) v = 2 * nd(rng); for (auto& v : hu) v = nd(rng);
                std::vector<uint8_t> w((size_t) N * 16 * 34); for (auto& v : w) v = (uint8_t) rng();
                for (size_t o = 0; o < w.size(); o += 34) { const uint16_t d = 0x1400 + (rng() & 0xff); w[o] = d & 255; w[o + 1] = d >> 8; }
                float *g, *u, *so; uint8_t* sw; void* hq;
                ck(cudaMalloc(&g, T * FF * 4), "g"); ck(cudaMalloc(&u, T * FF * 4), "u"); ck(cudaMalloc(&so, T * N * 4), "so");
                ck(cudaMalloc(&sw, w.size()), "sw"); ck(cudaMalloc(&hq, native_q8_1_bytes(FF, T)), "hq");
                cudaMemcpy(g, hg.data(), T * FF * 4, cudaMemcpyHostToDevice); cudaMemcpy(u, hu.data(), T * FF * 4, cudaMemcpyHostToDevice); cudaMemcpy(sw, w.data(), w.size(), cudaMemcpyHostToDevice);
                auto own = [&] { native_swiglu_quantize_q8_1(g, u, hq, FF, T, s); native_q8_0_mmvq(sw, hq, so, FF, N, T, s); };
                auto ex = [&](int i) { native_expert_grouped(L, gp[i % SETS], gs, ng, ed, et, cap, cap, xq, scr, out, s); };
                auto fold = [&](int i, int wh) { if (!xtx_expert_shared(L, gp[i % SETS], gs, ng, ed, et, cap, cap, xq, scr, out, g, u, sw, so, T, s, wh)) { std::printf("declined\n"); std::exit(3); } };
                std::vector<float> a(T * N), b(T * N), ra((size_t) vs[G] * N), rb(ra.size());
                own(); ex(0); cudaStreamSynchronize(s); cudaMemcpy(a.data(), so, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ra.data(), out, ra.size() * 4, cudaMemcpyDeviceToHost);
                double sa = 0; for (float v : a) sa += v * v;
                for (int wh = 0; wh < 3; ++wh) {
                    cudaMemset(so, 0, T * N * 4); cudaMemset(out, 0, ra.size() * 4); fold(0, wh); cudaStreamSynchronize(s);
                    cudaMemcpy(b.data(), so, b.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(rb.data(), out, rb.size() * 4, cudaMemcpyDeviceToHost);
                    size_t d1 = 0, d2 = 0; for (size_t i = 0; i < a.size(); ++i) d1 += a[i] != b[i]; for (size_t i = 0; i < ra.size(); ++i) d2 += ra[i] != rb[i];
                    std::printf("   fold %d: shared %zu of %zu differ (rms %.3g), routed %zu differ%s\n", wh, d1, a.size(), std::sqrt(sa / a.size()), d2, d1 + d2 || sa == 0 ? "  CHECK" : "  ok");
                }
                for (int r = 0; r < 2; ++r) std::printf("   gu %d dn %d T%d  experts %6.2f  + shared own launches %6.2f  | fold after gu %6.2f  before gu %6.2f  after dn %6.2f us\n", gu, dn, T, tm(ex), tm([&](int i) { own(); ex(i); }),
                            tm([&](int i) { fold(i, 0); }), tm([&](int i) { fold(i, 1); }), tm([&](int i) { fold(i, 2); }));
                cudaFree(g); cudaFree(u); cudaFree(so); cudaFree(sw); cudaFree(hq);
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
