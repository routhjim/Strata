// rdna_seg_bench (local): Q8_0 projections of Qwen4-35B-A3B's decode window, separate launches vs one segmented launch.
// Checks rdna_q80_seg_mmvq (the same bits for every NC and every segment; close to native_mmvq), then times both over
// >= BENCH_MB of weight copies (default 160) so nothing sits in the 96 MB Infinity Cache.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
namespace strata::kernels {
bool rdna_q80_seg_mmvq(const void* const* w, float* const* y, const int* n_out, int nseg, const void* xq, int n_in, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
}
using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
int main() {
    const size_t MB = std::getenv("BENCH_MB") ? std::atoi(std::getenv("BENCH_MB")) : 160;
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e"); ck(cudaEventCreate(&e1), "e");
    std::mt19937 rng(7);
    const size_t pool = MB * 1000000ull;
    std::vector<uint8_t> h(pool);
    for (size_t i = 0; i + 34 <= pool; i += 34) {
        const uint16_t d = 0x1E00 + (rng() & 0x1FF);
        h[i] = d & 255; h[i + 1] = d >> 8;
        uint32_t r[8]; for (auto& v : r) v = rng();
        std::memcpy(&h[i + 2], r, 32);
    }
    uint8_t* W; ck(cudaMalloc(&W, pool), "weights"); ck(cudaMemcpy(W, h.data(), pool, cudaMemcpyHostToDevice), "up");
    std::vector<uint8_t>().swap(h);
    float *x, *y; void* xq;
    ck(cudaMalloc(&x, 8 * 4096 * 4), "x"); ck(cudaMalloc(&y, 2 * 8 * 16384 * 4), "y"); ck(cudaMalloc(&xq, native_q8_1_bytes(4096, 8)), "xq");
    std::vector<float> hx(8 * 4096); std::normal_distribution<float> nd; for (auto& v : hx) v = nd(rng);
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x");
    struct C { const char* name; int n_in; std::vector<int> outs; };
    const std::vector<C> cs = {{"GDN qkv+z 2048->8192+4096", 2048, {8192, 4096}}, {"QSA q+k+v 2048->8192+512+512", 2048, {8192, 512, 512}},
                               {"shexp gate+up 2048->512x2", 2048, {512, 512}}, {"out 4096->2048", 4096, {2048}}, {"shexp down 512->2048", 512, {2048}}};
    bool ok = true;
    for (const auto& c : cs) {   // parity
        const int ns = (int) c.outs.size(); int tot = 0; for (int o : c.outs) tot += o;
        for (int T : {1, 2, 3, 4, 5, 6, 7}) {
            native_quantize_q8_1(x, xq, c.n_in, T, s);
            const void* w[3]; float* yy[3]; size_t off = 0, yo = 0;
            for (int i = 0; i < ns; ++i) { w[i] = W + off; yy[i] = y + yo; off += native_mmvq_weight_bytes(8, c.n_in, c.outs[i]); yo += (size_t) T * c.outs[i]; }
            if (!rdna_q80_seg_mmvq(w, yy, c.outs.data(), ns, xq, c.n_in, T, s)) { std::printf("%s: seg declined (STRATA_HIP_FAST_DEC=1?)\n", c.name); return 3; }
            ck(cudaStreamSynchronize(s), "seg");
            std::vector<float> a(yo), b(yo), one(yo);
            ck(cudaMemcpy(a.data(), y, yo * 4, cudaMemcpyDeviceToHost), "a");
            for (int i = 0; i < ns; ++i) native_mmvq(8, w[i], xq, yy[i], c.n_in, c.outs[i], T, s);
            ck(cudaStreamSynchronize(s), "nat"); ck(cudaMemcpy(b.data(), y, yo * 4, cudaMemcpyDeviceToHost), "b");
            // every column alone, every segment alone
            size_t base = 0; long bits = 0; double md = 0, mag = 0;
            for (int i = 0; i < ns; ++i) {
                for (int t = 0; t < T; ++t) {
                    const uint8_t* xt = (const uint8_t*) xq + (size_t) t * (c.n_in / 32) * 36;
                    const void* w1[1] = {w[i]}; float* y1[1] = {y}; const int n1[1] = {c.outs[i]};
                    rdna_q80_seg_mmvq(w1, y1, n1, 1, xt, c.n_in, 1, s);
                    ck(cudaStreamSynchronize(s), "one"); ck(cudaMemcpy(one.data(), y, c.outs[i] * 4, cudaMemcpyDeviceToHost), "one");
                    bits += std::memcmp(one.data(), a.data() + base + (size_t) t * c.outs[i], c.outs[i] * 4) != 0;
                }
                base += (size_t) T * c.outs[i];
            }
            for (size_t i = 0; i < yo; ++i) { md = std::max(md, (double) std::fabs(a[i] - b[i])); mag = std::max(mag, (double) std::fabs(b[i])); }
            if (bits || !(md <= 2e-6 * mag) || !(mag > 0)) { ok = false; std::printf("PARITY %s T=%d: %ld column mismatches, max diff %.3g of %.3g\n", c.name, T, bits, md, mag); }
        }
    }
    std::printf(ok ? "parity OK\n" : "parity FAIL\n");
    auto time_us = [&](const std::function<void(int)>& f, int copies) {
        float best = 1e30f; const int IT = 300;
        for (int p = 0; p < 4; ++p) {
            ck(cudaEventRecord(e0, s), "r"); for (int i = 0; i < IT; ++i) f(i % copies); ck(cudaEventRecord(e1, s), "r");
            ck(cudaEventSynchronize(e1), "s"); float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "t"); best = std::min(best, ms);
        }
        return best * 1000.0 / IT;
    };
    std::printf("us per group: separate native / separate dpp / one segmented launch\n");
    for (const auto& c : cs) {
        const int ns = (int) c.outs.size(); size_t per = 0; for (int o : c.outs) per += native_mmvq_weight_bytes(8, c.n_in, o);
        const int copies = (int) (pool / per);
        std::printf("%-30s", c.name);
        for (int T : {1, 2, 3, 4, 5, 6}) {
            native_quantize_q8_1(x, xq, c.n_in, T, s);
            auto setup = [&](int i, const void** w, float** yy) { size_t off = i * per, yo = 0; for (int k = 0; k < ns; ++k) { w[k] = W + off; yy[k] = y + yo; off += native_mmvq_weight_bytes(8, c.n_in, c.outs[k]); yo += (size_t) T * c.outs[k]; } };
            const double n = time_us([&](int i) { const void* w[3]; float* yy[3]; setup(i, w, yy); for (int k = 0; k < ns; ++k) native_mmvq(8, w[k], xq, yy[k], c.n_in, c.outs[k], T, s); }, copies);
            const double d = time_us([&](int i) { const void* w[3]; float* yy[3]; setup(i, w, yy); for (int k = 0; k < ns; ++k) rdna_q80_dpp_mmvq(w[k], xq, yy[k], c.n_in, c.outs[k], T, s); }, copies);
            const double g = time_us([&](int i) { const void* w[3]; float* yy[3]; setup(i, w, yy); rdna_q80_seg_mmvq(w, yy, c.outs.data(), ns, xq, c.n_in, T, s); }, copies);
            std::printf("  T%d %.1f/%.1f/%.1f", T, n, d, g);
        }
        std::printf("  [%.1f MB]\n", per / 1e6);
    }
    {   // the router + the shared expert's gate row + gate / up
        const int N = 2048, NE = 256, FF = 512;
        const size_t rb = (size_t) NE * N * 2, gb = (size_t) N * 2, q = native_mmvq_weight_bytes(8, N, FF), per = (rb + gb + 2 * q + 255) / 256 * 256;
        const int copies = (int) (pool / per);
        std::vector<uint16_t> hw(pool / 2);
        for (auto& v : hw) { const float f = nd(rng) * 0.05f; uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
        uint8_t* B; ck(cudaMalloc(&B, rb + gb), "B"); ck(cudaMemcpy(B, hw.data(), rb + gb, cudaMemcpyHostToDevice), "B");
        for (int T : {1, 2, 3, 4, 5, 7}) {
            native_quantize_q8_1(x, xq, N, T, s);
            float *l1 = y, *g1 = y + 8 * NE, *a1 = g1 + 16, *u1 = a1 + 8 * FF, *l2 = u1 + 8 * FF, *g2 = l2 + 8 * NE, *a2 = g2 + 16, *u2 = a2 + 8 * FF;
            if (!bf16_gemv_fp32_mmvf_multi_aux(x, N, (const uint16_t*) B, l1, NE, N, NE, T, (const uint16_t*) (B + rb), g1, 1, s)) {
                bf16_gemv_fp32_mmvf_multi(x, N, (const uint16_t*) B, l1, NE, N, NE, T, s);
                bf16_gemv_fp32_mmvf_multi(x, N, (const uint16_t*) (B + rb), g1, 1, N, 1, T, s);
            }
            const void* w[2] = {W, W + q}; float* yy[2] = {a1, u1}; const int o[2] = {FF, FF};
            rdna_q80_seg_mmvq(w, yy, o, 2, xq, N, T, s);
            if (!rdna_route_shared(x, N, (const uint16_t*) B, l2, NE, (const uint16_t*) (B + rb), g2, xq, W, W + q, a2, u2, FF, T, s)) { std::printf("route_shared declined\n"); return 4; }
            ck(cudaStreamSynchronize(s), "rs");
            auto get = [&](float* d, int n) { std::vector<float> v(n); ck(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost), "g"); return v; };
            const auto L1 = get(l1, T * NE), L2 = get(l2, T * NE), G1 = get(g1, T), G2 = get(g2, T), A1 = get(a1, T * FF), A2 = get(a2, T * FF), U1 = get(u1, T * FF), U2 = get(u2, T * FF);
            double md = 0, mag = 0;
            for (size_t i = 0; i < L1.size(); ++i) { md = std::max(md, (double) std::fabs(L1[i] - L2[i])); mag = std::max(mag, (double) std::fabs(L1[i])); }
            for (int i = 0; i < T; ++i) md = std::max(md, (double) std::fabs(G1[i] - G2[i]));
            bool dep = false;
            for (int t = 0; t < T; ++t) {
                rdna_route_shared(x + (size_t) t * N, N, (const uint16_t*) B, l1, NE, (const uint16_t*) (B + rb), g1, (const uint8_t*) xq + (size_t) t * 64 * 36, W, W + q, a1, u1, FF, 1, s);
                ck(cudaStreamSynchronize(s), "rs1");
                const auto l = get(l1, NE), g = get(g1, 1);
                dep |= std::memcmp(l.data(), &L2[(size_t) t * NE], NE * 4) != 0 || g[0] != G2[t];
            }
            const bool good = md <= 3e-6 * mag && mag > 0 && A1 == A2 && U1 == U2 && !dep;
            ok &= good;
            auto wb = [&](int i) { return W + (size_t) i * per; };
            const double tb = time_us([&](int i) { const uint8_t* b = wb(i);
                bf16_gemv_fp32_mmvf_multi_aux(x, N, (const uint16_t*) b, l1, NE, N, NE, T, (const uint16_t*) (b + rb), g1, 1, s);
                const void* w[2] = {b + rb + gb, b + rb + gb + q}; float* yy[2] = {a1, u1}; rdna_q80_seg_mmvq(w, yy, o, 2, xq, N, T, s); }, copies);
            const double tf = time_us([&](int i) { const uint8_t* b = wb(i);
                rdna_route_shared(x, N, (const uint16_t*) b, l2, NE, (const uint16_t*) (b + rb), g2, xq, b + rb + gb, b + rb + gb + q, a2, u2, FF, T, s); }, copies);
            std::printf("route+shared T%d: %s (max diff %.2g of %.2g, depends on T: %d)  separate %.1f us, fused %.1f us\n", T, good ? "ok" : "FAIL", md, mag, (int) dep, tb, tf);
        }
    }
    return ok ? 0 : 1;
}
