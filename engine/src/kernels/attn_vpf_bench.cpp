// src/kernels/attn_vpf_bench.cpp (bench): qsa_decode_attn_batch on int8 pools at a few context
// lengths and query counts, timed; the outputs go to argv[1] so a run with STRATA_ATTN_VPF=1 can be compared byte for
// byte with one without.  Synthetic data, no model, a few MB of VRAM.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "GPU: %s\n", cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
uint16_t rnd_half(std::mt19937& r) {
    const uint32_t x = r();
    return (uint16_t) (((x & 1u) << 15) | ((10u + (x >> 1) % 5u) << 10) | ((x >> 4) & 0x3ffu));
}
}  // namespace

int main(int argc, char** argv) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_cells = 8192, HD = s.head_dim, NH = s.n_head;
    std::mt19937 r(7);
    const int64_t pages = max_cells / s.page_size;
    std::vector<int32_t> pt((size_t) pages);
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), r);
    pt[5] = -1;   // a masked page
    const size_t rows = (size_t) (pages * s.n_head_kv * s.page_size);
    std::vector<int8_t> kq(rows * HD), vq(rows * HD);
    for (auto& v : kq) v = (int8_t) (r() & 0xff);
    for (auto& v : vq) v = (int8_t) (r() & 0xff);
    std::vector<uint16_t> ks(rows * HD / k::KV_Q8_GROUP), vs(rows * HD / k::KV_Q8_GROUP);
    for (auto& v : ks) v = rnd_half(r);
    for (auto& v : vs) v = rnd_half(r);
    k::QsaAttnPools p;
    p.k_q = up(kq); p.v_q = up(vq); p.k_scale = up(ks); p.v_scale = up(vs); p.page_table = up(pt);
    const int64_t maxq = 5;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) (maxq * NH * HD));
    for (auto& v : q) v = nd(r);
    float* dq = up(q);
    const int64_t sf = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    float *scratch = nullptr, *out = nullptr;
    ck(cudaMalloc(&scratch, (size_t) (maxq * sf) * 4));
    ck(cudaMalloc(&out, (size_t) (maxq * NH * HD) * 4));
    int32_t *ids = nullptr, *steps = nullptr;
    ck(cudaMalloc(&ids, (size_t) (maxq * cap) * 4));
    ck(cudaMalloc(&steps, (size_t) (maxq * k::kStepCount) * 4));
    FILE* f = argc > 1 ? std::fopen(argv[1], "wb") : nullptr;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    const int64_t ctxs[] = {300, 700, 1500, 4000, 8000};
    for (int64_t nq : {(int64_t) 1, (int64_t) 5}) {
        for (int64_t ctx : ctxs) {
            std::vector<int32_t> hid((size_t) (maxq * cap), 0), hst((size_t) (maxq * k::kStepCount));
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t pos = ctx - nq + i;
                k::qsa_step_fill(hst.data() + i * k::kStepCount, pos, s);
                const int64_t w = hst[(size_t) (i * k::kStepCount + k::kStepWidth)];
                std::vector<int32_t> cells((size_t) (pos + 1));
                std::iota(cells.begin(), cells.end(), 0);
                if (w < pos + 1) { std::shuffle(cells.begin(), cells.end(), r); std::sort(cells.begin(), cells.begin() + w); }
                for (int64_t j = 0; j < w; ++j) hid[(size_t) (i * cap + j)] = cells[(size_t) j];
            }
            ck(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
            for (int it = 0; it < 20; ++it) k::qsa_decode_attn_batch(dq, p, ids, steps, cap, s, scratch, out, nq, nullptr);
            ck(cudaDeviceSynchronize());
            const int N = 400;
            ck(cudaEventRecord(e0, nullptr));
            for (int it = 0; it < N; ++it) k::qsa_decode_attn_batch(dq, p, ids, steps, cap, s, scratch, out, nq, nullptr);
            ck(cudaEventRecord(e1, nullptr));
            ck(cudaEventSynchronize(e1));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1));
            std::vector<float> h((size_t) (nq * NH * HD));
            ck(cudaMemcpy(h.data(), out, h.size() * 4, cudaMemcpyDeviceToHost));
            double cs = 0;
            for (float v : h) cs += v;
            std::printf("n_q %lld ctx %5lld: %7.2f us per call (chunks + merge), checksum %.6f\n", (long long) nq,
                        (long long) ctx, 1000.0 * ms / N, cs);
            if (f) std::fwrite(h.data(), 4, h.size(), f);
        }
    }
    if (f) std::fclose(f);
    return 0;
}
