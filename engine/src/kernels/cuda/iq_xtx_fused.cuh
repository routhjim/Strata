// iq_xtx_fused.cuh (local, HIP; generated from iq_kernels.cu's native_gu_fused_kernel and native_down_lds_kernel, whose text it repeats as
// inline bodies): one layer's routed experts in one launch.  The down work-groups follow the gate/up ones in the same dispatch and wait for
// their own expert's 16 gate/up groups.  Work-groups start in index order, so what a down group waits for is already running; a wait of
// 1.5 s traps (the engine stops rather than answer from half-computed experts).  The arithmetic is the two kernels' own.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && STRATA_EXP_LAYOUTS
namespace {
template<int TG, int NT = 256, bool SKIP_HOT = false, bool NV64_SUB16 = false, bool SUB16_64 = false>   // NT = 512 (STRATA_GU_NT512, n_embd 2048 K-quant / Q8_0 gate-up only): the same rows over 16 warps, bit-identical
__device__ __forceinline__ void xtx_gu_body(const int xBX, const int xBY, const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_tok_,
                                                              const block_q8_1* xq_, NativeExpertLayout L,
                                                              block_q8_1* hq_) {
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    static_assert(NT == 256 || (NT == 512 && !kHasGrid && TG != 40), "native_gu_fused_kernel: NT = 512 is for the K-quant and Q8_0 formats");
    constexpr int kWarps = NT / 32, kPasses = 32 / kWarps;
    // Split-bank u32 grid (IQ2_XXS=512, IQ2_XS=1024, IQ2_S=2048); IQ3_XXS=512, IQ3_S=1024 with staged sign masks.
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 2048 : (TG == 17 || TG == 21) ? 1024 : 512) : 1;
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[LDS_NT][64];
    extern __shared__ int sx_raw[];
    const int g = xBY;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    if constexpr (SKIP_HOT) { if (e1 - e0 > 8) return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TG == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TG == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TG == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TG == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TG == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = xBX * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        const int kitems = nb * F::ipb;
        if (NT == 256 && kSplit<TG> && (kitems == 80 || (NV64_SUB16 && TG == 40 && kitems == 64) || (SUB16_64 && (kitems == 64 || kitems == 128)))) {
            // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes (0 idle
            // lanes on k=64..79), halves shared activation reads, bitwise identical addition tree to warp_sum!
            const int sub = tid >> 4;
            const int t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * 16 + sub;
                const int i1 = 32 + i0;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        if constexpr (NV64_SUB16 && TG == 40) {
                            row_dot2_80_sub16<TG, NTC, true, kStageSplit, 64>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                             (const uint32_t*) sgrid);
                        } else if (kitems == 80) {
                            row_dot2_80_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                          (const uint32_t*) sgrid);
                        } else if constexpr (SUB16_64) {
                            if (kitems == 64) {
                                row_dot2_64_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                              (const uint32_t*) sgrid);
                            } else {
                                row_dot2_sub16<TG, NTC, 128, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                                (const uint32_t*) sgrid);
                            }
                        }
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                switch (cn) {
                    case 1: pass16(std::integral_constant<int, 1>{}); break;
                    case 2: pass16(std::integral_constant<int, 2>{}); break;
                    case 3: pass16(std::integral_constant<int, 3>{}); break;
                    default: pass16(std::integral_constant<int, 4>{}); break;
                }
            }
        } else {
            for (int p = 0; p < kPasses; ++p) {
                const int i0 = p * (2 * kWarps) + warp, i1 = i0 + kWarps;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TG>) {
                            const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        } else {
                            // The fallback is also instantiated for K-quant types whose DotG<TG>
                            // has no specialization (e.g. 8/12/13); use the existing Split<TG>
                            // traits, which perform the same dot arithmetic, so nvcc never forms
                            // an incomplete type here.
                            const auto rw0 = Split<TG>::load(w0, kbx, iqs, nullptr);
                            const auto rw1 = Split<TG>::load(w1, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
            float xi;
            if constexpr (SUB16_64) {
                xi = rdna23_swiglu_prod(gg, uu);
            } else {
#if defined(__HIPCC__)
                xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
                xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            }
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + xBX;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}
template<int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false>   // HALO_SUB512: the Strix Halo fast form (STRATA_HALO_Q4) also takes the sub16 rows for 32 / 64 items (a template flag, so no launch of another card changes); NT = 512 (STRATA_GU_NT512, n_embd 2048 K-quant / Q8_0 down only): the same rows over 16 warps, bit-identical
__device__ __forceinline__ void xtx_down_body(const int xBX, const int xBY, const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_dst_,
                                                              const block_q8_1* hq_, NativeExpertLayout L,
                                                              float* out_) {
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;   // write-only after pdl_wait(); keeps TD=20 at STACK:0
    using F = Fmt<TD>;
    static_assert(NT == 256 || (NT == 512 && (TD == 8 || TD == 12 || TD == 13 || TD == 14)), "native_down_lds_kernel: NT = 512 is for the K-quant and Q8_0 formats");
    constexpr int kWarps = NT / 32;
    constexpr bool kStageSplit = (TD == 16 || TD == 17 || TD == 18 || TD == 21 || TD == 22);
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17 || TD == 21) ? 1024 : (TD == 16 || TD == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];   // LDS_NT entries x hb blocks of q8_1
    const int g = xBY;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    if constexpr (SKIP_HOT) { if (e1 - e0 > 8) return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TD == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TD == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kDownSplit = kSplit<TD> || (TD == 7);
    constexpr bool kCanSub8 = kDownSplit && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 42 && TD != 20);
    const bool use_sub8 = NT == 256 && kCanSub8 && (n_items == 40 || n_items == 20 || n_items == 24 ||
                                     (NV16_SUB8 && TD == 40 && n_items == 16));
    const bool use_sub16 = NT == 256 && kCanSub16 && !use_sub8 &&
                           (n_items == 80 || n_items == 16 || n_items == 48 || (HALO_SUB512 && (n_items == 32 || n_items == 64)));
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * hb);   // the chunk's entries are contiguous
            for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
                const int r = xBX * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    if constexpr (kSplit<TD> && (TD == 20)) {
                        if (n_items == 40) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_40_sub8<TD, NTC, true, kStageSplit>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 40 || TD == 42)) {
                        if (n_items == 20 || (NV16_SUB8 && TD == 40 && n_items == 16)) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            if constexpr (NV16_SUB8 && TD == 40) {
                                if (n_items == 16) row_dot_20_sub8<TD, NTC, true, 16>(w, sh, off, NTC, slane, s);
                                else row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s);
                            } else {
                                row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s);
                            }
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        } else if constexpr (TD == 7) {
                            const auto rw = S27<7>::load(w, kbx, iqs);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += S27<7>::apply(rw, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = s[j];
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        if (slane == 0) {
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                switch (cn) {
                    case 1: pass8(std::integral_constant<int, 1>{}); break;
                    case 2: pass8(std::integral_constant<int, 2>{}); break;
                    case 3: pass8(std::integral_constant<int, 3>{}); break;
                    default: pass8(std::integral_constant<int, 4>{}); break;
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = 16 rows/pass x 4 passes = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 4);   // 0..15 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            for (int p = 0; p < 4; ++p) {
                const int r = xBX * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        float s[NTC];
                        if constexpr (TD == 8) {
                            if (n_items == 80) {
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = t16; k < n_items; k += 16) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                            if (t16 == 0) {
                                if constexpr (TD == 40) v *= sd;
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
                        }
                    }
                };
                switch (cn) {
                    case 1: pass16(std::integral_constant<int, 1>{}); break;
                    case 2: pass16(std::integral_constant<int, 2>{}); break;
                    case 3: pass16(std::integral_constant<int, 3>{}); break;
                    default: pass16(std::integral_constant<int, 4>{}); break;
                }
            }
            continue;
        }
        for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
            const int r0 = xBX * LDS_RB + p * (2 * kWarps) + warp, r1 = r0 + kWarps;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
}

__device__ unsigned g_xtx_cnt[128];   // zero at load; each call leaves it zero.  One user at a time: the main model's decode windows
#define STRATA_XFE_BODY { if (cnt == nullptr) cnt = g_xtx_cnt; (void) err;  \
    __shared__ int ok; \
    const int t = threadIdx.x; \
    int b = blockIdx.x; \
    if (b < cap * gu_n) { \
        const int g = b / gu_n; \
        if (g >= *n_groups) return; \
        xtx_gu_body<TG, 256, false, false, false>(b - g * gu_n, g, grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); \
        __threadfence(); \
        __syncthreads(); \
        if (t == 0) atomicAdd(cnt + g, 1u); \
        return; \
    } \
    b -= cap * gu_n; \
    const int g = b / dn_n; \
    if (g >= *n_groups) return; \
    if (t == 0) { \
        const uint64_t t0 = (uint64_t) wall_clock64(); \
        uint32_t iter = 0; \
        int done = 1; \
        while (__hip_atomic_load(cnt + g, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) gu_n) { \
            __builtin_amdgcn_s_sleep(1); \
            if (rdna3_spin_expired(t0, iter, nullptr, 1u)) { done = 0; break; } \
        } \
        ok = done; \
    } \
    __syncthreads(); \
    __threadfence(); \
    if (!ok) __builtin_trap(); \
    xtx_down_body<TD, 256, false, false, false>(b - g * dn_n, g, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    __syncthreads(); \
    if (t == 0 && atomicAdd(cnt + cap + g, 1u) == (unsigned) (dn_n - 1)) { \
        atomicExch(cnt + cap + g, 0u); \
        atomicExch(cnt + g, 0u); \
    } \
}
// W<n>: the compiler is asked for at least n waves a SIMD (fewer registers a wave, more work-groups resident; 1536 registers a SIMD)
template <int TG, int TD>
__global__ void __launch_bounds__(256) xtx_fused_w0(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
        const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq, float* out, unsigned* cnt, unsigned* err, int cap, int gu_n, int dn_n) STRATA_XFE_BODY
template <int TG>
__global__ void __launch_bounds__(256) xtx_gu_w0(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
        const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq) {
    if ((int) blockIdx.y >= *n_groups) return;
    xtx_gu_body<TG, 256, false, false, false>(blockIdx.x, blockIdx.y, grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq);
}
template <int TD>
__global__ void __launch_bounds__(256) xtx_dn_w0(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
        const block_q8_1* hq, NativeExpertLayout L, float* out) {
    if ((int) blockIdx.y >= *n_groups) return;
    xtx_down_body<TD, 256, false, false, false>(blockIdx.x, blockIdx.y, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template <int TG, int TD>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12))) xtx_fused_w12(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
        const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq, float* out, unsigned* cnt, unsigned* err, int cap, int gu_n, int dn_n) STRATA_XFE_BODY
template <int TG>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12))) xtx_gu_w12(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
        const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq) {
    if ((int) blockIdx.y >= *n_groups) return;
    xtx_gu_body<TG, 256, false, false, false>(blockIdx.x, blockIdx.y, grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq);
}
template <int TD>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12))) xtx_dn_w12(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
        const block_q8_1* hq, NativeExpertLayout L, float* out) {
    if ((int) blockIdx.y >= *n_groups) return;
    xtx_down_body<TD, 256, false, false, false>(blockIdx.x, blockIdx.y, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
#undef STRATA_XFE_BODY
// STRATA_XTX_FUSE & 32768: the shared expert's SwiGLU, its q8_1 quantization and its Q8_0 down rows (native_swiglu_quantize_q8_1 and
// rdna_q80_seg_kernel's arithmetic) as 32 more work-groups of a routed expert launch.  Its gate / up values come from the router's launch, so
// nothing is waited for.  Each group quantizes the window's h (16 blocks a token) into its own LDS, then computes 64 rows, one wave a row.
struct XtxShared { const float *gate, *up; const uint8_t* down; float* out; int n_tok, front; };
__device__ __forceinline__ float xtx_wsum32(float v) {
#define XTX_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += XTX_DPP(v, 0x161);
    v += XTX_DPP(v, 0x162);
    v += XTX_DPP(v, 0x164);
    v += XTX_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef XTX_DPP
    return v;
}
__device__ __forceinline__ void xtx_shared_body(const int sb, const XtxShared& S) {
    typedef uint32_t u32_a2 __attribute__((aligned(2), may_alias));
    extern __shared__ int sx_raw[];
    block_q8_1* hx = (block_q8_1*) sx_raw;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int b = warp; b < S.n_tok * 16; b += 8) {
        const float gi = S.gate[b * 32 + lane];
        const float xi = (gi / (1.0f + __expf(-gi))) * S.up[b * 32 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = q8_1_finite(amax / 127.0f);
        hx[b].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) hx[b].ds = q8_1_ds(d, sum);   // (the down rows read only d)
    }
    __syncthreads();
    auto rows = [&](auto ntc) {
        constexpr int NC = decltype(ntc)::value;
        for (int p = 0; p < 8; ++p) {
            const int row = sb * 64 + p * 8 + warp;
            const uint8_t* w = S.down + (size_t) row * 16 * 34 + (lane >> 2) * 34;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                const uint8_t* wb = w + st * 8 * 34;
                const float wd = __half2float(*(const __half*) wb);
                const int q0 = (int) *(const u32_a2*) (wb + 2 + (lane & 3) * 8), q1 = (int) *(const u32_a2*) (wb + 6 + (lane & 3) * 8);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const block_q8_1* xb = hx + c * 16 + st * 8 + (lane >> 2);
                    const int* qp = (const int*) (xb->qs + (lane & 3) * 8);
                    int s = __builtin_amdgcn_sudot4(true, q0, true, qp[0], 0, false);
                    s = __builtin_amdgcn_sudot4(true, q1, true, qp[1], s, false);
                    acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = xtx_wsum32(acc[c]);
                if (lane == 0) S.out[(size_t) c * 2048 + row] = v;
            }
        }
    };
    switch (S.n_tok) {
        case 1: rows(std::integral_constant<int, 1>{}); break;
        case 2: rows(std::integral_constant<int, 2>{}); break;
        case 3: rows(std::integral_constant<int, 3>{}); break;
        case 4: rows(std::integral_constant<int, 4>{}); break;
        case 5: rows(std::integral_constant<int, 5>{}); break;
        case 6: rows(std::integral_constant<int, 6>{}); break;
        case 7: rows(std::integral_constant<int, 7>{}); break;
        default: rows(std::integral_constant<int, 8>{}); break;
    }
}
// grid (16, cap + 2) for gate/up, (32, cap + 1) for down: the block rows past (front: before) the groups' are the shared expert's
#define STRATA_XSH_ROW(NX, NR) \
    int g = (int) blockIdx.y; \
    const int sr = S.front ? g : g - ((int) gridDim.y - (NR)); \
    if (sr >= 0 && sr < (NR)) { xtx_shared_body(sr * (NX) + (int) blockIdx.x, S); return; } \
    if (S.front) g -= (NR); \
    if (g >= *n_groups) return;
#define STRATA_XSH(SUF, ATTR) \
template <int TG> __global__ void __launch_bounds__(256) ATTR xtx_gu_sh_##SUF(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, \
        const int32_t* ent_tok, const block_q8_1* xq, NativeExpertLayout L, block_q8_1* hq, XtxShared S) { \
    STRATA_XSH_ROW(16, 2) \
    xtx_gu_body<TG, 256, false, false, false>(blockIdx.x, g, grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); \
} \
template <int TD> __global__ void __launch_bounds__(256) ATTR xtx_dn_sh_##SUF(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, \
        const int32_t* ent_dst, const block_q8_1* hq, NativeExpertLayout L, float* out, XtxShared S) { \
    STRATA_XSH_ROW(32, 1) \
    xtx_down_body<TD, 256, false, false, false>(blockIdx.x, g, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
}
// STRATA_XTX_FUSE & 1048576: the combine (native_moe.cu's combine<true, true>: the weighted parts plus the gated shared row) in the down launch.
// Block x of every expert writes rows [64 x, 64 x + 64); the LAST of them to finish combines those rows (no block waits).
__device__ unsigned g_xtx_cmb_cnt[32];   // zero at load; each launch leaves it zero
template <int TD>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12))) xtx_dn_cmb_w12(const unsigned long long* grp_ptr, const int32_t* grp_start,
        const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, NativeExpertLayout L, float* out, XtxCombine B) {
    const int bx = blockIdx.x, ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    xtx_down_body<TD, 256, false, false, false>(bx, blockIdx.y, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = __hip_atomic_fetch_add(g_xtx_cmb_cnt + bx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned) (ng - 1);
        if (last) __hip_atomic_store(g_xtx_cmb_cnt + bx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int row = bx * 64 + (threadIdx.x & 63);
    for (int t = threadIdx.x >> 6; t < B.n_tok; t += 4) {
        const volatile float* p = B.parts + (size_t) t * 8 * 2048 + row;
        float sum = (0.0f + p[0]) * B.weights[t * 8];
#pragma unroll
        for (int e = 1; e < 8; ++e) sum = fmaf(p[(size_t) e * 2048], B.weights[t * 8 + e], sum);
        {
#pragma clang fp contract(off)
            const float g = 1.0f / (1.0f + __expf(-B.sg[t]));
            const float sh = B.shared[(size_t) t * 2048 + row] * g;
            sum += sh;
        }
        B.out[(size_t) t * 2048 + row] = sum;
    }
}
STRATA_XSH(w0, )
STRATA_XSH(w12, __attribute__((amdgpu_waves_per_eu(12))))
#undef STRATA_XSH
#undef STRATA_XSH_ROW
}  // namespace
#endif
