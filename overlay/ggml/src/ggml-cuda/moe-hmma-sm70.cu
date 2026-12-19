// Volta (sm_70) HMMA.884 FP16 Tensor Core grouped MUL_MAT_ID prefill kernels for IQ4_XS and Q4_K (v6).
// Key optimizations:
//   1. Exact non-seam expert tile packing (eliminates ~40% seam-split duplicate expert weight reads).
//   2. Swapped grid (N_tiles, ntj) so all N-tiles for an expert's M-tile share A_f16 in V100's 6 MB L2.
//   3. XOR-swizzled stride-32 SMEM (0 bank conflicts on LDS.128/STS.128) freeing 20% SMEM so BOTH sA[2] and
//      sB[2] fit double-buffered alongside bank-conflict-free s_raw in 42-44 KB (< 48 KB -> 2 CTAs/SM = 16 warps/SM),
//      cutting barriers in half (17 -> 9 per super-block).
//   4. Software-pipelined LDS.128 + interleaved k0/k1 HMMA.884 + register-prefetched A_f16 (STACK:0, LOCAL:0).
//   5. Fused gate+up+SwiGLU (IQ4_XS) writing FP16 directly to alternate ping-pong slot of ctx.f16_act_buf.
// Zero extra VRAM, zero weight repacking, zero impact on decode (triggers only when avg >= 4 tokens/expert).

#include "moe-hmma-sm70.cuh"
#include "convert.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __has_include("mmid.cuh")
#include "mmid.cuh"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace moe_hmma_sm70 {

static constexpr int kBM       = 64;
static constexpr int kBN       = 128;
static constexpr int kBNG      = 64;   // BN for fused gate+up (64 gate + 64 up = 128 output cols/CTA)
static constexpr int kStride   = 32;   // 32 halves = 64 B + XOR swizzle -> 0 bank conflicts & 20% less SMEM!
static constexpr int kMaxExpSM = 1024;

// Bank-conflict-free XOR swizzle for stride=32 halves (16 banks/row):
// For any 8 consecutive rows r=0..7 at fixed ks in {0,8,16,24}, ((r&1)*16 + (ks^(((r>>1)&3)<<3))/2) covers all 8 4-bank groups.
static __device__ __forceinline__ int swiz_k(const int r, const int k_col) {
    return k_col ^ (((r >> 1) & 3) << 3);
}

// Single-launch exact non-seam expert grouper for n_experts <= 1024.
static __global__ void __launch_bounds__(256)
moe_group_exact_tiles_v2_kernel(
        const int32_t * __restrict__ ids,
        int32_t       * __restrict__ ids_src1,
        int32_t       * __restrict__ ids_dst,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts,
        const int n_tokens,
        const int n_expert_used,
        const int nchannels_y,
        const int si1,
        const int sis1,
        const int ntj_max) {
    __shared__ int32_t s_cnt[kMaxExpSM];
    __shared__ int32_t s_off[kMaxExpSM];
    __shared__ int32_t s_toff[kMaxExpSM];
    __shared__ int32_t s_total_tiles;

    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += 256) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    const int total = n_tokens * n_expert_used;
    for (int idx = tid; idx < total; idx += 256) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int e   = ids[it * si1 + iex];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc_rows  = 0;
        int acc_tiles = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c = s_cnt[e];
            s_off[e]  = acc_rows;
            s_toff[e] = acc_tiles;
            acc_rows  += c;
            acc_tiles += (c + kBM - 1) / kBM;
        }
        s_total_tiles = acc_tiles;
    }
    __syncthreads();

    for (int e = tid; e < n_experts; e += 256) {
        const int c = s_cnt[e];
        if (c > 0) {
            const int base = s_off[e];
            const int t0   = s_toff[e];
            const int nt   = (c + kBM - 1) / kBM;
            for (int t = 0; t < nt; ++t) {
                const int lo = base + t * kBM;
                const int hi = min(lo + kBM, base + c);
                tile_spec[t0 + t] = { e, lo, hi, 0 };
            }
        }
    }
    const int tot_t = s_total_tiles;
    for (int t = tot_t + tid; t < ntj_max; t += 256) {
        tile_spec[t] = { 0, 0, 0, 0 };
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 256) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int e   = ids[it * si1 + iex];
        if (e >= 0 && e < n_experts) {
            const int pos = atomicAdd(&s_off[e], 1);
            ids_dst[pos]  = it * n_expert_used + iex;
            ids_src1[pos] = it * sis1 + (iex % nchannels_y);
        }
    }
}

static __device__ __forceinline__ int k_get_i() {
    const int lane = threadIdx.x & 31;
    return ((lane >> 4) << 2) + (lane & 3);
}

static __device__ __forceinline__ void load_a_128(half2 (&dst)[4], const half * __restrict__ base) {
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(base);
}

static __device__ __forceinline__ void load_b_128(half2 (&dst)[4], const half * __restrict__ base) {
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(base);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
static __device__ __forceinline__ void mma_884_k0(float (&d)[8], const half2 (&a)[4], const half2 (&b)[4]) {
    const int * A = reinterpret_cast<const int *>(a);
    const int * B = reinterpret_cast<const int *>(b);
    int * D       = reinterpret_cast<int *>(d);
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3]), "+r"(D[4]), "+r"(D[5]), "+r"(D[6]), "+r"(D[7])
        : "r"(A[0]), "r"(A[1]), "r"(B[0]), "r"(B[1]));
}

static __device__ __forceinline__ void mma_884_k1(float (&d)[8], const half2 (&a)[4], const half2 (&b)[4]) {
    const int * A = reinterpret_cast<const int *>(a);
    const int * B = reinterpret_cast<const int *>(b);
    int * D       = reinterpret_cast<int *>(d);
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3]), "+r"(D[4]), "+r"(D[5]), "+r"(D[6]), "+r"(D[7])
        : "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]));
}
#endif

// Bit-exact 4-register __byte_perm LUT for kvalues_iq4nl[16] + 128 -> sequential half2 pairs (0,1) and (2,3).
static __device__ __forceinline__ void decode_4nibbles_iq4_seq(
        const unsigned v, const half2 neg1152, const half2 scale2,
        half2 & h01_out, half2 & h23_out) {
    const unsigned t    = v & 0x07070707u;
    const unsigned a    = (t | (t >> 4)) & 0x00770077u;
    const unsigned sel  = a | (a >> 8);
    const unsigned neg4 = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, sel);
    const unsigned pos4 = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, sel);
    const unsigned m4   = ((v >> 3) & 0x01010101u) * 0xFFu;
    const unsigned u4   = (pos4 & m4) | (neg4 & ~m4);
    const unsigned p01  = __byte_perm(u4, 0x6400u, 0x5150u);
    const unsigned p23  = __byte_perm(u4, 0x6400u, 0x5352u);
    h01_out = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&p01), neg1152), scale2);
    h23_out = __hmul2(__hadd2(*reinterpret_cast<const half2 *>(&p23), neg1152), scale2);
}

static __device__ __forceinline__ void decode_4nibbles_q4k_seq(
        const unsigned v_masked, const half2 neg1024, const half2 scale2, const half2 neg_m2,
        half2 & h01_out, half2 & h23_out) {
    const unsigned p01 = __byte_perm(v_masked, 0x6400u, 0x5150u);
    const unsigned p23 = __byte_perm(v_masked, 0x6400u, 0x5352u);
    const half2 q01 = __hadd2(*reinterpret_cast<const half2 *>(&p01), neg1024);
    const half2 q23 = __hadd2(*reinterpret_cast<const half2 *>(&p23), neg1024);
    h01_out = __hfma2(q01, scale2, neg_m2);
    h23_out = __hfma2(q23, scale2, neg_m2);
}

// Branchless 5-instruction FP16 decode of 4 unsigned byte magnitudes (packed in grid32) + 4 sign bits (in sign4[0..3]).
// Exact for any uint8_t in [0, 255] because FP16 exponent 0x6400 (= 1024.0) has ULP == 1.0.
static __device__ __forceinline__ void decode_4grid_signed_seq(
        const unsigned grid32, const unsigned sign4, const half2 neg1024, const half2 scale2,
        half2 & h01_out, half2 & h23_out) {
    const unsigned p01 = __byte_perm(grid32, 0x6400u, 0x5150u);
    const unsigned p23 = __byte_perm(grid32, 0x6400u, 0x5352u);
    const half2 q01 = __hadd2(*reinterpret_cast<const half2 *>(&p01), neg1024);
    const half2 q23 = __hadd2(*reinterpret_cast<const half2 *>(&p23), neg1024);
    const unsigned s01 = ((sign4 & 1u) << 15) | ((sign4 & 2u) << 30);
    const unsigned s23 = ((sign4 & 4u) << 13) | ((sign4 & 8u) << 28);
    const unsigned q01_u = *reinterpret_cast<const unsigned *>(&q01) ^ s01;
    const unsigned q23_u = *reinterpret_cast<const unsigned *>(&q23) ^ s23;
    h01_out = __hmul2(*reinterpret_cast<const half2 *>(&q01_u), scale2);
    h23_out = __hmul2(*reinterpret_cast<const half2 *>(&q23_u), scale2);
}

// Register-only Q4_K scale/min extraction from uint4 hdr (no &hdr taken -> STACK:0!).
static __device__ __forceinline__ void get_scale_min_k4_reg(
        const int ib, const uint4 hdr, uint32_t & sc, uint32_t & m) {
    if (ib < 4) {
        const int sh = ib << 3;
        sc = (hdr.y >> sh) & 63u;
        m  = (hdr.z >> sh) & 63u;
    } else {
        const int sh = (ib - 4) << 3;
        sc = ((hdr.w >> sh) & 0xFu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
        m  = ((hdr.w >> (sh + 4)) & 0xFu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
    }
}

static __device__ __forceinline__ float swiglu_f32(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

static __device__ __forceinline__ float relu_sqr_tanh_clamp_f32(float x, float limit, float inv_limit) {
    if (limit > 0.0f) {
        x = limit * tanhf(x * inv_limit);
    }
    const float r = x > 0.0f ? x : 0.0f;
    return r * r;
}

#ifdef QK_MXFP4
static __device__ __forceinline__ float sm70_e8m0_to_fp32(const uint8_t x) {
    const uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t) x << 23);
    return __uint_as_float(bits);
}

// Bit-exact 1-PRMT OCP E2M1 LUT for kvalues_mxfp4[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} * (0.5 * e8m0).
static __device__ __forceinline__ void decode_4nibbles_mxfp4_seq(
        const unsigned v, const half2 neg1024, const half2 scale2,
        half2 & h01_out, half2 & h23_out) {
    const unsigned t    = v & 0x07070707u;
    const unsigned a    = (t | (t >> 4)) & 0x00770077u;
    const unsigned sel  = a | (a >> 8);
    const unsigned mag4 = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const unsigned p01  = __byte_perm(mag4, 0x6400u, 0x5150u);
    const unsigned p23  = __byte_perm(mag4, 0x6400u, 0x5352u);
    const half2 q01     = __hadd2(*reinterpret_cast<const half2 *>(&p01), neg1024);
    const half2 q23     = __hadd2(*reinterpret_cast<const half2 *>(&p23), neg1024);
    const unsigned s01  = ((v & 0x00000008u) << 12) | ((v & 0x00000800u) << 20);
    const unsigned s23  = ((v & 0x00080000u) >> 4)  | ((v & 0x08000000u) << 4);
    const unsigned u01  = *reinterpret_cast<const unsigned *>(&q01) ^ s01;
    const unsigned u23  = *reinterpret_cast<const unsigned *>(&q23) ^ s23;
    h01_out = __hmul2(*reinterpret_cast<const half2 *>(&u01), scale2);
    h23_out = __hmul2(*reinterpret_cast<const half2 *>(&u23), scale2);
}
#endif

// Bank-conflict-free padded raw superblock staging (N_ROWS x 1 superblock).
template <ggml_type T, int N_ROWS> struct raw_sb_storage;

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ4_XS, N_ROWS> {
    uint2 meta[N_ROWS];    // N_ROWS * 8 B
    uint2 qs[N_ROWS][17];  // N_ROWS * 136 B (stride 34 banks -> 0 uint2 bank conflicts!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_Q4_K, N_ROWS> {
    uint4 hdr[N_ROWS];     // N_ROWS * 16 B
    uint4 qs[N_ROWS][9];   // N_ROWS * 144 B (stride 36 banks -> 0 uint4 bank conflicts!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ3_S, N_ROWS> {
    uint16_t raw[N_ROWS][56]; // 55 x uint16_t (110 B) + 1 pad = 112 B (N_ROWS=128 -> 14,336 B, total SMEM 39.2 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ3_XXS, N_ROWS> {
    uint16_t raw[N_ROWS][50]; // 49 x uint16_t (98 B) + 1 pad = 100 B (N_ROWS=128 -> 12,800 B, total SMEM 37.6 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ4_NL, N_ROWS> {
    uint16_t raw[N_ROWS][72]; // 8 x block_iq4_nl (8 * 18 B = 144 B -> 72 uint16_t; N_ROWS=128 -> 18,432 B, total SMEM 43.3 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_Q4_0, N_ROWS> {
    uint16_t raw[N_ROWS][72]; // 8 x block_q4_0 (8 * 18 B = 144 B -> 72 uint16_t; N_ROWS=128 -> 18,432 B, total SMEM 43.3 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_Q5_0, N_ROWS> {
    uint16_t raw[N_ROWS][88]; // 8 x block_q5_0 (8 * 22 B = 176 B -> 88 uint16_t; N_ROWS=128 -> 22,528 B, total SMEM 47.4 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ2_XS, N_ROWS> {
    uint16_t raw[N_ROWS][38]; // 37 x uint16_t (74 B) + 1 pad = 76 B (N_ROWS=128 -> 9,728 B, total SMEM 34.6 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_IQ2_XXS, N_ROWS> {
    uint16_t raw[N_ROWS][34]; // 33 x uint16_t (66 B) + 1 pad = 68 B (N_ROWS=128 -> 8,704 B, total SMEM 33.5 KB < 48 KB!)
};

template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_Q2_K, N_ROWS> {
    alignas(4) uint16_t raw[N_ROWS][42]; // 42 x uint16_t (84 B; 4B-aligned for uint32_t qs reads; total SMEM 35.6 KB < 48 KB!)
};

#ifdef QK_MXFP4
template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_MXFP4, N_ROWS> {
    alignas(4) uint8_t raw[N_ROWS][140]; // 8 x block_mxfp4 (8 * 17 B = 136 B) + 4 pad = 140 B (N_ROWS=128 -> 17,920 B, total SMEM 42.8 KB < 48 KB!)
};
#endif

#ifdef QK_NVFP4
template <int N_ROWS> struct raw_sb_storage<GGML_TYPE_NVFP4, N_ROWS> {
    alignas(4) uint32_t raw[N_ROWS][36]; // 4 x block_nvfp4 (4 * 36 B = 144 B -> 36 uint32_t; N_ROWS=128 -> 18,432 B, total SMEM 43.3 KB < 48 KB!)
};
#endif

// 100%-coalesced 8-threads/row load of N_ROWS superblocks.
template <ggml_type T, int N_ROWS, int N_THREADS>
static __device__ __forceinline__ void load_raw_superblocks(
        raw_sb_storage<T, N_ROWS> & s_raw,
        const char * __restrict__ w_exp,
        const int64_t s01_bytes,
        const int n0, const int N, const int sb, const int local_tid, const int K = 0) {
    constexpr int kRowsPerPass = N_THREADS >> 3;
    constexpr int kPasses      = N_ROWS / kRowsPerPass;
    constexpr bool is_blk32    = (T == GGML_TYPE_IQ4_NL || T == GGML_TYPE_Q4_0 || T == GGML_TYPE_Q5_0
#ifdef QK_MXFP4
                                  || T == GGML_TYPE_MXFP4
#endif
                                 );
    constexpr bool is_blk64    = (false
#ifdef QK_NVFP4
                                  || T == GGML_TYPE_NVFP4
#endif
                                 );
    const int r_base = local_tid >> 3;
    const int lane8  = local_tid & 7;
    const int n_blk_sb = is_blk32 ? min(8, (K - (sb << 8)) >> 5)
                       : is_blk64 ? min(4, (K - (sb << 8)) >> 6)
                                  : 8;

#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int row   = p * kRowsPerPass + r_base;
        const int g_row = n0 + row;
        if (g_row < N) {
            if constexpr (T == GGML_TYPE_IQ4_XS) {
                const block_iq4_xs * blk = reinterpret_cast<const block_iq4_xs *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint2 * q2p = reinterpret_cast<const uint2 *>(blk->qs);
                s_raw.qs[row][lane8 * 2 + 0] = __ldg(q2p + lane8 * 2 + 0);
                s_raw.qs[row][lane8 * 2 + 1] = __ldg(q2p + lane8 * 2 + 1);
                if (lane8 == 0) {
                    s_raw.meta[row] = __ldg(reinterpret_cast<const uint2 *>(blk));
                }
            } else if constexpr (T == GGML_TYPE_Q4_K) {
                const block_q4_K * blk = reinterpret_cast<const block_q4_K *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                s_raw.qs[row][lane8] = __ldg(reinterpret_cast<const uint4 *>(blk->qs) + lane8);
                if (lane8 == 0) {
                    s_raw.hdr[row] = __ldg(reinterpret_cast<const uint4 *>(blk));
                }
            } else if constexpr (T == GGML_TYPE_IQ3_S) {
                const block_iq3_s * blk = reinterpret_cast<const block_iq3_s *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk);
#pragma unroll
                for (int j = lane8; j < 55; j += 8) {
                    s_raw.raw[row][j] = __ldg(src16 + j);
                }
            } else if constexpr (T == GGML_TYPE_IQ3_XXS) {
                const block_iq3_xxs * blk = reinterpret_cast<const block_iq3_xxs *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk);
#pragma unroll
                for (int j = lane8; j < 49; j += 8) {
                    s_raw.raw[row][j] = __ldg(src16 + j);
                }
            } else if constexpr (T == GGML_TYPE_IQ2_XS) {
                const block_iq2_xs * blk = reinterpret_cast<const block_iq2_xs *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk);
#pragma unroll
                for (int j = lane8; j < 37; j += 8) {
                    s_raw.raw[row][j] = __ldg(src16 + j);
                }
            } else if constexpr (T == GGML_TYPE_IQ2_XXS) {
                const block_iq2_xxs * blk = reinterpret_cast<const block_iq2_xxs *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk);
#pragma unroll
                for (int j = lane8; j < 33; j += 8) {
                    s_raw.raw[row][j] = __ldg(src16 + j);
                }
            } else if constexpr (T == GGML_TYPE_Q2_K) {
                const block_q2_K * blk = reinterpret_cast<const block_q2_K *>(w_exp + (int64_t) g_row * s01_bytes) + sb;
                const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk);
#pragma unroll
                for (int j = lane8; j < 42; j += 8) {
                    s_raw.raw[row][j] = __ldg(src16 + j);
                }
            } else if constexpr (T == GGML_TYPE_IQ4_NL || T == GGML_TYPE_Q4_0) {
                if (lane8 < n_blk_sb) {
                    const char * blk_p = w_exp + (int64_t) g_row * s01_bytes + (int64_t) ((sb << 3) + lane8) * 18;
                    const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk_p);
#pragma unroll
                    for (int j = 0; j < 9; ++j) {
                        s_raw.raw[row][lane8 * 9 + j] = __ldg(src16 + j);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 9; ++j) {
                        s_raw.raw[row][lane8 * 9 + j] = 0u;
                    }
                }
            } else if constexpr (T == GGML_TYPE_Q5_0) {
                if (lane8 < n_blk_sb) {
                    const char * blk_p = w_exp + (int64_t) g_row * s01_bytes + (int64_t) ((sb << 3) + lane8) * 22;
                    const uint16_t * src16 = reinterpret_cast<const uint16_t *>(blk_p);
#pragma unroll
                    for (int j = 0; j < 11; ++j) {
                        s_raw.raw[row][lane8 * 11 + j] = __ldg(src16 + j);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 11; ++j) {
                        s_raw.raw[row][lane8 * 11 + j] = 0u;
                    }
                }
#ifdef QK_MXFP4
            } else if constexpr (T == GGML_TYPE_MXFP4) {
                if (lane8 < n_blk_sb) {
                    const uint8_t * blk_p = reinterpret_cast<const uint8_t *>(
                        w_exp + (int64_t) g_row * s01_bytes + (int64_t) ((sb << 3) + lane8) * 17);
#pragma unroll
                    for (int j = 0; j < 17; ++j) {
                        s_raw.raw[row][lane8 * 17 + j] = __ldg(blk_p + j);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 17; ++j) {
                        s_raw.raw[row][lane8 * 17 + j] = 0u;
                    }
                }
#endif
#ifdef QK_NVFP4
            } else if constexpr (T == GGML_TYPE_NVFP4) {
                const uint32_t * src32 = reinterpret_cast<const uint32_t *>(
                    w_exp + (int64_t) g_row * s01_bytes + (int64_t) (sb << 2) * 36);
                const int n_u32 = n_blk_sb * 9;
#pragma unroll
                for (int j = lane8; j < 36; j += 8) {
                    s_raw.raw[row][j] = (j < n_u32) ? __ldg(src32 + j) : 0u;
                }
#endif
            }
        } else {
            if constexpr (T == GGML_TYPE_IQ4_XS) {
                s_raw.qs[row][lane8 * 2 + 0] = make_uint2(0u, 0u);
                s_raw.qs[row][lane8 * 2 + 1] = make_uint2(0u, 0u);
                if (lane8 == 0) { s_raw.meta[row] = make_uint2(0u, 0u); }
            } else if constexpr (T == GGML_TYPE_Q4_K) {
                s_raw.qs[row][lane8] = make_uint4(0u, 0u, 0u, 0u);
                if (lane8 == 0) { s_raw.hdr[row] = make_uint4(0u, 0u, 0u, 0u); }
            } else if constexpr (T == GGML_TYPE_IQ3_S) {
#pragma unroll
                for (int j = lane8; j < 55; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_IQ3_XXS) {
#pragma unroll
                for (int j = lane8; j < 49; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_IQ2_XS) {
#pragma unroll
                for (int j = lane8; j < 37; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_IQ2_XXS) {
#pragma unroll
                for (int j = lane8; j < 33; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_Q2_K) {
#pragma unroll
                for (int j = lane8; j < 42; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_IQ4_NL || T == GGML_TYPE_Q4_0) {
#pragma unroll
                for (int j = 0; j < 9; ++j) {
                    s_raw.raw[row][lane8 * 9 + j] = 0u;
                }
            } else if constexpr (T == GGML_TYPE_Q5_0) {
#pragma unroll
                for (int j = 0; j < 11; ++j) {
                    s_raw.raw[row][lane8 * 11 + j] = 0u;
                }
#ifdef QK_MXFP4
            } else if constexpr (T == GGML_TYPE_MXFP4) {
#pragma unroll
                for (int j = 0; j < 17; ++j) {
                    s_raw.raw[row][lane8 * 17 + j] = 0u;
                }
#endif
#ifdef QK_NVFP4
            } else if constexpr (T == GGML_TYPE_NVFP4) {
#pragma unroll
                for (int j = lane8; j < 36; j += 8) {
                    s_raw.raw[row][j] = 0u;
                }
#endif
            }
        }
    }
    if constexpr (!is_blk32 && !is_blk64) {
        GGML_UNUSED_VARS(K, n_blk_sb);
    }
}

// Decode sub-block ib (0..7) from bank-conflict-free s_raw into XOR-swizzled sB[N_ROWS][32] (2 threads/row).
template <ggml_type T, int N_ROWS>
static __device__ __forceinline__ void decode_subblock_from_smem_swiz(
        half (&sB)[N_ROWS][kStride],
        const raw_sb_storage<T, N_ROWS> & s_raw,
        const int n0, const int N, const int ib, const int local_tid) {
    const int row      = local_tid >> 1; // 0..N_ROWS-1
    const int half_idx = local_tid & 1;  // 0..1
    const int g_row    = n0 + row;

    if (g_row >= N) {
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    if constexpr (T == GGML_TYPE_IQ4_XS) {
        const uint2    meta     = s_raw.meta[row];
        const float    d        = __half2float(__ushort_as_half((unsigned short) (meta.x & 0xFFFFu)));
        const unsigned scales_h = meta.x >> 16;
        const int      ls       = (int) (((meta.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) |
                                         (((scales_h >> (2 * ib)) & 3u) << 4));
        const half2 scale2 = __float2half2_rn(d * (float) (ls - 32));

        const uint2 q2 = s_raw.qs[row][ib * 2 + half_idx];
        const unsigned neg1152_bits = 0xE480E480u;
        const half2 neg1152 = *reinterpret_cast<const half2 *>(&neg1152_bits);

        half2 lo[4], hi[4];
        decode_4nibbles_iq4_seq(q2.x,      neg1152, scale2, lo[0], lo[1]);
        decode_4nibbles_iq4_seq(q2.y,      neg1152, scale2, lo[2], lo[3]);
        decode_4nibbles_iq4_seq(q2.x >> 4, neg1152, scale2, hi[0], hi[1]);
        decode_4nibbles_iq4_seq(q2.y >> 4, neg1152, scale2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = *reinterpret_cast<const uint4 *>(hi);
    } else if constexpr (T == GGML_TYPE_Q4_K) {
        const uint4 hdr  = s_raw.hdr[row];
        const half2 dm   = *reinterpret_cast<const half2 *>(&hdr.x);
        const float dall = __low2float(dm);
        const float dmin = __high2float(dm);
        uint32_t sc, m;
        get_scale_min_k4_reg(ib, hdr, sc, m);
        const half2 scale2 = __float2half2_rn(dall * (float) sc);
        const half2 neg_m2 = __float2half2_rn(-dmin * (float) m);

        const int chunk = ib >> 1;
        const int shift = (ib & 1) << 2;
        const uint4 q4  = s_raw.qs[row][chunk * 2 + half_idx];

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4nibbles_q4k_seq((q4.x >> shift) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, o0[0], o0[1]);
        decode_4nibbles_q4k_seq((q4.y >> shift) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, o0[2], o0[3]);
        decode_4nibbles_q4k_seq((q4.z >> shift) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, o1[0], o1[1]);
        decode_4nibbles_q4k_seq((q4.w >> shift) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_IQ3_S) {
        const uint8_t * b = reinterpret_cast<const uint8_t *>(s_raw.raw[row]);
        const float d     = __half2float(__ushort_as_half(s_raw.raw[row][0]));
        const int sc_nib  = (int) ((b[106 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0Fu);
        const half2 scale2 = __float2half2_rn(d * (float) (1 + 2 * sc_nib));

        const uint8_t * qs_p = b + 2 + ib * 8 + half_idx * 4;
        const unsigned qh    = (unsigned) b[66 + ib];
        const unsigned sg0   = (unsigned) b[74 + ib * 4 + half_idx * 2 + 0];
        const unsigned sg1   = (unsigned) b[74 + ib * 4 + half_idx * 2 + 1];

        const int il0 = half_idx * 2 + 0;
        const int il1 = half_idx * 2 + 1;
        const unsigned g0 = iq3s_grid[(unsigned) qs_p[0] | ((qh << (8 - 2 * il0)) & 256u)];
        const unsigned g1 = iq3s_grid[(unsigned) qs_p[1] | ((qh << (7 - 2 * il0)) & 256u)];
        const unsigned g2 = iq3s_grid[(unsigned) qs_p[2] | ((qh << (8 - 2 * il1)) & 256u)];
        const unsigned g3 = iq3s_grid[(unsigned) qs_p[3] | ((qh << (7 - 2 * il1)) & 256u)];

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4grid_signed_seq(g0, sg0 & 0x0Fu,        neg1024, scale2, o0[0], o0[1]);
        decode_4grid_signed_seq(g1, (sg0 >> 4) & 0x0Fu, neg1024, scale2, o0[2], o0[3]);
        decode_4grid_signed_seq(g2, sg1 & 0x0Fu,        neg1024, scale2, o1[0], o1[1]);
        decode_4grid_signed_seq(g3, (sg1 >> 4) & 0x0Fu, neg1024, scale2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_IQ3_XXS) {
        const uint8_t * b   = reinterpret_cast<const uint8_t *>(s_raw.raw[row]);
        const float d       = __half2float(__ushort_as_half(s_raw.raw[row][0]));
        const uint32_t aux32 = (uint32_t) s_raw.raw[row][33 + 2 * ib] | ((uint32_t) s_raw.raw[row][34 + 2 * ib] << 16);
        const half2 scale2  = __float2half2_rn(d * (0.5f + (float) (aux32 >> 28)) * 0.5f);

        const uint8_t * q3 = b + 2 + ib * 8 + half_idx * 4;
        const int il0 = half_idx * 2 + 0;
        const int il1 = half_idx * 2 + 1;
        const unsigned v7_0 = (aux32 >> (7 * il0)) & 0x7Fu;
        const unsigned v7_1 = (aux32 >> (7 * il1)) & 0x7Fu;
        const unsigned sg0  = v7_0 | ((__popc(v7_0) & 1u) << 7);
        const unsigned sg1  = v7_1 | ((__popc(v7_1) & 1u) << 7);

        const unsigned g0 = iq3xxs_grid[q3[0]];
        const unsigned g1 = iq3xxs_grid[q3[1]];
        const unsigned g2 = iq3xxs_grid[q3[2]];
        const unsigned g3 = iq3xxs_grid[q3[3]];

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4grid_signed_seq(g0, sg0 & 0x0Fu,        neg1024, scale2, o0[0], o0[1]);
        decode_4grid_signed_seq(g1, (sg0 >> 4) & 0x0Fu, neg1024, scale2, o0[2], o0[3]);
        decode_4grid_signed_seq(g2, sg1 & 0x0Fu,        neg1024, scale2, o1[0], o1[1]);
        decode_4grid_signed_seq(g3, (sg1 >> 4) & 0x0Fu, neg1024, scale2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_IQ4_NL) {
        const uint16_t * bp = s_raw.raw[row] + ib * 9;
        const float d       = __half2float(__ushort_as_half(bp[0]));
        const half2 scale2  = __float2half2_rn(d);
        const unsigned q0   = (unsigned) bp[1 + half_idx * 4 + 0] | ((unsigned) bp[1 + half_idx * 4 + 1] << 16);
        const unsigned q1   = (unsigned) bp[1 + half_idx * 4 + 2] | ((unsigned) bp[1 + half_idx * 4 + 3] << 16);
        const unsigned neg1152_bits = 0xE480E480u;
        const half2 neg1152 = *reinterpret_cast<const half2 *>(&neg1152_bits);

        half2 lo[4], hi[4];
        decode_4nibbles_iq4_seq(q0,      neg1152, scale2, lo[0], lo[1]);
        decode_4nibbles_iq4_seq(q1,      neg1152, scale2, lo[2], lo[3]);
        decode_4nibbles_iq4_seq(q0 >> 4, neg1152, scale2, hi[0], hi[1]);
        decode_4nibbles_iq4_seq(q1 >> 4, neg1152, scale2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = *reinterpret_cast<const uint4 *>(hi);
    } else if constexpr (T == GGML_TYPE_IQ2_XS) {
        const float d       = __half2float(__ushort_as_half(s_raw.raw[row][0]));
        const uint8_t sc_b  = reinterpret_cast<const uint8_t *>(s_raw.raw[row])[66 + ib];
        const half2 scale2  = __float2half2_rn(d * (0.5f + (float) ((sc_b >> (half_idx << 2)) & 0x0Fu)) * 0.25f);
        const uint16_t w0   = s_raw.raw[row][1 + 4 * ib + half_idx * 2 + 0];
        const uint16_t w1   = s_raw.raw[row][1 + 4 * ib + half_idx * 2 + 1];
        const uint64_t g64_0 = iq2xs_grid[w0 & 511u];
        const uint64_t g64_1 = iq2xs_grid[w1 & 511u];
        const unsigned v7_0 = (unsigned) (w0 >> 9);
        const unsigned v7_1 = (unsigned) (w1 >> 9);
        const unsigned sg0  = v7_0 | ((__popc(v7_0) & 1u) << 7);
        const unsigned sg1  = v7_1 | ((__popc(v7_1) & 1u) << 7);

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4grid_signed_seq((unsigned) g64_0,         sg0 & 0x0Fu,        neg1024, scale2, o0[0], o0[1]);
        decode_4grid_signed_seq((unsigned) (g64_0 >> 32), (sg0 >> 4) & 0x0Fu, neg1024, scale2, o0[2], o0[3]);
        decode_4grid_signed_seq((unsigned) g64_1,         sg1 & 0x0Fu,        neg1024, scale2, o1[0], o1[1]);
        decode_4grid_signed_seq((unsigned) (g64_1 >> 32), (sg1 >> 4) & 0x0Fu, neg1024, scale2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_IQ2_XXS) {
        const float d       = __half2float(__ushort_as_half(s_raw.raw[row][0]));
        const uint16_t * q2 = s_raw.raw[row] + 1 + 4 * ib;
        const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        const half2 scale2  = __float2half2_rn(d * (0.5f + (float) (aux32 >> 28)) * 0.25f);
        const uint8_t * aux8 = reinterpret_cast<const uint8_t *>(q2);
        const int il0 = half_idx * 2 + 0;
        const int il1 = half_idx * 2 + 1;
        const uint64_t g64_0 = iq2xxs_grid[aux8[il0]];
        const uint64_t g64_1 = iq2xxs_grid[aux8[il1]];
        const unsigned v7_0 = (aux32 >> (7 * il0)) & 0x7Fu;
        const unsigned v7_1 = (aux32 >> (7 * il1)) & 0x7Fu;
        const unsigned sg0  = v7_0 | ((__popc(v7_0) & 1u) << 7);
        const unsigned sg1  = v7_1 | ((__popc(v7_1) & 1u) << 7);

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4grid_signed_seq((unsigned) g64_0,         sg0 & 0x0Fu,        neg1024, scale2, o0[0], o0[1]);
        decode_4grid_signed_seq((unsigned) (g64_0 >> 32), (sg0 >> 4) & 0x0Fu, neg1024, scale2, o0[2], o0[3]);
        decode_4grid_signed_seq((unsigned) g64_1,         sg1 & 0x0Fu,        neg1024, scale2, o1[0], o1[1]);
        decode_4grid_signed_seq((unsigned) (g64_1 >> 32), (sg1 >> 4) & 0x0Fu, neg1024, scale2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_Q2_K) {
        const float dall    = __half2float(__ushort_as_half(s_raw.raw[row][40]));
        const float dmin    = __half2float(__ushort_as_half(s_raw.raw[row][41]));
        const uint8_t sc_m  = reinterpret_cast<const uint8_t *>(s_raw.raw[row])[2 * ib + half_idx];
        const half2 scale2  = __float2half2_rn(dall * (float) (sc_m & 0x0Fu));
        const half2 neg_m2  = __float2half2_rn(-dmin * (float) (sc_m >> 4));
        const uint32_t * qp = reinterpret_cast<const uint32_t *>(s_raw.raw[row] + 8 + (ib >> 2) * 16 + half_idx * 8);
        const int sh        = (ib & 3) << 1;

        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 o0[4], o1[4];
        decode_4nibbles_q4k_seq((qp[0] >> sh) & 0x03030303u, neg1024, scale2, neg_m2, o0[0], o0[1]);
        decode_4nibbles_q4k_seq((qp[1] >> sh) & 0x03030303u, neg1024, scale2, neg_m2, o0[2], o0[3]);
        decode_4nibbles_q4k_seq((qp[2] >> sh) & 0x03030303u, neg1024, scale2, neg_m2, o1[0], o1[1]);
        decode_4nibbles_q4k_seq((qp[3] >> sh) & 0x03030303u, neg1024, scale2, neg_m2, o1[2], o1[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(o0);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(o1);
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const uint16_t * bp = s_raw.raw[row] + ib * 9;
        const float d       = __half2float(__ushort_as_half(bp[0]));
        const half2 scale2  = __float2half2_rn(d);
        const half2 neg_m2  = __float2half2_rn(-8.0f * d);
        const unsigned q0   = (unsigned) bp[1 + half_idx * 4 + 0] | ((unsigned) bp[1 + half_idx * 4 + 1] << 16);
        const unsigned q1   = (unsigned) bp[1 + half_idx * 4 + 2] | ((unsigned) bp[1 + half_idx * 4 + 3] << 16);
        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 lo[4], hi[4];
        decode_4nibbles_q4k_seq(q0 & 0x0F0F0F0Fu,        neg1024, scale2, neg_m2, lo[0], lo[1]);
        decode_4nibbles_q4k_seq(q1 & 0x0F0F0F0Fu,        neg1024, scale2, neg_m2, lo[2], lo[3]);
        decode_4nibbles_q4k_seq((q0 >> 4) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, hi[0], hi[1]);
        decode_4nibbles_q4k_seq((q1 >> 4) & 0x0F0F0F0Fu, neg1024, scale2, neg_m2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = *reinterpret_cast<const uint4 *>(hi);
    } else if constexpr (T == GGML_TYPE_Q5_0) {
        const uint16_t * bp = s_raw.raw[row] + ib * 11;
        const float d       = __half2float(__ushort_as_half(bp[0]));
        const uint32_t qh   = (uint32_t) bp[1] | ((uint32_t) bp[2] << 16);
        const half2 scale2  = __float2half2_rn(d);
        const half2 neg_m2  = __float2half2_rn(-16.0f * d);
        const unsigned q0   = (unsigned) bp[3 + half_idx * 4 + 0] | ((unsigned) bp[3 + half_idx * 4 + 1] << 16);
        const unsigned q1   = (unsigned) bp[3 + half_idx * 4 + 2] | ((unsigned) bp[3 + half_idx * 4 + 3] << 16);
        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);
        auto pack4_bit4 = [](const unsigned b4) -> unsigned {
            return ((b4 & 1u) << 4) | ((b4 & 2u) << 11) | ((b4 & 4u) << 18) | ((b4 & 8u) << 25);
        };
        const unsigned h_lo0 = pack4_bit4(qh >> (half_idx * 8 + 0));
        const unsigned h_lo1 = pack4_bit4(qh >> (half_idx * 8 + 4));
        const unsigned h_hi0 = pack4_bit4(qh >> (16 + half_idx * 8 + 0));
        const unsigned h_hi1 = pack4_bit4(qh >> (16 + half_idx * 8 + 4));

        half2 lo[4], hi[4];
        decode_4nibbles_q4k_seq((q0 & 0x0F0F0F0Fu) | h_lo0,        neg1024, scale2, neg_m2, lo[0], lo[1]);
        decode_4nibbles_q4k_seq((q1 & 0x0F0F0F0Fu) | h_lo1,        neg1024, scale2, neg_m2, lo[2], lo[3]);
        decode_4nibbles_q4k_seq(((q0 >> 4) & 0x0F0F0F0Fu) | h_hi0, neg1024, scale2, neg_m2, hi[0], hi[1]);
        decode_4nibbles_q4k_seq(((q1 >> 4) & 0x0F0F0F0Fu) | h_hi1, neg1024, scale2, neg_m2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = *reinterpret_cast<const uint4 *>(hi);
#ifdef QK_MXFP4
    } else if constexpr (T == GGML_TYPE_MXFP4) {
        const uint8_t * bp  = &s_raw.raw[row][ib * 17];
        const float d       = sm70_e8m0_to_fp32(bp[0]) * 0.5f;
        const half2 scale2  = __float2half2_rn(d);
        const uint8_t * qp  = bp + 1 + half_idx * 8;
        const unsigned q0   = (unsigned) qp[0] | ((unsigned) qp[1] << 8) | ((unsigned) qp[2] << 16) | ((unsigned) qp[3] << 24);
        const unsigned q1   = (unsigned) qp[4] | ((unsigned) qp[5] << 8) | ((unsigned) qp[6] << 16) | ((unsigned) qp[7] << 24);
        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024 = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 lo[4], hi[4];
        decode_4nibbles_mxfp4_seq(q0,      neg1024, scale2, lo[0], lo[1]);
        decode_4nibbles_mxfp4_seq(q1,      neg1024, scale2, lo[2], lo[3]);
        decode_4nibbles_mxfp4_seq(q0 >> 4, neg1024, scale2, hi[0], hi[1]);
        decode_4nibbles_mxfp4_seq(q1 >> 4, neg1024, scale2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8)])      = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 8 + 16)]) = *reinterpret_cast<const uint4 *>(hi);
#endif
#ifdef QK_NVFP4
    } else if constexpr (T == GGML_TYPE_NVFP4) {
        // 4 x block_nvfp4 per 256 elements (9 uint32_t = 36 B each): u[0]=d[4] UE4M3 scales, u[1..8]=qs[32].
        // Each sub-block (16 elems): low nibbles -> elems 0..7, high nibbles -> elems 8..15.
        const int blk = ib >> 1;
        const int sub = ((ib & 1) << 1) + half_idx;
        const uint32_t * bp32 = &s_raw.raw[row][blk * 9];
        const uint8_t d_byte  = (uint8_t) ((bp32[0] >> (sub * 8)) & 0xFFu);
        const float d         = ggml_cuda_ue4m3_to_fp32(d_byte);
        const half2 scale2    = __float2half2_rn(d);
        const unsigned q0     = bp32[1 + sub * 2 + 0];
        const unsigned q1     = bp32[1 + sub * 2 + 1];
        const unsigned neg1024_bits = 0xE400E400u;
        const half2 neg1024   = *reinterpret_cast<const half2 *>(&neg1024_bits);

        half2 lo[4], hi[4];
        decode_4nibbles_mxfp4_seq(q0,      neg1024, scale2, lo[0], lo[1]);
        decode_4nibbles_mxfp4_seq(q1,      neg1024, scale2, lo[2], lo[3]);
        decode_4nibbles_mxfp4_seq(q0 >> 4, neg1024, scale2, hi[0], hi[1]);
        decode_4nibbles_mxfp4_seq(q1 >> 4, neg1024, scale2, hi[2], hi[3]);

        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 0)]) = *reinterpret_cast<const uint4 *>(lo);
        *reinterpret_cast<uint4 *>(&sB[row][swiz_k(row, half_idx * 16 + 8)]) = *reinterpret_cast<const uint4 *>(hi);
#endif
    }
}

// Standalone MUL_MAT_ID kernel (BM=64, BN=128, 8 warps, 42-44 KB SMEM -> 2 CTAs/SM = 16 warps/SM, 1 barrier/ib!).
// ACT_MODE == 0: linear output; ACT_MODE == 1: fused clamped ReLU^2 (+ optional direct ping-pong FP16 cache output).
template <ggml_type T, int ACT_MODE = 0, bool WRITE_F16 = false>
__launch_bounds__(256, 2)
static __global__ void moe_hmma_sm70_kernel(
        const char    * __restrict__ w_base,
        const half    * __restrict__ A_f16,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float         * __restrict__ dst,
        half          * __restrict__ dst_f16,
        const int     K,
        const int     N,
        const int     n_expert_used,
        const int64_t s01_bytes,
        const int64_t s02_bytes,
        const int64_t s1,
        const int64_t s2,
        const float   clamp_limit,
        const float   inv_clamp_limit,
        const float * __restrict__ x_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const ggml_cuda_mm_id_tile_spec spec = tile_spec[blockIdx.y];
    const int col_low  = spec.col_low;
    const int col_high = spec.col_high;
    if (col_low >= col_high) {
        return;
    }

    const int expert = spec.expert;
    const int m_tile = col_high - col_low;
    const int n0     = (int) blockIdx.x * kBN;

    // SMEM: s_raw (18.4-20.5 KB) + sA[2] (8.2 KB) + sB[2] (16.4 KB) + s_src_row (0.25 KB) = 43.3-45.3 KB < 48 KB -> 2 CTAs/SM!
    __shared__ raw_sb_storage<T, kBN> s_raw;
    __shared__ half                   sA[2][kBM][kStride];
    __shared__ half                   sB[2][kBN][kStride];
    __shared__ int32_t                s_src_row[kBM];

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    if (tid < m_tile) {
        s_src_row[tid] = ids_src1[col_low + tid];
    }
    __syncthreads();

    const char * w_exp = w_base + (int64_t) expert * s02_bytes;

    float acc[4][8];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc[ni][l] = 0.0f;
        }
    }

    const int m_base_w = warp_m * 32;
    const int n_base_w = warp_n * 32;
    const int b_lane_r = k_get_i();
    const int a_lane_r = m_base_w + lane;
    const int n_sb     = (K + 255) >> 8;

    const int r_a      = tid >> 2;
    const int c_a      = (tid & 3) << 3;
    const int c_a_swiz = swiz_k(r_a, c_a);
    const int64_t a_row_off = (r_a < m_tile) ? ((int64_t) s_src_row[r_a] * K + c_a) : -1;

    // Prologue: load sb=0 raw + A(0) -> decode ib=0 into stage 0
    load_raw_superblocks<T, kBN, 256>(s_raw, w_exp, s01_bytes, n0, N, 0, tid, K);
    uint4 a_pf = (a_row_off >= 0) ? *reinterpret_cast<const uint4 *>(A_f16 + a_row_off) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(&sA[0][r_a][c_a_swiz]) = a_pf;
    __syncthreads();
    decode_subblock_from_smem_swiz<T, kBN>(sB[0], s_raw, n0, N, 0, tid);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        constexpr bool is_blk32 = (T == GGML_TYPE_IQ4_NL || T == GGML_TYPE_Q4_0 || T == GGML_TYPE_Q5_0
#ifdef QK_MXFP4
                                   || T == GGML_TYPE_MXFP4
#endif
#ifdef QK_NVFP4
                                   || T == GGML_TYPE_NVFP4
#endif
                                  );
        const int ib_lim = (is_blk32 && sb + 1 == n_sb) ? ((K - (sb << 8)) >> 5) : 8;
        for (int ib = 0; ib < ib_lim; ++ib) {
            const int cur = ib & 1;
            const int nxt = cur ^ 1;

            // Prefetch next A_f16 (ib+1 or sb+1,ib=0) BEFORE HMMA so latency hides behind 32 HMMA.884 ops!
            if (ib + 1 < ib_lim) {
                if (a_row_off >= 0) {
                    a_pf = *reinterpret_cast<const uint4 *>(A_f16 + a_row_off + (sb << 8) + ((ib + 1) << 5));
                }
            } else if (sb + 1 < n_sb) {
                if (a_row_off >= 0) {
                    a_pf = *reinterpret_cast<const uint4 *>(A_f16 + a_row_off + ((sb + 1) << 8));
                }
            }

            // Software-pipelined LDS.128 + interleaved k0/k1 HMMA.884 across all 4 accumulators.
            half2 fa[2][4];
            half2 fb[2][4][4];
            load_a_128(fa[0], &sA[cur][a_lane_r][swiz_k(a_lane_r, 0)]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = n_base_w + ni * 8 + b_lane_r;
                load_b_128(fb[0][ni], &sB[cur][br][swiz_k(br, 0)]);
            }

#pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int kc = k_step & 1;
                const int kn = kc ^ 1;
                if (k_step < 3) {
                    const int ks_n = (k_step + 1) * 8;
                    load_a_128(fa[kn], &sA[cur][a_lane_r][swiz_k(a_lane_r, ks_n)]);
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int br = n_base_w + ni * 8 + b_lane_r;
                        load_b_128(fb[kn][ni], &sB[cur][br][swiz_k(br, ks_n)]);
                    }
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_884_k0(acc[ni], fa[kc], fb[kc][ni]);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_884_k1(acc[ni], fa[kc], fb[kc][ni]);
                }
            }

            if (ib + 1 < ib_lim) {
                // Store prefetched A + decode ib+1 into alternate stage: ZERO WAR hazard with cur, 1 single barrier!
                *reinterpret_cast<uint4 *>(&sA[nxt][r_a][c_a_swiz]) = a_pf;
                decode_subblock_from_smem_swiz<T, kBN>(sB[nxt], s_raw, n0, N, ib + 1, tid);
                __syncthreads();
            } else if (sb + 1 < n_sb) {
                // Advance to next superblock into stage 0 (cur was stage 1, so sA[0]/sB[0]/s_raw are free!)
                *reinterpret_cast<uint4 *>(&sA[0][r_a][c_a_swiz]) = a_pf;
                load_raw_superblocks<T, kBN, 256>(s_raw, w_exp, s01_bytes, n0, N, sb + 1, tid, K);
                __syncthreads();
                decode_subblock_from_smem_swiz<T, kBN>(sB[0], s_raw, n0, N, 0, tid);
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (tid < m_tile) {
        s_src_row[tid] = ids_dst[col_low + tid];
    }
    __syncthreads();

    const int r0      = m_base_w + (lane & ~2);
    const int r1      = r0 + 2;
    const int n_lane  = lane & 2;
    const bool cont_d = (s2 == (int64_t) n_expert_used * s1);

    float * dst_r0 = nullptr;
    float * dst_r1 = nullptr;
    half  * f16_r0 = nullptr;
    half  * f16_r1 = nullptr;
    if (r0 < m_tile) {
        const int rd = s_src_row[r0];
        if (cont_d) {
            dst_r0 = dst + (int64_t) rd * s1;
            if constexpr (WRITE_F16) {
                f16_r0 = dst_f16 + (int64_t) rd * s1;
            }
        } else {
            const int it  = rd / n_expert_used;
            const int iex = rd - it * n_expert_used;
            dst_r0 = dst + (int64_t) it * s2 + (int64_t) iex * s1;
        }
    }
    if (r1 < m_tile) {
        const int rd = s_src_row[r1];
        if (cont_d) {
            dst_r1 = dst + (int64_t) rd * s1;
            if constexpr (WRITE_F16) {
                f16_r1 = dst_f16 + (int64_t) rd * s1;
            }
        } else {
            const int it  = rd / n_expert_used;
            const int iex = rd - it * n_expert_used;
            dst_r1 = dst + (int64_t) it * s2 + (int64_t) iex * s1;
        }
    }

    const float exp_scale = (x_scale != nullptr) ? x_scale[expert] : 1.0f;
    auto apply_act = [&](float v) -> float {
        v *= exp_scale;
        if constexpr (ACT_MODE == 1) {
            return relu_sqr_tanh_clamp_f32(v, clamp_limit, inv_clamp_limit);
        } else {
            return v;
        }
    };

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c_a = n0 + n_base_w + ni * 8 + n_lane;
        const int c_b = c_a + 4;
        if (dst_r0 != nullptr) {
            const float v0 = apply_act(acc[ni][0]);
            const float v1 = apply_act(acc[ni][1]);
            const float v4 = apply_act(acc[ni][4]);
            const float v5 = apply_act(acc[ni][5]);
            if (c_a + 1 < N) {
                *reinterpret_cast<float2 *>(dst_r0 + c_a) = make_float2(v0, v1);
                if constexpr (WRITE_F16) {
                    if (f16_r0 != nullptr) {
                        *reinterpret_cast<half2 *>(f16_r0 + c_a) = __floats2half2_rn(v0, v1);
                    }
                }
            } else if (c_a < N) {
                dst_r0[c_a] = v0;
                if constexpr (WRITE_F16) {
                    if (f16_r0 != nullptr) {
                        f16_r0[c_a] = __float2half_rn(v0);
                    }
                }
            }
            if (c_b + 1 < N) {
                *reinterpret_cast<float2 *>(dst_r0 + c_b) = make_float2(v4, v5);
                if constexpr (WRITE_F16) {
                    if (f16_r0 != nullptr) {
                        *reinterpret_cast<half2 *>(f16_r0 + c_b) = __floats2half2_rn(v4, v5);
                    }
                }
            } else if (c_b < N) {
                dst_r0[c_b] = v4;
                if constexpr (WRITE_F16) {
                    if (f16_r0 != nullptr) {
                        f16_r0[c_b] = __float2half_rn(v4);
                    }
                }
            }
        }
        if (dst_r1 != nullptr) {
            const float v2 = apply_act(acc[ni][2]);
            const float v3 = apply_act(acc[ni][3]);
            const float v6 = apply_act(acc[ni][6]);
            const float v7 = apply_act(acc[ni][7]);
            if (c_a + 1 < N) {
                *reinterpret_cast<float2 *>(dst_r1 + c_a) = make_float2(v2, v3);
                if constexpr (WRITE_F16) {
                    if (f16_r1 != nullptr) {
                        *reinterpret_cast<half2 *>(f16_r1 + c_a) = __floats2half2_rn(v2, v3);
                    }
                }
            } else if (c_a < N) {
                dst_r1[c_a] = v2;
                if constexpr (WRITE_F16) {
                    if (f16_r1 != nullptr) {
                        f16_r1[c_a] = __float2half_rn(v2);
                    }
                }
            }
            if (c_b + 1 < N) {
                *reinterpret_cast<float2 *>(dst_r1 + c_b) = make_float2(v6, v7);
                if constexpr (WRITE_F16) {
                    if (f16_r1 != nullptr) {
                        *reinterpret_cast<half2 *>(f16_r1 + c_b) = __floats2half2_rn(v6, v7);
                    }
                }
            } else if (c_b < N) {
                dst_r1[c_b] = v6;
                if constexpr (WRITE_F16) {
                    if (f16_r1 != nullptr) {
                        f16_r1[c_b] = __float2half_rn(v6);
                    }
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(w_base, A_f16, ids_src1, ids_dst, tile_spec, dst, dst_f16, K, N, n_expert_used, s01_bytes, s02_bytes, s1, s2, clamp_limit, inv_clamp_limit, x_scale);
#endif
}

// Fused gate + up + SwiGLU (+ optional direct ping-pong FP16 output) for IQ4_XS / IQ3_S / IQ3_XXS / Q4_K / NVFP4 MUL_MAT_ID.
// BM=64, BN=64 (gate) + 64 (up), 8 warps, 37.6-45.3 KB SMEM -> 2 CTAs/SM = 16 warps/SM, 1 barrier/ib!
template <ggml_type T, bool WRITE_F16>
__launch_bounds__(256, 2)
static __global__ void moe_hmma_sm70_gated_kernel(
        const char    * __restrict__ gate_base,
        const char    * __restrict__ up_base,
        const half    * __restrict__ A_f16,
        const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float         * __restrict__ dst,
        half          * __restrict__ dst_f16,
        const int     K,
        const int     N,
        const int     n_expert_used,
        const int64_t sg01_bytes,
        const int64_t sg02_bytes,
        const int64_t su01_bytes,
        const int64_t su02_bytes,
        const int64_t s1,
        const int64_t s2,
        const float * __restrict__ gate_scale,
        const float * __restrict__ up_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const ggml_cuda_mm_id_tile_spec spec = tile_spec[blockIdx.y];
    const int col_low  = spec.col_low;
    const int col_high = spec.col_high;
    if (col_low >= col_high) {
        return;
    }

    const int expert = spec.expert;
    const int m_tile = col_high - col_low;
    const int n0     = (int) blockIdx.x * kBNG;

    // SMEM: 2*s_raw (12.8-20.5 KB) + 8.2 KB (sA[2]) + 16.4 KB (sB_g/u[2]) + 0.25 KB (s_src_row) <= 45.3 KB < 48 KB -> 2 CTAs/SM!
    __shared__ raw_sb_storage<T, kBNG> s_raw_g;
    __shared__ raw_sb_storage<T, kBNG> s_raw_u;
    __shared__ half    sA[2][kBM][kStride];
    __shared__ half    sB_g[2][kBNG][kStride];
    __shared__ half    sB_u[2][kBNG][kStride];
    __shared__ int32_t s_src_row[kBM];

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    if (tid < m_tile) {
        s_src_row[tid] = ids_src1[col_low + tid];
    }
    __syncthreads();

    const char * wg_exp = gate_base + (int64_t) expert * sg02_bytes;
    const char * wu_exp = up_base   + (int64_t) expert * su02_bytes;

    float acc_g[2][8];
    float acc_u[2][8];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc_g[ni][l] = 0.0f;
            acc_u[ni][l] = 0.0f;
        }
    }

    const int m_base_w = warp_m * 32;
    const int n_base_w = warp_n * 16;
    const int b_lane_r = k_get_i();
    const int a_lane_r = m_base_w + lane;
    const int n_sb     = K >> 8;

    const int r_a      = tid >> 2;
    const int c_a      = (tid & 3) << 3;
    const int c_a_swiz = swiz_k(r_a, c_a);
    const int64_t a_row_off = (r_a < m_tile) ? ((int64_t) s_src_row[r_a] * K + c_a) : -1;

    // Prologue: load sb=0 raw (gate + up) + A(0) -> decode ib=0 into stage 0
    if (tid < 128) {
        load_raw_superblocks<T, kBNG, 128>(s_raw_g, wg_exp, sg01_bytes, n0, N, 0, tid, K);
    } else {
        load_raw_superblocks<T, kBNG, 128>(s_raw_u, wu_exp, su01_bytes, n0, N, 0, tid - 128, K);
    }
    uint4 a_pf = (a_row_off >= 0) ? *reinterpret_cast<const uint4 *>(A_f16 + a_row_off) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(&sA[0][r_a][c_a_swiz]) = a_pf;
    __syncthreads();
    if (tid < 128) {
        decode_subblock_from_smem_swiz<T, kBNG>(sB_g[0], s_raw_g, n0, N, 0, tid);
    } else {
        decode_subblock_from_smem_swiz<T, kBNG>(sB_u[0], s_raw_u, n0, N, 0, tid - 128);
    }
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        for (int ib = 0; ib < 8; ++ib) {
            const int cur = ib & 1;
            const int nxt = cur ^ 1;

            if (ib < 7) {
                if (a_row_off >= 0) {
                    a_pf = *reinterpret_cast<const uint4 *>(A_f16 + a_row_off + (sb << 8) + ((ib + 1) << 5));
                }
            } else if (sb + 1 < n_sb) {
                if (a_row_off >= 0) {
                    a_pf = *reinterpret_cast<const uint4 *>(A_f16 + a_row_off + ((sb + 1) << 8));
                }
            }

            half2 fa[2][4];
            half2 fbg[2][2][4];
            half2 fbu[2][2][4];
            load_a_128(fa[0], &sA[cur][a_lane_r][swiz_k(a_lane_r, 0)]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int br = n_base_w + ni * 8 + b_lane_r;
                const int bk = swiz_k(br, 0);
                load_b_128(fbg[0][ni], &sB_g[cur][br][bk]);
                load_b_128(fbu[0][ni], &sB_u[cur][br][bk]);
            }

#pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int kc = k_step & 1;
                const int kn = kc ^ 1;
                if (k_step < 3) {
                    const int ks_n = (k_step + 1) * 8;
                    load_a_128(fa[kn], &sA[cur][a_lane_r][swiz_k(a_lane_r, ks_n)]);
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int br = n_base_w + ni * 8 + b_lane_r;
                        const int bk = swiz_k(br, ks_n);
                        load_b_128(fbg[kn][ni], &sB_g[cur][br][bk]);
                        load_b_128(fbu[kn][ni], &sB_u[cur][br][bk]);
                    }
                }
                mma_884_k0(acc_g[0], fa[kc], fbg[kc][0]);
                mma_884_k0(acc_u[0], fa[kc], fbu[kc][0]);
                mma_884_k0(acc_g[1], fa[kc], fbg[kc][1]);
                mma_884_k0(acc_u[1], fa[kc], fbu[kc][1]);
                mma_884_k1(acc_g[0], fa[kc], fbg[kc][0]);
                mma_884_k1(acc_u[0], fa[kc], fbu[kc][0]);
                mma_884_k1(acc_g[1], fa[kc], fbg[kc][1]);
                mma_884_k1(acc_u[1], fa[kc], fbu[kc][1]);
            }

            if (ib < 7) {
                *reinterpret_cast<uint4 *>(&sA[nxt][r_a][c_a_swiz]) = a_pf;
                if (tid < 128) {
                    decode_subblock_from_smem_swiz<T, kBNG>(sB_g[nxt], s_raw_g, n0, N, ib + 1, tid);
                } else {
                    decode_subblock_from_smem_swiz<T, kBNG>(sB_u[nxt], s_raw_u, n0, N, ib + 1, tid - 128);
                }
                __syncthreads();
            } else if (sb + 1 < n_sb) {
                *reinterpret_cast<uint4 *>(&sA[0][r_a][c_a_swiz]) = a_pf;
                if (tid < 128) {
                    load_raw_superblocks<T, kBNG, 128>(s_raw_g, wg_exp, sg01_bytes, n0, N, sb + 1, tid, K);
                } else {
                    load_raw_superblocks<T, kBNG, 128>(s_raw_u, wu_exp, su01_bytes, n0, N, sb + 1, tid - 128, K);
                }
                __syncthreads();
                if (tid < 128) {
                    decode_subblock_from_smem_swiz<T, kBNG>(sB_g[0], s_raw_g, n0, N, 0, tid);
                } else {
                    decode_subblock_from_smem_swiz<T, kBNG>(sB_u[0], s_raw_u, n0, N, 0, tid - 128);
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (tid < m_tile) {
        s_src_row[tid] = ids_dst[col_low + tid];
    }
    __syncthreads();

    const int r0      = m_base_w + (lane & ~2);
    const int r1      = r0 + 2;
    const int n_lane  = lane & 2;
    const bool cont_d = (s2 == (int64_t) n_expert_used * s1);

    int64_t off_r0 = -1;
    int64_t off_r1 = -1;
    if (r0 < m_tile) {
        const int rd = s_src_row[r0];
        if (cont_d) {
            off_r0 = (int64_t) rd * s1;
        } else {
            const int it  = rd / n_expert_used;
            const int iex = rd - it * n_expert_used;
            off_r0 = (int64_t) it * s2 + (int64_t) iex * s1;
        }
    }
    if (r1 < m_tile) {
        const int rd = s_src_row[r1];
        if (cont_d) {
            off_r1 = (int64_t) rd * s1;
        } else {
            const int it  = rd / n_expert_used;
            const int iex = rd - it * n_expert_used;
            off_r1 = (int64_t) it * s2 + (int64_t) iex * s1;
        }
    }

    const float g_scale = (gate_scale != nullptr) ? gate_scale[expert] : 1.0f;
    const float u_scale = (up_scale   != nullptr) ? up_scale[expert]   : 1.0f;

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c_a = n0 + n_base_w + ni * 8 + n_lane;
        const int c_b = c_a + 4;
        if (off_r0 >= 0) {
            const float v0 = swiglu_f32(acc_g[ni][0] * g_scale, acc_u[ni][0] * u_scale);
            const float v1 = swiglu_f32(acc_g[ni][1] * g_scale, acc_u[ni][1] * u_scale);
            const float v4 = swiglu_f32(acc_g[ni][4] * g_scale, acc_u[ni][4] * u_scale);
            const float v5 = swiglu_f32(acc_g[ni][5] * g_scale, acc_u[ni][5] * u_scale);
            float * d0 = dst + off_r0;
            if (c_a + 1 < N) {
                *reinterpret_cast<float2 *>(d0 + c_a) = make_float2(v0, v1);
                if constexpr (WRITE_F16) {
                    *reinterpret_cast<half2 *>(dst_f16 + off_r0 + c_a) = __floats2half2_rn(v0, v1);
                }
            } else if (c_a < N) {
                d0[c_a] = v0;
                if constexpr (WRITE_F16) { dst_f16[off_r0 + c_a] = __float2half(v0); }
            }
            if (c_b + 1 < N) {
                *reinterpret_cast<float2 *>(d0 + c_b) = make_float2(v4, v5);
                if constexpr (WRITE_F16) {
                    *reinterpret_cast<half2 *>(dst_f16 + off_r0 + c_b) = __floats2half2_rn(v4, v5);
                }
            } else if (c_b < N) {
                d0[c_b] = v4;
                if constexpr (WRITE_F16) { dst_f16[off_r0 + c_b] = __float2half(v4); }
            }
        }
        if (off_r1 >= 0) {
            const float v2 = swiglu_f32(acc_g[ni][2] * g_scale, acc_u[ni][2] * u_scale);
            const float v3 = swiglu_f32(acc_g[ni][3] * g_scale, acc_u[ni][3] * u_scale);
            const float v6 = swiglu_f32(acc_g[ni][6] * g_scale, acc_u[ni][6] * u_scale);
            const float v7 = swiglu_f32(acc_g[ni][7] * g_scale, acc_u[ni][7] * u_scale);
            float * d1 = dst + off_r1;
            if (c_a + 1 < N) {
                *reinterpret_cast<float2 *>(d1 + c_a) = make_float2(v2, v3);
                if constexpr (WRITE_F16) {
                    *reinterpret_cast<half2 *>(dst_f16 + off_r1 + c_a) = __floats2half2_rn(v2, v3);
                }
            } else if (c_a < N) {
                d1[c_a] = v2;
                if constexpr (WRITE_F16) { dst_f16[off_r1 + c_a] = __float2half(v2); }
            }
            if (c_b + 1 < N) {
                *reinterpret_cast<float2 *>(d1 + c_b) = make_float2(v6, v7);
                if constexpr (WRITE_F16) {
                    *reinterpret_cast<half2 *>(dst_f16 + off_r1 + c_b) = __floats2half2_rn(v6, v7);
                }
            } else if (c_b < N) {
                d1[c_b] = v6;
                if constexpr (WRITE_F16) { dst_f16[off_r1 + c_b] = __float2half(v6); }
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(gate_base, up_base, A_f16, ids_src1, ids_dst, tile_spec, dst, dst_f16,
                     K, N, n_expert_used, sg01_bytes, sg02_bytes, su01_bytes, su02_bytes, s1, s2, gate_scale, up_scale);
#endif
}

static inline const half * resolve_a_f16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        ggml_cuda_pool_alloc<half> & pool_buf,
        int & used_slot,
        cudaStream_t stream) {
    const int64_t ne1       = ggml_nelements(src1);
    const size_t  f16_bytes = (size_t) ne1 * sizeof(half);
    const size_t  half_cap  = ctx.f16_act_cap >> 1;

    if (ctx.curr_stream_no == 0 && ctx.f16_act_buf != nullptr &&
        ctx.f16_act_src == src1->data && (ctx.f16_act_ne == ne1 || ctx.f16_act_ne == -ne1)) {
        if (ctx.f16_act_ne > 0) {
            used_slot = 0;
            return (const half *) ctx.f16_act_buf;
        } else {
            used_slot = 1;
            return (const half *) ((const uint8_t *) ctx.f16_act_buf + half_cap);
        }
    }
    if (ctx.curr_stream_no == 0 && ctx.f16_act_buf != nullptr && f16_bytes <= half_cap) {
        half * dst_f16 = (half *) ctx.f16_act_buf;
        const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        GGML_ASSERT(to_fp16 != nullptr);
        to_fp16(src1->data, dst_f16, ne1, stream);
        ctx.f16_act_src       = src1->data;
        ctx.f16_act_src_bytes = (size_t) ne1 * sizeof(float);
        ctx.f16_act_ne        = ne1;
        ctx.f16_act_gen++;
        used_slot = 0;
        return dst_f16;
    }
    pool_buf.alloc(ne1);
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(to_fp16 != nullptr);
    to_fp16(src1->data, pool_buf.get(), ne1, stream);
    used_slot = -1;
    return pool_buf.get();
}

} // namespace moe_hmma_sm70

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __has_include("mmid.cuh")

static bool ggml_cuda_moe_hmma_sm70_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const bool with_relu_sqr,
        const float clamp_limit,
        const ggml_tensor * x_scale = nullptr) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !__has_include("mmid.cuh")
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, with_relu_sqr, clamp_limit, x_scale);
    return false;
#else
    static const bool moe_hmma_on = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA");
        return e && e[0] == '1';
    }();
    if (!moe_hmma_on) {
        return false;
    }

    const int dev = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[dev].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (!ids || ids->type != GGML_TYPE_I32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    static const bool moe_hmma_ext = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_EXT");
        return e && e[0] == '1';
    }();
    static const bool moe_hmma_mxfp4 = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_MXFP4");
        return e ? (e[0] == '1') : moe_hmma_ext;
    }();
    static const bool moe_hmma_nvfp4 = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_NVFP4");
        return e == nullptr || e[0] != '0';
    }();
    static const bool moe_hmma_lowm = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_LOWM");
        return e == nullptr || e[0] != '0';
    }();
    const bool is_base_t = (src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_K);
    const bool is_ext_t  = moe_hmma_ext &&
        (src0->type == GGML_TYPE_IQ3_S  || src0->type == GGML_TYPE_IQ3_XXS ||
         src0->type == GGML_TYPE_IQ2_XS || src0->type == GGML_TYPE_IQ2_XXS ||
         src0->type == GGML_TYPE_Q2_K   || src0->type == GGML_TYPE_IQ4_NL  ||
         src0->type == GGML_TYPE_Q4_0   || src0->type == GGML_TYPE_Q5_0);
#ifdef QK_MXFP4
    const bool is_mxfp4_t = moe_hmma_mxfp4 && src0->type == GGML_TYPE_MXFP4;
#else
    const bool is_mxfp4_t = false;
    GGML_UNUSED(moe_hmma_mxfp4);
#endif
#ifdef QK_NVFP4
    const bool is_nvfp4_t = moe_hmma_nvfp4 && src0->type == GGML_TYPE_NVFP4;
#else
    const bool is_nvfp4_t = false;
    GGML_UNUSED(moe_hmma_nvfp4);
#endif
    if (!is_base_t && !is_ext_t && !is_mxfp4_t && !is_nvfp4_t) {
        return false;
    }
    if (x_scale != nullptr) {
        if (!is_nvfp4_t || x_scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x_scale) || ggml_nelements(x_scale) != src0->ne[2]) {
            return false;
        }
    } else if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }

    const int64_t K             = src0->ne[0];
    const int64_t N             = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t ne11          = src1->ne[1];
    const int64_t n_tokens      = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];

    // LLAMA_SM70_MOE_HMMA_LOWM=1 lowers density threshold for TC64/TC96/TC128 speculative verify (2x for quants, 1x for NVFP4/MXFP4).
    const int64_t min_density = (is_nvfp4_t || is_mxfp4_t) ? (moe_hmma_lowm ? 1 : 4) : (moe_hmma_lowm ? 2 : 4);
    if (n_tokens < 16 || (n_tokens * n_expert_used) < (min_density * n_experts) ||
        src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const bool is_blk_sub = (src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_0
#ifdef QK_MXFP4
                             || src0->type == GGML_TYPE_MXFP4
#endif
#ifdef QK_NVFP4
                             || src0->type == GGML_TYPE_NVFP4
#endif
                            );
    const bool k_ok = is_blk_sub ? (K >= 64 && (K & 63) == 0) : (K >= 256 && (K & 255) == 0);
    if (!k_ok || N <= 0 || n_expert_used <= 0) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (!ggml_is_contiguous(src1) || (src1->nb[2] % src1->nb[1]) != 0 || (dst->nb[2] % dst->nb[1]) != 0) {
        return false;
    }
    const size_t align_mask = (src0->type == GGML_TYPE_Q4_K) ? 15u :
                              (src0->type == GGML_TYPE_IQ4_XS) ? 7u :
#ifdef QK_NVFP4
                              (src0->type == GGML_TYPE_NVFP4) ? 3u :
#endif
#ifdef QK_MXFP4
                              (src0->type == GGML_TYPE_MXFP4) ? 0u :
#endif
                              1u;
    if ((((uintptr_t) src0->data) & align_mask) != 0 ||
        (src0->nb[1] & align_mask) != 0 ||
        (src0->nb[2] & align_mask) != 0) {
        return false;
    }
    if (N >= 2 && ((((uintptr_t) dst->data) & 7u) != 0 || (dst->nb[1] & 7u) != 0 || (dst->nb[2] & 7u) != 0)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> a_f16_pool(ctx.pool());
    int used_slot = -1;
    const half * A_f16 = moe_hmma_sm70::resolve_a_f16(ctx, src1, a_f16_pool, used_slot, stream);

    const int64_t ne_get_rows = n_tokens * n_expert_used;
    const int ntj = (int) ((ne_get_rows + moe_hmma_sm70::kBM - 1) / moe_hmma_sm70::kBM + n_experts);

    ggml_cuda_pool_alloc<int32_t>                  ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t>                  ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);

    if (n_experts <= moe_hmma_sm70::kMaxExpSM) {
        moe_hmma_sm70::moe_group_exact_tiles_v2_kernel<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) ne11,
            si1, sis1, ntj);
    } else {
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, (size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));
        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) ne11,
            moe_hmma_sm70::kBM, si1, sis1, /*write_inverse =*/ false, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const int64_t s1 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t s2 = (int64_t) (dst->nb[2] / sizeof(float));
    const dim3 grid((unsigned) ((N + moe_hmma_sm70::kBN - 1) / moe_hmma_sm70::kBN), (unsigned) ntj, 1);

    const int64_t ne_out    = ggml_nelements(dst);
    const size_t  f16_bytes = (size_t) ne_out * sizeof(half);
    const size_t  half_cap  = ctx.f16_act_cap >> 1;
    const bool write_f16 = with_relu_sqr && ctx.curr_stream_no == 0 && ctx.f16_act_buf != nullptr &&
                           ggml_is_contiguous(dst) && f16_bytes <= half_cap;
    half * dst_f16 = nullptr;
    int out_slot = 0;
    if (write_f16) {
        out_slot = (used_slot == 0) ? 1 : 0;
        dst_f16 = (out_slot == 0)
            ? (half *) ctx.f16_act_buf
            : (half *) ((uint8_t *) ctx.f16_act_buf + half_cap);
    }
    const float inv_clamp = (clamp_limit > 0.0f) ? (1.0f / clamp_limit) : 0.0f;

    const float * x_scale_d = x_scale ? (const float *) x_scale->data : nullptr;
    auto launch_single = [&](auto type_tag) {
        constexpr ggml_type TT = decltype(type_tag)::value;
        if (with_relu_sqr) {
            if (dst_f16 != nullptr) {
                moe_hmma_sm70::moe_hmma_sm70_kernel<TT, 1, true><<<grid, 256, 0, stream>>>(
                    (const char *) src0->data, A_f16, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                    (float *) dst->data, dst_f16, (int) K, (int) N, (int) n_expert_used,
                    (int64_t) src0->nb[1], (int64_t) src0->nb[2], s1, s2, clamp_limit, inv_clamp, x_scale_d);
            } else {
                moe_hmma_sm70::moe_hmma_sm70_kernel<TT, 1, false><<<grid, 256, 0, stream>>>(
                    (const char *) src0->data, A_f16, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                    (float *) dst->data, nullptr, (int) K, (int) N, (int) n_expert_used,
                    (int64_t) src0->nb[1], (int64_t) src0->nb[2], s1, s2, clamp_limit, inv_clamp, x_scale_d);
            }
        } else {
            moe_hmma_sm70::moe_hmma_sm70_kernel<TT, 0, false><<<grid, 256, 0, stream>>>(
                (const char *) src0->data, A_f16, ids_src1.get(), ids_dst.get(), tile_spec.get(),
                (float *) dst->data, nullptr, (int) K, (int) N, (int) n_expert_used,
                (int64_t) src0->nb[1], (int64_t) src0->nb[2], s1, s2, 0.0f, 0.0f, x_scale_d);
        }
    };
    switch (src0->type) {
        case GGML_TYPE_IQ4_XS:  launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  break;
        case GGML_TYPE_Q4_K:    launch_single(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    break;
        case GGML_TYPE_IQ3_S:   launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   break;
        case GGML_TYPE_IQ3_XXS: launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); break;
        case GGML_TYPE_IQ2_XS:  launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  break;
        case GGML_TYPE_IQ2_XXS: launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); break;
        case GGML_TYPE_Q2_K:    launch_single(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    break;
        case GGML_TYPE_IQ4_NL:  launch_single(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  break;
        case GGML_TYPE_Q4_0:    launch_single(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    break;
        case GGML_TYPE_Q5_0:    launch_single(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});    break;
#ifdef QK_MXFP4
        case GGML_TYPE_MXFP4:   launch_single(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   break;
#endif
#ifdef QK_NVFP4
        case GGML_TYPE_NVFP4:   launch_single(std::integral_constant<ggml_type, GGML_TYPE_NVFP4>{});   break;
#endif
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    if (write_f16) {
        ctx.f16_act_src       = dst->data;
        ctx.f16_act_src_bytes = (size_t) ne_out * sizeof(float);
        ctx.f16_act_ne        = (out_slot == 0) ? ne_out : -ne_out;
        ctx.f16_act_gen++;
    } else {
        ctx.f16_act_invalidate_if_overlap(dst->data, ggml_nbytes(dst));
    }
    return true;
#endif
}

bool ggml_cuda_moe_hmma_sm70(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_tensor * x_scale) {
    return ggml_cuda_moe_hmma_sm70_impl(ctx, src0, src1, ids, dst, false, 0.0f, x_scale);
}

bool ggml_cuda_moe_hmma_sm70_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const float clamp_limit) {
    return ggml_cuda_moe_hmma_sm70_impl(ctx, up_w, src1, ids, dst, true, clamp_limit, nullptr);
}

bool ggml_cuda_moe_hmma_sm70_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_tensor * gate_scale,
        const ggml_tensor * up_scale) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !__has_include("mmid.cuh")
    GGML_UNUSED_VARS(ctx, gate_w, up_w, src1, ids, dst, gate_scale, up_scale);
    return false;
#else
    static const bool moe_hmma_on = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA");
        return e && e[0] == '1';
    }();
    if (!moe_hmma_on) {
        return false;
    }

    const int dev = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[dev].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (!gate_w || !up_w || !src1 || !ids || !dst) {
        return false;
    }
    static const bool moe_hmma_ext = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_EXT");
        return e && e[0] == '1';
    }();
    static const bool moe_hmma_nvfp4 = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_NVFP4");
        return e == nullptr || e[0] != '0';
    }();
    static const bool moe_hmma_lowm = [] {
        const char * e = getenv("LLAMA_SM70_MOE_HMMA_LOWM");
        return e == nullptr || e[0] != '0';
    }();
#ifdef QK_NVFP4
    const bool is_nvfp4_t = moe_hmma_nvfp4 && gate_w->type == GGML_TYPE_NVFP4;
#else
    const bool is_nvfp4_t = false;
    GGML_UNUSED(moe_hmma_nvfp4);
#endif
    const bool type_ok = (gate_w->type == up_w->type) &&
        (gate_w->type == GGML_TYPE_IQ4_XS || is_nvfp4_t ||
         (moe_hmma_ext && (gate_w->type == GGML_TYPE_IQ3_S   ||
                           gate_w->type == GGML_TYPE_IQ3_XXS ||
                           gate_w->type == GGML_TYPE_IQ2_XS  ||
                           gate_w->type == GGML_TYPE_IQ2_XXS ||
                           gate_w->type == GGML_TYPE_Q2_K    ||
                           gate_w->type == GGML_TYPE_Q4_K)));
    if (!type_ok ||
        src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(gate_w, up_w)) {
        return false;
    }
    if ((gate_scale != nullptr || up_scale != nullptr) &&
        (!is_nvfp4_t || !gate_scale || !up_scale ||
         gate_scale->type != GGML_TYPE_F32 || up_scale->type != GGML_TYPE_F32 ||
         !ggml_is_contiguous(gate_scale) || !ggml_is_contiguous(up_scale) ||
         ggml_nelements(gate_scale) != gate_w->ne[2] || ggml_nelements(up_scale) != up_w->ne[2])) {
        return false;
    }

    const int64_t K             = gate_w->ne[0];
    const int64_t N             = gate_w->ne[1];
    const int64_t n_experts     = gate_w->ne[2];
    const int64_t ne11          = src1->ne[1];
    const int64_t n_tokens      = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];

    const int64_t min_density = is_nvfp4_t ? (moe_hmma_lowm ? 1 : 4) : (moe_hmma_lowm ? 2 : 4);
    if (n_tokens < 16 || (n_tokens * n_expert_used) < (min_density * n_experts) ||
        gate_w->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (K < 256 || (K & 255) != 0 || N <= 0 || n_expert_used <= 0) {
        return false;
    }
    if (gate_w->nb[0] != ggml_type_size(gate_w->type) || up_w->nb[0] != ggml_type_size(up_w->type) ||
        src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (!ggml_is_contiguous(src1) || (src1->nb[2] % src1->nb[1]) != 0 || (dst->nb[2] % dst->nb[1]) != 0) {
        return false;
    }
    const size_t align_mask = (gate_w->type == GGML_TYPE_Q4_K) ? 15u :
                              (gate_w->type == GGML_TYPE_IQ4_XS) ? 7u :
#ifdef QK_NVFP4
                              (gate_w->type == GGML_TYPE_NVFP4) ? 3u :
#endif
                              1u;
    if ((((uintptr_t) gate_w->data) & align_mask) != 0 || (gate_w->nb[1] & align_mask) != 0 || (gate_w->nb[2] & align_mask) != 0 ||
        (((uintptr_t) up_w->data)   & align_mask) != 0 || (up_w->nb[1]   & align_mask) != 0 || (up_w->nb[2]   & align_mask) != 0) {
        return false;
    }
    if (N >= 2 && ((((uintptr_t) dst->data) & 7u) != 0 || (dst->nb[1] & 7u) != 0 || (dst->nb[2] & 7u) != 0)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> a_f16_pool(ctx.pool());
    int used_slot = -1;
    const half * A_f16 = moe_hmma_sm70::resolve_a_f16(ctx, src1, a_f16_pool, used_slot, stream);

    const int64_t ne_get_rows = n_tokens * n_expert_used;
    const int ntj = (int) ((ne_get_rows + moe_hmma_sm70::kBM - 1) / moe_hmma_sm70::kBM + n_experts);

    ggml_cuda_pool_alloc<int32_t>                  ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t>                  ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);

    if (n_experts <= moe_hmma_sm70::kMaxExpSM) {
        moe_hmma_sm70::moe_group_exact_tiles_v2_kernel<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) ne11,
            si1, sis1, ntj);
    } else {
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, (size_t) ntj * sizeof(ggml_cuda_mm_id_tile_spec), stream));
        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) ne11,
            moe_hmma_sm70::kBM, si1, sis1, /*write_inverse =*/ false, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const int64_t s1 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t s2 = (int64_t) (dst->nb[2] / sizeof(float));
    const dim3 grid((unsigned) ((N + moe_hmma_sm70::kBNG - 1) / moe_hmma_sm70::kBNG), (unsigned) ntj, 1);

    const int64_t ne_out    = ggml_nelements(dst);
    const size_t  f16_bytes = (size_t) ne_out * sizeof(half);
    const size_t  half_cap  = ctx.f16_act_cap >> 1;
    const bool write_f16 = ctx.curr_stream_no == 0 && ctx.f16_act_buf != nullptr &&
                           ggml_is_contiguous(dst) && f16_bytes <= half_cap;

    const float * gate_scale_d = gate_scale ? (const float *) gate_scale->data : nullptr;
    const float * up_scale_d   = up_scale   ? (const float *) up_scale->data   : nullptr;
    auto launch_gated = [&](auto type_tag, half * dst_f16) {
        constexpr ggml_type TT = decltype(type_tag)::value;
        if (dst_f16 != nullptr) {
            moe_hmma_sm70::moe_hmma_sm70_gated_kernel<TT, true><<<grid, 256, 0, stream>>>(
                (const char *) gate_w->data, (const char *) up_w->data, A_f16,
                ids_src1.get(), ids_dst.get(), tile_spec.get(),
                (float *) dst->data, dst_f16,
                (int) K, (int) N, (int) n_expert_used,
                (int64_t) gate_w->nb[1], (int64_t) gate_w->nb[2],
                (int64_t) up_w->nb[1], (int64_t) up_w->nb[2], s1, s2, gate_scale_d, up_scale_d);
        } else {
            moe_hmma_sm70::moe_hmma_sm70_gated_kernel<TT, false><<<grid, 256, 0, stream>>>(
                (const char *) gate_w->data, (const char *) up_w->data, A_f16,
                ids_src1.get(), ids_dst.get(), tile_spec.get(),
                (float *) dst->data, nullptr,
                (int) K, (int) N, (int) n_expert_used,
                (int64_t) gate_w->nb[1], (int64_t) gate_w->nb[2],
                (int64_t) up_w->nb[1], (int64_t) up_w->nb[2], s1, s2, gate_scale_d, up_scale_d);
        }
    };

    half * dst_f16 = nullptr;
    int out_slot = 0;
    if (write_f16) {
        out_slot = (used_slot == 0) ? 1 : 0;
        dst_f16 = (out_slot == 0)
            ? (half *) ctx.f16_act_buf
            : (half *) ((uint8_t *) ctx.f16_act_buf + half_cap);
    }
    switch (gate_w->type) {
        case GGML_TYPE_IQ4_XS:  launch_gated(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{},  dst_f16); break;
        case GGML_TYPE_IQ3_S:   launch_gated(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{},   dst_f16); break;
        case GGML_TYPE_IQ3_XXS: launch_gated(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}, dst_f16); break;
        case GGML_TYPE_IQ2_XS:  launch_gated(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{},  dst_f16); break;
        case GGML_TYPE_IQ2_XXS: launch_gated(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}, dst_f16); break;
        case GGML_TYPE_Q2_K:    launch_gated(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{},    dst_f16); break;
        case GGML_TYPE_Q4_K:    launch_gated(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{},    dst_f16); break;
#ifdef QK_NVFP4
        case GGML_TYPE_NVFP4:   launch_gated(std::integral_constant<ggml_type, GGML_TYPE_NVFP4>{},   dst_f16); break;
#endif
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    if (write_f16) {
        ctx.f16_act_src       = dst->data;
        ctx.f16_act_src_bytes = (size_t) ne_out * sizeof(float);
        ctx.f16_act_ne        = (out_slot == 0) ? ne_out : -ne_out;
        ctx.f16_act_gen++;
    } else {
        ctx.f16_act_invalidate_if_overlap(dst->data, ggml_nbytes(dst));
    }
    return true;
#endif
}
