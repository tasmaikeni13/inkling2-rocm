// Fused CDNA3 (gfx942) MFMA FlashAttention with Hidden State Conditioned Relative Bias
// and Per Token Attention Sinks (Forward and Zero Atomic Backward)
//
// Hardware and algorithmic layout across the four kernels:
//
//   1. CDNA3 16x16x16 MFMA Lane Geometry (`__builtin_amdgcn_mfma_f32_16x16x16bf16_1k`)
//      Across one 64 thread wavefront, define `col = lane & 15` and `grp = lane >> 4`:
//        Operand A [16, 16]     : lane holds 4 contiguous K elements along row `col`: A[col, grp*4 + 0..3]
//        Operand B [16, 16]     : lane holds 4 contiguous K elements along col `col`: B[grp*4 + 0..3, col]
//        Accumulator D [16, 16] : lane owns 4 rows of column `col`: D[grp*4 + 0..3, col]
//
//      Because Accumulator D and Operand B share the exact same lane mapping (4 elements across
//      groups at fixed `col`), computing S^T = K @ Q^T in forward puts S^T[k, q] in exact Operand B
//      format with `q` pinned to `col` across the entire K/V loop! After online softmax, converting
//      P^T to BF16 feeds straight into O^T += V^T @ P^T as Operand B with zero LDS transposes.
//
//   2. On the Fly Relative Bias and Zero Atomic Backward (`d_rel_logits`)
//      Instead of materializing `[B, H, Q, K]` via gather and triggering atomic `scatter_add_`
//      in PyTorch backward, forward reads `rel_logits[b, h_q, q, q minus k]` straight into MFMA
//      score registers. In backward `bwd_dq`, for fixed `(b, h_q, q)`, key index `k = q minus d` is
//      one to one with distance `d`, so each lane writes `dS` directly into `d_rel_logits` with no
//      atomics. Persistent GQA head looping inside `bwd_dkdv` also keeps `dK` and `dV` atomic free.
//
//   3. Virtual Sink Tokens and Closed Form Sink Gradient
//      Every query row initializes running max `m_q = sink_q` and denominator `l_q = 1.0` with zero
//      value vector (`V_sink = 0`), preventing division by zero when all real keys are masked.
//      In `bwd_prep`, differentiating `P_{q,k}` gives `d_sink_q = -exp(sink_q - LSE_q) * D_q`.

#include "common.cuh"

namespace inkling_hip {

typedef short bf16x4 __attribute__((__vector_size__(8)));
typedef float fp32x4 __attribute__((__vector_size__(16)));

// Pack four 16 bit BF16 patterns into the hardware vector register layout expected by MFMA intrinsics.
__device__ __forceinline__ bf16x4 pack_bf16x4(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) {
    bf16x4 v;
    v[0] = static_cast<short>(b0);
    v[1] = static_cast<short>(b1);
    v[2] = static_cast<short>(b2);
    v[3] = static_cast<short>(b3);
    return v;
}

__device__ __forceinline__ bf16x4 u64_to_bf16x4(uint64_t u) {
    return pack_bf16x4(
        static_cast<uint16_t>(u & 0xFFFFu),
        static_cast<uint16_t>((u >> 16) & 0xFFFFu),
        static_cast<uint16_t>((u >> 32) & 0xFFFFu),
        static_cast<uint16_t>((u >> 48) & 0xFFFFu)
    );
}

// Round 4 FP32 accumulator lanes into a single 64 bit word holding 4 packed BF16 values.
__device__ __forceinline__ uint64_t fp32x4_to_u64_bf16(fp32x4 f) {
    uint16_t b0 = f32_to_bf16_rn(f[0]);
    uint16_t b1 = f32_to_bf16_rn(f[1]);
    uint16_t b2 = f32_to_bf16_rn(f[2]);
    uint16_t b3 = f32_to_bf16_rn(f[3]);
    return static_cast<uint64_t>(b0) |
           (static_cast<uint64_t>(b1) << 16) |
           (static_cast<uint64_t>(b2) << 32) |
           (static_cast<uint64_t>(b3) << 48);
}

__device__ __forceinline__ bf16x4 fp32x4_to_bf16x4(fp32x4 f) {
    return pack_bf16x4(
        f32_to_bf16_rn(f[0]),
        f32_to_bf16_rn(f[1]),
        f32_to_bf16_rn(f[2]),
        f32_to_bf16_rn(f[3])
    );
}

template <typename TRel>
__device__ __forceinline__ float load_rel(const TRel* p);
template <>
__device__ __forceinline__ float load_rel<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float load_rel<uint16_t>(const uint16_t* p) { return bf16_to_f32(*p); }

template <typename TRel>
__device__ __forceinline__ void store_rel(TRel* p, float v);
template <>
__device__ __forceinline__ void store_rel<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void store_rel<uint16_t>(uint16_t* p, float v) { *p = f32_to_bf16_rn(v); }

// Reduce maximum across the four 16 lane groups (grp = 0..3) owning the same `col = lane & 15`.
// Only two XOR shuffles (16 and 32) are needed to reduce across a whole query row.
__device__ __forceinline__ float warp_grp_max4(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    return v;
}

// Sum across the four 16 lane groups owning the same column index `col`.
__device__ __forceinline__ float warp_grp_sum4(float v) {
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

// Cooperatively stage a contiguous [ROWS, D] BF16 tile into padded LDS [ROWS, D_PAD] via 64 bit loads.
// Padding D by 8 elements breaks LDS bank conflicts during both row major loads and column reads.
template <int ROWS, int D, int D_PAD, int THREADS>
__device__ __forceinline__ void load_tile_bf16_lds(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ lds,
    int valid_rows
) {
    constexpr int D4 = D / 4;
    constexpr int TOTAL_VEC4 = ROWS * D4;
    const auto* src4 = reinterpret_cast<const uint64_t*>(src);
    for (int idx = threadIdx.x; idx < TOTAL_VEC4; idx += THREADS) {
        int r = idx / D4;
        int c4 = idx % D4;
        uint64_t v = (r < valid_rows) ? src4[static_cast<int64_t>(r) * D4 + c4] : 0ULL;
        *reinterpret_cast<uint64_t*>(&lds[r * D_PAD + c4 * 4]) = v;
    }
}

// Cooperatively stage a strided [ROWS, H, D] token first BF16 slice (such as dO) into padded LDS.
template <int ROWS, int D, int D_PAD, int THREADS>
__device__ __forceinline__ void load_tile_bshd_bf16_lds(
    const uint16_t* __restrict__ src_tok0,
    uint16_t* __restrict__ lds,
    int valid_rows,
    int64_t tok_stride_elems
) {
    constexpr int D4 = D / 4;
    constexpr int TOTAL_VEC4 = ROWS * D4;
    for (int idx = threadIdx.x; idx < TOTAL_VEC4; idx += THREADS) {
        int r = idx / D4;
        int c4 = idx % D4;
        uint64_t v = (r < valid_rows)
            ? *reinterpret_cast<const uint64_t*>(src_tok0 + static_cast<int64_t>(r) * tok_stride_elems + c4 * 4)
            : 0ULL;
        *reinterpret_cast<uint64_t*>(&lds[r * D_PAD + c4 * 4]) = v;
    }
}

// Section 1: Forward MFMA Attention Kernel
// Grid: (ceil(S / 64), H_q, B), Block: 256 threads (4 wavefronts x 16 query rows = Bq 64)

template <int HEAD_DIM, typename TRel, typename TSink>
__global__ void __launch_bounds__(256) sink_relbias_attn_fwd_kernel(
    const uint16_t* __restrict__ Q,          // [B, H_q, S, D]
    const uint16_t* __restrict__ K,          // [B, H_kv, S, D]
    const uint16_t* __restrict__ V,          // [B, H_kv, S, D]
    const TRel* __restrict__ rel_logits,     // [B, H_q, S, R] or nullptr
    const TSink* __restrict__ sinks,         // [B, H_q, S]
    const uint8_t* __restrict__ k_mask,      // [B, S] or nullptr
    const int32_t* __restrict__ doc_ids,     // [B, S] or nullptr
    uint16_t* __restrict__ O,                // [B, S, H_q, D] output written directly in token major layout
    float* __restrict__ LSE,                 // [B, H_q, S]
    int B,
    int H_q,
    int H_kv,
    int S,
    int R,
    int window,                              // <= 0 denotes full causal; > 0 enforces sliding window
    float attn_scale
) {
    constexpr int Bq = 64;
    constexpr int Bc = 32;
    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int D_TILES = HEAD_DIM / 16;

    int q0 = blockIdx.x * Bq;
    int h_q = blockIdx.y;
    int b = blockIdx.z;
    if (q0 >= S) return;

    int group_size = H_q / H_kv;
    int h_kv = h_q / group_size;

    // Partition 256 threads into 4 wavefronts owning 16 distinct query tokens each.
    // Within each wavefront, `col` identifies the fixed query token and `grp` splits
    // hidden dimension chunks (4 elements per chunk per 16 wide tile).
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int col = lane & 15;
    int grp = lane >> 4;

    int q0_w = q0 + wid * 16;
    int q_glob = q0_w + col;
    bool q_valid = (q_glob < S);

    int64_t q_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S;
    int64_t kv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * S;

    // Load this wavefront's [16, D] query slice into registers once as MFMA Operand B.
    bf16x4 q_reg[D_TILES];
    if (q_valid) {
        const uint64_t* q_row = reinterpret_cast<const uint64_t*>(Q + (q_head_off + q_glob) * HEAD_DIM);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            q_reg[dt] = u64_to_bf16x4(q_row[dt * 4 + grp]);
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) q_reg[dt] = pack_bf16x4(0, 0, 0, 0);
    }

    // Seed online softmax with the virtual per token sink token (`l_0 = 1.0`, `O_0 = 0`).
    float sink_val = q_valid ? load_rel(&sinks[q_head_off + q_glob]) : 0.0f;
    float m_q = sink_val;
    float l_q = 1.0f;

    fp32x4 o_t_acc[D_TILES];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) o_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Union LDS across K/V tile streaming and the coalesced O epilogue store (17.4 KB for D=128).
    union SmemFwd {
        struct {
            uint16_t K[Bc * D_PAD];
            uint16_t V[Bc * D_PAD];
        } kv;
        uint16_t O[Bq * D_PAD];
    };
    __shared__ SmemFwd smem;
    uint16_t* lds_K = smem.kv.K;
    uint16_t* lds_V = smem.kv.V;

    // Narrow the key scan bounds to keys reachable by queries inside `[q0, q0 + Bq)`.
    int k_start = (window > 0) ? max(0, ((q0 - window + 1) / Bc) * Bc) : 0;
    int k_end = min(S, q0 + Bq);

    const TRel* rel_q_ptr = (rel_logits != nullptr && q_valid)
        ? (rel_logits + (q_head_off + q_glob) * R)
        : nullptr;
    const uint8_t* km_b = (k_mask != nullptr) ? (k_mask + static_cast<int64_t>(b) * S) : nullptr;
    const int32_t* doc_b = (doc_ids != nullptr) ? (doc_ids + static_cast<int64_t>(b) * S) : nullptr;
    int doc_q = (doc_b != nullptr && q_valid) ? doc_b[q_glob] : 0;

    for (int k0 = k_start; k0 < k_end; k0 += Bc) {
        int valid_k_rows = min(Bc, S - k0);
        load_tile_bf16_lds<Bc, HEAD_DIM, D_PAD, 256>(
            K + (kv_head_off + k0) * HEAD_DIM, lds_K, valid_k_rows);
        load_tile_bf16_lds<Bc, HEAD_DIM, D_PAD, 256>(
            V + (kv_head_off + k0) * HEAD_DIM, lds_V, valid_k_rows);
        __syncthreads();

        // Compute S^T = K @ Q^T across two 16 key subblocks. Each lane accumulates 4 keys per subblock.
        fp32x4 st[2];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            st[kb] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row_lds = kb * 16 + col;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                bf16x4 a_k = u64_to_bf16x4(
                    *reinterpret_cast<const uint64_t*>(&lds_K[k_row_lds * D_PAD + dt * 16 + grp * 4]));
                st[kb] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_k, q_reg[dt], st[kb], 0, 0, 0);
            }
        }

        // Apply attention scale, on the fly relative bias at dist = q_glob minus kg, and causal/window/pad masks.
        float local_max = -INFINITY;
        uint32_t valid_bits = 0u;
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int k_base_lane = k0 + kb * 16 + grp * 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kg = k_base_lane + r;
                int dist = q_glob - kg;
                bool ok = q_valid && (kg < S) && (dist >= 0) &&
                          (window <= 0 || dist < window) &&
                          (km_b == nullptr || km_b[kg] != 0) &&
                          (doc_b == nullptr || (doc_q >= 0 && doc_b[kg] == doc_q));
                if (ok) {
                    float s = st[kb][r] * attn_scale;
                    if (rel_q_ptr != nullptr && dist < R) {
                        s += load_rel(&rel_q_ptr[dist]);
                    }
                    st[kb][r] = s;
                    local_max = fmaxf(local_max, s);
                    valid_bits |= (1u << (kb * 4 + r));
                }
            }
        }

        // Synchronize row maxima and running exponentials across the 4 groups sharing query `col`.
        float tile_max = warp_grp_max4(local_max);
        float m_new = fmaxf(m_q, tile_max);
        float rescale = expf(m_q - m_new);

        float local_sum = 0.0f;
        bf16x4 pt_bf[2];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            fp32x4 pf;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float p = ((valid_bits >> (kb * 4 + r)) & 1u) ? expf(st[kb][r] - m_new) : 0.0f;
                pf[r] = p;
                local_sum += p;
            }
            pt_bf[kb] = fp32x4_to_bf16x4(pf);
        }

        float tile_sum = warp_grp_sum4(local_sum);
        l_q = l_q * rescale + tile_sum;
        m_q = m_new;

        // Accumulate O^T += V^T @ P^T directly in MFMA units without transposing P^T.
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_t_acc[dt] *= rescale;
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int k_lds_base = kb * 16 + grp * 4;
                int d_lds = dt * 16 + col;
                bf16x4 a_vt = pack_bf16x4(
                    lds_V[(k_lds_base + 0) * D_PAD + d_lds],
                    lds_V[(k_lds_base + 1) * D_PAD + d_lds],
                    lds_V[(k_lds_base + 2) * D_PAD + d_lds],
                    lds_V[(k_lds_base + 3) * D_PAD + d_lds]
                );
                o_t_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vt, pt_bf[kb], o_t_acc[dt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    // Store LSE [B, H_q, S] once per query row, then transpose normalize O into LDS for coalesced [B, S, H_q, D] writes.
    float inv_l = 1.0f / l_q;
    if (q_valid && grp == 0) {
        LSE[q_head_off + q_glob] = m_q + logf(l_q);
    }

    uint16_t* lds_O = smem.O;
    if (q_valid) {
        int q_lds = wid * 16 + col;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            uint64_t out4 = fp32x4_to_u64_bf16(o_t_acc[dt] * inv_l);
            *reinterpret_cast<uint64_t*>(&lds_O[q_lds * D_PAD + dt * 16 + grp * 4]) = out4;
        }
    }
    __syncthreads();

    constexpr int D4 = HEAD_DIM / 4;
    constexpr int OUT_VEC4 = Bq * D4;
    int64_t o_batch_off = static_cast<int64_t>(b) * S * H_q * HEAD_DIM;
    for (int idx = threadIdx.x; idx < OUT_VEC4; idx += 256) {
        int ql = idx / D4;
        int c4 = idx % D4;
        int qg = q0 + ql;
        if (qg < S) {
            uint64_t v = *reinterpret_cast<const uint64_t*>(&lds_O[ql * D_PAD + c4 * 4]);
            *reinterpret_cast<uint64_t*>(O + o_batch_off + (static_cast<int64_t>(qg) * H_q + h_q) * HEAD_DIM + c4 * 4) = v;
        }
    }
}

// Section 2: Backward Prep Kernel (D_q = sum_d(dO * O) and d_sink_q = -exp(sink_q - LSE_q) * D_q)

template <int HEAD_DIM, typename TSink>
__global__ void sink_relbias_bwd_prep_kernel(
    const uint16_t* __restrict__ O,       // [B, S, H_q, D]
    const uint16_t* __restrict__ dO,      // [B, S, H_q, D]
    const float* __restrict__ LSE,        // [B, H_q, S]
    const TSink* __restrict__ sinks,      // [B, H_q, S]
    float* __restrict__ D_out,            // [B, H_q, S]
    TSink* __restrict__ d_sinks,          // [B, H_q, S]
    int B,
    int H_q,
    int S
) {
    // Assign 16 lanes per query token row (16 rows per 256 thread CTA).
    int row_in_cta = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int64_t global_row = static_cast<int64_t>(blockIdx.x) * 16 + row_in_cta;
    int64_t total_rows = static_cast<int64_t>(B) * H_q * S;
    if (global_row >= total_rows) return;

    int q = static_cast<int>(global_row % S);
    int64_t rem = global_row / S;
    int h_q = static_cast<int>(rem % H_q);
    int b = static_cast<int>(rem / H_q);

    int64_t tok_head_off = (static_cast<int64_t>(b) * S * H_q + static_cast<int64_t>(q) * H_q + h_q) * HEAD_DIM;
    float sum_d = 0.0f;

    // Use 128 bit uint4 loads for D=128 (8 elements per lane) and 64 bit uint64 loads for D=64 (4 elements per lane).
    if constexpr (HEAD_DIM == 128) {
        uint4 o_v = reinterpret_cast<const uint4*>(O + tok_head_off)[sub_lane];
        uint4 do_v = reinterpret_cast<const uint4*>(dO + tok_head_off)[sub_lane];
        uint32_t ow[4] = {o_v.x, o_v.y, o_v.z, o_v.w};
        uint32_t dow[4] = {do_v.x, do_v.y, do_v.z, do_v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum_d += bf16_to_f32(static_cast<uint16_t>(ow[k] & 0xFFFFu)) *
                     bf16_to_f32(static_cast<uint16_t>(dow[k] & 0xFFFFu));
            sum_d += bf16_to_f32(static_cast<uint16_t>(ow[k] >> 16)) *
                     bf16_to_f32(static_cast<uint16_t>(dow[k] >> 16));
        }
    } else {
        uint64_t o_v = reinterpret_cast<const uint64_t*>(O + tok_head_off)[sub_lane];
        uint64_t do_v = reinterpret_cast<const uint64_t*>(dO + tok_head_off)[sub_lane];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum_d += bf16_to_f32(static_cast<uint16_t>((o_v >> (k * 16)) & 0xFFFFu)) *
                     bf16_to_f32(static_cast<uint16_t>((do_v >> (k * 16)) & 0xFFFFu));
        }
    }

    sum_d += __shfl_xor(sum_d, 1, 64);
    sum_d += __shfl_xor(sum_d, 2, 64);
    sum_d += __shfl_xor(sum_d, 4, 64);
    sum_d += __shfl_xor(sum_d, 8, 64);

    if (sub_lane == 0) {
        D_out[global_row] = sum_d;
        float sink_val = load_rel(&sinks[global_row]);
        float p_sink = expf(sink_val - LSE[global_row]);
        store_rel(&d_sinks[global_row], -p_sink * sum_d);
    }
}

// Section 3: Backward dQ and Atomic Free d_rel_logits Kernel
// Grid: (ceil(S / 64), H_q, B), Block: 256 threads

template <int HEAD_DIM, typename TRel>
__global__ void __launch_bounds__(256) sink_relbias_bwd_dq_kernel(
    const uint16_t* __restrict__ Q,          // [B, H_q, S, D]
    const uint16_t* __restrict__ K,          // [B, H_kv, S, D]
    const uint16_t* __restrict__ V,          // [B, H_kv, S, D]
    const uint16_t* __restrict__ dO,         // [B, S, H_q, D]
    const TRel* __restrict__ rel_logits,     // [B, H_q, S, R] or nullptr
    const float* __restrict__ LSE,           // [B, H_q, S]
    const float* __restrict__ D_in,          // [B, H_q, S]
    const uint8_t* __restrict__ k_mask,      // [B, S] or nullptr
    const int32_t* __restrict__ doc_ids,     // [B, S] or nullptr
    uint16_t* __restrict__ dQ,               // [B, H_q, S, D]
    TRel* __restrict__ d_rel_logits,         // [B, H_q, S, R] or nullptr (prezeroed)
    int B,
    int H_q,
    int H_kv,
    int S,
    int R,
    int window,
    float attn_scale
) {
    constexpr int Bq = 64;
    constexpr int Bc = 32;
    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int D_TILES = HEAD_DIM / 16;

    int q0 = blockIdx.x * Bq;
    int h_q = blockIdx.y;
    int b = blockIdx.z;
    if (q0 >= S) return;

    int group_size = H_q / H_kv;
    int h_kv = h_q / group_size;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int col = lane & 15;
    int grp = lane >> 4;

    int q0_w = q0 + wid * 16;
    int q_glob = q0_w + col;
    bool q_valid = (q_glob < S);

    int64_t q_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S;
    int64_t kv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * S;

    bf16x4 q_reg[D_TILES];
    bf16x4 do_reg[D_TILES];
    fp32x4 dq_t_acc[D_TILES];

    // Hold both Q and dO slices in registers while K and V stream through LDS.
    if (q_valid) {
        const uint64_t* q_row = reinterpret_cast<const uint64_t*>(Q + (q_head_off + q_glob) * HEAD_DIM);
        int64_t do_off = (static_cast<int64_t>(b) * S * H_q + static_cast<int64_t>(q_glob) * H_q + h_q) * HEAD_DIM;
        const uint64_t* do_row = reinterpret_cast<const uint64_t*>(dO + do_off);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            q_reg[dt] = u64_to_bf16x4(q_row[dt * 4 + grp]);
            do_reg[dt] = u64_to_bf16x4(do_row[dt * 4 + grp]);
            dq_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            q_reg[dt] = pack_bf16x4(0, 0, 0, 0);
            do_reg[dt] = pack_bf16x4(0, 0, 0, 0);
            dq_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    float lse_q = q_valid ? LSE[q_head_off + q_glob] : 0.0f;
    float d_val = q_valid ? D_in[q_head_off + q_glob] : 0.0f;

    union SmemBwdDq {
        struct {
            uint16_t K[Bc * D_PAD];
            uint16_t V[Bc * D_PAD];
        } kv;
        uint16_t dQ[Bq * D_PAD];
    };
    __shared__ SmemBwdDq smem;
    uint16_t* lds_K = smem.kv.K;
    uint16_t* lds_V = smem.kv.V;

    int k_start = (window > 0) ? max(0, ((q0 - window + 1) / Bc) * Bc) : 0;
    int k_end = min(S, q0 + Bq);

    const TRel* rel_q_ptr = (rel_logits != nullptr && q_valid)
        ? (rel_logits + (q_head_off + q_glob) * R)
        : nullptr;
    TRel* drel_q_ptr = (d_rel_logits != nullptr && q_valid)
        ? (d_rel_logits + (q_head_off + q_glob) * R)
        : nullptr;
    const uint8_t* km_b = (k_mask != nullptr) ? (k_mask + static_cast<int64_t>(b) * S) : nullptr;
    const int32_t* doc_b = (doc_ids != nullptr) ? (doc_ids + static_cast<int64_t>(b) * S) : nullptr;
    int doc_q = (doc_b != nullptr && q_valid) ? doc_b[q_glob] : 0;

    for (int k0 = k_start; k0 < k_end; k0 += Bc) {
        int valid_k_rows = min(Bc, S - k0);
        load_tile_bf16_lds<Bc, HEAD_DIM, D_PAD, 256>(
            K + (kv_head_off + k0) * HEAD_DIM, lds_K, valid_k_rows);
        load_tile_bf16_lds<Bc, HEAD_DIM, D_PAD, 256>(
            V + (kv_head_off + k0) * HEAD_DIM, lds_V, valid_k_rows);
        __syncthreads();

        // Recompute S^T = K @ Q^T and attention value gradient dP^T = V @ dO^T in parallel.
        fp32x4 st[2];
        fp32x4 dpt[2];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            st[kb] = {0.0f, 0.0f, 0.0f, 0.0f};
            dpt[kb] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row_lds = kb * 16 + col;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                bf16x4 a_k = u64_to_bf16x4(
                    *reinterpret_cast<const uint64_t*>(&lds_K[k_row_lds * D_PAD + dt * 16 + grp * 4]));
                bf16x4 a_v = u64_to_bf16x4(
                    *reinterpret_cast<const uint64_t*>(&lds_V[k_row_lds * D_PAD + dt * 16 + grp * 4]));
                st[kb] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_k, q_reg[dt], st[kb], 0, 0, 0);
                dpt[kb] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_v, do_reg[dt], dpt[kb], 0, 0, 0);
            }
        }

        // Derive dS^T = P^T * (dP^T - D_q). Every (q_glob, kg) pair maps uniquely to distance
        // `dist = q_glob minus kg`, allowing direct lock free writes to d_rel_logits.
        bf16x4 dst_bf[2];
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            fp32x4 ds;
            int k_base_lane = k0 + kb * 16 + grp * 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kg = k_base_lane + r;
                int dist = q_glob - kg;
                bool ok = q_valid && (kg < S) && (dist >= 0) &&
                          (window <= 0 || dist < window) &&
                          (km_b == nullptr || km_b[kg] != 0) &&
                          (doc_b == nullptr || (doc_q >= 0 && doc_b[kg] == doc_q));
                if (ok) {
                    float s = st[kb][r] * attn_scale;
                    if (rel_q_ptr != nullptr && dist < R) {
                        s += load_rel(&rel_q_ptr[dist]);
                    }
                    float p = expf(s - lse_q);
                    float dsv = p * (dpt[kb][r] - d_val);
                    ds[r] = dsv;
                    if (drel_q_ptr != nullptr && dist < R) {
                        store_rel(&drel_q_ptr[dist], dsv);
                    }
                } else {
                    ds[r] = 0.0f;
                }
            }
            dst_bf[kb] = fp32x4_to_bf16x4(ds);
        }

        // Accumulate dQ^T += K^T @ dS^T, multiplying by attn_scale once before storing out.
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int k_lds_base = kb * 16 + grp * 4;
                int d_lds = dt * 16 + col;
                bf16x4 a_kt = pack_bf16x4(
                    lds_K[(k_lds_base + 0) * D_PAD + d_lds],
                    lds_K[(k_lds_base + 1) * D_PAD + d_lds],
                    lds_K[(k_lds_base + 2) * D_PAD + d_lds],
                    lds_K[(k_lds_base + 3) * D_PAD + d_lds]
                );
                dq_t_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_kt, dst_bf[kb], dq_t_acc[dt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    // Flush dQ [B, H_q, S, D] through union LDS to coalesce global HBM transactions.
    uint16_t* lds_dQ = smem.dQ;
    if (q_valid) {
        int q_lds = wid * 16 + col;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            uint64_t out4 = fp32x4_to_u64_bf16(dq_t_acc[dt] * attn_scale);
            *reinterpret_cast<uint64_t*>(&lds_dQ[q_lds * D_PAD + dt * 16 + grp * 4]) = out4;
        }
    }
    __syncthreads();

    constexpr int D4 = HEAD_DIM / 4;
    constexpr int OUT_VEC4 = Bq * D4;
    for (int idx = threadIdx.x; idx < OUT_VEC4; idx += 256) {
        int ql = idx / D4;
        int c4 = idx % D4;
        int qg = q0 + ql;
        if (qg < S) {
            uint64_t v = *reinterpret_cast<const uint64_t*>(&lds_dQ[ql * D_PAD + c4 * 4]);
            *reinterpret_cast<uint64_t*>(dQ + (q_head_off + qg) * HEAD_DIM + c4 * 4) = v;
        }
    }
}

// Section 4: Backward dK and dV with Persistent GQA Head Loop (Zero Atomics)
// Grid: (ceil(S / 64), H_kv, B), Block: 256 threads (4 wavefronts x 16 keys = Bc 64)

template <int HEAD_DIM, typename TRel>
__global__ void __launch_bounds__(256) sink_relbias_bwd_dkdv_kernel(
    const uint16_t* __restrict__ Q,          // [B, H_q, S, D]
    const uint16_t* __restrict__ K,          // [B, H_kv, S, D]
    const uint16_t* __restrict__ V,          // [B, H_kv, S, D]
    const uint16_t* __restrict__ dO,         // [B, S, H_q, D]
    const TRel* __restrict__ rel_logits,     // [B, H_q, S, R] or nullptr
    const float* __restrict__ LSE,           // [B, H_q, S]
    const float* __restrict__ D_in,          // [B, H_q, S]
    const uint8_t* __restrict__ k_mask,      // [B, S] or nullptr
    const int32_t* __restrict__ doc_ids,     // [B, S] or nullptr
    uint16_t* __restrict__ dK,               // [B, H_kv, S, D]
    uint16_t* __restrict__ dV,               // [B, H_kv, S, D]
    int B,
    int H_q,
    int H_kv,
    int S,
    int R,
    int window,
    float attn_scale
) {
    constexpr int Bc = 64;
    constexpr int Bq = 32;
    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int D_TILES = HEAD_DIM / 16;

    int k0 = blockIdx.x * Bc;
    int h_kv = blockIdx.y;
    int b = blockIdx.z;
    if (k0 >= S) return;

    int group_size = H_q / H_kv;
    int h_q_start = h_kv * group_size;

    // Here `col` selects the fixed key token per lane, so S = Q @ K^T and dP = dO @ V^T
    // leave P and dS aligned with Operand B for dV^T += dO^T @ P and dK^T += Q^T @ dS.
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int col = lane & 15;
    int grp = lane >> 4;

    int k0_w = k0 + wid * 16;
    int k_glob = k0_w + col;
    const int32_t* doc_b = (doc_ids != nullptr) ? (doc_ids + static_cast<int64_t>(b) * S) : nullptr;
    int doc_k = (doc_b != nullptr && k_glob < S) ? doc_b[k_glob] : 0;
    bool k_valid = (k_glob < S) && (k_mask == nullptr || k_mask[static_cast<int64_t>(b) * S + k_glob] != 0) &&
                   (doc_b == nullptr || doc_k >= 0);

    int64_t kv_head_off = (static_cast<int64_t>(b) * H_kv + h_kv) * S;

    bf16x4 k_reg[D_TILES];
    bf16x4 v_reg[D_TILES];
    fp32x4 dk_t_acc[D_TILES];
    fp32x4 dv_t_acc[D_TILES];

    // Hold this CTA's K and V slice in registers across every GQA query head in the group.
    if (k_glob < S) {
        const uint64_t* k_row = reinterpret_cast<const uint64_t*>(K + (kv_head_off + k_glob) * HEAD_DIM);
        const uint64_t* v_row = reinterpret_cast<const uint64_t*>(V + (kv_head_off + k_glob) * HEAD_DIM);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            k_reg[dt] = u64_to_bf16x4(k_row[dt * 4 + grp]);
            v_reg[dt] = u64_to_bf16x4(v_row[dt * 4 + grp]);
            dk_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
            dv_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            k_reg[dt] = pack_bf16x4(0, 0, 0, 0);
            v_reg[dt] = pack_bf16x4(0, 0, 0, 0);
            dk_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
            dv_t_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Reuse one 17.4 KB LDS union across (Q, dO) tile streaming and the sequential dK, dV flush.
    union SmemDkDv {
        struct {
            uint16_t Q[Bq * D_PAD];
            uint16_t dO[Bq * D_PAD];
            float LSE[Bq];
            float D[Bq];
            int doc_id[Bq];
        } loop;
        uint16_t out[Bc * D_PAD];
    };
    __shared__ SmemDkDv smem;
    uint16_t* lds_Q = smem.loop.Q;
    uint16_t* lds_dO = smem.loop.dO;
    float* lds_LSE = smem.loop.LSE;
    float* lds_D = smem.loop.D;
    int* lds_doc = smem.loop.doc_id;

    int q_start = (k0 / Bq) * Bq;
    int q_end = (window > 0) ? min(S, k0 + Bc - 1 + window) : S;

    for (int g = 0; g < group_size; ++g) {
        int h_q = h_q_start + g;
        int64_t q_head_off = (static_cast<int64_t>(b) * H_q + h_q) * S;
        const uint16_t* dO_base = dO + (static_cast<int64_t>(b) * S * H_q + h_q) * HEAD_DIM;

        for (int q0 = q_start; q0 < q_end; q0 += Bq) {
            int valid_q_rows = min(Bq, S - q0);
            load_tile_bf16_lds<Bq, HEAD_DIM, D_PAD, 256>(
                Q + (q_head_off + q0) * HEAD_DIM, lds_Q, valid_q_rows);
            load_tile_bshd_bf16_lds<Bq, HEAD_DIM, D_PAD, 256>(
                dO_base + static_cast<int64_t>(q0) * H_q * HEAD_DIM, lds_dO, valid_q_rows,
                static_cast<int64_t>(H_q) * HEAD_DIM);
            if (threadIdx.x < Bq) {
                int ql = threadIdx.x;
                lds_LSE[ql] = (ql < valid_q_rows) ? LSE[q_head_off + q0 + ql] : 0.0f;
                lds_D[ql] = (ql < valid_q_rows) ? D_in[q_head_off + q0 + ql] : 0.0f;
                lds_doc[ql] = (doc_b != nullptr && ql < valid_q_rows) ? doc_b[q0 + ql] : -1;
            }
            __syncthreads();

            #pragma unroll
            for (int qb = 0; qb < 2; ++qb) {
                int q_base_lds = qb * 16;
                int q_row_lds = q_base_lds + col;

                fp32x4 s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
                fp32x4 dp_acc = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    bf16x4 a_q = u64_to_bf16x4(
                        *reinterpret_cast<const uint64_t*>(&lds_Q[q_row_lds * D_PAD + dt * 16 + grp * 4]));
                    bf16x4 a_do = u64_to_bf16x4(
                        *reinterpret_cast<const uint64_t*>(&lds_dO[q_row_lds * D_PAD + dt * 16 + grp * 4]));
                    s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_q, k_reg[dt], s_acc, 0, 0, 0);
                    dp_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_do, v_reg[dt], dp_acc, 0, 0, 0);
                }

                fp32x4 p_f;
                fp32x4 ds_f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int ql = q_base_lds + grp * 4 + r;
                    int qg = q0 + ql;
                    int dist = qg - k_glob;
                    bool ok = k_valid && (qg < S) && (dist >= 0) && (window <= 0 || dist < window) &&
                              (doc_b == nullptr || lds_doc[ql] == doc_k);
                    if (ok) {
                        float s = s_acc[r] * attn_scale;
                        if (rel_logits != nullptr && dist < R) {
                            s += load_rel(&rel_logits[(q_head_off + qg) * R + dist]);
                        }
                        float p = expf(s - lds_LSE[ql]);
                        p_f[r] = p;
                        ds_f[r] = p * (dp_acc[r] - lds_D[ql]);
                    } else {
                        p_f[r] = 0.0f;
                        ds_f[r] = 0.0f;
                    }
                }
                bf16x4 p_bf = fp32x4_to_bf16x4(p_f);
                bf16x4 ds_bf = fp32x4_to_bf16x4(ds_f);

                // Both dV^T += dO^T @ P and dK^T += Q^T @ dS accumulate over query tiles in registers.
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    int ql_b = q_base_lds + grp * 4;
                    int d_lds = dt * 16 + col;
                    bf16x4 a_dot = pack_bf16x4(
                        lds_dO[(ql_b + 0) * D_PAD + d_lds],
                        lds_dO[(ql_b + 1) * D_PAD + d_lds],
                        lds_dO[(ql_b + 2) * D_PAD + d_lds],
                        lds_dO[(ql_b + 3) * D_PAD + d_lds]
                    );
                    bf16x4 a_qt = pack_bf16x4(
                        lds_Q[(ql_b + 0) * D_PAD + d_lds],
                        lds_Q[(ql_b + 1) * D_PAD + d_lds],
                        lds_Q[(ql_b + 2) * D_PAD + d_lds],
                        lds_Q[(ql_b + 3) * D_PAD + d_lds]
                    );
                    dv_t_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_dot, p_bf, dv_t_acc[dt], 0, 0, 0);
                    dk_t_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_qt, ds_bf, dk_t_acc[dt], 0, 0, 0);
                }
            }
            __syncthreads();
        }
    }

    // Sequentially flush dK and dV through shared LDS so total LDS remains bounded at 17.4 KB.
    constexpr int D4 = HEAD_DIM / 4;
    constexpr int OUT_VEC4 = Bc * D4;
    uint16_t* lds_out = smem.out;

    if (k_glob < S) {
        int k_lds = wid * 16 + col;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            *reinterpret_cast<uint64_t*>(&lds_out[k_lds * D_PAD + dt * 16 + grp * 4]) =
                fp32x4_to_u64_bf16(dk_t_acc[dt] * attn_scale);
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < OUT_VEC4; idx += 256) {
        int kl = idx / D4;
        int c4 = idx % D4;
        int kg = k0 + kl;
        if (kg < S) {
            *reinterpret_cast<uint64_t*>(dK + (kv_head_off + kg) * HEAD_DIM + c4 * 4) =
                *reinterpret_cast<const uint64_t*>(&lds_out[kl * D_PAD + c4 * 4]);
        }
    }
    __syncthreads();

    if (k_glob < S) {
        int k_lds = wid * 16 + col;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            *reinterpret_cast<uint64_t*>(&lds_out[k_lds * D_PAD + dt * 16 + grp * 4]) =
                fp32x4_to_u64_bf16(dv_t_acc[dt]);
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < OUT_VEC4; idx += 256) {
        int kl = idx / D4;
        int c4 = idx % D4;
        int kg = k0 + kl;
        if (kg < S) {
            *reinterpret_cast<uint64_t*>(dV + (kv_head_off + kg) * HEAD_DIM + c4 * 4) =
                *reinterpret_cast<const uint64_t*>(&lds_out[kl * D_PAD + c4 * 4]);
        }
    }
}

// Host dispatch templates mapping runtime head dimension and bias/sink dtypes cleanly.

template <int HEAD_DIM>
void dispatch_sink_relbias_fwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const void* rel_logits, const void* sinks, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* O, float* LSE,
    int B, int H_q, int H_kv, int S, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream
) {
    dim3 grid((S + 63) / 64, H_q, B);
    if (rel_bf16 && sink_bf16) {
        sink_relbias_attn_fwd_kernel<HEAD_DIM, uint16_t, uint16_t><<<grid, 256, 0, stream>>>(
            Q, K, V, reinterpret_cast<const uint16_t*>(rel_logits), reinterpret_cast<const uint16_t*>(sinks),
            k_mask, doc_ids, O, LSE, B, H_q, H_kv, S, R, window, attn_scale);
    } else if (rel_bf16 && !sink_bf16) {
        sink_relbias_attn_fwd_kernel<HEAD_DIM, uint16_t, float><<<grid, 256, 0, stream>>>(
            Q, K, V, reinterpret_cast<const uint16_t*>(rel_logits), reinterpret_cast<const float*>(sinks),
            k_mask, doc_ids, O, LSE, B, H_q, H_kv, S, R, window, attn_scale);
    } else if (!rel_bf16 && sink_bf16) {
        sink_relbias_attn_fwd_kernel<HEAD_DIM, float, uint16_t><<<grid, 256, 0, stream>>>(
            Q, K, V, reinterpret_cast<const float*>(rel_logits), reinterpret_cast<const uint16_t*>(sinks),
            k_mask, doc_ids, O, LSE, B, H_q, H_kv, S, R, window, attn_scale);
    } else {
        sink_relbias_attn_fwd_kernel<HEAD_DIM, float, float><<<grid, 256, 0, stream>>>(
            Q, K, V, reinterpret_cast<const float*>(rel_logits), reinterpret_cast<const float*>(sinks),
            k_mask, doc_ids, O, LSE, B, H_q, H_kv, S, R, window, attn_scale);
    }
}

void launch_sink_relbias_attn_fwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const void* rel_logits, const void* sinks, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* O, float* LSE,
    int B, int H_q, int H_kv, int S, int D, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream
) {
    if (B == 0 || S == 0 || H_q == 0) return;
    if (D == 128) {
        dispatch_sink_relbias_fwd<128>(
            Q, K, V, rel_logits, sinks, k_mask, doc_ids, O, LSE,
            B, H_q, H_kv, S, R, window, attn_scale, rel_bf16, sink_bf16, stream);
    } else if (D == 64) {
        dispatch_sink_relbias_fwd<64>(
            Q, K, V, rel_logits, sinks, k_mask, doc_ids, O, LSE,
            B, H_q, H_kv, S, R, window, attn_scale, rel_bf16, sink_bf16, stream);
    }
}

template <int HEAD_DIM>
void dispatch_sink_relbias_bwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const uint16_t* O, const uint16_t* dO,
    const void* rel_logits, const void* sinks, const float* LSE, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* dQ, uint16_t* dK, uint16_t* dV,
    void* d_rel_logits, void* d_sinks, float* D_buf,
    int B, int H_q, int H_kv, int S, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream
) {
    int64_t total_rows = static_cast<int64_t>(B) * H_q * S;
    int64_t prep_grid = (total_rows + 15) / 16;
    if (sink_bf16) {
        sink_relbias_bwd_prep_kernel<HEAD_DIM, uint16_t><<<prep_grid, 256, 0, stream>>>(
            O, dO, LSE, reinterpret_cast<const uint16_t*>(sinks),
            D_buf, reinterpret_cast<uint16_t*>(d_sinks), B, H_q, S);
    } else {
        sink_relbias_bwd_prep_kernel<HEAD_DIM, float><<<prep_grid, 256, 0, stream>>>(
            O, dO, LSE, reinterpret_cast<const float*>(sinks),
            D_buf, reinterpret_cast<float*>(d_sinks), B, H_q, S);
    }

    dim3 grid_dq((S + 63) / 64, H_q, B);
    dim3 grid_dkdv((S + 63) / 64, H_kv, B);
    if (rel_bf16) {
        sink_relbias_bwd_dq_kernel<HEAD_DIM, uint16_t><<<grid_dq, 256, 0, stream>>>(
            Q, K, V, dO,
            reinterpret_cast<const uint16_t*>(rel_logits), LSE, D_buf, k_mask, doc_ids,
            dQ, reinterpret_cast<uint16_t*>(d_rel_logits),
            B, H_q, H_kv, S, R, window, attn_scale);
        sink_relbias_bwd_dkdv_kernel<HEAD_DIM, uint16_t><<<grid_dkdv, 256, 0, stream>>>(
            Q, K, V, dO,
            reinterpret_cast<const uint16_t*>(rel_logits), LSE, D_buf, k_mask, doc_ids,
            dK, dV, B, H_q, H_kv, S, R, window, attn_scale);
    } else {
        sink_relbias_bwd_dq_kernel<HEAD_DIM, float><<<grid_dq, 256, 0, stream>>>(
            Q, K, V, dO,
            reinterpret_cast<const float*>(rel_logits), LSE, D_buf, k_mask, doc_ids,
            dQ, reinterpret_cast<float*>(d_rel_logits),
            B, H_q, H_kv, S, R, window, attn_scale);
        sink_relbias_bwd_dkdv_kernel<HEAD_DIM, float><<<grid_dkdv, 256, 0, stream>>>(
            Q, K, V, dO,
            reinterpret_cast<const float*>(rel_logits), LSE, D_buf, k_mask, doc_ids,
            dK, dV, B, H_q, H_kv, S, R, window, attn_scale);
    }
}

void launch_sink_relbias_attn_bwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const uint16_t* O, const uint16_t* dO,
    const void* rel_logits, const void* sinks, const float* LSE, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* dQ, uint16_t* dK, uint16_t* dV,
    void* d_rel_logits, void* d_sinks, float* D_buf,
    int B, int H_q, int H_kv, int S, int D, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream
) {
    if (B == 0 || S == 0 || H_q == 0) return;
    if (D == 128) {
        dispatch_sink_relbias_bwd<128>(
            Q, K, V, O, dO, rel_logits, sinks, LSE, k_mask, doc_ids, dQ, dK, dV, d_rel_logits, d_sinks, D_buf,
            B, H_q, H_kv, S, R, window, attn_scale, rel_bf16, sink_bf16, stream);
    } else if (D == 64) {
        dispatch_sink_relbias_bwd<64>(
            Q, K, V, O, dO, rel_logits, sinks, LSE, k_mask, doc_ids, dQ, dK, dV, d_rel_logits, d_sinks, D_buf,
            B, H_q, H_kv, S, R, window, attn_scale, rel_bf16, sink_bf16, stream);
    }
}

}  // namespace inkling_hip
