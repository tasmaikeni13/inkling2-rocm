// Fused Softcapped Cross-Entropy Forward & In-Place Backward Kernels for AMD MI300X (gfx942).
//
// Operates directly on raw BF16 GEMM logits `[M, V]` without allocating an `[M, V]` FP32 tensor:
//   1. `softcap_ce_fwd_bf16_kernel`: single-pass vectorized `uint4` (8 BF16 elements per load)
//      online softmax over `s * tanh(z / s)`, emitting per-row `NLL` and `LSE` (`4 bytes * M`).
//   2. `softcap_ce_bwd_inplace_bf16_kernel`: reads raw BF16 logits and saved `LSE`, overwrites
//      logits **in-place** with `(softmax(logit) - onehot) * (1 - tanh^2) * grad_scale` in BF16.

#include "common.cuh"

namespace inkling_hip {

__device__ __forceinline__ float softcap_val(float z, bool use_cap, float softcap, float inv_cap) {
    return use_cap ? (softcap * tanhf(z * inv_cap)) : z;
}

__device__ __forceinline__ void combine_online_softmax(
    float& m_a, float& d_a, float m_b, float d_b
) {
    if (d_b <= 0.0f) return;
    if (d_a <= 0.0f) {
        m_a = m_b;
        d_a = d_b;
        return;
    }
    float m_new = fmaxf(m_a, m_b);
    d_a = d_a * expf(m_a - m_new) + d_b * expf(m_b - m_new);
    m_a = m_new;
}

__device__ __forceinline__ void online_step(float& m, float& d, float val) {
    if (d <= 0.0f) {
        m = val;
        d = 1.0f;
    } else if (val > m) {
        d = d * expf(m - val) + 1.0f;
        m = val;
    } else {
        d += expf(val - m);
    }
}

// Grid: M blocks (one row per block), Block: 512 threads (8 wavefronts x 64)
__global__ void __launch_bounds__(512) softcap_ce_fwd_bf16_kernel(
    const uint16_t* __restrict__ raw_logits, // [M, V]
    const int64_t* __restrict__ targets,     // [M]
    float* __restrict__ nll_out,             // [M]
    float* __restrict__ lse_out,             // [M]
    int64_t M,
    int64_t V,
    float softcap,
    float inv_cap,
    bool use_cap
) {
    int64_t row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    const uint16_t* row_ptr = raw_logits + row * V;

    // Peel 0..7 leading BF16 elements so uint4 loads are guaranteed 16-byte aligned even when V % 8 != 0.
    uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    int64_t mis_bytes = static_cast<int64_t>(addr & 15u);
    int64_t lead = (mis_bytes == 0) ? 0 : ((16 - mis_bytes) >> 1);
    if (lead > V) lead = V;

    float m_t = -INFINITY;
    float d_t = 0.0f;

    if (tid < lead) {
        float lgt = softcap_val(bf16_to_f32(row_ptr[tid]), use_cap, softcap, inv_cap);
        online_step(m_t, d_t, lgt);
    }

    int64_t rem = V - lead;
    int64_t n_vec8 = rem >> 3;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr + lead);

    for (int64_t idx = tid; idx < n_vec8; idx += 512) {
        uint4 v = vec_ptr[idx];
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float l0 = softcap_val(bf16_to_f32(static_cast<uint16_t>(w[k] & 0xFFFFu)), use_cap, softcap, inv_cap);
            online_step(m_t, d_t, l0);
            float l1 = softcap_val(bf16_to_f32(static_cast<uint16_t>(w[k] >> 16)), use_cap, softcap, inv_cap);
            online_step(m_t, d_t, l1);
        }
    }

    int64_t tail_start = lead + (n_vec8 << 3);
    int64_t tail = V - tail_start;
    if (tid < tail) {
        float lgt = softcap_val(bf16_to_f32(row_ptr[tail_start + tid]), use_cap, softcap, inv_cap);
        online_step(m_t, d_t, lgt);
    }

    // Intra-wavefront 64-lane online softmax reduction.
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        float m_o = __shfl_xor(m_t, off, 64);
        float d_o = __shfl_xor(d_t, off, 64);
        combine_online_softmax(m_t, d_t, m_o, d_o);
    }

    __shared__ float smem_m[8];
    __shared__ float smem_d[8];
    int wid = tid >> 6;
    int lane = tid & 63;
    if (lane == 0) {
        smem_m[wid] = m_t;
        smem_d[wid] = d_t;
    }
    __syncthreads();

    if (tid == 0) {
        float m_tot = smem_m[0];
        float d_tot = smem_d[0];
        #pragma unroll
        for (int w_idx = 1; w_idx < 8; ++w_idx) {
            combine_online_softmax(m_tot, d_tot, smem_m[w_idx], smem_d[w_idx]);
        }
        float lse = m_tot + logf(d_tot);
        lse_out[row] = lse;

        int64_t tgt = targets[row];
        if (tgt >= 0 && tgt < V) {
            float lgt_t = softcap_val(bf16_to_f32(row_ptr[tgt]), use_cap, softcap, inv_cap);
            nll_out[row] = lse - lgt_t;
        } else {
            nll_out[row] = 0.0f;
        }
    }
}

__device__ __forceinline__ uint16_t bwd_elem(
    uint16_t raw_bits, int64_t col, int64_t tgt, float lse, float grad_scale,
    bool use_cap, float softcap, float inv_cap
) {
    float z = bf16_to_f32(raw_bits);
    float th = use_cap ? tanhf(z * inv_cap) : 0.0f;
    float lgt = use_cap ? (softcap * th) : z;
    float p = (tgt >= 0) ? (expf(lgt - lse) - ((col == tgt) ? 1.0f : 0.0f)) : 0.0f;
    float d_cap = use_cap ? (1.0f - th * th) : 1.0f;
    return f32_to_bf16_rn(p * grad_scale * d_cap);
}

// Grid: (blocks_per_row, M), Block: 256 threads
// Block 0 for each row handles unaligned prefix/suffix elements (< 8 each), and all
// blocks stripe aligned 8-element `uint4` loads/stores across the interior.
__global__ void __launch_bounds__(256) softcap_ce_bwd_inplace_bf16_kernel(
    uint16_t* __restrict__ buf_logits,  // [M, V] read raw BF16 -> overwritten in-place
    const int64_t* __restrict__ targets,// [M]
    const float* __restrict__ lse_in,   // [M]
    int64_t M,
    int64_t V,
    float softcap,
    float inv_cap,
    bool use_cap,
    float grad_scale
) {
    int64_t row = blockIdx.y;
    if (row >= M) return;

    int tid = threadIdx.x;
    uint16_t* row_ptr = buf_logits + row * V;
    int64_t tgt = targets[row];
    float lse = lse_in[row];

    uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    int64_t mis_bytes = static_cast<int64_t>(addr & 15u);
    int64_t lead = (mis_bytes == 0) ? 0 : ((16 - mis_bytes) >> 1);
    if (lead > V) lead = V;

    if (blockIdx.x == 0 && tid < lead) {
        row_ptr[tid] = bwd_elem(row_ptr[tid], tid, tgt, lse, grad_scale, use_cap, softcap, inv_cap);
    }

    int64_t rem = V - lead;
    int64_t n_vec8 = rem >> 3;
    uint4* vec_ptr = reinterpret_cast<uint4*>(row_ptr + lead);
    int64_t g_tid = static_cast<int64_t>(blockIdx.x) * 256 + tid;
    int64_t g_stride = static_cast<int64_t>(gridDim.x) * 256;

    for (int64_t idx = g_tid; idx < n_vec8; idx += g_stride) {
        uint4 v = vec_ptr[idx];
        int64_t col_base = lead + (idx << 3);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int64_t c0 = col_base + k * 2;
            uint16_t b0 = bwd_elem(static_cast<uint16_t>(w[k] & 0xFFFFu), c0, tgt, lse, grad_scale, use_cap, softcap, inv_cap);
            uint16_t b1 = bwd_elem(static_cast<uint16_t>(w[k] >> 16), c0 + 1, tgt, lse, grad_scale, use_cap, softcap, inv_cap);
            out_w[k] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }
        vec_ptr[idx] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }

    int64_t tail_start = lead + (n_vec8 << 3);
    int64_t tail = V - tail_start;
    if (blockIdx.x == 0 && tid < tail) {
        int64_t col = tail_start + tid;
        row_ptr[col] = bwd_elem(row_ptr[col], col, tgt, lse, grad_scale, use_cap, softcap, inv_cap);
    }
}

void launch_softcap_ce_fwd_bf16(
    const uint16_t* raw_logits,
    const int64_t* targets,
    float* nll_out,
    float* lse_out,
    int64_t M,
    int64_t V,
    float softcap,
    hipStream_t stream
) {
    if (M <= 0 || V <= 0) return;
    bool use_cap = (softcap > 0.0f);
    float inv_cap = use_cap ? (1.0f / softcap) : 0.0f;
    dim3 grid(static_cast<unsigned int>(M));
    softcap_ce_fwd_bf16_kernel<<<grid, 512, 0, stream>>>(
        raw_logits, targets, nll_out, lse_out, M, V, softcap, inv_cap, use_cap
    );
}

void launch_softcap_ce_bwd_inplace_bf16(
    uint16_t* buf_logits,
    const int64_t* targets,
    const float* lse_in,
    int64_t M,
    int64_t V,
    float softcap,
    float grad_scale,
    hipStream_t stream
) {
    if (M <= 0 || V <= 0) return;
    bool use_cap = (softcap > 0.0f);
    float inv_cap = use_cap ? (1.0f / softcap) : 0.0f;
    int64_t vec_chunks = (V / 8 + 255) / 256;
    int blocks_per_row = static_cast<int>(std::min<int64_t>(std::max<int64_t>(vec_chunks, 1), 32));
    dim3 grid(blocks_per_row, static_cast<unsigned int>(M));
    softcap_ce_bwd_inplace_bf16_kernel<<<grid, 256, 0, stream>>>(
        buf_logits, targets, lse_in, M, V, softcap, inv_cap, use_cap, grad_scale
    );
}

}  // namespace inkling_hip
