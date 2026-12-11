#include "common.cuh"

namespace inkling_hip {

// Section 1: Fused Softcapped SwiGLU Activation (Forward and Backward)
//
// Forward equation:
//   g_cap = tanh(g / cap_g) * cap_g
//   sig   = sigmoid(g)
//   u_cap = tanh(u / cap_u) * cap_u
//   out   = g_cap * sig * u_cap
//
// Backward derivatives reuse cached intermediate tanh/sigmoid quantities:
//   d_gcap = 1 - tanh(g / cap_g)^2
//   d_sig  = sig * (1 - sig)
//   dg     = grad_out * u_cap * (d_gcap * sig + g_cap * d_sig)
//   du     = grad_out * g_cap * sig * (1 - tanh(u / cap_u)^2)
//
// The aligned BF16 fast path processes 4 elements at a time via 64 bit uint64_t loads.

template <typename T>
__device__ __forceinline__ float load_elem(const T* p);

template <>
__device__ __forceinline__ float load_elem<float>(const float* p) { return *p; }

template <>
__device__ __forceinline__ float load_elem<uint16_t>(const uint16_t* p) { return bf16_to_f32(*p); }

template <typename T>
__device__ __forceinline__ void store_elem(T* p, float v);

template <>
__device__ __forceinline__ void store_elem<float>(float* p, float v) { *p = v; }

template <>
__device__ __forceinline__ void store_elem<uint16_t>(uint16_t* p, float v) { *p = f32_to_bf16_rn(v); }

__global__ void softcapped_swiglu_fwd_bf16_vec4_kernel(
    const uint64_t* __restrict__ gate,
    const uint64_t* __restrict__ up,
    uint64_t* __restrict__ out,
    int64_t n_rows,
    int64_t inter_vec4,
    float inv_cap_g,
    float cap_g,
    float inv_cap_u,
    float cap_u
) {
    int64_t row = blockIdx.y;
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_rows || col >= inter_vec4) return;

    // Input rows pack gate first followed immediately by up: [..., 2 * inter_vec4].
    int64_t g_idx = row * (2 * inter_vec4) + col;
    int64_t u_idx = g_idx + inter_vec4;
    int64_t o_idx = row * inter_vec4 + col;

    uint64_t g4 = gate[g_idx];
    uint64_t u4 = up[u_idx];
    uint64_t out4 = 0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t gb = static_cast<uint16_t>((g4 >> (i * 16)) & 0xFFFFu);
        uint16_t ub = static_cast<uint16_t>((u4 >> (i * 16)) & 0xFFFFu);
        float g = bf16_to_f32(gb);
        float u = bf16_to_f32(ub);
        float g_cap = tanhf(g * inv_cap_g) * cap_g;
        float sig = 1.0f / (1.0f + __expf(-g));
        float u_cap = tanhf(u * inv_cap_u) * cap_u;
        uint16_t ob = f32_to_bf16_rn(g_cap * sig * u_cap);
        out4 |= (static_cast<uint64_t>(ob) << (i * 16));
    }
    out[o_idx] = out4;
}

template <typename T>
__global__ void softcapped_swiglu_fwd_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    int64_t n_rows,
    int64_t inter_dim,
    int64_t row_stride_in,
    float inv_cap_g,
    float cap_g,
    float inv_cap_u,
    float cap_u
) {
    int64_t row = blockIdx.y;
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_rows || col >= inter_dim) return;

    float g = load_elem(&gate[row * row_stride_in + col]);
    float u = load_elem(&up[row * row_stride_in + col]);
    float g_cap = tanhf(g * inv_cap_g) * cap_g;
    float sig = 1.0f / (1.0f + __expf(-g));
    float u_cap = tanhf(u * inv_cap_u) * cap_u;
    store_elem(&out[row * inter_dim + col], g_cap * sig * u_cap);
}

__global__ void softcapped_swiglu_bwd_bf16_vec4_kernel(
    const uint64_t* __restrict__ grad_out,
    const uint64_t* __restrict__ gate,
    const uint64_t* __restrict__ up,
    uint64_t* __restrict__ grad_gate,
    uint64_t* __restrict__ grad_up,
    int64_t n_rows,
    int64_t inter_vec4,
    float inv_cap_g,
    float cap_g,
    float inv_cap_u,
    float cap_u
) {
    int64_t row = blockIdx.y;
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_rows || col >= inter_vec4) return;

    int64_t o_idx = row * inter_vec4 + col;
    int64_t g_idx = row * (2 * inter_vec4) + col;
    int64_t u_idx = g_idx + inter_vec4;

    uint64_t go4 = grad_out[o_idx];
    uint64_t g4 = gate[g_idx];
    uint64_t u4 = up[u_idx];
    uint64_t dg4 = 0, du4 = 0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float go = bf16_to_f32(static_cast<uint16_t>((go4 >> (i * 16)) & 0xFFFFu));
        float g = bf16_to_f32(static_cast<uint16_t>((g4 >> (i * 16)) & 0xFFFFu));
        float u = bf16_to_f32(static_cast<uint16_t>((u4 >> (i * 16)) & 0xFFFFu));

        float tg = tanhf(g * inv_cap_g);
        float tu = tanhf(u * inv_cap_u);
        float g_cap = tg * cap_g;
        float u_cap = tu * cap_u;
        float sig = 1.0f / (1.0f + __expf(-g));

        float d_gcap = 1.0f - tg * tg;
        float d_ucap = 1.0f - tu * tu;
        float d_sig = sig * (1.0f - sig);

        float dg = go * u_cap * (d_gcap * sig + g_cap * d_sig);
        float du = go * g_cap * sig * d_ucap;

        dg4 |= (static_cast<uint64_t>(f32_to_bf16_rn(dg)) << (i * 16));
        du4 |= (static_cast<uint64_t>(f32_to_bf16_rn(du)) << (i * 16));
    }
    grad_gate[g_idx] = dg4;
    grad_up[u_idx] = du4;
}

template <typename T>
__global__ void softcapped_swiglu_bwd_scalar_kernel(
    const T* __restrict__ grad_out,
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ grad_gate,
    T* __restrict__ grad_up,
    int64_t n_rows,
    int64_t inter_dim,
    int64_t row_stride_in,
    float inv_cap_g,
    float cap_g,
    float inv_cap_u,
    float cap_u
) {
    int64_t row = blockIdx.y;
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_rows || col >= inter_dim) return;

    float go = load_elem(&grad_out[row * inter_dim + col]);
    float g = load_elem(&gate[row * row_stride_in + col]);
    float u = load_elem(&up[row * row_stride_in + col]);

    float tg = tanhf(g * inv_cap_g);
    float tu = tanhf(u * inv_cap_u);
    float g_cap = tg * cap_g;
    float u_cap = tu * cap_u;
    float sig = 1.0f / (1.0f + __expf(-g));

    float dg = go * u_cap * ((1.0f - tg * tg) * sig + g_cap * sig * (1.0f - sig));
    float du = go * g_cap * sig * (1.0f - tu * tu);

    store_elem(&grad_gate[row * row_stride_in + col], dg);
    store_elem(&grad_up[row * row_stride_in + col], du);
}

void launch_softcapped_swiglu_fwd(
    const void* gate_up,
    void* out,
    int64_t n_rows,
    int64_t inter_dim,
    double cap_g,
    double cap_u,
    bool is_bf16,
    hipStream_t stream
) {
    if (n_rows == 0 || inter_dim == 0) return;
    float cg = static_cast<float>(cap_g);
    float cu = static_cast<float>(cap_u);
    float icg = 1.0f / cg;
    float icu = 1.0f / cu;
    int64_t last_dim = 2 * inter_dim;
    constexpr int BLOCK = 256;

    if (is_bf16 && (inter_dim % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(gate_up) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(out) % 8 == 0)) {
        int64_t iv4 = inter_dim / 4;
        dim3 grid((iv4 + BLOCK - 1) / BLOCK, n_rows);
        const auto* base = reinterpret_cast<const uint64_t*>(gate_up);
        softcapped_swiglu_fwd_bf16_vec4_kernel<<<grid, BLOCK, 0, stream>>>(
            base, base, reinterpret_cast<uint64_t*>(out),
            n_rows, iv4, icg, cg, icu, cu
        );
    } else if (is_bf16) {
        dim3 grid((inter_dim + BLOCK - 1) / BLOCK, n_rows);
        const auto* gptr = reinterpret_cast<const uint16_t*>(gate_up);
        softcapped_swiglu_fwd_scalar_kernel<uint16_t><<<grid, BLOCK, 0, stream>>>(
            gptr, gptr + inter_dim, reinterpret_cast<uint16_t*>(out),
            n_rows, inter_dim, last_dim, icg, cg, icu, cu
        );
    } else {
        dim3 grid((inter_dim + BLOCK - 1) / BLOCK, n_rows);
        const float* gptr = reinterpret_cast<const float*>(gate_up);
        softcapped_swiglu_fwd_scalar_kernel<float><<<grid, BLOCK, 0, stream>>>(
            gptr, gptr + inter_dim, reinterpret_cast<float*>(out),
            n_rows, inter_dim, last_dim, icg, cg, icu, cu
        );
    }
}

void launch_softcapped_swiglu_bwd(
    const void* grad_out,
    const void* gate_up,
    void* grad_in,
    int64_t n_rows,
    int64_t inter_dim,
    double cap_g,
    double cap_u,
    bool is_bf16,
    hipStream_t stream
) {
    if (n_rows == 0 || inter_dim == 0) return;
    float cg = static_cast<float>(cap_g);
    float cu = static_cast<float>(cap_u);
    float icg = 1.0f / cg;
    float icu = 1.0f / cu;
    int64_t last_dim = 2 * inter_dim;
    constexpr int BLOCK = 256;

    if (is_bf16 && (inter_dim % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(gate_up) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_out) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_in) % 8 == 0)) {
        int64_t iv4 = inter_dim / 4;
        dim3 grid((iv4 + BLOCK - 1) / BLOCK, n_rows);
        const auto* base = reinterpret_cast<const uint64_t*>(gate_up);
        auto* obase = reinterpret_cast<uint64_t*>(grad_in);
        softcapped_swiglu_bwd_bf16_vec4_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(grad_out),
            base, base, obase, obase,
            n_rows, iv4, icg, cg, icu, cu
        );
    } else if (is_bf16) {
        dim3 grid((inter_dim + BLOCK - 1) / BLOCK, n_rows);
        const auto* gptr = reinterpret_cast<const uint16_t*>(gate_up);
        auto* ogptr = reinterpret_cast<uint16_t*>(grad_in);
        softcapped_swiglu_bwd_scalar_kernel<uint16_t><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(grad_out),
            gptr, gptr + inter_dim, ogptr, ogptr + inter_dim,
            n_rows, inter_dim, last_dim, icg, cg, icu, cu
        );
    } else {
        dim3 grid((inter_dim + BLOCK - 1) / BLOCK, n_rows);
        const float* gptr = reinterpret_cast<const float*>(gate_up);
        float* ogptr = reinterpret_cast<float*>(grad_in);
        softcapped_swiglu_bwd_scalar_kernel<float><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out),
            gptr, gptr + inter_dim, ogptr, ogptr + inter_dim,
            n_rows, inter_dim, last_dim, icg, cg, icu, cu
        );
    }
}

// Section 2: Fused Block Attention Residuals and Message Attention Residuals
//
// Inputs per token:
//   M historical block states (`block_states[N_tok, M, D]`) plus 1 partial vector (`partial[N_tok, D]`)
//   forming N = M + 1 depth entries stacked logically without concatenating in HBM.
//
// Forward steps per token:
//   1. Compute inv_rms[m] = rsqrt(mean_d(x_m^2) + eps) for each depth vector x_m.
//   2. Form dot products (query[q] dot (x_m * inv_rms[m])) / sqrt(D) and softmax over m = 0..N-1.
//   3. Accumulate out[q, d] = sum_m weights[q, m] * x_m[d] * inv_rms[m].
//
// Saving `inv_rms` and `weights` enables an exact analytical backward pass in 3 LDS/register
// passes per persistent CTA with zero HBM atomic updates on `query`:
//   - Softmax Jacobian: d_logits[q, m] = w[q, m] * (d_w[q, m] - sum_k w[q, k] * d_w[q, k])
//   - Normalized state grad: dv_m = sum_q (w[q, m] * d_out[q] + attn_scale * d_logits[q, m] * query[q])
//   - RMSNorm chain rule: dx_m = inv_rms[m] * (dv_m - v_m * mean_d(dv_m * v_m)), where v_m = x_m * inv_rms[m].

constexpr int MAX_BLOCKS = 16;
constexpr int MAX_QUERIES = 8;

// Single wavefront64 LDS fast forward path (used when N * D * 2 bytes <= 48 KB and D divisible by 4).
__global__ void block_attn_res_fwd_bf16_vec4_kernel(
    const uint64_t* __restrict__ block_states,  // [N_tok, M, D / 4]
    const uint64_t* __restrict__ partial,       // [N_tok, D / 4]
    const float4* __restrict__ query,           // [Q, D / 4]
    float4* __restrict__ out,                   // [N_tok, Q, D / 4]
    float* __restrict__ inv_rms_out,            // [N_tok, M + 1]
    float* __restrict__ weights_out,            // [N_tok, Q, M + 1]
    int64_t N_tok,
    int M,
    int Q,
    int D4,
    int D,
    float eps,
    float attn_scale
) {
    extern __shared__ uint64_t lds_vec4[];
    int64_t tok = blockIdx.x;
    if (tok >= N_tok) return;

    int N = M + 1;
    int lane = threadIdx.x;
    const uint64_t* bs_tok = block_states + tok * M * D4;
    const uint64_t* p_tok = partial + tok * D4;

    float inv_r_arr[MAX_BLOCKS];
    float weights_mat[MAX_QUERIES * MAX_BLOCKS];

    // Stage all N depth vectors once into LDS while accumulating squared norms and query dot products.
    for (int m = 0; m < N; ++m) {
        float sum_sq = 0.0f;
        float q_dots[MAX_QUERIES];
        #pragma unroll
        for (int q = 0; q < MAX_QUERIES; ++q) q_dots[q] = 0.0f;

        const uint64_t* src = (m < M) ? (bs_tok + m * D4) : p_tok;
        for (int d4 = lane; d4 < D4; d4 += 64) {
            uint64_t v4 = src[d4];
            lds_vec4[m * D4 + d4] = v4;

            float x0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu));
            float x1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu));
            float x2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu));
            float x3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu));
            sum_sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;

            for (int q = 0; q < Q; ++q) {
                float4 qv = query[q * D4 + d4];
                q_dots[q] += qv.x * x0 + qv.y * x1 + qv.z * x2 + qv.w * x3;
            }
        }

        // Single wavefront reduction distributes identical totals to every lane with zero barriers.
        float total_sq = warp_reduce_sum(sum_sq);
        float inv_r = rsqrtf(total_sq / static_cast<float>(D) + eps);
        inv_r_arr[m] = inv_r;
        if (lane == 0) inv_rms_out[tok * N + m] = inv_r;

        for (int q = 0; q < Q; ++q) {
            float dot_qx = warp_reduce_sum(q_dots[q]);
            weights_mat[q * MAX_BLOCKS + m] = dot_qx * inv_r * attn_scale;
        }
    }

    // All 64 lanes hold identical logits and evaluate depth softmax in registers.
    for (int q = 0; q < Q; ++q) {
        float mx = -INFINITY;
        for (int m = 0; m < N; ++m) mx = fmaxf(mx, weights_mat[q * MAX_BLOCKS + m]);
        float denom = 0.0f;
        for (int m = 0; m < N; ++m) {
            float e = __expf(weights_mat[q * MAX_BLOCKS + m] - mx);
            weights_mat[q * MAX_BLOCKS + m] = e;
            denom += e;
        }
        float inv_denom = 1.0f / denom;
        for (int m = 0; m < N; ++m) {
            float w = weights_mat[q * MAX_BLOCKS + m] * inv_denom;
            weights_mat[q * MAX_BLOCKS + m] = w;
            if (lane == 0) weights_out[(tok * Q + q) * N + m] = w;
        }
    }

    // Reconstruct normalized vectors from LDS and write weighted outputs straight to float4.
    float4* out_tok = out + tok * Q * D4;
    for (int d4 = lane; d4 < D4; d4 += 64) {
        float4 acc[MAX_QUERIES];
        for (int q = 0; q < Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int m = 0; m < N; ++m) {
            uint64_t v4 = lds_vec4[m * D4 + d4];
            float ir = inv_r_arr[m];
            float x0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
            float x1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
            float x2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
            float x3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;
            for (int q = 0; q < Q; ++q) {
                float w = weights_mat[q * MAX_BLOCKS + m];
                acc[q].x += w * x0;
                acc[q].y += w * x1;
                acc[q].z += w * x2;
                acc[q].w += w * x3;
            }
        }
        for (int q = 0; q < Q; ++q) {
            out_tok[q * D4 + d4] = acc[q];
        }
    }
}

// Persistent register cached backward kernel for Q <= 2 and D <= 3072.
// Keeping `query`, `d_out`, and `dq_acc` in VGPRs avoids repeated HBM partial writes per token.
template <int THREADS = 256>
__global__ void block_attn_res_bwd_bf16_vec4_reg_kernel(
    const float4* __restrict__ d_out,           // [N_tok, Q, D / 4]
    const uint64_t* __restrict__ block_states,  // [N_tok, M, D / 4]
    const uint64_t* __restrict__ partial,       // [N_tok, D / 4]
    const float4* __restrict__ query,           // [Q, D / 4]
    const float* __restrict__ inv_rms_in,       // [N_tok, N]
    const float* __restrict__ weights_in,       // [N_tok, Q, N]
    uint64_t* __restrict__ d_block_states,      // [N_tok, M, D / 4]
    uint64_t* __restrict__ d_partial,           // [N_tok, D / 4]
    float4* __restrict__ d_query_partial,       // [gridDim.x, Q, D / 4] written once upon completion
    int64_t N_tok,
    int M,
    int Q,
    int D4,
    int D,
    float attn_scale
) {
    extern __shared__ uint64_t lds_bwd_vec4[];
    __shared__ float s_dw[2 * MAX_BLOCKS];
    __shared__ float s_dlogits[2 * MAX_BLOCKS];
    __shared__ float s_mean_dv_v[MAX_BLOCKS];

    int N = M + 1;
    int tid = threadIdx.x;

    float4 q_reg[2][3];
    float4 dq_acc[2][3];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            dq_acc[q][ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int d4 = tid + ch * THREADS;
            if (q < Q && d4 < D4) {
                q_reg[q][ch] = query[q * D4 + d4];
            } else {
                q_reg[q][ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    for (int64_t tok = blockIdx.x; tok < N_tok; tok += gridDim.x) {
        const uint64_t* bs_tok = block_states + tok * M * D4;
        const uint64_t* p_tok = partial + tok * D4;
        const float4* do_tok = d_out + tok * Q * D4;
        const float* ir_tok = inv_rms_in + tok * N;
        const float* w_tok = weights_in + tok * Q * N;

        float4 do_reg[2][3];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int d4 = tid + ch * THREADS;
                if (q < Q && d4 < D4) {
                    do_reg[q][ch] = do_tok[q * D4 + d4];
                } else {
                    do_reg[q][ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }

        // Pass 1: Read block_states and partial once from HBM into LDS while computing d_w = sum(d_out * v_m).
        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float dw0 = 0.0f, dw1 = 0.0f;
            const uint64_t* src = (m < M) ? (bs_tok + m * D4) : p_tok;
            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int d4 = tid + ch * THREADS;
                if (d4 < D4) {
                    uint64_t v4 = src[d4];
                    lds_bwd_vec4[m * D4 + d4] = v4;
                    float x0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                    float x1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                    float x2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                    float x3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;
                    dw0 += do_reg[0][ch].x * x0 + do_reg[0][ch].y * x1 + do_reg[0][ch].z * x2 + do_reg[0][ch].w * x3;
                    if (Q > 1) {
                        dw1 += do_reg[1][ch].x * x0 + do_reg[1][ch].y * x1 + do_reg[1][ch].z * x2 + do_reg[1][ch].w * x3;
                    }
                }
            }
            float s0 = block_reduce_sum<THREADS>(dw0);
            if (tid == 0) s_dw[m] = s0;
            if (Q > 1) {
                float s1 = block_reduce_sum<THREADS>(dw1);
                if (tid == 0) s_dw[MAX_BLOCKS + m] = s1;
            }
        }
        __syncthreads();

        // Thread 0 computes softmax logit gradients `d_logits[q, m]` across small M (<= 16).
        if (tid == 0) {
            for (int q = 0; q < Q; ++q) {
                float dot_w = 0.0f;
                for (int m = 0; m < N; ++m) dot_w += w_tok[q * N + m] * s_dw[q * MAX_BLOCKS + m];
                for (int m = 0; m < N; ++m) {
                    s_dlogits[q * MAX_BLOCKS + m] = w_tok[q * N + m] * (s_dw[q * MAX_BLOCKS + m] - dot_w);
                }
            }
        }
        __syncthreads();

        // Pass 2: Compute RMSNorm dot scalar `mean_d(dv_m * v_m)` strictly from LDS and registers.
        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float w0 = w_tok[m], sdl0 = attn_scale * s_dlogits[m];
            float w1 = (Q > 1) ? w_tok[N + m] : 0.0f;
            float sdl1 = (Q > 1) ? (attn_scale * s_dlogits[MAX_BLOCKS + m]) : 0.0f;
            float dv_v_loc = 0.0f;
            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int d4 = tid + ch * THREADS;
                if (d4 < D4) {
                    uint64_t v4 = lds_bwd_vec4[m * D4 + d4];
                    float v0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                    float v1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                    float v2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                    float v3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;

                    float dv0 = w0 * do_reg[0][ch].x + sdl0 * q_reg[0][ch].x;
                    float dv1 = w0 * do_reg[0][ch].y + sdl0 * q_reg[0][ch].y;
                    float dv2 = w0 * do_reg[0][ch].z + sdl0 * q_reg[0][ch].z;
                    float dv3 = w0 * do_reg[0][ch].w + sdl0 * q_reg[0][ch].w;
                    if (Q > 1) {
                        dv0 += w1 * do_reg[1][ch].x + sdl1 * q_reg[1][ch].x;
                        dv1 += w1 * do_reg[1][ch].y + sdl1 * q_reg[1][ch].y;
                        dv2 += w1 * do_reg[1][ch].z + sdl1 * q_reg[1][ch].z;
                        dv3 += w1 * do_reg[1][ch].w + sdl1 * q_reg[1][ch].w;
                    }
                    dv_v_loc += dv0 * v0 + dv1 * v1 + dv2 * v2 + dv3 * v3;
                }
            }
            float mdv = block_reduce_sum<THREADS>(dv_v_loc) / static_cast<float>(D);
            if (tid == 0) s_mean_dv_v[m] = mdv;
        }
        __syncthreads();

        // Pass 3: Write `d_block_states` and `d_partial` while accumulating `dq_acc` in registers.
        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float mdv = s_mean_dv_v[m];
            float w0 = w_tok[m], sdl0 = attn_scale * s_dlogits[m];
            float w1 = (Q > 1) ? w_tok[N + m] : 0.0f;
            float sdl1 = (Q > 1) ? (attn_scale * s_dlogits[MAX_BLOCKS + m]) : 0.0f;
            uint64_t* dst = (m < M) ? (d_block_states + tok * M * D4 + m * D4) : (d_partial + tok * D4);

            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int d4 = tid + ch * THREADS;
                if (d4 < D4) {
                    uint64_t v4 = lds_bwd_vec4[m * D4 + d4];
                    float v0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                    float v1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                    float v2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                    float v3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;

                    dq_acc[0][ch].x += sdl0 * v0;
                    dq_acc[0][ch].y += sdl0 * v1;
                    dq_acc[0][ch].z += sdl0 * v2;
                    dq_acc[0][ch].w += sdl0 * v3;
                    float dv0 = w0 * do_reg[0][ch].x + sdl0 * q_reg[0][ch].x;
                    float dv1 = w0 * do_reg[0][ch].y + sdl0 * q_reg[0][ch].y;
                    float dv2 = w0 * do_reg[0][ch].z + sdl0 * q_reg[0][ch].z;
                    float dv3 = w0 * do_reg[0][ch].w + sdl0 * q_reg[0][ch].w;
                    if (Q > 1) {
                        dq_acc[1][ch].x += sdl1 * v0;
                        dq_acc[1][ch].y += sdl1 * v1;
                        dq_acc[1][ch].z += sdl1 * v2;
                        dq_acc[1][ch].w += sdl1 * v3;
                        dv0 += w1 * do_reg[1][ch].x + sdl1 * q_reg[1][ch].x;
                        dv1 += w1 * do_reg[1][ch].y + sdl1 * q_reg[1][ch].y;
                        dv2 += w1 * do_reg[1][ch].z + sdl1 * q_reg[1][ch].z;
                        dv3 += w1 * do_reg[1][ch].w + sdl1 * q_reg[1][ch].w;
                    }
                    uint16_t b0 = f32_to_bf16_rn(ir * (dv0 - v0 * mdv));
                    uint16_t b1 = f32_to_bf16_rn(ir * (dv1 - v1 * mdv));
                    uint16_t b2 = f32_to_bf16_rn(ir * (dv2 - v2 * mdv));
                    uint16_t b3 = f32_to_bf16_rn(ir * (dv3 - v3 * mdv));
                    dst[d4] = static_cast<uint64_t>(b0) |
                              (static_cast<uint64_t>(b1) << 16) |
                              (static_cast<uint64_t>(b2) << 32) |
                              (static_cast<uint64_t>(b3) << 48);
                }
            }
        }
        __syncthreads();
    }

    // Flush per CTA accumulated query gradient once at exit.
    float4* dq_cta = d_query_partial + static_cast<int64_t>(blockIdx.x) * Q * D4;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        if (q < Q) {
            #pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int d4 = tid + ch * THREADS;
                if (d4 < D4) dq_cta[q * D4 + d4] = dq_acc[q][ch];
            }
        }
    }
}

// Single wavefront64 fallback backward path supporting Q > 2 (for MessageAttnRes Q = 4) and vec4 BF16.
__global__ void block_attn_res_bwd_bf16_vec4_kernel(
    const float4* __restrict__ d_out,           // [N_tok, Q, D / 4]
    const uint64_t* __restrict__ block_states,  // [N_tok, M, D / 4]
    const uint64_t* __restrict__ partial,       // [N_tok, D / 4]
    const float4* __restrict__ query,           // [Q, D / 4]
    const float* __restrict__ inv_rms_in,       // [N_tok, N]
    const float* __restrict__ weights_in,       // [N_tok, Q, N]
    uint64_t* __restrict__ d_block_states,      // [N_tok, M, D / 4]
    uint64_t* __restrict__ d_partial,           // [N_tok, D / 4]
    float4* __restrict__ d_query_partial,       // [gridDim.x, Q, D / 4]
    int64_t N_tok,
    int M,
    int Q,
    int D4,
    int D,
    float attn_scale
) {
    extern __shared__ uint64_t lds_bwd_vec4[];
    int N = M + 1;
    int lane = threadIdx.x;
    float4* dq_cta = d_query_partial + static_cast<int64_t>(blockIdx.x) * Q * D4;

    for (int64_t tok = blockIdx.x; tok < N_tok; tok += gridDim.x) {
        const uint64_t* bs_tok = block_states + tok * M * D4;
        const uint64_t* p_tok = partial + tok * D4;
        const float4* do_tok = d_out + tok * Q * D4;
        const float* ir_tok = inv_rms_in + tok * N;
        const float* w_tok = weights_in + tok * Q * N;

        float dw_mat[MAX_QUERIES * MAX_BLOCKS];
        float dlogits_mat[MAX_QUERIES * MAX_BLOCKS];
        float mean_dv_v_arr[MAX_BLOCKS];

        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float dw_loc[MAX_QUERIES];
            for (int q = 0; q < Q; ++q) dw_loc[q] = 0.0f;

            const uint64_t* src = (m < M) ? (bs_tok + m * D4) : p_tok;
            for (int d4 = lane; d4 < D4; d4 += 64) {
                uint64_t v4 = src[d4];
                lds_bwd_vec4[m * D4 + d4] = v4;
                float x0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                float x1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                float x2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                float x3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;
                for (int q = 0; q < Q; ++q) {
                    float4 dov = do_tok[q * D4 + d4];
                    dw_loc[q] += dov.x * x0 + dov.y * x1 + dov.z * x2 + dov.w * x3;
                }
            }
            for (int q = 0; q < Q; ++q) {
                dw_mat[q * MAX_BLOCKS + m] = warp_reduce_sum(dw_loc[q]);
            }
        }

        for (int q = 0; q < Q; ++q) {
            float dot_w = 0.0f;
            for (int m = 0; m < N; ++m) dot_w += w_tok[q * N + m] * dw_mat[q * MAX_BLOCKS + m];
            for (int m = 0; m < N; ++m) {
                dlogits_mat[q * MAX_BLOCKS + m] = w_tok[q * N + m] * (dw_mat[q * MAX_BLOCKS + m] - dot_w);
            }
        }

        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float dv_v_loc = 0.0f;
            for (int d4 = lane; d4 < D4; d4 += 64) {
                uint64_t v4 = lds_bwd_vec4[m * D4 + d4];
                float v0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                float v1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                float v2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                float v3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;
                float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    float w = w_tok[q * N + m];
                    float sdl = attn_scale * dlogits_mat[q * MAX_BLOCKS + m];
                    float4 dov = do_tok[q * D4 + d4];
                    float4 qv = query[q * D4 + d4];
                    dv0 += w * dov.x + sdl * qv.x;
                    dv1 += w * dov.y + sdl * qv.y;
                    dv2 += w * dov.z + sdl * qv.z;
                    dv3 += w * dov.w + sdl * qv.w;
                }
                dv_v_loc += dv0 * v0 + dv1 * v1 + dv2 * v2 + dv3 * v3;
            }
            mean_dv_v_arr[m] = warp_reduce_sum(dv_v_loc) / static_cast<float>(D);
        }

        for (int d4 = lane; d4 < D4; d4 += 64) {
            float4 dq_loc[MAX_QUERIES];
            for (int q = 0; q < Q; ++q) dq_loc[q] = dq_cta[q * D4 + d4];

            for (int m = 0; m < N; ++m) {
                float ir = ir_tok[m];
                float mdv = mean_dv_v_arr[m];
                uint64_t v4 = lds_bwd_vec4[m * D4 + d4];
                float v0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu)) * ir;
                float v1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu)) * ir;
                float v2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu)) * ir;
                float v3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu)) * ir;

                float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    float w = w_tok[q * N + m];
                    float sdl = attn_scale * dlogits_mat[q * MAX_BLOCKS + m];
                    float4 dov = do_tok[q * D4 + d4];
                    float4 qv = query[q * D4 + d4];
                    dq_loc[q].x += sdl * v0;
                    dq_loc[q].y += sdl * v1;
                    dq_loc[q].z += sdl * v2;
                    dq_loc[q].w += sdl * v3;
                    dv0 += w * dov.x + sdl * qv.x;
                    dv1 += w * dov.y + sdl * qv.y;
                    dv2 += w * dov.z + sdl * qv.z;
                    dv3 += w * dov.w + sdl * qv.w;
                }
                uint16_t b0 = f32_to_bf16_rn(ir * (dv0 - v0 * mdv));
                uint16_t b1 = f32_to_bf16_rn(ir * (dv1 - v1 * mdv));
                uint16_t b2 = f32_to_bf16_rn(ir * (dv2 - v2 * mdv));
                uint16_t b3 = f32_to_bf16_rn(ir * (dv3 - v3 * mdv));
                uint64_t out4 = static_cast<uint64_t>(b0) |
                                (static_cast<uint64_t>(b1) << 16) |
                                (static_cast<uint64_t>(b2) << 32) |
                                (static_cast<uint64_t>(b3) << 48);
                if (m < M) {
                    d_block_states[tok * M * D4 + m * D4 + d4] = out4;
                } else {
                    d_partial[tok * D4 + d4] = out4;
                }
            }
            for (int q = 0; q < Q; ++q) dq_cta[q * D4 + d4] = dq_loc[q];
        }
    }
}

// Scalar general kernels handling FP32, mixed FP32/BF16, or unaligned hidden dimensions.
template <typename TB, typename TP, int THREADS>
__global__ void block_attn_res_fwd_kernel(
    const TB* __restrict__ block_states,  // [N_tok, M, D]
    const TP* __restrict__ partial,       // [N_tok, D]
    const float* __restrict__ query,      // [Q, D]
    float* __restrict__ out,              // [N_tok, Q, D]
    float* __restrict__ inv_rms_out,      // [N_tok, M + 1]
    float* __restrict__ weights_out,      // [N_tok, Q, M + 1]
    int64_t N_tok,
    int M,
    int Q,
    int D,
    float eps,
    float attn_scale
) {
    int64_t tok = blockIdx.x;
    if (tok >= N_tok) return;

    int N = M + 1;
    const TB* bs_tok = block_states + tok * M * D;
    const TP* p_tok = partial + tok * D;

    __shared__ float s_inv_rms[MAX_BLOCKS];
    __shared__ float s_weights[MAX_QUERIES * MAX_BLOCKS];

    float q_dots[MAX_QUERIES];
    for (int m = 0; m < N; ++m) {
        float sum_sq = 0.0f;
        #pragma unroll
        for (int q = 0; q < MAX_QUERIES; ++q) q_dots[q] = 0.0f;

        for (int d = threadIdx.x; d < D; d += THREADS) {
            float x = (m < M) ? load_elem(&bs_tok[m * D + d]) : load_elem(&p_tok[d]);
            sum_sq += x * x;
            for (int q = 0; q < Q; ++q) {
                q_dots[q] += query[q * D + d] * x;
            }
        }

        float total_sq = block_reduce_sum<THREADS>(sum_sq);
        float inv_r = rsqrtf(total_sq / static_cast<float>(D) + eps);
        if (threadIdx.x == 0) {
            s_inv_rms[m] = inv_r;
            inv_rms_out[tok * N + m] = inv_r;
        }
        for (int q = 0; q < Q; ++q) {
            float dot_qx = block_reduce_sum<THREADS>(q_dots[q]);
            if (threadIdx.x == 0) {
                s_weights[q * MAX_BLOCKS + m] = dot_qx * inv_r * attn_scale;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < Q; ++q) {
            float mx = -INFINITY;
            for (int m = 0; m < N; ++m) mx = fmaxf(mx, s_weights[q * MAX_BLOCKS + m]);
            float denom = 0.0f;
            for (int m = 0; m < N; ++m) {
                float e = __expf(s_weights[q * MAX_BLOCKS + m] - mx);
                s_weights[q * MAX_BLOCKS + m] = e;
                denom += e;
            }
            float inv_denom = 1.0f / denom;
            for (int m = 0; m < N; ++m) {
                float w = s_weights[q * MAX_BLOCKS + m] * inv_denom;
                s_weights[q * MAX_BLOCKS + m] = w;
                weights_out[(tok * Q + q) * N + m] = w;
            }
        }
    }
    __syncthreads();

    float* out_tok = out + tok * Q * D;
    for (int d = threadIdx.x; d < D; d += THREADS) {
        float acc[MAX_QUERIES];
        for (int q = 0; q < Q; ++q) acc[q] = 0.0f;
        for (int m = 0; m < N; ++m) {
            float v = ((m < M) ? load_elem(&bs_tok[m * D + d]) : load_elem(&p_tok[d])) * s_inv_rms[m];
            for (int q = 0; q < Q; ++q) acc[q] += s_weights[q * MAX_BLOCKS + m] * v;
        }
        for (int q = 0; q < Q; ++q) out_tok[q * D + d] = acc[q];
    }
}

template <typename TB, typename TP, int THREADS>
__global__ void block_attn_res_bwd_kernel(
    const float* __restrict__ d_out,
    const TB* __restrict__ block_states,
    const TP* __restrict__ partial,
    const float* __restrict__ query,
    const float* __restrict__ inv_rms_in,
    const float* __restrict__ weights_in,
    TB* __restrict__ d_block_states,
    TP* __restrict__ d_partial,
    float* __restrict__ d_query_partial,
    int64_t N_tok,
    int M,
    int Q,
    int D,
    float attn_scale
) {
    int N = M + 1;
    __shared__ float s_dw[MAX_QUERIES * MAX_BLOCKS];
    __shared__ float s_dlogits[MAX_QUERIES * MAX_BLOCKS];
    __shared__ float s_mean_dv_v[MAX_BLOCKS];

    float* dq_cta = d_query_partial + static_cast<int64_t>(blockIdx.x) * Q * D;

    for (int64_t tok = blockIdx.x; tok < N_tok; tok += gridDim.x) {
        const TB* bs_tok = block_states + tok * M * D;
        const TP* p_tok = partial + tok * D;
        const float* do_tok = d_out + tok * Q * D;
        const float* ir_tok = inv_rms_in + tok * N;
        const float* w_tok = weights_in + tok * Q * N;

        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float dw_loc[MAX_QUERIES];
            for (int q = 0; q < Q; ++q) dw_loc[q] = 0.0f;
            for (int dd = threadIdx.x; dd < D; dd += THREADS) {
                float v = ((m < M) ? load_elem(&bs_tok[m * D + dd]) : load_elem(&p_tok[dd])) * ir;
                for (int q = 0; q < Q; ++q) dw_loc[q] += do_tok[q * D + dd] * v;
            }
            for (int q = 0; q < Q; ++q) {
                float s = block_reduce_sum<THREADS>(dw_loc[q]);
                if (threadIdx.x == 0) s_dw[q * MAX_BLOCKS + m] = s;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            for (int q = 0; q < Q; ++q) {
                float dot_w = 0.0f;
                for (int m = 0; m < N; ++m) dot_w += w_tok[q * N + m] * s_dw[q * MAX_BLOCKS + m];
                for (int m = 0; m < N; ++m) {
                    s_dlogits[q * MAX_BLOCKS + m] = w_tok[q * N + m] * (s_dw[q * MAX_BLOCKS + m] - dot_w);
                }
            }
        }
        __syncthreads();

        for (int m = 0; m < N; ++m) {
            float ir = ir_tok[m];
            float dv_v_loc = 0.0f;
            for (int dd = threadIdx.x; dd < D; dd += THREADS) {
                float v = ((m < M) ? load_elem(&bs_tok[m * D + dd]) : load_elem(&p_tok[dd])) * ir;
                float dv = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    dv += w_tok[q * N + m] * do_tok[q * D + dd];
                    dv += attn_scale * s_dlogits[q * MAX_BLOCKS + m] * query[q * D + dd];
                }
                dv_v_loc += dv * v;
            }
            float mean_dv_v = block_reduce_sum<THREADS>(dv_v_loc) / static_cast<float>(D);
            if (threadIdx.x == 0) s_mean_dv_v[m] = mean_dv_v;
        }
        __syncthreads();

        for (int dd = threadIdx.x; dd < D; dd += THREADS) {
            float dq_loc[MAX_QUERIES];
            for (int q = 0; q < Q; ++q) dq_loc[q] = dq_cta[q * D + dd];

            for (int m = 0; m < N; ++m) {
                float ir = ir_tok[m];
                float v = ((m < M) ? load_elem(&bs_tok[m * D + dd]) : load_elem(&p_tok[dd])) * ir;
                float dv = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    float dl = s_dlogits[q * MAX_BLOCKS + m];
                    dq_loc[q] += attn_scale * dl * v;
                    dv += w_tok[q * N + m] * do_tok[q * D + dd] + attn_scale * dl * query[q * D + dd];
                }
                float dx = ir * (dv - v * s_mean_dv_v[m]);
                if (m < M) store_elem(&d_block_states[tok * M * D + m * D + dd], dx);
                else store_elem(&d_partial[tok * D + dd], dx);
            }
            for (int q = 0; q < Q; ++q) dq_cta[q * D + dd] = dq_loc[q];
        }
        __syncthreads();
    }
}

void launch_block_attn_res_fwd(
    const void* block_states,
    const void* partial,
    const float* query,
    float* out,
    float* inv_rms,
    float* weights,
    int64_t N_tok,
    int M,
    int Q,
    int D,
    double eps,
    bool bs_bf16,
    bool p_bf16,
    hipStream_t stream
) {
    if (N_tok == 0) return;
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    int N = M + 1;
    size_t smem_bytes = static_cast<size_t>(N) * D * sizeof(uint16_t);
    if (bs_bf16 && p_bf16 && (D % 4 == 0) && (smem_bytes <= 49152) &&
        (reinterpret_cast<uintptr_t>(block_states) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(partial) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(query) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out) % 16 == 0)) {
        block_attn_res_fwd_bf16_vec4_kernel<<<N_tok, 64, smem_bytes, stream>>>(
            reinterpret_cast<const uint64_t*>(block_states),
            reinterpret_cast<const uint64_t*>(partial),
            reinterpret_cast<const float4*>(query),
            reinterpret_cast<float4*>(out),
            inv_rms, weights, N_tok, M, Q, D / 4, D, static_cast<float>(eps), scale
        );
        return;
    }

    constexpr int THREADS = 256;
    if (bs_bf16 && p_bf16) {
        block_attn_res_fwd_kernel<uint16_t, uint16_t, THREADS><<<N_tok, THREADS, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(block_states),
            reinterpret_cast<const uint16_t*>(partial),
            query, out, inv_rms, weights, N_tok, M, Q, D, static_cast<float>(eps), scale
        );
    } else if (bs_bf16 && !p_bf16) {
        block_attn_res_fwd_kernel<uint16_t, float, THREADS><<<N_tok, THREADS, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(block_states),
            reinterpret_cast<const float*>(partial),
            query, out, inv_rms, weights, N_tok, M, Q, D, static_cast<float>(eps), scale
        );
    } else if (!bs_bf16 && p_bf16) {
        block_attn_res_fwd_kernel<float, uint16_t, THREADS><<<N_tok, THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(block_states),
            reinterpret_cast<const uint16_t*>(partial),
            query, out, inv_rms, weights, N_tok, M, Q, D, static_cast<float>(eps), scale
        );
    } else {
        block_attn_res_fwd_kernel<float, float, THREADS><<<N_tok, THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(block_states),
            reinterpret_cast<const float*>(partial),
            query, out, inv_rms, weights, N_tok, M, Q, D, static_cast<float>(eps), scale
        );
    }
}

void launch_block_attn_res_bwd(
    const float* d_out,
    const void* block_states,
    const void* partial,
    const float* query,
    const float* inv_rms,
    const float* weights,
    void* d_block_states,
    void* d_partial,
    float* d_query_partial,
    int64_t N_tok,
    int grid,
    int M,
    int Q,
    int D,
    bool bs_bf16,
    bool p_bf16,
    hipStream_t stream
) {
    if (N_tok == 0) return;
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    int N = M + 1;
    size_t smem_bytes = static_cast<size_t>(N) * D * sizeof(uint16_t);
    if (bs_bf16 && p_bf16 && (D % 4 == 0) && (smem_bytes <= 49152) &&
        (reinterpret_cast<uintptr_t>(d_out) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(block_states) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(partial) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(query) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(d_block_states) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(d_partial) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(d_query_partial) % 16 == 0)) {
        if (Q <= 2 && (D / 4) <= 768) {
            block_attn_res_bwd_bf16_vec4_reg_kernel<256><<<grid, 256, smem_bytes, stream>>>(
                reinterpret_cast<const float4*>(d_out),
                reinterpret_cast<const uint64_t*>(block_states),
                reinterpret_cast<const uint64_t*>(partial),
                reinterpret_cast<const float4*>(query),
                inv_rms, weights,
                reinterpret_cast<uint64_t*>(d_block_states),
                reinterpret_cast<uint64_t*>(d_partial),
                reinterpret_cast<float4*>(d_query_partial),
                N_tok, M, Q, D / 4, D, scale
            );
        } else {
            block_attn_res_bwd_bf16_vec4_kernel<<<grid, 64, smem_bytes, stream>>>(
                reinterpret_cast<const float4*>(d_out),
                reinterpret_cast<const uint64_t*>(block_states),
                reinterpret_cast<const uint64_t*>(partial),
                reinterpret_cast<const float4*>(query),
                inv_rms, weights,
                reinterpret_cast<uint64_t*>(d_block_states),
                reinterpret_cast<uint64_t*>(d_partial),
                reinterpret_cast<float4*>(d_query_partial),
                N_tok, M, Q, D / 4, D, scale
            );
        }
        return;
    }

    constexpr int THREADS = 256;
    if (bs_bf16 && p_bf16) {
        block_attn_res_bwd_kernel<uint16_t, uint16_t, THREADS><<<grid, THREADS, 0, stream>>>(
            d_out,
            reinterpret_cast<const uint16_t*>(block_states),
            reinterpret_cast<const uint16_t*>(partial),
            query, inv_rms, weights,
            reinterpret_cast<uint16_t*>(d_block_states),
            reinterpret_cast<uint16_t*>(d_partial),
            d_query_partial, N_tok, M, Q, D, scale
        );
    } else if (bs_bf16 && !p_bf16) {
        block_attn_res_bwd_kernel<uint16_t, float, THREADS><<<grid, THREADS, 0, stream>>>(
            d_out,
            reinterpret_cast<const uint16_t*>(block_states),
            reinterpret_cast<const float*>(partial),
            query, inv_rms, weights,
            reinterpret_cast<uint16_t*>(d_block_states),
            reinterpret_cast<float*>(d_partial),
            d_query_partial, N_tok, M, Q, D, scale
        );
    } else if (!bs_bf16 && p_bf16) {
        block_attn_res_bwd_kernel<float, uint16_t, THREADS><<<grid, THREADS, 0, stream>>>(
            d_out,
            reinterpret_cast<const float*>(block_states),
            reinterpret_cast<const uint16_t*>(partial),
            query, inv_rms, weights,
            reinterpret_cast<float*>(d_block_states),
            reinterpret_cast<uint16_t*>(d_partial),
            d_query_partial, N_tok, M, Q, D, scale
        );
    } else {
        block_attn_res_bwd_kernel<float, float, THREADS><<<grid, THREADS, 0, stream>>>(
            d_out,
            reinterpret_cast<const float*>(block_states),
            reinterpret_cast<const float*>(partial),
            query, inv_rms, weights,
            reinterpret_cast<float*>(d_block_states),
            reinterpret_cast<float*>(d_partial),
            d_query_partial, N_tok, M, Q, D, scale
        );
    }
}

// Section 3: Sequence Tiled Causal ShortConv1D in Token Major [B, S, C] Layout
//
// Operates directly on contiguous [B, S, C] activations without MIOpen channel first
// transposes. Each thread handles 4 channels via uint64_t loads while stepping through a
// short sequence tile (`CONV_FWD_TILE_S` = 8 forward, `CONV_BWD_TILE_S` = 16 backward),
// keeping lagged input or future `grad_out` history in a small rolling register buffer.

constexpr int MAX_CONV_K = 8;
constexpr int CONV_FWD_TILE_S = 8;
constexpr int CONV_BWD_TILE_S = 32;

__device__ __forceinline__ uint32_t load_mask4_packed(const uint8_t* mask, int64_t row_idx, int K) {
    if (K == 4 && (reinterpret_cast<uintptr_t>(mask) & 3u) == 0u) {
        return reinterpret_cast<const uint32_t*>(mask)[row_idx];
    }
    uint32_t packed = 0u;
    const uint8_t* p = mask + row_idx * K;
    for (int i = 0; i < K && i < 4; ++i) {
        if (p[i] != 0) packed |= (1u << (i * 8));
    }
    return packed;
}

__global__ void short_conv1d_fwd_bf16_vec4_kernel(
    const uint64_t* __restrict__ x,   // [B, S, C / 4]
    const float* __restrict__ w,      // [C, K]
    const uint8_t* __restrict__ mask, // [B, S] or [B, S, K] or nullptr
    uint64_t* __restrict__ out,       // [B, S, C / 4]
    int B,
    int S,
    int C4,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int s0 = blockIdx.y * CONV_FWD_TILE_S;
    int b = blockIdx.z;
    if (b >= B || s0 >= S || c4 >= C4) return;

    int c = c4 * 4;
    float w_reg[4][MAX_CONV_K];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        for (int j = 0; j < K; ++j) w_reg[ch][j] = w[(c + ch) * K + j];
    }

    // Prime the rolling register buffer with the K minus 1 history tokens preceding s0.
    // For 2D masks, padded inputs stay zeroed across all later taps; for 3D packed doc masks,
    // keep raw history and gate each tap edge individually by mask[b, s, (K - 1 - j)].
    float hist[MAX_CONV_K][4];
    for (int j = 0; j < K - 1; ++j) {
        int src_s = s0 - (K - 1) + j;
        bool load_ok = (src_s >= 0) && (mask_ndim3 || mask == nullptr || mask[b * S + src_s] != 0);
        if (load_ok) {
            uint64_t v4 = x[(static_cast<int64_t>(b) * S + src_s) * C4 + c4];
            hist[j][0] = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu));
            hist[j][1] = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu));
            hist[j][2] = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu));
            hist[j][3] = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu));
        } else {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) hist[j][ch] = 0.0f;
        }
    }

    int64_t batch_off = static_cast<int64_t>(b) * S * C4 + c4;
    for (int t = 0; t < CONV_FWD_TILE_S; ++t) {
        int s = s0 + t;
        if (s >= S) break;

        uint64_t v4 = x[batch_off + static_cast<int64_t>(s) * C4];
        float res0 = bf16_to_f32(static_cast<uint16_t>(v4 & 0xFFFFu));
        float res1 = bf16_to_f32(static_cast<uint16_t>((v4 >> 16) & 0xFFFFu));
        float res2 = bf16_to_f32(static_cast<uint16_t>((v4 >> 32) & 0xFFFFu));
        float res3 = bf16_to_f32(static_cast<uint16_t>((v4 >> 48) & 0xFFFFu));

        bool valid_2d = mask_ndim3 || (mask == nullptr) || (mask[b * S + s] != 0);
        hist[K - 1][0] = valid_2d ? res0 : 0.0f;
        hist[K - 1][1] = valid_2d ? res1 : 0.0f;
        hist[K - 1][2] = valid_2d ? res2 : 0.0f;
        hist[K - 1][3] = valid_2d ? res3 : 0.0f;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t m_packed = (mask_ndim3 && mask != nullptr && K <= 4)
            ? load_mask4_packed(mask, static_cast<int64_t>(b) * S + s, K)
            : 0xFFFFFFFFu;
        const uint8_t* row_m3 = (mask_ndim3 && mask != nullptr && K > 4) ? (mask + (static_cast<int64_t>(b) * S + s) * K) : nullptr;
        for (int j = 0; j < K; ++j) {
            int lag = (K - 1) - j;
            if (mask_ndim3 && mask != nullptr) {
                bool ok = (K <= 4) ? (((m_packed >> (lag * 8)) & 0xFFu) != 0u) : (row_m3[lag] != 0u);
                if (!ok) continue;
            }
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) acc[ch] += hist[j][ch] * w_reg[ch][j];
        }

        uint16_t b0 = f32_to_bf16_rn((acc[0] + res0) * inv_scale);
        uint16_t b1 = f32_to_bf16_rn((acc[1] + res1) * inv_scale);
        uint16_t b2 = f32_to_bf16_rn((acc[2] + res2) * inv_scale);
        uint16_t b3 = f32_to_bf16_rn((acc[3] + res3) * inv_scale);
        out[batch_off + static_cast<int64_t>(s) * C4] =
            static_cast<uint64_t>(b0) |
            (static_cast<uint64_t>(b1) << 16) |
            (static_cast<uint64_t>(b2) << 32) |
            (static_cast<uint64_t>(b3) << 48);

        for (int j = 0; j < K - 1; ++j) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) hist[j][ch] = hist[j + 1][ch];
        }
    }
}

__global__ void short_conv1d_bwd_bf16_vec4_kernel(
    const uint64_t* __restrict__ grad_out, // [B, S, C / 4]
    const uint64_t* __restrict__ x,        // [B, S, C / 4]
    const float* __restrict__ w,           // [C, K]
    const uint8_t* __restrict__ mask,      // [B, S] or [B, S, K] or nullptr
    uint64_t* __restrict__ grad_x,         // [B, S, C / 4]
    float* __restrict__ grad_w,            // [C, K]
    int B,
    int S,
    int C4,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int s0 = blockIdx.y * CONV_BWD_TILE_S;
    int b = blockIdx.z;
    if (b >= B || s0 >= S || c4 >= C4) return;

    int c = c4 * 4;
    float w_reg[4][MAX_CONV_K];
    float dw_acc[4][MAX_CONV_K];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        for (int j = 0; j < K; ++j) {
            w_reg[ch][j] = w[(c + ch) * K + j];
            dw_acc[ch][j] = 0.0f;
        }
    }

    int64_t batch_off = static_cast<int64_t>(b) * S * C4 + c4;
    float go_win[MAX_CONV_K][4];
    uint32_t m4_win[MAX_CONV_K];
    for (int r = 0; r < K - 1; ++r) {
        int rs = s0 + r;
        if (rs < S) {
            uint64_t g4 = grad_out[batch_off + static_cast<int64_t>(rs) * C4];
            go_win[r][0] = bf16_to_f32(static_cast<uint16_t>(g4 & 0xFFFFu)) * inv_scale;
            go_win[r][1] = bf16_to_f32(static_cast<uint16_t>((g4 >> 16) & 0xFFFFu)) * inv_scale;
            go_win[r][2] = bf16_to_f32(static_cast<uint16_t>((g4 >> 32) & 0xFFFFu)) * inv_scale;
            go_win[r][3] = bf16_to_f32(static_cast<uint16_t>((g4 >> 48) & 0xFFFFu)) * inv_scale;
            m4_win[r] = (mask_ndim3 && mask != nullptr && K <= 4)
                ? load_mask4_packed(mask, static_cast<int64_t>(b) * S + rs, K)
                : 0xFFFFFFFFu;
        } else {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) go_win[r][ch] = 0.0f;
            m4_win[r] = 0u;
        }
    }

    for (int t = 0; t < CONV_BWD_TILE_S; ++t) {
        int s = s0 + t;
        if (s >= S) break;

        int tail_s = s + (K - 1);
        if (tail_s < S) {
            uint64_t g4 = grad_out[batch_off + static_cast<int64_t>(tail_s) * C4];
            go_win[K - 1][0] = bf16_to_f32(static_cast<uint16_t>(g4 & 0xFFFFu)) * inv_scale;
            go_win[K - 1][1] = bf16_to_f32(static_cast<uint16_t>((g4 >> 16) & 0xFFFFu)) * inv_scale;
            go_win[K - 1][2] = bf16_to_f32(static_cast<uint16_t>((g4 >> 32) & 0xFFFFu)) * inv_scale;
            go_win[K - 1][3] = bf16_to_f32(static_cast<uint16_t>((g4 >> 48) & 0xFFFFu)) * inv_scale;
            m4_win[K - 1] = (mask_ndim3 && mask != nullptr && K <= 4)
                ? load_mask4_packed(mask, static_cast<int64_t>(b) * S + tail_s, K)
                : 0xFFFFFFFFu;
        } else {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) go_win[K - 1][ch] = 0.0f;
            m4_win[K - 1] = 0u;
        }

        bool valid_2d = mask_ndim3 || (mask == nullptr) || (mask[b * S + s] != 0);
        float dx[4];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) dx[ch] = go_win[0][ch];

        if (valid_2d) {
            uint64_t x4 = x[batch_off + static_cast<int64_t>(s) * C4];
            float xv[4];
            xv[0] = bf16_to_f32(static_cast<uint16_t>(x4 & 0xFFFFu));
            xv[1] = bf16_to_f32(static_cast<uint16_t>((x4 >> 16) & 0xFFFFu));
            xv[2] = bf16_to_f32(static_cast<uint16_t>((x4 >> 32) & 0xFFFFu));
            xv[3] = bf16_to_f32(static_cast<uint16_t>((x4 >> 48) & 0xFFFFu));

            for (int j = 0; j < K; ++j) {
                int lag = (K - 1) - j;
                int fut_s = s + lag;
                if (fut_s >= S) continue;
                if (mask_ndim3 && mask != nullptr) {
                    bool edge_ok = (K <= 4)
                        ? (((m4_win[lag] >> (lag * 8)) & 0xFFu) != 0u)
                        : (mask[(static_cast<int64_t>(b) * S + fut_s) * K + lag] != 0);
                    if (!edge_ok) continue;
                }
                #pragma unroll
                for (int ch = 0; ch < 4; ++ch) {
                    float gf = go_win[lag][ch];
                    dx[ch] += gf * w_reg[ch][j];
                    dw_acc[ch][j] += gf * xv[ch];
                }
            }
        }

        uint16_t b0 = f32_to_bf16_rn(dx[0]);
        uint16_t b1 = f32_to_bf16_rn(dx[1]);
        uint16_t b2 = f32_to_bf16_rn(dx[2]);
        uint16_t b3 = f32_to_bf16_rn(dx[3]);
        grad_x[batch_off + static_cast<int64_t>(s) * C4] =
            static_cast<uint64_t>(b0) |
            (static_cast<uint64_t>(b1) << 16) |
            (static_cast<uint64_t>(b2) << 32) |
            (static_cast<uint64_t>(b3) << 48);

        for (int r = 0; r < K - 1; ++r) {
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) go_win[r][ch] = go_win[r + 1][ch];
            m4_win[r] = m4_win[r + 1];
        }
    }

    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        for (int j = 0; j < K; ++j) {
            atomicAdd(&grad_w[(c + ch) * K + j], dw_acc[ch][j]);
        }
    }
}

template <typename T>
__global__ void short_conv1d_fwd_kernel(
    const T* __restrict__ x,          // [B, S, C]
    const float* __restrict__ w,      // [C, K]
    const uint8_t* __restrict__ mask, // [B, S] or [B, S, K] or nullptr
    T* __restrict__ out,              // [B, S, C]
    int B,
    int S,
    int C,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B || s >= S || c >= C) return;

    int64_t base = (static_cast<int64_t>(b) * S + s) * C + c;
    float res = load_elem(&x[base]);
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        int lag = (K - 1) - j;
        int src_s = s - lag;
        if (src_s >= 0) {
            bool valid = (mask == nullptr) ||
                         (mask_ndim3 ? (mask[(static_cast<int64_t>(b) * S + s) * K + lag] != 0) : (mask[b * S + src_s] != 0));
            if (valid) {
                float xv = load_elem(&x[(static_cast<int64_t>(b) * S + src_s) * C + c]);
                acc += xv * w[c * K + j];
            }
        }
    }
    store_elem(&out[base], (acc + res) * inv_scale);
}

template <typename T>
__global__ void short_conv1d_bwd_kernel(
    const T* __restrict__ grad_out,   // [B, S, C]
    const T* __restrict__ x,          // [B, S, C]
    const float* __restrict__ w,      // [C, K]
    const uint8_t* __restrict__ mask, // [B, S] or [B, S, K] or nullptr
    T* __restrict__ grad_x,           // [B, S, C]
    float* __restrict__ grad_w,       // [C, K] (prezeroed)
    int B,
    int S,
    int C,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int s0 = blockIdx.y * CONV_BWD_TILE_S;
    int b = blockIdx.z;
    if (b >= B || s0 >= S || c >= C) return;

    float w_reg[MAX_CONV_K];
    float dw_acc[MAX_CONV_K];
    for (int j = 0; j < K; ++j) {
        w_reg[j] = w[c * K + j];
        dw_acc[j] = 0.0f;
    }

    int64_t batch_off = static_cast<int64_t>(b) * S * C + c;
    for (int t = 0; t < CONV_BWD_TILE_S; ++t) {
        int s = s0 + t;
        if (s >= S) break;
        bool valid_2d = mask_ndim3 || (mask == nullptr) || (mask[b * S + s] != 0);
        float go_s = load_elem(&grad_out[batch_off + static_cast<int64_t>(s) * C]) * inv_scale;
        float xs = valid_2d ? load_elem(&x[batch_off + static_cast<int64_t>(s) * C]) : 0.0f;

        float dx_conv = 0.0f;
        for (int j = 0; j < K; ++j) {
            int lag = (K - 1) - j;
            int fut_s = s + lag;
            if (fut_s < S && valid_2d) {
                bool edge_ok = !mask_ndim3 || (mask == nullptr) || (mask[(static_cast<int64_t>(b) * S + fut_s) * K + lag] != 0);
                if (edge_ok) {
                    float go_f = load_elem(&grad_out[batch_off + static_cast<int64_t>(fut_s) * C]) * inv_scale;
                    dx_conv += go_f * w_reg[j];
                    dw_acc[j] += go_f * xs;
                }
            }
        }
        store_elem(&grad_x[batch_off + static_cast<int64_t>(s) * C], go_s + dx_conv);
    }

    for (int j = 0; j < K; ++j) {
        atomicAdd(&grad_w[c * K + j], dw_acc[j]);
    }
}

void launch_short_conv1d_fwd(
    const void* x,
    const float* w,
    const uint8_t* mask,
    void* out,
    int B,
    int S,
    int C,
    int K,
    bool is_bf16,
    bool mask_ndim3,
    hipStream_t stream
) {
    if (B == 0 || S == 0 || C == 0) return;
    float inv_scale = 1.0f / sqrtf(static_cast<float>(K + 1));
    if (is_bf16 && (C % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(x) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(out) % 8 == 0)) {
        int C4 = C / 4;
        constexpr int BLOCK = 64;
        dim3 grid((C4 + BLOCK - 1) / BLOCK, (S + CONV_FWD_TILE_S - 1) / CONV_FWD_TILE_S, B);
        short_conv1d_fwd_bf16_vec4_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(x), w, mask,
            reinterpret_cast<uint64_t*>(out), B, S, C4, K, inv_scale, mask_ndim3
        );
        return;
    }

    constexpr int BLOCK = 256;
    dim3 grid((C + BLOCK - 1) / BLOCK, S, B);
    if (is_bf16) {
        short_conv1d_fwd_kernel<uint16_t><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x), w, mask,
            reinterpret_cast<uint16_t*>(out), B, S, C, K, inv_scale, mask_ndim3
        );
    } else {
        short_conv1d_fwd_kernel<float><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const float*>(x), w, mask,
            reinterpret_cast<float*>(out), B, S, C, K, inv_scale, mask_ndim3
        );
    }
}

void launch_short_conv1d_bwd(
    const void* grad_out,
    const void* x,
    const float* w,
    const uint8_t* mask,
    void* grad_x,
    float* grad_w,
    int B,
    int S,
    int C,
    int K,
    bool is_bf16,
    bool mask_ndim3,
    hipStream_t stream
) {
    if (B == 0 || S == 0 || C == 0) return;
    float inv_scale = 1.0f / sqrtf(static_cast<float>(K + 1));
    if (is_bf16 && (C % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_out) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(x) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(grad_x) % 8 == 0)) {
        int C4 = C / 4;
        constexpr int BLOCK = 64;
        dim3 grid((C4 + BLOCK - 1) / BLOCK, (S + CONV_BWD_TILE_S - 1) / CONV_BWD_TILE_S, B);
        short_conv1d_bwd_bf16_vec4_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(grad_out),
            reinterpret_cast<const uint64_t*>(x),
            w, mask, reinterpret_cast<uint64_t*>(grad_x),
            grad_w, B, S, C4, K, inv_scale, mask_ndim3
        );
        return;
    }

    constexpr int BLOCK = 256;
    dim3 grid((C + BLOCK - 1) / BLOCK, (S + CONV_BWD_TILE_S - 1) / CONV_BWD_TILE_S, B);
    if (is_bf16) {
        short_conv1d_bwd_kernel<uint16_t><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(grad_out),
            reinterpret_cast<const uint16_t*>(x),
            w, mask, reinterpret_cast<uint16_t*>(grad_x),
            grad_w, B, S, C, K, inv_scale, mask_ndim3
        );
    } else {
        short_conv1d_bwd_kernel<float><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out),
            reinterpret_cast<const float*>(x),
            w, mask, reinterpret_cast<float*>(grad_x),
            grad_w, B, S, C, K, inv_scale, mask_ndim3
        );
    }
}

// Section 4: Fused DynamicShortConvolution with Head-Grouped Dynamic Filter Taps

constexpr int DYN_CONV_TILE_S = 4;

template <typename T>
__global__ void __launch_bounds__(64) dynamic_short_conv1d_fwd_kernel(
    const T* __restrict__ x,          // [B, S, C]
    const float* __restrict__ static_w,// [K, C]
    const float* __restrict__ dyn_w,  // [B, S, H, K]
    const uint8_t* __restrict__ mask, // [B, S] or [B, S, K] or nullptr
    T* __restrict__ out,              // [B, S, C]
    int B,
    int S,
    int C,
    int H,
    int G,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int h = blockIdx.x;
    int s0 = blockIdx.y * DYN_CONV_TILE_S;
    int b = blockIdx.z;
    if (b >= B || s0 >= S || h >= H) return;

    int tid = threadIdx.x;  // 0..63

    // Load dynamic filter taps [DYN_CONV_TILE_S, K] for head h once in wavefront registers.
    float dyn_reg[DYN_CONV_TILE_S][MAX_CONV_K];
    #pragma unroll
    for (int t = 0; t < DYN_CONV_TILE_S; ++t) {
        int s = s0 + t;
        for (int j = 0; j < K; ++j) {
            dyn_reg[t][j] = (s < S) ? dyn_w[((static_cast<int64_t>(b) * S + s) * H + h) * K + j] : 0.0f;
        }
    }

    int64_t batch_off = static_cast<int64_t>(b) * S * C + h * G;
    for (int g = tid; g < G; g += 64) {
        int c = h * G + g;
        float sw[MAX_CONV_K];
        for (int j = 0; j < K; ++j) sw[j] = static_w[j * C + c];

        // Prime rolling newest-first history buffer before emitting t = 0:
        // hist[r - 1] holds x[s0 - r] for r = 1 .. K - 1 so shifting right puts x[s0 - r] at slot r.
        float hist[MAX_CONV_K];
        for (int r = 1; r < K; ++r) {
            int src_s = s0 - r;
            bool load_ok = (src_s >= 0) && (mask == nullptr || (mask_ndim3 ? mask[(static_cast<int64_t>(b) * S + src_s) * K] != 0 : mask[b * S + src_s] != 0));
            hist[r - 1] = load_ok ? load_elem(&x[batch_off + static_cast<int64_t>(src_s) * C + g]) : 0.0f;
        }

        for (int t = 0; t < DYN_CONV_TILE_S; ++t) {
            int s = s0 + t;
            if (s >= S) break;

            for (int j = K - 1; j >= 1; --j) hist[j] = hist[j - 1];
            float res = load_elem(&x[batch_off + static_cast<int64_t>(s) * C + g]);
            bool self_ok = (mask == nullptr) || (mask_ndim3 ? mask[(static_cast<int64_t>(b) * S + s) * K] != 0 : mask[b * S + s] != 0);
            hist[0] = self_ok ? res : 0.0f;

            float acc = 0.0f;
            const uint8_t* m3_row = (mask_ndim3 && mask != nullptr) ? (mask + (static_cast<int64_t>(b) * S + s) * K) : nullptr;
            for (int j = 0; j < K; ++j) {
                if (m3_row != nullptr && m3_row[j] == 0) continue;
                acc += hist[j] * (sw[j] + dyn_reg[t][j]);
            }
            store_elem(&out[batch_off + static_cast<int64_t>(s) * C + g], (acc + res) * inv_scale);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(64) dynamic_short_conv1d_bwd_kernel(
    const T* __restrict__ grad_out,   // [B, S, C]
    const T* __restrict__ x,          // [B, S, C]
    const float* __restrict__ static_w,// [K, C]
    const float* __restrict__ dyn_w,  // [B, S, H, K]
    const uint8_t* __restrict__ mask, // [B, S] or [B, S, K] or nullptr
    T* __restrict__ grad_x,           // [B, S, C]
    float* __restrict__ grad_static_w,// [K, C] (prezeroed)
    float* __restrict__ grad_dyn_w,   // [B, S, H, K]
    int B,
    int S,
    int C,
    int H,
    int G,
    int K,
    float inv_scale,
    bool mask_ndim3
) {
    int h = blockIdx.x;
    int s0 = blockIdx.y * DYN_CONV_TILE_S;
    int b = blockIdx.z;
    if (b >= B || s0 >= S || h >= H) return;

    int tid = threadIdx.x;  // 0..63
    float d_dyn_acc[DYN_CONV_TILE_S][MAX_CONV_K];
    #pragma unroll
    for (int t = 0; t < DYN_CONV_TILE_S; ++t) {
        for (int j = 0; j < K; ++j) d_dyn_acc[t][j] = 0.0f;
    }

    // Load dynamic weights at positions [s0 .. s0 + DYN_CONV_TILE_S + K - 2].
    float fut_dyn[DYN_CONV_TILE_S + MAX_CONV_K][MAX_CONV_K];
    for (int f = 0; f < DYN_CONV_TILE_S + K - 1; ++f) {
        int s_fut = s0 + f;
        for (int j = 0; j < K; ++j) {
            fut_dyn[f][j] = (s_fut < S) ? dyn_w[((static_cast<int64_t>(b) * S + s_fut) * H + h) * K + j] : 0.0f;
        }
    }

    int64_t batch_off = static_cast<int64_t>(b) * S * C + h * G;
    for (int g = tid; g < G; g += 64) {
        int c = h * G + g;
        float sw[MAX_CONV_K];
        float dsw_acc[MAX_CONV_K];
        for (int j = 0; j < K; ++j) {
            sw[j] = static_w[j * C + c];
            dsw_acc[j] = 0.0f;
        }

        // Load future grad_out window and recent history of x for d_dyn_w / d_static_w.
        float go_arr[DYN_CONV_TILE_S + MAX_CONV_K];
        for (int f = 0; f < DYN_CONV_TILE_S + K - 1; ++f) {
            int s_fut = s0 + f;
            go_arr[f] = (s_fut < S) ? (load_elem(&grad_out[batch_off + static_cast<int64_t>(s_fut) * C + g]) * inv_scale) : 0.0f;
        }

        float x_win[DYN_CONV_TILE_S + MAX_CONV_K];
        for (int r = -(K - 1); r < DYN_CONV_TILE_S; ++r) {
            int xs_idx = s0 + r;
            bool x_ok = (xs_idx >= 0) && (xs_idx < S) &&
                        (mask == nullptr || (mask_ndim3 ? mask[(static_cast<int64_t>(b) * S + xs_idx) * K] != 0 : mask[b * S + xs_idx] != 0));
            x_win[r + (K - 1)] = x_ok ? load_elem(&x[batch_off + static_cast<int64_t>(xs_idx) * C + g]) : 0.0f;
        }

        for (int t = 0; t < DYN_CONV_TILE_S; ++t) {
            int s = s0 + t;
            if (s >= S) break;

            bool self_ok = (mask == nullptr) || (mask_ndim3 ? mask[(static_cast<int64_t>(b) * S + s) * K] != 0 : mask[b * S + s] != 0);
            float x_s = x_win[t + (K - 1)];

            // 1) Grad wrt x[b, s, c]: residual go_arr[t] + future taps t_out = s + j (j=0..K-1)
            float dx = go_arr[t];
            if (self_ok) {
                for (int j = 0; j < K; ++j) {
                    int s_fut = s + j;
                    if (s_fut >= S) break;
                    bool edge_ok = !mask_ndim3 || (mask == nullptr) || (mask[(static_cast<int64_t>(b) * S + s_fut) * K + j] != 0);
                    if (edge_ok) {
                        dx += go_arr[t + j] * (sw[j] + fut_dyn[t + j][j]);
                    }
                }
            }
            store_elem(&grad_x[batch_off + static_cast<int64_t>(s) * C + g], dx);

            // 2) Grads wrt weights used at step s (windows from s - j):
            float go_s = go_arr[t];
            const uint8_t* m3_s = (mask_ndim3 && mask != nullptr) ? (mask + (static_cast<int64_t>(b) * S + s) * K) : nullptr;
            for (int j = 0; j < K; ++j) {
                if (m3_s != nullptr && m3_s[j] == 0) continue;
                float contrib = go_s * x_win[t + (K - 1) - j];
                dsw_acc[j] += contrib;
                d_dyn_acc[t][j] += contrib;
            }
        }

        for (int j = 0; j < K; ++j) {
            atomicAdd(&grad_static_w[j * C + c], dsw_acc[j]);
        }
    }

    // Reduce d_dyn_acc across all 64 lanes sharing head `h` with zero atomics.
    for (int t = 0; t < DYN_CONV_TILE_S; ++t) {
        int s = s0 + t;
        if (s >= S) break;
        for (int j = 0; j < K; ++j) {
            float v = d_dyn_acc[t][j];
            v += __shfl_xor(v, 1, 64);
            v += __shfl_xor(v, 2, 64);
            v += __shfl_xor(v, 4, 64);
            v += __shfl_xor(v, 8, 64);
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            if (tid == 0) {
                grad_dyn_w[((static_cast<int64_t>(b) * S + s) * H + h) * K + j] = v;
            }
        }
    }
}

void launch_dynamic_short_conv1d_fwd(
    const void* x,
    const float* static_w,
    const float* dyn_w,
    const uint8_t* mask,
    void* out,
    int B,
    int S,
    int C,
    int H,
    int K,
    bool is_bf16,
    bool mask_ndim3,
    hipStream_t stream
) {
    if (B == 0 || S == 0 || C == 0 || H == 0) return;
    int G = C / H;
    float inv_scale = 1.0f / sqrtf(static_cast<float>(2 * K + 1));
    dim3 grid(H, (S + DYN_CONV_TILE_S - 1) / DYN_CONV_TILE_S, B);
    if (is_bf16) {
        dynamic_short_conv1d_fwd_kernel<uint16_t><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x), static_w, dyn_w, mask,
            reinterpret_cast<uint16_t*>(out), B, S, C, H, G, K, inv_scale, mask_ndim3
        );
    } else {
        dynamic_short_conv1d_fwd_kernel<float><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const float*>(x), static_w, dyn_w, mask,
            reinterpret_cast<float*>(out), B, S, C, H, G, K, inv_scale, mask_ndim3
        );
    }
}

void launch_dynamic_short_conv1d_bwd(
    const void* grad_out,
    const void* x,
    const float* static_w,
    const float* dyn_w,
    const uint8_t* mask,
    void* grad_x,
    float* grad_static_w,
    float* grad_dyn_w,
    int B,
    int S,
    int C,
    int H,
    int K,
    bool is_bf16,
    bool mask_ndim3,
    hipStream_t stream
) {
    if (B == 0 || S == 0 || C == 0 || H == 0) return;
    int G = C / H;
    float inv_scale = 1.0f / sqrtf(static_cast<float>(2 * K + 1));
    dim3 grid(H, (S + DYN_CONV_TILE_S - 1) / DYN_CONV_TILE_S, B);
    if (is_bf16) {
        dynamic_short_conv1d_bwd_kernel<uint16_t><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(grad_out),
            reinterpret_cast<const uint16_t*>(x),
            static_w, dyn_w, mask,
            reinterpret_cast<uint16_t*>(grad_x),
            grad_static_w, grad_dyn_w, B, S, C, H, G, K, inv_scale, mask_ndim3
        );
    } else {
        dynamic_short_conv1d_bwd_kernel<float><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const float*>(grad_out),
            reinterpret_cast<const float*>(x),
            static_w, dyn_w, mask,
            reinterpret_cast<float*>(grad_x),
            grad_static_w, grad_dyn_w, B, S, C, H, G, K, inv_scale, mask_ndim3
        );
    }
}

}  // namespace inkling_hip
