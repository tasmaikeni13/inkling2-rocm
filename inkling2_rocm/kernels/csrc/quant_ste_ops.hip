#include "common.cuh"

namespace inkling_hip {

// Section 1: Vectorized NVFP4 Expert Dequantizer
//
// Input checkpoint tensors per layer:
//   weight_u8 : [E, R, C / 2] packed E2M1 codes (low nibble even column, high nibble odd column)
//   scale_fp8 : [E, R, C / 16] local block scale in OCP E4M3FN encoding
//   amax      : [E] per expert scale numerator in FP32
//   denom     : [1] or [E] scale denominator (default 6.0 * 448.0 = 2688.0)
//
// Each uint64_t holds exactly 16 packed E2M1 nibbles sharing a single FP8 block scale,
// expanding directly into two 128 bit uint4 stores (16 BF16 values) with zero intermediate buffers.

__global__ void nvfp4_dequant_blk16_kernel(
    const uint64_t* __restrict__ weight_u64,  // [E, R * (PC / 8)] (16 E2M1 codes = 1 block)
    const uint8_t* __restrict__ scale_fp8,    // [E, R * (C / 16)]
    const float* __restrict__ amax,           // [E]
    const float* __restrict__ denom,          // [1] or [E]
    uint4* __restrict__ out_bf16_vec8,        // [E, R * (C / 8)] (two uint4 stores = 16 BF16)
    int64_t blocks_per_exp,
    int denom_len
) {
    int64_t e = blockIdx.y;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= blocks_per_exp) return;

    float d = (denom_len == 1) ? denom[0] : denom[e];
    float expert_factor = amax[e] / d;

    int64_t gblk = e * blocks_per_exp + blk;
    float full_scale = ocp_fp8_e4m3_to_f32(scale_fp8[gblk]) * expert_factor;
    uint64_t packed = weight_u64[gblk];

    uint16_t vals[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t code = static_cast<uint32_t>((packed >> (i * 4)) & 0xFu);
        vals[i] = f32_to_bf16_rn(e2m1_decode(code) * full_scale);
    }

    uint4 out0, out1;
    out0.x = static_cast<uint32_t>(vals[0]) | (static_cast<uint32_t>(vals[1]) << 16);
    out0.y = static_cast<uint32_t>(vals[2]) | (static_cast<uint32_t>(vals[3]) << 16);
    out0.z = static_cast<uint32_t>(vals[4]) | (static_cast<uint32_t>(vals[5]) << 16);
    out0.w = static_cast<uint32_t>(vals[6]) | (static_cast<uint32_t>(vals[7]) << 16);
    out1.x = static_cast<uint32_t>(vals[8]) | (static_cast<uint32_t>(vals[9]) << 16);
    out1.y = static_cast<uint32_t>(vals[10]) | (static_cast<uint32_t>(vals[11]) << 16);
    out1.z = static_cast<uint32_t>(vals[12]) | (static_cast<uint32_t>(vals[13]) << 16);
    out1.w = static_cast<uint32_t>(vals[14]) | (static_cast<uint32_t>(vals[15]) << 16);

    out_bf16_vec8[gblk * 2] = out0;
    out_bf16_vec8[gblk * 2 + 1] = out1;
}

// Scalar byte path handling unaligned pointers or packed column counts not divisible by 8.
__global__ void nvfp4_dequant_scalar_kernel(
    const uint8_t* __restrict__ weight_u8,
    const uint8_t* __restrict__ scale_fp8,
    const float* __restrict__ amax,
    const float* __restrict__ denom,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int64_t packed_cols,
    int64_t scales_per_row,
    int denom_len
) {
    int64_t e = blockIdx.z;
    int64_t r = blockIdx.y;
    int64_t pc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pc >= packed_cols) return;

    float d = (denom_len == 1) ? denom[0] : denom[e];
    float expert_factor = amax[e] / d;
    int64_t blk = pc >> 3;
    float full_scale = ocp_fp8_e4m3_to_f32(scale_fp8[(e * rows + r) * scales_per_row + blk]) * expert_factor;

    uint8_t b = weight_u8[(e * rows + r) * packed_cols + pc];
    float v0 = e2m1_decode(b & 0xFu) * full_scale;
    float v1 = e2m1_decode(b >> 4) * full_scale;
    int64_t out_idx = (e * rows + r) * (packed_cols * 2) + (pc * 2);
    out_bf16[out_idx] = f32_to_bf16_rn(v0);
    out_bf16[out_idx + 1] = f32_to_bf16_rn(v1);
}

void launch_nvfp4_dequant(
    const uint8_t* wu8,
    const uint8_t* scale_fp8_u8,
    const float* amax_f,
    const float* denom_f,
    uint16_t* out_bf16,
    int64_t E,
    int64_t R,
    int64_t PC,
    int64_t SC,
    int denom_len,
    hipStream_t stream
) {
    if (E == 0 || R == 0 || PC == 0) return;
    constexpr int BLOCK = 256;
    if ((PC % 8 == 0) && (SC == PC / 8) &&
        (reinterpret_cast<uintptr_t>(wu8) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(out_bf16) % 16 == 0)) {
        int64_t blocks_per_exp = R * (PC / 8);
        dim3 grid((blocks_per_exp + BLOCK - 1) / BLOCK, E);
        nvfp4_dequant_blk16_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(wu8),
            scale_fp8_u8,
            amax_f,
            denom_f,
            reinterpret_cast<uint4*>(out_bf16),
            blocks_per_exp,
            denom_len
        );
    } else {
        dim3 grid((PC + BLOCK - 1) / BLOCK, R, E);
        nvfp4_dequant_scalar_kernel<<<grid, BLOCK, 0, stream>>>(
            wu8,
            scale_fp8_u8,
            amax_f,
            denom_f,
            out_bf16,
            R, PC, SC, denom_len
        );
    }
}

// Section 2: Scratch Free Fused NVFP4 Straight Through Fake Quantizer
//
// Pass 1 reduces per expert global absolute max across 128 bit uint4 loads (8 BF16 elements per load).
// Pass 2 assigns 2 adjacent threads per 16 element NVFP4 block (8 elements each).
// A single wavefront XOR shuffle across distance 1 swaps block maxima cleanly, quantizes scales
// to OCP E4M3FN, snaps values to E2M1 in registers, and writes 128 bit vectors straight to HBM.

constexpr float NVFP4_OUTER_DENOM = 6.0f * 448.0f;

template <typename T>
__device__ __forceinline__ float q_load(const T* p);
template <>
__device__ __forceinline__ float q_load<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float q_load<uint16_t>(const uint16_t* p) { return bf16_to_f32(*p); }

template <typename T>
__device__ __forceinline__ void q_store(T* p, float v);
template <>
__device__ __forceinline__ void q_store<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void q_store<uint16_t>(uint16_t* p, float v) { *p = f32_to_bf16_rn(v); }

__global__ void expert_absmax_pass1_bf16_vec8_kernel(
    const uint4* __restrict__ w_vec8,
    float* __restrict__ expert_amax,
    int64_t vec8_per_expert
) {
    int e = blockIdx.y;
    const uint4* ptr = w_vec8 + static_cast<int64_t>(e) * vec8_per_expert;

    float mx = 1e-12f;
    int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = start; i < vec8_per_expert; i += stride) {
        uint4 v = ptr[i];
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            mx = fmaxf(mx, fabsf(bf16_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu))));
            mx = fmaxf(mx, fabsf(bf16_to_f32(static_cast<uint16_t>(words[k] >> 16))));
        }
    }
    float bmax = block_reduce_max<256>(mx);
    if (threadIdx.x == 0) {
        atomicMaxFloatAbs(&expert_amax[e], bmax);
    }
}

template <typename T>
__global__ void expert_absmax_pass1_kernel(
    const T* __restrict__ w,
    float* __restrict__ expert_amax,
    int64_t elems_per_expert
) {
    int e = blockIdx.y;
    const T* ptr = w + static_cast<int64_t>(e) * elems_per_expert;

    float mx = 1e-12f;
    int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = start; i < elems_per_expert; i += stride) {
        mx = fmaxf(mx, fabsf(q_load(&ptr[i])));
    }

    float bmax = block_reduce_max<256>(mx);
    if (threadIdx.x == 0) {
        atomicMaxFloatAbs(&expert_amax[e], bmax);
    }
}

__global__ void nvfp4_ste_fake_quant_bf16_vec8_kernel(
    const uint4* __restrict__ w_vec8,
    const float* __restrict__ expert_amax,
    uint4* __restrict__ out_vec8,
    int64_t vec8_per_expert  // (R * C) / 8, always even since C is a multiple of 16
) {
    int e = blockIdx.y;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec8_per_expert) return;

    float amax = fmaxf(expert_amax[e], 1e-12f);
    float expert_scale = amax / NVFP4_OUTER_DENOM;

    int64_t gidx = static_cast<int64_t>(e) * vec8_per_expert + idx;
    uint4 raw = w_vec8[gidx];
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

    float vals[8];
    float bmax = 1e-12f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        vals[2 * k] = bf16_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu));
        vals[2 * k + 1] = bf16_to_f32(static_cast<uint16_t>(words[k] >> 16));
        bmax = fmaxf(bmax, fmaxf(fabsf(vals[2 * k]), fabsf(vals[2 * k + 1])));
    }
    // Pair adjacent threads (each holding 8 elements) into a 16 element quantization group.
    bmax = fmaxf(bmax, __shfl_xor(bmax, 1, 64));

    // Quantize the local block scale using OCP E4M3FN before computing normalized codes.
    float raw_bscale = fminf(bmax / (6.0f * expert_scale), 448.0f);
    uint8_t s_fp8 = f32_to_ocp_fp8_e4m3_rn(raw_bscale);
    float bscale_f = fmaxf(ocp_fp8_e4m3_to_f32(s_fp8), 1e-12f);
    float full_scale = expert_scale * bscale_f;

    uint32_t out_w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint16_t b0 = f32_to_bf16_rn(quantize_e2m1_nearest(vals[2 * k] / full_scale) * full_scale);
        uint16_t b1 = f32_to_bf16_rn(quantize_e2m1_nearest(vals[2 * k + 1] / full_scale) * full_scale);
        out_w[k] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
    out_vec8[gidx] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

// Elementwise fallback for FP32 or unaligned BF16 expert tensors, grouping 16 adjacent lanes via 4 XOR shuffles.
template <typename T>
__global__ void nvfp4_ste_fake_quant_kernel(
    const T* __restrict__ w_in,
    const float* __restrict__ expert_amax,
    T* __restrict__ out,
    int64_t elems_per_expert
) {
    int e = blockIdx.y;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elems_per_expert) return;

    float amax = fmaxf(expert_amax[e], 1e-12f);
    float expert_scale = amax / NVFP4_OUTER_DENOM;

    int64_t gidx = static_cast<int64_t>(e) * elems_per_expert + idx;
    float w = q_load(&w_in[gidx]);
    float bmax = fabsf(w);

    bmax = fmaxf(bmax, __shfl_xor(bmax, 1, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 2, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 4, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 8, 64));
    bmax = fmaxf(bmax, 1e-12f);

    float raw_bscale = fminf(bmax / (6.0f * expert_scale), 448.0f);
    uint8_t s_fp8 = f32_to_ocp_fp8_e4m3_rn(raw_bscale);
    float bscale_f = fmaxf(ocp_fp8_e4m3_to_f32(s_fp8), 1e-12f);

    float full_scale = expert_scale * bscale_f;
    float q_e2m1 = quantize_e2m1_nearest(w / full_scale);
    q_store(&out[gidx], q_e2m1 * full_scale);
}

void launch_nvfp4_ste_fake_quant(
    const void* w_in,
    float* amax_buf,
    void* out,
    int64_t E,
    int64_t elems_per_exp,
    bool is_bf16,
    hipStream_t stream
) {
    if (E == 0 || elems_per_exp == 0) return;
    constexpr int BLOCK = 256;
    if (is_bf16 && (elems_per_exp % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(w_in) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out) % 16 == 0)) {
        int64_t vec8 = elems_per_exp / 8;
        int grid1_x = static_cast<int>(std::min<int64_t>(std::max<int64_t>((vec8 + BLOCK - 1) / BLOCK, 1), 256));
        int64_t grid2_x = (vec8 + BLOCK - 1) / BLOCK;
        const auto* wi = reinterpret_cast<const uint4*>(w_in);
        auto* wo = reinterpret_cast<uint4*>(out);
        expert_absmax_pass1_bf16_vec8_kernel<<<dim3(grid1_x, E), BLOCK, 0, stream>>>(wi, amax_buf, vec8);
        nvfp4_ste_fake_quant_bf16_vec8_kernel<<<dim3(grid2_x, E), BLOCK, 0, stream>>>(wi, amax_buf, wo, vec8);
    } else if (is_bf16) {
        int grid1_x = static_cast<int>(std::min<int64_t>(std::max<int64_t>((elems_per_exp + BLOCK - 1) / BLOCK, 1), 256));
        int64_t grid2_x = (elems_per_exp + BLOCK - 1) / BLOCK;
        const auto* wi = reinterpret_cast<const uint16_t*>(w_in);
        auto* wo = reinterpret_cast<uint16_t*>(out);
        expert_absmax_pass1_kernel<uint16_t><<<dim3(grid1_x, E), BLOCK, 0, stream>>>(wi, amax_buf, elems_per_exp);
        nvfp4_ste_fake_quant_kernel<uint16_t><<<dim3(grid2_x, E), BLOCK, 0, stream>>>(wi, amax_buf, wo, elems_per_exp);
    } else {
        int grid1_x = static_cast<int>(std::min<int64_t>(std::max<int64_t>((elems_per_exp + BLOCK - 1) / BLOCK, 1), 256));
        int64_t grid2_x = (elems_per_exp + BLOCK - 1) / BLOCK;
        const auto* wi = reinterpret_cast<const float*>(w_in);
        auto* wo = reinterpret_cast<float*>(out);
        expert_absmax_pass1_kernel<float><<<dim3(grid1_x, E), BLOCK, 0, stream>>>(wi, amax_buf, elems_per_exp);
        nvfp4_ste_fake_quant_kernel<float><<<dim3(grid2_x, E), BLOCK, 0, stream>>>(wi, amax_buf, wo, elems_per_exp);
    }
}

// Section 3: Single Pass Fused MXFP8 (E4M3FN + UE8M0) Straight Through Fake Quantizer
//
// Each 32 element block only relies on its own local power of two UE8M0 exponent, so the entire
// quantization and dequantization pass completes in a single kernel launch. Four adjacent lanes
// reading 8 BF16 weights each exchange maxima using just two XOR shuffles (distances 1 and 2).

__global__ void mxfp8_ste_fake_quant_bf16_vec8_kernel(
    const uint4* __restrict__ w_vec8,
    uint4* __restrict__ out_vec8,
    int64_t total_vec8  // total_elems / 8 (always divisible by 4 when last dim is divisible by 32)
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;

    uint4 raw = w_vec8[idx];
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

    float vals[8];
    float bmax = 1e-12f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        vals[2 * k] = bf16_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu));
        vals[2 * k + 1] = bf16_to_f32(static_cast<uint16_t>(words[k] >> 16));
        bmax = fmaxf(bmax, fmaxf(fabsf(vals[2 * k]), fabsf(vals[2 * k + 1])));
    }

    // Reduce across 4 adjacent threads (4 * 8 = 32 elements) with two wavefront shuffles.
    bmax = fmaxf(bmax, __shfl_xor(bmax, 1, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 2, 64));

    // Shared power of two scale ceil(log2(bmax / 448.0)) clamped to valid UE8M0 exponent range [-127, 127].
    float exp_f = ceilf(log2f(bmax / 448.0f));
    exp_f = fminf(fmaxf(exp_f, -127.0f), 127.0f);
    float scale_f = exp2f(exp_f);

    uint32_t out_w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint8_t f0 = f32_to_ocp_fp8_e4m3_rn(vals[2 * k] / scale_f);
        uint8_t f1 = f32_to_ocp_fp8_e4m3_rn(vals[2 * k + 1] / scale_f);
        uint16_t b0 = f32_to_bf16_rn(ocp_fp8_e4m3_to_f32(f0) * scale_f);
        uint16_t b1 = f32_to_bf16_rn(ocp_fp8_e4m3_to_f32(f1) * scale_f);
        out_w[k] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
    out_vec8[idx] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

template <typename T>
__global__ void mxfp8_ste_fake_quant_kernel(
    const T* __restrict__ w_in,
    T* __restrict__ out,
    int64_t total_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;

    float w = q_load(&w_in[idx]);
    float bmax = fabsf(w);

    // Group 32 adjacent scalar threads into one shared exponent block using 5 XOR shuffles.
    bmax = fmaxf(bmax, __shfl_xor(bmax, 1, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 2, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 4, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 8, 64));
    bmax = fmaxf(bmax, __shfl_xor(bmax, 16, 64));
    bmax = fmaxf(bmax, 1e-12f);

    float exp_f = ceilf(log2f(bmax / 448.0f));
    exp_f = fminf(fmaxf(exp_f, -127.0f), 127.0f);
    float scale_f = exp2f(exp_f);

    uint8_t fp8 = f32_to_ocp_fp8_e4m3_rn(w / scale_f);
    float dq = ocp_fp8_e4m3_to_f32(fp8) * scale_f;
    q_store(&out[idx], dq);
}

void launch_mxfp8_ste_fake_quant(
    const void* w_in,
    void* out,
    int64_t total_elems,
    bool is_bf16,
    hipStream_t stream
) {
    if (total_elems == 0) return;
    constexpr int BLOCK = 256;
    if (is_bf16 && (total_elems % 32 == 0) &&
        (reinterpret_cast<uintptr_t>(w_in) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out) % 16 == 0)) {
        int64_t total_vec8 = total_elems / 8;
        int64_t grid = (total_vec8 + BLOCK - 1) / BLOCK;
        mxfp8_ste_fake_quant_bf16_vec8_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint4*>(w_in),
            reinterpret_cast<uint4*>(out),
            total_vec8
        );
    } else if (is_bf16) {
        int64_t grid = (total_elems + BLOCK - 1) / BLOCK;
        mxfp8_ste_fake_quant_kernel<uint16_t><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(w_in), reinterpret_cast<uint16_t*>(out), total_elems);
    } else {
        int64_t grid = (total_elems + BLOCK - 1) / BLOCK;
        mxfp8_ste_fake_quant_kernel<float><<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<const float*>(w_in), reinterpret_cast<float*>(out), total_elems);
    }
}

}  // namespace inkling_hip
