#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace inkling_hip {

// AMD CDNA3 (gfx942) executes SIMD instructions across 64 thread wavefronts.
constexpr int WARP_SIZE = 64;

// Zero extend a raw 16 bit BF16 pattern into the upper half of an IEEE FP32 word.
__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

// Convert IEEE FP32 to BF16 using round to nearest even (RNE) tie breaking.
// Note that 0x7fff plus bit 16 sets the exact half way carry threshold so ties
// always land on an even least significant BF16 bit.
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float val) {
    uint32_t u = __float_as_uint(val);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // Preserve payload as quiet NaN
    }
    uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// Decode OCP E4M3FN byte to IEEE FP32.
// OCP E4M3FN uses 1 sign bit, 4 exponent bits with bias 7, and 3 mantissa bits.
// It reserves 0x7F and 0xFF for NaN, omits infinity, and saturates at magnitude 448.0.
__device__ __forceinline__ float ocp_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return __uint_as_float((sign << 31) | 0x7fc00000u);  // Canonical quiet NaN
    }
    if (exp == 0) {
        if (mant == 0) {
            return __uint_as_float(sign << 31);
        }
        // Subnormal values encode (mant / 8) * 2^(1 - 7) = mant / 512.
        float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    // Rebias exponent from E4M3 bias 7 to FP32 bias 127 (+120) and shift 3 mantissa bits to bits 22..20.
    uint32_t f32_exp = exp + (127u - 7u);
    uint32_t f32_bits = (sign << 31) | (f32_exp << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

// Encode IEEE FP32 to OCP E4M3FN with saturation at 448.0 and round to nearest even.
__device__ __forceinline__ uint8_t f32_to_ocp_fp8_e4m3_rn(float val) {
    uint32_t u = __float_as_uint(val);
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        return sign | 0x7Fu;  // NaN
    }
    // Values >= 448.0 (0x43E00000) saturate to the largest finite E4M3FN code 0x7E.
    if (abs_u >= 0x43E00000u) {
        return sign | 0x7Eu;
    }
    // Smallest normal E4M3FN is 2^(1 - 7) = 1/64, whose FP32 unbiased exponent 121 gives 0x3C800000.
    // Below that threshold, multiply by 512 and round to nearest even integer step [0, 8].
    if (abs_u < 0x3C800000u) {
        float scaled = __uint_as_float(abs_u) * 512.0f;
        int q = __float2int_rn(scaled);
        if (q >= 8) {
            return sign | 0x08u;  // Carry into smallest normal value 2^(1 - 7)
        }
        return sign | static_cast<uint8_t>(q);
    }
    // Normal range: exponent falls in [1, 15], bias difference is 127 minus 7 equals 120.
    uint32_t f32_exp = abs_u >> 23;
    uint32_t f32_mant = abs_u & 0x7fffffu;
    // Round 23 bit mantissa down to 3 bits using round to nearest even at bit 20.
    uint32_t mant_top = f32_mant >> 20;
    uint32_t rem = f32_mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant_top & 1u))) {
        mant_top++;
        if (mant_top == 8u) {
            mant_top = 0;
            f32_exp++;
        }
    }
    uint32_t fp8_exp = f32_exp - 120u;
    // Code (exp=15, mant=7) is reserved for NaN, so any rounding into it saturates to 0x7E (448.0).
    if (fp8_exp > 15u || (fp8_exp == 15u && mant_top == 7u)) {
        return sign | 0x7Eu;
    }
    return sign | static_cast<uint8_t>((fp8_exp << 3) | mant_top);
}

// Decode a 4 bit E2M1 nibble into its signed floating point representative:
// positive magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with sign in bit 3.
__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}

// Snap a normalized float directly to the nearest E2M1 value using exact midpoints.
// Inclusive <= thresholds break midpoint ties toward the lower index, matching torch.argmin.
__device__ __forceinline__ float quantize_e2m1_nearest(float x) {
    float ax = fabsf(x);
    float q;
    if (ax <= 0.25f) {
        q = 0.0f;
    } else if (ax <= 0.75f) {
        q = 0.5f;
    } else if (ax <= 1.25f) {
        q = 1.0f;
    } else if (ax <= 1.75f) {
        q = 1.5f;
    } else if (ax <= 2.5f) {
        q = 2.0f;
    } else if (ax <= 3.5f) {
        q = 3.0f;
    } else if (ax <= 5.0f) {
        q = 4.0f;
    } else {
        q = 6.0f;
    }
    return (x < 0.0f) ? -q : q;
}

// Snap a normalized float to its 4 bit E2M1 code (sign bit in bit 3, magnitude index in bits 2..0).
__device__ __forceinline__ uint32_t quantize_e2m1_code(float x) {
    float ax = fabsf(x);
    uint32_t code;
    if (ax <= 0.25f) {
        code = 0u;
    } else if (ax <= 0.75f) {
        code = 1u;
    } else if (ax <= 1.25f) {
        code = 2u;
    } else if (ax <= 1.75f) {
        code = 3u;
    } else if (ax <= 2.5f) {
        code = 4u;
    } else if (ax <= 3.5f) {
        code = 5u;
    } else if (ax <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return (x < 0.0f) ? (code | 8u) : code;
}

// Full 64 thread wavefront butterfly sum reduction using register shuffles.
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        val += __shfl_xor(val, offset, 64);
    }
    return val;
}

// Full 64 thread wavefront butterfly maximum reduction using register shuffles.
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, 64));
    }
    return val;
}

// Workgroup wide sum reduction staged through one float per wavefront in LDS.
template <int THREADS>
__device__ __forceinline__ float block_reduce_sum(float val) {
    constexpr int NUM_WARPS = THREADS / WARP_SIZE;
    __shared__ float sdata[NUM_WARPS];
    val = warp_reduce_sum(val);
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) sdata[wid] = val;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < NUM_WARPS) ? sdata[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) sdata[0] = out;
    }
    __syncthreads();
    return sdata[0];
}

// Workgroup wide maximum reduction staged through one float per wavefront in LDS.
template <int THREADS>
__device__ __forceinline__ float block_reduce_max(float val) {
    constexpr int NUM_WARPS = THREADS / WARP_SIZE;
    __shared__ float sdata[NUM_WARPS];
    val = warp_reduce_max(val);
    int wid = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) sdata[wid] = val;
    __syncthreads();
    float out = -INFINITY;
    if (wid == 0) {
        out = (lane < NUM_WARPS) ? sdata[lane] : -INFINITY;
        out = warp_reduce_max(out);
        if (lane == 0) sdata[0] = out;
    }
    __syncthreads();
    return sdata[0];
}

// Atomically update `*addr = max(*addr, val)` for nonnegative finite floats.
// IEEE FP32 bit patterns preserve ordering monotonically for all values >= 0,
// so integer compare and swap needs no floating point atomic instruction.
__device__ __forceinline__ void atomicMaxFloatAbs(float* addr, float val) {
    unsigned int* addr_as_ui = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *addr_as_ui;
    unsigned int val_ui = __float_as_uint(val);
    while (val_ui > old) {
        unsigned int assumed = old;
        old = atomicCAS(addr_as_ui, assumed, val_ui);
        if (old == assumed) break;
    }
}

}  // namespace inkling_hip
