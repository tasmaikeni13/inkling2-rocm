// Copyright 2026 Tasmai Keni
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace inkling_hip {

constexpr int WARP_SIZE = 64;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float val) {
    // IEEE round-to-nearest-even from FP32 to BF16
    uint32_t u = __float_as_uint(val);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// Exact OCP E4M3FN (bias = 7, max = 448.0, NaN = 0x7F / 0xFF, no Inf) <-> float
__device__ __forceinline__ float ocp_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return __uint_as_float((sign << 31) | 0x7fc00000u);  // NaN
    }
    if (exp == 0) {
        if (mant == 0) {
            return __uint_as_float(sign << 31);
        }
        // Subnormal: mant * 2^-9
        float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    uint32_t f32_exp = exp + (127u - 7u);
    uint32_t f32_bits = (sign << 31) | (f32_exp << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t f32_to_ocp_fp8_e4m3_rn(float val) {
    uint32_t u = __float_as_uint(val);
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        return sign | 0x7Fu;  // NaN
    }
    // Clamp to max OCP E4M3FN = 448.0 (0x43E00000)
    if (abs_u >= 0x43E00000u) {
        return sign | 0x7Eu;
    }
    if (abs_u < 0x3C800000u) {
        // Below smallest normal (2^-6 = 1/64, f32 exp=121 -> 0x3C800000): subnormal range [0, 7/512]
        // Multiply by 512 and round to nearest even integer in [0..8]
        float scaled = __uint_as_float(abs_u) * 512.0f;
        int q = __float2int_rn(scaled);
        if (q >= 8) {
            return sign | 0x08u;  // 1.0 * 2^-6
        }
        return sign | static_cast<uint8_t>(q);
    }
    // Normal range: exponent in [1..15], bias shift 127 - 7 = 120
    uint32_t f32_exp = abs_u >> 23;
    uint32_t f32_mant = abs_u & 0x7fffffu;
    // Round 23-bit mantissa to 3 bits (round-to-nearest-even at bit 20)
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
    if (fp8_exp > 15u || (fp8_exp == 15u && mant_top == 7u)) {
        return sign | 0x7Eu;  // clamp 448.0
    }
    return sign | static_cast<uint8_t>((fp8_exp << 3) | mant_top);
}

// E2M1 codebook (exact values: +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0})
__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}

// Quantize scalar to nearest E2M1 value (argmin |x - lut[k]|, ties broken to lower index matching argmin)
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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        val += __shfl_xor(val, offset, 64);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, 64));
    }
    return val;
}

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

__device__ __forceinline__ void atomicMaxFloatAbs(float* addr, float val) {
    // Non-negative floats compare identically to uint32 bit patterns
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
