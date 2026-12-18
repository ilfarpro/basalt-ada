#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 /
// cvt.rn.f16x2.e4m3x2 exist only on the arch- and family-specific targets, so translation units built for
// BASALT_CUDA_ARCH_A get the hardware forms.
// Ada port: below CC 120 the same mappings run as exact bit rebuilds. Every E2M1 and E4M3 value (normals, subnormals
// and NaN) is representable in FP16 without rounding, so the software forms are bit-identical to the hardware cvt -
// they only cost a few ALU ops instead of one instruction.

namespace basalt::kernels {

#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC >= 120

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
}

#else  // BASALT_CUDA_CC < 120 - the exact bit rebuilds (Ada port)

// one E2M1 code as f16 bits: 0, .5, 1, 1.5, 2, 3, 4, 6 for codes 0..7 - the subnormal code 1 is 0.5 (f16 0x3800) and
// every normal has exponent code-1 with the mantissa bit at f16 bit 9 (biases: E2M1 1, f16 15)
__device__ __forceinline__ uint16_t e2m1_code_f16_bits(uint32_t code) {
    const uint32_t e = (code >> 1) & 3, m = code & 1;
    const uint32_t mag = e == 0 ? (m ? 0x3800u : 0u) : (((e + 14) << 10) | (m << 9));
    return (uint16_t)(mag | ((code & 8) << 12));
}
// one byte holding two E2M1 codes (first in its low nibble) as one f16x2 pair
__device__ __forceinline__ uint32_t e2m1_byte_f16x2(uint32_t b) {
    return (uint32_t)e2m1_code_f16_bits(b & 0xF) | ((uint32_t)e2m1_code_f16_bits(b >> 4) << 16);
}

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j]
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    d[0] = e2m1_byte_f16x2(w & 0xFF);
    d[1] = e2m1_byte_f16x2((w >> 8) & 0xFF);
    d[2] = e2m1_byte_f16x2((w >> 16) & 0xFF);
    d[3] = e2m1_byte_f16x2(w >> 24);
}

// one E4M3 byte as f16 bits: normals widen the exponent (bias 7 to 15) and the mantissa (3 bits to 10); subnormals
// m * 2^-9 land as 1.m' * 2^(p-9) with p the top bit of m; 0x7F / 0xFF are the NaNs
__device__ __forceinline__ uint16_t e4m3_byte_f16_bits(uint32_t b) {
    const uint32_t s = (b >> 7) << 15, e = (b >> 3) & 15, m = b & 7;
    uint32_t mag;
    if (e == 15 && m == 7) {
        mag = 0x7E00u;
    } else if (e == 0) {
        if (m == 0) {
            mag = 0;
        } else {
            const uint32_t p = 31u - (uint32_t)__clz(m);
            mag = ((p + 6) << 10) | ((m - (1u << p)) << (10 - p));
        }
    } else {
        mag = ((e + 8) << 10) | (m << 7);
    }
    return (uint16_t)(mag | s);
}

// the two halves of a word as two f16 pairs of E4M3 codes, exactly (each half holds two bytes, first in its low byte)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = (uint32_t)e4m3_byte_f16_bits(w & 0xFF) | ((uint32_t)e4m3_byte_f16_bits((w >> 8) & 0xFF) << 16);
    hi = (uint32_t)e4m3_byte_f16_bits((w >> 16) & 0xFF) | ((uint32_t)e4m3_byte_f16_bits(w >> 24) << 16);
}

#endif  // BASALT_CUDA_CC

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}
}  // namespace basalt::kernels
