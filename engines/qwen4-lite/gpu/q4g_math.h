// q4g_math.h: the elementary functions of the model's operations, the same bits on the device, on the emulator
// and in the scalar twins. Kernel files and plain host code include it.
//
// Every function is built from operations whose result IEEE 754 fixes: float32 add, multiply, divide, fmaf,
// comparisons, the truncating conversion to int, and moves of bits. The order written here is the definition;
// no compiler may fuse or reorder it (nvcc --fmad=false and its defaults --prec-div=true --prec-sqrt=true, no
// fast-math; host compilers -ffp-contract=off). Kernels and twins also use sqrtf and the division directly.
//
// Accuracy against a float64 reference over all float32 arguments (tests/test_math.cpp --all measures it; one
// unit in the last place, "ulp", is the spacing of the float32 numbers at the exact result):
//   q4g_exp      at most 1.06 ulp
//   q4g_sigmoid  at most 2.41 ulp
//   q4g_silu     at most 3.20 ulp for x >= -87; below that the sigmoid is a denormal number and the absolute
//                error of the result is at most 1.4e-43
//   q4g_softplus at most 2.80 ulp; for x > 20 the result is x, bit for bit
// A NaN argument gives a NaN.
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define Q4G_MATH_FN __host__ __device__ __forceinline__
#else
#define Q4G_MATH_FN inline
#endif

Q4G_MATH_FN uint32_t q4g_float_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

Q4G_MATH_FN float q4g_bits_float(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

// e^x. The steps:
//   xc = x limited to [-104, 89]                     (e^-104 rounds to 0, e^89 to +infinity)
//   k  = xc * log2(e) rounded to the nearest integer, ties to even: adding and subtracting 1.5 * 2^23 does it
//   r  = xc - k * ln 2, with ln 2 = 0.693359375 - 2.12194440e-4 taken off in two fmaf   (|r| <= 0.35)
//   m  = 1 + (r + r^2 * (1/2 + r/6 + r^2/24 + r^3/120 + r^4/720 + r^5/5040)), the polynomial by Horner's rule
//   e^x = (m * 2^(k / 2)) * 2^(k - k / 2), k / 2 rounded towards zero: both factors are normal numbers
Q4G_MATH_FN float q4g_exp(float x) {
    const float xc = x < -104.f ? -104.f : (x > 89.f ? 89.f : x);
    const float t = xc == xc ? xc * 1.44269504f : 0.f;   // a NaN goes on through r, not through the integer
    const float kf = (t + 12582912.f) - 12582912.f;
    const int k = (int)kf;
    float r = fmaf(kf, -0.693359375f, xc);
    r = fmaf(kf, 2.12194440e-4f, r);
    float q = 1.f / 5040.f;
    q = fmaf(q, r, 1.f / 720.f);
    q = fmaf(q, r, 1.f / 120.f);
    q = fmaf(q, r, 1.f / 24.f);
    q = fmaf(q, r, 1.f / 6.f);
    q = fmaf(q, r, 0.5f);
    const float m = 1.f + fmaf(q, r * r, r);
    const int k1 = k / 2;
    return (m * q4g_bits_float((uint32_t)(k1 + 127) << 23)) * q4g_bits_float((uint32_t)(k - k1 + 127) << 23);
}

// 1 / (1 + e^-x):  with e = q4g_exp(-|x|):  1 / (1 + e) for x >= 0 (and for +0, -0 gives the same 0.5),
// e / (1 + e) for x < 0.
Q4G_MATH_FN float q4g_sigmoid(float x) {
    const uint32_t bits = q4g_float_bits(x);
    const float e = q4g_exp(q4g_bits_float(bits | 0x80000000u));
    return ((bits >> 31) != 0u ? e : 1.f) / (1.f + e);
}

// x * sigmoid(x)
Q4G_MATH_FN float q4g_silu(float x) { return x * q4g_sigmoid(x); }

// log(1 + e^x), the "softplus". With e = q4g_exp(-|x|), a number in [0, 1]:
//   t = (e + e) / (2 + e);  z = (t / 2)^2
//   log(1 + e) = t + t * z * (1/3 + z/5 + z^2/7 + z^3/9 + z^4/11 + z^5/13 + z^6/15), the polynomial by Horner's
//                rule (this is 2 atanh(e / (2 + e)); the terms left out are below 3e-9 of the result)
//   x < 0, and -0:  log(1 + e);   else:  x + log(1 + e)
// For x > 20 the result is x itself, bit for bit: the reference of the model (torch.nn.functional.softplus with
// its threshold of 20) returns x there.
Q4G_MATH_FN float q4g_softplus(float x) {
    const uint32_t bits = q4g_float_bits(x);
    const float e = q4g_exp(q4g_bits_float(bits | 0x80000000u));
    const float t = (e + e) / (2.f + e);
    const float half = 0.5f * t;
    const float z = half * half;
    float p = 1.f / 15.f;
    p = fmaf(p, z, 1.f / 13.f);
    p = fmaf(p, z, 1.f / 11.f);
    p = fmaf(p, z, 1.f / 9.f);
    p = fmaf(p, z, 1.f / 7.f);
    p = fmaf(p, z, 1.f / 5.f);
    p = fmaf(p, z, 1.f / 3.f);
    const float log1p_e = fmaf(t, p * z, t);
    return (bits >> 31) != 0u ? log1p_e : x + log1p_e;
}

// A key that orders float32 numbers as unsigned integers: key(a) < key(b) when a < b. -0 comes before +0, and
// a NaN lies beyond the infinity of its sign. q4g_key_float gives the number back.
Q4G_MATH_FN uint32_t q4g_order_key(float v) {
    const uint32_t bits = q4g_float_bits(v);
    return (bits >> 31) != 0u ? ~bits : bits | 0x80000000u;
}

Q4G_MATH_FN float q4g_key_float(uint32_t key) {
    return q4g_bits_float((key >> 31) != 0u ? key & 0x7fffffffu : ~key);
}

// The key of a score of the indexer (q4g_nodes.h, the select node): a NaN counts as +infinity and -0 as +0, as
// the reference compares them; then q4g_order_key.
Q4G_MATH_FN uint32_t q4g_score_key(float v) {
    if (v != v) return q4g_order_key(q4g_bits_float(0x7f800000u));
    return q4g_order_key(v == 0.f ? 0.f : v);
}

// The key of the argmax node (q4g_nodes.h): a NaN is 0, below every number; -0 counts as +0; then
// q4g_order_key.
Q4G_MATH_FN uint32_t q4g_argmax_key(float v) {
    if (v != v) return 0u;
    return q4g_order_key(v == 0.f ? 0.f : v);
}
