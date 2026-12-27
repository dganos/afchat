// q4g_twin.cpp: the scalar twins (see q4g_twin.h).
#include "q4g_twin.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "q4g_host.h"
#include "q4g_tiles.h"

namespace q4g {
namespace {

uint32_t float_bits(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof bits);
    return bits;
}

int digit_bits(int mode) { return mode == PLANES_S4 ? 4 : 8; }

// digits[p * cols + c] = digit p of xi[c].
std::vector<int8_t> digits_of(const int32_t *xi, int cols, int mode) {
    const int n = 32 / digit_bits(mode);
    std::vector<int8_t> digits(static_cast<size_t>(n) * cols);
    for (int p = 0; p < n; ++p)
        for (int c = 0; c < cols; ++c) digits[static_cast<size_t>(p) * cols + c] = static_cast<int8_t>(twin_digit(xi[c], mode, p));
    return digits;
}

int32_t dot(const int8_t *a, const int8_t *b, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace

float half_to_float(uint16_t bits) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h;
    std::memcpy(&h, &bits, sizeof h);
    return static_cast<float>(h);
#else
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    const uint32_t mant = bits & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
        if (mant != 0u) out |= 0x00400000u;  // quiet NaN
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof f);
    return f;
#endif
}

uint16_t float_to_half(float v) {
#if defined(__FLT16_MANT_DIG__)
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
#else
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        uint16_t payload = static_cast<uint16_t>(mant >> 13);
        return static_cast<uint16_t>(sign | 0x7e00u | payload);
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e < -25) return sign;
    if (e < -14) {
        const uint32_t m = mant | 0x00800000u;
        const int shift = -14 - e + 13;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t hmant = m >> shift;
        if (rem > half_bit || (rem == half_bit && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    const uint32_t rem = mant & 0x1fffu;
    uint32_t hmant = mant >> 13;
    uint32_t hexp = static_cast<uint32_t>(e + 15);
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) { hmant = 0; ++hexp; }
    }
    if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
#endif
}

void twin_quantize(const float *x, int cols, int32_t *xi, float *sx) {
    uint32_t top = 0;
    for (int c = 0; c < cols; ++c) {
        const uint32_t magnitude = float_bits(x[c]) & 0x7fffffffu;
        top = magnitude > top ? magnitude : top;
    }
    float amax;
    std::memcpy(&amax, &top, sizeof amax);
    const bool finite = top != 0u && top < 0x7f800000u;
    const float inv = finite ? XI_SCALE / amax : 0.f;
    const bool empty = !finite || float_bits(inv) >= 0x7f800000u;
    *sx = empty ? 0.f : amax / XI_SCALE;
    for (int c = 0; c < cols; ++c) xi[c] = empty ? 0 : static_cast<int32_t>(std::nearbyintf(x[c] * inv));
}

int twin_digit(int32_t xi, int mode, int p) {
    const int bits = digit_bits(mode);
    const uint32_t bias = mode == PLANES_S4 ? 0x88888888u : 0x80808080u;
    const uint32_t u = (static_cast<uint32_t>(xi) + bias) ^ bias;
    const int v = static_cast<int>((u >> (bits * p)) & ((1u << bits) - 1u));
    return v >= (1 << (bits - 1)) ? v - (1 << bits) : v;
}

void twin_planes(const int32_t *xi, int cols, int mode, uint32_t *planes) {
    const int bits = digit_bits(mode), n = 32 / bits, n_words = cols / n;
    const uint32_t mask = (1u << bits) - 1u;
    for (int p = 0; p < n; ++p)
        for (int w = 0; w < n_words; ++w) {
            uint32_t word = 0;
            for (int e = 0; e < n; ++e)
                word |= (static_cast<uint32_t>(twin_digit(xi[n * w + e], mode, p)) & mask) << (bits * e);
            planes[static_cast<size_t>(p) * n_words + w] = word;
        }
}

void twin_unplanes(const uint32_t *planes, int cols, int mode, int32_t *xi) {
    const int bits = digit_bits(mode), n = 32 / bits, n_words = cols / n;
    const uint32_t bias = mode == PLANES_S4 ? 0x88888888u : 0x80808080u, mask = (1u << bits) - 1u;
    for (int c = 0; c < cols; ++c) {
        uint32_t u = 0;   // digit p of xi[c] at its place: (uint32(xi) + bias) xor bias
        for (int p = 0; p < n; ++p)
            u |= ((planes[static_cast<size_t>(p) * n_words + c / n] >> (bits * (c % n))) & mask) << (bits * p);
        xi[c] = static_cast<int32_t>((u ^ bias) - bias);
    }
}

void twin_digit_planes(const float *x, int n_vec, int cols, int mode, uint32_t *planes, float *sx) {
    std::vector<int32_t> xi(static_cast<size_t>(cols));
    for (int v = 0; v < n_vec; ++v) {
        twin_quantize(x + static_cast<size_t>(v) * cols, cols, xi.data(), &sx[v]);
        twin_planes(xi.data(), cols, mode, planes + static_cast<size_t>(v) * cols);
    }
}

void twin_lin_tc4(const int8_t *q, const uint16_t *scales, int rows, int cols, const int32_t *xi, const float *sx,
                  int n_vec, int segs, float *y) {
    const int n_groups = cols / I4T_GROUP_COLS, seg_groups = n_groups / segs;
    for (int m = 0; m < n_vec; ++m) {
        const std::vector<int8_t> digits = digits_of(xi + static_cast<size_t>(m) * cols, cols, PLANES_S4);
        for (int r = 0; r < rows; ++r) {
            float total = 0.f;
            for (int s = 0; s < segs; ++s) {
                float a[4] = {0.f, 0.f, 0.f, 0.f};
                for (int g = s * seg_groups; g < (s + 1) * seg_groups; ++g) {
                    const float scale = half_to_float(scales[static_cast<size_t>(r) * n_groups + g]);
                    const int8_t *weights = q + static_cast<size_t>(r) * cols + I4T_GROUP_COLS * g;
                    for (int t = 0; t < 4; ++t) {
                        const int8_t *even = &digits[static_cast<size_t>(2 * t) * cols + I4T_GROUP_COLS * g];
                        const int32_t d_even = dot(weights, even, I4T_GROUP_COLS);
                        const int32_t d_odd = dot(weights, even + cols, I4T_GROUP_COLS);
                        a[t] = std::fmaf(static_cast<float>(d_even + 16 * d_odd), scale, a[t]);
                    }
                }
                const float v = std::fmaf(65536.f, std::fmaf(256.f, a[3], a[2]), std::fmaf(256.f, a[1], a[0]));
                total = s == 0 ? v : total + v;
            }
            y[static_cast<size_t>(m) * rows + r] = total * sx[m];
        }
    }
}

void twin_lin_tc8(const int8_t *q, const uint16_t *scales, int rows, int cols, const int32_t *xi, const float *sx,
                  int n_vec, int segs, float *y) {
    const int n_groups = cols / I8T_GROUP_COLS, seg_groups = n_groups / segs;
    for (int m = 0; m < n_vec; ++m) {
        const std::vector<int8_t> digits = digits_of(xi + static_cast<size_t>(m) * cols, cols, PLANES_S8);
        for (int r = 0; r < rows; ++r) {
            float total = 0.f;
            for (int s = 0; s < segs; ++s) {
                float a[2] = {0.f, 0.f};
                for (int g = s * seg_groups; g < (s + 1) * seg_groups; ++g) {
                    const float scale = half_to_float(scales[static_cast<size_t>(r) * n_groups + g]);
                    const int8_t *weights = q + static_cast<size_t>(r) * cols + I8T_GROUP_COLS * g;
                    for (int t = 0; t < 2; ++t) {
                        const int8_t *even = &digits[static_cast<size_t>(2 * t) * cols + I8T_GROUP_COLS * g];
                        const int32_t d_even = dot(weights, even, I8T_GROUP_COLS);
                        const int32_t d_odd = dot(weights, even + cols, I8T_GROUP_COLS);
                        a[t] = std::fmaf(static_cast<float>(d_even + 256 * d_odd), scale, a[t]);
                    }
                }
                const float v = std::fmaf(65536.f, a[1], a[0]);
                total = s == 0 ? v : total + v;
            }
            y[static_cast<size_t>(m) * rows + r] = total * sx[m];
        }
    }
}

void twin_lin_f16(const uint16_t *w, int rows, int cols, const float *x, int n_vec, float *y, int segs) {
    const int cs = (cols + segs - 1) / segs;
    for (int m = 0; m < n_vec; ++m)
        for (int r = 0; r < rows; ++r) {
            const uint16_t *weights = w + static_cast<size_t>(r) * cols;
            const float *xm = x + static_cast<size_t>(m) * cols;
            float total = 0.f;
            for (int seg = 0; seg < segs; ++seg) {
                const int start = seg * cs, end = std::min(start + cs, cols);
                float s[32];
                for (int l = 0; l < 32; ++l) {
                    s[l] = 0.f;
                    for (int c = start + l; c < end; c += 32) s[l] = std::fmaf(half_to_float(weights[c]), xm[c], s[l]);
                }
                for (int o = 16; o > 0; o >>= 1) {
                    float next[32];
                    for (int l = 0; l < 32; ++l) next[l] = s[l] + s[l ^ o];
                    std::memcpy(s, next, sizeof s);
                }
                total = seg == 0 ? s[0] : total + s[0];
            }
            y[static_cast<size_t>(m) * rows + r] = total;
        }
}

}  // namespace q4g
