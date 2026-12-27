// q4_tensor.cpp: decode of the tensor encodings (specification: convert/q4format.py, section 4) and the
// float32 dot product / linear map that every weight of the model goes through.
#include "q4_tensor.h"

#include <cstring>

namespace q4 {

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {                       // subnormal half: normalize the mantissa
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            man &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void decode_f16(const uint8_t *src, size_t n, float *out) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + 2 * i, 2);
        out[i] = half_to_float(h);
    }
}

// a * b, or false when the product does not fit 64 bits.
static bool mul(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

bool make_view(const File &file, const TensorEntry &e, MatView &v, std::string &err) {
    v = MatView();
    v.enc = e.encoding;
    if (e.dims.size() == 1) {
        v.n_mat = 1, v.rows = 1, v.cols = e.dims[0];
    } else if (e.dims.size() == 2) {
        v.n_mat = 1, v.rows = e.dims[0], v.cols = e.dims[1];
    } else if (e.dims.size() == 3) {
        v.n_mat = e.dims[0], v.rows = e.dims[1], v.cols = e.dims[2];
    } else {
        err = e.name + ": unsupported number of dimensions";
        return false;
    }
    // The tensor table of a damaged file can hold any numbers. Every size is checked, without overflow, against
    // the number of bytes that the file really has for this tensor (File::open checked that byte range).
    const uint64_t limit = uint64_t(1) << 40;
    uint64_t values_bytes = 0, scales_need = 0;                  // of one matrix
    bool ok = v.n_mat > 0 && v.rows > 0 && v.cols > 0 && v.cols <= limit;
    switch (e.encoding) {
    case ENC_F32:
    case ENC_F16:
        v.row_bytes = v.cols * (e.encoding == ENC_F32 ? 4 : 2);
        ok = ok && mul(v.rows, v.row_bytes, values_bytes);
        v.mat_stride = values_bytes;
        break;
    case ENC_I8R:
        v.mat_stride = e.params[1], v.scales_bytes = e.params[2], v.row_bytes = e.params[3];
        ok = ok && e.dims.size() >= 2 && v.row_bytes == v.cols && mul(v.rows, v.row_bytes, values_bytes) &&
             mul(v.rows, 4, scales_need);
        break;
    case ENC_I4G:
        v.group = e.params[0], v.mat_stride = e.params[1], v.scales_bytes = e.params[2], v.row_bytes = e.params[3];
        ok = ok && e.dims.size() >= 2 && v.group > 0 && v.group <= limit && v.row_bytes == (v.cols + 1) / 2 &&
             mul(v.rows, v.row_bytes, values_bytes) && mul(v.rows, ((v.cols + v.group - 1) / v.group) * 2, scales_need);
        break;
    default:
        v.tile = tile_layout(e.encoding);
        if (!v.tile) {
            err = e.name + ": encoding " + std::string(encoding_name(e.encoding) ? encoding_name(e.encoding) : "?") +
                  " (id " + std::to_string(e.encoding) + ") is not valid in the weights file";
            return false;
        }
        {   // n_mat records of mat_stride bytes; a record is ceil(rows / 16) * (cols / 128) tile records
            uint64_t records = 0;
            v.group = e.params[0], v.mat_stride = e.params[1];
            ok = ok && e.dims.size() >= 2 && v.group == TileLayout::kGroup && e.params[2] == 0 && e.params[3] == 0 &&
                 v.cols % TileLayout::kGroup == 0 && v.rows <= limit &&
                 mul((v.rows + TileLayout::kRows - 1) / TileLayout::kRows, v.cols / TileLayout::kGroup, records) &&
                 mul(records, v.tile->record_bytes(), values_bytes) && values_bytes <= limit &&
                 v.mat_stride == (values_bytes + 63) / 64 * 64;
        }
        break;
    }
    ok = ok && v.mat_stride > 0 && scales_need <= v.scales_bytes && v.scales_bytes <= v.mat_stride &&
         values_bytes <= v.mat_stride - v.scales_bytes && e.data_bytes % v.mat_stride == 0 &&
         e.data_bytes / v.mat_stride == v.n_mat;
    if (!ok) {
        err = e.name + ": the sizes in the tensor table do not fit the shape";
        return false;
    }
    v.base = file.data(e);
    if (!v.base) {
        err = e.name + ": the weights file is not mapped";
        return false;
    }
    return true;
}

const float *MatView::row(uint64_t mat, uint64_t r, float *scratch) const {
    const uint8_t *rec = base + mat * mat_stride;
    switch (enc) {
    case ENC_F32:
        return reinterpret_cast<const float *>(rec + r * row_bytes);   // 4096-aligned data, 4-byte steps
    case ENC_F16:
        decode_f16(rec + r * row_bytes, cols, scratch);
        return scratch;
    case ENC_I8R: {
        float scale;
        std::memcpy(&scale, rec + r * 4, 4);
        const int8_t *q = reinterpret_cast<const int8_t *>(rec + scales_bytes + r * row_bytes);
        for (uint64_t c = 0; c < cols; ++c) scratch[c] = static_cast<float>(q[c]) * scale;
        return scratch;
    }
    case ENC_I4G: {
        const uint64_t n_groups = (cols + group - 1) / group;
        const uint8_t *sc = rec + r * n_groups * 2;
        const uint8_t *q = rec + scales_bytes + r * row_bytes;
        for (uint64_t g = 0; g < n_groups; ++g) {
            uint16_t h;
            std::memcpy(&h, sc + 2 * g, 2);
            const float scale = half_to_float(h);
            float lut[16];                               // value of each 4-bit two's complement code
            for (int code = 0; code < 16; ++code) lut[code] = static_cast<float>(code < 8 ? code : code - 16) * scale;
            const uint64_t c0 = g * group;
            const uint64_t c1 = c0 + group < cols ? c0 + group : cols;
            for (uint64_t c = c0; c < c1; ++c) scratch[c] = lut[(q[c >> 1] >> ((c & 1) * 4)) & 0xF];
        }
        return scratch;
    }
    default:
        break;
    }
    if (!tile) return nullptr;
    // Tile encodings (format section 4.5). Row r is row i = r % 16 of tile r / 16; with gid = i & 7 and
    // h = i >> 3 its scale is in slot 2 * gid + h of each record of the tile, and its codes are in the registers
    // 2k + h (k = 0, 1) of the entries 4 * gid + t (t = 0 .. 3) of every block: reg_cols codes from column
    // block_cols * b + 4 * reg_cols * k + reg_cols * t of the group.
    const uint32_t record_bytes = tile->record_bytes(), reg_cols = tile->reg_cols(), block_cols = tile->block_cols();
    const uint32_t n_blocks = tile->n_blocks();
    const uint64_t n_groups = cols / TileLayout::kGroup;
    const uint32_t i = static_cast<uint32_t>(r % TileLayout::kRows), gid = i & 7, h = i >> 3;
    const uint8_t *records = rec + (r / TileLayout::kRows) * n_groups * record_bytes;
    for (uint64_t g = 0; g < n_groups; ++g) {
        const uint8_t *record = records + g * record_bytes;
        uint16_t half;
        std::memcpy(&half, record + 2 * (2 * gid + h), 2);
        const float scale = half_to_float(half);
        float *out = scratch + g * TileLayout::kGroup;
        // decode(reg, dst): the reg_cols codes of one register to float32.
        const auto each_register = [&](const auto &decode) {
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const uint8_t *block = record + TileLayout::kScaleBytes + TileLayout::kBlockBytes * b;
                for (uint32_t t = 0; t < 4; ++t)
                    for (uint32_t k = 0; k < 2; ++k)
                        decode(block + 16 * (4 * gid + t) + 4 * (2 * k + h),
                               out + block_cols * b + 4 * reg_cols * k + reg_cols * t);
            }
        };
        if (tile->bits == 4) {                           // the same expression as i4g: bit-identical values
            float lut[16];                               // value of each 4-bit two's complement code
            for (int code = 0; code < 16; ++code) lut[code] = static_cast<float>(code < 8 ? code : code - 16) * scale;
            each_register([&](const uint8_t *reg, float *dst) {
                for (uint32_t e = 0; e < reg_cols; ++e) dst[e] = lut[(reg[e >> 1] >> ((e & 1) * 4)) & 0xF];
            });
        } else {                                         // 8 bits: one int8 per code
            each_register([&](const uint8_t *reg, float *dst) {
                for (uint32_t e = 0; e < reg_cols; ++e) dst[e] = static_cast<float>(static_cast<int8_t>(reg[e])) * scale;
            });
        }
    }
    return scratch;
}

void decode_all(const MatView &v, std::vector<float> &out) {
    out.resize(static_cast<size_t>(v.n_mat * v.rows * v.cols));
    std::vector<float> scratch(static_cast<size_t>(v.cols));
    size_t pos = 0;
    for (uint64_t m = 0; m < v.n_mat; ++m) {
        for (uint64_t r = 0; r < v.rows; ++r) {
            const float *row = v.row(m, r, scratch.data());
            std::memcpy(out.data() + pos, row, static_cast<size_t>(v.cols) * sizeof(float));
            pos += static_cast<size_t>(v.cols);
        }
    }
}

float dot(const float *a, const float *b, size_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void linear(const MatView &W, uint64_t mat, int B, const float *x, size_t x_stride, float *y, size_t y_stride) {
    static thread_local std::vector<float> scratch;
    if (scratch.size() < W.cols) scratch.resize(static_cast<size_t>(W.cols));
    const size_t cols = static_cast<size_t>(W.cols);
    for (uint64_t r = 0; r < W.rows; ++r) {
        const float *row = W.row(mat, r, scratch.data());   // the row is decoded once for the whole block
        for (int b = 0; b < B; ++b) y[b * y_stride + r] = dot(row, x + b * x_stride, cols);
    }
}

}  // namespace q4
