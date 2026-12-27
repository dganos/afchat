// q4_tensor.h: views on encoded tensors and the decode of each encoding to float32.
//
// The engine keeps the large tensors in their file encoding and decodes a row at the moment it is used:
// every weight becomes a float32 number first (exactly the number that convert/q4format.py `dequantize`
// gives), and all arithmetic after that is float32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "q4_file.h"

namespace q4 {

// A tensor seen as n_mat matrices of rows x cols values (format section 4).
struct MatView {
    uint8_t enc = ENC_F32;
    uint64_t n_mat = 0, rows = 0, cols = 0;
    const uint8_t *base = nullptr;   // data of the tensor in the mapped weights file
    uint64_t group = 0;              // i4g and tile encodings: input columns per scale
    uint64_t mat_stride = 0;         // bytes per matrix record (f32 / f16: rows * cols * element size)
    uint64_t scales_bytes = 0;       // i8r / i4g: offset of the values inside a matrix record
    uint64_t row_bytes = 0;          // i8r / i4g / f32 / f16: bytes per row of values
    const TileLayout *tile = nullptr;   // tile encodings (i4t, i8t): the layout of the tile records

    bool valid() const { return base != nullptr; }
    // Row `r` of matrix `mat` as float32. Returns a pointer into the file for f32 and `scratch` (cols floats,
    // filled) for the other encodings.
    const float *row(uint64_t mat, uint64_t r, float *scratch) const;
};

// Builds the view of a tensor of the weights file and checks that the sizes in the table fit its shape.
bool make_view(const File &file, const TensorEntry &e, MatView &view, std::string &err);

// Decodes the whole tensor (all matrices, row-major).
void decode_all(const MatView &v, std::vector<float> &out);

// binary16 -> binary32, exact.
float half_to_float(uint16_t h);

// Decodes `n` values of one encoding from `src` (f32: 4 n bytes, f16: 2 n bytes). Used by row tables.
void decode_f16(const uint8_t *src, size_t n, float *out);

// Sum of a[i] * b[i] in float32 with a fixed association: 8 running sums over i mod 8, combined as
// ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)), then the remaining n mod 8 products added in order.
float dot(const float *a, const float *b, size_t n);

// The linear map of the model: y[b][r] = dot(W[mat][r], x[b]) for b < B and r < W.rows.
//   x: B rows of W.cols floats, row b at x + b * x_stride
//   y: B rows of W.rows floats, row b at y + b * y_stride
void linear(const MatView &W, uint64_t mat, int B, const float *x, size_t x_stride, float *y, size_t y_stride);

}  // namespace q4
