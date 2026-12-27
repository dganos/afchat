// q4g_twin.h: the scalar twins of the kernels. A twin is a plain loop that states, operation by operation, the
// float32 arithmetic of a kernel; the kernel (on the device or on the emulator) must give the same bits.
// The twins of the linear maps take the matrix as plain arrays, not as tiles, and the integer activations, not
// the digit planes: a kernel that agrees with its twin has also read the tiles and the planes the right way.
// Build with -ffp-contract=off. For tests and reference runs: nothing here is fast.
#pragma once

#include <cstdint>

namespace q4g {

float half_to_float(uint16_t bits);   // binary16 -> binary32, exact
uint16_t float_to_half(float v);      // binary32 -> binary16, to nearest, ties to even (as __float2half)

// ---- digit planes (definitions: q4g_host.h) ----------------------------------------------------------------

// One vector x[cols] -> xi[cols] and its scale.
void twin_quantize(const float *x, int cols, int32_t *xi, float *sx);
// Digit p of xi: p = 0..7 for PLANES_S4, p = 0..3 for PLANES_S8.
int twin_digit(int32_t xi, int mode, int p);
// The planes of one vector: `cols` words.
void twin_planes(const int32_t *xi, int cols, int mode, uint32_t *planes);
// The integers of one vector from its planes: the inverse of twin_planes.
void twin_unplanes(const uint32_t *planes, int cols, int mode, int32_t *xi);
// The twin of the entry point digit_planes: x [n_vec][cols] -> planes [n_vec][cols] words, sx [n_vec].
void twin_digit_planes(const float *x, int n_vec, int cols, int mode, uint32_t *planes, float *sx);

// ---- linear maps (arithmetic: q4g_linear.cuh) --------------------------------------------------------------
//   q       [rows][cols] integer weights, row-major
//   scales  [rows][cols / 128] binary16 bit patterns
//   xi, sx  [n_vec][cols] and [n_vec] from twin_quantize
//   segs    as WorkSplit::segs
//   y       [n_vec][rows]
void twin_lin_tc4(const int8_t *q, const uint16_t *scales, int rows, int cols, const int32_t *xi, const float *sx,
                  int n_vec, int segs, float *y);
void twin_lin_tc8(const int8_t *q, const uint16_t *scales, int rows, int cols, const int32_t *xi, const float *sx,
                  int n_vec, int segs, float *y);
//   w [rows][cols] binary16 bit patterns, x [n_vec][cols], y [n_vec][rows]; segs: the column segments of a row
void twin_lin_f16(const uint16_t *w, int rows, int cols, const float *x, int n_vec, float *y, int segs = 1);

}  // namespace q4g
