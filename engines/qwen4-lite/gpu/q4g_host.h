// q4g_host.h: the host entry points of the digit planes and of single linear maps, and the constants that the
// kernels, the scalar twins (q4g_twin.h) and their callers share. Plain C++: any translation unit may include
// it. The nodes of a decoding step and their launches are in q4g_nodes.h.
//
// Every pointer argument of an entry point is DEVICE memory (q4g_rt.h: q4g_dev_alloc). An entry point checks its
// arguments, launches one kernel and returns nullptr; when an argument is not valid it launches nothing and
// returns a text that says what is wrong. On the device a launch is asynchronous (stream q4g_cuda_stream).
//
// Arithmetic: every entry point gives, bit for bit, the float32 results of its twin in q4g_twin.h as long as
// these are finite (a NaN result is a NaN on both sides, with unspecified payload bits).
#pragma once

#include <cstddef>
#include <cstdint>

namespace q4g {

constexpr int MAX_VEC = 8;           // activation vectors per matrix of a launch; positions of a block of a step
constexpr int MAX_BLOCK_WARPS = 8;   // warps per thread block that work on a tiled matrix

// ---- activation digit planes -------------------------------------------------------------------------------
//
// An activation vector x (float32, `cols` values) becomes 32-bit integers xi and one scale sx, x[j] ~ xi[j] * sx:
//   amax = the float32 with the bit pattern max over j of (bits(x[j]) & 0x7fffffff), compared as unsigned
//          integers. For finite x this is max |x[j]|; one NaN or infinity in x makes amax not finite.
//   The vector counts as EMPTY when amax is 0, amax is not finite, or XI_SCALE / amax is not finite (amax below
//   about 5.9e-30; this includes every vector whose largest magnitude is a denormal number). Then sx = 0 and
//   every xi[j] = 0: the kernels compute an output of exactly 0 for an empty vector.
//   Otherwise  inv = XI_SCALE / amax,  xi[j] = round_to_nearest_even(x[j] * inv),  sx = amax / XI_SCALE
//   (float32 division and multiplication). |xi[j]| <= 2000000128, which both digit forms below can hold.
//
// xi is stored as signed digits, one "plane" of 32-bit words per digit position p:
//   PLANES_S4: 8 digits of base 16. With u = (uint32(xi) + 0x88888888) xor 0x88888888, digit p is nibble p of u
//              as a two's complement number in [-8, 7]; xi = sum of digit_p * 16^p.
//              Word w of plane p (w < cols / 8): nibble e is digit p of x[8w + e].       cols % 8 == 0
//   PLANES_S8: 4 digits of base 256. With u = (uint32(xi) + 0x80808080) xor 0x80808080, digit p is byte p of u
//              as a two's complement number in [-128, 127]; xi = sum of digit_p * 256^p.
//              Word w of plane p (w < cols / 4): byte e is digit p of x[4w + e].         cols % 4 == 0
// In both modes the planes of one vector are `cols` words: plane p starts at word p * (cols / 8) or p * (cols / 4).
constexpr int PLANES_S4 = 0;
constexpr int PLANES_S8 = 1;
constexpr float XI_SCALE = 2.0e9f;

// x [n_vec][cols] -> planes [n_vec][cols] words, sx [n_vec]. One thread block per vector; block_threads is a
// multiple of 32 in 32..1024 and does not change the result.
const char *digit_planes(const float *x, int n_vec, int cols, int mode, uint32_t *planes, float *sx,
                         int block_threads);
int default_planes_block_threads(int cols, int mode);

// ---- linear maps -------------------------------------------------------------------------------------------
//
// Each of lin_tc4, lin_tc8 and lin_f16 is one launch of the linear node (q4g_nodes.h) with one matrix.
// lin_tc4 and lin_tc8 work on tiles of 16 rows (q4g_tiles.h). A warp computes one column segment of one tile; a
// thread block holds tiles_per_block tiles x segs segments, at most MAX_BLOCK_WARPS warps.
//   segs             a power of two that divides n_groups, the number of scale groups (128 columns) of a row.
//                    Segment s holds the groups s * n_groups / segs .. of a row.
//                    The result depends on segs (it sets the order of the float32 sums), not on tiles_per_block.
struct WorkSplit {
    int segs;
    int tiles_per_block;
};
// The default for a matrix of n_tiles tiles and n_groups scale groups per row: the largest segs <= 8 that
// divides n_groups and keeps n_tiles * segs <= 512 warps; then as many tiles per block as give at least 16
// blocks, within MAX_BLOCK_WARPS. Both stay run-time parameters: the best values are measured on the device.
WorkSplit default_split(int n_tiles, int n_groups);

// y[m][r] = sx[m] * sum over c of q[r][c] * scale[r][c / 128] * xi[m][c]       (twin_lin_tc4 gives the exact order)
//   tiles   i4t data of a rows x cols matrix (q4g_tiles.h), address a multiple of 16
//   planes  [n_vec][cols] words made with PLANES_S4;  sx [n_vec];  y [n_vec][rows];  1 <= n_vec <= MAX_VEC
const char *lin_tc4(const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx, int n_vec,
                    float *y, WorkSplit split);

// y[m][r] = sx[m] * sum over c of q[r][c] * scale[r][c / 128] * xi[m][c]       (twin_lin_tc8 gives the exact order)
//   tiles   i8t data of a rows x cols matrix (q4g_tiles.h), address a multiple of 16
//   planes  [n_vec][cols] words made with PLANES_S8;  sx [n_vec];  y [n_vec][rows];  1 <= n_vec <= MAX_VEC
const char *lin_tc8(const uint8_t *tiles, int rows, int cols, const uint32_t *planes, const float *sx, int n_vec,
                    float *y, WorkSplit split);

// y[m][r] = sum over c of float32(w[r][c]) * x[m][c]                           (twin_lin_f16 gives the exact order)
//   w  [rows][cols] binary16 bit patterns, row-major;  x [n_vec][cols];  y [n_vec][rows];  any rows, cols, n_vec >= 1
//   segs (1..MAX_BLOCK_WARPS): the columns of a row in segs segments, one warp per (row, vector, segment); the result depends
//   on segs (the order of the sums). warps_per_block, a multiple of segs in 1..MAX_BLOCK_WARPS, does not change the result.
const char *lin_f16(const uint16_t *w, int rows, int cols, const float *x, int n_vec, float *y, int warps_per_block,
                    int segs = 1);

}  // namespace q4g
