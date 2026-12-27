// q4g_tiles.h: the two storage layouts ("tiles") that give integer weight matrices to the tensor-core kernels
// without any work per weight, and the functions that build and read them. tools/q4g_tiles.py is the numpy twin.
//
// A tile is 16 consecutive rows of the matrix: tile T holds rows 16T .. 16T + 15. The matrix gets zero rows
// (weights 0, scales 0) up to a multiple of 16 rows. All multi-byte values are little-endian.
// A lane of a warp is `lane` = 0..31, with gid = lane >> 2 and t = lane & 3. The data of a matrix must start at
// an address that is a multiple of 16: the kernels load 16-byte entries with one instruction.
//
// `i4t`: signed 4-bit weights q in [-8, 7], one binary16 scale per (row, group of 128 columns);
//        value = q * scale. cols must be a multiple of 128; n_groups = cols / 128.
//   The data is n_tiles * n_groups records of 1056 bytes; the record of (tile T, group g) is record
//   T * n_groups + g:
//     [0, 32)      16 scales; the 4 bytes at 4 gid are {scale(row 16T + gid, g), scale(row 16T + gid + 8, g)}
//     [32, 544)    block 0: columns 128g .. 128g + 63
//     [544, 1056)  block 1: columns 128g + 64 .. 128g + 127
//   A block is 32 entries of 16 bytes; entry `lane` holds the four A registers of that lane for the operation
//   q4g_mma_s4_k64 (q4g_rt.h), register 0 first. With c0 = the first column of the block:
//     register 0: row 16T + gid,     columns c0 + 8t .. c0 + 8t + 7
//     register 1: row 16T + gid + 8, columns c0 + 8t .. c0 + 8t + 7
//     register 2: row 16T + gid,     columns c0 + 32 + 8t .. c0 + 32 + 8t + 7
//     register 3: row 16T + gid + 8, columns c0 + 32 + 8t .. c0 + 32 + 8t + 7
//   Column c0 + .. + e of a register is its bits [4e, 4e + 3], a two's complement nibble.
//
// `i8t`: signed 8-bit weights q in [-127, 127], one binary16 scale per (row, group of 128 columns);
//        value = q * scale. cols must be a multiple of 128; n_groups = cols / 128.
//   The data is n_tiles * n_groups records of 2080 bytes; the record of (tile T, group g) is record
//   T * n_groups + g:
//     [0, 32)                      16 scales, in the order of an i4t record
//     [32 + 512 b, 544 + 512 b)    block b = 0 .. 3: columns 128g + 32b .. 128g + 32b + 31
//   A block is 32 entries of 16 bytes; entry `lane` holds the four A registers of that lane for the operation
//   q4g_mma_s8_k32, register 0 first. With c0 = the first column of the block:
//     register 0: row 16T + gid,     columns c0 + 4t .. c0 + 4t + 3
//     register 1: row 16T + gid + 8, columns c0 + 4t .. c0 + 4t + 3
//     register 2: row 16T + gid,     columns c0 + 16 + 4t .. c0 + 16 + 4t + 3
//     register 3: row 16T + gid + 8, columns c0 + 16 + 4t .. c0 + 16 + 4t + 3
//   Column c0 + .. + e of a register is its byte e.
#pragma once

#include <cstddef>
#include <cstdint>

namespace q4g {

constexpr int TILE_ROWS = 16;
constexpr int BLOCK_BYTES = 512;         // one block of either layout: 32 lanes x 16 bytes

constexpr int I4T_GROUP_COLS = 128;
constexpr int I4T_SCALE_BYTES = 32;
constexpr int I4T_RECORD_BYTES = I4T_SCALE_BYTES + 2 * BLOCK_BYTES;   // 1056

constexpr int I8T_GROUP_COLS = 128;
constexpr int I8T_BLOCK_COLS = 32;
constexpr int I8T_SCALE_BYTES = 32;
constexpr int I8T_RECORD_BYTES = I8T_SCALE_BYTES + 4 * BLOCK_BYTES;   // 2080

inline int tile_count(int rows) { return (rows + TILE_ROWS - 1) / TILE_ROWS; }

// Size of the data of a matrix in bytes; 0 when the layout cannot hold the shape.
size_t i4t_bytes(int rows, int cols);
size_t i8t_bytes(int rows, int cols);

// Every function returns nullptr when it has done its work, or a text that says why it has not (then the
// output is not valid).
//   q        [rows][cols] weights, row-major; pack_* refuses a weight outside the range of the layout
//   scales   [rows][cols / 128] binary16 bit patterns
//   data     i4t_bytes(rows, cols) or i8t_bytes(rows, cols) bytes
// unpack_* gives back exactly what pack_* got (the zero rows of the last tile are left out).
const char *pack_i4t(const int8_t *q, const uint16_t *scales, int rows, int cols, uint8_t *data);
const char *unpack_i4t(const uint8_t *data, int rows, int cols, int8_t *q, uint16_t *scales);
const char *pack_i8t(const int8_t *q, const uint16_t *scales, int rows, int cols, uint8_t *data);
const char *unpack_i8t(const uint8_t *data, int rows, int cols, int8_t *q, uint16_t *scales);

}  // namespace q4g
