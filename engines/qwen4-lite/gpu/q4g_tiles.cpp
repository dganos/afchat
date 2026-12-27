// q4g_tiles.cpp: pack and unpack of the layouts of q4g_tiles.h, written as loops over the definition.
#include "q4g_tiles.h"

#include <cstring>

namespace q4g {
namespace {

// Register r of a lane holds `n` columns of one row of the tile (n = 8 for i4t, 4 for i8t):
// row reg_row(lane, r) of the tile, starting reg_col(lane, r, n) columns after the first column of the block.
inline int reg_row(int lane, int r) { return (lane >> 2) + 8 * (r & 1); }
inline int reg_col(int lane, int r, int n) { return 4 * n * (r >> 1) + n * (lane & 3); }

// Scale slot i of a record (i = 0..15) belongs to this row of the tile: slots 2 gid and 2 gid + 1 are the rows
// gid and gid + 8.
inline int slot_row(int i) { return (i >> 1) + 8 * (i & 1); }

inline void put16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}
inline uint16_t get16(const uint8_t *p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

// The 16 scale slots at the start of the record `rec` of (tile T, group g), both layouts. The slots of the
// rows past the matrix are not touched.
void put_scales(uint8_t *rec, const uint16_t *scales, int T, int g, int rows, int n_groups) {
    for (int i = 0; i < TILE_ROWS; ++i) {
        const int row = TILE_ROWS * T + slot_row(i);
        if (row < rows) put16(rec + 2 * i, scales[static_cast<size_t>(row) * n_groups + g]);
    }
}
void get_scales(const uint8_t *rec, uint16_t *scales, int T, int g, int rows, int n_groups) {
    for (int i = 0; i < TILE_ROWS; ++i) {
        const int row = TILE_ROWS * T + slot_row(i);
        if (row < rows) scales[static_cast<size_t>(row) * n_groups + g] = get16(rec + 2 * i);
    }
}

inline uint8_t nibble(int8_t q) { return static_cast<uint8_t>(q & 0xF); }
inline int8_t from_nibble(int v) { return static_cast<int8_t>(((v & 0xF) ^ 8) - 8); }

const char *const kI4tShape = "i4t: rows must be positive and cols a positive multiple of 128";
const char *const kI8tShape = "i8t: rows must be positive and cols a positive multiple of 128";

}  // namespace

size_t i4t_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % I4T_GROUP_COLS != 0) return 0;
    return static_cast<size_t>(tile_count(rows)) * (cols / I4T_GROUP_COLS) * I4T_RECORD_BYTES;
}

size_t i8t_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % I8T_GROUP_COLS != 0) return 0;
    return static_cast<size_t>(tile_count(rows)) * (cols / I8T_GROUP_COLS) * I8T_RECORD_BYTES;
}

const char *pack_i4t(const int8_t *q, const uint16_t *scales, int rows, int cols, uint8_t *data) {
    const size_t bytes = i4t_bytes(rows, cols);
    if (bytes == 0) return kI4tShape;
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i)
        if (q[i] < -8 || q[i] > 7) return "i4t: a weight is outside [-8, 7]";
    const int n_groups = cols / I4T_GROUP_COLS;
    std::memset(data, 0, bytes);   // the zero rows of the last tile stay as they are
    for (int T = 0; T < tile_count(rows); ++T)
        for (int g = 0; g < n_groups; ++g) {
            uint8_t *rec = data + (static_cast<size_t>(T) * n_groups + g) * I4T_RECORD_BYTES;
            put_scales(rec, scales, T, g, rows, n_groups);
            for (int b = 0; b < 2; ++b)
                for (int lane = 0; lane < 32; ++lane)
                    for (int r = 0; r < 4; ++r) {
                        const int row = TILE_ROWS * T + reg_row(lane, r);
                        if (row >= rows) continue;
                        const int8_t *src = q + static_cast<size_t>(row) * cols + I4T_GROUP_COLS * g + 64 * b + reg_col(lane, r, 8);
                        uint8_t *dst = rec + I4T_SCALE_BYTES + BLOCK_BYTES * b + 16 * lane + 4 * r;
                        for (int k = 0; k < 4; ++k)   // byte k of the register: elements 2k (low nibble) and 2k + 1
                            dst[k] = static_cast<uint8_t>(nibble(src[2 * k]) | (nibble(src[2 * k + 1]) << 4));
                    }
        }
    return nullptr;
}

const char *unpack_i4t(const uint8_t *data, int rows, int cols, int8_t *q, uint16_t *scales) {
    if (i4t_bytes(rows, cols) == 0) return kI4tShape;
    const int n_groups = cols / I4T_GROUP_COLS;
    for (int T = 0; T < tile_count(rows); ++T)
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t *rec = data + (static_cast<size_t>(T) * n_groups + g) * I4T_RECORD_BYTES;
            get_scales(rec, scales, T, g, rows, n_groups);
            for (int b = 0; b < 2; ++b)
                for (int lane = 0; lane < 32; ++lane)
                    for (int r = 0; r < 4; ++r) {
                        const int row = TILE_ROWS * T + reg_row(lane, r);
                        if (row >= rows) continue;
                        const uint8_t *src = rec + I4T_SCALE_BYTES + BLOCK_BYTES * b + 16 * lane + 4 * r;
                        int8_t *dst = q + static_cast<size_t>(row) * cols + I4T_GROUP_COLS * g + 64 * b + reg_col(lane, r, 8);
                        for (int k = 0; k < 4; ++k) {
                            dst[2 * k] = from_nibble(src[k]);
                            dst[2 * k + 1] = from_nibble(src[k] >> 4);
                        }
                    }
        }
    return nullptr;
}

const char *pack_i8t(const int8_t *q, const uint16_t *scales, int rows, int cols, uint8_t *data) {
    const size_t bytes = i8t_bytes(rows, cols);
    if (bytes == 0) return kI8tShape;
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i)
        if (q[i] == -128) return "i8t: a weight is outside [-127, 127]";
    const int n_groups = cols / I8T_GROUP_COLS;
    std::memset(data, 0, bytes);   // the zero rows of the last tile stay as they are
    for (int T = 0; T < tile_count(rows); ++T)
        for (int g = 0; g < n_groups; ++g) {
            uint8_t *rec = data + (static_cast<size_t>(T) * n_groups + g) * I8T_RECORD_BYTES;
            put_scales(rec, scales, T, g, rows, n_groups);
            for (int b = 0; b < 4; ++b)
                for (int lane = 0; lane < 32; ++lane)
                    for (int r = 0; r < 4; ++r) {
                        const int row = TILE_ROWS * T + reg_row(lane, r);
                        if (row >= rows) continue;
                        const int col = I8T_GROUP_COLS * g + I8T_BLOCK_COLS * b + reg_col(lane, r, 4);
                        std::memcpy(rec + I8T_SCALE_BYTES + BLOCK_BYTES * b + 16 * lane + 4 * r,
                                    q + static_cast<size_t>(row) * cols + col, 4);
                    }
        }
    return nullptr;
}

const char *unpack_i8t(const uint8_t *data, int rows, int cols, int8_t *q, uint16_t *scales) {
    if (i8t_bytes(rows, cols) == 0) return kI8tShape;
    const int n_groups = cols / I8T_GROUP_COLS;
    for (int T = 0; T < tile_count(rows); ++T)
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t *rec = data + (static_cast<size_t>(T) * n_groups + g) * I8T_RECORD_BYTES;
            get_scales(rec, scales, T, g, rows, n_groups);
            for (int b = 0; b < 4; ++b)
                for (int lane = 0; lane < 32; ++lane)
                    for (int r = 0; r < 4; ++r) {
                        const int row = TILE_ROWS * T + reg_row(lane, r);
                        if (row >= rows) continue;
                        const int col = I8T_GROUP_COLS * g + I8T_BLOCK_COLS * b + reg_col(lane, r, 4);
                        std::memcpy(q + static_cast<size_t>(row) * cols + col,
                                    rec + I8T_SCALE_BYTES + BLOCK_BYTES * b + 16 * lane + 4 * r, 4);
                    }
        }
    return nullptr;
}

}  // namespace q4g
