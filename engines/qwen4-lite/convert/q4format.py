"""The file format of the qwen4-lite engine ("Q4 container", version 1).

This docstring is the specification of the format. `core/q4_file.cpp` and `core/q4_tensor.cpp` read it,
`Q4PairWriter` in this module writes it, `Q4File` in this module reads it back (for the tests and tools).

A converted model is TWO files that belong together:

  * the weights file (`.q4w`, file_kind 1): the hyper-parameters and every tensor that stays in memory;
  * the row-table file (`.q4t`, file_kind 2): tensors that are only read by row, on demand, with `pread`
    (the token-embedding table and the n-gram tables). The engine never loads this file whole.

Both files use the same container. All integers are little-endian. Offsets are absolute byte offsets in the file.

1. File header (128 bytes at offset 0)
--------------------------------------
    offset  type      field
    0       char[8]   magic = "Q4ENGINE"
    8       u32       version = 1 (see 7)
    12      u32       file_kind: 1 = weights file, 2 = row-table file
    16      u64       pair_id: the same value in both files of one conversion (see 5)
    24      u64       kv_offset (= 128)
    32      u64       kv_bytes
    40      u32       kv_count
    44      u32       tensor_count
    48      u64       table_offset: offset of the tensor table (= kv_offset + kv_bytes)
    56      u64       table_bytes
    64      u64       data_offset: offset of the first tensor's data, a multiple of 4096
    72      u64       file_bytes: total size of the file, a multiple of 4096
    80      u8[48]    reserved, zero

2. Key-value block (hyper-parameters): kv_count records, packed, in the order written
---------------------------------------------------------------------------------------
    u16       key_len
    char[]    key (ASCII, key_len bytes, no terminator)
    u8        type: 1 = i64 scalar, 2 = f64 scalar, 3 = i64 array, 4 = f32 array, 5 = string (UTF-8 bytes)
    u32       count: number of elements (1 for a scalar, the byte length for a string)
    payload   count * 8 bytes (types 1, 2, 3), count * 4 bytes (type 4), count bytes (type 5)

The row-table file has an empty key-value block. The keys of the weights file are listed in `q4convert.py`
(`build_kv`); the engine fails to load when a key that it needs is missing and ignores keys that it does not know.

3. Tensor table: tensor_count records, packed, in file order of the data
------------------------------------------------------------------------
    u16       name_len
    char[]    name (ASCII)
    u8        encoding: 0 = f32, 1 = f16, 2 = i8r, 3 = i4g, 4 = i8row, 5 = i4t, 6 = i8t
    u8        n_dims (1, 2 or 3)
    u16       reserved, zero
    u32       crc32: CRC-32 (zlib) of the data_bytes bytes at data_offset
    u64[]     dims (n_dims values)
    u64       data_offset: a multiple of 4096
    u64       data_bytes: length of the data without the padding to the next tensor
    u64[4]    params: encoding parameters, see 4

The space between the end of one tensor's data and the next data_offset (and up to file_bytes) is zero.
The alignment to 4096 lets a later loader read a tensor with O_DIRECT straight into page-aligned (pinned) memory.
A reader that finds an encoding id that it does not know refuses the file, with a message that names the tensor
and the id (see 7).

4. Encodings
------------
A tensor is seen as `n_mat` matrices of `rows` x `cols` values:
    1-D [n]        -> n_mat = 1, rows = 1, cols = n
    2-D [r, c]     -> n_mat = 1, rows = r, cols = c
    3-D [m, r, c]  -> n_mat = m, rows = r, cols = c    (expert banks: m = expert, r = output, c = input)
`align64(x)` rounds x up to a multiple of 64. Every decoded value is an IEEE-754 binary32 number; the engine
computes with exactly these numbers.

4.0 `f32` (0): prod(dims) * 4 bytes, IEEE-754 binary32, row-major. params = [0, 0, 0, 0].

4.1 `f16` (1): prod(dims) * 2 bytes, IEEE-754 binary16, row-major. params = [0, 0, 0, 0].
    value = the binary16 number widened to binary32 (exact).

4.2 `i8r` (2): signed 8 bit, symmetric, one binary32 scale per output row.
    params = [0, mat_stride, scales_bytes, row_bytes]. The data is n_mat matrix records of mat_stride bytes;
    the record of matrix m starts at data_offset + m * mat_stride:
        [0, rows * 4)                        scales: rows binary32 values (scale of row r at index r)
        zero padding up to scales_bytes      scales_bytes = align64(rows * 4)
        [scales_bytes, + rows * row_bytes)   values: int8, row-major, row_bytes = cols
        zero padding up to mat_stride        mat_stride = align64(scales_bytes + rows * row_bytes)
    value[m][r][c] = float32(q) * scale[m][r]    (one binary32 multiplication, round to nearest even)
    The encoder writes q in [-127, 127]. A decoder must decode -128 as -128 * scale.

4.3 `i4g` (3): signed 4 bit, symmetric, one binary16 scale per (output row, group of G consecutive input columns).
    params = [G, mat_stride, scales_bytes, row_bytes]. n_groups = ceil(cols / G); the last group of a row is
    shorter when cols is not a multiple of G. The data is n_mat matrix records of mat_stride bytes, so that the
    matrix of one expert is one contiguous byte range and the engine can read 8 experts without touching the others:
        [0, rows * n_groups * 2)             scales: binary16, scale of (row r, group g) at index r * n_groups + g
        zero padding up to scales_bytes      scales_bytes = align64(rows * n_groups * 2)
        [scales_bytes, + rows * row_bytes)   values: row_bytes = ceil(cols / 2) bytes per row, row-major.
                                             In a row, value c is in byte c // 2: the low nibble (bits 0..3) when
                                             c is even, the high nibble (bits 4..7) when c is odd. A nibble is a
                                             4-bit two's complement number. An unused last high nibble is zero.
        zero padding up to mat_stride        mat_stride = align64(scales_bytes + rows * row_bytes)
    value[m][r][c] = float32(q) * float32(scale[m][r][c // G])    (exact: no rounding happens)
    The encoder writes q in [-7, 7] (the code -8 is never written). A decoder must decode -8 as -8 * scale.

4.4 `i8row` (4): row records for row tables, signed 8 bit, the scale is stored inside each row record.
    Only for 2-D tensors [n_rows, dim]. params = [row_bytes, 0, 0, 0], row_bytes = 4 + align4(dim).
    Row r is the record at data_offset + r * row_bytes:
        [0, 4)            scale: binary32
        [4, 4 + dim)      values: int8
        zero padding up to row_bytes
    value[r][c] = float32(q) * scale[r]. The encoder writes q in [-127, 127].

4.5 Tile encodings: `i4t` (5) and `i8t` (6)
    Signed codes with one binary16 scale per (output row, group of 128 consecutive input columns), stored in the
    register order of the integer tensor-core operations that the kernels of gpu/ use. A kernel reads the weights
    without any work per weight, and ONE converted file serves the processor reference (core/) and the GPU engine.
    The authority for the bytes of one matrix is gpu/q4g_tiles.h (numpy twin: gpu/tools/q4g_tiles.py). This
    section says the same in the words of this container; tests/test_tiles.py compares the bytes that this
    module writes with gpu/tools/q4g_tiles.py.

        encoding   bits per code   legal codes    record_bytes     bits per value
        i4t (5)    4               -8 .. 7        1056             4.125
        i8t (6)    8               -127 .. 127    2080             8.125
        for both:  n_blocks = bits / 2,  block_cols = 256 / bits,  reg_cols = 32 / bits,
                   record_bytes = 32 + 512 * n_blocks

    Only for tensors with 2 or 3 dimensions whose cols is a multiple of 128. params = [128, mat_stride, 0, 0].
    n_tiles = ceil(rows / 16), n_groups = cols / 128. The data is n_mat matrix records of mat_stride bytes; the
    record of matrix m starts at data_offset + m * mat_stride (a multiple of 64, as the kernels need a multiple
    of 16), so the matrix of one expert is one contiguous byte range:
        [0, n_tiles * n_groups * record_bytes)   tile records
        zero padding up to mat_stride            mat_stride = align64(n_tiles * n_groups * record_bytes)
    Tile T holds the rows 16T .. 16T + 15; the matrix is continued with zero rows (codes 0, scales 0) up to
    16 * n_tiles rows. Group g holds the columns 128g .. 128g + 127. The tile record of (tile T, group g) is
    record number T * n_groups + g:
        [0, 32)                        16 scales, binary16: slot i (bytes 2i and 2i + 1) is the scale of
                                       (row 16T + (i >> 1) + 8 * (i & 1), group g)
        [32 + 512b, 32 + 512(b + 1))   block b = 0 .. n_blocks - 1: the block_cols columns from 128g + block_cols * b
    A block is 32 entries of 16 bytes. Entry `lane` (0 .. 31) is at byte 16 * lane of the block and holds 4
    registers of 4 bytes, register r (0 .. 3) at byte 4r of the entry. With gid = lane >> 2, t = lane & 3,
    k = r >> 1 and h = r & 1, register r of entry `lane` holds reg_cols consecutive codes of ONE row:
        row       16T + gid + 8h
        columns   (first column of the block) + 4 * reg_cols * k + reg_cols * t + e,   e = 0 .. reg_cols - 1
    i4t: code e is the 4-bit two's complement number in the bits [4e, 4e + 3] of the register read as a
         little-endian u32 (byte e // 2 of the register: the low nibble when e is even, the high nibble when odd).
    i8t: code e is byte e of the register, an int8.
    value[m][r][c] = float32(q) * float32(scale[m][r][c // 128])    (exact: no rounding happens)
    i4t: every code -8 .. 7 is legal; the encoder writes -8 too.
    i8t: -128 is not a legal code. A writer refuses it; core/ does not look for it (it would give -128 * scale).
    A further tile encoding with this record layout is one more entry in `TILES` (this module) and in `kTiles`
    (core/q4_file.cpp). One with another record content (for example an offset per group) also needs its packer
    here and its row decode in core/q4_tensor.cpp; the container, the policy and the converter take any entry
    of `TILES`.

Row-table file: every tensor is 2-D [n_rows, dim], encoding `f32`, `f16` or `i8row`, and params[0] = row_bytes
(dim * 4 for f32, dim * 2 for f16), so that row r always is at data_offset + r * row_bytes.

5. pair_id
----------
pair_id = FNV-1a (64 bit) over: the key-value block of the weights file, then the tensor table of the weights file,
then the tensor table of the row-table file (the tables as written, with the CRCs). The engine refuses to load two
files with different pair_id values.

6. Quantization (how the encoder chooses scale and q; not part of what a decoder needs)
---------------------------------------------------------------------------------------
A scale unit is a row (i8r, i8row) or a (row, group of columns) (i4g, i4t, i8t). For one scale unit with the
values w and the codes lo .. hi that the encoder may write (i8r, i8row, i8t: -127 .. 127; i4g: -7 .. 7;
i4t: -8 .. 7):
    amax = max |w|
    codes(scale):      q = clip(round_half_even(w / scale), lo, hi), the division in binary32; scale = 0 gives q = 0
    error(scale, q):   sum of (w - q * scale)^2, each term in binary32, the sum in binary64
    method "maxabs":   scale = amax / hi;  q = codes(scale)
    method "clip":     for each ratio in a grid from 1.0 down to clip_min (clip_steps values: with
                       step = (1 - clip_min) / (clip_steps - 1), ratio i = 1 - i * step in binary64, rounded to
                       binary32):
                           scale = (amax * ratio) / hi, in binary32;  q = codes(scale)
                       the pair with the smallest error is written (the first ratio wins a tie)
    method "clip_ls":  "clip", then ls_steps times (default 2), each time from the pair of the step before:
                           scale = sum(w * q) / sum(q * q)   (the least-squares scale for these codes, in binary64)
                           q = codes(scale)
                       of all these pairs the one with the smallest error is written (the earliest wins a tie),
                       so the error of "clip_ls" is never above the error of "clip" for the same unit
A scale is rounded to its stored type (binary16 for i4g, i4t and i8t; binary32 for i8r and i8row) BEFORE q is
computed with it and before the error is taken, so the stored pair is the pair that was compared.
A unit of zeros gets scale 0 and codes 0. A unit depends on nothing but its own values, so a conversion in row
chunks gives the same bytes as a conversion in one piece.
Defaults (q4policy.py): "clip_ls" for the tile encodings, "clip" for i8r and i4g, "maxabs" for row tables.

Codes that come from a checkpoint that is already quantized (q4convert.py, `PackedRef`) are not quantized again:
codes and scales are written as they are.

7. Version and compatibility
----------------------------
The version is 1 and stays 1 with the tile encodings (added 2026-12-10).
The version number changes when a reader of the old version would misread a file: a change of the header, of the
key-value block, of the tensor table, or of the meaning of an existing encoding id. A new encoding id is an
addition: every file written before it stays valid byte for byte, and a reader that does not know an encoding id
must refuse the file with a message that names the tensor and the id. `core/q4_file.cpp` and `Q4File` do this
when they open a file; the readers before the tile encodings refused such a tensor when the model was loaded
("encoding 5 is not valid in the weights file"). A new version number would instead make every reader carry two
numbers for the same bytes, and every new file unreadable for old readers even when it holds old encodings only.
"""
from __future__ import annotations

import functools
import os
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"Q4ENGINE"
VERSION = 1
KIND_WEIGHTS = 1
KIND_TABLES = 2
HEADER_BYTES = 128
ALIGN = 4096
REC_ALIGN = 64

ENC_F32, ENC_F16, ENC_I8R, ENC_I4G, ENC_I8ROW, ENC_I4T, ENC_I8T = 0, 1, 2, 3, 4, 5, 6
ENC_NAMES = {ENC_F32: "f32", ENC_F16: "f16", ENC_I8R: "i8r", ENC_I4G: "i4g", ENC_I8ROW: "i8row",
             ENC_I4T: "i4t", ENC_I8T: "i8t"}

KV_I64, KV_F64, KV_I64_ARRAY, KV_F32_ARRAY, KV_STR = 1, 2, 3, 4, 5


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# ----------------------------------------------------------------------------------------------------------------
# Tile encodings (section 4.5)
# ----------------------------------------------------------------------------------------------------------------

TILE_ROWS = 16              # rows of a tile
TILE_GROUP = 128            # columns per scale
TILE_SCALE_BYTES = 32       # 16 binary16 scales at the start of a tile record
TILE_BLOCK_BYTES = 512      # 32 entries of 16 bytes


@dataclass(frozen=True)
class TileLayout:
    """One tile encoding. Everything else of its layout follows from the number of bits per code."""
    enc: int
    name: str
    bits: int           # bits per code
    lo: int             # legal codes: lo .. hi
    hi: int

    @property
    def n_blocks(self) -> int:
        return self.bits // 2

    @property
    def block_cols(self) -> int:
        return 256 // self.bits

    @property
    def reg_cols(self) -> int:              # codes per register (a register is 4 bytes)
        return 32 // self.bits

    @property
    def group_bytes(self) -> int:           # bytes of the codes of one row of one group, in column order
        return TILE_GROUP * self.bits // 8

    @property
    def record_bytes(self) -> int:
        return TILE_SCALE_BYTES + TILE_BLOCK_BYTES * self.n_blocks


TILES = {
    ENC_I4T: TileLayout(ENC_I4T, "i4t", 4, -8, 7),
    ENC_I8T: TileLayout(ENC_I8T, "i8t", 8, -127, 127),
}


def tile_matrix_bytes(layout: TileLayout, rows: int, cols: int) -> int:
    """Bytes of the tile records of one matrix (without the padding to mat_stride)."""
    if rows <= 0 or cols <= 0 or cols % TILE_GROUP != 0:
        raise ValueError(f"{layout.name} needs a number of columns that is a multiple of {TILE_GROUP}; "
                         f"the matrix is {rows} x {cols}")
    return -(-rows // TILE_ROWS) * (cols // TILE_GROUP) * layout.record_bytes


@functools.lru_cache(maxsize=None)
def _tile_maps(layout: TileLayout) -> tuple[np.ndarray, np.ndarray]:
    """The layout of one tile record as two index maps, built from the definition in section 4.5.

    cell_of[p]: for byte p of the blocks of a record (p = 0 is byte 32 of the record), the index of that byte in
    the "cell" of (tile, group): the 16 rows of the tile, each as group_bytes bytes of codes in column order
    (index = row * group_bytes + byte).  slot_row[i]: the row of the tile whose scale is in slot i."""
    cell_of = np.empty(layout.n_blocks * TILE_BLOCK_BYTES, np.int64)
    for b in range(layout.n_blocks):
        for lane in range(32):
            gid, t = lane >> 2, lane & 3
            for r in range(4):
                k, h = r >> 1, r & 1
                row = gid + 8 * h
                col = layout.block_cols * b + 4 * layout.reg_cols * k + layout.reg_cols * t
                for j in range(4):                              # byte j of the register
                    cell_of[TILE_BLOCK_BYTES * b + 16 * lane + 4 * r + j] = row * layout.group_bytes + col * layout.bits // 8 + j
    assert np.array_equal(np.sort(cell_of), np.arange(TILE_ROWS * layout.group_bytes)), layout
    slot_row = np.array([(i >> 1) + 8 * (i & 1) for i in range(TILE_ROWS)], np.int64)
    return cell_of, slot_row


def pack_tiles(layout: TileLayout, q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The tile records of one matrix, or of a run of whole tiles of it (section 4.5).

    q: int8 [rows, cols] codes; scales: float16 [rows, cols // 128]. Returns uint8 [n_tiles * n_groups *
    record_bytes]. Because record T * n_groups + g follows the tiles, a matrix can be packed in pieces of
    16 * n rows; only the last piece may have a number of rows that is not a multiple of 16."""
    q, scales = np.asarray(q), np.asarray(scales)
    if q.ndim != 2:
        raise ValueError(f"{layout.name}: the codes must be a matrix")
    rows, cols = q.shape
    tile_matrix_bytes(layout, rows, cols)                       # checks the shape
    n_tiles, n_groups = -(-rows // TILE_ROWS), cols // TILE_GROUP
    if q.dtype != np.int8 or scales.dtype != np.float16 or scales.shape != (rows, n_groups):
        raise ValueError(f"{layout.name}: the codes must be int8 [rows, cols] and the scales float16 [rows, cols // 128]")
    if int(q.min()) < layout.lo or int(q.max()) > layout.hi:
        raise ValueError(f"{layout.name}: a code is outside {layout.lo} .. {layout.hi}")
    cell_of, slot_row = _tile_maps(layout)
    gb = layout.group_bytes
    full = np.zeros((n_tiles * TILE_ROWS, n_groups * gb), np.uint8)      # the zero rows of the last tile stay zero
    full[:rows] = pack_nibbles(q) if layout.bits == 4 else q.view(np.uint8)
    # [tile, row, group, byte] -> [tile, group, row * gb + byte]: one cell per record
    cells = full.reshape(n_tiles, TILE_ROWS, n_groups, gb).transpose(0, 2, 1, 3).reshape(n_tiles, n_groups, TILE_ROWS * gb)
    out = np.empty((n_tiles, n_groups, layout.record_bytes), np.uint8)
    out[:, :, TILE_SCALE_BYTES:] = np.take(cells, cell_of, axis=2)
    sc = np.zeros((n_tiles * TILE_ROWS, n_groups), "<f2")
    sc[:rows] = scales
    slots = sc.reshape(n_tiles, TILE_ROWS, n_groups)[:, slot_row, :].transpose(0, 2, 1)     # [tile, group, slot]
    out[:, :, :TILE_SCALE_BYTES] = np.ascontiguousarray(slots).view(np.uint8).reshape(n_tiles, n_groups, TILE_SCALE_BYTES)
    return out.reshape(-1)


def unpack_tiles(layout: TileLayout, data, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of pack_tiles for one matrix: (q int8 [rows, cols], scales float16 [rows, cols // 128])."""
    n = tile_matrix_bytes(layout, rows, cols)
    buf = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else data.reshape(-1)
    if buf.size != n:
        raise ValueError(f"{layout.name}: {buf.size} bytes do not hold a matrix of {rows} x {cols} ({n} bytes)")
    n_tiles, n_groups = -(-rows // TILE_ROWS), cols // TILE_GROUP
    cell_of, slot_row = _tile_maps(layout)
    gb = layout.group_bytes
    rec = buf.reshape(n_tiles, n_groups, layout.record_bytes)
    cells = np.empty((n_tiles, n_groups, TILE_ROWS * gb), np.uint8)
    cells[:, :, cell_of] = rec[:, :, TILE_SCALE_BYTES:]
    full = cells.reshape(n_tiles, n_groups, TILE_ROWS, gb).transpose(0, 2, 1, 3).reshape(n_tiles * TILE_ROWS, n_groups * gb)
    full = np.ascontiguousarray(full[:rows])
    q = unpack_nibbles(full, cols) if layout.bits == 4 else full.view(np.int8)
    slots = np.ascontiguousarray(rec[:, :, :TILE_SCALE_BYTES]).view("<f2")                   # [tile, group, slot]
    sc = np.empty((n_tiles, TILE_ROWS, n_groups), np.float16)
    sc[:, slot_row, :] = slots.transpose(0, 2, 1)
    return np.ascontiguousarray(q), np.ascontiguousarray(sc.reshape(n_tiles * TILE_ROWS, n_groups)[:rows])


# ----------------------------------------------------------------------------------------------------------------
# Shapes and byte sizes
# ----------------------------------------------------------------------------------------------------------------

def mat_shape(dims) -> tuple[int, int, int]:
    """(n_mat, rows, cols) of a tensor with these dims (section 4)."""
    dims = tuple(int(d) for d in dims)
    if len(dims) == 1:
        return 1, 1, dims[0]
    if len(dims) == 2:
        return 1, dims[0], dims[1]
    if len(dims) == 3:
        return dims
    raise ValueError(f"unsupported number of dimensions: {dims}")


def encoding_params(encoding: int, dims, group: int = 0) -> tuple[list[int], int]:
    """Return (params, data_bytes) of a tensor in the weights file layout (sections 4.0 to 4.5)."""
    n_mat, rows, cols = mat_shape(dims)
    n = n_mat * rows * cols
    if encoding == ENC_F32:
        return [0, 0, 0, 0], n * 4
    if encoding == ENC_F16:
        return [0, 0, 0, 0], n * 2
    if encoding == ENC_I8R:
        if len(dims) < 2:
            raise ValueError("i8r needs a tensor with 2 or 3 dimensions")
        scales_bytes = align_up(rows * 4, REC_ALIGN)
        row_bytes = cols
        mat_stride = align_up(scales_bytes + rows * row_bytes, REC_ALIGN)
        return [0, mat_stride, scales_bytes, row_bytes], n_mat * mat_stride
    if encoding == ENC_I4G:
        if len(dims) < 2:
            raise ValueError("i4g needs a tensor with 2 or 3 dimensions")
        if group <= 0:
            raise ValueError("i4g needs a group size > 0")
        n_groups = (cols + group - 1) // group
        scales_bytes = align_up(rows * n_groups * 2, REC_ALIGN)
        row_bytes = (cols + 1) // 2
        mat_stride = align_up(scales_bytes + rows * row_bytes, REC_ALIGN)
        return [group, mat_stride, scales_bytes, row_bytes], n_mat * mat_stride
    if encoding == ENC_I8ROW:
        if len(dims) != 2:
            raise ValueError("i8row needs a 2-D tensor")
        row_bytes = 4 + align_up(cols, 4)
        return [row_bytes, 0, 0, 0], rows * row_bytes
    if encoding in TILES:
        layout = TILES[encoding]
        if len(dims) < 2:
            raise ValueError(f"{layout.name} needs a tensor with 2 or 3 dimensions")
        mat_stride = align_up(tile_matrix_bytes(layout, rows, cols), REC_ALIGN)
        return [TILE_GROUP, mat_stride, 0, 0], n_mat * mat_stride
    raise ValueError(f"unknown encoding {encoding}")


def row_table_params(encoding: int, dims) -> tuple[list[int], int]:
    """Return (params, data_bytes) of a row table (2-D) in the row-table file."""
    if len(dims) != 2:
        raise ValueError("a row table is a 2-D tensor")
    rows, dim = int(dims[0]), int(dims[1])
    if encoding == ENC_F32:
        return [dim * 4, 0, 0, 0], rows * dim * 4
    if encoding == ENC_F16:
        return [dim * 2, 0, 0, 0], rows * dim * 2
    if encoding == ENC_I8ROW:
        return encoding_params(ENC_I8ROW, dims)
    raise ValueError(f"encoding {ENC_NAMES.get(encoding, encoding)} is not a row-table encoding")


# ----------------------------------------------------------------------------------------------------------------
# Quantizers (section 6). Every function works on a block of complete rows, so a caller can process a large
# tensor in row chunks with bounded memory and get the same bytes as in one call.
# ----------------------------------------------------------------------------------------------------------------

METHODS = ("maxabs", "clip", "clip_ls")


@dataclass(frozen=True)
class QuantSpec:
    method: str = "clip"       # one of METHODS
    clip_min: float = 0.5
    clip_steps: int = 21
    ls_steps: int = 2          # "clip_ls" only: least-squares refinements after the grid search

    def ratios(self) -> list[np.float32]:
        if self.method == "maxabs":
            return [np.float32(1.0)]
        if self.method not in METHODS:
            raise ValueError(f"unknown quantization method {self.method!r}")
        if self.clip_steps < 2 or not (0.0 < self.clip_min < 1.0):
            raise ValueError("clip needs clip_steps >= 2 and 0 < clip_min < 1")
        if self.method == "clip_ls" and self.ls_steps < 1:
            raise ValueError("clip_ls needs ls_steps >= 1")
        step = (1.0 - self.clip_min) / (self.clip_steps - 1)
        return [np.float32(1.0 - i * step) for i in range(self.clip_steps)]

    def refinements(self) -> int:
        return self.ls_steps if self.method == "clip_ls" else 0


def _check_finite(w: np.ndarray, what: str) -> None:
    if not np.isfinite(w).all():
        raise ValueError(f"{what}: the tensor has values that are not finite")


def _search(w: np.ndarray, lo: int, hi: int, spec: QuantSpec, scale_dtype,
            cw: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Section 6 for a block of scale units. w: float32 [units, n]; optional cw: float32 [units, n] weights.
    Returns (scale as scale_dtype [units], q int8 [units, n])."""
    amax = np.abs(w).max(axis=1) if w.shape[1] else np.zeros(w.shape[0], np.float32)
    fmax = np.finfo(scale_dtype).max

    def pair(scale):
        """(the scale as stored, its codes as float32, the error) for a proposed scale."""
        scale = np.minimum(scale, scale.dtype.type(fmax)).astype(scale_dtype)        # the stored scale
        s32 = scale.astype(np.float32)
        zero = s32 == 0
        safe = np.where(zero, np.float32(1.0), s32)
        q = np.rint(w / safe[:, None])
        np.clip(q, lo, hi, out=q)
        q[zero] = 0
        d = w - q * s32[:, None]
        if cw is None:
            err = np.square(d, dtype=np.float32).sum(axis=1, dtype=np.float64)
        else:
            err = (cw * d * d).sum(axis=1, dtype=np.float64)
        return scale, q, err

    best_scale = best_q = best_err = None
    for ratio in spec.ratios():
        scale, q, err = pair((amax * ratio) / np.float32(hi))
        q = q.astype(np.int8)
        if best_err is None:
            best_scale, best_q, best_err = scale, q, err
        else:
            better = err < best_err
            if better.any():
                best_scale = np.where(better, scale, best_scale)
                best_q[better] = q[better]
                best_err = np.where(better, err, best_err)

    scale, q = best_scale, best_q
    for _ in range(spec.refinements()):
        qf = q.astype(np.float32)
        if cw is None:
            num = np.multiply(w, qf, dtype=np.float64).sum(axis=1)
            den = np.multiply(qf, qf, dtype=np.float64).sum(axis=1)
        else:
            num = (cw * w * qf).sum(axis=1, dtype=np.float64)
            den = (cw * qf * qf).sum(axis=1, dtype=np.float64)
        some = den > 0
        fitted = np.where(some, num / np.where(some, den, 1.0), scale.astype(np.float64))
        scale, q, err = pair(fitted)
        q = q.astype(np.int8)
        better = err < best_err
        if better.any():
            best_scale = np.where(better, scale, best_scale)
            best_q[better] = q[better]
            best_err = np.where(better, err, best_err)
    return best_scale, best_q


def quantize_i8_rows(w: np.ndarray, spec: QuantSpec) -> tuple[np.ndarray, np.ndarray]:
    """w: float32 [rows, cols] -> (scales float32 [rows], q int8 [rows, cols])."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    _check_finite(w, "i8")
    return _search(w, -127, 127, spec, np.float32)


def quantize_i4_groups(w: np.ndarray, group: int, spec: QuantSpec) -> tuple[np.ndarray, np.ndarray]:
    """w: float32 [rows, cols] -> (scales float16 [rows, n_groups], q int8 [rows, cols], values in [-7, 7])."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    _check_finite(w, "i4g")
    rows, cols = w.shape
    n_groups = (cols + group - 1) // group
    padded = n_groups * group
    if padded != cols:                       # zeros change neither the maximum nor the error of a group
        wp = np.zeros((rows, padded), np.float32)
        wp[:, :cols] = w
    else:
        wp = w
    scale, q = _search(wp.reshape(rows * n_groups, group), -7, 7, spec, np.float16)
    return scale.reshape(rows, n_groups), q.reshape(rows, padded)[:, :cols]


def quantize_tiles(w: np.ndarray, layout: TileLayout, spec: QuantSpec) -> tuple[np.ndarray, np.ndarray]:
    """w: float32 [rows, cols], cols a multiple of 128 -> (scales float16 [rows, cols // 128], q int8
    [rows, cols] with values in layout.lo .. layout.hi)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    _check_finite(w, layout.name)
    rows, cols = w.shape
    tile_matrix_bytes(layout, max(rows, 1), cols)               # checks the columns
    n_groups = cols // TILE_GROUP
    scale, q = _search(w.reshape(rows * n_groups, TILE_GROUP), layout.lo, layout.hi, spec, np.float16)
    return scale.reshape(rows, n_groups), q.reshape(rows, cols)


def pack_nibbles(q: np.ndarray) -> np.ndarray:
    """q: int8 [rows, cols] in [-8, 7] -> uint8 [rows, ceil(cols / 2)], low nibble first."""
    rows, cols = q.shape
    u = (q.astype(np.int16) & 0xF).astype(np.uint8)
    if cols % 2:
        u = np.concatenate([u, np.zeros((rows, 1), np.uint8)], axis=1)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)


def unpack_nibbles(b: np.ndarray, cols: int) -> np.ndarray:
    """uint8 [rows, ceil(cols / 2)] -> int8 [rows, cols], 4-bit two's complement."""
    rows = b.shape[0]
    q = np.empty((rows, b.shape[1] * 2), np.int8)
    lo = (b & 0xF).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    q[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
    q[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
    return q[:, :cols]


def _pad(n: int) -> bytes:
    return b"\x00" * n


def i4g_record(q: np.ndarray, scales: np.ndarray, params) -> list[bytes]:
    """The byte pieces of ONE i4g matrix record (section 4.3) from its codes (int8 [rows, cols]) and its scales
    (float16 [rows, n_groups])."""
    _group, mat_stride, scales_bytes, row_bytes = (int(p) for p in params)
    s, v = scales.astype("<f2").tobytes(), pack_nibbles(q).tobytes()
    assert len(v) == q.shape[0] * row_bytes, (len(v), q.shape, row_bytes)
    return [s, _pad(scales_bytes - len(s)), v, _pad(mat_stride - scales_bytes - len(v))]


def encode_matrix_record(w: np.ndarray, encoding: int, params, spec: QuantSpec, row_chunk: int = 0) -> list[bytes]:
    """Encode ONE matrix [rows, cols] (float32) as the byte pieces of its matrix record (sections 4.2, 4.3).

    `w` may be any object with `.shape` and row slicing that returns float32 arrays (a lazy reader); it is
    processed in chunks of `row_chunk` rows.
    """
    rows, cols = int(w.shape[0]), int(w.shape[1])
    group, mat_stride, scales_bytes, row_bytes = (int(p) for p in params)
    step = rows if row_chunk <= 0 else row_chunk
    scale_parts, value_parts = [], []
    for a in range(0, rows, max(step, 1)):
        block = np.asarray(w[a:min(a + step, rows)], dtype=np.float32)
        if encoding == ENC_I8R:
            s, q = quantize_i8_rows(block, spec)
            scale_parts.append(s.astype("<f4").tobytes())
            value_parts.append(q.tobytes())
        elif encoding == ENC_I4G:
            s, q = quantize_i4_groups(block, group, spec)
            scale_parts.append(s.astype("<f2").tobytes())
            value_parts.append(pack_nibbles(q).tobytes())
        else:
            raise ValueError("encode_matrix_record is for i8r and i4g")
    n_scale = sum(len(p) for p in scale_parts)
    n_value = sum(len(p) for p in value_parts)
    assert n_value == rows * row_bytes, (n_value, rows, row_bytes)
    out = scale_parts + [_pad(scales_bytes - n_scale)] + value_parts + [_pad(mat_stride - scales_bytes - n_value)]
    return out


def tile_record(layout: TileLayout, rows: int, cols: int, params, read_codes, row_chunk: int = 0):
    """Yield the byte pieces of ONE tile matrix record (section 4.5), tile after tile, with bounded memory.

    read_codes(a, b) gives the codes and the scales of the rows a .. b - 1: (int8 [b - a, cols],
    float16 [b - a, cols // 128]). It is called for runs of whole tiles."""
    mat_stride = int(params[1])
    total = tile_matrix_bytes(layout, rows, cols)
    step = rows if row_chunk <= 0 else max(TILE_ROWS, row_chunk // TILE_ROWS * TILE_ROWS)
    done = 0
    for a in range(0, rows, step):
        q, scales = read_codes(a, min(a + step, rows))
        piece = pack_tiles(layout, q, scales).tobytes()
        done += len(piece)
        yield piece
    assert done == total, (done, total)
    yield _pad(mat_stride - total)


def quantized_tile_record(w, layout: TileLayout, params, spec: QuantSpec, row_chunk: int = 0):
    """tile_record for ONE float32 matrix [rows, cols] that is quantized here (section 6). `w` may be a lazy
    reader, as in encode_matrix_record."""
    rows, cols = int(w.shape[0]), int(w.shape[1])

    def read_codes(a, b):
        s, q = quantize_tiles(np.asarray(w[a:b], dtype=np.float32), layout, spec)
        return q, s

    return tile_record(layout, rows, cols, params, read_codes, row_chunk)


def encode_raw(w: np.ndarray, encoding: int) -> bytes:
    w = np.asarray(w, dtype=np.float32)
    _check_finite(w, ENC_NAMES[encoding])
    if encoding == ENC_F32:
        return w.astype("<f4").tobytes()
    if encoding == ENC_F16:
        return w.astype("<f2").tobytes()
    raise ValueError("encode_raw is for f32 and f16")


def encode_rows_i8row(w: np.ndarray, row_bytes: int, spec: QuantSpec) -> bytes:
    """w: float32 [rows, dim] -> row records (section 4.4)."""
    w = np.asarray(w, dtype=np.float32)
    rows, dim = w.shape
    s, q = quantize_i8_rows(w, spec)
    rec = np.zeros((rows, row_bytes), np.uint8)
    rec[:, 0:4] = s.astype("<f4").view(np.uint8).reshape(rows, 4)
    rec[:, 4:4 + dim] = q.view(np.uint8)
    return rec.tobytes()


# ----------------------------------------------------------------------------------------------------------------
# Decoders: exactly the numbers that the C++ engine computes with.
# ----------------------------------------------------------------------------------------------------------------

def codes_of(encoding: int, dims, params, data) -> tuple[np.ndarray, np.ndarray]:
    """The integer codes and the scales of a tensor in one of the grouped encodings (i4g, i4t, i8t):
    (q int8 [n_mat, rows, cols], scales float16 [n_mat, rows, n_groups])."""
    n_mat, rows, cols = mat_shape(dims)
    buf = np.frombuffer(data, dtype=np.uint8)
    group, mat_stride, scales_bytes, row_bytes = (int(p) for p in params)
    recs = buf.reshape(n_mat, mat_stride)
    n_groups = (cols + group - 1) // group
    q = np.empty((n_mat, rows, cols), np.int8)
    scales = np.empty((n_mat, rows, n_groups), np.float16)
    for m in range(n_mat):
        if encoding == ENC_I4G:
            vals = recs[m, scales_bytes:scales_bytes + rows * row_bytes].reshape(rows, row_bytes)
            q[m] = unpack_nibbles(vals, cols)
            scales[m] = recs[m, :rows * n_groups * 2].view("<f2").reshape(rows, n_groups)
        elif encoding in TILES:
            layout = TILES[encoding]
            if group != TILE_GROUP:
                raise ValueError(f"{layout.name}: the group size in the tensor table is {group}, not {TILE_GROUP}")
            q[m], scales[m] = unpack_tiles(layout, recs[m, :tile_matrix_bytes(layout, rows, cols)], rows, cols)
        else:
            raise ValueError(f"encoding {ENC_NAMES.get(encoding, encoding)} has no codes with a scale per group")
    return q, scales


def dequantize(encoding: int, dims, params, data) -> np.ndarray:
    """Decode the data of one tensor to float32 with shape `dims`.

    This reproduces what the engine computes from each encoding: float32(q) * scale as ONE float32
    multiplication for i8r / i8row (round to nearest even), an exact product for i4g and the tile encodings,
    exact widening for f16.
    """
    dims = tuple(int(d) for d in dims)
    n_mat, rows, cols = mat_shape(dims)
    buf = np.frombuffer(data, dtype=np.uint8)
    if encoding == ENC_F32:
        return buf.view("<f4").astype(np.float32).reshape(dims)
    if encoding == ENC_F16:
        return buf.view("<f2").astype(np.float32).reshape(dims)
    if encoding == ENC_I8R:
        _group, mat_stride, scales_bytes, row_bytes = (int(p) for p in params)
        out = np.empty((n_mat, rows, cols), np.float32)
        recs = buf.reshape(n_mat, mat_stride)
        for m in range(n_mat):
            rec = recs[m]
            vals = rec[scales_bytes:scales_bytes + rows * row_bytes].reshape(rows, row_bytes)
            scale = rec[:rows * 4].view("<f4").astype(np.float32)
            out[m] = vals.view(np.int8).astype(np.float32) * scale[:, None]
        return out.reshape(dims)
    if encoding == ENC_I4G or encoding in TILES:
        group = int(params[0])
        q, scales = codes_of(encoding, dims, params, data)
        out = q.astype(np.float32) * np.repeat(scales.astype(np.float32), group, axis=2)[:, :, :cols]
        return out.reshape(dims)
    if encoding == ENC_I8ROW:
        row_bytes = int(params[0])
        rec = buf.reshape(rows, row_bytes)
        scale = np.ascontiguousarray(rec[:, 0:4]).view("<f4").astype(np.float32).reshape(rows)
        q = np.ascontiguousarray(rec[:, 4:4 + cols]).view(np.int8).astype(np.float32)
        return (q * scale[:, None]).reshape(dims)
    raise ValueError(f"unknown encoding {encoding}")


# ----------------------------------------------------------------------------------------------------------------
# Container: plan entries, serialization, writer, reader
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class TensorEntry:
    name: str
    encoding: int
    dims: tuple
    params: list
    data_bytes: int
    data_offset: int = 0
    crc32: int = 0
    group: str = ""            # policy group (not stored in the file; for reports)
    spec: QuantSpec = field(default_factory=QuantSpec)   # how to quantize (not stored in the file)
    stored_codes: bool = False  # the source's own codes and scales are written unchanged (not stored; for reports)

    @property
    def n_values(self) -> int:
        n = 1
        for d in self.dims:
            n *= int(d)
        return n


def pack_kv(items) -> bytes:
    """items: list of (key, type, value)."""
    out = bytearray()
    for key, typ, value in items:
        kb = key.encode("ascii")
        out += struct.pack("<H", len(kb)) + kb
        if typ == KV_I64:
            out += struct.pack("<BIq", typ, 1, int(value))
        elif typ == KV_F64:
            out += struct.pack("<BId", typ, 1, float(value))
        elif typ == KV_I64_ARRAY:
            arr = np.asarray(value, dtype="<i8").reshape(-1)
            out += struct.pack("<BI", typ, arr.size) + arr.tobytes()
        elif typ == KV_F32_ARRAY:
            arr = np.asarray(value, dtype="<f4").reshape(-1)
            out += struct.pack("<BI", typ, arr.size) + arr.tobytes()
        elif typ == KV_STR:
            sb = str(value).encode("utf-8")
            out += struct.pack("<BI", typ, len(sb)) + sb
        else:
            raise ValueError(f"unknown key-value type {typ}")
    return bytes(out)


def pack_table(entries) -> bytes:
    out = bytearray()
    for e in entries:
        nb = e.name.encode("ascii")
        out += struct.pack("<H", len(nb)) + nb
        out += struct.pack("<BBHI", e.encoding, len(e.dims), 0, e.crc32 & 0xFFFFFFFF)
        out += struct.pack(f"<{len(e.dims)}Q", *[int(d) for d in e.dims])
        out += struct.pack("<QQ", e.data_offset, e.data_bytes)
        out += struct.pack("<4Q", *[int(p) for p in e.params])
    return bytes(out)


def layout(kv_bytes: int, entries) -> tuple[int, int]:
    """Assign data_offset to every entry. Returns (data_offset of the file, file_bytes)."""
    table_bytes = len(pack_table(entries))            # offsets do not change the length of the table
    pos = align_up(HEADER_BYTES + kv_bytes + table_bytes, ALIGN)
    first = pos
    for e in entries:
        e.data_offset = pos
        pos = align_up(pos + e.data_bytes, ALIGN)
    return first, pos


def pack_header(kind: int, pair_id: int, kv_bytes: int, kv_count: int, entries, data_offset: int, file_bytes: int) -> bytes:
    table_bytes = len(pack_table(entries))
    h = struct.pack("<8sIIQQQIIQQQQ", MAGIC, VERSION, kind, pair_id, HEADER_BYTES, kv_bytes, kv_count, len(entries),
                    HEADER_BYTES + kv_bytes, table_bytes, data_offset, file_bytes)
    return h + b"\x00" * (HEADER_BYTES - len(h))


class _OneFile:
    def __init__(self, path: str, kind: int, kv_items, entries):
        self.path, self.kind, self.kv_items, self.entries = path, kind, list(kv_items), list(entries)
        self.kv = pack_kv(self.kv_items)
        self.data_offset, self.file_bytes = layout(len(self.kv), self.entries)
        self.f = open(path, "wb")
        self.next = 0

    def write_tensor(self, entry: TensorEntry, pieces) -> None:
        if self.entries[self.next] is not entry:
            raise RuntimeError(f"tensors must be written in plan order; expected {self.entries[self.next].name}")
        self.f.seek(entry.data_offset)
        crc, n = 0, 0
        for piece in pieces:
            if not piece:
                continue
            self.f.write(piece)
            crc = zlib.crc32(piece, crc)
            n += len(piece)
        if n != entry.data_bytes:
            raise RuntimeError(f"{entry.name}: wrote {n} bytes, the plan says {entry.data_bytes}")
        entry.crc32 = crc & 0xFFFFFFFF
        self.next += 1

    def finish(self, pair_id: int) -> None:
        if self.next != len(self.entries):
            raise RuntimeError(f"{self.path}: {len(self.entries) - self.next} planned tensors were not written")
        self.f.truncate(self.file_bytes)
        self.f.seek(0)
        self.f.write(pack_header(self.kind, pair_id, len(self.kv), len(self.kv_items), self.entries,
                                 self.data_offset, self.file_bytes))
        self.f.write(self.kv)
        self.f.write(pack_table(self.entries))
        self.f.close()

    def abort(self) -> None:
        """Close and delete the file (after a failure: one file of a pair alone is of no use)."""
        if not self.f.closed:
            self.f.close()
        try:
            os.remove(self.path)
        except OSError:
            pass


class Q4PairWriter:
    """Writes the weights file and the row-table file of one conversion.

    The plan (names, encodings, shapes, so every size and offset) is fixed before any data is written; the data
    of each tensor is then streamed in plan order, and the headers are written last (they need the CRCs).
    """

    def __init__(self, weights_path: str, tables_path: str, kv_items, weight_entries, table_entries):
        self.w = _OneFile(weights_path, KIND_WEIGHTS, kv_items, weight_entries)
        try:
            self.t = _OneFile(tables_path, KIND_TABLES, [], table_entries)
        except BaseException:
            self.w.abort()
            raise

    def write_weight(self, entry: TensorEntry, pieces) -> None:
        self.w.write_tensor(entry, pieces)

    def write_table(self, entry: TensorEntry, pieces) -> None:
        self.t.write_tensor(entry, pieces)

    def close(self) -> int:
        pair_id = fnv1a64(self.w.kv + pack_table(self.w.entries) + pack_table(self.t.entries))
        self.w.finish(pair_id)
        self.t.finish(pair_id)
        return pair_id

    def abort(self) -> None:
        """After a failure: close both files and delete them."""
        self.w.abort()
        self.t.abort()


class Q4File:
    """Reader for one Q4 container file (used by the tests and the tools; the engine has its own reader)."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(HEADER_BYTES)
            if len(head) != HEADER_BYTES or head[:8] != MAGIC:
                raise ValueError(f"{path}: not a Q4 container")
            (_, self.version, self.kind, self.pair_id, kv_offset, kv_bytes, kv_count, tensor_count, table_offset,
             table_bytes, self.data_offset, self.file_bytes) = struct.unpack("<8sIIQQQIIQQQQ", head[:80])
            if self.version != VERSION:
                raise ValueError(f"{path}: version {self.version} is not supported")
            f.seek(kv_offset)
            kvb = f.read(kv_bytes)
            f.seek(table_offset)
            tb = f.read(table_bytes)
        self.kv_raw, self.table_raw = kvb, tb
        self.kv: dict = {}
        self.kv_types: dict = {}
        pos = 0
        for _ in range(kv_count):
            (klen,) = struct.unpack_from("<H", kvb, pos); pos += 2
            key = kvb[pos:pos + klen].decode("ascii"); pos += klen
            typ, count = struct.unpack_from("<BI", kvb, pos); pos += 5
            if typ == KV_I64:
                (val,) = struct.unpack_from("<q", kvb, pos); pos += 8
            elif typ == KV_F64:
                (val,) = struct.unpack_from("<d", kvb, pos); pos += 8
            elif typ == KV_I64_ARRAY:
                val = np.frombuffer(kvb, dtype="<i8", count=count, offset=pos).copy(); pos += 8 * count
            elif typ == KV_F32_ARRAY:
                val = np.frombuffer(kvb, dtype="<f4", count=count, offset=pos).copy(); pos += 4 * count
            elif typ == KV_STR:
                val = kvb[pos:pos + count].decode("utf-8"); pos += count
            else:
                raise ValueError(f"{path}: unknown key-value type {typ}")
            self.kv[key], self.kv_types[key] = val, typ
        self.tensors: dict[str, TensorEntry] = {}
        pos = 0
        for _ in range(tensor_count):
            (nlen,) = struct.unpack_from("<H", tb, pos); pos += 2
            name = tb[pos:pos + nlen].decode("ascii"); pos += nlen
            enc, n_dims, _res, crc = struct.unpack_from("<BBHI", tb, pos); pos += 8
            if enc not in ENC_NAMES:
                raise ValueError(f"{path}: tensor {name} has the encoding id {enc}, which this reader does not know")
            dims = struct.unpack_from(f"<{n_dims}Q", tb, pos); pos += 8 * n_dims
            off, nbytes = struct.unpack_from("<QQ", tb, pos); pos += 16
            params = list(struct.unpack_from("<4Q", tb, pos)); pos += 32
            self.tensors[name] = TensorEntry(name, enc, tuple(dims), params, nbytes, off, crc)

    def read_raw(self, name: str) -> bytes:
        e = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(e.data_offset)
            return f.read(e.data_bytes)

    def dequantize(self, name: str) -> np.ndarray:
        e = self.tensors[name]
        return dequantize(e.encoding, e.dims, e.params, self.read_raw(name))

    def codes(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The integer codes and the scales of a tensor in a grouped encoding (i4g, i4t, i8t): see `codes_of`."""
        e = self.tensors[name]
        return codes_of(e.encoding, e.dims, e.params, self.read_raw(name))

    def read_rows(self, name: str, rows) -> np.ndarray:
        """Decode the given rows of a row table (file_kind 2) to float32 [len(rows), dim]."""
        e = self.tensors[name]
        row_bytes, dim = int(e.params[0]), int(e.dims[1])
        out = np.empty((len(rows), dim), np.float32)
        with open(self.path, "rb") as f:
            for i, r in enumerate(rows):
                f.seek(e.data_offset + int(r) * row_bytes)
                out[i] = dequantize(e.encoding, (1, dim), e.params, f.read(row_bytes))[0]
        return out

    def verify_crc(self) -> list[str]:
        """Names of the tensors whose data does not match the stored CRC."""
        bad = []
        with open(self.path, "rb") as f:
            for e in self.tensors.values():
                f.seek(e.data_offset)
                crc, left = 0, e.data_bytes
                while left:
                    piece = f.read(min(left, 1 << 24))
                    if not piece:
                        break
                    crc = zlib.crc32(piece, crc)
                    left -= len(piece)
                if left or (crc & 0xFFFFFFFF) != e.crc32:
                    bad.append(e.name)
        return bad


def file_size_ok(path: str) -> bool:
    q = Q4File(path)
    return os.path.getsize(path) == q.file_bytes and q.file_bytes % ALIGN == 0
