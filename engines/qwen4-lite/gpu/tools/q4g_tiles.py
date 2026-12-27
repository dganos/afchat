"""The numpy twin of q4g_tiles.{h,cpp}: the tile layouts `i4t` and `i8t` of the tensor-core kernels.

The layouts are defined in q4g_tiles.h. In short, with gid = lane >> 2 and t = lane & 3: the data is one record
per (tile T of 16 rows, group g of 128 columns). A record is 16 binary16 scales (slot 2 gid + h is row
16T + gid + 8h), then blocks. A block is 32 lane entries of 16 bytes, four registers each.

  i4t  record of 1056 bytes with two blocks of 64 columns. Register r = 2k + h of a lane holds the 8 columns
       32k + 8t .. of row 16T + gid + 8h as nibbles (column e in bits [4e, 4e + 3]).
  i8t  record of 2080 bytes with four blocks of 32 columns. Register r = 2k + h of a lane holds the 4 columns
       16k + 4t .. of row 16T + gid + 8h as bytes.

Here the layouts are written as axis permutations of the whole matrix; the C++ twin writes them as loops over
lanes and registers. The two must give the same bytes (tests/test_tiles_numpy.py).
"""
from __future__ import annotations

import numpy as np

TILE_ROWS = 16
GROUP_COLS = 128
SCALE_BYTES = 32
BLOCK_BYTES = 512
I4T_RECORD_BYTES = SCALE_BYTES + 2 * BLOCK_BYTES   # 1056
I8T_RECORD_BYTES = SCALE_BYTES + 4 * BLOCK_BYTES   # 2080


def tile_count(rows: int) -> int:
    return (rows + TILE_ROWS - 1) // TILE_ROWS


def i4t_bytes(rows: int, cols: int) -> int:
    _check_shape("i4t", rows, cols)
    return tile_count(rows) * (cols // GROUP_COLS) * I4T_RECORD_BYTES


def i8t_bytes(rows: int, cols: int) -> int:
    _check_shape("i8t", rows, cols)
    return tile_count(rows) * (cols // GROUP_COLS) * I8T_RECORD_BYTES


def _check_shape(name: str, rows: int, cols: int) -> None:
    if rows <= 0 or cols <= 0 or cols % GROUP_COLS != 0:
        raise ValueError(f"{name}: rows must be positive and cols a positive multiple of {GROUP_COLS}")


def _check_input(name: str, q: np.ndarray, scales: np.ndarray, lo: int, hi: int) -> tuple[int, int]:
    """The checks of a pack function. Returns (n_tiles, n_groups)."""
    rows, cols = q.shape
    _check_shape(name, rows, cols)
    n_groups = cols // GROUP_COLS
    if q.dtype != np.int8 or scales.dtype != np.float16 or scales.shape != (rows, n_groups):
        raise ValueError(f"{name}: q must be int8 [rows, cols] and scales float16 [rows, cols // 128]")
    if q.min() < lo or q.max() > hi:
        raise ValueError(f"{name}: a weight is outside [{lo}, {hi}]")
    return tile_count(rows), n_groups


def _pad_rows(a: np.ndarray, n_tiles: int) -> np.ndarray:
    """The array with zero rows added up to n_tiles * 16 rows."""
    out = np.zeros((n_tiles * TILE_ROWS,) + a.shape[1:], a.dtype)
    out[: a.shape[0]] = a
    return out


def _pack_blocks(by: np.ndarray, n_tiles: int, n_groups: int) -> np.ndarray:
    """The register bytes of every row in column order (a row has 32 bytes in a block), uint8 [n_tiles * 16, ..]
    -> the blocks of every record, uint8 [n_tiles, n_groups, ..]."""
    # axes of `by`: tile, h, gid, group, block, k, t, byte of the register
    by = by.reshape(n_tiles, 2, 8, n_groups, -1, 2, 4, 4)
    return by.transpose(0, 3, 4, 2, 6, 5, 1, 7).reshape(n_tiles, n_groups, -1)


def _unpack_blocks(blocks: np.ndarray, n_tiles: int, n_groups: int) -> np.ndarray:
    """The inverse of _pack_blocks."""
    # axes of the blocks: tile, group, block, gid, t, k, h, byte of the register
    by = blocks.reshape(n_tiles, n_groups, -1, 8, 4, 2, 2, 4)
    return by.transpose(0, 6, 3, 1, 2, 5, 4, 7).reshape(n_tiles * TILE_ROWS, -1)


def _pack_scales(scales: np.ndarray, n_tiles: int) -> np.ndarray:
    """float16 [rows, n_groups] -> the scale slots of every record, uint8 [n_tiles, n_groups, 32]."""
    n_groups = scales.shape[1]
    # axes of the scales: tile, h, gid, group
    sc = _pad_rows(scales.astype("<f2"), n_tiles).reshape(n_tiles, 2, 8, n_groups).transpose(0, 3, 2, 1)
    return np.ascontiguousarray(sc).view(np.uint8).reshape(n_tiles, n_groups, SCALE_BYTES)


def _unpack_scales(slots: np.ndarray, rows: int) -> np.ndarray:
    """The inverse of _pack_scales for a matrix of `rows` rows."""
    n_tiles, n_groups = slots.shape[:2]
    sc = np.ascontiguousarray(slots).view("<f2").reshape(n_tiles, n_groups, 8, 2)
    scales = sc.transpose(0, 3, 2, 1).reshape(n_tiles * TILE_ROWS, n_groups)[:rows]
    return np.ascontiguousarray(scales).astype(np.float16)


def _records(scales: np.ndarray, blocks: np.ndarray, n_tiles: int) -> np.ndarray:
    """One record per (tile, group): the scale slots, then the blocks. Returns the data as uint8 [bytes]."""
    out = np.empty(blocks.shape[:2] + (SCALE_BYTES + blocks.shape[2],), np.uint8)
    out[:, :, :SCALE_BYTES] = _pack_scales(scales, n_tiles)
    out[:, :, SCALE_BYTES:] = blocks
    return out.reshape(-1)


def pack_i4t(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """q: int8 [rows, cols] in [-8, 7]; scales: float16 [rows, cols // 128]. Returns the data as uint8 [bytes]."""
    q = np.asarray(q)
    scales = np.asarray(scales)
    n_tiles, n_groups = _check_input("i4t", q, scales, -8, 7)
    nib = _pad_rows(q, n_tiles).view(np.uint8) & 0xF
    by = nib[:, 0::2] | (nib[:, 1::2] << 4)          # one byte for two columns: the even column is the low nibble
    return _records(scales, _pack_blocks(by, n_tiles, n_groups), n_tiles)


def unpack_i4t(data: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (q int8 [rows, cols], scales float16 [rows, cols // 128])."""
    data = np.asarray(data, dtype=np.uint8)
    if data.size != i4t_bytes(rows, cols):
        raise ValueError("i4t: the data has the wrong size for this shape")
    n_tiles, n_groups = tile_count(rows), cols // GROUP_COLS
    rec = data.reshape(n_tiles, n_groups, I4T_RECORD_BYTES)
    by = _unpack_blocks(rec[:, :, SCALE_BYTES:], n_tiles, n_groups)
    nib = np.empty((n_tiles * TILE_ROWS, cols), np.uint8)
    nib[:, 0::2] = by & 0xF
    nib[:, 1::2] = by >> 4
    q = ((nib ^ 8).astype(np.int8) - 8)[:rows]       # two's complement nibble -> int8
    return np.ascontiguousarray(q), _unpack_scales(rec[:, :, :SCALE_BYTES], rows)


def pack_i8t(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """q: int8 [rows, cols] in [-127, 127]; scales: float16 [rows, cols // 128]. Returns the data as uint8 [bytes]."""
    q = np.asarray(q)
    scales = np.asarray(scales)
    n_tiles, n_groups = _check_input("i8t", q, scales, -127, 127)
    by = _pad_rows(q, n_tiles).view(np.uint8)        # one byte for one column
    return _records(scales, _pack_blocks(by, n_tiles, n_groups), n_tiles)


def unpack_i8t(data: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (q int8 [rows, cols], scales float16 [rows, cols // 128])."""
    data = np.asarray(data, dtype=np.uint8)
    if data.size != i8t_bytes(rows, cols):
        raise ValueError("i8t: the data has the wrong size for this shape")
    n_tiles, n_groups = tile_count(rows), cols // GROUP_COLS
    rec = data.reshape(n_tiles, n_groups, I8T_RECORD_BYTES)
    q = _unpack_blocks(rec[:, :, SCALE_BYTES:], n_tiles, n_groups)[:rows]
    return np.ascontiguousarray(q).view(np.int8), _unpack_scales(rec[:, :, :SCALE_BYTES], rows)
