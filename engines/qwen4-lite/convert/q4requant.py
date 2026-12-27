#!/usr/bin/env python3
"""q4requant.py: quantize the expert banks again, into a copy of an existing weights file, in parallel.

    q4requant.py --src DIR --base A.q4w --out B.q4w [--imatrix IM.gguf] [--mode MODE] [--match REGEX]
                 [--procs N] [--layers 0-39] [--check]

The out file is a byte copy of the base file in which the data of every tensor that matches --match (default: the
expert banks, `.mlp.experts.(gate_up_proj|down_proj)$`) is written again. Encoding, shape, parameters and place of
each tensor stay as in the base file, so the file layout does not change and the base's row-table file serves the
new file too (same pair_id; see q4splice.py).

What changes is how the scale and the codes of each scale unit (one row of one group of 128 input columns) are
chosen. The base policy (`clip_ls`) minimises the plain squared error of the weights. Here the error of each
weight is multiplied by a weight of its INPUT COLUMN before the search and the least-squares fit:

    --mode plain   no column weights: must reproduce the base file byte for byte (--check verifies this)
    --mode act     column weight = mean squared input activation of the column (the importance matrix of
                   llama.cpp's `llama-imatrix`, per expert), plus 1 % of its mean so no column is ignored
    --mode actk    llama.cpp's own form: activation weight * sqrt(2 * mean(w^2) + w^2) per weight

The importance matrix file is the GGUF that `llama-imatrix` writes. Its tensors are `<gguf name>.in_sum2`
(n_experts * n_in sums) and `<gguf name>.counts` (n_experts). gate and up read the same input, so the bank
gate_up_proj uses `blk.L.ffn_gate_exps.weight`; down_proj uses `blk.L.ffn_down_exps.weight`. An expert with a
count of zero is quantized with no column weights.

One process per tensor (a layer's bank), --procs at a time.
"""
import argparse
import os
import re
import shutil
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4convert as C  # noqa: E402
import q4format as F  # noqa: E402

DEFAULT_MATCH = r"\.mlp\.experts\.(gate_up_proj|down_proj)$"
G = F.TILE_GROUP


def search_w(w, lo, hi, spec, cw, mode):
    """F._search with a weight per value. w: float32 [units, G]; cw: float32 [units, G] column weights.
    Returns (scale float16 [units], q int8 [units, G])."""
    if mode == "actk":
        sig2 = 2.0 * np.mean(np.square(w, dtype=np.float32), axis=1, keepdims=True)
        cw = cw * np.sqrt(sig2 + np.square(w, dtype=np.float32))
    return F._search(w, lo, hi, spec, np.float16, cw=cw)


def load_imatrix(path):
    """{gguf tensor name: (in_sum2 float32 [n_mat, n_in], counts float32 [n_mat])}."""
    try:
        import gguf
    except ImportError as exc:
        raise SystemExit(
            "missing 'gguf' Python package: install it or pass --gguf-py / set GGUF_PY"
        ) from exc
    r = gguf.GGUFReader(path)
    t = {x.name: np.array(x.data, dtype=np.float32).reshape(-1) for x in r.tensors}
    out = {}
    for name, v in t.items():
        if name.endswith(".in_sum2"):
            base = name[:-len(".in_sum2")]
            cnt = t[base + ".counts"]
            out[base] = (v.reshape(len(cnt), -1), cnt)
    return out


def imatrix_key(name):
    """Map an engine expert bank tensor name to its GGUF imatrix tensor base name, or None."""
    m = re.search(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", name)
    if m is None:
        return None
    return f"blk.{m.group(1)}.ffn_{'gate' if m.group(2) == 'gate_up_proj' else 'down'}_exps.weight"


def col_weights(im, name, n_mat, cols):
    """float32 [n_mat, cols] or None. Mean squared activation per input column, per expert; rows of ones where
    the expert was never routed."""
    key = imatrix_key(name)
    if im is None or key is None:
        return None
    if key not in im:
        raise KeyError(f"the importance matrix has no entry {key}")
    s, cnt = im[key]
    if s.shape != (n_mat, cols):
        raise ValueError(f"{key}: importance matrix shape {s.shape}, the bank needs {(n_mat, cols)}")
    out = np.ones((n_mat, cols), np.float32)
    seen = cnt > 0
    a = s[seen] / cnt[seen, None]
    mean = a.mean(axis=1, keepdims=True)
    a = (a + 0.01 * mean) / np.where(mean > 0, mean, 1.0)          # mean about 1: the scale of the weights is free
    out[seen] = np.where(mean > 0, a, 1.0)
    return out


def job(args):
    """Quantize one tensor and write it into the out file. Returns (name, crc, seconds, experts with no data)."""
    ref, out_path, name, enc, dims, params, off, nbytes, im_entry, mode = args
    t0 = time.time()
    layout = F.TILES[enc]
    n_mat, rows, cols = F.mat_shape(dims)
    key = imatrix_key(name)
    cw = None if mode == "plain" or im_entry is None or key is None else col_weights({key: im_entry}, name, n_mat, cols)
    spec = F.QuantSpec(method="clip_ls")
    row_chunk = max(1, C.CHUNK_VALUES // max(cols, 1))
    fd = os.open(out_path, os.O_WRONLY)
    pos, crc, empty = off, 0, 0
    for m in range(n_mat):
        mat = ref.read(m, m + 1)[0] if len(dims) == 3 else ref
        if cw is None or not (cw[m] != 1.0).any():
            empty += cw is not None
            pieces = F.quantized_tile_record(mat, layout, params, spec, row_chunk)
        else:
            tile_w = cw[m].reshape(cols // G, G)

            def read_codes(a, b, mat=mat, tile_w=tile_w):
                w = np.ascontiguousarray(mat[a:b], dtype=np.float32)
                n = w.shape[0]
                s, q = search_w(w.reshape(n * (cols // G), G), layout.lo, layout.hi, spec,
                                np.tile(tile_w, (n, 1)), mode)
                return q.reshape(n, cols), s.reshape(n, cols // G)

            pieces = F.tile_record(layout, rows, cols, params, read_codes, row_chunk)
        for piece in pieces:
            if piece:
                os.pwrite(fd, piece, pos)
                crc = zlib.crc32(piece, crc)
                pos += len(piece)
    os.close(fd)
    if pos - off != nbytes:
        raise RuntimeError(f"{name}: wrote {pos - off} bytes, the table says {nbytes}")
    return name, crc & 0xFFFFFFFF, time.time() - t0, empty


def _write_metadata(out_path: str, base: F.Q4File, mode: str, imatrix_path: str | None) -> None:
    """Update the tensor table (CRCs) and, for non-plain modes, record quant provenance KV keys."""
    entries = list(base.tensors.values())
    if mode == "plain":
        with open(out_path, "r+b") as f:
            f.seek(F.HEADER_BYTES + len(base.kv_raw))
            table = F.pack_table(entries)
            assert len(table) == len(base.table_raw)
            f.write(table)
        return

    kv_items = [(k, base.kv_types[k], v) for k, v in base.kv.items()]
    updates = [("quant.mode", F.KV_STR, mode)]
    if imatrix_path:
        updates.append(("quant.imatrix", F.KV_STR, os.path.basename(imatrix_path)))
    for uk, ut, uv in updates:
        for i, (k, _, _) in enumerate(kv_items):
            if k == uk:
                kv_items[i] = (uk, ut, uv)
                break
        else:
            kv_items.append((uk, ut, uv))

    kv_raw = F.pack_kv(kv_items)
    table = F.pack_table(entries)
    needed = F.HEADER_BYTES + len(kv_raw) + len(table)
    data_offset = base.data_offset
    file_bytes = base.file_bytes

    with open(out_path, "r+b") as f:
        if needed > data_offset:
            new_data_offset = F.align_up(needed, F.ALIGN)
            delta = new_data_offset - data_offset
            chunk = 64 << 20
            pos = file_bytes
            while pos > data_offset:
                start = max(data_offset, pos - chunk)
                f.seek(start)
                buf = f.read(pos - start)
                f.seek(start + delta)
                f.write(buf)
                pos = start
            for e in entries:
                e.data_offset += delta
            table = F.pack_table(entries)
            data_offset = new_data_offset
            file_bytes += delta
            f.truncate(file_bytes)
        f.seek(0)
        f.write(F.pack_header(F.KIND_WEIGHTS, base.pair_id, len(kv_raw), len(kv_items), entries,
                              data_offset, file_bytes))
        f.write(kv_raw)
        f.write(table)
        pad = data_offset - (F.HEADER_BYTES + len(kv_raw) + len(table))
        if pad > 0:
            f.write(b"\x00" * pad)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--mode", default="act", choices=("plain", "act", "actk"))
    ap.add_argument("--match", default=DEFAULT_MATCH)
    ap.add_argument("--layers", default=None, help="for example 0-3 or 5,7: only tensors of these layers")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--gguf-py", default=os.environ.get("GGUF_PY") or None,
                    help="directory containing gguf-py (default: GGUF_PY env var, else installed gguf)")
    ap.add_argument("--check", action="store_true", help="report tensors whose new crc differs from the base")
    a = ap.parse_args()
    if a.mode != "plain" and not a.imatrix:
        raise SystemExit("--mode act / actk needs --imatrix")
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    A = F.Q4File(a.base)
    source = C.Source.from_safetensors_dir(a.src)
    im = load_imatrix(a.imatrix) if a.mode != "plain" else None
    layers = None
    if a.layers:
        layers = set()
        for part in a.layers.split(","):
            lo, _, hi = part.partition("-")
            layers.update(range(int(lo), int(hi or lo) + 1))
    pat = re.compile(a.match)
    todo = []
    for name, e in A.tensors.items():
        if not pat.search(name) or e.encoding not in F.TILES:
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        if layers is not None and (m is None or int(m.group(1)) not in layers):
            continue
        if name not in source.tensors:
            raise KeyError(f"source checkpoint has no tensor {name!r}")
        key = imatrix_key(name)
        im_entry = None
        if im is not None and key is not None:
            if key not in im:
                raise KeyError(f"the importance matrix has no entry {key}")
            im_entry = im[key]
        todo.append((source.tensors[name], a.out, name, e.encoding, e.dims, list(e.params),
                     e.data_offset, e.data_bytes, im_entry, a.mode))
    if not todo:
        raise SystemExit("no tensor matches")
    if not (os.path.exists(a.out) and os.path.getsize(a.out) == os.path.getsize(a.base)):
        shutil.copyfile(a.base, a.out)
    print(f"{len(todo)} tensors, mode {a.mode}, {a.procs} processes", flush=True)
    changed = 0
    results = map(job, todo) if a.procs <= 1 else None
    if results is not None:
        for name, crc, sec, empty in results:
            old = A.tensors[name].crc32
            A.tensors[name].crc32 = crc
            changed += crc != old
            print(f"  {name}: {sec:.0f} s, crc {'same' if crc == old else 'new'}" + (f", {empty} experts with no data" if empty else ""), flush=True)
    else:
        with Pool(a.procs) as pool:
            for name, crc, sec, empty in pool.imap_unordered(job, todo, chunksize=1):
                old = A.tensors[name].crc32
                A.tensors[name].crc32 = crc
                changed += crc != old
                print(f"  {name}: {sec:.0f} s, crc {'same' if crc == old else 'new'}" + (f", {empty} experts with no data" if empty else ""), flush=True)
    _write_metadata(a.out, A, a.mode, a.imatrix)
    print(f"{a.out}: {changed} of {len(todo)} tensors changed")
    return 1 if (a.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
