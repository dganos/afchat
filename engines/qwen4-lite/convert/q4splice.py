#!/usr/bin/env python3
"""q4splice.py: build a weights file (.q4w) from the tensors of two existing ones, with no quantization.

    q4splice.py --base A.q4w --other B.q4w --take REGEX [--take REGEX ...] --out C.q4w [--pair-of T.q4t]

Every tensor is copied from A, except those whose name matches a --take pattern (re.search): those are copied
from B, with B's encoding, parameters and bytes. A and B must hold the same tensor names (two conversions of one
model with different policies). The key-value block is A's.

The engine only checks that the weights file and the row-table file carry the same pair_id. The row tables do
not depend on the expert policy, so the new file takes the pair_id of --pair-of (default: A's own pair_id, so
A's row-table file serves the new file too). The pair_id of a spliced file is therefore NOT the hash the format
text describes; the key `splice` is not added, the name of the file is its record.

Minutes instead of the two hours of a conversion: for trials of which layers get more bits.
"""
import argparse
import os
import re
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4format as F  # noqa: E402

CHUNK = 64 << 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--take", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair-of", default=None)
    a = ap.parse_args()
    A, B = F.Q4File(a.base), F.Q4File(a.other)
    if A.kind != F.KIND_WEIGHTS or B.kind != F.KIND_WEIGHTS:
        raise SystemExit("both inputs must be weights files")
    if list(A.tensors) != list(B.tensors):
        raise SystemExit("the two files do not hold the same tensors in the same order")
    pats = [re.compile(p) for p in a.take]
    pair = F.Q4File(a.pair_of).pair_id if a.pair_of else A.pair_id
    plan = []                                    # (new entry, source path, source offset)
    for name, ea in A.tensors.items():
        src, e = (B, B.tensors[name]) if any(p.search(name) for p in pats) else (A, ea)
        if e.dims != ea.dims:
            raise SystemExit(f"{name}: the two files disagree on the shape")
        plan.append((F.TensorEntry(name, e.encoding, e.dims, list(e.params), e.data_bytes, 0, e.crc32), src.path, e.data_offset))
    entries = [p[0] for p in plan]
    data_offset, file_bytes = F.layout(len(A.kv_raw), entries)
    taken = moved = 0
    with open(a.out, "wb") as out:
        files = {a.base: open(a.base, "rb"), a.other: open(a.other, "rb")}
        for e, path, off in plan:
            f = files[path]
            f.seek(off)
            out.seek(e.data_offset)
            left, crc = e.data_bytes, 0
            while left:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise SystemExit(f"{e.name}: the source file is short")
                out.write(b)
                crc = zlib.crc32(b, crc)
                left -= len(b)
            if (crc & 0xFFFFFFFF) != e.crc32:
                raise SystemExit(f"{e.name}: crc of the copied bytes differs from the source table")
            if path == a.other:
                taken += 1
                moved += e.data_bytes
        out.truncate(file_bytes)
        out.seek(0)
        out.write(F.pack_header(F.KIND_WEIGHTS, pair, len(A.kv_raw), len(A.kv), entries, data_offset, file_bytes))
        out.write(A.kv_raw)
        out.write(F.pack_table(entries))
    print(f"{a.out}: {len(entries)} tensors, {taken} from --other ({moved / 1e9:.2f} GB), file {file_bytes / 1e9:.3f} GB, pair_id {pair:#x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
