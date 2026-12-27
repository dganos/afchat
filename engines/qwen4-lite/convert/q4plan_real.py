"""Print the conversion plan of the REAL model without its weights.

Input: the model's `config.json` and dumps of the JSON headers of the official safetensors shards (names, dtypes
and shapes). Output, for a policy: for every tensor group the planned encoding, its bytes in the file and the
bytes that the engine reads of it per generated token; the exact sizes of the weights file and of the row-table
file; the bytes read per generated token in total.

    python q4plan_real.py --config <config.json> --headers <dir with *.safetensors.header.json>
                          [--policy <built-in name or policy.json>] [--per-tensor]
                          [--overlay-headers <dir with header files of a second checkpoint>]
                          [--overlay-match <regex>] [--mtp-only]

It also prints the shard files that hold the draft module (`mtp.*`), and with `--mtp-only` the size of the file
of the draft module alone (q4convert.py --mtp-only).

`--overlay-headers` plans a conversion with an overlay (q4convert.py): the tensors of the second checkpoint
replace those of the first one by name, for example the 4-bit experts of a pack-quantized checkpoint
(`--overlay-match 'mlp[.]experts[.]'`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4convert as C  # noqa: E402
import q4policy as P  # noqa: E402


def _header_source(header_dir: str) -> C.Source:
    paths = glob.glob(os.path.join(header_dir, "*.header.json"))
    if not paths:
        raise FileNotFoundError(f"no *.header.json files in {header_dir}")
    return C.Source.from_header_json(paths)


def _config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plan_real(config_path: str, header_dir: str, policy=None, overlay_header_dir: str = None,
              overlay_match: str = None, mtp: str = "auto"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    source = _header_source(header_dir)
    if overlay_header_dir is not None:
        source = source.overlay(_header_source(overlay_header_dir), overlay_match)
    plan = C.build_plan(config, policy, source, mtp)
    return plan, C.make_report(plan)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config.json of the real model")
    ap.add_argument("--headers", required=True, help="directory with the *.safetensors.header.json files")
    ap.add_argument("--policy", default=None,
                    help=f"an encoding policy: a built-in name ({', '.join(sorted(P.BUILTIN))}) or a JSON file "
                         f"(default: {P.DEFAULT_NAME})")
    ap.add_argument("--overlay-headers", default=None,
                    help="directory with the header files of a second checkpoint whose tensors replace the first")
    ap.add_argument("--overlay-match", default=None,
                    help="regular expression: only the overlay tensors whose engine name matches are taken")
    ap.add_argument("--per-tensor", action="store_true", help="also print one line per tensor")
    ap.add_argument("--mtp-only", action="store_true", help="also print the size of the draft-module-only file")
    args = ap.parse_args(argv)

    try:
        plan, report = plan_real(args.config, args.headers, args.policy, args.overlay_headers, args.overlay_match)
    except (ValueError, KeyError, FileNotFoundError) as e:   # a checkpoint or a policy that cannot be planned
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 1
    c = plan.config
    print(f"model: {c['num_layers']} layers ({c['layer_types'].count(0)} Gated DeltaNet, {c['layer_types'].count(1)} "
          f"sparse attention), hidden {c['hidden_size']}, {c['hc_count']} residual streams, vocabulary {c['vocab_size']}, "
          f"{c['num_experts']} experts (top {c['top_k']}), n-gram embedding at layers {c['ple_layers']}")
    print(C.format_report(report))
    mtp_files = C.mtp_shard_files_from_headers(glob.glob(os.path.join(args.headers, "*.header.json")))
    print("draft module (mtp.*) is in the shard files: " + (", ".join(mtp_files) if mtp_files else "none"))
    if args.mtp_only:
        only = C.make_report(C.build_plan(_config(args.config), args.policy,
                                          _header_source(args.headers), mtp="only"))
        print(f"draft module alone (--mtp-only): {only['weights_file_bytes']:,} bytes = "
              f"{only['weights_file_bytes'] / 1e9:.3f} GB, {len(only['tensors'])} tensors")
    if args.per_tensor:
        print()
        for t in report["tensors"]:
            note = "  (codes of the checkpoint, unchanged)" if t["stored_codes"] else ""
            print(f"{t['file']:<8} {t['encoding']:<6} {t['bytes']:>15,}  {t['name']} {list(t['dims'])}{note}")
    total = report["weights_file_bytes"] + report["tables_file_bytes"]
    print(f"\nboth files: {total:,} bytes = {total / 1e9:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
