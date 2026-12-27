"""Encoding policy: which tensor group gets which encoding.

A policy is a plain dict (so it can be a JSON file):

    {
      "name": "my-recipe",
      "base": "tiles-v1",                     # optional: the built-in policy that fills in what is left out
      "rules":  [[regex, group], ...],        # optional; the first regex that matches the engine tensor name wins
      "groups": {group: {"encoding": "f32" | "f16" | "i8r" | "i4g" | "i4t" | "i8t",
                         "group_size": 128,     # i4g only: input columns per scale (the tile encodings have 128)
                         "method": "maxabs" | "clip" | "clip_ls",   # how to quantize (q4format, section 6)
                         "clip_min": 0.5, "clip_steps": 21, "ls_steps": 2}}
    }

Built-in policies (`BUILTIN`), by name:

    tiles-v1     the default. Experts `i4t`; DeltaNet projections (qkv, z, out), attention projections
                 (q, k, v, o), hyper-connection down and up, shared expert, LM head and the two n-gram projections
                 `i8t`; router, shared-expert gate, DeltaNet a and b, indexer, hyper-connection inject and every
                 small tensor `f16`; row tables `i8row`. One file for the processor reference and the GPU engine.
                 The draft module (`mtp.*`) follows the same rules (its layer is a sparse-attention layer); its
                 two input matrices `mtp.fc_embedding` / `mtp.fc_hidden` are the group `mtp_fc`: `i8t`.
    default-v1   the default before the tile encodings: experts and DeltaNet / attention projections `i4g`
                 (group 128), hyper-connections, shared expert and LM head `i8r`, the rest `f16`, row tables `i8row`.

A policy that leaves out "rules" uses DEFAULT_RULES; a group that it leaves out keeps the encoding of its base.
Row tables (groups "embed_table" and "ngram_table") take "f32", "f16" or "i8row" ("i8r" means the same there).
"""
from __future__ import annotations

import copy
import json
import os
import re

import q4format as F

# Engine tensor names are the official names without the "model." / "model.language_model." prefix.
DEFAULT_RULES = [
    [r"^embed_tokens\.weight$", "embed_table"],
    [r"\.ple\.ple_embedding\.ngram_embedding\.weight$", "ngram_table"],
    [r"^lm_head\.weight$", "lm_head"],
    [r"\.mlp\.experts\.(gate_up_proj|down_proj)$", "experts"],
    [r"\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$", "shared_expert"],
    [r"\.mlp\.(gate|shared_expert_gate)\.weight$", "router"],
    [r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$", "deltanet_proj"],
    [r"\.linear_attn\.(in_proj_a|in_proj_b)\.weight$", "deltanet_gates"],
    [r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$", "attn_proj"],
    [r"\.self_attn\.indexer\.index_qk_proj\.weight$", "indexer"],
    [r"hyper_connection\.block_inject_weight\.weight$", "hc_inject"],          # [streams, streams * hidden]
    [r"hyper_connection(_mixer)?\.(input_mix_weight_down|input_mix_weight_up)\.weight$", "hc"],
    [r"\.ple\.(key_proj|value_proj)\.weight$", "ple_proj"],
    [r"^mtp\.(fc_embedding|fc_hidden)\.weight$", "mtp_fc"],      # the draft module's two input matrices
    [r".*", "small"],          # norm weights, convolution kernels, A_log, dt_bias
]

BUILTIN = {
    "tiles-v1": {
        "name": "tiles-v1",
        "rules": DEFAULT_RULES,
        "groups": {
            "experts":        {"encoding": "i4t", "method": "clip_ls"},
            "deltanet_proj":  {"encoding": "i8t", "method": "clip_ls"},
            "attn_proj":      {"encoding": "i8t", "method": "clip_ls"},
            "hc":             {"encoding": "i8t", "method": "clip_ls"},
            "shared_expert":  {"encoding": "i8t", "method": "clip_ls"},
            "lm_head":        {"encoding": "i8t", "method": "clip_ls"},
            "ple_proj":       {"encoding": "i8t", "method": "clip_ls"},
            "mtp_fc":         {"encoding": "i8t", "method": "clip_ls"},
            "router":         {"encoding": "f16"},
            "deltanet_gates": {"encoding": "f16"},
            "indexer":        {"encoding": "f16"},
            "hc_inject":      {"encoding": "f16"},
            "small":          {"encoding": "f16"},
            "embed_table":    {"encoding": "i8row", "method": "maxabs"},
            "ngram_table":    {"encoding": "i8row", "method": "maxabs"},
        },
    },
    "default-v1": {
        "name": "default-v1",
        "rules": DEFAULT_RULES,
        "groups": {
            "experts":        {"encoding": "i4g", "group_size": 128, "method": "clip"},
            "deltanet_proj":  {"encoding": "i4g", "group_size": 128, "method": "clip"},
            "attn_proj":      {"encoding": "i4g", "group_size": 128, "method": "clip"},
            "shared_expert":  {"encoding": "i8r", "method": "clip"},
            "hc":             {"encoding": "i8r", "method": "clip"},
            "hc_inject":      {"encoding": "i8r", "method": "clip"},
            "lm_head":        {"encoding": "i8r", "method": "clip"},
            "mtp_fc":         {"encoding": "i8r", "method": "clip"},
            "router":         {"encoding": "f16"},
            "deltanet_gates": {"encoding": "f16"},
            "indexer":        {"encoding": "f16"},
            "ple_proj":       {"encoding": "f16"},
            "small":          {"encoding": "f16"},
            "embed_table":    {"encoding": "i8r", "method": "maxabs"},
            "ngram_table":    {"encoding": "i8r", "method": "maxabs"},
        },
    },
}
DEFAULT_NAME = "tiles-v1"
DEFAULT_POLICY = BUILTIN[DEFAULT_NAME]

TABLE_GROUPS = ("embed_table", "ngram_table")
_WEIGHT_ENC = {"f32": F.ENC_F32, "f16": F.ENC_F16, "i8r": F.ENC_I8R, "i4g": F.ENC_I4G,
               **{layout.name: enc for enc, layout in F.TILES.items()}}
_TABLE_ENC = {"f32": F.ENC_F32, "f16": F.ENC_F16, "i8r": F.ENC_I8ROW, "i8row": F.ENC_I8ROW}


def load_policy(policy=None) -> dict:
    """None -> the default policy; the name of a built-in policy -> that policy; a path -> the JSON file;
    a dict -> itself. What a dict or a file leaves out comes from its "base" (default: the default policy)."""
    if policy is None:
        return copy.deepcopy(DEFAULT_POLICY)
    if isinstance(policy, str):
        if policy in BUILTIN:
            return copy.deepcopy(BUILTIN[policy])
        if not os.path.exists(policy):
            raise ValueError(f"{policy!r} is neither a built-in policy ({', '.join(sorted(BUILTIN))}) nor a file")
        with open(policy, "r", encoding="utf-8") as f:
            policy = json.load(f)
    base = policy.get("base", DEFAULT_NAME)
    if base not in BUILTIN:
        raise ValueError(f"policy {policy.get('name', 'custom')!r}: the base {base!r} is not a built-in policy "
                         f"({', '.join(sorted(BUILTIN))})")
    out = copy.deepcopy(BUILTIN[base])
    out["name"] = str(policy.get("name", "custom"))
    if "rules" in policy:
        out["rules"] = [[str(r), str(g)] for r, g in policy["rules"]]
    for group, spec in policy.get("groups", {}).items():
        out["groups"][group] = dict(spec)
    for _regex, group in out["rules"]:
        if group not in out["groups"]:
            raise ValueError(f"policy {out['name']!r}: rule group {group!r} has no entry in 'groups'")
    return out


def uniform_policy(name: str, weights: str, tables: str, small: str = "f32", **spec) -> dict:
    """Every tensor with 2 or more dimensions gets `weights`, the row tables get `tables`, 1-D tensors and
    convolution kernels get `small`. Extra keyword arguments (group_size, method, ...) go to every group."""
    groups = {}
    for group in DEFAULT_POLICY["groups"]:
        if group in TABLE_GROUPS:
            groups[group] = {"encoding": tables, **spec}
        elif group == "small":
            groups[group] = {"encoding": small}
        else:
            groups[group] = {"encoding": weights, **spec}
    return {"name": name, "groups": groups}


def group_of(policy: dict, name: str) -> str:
    for regex, group in policy["rules"]:
        if re.search(regex, name):
            return group
    raise ValueError(f"policy {policy['name']!r}: no rule matches {name!r}")


def resolve(policy: dict, name: str, dims, is_table: bool):
    """Return (group, encoding id, group size of the scales, QuantSpec) for one engine tensor."""
    group = group_of(policy, name)
    if is_table != (group in TABLE_GROUPS):
        raise ValueError(f"policy {policy['name']!r}: {name!r} is {'a' if is_table else 'not a'} row table, "
                         f"but the rules put it in group {group!r}")
    spec = policy["groups"][group]
    enc_name = spec.get("encoding")
    table = _TABLE_ENC if is_table else _WEIGHT_ENC
    if enc_name not in table:
        raise ValueError(f"policy {policy['name']!r}: group {group!r}: encoding {enc_name!r} is not one of {sorted(table)}")
    enc = table[enc_name]
    where = f"policy {policy['name']!r}: {name!r} (group {group!r})"
    if enc in (F.ENC_I8R, F.ENC_I4G) or enc in F.TILES:
        if len(dims) < 2:
            raise ValueError(f"{where} has 1 dimension and cannot be {enc_name}")
    gsize = 0
    if enc == F.ENC_I4G:
        gsize = int(spec.get("group_size", 128))
    elif enc in F.TILES:
        gsize = F.TILE_GROUP
        if int(spec.get("group_size", gsize)) != gsize:
            raise ValueError(f"{where}: {enc_name} has one scale per {gsize} columns; group_size cannot be "
                             f"{spec['group_size']}")
        if int(dims[-1]) % gsize != 0:
            raise ValueError(f"{where} has the shape {list(dims)}: {enc_name} needs a number of columns that is a "
                             f"multiple of {gsize}. Give this group another encoding.")
    if enc in F.TILES:
        default_method = "clip_ls"
    else:
        default_method = "clip" if enc in (F.ENC_I8R, F.ENC_I4G) else "maxabs"
    quant = F.QuantSpec(method=str(spec.get("method", default_method)), clip_min=float(spec.get("clip_min", 0.5)),
                        clip_steps=int(spec.get("clip_steps", 21)), ls_steps=int(spec.get("ls_steps", 2)))
    quant.ratios()      # validates
    return group, enc, gsize, quant
