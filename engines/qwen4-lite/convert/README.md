# convert: official weights to the engine's files

Python with numpy. `torch` is used only for one expression of the official code (the rotary frequencies) and by
the tests.

| File | Content |
|---|---|
| `q4format.py` | The file format. Its module docstring is the specification. Writer, reader, quantizers, `dequantize`. |
| `q4policy.py` | Encoding policies: which tensor group gets which encoding. |
| `q4convert.py` | The converter: library and command line. |
| `q4plan_real.py` | Prints the conversion plan of the real model from its `config.json` and safetensors headers. It needs no weights. |
| `q4requant.py` | Activation-weighted (`act` / `actk`) or `--mode plain` parallel requantization of expert banks in an existing `.q4w` using a `llama-imatrix` GGUF (`--imatrix`). Preserves `pair_id` so the base `.q4t` stays paired and records `quant.mode` / `quant.imatrix`. |
| `q4splice.py` | Copies tensors from two `.q4w` files into a new `.q4w` without re-quantizing (for per-layer encoding trials). |
| `q4build_lite.py` | Builds the `qwen4-lite` `.q4w` for a `<= 20 GiB` VRAM target (`K=2` `i8t` `experts.down_proj` layers at `17.950 GiB` by default, scale-matched when `--gptq-w4` uses `gptq-awq`, preserving `pair_id` with `.q4t`). Supports `--rank-kl` via `q4eval_kl.py`. |

## Output: two files that belong together

- Weights file (`.q4w`): the hyper-parameters and every tensor that stays in memory.
- Row-table file (`.q4t`): the token-embedding table and the n-gram table. The engine reads single rows of it on
  demand and never loads it whole.

Every tensor starts at a multiple of 4096 bytes. The container version is 1. A new encoding id does not change
the version; a reader that does not know an encoding id refuses the file and names the tensor and the id
(`q4format.py`, section 7).

## Encodings

| Id | Name | Content | Bits per weight |
|---|---|---|---|
| 0 | `f32` | binary32 | 32 |
| 1 | `f16` | binary16 | 16 |
| 2 | `i8r` | 8-bit codes, one binary32 scale per row | about 8 |
| 3 | `i4g` | 4-bit codes -7 .. 7, one binary16 scale per (row, G columns) | 4.125 with G = 128 |
| 4 | `i8row` | row tables: 8-bit codes, the scale inside each row record | about 8 |
| 5 | `i4t` | tile encoding: 4-bit codes -8 .. 7, one binary16 scale per (row, 128 columns) | 4.125 |
| 6 | `i8t` | tile encoding: 8-bit codes -127 .. 127, one binary16 scale per (row, 128 columns) | 8.125 |

Tile encodings (`i4t`, `i8t`) store the codes in the register order of the integer tensor-core operations of the
GPU kernels, so one converted file serves the processor reference (`core/`) and the GPU engine (`gpu/`).
The authority for the bytes of one matrix is `gpu/q4g_tiles.h`; `q4format.py` section 4.5 says the same for this
container, with its own packer, and `tests/test_tiles.py` compares the two byte for byte.
A tile encoding needs a number of columns that is a multiple of 128. The converter refuses other shapes and
names the tensor.

Decoded value in every integer encoding: `float32(code) * float32(scale)`.

## Policies

A policy says which tensor group gets which encoding. Two policies are built in: `tiles-v1` (the default) and
`default-v1` (the default before the tile encodings).

| Group | Tensors | `tiles-v1` | `default-v1` |
|---|---|---|---|
| `experts` | the two expert banks of each layer | `i4t` | `i4g` |
| `deltanet_proj` | Gated DeltaNet projections qkv, z, out | `i8t` | `i4g` |
| `attn_proj` | attention projections q, k, v, o | `i8t` | `i4g` |
| `hc` | hyper-connection down and up | `i8t` | `i8r` |
| `shared_expert` | shared expert gate, up, down | `i8t` | `i8r` |
| `lm_head` | LM head | `i8t` | `i8r` |
| `ple_proj` | the two n-gram projections | `i8t` | `f16` |
| `hc_inject` | hyper-connection inject (4 rows) | `f16` | `i8r` |
| `router` | router, shared-expert gate | `f16` | `f16` |
| `deltanet_gates` | Gated DeltaNet a and b | `f16` | `f16` |
| `indexer` | sparse-attention indexer | `f16` | `f16` |
| `mtp_fc` | the draft module's two input matrices `mtp.fc_embedding`, `mtp.fc_hidden` | `i8t` | `i8r` |
| `small` | norm weights, convolution kernels, `A_log`, `dt_bias` | `f16` | `f16` |
| `embed_table`, `ngram_table` | the row tables | `i8row` | `i8row` |

Another recipe is a JSON file. A group that the file leaves out keeps the encoding of its base policy (the
default base is `tiles-v1`):

```json
{"name": "dense-4bit", "base": "tiles-v1",
 "groups": {"deltanet_proj": {"encoding": "i4t"}, "attn_proj": {"encoding": "i4t"}}}
```

The rules that put a tensor into a group are in `q4policy.py` (`DEFAULT_RULES`); a policy file can replace them
(`"rules"`).

Quantization methods (`"method"` of a group; `q4format.py`, section 6): `maxabs`, `clip` (search over clipping
ratios), `clip_ls` (the search, then two least-squares refinements of the scale). The default is `clip_ls` for
the tile encodings, `clip` for `i8r` and `i4g`, `maxabs` for row tables.

## Commands

Use a Python that has numpy (and torch, if the file must match the official rotary frequencies bit for bit).

Convert a directory of official safetensors files (with its `config.json`):

```
python convert/q4convert.py --src <checkpoint dir> --out-weights m.q4w --out-tables m.q4t
                            [--policy tiles-v1 | default-v1 | recipe.json]
```

The converter reads one tensor at a time in row chunks, so its memory does not grow with the checkpoint.
It skips the tensors of the vision tower and lists them in its report.

The model's own draft module (multi-token prediction, 31 tensors `mtp.*`): `--mtp auto` (the default) converts it
when `config.json` declares it (the real model does: one layer), `--mtp include` requires it, `--mtp skip` leaves
it out (the files are then those of a conversion without it). Its tensors keep their official names and follow
the LM head in the weights file; its layer is a sparse-attention layer, so the rules of the main model's sparse
layers give its encodings (experts `i4t`, projections and hyper-connections `i8t`, router, indexer and inject
`f16`); its two input matrices are the group `mtp_fc`. The converter refuses a draft module that the engine does
not implement (other than one sparse-attention layer, own embeddings, another rotary base, another source layer).

The draft module alone, for a model already converted without it (no new conversion of the 19 GB file):

```
python convert/q4convert.py --src <checkpoint dir> --mtp-only m.mtp.q4w [--policy ...]
```

It reads only the shard files that hold `mtp.*` (it prints them; for the real model `model-00031-of-00033`,
`-00032-` and `-00033-`) and writes one weights file (no row-table file): the module's tensors, the main model's
hyper-parameters (the engine checks that they are those of the model it is loaded with) and `mtp.num_layers`.
For the real model with `tiles-v1`: 471,318,528 bytes; a draft token reads 69,035,520 bytes of it.

Take tensors from a second checkpoint ("overlay"). Its tensors replace those of `--src` by name; `--overlay-match`
is a regular expression that selects them:

```
python convert/q4convert.py --src <official bfloat16 dir> --overlay <4-bit checkpoint dir> \
       --overlay-match 'mlp[.]experts[.]' --out-weights m.q4w --out-tables m.q4t
```

A checkpoint that holds a Linear weight as 4-bit codes in the compressed-tensors "pack-quantized" form
(`<name>.weight_packed`, `.weight_scale`, `.weight_shape`; for example `ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`)
is imported without loss: its codes and scales are exactly an `i4t` matrix and are written unchanged. The
converter refuses a policy that asks for another encoding of such a tensor (it never quantizes codes again).
Under `tiles-v1` only the experts are 4-bit, so the overlay of that checkpoint needs the filter above.

Print the plan of the real model (encoding and bytes of every tensor group, file sizes, bytes read per generated
token) without weights:

```
python convert/q4plan_real.py --config <config.json> --headers <dir with *.safetensors.header.json>
                              [--policy ...] [--per-tensor] [--mtp-only]
                              [--overlay-headers <dir with the headers of a second checkpoint>] [--overlay-match <regex>]
```

Result for the real model with `tiles-v1` (computed from the real headers, 2026-12-10): weights file
19,004,825,600 bytes without the draft module (19,476,140,032 bytes with it, the default for new conversions), row-table file 21,630,033,920 bytes, 2,913,806,592 bytes of the weights file read per
generated token (of an expert bank only the 8 routed experts) and 4,164 bytes of the row-table file.

Build the `<= 20 GiB` VRAM `qwen4-lite` weights (`K=2` `i8t`
`experts.down_proj` layers at `18,380.41 MiB` = `17.950 GiB` by default, paired with `tiles-v1.q4t`;
general-domain calibration only):

```
python convert/q4build_lite.py --gptq-w4 tiles-v1-general5050-gptq.q4w \
       --w8 tiles-v1-general5050-all-i8t.q4w --pair-of tiles-v1.q4t \
       --vram-mib 20096 --out tiles-v1-lite-20g.q4w
```

Rank all 40 `experts.down_proj` layers by one-layer-at-a-time general-domain `KL(P_bf16 || P_cand)` on GPU
before splicing:

```
python convert/q4build_lite.py --gptq-w4 tiles-v1-general5050-gptq.q4w \
       --w8 tiles-v1-general5050-all-i8t.q4w --tables tiles-v1.q4t \
       --rank-kl kl_general5050_down.json --tokens-file general5050_heldout_kl.npy \
       --ref ref_bf16_gen1536.f16.npy --library board/build-device/libq4gpu.so \
       --out tiles-v1-lite-20g.q4w
```

## Tests

`tests/test_convert.py`, `tests/test_quant.py`, `tests/test_tiles.py`, `tests/test_import.py`,
`tests/test_mtp_convert.py`, `tests/test_requant.py`, `tests/test_build_lite.py`. Run them with the
Python that has torch and the official model code (see `tests/conftest.py`, which also lists the environment
variables for the tests that read real files):

```
<oracle python> -m pytest tests/test_*.py
```
