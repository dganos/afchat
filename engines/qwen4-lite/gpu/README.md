# gpu: the kernels for the Orin's GPU, and the emulator that runs them on a processor

The GPU path of the engine on the Jetson AGX Orin (Ampere, `sm_87`), in two layers:

- **The linear algebra.** The packed 4-bit and 8-bit integer weights go straight into the integer tensor-core
  instruction (`mma`, machine code `IMMA`); the activation vector is a 32-bit integer per value, split into
  signed digits ("digit planes"). Nothing is unpacked.
- **The decoding step.** One step of the model for a block of 1 to 8 positions is a fixed list of kernel
  of nodes on device memory, with no host work between the nodes; `run_kernels` launches them in CUDA graphs.
  The nodes that exist: the
  hyper-connection read and write, the Gated DeltaNet, the sparse attention, the mixture of experts, and the
  final head. A step of the model has no host function.
- **The state of a sequence.** What the model keeps from the positions before a block lives in device memory
  (with a mirror in host memory for the twins): the state of the Gated DeltaNet layers and the cache of the
  sparse-attention layers. A step reads it; a commit of k positions, one launch for all layers, updates it; a
  snapshot is a plain copy out and back.

Every kernel is written once, as ordinary per-thread CUDA code, and builds for two targets:

- **device**: `nvcc -arch=sm_87`; the `mma` operations are inline PTX;
- **emulator**: a host compiler with `-DQ4G_EMU`; one fiber per GPU thread, on one OS thread.

Everything in this folder is tested on the emulator; no GPU is needed. Each kernel has a scalar twin, a plain
host loop that states its float32 arithmetic; kernel and twin give the same bits.

## Files

| File | What it holds |
|---|---|
| `q4g_rt.h` | the two-target layer: what kernel code may use, the launch, device memory |
| `q4g_rt_cuda.cu` | device memory, the stream, CUDA graphs and time marks on the device (nvcc only) |
| `emu/q4g_emu.{h,cpp}` | the emulator: fibers, the collective operations, what it refuses, launch orders |
| `q4g_tiles.{h,cpp}` | the storage layouts `i4t` (4-bit weights) and `i8t` (8-bit weights): the weights laid out as `mma` registers, one binary16 scale per row and 128 columns; pack, unpack |
| `tools/q4g_tiles.py` | the same layouts in numpy; byte-identical with the C++ |
| `q4g_math.h` | `q4g_exp`, `q4g_sigmoid`, `q4g_silu`, `q4g_softplus` with the same bits on every target, and their measured accuracy |
| `q4g_nodes.h` | the nodes: what each one computes, in which order of float32 operations; its arguments, launch and twin |
| `q4g_linear.cuh` | the linear node (up to 4 matrices in one launch, with or without a work list of experts); the per-warp cores `q4g_tc4_segment`, `q4g_tc8_segment` |
| `q4g_linear_multi.cuh` | the linear node for launches with blocks of several vectors (`q4g_linear_multi_kernel`, same bits): vector-count classes 1/2/4/8 as templates, planes copied into shared memory and read with `ldmatrix`, or read into registers; `launch_linear` chooses it (`q4g_nodes.h` `LIN_MULTI_*`, variables `Q4G_LIN_MULTI`, `Q4G_LIN_STAGE_KB`) |
| `q4g_planes.cuh` | device functions: a result vector to digit planes |
| `q4g_prep.cuh` | the prep nodes A to E, the hyper-connection write, the node of `digit_planes` |
| `q4g_delta.cuh` | the Gated DeltaNet: the state node of a step and the commit node of the sequence state (which also moves the raw keys of the sparse attention) |
| `q4g_attn.cuh` | the sparse attention: the prep, score, select and attend nodes |
| `q4g_host.{h,cu}` | the definitions of the digit planes and of the work split; the entry points of single operations (`digit_planes`, `lin_tc4`, `lin_tc8`, `lin_f16`) and the launches of the nodes; `q4g_host.cu` is the one translation unit that holds the kernels |
| `q4g_twin.{h,cpp}` | the scalar twins of the digit planes and of the linear maps |
| `q4g_nodes_twin.cpp` | the twins of the nodes: host loops over the packed weights, one tile at a time |
| `q4g_state.{h,cpp}` | the state of one sequence in device memory and its mirror: the arrays, the commit, the snapshots |
| `q4g_step.{h,cpp}` | the step: its buffers, the node list of the model's parts, the executor of kernels and the executor of twins |
| `q4g_model.{h,cpp}` | the whole model from its two files: the loader, one `SeqState`, the steps of blocks of 1 to 8; `eval` (greedy decoding, token id from the argmax node; every step but the last without the final head), `eval_block` and `commit(k)` (multi-token steps), the reuse of a prefix (`save_state`/`load_state` and their files, light in-memory snapshots every N tokens, `eval_prefix` over the longest common prefix), profiling of the host phases; the legacy path with segments (`ModelOptions::legacy`) for one comparison on the board |
| `q4g_decode.{h,cpp}` | draft-and-verify decoding on top of `q4g_model`, token ids only: the block-size policy (cost table of block steps, confidence by draft position from the source or a running estimate), the decoder over a target (the model, or a known text for teacher-forced measurements), and the lookup source (drafts from earlier occurrences of the last 2 to 8 tokens, O(1) per token, no allocation after the constructor) |
| `q4g_wide.{h,cpp}`, `q4g_wide_nodes.h`, `q4g_wide.cuh`, `q4g_wide_kernels.cu` | the wide prompt step: up to 256 positions that read each dense matrix once per step and each expert matrix once per group of positions that chose it, the state parts (Gated DeltaNet, attention, n-gram convolution) in chunks of 8, kept at once; the same bits as steps of 8 one after another. Its kernels (wide linear, group, copy, the matrix node of `q4g_gemm.cuh`, the one-launch Gated DeltaNet state of `q4g_delta_wide.cuh`, the three-launch state of `q4g_delta_split.cuh`: `delta_wide` 2) are in `q4g_wide_kernels.cu`, a translation unit apart from `q4g_host.cu`; the one-launch prep D (`q4g_prep_d_wide_kernel`) is in `q4g_prep.cuh`. The matrix node: a block of 128 rows x up to 16 vectors with the planes staged once in shared memory (switches `gemm`, `prep_d_wide`, `delta_wide`, default on; forms that change no value, for board comparison: `gemm_vec_i8`, `gemm_tiles`, `delta_cols`, `attend_positions`, `attend_sum`). `q4g_model` uses it for the head-less prompt steps (`ModelOptions::prompt_block`) |
| `tests/` | the tests below |
| `tools/check_sass.sh` | compiles the device side with nvcc and checks the machine code |
| `tools/lookup_sim.cpp` | the lookup source and the policies on a token-id file, teacher-forced (the file's text stands in for the model's output): acceptance by draft position, tokens per step, tokens/s by the cost table; split by a label file |
| `tools/label_json_lines.py` | the label file of `lookup_sim`: 1 for a token on a line that starts with `{` (decodes the ids with the model's BPE vocabulary file, which is not in the repository) |

The specifications are the comments at the top of `q4g_rt.h` (kernel rules, `mma` register layouts),
`q4g_tiles.h` (storage layouts), `q4g_host.h` (digit planes), `q4g_linear.cuh` (the order of every float32
operation of a linear map), `q4g_nodes.h` (every node), `q4g_state.h` (the state of a sequence) and
`q4g_step.h` (the node list).

## The step

A `Step` owns the buffers of a block, each one in device memory and in host memory. `add_delta_layer` (a layer
with the Gated DeltaNet), `add_attn_layer` (a layer with the sparse attention), `add_layer` (a layer whose
operation is a host function, a tool of the tests), `add_final_head` and `add_write` append nodes; `run_kernels` launches the list (below), `run_twins` computes the same
list on the host. The kinds of nodes:

- a **linear node** computes `y = W x` for up to 4 matrices in one launch and writes raw float32 results;
- a **prep node** is one small launch for everything between two linear nodes: elementwise functions,
  reductions, and the digit planes of the input of the next linear node;
- the **state node** is the Gated DeltaNet between its first matrices and its last one: the convolution, the
  norms, the read of the recurrent state S, the positions of the block in their order, the output norm and
  the gate;
- the **commit node** belongs to the state of the sequence, not to a step (below).

The nodes of one layer and of the final head, with the bytes of weights that each one reads for the sizes of
the model (hidden 2048, 4 streams, rank 256, 256 experts of width 512, shared width 512, vocabulary 248320).
Blocks: for 1 position | for 8 positions.

| Node | Work | Weights read | Blocks |
|---|---|---|---|
| `attn.prep_a` | the pending write of the layer before; norm of H; planes | 32,768 (`norm1p`) | 1 per position |
| `attn.lin_down_inject` | `down` (i8t), `inject` (binary16) | 2,195,456 | 20 \| 32 |
| `attn.prep_b` | `d`, `inject` | | 1 per position |
| `attn.lin_up` | `up` (i8t) | 2,129,920 | 64 |
| `attn.prep_c` | `x` | | 1 per position |
| `attn.operation` | the host function: `y` from `x` | | |
| `mlp.prep_a` .. `mlp.prep_c` | the write of `y`, then the second read as above; `x` with 8-bit and 4-bit planes | as above | as above |
| `moe.lin_route_shared` | router and shared gate (binary16), `gate` and `up` of the shared expert (i8t) | 3,182,592 | 97 \| 328 |
| `moe.prep_d` | softmax, the 8 experts of each position, weights, work list; activation of the shared expert | | positions + 1 |
| `moe.lin_gate_up` | `gate_up` (i4t) of every expert in use | 1,081,344 per expert in use | 512 \| 4096 |
| `moe.prep_e` | activations of the experts | | 8 per position |
| `moe.lin_down` | `down` (i4t) of every expert in use, `down` of the shared expert (i8t) | 1,064,960 + 540,672 per expert in use | 576 \| 4160 |
| `head.prep_a` .. `head.prep_c` | the write of the experts, then the read of the final mixer | 32,768 + 2,129,920 + 2,129,920 | 16 and 64 in the linear nodes |
| `head.lin_lm_head` | the LM head (i8t), logits of the asked positions | 516,505,600 | 1940 |

One layer reads 12,963,840 bytes plus 1,622,016 bytes per expert in use: 25.9 MB for one position (8 experts),
56.8 MB for a block that uses 27 experts. An expert is read once per node for all its positions. The grid of
an expert node has blocks for the largest possible work list; the blocks of unused entries return at once.

In a layer with the Gated DeltaNet, four nodes stand in the place of `attn.operation` (sizes of the model: 16
key heads and 32 value heads of 128 values, 4 taps; `conv_dim` = 8192). Such a layer is 19 nodes.

| Node | Work | Weights read | State read | Blocks |
|---|---|---|---|---|
| `delta.lin_in` | `in_qkv` (i8t, 8192 x 2048; its results are the rows of the block in the state), `in_z` (i8t, 4096 x 2048), `in_a`, `in_b` (binary16, 32 x 2048) | 25,821,184 | | 160 \| 192 |
| `delta.state` | the state node; with `keep_block` it also keeps the positions of the block | 131,840 (`conv`, `A_log`, `dt_bias`, the norm weight) | 2,228,224 \| 2,457,600 (S 2,097,152, and K - 1 + n rows of 32,768) | 16, one per key head |
| `delta.planes` | planes of the input of `out` (4096 values) | | | 1 per position |
| `delta.lin_out` | `out` (i8t, 2048 x 4096): `y` | 8,519,680 | | 64 |

In a layer with the sparse attention, seven nodes stand in the place of `attn.operation` (sizes of the model:
16 query heads and 2 key/value heads of 256 values, rotation of 64 of them, an indexer of 4 heads of 128 values,
groups of R = 4 tokens, a budget of 512 groups = 2,048 tokens). Such a layer is 22 nodes; it reads 30,313,472
bytes of weights. Cache bytes per position, binary16 cache, after 2,000 | 16,000 kept tokens (with 2,000 no
position has more complete groups than the budget, so `scores` and `select` return at once):

| Node | Work | Weights read | Cache read | Blocks |
|---|---|---|---|---|
| `attn.lin_qkv` | `q` (i8t, 8192 x 2048: query and gate per head), `k`, `v` (i8t, 512 x 2048), `idx_qk` (binary16, 640 x 2048) | 21,790,720 | | 768 \| 5248 |
| `attn.prep` | norms and rotation of the queries, keys and indexer queries; keys and values of the block into the cache; keys of the groups that become complete; raw keys | 3,072 | the raw keys of the unfinished group | positions + 1 |
| `attn.scores` | per position and group: the sum over the indexer heads of relu(query . group key) / sqrt(128); a warp loads the keys of two groups before it computes | | 0 \| 1,024,000 (the group keys) | max_tokens / 4 / 32 (128 for 16,384 tokens) |
| `attn.select` | the 512 groups of the highest scores (a radix select on the bits of the scores, ties to the lower index; the keys read once into shared memory, up to 8,192 groups; 4 x `attn_threads` threads, at most 1024) | | 0 \| 16,000 (the scores) | 1 per position |
| `attn.attend` | per position, key/value head and chunk of 65 tokens: dot products of the 8 query heads, softmax of the chunk, the sum of the values; the last block of (position, key/value head) adds the chunks and applies the gate | | 4,098,048 \| 4,196,352 (keys and values of 2,001 \| 2,049 tokens, each row read by one block); plus the records of the chunks, about 0.5 MB written and read back through L2 | 64 per position (2 key/value heads x 32 chunks; with 2,001 tokens 62 work) |
| `attn.planes` | planes of the input of `o` (4096 values) | | | 1 per position |
| `attn.lin_o` | `o` (i8t, 2048 x 4096): `y` | 8,519,680 | | 64 |

The sub-block is 7 launches, one more than the aim of 6: every border between two of these nodes needs all
blocks of the node before (the scores need the group keys of the block, the choice needs all scores of a
position, `o` needs the planes of the whole vector of a position, which need all heads). The one merge left
open: `select` into `attend` (each of the 64 blocks of a position would choose the groups again, the same bits).

The result of a position does not depend on the block: not on the number of positions, on the other
positions, or on its place. The state node and the attention are the exceptions: there a position depends on
the state of the sequence and on the positions of the block before it (not on the positions after it, and not
on the size of the block).

## The launches

Measured on the board with every node its own launch (a step of 646 nodes, before the Gated DeltaNet): 28.9 ms
for a step whose matrices need about 12 ms; a small node costs about 38 us in the queue, an empty launch 4.6 us.
What makes a small node slow, from the code (not measured one by one):

- the gap between two launches (the next grid starts only when the last block of the one before has ended),
  3 to 5 us each, and the time until the grid fills the GPU again;
- prep nodes of one block per position: one multiprocessor does all the work of a position while the other 15
  wait, in phases that each wait for memory;
- the binary16 parts with few rows (`inject` 4 x 8192, router, shared gate): one warp per row read 8192
  columns in 32 dependent batches.

**Chains were tried and removed.** A chain was several nodes in one launch, a block of a later node waiting for
the blocks of the node before on counters in device memory. On the board (40 layers dddh and the head, one
position, 1300 MHz) a step with chains of up to 32 nodes (80 launches) took 35.2 ms, with chains of 2 nodes
35.6 ms, every node alone 26.5 ms and every node alone in a CUDA graph 24.5 ms: the waits cost more than the
launches they saved. The code is gone (the last commit with it: 12a096d).

What a step does now:

- **One launch per node, in CUDA graphs** (`Step::graph`, on by default): `run_kernels` records the launches
  between two host operations once (`q4g_graph_begin` / `q4g_graph_end`, stream capture) and runs the
  recorded graphs afterwards; the host bookkeeping of a node (`after`: the state learns that a state node ran)
  runs on each replay. The arguments are fixed at the record: a step's buffers and weights do not move. On the
  emulator there are no graphs and the option does nothing.
- **Prefetch nodes** (`Step::l2_prefetch_kb`, off by default until measured). A run of nodes between two linear
  nodes (prep nodes, the state node and its planes) uses one multiprocessor per position, so the memory is idle
  while it runs. With `l2_prefetch_kb` > 0 the first node of such a run starts a prefetch node
  (`q4g_prefetch_kernel`, `prefetch_blocks` blocks of 256 threads) on a second stream: it asks the L2 cache
  (`prefetch.global.L2`) for about that many KB of the next linear node's weights, the first bytes of what each
  of its warps reads first; the linear node waits for the second stream before it starts
  (`q4g_side_fork`/`back`/`join` in `q4g_rt.h`, events; inside a graph the two streams are two branches). The
  L2 of the Orin holds 4 MB. Parts with a work list (the experts) take the list as it is in memory; when prep D,
  which writes the list, is in the run, they are left out.
- **Loads one group ahead** (`Step::lin_ahead`, `q4g_lin_args::ahead`, default 1): with 2, a warp of a tiled
  part issues the loads of the next group of 128 columns before the `mma` of the current one, so two groups
  per warp are in flight; same operations, same order, same bits. `q4g_linear_kernel<2>` has 80 registers and
  3 blocks of 256 threads per multiprocessor (`q4g_linear_kernel<1>`: 64 and 4).
- **One vector**: a block of a tiled part with one vector (one position, or an expert with one position) runs
  a copy of the code with one vector, whose sums stay in registers.
- **S into L2 early** (`Step::state_prefetch`, `q4g_delta_args::prefetch_s`, off by default): the state node
  first asks the L2 cache for the lines of S it reads, so the read of S overlaps the convolution and the norms.
- **The router's work list**: the index of an expert in the list is a prefix sum over the block
  (`q4g_block_prefix`), not a loop over the experts before it in every thread (two loops of 256 dependent
  reads from shared memory before).
- **The slow small nodes**: prep A sums the norm with 16 loads in flight per thread, prep C with 4, the write
  of a position and the digit planes 2 elements per thread with the loads first; the router rank loop counts
  in groups of 8 (the same result); the binary16 parts split a row into column segments (below).
- **Binary16 column segments.** A binary16 part may split each row into `segs` segments of
  ceil(cols / segs) columns; a warp computes one segment's lane sum, and the segments are added in their
  order. This changes the order of the sums: `segs` is part of the specification of the part
  (`q4g_linear.cuh`), and the twin takes it too. Default `default_f16_segs(cols)`: the largest power of two up
  to 8 that leaves at least 256 columns per segment (8 for 2048 and 8192 columns). `Step::f16_segs` sets it.
- **Options** (`q4g_step.h`; all but `f16_segs` change no result): `graph`, `l2_prefetch_kb`,
  `prefetch_blocks`, `lin_ahead`, `lin_multi`, `lin_stage_kb`, `state_prefetch`, `f16_segs`, `prep_threads`,
  `delta_threads`, `attn_threads`; the variables `Q4G_GRAPH`, `Q4G_L2_PREFETCH_KB`, `Q4G_PREFETCH_BLOCKS`,
  `Q4G_LIN_AHEAD`, `Q4G_STATE_PREFETCH`, `Q4G_F16_SEGS`, `Q4G_PREP_THREADS`, `Q4G_ATTN_THREADS` set their start
  values; `Q4G_LIN_MULTI` and `Q4G_LIN_STAGE_KB` set the process default of `lin_multi` and `lin_stage_kb`
  (`q4g_nodes.h` `set_lin_multi_default`).

The step of the model (30 Gated DeltaNet layers of 19 nodes, 10 sparse-attention layers of 22, the head of
6): 796 nodes, 796 launches, no host operation, so `run_kernels` runs one graph (and before it `begin_block`
copies the number of kept tokens and the angles of the block to the device). With the sparse attention as a
host function (10 layers of 16 nodes) it was 736 nodes and 11 graphs between 10 host operations.

`board/bench_step` measures the step: whole steps, every launch queued with time marks (`q4g_marks_*`, CUDA
events), every node alone; its options set the options above; `--kinds`, `--tokens` and `--cache-f32` choose
the layers and the cache.

## The state of a sequence

A `SeqState` (`q4g_state.h`) owns the arrays that outlive a block, for all layers, in device memory and in a
host mirror. For every Gated DeltaNet layer: the recurrent state S `[Hv][Dk][Dv]` and the last K - 1 inputs of
the convolution, and behind them the room of a pending block: its inputs of the convolution and its update
terms (`decay`, `k`, `delta`), as in `../core/q4_state.h`.

- A step is bound to one `SeqState` (`Step(shape, n_pos, &state)`). Its nodes read the kept part and write the
  pending part.
- `commit_kernels(k)`, 0 <= k <= M, keeps the first k positions of the pending block: ONE launch for all
  layers (16 blocks per layer). It applies the update terms position after position, with the operations of
  `deltanet_apply` (product, product, sum), and moves the kept rows. `k = 0` launches nothing. Nothing is
  rewound for the dropped positions: a step never writes the kept part.
- A step made with `keep_block` keeps all positions of its block in its state nodes (the same bits as the
  step and `commit(M)`): no commit launch. This is the step for the decoding of single tokens.
- `save_dev` / `load_dev` (and `save_host` / `load_host`): a snapshot is the token count and the kept part as
  plain bytes; a pending block is not part of it.
- `commit_twins` and the mirror do the same work on the host; device and mirror are two runs of the same
  sequence.

For every sparse-attention layer the state holds its cache (`StateShape::attn`, `attn_layers`,
`cache_format`): the keys and the values of every token `[max_tokens][kv_dim]`, the key of every complete
group of R tokens `[max_tokens / R][Di]`, all three in binary16 (`ATTN_F16`, the default) or float32
(`ATTN_F32`), and the raw keys of the tokens of the unfinished group, then of the block `[R - 1 + 8][Di]`
float32. `max_tokens` is the room of the cache, fixed when the state is made (2 KB of keys and values per
token and layer in binary16 at the sizes of the model: 10 layers of 16,384 tokens are 336 MB).

- The prep node of a block writes the keys and values of its tokens into their rows (the rows after the kept
  ones), the keys of the groups that become complete in the block, and the raw keys of the block. A commit of
  k positions only moves the raw keys of the unfinished group to the front (blocks of the same commit
  launch); keys, values and group keys just grow: the rows of dropped positions are written again by the next
  block. With `keep_block` the prep node moves the raw keys itself.
- Every attention node reads the number of kept tokens from device memory (`attn_info`); `begin_block`
  (called by `run_kernels` and `run_twins`) writes it, with the table of the angles of the rotation of the
  block's tokens, before the launches: the grids do not depend on the length of the sequence, so one recorded
  graph serves every step. `begin_block` writes both into pinned memory; the copies to the device are the
  first nodes of the step's graph (or stream-ordered copies before the launches): no wait.
- The n-gram layer (`add_ple`): the digit planes of its table rows, `key_proj` and `value_proj` as one linear
  node, the gate node (norms, gate, the input of the convolution into a ring of rows), the convolution node;
  the ring needs no commit work. `add_argmax` puts the index of the largest logit of each position into
  `argmax_index`; `add_upload`/`add_download` put copies between pinned memory and step buffers into the list,
  so one graph does a whole token and the host waits once.
- A snapshot holds the kept rows of the cache: keys and values of every token, the complete group keys, the
  raw keys of the unfinished group. `set_tokens` sets the count without a block (tests, benchmarks).

The state of the n-gram layer is the next entry of the same object: more fields of `StateShape`, more arrays,
one more kind of block in the commit launch, one more part of a snapshot.

## How to add a node

A new matrix needs no new kernel: it is one more part of a linear node in `q4g_step.cpp` (`lin_tiled_part`,
`lin_f16_part`; a part can take its matrix and its vectors from the work list of the experts).
A new prep node is a local change in six places:

1. `q4g_nodes.h`: the argument struct. Its comment is the specification: every float32 operation in its
   order. Declare `launch_<node>` and `twin_<node>`.
2. `q4g_prep.cuh`: the body, a `__device__ __forceinline__` function of (arguments, block index, block count)
   that does not read `blockIdx` or `gridDim`, and the one-line `__global__` kernel that calls it.
3. `q4g_host.cu`: `launch_<node>`: the checks of the arguments and the grid.
4. `q4g_nodes_twin.cpp`: `twin_<node>`: a plain loop over the same argument struct, the same operations in
   the same order.
5. `q4g_step.h`: a line in `Q4G_STEP_BUFFERS` for every new buffer. `q4g_step.cpp`: one `add(...)` at the
   place of the node in `add_layer`, `add_delta_layer` or `add_final_head`. A node that works on the state of
   the sequence takes its arrays from `SeqState::layer` and tells the state that it has run (`block_done`).
6. Tests: `t10_nodes` and `t12_step` run every node of a step, so they cover the new node without a change,
   as long as `scramble` in `tests/test_nodes.cpp` gives the buffers that the node reads contents that fit
   together (planes of a vector, a work list of a selection). If `../core` has the operation, compare the
   twin with it in `tests/test_ops_ref.cpp`. Then break the node once and see the tests fail.

Rules for the body of a node:

- Only operations whose result IEEE 754 fixes, in the written order: add, multiply, divide, `sqrtf`, an
  explicit `fmaf`, the functions of `q4g_math.h`. No call to a math library.
- A sum over a vector is a "lane sum" (`q4g_nodes.h`) that one warp computes; a maximum is a maximum of
  integers. Then the result does not depend on the size of a block. No reduction runs over positions.
- A thread reads what another thread of the block wrote only after a `__syncthreads()` that follows the
  write, and overwrites it only after a `__syncthreads()` that follows the last read.
- When the next linear node reads the result, the body ends with `q4g_finish_planes`.

## Build and test

    cmake -S gpu -B gpu/build -DQ4G_CUDA_ROOT=<CUDA toolkit> -DQ4G_LEAD_EMU=<emu_i4_mma.py>
    cmake --build gpu/build -j
    ctest --test-dir gpu/build --output-on-failure

Both options can be left out; their tests are then left out too. g++ 13 (for `_Float16`), cmake 3.16 or later,
Python with numpy for two tests. `t11` builds `q4_ops.cpp`, `q4_tensor.cpp` and `q4_file.cpp` of `../core`.

| Test | What it checks |
|---|---|
| `t0_emulator` | the emulator: CUDA names, shuffles, shared memory, the aborts, the launch orders; tickets give the start order in any launch order; a wait for a block that has not run aborts |
| `t1_mma` | both emulated `mma` operations against a plain integer matrix product |
| `t1_mma_lead_crosscheck` | the 4-bit operation and the `i4t` blocks against the first prototype (`Q4G_LEAD_EMU`) |
| `t2_tiles`, `t2_tiles_numpy` | round trips, places of single weights, C++ bytes = numpy bytes |
| `t3_planes` | digit planes: kernel = twin, digits rebuild the integers, special vectors |
| `t4_lin_tc4`, `t5_lin_tc8`, `t6_lin_f16` | kernel = twin bit for bit over shapes, vector counts and work splits; twin against a float64 reference; `t6`: column segments 1 to 32, a row whose sum depends on the segments, the default segments and warps |
| `t7_schedule` | the kernels of single operations, and a kernel that writes the digit planes of two vectors in one body, give the same bits when blocks, threads and warps run in other orders |
| `t8_check_sass` | `tools/check_sass.sh` (`Q4G_CUDA_ROOT`): the machine code, and the registers and shared memory of every kernel against the threads and blocks it is launched with |
| `t9_math` | `q4g_math.h`: the error against float64 as a table with limits, special values, kernel = host bits (a NaN equals a NaN: its payload bits are not specified). `test_math --all` measures over every float32 number (11 minutes) |
| `t10_nodes` | every node alone on random buffers of many kinds: kernel = twin for 1 to 8 positions, three shapes, several block sizes, 7 other launch orders; the router with equal logits; the work list; the state node and the commit node over five more sets of Gated DeltaNet sizes, with and without `keep`; the linear nodes with loads one group ahead and the state node with its prefetch of S; every launch that starts a prefetch node (scrambled buffers, all launch orders, small and large prefetches, 1 to 3 blocks) = its twin; the gate and convolution nodes of the n-gram layer (1 to 8 positions, start of the sequence and later, other launch orders); the argmax node (ties, both zeros, NaN, infinities, other splits of the vocabulary; the counters back at 0) = twin = a plain scan |
| `t11_ops_reference` | the twins against `op_hc_read`, `op_hc_write`, `moe_route`, `op_moe`, `op_final_head` of `../core` on the same weights as float32 matrices: each operation within 1e-5, two layers and the head within 5e-5 (largest difference over largest magnitude of a vector); the same experts in the same order, but for a position where two of the nine largest probabilities are closer than 1e-4 of their size; equal logits at the edge of the top 8. The Gated DeltaNet against `op_deltanet` on a kept state and kept rows that are not zero: the rows, `decay`, `k`, `delta`, `y` of every block and S after the commit within 1e-5; the commit twin = `deltanet_apply` bit for bit; sequences of blocks, and whole layers with the final head, each side on its own state, within 5e-5. The gate and convolution twins of the n-gram layer against `op_ple` over sequences of blocks with dropped blocks between them, within 1e-5 |
| `t12_step` | models of layers with the Gated DeltaNet and layers with a host function, and the final head: every buffer and the state after every node, the commit; the two executors; a model without any host function; a position gives the same bits in every block; refused shapes; the node list for the sizes of the model; the launch options (prefetch nodes of several sizes and grids, graphs, loads one group ahead, the prefetch of S) for 1, 3 and 8 positions, run twice: every buffer and the state = the nodes without them and the twins; the node, launch and prefetch counts of the 40-layer model |
| `t13_real_sizes` | the row and column counts of the model: 8 positions through a Gated DeltaNet layer, a layer with a host function and the final head for two of them, then the commit of 5 positions; 1 position through a Gated DeltaNet layer that keeps its block, and the head; every buffer after every node. 2.5 GB of memory, about half a minute |
| `t14_state` | the state of a sequence: a position of a block has its bits of every shorter block; `commit(k)` with k < M, then a new block, against the block of only k positions; a step that keeps its block against the step and the commit; snapshot, run on, restore, run again; `commit(0)`; what a commit refuses; device and mirror over a sequence; a block of 8 with `commit(8)` against 8 blocks of one with `commit(1)`: the largest difference after 8, 64 and 512 positions |
| `t15_attn` | the sparse attention: models with a Gated DeltaNet layer, a sparse-attention layer and the final head (no host function), every buffer and the state after every node, blocks of 1 to 8 on caches below the budget, across it inside the block and far above it, every `pos0 % R`, three shapes (R = 4, 2, 3; one without rotation), both cache formats, steps that keep their block, 6 thread counts, group keys that repeat; the commit in both memories; the attention nodes in 6 other launch orders; the chosen groups = `stable_topk` of `../core` on the scores; the select node on scores with exact ties, NaN, infinities and both zeros. The twins against `op_sparse_attn` with the float32 cache: blocks on random caches and sequences from the empty cache (each side its own cache): keys, values, raw and group keys, scores and y within 1e-5; the same groups unless the B-th and (B+1)-th scores are nearer than 1e-4 (counted). The binary16 cache against float32 (reported). A position does not depend on later positions; `commit(k < M)` then a block = a block of k, its commit, the block; `keep_block` = step and commit; snapshot and restore; refusals; blocks of 8 against blocks of 1 (bits reported) |
| `t16_model`, `t16_model_draft_*` | the model of `tests/make_model_files.py` (8 layers, n-gram layers at 1 and 5) from its files against the reference of `../core`: the same 41 next tokens, logits within 5e-5 (float32 cache) or 2e-3 (binary16); the token id of the argmax node = the host argmax of the logits; reset, profiling, refusals; the legacy path. `draft right/wrong/random`: draft and verify with blocks of 8 equals plain greedy decoding over 61 tokens; replaying the kept blocks (with `commit`, and with `keep`) gives the same bits; the rules of a pending block |
| `t16_model_prefix` | the same model, float32 cache: `eval` (steps without the head but the last) = the same blocks with the head, same bits; a state file: load, then 5 tokens = without save and load, same bits, also in another `Model`; refusals (cut file, bad magic, pending block, other cache format); `eval_prefix` with snapshots every 16 tokens: the kept sequence + 6 tokens (48 reused), a sequence leaving it after 37 tokens (32 reused from a snapshot), a state file with its snapshots in another `Model` (16 reused), 80 then 70 tokens with at most 3 snapshots, nothing in common (reset), the same sequence twice: each = the same tokens from the empty sequence with the same eval calls, same bits; against `../core` within 5e-5 (measured 2.3e-6) |

| `t17_decode` | without a model: the lookup source against a brute-force search on random texts (every prefix, every match length, most recent and first occurrence, with and without the periodic continuation); no allocation in append, propose and the decoder; its counts on a periodic text; capacity; the policy (no drafts, q = 1, q = 0, the marginal criterion against the ratio criterion at a high run rate, fixed blocks, the limit, the running estimate and its exploration); the decoder on known texts gives the text for five policies |
| `t17_decode_model` | the decoder on the model of `t16`: no source (only steps of one token), the lookup source seeded with a changed copy of the answer (its q; the running estimate), an oracle source (adaptive, fixed 8, fixed 3): every run gives the 32 tokens of plain greedy decoding |
| `t19_wide` | the wide prompt step: the group node (kernel = twin = the work lists of blocks of 8, 1 to 256 positions, up to 1,000 experts); the wide linear node (i8t, i4t, binary16, 1 to 40 vectors, expert lists) = twin = `launch_linear` per 8 vectors; refusals; a wide step of 21, 13, 8 and 1 positions (Gated DeltaNet, n-gram layer, attention, write), with the old and the new nodes, node by node and whole, = twins = steps of 8 with `keep` one after another: streams, state and ring, same bits |
| `t19_gemm` | the matrix node (`q4g_gemm_kernel`) = `twin_gemm` = `launch_linear` per 8 vectors: i8t, i4t, binary16 parts, 1 to 40 vectors, expert lists with entries of 16; the group list with these entries; refusals. Same bits |
| `t19_wide_model`, `t19_wide_snap`, `t19_wide_mtp` | `q4g::Model` with `prompt_block` 256 / 128 / 120 / 72 / 48 / 16 against 0 (steps of 8) on the model of `t16`: prompts of 16 to 300 tokens in one or more calls (also `eval_more` parts with no head), the logits, next tokens, saved state and 4 generated tokens; snapshots every 16 and 32 with `eval_prefix`; with the draft module attached (`mtp18`): module state, rows, drafts and draft logits. All the same bits |

Sanitizers: `cmake -S gpu -B gpu/build-asan -DQ4G_SANITIZE=ON` builds everything with the address and
undefined-behaviour sanitizers. The fibers are announced to the address sanitizer, which still prints one
warning line about `swapcontext` per program. The tests are much slower in this build; `t13` is left out.

## The arithmetic

Kernels, twins and the device give the same bits because every float32 operation is fixed:
`-ffp-contract=off` for host code, `--fmad=false` for nvcc (only an explicit `fmaf` fuses), and the nvcc
defaults `--prec-div=true --prec-sqrt=true` (division and square root round as IEEE 754 says). No fast-math
option on either side. `q4g_math.h` holds the elementary functions; measured over all float32 arguments:
`q4g_exp` at most 1.06 units in the last place, `q4g_sigmoid` 2.41, `q4g_silu` 3.20 (for x >= -87; below that
the absolute error is at most 1.4e-43), `q4g_softplus` 2.80. `q4g_softplus(x)` is x itself, bit for bit, for
every x > 20, where the reference of the model switches to x.

A block of M positions and M blocks of one position do not give the same bits in the Gated DeltaNet: inside a
block the state node carries the positions before a position as sums of products of their update terms, and
does not read an updated S. Measured (`t14_state`, largest difference over largest magnitude, blocks of 8
with `commit(8)` against blocks of 1 with `commit(1)`, two shapes): after 8, 64 and 512 positions y differs
by at most 2.4e-7, 2.7e-7 and 4.6e-7, and S by at most 1.2e-7, 2.2e-7 and 2.3e-7.

The sparse attention gives the same bits for a block of 8 with `commit(8)` and 8 blocks of one (`t15_attn`, 96
and 120 positions, y and the cache). Against `op_sparse_attn` of `../core` with the float32 cache
(`t15_attn`, largest difference over largest magnitude): keys 3.8e-7, values 3.0e-7, raw keys 2.8e-7, group
keys 3.8e-7, y 6.6e-7 (blocks on random caches), y 5.9e-7 (sequences from the empty cache); the scores 1.5e-7
of the largest sum of the magnitudes of their terms (a score is a sum that cancels). The chosen groups were
those of `stable_topk` on the reference's scores at every position, also where the B-th and (B+1)-th score were
nearer than 1e-4 (48 of 412 positions that chose; there y is not compared). The binary16 cache moves y by up
to 6.4e-4 against the float32 cache on the same sequences. The attend node alone at the model's sizes (a cache
of 16,384 tokens, chunks of 65 and 96 tokens) differs from a softmax in double precision on the same cache by
at most 6.8e-7 of the largest value of a head.

## The device build

Not made here (no GPU, compile only): `nvcc -arch=sm_87 -O3 -std=c++17 --fmad=false` on `q4g_host.cu` and
`q4g_rt_cuda.cu`, a host compiler on the `.cpp` files (`q4g_tiles`, `q4g_twin`, `q4g_nodes_twin`, `q4g_state`,
`q4g_step`). `tools/check_sass.sh <CUDA toolkit>` does the compile of every kernel file and checks the machine
code: `IMMA.16864.S4.S4` and `IMMA.16832.S8.S8` in the linear node, its 16-byte loads as `LDG.E.128`, and the
rounding step of `q4g_exp` as two additions. It also compiles the three test programs below that hold a
kernel. It reads the registers and the static shared memory of every kernel (`cuobjdump -res-usage`) and
fails when a kernel cannot launch with the most threads the host code gives it: every kernel of a node
has `__launch_bounds__(NODE_MAX_THREADS)` (1024 threads, so at most 64 registers), but the linear kernel
`q4g_linear_kernel<ahead>`, which has at most 256 threads: `__launch_bounds__(256, lin_min_blocks(ahead))`
(4 blocks per multiprocessor and 64 registers for ahead 1, 3 blocks and 85 registers for ahead 2). Without
the bound, prep A, prep C and the write took 72 registers and a launch with 1024 threads failed on the board
("too many resources requested for launch"); the emulator cannot show this. It also fails when ptxas spills
registers of any kernel to local memory (`-Xptxas -v`).
The tests use only the host entry points and device memory, so they can run against a device build (`t0`,
`t7` and the launch orders of `t10` are emulator only). `tests/test_mma.cpp`, `tests/test_math.cpp` and
`tests/testcli.cpp` hold their own kernels and compile with `nvcc -x cu`; host code that nvcc compiles needs
`-Xcompiler -ffp-contract=off`. On the device `test_mma` compares the real `mma` instructions with the integer
matrix product, which checks the register layouts on the hardware, and `test_math` compares the bits of
`q4g_math.h`, of the division and of the square root on the device with those of the host.

## Not verified without a GPU

- That the device gives the bits of the emulator: the `mma` register layouts on the hardware, the division
  and the square root of the device, the bit patterns of a NaN result.
- Speed. The work splits, the block sizes of the prep nodes and the grid of the expert nodes are defaults to
  measure. In the loop over the groups of the linear node, the addresses of the digit planes and the partial
  sums of the vectors are in local memory (`LDL`, `STL`), and the words of the planes are read with loads that
  do not name their memory space (`LD`, not `LDG`).
- The state node and the commit node on the device: that their bits are those of the twins (`t10`, `t12`,
  `t13`, `t14` against a device build), and their time. The state node reads S (2 MB per layer) with 16 blocks
  of 256 threads; one thread reads a column of S (128 values, 512 bytes apart).
- The second stream on the device: that the fork and join of the prefetch nodes record into a graph as two
  branches, and what the prefetches gain. The emulator runs launches at once, so the streams change nothing
  there. `board/bench_step` has an option for each launch option.
- The sparse attention on the device: its bits (`t15_attn` against a device build) and its time. `attend` has
  64 blocks per position (chunks of 65 tokens, a counter per position and key/value head picks the block that
  adds the chunks; the counters must be 0 before a launch, `Step` sets them once), 16-byte loads of the key rows
  and 2-byte loads of the values (a warp reads 64 bytes of a row). `begin_block` waits for the stream and copies
  twice per step.
- Draft-and-verify with the lookup source (`q4g_decode.h`) on the real model: its acceptance on the model's own
  output (measured off the board only teacher-forced, on scripted text: `tools/lookup_sim`), the time of the
  host work per step (proposal and policy) and the speed against plain decoding (`board/run_model --draft lookup`).
