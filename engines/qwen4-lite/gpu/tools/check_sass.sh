#!/usr/bin/env bash
# tools/check_sass.sh: the compile-only check of the device side of this folder. It needs a CUDA toolkit, no GPU.
#
#   tools/check_sass.sh <CUDA toolkit directory> [output directory] [arch]
#
# The toolkit directory holds bin/nvcc, bin/cuobjdump and include/. Target architecture defaults to ${ARCH:-sm_87}
# (Orin sm_87 or Hopper sm_90). With nvcc the script compiles
#   - every translation unit of this folder (*.cu), and
#   - every kernel file (*.cuh here and in tests/) as a translation unit of its own,
# disassembles the objects and prints, per kernel, how often the machine instructions of interest appear.
# It also compiles the test programs that hold a kernel and run on a device (tests/*.cpp that include a kernel
# file and do not use the interface of the emulator), host code included.
#
# It fails when
#   - a file does not compile, or nvcc prints a warning (for example about the inline PTX of the tensor-core
#     operations);
#   - a file that uses q4g_mma_s4_k64 has no instruction IMMA.16864.S4.S4, or a file that uses q4g_mma_s8_k32
#     has no instruction IMMA.16832.S8.S8;
#   - in q4g_host.cu, a variant of the kernel of the linear node (q4g_linear_kernel<1>, <2>) lacks one of the
#     two, has fewer than 6 instructions LDG.E.128 (it loads each 16-byte entry of a tile record, 2 blocks in
#     i4t and 4 in i8t, with one load from global memory); the same for the multi-vector kernel
#     (q4g_linear_multi_kernel<1>, <2>, q4g_linear_multi.cuh), which must also hold LDSM (ldmatrix: the
#     planes copied into shared memory) and no local-memory access (LDL, STL) in a loop with a tensor-core
#     operation;
#   - the same for the kernel of the wide prompt step (q4g_linear_wide_kernel<1>, <2>, q4g_wide.cuh) in
#     q4g_wide_kernels.cu and in q4g_wide.cuh as a translation unit of its own;
#   - the matrix node of the wide step (q4g_gemm_kernel, q4g_gemm.cuh) in q4g_wide_kernels.cu and in q4g_gemm.cuh
#     as a translation unit of its own: both tensor-core operations, LDG.E.128, LDSM, and no LDL/STL at all (it
#     launches GEMM_WARPS * 32 threads, 2 blocks per multiprocessor, GEMM_STAGE_BYTES of dynamic shared memory each);
#   - the state node of the wide step (q4g_delta_wide_kernel, q4g_delta_wide.cuh): no LDL/STL at all (it launches up
#     to DELTA_MAX_DIM threads, 2 blocks per multiprocessor, DELTA_MAX_DIM^2 floats of dynamic shared memory each);
#   - the values kernel of the state node in three launches (q4g_delta_values_kernel, q4g_delta_split.cuh): no
#     LDL/STL, at least 1 LDG.E.128 (the copy of the chunk into shared memory) and at least 8 LDS.128 (the keys and
#     queries, 4 floats per load); its resources: DELTA_SPLIT_MAX_COLS
#     threads, 2 blocks, DELTA_SPLIT_DYN_BYTES of dynamic shared memory; the keys kernel
#     DELTA_MAX_DIM threads x 4 blocks, the gate kernel DELTA_GATE_THREADS x 4 blocks;
#   - ptxas spills registers of a kernel to local memory (-Xptxas -v: "N bytes spill stores" with N > 0);
#   - a file that uses the functions of q4g_math.h does not hold the rounding step of q4g_exp,
#     (t + 12582912) - 12582912, as one addition of each sign per conversion to an integer (F2I.TRUNC).
#   - a kernel cannot launch with the most threads that the host code gives it, or the blocks per multiprocessor
#     that its __launch_bounds__ ask for do not fit (cuobjdump -res-usage and -elf of the sm_87 object). The most
#     threads: MAX_BLOCK_WARPS * 32 (q4g_host.h) with LIN_MIN_BLOCKS_AHEAD<n> blocks for q4g_linear_kernel<n> and
#     q4g_linear_multi_kernel<n> and q4g_linear_wide_kernel<n> (its dynamic shared memory, up to Q4G_DYN_SHARED_MAX, is not counted here),
#     NODE_MAX_THREADS (q4g_nodes.h) and one block for the other q4g_*_kernel, 1024 threads and one block for
#     the kernels of the tests. It fails when
#       registers (rounded up to 8) x threads x blocks > 65,536 (the register file of a block and of a
#       multiprocessor), static shared memory > 49,152 bytes (a block), (shared memory + 1,024) x blocks >
#       167,936 bytes (a multiprocessor of the Orin; 1 KB per block is reserved), or the kernel's own most
#       threads (EIATTR_MAX_THREADS, from __launch_bounds__) is below the most threads of the host code.
# Objects, compiler output and listings stay in the output directory (default: build/sass in this folder).
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 3 ]; then
    echo "usage: $0 <CUDA toolkit directory> [output directory] [arch]" >&2
    exit 2
fi
dev_gpu="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${GPU:-}" ] && [ -f "$GPU/q4g_rt.h" ]; then
    gpu="$(cd "$GPU" && pwd)"
elif [ -f "$dev_gpu/q4g_rt.h" ]; then
    gpu="$dev_gpu"
else
    echo "check_sass: q4g_rt.h not found in $dev_gpu" >&2
    exit 2
fi
gpu_tests="${GPU_TESTS:-$dev_gpu/tests}"
nv="$1"
out="${2:-$dev_gpu/build/sass}"
arch="${3:-${ARCH:-sm_87}}"
is_sm90=0
case "$arch" in
    sm_9*) is_sm90=1 ;;
esac
nvcc="$nv/bin/nvcc"
cuobjdump="$nv/bin/cuobjdump"
if [ ! -x "$nvcc" ] || [ ! -x "$cuobjdump" ]; then
    echo "check_sass: no bin/nvcc or bin/cuobjdump in $nv" >&2
    exit 2
fi
mkdir -p "$out"
gpu_tests_parent="$(cd "$gpu_tests/.." && pwd)"
# -I$gpu_tests_parent resolves `#include "tests/..."`, -I$gpu/emu resolves any legacy `#include "../q4g_*.h"`.
flags=(-arch="$arch" -O3 -std=c++17 --fmad=false "-I$nv/include" "-I$gpu" "-I$gpu/emu" "-I$gpu_tests" "-I$gpu_tests_parent")

echo "check_sass: $("$nvcc" --version | grep -i 'release' || echo 'nvcc, version unknown')"
echo "check_sass: nvcc ${flags[*]:0:4} -c <file>"

# Per kernel of a listing: the instructions of interest. Prints "<kernel> <S4 count> <S8 count> <LDG.E.128
# count>" lines to fd 3.
count_instructions='
function demangle_fn(s,    p, len, id) {
    if (s ~ /^_ZN/) {
        p = 4; id = ""
        while (p <= length(s) && substr(s, p, 1) ~ /[0-9]/) {
            len = 0
            while (p <= length(s) && substr(s, p, 1) ~ /[0-9]/) { len = len * 10 + (substr(s, p, 1) + 0); p++ }
            id = substr(s, p, len); p += len
        }
        if (id != "") return id
    } else if (match(s, /^_Z[0-9]+/)) {
        return substr(s, RLENGTH + 1, substr(s, 3, RLENGTH - 2) + 0)
    }
    return s
}
function flush() {
    if (fn == "") return
    printf "    %-22s %5d instructions:", fn, total
    printf " IMMA.16864.S4.S4 %d, IMMA.16832.S8.S8 %d, HMMA.16816.F32 %d, LDG.E.128 %d, SHFL %d, BAR.SYNC %d, local memory LDL %d STL %d\n",
           s4, s8, hmma, wide, shfl, bar, ldl, stl
    printf "%s %d %d %d %d %d\n", fn, s4, s8, wide, ldl + stl, hmma > "/dev/fd/3"
}
/Function :/ {
    flush()
    fn = demangle_fn($3)
    total = s4 = s8 = hmma = wide = shfl = bar = ldl = stl = 0
    next
}
/^[ \t]*\/\*[0-9a-f]+\*\/[ \t]+[@A-Z]/ {
    total++
    if ($0 ~ /IMMA\.16864\.S4\.S4([. \t]|$)/) s4++
    if ($0 ~ /IMMA\.16832\.S8\.S8([. \t]|$)/) s8++
    if ($0 ~ /HMMA\.16816\.F32/) hmma++
    if ($0 ~ /LDG\.E(\.[A-Z0-9]+)*\.128([. \t]|$)/) wide++
    if ($0 ~ / SHFL\./) shfl++
    if ($0 ~ / BAR\.SYNC/) bar++
    if ($0 ~ / LDL[. ]/) ldl++
    if ($0 ~ / STL[. ]/) stl++
}
END { flush() }'

# The thread number of q4g_nodes.h.
nodes_h="$gpu/q4g_nodes.h"
const() {
    local v
    v=$(grep -o -E "\b$1 = [0-9]+" "$nodes_h" | head -n 1 | grep -o -E '[0-9]+$' || true)
    if [ -z "$v" ]; then
        echo "check_sass: no constant $1 in q4g_nodes.h" >&2
        exit 2
    fi
    echo "$v"
}
node_max_threads=$(const NODE_MAX_THREADS)
lin_blocks1=$(const LIN_MIN_BLOCKS_AHEAD1)
lin_blocks2=$(const LIN_MIN_BLOCKS_AHEAD2)
if [ "$is_sm90" -eq 1 ]; then
    lin_blocks1=2
    lin_blocks2=2
fi
lin_threads=$(( $(grep -o -E '\bMAX_BLOCK_WARPS = [0-9]+' "$gpu/q4g_host.h" | grep -o -E '[0-9]+$') * 32 ))
gemm_threads=$(( $(grep -o -E '\bGEMM_WARPS = [0-9]+' "$gpu/q4g_wide_nodes.h" | grep -o -E '[0-9]+$') * 32 ))
delta_dim=$(const DELTA_MAX_DIM)
attn_wide_threads=$(const ATTN_WIDE_THREADS)
dyn_max=$(( $(grep -o -E 'Q4G_DYN_SHARED_MAX = [0-9]+ \* 1024' "$gpu/q4g_rt.h" | grep -o -E '[0-9]+' | head -n 1) * 1024 ))
dyn_max_sm90=$(( $(grep -o -E 'Q4G_DYN_SHARED_MAX_SM90 = [0-9]+ \* 1024' "$gpu/q4g_rt.h" | grep -o -E '[0-9]+' | head -n 1) * 1024 ))
# The calls of q4g_dyn_shared_allow must ask for the bytes that the resource rules below check.
for want in 'q4g_dyn_shared_allow(q4g_linear_multi_kernel<1>, q4g_dyn_shared_max())' 'q4g_dyn_shared_allow(q4g_linear_multi_kernel<2>, q4g_dyn_shared_max())' \
            'q4g_dyn_shared_allow(q4g_attn_scores_tiled_kernel, ATTN_TILED_BYTES)' \
            'q4g_dyn_shared_allow(q4g_attn_fused8_kernel, ATTN_F8_DYN_BYTES)' \
            'q4g_dyn_shared_allow(q4g_linear_wide_kernel<1>, Q4G_DYN_SHARED_MAX)' 'q4g_dyn_shared_allow(q4g_linear_wide_kernel<2>, Q4G_DYN_SHARED_MAX)' \
            'q4g_dyn_shared_allow(q4g_gemm_kernel, GEMM_STAGE_BYTES)' 'q4g_dyn_shared_allow(q4g_delta_wide_kernel, DELTA_WIDE_DYN_BYTES)' \
            'q4g_dyn_shared_allow(q4g_delta_values_kernel, DELTA_SPLIT_DYN_BYTES)' \
            'q4g_dyn_shared_allow(q4g_fread_kernel<2>, fread_dyn_bytes(16))' \
            'q4g_dyn_shared_allow(q4g_fread_kernel<4>, fread_dyn_bytes(32))' \
            'q4g_dyn_shared_allow(q4g_fread_kernel<8>, fread_dyn_bytes(64))'; do
    if ! grep -q -F "$want" "$gpu/q4g_host.cu" "$gpu/q4g_wide_kernels.cu" "$gpu/q4g_fread_kernels.cu"; then   # no pipe: grep -q ends early, cat would fail under pipefail
        echo "check_sass: the host code does not call $want" >&2
        exit 1
    fi
done
if ! grep -q -F 'DELTA_WIDE_DYN_BYTES = 4 * DELTA_MAX_DIM * DELTA_MAX_DIM;' "$gpu/q4g_wide_nodes.h" ||
   ! grep -q -F 'GEMM_STAGE_BYTES = GEMM_VEC * 512 * GEMM_CHUNK_GROUPS;' "$gpu/q4g_wide_nodes.h" ||
   ! grep -q -F 'DELTA_SPLIT_MAX_COLS = DELTA_MAX_DIM;' "$gpu/q4g_wide_nodes.h" ||
   ! grep -q -F 'DELTA_SPLIT_DYN_BYTES = 4 * (DELTA_MAX_DIM * (DELTA_MAX_DIM + 2 * MAX_VEC) + MAX_VEC * MAX_VEC + 2 * MAX_VEC);' "$gpu/q4g_wide_nodes.h" ||
   ! grep -q -F 'ATTN_TILED_GROUPS = 64, ATTN_TILED_SPLIT = 4, ATTN_TILED_ROW = 129;' "$gpu/q4g_attn.cuh" ||
   ! grep -q -F 'ATTN_F8_DYN_BYTES = 4 * 8 * 2 * 32 * sizeof(uint4);' "$gpu/q4g_attn_dense.cuh" ||
   ! grep -q -F 'constexpr int MAX_VEC = 8;' "$gpu/q4g_host.h"; then
    echo "check_sass: DELTA_WIDE_DYN_BYTES, GEMM_STAGE_BYTES, ATTN_TILED_BYTES or ATTN_F8_DYN_BYTES is not the value that the resource rules use" >&2
    exit 1
fi
if [ "$(cat "$gpu/q4g_host.cu" "$gpu/q4g_wide_kernels.cu" "$gpu/q4g_fread_kernels.cu" | grep -o 'q4g_dyn_shared_allow(' | wc -l | tr -d ' ')" != 12 ]; then
    echo "check_sass: a call of q4g_dyn_shared_allow that the resource rules do not know" >&2
    exit 1
fi
delta_split_cols=$delta_dim   # DELTA_SPLIT_MAX_COLS = DELTA_MAX_DIM (checked below)
delta_split_dyn=$(( 4 * (delta_dim * (delta_dim + 16) + 64 + 16) ))   # DELTA_SPLIT_DYN_BYTES with MAX_VEC 8
delta_gate_threads=$(grep -o -E '\bDELTA_GATE_THREADS = [0-9]+' "$gpu/q4g_wide_nodes.h" | grep -o -E '[0-9]+$')
gemm_stage=$(( $(grep -o -E '\bGEMM_VEC = [0-9]+' "$gpu/q4g_wide_nodes.h" | grep -o -E '[0-9]+$') * 512 * $(grep -o -E '\bGEMM_CHUNK_GROUPS = [0-9]+' "$gpu/q4g_wide_nodes.h" | grep -o -E '[0-9]+$') ))

# Per kernel of "cuobjdump -res-usage" (and the EIATTR_MAX_THREADS of "cuobjdump -elf", in the file of -v elf):
# registers, shared memory, the threads and blocks it must allow; prints a line per kernel and the failures.
check_resources='
function hex(t,    i, d, n) {   # "0x100" -> 256 (mawk has no strtonum)
    n = 0; t = tolower(t); sub(/^0x/, "", t)
    for (i = 1; i <= length(t); i++) { d = index("0123456789abcdef", substr(t, i, 1)) - 1; if (d < 0) break; n = n * 16 + d }
    return n
}
function demangle_fn(s,    p, len, id) {
    if (s ~ /^_ZN/) {
        p = 4; id = ""
        while (p <= length(s) && substr(s, p, 1) ~ /[0-9]/) {
            len = 0
            while (p <= length(s) && substr(s, p, 1) ~ /[0-9]/) { len = len * 10 + (substr(s, p, 1) + 0); p++ }
            id = substr(s, p, len); p += len
        }
        if (id != "") return id
    } else if (match(s, /^_Z[0-9]+/)) {
        return substr(s, RLENGTH + 1, substr(s, 3, RLENGTH - 2) + 0)
    }
    return s
}
BEGIN {
    while ((getline line < elf) > 0) {
        if (line ~ /^\.nv\.info\./) { fn = substr(line, 10); continue }
        if (line ~ /EIATTR_MAX_THREADS/) want = 1
        else if (want && line ~ /Value:/) { split(line, v, " "); max_threads[fn] = hex(v[2]); want = 0 }
    }
}
/Function / {
    mangled = $2; sub(/:$/, "", mangled)
    name = demangle_fn(mangled)
    next
}
/REG:/ {
    reg = shared = 0
    for (i = 1; i <= NF; i++) {
        if ($i ~ /^REG:/) reg = substr($i, 5) + 0
        if ($i ~ /^SHARED:/) shared = substr($i, 8) + 0
    }
    threads = 1024; blocks = 1; label = name; dyn = 0; attr = 0
    variant = ""
    if (mangled ~ /ILi[0-9]+E/) {   # a template on a number: name<number>
        variant = mangled; sub(/^.*ILi/, "", variant); sub(/E.*$/, "", variant)
        label = name "<" variant ">"
    }
    if (name == "q4g_linear_kernel" || name == "q4g_linear_multi_kernel" || name == "q4g_linear_wide_kernel") { threads = lin_threads; blocks = variant == "2" ? lin_blocks2 : lin_blocks1 }
    else if (name == "q4g_gemm_kernel") { threads = gemm_threads; blocks = 2; dyn = gemm_stage; attr = gemm_stage }
    else if (name == "q4g_attn_scores_tiled_kernel") { threads = 256; blocks = 1; dyn = 49408; attr = 49408 }
    else if (name == "q4g_attn_dense_scores_kernel" || name == "q4g_attn_dense_softmax_kernel" || name == "q4g_attn_dense_values_kernel") { threads = 256; blocks = 1 }
    else if (name == "q4g_attn_fused8_kernel") { threads = 256; blocks = 2; dyn = 32768; attr = 32768 }
    else if (name == "q4g_fread_kernel") { threads = 256; blocks = 1; vec = (variant + 0) * 8; dyn = vec * 1088; attr = dyn }
    else if (name == "q4g_fread_dense_kernel") { threads = 256; blocks = 1; vec = (variant + 0) * 8; dyn = vec * 1088 }
    else if (name == "q4g_dread_kernel") { threads = 256; blocks = 1 }
    else if (name == "q4g_delta_wide_kernel") { threads = delta_dim; blocks = 2; dyn = delta_dim * delta_dim * 4; attr = dyn }
    else if (name == "q4g_delta_keys_kernel") { threads = delta_dim; blocks = 4 }
    else if (name == "q4g_delta_values_kernel") { threads = delta_split_cols; blocks = 2; dyn = delta_split_dyn; attr = dyn }
    else if (name == "q4g_delta_gate_kernel") { threads = delta_gate_threads; blocks = 4 }
    else if (name == "q4g_dflash2_qk_norm_rope_kv_kernel" || name == "q4g_dflash2_gqa_combine_kernel") { threads = 128; blocks = 1 }
    else if (name ~ /^q4g_dflash2_.*_kernel$/) { threads = 256; blocks = 1 }
    else if (name ~ /^q4g_.*_kernel$/) threads = node_threads
    is_sm90 = (arch ~ /^sm_9/)
    is_sm89 = (arch ~ /^sm_8[69]/)
    smem_block_max = is_sm90 ? 232448 : (is_sm89 ? 101376 : 166912)
    smem_sm_max = is_sm90 ? 233472 : (is_sm89 ? 102400 : 167936)
    dyn_max_arch = is_sm90 ? dyn_max_sm90 : (is_sm89 ? 88 * 1024 : dyn_max)
    if (name == "q4g_linear_multi_kernel") attr = dyn_max_arch
    if (name == "q4g_linear_wide_kernel") attr = is_sm89 ? dyn_max_arch : dyn_max
    sm_blocks = is_sm89 ? 1 : blocks
    rounded = int((reg + 7) / 8) * 8
    printf "    %-22s registers %3d, shared %6d bytes, %4d threads x %d block%s: %6d registers, %6d bytes of shared memory\n",
           label, reg, shared, threads, blocks, blocks == 1 ? " " : "s", rounded * threads * blocks, (shared + dyn + 1024) * sm_blocks
    if (rounded * threads * blocks > 65536) printf "    FAILED: %s: %d registers x %d threads x %d blocks > 65536\n", label, rounded, threads, blocks
    if (shared > 49152) printf "    FAILED: %s: %d bytes of static shared memory > 49152\n", label, shared
    # cudaFuncSetAttribute(MaxDynamicSharedMemorySize, attr) fails ("invalid argument") when static + attr is
    # more than the device allows per block (sm_89: 99 KB = 101376; sm_87: 163 KB = 166912; sm_90: 227 KB = 232448).
    if (shared + attr > smem_block_max) printf "    FAILED: %s: %d bytes static + %d bytes asked by q4g_dyn_shared_allow > %d per block\n", label, shared, attr, smem_block_max
    if ((shared + dyn + 1024) * sm_blocks > smem_sm_max) printf "    FAILED: %s: (%d + %d + 1024) bytes x %d blocks > %d\n", label, shared, dyn, sm_blocks, smem_sm_max
    if ((mangled in max_threads) && max_threads[mangled] < threads)
        printf "    FAILED: %s: __launch_bounds__ allow %d threads, the host code launches up to %d\n", label, max_threads[mangled], threads
}'

failed=0
fail() {
    echo "    FAILED: $1"
    failed=1
}

# check <name shown> <source to compile> <source whose text says which operations are used>
check() {
    local name="$1" source="$2" text="$3"
    local base="$out/$(basename "$source" .cu)"
    echo "$name"
    if ! "$nvcc" "${flags[@]}" -Xptxas -v -c "$source" -o "$base.o" > "$base.ptxas" 2>&1; then
        cat "$base.ptxas"
        fail "nvcc does not compile it"
        return
    fi
    grep -v 'ptxas info' "$base.ptxas" > "$base.log" || true
    if [ -s "$base.log" ]; then
        cat "$base.log"
        if grep -qi 'warning' "$base.log"; then fail "nvcc prints a warning"; fi
    fi
    while IFS= read -r line; do fail "registers spilled: $line"; done < <(awk '
        /Compiling entry function/ { fn = $0; sub(/^.*function \047/, "", fn); sub(/\047.*$/, "", fn) }
        /bytes spill stores/ { for (i = 1; i < NF; i++) if ($(i + 1) == "bytes" && $(i + 2) == "spill" && $(i + 3) == "stores" && $i + 0 > 0) print fn ": " $i " bytes" }
        ' "$base.ptxas")
    if ! "$cuobjdump" -sass "$base.o" > "$base.sass" 2> "$base.objdump.log"; then
        cat "$base.objdump.log"
        fail "cuobjdump cannot read the object"
        return
    fi
    awk "$count_instructions" "$base.sass" 3> "$base.counts"
    if [ ! -s "$base.counts" ]; then echo "    no kernel"; fi
    if ! "$cuobjdump" -res-usage "$base.o" > "$base.res" 2>> "$base.objdump.log" ||
        ! "$cuobjdump" -elf "$base.o" > "$base.elf" 2>> "$base.objdump.log"; then
        cat "$base.objdump.log"
        fail "cuobjdump cannot read the resources of the object"
        return
    fi
    awk -v elf="$base.elf" -v arch="$arch" -v node_threads="$node_max_threads" -v lin_threads="$lin_threads" -v lin_blocks1="$lin_blocks1" \
        -v lin_blocks2="$lin_blocks2" -v dyn_max="$dyn_max" -v dyn_max_sm90="$dyn_max_sm90" -v gemm_threads="$gemm_threads" -v gemm_stage="$gemm_stage" -v delta_dim="$delta_dim" -v delta_split_cols="$delta_split_cols" -v delta_split_dyn="$delta_split_dyn" -v delta_gate_threads="$delta_gate_threads" -v attn_wide_threads="$attn_wide_threads" \
        "$check_resources" "$base.res" > "$base.resources"
    grep -v 'FAILED' "$base.resources" || true
    while IFS= read -r line; do fail "${line#*FAILED: }"; done < <(grep 'FAILED' "$base.resources" || true)

    local s4 s8
    s4=$(awk '{ n += $2 } END { print n + 0 }' "$base.counts")
    s8=$(awk '{ n += $3 } END { print n + 0 }' "$base.counts")
    if [ "$is_sm90" -eq 1 ]; then
        if grep -q 'q4g_mma_s4_k64 *(' "$text" && [ "$s8" -lt 2 ]; then fail "no IMMA.16832.S8.S8 pair for q4g_mma_s4_k64 on $arch"; fi
    else
        if grep -q 'q4g_mma_s4_k64 *(' "$text" && [ "$s4" -eq 0 ]; then fail "no IMMA.16864.S4.S4"; fi
    fi
    if grep -q 'q4g_mma_s8_k32 *(' "$text" && [ "$s8" -eq 0 ]; then fail "no IMMA.16832.S8.S8"; fi
    if grep -q -E 'q4g_(exp|sigmoid|silu|softplus) *\(' "$text"; then
        local up down ints
        up=$(grep -c -E 'FADD [^;]*, 12582912([ ;]|$)' "$base.sass" || true)
        down=$(grep -c -E 'FADD [^;]*, -12582912([ ;]|$)' "$base.sass" || true)
        ints=$(grep -c -E 'F2I\.TRUNC' "$base.sass" || true)
        echo "    q4g_exp: $ints conversions to an integer, $up additions of 12582912, $down of -12582912"
        if [ "$ints" -eq 0 ] || [ "$up" -ne "$ints" ] || [ "$down" -ne "$ints" ]; then
            fail "the rounding step of q4g_exp is not one addition of each sign per conversion"
        fi
    fi
    if [ "$name" = "q4g_host.cu" ]; then
        local variants
        variants=$(awk '$1 == "q4g_linear_kernel" { n++ } END { print n + 0 }' "$base.counts")
        if [ "$variants" -ne 2 ]; then fail "$variants variants of q4g_linear_kernel, not 2"; fi
        if [ "$is_sm90" -eq 1 ]; then
            awk '$1 == "q4g_linear_kernel" && $3 < 3 { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_kernel lacks IMMA.16832.S8.S8 on $arch"
        else
            awk '$1 == "q4g_linear_kernel" && $2 == 0 { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_kernel has no IMMA.16864.S4.S4"
            awk '$1 == "q4g_linear_kernel" && $3 == 0 { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_kernel has no IMMA.16832.S8.S8"
        fi
        awk '$1 == "q4g_linear_kernel" && $4 < 6 { bad = 1 } END { exit bad }' "$base.counts" ||
            fail "a q4g_linear_kernel has fewer than 6 LDG.E.128"
        variants=$(awk '$1 == "q4g_linear_multi_kernel" { n++ } END { print n + 0 }' "$base.counts")
        if [ "$variants" -ne 2 ]; then fail "$variants variants of q4g_linear_multi_kernel, not 2"; fi
        if [ "$is_sm90" -eq 1 ]; then
            awk '$1 == "q4g_linear_multi_kernel" && ($3 < 3 || $4 < 6) { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_multi_kernel lacks IMMA.16832.S8.S8 or has fewer than 6 LDG.E.128 on $arch"
        else
            awk '$1 == "q4g_linear_multi_kernel" && ($2 == 0 || $3 == 0 || $4 < 6) { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_multi_kernel lacks IMMA.16864.S4.S4 or IMMA.16832.S8.S8, or has fewer than 6 LDG.E.128"
        fi
        # Per variant of the multi-vector kernel: its loops (a backward branch to an address of the kernel) that
        # hold a tensor-core operation, and in them LDSM and local-memory accesses.
        awk '
            /Function :/ { fn = $3; inside = fn ~ /q4g_linear_multi_kernel/; n = 0; next }
            inside && match($0, /\/\*[0-9a-f]+\*\//) {
                at = substr($0, RSTART + 2, RLENGTH - 4); sub(/^0+/, "", at); op = $0; sub(/^[^*]*\*\/[ \t]*/, "", op)
                n++; addr[n] = at; text[n] = op; index_of[at] = n
                if (op ~ /BRA /) {
                    target = op; sub(/^.*BRA[^0-9]*0x/, "", target); sub(/[^0-9a-f].*$/, "", target); sub(/^0+/, "", target)
                    if ((target in index_of) && index_of[target] <= n) {
                        mma = ldsm = local = 0
                        for (i = index_of[target]; i <= n; i++) {
                            if (text[i] ~ /IMMA/) mma++
                            if (text[i] ~ /LDSM/) ldsm++
                            if (text[i] ~ /(LDL|STL)[. ]/) local++
                        }
                        if (mma > 0) printf "%s %d %d %d\n", fn, mma, ldsm, local
                    }
                }
            }' "$base.sass" > "$base.multi_loops"
        awk '{ ldsm += $3; local += $4 } END { printf "    q4g_linear_multi_kernel: %d loops with tensor-core operations, %d LDSM and %d LDL/STL in them\n", NR, ldsm, local }' "$base.multi_loops"
        awk '{ ldsm += $3 } END { exit ldsm > 0 ? 0 : 1 }' "$base.multi_loops" || fail "no LDSM in a loop of q4g_linear_multi_kernel"
        awk '{ local += $4 } END { exit local > 0 }' "$base.multi_loops" ||
            fail "local memory (LDL/STL) in a loop with tensor-core operations of q4g_linear_multi_kernel"
    fi
    if [ "$name" = "q4g_wide_kernels.cu" ] || [ "$name" = "q4g_wide.cuh (as a translation unit of its own)" ]; then
        local wide_variants
        wide_variants=$(awk '$1 == "q4g_linear_wide_kernel" { n++ } END { print n + 0 }' "$base.counts")
        if [ "$wide_variants" -ne 2 ]; then fail "$wide_variants variants of q4g_linear_wide_kernel, not 2"; fi
        if [ "$is_sm90" -eq 1 ]; then
            awk '$1 == "q4g_linear_wide_kernel" && ($3 < 3 || $4 < 6) { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_wide_kernel lacks IMMA.16832.S8.S8 or has fewer than 6 LDG.E.128 on $arch"
        else
            awk '$1 == "q4g_linear_wide_kernel" && ($2 == 0 || $3 == 0 || $4 < 6) { bad = 1 } END { exit bad }' "$base.counts" ||
                fail "a q4g_linear_wide_kernel lacks IMMA.16864.S4.S4 or IMMA.16832.S8.S8, or has fewer than 6 LDG.E.128"
        fi
        # Its loops with a tensor-core operation, as for the multi-vector kernel above.
        awk '
            /Function :/ { fn = $3; inside = fn ~ /q4g_linear_wide_kernel/; n = 0; next }
            inside && match($0, /\/\*[0-9a-f]+\*\//) {
                at = substr($0, RSTART + 2, RLENGTH - 4); sub(/^0+/, "", at); op = $0; sub(/^[^*]*\*\/[ \t]*/, "", op)
                n++; addr[n] = at; text[n] = op; index_of[at] = n
                if (op ~ /BRA /) {
                    target = op; sub(/^.*BRA[^0-9]*0x/, "", target); sub(/[^0-9a-f].*$/, "", target); sub(/^0+/, "", target)
                    if ((target in index_of) && index_of[target] <= n) {
                        mma = ldsm = local = 0
                        for (i = index_of[target]; i <= n; i++) {
                            if (text[i] ~ /IMMA/) mma++
                            if (text[i] ~ /LDSM/) ldsm++
                            if (text[i] ~ /(LDL|STL)[. ]/) local++
                        }
                        if (mma > 0) printf "%s %d %d %d\n", fn, mma, ldsm, local
                    }
                }
            }' "$base.sass" > "$base.wide_loops"
        awk '{ ldsm += $3; local += $4 } END { printf "    q4g_linear_wide_kernel: %d loops with tensor-core operations, %d LDSM and %d LDL/STL in them\n", NR, ldsm, local }' "$base.wide_loops"
        awk '{ ldsm += $3 } END { exit ldsm > 0 ? 0 : 1 }' "$base.wide_loops" || fail "no LDSM in a loop of q4g_linear_wide_kernel"
        awk '{ local += $4 } END { exit local > 0 }' "$base.wide_loops" ||
            fail "local memory (LDL/STL) in a loop with tensor-core operations of q4g_linear_wide_kernel"
    fi
    if [ "$name" = "q4g_wide_kernels.cu" ] || [ "$name" = "q4g_gemm.cuh (as a translation unit of its own)" ]; then
        # The matrix node and its work functions (__noinline__: functions of their own in the listing).
        awk -v sm90="$is_sm90" '
            /Function :/ { inside = $3 ~ /q4g_gemm/; next }
            inside { if (/IMMA\.16864\.S4\.S4/) s4++; if (/IMMA\.16832\.S8\.S8/) s8++; if (/LDG\.E(\.[A-Z0-9]+)*\.128([. \t]|$)/) wide++; if (/LDSM/) ldsm++; if (/(LDL|STL)[. ]/) local++ }
            END {
                printf "    q4g_gemm_kernel: %d IMMA.16864.S4.S4, %d IMMA.16832.S8.S8, %d LDG.E.128, %d LDSM, %d LDL/STL\n", s4, s8, wide, ldsm, local
                mma_ok = (sm90 + 0 == 1) ? (s8 >= 3) : (s4 > 0 && s8 > 0)
                exit (mma_ok && wide >= 6 && ldsm > 0 && local == 0) ? 0 : 1
            }' "$base.sass" || fail "q4g_gemm_kernel lacks a tensor-core operation, LDG.E.128 or LDSM, or uses local memory"
    fi
    if [ "$name" = "q4g_wide_kernels.cu" ] || [ "$name" = "q4g_delta_wide.cuh (as a translation unit of its own)" ]; then
        awk '
            /Function :/ { inside = $3 ~ /q4g_delta_wide_kernel/; next }
            inside { n++; if (/(LDL|STL)[. ]/) local++ }
            END { printf "    q4g_delta_wide_kernel: %d instructions, %d LDL/STL\n", n, local; exit (n > 0 && local == 0) ? 0 : 1 }' "$base.sass" ||
            fail "q4g_delta_wide_kernel is missing or uses local memory"
    fi
    if [ "$name" = "q4g_wide_kernels.cu" ] || [ "$name" = "q4g_delta_split.cuh (as a translation unit of its own)" ]; then
        awk '
            /Function :/ { inside = $3 ~ /q4g_delta_values_kernel/; next }
            inside { n++; if (/(LDL|STL)[. ]/) local++; if (/LDG\.E(\.[A-Z0-9]+)*\.128/) wide++; if (/LDS(\.U)?\.128/) shared++ }
            END { printf "    q4g_delta_values_kernel: %d instructions, %d LDG.E.128, %d LDS.128, %d LDL/STL\n", n, wide, shared, local
                  exit (n > 0 && wide >= 1 && shared >= 8 && local == 0) ? 0 : 1 }' "$base.sass" ||
            fail "q4g_delta_values_kernel is missing, has no 16-byte loads of the keys or uses local memory"
    fi
    if [ "$name" = "q4g_fread_kernels.cu" ]; then
        local fr_variants frd_variants
        fr_variants=$(awk '$1 == "q4g_fread_kernel" { n++ } END { print n + 0 }' "$base.counts")
        frd_variants=$(awk '$1 == "q4g_fread_dense_kernel" { n++ } END { print n + 0 }' "$base.counts")
        if [ "$fr_variants" -ne 3 ]; then fail "$fr_variants variants of q4g_fread_kernel, not 3"; fi
        if [ "$frd_variants" -ne 3 ]; then fail "$frd_variants variants of q4g_fread_dense_kernel, not 3"; fi
        awk '($1 == "q4g_fread_kernel" || $1 == "q4g_fread_dense_kernel") && ($4 == 0 || $6 == 0) { bad = 1 } END { exit bad }' "$base.counts" ||
            fail "a q4g_fread kernel lacks HMMA.16816.F32 or LDG.E.128"
    fi
    if [ "$name" = "q4g_dread_kernels.cu" ]; then
        local dr_variants
        dr_variants=$(awk '$1 == "q4g_dread_kernel" { n++ } END { print n + 0 }' "$base.counts")
        if [ "$dr_variants" -ne 4 ]; then fail "$dr_variants variants of q4g_dread_kernel, not 4"; fi
        awk '$1 == "q4g_dread_kernel" && ($4 == 0 || $5 > 0) { bad = 1 } END { exit bad }' "$base.counts" ||
            fail "a q4g_dread_kernel lacks LDG.E.128 or uses local memory"
        awk '$1 == "q4g_dread_kernel" && $6 > 0 { h++ } END { exit h >= 2 ? 0 : 1 }' "$base.counts" ||
            fail "q4g_dread_kernel<4>/<8> lacks HMMA.16816.F32"
    fi
    if [ "$name" = "q4g_dflash2_kernels.cu" ]; then
        local df_count
        df_count=$(awk '$1 ~ /^q4g_dflash2_/ { n++ } END { print n + 0 }' "$base.counts")
        if [ "$df_count" -ne 8 ]; then fail "$df_count q4g_dflash2 kernels, not 8"; fi
        awk '$1 ~ /^q4g_dflash2_/ && $5 > 0 { bad = 1 } END { exit bad }' "$base.counts" ||
            fail "a q4g_dflash2 kernel uses local memory (LDL/STL)"
        awk '$1 == "q4g_dflash2_gqa_split_kernel" && $4 == 0 { bad = 1 } END { exit bad }' "$base.counts" ||
            fail "q4g_dflash2_gqa_split_kernel lacks LDG.E.128"
    fi
}

# The text of a translation unit and of the kernel files that it includes: what the "uses" test reads.
for source in "$gpu"/*.cu; do
    text="$out/$(basename "$source" .cu).text"
    cat "$source" > "$text"
    for kernel_file in "$gpu"/*.cuh; do
        if grep -q "#include \"$(basename "$kernel_file")\"" "$source"; then cat "$kernel_file" >> "$text"; fi
    done
    check "$(basename "$source")" "$source" "$text"
done
for kernel_file in "$gpu"/*.cuh "$gpu_tests"/*.cuh; do
    [ -f "$kernel_file" ] || continue
    unit="$out/$(basename "$kernel_file" .cuh)_cuh.cu"
    printf '#include "%s"\n' "$kernel_file" > "$unit"
    # A kernel that is a template has code only where it is instantiated.
    if [ "$(basename "$kernel_file")" = "q4g_linear.cuh" ]; then
        printf 'template __global__ void q4g_linear_kernel<%s>(q4g_lin_args);\n' 1 2 >> "$unit"
    fi
    if [ "$(basename "$kernel_file")" = "q4g_linear_multi.cuh" ]; then
        printf 'template __global__ void q4g_linear_multi_kernel<%s>(q4g_lin_args);\n' 1 2 >> "$unit"
    fi
    if [ "$(basename "$kernel_file")" = "q4g_wide.cuh" ]; then
        printf 'template __global__ void q4g_linear_wide_kernel<%s>(q4g_lin_args);\n' 1 2 >> "$unit"
    fi
    label="${kernel_file#"$gpu"/}"
    if [ "$label" = "$kernel_file" ]; then label="tests/${kernel_file#"$gpu_tests"/}"; fi
    check "$label (as a translation unit of its own)" "$unit" "$kernel_file"
done

# The test programs that hold a kernel and run on a device: the whole file must compile for the device. Host
# code that nvcc compiles gets -ffp-contract=off, as every host file of this folder.
for source in "$gpu_tests"/*.cpp; do
    [ -f "$source" ] || continue
    if ! grep -q '#include ".*\.cuh"' "$source" || grep -q 'q4g_emu::' "$source"; then continue; fi
    base="$out/$(basename "$source" .cpp)_cpp"
    echo "tests/$(basename "$source") (compile only)"
    if ! "$nvcc" "${flags[@]}" -Xcompiler -ffp-contract=off -x cu -c "$source" -o "$base.o" > "$base.log" 2>&1; then
        cat "$base.log"
        fail "nvcc does not compile it"
    elif [ -s "$base.log" ]; then
        cat "$base.log"
        if grep -qi 'warning' "$base.log"; then fail "nvcc prints a warning"; fi
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "check_sass: FAILED"
    exit 1
fi
echo "check_sass: passed"
