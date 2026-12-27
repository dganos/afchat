// q4g_attn_dense.cuh: form 4 of the wide step's attend node (launch_attn_attend_wide, transposed 4): a dense
// attention on the tensor cores, as llama.cpp computes it. Device only. NOT the bits of the node.
//
// The node of q4g_nodes.h reads, for every position, the key and value rows of its own token list (up to
// ATTN_MAX_SPAN rows of each): 2 * n_pos * Hkv * span * D values per layer. Here the rows are read per block of 8
// positions, in the order of the tokens, and a position that does not attend to a token gives it the weight 0:
//   scores   a block: 8 positions (a warp each) of a key/value head. s[p][g][u][r] = (q[p][h0 + r] . K[u][g]) * scale
//            for every token u <= t, by mma m16n8k16 (A: 16 key rows, B: the 8 query heads rounded to binary16).
//   softmax  a block: a position and a key/value head, a warp per query head. The tokens of the position's list
//            (the node of q4g_nodes.h) are marked in a byte mask; m = the largest marked score,
//            e[p][h][u] = binary16(q4g_exp(s - m)) for a marked token, else 0; sum[p][h] = the sum of the e.
//   values   a block: 8 positions of a key/value head. The value rows of 32 tokens go transposed into shared
//            memory; o[p][h][i] = sum over u of e[p][h][u] * V[u][g][i] by mma (A: 16 values x 16 tokens, B: 16
//            tokens x 8 heads); out = (o / sum) * q4g_sigmoid(gate).
// The binary16 cache only, 8 query heads per key/value head, D a multiple of 32 up to 256, 256 threads, at most
// ATTN_DENSE_MAX_TOKENS tokens in the cache.
#pragma once

#include "q4g_attn.cuh"

#if defined(__CUDACC__)
namespace q4g {
constexpr int ATTN_DENSE_MAX_TOKENS = 16384;
constexpr int ATTN_DENSE_PASS = 256;   // positions of one pass of the three kernels: the scratch is that of one pass
}

struct q4g_attn_dense_args {
    q4g_attn_attend_args a;
    float *s;            // [ATTN_DENSE_PASS][Hkv][tpad][8]
    unsigned short *e;   // [ATTN_DENSE_PASS][H][tpad]
    float *sum;          // [ATTN_DENSE_PASS][H]
    int tpad;            // max_tokens rounded up to 32
    int p0;              // the first position of this pass (a multiple of 8); the scratch is indexed from it
};

__global__ void __launch_bounds__(256) q4g_attn_dense_scores_kernel(q4g_attn_dense_args x) {
    const q4g_attn_attend_args &a = x.a;
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tt = lane & 3;
    const int H = z.heads, G = z.kv_heads, D = z.head_dim, rep = H / G, kv_dim = G * D, S = D / 32;
    const int g = (int)blockIdx.x % G, p = x.p0 + (int)blockIdx.x / G * 8 + warp, pl = p - x.p0;
    if (p >= a.n_pos) return;
    const int t = a.info[0] + p, h0 = g * rep;
    uint32_t qb[8][4];   // head gid, the values 32 s + 8 tt .. + 7
    Q4G_UNROLL
    for (int s = 0; s < 8; ++s) {
        if (s >= S) break;
        const float *qp = a.q + ((size_t)p * H + h0 + gid) * D + 32 * s + 8 * tt;
        const uint4 q01[2] = {q4g_load16(qp), q4g_load16(qp + 4)};
        float f[8];
        q4g_attn_unpack8<true>(q01, f);
        Q4G_UNROLL
        for (int i = 0; i < 4; ++i) qb[s][i] = q4g_attn_half2(f[2 * i], f[2 * i + 1]);
    }
    const unsigned short *K = (const unsigned short *)a.k_cache + (size_t)g * D + 8 * tt;
    float *srow = x.s + ((size_t)pl * G + g) * x.tpad * 8 + 2 * tt;
    for (int k0 = 0; k0 <= t; k0 += 16) {   // the same trips for all lanes of the warp
        const int ka = k0 + gid, kb = ka + 8;
        const unsigned short *ra = K + (size_t)(ka <= t ? ka : 0) * kv_dim, *rb = K + (size_t)(kb <= t ? kb : 0) * kv_dim;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        Q4G_UNROLL
        for (int s = 0; s < 8; ++s) {
            if (s >= S) break;
            uint4 xa = {0u, 0u, 0u, 0u}, xb = {0u, 0u, 0u, 0u};
            if (ka <= t) xa = q4g_load16(ra + 32 * s);
            if (kb <= t) xb = q4g_load16(rb + 32 * s);
            const uint32_t a0[4] = {xa.x, xb.x, xa.y, xb.y}, a1[4] = {xa.z, xb.z, xa.w, xb.w};
            q4g_mma_f16_k16(d, a0, qb[s]);
            q4g_mma_f16_k16(d, a1, qb[s] + 2);
        }
        if (ka <= t) *(float2 *)(srow + (size_t)ka * 8) = make_float2(d[0] * a.scale, d[1] * a.scale);
        if (kb <= t) *(float2 *)(srow + (size_t)kb * 8) = make_float2(d[2] * a.scale, d[3] * a.scale);
    }
}

__global__ void __launch_bounds__(256) q4g_attn_dense_softmax_kernel(q4g_attn_dense_args x) {
    Q4G_SHARED(unsigned char, mask, q4g::ATTN_DENSE_MAX_TOKENS);
    const q4g_attn_attend_args &a = x.a;
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n_threads = blockDim.x;
    const int H = z.heads, G = z.kv_heads, R = z.ratio, B = z.budget, rep = H / G;
    const int g = (int)blockIdx.x % G, p = x.p0 + (int)blockIdx.x / G, pl = p - x.p0;
    const int t = a.info[0] + p, complete = (t + 1) / R, h0 = g * rep;
    const bool selected = complete > B;
    const int tk = (t + 32) & ~31;   // the tokens 0 .. tk - 1 get an e: a multiple of 32 above t
    for (int k = tid; k < tk; k += n_threads) mask[k] = (unsigned char)((!selected || k >= complete * R) && k <= t);
    __syncthreads();
    if (selected) {
        const int32_t *groups = a.groups + (size_t)p * B;
        for (int e = tid; e < B * R; e += n_threads) mask[groups[e / R] * R + e % R] = 1;
    }
    __syncthreads();
    const float *s = x.s + ((size_t)pl * G + g) * x.tpad * 8 + warp;
    unsigned short *e = x.e + ((size_t)pl * H + h0 + warp) * x.tpad;
    if (warp >= rep) return;
    float m = -3.0e38f;
    for (int k = lane; k < tk; k += 32)
        if (mask[k]) m = fmaxf(m, s[(size_t)k * 8]);
    Q4G_UNROLL
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
    for (int k = lane; k < tk; k += 32) {
        const __half h = __float2half_rn(mask[k] ? q4g_exp(s[(size_t)k * 8] - m) : 0.f);
        e[k] = __half_as_ushort(h);
        sum += __half2float(h);
    }
    Q4G_UNROLL
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) x.sum[(size_t)pl * H + h0 + warp] = sum;
}

__global__ void __launch_bounds__(256) q4g_attn_dense_values_kernel(q4g_attn_dense_args x) {
    Q4G_SHARED(uint4, vt4, 256 * 32 * 2 / 16);   // vt[value][32 tokens] binary16: the value rows of 32 tokens, transposed
    unsigned short *vt = (unsigned short *)vt4;
    const q4g_attn_attend_args &a = x.a;
    const q4g_attn_sizes &z = a.sizes;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tt = lane & 3, n_threads = blockDim.x;
    const int H = z.heads, G = z.kv_heads, D = z.head_dim, rep = H / G, kv_dim = G * D, C = D / 16, chunks = D / 8;
    const int g = (int)blockIdx.x % G, p8 = x.p0 + (int)blockIdx.x / G * 8, p = p8 + warp, pl = p - x.p0, h0 = g * rep;
    const bool live = p < a.n_pos;
    const int pos0 = a.info[0], t = pos0 + p, tmax = pos0 + (p8 + 8 < a.n_pos ? p8 + 8 : a.n_pos) - 1;
    const unsigned short *V = (const unsigned short *)a.v_cache + (size_t)g * D;
    const unsigned short *erow = x.e + ((size_t)(live ? pl : 0) * H + h0 + gid) * x.tpad + 8 * tt;
    float acc[16][4];   // slice c: the values 16 c + gid and + 8 of the heads 2 tt and 2 tt + 1
    Q4G_UNROLL
    for (int c = 0; c < 16; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    for (int j0 = 0; j0 <= tmax; j0 += 32) {
        for (int i = tid; i < 32 * chunks; i += n_threads) {
            const int key = i / chunks, ch = i % chunks;
            uint4 v = {0u, 0u, 0u, 0u};
            if (j0 + key <= tmax) v = q4g_load16(V + (size_t)(j0 + key) * kv_dim + 8 * ch);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            Q4G_UNROLL
            for (int u = 0; u < 4; ++u) {
                vt[(8 * ch + 2 * u) * 32 + key] = (unsigned short)(w[u] & 0xffffu);
                vt[(8 * ch + 2 * u + 1) * 32 + key] = (unsigned short)(w[u] >> 16);
            }
        }
        __syncthreads();
        if (live && j0 <= t) {   // the same for all lanes of the warp
            const uint4 pb = q4g_load16(erow + j0);
            const uint32_t b0[2] = {pb.x, pb.y}, b1[2] = {pb.z, pb.w};
            Q4G_UNROLL
            for (int c = 0; c < 16; ++c) {
                if (c >= C) break;
                const uint4 xa = *(const uint4 *)(vt + (16 * c + gid) * 32 + 8 * tt), xb = *(const uint4 *)(vt + (16 * c + gid + 8) * 32 + 8 * tt);
                const uint32_t a0[4] = {xa.x, xb.x, xa.y, xb.y}, a1[4] = {xa.z, xb.z, xa.w, xb.w};
                q4g_mma_f16_k16(acc[c], a0, b0);
                q4g_mma_f16_k16(acc[c], a1, b1);
            }
        }
        __syncthreads();
    }
    if (!live) return;
    const int ha = h0 + 2 * tt, hb = ha + 1;
    const float sa = x.sum[(size_t)pl * H + ha], sb = x.sum[(size_t)pl * H + hb];
    const float *ga = a.qg + (((size_t)p * H + ha) * 2 + 1) * D, *gb = a.qg + (((size_t)p * H + hb) * 2 + 1) * D;
    float *oa = a.out + ((size_t)p * H + ha) * D, *ob = a.out + ((size_t)p * H + hb) * D;
    Q4G_UNROLL
    for (int c = 0; c < 16; ++c) {
        if (c >= C) break;
        const int da = 16 * c + gid, db = da + 8;
        oa[da] = (acc[c][0] / sa) * q4g_sigmoid(ga[da]);
        ob[da] = (acc[c][1] / sb) * q4g_sigmoid(gb[da]);
        oa[db] = (acc[c][2] / sa) * q4g_sigmoid(ga[db]);
        ob[db] = (acc[c][3] / sb) * q4g_sigmoid(gb[db]);
    }
}

// Form 8 (transposed 8): the BITS OF FORM 4 in one kernel (128 threads; 8 positions of a key/value head per block,
// a warp takes the positions 2 w and 2 w + 1; the key and value rows of a tile of 32 tokens go to shared memory
// with cp.async, rows of ATTN_F8_STRIDE values, the next tile is copied while this one is computed). Every product,
// sum and rounding of form 4 is made on the same values in the same order:
//   products A product of form 4 is C[row][col] += sum over k of A[row][k] * B[k][col] on the tensor cores (mma
//            m16n8k16, binary16 operands, float32 sums). Here the two operands are exchanged: what form 4 gives as A
//            (16 key rows, or 16 values of the value rows) is the B operand (8 tokens, or 8 values), and what form 4
//            gives as B (the 8 heads of one position) is the A operand (16 rows: the 8 heads of two positions). Every
//            k place holds the same two values as in form 4 and the products of a sum come in form 4's order, and
//            the tensor cores give the same bits (measured: test_attn, 0 values differ from form 4).
//   scores   form 4: per token and head 16 products over the slices s of 32 values, the first on the values
//            32 s + 8 j + 0..3 (j = 0..3; k = 2 j, 2 j + 1, 8 + 2 j, 8 + 2 j + 1), the second on 32 s + 8 j + 4..7.
//            Here one 16-byte load of the key tile (the lane's values 32 s + 8 tt .. + 7 of the row gid of a set of
//            8 tokens) gives the B words of both products; the A words are the two positions' queries in registers.
//   softmax  form 4: m = the largest marked score of ALL tokens, then e = binary16(q4g_exp(s - m)). So the block
//            walks the key tiles twice: the first walk keeps only m (per position and head), the second one computes
//            the same scores again (the same operands and instructions, so the same bits) and their e.
//            sum: form 4 adds the e of the tokens u = l, l + 32, .. in lane l and then the 32 lane sums by a butterfly
//            (16, 8, 4, 2, 1). Here a lane holds the scores of the tokens 8 ks + 2 tt + i (ks = 0..3, i = 0, 1) of
//            the tile for the head gid, so it keeps those 8 of the head's 32 partial sums; the butterfly is two
//            local additions (16: ks ^ 2, 8: ks ^ 1), two shuffles (4, 2: tt) and a local addition (1: i). An
//            unmarked token adds 0 in form 4 and nothing here.
//   values   form 4: per tile of 32 tokens (j0 = 0, 32, ..) two products, the first on the tokens 8 a + 2 b + c with
//            b = 0, 1, the second with b = 2, 3 (a = 0..3, c = 0, 1; k = 8 (b & 1) + 2 a + c). Here the value rows of
//            a tile lie in shared memory as stored ([token][256], no transposition), token 8 a + 2 b + c in row
//            8 b + 2 a + c, and ldmatrix .x4.trans gives the B words of a product for 2 x 8 values. The e go from
//            the lanes that computed them to the A operands through 16 bytes per position, b and head in shared
//            memory (one store per position and lane, two ldmatrix .x4 per tile).
//   A set of tokens that no position of the warp attends is left out: the scores of 8 tokens, and a value product
//   whose 16 tokens are all unmarked (their e are all 0, so form 4 adds 0 to every sum). No bit changes.
// Only D = 256.
namespace q4g {
constexpr int ATTN_FUSED_GROUPS = 4096;   // groups of the bit maps: max_tokens / R at most this
constexpr int ATTN_F8_STRIDE = 264;
constexpr size_t ATTN_F8_DYN_BYTES = 4 * 8 * 2 * 32 * sizeof(uint4);   // 32,768 B: queries of 4 warp-pairs in SMEM
}

// Starts the copies of this thread's share of the tile T (the tokens 32 T .. 32 T + 31, rows of `src`) into the tile
// at shared address `dst`. by_set: token 8 a + 2 b + c of the tile goes to row 8 b + 2 a + c (the value tile). A row
// after the block's last token is 0, as in form 4.
__device__ __forceinline__ void q4g_attn_f8_load(int T, int tmax, const unsigned short *src, size_t kv_dim, q4g_smem_addr dst, bool by_set) {
    const int tid = threadIdx.x;   // 256 threads (8 warps): warp w takes tokens w, w + 8, w + 16, w + 24; lane l values 8 l .. + 7
    Q4G_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int key = (tid >> 5) + 8 * j, ch = tid & 31, u = 32 * T + key;
        const int row = by_set ? 8 * ((key >> 1) & 3) + 2 * (key >> 3) + (key & 1) : key;
        const q4g_smem_addr d = dst + (q4g_smem_addr)(row * (2 * q4g::ATTN_F8_STRIDE) + 16 * ch);
        if (u <= tmax) q4g_cp_async16(d, src + (size_t)u * kv_dim + 8 * ch);
        else q4g_sts16(d, make_uint4(0u, 0u, 0u, 0u));
    }
}

// The scores of this lane for 2 token-sets (ks0, ks0 + 1) of a key tile: krow = this lane's 8 values (8 tt ..) of row
// (8 * ks0 + gid). qsm_wp: this warp-pair's [8 slices][2 halves][32 lanes] uint4 queries in dynamic SMEM.
// Identical mma.m16n8k16 order and operands to form 4.
__device__ __forceinline__ void q4g_attn_f8_scores2(const unsigned short *krow, const uint4 *qsm_wp, int lane, float scale,
                                                    const bool on[2], float sc[2][4]) {
    constexpr int ST = q4g::ATTN_F8_STRIDE;
    Q4G_UNROLL
    for (int k = 0; k < 2; ++k) sc[k][0] = sc[k][1] = sc[k][2] = sc[k][3] = 0.f;
    Q4G_UNROLL
    for (int s = 0; s < 8; ++s) {
        const uint4 qa = qsm_wp[(s * 2) * 32 + lane];
        const uint4 qb = qsm_wp[(s * 2 + 1) * 32 + lane];
        const uint32_t q0[4] = {qa.x, qa.y, qa.z, qa.w};
        const uint32_t q1[4] = {qb.x, qb.y, qb.z, qb.w};
        Q4G_UNROLL
        for (int k = 0; k < 2; ++k)
            if (on[k]) {
                const uint4 x = *(const uint4 *)(krow + 8 * k * ST + 32 * s);
                const uint32_t b0[2] = {x.x, x.y}, b1[2] = {x.z, x.w};
                q4g_mma_f16_k16(sc[k], q0, b0);
                q4g_mma_f16_k16(sc[k], q1, b1);
            }
    }
    Q4G_UNROLL
    for (int k = 0; k < 2; ++k) sc[k][0] *= scale, sc[k][1] *= scale, sc[k][2] *= scale, sc[k][3] *= scale;
}

// 256 threads (8 warps, 2 blocks/SM, <128 regs/thread, 0 spills): warp-pair (wp, wp + 4) shares positions (2 wp, 2 wp + 1);
// wh = 0 handles token-sets ks = 0, 1 and output slices c = 0..15, wh = 1 handles ks = 2, 3 and c = 16..31.
// Bit-exact with Form 4 (identical mma order, fmaxf, q4g_exp, __float2half_rn, and butterfly sum order).
__global__ void __launch_bounds__(256, 2) q4g_attn_fused8_kernel(q4g_attn_attend_args a) {
    Q4G_DYN_SHARED(uint4, qsm);                             // [4 wp][8 slices][2 parts][32 lanes] (ATTN_F8_DYN_BYTES = 32 KB)
    Q4G_SHARED(uint4, kt4, 32 * q4g::ATTN_F8_STRIDE / 8);   // [row][ATTN_F8_STRIDE] binary16: a key tile
    Q4G_SHARED(uint4, vt4, 32 * q4g::ATTN_F8_STRIDE / 8);   // a value tile (the first walk: the other key tile)
    Q4G_SHARED(uint32_t, gb, 8 * (q4g::ATTN_FUSED_GROUPS / 32));   // [position 0..7][group bits]
    Q4G_SHARED(uint4, es4, 4 * 64);   // [wp][position 0, 1][b 0..3][head 0..7]: e of tokens 8 a + 2 b + c
    Q4G_SHARED(unsigned long long, mk8, 8);                         // 2 x 32 bytes, per token of a tile
    Q4G_SHARED(float, m_red, 4 * 2 * 16);                           // [wp][wh][gid * 2 + (a/b)]: walk-1 max exchange
    const q4g_attn_sizes &z = a.sizes;
    constexpr int W = q4g::ATTN_FUSED_GROUPS / 32, ST = q4g::ATTN_F8_STRIDE;
    constexpr int D = 256;   // the only head size of this form
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tt = lane & 3, n_threads = blockDim.x;
    const int wp = warp & 3, wh = warp >> 2;
    const int H = z.heads, G = z.kv_heads, R = z.ratio, B = z.budget, rep = H / G, kv_dim = G * D;
    const int g = (int)blockIdx.x % G, p8 = (int)blockIdx.x / G * 8, h0 = g * rep;
    const int pos0 = a.info[0], n_live = a.n_pos - p8 < 8 ? a.n_pos - p8 : 8, tmax = pos0 + p8 + n_live - 1;
    const int ia = 2 * wp, ib = ia + 1, pa = p8 + ia, pb = p8 + ib;   // this warp-pair's two positions
    const bool live_a = ia < n_live, live_b = ib < n_live;
    const int ta = live_a ? pos0 + pa : -1, tb = live_b ? pos0 + pb : -1, tw = tb > ta ? tb : ta, n_tiles = tmax / 32 + 1;

    if ((tmax + 1) / R > B) {   // a position of the block has a selection
        for (int i = tid; i < 8 * W; i += n_threads) gb[i] = 0u;
        __syncthreads();
        for (int e = tid; e < 8 * B; e += n_threads) {
            const int i = e / B;
            if (i >= n_live || (pos0 + p8 + i + 1) / R <= B) continue;
            const int grp = a.groups[(size_t)(p8 + i) * B + e % B];
            atomicOr(&gb[i * W + (grp >> 5)], 1u << (grp & 31));
        }
        __syncthreads();
    }
    // The byte of token `tid` of tile T into the bytes at `to`: bit i set when position i of the block attends it.
    #define Q4G_F8_MASK(T, to)                                                                                  \
        if (tid < 32) {                                                                                         \
            const int u = 32 * (T) + tid;                                                                       \
            uint32_t m = 0u;                                                                                    \
            Q4G_UNROLL                                                                                          \
            for (int i = 0; i < 8; ++i) {                                                                       \
                const int ti = pos0 + p8 + i, ci = (ti + 1) / R;                                                \
                bool x = i < n_live && u <= ti;                                                                 \
                if (x && ci > B && u < ci * R) {                                                                \
                    const int grp = u / R;                                                                      \
                    x = ((gb[i * W + (grp >> 5)] >> (grp & 31)) & 1u) != 0u;                                    \
                }                                                                                               \
                if (x) m |= 1u << i;                                                                            \
            }                                                                                                   \
            ((unsigned char *)(to))[tid] = (unsigned char)m;                                                    \
        }

    // Load queries of warp-pair `wp` into dynamic SMEM (wh=0 loads slices 0..3, wh=1 loads slices 4..7).
    uint4 *const qsm_wp = qsm + (size_t)wp * 16 * 32;
    Q4G_UNROLL
    for (int sl = 0; sl < 4; ++sl) {
        const int s = 4 * wh + sl;
        const float *qa = a.q + ((size_t)(live_a ? pa : p8) * H + h0 + gid) * D + 32 * s + 8 * tt;
        const float *qb = a.q + ((size_t)(live_b ? pb : p8) * H + h0 + gid) * D + 32 * s + 8 * tt;
        const uint4 a01[2] = {q4g_load16(qa), q4g_load16(qa + 4)}, b01[2] = {q4g_load16(qb), q4g_load16(qb + 4)};
        float fa[8], fb[8];
        q4g_attn_unpack8<true>(a01, fa);
        q4g_attn_unpack8<true>(b01, fb);
        uint32_t qv[8];
        Q4G_UNROLL
        for (int i = 0; i < 4; ++i) {
            qv[4 * (i >> 1) + 2 * (i & 1)] = q4g_attn_half2(fa[2 * i], fa[2 * i + 1]);
            qv[4 * (i >> 1) + 2 * (i & 1) + 1] = q4g_attn_half2(fb[2 * i], fb[2 * i + 1]);
        }
        qsm_wp[(s * 2) * 32 + lane] = make_uint4(qv[0], qv[1], qv[2], qv[3]);
        qsm_wp[(s * 2 + 1) * 32 + lane] = make_uint4(qv[4], qv[5], qv[6], qv[7]);
    }
    const unsigned short *K = (const unsigned short *)a.k_cache + (size_t)g * D;
    const unsigned short *V = (const unsigned short *)a.v_cache + (size_t)g * D;
    const unsigned short *const kt = (const unsigned short *)kt4, *const vt = (const unsigned short *)vt4;
    const q4g_smem_addr kbase = q4g_smem_address(kt4), vbase = q4g_smem_address(vt4);
    const int krow = (16 * wh + gid) * ST + 8 * tt;   // this lane's values in row (8 * (2 * wh) + gid) of a key tile
    const uint64_t bit_a = 0x0101010101010101ull << ia, bit_b = bit_a << 1;
    const int sh = 16 * tt + ia;

    // The first walk: m of head gid of the two positions (wh=0 handles ks=0,1; wh=1 handles ks=2,3).
    float ma = -3.0e38f, mb = -3.0e38f;
    q4g_attn_f8_load(0, tmax, K, (size_t)kv_dim, kbase, false);
    Q4G_F8_MASK(0, mk8)
    for (int T = 0; T < n_tiles; ++T) {
        q4g_cp_async_wait();
        __syncthreads();   // keys, mk8, and (at T==0) qsm are ready
        if (T + 1 < n_tiles) {
            q4g_attn_f8_load(T + 1, tmax, K, (size_t)kv_dim, ((T + 1) & 1) ? vbase : kbase, false);
            Q4G_F8_MASK(T + 1, mk8 + 4 * ((T + 1) & 1))
        }
        if (32 * T <= tw) {
            const unsigned short *tile = (T & 1) ? vt : kt;
            const unsigned long long *mw = mk8 + 4 * (T & 1);
            uint64_t w[2];
            bool on[2];
            Q4G_UNROLL
            for (int k = 0; k < 2; ++k) w[k] = mw[2 * wh + k], on[k] = (w[k] & (bit_a | bit_b)) != 0ull;
            float sc[2][4];
            q4g_attn_f8_scores2(tile + krow, qsm_wp, lane, a.scale, on, sc);
            Q4G_UNROLL
            for (int k = 0; k < 2; ++k) {
                const uint32_t x = (uint32_t)(w[k] >> sh);
                if (x & 1u) ma = fmaxf(ma, sc[k][0]);
                if (x & 0x100u) ma = fmaxf(ma, sc[k][1]);
                if (x & 2u) mb = fmaxf(mb, sc[k][2]);
                if (x & 0x200u) mb = fmaxf(mb, sc[k][3]);
            }
        }
    }
    Q4G_UNROLL
    for (int o = 1; o < 4; o <<= 1) ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, o)), mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    if (tt == 0) {
        m_red[(wp * 2 + wh) * 16 + 2 * gid] = ma;
        m_red[(wp * 2 + wh) * 16 + 2 * gid + 1] = mb;
    }
    __syncthreads();   // walk 1 done and m_red visible to both warps in the pair
    ma = fmaxf(m_red[(wp * 2 + 0) * 16 + 2 * gid], m_red[(wp * 2 + 1) * 16 + 2 * gid]);
    mb = fmaxf(m_red[(wp * 2 + 0) * 16 + 2 * gid + 1], m_red[(wp * 2 + 1) * 16 + 2 * gid + 1]);

    // The second walk: scores again, e, partial sums, and split-D value products (wh=0: c=0..15, wh=1: c=16..31).
    const int mj = lane >> 3, r8 = lane & 7, c0 = 16 * wh;
    const q4g_smem_addr v_lane = vbase + (q4g_smem_addr)(((8 * (mj & 1) + r8) * ST + 8 * (mj >> 1)) * 2);
    const q4g_smem_addr es_warp = q4g_smem_address(es4) + (q4g_smem_addr)(wp * 64 * 16);
    const q4g_smem_addr e_lane = es_warp + (q4g_smem_addr)((((mj & 1) * 4 + (mj >> 1)) * 8 + r8) * 16);
    uint2 *const es_out = reinterpret_cast<uint2 *>(es4 + wp * 64 + tt * 8 + gid) + wh;
    float acc[16][4];
    Q4G_UNROLL
    for (int c = 0; c < 16; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    float psa[2][2], psb[2][2];
    Q4G_UNROLL
    for (int k = 0; k < 2; ++k) psa[k][0] = psa[k][1] = psb[k][0] = psb[k][1] = 0.f;

    q4g_attn_f8_load(0, tmax, K, (size_t)kv_dim, kbase, false);
    Q4G_F8_MASK(0, mk8)
    for (int T = 0; T < n_tiles; ++T) {
        q4g_cp_async_wait();
        __syncthreads();   // keys and mk8 of tile T ready; value products of T - 1 done
        q4g_attn_f8_load(T, tmax, V, (size_t)kv_dim, vbase, true);
        const bool active = 32 * T <= tw;
        bool von0 = false, von1 = false;
        if (active) {
            uint64_t w[2];
            bool on[2];
            Q4G_UNROLL
            for (int k = 0; k < 2; ++k) w[k] = mk8[2 * wh + k], on[k] = (w[k] & (bit_a | bit_b)) != 0ull;
            const uint64_t wv = (mk8[0] | mk8[1] | mk8[2] | mk8[3]) & (bit_a | bit_b);
            von0 = (wv & 0xffffffffull) != 0ull, von1 = (wv >> 32) != 0ull;
            float sc[2][4];
            q4g_attn_f8_scores2(kt + krow, qsm_wp, lane, a.scale, on, sc);
            uint32_t wa[2], wb[2];
            Q4G_UNROLL
            for (int k = 0; k < 2; ++k) {
                const uint32_t x = (uint32_t)(w[k] >> sh);
                __half h[4];
                Q4G_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const bool marked = ((x >> (8 * (i & 1) + (i >> 1))) & 1u) != 0u;
                    h[i] = __float2half_rn(marked ? q4g_exp(sc[k][i] - (i < 2 ? ma : mb)) : 0.f);
                }
                psa[k][0] += __half2float(h[0]), psa[k][1] += __half2float(h[1]);
                psb[k][0] += __half2float(h[2]), psb[k][1] += __half2float(h[3]);
                wa[k] = (uint32_t)__half_as_ushort(h[0]) | ((uint32_t)__half_as_ushort(h[1]) << 16);
                wb[k] = (uint32_t)__half_as_ushort(h[2]) | ((uint32_t)__half_as_ushort(h[3]) << 16);
            }
            es_out[0] = make_uint2(wa[0], wa[1]);
            es_out[32 * 2] = make_uint2(wb[0], wb[1]);
        }
        q4g_cp_async_wait();
        __syncthreads();   // values of tile T and both halves of es4 are ready; keys may be replaced
        if (T + 1 < n_tiles) {
            q4g_attn_f8_load(T + 1, tmax, K, (size_t)kv_dim, kbase, false);
            Q4G_F8_MASK(T + 1, mk8)
        }
        if (active) {
            uint32_t ea[2][4];
            q4g_ldsm_x4(ea[0], e_lane);
            q4g_ldsm_x4(ea[1], e_lane + 2 * 8 * 16);
            Q4G_UNROLL
            for (int pr = 0; pr < 2; ++pr) {
                if (!(pr == 0 ? von0 : von1)) continue;
                Q4G_UNROLL
                for (int c = 0; c < 16; c += 2) {
                    uint32_t r[4];
                    q4g_ldsm_x4_trans(r, v_lane + (q4g_smem_addr)((16 * pr * ST + 8 * (c0 + c)) * 2));
                    const uint32_t b0[2] = {r[0], r[1]}, b1[2] = {r[2], r[3]};
                    q4g_mma_f16_k16(acc[c], ea[pr], b0);
                    q4g_mma_f16_k16(acc[c + 1], ea[pr], b1);
                }
            }
        }
    }
    #undef Q4G_F8_MASK
    // Form 4's exact butterfly over the 32 lane sums of a head: reuse dead kt4 (16.9 KB) for 8 KB partial-sum exchange.
    __syncthreads();
    float *const ps_smem = reinterpret_cast<float *>(kt4);
    float *const ps_mine = ps_smem + ((wp * 2 + wh) * 32 + lane) * 8;
    ps_mine[0] = psa[0][0], ps_mine[1] = psa[0][1], ps_mine[2] = psa[1][0], ps_mine[3] = psa[1][1];
    ps_mine[4] = psb[0][0], ps_mine[5] = psb[0][1], ps_mine[6] = psb[1][0], ps_mine[7] = psb[1][1];
    __syncthreads();
    const float *const p0 = ps_smem + ((wp * 2 + 0) * 32 + lane) * 8;
    const float *const p1 = ps_smem + ((wp * 2 + 1) * 32 + lane) * 8;
    float xa0 = (p0[0] + p1[0]) + (p0[2] + p1[2]), xa1 = (p0[1] + p1[1]) + (p0[3] + p1[3]);
    float xb0 = (p0[4] + p1[4]) + (p0[6] + p1[6]), xb1 = (p0[5] + p1[5]) + (p0[7] + p1[7]);
    Q4G_UNROLL
    for (int o = 2; o > 0; o >>= 1) {
        xa0 += __shfl_xor_sync(0xffffffffu, xa0, o), xa1 += __shfl_xor_sync(0xffffffffu, xa1, o);
        xb0 += __shfl_xor_sync(0xffffffffu, xb0, o), xb1 += __shfl_xor_sync(0xffffffffu, xb1, o);
    }
    const float suma = xa0 + xa1, sumb = xb0 + xb1;
    const int h = h0 + gid;
    if (live_a) {
        const float *ga = a.qg + (((size_t)pa * H + h) * 2 + 1) * D + 2 * tt;
        float *oa = a.out + ((size_t)pa * H + h) * D + 2 * tt;
        Q4G_UNROLL
        for (int c = 0; c < 16; ++c) {
            oa[8 * (c0 + c)] = (acc[c][0] / suma) * q4g_sigmoid(ga[8 * (c0 + c)]);
            oa[8 * (c0 + c) + 1] = (acc[c][1] / suma) * q4g_sigmoid(ga[8 * (c0 + c) + 1]);
        }
    }
    if (live_b) {
        const float *gb2 = a.qg + (((size_t)pb * H + h) * 2 + 1) * D + 2 * tt;
        float *ob = a.out + ((size_t)pb * H + h) * D + 2 * tt;
        Q4G_UNROLL
        for (int c = 0; c < 16; ++c) {
            ob[8 * (c0 + c)] = (acc[c][2] / sumb) * q4g_sigmoid(gb2[8 * (c0 + c)]);
            ob[8 * (c0 + c) + 1] = (acc[c][3] / sumb) * q4g_sigmoid(gb2[8 * (c0 + c) + 1]);
        }
    }
}
#endif
