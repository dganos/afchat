// q4g_step.cpp: the node list of a step and its two executors (see q4g_step.h).
#include "q4g_step.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "q4g_dflash2_nodes.h"
#include "q4g_dread.h"
#include "q4g_rt.h"
#include "q4g_tiles.h"
#include "q4g_twin.h"

namespace q4g {
namespace {

// A vector of a work list is TOP_K * position + slot: its position is the vector shifted by this.
constexpr int kSlotShift = 3;
static_assert(TOP_K == 1 << kSlotShift, "the work list holds TOP_K * position + slot");

// The default work split of a tiled matrix.
WorkSplit split_of(int rows, int cols) { return default_split(tile_count(rows), cols / I4T_GROUP_COLS); }

// A whole number from the environment, or `fallback` when the variable is not set or not a number.
int env_int(const char *name, int fallback) {
    const char *text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char *end = nullptr;
    const long value = std::strtol(text, &end, 10);
    return *end == '\0' && value >= -1000000 && value <= 1000000 ? static_cast<int>(value) : fallback;
}


Node make_node(std::string name, std::function<const char *()> kernel, std::function<void()> twin) {
    Node node;
    node.name = std::move(name);
    node.kernel = std::move(kernel);
    node.twin = std::move(twin);
    return node;
}

bool has_delta(const StepShape &s) {
    const q4g_delta_sizes &d = s.delta;
    return d.key_heads != 0 || d.value_heads != 0 || d.key_dim != 0 || d.value_dim != 0 || d.taps != 0;
}

bool has_attn(const StepShape &s) {
    const q4g_attn_sizes &z = s.attn;
    return z.heads != 0 || z.kv_heads != 0 || z.head_dim != 0 || z.rot_half != 0 || z.idx_heads != 0 || z.idx_dim != 0 ||
           z.ratio != 0 || z.budget != 0 || z.max_tokens != 0;
}

bool same_attn(const q4g_attn_sizes &a, const q4g_attn_sizes &b) {
    return a.heads == b.heads && a.kv_heads == b.kv_heads && a.head_dim == b.head_dim && a.rot_half == b.rot_half &&
           a.idx_heads == b.idx_heads && a.idx_dim == b.idx_dim && a.ratio == b.ratio && a.budget == b.budget &&
           a.max_tokens == b.max_tokens;
}

}  // namespace

const char *check_shape(const StepShape &s, int n_pos) {
    if (s.streams != STREAMS) return "the GPU path serves models with 4 residual streams only";
    if (s.top_k != TOP_K) return "the GPU path serves models with 8 experts per position only";
    if (n_pos < 1 || n_pos > MAX_VEC) return "a block has 1..MAX_VEC positions";
    for (int n : {s.hidden, s.rank, s.width, s.shared_width})
        if (n < I4T_GROUP_COLS || n % I4T_GROUP_COLS != 0)
            return "hidden, rank, width and shared_width must be positive multiples of 128";
    if (s.experts < TOP_K || s.experts > MAX_EXPERTS) return "experts must be in TOP_K..MAX_EXPERTS";
    if (s.vocab < 1) return "vocab must be positive";
    if (!(s.eps >= 0.f)) return "eps must not be negative";
    if (has_delta(s)) {
        if (const char *error = delta_sizes_error(s.delta)) return error;
        if (s.delta.value_heads * s.delta.value_dim % I8T_GROUP_COLS != 0)
            return "value_heads * value_dim of the Gated DeltaNet must be a multiple of 128";
        if (s.gate_sigmoid != 0 && s.gate_sigmoid != 1) return "gate_sigmoid must be 0 or 1";
    }
    if (has_attn(s)) {
        if (const char *error = attn_sizes_error(s.attn)) return error;
        if (s.attn.heads * s.attn.head_dim % I8T_GROUP_COLS != 0) return "heads * head_dim of the sparse attention must be a multiple of 128";
        if (s.attn.rot_half > 0 && s.inv_freq == nullptr) return "the rotation of the sparse attention needs inv_freq";
    }
    if (s.ple_dim != 0 || s.ple_taps != 0 || s.ple_dilation != 0) {
        if (s.ple_dim < I8T_GROUP_COLS || s.ple_dim % I8T_GROUP_COLS != 0) return "ple_dim must be a positive multiple of 128";
        if (s.ple_taps < 1 || s.ple_taps > DELTA_MAX_TAPS || s.ple_dilation < 1)
            return "the convolution of the n-gram layers needs 1..DELTA_MAX_TAPS taps and a positive dilation";
    }
    return nullptr;
}

Step::Step(const StepShape &shape, int n_pos, SeqState *state, bool keep_block, bool twins, const Step *share, bool share_logits)
    : dev{}, host{}, shape_(shape), n_pos_(n_pos), state_(state), keep_block_(keep_block), twins_(twins), owns_(share == nullptr) {
    error_ = check_shape(shape, n_pos);
    if (error_ == nullptr && state != nullptr) {
        const q4g_delta_sizes &a = shape.delta, &b = state->shape().delta;
        if (state->error() != nullptr) error_ = state->error();
        else if (state->shape().delta_layers > 0 &&
                 (a.key_heads != b.key_heads || a.value_heads != b.value_heads || a.key_dim != b.key_dim || a.value_dim != b.value_dim ||
                  a.taps != b.taps))
            error_ = "the state of the sequence does not have the Gated DeltaNet sizes of the shape";
        else if (state->shape().attn_layers > 0 && !same_attn(shape.attn, state->shape().attn))
            error_ = "the state of the sequence does not have the sparse-attention sizes of the shape";
    }
    if (error_ == nullptr && keep_block && state == nullptr) error_ = "a step that keeps its block needs the state of a sequence";
    if (error_ == nullptr && share != nullptr) {
        if (share->error_ != nullptr || !share->owns_ || share->n_pos_ < n_pos || (twins && !share->twins_) ||
            share->shape_.hidden != shape.hidden || share->shape_.rank != shape.rank || share->shape_.experts != shape.experts ||
            share->shape_.width != shape.width || share->shape_.shared_width != shape.shared_width ||
            share->shape_.vocab != shape.vocab || share->shape_.delta.value_heads != shape.delta.value_heads ||
            !same_attn(share->shape_.attn, shape.attn) || share->shape_.ple_dim != shape.ple_dim)
            error_ = "the shared step does not match this shape or has fewer positions";
    }
    if (error_ != nullptr) return;
    {
        const int threads = env_int("Q4G_PREP_THREADS", 0);
        if (threads % 32 == 0 && threads >= 32 * MAX_VEC && threads <= 1024) prep_threads = threads;
        f16_segs = env_int("Q4G_F16_SEGS", f16_segs);
        lin_ahead = env_int("Q4G_LIN_AHEAD", lin_ahead);
        state_prefetch = env_int("Q4G_STATE_PREFETCH", state_prefetch ? 1 : 0) != 0;
        l2_prefetch_kb = env_int("Q4G_L2_PREFETCH_KB", l2_prefetch_kb);
        prefetch_blocks = env_int("Q4G_PREFETCH_BLOCKS", prefetch_blocks);
        graph = env_int("Q4G_GRAPH", graph ? 1 : 0) != 0;
        attn_threads = env_int("Q4G_ATTN_THREADS", attn_threads);
        decode_float = decode_float_default() ? 1 : 0;
    }
    const StepShape &s = shape_;
    // A buffer without values (a shape without Gated DeltaNet layers) stays a null pointer.
    // When `share != nullptr`, `h` (and optionally `logits`) stay private to this Step so callers like Mtp::draft
    // can keep reading an earlier Step's h/logits while running this Step; all other scratch buffers alias `share`.
#define X(type, name, per_position, on_top)                                                                      \
    {                                                                                                            \
        const size_t bytes = sizeof(type) * (static_cast<size_t>(n_pos) * (per_position) + (on_top));            \
        if (bytes != 0) {                                                                                        \
            const bool is_private =                                                                              \
                share == nullptr || std::strcmp(#name, "h") == 0 || (!share_logits && std::strcmp(#name, "logits") == 0); \
            if (!is_private) {                                                                                   \
                host.name = twins_ ? share->host.name : nullptr;                                                 \
                dev.name = share->dev.name;                                                                      \
                buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
            } else {                                                                                             \
                if (twins_) {                                                                                    \
                    host_memory_.emplace_back(new unsigned char[bytes]);                                         \
                    host.name = reinterpret_cast<type *>(host_memory_.back().get());                             \
                }                                                                                                \
                dev.name = static_cast<type *>(q4g_dev_alloc(bytes));                                            \
                if (dev.name != nullptr) {                                                                       \
                    owned_dev_.push_back(dev.name);                                                              \
                    owned_dev_bytes_ += bytes;                                                                   \
                }                                                                                                \
                buffers_.push_back({#name, bytes, dev.name, host.name});                                         \
            }                                                                                                    \
        }                                                                                                        \
    }
    Q4G_STEP_BUFFERS(X)
#undef X
    const uint32_t marker = kMarker;
    for (const Buffer &b : buffers_) {
        if (b.dev == nullptr) {
            error_ = "no device memory for the buffers of the step";
            return;
        }
        const bool is_private =
            owns_ || std::strcmp(b.name, "h") == 0 || (!share_logits && std::strcmp(b.name, "logits") == 0);
        if (is_private && twins_)
            for (size_t i = 0; i < b.bytes; i += sizeof marker) std::memcpy(static_cast<uint8_t *>(b.host) + i, &marker, sizeof marker);
    }
    if (twins_) {
        // The counters of attn.attend and of the argmax node start at 0 (each launch leaves them at 0).
        if (owns_) {
            if (host.attn_count != nullptr) std::memset(host.attn_count, 0, sizeof(uint32_t) * static_cast<size_t>(n_pos) * s.attn.kv_heads);
            std::memset(host.argmax_count, 0, sizeof(uint32_t) * static_cast<size_t>(n_pos));
            if (!upload()) error_ = "the upload of the buffers failed";
        } else {
            for (const Buffer &b : buffers_) {
                const bool is_private =
                    std::strcmp(b.name, "h") == 0 || (!share_logits && std::strcmp(b.name, "logits") == 0);
                if (is_private && !q4g_dev_upload(b.dev, b.host, b.bytes)) {
                    error_ = "the upload of the buffers failed";
                    break;
                }
            }
        }
    } else {
        for (const Buffer &b : buffers_) {
            const bool is_private =
                owns_ || std::strcmp(b.name, "h") == 0 || (!share_logits && std::strcmp(b.name, "logits") == 0);
            if (is_private && !q4g_dev_zero(b.dev, b.bytes)) {
                error_ = "the zero of the buffers failed";
                break;
            }
        }
    }
    if (error_ == nullptr && dev.attn_info != nullptr) {
        rope_bytes_ = dev.attn_rope != nullptr ? sizeof(float) * (static_cast<size_t>(s.attn.ratio - 1 + MAX_VEC) * 2 * s.attn.rot_half + 1) : 0;
        begin_pinned_ = q4g_host_alloc(4 * sizeof(int32_t) + rope_bytes_);
        if (begin_pinned_ == nullptr) error_ = "no pinned host memory for the positions of a block";
    }
}

Step::~Step() {
    drop_launches();
    for (void *p : owned_dev_) q4g_dev_free(p);
    q4g_host_free(begin_pinned_);
}

void Step::drop_launches() {
    for (const GraphPart &part : graphs_) q4g_graph_free(part.graph);
    graphs_.clear();
    graphs_made_ = false;
    begin_in_graph_ = false;
    launches_.clear();
    launches_key_.clear();
    launches_error_ = nullptr;
}

const std::vector<Node> &Step::launches() {
    const std::vector<long long> key = {static_cast<long long>(nodes_.size()), l2_prefetch_kb, prefetch_blocks};
    if (key == launches_key_) return launches_;
    drop_launches();
    launches_key_ = key;
    if (l2_prefetch_kb < 0 || prefetch_blocks < 1) {
        launches_error_ = "l2_prefetch_kb must not be negative and prefetch_blocks must be positive";
        return launches_;
    }
    launches_ = nodes_;
    if (l2_prefetch_kb == 0) return launches_;
    // A run of device nodes that are not linear, followed by a linear node: the first node of the run starts
    // the prefetch on the second stream, the linear node first waits for it.
    for (size_t i = 0; i < launches_.size(); ++i) {
        const Node &first = launches_[i];
        if (first.host || first.linear || (i > 0 && !launches_[i - 1].host && !launches_[i - 1].linear)) continue;
        size_t j = i;
        bool skip_lists = false;
        while (j < launches_.size() && !launches_[j].host && !launches_[j].linear) skip_lists = skip_lists || launches_[j++].writes_list;
        if (j == launches_.size() || launches_[j].host) continue;
        q4g_prefetch_args a = {};
        a.lin = launches_[j].lin;
        const long long warps = static_cast<long long>(a.lin.n_blocks) * a.lin.block_warps;
        const long long per_warp = static_cast<long long>(l2_prefetch_kb) * 1024 / warps / 128 * 128;
        a.bytes_per_warp = static_cast<int>(std::min<long long>(std::max<long long>(per_warp, 128), 1 << 30));
        a.skip_lists = skip_lists ? 1 : 0;
        const int blocks = prefetch_blocks;
        Node &start = launches_[i];
        start.prefetch = true;
        start.launch = [a, blocks, launch = start.launch]() -> const char * {
            if (!q4g_side_fork()) return "the second stream cannot start";
            const char *error = launch_prefetch(a, blocks, 256);
            if (!q4g_side_back()) return "the second stream cannot end";
            return error != nullptr ? error : launch();
        };
        Node &linear = launches_[j];
        linear.launch = [launch = linear.launch]() -> const char * {
            if (!q4g_side_join()) return "the wait for the second stream failed";
            return launch();
        };
        for (Node *node : {&start, &linear})
            node->kernel = [launch = node->launch, after = node->after]() -> const char * {
                if (const char *error = launch()) return error;
                if (after) after();
                return nullptr;
            };
    }
    return launches_;
}

// The parts of launches() between host operations, each recorded as a graph. On the emulator nothing is
// recorded: graphs_ stays empty and run_kernels launches as usual.
const char *Step::make_graphs() {
    graphs_made_ = true;
    const std::vector<Node> &list = launches_;
    for (size_t first = 0; first < list.size();) {
        if (list[first].host) {
            ++first;
            continue;
        }
        size_t end = first;
        while (end < list.size() && !list[end].host) ++end;
        if (!q4g_graph_begin()) return nullptr;
        // The copies of begin_block are the first nodes of the first graph when it starts the list.
        const bool with_begin = first == 0 && uses_positions();
        if (with_begin)
            if (const char *error = begin_copies()) {
                q4g_graph_free(q4g_graph_end());
                graphs_made_ = false;
                return error;
            }
        for (size_t k = first; k < end; ++k)
            if (const char *error = list[k].launch()) {
                q4g_graph_free(q4g_graph_end());
                graphs_made_ = false;
                return error;
            }
        q4g_graph *graph = q4g_graph_end();
        if (graph == nullptr) {
            graphs_made_ = false;
            return "the record of a graph failed";
        }
        graphs_.push_back({first, end, graph});
        if (with_begin) begin_in_graph_ = true;
        first = end;
    }
    return nullptr;
}

bool Step::upload() {
    if (!twins_) return false;
    for (const Buffer &b : buffers_)
        if (!q4g_dev_upload(b.dev, b.host, b.bytes)) return false;
    return true;
}

const char *Step::first_difference() {
    if (!twins_) return "no host mirror (twins disabled)";
    std::vector<uint8_t> on_dev;
    for (const Buffer &b : buffers_) {
        on_dev.resize(b.bytes);
        if (!q4g_dev_download(on_dev.data(), b.dev, b.bytes)) return "download failed";
        if (std::memcmp(on_dev.data(), b.host, b.bytes) != 0) return b.name;
    }
    return state_ != nullptr ? state_->first_difference() : nullptr;
}

const char *Step::prepare_block() {
    if (error_ != nullptr) return error_;
    if (!uses_positions()) return nullptr;
    // The pinned memory may still be read by a copy of an earlier run of this step.
    if (launched_ && q4g_sync_epoch() == launch_epoch_ && !q4g_stream_wait()) return "the wait for the device failed";
    launched_ = false;
    const q4g_attn_sizes &z = shape_.attn;
    const int F = z.rot_half;
    for (const bool on_device : {true, false}) {
        if (!on_device && !twins_) continue;
        const int64_t tokens = state_->tokens(on_device);
        if (n_attn_ > 0 && tokens + n_pos_ > z.max_tokens) return "the cache of the sequence has no room for the block";
        if (tokens + n_pos_ > 0x7fffffff) return "the sequence is too long";
        const int32_t info[4] = {static_cast<int32_t>(tokens), 0, 0, 0};
        // The table of the angles, the whole buffer (rows after the block are 0).
        std::vector<float> table(rope_bytes_ / sizeof(float), 0.f);
        if (n_attn_ > 0) {
            const int tail = static_cast<int>(tokens % z.ratio), rows = tail + n_pos_;
            const int64_t base = tokens - tail;
            for (int r = 0; r < rows; ++r) {
                const float p = static_cast<float>(base + r);   // the angles as rope_angles of ../core computes them
                for (int i = 0; i < F; ++i) {
                    const float angle = p * shape_.inv_freq[i];
                    table[static_cast<size_t>(r) * 2 * F + i] = std::cos(angle);
                    table[static_cast<size_t>(r) * 2 * F + F + i] = std::sin(angle);
                }
            }
        }
        uint8_t *to = on_device ? static_cast<uint8_t *>(begin_pinned_) : nullptr;
        if (on_device) {
            std::memcpy(to, info, sizeof info);
            if (rope_bytes_ > 0) std::memcpy(to + sizeof info, table.data(), rope_bytes_);
        } else {
            std::memcpy(host.attn_info, info, sizeof info);
            if (rope_bytes_ > 0) std::memcpy(host.attn_rope, table.data(), rope_bytes_);
        }
    }
    return nullptr;
}

const char *Step::begin_copies() {
    if (!uses_positions()) return nullptr;
    const uint8_t *from = static_cast<const uint8_t *>(begin_pinned_);
    if (!q4g_copy_to_dev_async(dev.attn_info, from, 4 * sizeof(int32_t)) ||
        (rope_bytes_ > 0 && !q4g_copy_to_dev_async(dev.attn_rope, from + 4 * sizeof(int32_t), rope_bytes_)))
        return "the copy of the positions to the device failed";
    return nullptr;
}

const char *Step::begin_block() {
    if (const char *error = prepare_block()) return error;
    if (const char *error = begin_copies()) return error;
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    return nullptr;
}

const char *Step::run_kernels() {
    if (error_ != nullptr) return error_;
    if (const char *error = prepare_block()) return error;
    const std::vector<Node> &list = launches();
    if (launches_error_ != nullptr) return launches_error_;
    if (graph && !graphs_made_)
        if (const char *error = make_graphs()) return error;
    if (!(graph && begin_in_graph_))
        if (const char *error = begin_copies()) return error;
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    size_t next_graph = 0;
    for (size_t i = 0; i < list.size();) {
        if (graph && next_graph < graphs_.size() && graphs_[next_graph].first == i) {
            const GraphPart &part = graphs_[next_graph++];
            if (!q4g_graph_run(part.graph)) return "the launch of a graph failed";
            for (size_t k = part.first; k < part.end; ++k)
                if (list[k].after) list[k].after();
            i = part.end;
            continue;
        }
        if (const char *error = list[i].kernel()) return error;
        ++i;
    }
    return nullptr;
}

const char *Step::run_twins() {
    if (!twins_) return "no host mirror (twins disabled)";
    if (const char *error = prepare_block()) return error;
    if (const char *error = begin_copies()) return error;
    launched_ = uses_positions();
    launch_epoch_ = q4g_sync_epoch();
    for (const Node &node : nodes_) node.twin();
    return nullptr;
}

// The threads of a block of a prep node whose blocks each work on `values` values and need `least_warps` warps.
int Step::threads_for(int values, int least_warps) const {
    if (prep_threads != 0) return prep_threads;
    const int wanted = (values / 2 + 31) / 32 * 32, least = 32 * least_warps;
    return wanted < least ? least : wanted > 1024 ? 1024 : wanted;
}

// The buffers as the positions first, first + 1, .. see them.
StepBuffers Step::from(const StepBuffers &b, int first) const {
    const StepShape &s = shape_;
    StepBuffers moved = b;
#define X(type, name, per_position, on_top) moved.name = b.name != nullptr ? b.name + static_cast<size_t>(first) * (per_position) : nullptr;
    Q4G_STEP_BUFFERS(X)
#undef X
    return moved;
}

template <typename Args, typename Launch, typename Twin>
void Step::add(std::string name, const Args &on_dev, const Args &on_host, Launch launch, Twin twin) {
    Node node = make_node(std::move(name), [=]() -> const char * { return launch(on_dev); }, [=] { twin(on_host); });
    node.launch = node.kernel;
    nodes_.push_back(std::move(node));
}

q4g_lin_part Step::f16_part(const uint16_t *w, int rows, int cols, const float *x, float *y, int n_vec) const {
    const int segs = f16_segs > 0 ? f16_segs : default_f16_segs(cols);
    return lin_f16_part(w, rows, cols, x, y, n_vec, default_f16_warps(rows, n_vec, segs), segs);
}

q4g_lin_part Step::tiled_part(int kind, const uint8_t *w, int rows, int cols, const uint32_t *planes, const float *sx,
                              const float *x_float, float *y, int n_vec) const {
    q4g_lin_part p = lin_tiled_part(kind, w, rows, cols, planes, sx, y, n_vec, split_of(rows, cols));
    if (decode_float != 0) {
        p.in = x_float;
        p.sx = nullptr;
    }
    return p;
}

const char *Step::add_linear(std::string name, q4g_lin_args on_dev, q4g_lin_args on_host) {
    if (decode_float != 0) return add_dread(std::move(name), on_dev, on_host);
    on_dev.ahead = lin_ahead;
    on_dev.multi = lin_multi;
    on_dev.stage_kb = lin_stage_kb;
    if (const char *error = lin_finish(on_dev)) return error;
    on_host.block_warps = on_dev.block_warps;   // the twin reads none of these; they say how the kernel splits the work
    on_host.n_blocks = on_dev.n_blocks;
    for (int k = 0; k < on_dev.n_parts; ++k) {
        on_host.part[k].mat_blocks = on_dev.part[k].mat_blocks;
        on_host.part[k].first_block = on_dev.part[k].first_block;
    }
    add(std::move(name), on_dev, on_host, launch_linear, twin_linear);
    Node &node = nodes_.back();
    node.blocks = on_dev.n_blocks;
    node.linear = true;
    node.lin = on_dev;
    for (int k = 0; k < on_dev.n_parts; ++k)
        (on_dev.part[k].list != nullptr ? node.expert_bytes : node.weight_bytes) += lin_weight_bytes(on_dev.part[k]);
    return nullptr;
}

q4g_write_args Step::write_args(const StepBuffers &b, int mode, int count) const {
    q4g_write_args a = {};
    a.mode = mode;
    a.hid = shape_.hidden;
    a.n_pos = count;
    a.h = b.h;
    a.y = b.y;
    a.inject = b.inject;
    a.weight = b.weight;
    a.out = b.out;
    a.gate = b.gate;
    a.shared_out = b.sh_out;
    return a;
}

// The five nodes of a hyper-connection read of the positions first .. first + count - 1. Its prep A does the
// pending write. x_s8, x_s4: the kinds of planes that the consumers of x need.
const char *Step::add_read(const std::string &name, const HcWeights &on_dev, const HcWeights &on_host, int first, int count,
                           bool x_s8, bool x_s4) {
    const StepBuffers bd = from(dev, first), bh = from(host, first);
    const int hid = shape_.hidden, hh = STREAMS * hid, rank = shape_.rank;
    const int threads_a = threads_for(hh, STREAMS), threads_b = threads_for(rank, 1), threads_c = threads_for(hid, 1);
    const int mode = pending_;
    pending_ = WRITE_NONE;

    const auto prep_a = [&](const StepBuffers &b, const HcWeights &w) {
        q4g_prep_a_args a = {};
        a.write = write_args(b, mode, count);
        a.norm1p = w.norm1p;
        a.normed = b.normed;
        a.planes = decode_float != 0 ? q4g_planes_out{nullptr, nullptr, nullptr} : q4g_planes_out{nullptr, b.normed_p8, b.normed_sx};
        a.eps = shape_.eps;
        return a;
    };
    add(name + ".prep_a", prep_a(bd, on_dev), prep_a(bh, on_host),
        [threads_a](const q4g_prep_a_args &a) { return launch_prep_a(a, threads_a); }, twin_prep_a);

    const auto lin_down = [&](const StepBuffers &b, const HcWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.down, rank, hh, b.normed_p8, b.normed_sx, b.normed, b.down_raw, count);
        if (w.inject != nullptr)
            a.part[a.n_parts++] = f16_part(w.inject, STREAMS, hh, b.normed, b.inject_raw, count);
        return a;
    };
    const bool with_inject = on_dev.inject != nullptr;
    if (const char *error = add_linear(name + (with_inject ? ".lin_down_inject" : ".lin_down"), lin_down(bd, on_dev), lin_down(bh, on_host)))
        return error;

    const auto prep_b = [&](const StepBuffers &b) {
        return q4g_prep_b_args{b.down_raw, b.d,
                               decode_float != 0 ? q4g_planes_out{nullptr, nullptr, nullptr} : q4g_planes_out{nullptr, b.d_p8, b.d_sx},
                               with_inject ? b.inject_raw : nullptr, b.inject, rank, count};
    };
    add(name + ".prep_b", prep_b(bd), prep_b(bh), [threads_b](const q4g_prep_b_args &a) { return launch_prep_b(a, threads_b); }, twin_prep_b);

    const auto lin_up = [&](const StepBuffers &b, const HcWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.up, hh, rank, b.d_p8, b.d_sx, b.d, b.u, count);
        return a;
    };
    if (const char *error = add_linear(name + ".lin_up", lin_up(bd, on_dev), lin_up(bh, on_host))) return error;

    const auto prep_c = [&](const StepBuffers &b) {
        const bool planes = (x_s8 || x_s4) && decode_float == 0;
        return q4g_prep_c_args{b.u, b.normed, b.x,
                               {x_s4 && decode_float == 0 ? b.x_p4 : nullptr, x_s8 && decode_float == 0 ? b.x_p8 : nullptr,
                                planes ? b.x_sx : nullptr},
                               hid, count};
    };
    add(name + ".prep_c", prep_c(bd), prep_c(bh), [threads_c](const q4g_prep_c_args &a) { return launch_prep_c(a, threads_c); }, twin_prep_c);
    return nullptr;
}

const char *Step::add_layer(const LayerWeights &on_dev, const LayerWeights &on_host, HostOperation attention) {
    if (error_ != nullptr) return error_;
    const std::string name = "L" + std::to_string(n_layers_++);
    const int hid = shape_.hidden, m = n_pos_;

    if (const char *error = add_read(name + ".attn", on_dev.attn_hc, on_host.attn_hc, 0, m, false, false)) return error;
    {
        // The host operation: on the device buffers through a download and an upload.
        const size_t bytes = static_cast<size_t>(m) * hid * sizeof(float);
        float *dev_x = dev.x, *dev_y = dev.y, *host_x = host.x, *host_y = host.y;
        nodes_.push_back(make_node(name + ".attn.operation",
                          [=]() -> const char * {
                              std::vector<float> x(static_cast<size_t>(m) * hid), y(x.size());
                              if (!q4g_dev_download(x.data(), dev_x, bytes)) return "the download of x failed";
                              attention(m, hid, x.data(), y.data());
                              return q4g_dev_upload(dev_y, y.data(), bytes) ? nullptr : "the upload of y failed";
                          },
                          [=] { attention(m, hid, host_x, host_y); }));
        nodes_.back().host = true;
        pending_ = WRITE_Y;
    }
    return add_mlp(name, on_dev, on_host);
}

void Step::set_aux_tap(float *aux_dev, float *aux_host, const std::vector<int> &tap_layers) {
    aux_dev_ = aux_dev;
    aux_host_ = aux_host;
    tap_layers_ = tap_layers;
}

const char *Step::add_delta_layer(const LayerWeights &on_dev, const LayerWeights &on_host, const DeltaWeights &delta_dev,
                                  const DeltaWeights &delta_host) {
    if (error_ != nullptr) return error_;
    if (state_ == nullptr || !has_delta(shape_)) return "a Gated DeltaNet layer needs the state of a sequence and the sizes of the shape";
    if (n_delta_ >= state_->shape().delta_layers) return "the state of the sequence has no further Gated DeltaNet layer";
    const StepShape &s = shape_;
    const q4g_delta_sizes &d = s.delta;
    const int hid = s.hidden, m = n_pos_, hv = d.value_heads, key_all = d.key_heads * d.key_dim, val_all = hv * d.value_dim;
    const int conv_dim = 2 * key_all + val_all, layer = n_delta_;
    const int threads = delta_threads != 0 ? delta_threads : delta_block_threads(d), planes_threads = threads_for(val_all, 1);
    const bool keep = keep_block_;
    if (threads % 32 != 0 || threads < delta_block_threads(d) || threads > 1024)
        return "delta_threads must be a multiple of 32 in delta_block_threads..1024";
    const std::string name = "L" + std::to_string(n_layers_++);
    ++n_delta_;

    if (const char *error = add_read(name + ".attn", on_dev.attn_hc, on_host.attn_hc, 0, m, true, false)) return error;
    if (aux_dev_ != nullptr && !tap_layers_.empty()) {
        const int layer_idx = n_layers_ - 1;
        for (int slot = 0; slot < static_cast<int>(tap_layers_.size()); ++slot) {
            if (tap_layers_[static_cast<size_t>(slot)] == layer_idx) {
                const q4g_dflash2_pack_tap_args td = {dev.x, aux_dev_, m, hid, static_cast<int>(tap_layers_.size()), slot};
                const q4g_dflash2_pack_tap_args th = {host.x, aux_host_, m, hid, static_cast<int>(tap_layers_.size()), slot};
                add(name + ".attn.aux_tap", td, th, launch_dflash2_pack_tap, twin_dflash2_pack_tap);
                break;
            }
        }
    }

    // The first matrices. `in_qkv` writes the rows of the block behind the kept rows of the state.
    const auto lin_in = [&](const StepBuffers &b, const StateBuffers &st, const DeltaWeights &w) {
        q4g_lin_args a = {};
        float *rows_dst = st.rows != nullptr ? st.rows + static_cast<size_t>(d.taps - 1) * conv_dim : nullptr;
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.in_qkv, conv_dim, hid, b.x_p8, b.x_sx, b.x, rows_dst, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.in_z, val_all, hid, b.x_p8, b.x_sx, b.x, b.delta_z, m);
        a.part[a.n_parts++] = f16_part(w.in_a, hv, hid, b.x, b.delta_a, m);
        a.part[a.n_parts++] = f16_part(w.in_b, hv, hid, b.x, b.delta_b, m);
        return a;
    };
    const StateBuffers state_dev = state_->layer(state_->dev, layer), state_host = state_->layer(state_->host, layer);
    if (const char *error = add_linear(name + ".delta.lin_in", lin_in(dev, state_dev, delta_dev), lin_in(host, state_host, delta_host)))
        return error;

    const auto state_node = [&](const StepBuffers &b, const StateBuffers &st, const DeltaWeights &w) {
        q4g_delta_args a = {};
        a.sizes = d;
        a.n_pos = m;
        a.gate_sigmoid = s.gate_sigmoid;
        a.keep = keep ? 1 : 0;
        a.prefetch_s = state_prefetch ? 1 : 0;
        a.sequential = delta_sequential ? 1 : 0;
        a.eps = s.eps;
        a.conv_w = w.conv;
        a.a_log = w.a_log;
        a.dt_bias = w.dt_bias;
        a.norm_w = w.norm_w;
        a.z = b.delta_z;
        a.a_raw = b.delta_a;
        a.b_raw = b.delta_b;
        a.s = st.s;
        a.rows = st.rows;
        a.decay = st.decay;
        a.k = st.k;
        a.delta = st.delta;
        a.gated = b.delta_gated;
        return a;
    };
    {
        // The state learns that the node has run: a commit needs the block of every layer.
        const q4g_delta_args on_dev_args = state_node(dev, state_dev, delta_dev), on_host_args = state_node(host, state_host, delta_host);
        SeqState *state = state_;
        Node node = make_node(name + ".delta.state", nullptr, [=] {
            twin_delta(on_host_args);
            state->block_done(false, layer, m, keep);
        });
        node.blocks = d.key_heads;
        node.weight_bytes = (static_cast<size_t>(conv_dim) * d.taps + 2 * static_cast<size_t>(hv) + d.value_dim) * sizeof(float);
        node.state_bytes = (static_cast<size_t>(hv) * d.key_dim * d.value_dim + static_cast<size_t>(d.taps - 1 + m) * conv_dim) * sizeof(float);
        node.launch = [=]() -> const char * { return launch_delta(on_dev_args, threads); };
        node.after = [=] { state->block_done(true, layer, m, keep); };
        node.kernel = [launch = node.launch, after = node.after]() -> const char * {
            if (const char *error = launch()) return error;
            after();
            return nullptr;
        };
        nodes_.push_back(std::move(node));
    }

    if (decode_float == 0) {
        uint32_t *planes_dev = dev.delta_gated_p8, *planes_host = host.delta_gated_p8;
        const float *gated_dev = dev.delta_gated, *gated_host = host.delta_gated;
        float *sx_dev = dev.delta_gated_sx, *sx_host = host.delta_gated_sx;
        Node node = make_node(name + ".delta.planes",
                              [=]() -> const char * { return digit_planes(gated_dev, m, val_all, PLANES_S8, planes_dev, sx_dev, planes_threads); },
                              [=] { twin_digit_planes(gated_host, m, val_all, PLANES_S8, planes_host, sx_host); });
        node.launch = node.kernel;
        nodes_.push_back(std::move(node));
    }

    const auto lin_out = [&](const StepBuffers &b, const DeltaWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.out, hid, val_all, b.delta_gated_p8, b.delta_gated_sx, b.delta_gated, b.y, m);
        return a;
    };
    if (const char *error = add_linear(name + ".delta.lin_out", lin_out(dev, delta_dev), lin_out(host, delta_host))) return error;
    pending_ = WRITE_Y;
    return add_mlp(name, on_dev, on_host);
}

const char *Step::add_attn_layer(const LayerWeights &on_dev, const LayerWeights &on_host, const AttnWeights &attn_dev,
                                 const AttnWeights &attn_host) {
    if (error_ != nullptr) return error_;
    if (state_ == nullptr || !has_attn(shape_)) return "a sparse-attention layer needs the state of a sequence and the sizes of the shape";
    if (n_attn_ >= state_->shape().attn_layers) return "the state of the sequence has no further sparse-attention layer";
    if (attn_threads % 32 != 0 || attn_threads < 32 || attn_threads > NODE_MAX_THREADS)
        return "attn_threads must be a multiple of 32 in 32..1024";
    const StepShape &s = shape_;
    const q4g_attn_sizes &z = s.attn;
    const int hid = s.hidden, m = n_pos_, D = z.head_dim, q_dim = z.heads * D, kv_dim = z.kv_heads * D;
    const int iqk_rows = (z.idx_heads + 1) * z.idx_dim, layer = n_attn_, state_layer = state_->shape().delta_layers + layer;
    const int threads = attn_threads, format = state_->shape().cache_format;
    const bool keep = keep_block_;
    const std::string name = "L" + std::to_string(n_layers_++);
    ++n_attn_;

    if (const char *error = add_read(name + ".attn", on_dev.attn_hc, on_host.attn_hc, 0, m, true, false)) return error;
    if (aux_dev_ != nullptr && !tap_layers_.empty()) {
        const int layer_idx = n_layers_ - 1;
        for (int slot = 0; slot < static_cast<int>(tap_layers_.size()); ++slot) {
            if (tap_layers_[static_cast<size_t>(slot)] == layer_idx) {
                const q4g_dflash2_pack_tap_args td = {dev.x, aux_dev_, m, hid, static_cast<int>(tap_layers_.size()), slot};
                const q4g_dflash2_pack_tap_args th = {host.x, aux_host_, m, hid, static_cast<int>(tap_layers_.size()), slot};
                add(name + ".attn.aux_tap", td, th, launch_dflash2_pack_tap, twin_dflash2_pack_tap);
                break;
            }
        }
    }

    const auto lin_qkv = [&](const StepBuffers &b, const AttnWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.q, 2 * q_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_qg, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.k, kv_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_k, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.v, kv_dim, hid, b.x_p8, b.x_sx, b.x, b.attn_v, m);
        a.part[a.n_parts++] = f16_part(w.idx_qk, iqk_rows, hid, b.x, b.attn_iqk, m);
        return a;
    };
    if (const char *error = add_linear(name + ".attn.lin_qkv", lin_qkv(dev, attn_dev), lin_qkv(host, attn_host))) return error;

    const AttnBuffers cache_dev = state_->attn_layer(state_->attn_dev, layer), cache_host = state_->attn_layer(state_->attn_host, layer);
    const auto prep = [&](const StepBuffers &b, const AttnBuffers &c, const AttnWeights &w) {
        q4g_attn_prep_args a = {};
        a.sizes = z;
        a.n_pos = m;
        a.format = format;
        a.keep = keep ? 1 : 0;
        a.eps = s.eps;
        a.info = b.attn_info;
        a.rope = b.attn_rope;
        a.q_norm = w.q_norm1p;
        a.k_norm = w.k_norm1p;
        a.iq_norm = w.iq_norm1p;
        a.ik_norm = w.ik_norm1p;
        a.qg = b.attn_qg;
        a.k_raw = b.attn_k;
        a.v_raw = b.attn_v;
        a.iqk = b.attn_iqk;
        a.q = b.attn_q;
        a.iq = b.attn_iq;
        a.k_cache = c.k;
        a.v_cache = c.v;
        a.group_keys = c.group_keys;
        a.raw = c.raw;
        return a;
    };
    {
        // The state learns that the node has run: a commit needs the block of every layer.
        const q4g_attn_prep_args on_dev_args = prep(dev, cache_dev, attn_dev), on_host_args = prep(host, cache_host, attn_host);
        SeqState *state = state_;
        Node node = make_node(name + ".attn.prep", nullptr, [=] {
            twin_attn_prep(on_host_args);
            state->block_done(false, state_layer, m, keep);
        });
        node.blocks = m + 1;
        node.weight_bytes = (2 * static_cast<size_t>(D) + 2 * static_cast<size_t>(z.idx_dim)) * sizeof(float);
        node.launch = [=]() -> const char * { return launch_attn_prep(on_dev_args, threads); };
        node.after = [=] { state->block_done(true, state_layer, m, keep); };
        node.kernel = [launch = node.launch, after = node.after]() -> const char * {
            if (const char *error = launch()) return error;
            after();
            return nullptr;
        };
        nodes_.push_back(std::move(node));
    }

    const auto scores = [&](const StepBuffers &b, const AttnBuffers &c) {
        return q4g_attn_scores_args{z, m, format, b.attn_info, b.attn_iq, c.group_keys, b.attn_scores};
    };
    add(name + ".attn.scores", scores(dev, cache_dev), scores(host, cache_host),
        [threads](const q4g_attn_scores_args &a) { return launch_attn_scores(a, threads); }, twin_attn_scores);
    nodes_.back().blocks = attn_score_blocks(z);

    const auto select = [&](const StepBuffers &b) { return q4g_attn_select_args{z, m, b.attn_info, b.attn_scores, b.attn_groups}; };
    const int select_threads = std::min(4 * threads, NODE_MAX_THREADS);
    add(name + ".attn.select", select(dev), select(host),
        [select_threads](const q4g_attn_select_args &a) { return launch_attn_select(a, select_threads); }, twin_attn_select);
    nodes_.back().blocks = m;

    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const int chunk = attn_default_chunk(z);
    const auto attend = [&](const StepBuffers &b, const AttnBuffers &c) {
        return q4g_attn_attend_args{z,          m,         format, scale, b.attn_info, b.attn_q, b.attn_qg, c.k, c.v, b.attn_groups,
                                    b.attn_out, chunk, b.attn_part, b.attn_count, 0};
    };
    add(name + ".attn.attend", attend(dev, cache_dev), attend(host, cache_host),
        [threads](const q4g_attn_attend_args &a) { return launch_attn_attend(a, threads); }, twin_attn_attend);
    nodes_.back().blocks = m * z.kv_heads * attn_chunks(z, chunk);

    if (decode_float == 0) {
        const int planes_threads = threads_for(q_dim, 1);
        uint32_t *planes_dev = dev.attn_out_p8, *planes_host = host.attn_out_p8;
        const float *out_dev = dev.attn_out, *out_host = host.attn_out;
        float *sx_dev = dev.attn_out_sx, *sx_host = host.attn_out_sx;
        Node node = make_node(name + ".attn.planes",
                              [=]() -> const char * { return digit_planes(out_dev, m, q_dim, PLANES_S8, planes_dev, sx_dev, planes_threads); },
                              [=] { twin_digit_planes(out_host, m, q_dim, PLANES_S8, planes_host, sx_host); });
        node.launch = node.kernel;
        node.blocks = m;
        nodes_.push_back(std::move(node));
    }

    const auto lin_o = [&](const StepBuffers &b, const AttnWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.o, hid, q_dim, b.attn_out_p8, b.attn_out_sx, b.attn_out, b.y, m);
        return a;
    };
    if (const char *error = add_linear(name + ".attn.lin_o", lin_o(dev, attn_dev), lin_o(host, attn_host))) return error;
    pending_ = WRITE_Y;
    return add_mlp(name, on_dev, on_host);
}

// The second read of a layer and its mixture of experts. The write of the operation before is pending.
const char *Step::add_mlp(const std::string &name, const LayerWeights &on_dev, const LayerWeights &on_host) {
    const StepShape &s = shape_;
    const int hid = s.hidden, m = n_pos_;
    const int threads_d = threads_for(std::max(s.shared_width, s.experts * m), m), threads_e = threads_for(s.width, 1);
    if (const char *error = add_read(name + ".mlp", on_dev.mlp_hc, on_host.mlp_hc, 0, m, true, true)) return error;

    const auto route = [&](const StepBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = f16_part(w.router, s.experts, hid, b.x, b.router, m);
        a.part[a.n_parts++] = f16_part(w.shared_gate, 1, hid, b.x, b.gate, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_gate, s.shared_width, hid, b.x_p8, b.x_sx, b.x, b.sh_gate, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_up, s.shared_width, hid, b.x_p8, b.x_sx, b.x, b.sh_up, m);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_route_shared", route(dev, on_dev.moe), route(host, on_host.moe))) return error;

    const auto prep_d = [&](const StepBuffers &b) {
        return q4g_prep_d_args{b.router, b.probs, b.sel, b.weight, b.list, b.sh_gate, b.sh_up, b.sh_act,
                               decode_float != 0 ? q4g_planes_out{nullptr, nullptr, nullptr}
                                                 : q4g_planes_out{nullptr, b.sh_act_p8, b.sh_act_sx},
                               s.experts, s.shared_width, m};
    };
    add(name + ".moe.prep_d", prep_d(dev), prep_d(host), [threads_d](const q4g_prep_d_args &a) { return launch_prep_d(a, threads_d); },
        twin_prep_d);
    nodes_.back().writes_list = true;

    // A part with one matrix per entry of the work list.
    const auto expert_part = [&](const uint8_t *w, size_t stride, int rows, int cols, const uint32_t *planes, const float *sx,
                                 const float *x_float, float *y, const int32_t *list, int in_shift, int kind = LIN_I4T) {
        q4g_lin_part p = tiled_part(kind, w, rows, cols, planes, sx, x_float, y, 0);
        p.w_stride = stride;
        p.list = list;
        p.in_shift = in_shift;
        p.max_entries = std::min(TOP_K * m, s.experts);
        p.max_vec = m;   // an expert gets at most one entry per position: the kernel for m vectors
        return p;
    };
    const auto gate_up = [&](const StepBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = expert_part(w.gate_up, w.gate_up_stride, 2 * s.width, hid,
                                          w.gate_up_i8 ? b.x_p8 : b.x_p4, b.x_sx, b.x, b.gu, b.list, kSlotShift,
                                          w.gate_up_i8 ? LIN_I8T : LIN_I4T);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_gate_up", gate_up(dev, on_dev.moe), gate_up(host, on_host.moe))) return error;

    const auto prep_e = [&](const StepBuffers &b) {
        // act_p4 holds the planes of the kind that the bank `down` reads: 4-bit, or 8-bit for an i8t bank
        if (decode_float != 0) return q4g_prep_e_args{b.gu, b.act, {nullptr, nullptr, nullptr}, s.width, m};
        if (on_dev.moe.down_i8) return q4g_prep_e_args{b.gu, b.act, {nullptr, b.act_p4, b.act_sx}, s.width, m};
        return q4g_prep_e_args{b.gu, b.act, {b.act_p4, nullptr, b.act_sx}, s.width, m};
    };
    add(name + ".moe.prep_e", prep_e(dev), prep_e(host), [threads_e](const q4g_prep_e_args &a) { return launch_prep_e(a, threads_e); },
        twin_prep_e);

    const auto down = [&](const StepBuffers &b, const MoeWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = expert_part(w.down, w.down_stride, hid, s.width, b.act_p4, b.act_sx, b.act, b.out, b.list, 0,
                                          w.down_i8 ? LIN_I8T : LIN_I4T);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.sh_down, hid, s.shared_width, b.sh_act_p8, b.sh_act_sx, b.sh_act, b.sh_out, m);
        return a;
    };
    if (const char *error = add_linear(name + ".moe.lin_down", down(dev, on_dev.moe), down(host, on_host.moe))) return error;
    pending_ = WRITE_MOE;
    return nullptr;
}

const char *Step::add_write() {
    if (error_ != nullptr) return error_;
    if (pending_ == WRITE_NONE) return "no write is pending";
    const int threads = threads_for(shape_.hidden, 1);
    add("write", write_args(dev, pending_, n_pos_), write_args(host, pending_, n_pos_),
        [threads](const q4g_write_args &a) { return launch_write(a, threads); }, twin_write);
    pending_ = WRITE_NONE;
    return nullptr;
}

const char *Step::add_final_head(const HeadWeights &on_dev, const HeadWeights &on_host, int first, int count) {
    if (error_ != nullptr) return error_;
    if (first < 0 || count < 1 || count > n_pos_ - first) return "the positions of the final head must lie in the block";
    if (on_dev.mixer.inject != nullptr || on_host.mixer.inject != nullptr) return "the final mixer has no inject matrix";
    if (const char *error = add_read("head", on_dev.mixer, on_host.mixer, first, count, true, false)) return error;
    const StepBuffers bd = from(dev, first), bh = from(host, first);
    const auto lm_head = [&](const StepBuffers &b, const HeadWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.lm_head, shape_.vocab, shape_.hidden, b.x_p8, b.x_sx, b.x, b.logits, count);
        return a;
    };
    return add_linear("head.lin_lm_head", lm_head(bd, on_dev), lm_head(bh, on_host));
}

const char *Step::add_ple(const PleWeights &on_dev, const PleWeights &on_host) {
    if (error_ != nullptr) return error_;
    const StepShape &s = shape_;
    if (state_ == nullptr || s.ple_dim <= 0) return "an n-gram layer needs the state of a sequence and shape.ple_dim";
    if (on_dev.rows == nullptr || on_dev.ring == nullptr) return "an n-gram layer needs its rows and its ring";
    const int hid = s.hidden, hh = STREAMS * hid, m = n_pos_, cols = s.ple_dim;
    const int ring_rows = ple_ring_rows(s.ple_taps, s.ple_dilation);
    const std::string name = "L" + std::to_string(n_layers_) + ".ple";
    ++n_ple_;

    if (decode_float == 0) {
        const float *rows_dev = on_dev.rows, *rows_host = on_host.rows;
        uint32_t *planes_dev = dev.ple_rows_p8, *planes_host = host.ple_rows_p8;
        float *sx_dev = dev.ple_rows_sx, *sx_host = host.ple_rows_sx;
        const int threads = default_planes_block_threads(cols, PLANES_S8);
        Node node = make_node(name + ".planes",
                              [=]() -> const char * { return digit_planes(rows_dev, m, cols, PLANES_S8, planes_dev, sx_dev, threads); },
                              [=] {
                                  if (rows_host != nullptr) twin_digit_planes(rows_host, m, cols, PLANES_S8, planes_host, sx_host);
                              });
        node.launch = node.kernel;
        node.blocks = m;
        nodes_.push_back(std::move(node));
    }
    const auto lin = [&](const StepBuffers &b, const PleWeights &w) {
        q4g_lin_args a = {};
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.key_proj, hh, cols, b.ple_rows_p8, b.ple_rows_sx, w.rows, b.ple_key, m);
        a.part[a.n_parts++] = tiled_part(LIN_I8T, w.value_proj, hid, cols, b.ple_rows_p8, b.ple_rows_sx, w.rows, b.ple_value, m);
        return a;
    };
    if (const char *error = add_linear(name + ".lin", lin(dev, on_dev), lin(host, on_host))) return error;

    const int mode = pending_;
    pending_ = WRITE_NONE;
    const int threads_gate = threads_for(hh, 2 * STREAMS);
    const auto gate = [&](const StepBuffers &b, const PleWeights &w) {
        q4g_ple_gate_args a = {};
        a.write = write_args(b, mode, m);
        a.key = b.ple_key;
        a.value = b.ple_value;
        a.norm_key = w.norm_key1p;
        a.norm_query = w.norm_query1p;
        a.norm_conv = w.norm_conv1p;
        a.gated = b.ple_gated;
        a.ring = w.ring;
        a.info = b.attn_info;
        a.ring_rows = ring_rows;
        a.eps = s.eps;
        return a;
    };
    add(name + ".gate", gate(dev, on_dev), gate(host, on_host),
        [threads_gate](const q4g_ple_gate_args &a) { return launch_ple_gate(a, threads_gate); }, twin_ple_gate);
    nodes_.back().blocks = m;
    nodes_.back().weight_bytes = 3 * static_cast<size_t>(hh) * sizeof(float);

    const int threads_conv = 256;
    const auto conv = [&](const StepBuffers &b, const PleWeights &w) {
        return q4g_ple_conv_args{b.h, b.ple_gated, w.ring, w.conv, b.attn_info, hh, m, s.ple_taps, s.ple_dilation, ring_rows};
    };
    add(name + ".conv", conv(dev, on_dev), conv(host, on_host),
        [threads_conv](const q4g_ple_conv_args &a) { return launch_ple_conv(a, threads_conv); }, twin_ple_conv);
    nodes_.back().blocks = m * ((hh + threads_conv - 1) / threads_conv);
    nodes_.back().weight_bytes = static_cast<size_t>(hh) * s.ple_taps * sizeof(float);
    return nullptr;
}

const char *Step::add_argmax(int first, int count) {
    if (error_ != nullptr) return error_;
    if (first < 0 || count < 1 || count > n_pos_ - first) return "the positions of the argmax must lie in the block";
    int blocks = 0, chunk = 0;
    argmax_split(shape_.vocab, blocks, chunk);
    const StepBuffers bd = from(dev, first), bh = from(host, first);
    const auto args = [&](const StepBuffers &b) {
        return q4g_argmax_args{b.logits, shape_.vocab, count, blocks, chunk, b.argmax_part, b.argmax_count, b.argmax_index, b.argmax_value};
    };
    const int threads = 256;
    add("head.argmax", args(bd), args(bh), [threads](const q4g_argmax_args &a) { return launch_argmax(a, threads); }, twin_argmax);
    nodes_.back().blocks = count * blocks;
    return nullptr;
}

const char *Step::add_upload(std::string name, void *dev_dst, void *host_dst, const void *pinned_src, size_t bytes) {
    if (error_ != nullptr) return error_;
    if (dev_dst == nullptr || pinned_src == nullptr || bytes == 0) return "a copy needs its memory and at least one byte";
    Node node = make_node(std::move(name),
                          [=]() -> const char * {
                              return q4g_copy_to_dev_async(dev_dst, pinned_src, bytes) ? nullptr : "the copy to the device failed";
                          },
                          [=] {
                              if (host_dst != nullptr) std::memcpy(host_dst, pinned_src, bytes);
                          });
    node.launch = node.kernel;
    nodes_.push_back(std::move(node));
    return nullptr;
}

const char *Step::add_download(std::string name, void *pinned_dst, const void *dev_src, const void *host_src, size_t bytes) {
    if (error_ != nullptr) return error_;
    if (pinned_dst == nullptr || dev_src == nullptr || bytes == 0) return "a copy needs its memory and at least one byte";
    Node node = make_node(std::move(name),
                          [=]() -> const char * {
                              return q4g_copy_to_host_async(pinned_dst, dev_src, bytes) ? nullptr : "the copy to the host failed";
                          },
                          [=] {
                              if (host_src != nullptr) std::memcpy(pinned_dst, host_src, bytes);
                          });
    node.launch = node.kernel;
    nodes_.push_back(std::move(node));
    return nullptr;
}

}  // namespace q4g
