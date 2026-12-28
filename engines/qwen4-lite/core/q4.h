/* q4.h: C interface of the qwen4-lite engine (text model of Qwen4-35B-A3B).
 *
 * A model is loaded from two files made by convert/q4convert.py: the weights file (kept in memory) and the
 * row-table file (rows are read on demand with pread). A sequence holds the state of one conversation.
 *
 * Every function that returns int returns Q4_OK (0) or a negative error code; q4_last_error() then gives a
 * text for the calling thread. A model may be used by several sequences. One sequence must not be used from
 * two threads at the same time.
 */
#ifndef Q4_H
#define Q4_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(Q4_BUILD_DLL)
#    define Q4_API __declspec(dllexport)
#  elif defined(Q4_USE_DLL)
#    define Q4_API __declspec(dllimport)
#  else
#    define Q4_API
#  endif
#elif defined(Q4_BUILD)
#  define Q4_API __attribute__((visibility("default")))
#else
#  define Q4_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_model q4_model;
typedef struct q4_seq q4_seq;

enum {
    Q4_OK = 0,
    Q4_ERR_ARG = -1,      /* a bad argument (null pointer, token out of range, k out of range, ...) */
    Q4_ERR_IO = -2,       /* a file could not be opened or read */
    Q4_ERR_FORMAT = -3,   /* a file is not a valid Q4 container, or the two files do not belong together */
    Q4_ERR_STATE = -4,    /* the call does not fit the state (commit without peek, snapshot of another model) */
    Q4_ERR_INTERNAL = -5
};

/* Which logits a call writes. */
enum {
    Q4_LOGITS_NONE = 0,   /* nothing is written; `logits` may be NULL */
    Q4_LOGITS_LAST = 1,   /* `logits` gets n_vocab floats: the logits after the last token of the call */
    Q4_LOGITS_ALL = 2     /* `logits` gets n * n_vocab floats: the logits after each token, in order */
};

/* Flags of q4_model_load. */
enum {
    Q4_LOAD_DEFAULT = 0,
    Q4_LOAD_TABLES_IN_MEMORY = 1   /* read the row tables whole into memory (small models, tests). The default
                                      reads single rows from the row-table file with pread. */
};

/* Tap ids for q4_seq_set_taps / q4_seq_get_tap: a layer index 0..n_layers-1 means "the residual streams after
 * this layer" (hc_count * n_hidden floats per token). */
#define Q4_TAP_FINAL_RESIDUAL (-1) /* the residual streams before the final mixer (= after the last layer) */

Q4_API const char *q4_last_error(void);

/* Check the CRC-32 of every tensor in both files and that the files belong together. Reads both files whole. */
Q4_API int q4_files_verify(const char *weights_path, const char *tables_path);

/* ---- model ---------------------------------------------------------------------------------------------- */

/* Returns NULL on failure (see q4_last_error). */
Q4_API q4_model *q4_model_load(const char *weights_path, const char *tables_path, int32_t flags);
Q4_API void q4_model_free(q4_model *model);

/* A text with the hyper-parameters, for people. Writes at most cap - 1 characters and a terminating zero;
 * returns the length of the whole text. */
Q4_API int64_t q4_model_describe(const q4_model *model, char *buf, uint64_t cap);

Q4_API int32_t q4_model_n_vocab(const q4_model *model);
Q4_API int32_t q4_model_n_hidden(const q4_model *model);
Q4_API int32_t q4_model_n_layers(const q4_model *model);
Q4_API int32_t q4_model_hc_count(const q4_model *model);
/* Size in bytes of a state snapshot of a sequence that holds n_tokens tokens. */
Q4_API uint64_t q4_model_state_bytes(const q4_model *model, int64_t n_tokens);

/* Row tables. Table 0 is the token-embedding table; tables 1.. are the n-gram tables in layer order. */
Q4_API int32_t q4_model_n_tables(const q4_model *model);
Q4_API int64_t q4_model_table_rows(const q4_model *model, int32_t table);
Q4_API int32_t q4_model_table_dim(const q4_model *model, int32_t table);
/* Decode n rows of a table into out (n * dim floats). */
Q4_API int q4_model_read_rows(const q4_model *model, int32_t table, const int64_t *rows, int32_t n, float *out);
/* Counters of the row-table file since the model was loaded: number of read calls and bytes read. */
Q4_API void q4_model_table_io(const q4_model *model, uint64_t *n_reads, uint64_t *n_bytes);

/* For tests and tools: the float32 values that the engine computes with for one tensor of the weights file
 * (its name as in the file, for example "layers.0.mlp.experts.down_proj"), row-major.
 * q4_model_tensor_size returns the number of values, 0 when there is no such tensor. */
Q4_API uint64_t q4_model_tensor_size(const q4_model *model, const char *name);
Q4_API int q4_model_tensor_decode(const q4_model *model, const char *name, float *out, uint64_t cap);

/* ---- sequence ------------------------------------------------------------------------------------------- */

Q4_API q4_seq *q4_seq_new(const q4_model *model); /* the model must outlive the sequence */
Q4_API void q4_seq_free(q4_seq *seq);
Q4_API void q4_seq_reset(q4_seq *seq);            /* back to the empty sequence */
Q4_API int64_t q4_seq_n_tokens(const q4_seq *seq);

/* q4_eval works through its tokens in blocks of at most this many positions (1..4096, default 32). The result
 * of q4_eval does not depend on the block size beyond float32 rounding. */
Q4_API int q4_seq_set_max_block(q4_seq *seq, int32_t max_block);

/* Append n >= 1 tokens to the sequence. A call with bad arguments changes nothing. If a row table cannot be
 * read (Q4_ERR_IO), the tokens of the blocks before the failing one stay appended: see q4_seq_n_tokens. */
Q4_API int q4_eval(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits);

/* Compute the logits for n >= 1 candidate next tokens (teacher-forced, as one block) WITHOUT changing the
 * sequence. The block stays pending until q4_commit; a new q4_peek, q4_eval, q4_seq_reset or
 * q4_seq_state_load drops it. The work of the Gated DeltaNet layers grows with n * n: meant for short blocks. */
Q4_API int q4_peek(q4_seq *seq, const int32_t *tokens, int32_t n, int32_t logits_mode, float *logits);

/* Accept the first k tokens (0 <= k <= n) of the pending block: the sequence continues as if only these k
 * tokens had been appended. The pending block is gone afterwards. Q4_ERR_STATE when no block is pending. */
Q4_API int q4_commit(q4_seq *seq, int32_t k);

/* ---- state snapshot ------------------------------------------------------------------------------------- */

/* Everything needed to continue the sequence (a pending block is not part of it). */
Q4_API uint64_t q4_seq_state_bytes(const q4_seq *seq);
/* Returns the number of bytes written, or a negative error code (Q4_ERR_ARG when cap is too small). */
Q4_API int64_t q4_seq_state_save(const q4_seq *seq, void *buf, uint64_t cap);
Q4_API int q4_seq_state_load(q4_seq *seq, const void *buf, uint64_t size);

/* ---- hidden vectors ------------------------------------------------------------------------------------- */

/* Choose the taps (layer indices or Q4_TAP_FINAL_RESIDUAL) that the next q4_eval / q4_peek calls record.
 * n = 0 switches the recording off (the default). */
Q4_API int q4_seq_set_taps(q4_seq *seq, const int32_t *taps, int32_t n);
/* Number of token rows that the last q4_eval / q4_peek call recorded. */
Q4_API int32_t q4_seq_tap_rows(const q4_seq *seq);
/* Copy a tap of the last call: rows * hc_count * n_hidden floats. `cap` is the size of out in floats. */
Q4_API int q4_seq_get_tap(const q4_seq *seq, int32_t tap, float *out, uint64_t cap);

/* ---- the draft module (multi-token prediction, "MTP") ---------------------------------------------------
 *
 * The model's own draft module: one sparse-attention layer that reads the main model's residual streams before
 * its final mixer (tap Q4_TAP_FINAL_RESIDUAL) and the next token, and proposes the token after it (q4_mtp.h
 * says what it computes and cites the sources). Greedy: a draft is the argmax, ties to the lowest token id.
 *
 * Use with a decoder (the "rows" of the module follow the main sequence one for one):
 *   1. the main model evaluates the prompt with the tap Q4_TAP_FINAL_RESIDUAL on and gives the next token y;
 *      q4_mtp_append(prompt streams, [prompt[1..], y]) adds one row per prompt position;
 *   2. q4_mtp_draft(k) proposes d1 .. dk for the tokens after y (the module's state does not change);
 *   3. the main model checks [y, d1 .. d(n-1)] with q4_peek (taps on) and keeps j + 1 of them (q4_commit) with
 *      the next token y'; q4_mtp_append(the first j + 1 tap rows, [d1 .. dj, y']) adds their rows. The rows of
 *      rejected drafts are never added, so the state does not depend on them. Back to 2 with y = y'. */
typedef struct q4_mtp q4_mtp;
typedef struct q4_mtp_seq q4_mtp_seq;

/* mtp_path NULL: the draft module in the model's weights file (converted with it); otherwise the file of
 * `q4convert.py --mtp-only` for this model. NULL on failure (no draft module, or a file of another model). */
Q4_API q4_mtp *q4_mtp_load(const q4_model *model, const char *mtp_path);
Q4_API void q4_mtp_free(q4_mtp *mtp);

Q4_API q4_mtp_seq *q4_mtp_seq_new(const q4_mtp *mtp); /* the module must outlive the sequence */
Q4_API void q4_mtp_seq_free(q4_mtp_seq *seq);
Q4_API void q4_mtp_seq_reset(q4_mtp_seq *seq);
Q4_API int64_t q4_mtp_seq_n_rows(const q4_mtp_seq *seq);

/* Add n >= 1 rows: row p = q4_mtp_seq_n_rows + i from hidden + i * hc_count * n_hidden (the main model's streams
 * at position p, tap Q4_TAP_FINAL_RESIDUAL) and next_tokens[i] (the token at position p + 1). logits: NULL or
 * n_vocab floats, the module's logits after the last row (those of its draft 1). */
Q4_API int q4_mtp_append(q4_mtp_seq *seq, const float *hidden, const int32_t *next_tokens, int32_t n, float *logits);

/* k >= 1 greedy drafts after the last row: drafts[0] from it, drafts[j] from the module's own streams of step j
 * and drafts[j - 1]. logits: NULL or k * n_vocab floats. The state is the same before and after. */
Q4_API int q4_mtp_draft(q4_mtp_seq *seq, int32_t k, int32_t *drafts, float *logits);

/* For tests: the whole state (rows, keys, values, group keys, raw keys of the unfinished group, the streams of
 * the last row) as bytes. Returns the size; writes when cap is large enough. */
Q4_API int64_t q4_mtp_seq_state_save(const q4_mtp_seq *seq, void *buf, uint64_t cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_H */
