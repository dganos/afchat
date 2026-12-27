// q4cli: a small command-line tool on top of the C interface (q4.h).
//
//   q4cli info   <weights file> <row-table file>
//   q4cli verify <weights file> <row-table file>
//   q4cli eval   <weights file> <row-table file> [--block N] [--top K] [--memory-tables] <token id> ...
//
// `eval` feeds the token ids and prints, after each token, the K most likely next tokens with their logits.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "q4.h"

namespace {

int usage() {
    std::fprintf(stderr, "usage: q4cli info   <weights file> <row-table file>\n"
                         "       q4cli verify <weights file> <row-table file>\n"
                         "       q4cli eval   <weights file> <row-table file> [--block N] [--top K] [--memory-tables] "
                         "<token id> ...\n");
    return 2;
}

int cmd_info(const char *weights, const char *tables) {
    q4_model *m = q4_model_load(weights, tables, Q4_LOAD_DEFAULT);
    if (!m) {
        std::fprintf(stderr, "error: %s\n", q4_last_error());
        return 1;
    }
    std::vector<char> text(static_cast<size_t>(q4_model_describe(m, nullptr, 0)) + 1);
    q4_model_describe(m, text.data(), text.size());
    std::fputs(text.data(), stdout);
    q4_model_free(m);
    return 0;
}

int cmd_verify(const char *weights, const char *tables) {
    if (q4_files_verify(weights, tables) != Q4_OK) {
        std::fprintf(stderr, "error: %s\n", q4_last_error());
        return 1;
    }
    std::puts("both files are intact");
    return 0;
}

int cmd_eval(int argc, char **argv) {
    const char *weights = argv[2], *tables = argv[3];
    int block = 0, top = 5, flags = Q4_LOAD_DEFAULT;
    std::vector<int32_t> tokens;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--block" && i + 1 < argc) {
            block = std::atoi(argv[++i]);
        } else if (a == "--top" && i + 1 < argc) {
            top = std::atoi(argv[++i]);
        } else if (a == "--memory-tables") {
            flags = Q4_LOAD_TABLES_IN_MEMORY;
        } else {
            char *end = nullptr;
            const long v = std::strtol(a.c_str(), &end, 10);
            if (end == a.c_str() || *end != '\0') return usage();
            tokens.push_back(static_cast<int32_t>(v));
        }
    }
    if (tokens.empty() || top < 1) return usage();

    q4_model *m = q4_model_load(weights, tables, flags);
    if (!m) {
        std::fprintf(stderr, "error: %s\n", q4_last_error());
        return 1;
    }
    q4_seq *s = q4_seq_new(m);
    int rc = s ? Q4_OK : Q4_ERR_INTERNAL;
    if (rc == Q4_OK && block > 0) rc = q4_seq_set_max_block(s, block);
    const size_t vocab = static_cast<size_t>(q4_model_n_vocab(m));
    std::vector<float> logits(tokens.size() * vocab);
    if (rc == Q4_OK) rc = q4_eval(s, tokens.data(), static_cast<int32_t>(tokens.size()), Q4_LOGITS_ALL, logits.data());
    if (rc != Q4_OK) {
        std::fprintf(stderr, "error: %s\n", q4_last_error());
    } else {
        top = std::min<int>(top, static_cast<int>(vocab));
        std::vector<int32_t> order(vocab);
        for (size_t t = 0; t < tokens.size(); ++t) {
            const float *row = logits.data() + t * vocab;
            for (size_t i = 0; i < vocab; ++i) order[i] = static_cast<int32_t>(i);
            std::partial_sort(order.begin(), order.begin() + top, order.end(),
                              [row](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            std::printf("pos %zu token %d ->", t, tokens[t]);
            for (int i = 0; i < top; ++i) std::printf(" %d:%.6f", order[static_cast<size_t>(i)], row[order[static_cast<size_t>(i)]]);
            std::printf("\n");
        }
        uint64_t reads = 0, bytes = 0;
        q4_model_table_io(m, &reads, &bytes);
        std::printf("row-table file: %llu reads, %llu bytes\n", static_cast<unsigned long long>(reads),
                    static_cast<unsigned long long>(bytes));
    }
    q4_seq_free(s);
    q4_model_free(m);
    return rc == Q4_OK ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) return usage();
    const std::string cmd = argv[1];
    if (cmd == "info" && argc == 4) return cmd_info(argv[2], argv[3]);
    if (cmd == "verify" && argc == 4) return cmd_verify(argv[2], argv[3]);
    if (cmd == "eval") return cmd_eval(argc, argv);
    return usage();
}
