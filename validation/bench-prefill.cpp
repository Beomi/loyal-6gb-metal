// Single-sequence prefill benchmark. Invoke with bench-prefill.py.
// Every timed run starts with empty KV and recurrent state. Request only
// the last position's logits and include GPU synchronization in the timer.
// Accuracy checks use the last logits of each batch or compare every
// position against a temporary reference, outside the speed benchmark.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;

static double seconds(clock_type::time_point from) {
    return std::chrono::duration<double>(clock_type::now() - from).count();
}

static void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "Prefill benchmark failed (%s)\n", reason);
        std::exit(1);
    }
}

// This comparison is independent of the timed path. Process one
// distribution at a time and use log-sum-exp for the next input token.
static void compare_position(const float * ref, const float * cur, int vocab, int pos, int target) {
    const auto a = std::max_element(ref, ref + vocab);
    const auto b = std::max_element(cur, cur + vocab);
    double xx = 0, yy = 0, xy = 0, p = 0, q = 0, kl = 0;
    for (int i = 0; i < vocab; ++i) {
        const double x = ref[i], y = cur[i];
        xx += x*x;
        yy += y*y;
        xy += x*y;
        const double u = std::exp(x - *a);
        p += u;
        q += std::exp(y - *b);
        kl += u*(x - y);
    }
    const double z0 = *a + std::log(p);
    const double z1 = *b + std::log(q);
    require(std::isfinite(xx + yy + xy + z0 + z1 + kl) && xx > 0 && yy > 0, "invalid logits");
    std::printf("POSITION %d %d %d %.17g %.17g %.17g %.17g\n", pos, int(a - ref), int(b - cur),
                xy/std::sqrt(xx*yy), kl/p + z1 - z0,
                target >= 0 ? z0 - ref[target] : 0, target >= 0 ? z1 - cur[target] : 0);
}

int main(int argc, char ** argv) {
    require(argc >= 9 && argc <= 11,
            "expected model, corpus, tokens, microbatch, context, batch, warmup, logits"
            "[, samples[, write|read|verify]]");
    const bool capture = argc >= 10;
    const bool dense = argc == 11;
    const char * ordered = std::getenv("GGML_METAL_TQ1_BIT_ORDERED");
    const bool layouts = dense && std::string(argv[10]) == "verify";
    const bool exact = layouts || (ordered && std::strcmp(ordered, "1") == 0);
    const bool compare = layouts || (dense && std::string(argv[10]) == "read");
    require(!dense || compare || std::string(argv[10]) == "write", "unknown comparison mode");
    std::ofstream samples;
    std::ifstream reference;
    if (compare) {
        reference.open(argv[9], std::ios::binary);
        require(bool(reference), "could not open the reference");
    } else if (capture) {
        samples.open(argv[9], std::ios::binary);
        require(bool(samples), "could not open the sample output");
    }
    const int total = std::atoi(argv[3]);
    const int ubatch = std::atoi(argv[4]);
    const int n_ctx = std::atoi(argv[5]);
    const int batch = std::atoi(argv[6]);
    const int warm = std::atoi(argv[7]);
    require(total > 0 && total <= n_ctx && ubatch > 0 && ubatch <= batch &&
            batch <= n_ctx && warm >= 0 && warm <= batch, "invalid dimensions");

    std::ifstream file(argv[2], std::ios::binary);
    require(bool(file), "could not open the corpus");
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    require(!text.empty() && text.size() <= INT32_MAX - 8, "invalid corpus length");
    llama_backend_init();
    ggml_backend_load_all();

    auto mp = llama_model_default_params();
    if (std::getenv("LOYAL_BENCH_COPY_WEIGHTS")) {
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "could not load the GGUF");
    const auto * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> ids(text.size() + 8);
    const auto token_start = clock_type::now();
    const int available = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, false);
    const double token_seconds = seconds(token_start);
    require(available >= total, "corpus shorter than the requested token count");
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int j = 0; j < total; ++j) {
        require(ids[j] >= 0 && ids[j] < nv, "invalid token");
        hash = (hash ^ uint32_t(ids[j]))*UINT64_C(1099511628211);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = batch;
    cp.n_ubatch = ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    // The recurrent splitter needs a microbatch strictly larger than
    // n_rs_seq + 1. Small standalone tests do not need rollback state.
    cp.n_rs_seq = ubatch > 32 ? 31 : 0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.kv_unified = true;
    auto * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "context allocation failed");
    auto * mem = llama_get_memory(ctx);
    auto * b = llama_batch_ext_init(ctx);
    require(mem && b, "memory or batch allocation failed");
    std::printf("CONFIG tokens=%d available=%d id_hash=%016llx ctx=%u ub=%u batch=%u nrs=%u tokenize_s=%.6f\n",
            total, available, (unsigned long long) hash, llama_n_ctx(ctx), llama_n_ubatch(ctx),
            llama_n_batch(ctx), llama_n_rs_seq(ctx), token_seconds);
    std::fflush(stdout);

    auto step = [&](int start, int count, bool warmup) {
        llama_batch_ext_clear(b);
        for (int j = start; j < start + count; ++j) {
            llama_pos pos = j;
            const llama_token token = warmup ? (971*j + 19501)%nv : ids[j];
            const int idx = llama_batch_ext_add_token(b, 0, token);
            const int last = warmup || capture ? start + count - 1 : total - 1;
            const bool logits = j == last || (dense && !warmup);
            require(idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                    llama_batch_ext_set_output_logits(b, idx, logits), "batch entry failed");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "evaluation failed");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem, 0) == start + count - 1, "wrong final KV position");
    };
    if (warm > 0) {
        step(0, warm, true);
    }
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);
    require(llama_memory_seq_pos_max(mem, 0) < 0, "prompt cache was not empty");
    std::printf("START warm=%d kv_before=%d\n", warm, llama_memory_seq_pos_max(mem, 0));
    std::fflush(stdout);

    const bool trace = std::getenv("GGML_METAL_TRACE_DISPATCH") != nullptr;
    if (trace) {
        std::fprintf(stderr, "PREFILL_TRACE_BEGIN\n");
    }
    std::vector<float> row(compare ? nv : 0);
    const auto begin = clock_type::now();
    for (int start = 0; start < total; start += batch) {
        const auto t = clock_type::now();
        const int n = std::min(total - start, batch);
        step(start, n, false);
        if (capture) {
            for (int j = dense ? 0 : n - 1; j < n; ++j) {
                const float * logits = llama_get_logits_ith(ctx, dense ? j : -1);
                require(logits != nullptr, "missing intermediate logits");
                if (compare) {
                    reference.read((char *) row.data(), nv*sizeof(float));
                    require(bool(reference), "incomplete reference logits");
                    const int pos = start + j + 1;
                    if (exact && std::memcmp(row.data(), logits, nv*sizeof(float)) != 0) {
                        const char * reason = layouts ? "Lookup layouts differ" :
                                                      "Ordered lookup differs from popcount";
                        std::fprintf(stderr, "%s at position %d\n", reason, pos);
                        std::exit(1);
                    }
                    if (layouts) {
                        for (int k = 0; k < nv; ++k) {
                            require(std::isfinite(logits[k]), "non-finite lookup logit");
                        }
                    } else {
                        compare_position(row.data(), logits, nv, pos, pos < total ? ids[pos] : -1);
                    }
                } else {
                    samples.write((const char *) logits, nv*sizeof(float));
                    require(bool(samples), "could not save intermediate logits");
                }
            }
        }
        const double dt = seconds(t);
        const double elapsed = seconds(begin);
        std::printf("STEP %d %d %.6f %.5f %.6f %.5f\n", start + n, n, dt, n/dt, elapsed, (start + n)/elapsed);
        std::fflush(stdout);
    }
    if (compare) {
        require(reference.peek() == std::ifstream::traits_type::eof(), "unexpected trailing logits");
    } else if (capture) {
        samples.close();
        require(bool(samples), "could not close the sample output");
    }
    const float * p = llama_get_logits_ith(ctx, -1);
    const double elapsed = seconds(begin);
    if (trace) {
        std::fprintf(stderr, "PREFILL_TRACE_END\n");
    }
    require(p != nullptr, "missing logits");
    int best = 0;
    for (int i = 0; i < nv; ++i) {
        require(std::isfinite(p[i]), "non-finite logits");
        if (p[i] > p[best]) {
            best = i;
        }
    }
    std::printf("RESULT tokens=%d seconds=%.6f tps=%.6f kv_last=%d finite=%d argmax=%d score=%.8g\n",
            total, elapsed, total/elapsed, llama_memory_seq_pos_max(mem, 0), nv, best, p[best]);
    std::ofstream out(argv[8], std::ios::binary);
    out.write((const char *) p, nv*sizeof(float));
    out.close();
    require(bool(out), "could not save logits");

    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
