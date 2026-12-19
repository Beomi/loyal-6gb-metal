// Exercise single-sequence and mixed-slot recurrent-state updates on the real GGUF.
// Write only the logits to stdout. Compare streams with the same binary built
// before the recurrent-input fusion. Use one process per model/graph variant.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>

int main(int argc, char ** argv) {
    assert(argc == 3 || argc == 4);
    const bool bit_slots = argc == 4;
    const bool separate = bit_slots && std::strcmp(argv[3], "separate") == 0;
    const bool recycle = bit_slots && std::strcmp(argv[3], "recycle") == 0;
    assert(!bit_slots || separate || recycle || std::strcmp(argv[3], "mixed") == 0);
    const int replay = std::atoi(argv[2]);
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = recycle ? 1536 : 4096;
    cp.n_batch = cp.n_ubatch = bit_slots ? 256 : 128;
    cp.n_seq_max = recycle ? 4 : 2;
    if (recycle) {
        cp.n_batch = 1024;
    }
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_rs_seq = replay;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    auto * b = llama_batch_ext_init(ctx);
    auto * mem = llama_get_memory(ctx);
    int pos[4] = {};
    int64_t count = 0;
    bool mismatch = false;
    auto step = [&](int seq, int n, int discard, bool last_only = false) {
        llama_batch_ext_clear(b);
        const int first = seq < 0 ? 0 : seq;
        const int last = seq < 0 ? 1 : seq;
        std::vector<int> requested;
        for (int id = first; id <= last; ++id) {
            for (int j = 0; j < n; ++j) {
                llama_pos p = pos[id]++;
                auto token = (llama_token) ((int64_t(p + 1)*20483 + 107*id + 853) % nv);
                const int index = llama_batch_ext_add_token(b, id, token);
                assert(index >= 0 && llama_batch_ext_set_pos(b, index, &p));
                const bool output = !last_only || j == n - 1;
                assert(llama_batch_ext_set_output_logits(b, index, output));
                if (output) {
                    requested.push_back(index);
                }
            }
        }
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        llama_synchronize(ctx);
        for (int index : requested) {
            const float * p = llama_get_logits_ith(ctx, index);
            for (int x = 0; x < nv; ++x) {
                assert(std::isfinite(p[x]));
            }
            assert(fwrite(p, sizeof(float), nv, stdout) == (size_t) nv);
            count += nv;
        }
        if (discard) {
            for (int id = first; id <= last; ++id) {
                pos[id] -= discard;
                assert(llama_memory_seq_rm(mem, id, pos[id], -1));
            }
        }
    };
    if (recycle) {
        // A prefix can occupy higher KV cells than its suffix when a
        // fourth request enters a previously occupied slot. Compare
        // every final logit with an independently evaluated stream.
        std::vector<float> reference[4];
        auto run = [&](int slots, int finished, bool baseline) {
            llama_batch_ext_clear(b);
            int requested[4] = {-1, -1, -1, -1};
            for (int id = 0; id < 4; ++id) {
                if (!(slots & (1 << id))) {
                    continue;
                }
                const bool last = (finished & (1 << id)) != 0;
                const int n = last ? 4 : 252;
                for (int j = 0; j < n; ++j) {
                    llama_pos p = pos[id]++;
                    const auto token = (llama_token) ((int64_t(p + 1)*20483 + 107*id + 853) % nv);
                    const int entry = llama_batch_ext_add_token(b, id, token);
                    assert(entry >= 0 && llama_batch_ext_set_pos(b, entry, &p));
                    const bool emit = last && j + 1 == n;
                    assert(llama_batch_ext_set_output_logits(b, entry, emit));
                    if (emit) {
                        requested[id] = entry;
                    }
                }
            }
            assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            llama_synchronize(ctx);
            for (int id = 0; id < 4; ++id) {
                if (requested[id] < 0) {
                    continue;
                }
                assert(pos[id] == 256 && llama_memory_seq_pos_max(mem, id) == 255);
                const float * logits = llama_get_logits_ith(ctx, requested[id]);
                assert(logits != nullptr);
                if (baseline) {
                    for (int i = 0; i < nv; ++i) {
                        assert(std::isfinite(logits[i]));
                    }
                    reference[id].assign(logits, logits + nv);
                } else {
                    if (std::memcmp(logits, reference[id].data(), nv*sizeof(float)) != 0) {
                        fprintf(stderr, "Reused KV rows changed logits for slot %d (mask %d)\n", id, finished);
                        mismatch = true;
                    }
                    assert(fwrite(logits, sizeof(float), nv, stdout) == (size_t) nv);
                    count += nv;
                }
            }
        };
        auto reset = [&](int slots) {
            for (int id = 0; id < 4; ++id) {
                if (slots & (1 << id)) {
                    assert(llama_memory_seq_rm(mem, id, 0, -1));
                    pos[id] = 0;
                }
            }
        };
        for (int active : { 0b1101, 0b0110 }) {
            llama_memory_clear(mem, true);
            std::fill_n(pos, 4, 0);
            for (int id = 0; id < 4; ++id) {
                run(1 << id, 0, true);
                run(1 << id, 1 << id, true);
            }
            const int joining = 15 ^ active;
            reset(active);
            run(active, 0, false);
            reset(joining);
            run(15, active, false);
            run(joining, joining, false);
        }
        assert(count == 8LL*nv);
    } else if (bit_slots) {
        // Same tokens, positions and slot IDs in both executions. Only
        // the grouping changes after the two different prefixes.
        auto both = [&](int n, int discard = 0) {
            if (separate) {
                step(0, n, discard, true);
                step(1, n, discard, true);
            } else {
                step(-1, n, discard, true);
            }
        };
        step(0, 97, 0, true);
        step(1, 128, 0, true);
        both(64);
        both(1);
        both(8, replay ? 5 : 0);
        both(24, replay ? 7 : 0);
        both(32);
        both(65);
        both(7, replay ? 6 : 0);
        both(128);
        both(1);
        assert(count == 20LL*nv);
    } else {
        step(0, 8, 0);
        step(1, 16, 0);
        for (int n = 1; n <= 8; ++n) {
            step(n%2, n, replay ? n/2 : 0);
            step(n%2, 1, 0);
            step(-1, 1, 0);
            step(1 - n%2, 1, 0);
        }
        if (replay >= 31) {
            step(0, 32, 19);
            step(1, 8, 7);
            step(0, 1, 0);
            step(1, 1, 0);
        }
        if (std::getenv("CHECK_PREFILL_STATE")) {
            // Cross a 512-token KV boundary, then switch from prefill to
            // mixed slots and replay. Only collect the final logits of each
            // long batch to keep the test output small.
            for (int i = 0; i < 4; ++i) {
                step(0, 128, 0, true);
            }
            step(-1, 64, 0, true);
            step(0, 104, 0, true);
            step(1, 8, replay ? 5 : 0);
            step(-1, 1, 0);
        }
        assert(llama_memory_seq_rm(mem, 0, -1, -1));
        pos[0] = 0;
        step(1, 1, 0);
        step(0, 4, replay ? 2 : 0);
        step(0, 1, 0);
        step(-1, 1, 0);
    }
    if (!mismatch) fprintf(stderr, "PASS: %lld finite logits, replay=%d\n", (long long)count, replay);
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return mismatch ? 3 : 0;
}
