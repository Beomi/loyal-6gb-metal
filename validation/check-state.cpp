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
#include <vector>
#include <cstdint>

int main(int argc, char ** argv) {
    assert(argc == 3);
    const int replay = std::atoi(argv[2]);
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_seq_max = 2;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_rs_seq = replay;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    assert(ctx);
    auto * b = llama_batch_ext_init(ctx);
    auto * mem = llama_get_memory(ctx);
    int pos[2] = {};
    int64_t count = 0;
    auto step = [&](int seq, int n, int discard) {
        llama_batch_ext_clear(b);
        const int first = seq < 0 ? 0 : seq;
        const int last = seq < 0 ? 1 : seq;
        int total = 0;
        for (int id = first; id <= last; ++id) {
            for (int j = 0; j < n; ++j) {
                llama_pos p = pos[id]++;
                auto token = (llama_token) ((int64_t(p + 1)*20483 + 107*id + 853) % nv);
                const int index = llama_batch_ext_add_token(b, id, token);
                assert(index >= 0 && llama_batch_ext_set_pos(b, index, &p));
                assert(llama_batch_ext_set_output_logits(b, index, true));
                ++total;
            }
        }
        assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        llama_synchronize(ctx);
        for (int j = 0; j < total; ++j) {
            const float * p = llama_get_logits_ith(ctx, j);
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
    assert(llama_memory_seq_rm(mem, 0, -1, -1));
    pos[0] = 0;
    step(1, 1, 0);
    step(0, 4, replay ? 2 : 0);
    step(0, 1, 0);
    step(-1, 1, 0);
    fprintf(stderr, "PASS: %lld finite logits, replay=%d\n", (long long)count, replay);
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
