// Compare a matched projection with the same graph split by an explicit copy.
// Also run separate processes in which the fusion must not be selected.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"
#include "ggml.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using values = std::vector<float>;

int main(int argc, char ** argv) {
    const int test = argc == 2 ? std::atoi(argv[1]) : 0;
    assert(test >= 0 && test <= 4);
    ggml_backend_load_all();
    const auto gpu = ggml_backend_init_by_name("MTL0", nullptr);
    assert(gpu);
    auto                            dev = ggml_backend_get_device(gpu);
    std::mt19937                    rng(20261218);
    std::normal_distribution<float> norm(0, 1);
    int                             checked = 0;
    for (bool gdn : { false, true }) {
        const int    k     = gdn ? 6144 : 17408;
        const int    m     = 96;
        const size_t size  = ggml_row_size(GGML_TYPE_TQ1_0, k) * m;
        const size_t page  = getpagesize();
        const size_t pages = (size + page - 1) / page * page;
        void *       ptr   = mmap(nullptr, pages, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(ptr != MAP_FAILED);
        values w(k * m);
        for (float & v : w) {
            v = norm(rng);
        }
        quantize_row_tq1_0_ref(w.data(), (block_tq1_0 *) ptr, w.size());
        auto wb = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, size, size);
        assert(wb);
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto ctx    = ggml_init({ 4 * 1024 * 1024, nullptr, true });
        auto weight = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, m);
        assert(ggml_backend_tensor_alloc(wb, weight, ptr) == GGML_STATUS_SUCCESS);
        auto          x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gdn ? 128 : k, gdn ? 48 : 1);
        auto          gate  = ggml_dup_tensor(ctx, x);
        auto          gain  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        auto          had   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1024);
        auto          signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_cgraph * graphs[2];
        ggml_tensor * dst[2], *held[2];
        for (int candidate = 0; candidate <= 1; ++candidate) {
            ggml_tensor * intermediate;
            if (gdn) {
                auto n       = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), gain);
                auto product = ggml_mul(ctx, n, ggml_silu(ctx, gate));
                auto flat    = ggml_reshape_1d(ctx, product, k);
                auto grouped = ggml_reshape_3d(ctx, flat, 128, 16, 3);
                auto heads   = ggml_cont(ctx, ggml_permute(ctx, grouped, 0, 2, 1, 3));
                intermediate = ggml_reshape_1d(ctx, heads, k);
            } else {
                intermediate = ggml_swiglu_split(ctx, x, gate);
            }
            auto inp = ggml_reshape_2d(ctx, candidate ? intermediate : ggml_dup(ctx, intermediate), 1024, k / 1024);
            auto h   = ggml_mul_mat(ctx, had, inp);
            ggml_mul_mat_set_hint(h, GGML_HINT_SRC0_IS_HADAMARD);
            auto rotated  = ggml_reshape_1d(ctx, h, k);
            auto signed_x = ggml_mul(ctx, rotated, signs);
            auto out      = ggml_mul_mat(ctx, weight, signed_x);
            auto graph    = ggml_new_graph(ctx);
            if (test == 1) {
                ggml_set_output(h);
            }
            if (test == 2) {
                ggml_set_output(inp);
            }
            if (test == 4) {
                assert(ggml_prec_set_src(out, GGML_PREC_F32, 1));
            }
            ggml_build_forward_expand(graph, out);
            held[candidate] = test == 1 ? h : test == 2 ? inp : nullptr;
            if (test == 3) {
                held[candidate] = ggml_dup(ctx, rotated);
                ggml_build_forward_expand(graph, held[candidate]);
            }
            graphs[candidate] = graph;
            dst[candidate]    = out;
        }
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        assert(buf);
        for (int trial = 0; trial < 24; ++trial) {
            values a(k), z(k), g(128), s(k);
            for (int i = 0; i < k; ++i) {
                a[i] = trial == 0 ? 0 : trial == 1 ? float(i % 3 - 1) : norm(rng);
                z[i] = norm(rng) * (trial % 4 == 3 ? 9 : 1);
                s[i] = (rng() & 1) ? 1.f : -1.f;
            }
            for (float & v : g) {
                v = norm(rng);
            }
            ggml_backend_tensor_set(x, a.data(), 0, k * 4);
            ggml_backend_tensor_set(gate, z.data(), 0, k * 4);
            ggml_backend_tensor_set(gain, g.data(), 0, 128 * 4);
            ggml_backend_tensor_set(signs, s.data(), 0, k * 4);
            values out[2];
            for (int c = 0; c < 2; ++c) {
                assert(ggml_backend_graph_compute(gpu, graphs[c]) == GGML_STATUS_SUCCESS);
                out[c].resize(m + (held[c] ? k : 0));
                ggml_backend_tensor_get(dst[c], out[c].data(), 0, m * 4);
                if (held[c]) {
                    ggml_backend_tensor_get(held[c], out[c].data() + m, 0, k * 4);
                }
            }
            for (size_t i = 0; i < out[0].size(); i++) {
                if (!std::isfinite(out[0][i]) || out[0][i] != out[1][i]) {
                    fprintf(stderr, "mode=%d gdn=%d trial=%d pos=%zu ref=%f actual=%f\n", test, int(gdn), trial, i,
                            out[0][i], out[1][i]);
                    return 1;
                }
                ++checked;
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_buffer_free(wb);
        munmap(ptr, pages);
    }
    ggml_backend_free(gpu);
    printf("PASS: transform mode %d compared %d values\n", test, checked);
}
