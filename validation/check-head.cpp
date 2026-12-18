// Compare the actual LoyalAI/loyal-6gb output projection in two builds.
// The model digest at the pinned revision is checked by check-head.py.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

int main(int argc, char ** argv) {
    assert(argc == 2);
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    assert(backend);
    const int rows = 248320;
    const int width = 5120;
    const size_t size = ggml_row_size(GGML_TYPE_Q3_K, width)*rows;
    const size_t mapped = (size + getpagesize() - 1)/getpagesize()*getpagesize();
    void * data = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(data != MAP_FAILED);
    FILE * model = fopen(argv[1], "rb");
    assert(model && fseeko(model, 11121184, SEEK_SET) == 0);
    assert(fread(data, 1, size, model) == size);
    fclose(model);
    auto weights = ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(backend), data, size, size);
    assert(weights);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(896);
    std::normal_distribution<float> sample(0, 1);
    for (int n = 1; n <= 8; ++n) {
        auto ctx = ggml_init({4*1024*1024, nullptr, true});
        auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q3_K, width, rows);
        assert(ggml_backend_tensor_alloc(weights, w, data) == GGML_STATUS_SUCCESS);
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n);
        auto y = ggml_mul_mat(ctx, w, x);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto memory = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(memory);
        std::vector<float> values(width*n), result(rows*n);
        for (int trial = 0; trial < 4; ++trial) {
            for (int i = 0; i < n*width; ++i) {
                values[i] = trial == 0 ? sample(rng) : trial == 1 ? 0.0f :
                        trial == 2 ? float((i%257) - 128) : sample(rng)*0.0001f;
            }
            ggml_backend_tensor_set(x, values.data(), 0, values.size()*sizeof(float));
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, result.data(), 0, result.size()*sizeof(float));
            for (const float v : result) {
                assert(std::isfinite(v));
            }
            assert(fwrite(result.data(), sizeof(float), result.size(), stdout) == result.size());
        }
        ggml_backend_buffer_free(memory);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(weights);
    ggml_backend_free(backend);
    munmap(data, mapped);
    return 0;
}
