// Read one immutable buffer through different matrix shapes. All inputs are
// integers and the scales are exact multiples of 1/256.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

int main(int argc, char **) {
    ggml_backend_load_all();
    auto metal = ggml_backend_init_by_name("MTL0", nullptr);
    assert(metal);
    const bool aligned = argc > 1;
    const int total = (aligned ? 640 : 512)*256;
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ1_0, total);
    const size_t page = getpagesize();
    const size_t len = (bytes + page - 1)/page*page;
    void * data = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(data != MAP_FAILED);
    auto * blocks = (block_tq1_0 *) data;
    std::mt19937 rng(472);
    std::vector<float> raw(total), weights(total);
    for (float & w : raw) {
        w = float(int(rng()%3) - 1);
    }
    quantize_row_tq1_0_ref(raw.data(), blocks, total);
    for (int i = 0; i < total/256; ++i) {
        blocks[i].d = ggml_fp32_to_fp16(float(1 + i%3)/256.0f);
    }
    dequantize_row_tq1_0(blocks, weights.data(), total);
    auto wb = ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(metal), data, bytes, bytes);
    assert(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int count = 0;
    const std::vector<int> rows = aligned ? std::vector<int>{640, 320, 160, 80, 40, 20, 8, 4, 640}
                                          : std::vector<int>{512, 32, 16, 128, 4, 8, 64, 256, 512};
    for (int m : rows) {
        const int k = total/m;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 25, 32, 104, 257, 511, 512, 513, 1024, 2048, 4096}) {
            // Exercise both sides of the old 256-column limit on a small matrix.
            if (n > 104 && k != 512) {
                continue;
            }
            if (n > 8 && m%16 != 0) {
                continue;
            }
            auto ctx = ggml_init({4*1024*1024, nullptr, true});
            auto a = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, m);
            assert(ggml_backend_tensor_alloc(wb, a, data) == GGML_STATUS_SUCCESS);
            auto b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            auto c = ggml_mul_mat(ctx, a, b);
            auto g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, c);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, metal);
            assert(buffer);
            std::vector<float> in(n*k), out(n*m);
            for (int i = 0; i < n*k; ++i) {
                in[i] = i%256 == 0 ? 127.0f : float(int(rng()%255) - 127);
            }
            ggml_backend_tensor_set(b, in.data(), 0, in.size()*sizeof(float));
            assert(ggml_backend_graph_compute(metal, g) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(c, out.data(), 0, out.size()*sizeof(float));
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < m; ++row) {
                    float ref = 0;
                    for (int z = 0; z < k; ++z) {
                        ref += weights[row*k + z]*in[col*k + z];
                    }
                    if (out[col*m + row] != ref) {
                        fprintf(stderr, "m=%d n=%d k=%d col=%d row=%d got=%g expected=%g\n",
                                m, n, k, col, row, out[col*m + row], ref);
                        return 1;
                    }
                    ++count;
                }
            }
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    ggml_backend_buffer_free(wb);
    ggml_backend_free(metal);
    munmap(data, len);
    printf("PASS: %d exact GEMV and GEMM outputs across eight shapes on one buffer\n", count);
}
