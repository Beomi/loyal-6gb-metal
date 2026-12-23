#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static void check_routing(ggml_backend_t backend, int width, int tokens) {
    constexpr int rows = 13, experts = 11, used = 8;
    const int inputs = width == 512 ? used : 1;
    auto ctx = ggml_init({ 1024*1024, nullptr, true });
    auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_PUPS, width, rows, experts);
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, inputs, tokens);
    auto top = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, tokens);
    auto ids = ggml_view_2d(ctx, top, used, tokens, top->nb[1], 0);
    auto y = ggml_mul_mat_id(ctx, w, x, ids);
    assert(ggml_backend_supports_op(backend, y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);

    std::mt19937 rng(153);
    std::vector<block_pups> weights(ggml_nbytes(w)/sizeof(block_pups));
    for (auto & b : weights) {
        for (auto & v : b.nz)    v = rng();
        for (auto & v : b.neg)   v = rng();
        for (auto & v : b.ratio) v = rng();
        b.d = float(rng()%64)/1024;
    }
    std::vector<float> input(ggml_nelements(x)), result(ggml_nelements(y));
    for (auto & v : input) v = float(int(rng()%257)-128)/128;
    std::vector<int> indices(ggml_nelements(top));
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < experts; ++j) indices[t*experts+j] = (t+7*j)%experts;
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(top, indices.data(), 0, ggml_nbytes(top));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));

    std::vector<float> reference(ggml_nelements(w));
    dequantize_row_pups(weights.data(), reference.data(), reference.size());
    // Check the decoder independently of the CPU dot's shared step helper.
    const double levels[] = {-0.478715181350708, -0.10835796594619751, 0.3102559745311737, 0.83894282579422};
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto & b = weights[i];
        for (int k = 0; k < 256; k += 4) {
            const int mask = (b.nz[k/8] >> (k%8)) & 15;
            const int code = (b.ratio[k/16] >> ((k%16)/2)) & 3;
            const double step = 1.0 + levels[code]/std::sqrt(std::max(1, __builtin_popcount(mask)));
            for (int j = 0; j < 4; ++j) {
                const int sign = b.neg[k/8] & (1 << ((k+j)%8)) ? -1 : 1;
                const double expected = mask & (1 << j) ? sign*b.d*step : 0;
                assert(std::abs(reference[i*256+k+j] - expected) < 1e-7);
            }
        }
    }
    double worst = 0;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < used; ++j) {
            const int id = indices[t*experts+j];
            for (int r = 0; r < rows; ++r) {
                double sum = 0;
                for (int k = 0; k < width; ++k) {
                    sum += reference[(id*rows+r)*width+k]*input[(t*inputs+j%inputs)*width+k];
                }
                const double err = std::abs(result[(t*used+j)*rows+r] - sum);
                assert(err < 1e-5);
                worst = std::max(worst, err);
            }
        }
    }
    printf("%s PUPS width=%d tokens=%d max_error=%.3g\n", ggml_backend_name(backend), width, tokens, worst);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_linear(ggml_backend_t backend, ggml_type type, int tokens) {
    constexpr int width = 512, rows = 17;
    auto ctx = ggml_init({ 1024*1024, nullptr, true });
    auto w = ggml_new_tensor_2d(ctx, type, width, rows);
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 2, tokens);
    auto y = ggml_mul_mat(ctx, w, x);
    ggml_mul_mat_set_hint(y, GGML_HINT_BIT_SERIAL);
    assert(ggml_backend_supports_op(backend, y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::mt19937 rng(245);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> weights(ggml_nelements(w)), input(ggml_nelements(x)), result(ggml_nelements(y));
    for (size_t i = 0; i < weights.size(); ++i) {
        float v = sample(rng)/32;
        if (i < weights.size()/2) v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
        weights[i] = i%17 ? v : 0;
    }
    for (auto & v : input) v = sample(rng);
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(weights.size());
        ggml_fp32_to_fp16_row(weights.data(), half.data(), weights.size());
        ggml_fp16_to_fp32_row(half.data(), weights.data(), weights.size());
        ggml_backend_tensor_set(w, half.data(), 0, ggml_nbytes(w));
    } else {
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    double worst = 0;
    for (int t = 0; t < 2*tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int k = 0; k < width; ++k) sum += weights[r*width+k]*input[t*width+k];
            const double error = std::abs(result[t*rows+r] - sum);
            assert(error < 1e-5);
            worst = std::max(worst, error);
        }
    }
    printf("Bit-linear %s columns=%d max_error=%.3g\n", ggml_type_name(type), 2*tokens, worst);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_lookup(ggml_backend_t backend) {
    auto ctx = ggml_init({ 1024*1024, nullptr, true });
    auto table = ggml_new_tensor_2d(ctx, GGML_TYPE_PUPS_PLE, 128, 3);
    auto ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    auto y = ggml_get_rows(ctx, table, ids);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    block_pups_ple data[3] = {};
    for (int i = 0; i < 3; ++i) {
        data[i].d = ggml_fp32_to_fp16(i * 0.25f);
        for (int j = 0; j < 128; ++j) {
            const int powers[] = {1, 3, 9, 27, 81};
            data[i].trits[j/5] += ((i+j)%3)*powers[j%5];
        }
    }
    int indices[] = {2, 1, 0, 2};
    ggml_backend_tensor_set(table, data, 0, sizeof(data));
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float output[4][128];
    ggml_backend_tensor_get(y, output, 0, sizeof(output));
    for (int i = 0; i < 4; ++i) {
        const int row = indices[i];
        for (int j = 0; j < 128; ++j) {
            assert(output[i][j] == ((row+j)%3 - 1)*std::max(1e-8f, row*0.25f));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    for (auto name : {"CPU", "MTL0"}) {
        auto backend = ggml_backend_init_by_name(name, nullptr);
        assert(backend);
        if (name == std::string("CPU")) {
            check_lookup(backend);
        } else {
            for (int tokens : {1, 2, 37}) {
                check_linear(backend, GGML_TYPE_F16, tokens);
                check_linear(backend, GGML_TYPE_F32, tokens);
            }
        }
        for (int width : {512, 2048}) {
            for (int tokens : {1, 3, 35}) check_routing(backend, width, tokens);
        }
        ggml_backend_free(backend);
    }
}
