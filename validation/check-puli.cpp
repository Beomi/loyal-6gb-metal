#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>

// Exercise zero blocks, fractional inputs, the sign plane, non-uniform
// gains, partial tiles, and the actual model widths.
static void check(ggml_backend_t backend, int width, int cols, bool tiled) {
    constexpr int rows = 19;
    auto ctx = ggml_init({1024*1024, nullptr, true});
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_PULI, width, rows);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, cols);
    auto y = ggml_mul_mat(ctx, w, x);
    assert(ggml_backend_supports_op(backend, y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::mt19937 rng(9832);
    std::vector<block_puli> data(ggml_nbytes(w)/sizeof(block_puli));
    std::vector<float> dense(ggml_nelements(w)), input(ggml_nelements(x)), output(ggml_nelements(y));
    for (auto & b : data) {
        b.d = ggml_fp32_to_fp16((1+rng()%16)/2048.f);
        b.log_scale[0] = 70+rng()%100;
        b.log_scale[1] = 70+rng()%100;
        b.gains = rng();
        for (uint32_t & mask : b.masks) {
            uint32_t nz = rng() & 0xffff;
            mask = nz | ((nz & rng()) << 16);
        }
        b.masks[0] = 0;
        b.masks[1] = 0xffffffffu;
        b.masks[2] = 0xffff;
    }
    dequantize_row_puli(data.data(), dense.data(), dense.size());
    for (size_t k = 0; k < dense.size(); ++k) {
        const auto & b = data[k/256];
        const int g = (k%256)/16;
        const int bit = k%16;
        const int sign = (b.masks[g] & (1u << bit)) == 0 ? 0 : (b.masks[g] & (1u << (16+bit))) ? -1 : 1;
        const double gains[] = {0.62, 0.86, 1.12, 1.48};
        double ref = sign * ggml_fp16_to_fp32(b.d) * gains[(b.gains >> (2*g)) & 3];
        ref *= std::exp2((int(b.log_scale[g/8])-128)/24.0);
        assert(std::abs(ref-dense[k]) < 1e-7);
    }
    for (size_t i = 0; i < input.size(); i += 16) {
        const float scale = (i/16)%9 == 0 ? 0.f : 1.f/(64 << (rng()%3));
        input[i] = ((i/16)%2 ? 127 : -127)*scale;
        for (int j = 1; j < 16; ++j) {
            // Stay off rounding ties and keep the first entry the absolute maximum.
            input[i+j] = (int(rng()%253)-126 + (j%2 ? 0.25f : -0.75f))*scale;
        }
    }
    ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    if (!tiled && !strcmp(ggml_backend_name(backend), "MTL0")) {
        for (size_t i = 0; i < input.size(); i += 16) {
            const float d = std::abs(input[i])/127;
            if (d > 0) {
                for (int j = 0; j < 16; ++j) input[i+j] = d*std::nearbyint(input[i+j]/d);
            }
        }
    }
    double err = 0, norm = 0;
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int k = 0; k < width; ++k) ref += dense[r*width+k]*input[c*width+k];
            const double diff = ref-output[c*rows+r];
            err += diff*diff;
            norm += ref*ref;
        }
    }
    const double relative = std::sqrt(err/norm);
    printf("%s PULI width=%d cols=%d relative_RMS=%.3g\n", ggml_backend_name(backend), width, cols, relative);
    assert(relative < (tiled ? 0.002 : 1e-5));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Verify the optional shift-and-add path for the non-ternary projections.
static void check_integer(ggml_backend_t backend, ggml_type type) {
    constexpr int width = 6656, rows = 17, cols = 5;
    auto ctx = ggml_init({1024*1024, nullptr, true});
    auto w = ggml_new_tensor_2d(ctx, type, width, rows);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, cols);
    auto y = ggml_mul_mat(ctx, w, x);
    ggml_mul_mat_set_hint(y, GGML_HINT_BIT_SERIAL);
    assert(ggml_backend_supports_op(backend, y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::mt19937 rng(719);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    for (auto & b : packed) b = rng();
    for (size_t i = 0; i < packed.size(); i += ggml_type_size(type)) {
        const auto d = ggml_fp32_to_fp16(float(rng()%32)/65536);
        std::memcpy(packed.data()+i, &d, sizeof(d));
    }
    std::vector<float> dense(rows*width), input(cols*width), output(rows*cols);
    ggml_get_type_traits(type)->to_float(packed.data(), dense.data(), dense.size());
    for (auto & v : input) v = float(int(rng()%255)-127)/128;
    ggml_backend_tensor_set(w, packed.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int k = 0; k < width; ++k) ref += dense[r*width+k]*input[c*width+k];
            assert(std::abs(output[c*rows+r] - ref) < 1e-5);
        }
    }
    printf("Puli %s shift-and-add passed\n", ggml_type_name(type));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    const char * flag = std::getenv("GGML_METAL_PULI_BIT_PREFILL");
    const char * all = std::getenv("GGML_METAL_PULI_ALL_BITS");
    const bool bit_linear = all && *all == '1';
    for (int i = 0; i < 2; ++i) {
        auto backend = ggml_backend_init_by_name(i ? "MTL0" : "CPU", nullptr);
        assert(backend);
        for (int width : {256, 4096, 6656, 19968}) {
            for (int cols : {1, 3, 4, 7, 8, 9, 37}) {
                check(backend, width, cols, i && !bit_linear && cols > 8 && !(flag && *flag == '1'));
            }
        }
        if (i && bit_linear) {
            check_integer(backend, GGML_TYPE_Q5_0);
            check_integer(backend, GGML_TYPE_Q8_0);
        }
        ggml_backend_free(backend);
    }
}
