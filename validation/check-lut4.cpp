// The paired additions must remain independent even at both Q8 endpoints.
// Use integer inputs and power-of-two scales so the CPU reference is exact.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static int64_t run(ggml_backend_t backend, int k, int rows, const std::vector<int> & widths) {
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ1_0, k)*rows;
    const size_t page = getpagesize();
    const size_t len = (bytes + page - 1)/page*page;
    void * ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(ptr != MAP_FAILED);

    std::mt19937 rng(70235);
    std::vector<float> w(rows*k);
    constexpr int powers[] = {1, 3, 9, 27};
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k; ++j) {
            // The first 81 rows repeat every possible four-trit index.
            const int trit = r < 81 ? (r/powers[j%4])%3 : int(rng()%3);
            w[r*k + j] = float(trit - 1);
        }
    }
    auto * blocks = static_cast<block_tq1_0 *>(ptr);
    quantize_row_tq1_0_ref(w.data(), blocks, w.size());
    for (int i = 0; i < rows*k/256; ++i) {
        blocks[i].d = ggml_fp32_to_fp16(i < 81*k/256 ? 1.0f : (i%2 == 0 ? 0.5f : 0.25f));
    }
    dequantize_row_tq1_0(blocks, w.data(), w.size());
    auto * dev = ggml_backend_get_device(backend);
    auto * wb = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, bytes, bytes);
    assert(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    int64_t checked = 0;
    for (const int n : widths) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, true});
        assert(ctx);
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        std::vector<float> data(n*k);
        for (int c = 0; c < n; ++c) {
            for (int j = 0; j < k; ++j) {
                float value = j%256 == 0 ? 127.0f : float(int(rng()%255) - 127);
                if (c < 4) {
                    value = (c == 0 || c == 3) ? -127.0f : 127.0f;
                } else if (c < 8) {
                    value = c == 4 || c == 7 ? 0.0f : (c == 5 ? -127.0f : 127.0f);
                } else if (c < 12) {
                    value = (j + c)%2 ? -127.0f : 127.0f;
                } else if (c < 16) {
                    value *= (c%2 == 0 ? 0.5f : 0.25f);
                }
                data[c*k + j] = value;
            }
        }

        auto * graph = ggml_new_graph(ctx);
        std::vector<ggml_tensor *> outputs;
        // Same activation, alternating lookup and bit-plane consumers.
        for (int m : {rows, 32, rows}) {
            auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, m);
            assert(ggml_backend_tensor_alloc(wb, a, ptr) == GGML_STATUS_SUCCESS);
            auto * result = ggml_mul_mat(ctx, a, input);
            ggml_build_forward_expand(graph, result);
            outputs.push_back(result);
        }
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (auto * output : outputs) {
            const int m = output->ne[0];
            std::vector<float> result(ggml_nelements(output));
            ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
            for (int c = 0; c < n; ++c) {
                for (int r = 0; r < m; ++r) {
                    float want = 0.0f;
                    for (int j = 0; j < k; ++j) {
                        want += w[r*k + j]*data[c*k + j];
                    }
                    if (result[c*m + r] != want) {
                        std::fprintf(stderr, "TQ1 mismatch K=%d M=%d N=%d row=%d token=%d expected %g, got %g\n",
                                k, m, n, r, c, want, result[c*m + r]);
                        std::abort();
                    }
                    ++checked;
                }
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wb);
    munmap(ptr, len);
    return checked;
}

// Loyal's recurrent alpha and beta projections use 48 FP16 rows. Choose
// binary fractions so every intermediate sum is representable in FP32.
static int64_t check_gates(ggml_backend_t backend) {
    constexpr int k = 5120;
    constexpr int m = 48;
    std::mt19937 rng(3419);
    std::vector<ggml_fp16_t> weights(m*k);
    for (auto & x : weights) {
        x = ggml_fp32_to_fp16(0.25f*(int(rng()%15) - 7));
    }
    int64_t checked = 0;
    for (const int n : {1, 4, 9, 63, 64, 65, 68, 128, 508, 512}) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, true});
        assert(ctx);
        auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
        auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        auto * op = ggml_mul_mat(ctx, a, b);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, op);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);
        std::vector<float> data(k*n), output(m*n);
        for (auto & x : data) {
            x = 0.125f*(int(rng()%31) - 15);
        }
        ggml_backend_tensor_set(a, weights.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, data.data(), 0, ggml_nbytes(b));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(op, output.data(), 0, ggml_nbytes(op));
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < m; ++r) {
                float want = 0.0f;
                for (int j = 0; j < k; ++j) {
                    want += ggml_fp16_to_fp32(weights[r*k + j])*data[c*k + j];
                }
                assert(want == output[c*m + r]);
                ++checked;
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return checked;
}

// Match the graph order that saves the pending key, value, decay and
// beta slices. Its value tensor has a longer stride than the other rows.
struct RecurrentCopies {
    int saved = 0;
    int channels[4] = {128, 128, 1, 1};
    int heads[4] = {16, 48, 48, 48};
    int stride[4] = {2048, 10240, 48, 48};
    ggml_tensor * src[4] = {};
    ggml_tensor * copy[4] = {};

    void build(ggml_context * ctx, int n, int count) {
        saved = count;
        for (int j = 0; j < 4; ++j) {
            src[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride[j], n);
            const size_t pitch = stride[j]*sizeof(float);
            auto * suffix = ggml_view_3d(ctx, src[j], channels[j], heads[j], saved,
                    channels[j]*sizeof(float), pitch, (n - saved)*pitch);
            auto * target = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels[j], heads[j], saved);
            copy[j] = ggml_cpy(ctx, suffix, target);
        }
    }

    void init() const {
        for (int j = 0; j < 4; ++j) {
            std::vector<float> x(ggml_nelements(src[j]));
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = float(1 + i + j*1000000);
            }
            ggml_backend_tensor_set(src[j], x.data(), 0, ggml_nbytes(src[j]));
            std::fill(x.begin(), x.end(), -1.0f);
            ggml_backend_tensor_set(copy[j], x.data(), 0, ggml_nbytes(copy[j]));
        }
    }

    int64_t check(int n) const {
        int64_t checked = 0;
        for (int j = 0; j < 4; ++j) {
            std::vector<float> out(ggml_nelements(copy[j]));
            ggml_backend_tensor_get(copy[j], out.data(), 0, ggml_nbytes(copy[j]));
            const int width = channels[j]*heads[j];
            for (int t = 0; t < saved; ++t) {
                for (int i = 0; i < width; ++i) {
                    const int index = (n - saved + t)*stride[j] + i;
                    assert(out[t*width + i] == float(1 + index + j*1000000));
                    ++checked;
                }
            }
        }
        return checked;
    }
};

// Compare direct packing against the same graph with a copy between
// the gate and the transform. Include the last incomplete token tile.
static int64_t check_gate_pack(ggml_backend_t backend, bool attention, bool recurrent = false) {
    const int k = (attention || recurrent) ? 6144 : 17408;
    constexpr int m = 1024;
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ1_0, k)*m;
    const size_t pages = (bytes + getpagesize() - 1)/getpagesize()*getpagesize();
    void * ptr = mmap(nullptr, pages, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(ptr != MAP_FAILED);
    std::mt19937 rng(79391);
    std::vector<float> values(k*m);
    for (auto & v : values) {
        v = int(rng()%3) - 1;
    }
    quantize_row_tq1_0_ref(values.data(), static_cast<block_tq1_0 *>(ptr), values.size());
    auto * dev = ggml_backend_get_device(backend);
    auto * wb = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, bytes, bytes);
    assert(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    int64_t checked = 0;
    const std::vector<int> widths = recurrent ? std::vector<int>{63, 64, 65, 71, 127, 128, 256, 508, 511, 512} :
                                                std::vector<int>{24, 25, 39, 64, 65, 71, 508};
    for (int n : widths) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, true});
        assert(ctx);
        auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, m);
        assert(ggml_backend_tensor_alloc(wb, weight, ptr) == GGML_STATUS_SUCCESS);
        auto * x = recurrent ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 48, n) :
                               ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        auto * gate = recurrent ? ggml_dup_tensor(ctx, x) :
                                  ggml_new_tensor_2d(ctx, GGML_TYPE_F32, attention ? 2*k : k, n);
        auto * gain = recurrent ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128) : nullptr;
        RecurrentCopies copies;
        if (recurrent) {
            copies.build(ctx, n, n == 511 ? n : n == 64 ? 1 : 31);
        }
        auto * had = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1024);
        auto * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        const int cases = recurrent ? 3 : 2;
        ggml_cgraph * graphs[3];
        ggml_tensor * outputs[3];
        for (int fused = 0; fused < cases; ++fused) {
            ggml_tensor * y;
            graphs[fused] = ggml_new_graph(ctx);
            if (recurrent) {
                auto * silu = ggml_silu(ctx, gate);
                auto * norm = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), gain);
                if (fused == 2) {
                    ggml_build_forward_expand(graphs[fused], silu);
                    for (int i = 0; i < 3; ++i) {
                        ggml_build_forward_expand(graphs[fused], copies.copy[i]);
                    }
                    ggml_build_forward_expand(graphs[fused], norm);
                    ggml_build_forward_expand(graphs[fused], copies.copy[3]);
                }
                auto * product = ggml_mul(ctx, norm, silu);
                auto * flat = ggml_reshape_2d(ctx, product, k, n);
                auto * grouped = ggml_reshape_4d(ctx, flat, 128, 16, 3, n);
                auto * heads = ggml_cont(ctx, ggml_permute(ctx, grouped, 0, 2, 1, 3));
                y = ggml_reshape_2d(ctx, heads, k, n);
            } else if (attention) {
                auto * z = ggml_view_3d(ctx, gate, 256, 24, n, 512*sizeof(float), 2*k*sizeof(float), 256*sizeof(float));
                y = ggml_mul(ctx, x, ggml_sigmoid(ctx, ggml_cont_2d(ctx, z, k, n)));
            } else {
                y = ggml_swiglu_split(ctx, x, gate);
            }
            auto * input = ggml_reshape_2d(ctx, fused ? y : ggml_dup(ctx, y), 1024, k*n/1024);
            auto * h = ggml_mul_mat(ctx, had, input);
            ggml_mul_mat_set_hint(h, GGML_HINT_SRC0_IS_HADAMARD);
            auto * mul = ggml_mul(ctx, ggml_reshape_2d(ctx, h, k, n), signs);
            outputs[fused] = ggml_mul_mat(ctx, weight, mul);
            ggml_build_forward_expand(graphs[fused], outputs[fused]);
        }
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);
        uint32_t seed = 7813;
        for (auto * t : {x, gate, signs}) {
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) {
                seed = seed*1664525u + 1013904223u;
                data[i] = t == signs ? (seed >> 31 ? -1.0f : 1.0f) :
                          (i < size_t(t->ne[0]) ? 0.0f : (float(seed >> 11)/1048576.0f - 1.0f)*(t == x ? 1 : 7));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        if (recurrent) {
            std::vector<float> scale(128);
            for (auto & v : scale) {
                v = 0.5f + float(rng()%16384)/16384.0f;
            }
            ggml_backend_tensor_set(gain, scale.data(), 0, ggml_nbytes(gain));
            copies.init();
        }
        std::vector<float> result[3];
        for (int fused = 0; fused < cases; ++fused) {
            assert(ggml_backend_graph_compute(backend, graphs[fused]) == GGML_STATUS_SUCCESS);
            result[fused].resize(n*m);
            ggml_backend_tensor_get(outputs[fused], result[fused].data(), 0, ggml_nbytes(outputs[fused]));
        }
        for (int c = 1; c < cases; ++c) {
            for (int i = 0; i < n*m; ++i) {
                if (!std::isfinite(result[0][i]) || result[0][i] != result[c][i]) {
                    std::fprintf(stderr, "gate %d recurrent %d test %d n %d index %d got %f expected %f\n",
                            int(attention), int(recurrent), c, n, i, result[c][i], result[0][i]);
                    std::abort();
                }
                ++checked;
            }
        }
        if (recurrent) {
            checked += copies.check(n);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wb);
    munmap(ptr, pages);
    return checked;
}

// Cross the 32-weight command buffer boundary with distinct offsets in
// one immutable buffer. Both the first use and subsequent uses must agree.
static int64_t check_mask_groups(ggml_backend_t backend, int n) {
    constexpr int k = 256, rows = 32, matrices = 35;
    const size_t stride = ggml_row_size(GGML_TYPE_TQ1_0, k)*rows;
    const size_t bytes = stride*matrices;
    const size_t page = getpagesize();
    const size_t len = (bytes + page - 1)/page*page;
    auto * ptr = static_cast<char *>(mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
    assert(ptr != MAP_FAILED);
    std::mt19937 rng(3271);
    std::vector<float> weights(k*rows*matrices);
    for (float & w : weights) {
        w = int(rng()%3) - 1;
    }
    quantize_row_tq1_0_ref(weights.data(), reinterpret_cast<block_tq1_0 *>(ptr), weights.size());
    auto * wb = ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(backend), ptr, bytes, stride);
    assert(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    assert(ctx);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outputs;
    for (int i = 0; i < matrices; ++i) {
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, rows);
        assert(ggml_backend_tensor_alloc(wb, w, ptr + i*stride) == GGML_STATUS_SUCCESS);
        outputs.push_back(ggml_mul_mat(ctx, w, input));
        ggml_build_forward_expand(graph, outputs.back());
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    int64_t checked = 0;
    std::vector<float> data(k*n), result(rows*n);
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < n*k; ++j) {
            data[j] = j%k == 0 ? 127.0f : float(int(rng()%255) - 127);
        }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < matrices; ++i) {
            ggml_backend_tensor_get(outputs[i], result.data(), 0, ggml_nbytes(outputs[i]));
            for (int c = 0; c < n; ++c) {
                for (int r = 0; r < rows; ++r) {
                    float want = 0;
                    for (int j = 0; j < k; ++j) {
                        want += weights[(i*rows + r)*k + j]*data[c*k + j];
                    }
                    assert(want == result[c*rows + r]);
                    ++checked;
                }
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(wb);
    munmap(ptr, len);
    return checked;
}

// The graph flattens single-token streams before the two FP16 gates.
// Use non-quantized FP32 activations so a conversion to half is observable.
static int64_t check_stream_gates(ggml_backend_t backend) {
    constexpr int k = 5120, rows = 48;
    int64_t count = 0;
    std::mt19937 rng(8346);
    for (const int n : {2, 3, 5, 8}) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, true});
        assert(ctx);
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, rows);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        auto * one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        auto * dot = ggml_mul_mat(ctx, w, one);
        auto * reference = ggml_new_graph(ctx);
        ggml_build_forward_expand(reference, dot);

        auto * graph = ggml_new_graph(ctx);
        auto * alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w, x), rows, 1, n);
        auto * beta = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, w, x), 1, rows, 1, n);
        ggml_build_forward_expand(graph, alpha);
        ggml_build_forward_expand(graph, beta);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);

        std::vector<ggml_fp16_t> weights(k*rows);
        std::vector<float> data(k*n), expected(rows*n), result(rows*n);
        for (auto & v : weights) {
            v = ggml_fp32_to_fp16(float(int(rng()%8191) - 4095)/512.0f);
        }
        for (auto & v : data) {
            v = float(int(rng()%65535) - 32767)/32767.0f;
        }
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        for (int i = 0; i < n; ++i) {
            ggml_backend_tensor_set(one, data.data() + i*k, 0, ggml_nbytes(one));
            assert(ggml_backend_graph_compute(backend, reference) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(dot, expected.data() + i*rows, 0, ggml_nbytes(dot));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (auto * t : {alpha, beta}) {
            ggml_backend_tensor_get(t, result.data(), 0, ggml_nbytes(t));
            assert(result == expected);
            count += result.size();
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return count;
}

// Change the scale on the same device allocation between graph executions.
// A retained copy keyed only by the source pointer would fail the second pass.
static int64_t check_copied(ggml_backend_t backend, ggml_type type, const std::vector<int> & widths, int k = 256) {
    const int rows = type == GGML_TYPE_TQ1_0 ? 1024 : 4110;
    std::mt19937 rng(9801);
    std::vector<float> w(rows*k);
    for (auto & v : w) {
        v = float(int(rng()%3) - 1);
    }
    std::vector<block_tq1_0> tq(rows*k/256);
    std::vector<block_q3_K> q3(rows*k/256);
    const bool ternary = type == GGML_TYPE_TQ1_0;
    if (ternary) {
        quantize_row_tq1_0_ref(w.data(), tq.data(), w.size());
    } else {
        quantize_row_q3_K_ref(w.data(), q3.data(), w.size());
    }
    int64_t count = 0;
    for (const int n : widths) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, true});
        assert(ctx);
        auto * a = ggml_new_tensor_2d(ctx, type, k, rows);
        auto * wb = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(wb);
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        auto * op = ggml_mul_mat(ctx, a, x);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, op);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);
        std::vector<float> input(n*k), output(n*rows);
        for (int j = 0; j < n*k; ++j) {
            // Fix the Q8 scale at one in every 256-channel block.
            input[j] = j%256 == 0 ? 127.0f : float(int(rng()%255) - 127);
        }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        for (float sign : {1.0f, -1.0f}) {
            if (ternary) {
                for (auto & b : tq) {
                    b.d = ggml_fp32_to_fp16(sign);
                }
                dequantize_row_tq1_0(tq.data(), w.data(), w.size());
                ggml_backend_tensor_set(a, tq.data(), 0, ggml_nbytes(a));
            } else {
                for (auto & b : q3) {
                    b.d = ggml_fp32_to_fp16(sign/128.0f);
                }
                dequantize_row_q3_K(q3.data(), w.data(), w.size());
                ggml_backend_tensor_set(a, q3.data(), 0, ggml_nbytes(a));
            }
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(op, output.data(), 0, ggml_nbytes(op));
            for (int c = 0; c < n; ++c) {
                for (int r = 0; r < rows; ++r) {
                    float expected = 0.0f;
                    for (int j = 0; j < k; ++j) {
                        expected += w[r*k + j]*input[c*k + j];
                    }
                    assert(output[c*rows + r] == expected);
                    ++count;
                }
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(wb);
        ggml_free(ctx);
    }
    return count;
}

// Compare a complete prompt with short chunks at arbitrary scales.
// Ordered lookup uses independent four-column popcount calls here.
static int64_t check_chunks(ggml_backend_t backend, int k, int n, int width = 4) {
    constexpr int rows = 1024;
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ1_0, k)*rows;
    const size_t len = (bytes + getpagesize() - 1)/getpagesize()*getpagesize();
    void * ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(ptr != MAP_FAILED);
    std::mt19937 rng(1709 + n);
    std::vector<float> data(k*rows);
    for (auto & v : data) {
        v = float(int(rng()%3) - 1);
    }
    auto * blocks = static_cast<block_tq1_0 *>(ptr);
    quantize_row_tq1_0_ref(data.data(), blocks, data.size());
    for (int i = 0; i < k*rows/256; ++i) {
        blocks[i].d = ggml_fp32_to_fp16((1 + rng()%997)/5131.0f);
    }
    auto * dev = ggml_backend_get_device(backend);
    auto * wb = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, bytes, bytes);
    assert(wb);
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    assert(ctx);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, rows);
    assert(ggml_backend_tensor_alloc(wb, a, ptr) == GGML_STATUS_SUCCESS);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * out = ggml_mul_mat(ctx, a, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    std::vector<ggml_tensor *> reference;
    for (int c = 0; c < n; c += width) {
        auto * part = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, std::min(width, n - c));
        auto * dot = ggml_mul_mat(ctx, a, part);
        reference.push_back(dot);
        ggml_build_forward_expand(graph, dot);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    data.resize(k*n);
    std::normal_distribution<float> dist;
    for (auto & v : data) {
        v = dist(rng);
    }
    // A zero Q8 block alongside data with nontrivial scales.
    std::fill_n(data.begin(), 256, 0.0f);
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    for (size_t i = 0; i < reference.size(); ++i) {
        auto * part = reference[i]->src[1];
        ggml_backend_tensor_set(part, data.data() + i*width*k, 0, ggml_nbytes(part));
    }
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> full(n*rows), split(n*rows);
    ggml_backend_tensor_get(out, full.data(), 0, ggml_nbytes(out));
    for (size_t i = 0; i < reference.size(); ++i) {
        ggml_backend_tensor_get(reference[i], split.data() + i*width*rows, 0, ggml_nbytes(reference[i]));
    }
    assert(std::all_of(full.begin(), full.end(), [](float v) { return std::isfinite(v); }));
    assert(std::memcmp(full.data(), split.data(), ggml_nbytes(out)) == 0);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(wb);
    munmap(ptr, len);
    return int64_t(n)*rows;
}

// Cross multiple command buffers in one graph. Use distinct inputs in
// consecutive projections and rerun the graph with different values.
static int64_t check_scratch(ggml_backend_t backend) {
    constexpr int k = 256, rows = 1024, calls = 1056;
    const size_t bytes = ggml_row_size(GGML_TYPE_TQ1_0, k)*rows;
    const size_t page = getpagesize();
    const size_t len = (bytes + page - 1)/page*page;
    auto * ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(ptr != MAP_FAILED);
    auto * blocks = static_cast<block_tq1_0 *>(ptr);
    std::vector<float> w(rows*k, 0.0f);
    for (int r = 0; r < rows; ++r) {
        w[r*k + r%k] = (r/k)%2 ? -1.0f : 1.0f;
    }
    quantize_row_tq1_0_ref(w.data(), blocks, w.size());
    for (int r = 0; r < rows; ++r) {
        blocks[r].d = ggml_fp32_to_fp16(1.0f);
    }
    auto * dev = ggml_backend_get_device(backend);
    auto * weights = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, bytes, bytes);
    assert(weights);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    assert(ctx);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, rows);
    assert(ggml_backend_tensor_alloc(weights, a, ptr) == GGML_STATUS_SUCCESS);
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outputs;
    for (int j = 0; j < calls; ++j) {
        // Occasional bigger jobs force scratch growth and reuse.
        const int n = j%128 == 123 ? 65 : j%63 == 58 ? 47 : 4 + j%3;
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        auto * out = ggml_mul_mat(ctx, a, x);
        ggml_build_forward_expand(graph, out);
        outputs.push_back(out);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    const auto value = [](int pass, int job, int col, int pos) {
        return pos == 0 ? 127.0f : float((job*73 + col*37 + pos + pass*111)%255 - 127);
    };
    int64_t checked = 0;
    std::vector<float> data(65*k), result(65*rows);
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < calls; ++j) {
            auto * x = outputs[j]->src[1];
            for (int c = 0; c < x->ne[1]; ++c) {
                for (int i = 0; i < k; ++i) {
                    data[c*k + i] = value(pass, j, c, i);
                }
            }
            ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (int j = 0; j < calls; ++j) {
            auto * out = outputs[j];
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
            for (int c = 0; c < out->ne[1]; ++c) {
                for (int r = 0; r < rows; ++r) {
                    const float ref = value(pass, j, c, r%k);
                    assert(result[c*rows + r] == ((r/k)%2 ? -ref : ref));
                    ++checked;
                }
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(weights);
    munmap(ptr, len);
    return checked;
}

int main() {
    ggml_backend_load_all();
    auto * backend = ggml_backend_init_by_name("MTL0", nullptr);
    assert(backend);
    if (std::getenv("CHECK_TQ1_RECURRENT")) {
        const auto checked = check_gate_pack(backend, false, true);
        std::printf("PASS: %lld exact recurrent projections and saved values\n", (long long) checked);
        ggml_backend_free(backend);
        return 0;
    }
    if (std::getenv("CHECK_TQ1_SCRATCH")) {
        const auto n = check_scratch(backend);
        std::printf("PASS: %lld exact outputs across changing scratch sizes\n", (long long) n);
        ggml_backend_free(backend);
        return 0;
    }
    const char * lut = std::getenv("GGML_METAL_TQ1_BIT_LUT");
    if (lut && std::strcmp(lut, "0") == 0) {
        // Cover batches split into four-column calls and remainders
        // of one, two and three columns. Compare with independent
        // one-to-four-column calls using the original decode reduction.
        int64_t checked = 0;
        for (int n : {9, 10, 11, 12, 13, 16, 31, 32, 33, 63, 64, 65, 508, 512}) {
            checked += check_chunks(backend, 5120, n);
        }
        checked += check_chunks(backend, 6144, 37);
        checked += check_chunks(backend, 17408, 48);
        std::printf("PASS: %lld batched bit-plane outputs match decode reductions\n", (long long) checked);
        checked = run(backend, 1024, 1024, {9, 10, 11, 12, 15, 23, 31, 64, 129, 512});
        std::printf("PASS: %lld exact bit-plane outputs including signed Q8 extremes\n", (long long) checked);
        ggml_backend_free(backend);
        return 0;
    }
    const char * ordered = std::getenv("GGML_METAL_TQ1_BIT_ORDERED");
    if (ordered && std::strcmp(ordered, "1") == 0) {
        int64_t n = check_chunks(backend, 1024, 24);
        n += check_chunks(backend, 2048, 25);
        n += check_chunks(backend, 5120, 63);
        n += check_chunks(backend, 6144, 71);
        n += check_chunks(backend, 17408, 37);
        n += check_chunks(backend, 5120, 508);
        n += check_chunks(backend, 5120, 512);
        std::printf("PASS: %lld ordered logits match independent popcount calls\n", (long long) n);
        n = run(backend, 1024, 1024, {24, 25, 31, 32, 33, 63, 64, 65, 255, 256, 257, 508, 512, 1024});
        n += check_copied(backend, GGML_TYPE_TQ1_0, {24, 65}, 1024);
        std::printf("PASS: %lld exact ordered integer outputs\n", (long long) n);
        ggml_backend_free(backend);
        return 0;
    }
    int64_t chunks = check_chunks(backend, 5120, 64, 2);
    chunks += check_chunks(backend, 6144, 63, 3);
    chunks += check_chunks(backend, 17408, 64, 4);
    chunks += check_chunks(backend, 1024, 91, 7);
    chunks += check_chunks(backend, 5120, 95, 19);
    chunks += check_chunks(backend, 6144, 66, 33);
    chunks += check_chunks(backend, 5120, 96, 48);
    std::printf("PASS: %lld short prompt outputs match longer lookup calls\n", (long long) chunks);
    int64_t checked = run(backend, 256, 1024,
            {1, 4, 7, 9, 10, 11, 12, 13, 15, 17, 18, 19, 21, 22, 23, 24, 25, 31, 32, 33, 40, 47, 48, 56,
             63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 80, 95, 128, 256, 508, 512, 1024, 1});
    checked += run(backend, 512, 2048, {64, 128});
    checked += run(backend, 5120, 1024, {64});
    int64_t grouped = check_mask_groups(backend, 4);
    grouped += check_mask_groups(backend, 17);
    grouped += check_mask_groups(backend, 19);
    std::printf("PASS: %lld exact outputs across grouped mask conversions\n", (long long) grouped);
    auto copied = check_copied(backend, GGML_TYPE_TQ1_0, {1, 4, 9, 19, 24, 65});
    copied += check_copied(backend, GGML_TYPE_Q3_K, {1, 3, 24});
    std::printf("PASS: %lld exact outputs after writing copied weights\n", (long long) copied);
    const auto parallel = check_stream_gates(backend);
    std::printf("PASS: %lld gate outputs match independent streams\n", (long long) parallel);
    const auto gates = check_gates(backend);
    int64_t packed = check_gate_pack(backend, false);
    packed += check_gate_pack(backend, true);
    std::printf("PASS: %lld gate and Hadamard outputs match the split path\n", (long long) packed);
    ggml_backend_free(backend);
    std::printf("PASS: %lld exact FP16 gate outputs including checkpoint tails\n", (long long) gates);
    std::printf("PASS: %lld exact ternary outputs including all 81 indices and signed Q8 extremes\n", (long long) checked);
}
