// Exercise both dense and gathered KV layouts in the 256-wide attention
// kernel. The harness compares the complete output of two Metal runs.
// A separate scalar check covers a few positions and all 256 channels.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr int D = 256;
static constexpr int HQ = 24;
static constexpr int HK = 4;

static size_t run(ggml_backend_t backend, FILE * output, int nq, int nk, int layout, int mask_type,
        int streams = 1, int mask_streams = 1) {
    assert(streams%mask_streams == 0);
    const int caches = layout ? 1 : streams;
    const int capacity = layout ? nk + 256 : nk;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    assert(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, HQ, nq, streams);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, HK, capacity, caches);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, HK, capacity, caches);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, nq, 1, mask_streams);
    auto * rows = layout ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nk, streams) : nullptr;
    auto * qt = ggml_permute(ctx, q, 0, 2, 1, 3);
    auto * kt = ggml_permute(ctx, k, 0, 2, 1, 3);
    auto * vt = ggml_permute(ctx, v, 0, 2, 1, 3);
    const float scale = 1.0f/std::sqrt(float(D));
    auto * op = rows ? ggml_flash_attn_ext_rows(ctx, qt, kt, vt, mask, rows, scale, 0.0f, 0.0f)
                     : ggml_flash_attn_ext(ctx, qt, kt, vt, mask, scale, 0.0f, 0.0f);
    assert(ggml_backend_supports_op(backend, op));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, op);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);

    uint32_t seed = 782129;
    auto sample = [&]() {
        seed = seed*1664525u + 1013904223u;
        return float(int(seed >> 22) - 512)/256.0f;
    };
    std::vector<float> qf(D*HQ*nq*streams);
    std::vector<ggml_fp16_t> kf(D*HK*capacity*caches), vf(kf.size()), masks(nq*nk*mask_streams);
    std::vector<int32_t> indices(nk*streams);
    for (float & x : qf) {
        x = sample();
    }
    for (auto & x : kf) {
        x = ggml_fp32_to_fp16(sample());
    }
    for (auto & x : vf) {
        x = ggml_fp32_to_fp16(sample());
    }
    for (int s = 0; s < streams; ++s) {
        for (int i = 0; i < nk; ++i) {
            indices[s*nk + i] = !layout ? i : layout == 1 ? (capacity - i - 1 + s*79)%capacity :
                    (i%13 == 0 || i >= nk - 11) ? -1 : (997*i + 191 + s*107)%capacity;
        }
    }
    for (int t = 0; t < nq*mask_streams; ++t) {
        const int j = t%nq;
        for (int i = 0; i < nk; ++i) {
            const bool hidden = i > nk - nq + j || indices[(t/nq)*nk + i] < 0 ||
                    (mask_type == 1 && (t%17 == 0 || (i/64 + t/8)%5 == 0 || i%11 == 0)) ||
                    (mask_type == 2 && (t/8 == 0 || i/64%7 == 0));
            const float bias = mask_type == 2 ? 0.125f*sample() : 0.0f;
            masks[t*nk + i] = ggml_fp32_to_fp16(hidden ? -INFINITY : bias);
        }
    }
    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, kf.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, vf.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    if (rows) {
        ggml_backend_tensor_set(rows, indices.data(), 0, ggml_nbytes(rows));
    }
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(op));
    ggml_backend_tensor_get(op, result.data(), 0, ggml_nbytes(op));
    for (float x : result) {
        assert(std::isfinite(x));
    }

    for (int s = 0; s < streams; ++s) {
        for (int j : {0, nq/2, nq - 1}) {
            for (int h : {0, 7, HQ - 1}) {
                const int dst = ((s*nq + j)*HQ + h)*D;
                const int head = h/(HQ/HK);
                double sums[D] = {};
                double denom = 0.0;
                for (int i = 0; i < nk; ++i) {
                    const float bias = ggml_fp16_to_fp32(masks[((s%mask_streams)*nq + j)*nk + i]);
                    if (!std::isfinite(bias)) {
                        continue;
                    }
                    const int row = indices[s*nk + i];
                    assert(row >= 0);
                    const int src = (((layout ? 0 : s)*capacity + row)*HK + head)*D;
                    double dot = 0.0;
                    for (int u = 0; u < D; ++u) {
                        dot += double(qf[dst + u])*ggml_fp16_to_fp32(kf[src + u]);
                    }
                    const double p = std::exp(dot*scale + bias);
                    denom += p;
                    for (int u = 0; u < D; ++u) {
                        sums[u] += p*ggml_fp16_to_fp32(vf[src + u]);
                    }
                }
                for (int u = 0; u < D; ++u) {
                    const double want = denom ? sums[u]/denom : 0.0;
                    const double got = result[dst + u];
                    if (std::abs(got - want) > 5e-5) {
                        std::fprintf(stderr, "Mismatch q=%d h=%d d=%d expected %.9g, received %.9g\n", j, h, u, want, got);
                        std::abort();
                    }
                }
            }
        }
    }
    assert(std::fwrite(result.data(), sizeof(float), result.size(), output) == result.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result.size();
}

// Check both layouts used by the convolution window and the value heads.
// A partial tile of three tokens follows each complete convolution window.
static void check_permutation(ggml_backend_t backend, bool transpose) {
    constexpr int nt = 256;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    assert(ctx);
    auto * input = transpose ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10240, nt + 3)
                             : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 3, nt);
    auto * view = transpose ? ggml_transpose(ctx, input) : ggml_permute(ctx, input, 0, 2, 1, 3);
    auto * op = ggml_cont(ctx, view);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, op);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::vector<float> data(ggml_nelements(input));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = float(i);
    }
    ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(op, data.data(), 0, ggml_nbytes(op));
    for (size_t i = 0; i < data.size(); ++i) {
        const int head = (i/128)%48;
        const size_t from = transpose ? (i%(nt + 3))*10240 + i/(nt + 3) :
                (i/6144)*6144 + (head/3 + (head%3)*16)*128 + i%128;
        assert(data[i] == float(from));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Compare every output and state value across both kernels, with a strided
// V view. Replay a different number of pending tokens in each sequence.
static size_t check_state(ggml_backend_t backend, FILE * output, int nt, int seqs, int pending, bool keep) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    assert(ctx);
    auto tensor = [&](int x, int y, int z) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x, y, z, seqs);
    };
    auto * q = tensor(128, 16, nt);
    auto * k = tensor(128, 16, nt);
    auto * qkv = tensor(10240, 1, nt);
    auto * v = ggml_view_4d(ctx, qkv, 128, 48, nt, seqs, 512, 40960, 40960*nt, 16384);
    auto * g = tensor(1, 48, nt);
    auto * b = tensor(1, 48, nt);
    auto * s = tensor(128, 128, 48);
    auto * pk = pending ? tensor(128, 16, pending) : nullptr;
    auto * pv = pending ? tensor(128, 48, pending) : nullptr;
    auto * pg = pending ? tensor(1, 48, pending*2) : nullptr;
    auto * nr = pending ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seqs) : nullptr;
    auto * op = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pg, nr, keep);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, op);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);

    uint32_t seed = 41095;
    for (auto * x : {q, k, qkv, g, b, s, pk, pv, pg}) {
        if (!x) {
            continue;
        }
        std::vector<float> data(ggml_nelements(x));
        for (float & value : data) {
            seed = 1664525u*seed + 1013904223u;
            const float rnd = float(seed >> 16)/65536.0f;
            value = x == g ? -0.25f*rnd : x == b ? rnd : 0.2f*(rnd - 0.5f);
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    }
    if (nr) {
        std::vector<int32_t> counts(seqs);
        for (int i = 0; i < seqs; ++i) {
            counts[i] = pending - 3*i;
        }
        ggml_backend_tensor_set(nr, counts.data(), 0, ggml_nbytes(nr));
    }
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(op));
    ggml_backend_tensor_get(op, result.data(), 0, ggml_nbytes(op));
    for (float x : result) {
        assert(std::isfinite(x));
    }
    assert(std::fwrite(result.data(), sizeof(float), result.size(), output) == result.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result.size();
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto * output = std::fopen(argv[1], "wb");
    assert(output);
    ggml_backend_load_all();
    auto * backend = ggml_backend_init_by_name("MTL0", nullptr);
    assert(backend);
    size_t count = 0;
    const char * bits = std::getenv("GGML_METAL_TQ1_BIT_PREFILL");
    if (bits && bits[0] == '1' && !bits[1]) {
        count += run(backend, output, 1, 512, 0, 0);
        count += run(backend, output, 4, 1024, 1, 0);
        // Exercise short prefixes, masked positions, partial 256-key
        // tiles, repeated masks and the cutoff for cooperative queries.
        count += run(backend, output, 2, 64, 1, 0);
        count += run(backend, output, 3, 258, 0, 0);
        count += run(backend, output, 4, 320, 2, 1);
        count += run(backend, output, 6, 512, 1, 1, 3, 1);
        count += run(backend, output, 7, 254, 0, 1, 2, 2);
        count += run(backend, output, 8, 768, 2, 2, 4, 2);
        count += run(backend, output, 9, 512, 1, 0);
        count += run(backend, output, 32, 512, 1, 1);
        count += run(backend, output, 65, 1024, 0, 0);
        count += run(backend, output, 128, 1024, 2, 1);
        count += run(backend, output, 256, 768, 2, 2);
        count += run(backend, output, 508, 512, 1, 0);
        // Independent dense caches, shared indexed caches and repeating masks.
        count += run(backend, output, 5, 512, 0, 1, 3, 1);
        count += run(backend, output, 65, 512, 0, 2, 4, 2);
        count += run(backend, output, 64, 512, 1, 1, 2, 2);
        count += run(backend, output, 4, 512, 2, 1, 3, 1);
        count += run(backend, output, 71, 512, 2, 2, 2, 2);
        assert(std::fclose(output) == 0);
        ggml_backend_free(backend);
        std::printf("Checked %zu finite streaming attention outputs and scalar references\n", count);
        return 0;
    }
    count += run(backend, output, 64, 2048, 0, 0);
    count += run(backend, output, 80, 4096, 0, 1);
    count += run(backend, output, 256, 4096, 0, 1);
    count += run(backend, output, 128, 8192, 1, 0);
    count += run(backend, output, 256, 8192, 2, 1);
    count += run(backend, output, 256, 4096, 2, 2);
    count += run(backend, output, 65, 2048, 0, 0);
    count += run(backend, output, 32, 512, 1, 1);
    check_permutation(backend, true);
    check_permutation(backend, false);
    size_t states = 0;
    states += check_state(backend, output, 128, 1, 0, false);
    states += check_state(backend, output, 256, 1, 32, false);
    states += check_state(backend, output, 64, 2, 32, true);
    // Check nonmultiples of four with and without replay and snapshots.
    states += check_state(backend, output, 65, 1, 0, false);
    states += check_state(backend, output, 66, 2, 32, false);
    states += check_state(backend, output, 67, 1, 32, true);
    assert(std::fclose(output) == 0);
    std::printf("Checked %zu finite recurrent outputs including snapshots\n", states);
    ggml_backend_free(backend);
    std::printf("Checked %zu finite attention outputs and scalar references\n", count);
}
