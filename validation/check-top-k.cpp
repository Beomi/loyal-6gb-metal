// Compare top-k, the full post-top-k probability vector, sampler state and
// the selected ID with the original CPU sampler chain. Do not compile with
// NDEBUG. This is a release test for the Apple Silicon accelerated build.
#include "llama-sampler.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
typedef std::vector<llama_token_data> buffer_t;

void ordinary(llama_sampler * s, const std::vector<float> & a, buffer_t & d, llama_token_data_array & p) {
    d.resize(a.size());
    for (int i = 0; i < (int) a.size(); ++i) {
        d[i] = { i, a[i], 0 };
    }
    p = { d.data(), d.size(), -1, false };
    llama_sampler_apply(s, &p);
}

llama_sampler * chain(int n, int k, int pen, float presence, float rp, float freq, bool dist, bool bad) {
    auto s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (bad) {
        llama_sampler_chain_add(s, llama_sampler_init_temp(0.85f));
    }
    llama_sampler_chain_add(s, llama_sampler_init_penalties(n, pen, rp, freq, presence));
    llama_sampler_chain_add(s, llama_sampler_init_top_n_sigma(-1.0f));
    llama_sampler_chain_add(s, llama_sampler_init_top_k(k));
    if (dist) {
        llama_sampler_chain_add(s, llama_sampler_init_top_p(.95f, 1));
        llama_sampler_chain_add(s, llama_sampler_init_min_p(0, 1));
        llama_sampler_chain_add(s, llama_sampler_init_temp(1.f));
        llama_sampler_chain_add(s, llama_sampler_init_dist(1234));
    }
    return s;
}

using clk = std::chrono::steady_clock;

int main() {
    std::mt19937                    r(123);
    std::normal_distribution<float> randn(0.f, 4.f);
    int                             hit = 0, miss = 0;
    long                            ids = 0;
    for (int nv : { 255, 32768, 46208, 131072, 248320, 248322 }) {
        for (int k : { 1, 20, 40, 127, 128, 150 }) {
            for (int last : { 0, 1, 64, 300 }) {
                for (int variant = 0; variant < 2; variant++) {
                    auto x =
                        chain(nv, k, last, variant ? 1.5f : 0, variant ? 1.f : 1.05f, variant ? 0 : .25f, true, false);
                    auto y = llama_sampler_clone(x);
                    for (int i = 0; i < 300; i++) {
                        int t = (i % 11 == 0) ? -1 : int(r() % nv);
                        for (auto s : { x, y }) {
                            llama_sampler_accept(s, t);
                        }
                    }
                    std::vector<float> logits(nv);
                    buffer_t           full, small;
                    for (int t = 0; t < 12; t++) {
                        for (auto & u : logits) {
                            u = randn(r);
                        }
                        if (t == 1) {
                            logits[nv - 1] = 120.f;
                        }
                        if (t == 2) {
                            std::fill(logits.begin(), logits.end(), 0.f);
                        }
                        if (t == 3) {
                            logits[233] = logits[nv - 1] = 200.f;
                        }
                        if (t == 4) {
                            for (int i = 0; i < nv; i++) {
                                logits[i] = float(i) / nv;
                            }
                        }
                        if (t == 5) {
                            std::reverse(logits.begin(), logits.end());
                        }
                        if (t == 6) {
                            for (int i = 0; i < nv; i++) {
                                if (i % 15) {
                                    logits[i] = -INFINITY;
                                }
                            }
                        }
                        if (t == 7) {
                            for (auto & v : logits) {
                                v = std::floor(v);
                            }
                        }
                        if (t == 8) {
                            llama_sampler_reset(x);
                            llama_sampler_reset(y);
                        }
                        if (t == 9) {
                            for (int i = 0; i < nv; i++) {
                                logits[i] = i < 40 ? 10.f : float(i % 50) * .125f;
                            }
                        }
                        if (t == 10) {
                            for (int i = 0; i < nv; i++) {
                                logits[i] = -900.f + logits[i];
                            }
                        }
                        if (t == 11) {
                            for (int i = 0; i < nv; i++) {
                                logits[i] += 800.f;
                            }
                        }
                        llama_token_data_array a = {}, b = {};
                        ordinary(x, logits, full, a);
                        bool ok = llama_sampler_try_dense_top_k(y, logits.data(), nv, small, b);
                        if (!ok) {
                            miss++;
                            ordinary(y, logits, small, b);
                        } else {
                            hit++;
                        }
                        assert(a.size == b.size && a.selected == b.selected && a.sorted == b.sorted);
                        assert(!memcmp(a.data, b.data, a.size * sizeof(llama_token_data)));
                        if (a.selected >= 0) {
                            llama_sampler_accept(x, a.data[a.selected].id);
                            llama_sampler_accept(y, b.data[b.selected].id);
                        }
                        ids += nv;
                    }
                    llama_sampler_free(x);
                    llama_sampler_free(y);
                }
            }
        }
    }
    assert(hit > 250 && miss > 250);
    // Verify the boundary at k + 1. Exactly one tie straddles top-k.
    {
        const int          n = 32768;
        auto *             s = chain(n, 20, 64, 1.5f, 1.0f, 0.0f, true, false);
        std::vector<float> z(n);
        for (int j = 0; j < n; ++j) {
            z[j] = float(j);
        }
        z[n - 20] = z[n - 21];
        buffer_t               w;
        llama_token_data_array a = {};
        assert(!llama_sampler_try_dense_top_k(s, z.data(), n, w, a));
        llama_sampler_free(s);
    }
    printf("PASS fast=%d fallback=%d IDs=%ld\n", hit, miss, ids);
    const int n = 248320;
    for (int mode = 0; mode < 7; mode++) {
        llama_sampler * s =
            chain(n, 20, 64, mode == 1 ? -1.5f : 1.5f, mode == 2 ? .9f : 1.f, mode == 5 ? -0.1f : 0.f, true, mode == 3);
        std::vector<float> logits(n);
        for (auto & v : logits) {
            v = randn(r);
        }
        buffer_t               small;
        llama_token_data_array b = {};
        if (mode == 0) {
            logits[n - 20] = NAN;
        }
        if (mode == 4) {
            logits[n - 1] = INFINITY;
        }
        if (mode == 6) {
            std::fill(logits.begin(), logits.end(), 1.f);
        }
        assert(!llama_sampler_try_dense_top_k(s, logits.data(), n, small, b));
        llama_sampler_free(s);
    }
    for (int last : { 0, 64 }) {
        auto x = chain(n, 20, last, 1.5f, 1.f, 0.f, true, false);
        for (int i = 0; i < 64; i++) {
            llama_sampler_accept(x, r() % n);
        }
        auto               y = llama_sampler_clone(x);
        std::vector<float> inputs[9];
        for (auto & v : inputs) {
            v.resize(n);
            for (auto & f : v) {
                f = randn(r);
            }
        }
        std::vector<double>    times[2];
        buffer_t               full, small;
        llama_token_data_array a = {}, b = {};
        for (int it = 0; it < 330; it++) {
            auto & v = inputs[it % 9];
            for (int j = 0; j < 2; j++) {
                int  id    = (it + j) % 2;
                auto start = clk::now();
                if (id) {
                    if (!llama_sampler_try_dense_top_k(y, v.data(), n, small, b)) {
                        ordinary(y, v, small, b);
                    }
                } else {
                    ordinary(x, v, full, a);
                }
                auto end = clk::now();
                if (it >= 10) {
                    times[id].push_back(std::chrono::duration<double, std::micro>(end - start).count());
                }
            }
            assert(a.size == b.size && a.selected == b.selected && a.sorted == b.sorted);
            assert(!memcmp(a.data, b.data, a.size * sizeof(llama_token_data)));
        }
        printf("n=%d last=%d", n, last);
        for (int j = 0; j < 2; j++) {
            auto & u = times[j];
            std::sort(u.begin(), u.end());
            printf(" %.2f us", u[u.size() / 2]);
        }
        puts("");
        llama_sampler_free(x);
        llama_sampler_free(y);
    }
}
