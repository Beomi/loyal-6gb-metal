// Independent CPU reference. Exercise both the direct-ID and general paths.
#include "llama.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <unordered_map>

int main() {
    std::mt19937 gen(696);
    std::uniform_real_distribution<float> rnd(-25.0f, 25.0f);
    size_t checked = 0;
    for (int nv : {8, 4096, 248320}) {
        for (int j = 0; j < (nv > 9000 ? 6 : 20); ++j) {
            for (int last : {0, 1, 64, 4096}) {
                const float presence = j%3 == 0 ? 1.5f : (j%3 == 1 ? -0.67f : 0.f);
                const float freq = j%2 == 0 ? 0.f : -0.25f;
                const float repeat = j%4 < 2 ? 1.f : 1.111f;
                const bool disabled = !last || (repeat == 1.f && freq == 0.f && presence == 0.f);
                auto * sam = llama_sampler_init_penalties(nv, last, repeat, freq, presence);
                std::unordered_map<llama_token, int> seen;
                const int count = std::min(last + 8, 2500);
                for (int i = 0; i < count; ++i) {
                    int id = int(gen()%(nv + 2)) - 1;
                    if (i%5 == 0) { id = 3; }
                    if (i%16 == 0) { id = nv - 1; }
                    llama_sampler_accept(sam, id);
                    if (i >= count - last) { ++seen[id]; }
                }
                auto * copy = llama_sampler_clone(sam);
                for (int kind = 0; kind < 6; ++kind) {
                    const size_t n = kind == 3 ? nv/2 : kind == 4 ? 0 : nv;
                    std::vector<llama_token_data> data(n);
                    for (int i = 0; i < (int) n; ++i) {
                        data[i] = {i, i == 3 ? -0.f : rnd(gen), rnd(gen)};
                    }
                    if (kind == 1) { std::swap(data[0], data[n - 1]); }
                    if (kind == 2) { std::shuffle(data.begin(), data.end(), gen); }
                    if (kind == 5) { data[n - 1].id = 3; }
                    auto ref = data;
                    if (!disabled) {
                        for (auto & item : ref) {
                            const auto it = seen.find(item.id);
                            if (it == seen.end()) { continue; }
                            if (item.logit <= 0.f) {
                                item.logit *= repeat;
                            } else {
                                item.logit /= repeat;
                            }
                            item.logit -= (float) it->second * freq + presence;
                        }
                    }
                    for (auto * s : {sam, copy}) {
                        auto out = data;
                        llama_token_data_array a = {out.data(), n, -1, bool(j & 1)};
                        llama_sampler_apply(s, &a);
                        assert(a.size == n && a.selected == -1 && a.sorted == (disabled && bool(j & 1)));
                        if (n) { assert(!std::memcmp(out.data(), ref.data(), sizeof(llama_token_data) * n)); }
                        checked += n;
                    }
                }
                llama_sampler_free(copy);
                llama_sampler_free(sam);
            }
        }
    }
    std::printf("PASS: %zu candidate comparisons against the CPU reference\n", checked);
}
