#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

// CPU-only preparation for a dense vocabulary followed by optional penalties
// and small top-k. Return false without advancing any state on unsupported
// samplers, ambiguous scores, ties or an unhelpful cutoff.
// The workspace may change on fallback. Only use out when the result is true.
LLAMA_API bool llama_sampler_try_dense_top_k(
        llama_sampler * smpl, const float * logits, int32_t n_vocab,
        std::vector<llama_token_data> & work, llama_token_data_array & out);

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
