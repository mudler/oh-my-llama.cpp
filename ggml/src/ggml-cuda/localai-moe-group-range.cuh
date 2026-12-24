#pragma once

// LocalAI: token range of the grouped MoE kernels for MUL_MAT_ID with 25 to 128 tokens (0121).
//
// Upstream runs MUL_MAT_ID with 9 to 24 tokens in few-row MMQ (one CUDA block per expert and group of 8 tokens)
// and with more tokens in full MMQ, whose tile is picked from the mean number of rows per expert (8 for up to 128
// tokens of a 256 expert, 8 used model). Real routing is skewed: at 64 tokens of Qwen4-35B-A3B about 70% of the
// experts get no row, a third of the active ones get one row, and the hot ones get more than 16 rows. On NVIDIA
// Thor (sm_110) that makes the full MMQ with 8-wide tiles slow for 25 to 64 tokens, and too narrow for the hot
// experts above 96 tokens. With the switch on:
//   - few-row MMQ takes MUL_MAT_ID up to 64 tokens instead of 24 (its id quantizer takes up to 128 tokens);
//   - full MMQ for MUL_MAT_ID from 24 tokens (the types few-row MMQ does not take, and more than 64 tokens)
//     uses a tile of 16 columns instead of 8, except for NVFP4, which keeps the upstream tile (0152).
// The tile width does not change any result. Few-row MMQ and full MMQ round differently, so the output of a matmul
// with 25 to 64 tokens changes in the last bits (as for 9 to 24 tokens, which upstream already sends to few-row MMQ).
//
// Switch: LLAMA_LOCALAI_MOE_GROUPS, read once. 0 = the upstream choice, 1 = on for every NVIDIA GPU with MMQ,
// unset = on for NVIDIA Thor only, the GPU where it measured faster. GB10 measured within noise.

#include "common.cuh"

#include <cstdlib>

#define LOCALAI_MOE_GROUPS_CC_THOR 1100

static int localai_moe_groups_mode() {
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_MOE_GROUPS");
        return env == nullptr ? -1 : (atoi(env) != 0 ? 1 : 0);
    }();
    return mode;
}

static bool localai_moe_groups_enabled(const int cc) {
    const int mode = localai_moe_groups_mode();
    if (mode >= 0) {
        return mode == 1;
    }
    return cc == LOCALAI_MOE_GROUPS_CC_THOR;
}

// Host: the largest number of tokens of a MUL_MAT_ID that few-row MMQ takes, from the upstream value.
static int localai_moe_groups_few_max_tokens(const int cc, const int upstream_max) {
    return localai_moe_groups_enabled(cc) ? 64 : upstream_max;
}

// Host: the tile width of full MMQ for a MUL_MAT_ID with n_tokens tokens, 0 = keep the width chosen upstream.
// NVFP4 keeps the upstream tile: with real routing a 16 column tile cost 12% to 15% of the decode speed of
// Qwen4-35B-A3B NVFP4 with 8 streams of MTP drafting (24 to 40 tokens a step) on Thor.
static int localai_moe_groups_tile(const int cc, const ggml_type type, const int64_t n_tokens) {
    return localai_moe_groups_enabled(cc) && type != GGML_TYPE_NVFP4 && n_tokens >= 24 && n_tokens <= 128 ? 16 : 0;
}
