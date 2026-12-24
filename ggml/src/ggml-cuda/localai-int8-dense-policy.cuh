#pragma once

// LocalAI: the switch of the int8 dense projections (0122), apart from the kernels so that the patch report
// can include it. See localai-int8-dense.cuh.

#include "common.cuh"

#include <cstdlib>

#define LOCALAI_INT8_DENSE_CC_THOR        1100
#define LOCALAI_INT8_DENSE_CC_GB10        1210
#define LOCALAI_INT8_DENSE_CC_SM120       1200 // RTX 5090 (discrete Blackwell), measured
#define LOCALAI_INT8_DENSE_FIRST_LAYER    8
#define LOCALAI_INT8_DENSE_BUDGET         (3ull << 30)

static int localai_int8_dense_mode() {
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE");
        return env == nullptr ? -1 : (atoi(env) != 0 ? 1 : 0);
    }();
    return mode;
}

static bool localai_int8_dense_enabled(const int cc) {
    const int mode = localai_int8_dense_mode();
    if (mode >= 0) {
        return mode == 1 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
    }
    return cc == LOCALAI_INT8_DENSE_CC_THOR || cc == LOCALAI_INT8_DENSE_CC_GB10 || cc == LOCALAI_INT8_DENSE_CC_SM120;
}

static int localai_int8_dense_first_layer() {
    static const int first = [] {
        const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE_FIRST");
        return env == nullptr ? LOCALAI_INT8_DENSE_FIRST_LAYER : atoi(env);
    }();
    return first;
}

// LocalAI: the wide switch of the int8 dense projections (0146). LLAMA_LOCALAI_INT8_DENSE_WIDE, read once. Unset or 0 = off
// (the 0122 classes only). 1 = the groups below that measured within the quality limit, on every NVIDIA GPU from Ampere on.
// Another number is a bit mask of the groups, for tests.
#define LOCALAI_INT8_WIDE_ATTN    2   // attn_qkv, attn_gate, attn_k, attn_v, indexer q_proj and k_proj (the unmerged names)
#define LOCALAI_INT8_WIDE_SHEXP   4   // ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp
#define LOCALAI_INT8_WIDE_HC      8   // hc_*_down and hc_*_up of the hyper-connection mixes
#define LOCALAI_INT8_WIDE_EARLY   16  // blocks below the first block, for every group that is on
#define LOCALAI_INT8_WIDE_DEFAULT (LOCALAI_INT8_WIDE_ATTN | LOCALAI_INT8_WIDE_SHEXP)

static int localai_int8_dense_wide_mask() {
    static const int mask = [] {
        const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE_WIDE");
        if (env == nullptr) {
            return 0;
        }
        const int v = atoi(env);
        return v == 1 ? LOCALAI_INT8_WIDE_DEFAULT : (v < 0 ? 0 : v);
    }();
    return mask;
}

static bool localai_int8_dense_wide_enabled(const int cc) {
    // LLAMA_LOCALAI_INT8_DENSE=0 keeps MMQ everywhere, wide or not
    return localai_int8_dense_wide_mask() != 0 && localai_int8_dense_mode() != 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
}

// LLAMA_LOCALAI_INT8_DENSE_SHARE (default on, 0 = quantise the activation for every matmul as 0122 does): the int8 image of an
// activation is kept for the next matmul of the same graph that reads the same tensor. Same bits as the separate quantisation.
static bool localai_int8_dense_share_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE_SHARE");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// Token tile of the int8 GEMM: 64 columns (two blocks per SM; measured faster than 128 for every projection of Qwen4-35B-A3B on
// GB10 at 2048 tokens, with the same bits: the int32 sums do not depend on the tile). LLAMA_LOCALAI_INT8_DENSE_BN = 128 forces
// the old choice of 0122 for tokens from 1024 up (tests).
static int localai_int8_dense_tile(const int64_t T) {
    static const int force = [] { const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE_BN"); return env ? atoi(env) : 0; }();
    return force == 128 && T >= 1024 ? 128 : 64;
}

// LLAMA_LOCALAI_INT8_DENSE_QUANT (default on, 0 = the block quantiser of 0122 for every K): the warp quantiser has the same
// expressions and gives the same bytes. The variable is for the tests that check that.
static bool localai_int8_dense_warp_quant_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_INT8_DENSE_QUANT");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}
