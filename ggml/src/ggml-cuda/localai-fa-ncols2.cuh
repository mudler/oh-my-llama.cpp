#pragma once

// LocalAI: runtime switch of the least-padding ncols2 of MMA flash attention (0012).
//
// Switch: LLAMA_LOCALAI_FA_NCOLS2, read once. Unset = NVIDIA GB10 only, 0 = off (the upstream code), 1 = on for every NVIDIA GPU.
// The caller has already checked that the GPU is an NVIDIA one.

#include "common.cuh"

#include <cstdlib>

static bool localai_fa_ncols2_enabled(const int cc) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_FA_NCOLS2");
        return env != nullptr ? atoi(env) : -1;
    }();
    return mode >= 0 ? mode != 0 : cc == GGML_CUDA_CC_GB10;
}
