#pragma once

// LocalAI: backport of ggml-org/llama.cpp#33993, the tile kernel of the 4-head lightning indexer for 2 to 7
// tokens. Upstream gives such a batch to the vector kernel, which reads the whole key tensor once per token.
//
// Switch: LLAMA_LOCALAI_LI_SMALL_TILE, read once. Unset = on for NVIDIA GB10 and Thor only, 0 = the upstream
// kernels, 1 = on for every GPU.

#include "common.cuh"

#include <cstdlib>

static bool localai_li_small_tile_enabled(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_LI_SMALL_TILE");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    // Jetson Thor: compute capability 11.0 and a GPU that shares the memory of the CPU, so a discrete card of the
    // same compute capability does not match. (devices[].integrated is forced to false upstream, type is not.)
    const auto & info = ggml_cuda_info().devices[device];
    const bool thor = info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    // DGX Spark: the GB10 test of 0010, 0012 and 0016. Compute capability 12.1 is not that of a discrete card
    // (the Blackwell desktop and workstation cards are 12.0).
    return thor || info.cc == GGML_CUDA_CC_GB10;
}
