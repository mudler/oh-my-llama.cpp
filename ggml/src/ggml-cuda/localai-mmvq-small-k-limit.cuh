#pragma once

// LocalAI: whether a row of exactly the small-k limit also takes the small-k quantized mat-vec kernel (MMVQ). The
// pin has the `<=` cutoff of ggml-org/llama.cpp#33019 for every GPU. This switch keeps it where LocalAI measured it
// faster and uses `<` (a row that fills the block in exactly one loop iteration does not take it) on the others.
//
// Switch: LLAMA_LOCALAI_SMALL_K_INCLUSIVE, read once. Unset = `<=` on NVIDIA Thor only, 0 = `<`, 1 = `<=`.

#include "common.cuh"

#include <cstdlib>

static bool localai_small_k_inclusive(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_SMALL_K_INCLUSIVE");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    // Jetson Thor: compute capability 11.0 and a GPU that shares the memory of the CPU, so a discrete card of the
    // same compute capability does not match. (devices[].integrated is forced to false upstream, type is not.)
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}
