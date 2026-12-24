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
