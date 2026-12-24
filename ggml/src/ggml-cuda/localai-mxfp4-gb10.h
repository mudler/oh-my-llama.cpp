#pragma once

#include <cstdlib>
#include <cstring>

static inline bool localai_mxfp4_gb10_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_LOCALAI_MXFP4_GB10");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// The UP projection shares one activation across the selected experts.
// DOWN consumes the ten activations in selection order, independent of the weight IDs.
static inline bool localai_mxfp4_gb10_shape(int k, int rows, int tokens, int matrices, int inputs, int used,
                                           int row_stride, int weight_stride, int input_stride, int output_stride) {
    return tokens == 1 && matrices == 512 && used == 10 &&
           ((k == 768 && rows == 4096 && inputs == 1) || (k == 4096 && rows == 768 && inputs == used)) &&
           row_stride == k/32 && weight_stride == rows*row_stride &&
           input_stride >= k/32 && output_stride == rows;
}
