#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

// LocalAI: a forced trial still needs a compatible pair of tile configurations.
static inline int localai_mmq_group_mode() {
    static const int mode = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_MMQ_GROUP");
        if (!s || !std::strcmp(s, "auto")) {
            return -1;
        }
        return !std::strcmp(s, "1") || !std::strcmp(s, "on") || !std::strcmp(s, "force") ? 1 : 0;
    }();
    return mode;
}

static inline bool localai_mmq_group_enabled(int device) {
    const auto & info = ggml_cuda_info().devices[device];
    if (!GGML_CUDA_CC_IS_NVIDIA(info.cc) || !ampere_mma_available(info.cc)) {
        return false;
    }
    const int mode = localai_mmq_group_mode();
    if (mode >= 0) {
        return mode == 1;
    }
    // SM80 and integrated Blackwell or newer. The device type retains CUDA's integrated flag.
    return info.cc == GGML_CUDA_CC_AMPERE ||
           (info.cc >= 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU);
}

static inline bool localai_mmq_group_shape(ggml_type type, int64_t k, int64_t m, int64_t experts,
                                          int64_t used, int64_t tokens) {
    if (localai_mmq_group_mode() == 1) {
        return true;
    }
    // The server can split off four tokens at the end of a full prompt batch.
    const bool full = tokens == 2048 || tokens == 2044 || tokens == 1792 || tokens == 1788;
    const bool weight = type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_Q3_K;
    return full && weight && experts == 256 && used == 8 &&
           ((k == 2048 && m == 512) || (k == 512 && m == 2048));
}
