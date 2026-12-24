#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

// LocalAI: extend the architecture list for SM80 and integrated SM87 and SM110.
// The shape, MMA support and dynamic shared memory checks still apply.
static inline int localai_gdn_mma_mode() {
    static const int mode = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_GDN_MMA");
        if (!s || !std::strcmp(s, "auto")) {
            return -1;
        }
        if (!std::strcmp(s, "1") || !std::strcmp(s, "on")) {
            return 1;
        }
        return !std::strcmp(s, "none") ? 2 : !std::strcmp(s, "0") || !std::strcmp(s, "off") ? 0 : -1;
    }();
    return mode;
}

static inline bool localai_gdn_mma_extra_device(int device) {
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == GGML_CUDA_CC_AMPERE ||
           ((info.cc == 1100 || info.cc == 870) && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU);
}
