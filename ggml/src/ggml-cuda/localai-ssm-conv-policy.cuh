#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

namespace localai_ssm_conv {
static inline bool supported(int device) {
#if defined(GGML_USE_HIP)
    // LocalAI: 0113. Other RDNA3.5 devices have not been measured.
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == GGML_CUDA_CC_AMPERE || info.cc == GGML_CUDA_CC_GB10 ||
           info.cc == GGML_CUDA_CC_BLACKWELL ||
           (info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU);
#endif
}

static inline bool enabled(int device) {
    static const bool allow = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_SSM_CONV_PREFILL");
        return !s || (std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0);
    }();
    return allow && supported(device);
}
} // namespace localai_ssm_conv
