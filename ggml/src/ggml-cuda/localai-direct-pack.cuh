#pragma once
#include "common.cuh"
#include <cstdlib>
#include <cstring>

namespace localai_direct_pack {
static inline bool supported(int device) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const auto & info = ggml_cuda_info();
    const auto & gpu  = info.devices[device];
    const bool gb10 = gpu.cc == GGML_CUDA_CC_GB10 && gpu.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    const bool discrete = gpu.cc == 1200 && (gpu.nsm == 170 || gpu.nsm == 188) && gpu.type == GGML_BACKEND_DEVICE_TYPE_GPU &&
                         !std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return info.device_count == 1 && info.physical_device_count == 1 &&
           (gb10 || discrete) && blackwell_mma_available(gpu.cc);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

static inline bool enabled(int device) {
    static const bool allow = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_DIRECT_PACK");
        return !s || !std::strcmp(s, "auto") || !std::strcmp(s, "1") || !std::strcmp(s, "on");
    }();
    return allow && supported(device);
}
} // namespace localai_direct_pack
