#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

// LocalAI: 0128. Chunked gated delta net kernels for prompt processing, derived from NInfer
// (see localai-gdn-ninfer.cu). They keep q, k and the value tiles in BF16 for the tensor cores
// and the state in FP32, so the output differs slightly from the other GDN paths.
//
// LLAMA_LOCALAI_GDN_NINFER: auto (default), 1 or on, 0 or off.
static inline int localai_gdn_ninfer_mode() {
    static const int mode = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_GDN_NINFER");
        if (!s || !std::strcmp(s, "auto")) {
            return -1;
        }
        if (!std::strcmp(s, "1") || !std::strcmp(s, "on")) {
            return 1;
        }
        return !std::strcmp(s, "0") || !std::strcmp(s, "off") ? 0 : -1;
    }();
    return mode;
}

// Cards where the automatic choice turns the kernels on: Jetson Thor (integrated SM110, prompts 4% to 5%
// faster), GB10 (SM121, 1.7% to 1.9% faster in every round; kept on by decision of 2026-12-16) and the
// RTX 5090 (SM120, 2% to 6% faster in every round).
static inline bool localai_gdn_ninfer_auto_device(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    const auto & info = ggml_cuda_info().devices[device];
    return (info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU) || info.cc == GGML_CUDA_CC_GB10 || info.cc == GGML_CUDA_CC_BLACKWELL;
#endif
}

// True when the hardware can run the kernels (mma.sync with BF16 and TF32, cp.async, mbarrier with try_wait, which needs sm_90).
static inline bool localai_gdn_ninfer_hw_ok(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    return ggml_cuda_info().devices[device].cc >= GGML_CUDA_CC_HOPPER;
#endif
}

static inline bool localai_gdn_ninfer_enabled(int device) {
    const int mode = localai_gdn_ninfer_mode();
    return localai_gdn_ninfer_hw_ok(device) && (mode == 1 || (mode == -1 && localai_gdn_ninfer_auto_device(device)));
}

template <typename T> struct ggml_cuda_gdn_mma_args;

// True when the shape, the strides and the pointers suit the kernels.
bool localai_gdn_ninfer_shape_ok(const ggml_cuda_gdn_mma_args<float> & args);
// Runs the two kernels. Returns false (and runs nothing) when it cannot, for example during graph capture.
bool localai_gdn_ninfer_launch(int device, const ggml_cuda_gdn_mma_args<float> & args, cudaStream_t stream);
