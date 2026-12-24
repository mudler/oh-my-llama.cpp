#pragma once

// LocalAI 0125: the closing norm of a GDN layer and the q8_1 quantiser of the matmul after it in one kernel.
//
// A prompt of Qwen4-35B-A3B spends a good part of its kernel time on small passes between the big matmuls. After the GDN
// recurrence of a linear-attention layer the graph runs
//
//   n   = RMS_NORM(out) * w            [128, heads, T]   written to memory
//   g   = SIGMOID(z)                   written to memory
//   o   = n * g                        written to memory
//   q8  = quantise(o)                  quantize_mmq_q8_1 reads o and writes the q8_1 blocks
//   y   = MUL_MAT(ssm_out, o)
//
// that is four passes over 2048 x 4096 floats per 2048-token batch. The kernel in this file does the row scale, the weight, the
// sigmoid and the product in registers and writes only the q8_1 blocks of the matmul; the MUL_MAT then runs without its own
// quantiser. The arithmetic is that of the unfused kernels, expression by expression (rms_norm_f32, the sigmoid of unary.cu, the
// product of binbcast.cu, quantize_mmq_q8_1), so the logits are bit-identical.
//
// It only runs when the five nodes follow each other in the graph, nothing else reads the intermediate results, and the matmul
// would take the MMQ path without the fusion (prompt processing). Decode does not change.
//
// LocalAI 0125 also does the same for the output gate of a full-attention layer (CONT -> SIGMOID -> MUL -> MUL_MAT), (same switch).
//
// LocalAI 0125 also keeps the q8_1 image of the input of an MMQ matmul for the next matmul that reads the same tensor, (same switch).
//
// One switch for the three: LLAMA_LOCALAI_GLUE, read once. Unset = on for NVIDIA GB10, Jetson Thor and the RTX 5090 (cc 12.0) only, 0 = the upstream nodes,
// 1 = on for every NVIDIA GPU.

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstdlib>

static inline int localai_glue_mode(const char * name) {
    const char * env = getenv(name);
    return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
}

// the policy of the automatic choice: DGX Spark (compute capability 12.1), Jetson Thor (11.0 and a GPU that shares the CPU memory) and the RTX 5090 (12.0)
static inline bool localai_glue_auto_device(const int device) {
    const auto & info = ggml_cuda_info().devices[device];
    return GGML_CUDA_CC_IS_NVIDIA(info.cc) &&
        ((info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU) || info.cc == GGML_CUDA_CC_GB10 || info.cc == GGML_CUDA_CC_BLACKWELL);
}

static inline bool localai_glue_enabled(const int device, const int mode) {
    if (!GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    return mode >= 0 ? mode == 1 : localai_glue_auto_device(device);
}

static inline bool localai_gdn_close_enabled(const int device) {
    static const int mode = localai_glue_mode("LLAMA_LOCALAI_GLUE");
    return localai_glue_enabled(device, mode);
}

static inline bool localai_attn_gate_enabled(const int device) {
    static const int mode = localai_glue_mode("LLAMA_LOCALAI_GLUE");
    return localai_glue_enabled(device, mode);
}

static inline bool localai_q8_reuse_enabled(const int device) {
    static const int mode = localai_glue_mode("LLAMA_LOCALAI_GLUE");
    return localai_glue_enabled(device, mode);
}

// a captured CUDA graph would keep the pointer of a buffer that a later, larger batch frees: no kept image while capturing
static inline bool localai_q8_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
    return capture != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    return capture != cudaStreamCaptureStatusNone;
#endif
}

// at node i (an RMS_NORM): the closing norm of a GDN layer and the matmul after it; returns the number of nodes after i that ran
// (the matmul is the last one), 0 for none (nothing ran)
int ggml_cuda_try_fuse_gdn_close(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// at node i (a CONT): the output gate of a full-attention layer and the matmul after it; same return value
int ggml_cuda_try_fuse_attn_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);
