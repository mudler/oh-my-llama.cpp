#pragma once

// LocalAI: the fused gate/up/GLU MMQ path for the IQ2 and IQ3 weight types.
//
// Upstream fuses the gate and up matmuls of a MoE FFN and their GLU into one MMQ kernel for Q4_K, Q5_K, Q6_K, Q8_0,
// IQ4_XS and NVFP4. For the other types the gate and up experts run as two separate MUL_MAT_ID: two row-id passes,
// two activation quantizations and a separate GLU kernel. The tile loaders of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and
// IQ3_S take the up and gate rows through ggml_cuda_mmq_x_row now, so the same fused kernel runs for them. The
// arithmetic of every output element is unchanged: the same integer dot products, the same GLU function.
//
// Switch: LLAMA_LOCALAI_MMQ_FUSED_IQ, read once. 0 = off (the upstream code path), unset or 1 = on.

#include "ggml.h"

#include <cstdlib>

// Device and host: the types that this patch adds to ggml_cuda_mmq_fusion_supported.
static constexpr __host__ __device__ bool localai_mmq_fused_iq_type(const ggml_type type) {
    return type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
        type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
}

static inline bool localai_mmq_fused_iq_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_MMQ_FUSED_IQ");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// Host: whether the fused path may run for this weight type; the upstream types always may.
static inline bool localai_mmq_fused_iq_allowed(const ggml_type type) {
    return !localai_mmq_fused_iq_type(type) || localai_mmq_fused_iq_enabled();
}
