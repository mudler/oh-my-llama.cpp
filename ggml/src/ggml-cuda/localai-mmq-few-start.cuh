#pragma once

// LocalAI: the src1 column count where few-row MMQ starts, per GPU (0015).
//
// For 2 to 8 src1 columns (MUL_MAT_ID: tokens) a matmul runs either the quantized mat-vec kernel (MMVQ) or, from a
// per-type number of columns up, the few-row MMQ kernel (mmq-few.cu). Upstream tuned that start on an RTX 5090 for
// most NVIDIA GPUs and on DGX Spark (GB10) for GB10. With LocalAI's patches, measured end to end:
//   - NVIDIA Thor (sm_110): MMVQ with 2 and 3 columns is up to twice as slow as few-row MMQ for Q4_K, so 2 and 3
//     decoding sequences or a 2 to 3 token verify window were slower per token than 4.
//     MUL_MAT Q4_K from 2 columns (upstream 4), MUL_MAT Q8_0 from 4 (upstream 5), MUL_MAT_ID Q8_0 from 6 tokens
//     (upstream 9, after the MMVQ limit).
//   - GB10 (sm_121): with 0014 (MMVQ weight staging), MMVQ is faster than few-row MMQ at 2 columns.
//     MUL_MAT of every type from 3 columns (upstream 2); MUL_MAT_ID unchanged.
// Other types, other GPUs and HIP keep the upstream start.
//
// Switch: LLAMA_LOCALAI_MMQ_FEW_START, read once. 0 = the upstream start, unset or 1 = the table above.

#include "common.cuh"

#include <algorithm>
#include <cstdlib>

#define LOCALAI_MMQ_FEW_START_CC_THOR 1100
#define LOCALAI_MMQ_FEW_START_CC_GB10 1210

static bool localai_mmq_few_start_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_MMQ_FEW_START");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

// Host: the min. number of src1 columns (MUL_MAT_ID: tokens) for few-row MMQ, from the upstream value min_ncols
// (0 = few-row MMQ is not used for this type, GPU and row length; that stays).
static int localai_mmq_few_start_min_ncols(const ggml_type type, const bool has_ids, const int cc, const int min_ncols) {
    if (min_ncols == 0 || !localai_mmq_few_start_enabled()) {
        return min_ncols;
    }
    if (cc == LOCALAI_MMQ_FEW_START_CC_THOR) {
        switch (type) {
            case GGML_TYPE_Q4_K:
                return has_ids ? min_ncols : 2;
            case GGML_TYPE_Q8_0:
                return std::min(min_ncols, has_ids ? 6 : 4);
            default:
                return min_ncols;
        }
    }
    if (cc == LOCALAI_MMQ_FEW_START_CC_GB10) {
        return has_ids ? min_ncols : std::max(min_ncols, 3);
    }
    return min_ncols;
}
