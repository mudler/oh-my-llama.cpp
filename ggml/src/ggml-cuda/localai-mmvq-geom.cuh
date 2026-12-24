#pragma once

// LocalAI: launch geometry of the quantized mat-vec kernel (MMVQ) on NVIDIA Thor.
//
// The generic table (the one Thor uses upstream) launches 4 warps per block and one row per block for a single
// column. On Thor a block of 1 or 2 warps that works on 4 rows at a time is faster for the shapes of a
// mixture-of-experts model with Q5_K, Q6_K and Q8_0 weights: it reads each quantized column once for four rows
// and does not pay the shared-memory reduction over four warps for a row of only a few quantization blocks.
//
//   MUL_MAT_ID, one token (the experts of a decoding step), row length up to 2048: 1 warp, 4 rows per block.
//     Q5_K, Q6_K, Q8_0.
//   MUL_MAT, 1 to 3 columns (a decoding step or a speculative verify window), at least 2048 rows: 1 warp for row
//     lengths up to 2048, 2 warps up to 4096, 4 rows per block. Q6_K, Q8_0.
//
// Other shapes, and more than 3 columns (MMQ takes over from the mat-vec kernel there), keep the upstream geometry.
// Only the number of warps that add up a row changes, so the floating point sum of a row is added in a different
// order and the last bit of a result can differ from the upstream order.
//
// Switch: LLAMA_LOCALAI_MMVQ_GEOM, read once. Unset = on for NVIDIA Thor only, 0 = the upstream geometry, 1 = on
// for every GPU.

#include "common.cuh"

#include <cstdlib>

static bool localai_mmvq_geom_enabled(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_MMVQ_GEOM");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    // Jetson Thor: compute capability 11.0 and a GPU that shares the memory of the CPU, so a discrete card of the
    // same compute capability does not match. (devices[].integrated is forced to false upstream, type is not.)
    const auto & info = ggml_cuda_info().devices[device];
    return info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// The number of warps of the block for this shape (the rows per block is 4), 0 = keep the upstream geometry.
static int localai_mmvq_geom_nwarps(const ggml_type type, const bool has_ids, const int ncols_dst, const int nrows_x, const int ncols_x) {
    const bool q5k = type == GGML_TYPE_Q5_K;
    const bool q6k = type == GGML_TYPE_Q6_K;
    const bool q80 = type == GGML_TYPE_Q8_0;
    if (!q5k && !q6k && !q80) {
        return 0;
    }
    if (has_ids) {
        return ncols_dst == 1 && ncols_x <= 2048 ? 1 : 0;
    }
    if (q5k || ncols_dst > 3 || nrows_x < 2048 || ncols_x > 4096) {
        return 0;
    }
    return ncols_x <= 2048 ? 1 : 2;
}
