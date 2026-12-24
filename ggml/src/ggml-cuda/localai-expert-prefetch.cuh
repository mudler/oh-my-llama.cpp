#pragma once

// LocalAI: L2 prefetch of the routed expert weights in the quantized mat-vec kernels (MUL_MAT_ID).
//
// The expert of a block is known only after the kernel has read its ids, so the staging of localai-pdl-stage.cuh
// (before the wait for the previous kernel) cannot cover it. Once the id is known, the block asks for all the
// lines of its weight rows at once, one request per 128 bytes, spread over the threads of the block. The K loop that
// follows then finds the rows in L2 or already on their way, where without it each iteration of the loop starts its
// own loads when the one before is done. A prefetch is a hint: the loop reads the same bytes in the same order, so
// the result does not change. On GB10 the mat-vec kernel already prefetches inside its K loop (upstream); this one asks
// for the whole rows first.
//
// Switch: LLAMA_LOCALAI_EXPERT_PF, read once. Unset = on for NVIDIA GB10 only, where it measured faster, 0 = off (the
// upstream code path), 1 = on for every GPU.

#include "common.cuh"
#include "common-math.cuh"
#include "quantize-types.cuh"

#include <cstdlib>

// bit 2 of the localai_pdl_stage field of the kernel arguments (bits 0 and 1 are in localai-pdl-stage.cuh)
#define LOCALAI_EXPERT_PF_ROWS 4 // prefetch the rows of the block before the K loop

static bool localai_expert_pf_enabled(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_EXPERT_PF");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    // DGX Spark: compute capability 12.1
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_GB10;
}

// Host: the bits for the kernel arguments of a launch.
static int localai_expert_pf_bits(const bool has_ids, const int device) {
    return has_ids && localai_expert_pf_enabled(device) ? LOCALAI_EXPERT_PF_ROWS : 0;
}

// Device: prefetch nrows rows of row_bytes bytes each, stride_bytes apart, into L2. tid and nthreads number the
// threads that take part (a block, or one warp of the multi-token kernel).
static __device__ __forceinline__ void localai_expert_pf_rows(
        const char * p, const int row_bytes, const size_t stride_bytes, const int nrows, const int tid, const int nthreads) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int line = 128;
    // the lines that hold the row, also when the row does not start at a line boundary
    const int    lead          = int((uintptr_t) p % line);
    const int    lines_per_row = (lead + row_bytes + line - 1) / line;
    const char * p0            = p - lead;
    for (int l = tid; l < nrows*lines_per_row; l += nthreads) {
        const int r = l / lines_per_row;
        const int c = l - r*lines_per_row;
        ggml_cuda_prefetch_l2(p0 + r*stride_bytes + c*line);
    }
#else
    GGML_UNUSED_VARS(p, row_bytes, stride_bytes, nrows, tid, nthreads);
#endif // defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// Device: the rows of the expert for one block of the mat-vec kernels. kbx_offset is in quantization blocks.
template <ggml_type type>
static __device__ __forceinline__ void localai_expert_pf_mmvq(
        const int pf, const void * vx, const void * vgate, const int kbx_offset, const int blocks_per_row,
        const uint32_t stride_row_x, const int nrows, const int tid, const int nthreads) {
    if (!(pf & LOCALAI_EXPERT_PF_ROWS) || nrows <= 0) {
        return;
    }
    constexpr int bs = ggml_cuda_type_traits<type>::bs;
    const size_t off = size_t(kbx_offset)*bs;
    localai_expert_pf_rows((const char *) vx + off, blocks_per_row*bs, size_t(stride_row_x)*bs, nrows, tid, nthreads);
    if (vgate) {
        localai_expert_pf_rows((const char *) vgate + off, blocks_per_row*bs, size_t(stride_row_x)*bs, nrows, tid, nthreads);
    }
}
