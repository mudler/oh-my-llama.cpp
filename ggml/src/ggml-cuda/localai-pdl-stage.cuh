#pragma once

// LocalAI: PDL weight staging for the quantized mat-vec kernel (MMVQ).
//
// With programmatic dependent launch (PDL) a kernel can start while the kernel before it still runs, and it waits in
// ggml_cuda_pdl_sync() until that kernel is complete. Weights are never written by a kernel of the graph, so a block
// can start to read its weight rows before that wait: it prefetches them into L2, and the reads after the wait hit L2.
// The kernel also triggers the launch of the next kernel once it has read all of its inputs.
//
// Switch: LLAMA_LOCALAI_PDL_STAGE, read once. 0 = off (upstream code path), 1 (default) = on for src0 tensors in a
// weight buffer, 2 = on for any src0 (only for tests: test-backend-ops does not allocate its tensors as weights).
// Only compiled for NVIDIA Hopper and newer, where ggml uses PDL; other GPUs and HIP compile the upstream code.

#include "common.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"

#include <cstdlib>

// bit 0: src0 may be read before the grid dependency wait, bit 1: the same for the fused gate weights
#define LOCALAI_PDL_STAGE_X    1
#define LOCALAI_PDL_STAGE_GATE 2

static int localai_pdl_stage_mode() {
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_PDL_STAGE");
        return env ? atoi(env) : 1;
    }();
    return mode;
}

// Host: the most columns of dst (tokens of a step) of a matmul that still stages its weights. With more tokens in a
// step the matmul reads each weight row for several columns, so a prefetch of the row only adds requests: 8 streams
// of plain decoding on Jetson Thor lost 1.2% with it and 4 streams were unchanged (0153).
// LLAMA_LOCALAI_PDL_STAGE_MAX_COLS, read once: 4 by default, 0 = no limit.
static bool localai_pdl_stage_cols(const int64_t ncols_dst) {
    static const int max_cols = [] {
        const char * env = getenv("LLAMA_LOCALAI_PDL_STAGE_MAX_COLS");
        return env ? atoi(env) : 4;
    }();
    return max_cols <= 0 || ncols_dst <= max_cols;
}

// Host: whether the data of t can be read before the wait for the previous kernel.
// Only weights qualify: a kernel of the graph may still write any other buffer, for example a KV cache.
static bool localai_pdl_stage_tensor(const ggml_tensor * t) {
#if !defined(GGML_CUDA_USE_PDL)
    GGML_UNUSED(t);
    return false;
#endif // !defined(GGML_CUDA_USE_PDL)
    const int mode = localai_pdl_stage_mode();
    if (mode == 0 || t == nullptr || t->buffer == nullptr) {
        return false;
    }
    return mode >= 2 || ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// Device: prefetch nrows rows of row_bytes bytes each, stride_bytes apart, into L2. All threads of the block take part.
static __device__ __forceinline__ void localai_pdl_stage_rows(
        const char * p, const int row_bytes, const size_t stride_bytes, const int nrows) {
#if defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    constexpr int line = 128;
    // the lines that hold the row, also when the row does not start at a line boundary
    const int    lead          = int((uintptr_t) p % line);
    const int    lines_per_row = (lead + row_bytes + line - 1) / line;
    const int    nthreads      = blockDim.x*blockDim.y;
    const int    tid           = threadIdx.y*blockDim.x + threadIdx.x;
    const char * p0            = p - lead;
    for (int l = tid; l < nrows*lines_per_row; l += nthreads) {
        const int r = l / lines_per_row;
        const int c = l - r*lines_per_row;
        ggml_cuda_prefetch_l2(p0 + r*stride_bytes + c*line);
    }
#else
    GGML_UNUSED_VARS(p, row_bytes, stride_bytes, nrows);
#endif // defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// Device: the MMVQ block prefetches its rows of src0 (and of the fused gate) before the wait.
// Without ids the src0 channel and sample come from the block index, so no input of the previous kernel is read.
template <ggml_type type, int rows_per_block>
static __device__ __forceinline__ void localai_pdl_stage_mmvq(
        const int stage, const void * vx, const void * vgate, const int kbx_offset, const int blocks_per_row,
        const uint32_t stride_row_x, const int row0, const uint32_t nrows_dst) {
#if defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    constexpr int bs = ggml_cuda_type_traits<type>::bs;
    const int nrows = rows_per_block == 1 ? 1 : min(rows_per_block, int(nrows_dst) - row0);
    if (nrows <= 0) {
        return;
    }
    const size_t off = size_t(kbx_offset)*bs;
    if (stage & LOCALAI_PDL_STAGE_X) {
        localai_pdl_stage_rows((const char *) vx + off, blocks_per_row*bs, size_t(stride_row_x)*bs, nrows);
    }
    if ((stage & LOCALAI_PDL_STAGE_GATE) && vgate) {
        localai_pdl_stage_rows((const char *) vgate + off, blocks_per_row*bs, size_t(stride_row_x)*bs, nrows);
    }
#else
    GGML_UNUSED_VARS(stage, vx, vgate, kbx_offset, blocks_per_row, stride_row_x, row0, nrows_dst);
#endif // defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// Device: trigger the launch of the next kernel. Called by every thread after its last read of src1 and of anything
// the next kernel could write; the next kernel still waits for the completion of this one before it reads dst.
static __device__ __forceinline__ void localai_pdl_stage_trigger(const int stage) {
#if defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    if (stage & (LOCALAI_PDL_STAGE_X | LOCALAI_PDL_STAGE_GATE)) {
        ggml_cuda_pdl_lc();
    }
#else
    GGML_UNUSED(stage);
#endif // defined(GGML_CUDA_USE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}
