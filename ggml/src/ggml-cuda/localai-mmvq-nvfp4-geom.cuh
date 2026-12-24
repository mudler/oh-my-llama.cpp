#pragma once

// LocalAI: launch geometry of the quantized mat-vec kernel (MMVQ) for the NVFP4 experts of a decoding step.
//
// A NVFP4 block has 64 values and a thread reads 16 of them (QI 8, VDR 4), so two threads cover one block. The
// upstream table launches blocks of several warps (2 or 4, that is 32 or 64 blocks of the row per loop trip) for one
// token of an expert matmul, on one row or on as many rows as warps. A row of 2048 values has 32 blocks and a row
// of 512 values has 8, so in a 4 warp block half of the warps have no work, and in a row of 512 values only 16
// threads of the block work. The block then adds up its warps through shared memory for nothing.
//
// This geometry launches one warp on one row. The lane l of the warp reads, in loop trip n, the block l/2 + 16 n
// of the row, which is the block that the lane l of the warp n reads in the single trip of the upstream block. A
// lane therefore adds the same partial products in the same order as the upstream block adds its four warps
// ((w0 + w1) + w2) + w3, with the partial products of the idle warps equal to zero, and the final butterfly
// reduction is the same. The result is bit-identical to the upstream geometry. That holds only while the upstream
// block covers the row in one loop trip, so the row is limited to 2048 values (32 blocks, the width of the
// smallest upstream block of 2 warps).
//
//   MUL_MAT_ID, one token (the experts of a decoding step), F32 result, NVFP4, row length up to 2048 values.
//   Plain, gate/up/SwiGLU fused, with scales and biases: the fusion arguments go to the same kernel.
//
// Other shapes (more than one token, longer rows, other types) keep the upstream geometry.
//
// Switch: LLAMA_LOCALAI_NVFP4_MMVQ_GEOM, read once. Unset = on for NVIDIA GB10 (compute capability 12.1) and
// Jetson Thor (11.0), 0 = the upstream geometry, 1 = on for every NVIDIA GPU.
// Any other GPU, such as a discrete Blackwell card of compute capability 12.0 (RTX 5090), keeps the upstream geometry when
// the variable is unset: the test is cc == 12.1, or cc == 11.0 on a GPU that shares the memory of the CPU.

#include "common.cuh"
#include "localai-mmvq-geom-launch.cuh"

#include <cstdlib>

static bool localai_nvfp4_geom_enabled(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_NVFP4_MMVQ_GEOM");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    const auto & info = ggml_cuda_info().devices[device];
    if (info.cc == GGML_CUDA_CC_GB10) {
        return true;
    }
    // Jetson Thor: compute capability 11.0 and a GPU that shares the memory of the CPU, so a discrete card of the
    // same compute capability does not match.
    return info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

template <ggml_type type, int c_nwarps, int c_rows>
static void localai_nvfp4_geom_launch_one(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const int nchannels_dst, const int nsamples_dst, const int warp_size, cudaStream_t stream) {
    const dim3 block_nums((nrows_x + c_rows - 1) / c_rows, nchannels_dst + (fusion.shared_up != nullptr), nsamples_dst);
    const dim3 block_dims(warp_size, c_nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, true, false, false, c_nwarps, c_rows>, launch_params,
            vx, vy, ids, fusion, dst, GGML_TYPE_F32, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, false, false, false, c_nwarps, c_rows>, launch_params,
        vx, vy, ids, fusion, dst, GGML_TYPE_F32, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

// Launches the kernel with the geometry above. Returns false (nothing launched) for any other shape or GPU.
template <ggml_type type>
static bool localai_nvfp4_geom_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const int nchannels_dst, const int nsamples_dst, const int ncols_dst,
        const int device, const int warp_size, cudaStream_t stream) {
    if constexpr (type == GGML_TYPE_NVFP4) {
        if (ids == nullptr || ncols_dst != 1 || ncols_x > 2048 || warp_size != 32 || !localai_nvfp4_geom_enabled(device)) {
            return false;
        }
        localai_nvfp4_geom_launch_one<type, 1, 1>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
            stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, ids_stride, nchannels_dst, nsamples_dst, warp_size, stream);
        return true;
    } else {
        GGML_UNUSED_VARS(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, ids_stride, nchannels_dst, nsamples_dst, ncols_dst, device, warp_size, stream);
        return false;
    }
}
