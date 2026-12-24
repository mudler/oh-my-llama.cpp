#pragma once

// LocalAI: launcher of the Thor geometry of the quantized mat-vec kernel. The switch and the shapes are in
// localai-mmvq-geom.cuh; this file needs the kernel of mmvq.cu, so only mmvq.cu includes it.

#include "localai-mmvq-geom.cuh"

template <ggml_type type, int c_ncols_dst, int c_nwarps>
static void localai_mmvq_geom_launch_one(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const int nchannels_dst, const int nsamples_dst, const int warp_size, cudaStream_t stream) {
    constexpr int rows_per_block = 4;
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst + (fusion.shared_up != nullptr), nsamples_dst);
    const dim3 block_dims(warp_size, c_nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, false, false, c_nwarps, rows_per_block>, launch_params,
                vx, vy, ids, fusion, dst, GGML_TYPE_F32, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }
    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, false, false, c_nwarps, rows_per_block>, launch_params,
        vx, vy, ids, fusion, dst, GGML_TYPE_F32, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

#define LOCALAI_MMVQ_GEOM_ARGS vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst, \
    channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, \
    stride_sample_dst, ids_stride, nchannels_dst, nsamples_dst, warp_size, stream

// Launches the kernel with the geometry above. Returns false (nothing launched) for any other shape or GPU.
template <ggml_type type>
static bool localai_mmvq_geom_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const int nchannels_dst, const int nsamples_dst, const int ncols_dst,
        const int device, const int warp_size, cudaStream_t stream) {
    if constexpr (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) {
        if (warp_size != 32 || !localai_mmvq_geom_enabled(device)) {
            return false;
        }
        const int nwarps = localai_mmvq_geom_nwarps(type, ids != nullptr, ncols_dst, nrows_x, ncols_x);
        if (nwarps == 0) {
            return false;
        }
        switch (ncols_dst) {
            case 1:
                if (nwarps == 1) { localai_mmvq_geom_launch_one<type, 1, 1>(LOCALAI_MMVQ_GEOM_ARGS); } else { localai_mmvq_geom_launch_one<type, 1, 2>(LOCALAI_MMVQ_GEOM_ARGS); }
                return true;
            case 2:
                if (nwarps == 1) { localai_mmvq_geom_launch_one<type, 2, 1>(LOCALAI_MMVQ_GEOM_ARGS); } else { localai_mmvq_geom_launch_one<type, 2, 2>(LOCALAI_MMVQ_GEOM_ARGS); }
                return true;
            case 3:
                if (nwarps == 1) { localai_mmvq_geom_launch_one<type, 3, 1>(LOCALAI_MMVQ_GEOM_ARGS); } else { localai_mmvq_geom_launch_one<type, 3, 2>(LOCALAI_MMVQ_GEOM_ARGS); }
                return true;
            default:
                return false;
        }
    } else {
        GGML_UNUSED_VARS(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio, stride_sample_x,
            stride_sample_y, stride_sample_dst, ids_stride, nchannels_dst, nsamples_dst, ncols_dst, device, warp_size, stream);
        return false;
    }
}
