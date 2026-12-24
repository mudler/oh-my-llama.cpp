#pragma once

#include "localai-mxfp4-gb10.h"

// Each lane takes four packed bytes, covering eight values. The GGML dot
// helper handles two such groups per lane, which would halve the parallelism.
template<int K, int Rows, int Warps>
static __global__ void localai_mxfp4_gb10(const block_mxfp4 * weights, const block_q8_1 * input,
                                         const int32_t * ids, float * dst, int input_stride) {
    constexpr int M = K == 768 ? 4096 : 768;
    constexpr int blocks = K/QK_MXFP4;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = blockIdx.x*Rows + threadIdx.z;
    const int slot = blockIdx.y;

    ggml_cuda_pdl_sync();
    const int id = ids[slot];
    if (id < 0 || id >= 512) {
        if (lane == 0 && warp == 0) {
            dst[slot*M + row] = 0.0f;
        }
        return;
    }
    const block_mxfp4 * w = weights + (id*M + row)*blocks;
    const block_q8_1 * a = input + (K == 768 ? 0 : size_t(slot)*input_stride);
    float sum = 0.0f;
#pragma unroll
    for (int j = warp*32 + lane; j < blocks*4; j += Warps*32) {
        const int b = j/4;
        const int i = j%4;
        const int2 v = get_int_from_table_16(get_int_b1(w[b].qs, i), kvalues_mxfp4);
        const int * q = (const int *) a[b].qs;
        const int dot = ggml_cuda_dp4a(v.y, q[i+4], ggml_cuda_dp4a(v.x, q[i], 0));
        const float scale = ggml_cuda_e8m0_to_fp32(w[b].e) * 0.5f * __low2float(a[b].ds);
        sum = fmaf(float(dot), scale, sum);
    }

    // Different reduction order from the generic MMVQ kernel.
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
    }
    __shared__ float partial[Rows][Warps];
    if (lane == 0) {
        partial[threadIdx.z][warp] = sum;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < Warps; ++i) {
            total += partial[threadIdx.z][i];
        }
        dst[slot*M + row] = total;
    }
}
