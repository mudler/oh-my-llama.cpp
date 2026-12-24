#pragma once

// Keep the tile numbers unchanged in both grids so that Stream-K partitions
// each dot product at exactly the same K offsets. Empty tiles are skipped by MMQ.
static __global__ void localai_mmq_partition(ggml_cuda_mm_id_tile_spec * wide,
                                            ggml_cuda_mm_id_tile_spec * narrow, int count, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const auto tile = wide[idx];
    if (tile.col_high - tile.col_low <= width) {
        narrow[idx] = tile;
        wide[idx].col_high = tile.col_low;
    } else {
        narrow[idx] = {};
    }
}

static void localai_mmq_group_tails(ggml_backend_cuda_context & ctx, const mmq_args & args,
                                    ggml_cuda_mm_id_tile_spec * tiles, int cc, size_t smpbo,
                                    ggml_prec prec, cudaStream_t stream) {
    constexpr int width = 24;
    const auto narrow = ggml_cuda_mmq_get_config(args.type_x, width, false, cc, prec);
    const auto wide = ggml_cuda_mmq_get_config(args.type_x, args.J_best, false, cc, prec);
    if (narrow.type != wide.type || narrow.I != wide.I || narrow.K_vram != wide.K_vram ||
        narrow.nthreads != wide.nthreads || narrow.occupancy != wide.occupancy ||
        narrow.stream_k != wide.stream_k || narrow.sram_layout != wide.sram_layout ||
        mmq_get_nbytes_shared(narrow, cc) > smpbo) {
        return;
    }
    const int count = args.ntj;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tails(ctx.pool(), count);
    localai_mmq_partition<<<(count + 255)/256, 256, 0, stream>>>(tiles, tails.get(), count, width);
    CUDA_CHECK(cudaGetLastError());
    mmq_args small = args;
    small.tile_spec = tails.get();
    small.J_best = width;
    ggml_cuda_mul_mat_q_switch_type(ctx, small, stream, prec);
}
