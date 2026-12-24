#pragma once

#include "localai-ssm-conv-policy.cuh"
#include "unary.cuh"

namespace localai_ssm_conv {
#if defined(GGML_USE_HIP)
// LocalAI: 0113. Reuse 0109's state-only kernel with the gfx1151 tile.
constexpr int channels = 6144;
constexpr int tile     = 64;
#else
constexpr int channels = 8192;
constexpr int tile     = 16;
#endif
constexpr int threads  = 128;

// The caller also checks the d_conv=4 window, in-place state, strides,
// consumers of all skipped nodes and overlap with the output and store.
static inline bool eligible(int device, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * store) {
    const int64_t tokens = x->ne[1];
    const int64_t seqs   = x->ne[2];
#if defined(GGML_USE_HIP)
    return tokens >= 128 && tokens <= 2048 && seqs >= 1 && seqs <= 2 && x->ne[0] == channels && x->ne[3] == 1 &&
           x->nb[1] == channels*sizeof(float) &&
#else
    return tokens >= 512 && tokens <= 16384 && seqs >= 1 && seqs <= 4 && x->ne[0] == channels && x->ne[3] == 1 &&
           (x->nb[1] == channels*sizeof(float) || x->nb[1] == 12288*sizeof(float)) &&
#endif
           (seqs == 1 || x->nb[2] == x->nb[1]*tokens) && store->nb[1] == 3*channels*sizeof(float) &&
           ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 && (uintptr_t) w->data % 16 == 0 &&
           enabled(device);
}

// LocalAI: 0140. The same for the layout with rollback: the window is read from the history columns `cols` and the last
// n_dst columns are stored back in the history. They all come from x, so n_dst must not exceed the tokens.
static inline bool hist_enabled() {
    static const bool allow = [] {
        const char * s = std::getenv("LLAMA_LOCALAI_SSM_CONV_HIST");
        return !s || (std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0);
    }();
    return allow;
}

static inline bool eligible_hist(int device, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * hist, int64_t n_dst) {
    const int64_t tokens = x->ne[1];
    const int64_t seqs   = x->ne[2];
#if defined(GGML_USE_HIP)
    return tokens >= 128 && tokens <= 2048 && seqs >= 1 && seqs <= 2 && x->ne[0] == channels && x->ne[3] == 1 &&
           x->nb[1] == channels*sizeof(float) &&
#else
    return tokens >= 512 && tokens <= 16384 && seqs >= 1 && seqs <= 4 && x->ne[0] == channels && x->ne[3] == 1 &&
           (x->nb[1] == channels*sizeof(float) || x->nb[1] == 12288*sizeof(float)) &&
#endif
           hist_enabled() && n_dst >= 1 && n_dst <= tokens && hist->ne[0] == channels &&
           ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 && (uintptr_t) w->data % 16 == 0 &&
           enabled(device);
}

#if !defined(GGML_USE_MUSA)
// One thread owns a channel for one tile. Tile zero alone reads
// and updates its three state entries. Later tiles read their three
// preceding columns from x, so no tile can race with the state update.
static __global__ void prefill(const float * __restrict__ x, const float * __restrict__ w, float * state,
                               float * __restrict__ y, int tokens, int stride) {
    const int c     = blockIdx.y*threads + threadIdx.x;
    const int seq   = blockIdx.x;
    const int start = blockIdx.z*tile;
    const int sc    = (seq*channels + c)*3;

    const float * p   = x + seq*stride*tokens + c;
    float *       out = y + seq*channels*tokens + c;
    const float4 taps = reinterpret_cast<const float4 *>(w)[c];

    float a = start ? p[(start - 3)*stride] : state[sc];
    float b = start ? p[(start - 2)*stride] : state[sc + 1];
    float d = start ? p[(start - 1)*stride] : state[sc + 2];
#pragma unroll 4
    for (int i = start; i < min(start + tile, tokens); ++i) {
        const float e = p[i*stride];
        // Match ssm_conv_long_token_f32, including the zero bias.
        float sum = 0.0f;
        sum += a*taps.x;
        sum += b*taps.y;
        sum += d*taps.z;
        sum += e*taps.w;
        sum += 0.0f;
        out[i*channels] = ggml_cuda_op_silu_single(sum);
        a = b;
        b = d;
        d = e;
    }
    if (start == 0) {
        state[sc]     = p[(tokens - 3)*stride];
        state[sc + 1] = p[(tokens - 2)*stride];
        state[sc + 2] = p[(tokens - 1)*stride];
    }
}

// The arithmetic of prefill(). The window of tile zero is read from the history, which is then updated in place by the
// same thread, so no other thread reads what it writes: later tiles read x.
static __global__ void prefill_hist(const float * __restrict__ x, const float * __restrict__ w, float * hist,
                                    const int32_t * __restrict__ cols, float * __restrict__ y, int tokens,
                                    int64_t x_st, int64_t x_ss, int64_t cols_ss, int64_t hist_sj, int64_t hist_ss,
                                    int n_dst) {
    const int c     = blockIdx.y*threads + threadIdx.x;
    const int seq   = blockIdx.x;
    const int start = blockIdx.z*tile;

    const float * p   = x + seq*x_ss + c;
    float *       h   = hist + seq*hist_ss + c;
    float *       out = y + (int64_t) seq*channels*tokens + c;
    const float4 taps = reinterpret_cast<const float4 *>(w)[c];

    float a = start ? p[(start - 3)*x_st] : h[cols[seq*cols_ss]*hist_sj];
    float b = start ? p[(start - 2)*x_st] : h[cols[seq*cols_ss + 1]*hist_sj];
    float d = start ? p[(start - 1)*x_st] : h[cols[seq*cols_ss + 2]*hist_sj];
#pragma unroll 4
    for (int i = start; i < min(start + tile, tokens); ++i) {
        const float e = p[i*x_st];
        float sum = 0.0f;
        sum += a*taps.x;
        sum += b*taps.y;
        sum += d*taps.z;
        sum += e*taps.w;
        sum += 0.0f;
        out[i*channels] = ggml_cuda_op_silu_single(sum);
        a = b;
        b = d;
        d = e;
    }
    if (start == 0) {
        for (int k = 0; k < n_dst; ++k) {
            h[k*hist_sj] = p[(tokens - n_dst + k)*x_st];
        }
    }
}
#endif

static inline void launch_hist(cudaStream_t stream, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * hist,
                               const ggml_tensor * cols, ggml_tensor * silu, int64_t n_dst) {
#if !defined(GGML_USE_MUSA)
    const int tokens = x->ne[1];
    const dim3 blocks(x->ne[2], channels/threads, (tokens + tile - 1)/tile);
    prefill_hist<<<blocks, threads, 0, stream>>>((const float *) x->data, (const float *) w->data, (float *) hist->data,
                                                 (const int32_t *) cols->data, (float *) silu->data, tokens,
                                                 x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), cols->nb[1]/sizeof(int32_t),
                                                 hist->nb[1]/sizeof(float), hist->nb[2]/sizeof(float), (int) n_dst);
#else
    GGML_UNUSED_VARS(stream, x, w, hist, cols, silu, n_dst);
#endif
}

static inline void launch(cudaStream_t stream, const ggml_tensor * x, const ggml_tensor * w,
                          const ggml_tensor * store, ggml_tensor * silu) {
#if !defined(GGML_USE_MUSA)
    const int tokens = x->ne[1];
    const dim3 blocks(x->ne[2], channels/threads, (tokens + tile - 1)/tile);
    prefill<<<blocks, threads, 0, stream>>>((const float *) x->data, (const float *) w->data, (float *) store->data,
                                           (float *) silu->data, tokens, x->nb[1]/sizeof(float));
#else
    GGML_UNUSED_VARS(stream, x, w, store, silu);
#endif
}
} // namespace localai_ssm_conv
