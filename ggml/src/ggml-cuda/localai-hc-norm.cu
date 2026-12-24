#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize.cuh"
#include "localai-hc-norm.cuh"

#include "fwht.cuh"
#include "mmf.cuh"
#include "mmq-few.cuh"
#include "mmq.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <cstdio>

// is the stream being captured into a graph (the HIP runtime names these types differently, and the vendor header does not map them)
static bool localai_hc_stream_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
    return capture != hipStreamCaptureStatusNone;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED(stream);
    return true; // the fusions are not built for MUSA
#else
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    return capture != cudaStreamCaptureStatusNone;
#endif
}

// The kernels below repeat the arithmetic of rms_norm_f32 (norm.cu, the float4 path with a block of one row), of
// the MUL that follows it, of quantize_mmq_q8_1 (quantize.cu, layout D4) and of dsv4_hc_pre<gated> (dsv4-hc.cu),
// expression by expression, so that a fused node gives the same bits as the nodes it replaces. Keep them equal.

// one block per (stream, token): the row of the RMS_NORM, then its q8_1 blocks. The block size and the number of
// float4 per thread are the ones rms_norm_f32_dispatch picks for the same row length.
template <int block_size, int vpt>
static __global__ void localai_hc_norm_quantize(
        const float * x, const float * w, block_q8_1_mmq * y, float * scales,
        const int ncols, const int64_t n_tokens, const float eps) {
    ggml_cuda_pdl_lc();
    const int hc    = gridDim.x;
    const int row   = blockIdx.x;
    const int token = blockIdx.y;
    const int tid   = threadIdx.x;

    __shared__ float s_sum[32];

    ggml_cuda_pdl_sync();

    const float4 * xc4    = (const float4 *) (x + ((int64_t) token*hc + row)*ncols);
    const float4 * w4     = (const float4 *) (w + (int64_t) row*ncols);
    const int      ncols4 = ncols / 4;

    float4 xs[vpt];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            xs[k] = xc4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    if (tid == 0) {
        scales[row + (int64_t) hc*token] = scale;
    }

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int  i     = tid + k*block_size;
        const bool valid = i < ncols4;

        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
        }

        // quantize_mmq_q8_1, MMQ_Q8_1_DS_LAYOUT_D4: 32 values per scale, 8 threads of 4 values
        float amax = fabsf(r.x);
        amax = fmaxf(amax, fabsf(r.y));
        amax = fmaxf(amax, fabsf(r.z));
        amax = fmaxf(amax, fabsf(r.w));
#pragma unroll
        for (int offset = 32/8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
        }

        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = roundf(r.x*d_inv);
        q.y = roundf(r.y*d_inv);
        q.z = roundf(r.z*d_inv);
        q.w = roundf(r.w*d_inv);
        const float d = 1.0f / d_inv;

        if (valid) {
            const int64_t i0  = (int64_t) row*ncols + 4*i; // column in the [hc*ncols] row of the matmul
            const int64_t ib  = (i0 / QK8_1_MMQ)*n_tokens + token;
            const int     iqs = i0 % QK8_1_MMQ;

            ((char4 *) y[ib].qs)[iqs/4] = q;
            if (iqs % 32 == 0) {
                y[ib].d4[iqs/32] = d;
            }
        }
    }
}

// dsv4_hc_pre<gated = true, float> with the stream read as scale*x*w instead of from memory
static __global__ void localai_hc_norm_pre(
        const float * x, const float * w, const float * scales, const float * gate, float * dst,
        const int64_t n_embd, const int64_t hc, const int64_t n_tokens,
        const int64_t sg0, const int64_t sg1, const int64_t sg2,
        const int64_t sd0, const int64_t sd1, const float scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        float xv = scales[ih + hc*it] * x[(it*hc + ih)*n_embd + i0];
        xv *= w[ih*n_embd + i0];
        const float wv = 1.0f / (1.0f + expf(-gate[i0*sg0 + ih*sg1 + it*sg2]));
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <int block_size, int vpt>
static void localai_hc_norm_quantize_launch(const ggml_cuda_hc_norm_state & st, void * q8, cudaStream_t stream) {
    const ggml_tensor * x = st.x;
    const dim3 grid((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(block_size, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(localai_hc_norm_quantize<block_size, vpt>, launch_params,
        (const float *) x->data, (const float *) st.w->data, (block_q8_1_mmq *) q8, (float *) st.mul->data,
        (int) x->ne[0], x->ne[2], st.eps);
}

void ggml_cuda_hc_norm_quantize(ggml_backend_cuda_context & ctx, void * q8, cudaStream_t stream) {
    const ggml_cuda_hc_norm_state & st = ctx.hc_norm;
    GGML_ASSERT(st.pending && !st.done_q);

    // the choice of rms_norm_f32_dispatch for a vectorised row
    const int n4 = (int) (st.x->ne[0] / 4);
    if (n4 <= 32) {
        localai_hc_norm_quantize_launch<32, 1>(st, q8, stream);
    } else if (n4 <= 128) {
        localai_hc_norm_quantize_launch<128, 1>(st, q8, stream);
    } else if (n4 <= 256) {
        localai_hc_norm_quantize_launch<256, 1>(st, q8, stream);
    } else if (n4 <= 512) {
        localai_hc_norm_quantize_launch<512, 1>(st, q8, stream);
    } else if (n4 <= 1024) {
        localai_hc_norm_quantize_launch<1024, 1>(st, q8, stream);
    } else {
        GGML_ASSERT(n4 <= 4096);
        localai_hc_norm_quantize_launch<1024, 4>(st, q8, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

// LocalAI 0116: the hc_post that feeds the norm. The stream row is formed as dsv4_hc_post<has_comb = false, gated>
// does it (x*p + residual, in that order), written to dst for the DSV4_HC_PRE and the next hc_post, and the row
// then goes through the norm and the q8_1 quantiser above from registers, instead of being read back from memory.
template <int block_size, int vpt>
static __global__ void localai_hc_post_norm_quantize(
        const float * blk, const float * res, const float * raw, const float * w, float * dst, block_q8_1_mmq * y, float * scales,
        const int ncols, const int64_t n_tokens, const float eps,
        const int64_t sb1, const int64_t sp0, const int64_t sp1, const float gate_in, const float gate_out) {
    ggml_cuda_pdl_lc();
    const int hc    = gridDim.x;
    const int row   = blockIdx.x;
    const int token = blockIdx.y;
    const int tid   = threadIdx.x;

    __shared__ float s_sum[32];

    ggml_cuda_pdl_sync();

    const int64_t base = ((int64_t) token*hc + row)*ncols;
    const float4 * b4      = (const float4 *) (blk + token*sb1);
    const float4 * r4      = (const float4 *) (res + base);
    float4 *       d4      = (float4 *) (dst + base);
    const float4 * w4      = (const float4 *) (w + (int64_t) row*ncols);
    const int      ncols4  = ncols / 4;

    // dsv4_hc_post: p = gate_scale_out*sigmoid(gate_scale_in*post)
    float p = raw[row*sp0 + token*sp1];
    p = gate_out * (1.0f / (1.0f + expf(-(gate_in * p))));

    float4 xs[vpt];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 bv = b4[i];
            const float4 rv = r4[i];
            float sx = bv.x * p; sx += rv.x;
            float sy = bv.y * p; sy += rv.y;
            float sz = bv.z * p; sz += rv.z;
            float sw = bv.w * p; sw += rv.w;
            xs[k] = make_float4(sx, sy, sz, sw);
            d4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    if (tid == 0) {
        scales[row + (int64_t) hc*token] = scale;
    }

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int  i     = tid + k*block_size;
        const bool valid = i < ncols4;

        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
        }

        float amax = fabsf(r.x);
        amax = fmaxf(amax, fabsf(r.y));
        amax = fmaxf(amax, fabsf(r.z));
        amax = fmaxf(amax, fabsf(r.w));
#pragma unroll
        for (int offset = 32/8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
        }

        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = roundf(r.x*d_inv);
        q.y = roundf(r.y*d_inv);
        q.z = roundf(r.z*d_inv);
        q.w = roundf(r.w*d_inv);
        const float d = 1.0f / d_inv;

        if (valid) {
            const int64_t i0  = (int64_t) row*ncols + 4*i;
            const int64_t ib  = (i0 / QK8_1_MMQ)*n_tokens + token;
            const int     iqs = i0 % QK8_1_MMQ;

            ((char4 *) y[ib].qs)[iqs/4] = q;
            if (iqs % 32 == 0) {
                y[ib].d4[iqs/32] = d;
            }
        }
    }
}

template <int block_size, int vpt>
static void localai_hc_post_norm_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * post, const ggml_tensor * raw,
        const ggml_tensor * w, float eps, float gate_in, float gate_out) {
    const ggml_tensor * blk = post->src[0];
    const ggml_tensor * res = post->src[1];
    const dim3 grid((unsigned) res->ne[1], (unsigned) res->ne[2], 1);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(localai_hc_post_norm_quantize<block_size, vpt>, launch_params,
        (const float *) blk->data, (const float *) res->data, (const float *) raw->data, (const float *) w->data,
        (float *) post->data, (block_q8_1_mmq *) ctx.hc_post_q8, ctx.hc_post_scales,
        (int) res->ne[0], res->ne[2], eps,
        (int64_t) (blk->nb[1] / sizeof(float)), (int64_t) (raw->nb[0] / sizeof(float)), (int64_t) (raw->nb[1] / sizeof(float)),
        gate_in, gate_out);
}

// LocalAI 0117: the gate of a mix and its DSV4_HC_PRE in one kernel. The gate is MUL_MAT(w_up, silu(lo)) with w_up Q8_0 of 256
// columns: one MMQ iteration, so each output is the sum over its 8 blocks of 32, in order, of (int dot * d_w) * d_y, as in
// ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma. Integer dot products are exact, so dp4a gives the same value as the MMA of the matmul.
// The gate never goes to memory: the sigmoid, the stream (scale*x*w, as in localai_hc_norm_pre) and the sum over the streams follow.
// One block: 32 values of the row and 32 tokens, 4 streams; a thread: one value, 4 tokens.
static constexpr int HCG_TI = 32;
static constexpr int HCG_TT = 32;
static constexpr int HCG_K  = 256;
static constexpr int HCG_WS = HCG_K/4 + 1;

static __global__ void __launch_bounds__(256) localai_hc_gate_pre(
        const float * x, const float * w, const float * scales, const char * wq, const int64_t wq_nb1,
        const block_q8_1_mmq * y, float * dst,
        const int n_embd, const int64_t n_tokens, const int64_t sd0, const int64_t sd1, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int hc = 4;
    __shared__ int   s_w[hc*HCG_TI*HCG_WS];
    __shared__ float s_wd[hc*HCG_TI*9];
    __shared__ int   s_a[HCG_TT*(HCG_K/4)];
    __shared__ float s_ad[HCG_TT*8];

    const int     tid    = threadIdx.x;
    const int     i0base = blockIdx.y*HCG_TI;
    const int64_t t0     = (int64_t) blockIdx.x*HCG_TT;

    ggml_cuda_pdl_sync();

    // the weight rows h*n_embd + i0base + l of the 4 streams, 8 blocks of Q8_0 (2 byte scale, 32 values) each
    for (int p = tid; p < hc*HCG_TI*8; p += 256) {
        const int row = p >> 3;
        const int b   = p & 7;
        const int h   = row / HCG_TI;
        const int l   = row % HCG_TI;
        const char * src = wq + (int64_t) (h*n_embd + i0base + l)*wq_nb1 + b*34;
        s_wd[row*9 + b] = __half2float(*(const half *) src);
        const unsigned short * q = (const unsigned short *) (src + 2);
        int * d = &s_w[row*HCG_WS + b*8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            d[k] = (int) q[2*k] | ((int) q[2*k + 1] << 16);
        }
    }
    // the quantised input: block kb of token t is y[kb*n_tokens + t]
    for (int p = tid; p < HCG_TT*2*32; p += 256) {
        const int j  = p & 31;
        const int kb = (p >> 5) & 1;
        const int tk = p >> 6;
        const int64_t t = t0 + tk;
        s_a[tk*(HCG_K/4) + kb*32 + j] = t < n_tokens ? ((const int *) y[kb*n_tokens + t].qs)[j] : 0;
    }
    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        const int64_t t = t0 + tk;
        s_ad[tk*8 + b] = t < n_tokens ? y[(b >> 2)*n_tokens + t].d4[b & 3] : 0.0f;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int wp   = tid >> 5;

    float sum[4][hc];
#pragma unroll
    for (int tg = 0; tg < 4; ++tg) {
#pragma unroll
        for (int h = 0; h < hc; ++h) {
            sum[tg][h] = 0.0f;
        }
    }

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        int acc[4][hc];
#pragma unroll
        for (int tg = 0; tg < 4; ++tg) {
#pragma unroll
            for (int h = 0; h < hc; ++h) {
                acc[tg][h] = 0;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int wv[hc];
#pragma unroll
            for (int h = 0; h < hc; ++h) {
                wv[h] = s_w[(h*HCG_TI + lane)*HCG_WS + b*8 + kk];
            }
#pragma unroll
            for (int tg = 0; tg < 4; ++tg) {
                const int a = s_a[(wp*4 + tg)*(HCG_K/4) + b*8 + kk];
#pragma unroll
                for (int h = 0; h < hc; ++h) {
                    acc[tg][h] = ggml_cuda_dp4a(wv[h], a, acc[tg][h]);
                }
            }
        }
        float dA[hc];
#pragma unroll
        for (int h = 0; h < hc; ++h) {
            dA[h] = s_wd[(h*HCG_TI + lane)*9 + b];
        }
#pragma unroll
        for (int tg = 0; tg < 4; ++tg) {
            const float dB = s_ad[(wp*4 + tg)*8 + b];
#pragma unroll
            for (int h = 0; h < hc; ++h) {
                sum[tg][h] += acc[tg][h]*dA[h]*dB;
            }
        }
    }

    const int i0 = i0base + lane;
#pragma unroll
    for (int tg = 0; tg < 4; ++tg) {
        const int64_t it = t0 + wp*4 + tg;
        if (it >= n_tokens) {
            continue;
        }
        // localai_hc_norm_pre
        float s = 0.0f;
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            float xv = scales[ih + hc*it] * x[(it*hc + ih)*n_embd + i0];
            xv *= w[ih*n_embd + i0];
            const float wv = 1.0f / (1.0f + expf(-sum[tg][ih]));
            s += xv * wv;
        }
        dst[i0*sd0 + it*sd1] = scale * s;
    }
}

// does the node at i start a norm that this patch can fuse, and where are its two users
static bool localai_hc_norm_match(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i,
        const bool alloced, int & mm_idx, int & pre_idx) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i); GGML_UNUSED(alloced); GGML_UNUSED(mm_idx); GGML_UNUSED(pre_idx);
    return false;
#else
    const int n = cgraph->n_nodes;
    if (!localai_hc_norm_enabled(ctx->device) || i + 1 >= n) {
        return false;
    }

    const ggml_tensor * rms = cgraph->nodes[i];
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != rms || !mul->src[1]) {
        return false;
    }

    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[1];

    const int64_t ncols = rms->ne[0];
    const int64_t hc    = rms->ne[1];
    const int64_t T     = rms->ne[2];

    // prompt processing only: below 32 tokens the matmul does not go to MMQ
    if (rms->ne[3] != 1 || T < 32 || T > UINT16_MAX || hc < 2) {
        return false;
    }
    // whole q8_1 blocks of 128 values, no padding of the matmul row, the float4 path of the norm
    if (ncols % 128 != 0 || ncols/4 > 4096 || (hc*ncols) % MATRIX_ROW_PADDING != 0) {
        return false;
    }
    // Widths whose float4 count fills the block of the norm (128, 256, 512 or 1024) or is a multiple of 512 above 1024
    // gave the same bits as the unfused nodes in the op tests; a row that leaves part of the single block idle (for
    // example n_embd 1152 or 1536) did not, so the unfused nodes run for it.
    {
        const int64_t n4 = ncols/4;
        if (!(n4 == 128 || n4 == 256 || n4 == 512 || n4 == 1024 || (n4 > 1024 && n4 % 512 == 0))) {
            return false;
        }
    }
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_are_same_shape(x, rms) || !ggml_are_same_shape(mul, rms) ||
            w->ne[0] != ncols || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if ((rms->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    // the unfused kernel takes the vector path only for aligned data; the scalar path sums in another order
    if (alloced && (!ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(w, 16) ||
            (reinterpret_cast<uintptr_t>(mul->data) % 16) != 0)) {
        return false;
    }

    // the users of the norm output: views of it, one MUL_MAT (src1) and one DSV4_HC_PRE (src0), nothing else
    const ggml_tensor * alias[8];
    int                 alias_idx[8];
    int                 alias_uses[8];
    int                 n_alias = 1;
    alias[0] = mul; alias_idx[0] = i + 1; alias_uses[0] = 0;

    int mm  = -1;
    int pre = -1;
    const int last = std::min(n, i + 2 + 48);
    for (int j = i + 2; j < last; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            int a = -1;
            for (int k = 0; k < n_alias; ++k) {
                if (node->src[s] == alias[k]) {
                    a = k;
                    break;
                }
            }
            if (a < 0) {
                continue;
            }
            alias_uses[a]++;
            if (node->op == GGML_OP_RESHAPE && s == 0 && n_alias < 8 && ggml_is_contiguous(node) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                alias[n_alias] = node; alias_idx[n_alias] = j; alias_uses[n_alias] = 0; n_alias++;
            } else if (node->op == GGML_OP_MUL_MAT && s == 1 && mm < 0) {
                mm = j;
            } else if (node->op == GGML_OP_DSV4_HC_PRE && s == 0 && pre < 0) {
                pre = j;
            } else {
                return false;
            }
        }
    }
    if (mm < 0 || pre < mm) {
        return false;
    }
    for (int k = 0; k < n_alias; ++k) {
        if (ggml_node_get_use_count(cgraph, alias_idx[k]) != alias_uses[k]) {
            return false;
        }
    }

    // the matmul: Q8_0-like weight (layout D4), F32 src1 of one column per token, and the MMQ path of ggml_cuda_mul_mat
    const ggml_tensor * mmn  = cgraph->nodes[mm];
    const ggml_tensor * src0 = mmn->src[0];
    const ggml_tensor * src1 = mmn->src[1];
    if (src1->type != GGML_TYPE_F32 || mmn->type != GGML_TYPE_F32 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[0] != hc*ncols || src1->ne[1] != T || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            ggml_get_src_scale(mmn, 0) != nullptr || !ggml_is_quantized(src0->type) ||
            mmq_get_q8_1_ds_layout(src0->type, ggml_cuda_info().devices[ctx->device].cc) != MMQ_Q8_1_DS_LAYOUT_D4) {
        return false;
    }
    // a temporary weight would need its padding cleared, as ggml_cuda_mul_mat_q does; leave it to the unfused path
    if (alloced && src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    // a weight that a backend splits across devices keeps its own data layout in `extra`; the kernels read plain rows
    if (src0->extra != nullptr) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    if (!localai_hc_norm_supported(cc) || ggml_cuda_op_mul_mat_use_fwht(mmn) ||
            ggml_cuda_should_use_mmq_few(src0, src1, nullptr, mmn, cc) ||
            ggml_cuda_should_use_mmvf(src0, src1->type, mmn->type, cc, warp_size, T, false) ||
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, T, false) ||
            ggml_cuda_should_use_mmvq(src0->type, cc, T) ||
            !ggml_cuda_should_use_mmq(src0->type, cc, T, 0) ||
            ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(mmn, 1), cc) == GGML_PREC_Q4) {
        return false;
    }

    // the hc_pre: gated, F32, same stream shape
    const ggml_tensor * pn   = cgraph->nodes[pre];
    const ggml_tensor * gate = pn->src[1];
    if (pn->type != GGML_TYPE_F32 || !gate || gate->type != GGML_TYPE_F32 || ggml_get_op_params_i32(pn, 1) == 0 ||
            pn->src[0]->ne[0] != ncols || pn->src[0]->ne[1] != hc || pn->src[0]->ne[2] != T || pn->src[0]->ne[3] != 1 ||
            !ggml_are_same_shape(gate, pn->src[0]) || pn->ne[0] != ncols || pn->ne[1] != T || pn->ne[2] != 1) {
        return false;
    }

    mm_idx  = mm;
    pre_idx = pre;
    return true;
#endif
}

// LocalAI 0117: after localai_hc_norm_match took the matmul `mm` and the DSV4_HC_PRE `pre`: is the gate of the pre the output of
// a plain MUL_MAT of the MMQ path with a Q8_0 weight of 256 columns, read by nothing else? Returns its node index, or -1.
static int localai_hc_gate_match(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int mm, const int pre) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(mm); GGML_UNUSED(pre);
    return -1;
#else
    if (!localai_hc_gate_enabled(ctx->device)) {
        return -1;
    }
    const ggml_tensor * pn   = cgraph->nodes[pre];
    const ggml_tensor * gate = pn->src[1];
    const int64_t ncols = pn->src[0]->ne[0];
    const int64_t hc    = pn->src[0]->ne[1];
    const int64_t T     = pn->src[0]->ne[2];
    if (hc != 4 || ncols % HCG_TI != 0 || T > UINT16_MAX*32) {
        return -1;
    }

    // the gate is the matmul itself or a reshape of it, each read once
    int g_idx = -1;
    int r_idx = -1;
    for (int j = mm + 1; j < pre; ++j) {
        if (cgraph->nodes[j] == gate) {
            g_idx = j;
        }
    }
    if (g_idx < 0) {
        return -1;
    }
    int mm_idx = g_idx;
    if (gate->op == GGML_OP_RESHAPE) {
        r_idx = g_idx;
        const ggml_tensor * m = gate->src[0];
        mm_idx = -1;
        for (int j = mm + 1; j < r_idx; ++j) {
            if (cgraph->nodes[j] == m) {
                mm_idx = j;
            }
        }
        if (mm_idx < 0 || ggml_node_get_use_count(cgraph, r_idx) != 1 || (gate->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }
    const ggml_tensor * g = cgraph->nodes[mm_idx];
    if (g->op != GGML_OP_MUL_MAT || ggml_node_get_use_count(cgraph, mm_idx) != 1 || (g->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const ggml_tensor * src0 = g->src[0];
    const ggml_tensor * src1 = g->src[1];
    if (src0->type != GGML_TYPE_Q8_0 || src0->ne[0] != HCG_K || src0->ne[1] != hc*ncols || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src0->nb[1] != (size_t) (HCG_K/32)*sizeof(block_q8_0) || !src0->data ||
            src1->type != GGML_TYPE_F32 || src1->ne[0] != HCG_K || src1->ne[1] != T || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src1) || g->type != GGML_TYPE_F32 || g->ne[0] != hc*ncols || g->ne[1] != T ||
            ggml_get_src_scale(g, 0) != nullptr || reinterpret_cast<uintptr_t>(src0->data) % 2 != 0) {
        return -1;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return -1;
    }
    if (src0->extra != nullptr) {
        return -1;
    }
    // the matmul must take the MMQ path of ggml_cuda_mul_mat, as the first one did
    const int cc        = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    if (!localai_hc_norm_supported(cc) || ggml_cuda_op_mul_mat_use_fwht(g) ||
            ggml_cuda_should_use_mmq_few(src0, src1, nullptr, g, cc) ||
            ggml_cuda_should_use_mmvf(src0, src1->type, g->type, cc, warp_size, T, false) ||
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, T, false) ||
            ggml_cuda_should_use_mmvq(src0->type, cc, T) ||
            !ggml_cuda_should_use_mmq(src0->type, cc, T, 0) ||
            ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(g, 1), cc) == GGML_PREC_Q4 ||
            mmq_get_q8_1_ds_layout(src0->type, ggml_cuda_info().devices[ctx->device].cc) != MMQ_Q8_1_DS_LAYOUT_D4) {
        return -1;
    }
    return mm_idx;
#endif
}

// room for the quantised gate input of T tokens, 4 blocks of 128 per token (the 256 columns, padded to 512 as the matmul does)
static bool localai_hc_gate_reserve(ggml_backend_cuda_context * ctx, const int64_t T) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(T);
    return false;
#else
    cudaStream_t stream = ctx->stream();
    // a captured graph would keep the pointer of a buffer that a later, larger prompt frees: never fuse while capturing
    if (localai_hc_stream_capturing(stream)) {
        return false;
    }
    const size_t bytes = (size_t) 4 * T * sizeof(block_q8_1_mmq) + (1u << 20);
    if (ctx->hc_gate_q8_size >= bytes) {
        return true;
    }
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(ctx->hc_gate_q8));
    ctx->hc_gate_q8 = nullptr;
    CUDA_CHECK(cudaMalloc(&ctx->hc_gate_q8, bytes));
    ctx->hc_gate_q8_size = bytes;
    return true;
#endif
}

static void localai_hc_gate_record(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int mm, const int pre, ggml_cuda_hc_norm_state & st) {
    st.gate_mm = nullptr;
    st.gate_w  = nullptr;
    st.gate_q  = false;
    const int g = localai_hc_gate_match(ctx, cgraph, mm, pre);
    if (g >= 0 && localai_hc_gate_reserve(ctx, cgraph->nodes[pre]->src[0]->ne[2])) {
        st.gate_mm = cgraph->nodes[g];
        st.gate_w  = cgraph->nodes[g]->src[0];
    }
}

int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->hc_norm.pending) {
        return 0;
    }
    int mm = -1;
    int pre = -1;
    if (!localai_hc_norm_match(cuda_ctx, cgraph, i, /*alloced =*/ true, mm, pre)) {
        return 0;
    }

    const ggml_tensor * rms = cgraph->nodes[i];
    ggml_cuda_hc_norm_state & st = cuda_ctx->hc_norm;
    st.pending = true;
    st.done_q  = false;
    st.mul     = cgraph->nodes[i + 1];
    st.x       = rms->src[0];
    st.w       = st.mul->src[1];
    st.eps     = ggml_get_op_params_f32(rms, 0);
    localai_hc_gate_record(cuda_ctx, cgraph, mm, pre, st);
    return 1;
}

void ggml_cuda_hc_norm_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        ggml_backend_graph_optimize_params * params) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return;
    }
    int mm = -1;
    int pre = -1;
    // before the allocation, so the checks of the data pointers are left to the evaluation
    if (localai_hc_norm_match(cuda_ctx, cgraph, i, /*alloced =*/ false, mm, pre)) {
        // x is read again by the hc_pre, which no longer reads the norm output
        params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[pre]);
    }
}

// LocalAI 0116: at the DSV4_HC_POST node `post_idx`, followed by the RMS_NORM and MUL of the next mix that the 0097 match
// takes: run the hc_post and the norm and quantise in one kernel. Returns the number of nodes after post_idx that were
// consumed (the RMS_NORM and the MUL), 0 for none; the hc_post has run only when the result is not 0.
int ggml_cuda_try_fuse_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int post_idx,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(cuda_ctx); GGML_UNUSED(cgraph); GGML_UNUSED(post_idx); GGML_UNUSED(gate_scale_in); GGML_UNUSED(gate_scale_out);
    return 0;
#else
    if (!localai_hc_post_enabled(cuda_ctx->device) || cuda_ctx->hc_norm.pending || post_idx + 2 >= cgraph->n_nodes || !gate_scale_out) {
        return 0;
    }
    const ggml_tensor * post = cgraph->nodes[post_idx];
    const ggml_tensor * rms  = cgraph->nodes[post_idx + 1];
    if (post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || rms->src[0] != post || post->src[3] != nullptr) {
        return 0;
    }

    int mm  = -1;
    int pre = -1;
    if (!localai_hc_norm_match(cuda_ctx, cgraph, post_idx + 1, /*alloced =*/ true, mm, pre)) {
        return 0;
    }

    const ggml_tensor * blk = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * raw = gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0];
    const ggml_tensor * mul = cgraph->nodes[post_idx + 2];
    const ggml_tensor * w   = mul->src[1];

    const int64_t ncols = res->ne[0];
    const int64_t hc    = res->ne[1];
    const int64_t T     = res->ne[2];

    // the plain case of the unfused kernel: contiguous F32 rows of 16 byte aligned float4, a stream and its output of one shape
    if (post->type != GGML_TYPE_F32 || blk->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || raw->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(post) || !ggml_is_contiguous(res) || !ggml_are_same_shape(post, res) ||
            blk->nb[0] != sizeof(float) || blk->ne[0] != ncols || blk->ne[1] != T || blk->ne[2] != 1 || blk->nb[1] % 16 != 0 ||
            raw->ne[0] != hc || raw->ne[1] != T || raw->ne[2] != 1) {
        return 0;
    }
    for (const ggml_tensor * t : { blk, res, post }) {
        if (reinterpret_cast<uintptr_t>(t->data) % 16 != 0) {
            return 0;
        }
    }
    cudaStream_t stream = cuda_ctx->stream();
    if (localai_hc_stream_capturing(stream)) {
        return 0;
    }

    const size_t q8_bytes     = (size_t) (hc*ncols/QK8_1_MMQ) * T * sizeof(block_q8_1_mmq) + (1u << 20); // the tile padding of the matmul
    const size_t scales_bytes = (size_t) hc * T * sizeof(float);
    if (cuda_ctx->hc_post_q8_size < q8_bytes || cuda_ctx->hc_post_scales_size < scales_bytes) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (cuda_ctx->hc_post_q8_size < q8_bytes) {
            CUDA_CHECK(cudaFree(cuda_ctx->hc_post_q8));
            cuda_ctx->hc_post_q8 = nullptr;
            CUDA_CHECK(cudaMalloc(&cuda_ctx->hc_post_q8, q8_bytes));
            cuda_ctx->hc_post_q8_size = q8_bytes;
        }
        if (cuda_ctx->hc_post_scales_size < scales_bytes) {
            CUDA_CHECK(cudaFree(cuda_ctx->hc_post_scales));
            cuda_ctx->hc_post_scales = nullptr;
            CUDA_CHECK(cudaMalloc((void **) &cuda_ctx->hc_post_scales, scales_bytes));
            cuda_ctx->hc_post_scales_size = scales_bytes;
        }
    }

    const float eps      = ggml_get_op_params_f32(rms, 0);
    const float gate_in  = gate_scale_in != nullptr ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = ggml_get_op_params_f32(gate_scale_out, 0);

    // the choice of rms_norm_f32_dispatch for a vectorised row, as in ggml_cuda_hc_norm_quantize
    const int n4 = (int) (ncols / 4);
    if (n4 <= 32) {
        localai_hc_post_norm_launch<32, 1>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    } else if (n4 <= 128) {
        localai_hc_post_norm_launch<128, 1>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    } else if (n4 <= 256) {
        localai_hc_post_norm_launch<256, 1>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    } else if (n4 <= 512) {
        localai_hc_post_norm_launch<512, 1>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    } else if (n4 <= 1024) {
        localai_hc_post_norm_launch<1024, 1>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    } else {
        localai_hc_post_norm_launch<1024, 4>(*cuda_ctx, post, raw, w, eps, gate_in, gate_out);
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_hc_norm_state & st = cuda_ctx->hc_norm;
    st.pending  = true;
    st.done_q   = false;
    st.mul      = mul;
    st.x        = post;
    st.w        = w;
    st.eps      = eps;
    st.q8_ready = true;
    st.q8       = cuda_ctx->hc_post_q8;
    st.scales   = cuda_ctx->hc_post_scales;
    localai_hc_gate_record(cuda_ctx, cgraph, mm, pre, st);
    return 2;
#endif
}

bool ggml_cuda_hc_norm_gate_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_hc_norm_state & st = ctx.hc_norm;
    if (!st.pending || !st.done_q || st.gate_mm != dst || st.gate_w != src0) {
        return false;
    }
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const int64_t ts = ggml_type_size(src1->type);
    quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, ctx.hc_gate_q8, src0->type, src1->ne[0],
            src1->nb[1] / ts, src1->nb[2] / ts, src1->nb[3] / ts, ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    st.gate_q   = true;
    st.gate_nb1 = (int64_t) src0->nb[1];
    return true;
}

static bool localai_hc_norm_is(const ggml_cuda_hc_norm_state & st, const ggml_tensor * t) {
    return st.pending && t && (t == st.mul || t->view_src == st.mul);
}

bool ggml_cuda_hc_norm_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_hc_norm_state & st = ctx.hc_norm;
    if (st.done_q || !localai_hc_norm_is(st, src1)) {
        return false;
    }
    ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, nullptr, &st);
    st.done_q = true;
    return true;
}

bool ggml_cuda_hc_norm_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_hc_norm_state & st = ctx.hc_norm;
    if (!localai_hc_norm_is(st, dst->src[0])) {
        return false;
    }
    GGML_ASSERT(st.done_q);

    const ggml_tensor * gate = dst->src[1];
    const int64_t n_embd   = st.x->ne[0];
    const int64_t hc       = st.x->ne[1];
    const int64_t n_tokens = st.x->ne[2];
    const float   scale    = ggml_get_op_params_f32(dst, 0);

    if (st.gate_q) {
        // LocalAI 0117: the gate matmul did not run
        const dim3 grid((unsigned) ((n_tokens + HCG_TT - 1)/HCG_TT), (unsigned) (n_embd/HCG_TI), 1);
        const ggml_cuda_kernel_launch_params gate_params(grid, dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(localai_hc_gate_pre, gate_params,
            (const float *) st.x->data, (const float *) st.w->data, st.scales ? st.scales : (const float *) st.mul->data,
            (const char *) st.gate_w->data, st.gate_nb1, (const block_q8_1_mmq *) ctx.hc_gate_q8, (float *) dst->data,
            (int) n_embd, n_tokens,
            (int64_t) (dst->nb[0] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)), scale);
        CUDA_CHECK(cudaGetLastError());
        st = ggml_cuda_hc_norm_state();
        return true;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(localai_hc_norm_pre, launch_params,
        (const float *) st.x->data, (const float *) st.w->data, st.scales ? st.scales : (const float *) st.mul->data,
        (const float *) gate->data, (float *) dst->data,
        n_embd, hc, n_tokens,
        (int64_t) (gate->nb[0] / sizeof(float)), (int64_t) (gate->nb[1] / sizeof(float)), (int64_t) (gate->nb[2] / sizeof(float)),
        (int64_t) (dst->nb[0] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)), scale);
    CUDA_CHECK(cudaGetLastError());

    st = ggml_cuda_hc_norm_state();
    return true;
}
