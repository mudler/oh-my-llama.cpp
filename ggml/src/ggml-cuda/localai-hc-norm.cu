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

#include <algorithm>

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

// does the node at i start a norm that this patch can fuse, and where are its two users
static bool localai_hc_norm_match(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i,
        const bool alloced, int & mm_idx, int & pre_idx) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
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
            mmq_get_q8_1_ds_layout(src0->type) != MMQ_Q8_1_DS_LAYOUT_D4) {
        return false;
    }
    // a temporary weight would need its padding cleared, as ggml_cuda_mul_mat_q does; leave it to the unfused path
    if (alloced && src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_op_mul_mat_use_fwht(mmn) ||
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

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(localai_hc_norm_pre, launch_params,
        (const float *) st.x->data, (const float *) st.w->data, (const float *) st.mul->data,
        (const float *) gate->data, (float *) dst->data,
        n_embd, hc, n_tokens,
        (int64_t) (gate->nb[0] / sizeof(float)), (int64_t) (gate->nb[1] / sizeof(float)), (int64_t) (gate->nb[2] / sizeof(float)),
        (int64_t) (dst->nb[0] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)), scale);
    CUDA_CHECK(cudaGetLastError());

    st = ggml_cuda_hc_norm_state();
    return true;
}
