#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize.cuh"
#include "graph.cuh"
#include "localai-glue.cuh"

#include "fwht.cuh"
#include "mmf.cuh"
#include "mmq-few.cuh"
#include "mmq.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// The kernel below repeats the arithmetic of rms_norm_f32 (norm.cu, the float4 path with a block of one warp, a row of 128 values),
// of the MUL that follows it, of the sigmoid of unary.cu, of the MUL of binbcast.cu and of quantize_mmq_q8_1 (quantize.cu, layouts D4
// and DS4), expression by expression, so that a fused node gives the same bits as the nodes it replaces. Keep them equal.

struct alignas(4) localai_glue_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(localai_glue_i8x4) == 4);

struct localai_glue_args {
    const float *    x;   // the row of 128 values of k-block kb of token (s, t): x + s*sx3 + t*sx2 + kb*sx1 (in floats)
    const float *    z;   // the gate input: z + s*sz3 + t*sz2 + (kb / kb_per_head)*sz1 + (kb % kb_per_head)*128
    const float *    w;   // the norm weight, 128 values
    block_q8_1_mmq * y;
    int64_t          sx1, sx2, sx3;
    int64_t          sz1, sz2, sz3;
    int              kb_per_head;
    int              n_kb;
    int              n_t;   // tokens per sequence
    int64_t          n_tok; // all tokens: the columns of the matmul
    int              ncols;
    float            eps;
};

static __device__ __forceinline__ float localai_glue_sigmoid(const float x) {
    return 1.0f / (1.0f + expf(-x)); // op_sigmoid of unary.cu
}

// one warp per (token, k-block of 128 values): 8 lanes of 4 values per scale of 32
template <mmq_q8_1_ds_layout ds_layout, bool norm>
static __global__ void localai_glue_quantize(const localai_glue_args a) {
    ggml_cuda_pdl_lc();
    const int     lane = threadIdx.x % WARP_SIZE;
    const int     kb   = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int64_t tok  = blockIdx.y;

    if (kb >= a.n_kb) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t s = tok / a.n_t;
    const int64_t t = tok % a.n_t;

    const float4 xv = *(const float4 *) (a.x + s*a.sx3 + t*a.sx2 + kb*a.sx1 + 4*lane);
    const float4 zv = *(const float4 *) (a.z + s*a.sz3 + t*a.sz2 + (kb / a.kb_per_head)*a.sz1 + (kb % a.kb_per_head)*128 + 4*lane);

    float4 r = xv;
    if constexpr (norm) {
        const float4 m = ((const float4 *) a.w)[lane];

        // rms_norm_f32, vec path, one warp: the sum over the 4 values of the lane, then the butterfly over the lanes
        float tmp = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
        tmp = warp_reduce_sum(tmp);
        const float scale = rsqrtf(tmp / a.ncols + a.eps);

        r = make_float4(scale*xv.x, scale*xv.y, scale*xv.z, scale*xv.w);
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
    }

    // the product with the sigmoid of the gate
    r.x *= localai_glue_sigmoid(zv.x);
    r.y *= localai_glue_sigmoid(zv.y);
    r.z *= localai_glue_sigmoid(zv.z);
    r.w *= localai_glue_sigmoid(zv.w);

    // quantize_mmq_q8_1: 32 values per scale, 8 lanes of 4 values
    float amax = fabsf(r.x);
    amax = fmaxf(amax, fabsf(r.y));
    amax = fmaxf(amax, fabsf(r.z));
    amax = fmaxf(amax, fabsf(r.w));
#pragma unroll
    for (int offset = 32/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    localai_glue_i8x4 q;
    q.x = roundf(r.x*d_inv);
    q.y = roundf(r.y*d_inv);
    q.z = roundf(r.z*d_inv);
    q.w = roundf(r.w*d_inv);
    const float d = 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = 32/8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }
        sum = d * float(sum_q);
    }

    block_q8_1_mmq * y = a.y + (int64_t) kb*a.n_tok + tok;
    ggml_cuda_memcpy_1<4>(y->qs + 4*lane, &q);
    if (lane % 8 == 0) {
        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y->ds4[lane/8] = make_half2(d, sum);
        } else {
            y->d4[lane/8] = d;
        }
    }
}

// the fusions are for prompt processing: fewer tokens than this per batch never run them
static constexpr int64_t LOCALAI_GLUE_MIN_TOKENS = 32;

static std::atomic<long> localai_glue_count_gdn{0};
static std::atomic<long> localai_glue_count_attn{0};

static bool localai_glue_trace() {
    static const bool trace = getenv("LLAMA_LOCALAI_GLUE_TRACE") != nullptr;
    return trace;
}

// the MUL_MAT that reads the fused output: F32 input of K values per token, a quantised weight whose layout is D4 or DS4, and the
// MMQ path of ggml_cuda_mul_mat without the fusion
static bool localai_glue_mm_match(const ggml_backend_cuda_context * ctx, const ggml_tensor * mm, const int64_t K, const int64_t T) {
    if (mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[0] != K || src1->ne[1] != T || src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1) ||
            ggml_get_src_scale(mm, 0) != nullptr || !ggml_is_quantized(src0->type) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            K % MATRIX_ROW_PADDING != 0) {
        return false;
    }
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout(src0->type, ggml_cuda_info().devices[ctx->device].cc);
    if (layout != MMQ_Q8_1_DS_LAYOUT_D4 && layout != MMQ_Q8_1_DS_LAYOUT_DS4) {
        return false;
    }
    // a temporary weight would need its padding cleared, as ggml_cuda_mul_mat_q does; leave it to the unfused path
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    // a weight that a backend splits across devices keeps its own data layout in `extra`
    if (src0->extra != nullptr) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && !ggml_cuda_op_mul_mat_use_fwht(mm) &&
            !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, mm, cc) &&
            !ggml_cuda_should_use_mmvf(src0, src1->type, mm->type, cc, warp_size, T, false) &&
            !ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, T, false) &&
            !ggml_cuda_should_use_mmvq(src0->type, cc, T) &&
            ggml_cuda_should_use_mmq(src0->type, cc, T, 0) &&
            ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(mm, 1), cc) != GGML_PREC_Q4;
}

static bool localai_glue_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && ggml_cuda_is_aligned(t, 16);
}

// run the kernel into a buffer of the pool, then the matmul on it
template <bool norm>
static void localai_glue_run_mm(ggml_backend_cuda_context * ctx, ggml_tensor * mm, const mmq_q8_1_ds_layout layout,
        const localai_glue_args & args0, const int n_kb, const int64_t n_tok) {
    // MMQ may read a few columns past the last one (see src1_q8_1_padding in ggml_cuda_mul_mat_q); a tile is at most 256 columns
    const size_t nbytes = (size_t) n_kb*n_tok*sizeof(block_q8_1_mmq) + 256*sizeof(block_q8_1_mmq) + 4096;
    ggml_cuda_pool_alloc<char> q8(ctx->pool(), nbytes);

    localai_glue_args args = args0;
    args.y = (block_q8_1_mmq *) q8.get();

    const dim3 grid((unsigned) ((n_kb + 3)/4), (unsigned) n_tok, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(4*WARP_SIZE, 1, 1), 0, ctx->stream());
    if (layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        ggml_cuda_kernel_launch(localai_glue_quantize<MMQ_Q8_1_DS_LAYOUT_D4, norm>, launch_params, args);
    } else {
        ggml_cuda_kernel_launch(localai_glue_quantize<MMQ_Q8_1_DS_LAYOUT_DS4, norm>, launch_params, args);
    }
    CUDA_CHECK(cudaGetLastError());

    ctx->glue_src1 = mm->src[1];
    ctx->glue_q8   = q8.get();
    ggml_cuda_mul_mat_q(*ctx, mm->src[0], mm->src[1], nullptr, mm, nullptr, nullptr, nullptr);
    ctx->glue_src1 = nullptr;
    ctx->glue_q8   = nullptr;
}

int ggml_cuda_try_fuse_gdn_close(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    if (!localai_gdn_close_enabled(ctx->device) || i + 3 >= n || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }

    ggml_tensor * rms  = cgraph->nodes[i];
    ggml_tensor * mul1 = cgraph->nodes[i + 1];
    // decode and short drafting batches take the mat-vec path: leave them alone before looking at the graph
    if (rms->op != GGML_OP_RMS_NORM || rms->ne[2]*rms->ne[3] < LOCALAI_GLUE_MIN_TOKENS || mul1->op != GGML_OP_MUL || mul1->src[0] != rms || !mul1->src[1]) {
        return 0;
    }

    // RMS_NORM, MUL (weight), [views], SIGMOID, MUL (gate), [views], MUL_MAT; nothing else in between
    int sig  = -1;
    int mul2 = -1;
    int mm   = -1;
    for (int j = i + 2; j < std::min(n, i + 2 + 16); ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (sig < 0 && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
            sig = j;
        } else if (sig >= 0 && mul2 < 0 && node->op == GGML_OP_MUL &&
                ((node->src[0] == mul1 && node->src[1] == cgraph->nodes[sig]) || (node->src[1] == mul1 && node->src[0] == cgraph->nodes[sig]))) {
            mul2 = j;
        } else if (mul2 >= 0 && node->op == GGML_OP_MUL_MAT) {
            mm = j;
            break;
        } else {
            return 0;
        }
    }
    if (mm < 0) {
        return 0;
    }

    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * w    = mul1->src[1];
    const ggml_tensor * sg   = cgraph->nodes[sig];
    const ggml_tensor * z    = sg->src[0];
    const ggml_tensor * mm2  = cgraph->nodes[mul2];
    ggml_tensor *       mmn  = cgraph->nodes[mm];

    const int64_t S_v = x->ne[0];
    const int64_t H   = x->ne[1];
    const int64_t T   = x->ne[2];
    const int64_t S   = x->ne[3];
    if (S_v != 128 || H < 1 || T < 1 || T*S > UINT16_MAX || H > 4*UINT16_MAX) {
        return 0;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) rms, (const ggml_tensor *) mul1, sg, mm2 }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, x) || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(z, x) || !localai_glue_f32_rows(x) || !localai_glue_f32_rows(z)) {
        return 0;
    }
    // the weight: 128 floats, read by every row; the unfused norm takes the vector path only for aligned rows
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != S_v || ggml_nelements(w) != S_v || !ggml_cuda_is_aligned(w, 16) ||
            (uintptr_t) rms->data % 16 != 0 || (uintptr_t) mul1->data % 16 != 0) {
        return 0;
    }

    // who reads the intermediate results: the norm, the product with the weight and the sigmoid one node each, the product with the
    // gate one node (the matmul or a reshape of it); the reshape is read by the matmul only
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
            ggml_node_get_use_count(cgraph, sig) != 1 || ggml_node_get_use_count(cgraph, mul2) != 1) {
        return 0;
    }
    const ggml_tensor * src1 = mmn->src[1];
    if (src1 != mm2) {
        if (src1->op != GGML_OP_RESHAPE || src1->src[0] != mm2 || !ggml_is_contiguous(src1) || (src1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        int reshape = -1;
        for (int j = mul2 + 1; j < mm; ++j) {
            if (cgraph->nodes[j] == src1) {
                reshape = j;
            }
        }
        if (reshape < 0 || ggml_node_get_use_count(cgraph, reshape) != 1) {
            return 0;
        }
    }

    const int64_t K = S_v*H;
    if (!localai_glue_mm_match(ctx, mmn, K, T*S)) {
        return 0;
    }

    localai_glue_args args = {};
    args.x           = (const float *) x->data;
    args.z           = (const float *) z->data;
    args.w           = (const float *) w->data;
    args.sx1         = x->nb[1] / sizeof(float);
    args.sx2         = x->nb[2] / sizeof(float);
    args.sx3         = x->nb[3] / sizeof(float);
    args.sz1         = z->nb[1] / sizeof(float);
    args.sz2         = z->nb[2] / sizeof(float);
    args.sz3         = z->nb[3] / sizeof(float);
    args.kb_per_head = 1;
    args.n_kb        = (int) H;
    args.n_t         = (int) T;
    args.n_tok       = T*S;
    args.ncols       = (int) S_v;
    args.eps         = ggml_get_op_params_f32(rms, 0);

    localai_glue_run_mm<true>(ctx, mmn, mmq_get_q8_1_ds_layout(mmn->src[0]->type, ggml_cuda_info().devices[ctx->device].cc), args, (int) H, T*S);

    if (localai_glue_trace()) {
        const long c = ++localai_glue_count_gdn;
        if (c == 1 || c % 256 == 0) {
            fprintf(stderr, "localai glue: gdn_close fused %ld (%d nodes)\n", c, mm - i);
        }
    }
    return mm - i;
}

// at the CONT of the gate of a full-attention layer: CONT, [views], SIGMOID, MUL (attention output), MUL_MAT (wo)
int ggml_cuda_try_fuse_attn_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    if (!localai_attn_gate_enabled(ctx->device) || i + 3 >= n || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }

    ggml_tensor * cont = cgraph->nodes[i];
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || cont->ne[1] < LOCALAI_GLUE_MIN_TOKENS) {
        return 0;
    }

    int sig = -1;
    int mul = -1;
    int mm  = -1;
    for (int j = i + 1; j < std::min(n, i + 1 + 8); ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (sig < 0 && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && node->src[0] == cont) {
            sig = j;
        } else if (sig >= 0 && mul < 0 && node->op == GGML_OP_MUL && (node->src[0] == cgraph->nodes[sig] || node->src[1] == cgraph->nodes[sig])) {
            mul = j;
        } else if (mul >= 0 && node->op == GGML_OP_MUL_MAT) {
            mm = j;
            break;
        } else {
            return 0;
        }
    }
    if (mm < 0) {
        return 0;
    }

    const ggml_tensor * g     = cont->src[0]; // [head size, heads, tokens]: the gate half of the rows of the q projection
    const ggml_tensor * sg    = cgraph->nodes[sig];
    const ggml_tensor * mulr  = cgraph->nodes[mul];
    const ggml_tensor * other = mulr->src[0] == sg ? mulr->src[1] : mulr->src[0];
    ggml_tensor *       mmn   = cgraph->nodes[mm];

    const int64_t K = cont->ne[0];
    const int64_t T = cont->ne[1];
    if (cont->ne[2] != 1 || cont->ne[3] != 1 || T < 1 || T > UINT16_MAX || K % 128 != 0 || g->ne[3] != 1 || g->ne[2] != T ||
            g->ne[0] % 128 != 0 || g->ne[0]*g->ne[1] != K) {
        return 0;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) cont, sg, mulr }) {
        if (t->type != GGML_TYPE_F32 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }
    if (!localai_glue_f32_rows(g) || !localai_glue_f32_rows(other) || other->ne[0] != K || other->ne[1] != T || other->ne[2] != 1 || other->ne[3] != 1 ||
            !ggml_are_same_shape(mulr, cont) || mmn->src[1] != mulr) {
        return 0;
    }
    // the product is the only reader of the sigmoid and the matmul the only reader of the product
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, sig) != 1 || ggml_node_get_use_count(cgraph, mul) != 1) {
        return 0;
    }
    if (!localai_glue_mm_match(ctx, mmn, K, T)) {
        return 0;
    }

    localai_glue_args args = {};
    args.x           = (const float *) other->data;
    args.z           = (const float *) g->data;
    args.sx1         = 128;
    args.sx2         = other->nb[1] / sizeof(float);
    args.sz1         = g->nb[1] / sizeof(float);
    args.sz2         = g->nb[2] / sizeof(float);
    args.kb_per_head = (int) (g->ne[0] / 128);
    args.n_kb        = (int) (K / 128);
    args.n_t         = (int) T;
    args.n_tok       = T;

    localai_glue_run_mm<false>(ctx, mmn, mmq_get_q8_1_ds_layout(mmn->src[0]->type, ggml_cuda_info().devices[ctx->device].cc), args, (int) (K / 128), T);

    if (localai_glue_trace()) {
        const long c = ++localai_glue_count_attn;
        if (c == 1 || c % 64 == 0) {
            fprintf(stderr, "localai glue: attn_gate fused %ld (%d nodes)\n", c, mm - i);
        }
    }
    return mm - i;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

int ggml_cuda_try_fuse_gdn_close(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
}

int ggml_cuda_try_fuse_attn_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
}

#endif // GGML_USE_HIP || GGML_USE_MUSA
