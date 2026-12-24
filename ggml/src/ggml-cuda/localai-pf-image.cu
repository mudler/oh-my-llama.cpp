// LocalAI: the activation-image service of the prefill framework (patch 0134), see localai-pf.cuh.
//
// An image is the src1 of a quantized matmul in the layout the matmul's kernel reads, written by the node that
// produces src1. Format now: q8_1 MMQ tiles (block_q8_1_mmq, 128 values per tile), the layout quantize_mmq_q8_1 writes
// for a dense matmul with one channel: tile ib = k_block*nrows + row, ds layout from the weight type.

#include "localai-pf.cuh"
#include "localai-pf-state.cuh"

#include "fwht.cuh"
#include "mm.cuh"
#include "quantize.cuh"
#include "mmf.cuh"
#include "mmq-few.cuh"
#include "mmq.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"

const ggml_tensor * localai_pf_view_source(const ggml_tensor * t) {
    if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && t->view_src != nullptr && t->view_offs == 0) {
        return t->view_src;
    }
    return t;
}

int localai_pf_mmq_ds_layout(const ggml_type type_src0) {
    return (int) mmq_get_q8_1_ds_layout(type_src0, ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

size_t localai_pf_mmq_q8_1_nbytes(const int64_t ncols, const int64_t nrows) {
    GGML_ASSERT(ncols % MATRIX_ROW_PADDING == 0);
    // a tile of up to 256 columns may read past the last row, as the padding of ggml_cuda_mul_mat_q allows
    const size_t pad = 256*sizeof(block_q8_1_mmq) + 1024;
    return (size_t) nrows*(ncols/QK8_1_MMQ)*sizeof(block_q8_1_mmq) + pad;
}

// the conditions of ggml_cuda_mul_mat that send a MUL_MAT to ggml_cuda_mul_mat_q with q8_1 src1, in its order
bool localai_pf_mmq_dense_reads_q8_1(const ggml_tensor * mm, const int cc) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || !ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || !ggml_is_contiguous(src1) || src0->extra != nullptr) {
        return false;
    }
    // ggml_cuda_mul_mat_q clears the padding of a temporary weight; a weight that is a view of one goes to cuBLAS
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int     warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11      = src1->ne[1];
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_op_mul_mat_use_fwht(mm) ||
            ggml_cuda_should_use_mmq_few(src0, src1, nullptr, mm, cc) ||
            ggml_cuda_should_use_mmvf(src0, src1->type, mm->type, cc, warp_size, ne11, false) ||
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, false) ||
            ggml_cuda_should_use_mmvq(src0->type, cc, ne11) ||
            !ggml_cuda_should_use_mmq(src0->type, cc, ne11, 0) ||
            ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(mm, 1), cc) == GGML_PREC_Q4) {
        return false;
    }
    return true;
}

// the conditions of ggml_cuda_mul_mat_id that send a MUL_MAT_ID to ggml_cuda_mul_mat_q with q8_1 src1, in its order
bool localai_pf_mmq_id_reads_q8_1(const ggml_tensor * mm, const int cc) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    if (mm->op != GGML_OP_MUL_MAT_ID || !ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            src1->ne[3] != 1 || !ggml_is_contiguous(src1) || src0->extra != nullptr || ids == nullptr) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_should_use_mmq_few(src0, src1, ids, mm, cc) ||
            mm->ne[2] <= MMVQ_MAX_BATCH_SIZE ||
            !ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], src0->ne[2]) ||
            ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(mm, 1), cc) == GGML_PREC_Q4) {
        return false;
    }
    return true;
}

// as ggml_cuda_convert_chain_end (fusion.cu): a fused kernel at node j can write the dst of later nodes while it
// reads src1, so the image stays reserved over the nodes that depend on j
int localai_pf_reader_chain_end(const ggml_cgraph * cgraph, const int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }
    return end;
}

void * localai_pf_image_pool_alloc(ggml_backend_cuda_context & ctx, localai_pf_state * st, const size_t nbytes) {
    ggml_cuda_pool & pool = ctx.pool();
    size_t actual = 0;
    void * ptr = pool.alloc(nbytes, &actual);
    st->pool.push_back({ &pool, ptr, actual });
    return ptr;
}

void localai_pf_image_pool_release_last(localai_pf_state * st) {
    GGML_ASSERT(!st->pool.empty());
    const localai_pf_state::pooled p = st->pool.back();
    st->pool.pop_back();
    p.pool->free(p.ptr, p.size);
}

void localai_pf_image_written(localai_pf_state * st, const ggml_tensor * src, const void * data, const int32_t format, const int family) {
    st->written[src] = { data, format, ggml_nrows(src), src->ne[0], family };
}

void localai_pf_image_clear(localai_pf_state * st) {
    st->written.clear();
    // the pool frees in the reverse order of the allocations
    while (!st->pool.empty()) {
        localai_pf_image_pool_release_last(st);
    }
}

static const localai_pf_state::image * localai_pf_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int32_t format) {
    localai_pf_state * st = ctx.localai_pf;
    if (st == nullptr || st->written.empty() || ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1) || src1->ne[0] % MATRIX_ROW_PADDING != 0) {
        return nullptr;
    }
    const ggml_tensor * src = localai_pf_view_source(src1);
    const auto it = st->written.find(src);
    if (it == st->written.end()) {
        return nullptr;
    }
    const localai_pf_state::image & img = it->second;
    if (img.format != format || src->data != src1->data || src->type != src1->type || img.ne0 != src1->ne[0] ||
            ggml_nelements(src) != ggml_nelements(src1) || img.nrows != ggml_nrows(src1)) {
        return nullptr;
    }
    return &img;
}

const void * localai_pf_image_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int32_t format) {
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        return nullptr;
    }
    const localai_pf_state::image * img = localai_pf_find(ctx, src1, format);
    if (img == nullptr) {
        return nullptr;
    }
    localai_pf_note_image_read(ctx.localai_pf, img->family, src1);
    return img->data;
}

// one CUDA block per (output column j or token, k block group): copies block_q8_1_mmq tiles as int4
// rows:   ids_src1[j] is the image row of output column j (ids != nullptr, !inverse)
// tokens: ids_src1[t*n_used + s] is the output column of image row t, slot s (inverse)
template <bool inverse>
static __global__ void localai_pf_gather_q8_1_mmq(
        const int4 * __restrict__ img, const int32_t * __restrict__ ids_src1, int4 * __restrict__ dst,
        const int64_t nrows_img, const int64_t ncols_out, const int nkb, const int n_used) {
    constexpr int I4 = sizeof(block_q8_1_mmq) / sizeof(int4);
    static_assert(sizeof(block_q8_1_mmq) % sizeof(int4) == 0, "tile size");

    const int64_t r = blockIdx.x;
    for (int t = threadIdx.x; t < nkb*I4; t += blockDim.x) {
        const int kb = t / I4;
        const int q  = t % I4;
        if constexpr (inverse) {
            const int4 v = img[((int64_t) kb*nrows_img + r)*I4 + q];
            for (int s = 0; s < n_used; ++s) {
                const int64_t j = ids_src1[r*n_used + s];
                dst[((int64_t) kb*ncols_out + j)*I4 + q] = v;
            }
        } else {
            const int64_t src_row = ids_src1[r];
            dst[((int64_t) kb*ncols_out + r)*I4 + q] = img[((int64_t) kb*nrows_img + src_row)*I4 + q];
        }
    }
}

bool localai_pf_image_gather(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int32_t format, const int32_t * ids_src1,
                             const bool inverse, const int64_t n_expert_used, void * dst, const int64_t ne11_flat, const int64_t ne10_padded,
                             cudaStream_t stream) {
    const localai_pf_state::image * img = localai_pf_find(ctx, src1, format);
    if (img == nullptr || ne10_padded != src1->ne[0]) {
        return false;
    }
    const int nkb = (int) (ne10_padded / QK8_1_MMQ);
    if (inverse) {
        // one image row per token, written to each of its slots
        GGML_ASSERT(src1->ne[1] == 1 && img->nrows == src1->ne[2]);
        localai_pf_gather_q8_1_mmq<true><<<(unsigned) img->nrows, 256, 0, stream>>>(
            (const int4 *) img->data, ids_src1, (int4 *) dst, img->nrows, ne11_flat, nkb, (int) n_expert_used);
    } else {
        localai_pf_gather_q8_1_mmq<false><<<(unsigned) ne11_flat, 256, 0, stream>>>(
            (const int4 *) img->data, ids_src1, (int4 *) dst, img->nrows, ne11_flat, nkb, (int) n_expert_used);
    }
    CUDA_CHECK(cudaGetLastError());
    localai_pf_note_image_read(ctx.localai_pf, img->family, src1);
    return true;
}
