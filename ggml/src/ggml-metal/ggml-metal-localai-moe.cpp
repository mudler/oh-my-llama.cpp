// LocalAI: few-row MUL_MAT_ID dispatch, added by LocalAI's backend/cpp/llama-cpp/patches/0070-metal-moe-fewrow.patch
// The kernel is kernel_localai_mul_mv_id_fewrow in kernels/localai_moe_fewrow.metal.
// LLAMA_LOCALAI_METAL_MOE_FEWROW=0 turns it off: MUL_MAT_ID then runs the upstream kernels only.

#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// the token range that uses the kernel: from 8 tokens (the kernel measured slower below, on an M4) up to the upstream matrix-matrix path (32)
static constexpr int64_t LOCALAI_MOE_FEWROW_MIN_TOKENS = 8;
static constexpr int64_t LOCALAI_MOE_FEWROW_MAX_TOKENS = 31;

// the most (token, slot) pairs, LOCALAI_MOE_NPAIR in the kernel
static constexpr int64_t LOCALAI_MOE_FEWROW_NPAIR = 256;

// simdgroups per threadgroup (4 src0 rows each) and row blocks per threadgroup
static constexpr int localai_moe_nsg = 4;
static constexpr int localai_moe_nrl = 2;

static bool localai_moe_fewrow_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_LOCALAI_METAL_MOE_FEWROW");
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    return enabled;
}

// on an M4 the kernel measured faster than kernel_mul_mv_id only for Q8_0 experts: for the other
// types the dequantization in the kernel costs more than the weight reads it saves
static bool localai_moe_fewrow_type_ok(ggml_type type) {
    return type == GGML_TYPE_Q8_0;
}

bool ggml_metal_localai_moe_fewrow_encode(
        ggml_metal_library_t lib,
        ggml_metal_encoder_t enc,
        const ggml_tensor * op,
        ggml_metal_buffer_id bid_src0,
        ggml_metal_buffer_id bid_src1,
        ggml_metal_buffer_id bid_src2,
        ggml_metal_buffer_id bid_dst) {
    if (!localai_moe_fewrow_enabled()) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * src2 = op->src[2];

    const int64_t n_tokens = src2->ne[1];

    if (n_tokens < LOCALAI_MOE_FEWROW_MIN_TOKENS || n_tokens > LOCALAI_MOE_FEWROW_MAX_TOKENS || src2->ne[0]*n_tokens > LOCALAI_MOE_FEWROW_NPAIR) {
        return false;
    }

    // the kernel reads src0 rows in chunks of 16 weights and src1 rows as float4
    if (!localai_moe_fewrow_type_ok(src0->type) || src0->ne[0] % 16 != 0 || src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || src1->nb[2] % 16 != 0) {
        return false;
    }

    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_localai_mul_mv_id_fewrow_%s", ggml_type_name(src0->type));
    snprintf(name, sizeof(name), "%s_nsg=%d_nrl=%d", base, localai_moe_nsg, localai_moe_nrl);

    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        // FC_LOCALAI_MOE_FEWROW in localai_moe_fewrow.metal
        ggml_metal_cv_set_int16(cv, localai_moe_nsg, 9000 + 0);
        ggml_metal_cv_set_int16(cv, localai_moe_nrl, 9000 + 1);

        pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (!pipeline.pipeline) {
        return false;
    }

    ggml_metal_kargs_mul_mv_id args = {
        /*.nei0 =*/ (int32_t) src2->ne[0],
        /*.nei1 =*/ (int32_t) src2->ne[1],
        /*.nbi1 =*/ src2->nb[1],
        /*.ne00 =*/ (int32_t) src0->ne[0],
        /*.ne01 =*/ (int32_t) src0->ne[1],
        /*.ne02 =*/ (int32_t) src0->ne[2],
        /*.nb00 =*/ src0->nb[0],
        /*.nb01 =*/ src0->nb[1],
        /*.nb02 =*/ src0->nb[2],
        /*.ne10 =*/ (int32_t) src1->ne[0],
        /*.ne11 =*/ (int32_t) src1->ne[1],
        /*.ne12 =*/ (int32_t) src1->ne[2],
        /*.ne13 =*/ (int32_t) src1->ne[3],
        /*.nb10 =*/ src1->nb[0],
        /*.nb11 =*/ src1->nb[1],
        /*.nb12 =*/ src1->nb[2],
        /*.ne0  =*/ (int32_t) op->ne[0],
        /*.ne1  =*/ (int32_t) op->ne[1],
        /*.nb1  =*/ op->nb[1],
        /*.nr0  =*/ 0,
    };

    const int rows_per_tg = 4*localai_moe_nsg*localai_moe_nrl;

    // the ids of all pairs (int16), then per simdgroup the src1 and dst offsets of up to all pairs
    const size_t smem = 2*LOCALAI_MOE_FEWROW_NPAIR + localai_moe_nsg*2*LOCALAI_MOE_FEWROW_NPAIR*sizeof(uint32_t);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);
    ggml_metal_encoder_set_buffer  (enc, bid_src2, 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (src0->ne[1] + rows_per_tg - 1)/rows_per_tg, 1, src2->ne[0]*src2->ne[1], 32, localai_moe_nsg, 1);

    return true;
}
