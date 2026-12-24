// LocalAI: GQA decode flash attention dispatch, added by LocalAI's backend/cpp/llama-cpp/patches/0071-metal-fa-gqa-rows.patch
// The kernel is kernel_localai_fa_gqa in kernels/localai_fa_gqa.metal.
// LLAMA_LOCALAI_METAL_FA_GQA=0 turns it off: FLASH_ATTN_EXT then runs the upstream kernels only.

#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// KV rows per simdgroup step and (query row, head) pairs per threadgroup, must match an instantiation in localai_fa_gqa.metal

static bool localai_fa_gqa_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_LOCALAI_METAL_FA_GQA");
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    return enabled;
}

// called on the vec path of FLASH_ATTN_EXT with the upstream pipeline, grid and threadgroup memory.
// when the GQA kernel applies, they are replaced: the buffers, nsg, nwg and the reduce step stay
void ggml_metal_localai_fa_gqa(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_sparse_or_rows,
        bool    use_kv_f16,
        int     nsg,
        int     nwg,
        size_t  max_smem,
        ggml_metal_pipeline_with_params & pipeline,
        int    & tg0,
        int    & tg1,
        size_t & smem) {
    if (!localai_fa_gqa_enabled() || has_bias || has_sparse_or_rows) {
        return;
    }

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];

    const int64_t dk   = k->ne[0];
    const int64_t dv   = v->ne[0];
    const int64_t ne01 = q->ne[1];
    const int64_t ne02 = q->ne[2];
    const int64_t ne03 = q->ne[3];
    const int64_t ne12 = k->ne[2];
    const int64_t ne13 = k->ne[3];

    if (q->type != GGML_TYPE_F32 || dk != dv || (dk != 64 && dk != 128)) {
        return;
    }

    // with use_kv_f16 the K/V were converted to F16 before this step
    const ggml_type tkv = use_kv_f16 ? GGML_TYPE_F16 : k->type;
    if ((tkv != GGML_TYPE_F16 && tkv != GGML_TYPE_Q8_0) || (!use_kv_f16 && v->type != k->type)) {
        return;
    }

    // only grouped heads: 2 or more query heads per KV head
    if (ne12 <= 0 || ne13 <= 0 || ne02 % ne12 != 0 || ne03 % ne13 != 0 || ne02/ne12 < 2) {
        return;
    }

    const int64_t G = ne02/ne12;

    // where the kernel measured faster than kernel_flash_attn_ext_vec on an M4: one query row, a KV
    // of 4096 cells or more (shorter ones gave too few threadgroups), and a large group or the Q8_0
    // dequantization to share. KV rows per step NE, pairs per threadgroup R
    int NE = 0;
    int R  = 0;
    if (ne01 == 1 && k->ne[1] >= 4096) {
        if (tkv == GGML_TYPE_Q8_0 && dk ==  64 && G >= 4) { NE = 4; R = 4; }
        if (tkv == GGML_TYPE_Q8_0 && dk == 128 && G >= 8) { NE = 4; R = 2; }
        if (tkv == GGML_TYPE_F16  && dk ==  64 && G >= 8) { NE = 4; R = 2; }
    }
    if (R == 0) {
        return;
    }

    constexpr int C = 32;

    const int64_t pk = GGML_PAD(dk, 128);
    const int64_t pv = GGML_PAD(dv, 128);

    // halfs: queries, per simdgroup scratch, per simdgroup float accumulators
    const size_t smem_gqa = GGML_PAD((size_t) (R*pk + nsg*4*R*C + 2*nsg*R*pv)*sizeof(ggml_fp16_t), 16);
    if (smem_gqa > max_smem) {
        return;
    }

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_localai_fa_gqa_%s_dk%d_ne%d_r%d", ggml_type_name(tkv), (int) dk, NE, R);
    snprintf(name, sizeof(name), "%s_mask=%d_sink=%d_scap=%d_kvpad=%d_nsg=%d_nwg=%d", base, has_mask, has_sinks, has_scap, has_kvpad, nsg, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        // FC_LOCALAI_FA_GQA in localai_fa_gqa.metal
        ggml_metal_cv_set_bool (cv, has_mask,  9100 + 0);
        ggml_metal_cv_set_bool (cv, has_sinks, 9100 + 1);
        ggml_metal_cv_set_bool (cv, has_scap,  9100 + 2);
        ggml_metal_cv_set_bool (cv, has_kvpad, 9100 + 3);
        ggml_metal_cv_set_int32(cv, nsg,       9100 + 4);
        ggml_metal_cv_set_int32(cv, nwg,       9100 + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (!res.pipeline || nsg*32 > ggml_metal_pipeline_max_theads_per_threadgroup(res)) {
        return;
    }

    pipeline = res;
    tg0      = (int) ((ne01*G + R - 1)/R);
    tg1      = (int) ne12;
    smem     = smem_gqa;
}
