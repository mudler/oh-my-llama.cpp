// LocalAI: per-device report of LocalAI's CUDA and HIP patches (see localai-patch-report.cuh).

#include "common-arch.cuh"
#include "common-context.cuh"
#include "localai-patch-report.cuh"
#include "localai-mmq-stream-k-order.cuh" // 0010
#include "localai-mmvq-geom.cuh"         // 0026
#include "localai-direct-pack.cuh"      // 0114
#include "localai-ssm-conv-policy.cuh"   // 0109
#include "localai-gdn-mma.cuh"       // 0107
#include "localai-gdn-ninfer.cuh"    // 0128
#include "localai-hc-norm.cuh"           // 0097
#include "localai-glue.cuh"             // 0125
#include "localai-li-small-tile.cuh"     // 0096
#include "localai-fa-ncols2.cuh"      // 0012
#include "localai-pdl-stage.cuh"      // 0014
#include "localai-mxfp4-gb10.h"
#include "localai-expert-prefetch.cuh" // 0120
#include "localai-int8-dense-policy.cuh" // 0122
#include "localai-moe-group-range.cuh" // 0121
#include "localai-pf.cuh"             // 0134
#include "localai-mmq-few-start.cuh"  // 0015
#include "localai-mmq-group-policy.cuh" // 0106
#include "localai-mmq-fused-iq.cuh"   // 0092
#include "localai-fa-q4-0-rows.cuh"   // 0094
#include "localai-rdna35-q6k.cuh"     // 0040
#include "localai-rdna35-fa.cuh"      // 0041

#include <cstdio>
#include <string>

static void localai_report_json_string(std::string & out, const char * s) {
    out += '"';
    for (; s != nullptr && *s; s++) {
        const char c = *s;
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if ((unsigned char) c < 0x20) {
            out += ' ';
        } else {
            out += c;
        }
    }
    out += '"';
}

static void localai_report_switch(std::string & out, bool & first, const char * option, const char * state,
        const std::string & detail = "") {
    out += first ? "" : ",";
    first = false;
    localai_report_json_string(out, option);
    out += ":{\"state\":";
    localai_report_json_string(out, state);
    if (!detail.empty()) {
        out += ",\"detail\":";
        localai_report_json_string(out, detail.c_str());
    }
    out += "}";
}

// "sm_121" for NVIDIA, "gfx1151" for AMD, empty for others.
static std::string localai_report_arch(const int cc) {
    char buf[32] = {0};
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        snprintf(buf, sizeof(buf), "sm_%d", cc / 10);
    } else if (GGML_CUDA_CC_IS_AMD(cc)) {
        snprintf(buf, sizeof(buf), "gfx%x", cc - GGML_CUDA_CC_OFFSET_AMD);
    }
    return buf;
}

// 0015 changes the start only on the GPUs it has a table for: ask its own function with two upstream starts.
static bool localai_report_mmq_few_start_changes(const int cc) {
    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K };
    for (const ggml_type type : types) {
        for (const bool has_ids : { false, true }) {
            for (const int start : { 2, 9 }) {
                if (localai_mmq_few_start_min_ncols(type, has_ids, cc, start) != start) {
                    return true;
                }
            }
        }
    }
    return false;
}

const char * ggml_backend_cuda_localai_patch_report(void) {
    static const std::string report = [] {
        std::string out = "{\"devices\":[";
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; id++) {
            const int cc = info.devices[id].cc;
            cudaDeviceProp prop;
            const bool have_prop = cudaGetDeviceProperties(&prop, info.devices[id].physical_device) == cudaSuccess;

            out += id == 0 ? "{" : ",{";
            out += "\"index\":" + std::to_string(id) + ",\"name\":";
            localai_report_json_string(out, have_prop ? prop.name : "");
            out += ",\"arch\":";
            localai_report_json_string(out, localai_report_arch(cc).c_str());
            out += ",\"integrated\":";
            out += info.devices[id].integrated ? "true" : "false";
            out += ",\"switches\":{";
            bool first = true;

            // 0010 and 0012: NVIDIA only, the same test as their hooks in mmq.cuh and fattn.cu;
            // their automatic choice runs them on GB10 only.
            {
                const bool nv = GGML_CUDA_CC_IS_NVIDIA(cc);
                localai_report_switch(out, first, "localai_mmq_stream_k_order",
                    !nv ? "not_used" : localai_mmq_stream_k_order_enabled(cc) ? "on" : "off");
                localai_report_switch(out, first, "localai_fa_ncols2",
                    !nv ? "not_used" : localai_fa_ncols2_enabled(cc) ? "on" : "off");
            }

            // 0106: the operator checks the routed batch and the two tile configurations.
            localai_report_switch(out, first, "localai_mmq_group",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_mmq_group_enabled(id) ? "on" : "off");

            // 0014: Hopper and newer, with PDL in the build and a Hopper or newer kernel compiled.
            {
                bool hw = false;
#if defined(GGML_CUDA_USE_PDL)
                hw = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_HOPPER &&
                    ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_HOPPER;
#endif // defined(GGML_CUDA_USE_PDL)
                const char * state = !hw ? "not_used" : localai_pdl_stage_mode() == 0 ? "off" : "on";
                localai_report_switch(out, first, "localai_pdl_stage", state);
            }

            // 0015: the per-GPU table; other GPUs keep the upstream start.
            {
                const char * state = "not_used";
                if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                    state = !localai_mmq_few_start_enabled() ? "off" : localai_report_mmq_few_start_changes(cc) ? "on" : "not_used";
                }
                localai_report_switch(out, first, "localai_mmq_few_start", state);
            }

            // 0016: auto runs it for some types on some GPUs, 1 for every supported type.
            {
                char types[256] = {0};
                const int mode = localai_moe_group_small_types(cc, types, sizeof(types));
                const char * state = "not_used";
                if (GGML_CUDA_CC_IS_NVIDIA(cc) || GGML_CUDA_CC_IS_AMD(cc)) {
                    state = mode == 0 ? "off" : types[0] != '\0' ? "on" : "off";
                }
                localai_report_switch(out, first, "localai_moe_group_small", state, mode < 0 ? std::string(types) : "");
            }

            // 0026: the launch geometry of the mat-vec kernel requires a warp size of 32.
            // The automatic choice runs it on Thor only.
            localai_report_switch(out, first, "localai_mmvq_geom",
                info.devices[id].warp_size != 32 ? "not_used" : localai_mmvq_geom_enabled(id) ? "on" : "off");

            localai_report_switch(out, first, "localai_mxfp4_gb10",
                cc != GGML_CUDA_CC_GB10 ? "not_used" : localai_mxfp4_gb10_enabled() ? "on" : "off");

            // 0120: the prefetch of the expert rows; the automatic choice runs it on GB10 only.
            localai_report_switch(out, first, "localai_expert_pf",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_expert_pf_enabled(id) ? "on" : "off");

            // 0121: the token range of few-row MMQ and the full-MMQ tile; the automatic choice runs it on Thor only.
            localai_report_switch(out, first, "localai_moe_groups",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_moe_groups_enabled(cc) ? "on" : "off");

            // 0122: int8 dense projections for prompt batches; the automatic choice runs it on Thor and GB10.
            localai_report_switch(out, first, "localai_int8_dense",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_int8_dense_enabled(cc) ? "on" : "off");

            // 0146: the wide group of int8 dense projections; off unless the switch is set.
            localai_report_switch(out, first, "localai_int8_dense_wide",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_int8_dense_wide_enabled(cc) ? "on" : "off");

            // 0134: the prefill framework; the exact fusions it runs on this GPU (planned/fired counts once a graph ran)
            {
                std::string detail;
                const char * state = localai_pf_report_state(id, detail);
                localai_report_switch(out, first, "localai_prefill_fusion", state, detail);
            }

            // 0109: device policy. Each prefill also has to match the graph and layout.
            localai_report_switch(out, first, "localai_direct_pack",
                !localai_direct_pack::supported(id) ? "not_used" : localai_direct_pack::enabled(id) ? "on" : "off");
            localai_report_switch(out, first, "localai_ssm_conv_prefill",
                !localai_ssm_conv::supported(id) ? "not_used" : localai_ssm_conv::enabled(id) ? "on" : "off");

            // 0107: report the architecture gate. Only eligible prompt shapes use the kernel.
            {
                const int mode = localai_gdn_mma_mode();
                const bool standard = cc == GGML_CUDA_CC_AMPERE_GA10X || cc == GGML_CUDA_CC_ADA_LOVELACE ||
                                      cc == GGML_CUDA_CC_BLACKWELL || cc == GGML_CUDA_CC_GB10;
                const bool extra = localai_gdn_mma_extra_device(id);
                const bool enabled = mode != 2 && (standard || (mode != 0 && extra));
                localai_report_switch(out, first, "localai_gdn_mma",
                    (!standard && !extra) || !ampere_mma_available(cc) ? "not_used" : enabled ? "on" : "off");
            }

            // 0128: the chunked GDN kernels of NInfer. Only 16 q/k heads and 32 value heads qualify.
            localai_report_switch(out, first, "localai_gdn_ninfer",
                !localai_gdn_ninfer_hw_ok(id) ? "not_used" : localai_gdn_ninfer_enabled(id) ? "on" : "off");

            // 0096: the small-batch tile of the 4-head lightning indexer; the automatic choice runs it on GB10 and Thor.
            localai_report_switch(out, first, "localai_li_small_tile",
                localai_li_small_tile_enabled(id) ? "on" : "off");

            // 0097: the norm of the hyper-connection mix without the normalised stream; the automatic choice runs it on GB10 and Thor.
            localai_report_switch(out, first, "localai_hc_norm",
                !localai_hc_norm_supported(cc) ? "not_used" : localai_hc_norm_enabled(id) ? "on" : "off");

            // 0125: the closing norm of a GDN layer, the output gate of a full-attention layer and the kept q8_1 image of a matmul input,
            // each folded into the quantiser of the next matmul; one switch, the automatic choice runs it on GB10 and Thor.
            localai_report_switch(out, first, "localai_glue",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_gdn_close_enabled(id) ? "on" : "off");

            // 0092: NVIDIA with MMA (Turing and newer), the same test as the fused write-back; on unless switched off.
            {
                const bool hw = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
                localai_report_switch(out, first, "localai_mmq_fused_iq",
                    !hw ? "not_used" : localai_mmq_fused_iq_enabled() ? "on" : "off");
            }

            // 0094: NVIDIA only (measured there); on unless switched off.
            localai_report_switch(out, first, "localai_fa_q4_0_rows",
                !GGML_CUDA_CC_IS_NVIDIA(cc) ? "not_used" : localai_fa_q4_0_rows_enabled() ? "on" : "off");

            // 0040 and 0041: RDNA3.5 only, the same test as their hooks in mmq.cu and fattn.cu.
            {
                const bool rdna35 = GGML_CUDA_CC_IS_RDNA3_5(cc);
                localai_report_switch(out, first, "localai_rdna35_q6k_mmq",
                    !rdna35 ? "not_used" : localai_rdna35_q6k_mmq() ? "on" : "off");
                localai_report_switch(out, first, "localai_rdna35_fa_wmma_nogqa",
                    !rdna35 ? "not_used" : localai_rdna35_fa_wmma_nogqa() ? "on" : "off");
            }
            out += "}}";
        }
        out += "]}";
        return out;
    }();
    return report.c_str();
}
