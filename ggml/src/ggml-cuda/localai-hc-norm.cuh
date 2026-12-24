#pragma once

// LocalAI: the norm of a hyper-connection mix without the normalised stream.
//
// A qwen4exp layer reads its hc parallel residual streams twice, through a norm, per mix:
//
//   xn    = RMS_NORM(x) * w                      [n_embd, hc, T], written to memory
//   lo    = MUL_MAT(w_down_inject, xn)           quantises xn to q8_1 (reads xn, writes q8_1), then the matmul
//   ...   = MUL_MAT(w_up, silu(lo))              the gate
//   mixed = DSV4_HC_PRE(xn, gate)                reads xn and the gate again
//
// The two reads and the write of xn are about half of the traffic of the norm. This patch skips the RMS_NORM and
// MUL nodes: the MUL_MAT quantises xn straight from x (one kernel: row scale, multiply, q8_1) and the DSV4_HC_PRE
// recomputes xn from x and the row scale. Both do the arithmetic of the unfused nodes in the same order (the
// reduction of the RMS_NORM kernel, the same q8_1 quantiser), so the results are bit-identical.
//
// It only runs for a batch of 32 tokens or more (the matmul goes to MMQ), and when the graph matches exactly:
// the norm output has no other user, the matmul would run the MMQ path unfused and x stays alive until the
// DSV4_HC_PRE (alloc dep, see ggml_cuda_hc_norm_alloc_deps).
//
// Switch: LLAMA_LOCALAI_HC_NORM, read once. Unset = on for NVIDIA GB10 and Thor and AMD RDNA3.5 only, 0 = the upstream nodes,
// 1 = on for every NVIDIA GPU and for AMD RDNA3.5.

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstdlib>

// The kernels use only dp4a, shared memory and warp shuffles of 32 lanes: NVIDIA and AMD RDNA (wave32) run them.
static inline bool localai_hc_norm_supported(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc);
}

static inline bool localai_hc_norm_enabled(const int device) {
    // -1 (unset) = only where it measured faster
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_HC_NORM");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (!localai_hc_norm_supported(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    if (mode >= 0) {
        return mode == 1;
    }
    // Jetson Thor: compute capability 11.0 and a GPU that shares the memory of the CPU
    const auto & info = ggml_cuda_info().devices[device];
    const bool thor = info.cc == 1100 && info.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    // DGX Spark: compute capability 12.1 is not that of a discrete card (the Blackwell desktop cards are 12.0)
    // AMD RDNA3.5 (Strix Halo, gfx1151): the 0097 and 0116 fusions read prompts 3% to 16% faster, the 0117 gate stays off there
    return thor || info.cc == GGML_CUDA_CC_GB10 || GGML_CUDA_CC_IS_RDNA3_5(info.cc);
}

// LocalAI 0116: the hc_post in front of the norm of the next mix. LLAMA_LOCALAI_HC_POST, read once: unset = the policy of
// the norm fusion switch, 0 = the hc_post and the norm run as two kernels, 1 = on wherever the norm fusion runs.
static inline bool localai_hc_post_enabled(const int device) {
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_HC_POST");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    return mode != 0 && localai_hc_norm_enabled(device);
}

// LocalAI 0117: the gate matmul of the mix (w_up) inside the DSV4_HC_PRE. LLAMA_LOCALAI_HC_GATE, read once: unset = the policy of
// the norm fusion switch, 0 = the matmul writes the gate and the DSV4_HC_PRE reads it, 1 = on wherever the norm fusion runs.
static inline bool localai_hc_gate_enabled(const int device) {
    static const int mode = [] {
        const char * env = getenv("LLAMA_LOCALAI_HC_GATE");
        return env != nullptr ? (atoi(env) != 0 ? 1 : 0) : -1;
    }();
    if (mode == 0 || !localai_hc_norm_enabled(device)) {
        return false;
    }
    // unset: NVIDIA only. The gate kernel does the matmul with dp4a; on AMD RDNA3.5 the quantised matmul runs on the matrix
    // units and is faster than that kernel, so the fusion made prompt reading 4% to 12% slower there
    return mode == 1 || GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc);
}

// the MUL_MAT node of the gate: quantise its input into a buffer of the context and write no gate
bool ggml_cuda_hc_norm_gate_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// at node post_idx (a DSV4_HC_POST) followed by the RMS_NORM and MUL of the next mix: run the three in one kernel; returns
// the number of nodes after post_idx that it consumed, 0 for none. gate_scale_in/out: the fused [SCALE ->] SIGMOID -> SCALE chain
int ggml_cuda_try_fuse_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int post_idx,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out);

// at node i (an RMS_NORM): fuse the norm of a hyper-connection mix; returns the number of nodes to skip, 0 for none
int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// graph_optimize: keep x alive until the DSV4_HC_PRE that recomputes the norm
void ggml_cuda_hc_norm_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        ggml_backend_graph_optimize_params * params);

// the MUL_MAT whose src1 is the skipped norm output: quantise from x and run the MMQ path
bool ggml_cuda_hc_norm_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the DSV4_HC_PRE that reads the skipped norm output
bool ggml_cuda_hc_norm_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// called by the MMQ path in place of quantize_mmq_q8_1: q8 is the block_q8_1_mmq buffer, one block of 128 values
// per (128 columns, token), column-block major
void ggml_cuda_hc_norm_quantize(ggml_backend_cuda_context & ctx, void * q8, cudaStream_t stream);
