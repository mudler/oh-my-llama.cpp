#pragma once

// LocalAI: the prefill framework of the CUDA backend (patch 0134), API version 1.
//
// A registry of fusion families. A family matches a short run of graph nodes (its first node has the family's
// anchor op), checks the shapes, types and device, and launches one kernel for the whole run. A family can also
// write an "activation image": the input of the next quantized matmul in the layout that matmul reads (now the
// q8_1 MMQ tiles), next to its float output, so the matmul skips its own quantize kernel.
//
// Where it hooks into upstream ggml-cuda (all hooks are one or two lines marked "LocalAI 0134"):
//   H1 fusion.cu     top of ggml_cuda_try_fuse():     localai_pf_try_fuse()
//   H2 ggml-cuda.cu  graph_optimize:                  localai_pf_optimize() reserves the image scratch
//   H3 mmq.cu        dense quantize of src1:          localai_pf_image_lookup()
//   H4 mmq.cu        MUL_MAT_ID quantize of src1:     localai_pf_image_gather()
//   H5 ggml-cuda.cu  MUL_MAT, MUL_MAT_ID, GDN:        localai_pf_provide() (providers: whole-op kernels)
//   H6 common.cuh    ggml_backend_cuda_context:       one opaque pointer, localai_pf
//   H7 ggml-cuda.cu  end of graph_compute, destructor: localai_pf_end_compute(), localai_pf_free()
//   H8 ggml-cuda.cu  get_proc_address:                ggml_backend_localai_pf_report (and a row in the 0090 report)
//
// Images live in a scratch that graph_optimize reserves through the scheduler (add_scratch), from the producer to
// the last reader, the mechanism of upstream's convert scratch (#34122, [TAG_CONVERT_SCRATCH]). They are valid only
// in the graph_compute call that wrote them. A graph computed without the scheduler (test-backend-ops) has no
// graph_optimize: then the image comes from the CUDA pool and is freed at the end of graph_compute.
//
// Switches:
//   LLAMA_LOCALAI_PREFILL_FUSION   auto (unset), 1/on, 0/off. The model option localai_prefill_fusion sets it.
//                                  It covers the EXACT families only. auto runs the EXACT families that are marked
//                                  auto_on, on the devices where the framework was measured (GB10, Thor).
//   LLAMA_LOCALAI_PF_<NAME>        0/1 per family, for A/B runs only (no model option). Wins over the above.
//   A NUMERICS family (it changes the output bits) does not follow LLAMA_LOCALAI_PREFILL_FUSION: it names its own
//   env variable and model option in its switch, and the change that adds the family adds that option (Go table, C++ table,
//   locales, docs, e2e), as for any other patch switch.
//   LLAMA_LOCALAI_PF_TRACE=1       log each fire and each image read (stderr), for checks.
//
// A family file (localai-pf-fam-<name>.cu) defines one function `void localai_pf_family_<name>(void)` that calls
// localai_pf_register(). prepare.sh lists the family files in localai-pf-families.inc, so the registry calls each
// one; a static library would drop a file that nothing references. Families must assert LOCALAI_PF_API.

#include "common.cuh"
#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <string>

#define LOCALAI_PF_API 1

// exactness class
enum localai_pf_class {
    LOCALAI_PF_EXACT    = 0, // bit-identical to the unfused path in the same binary (PF_*_EXACT test cases)
    LOCALAI_PF_SHAPE    = 1, // changes the batch shape only, like a different ubatch
    LOCALAI_PF_NUMERICS = 2, // changes the rounding: its own switch and model option, KLD gate
};

// image formats. The q8_1 MMQ values follow upstream #34719 (GGML_CUDA_CONVERT_FORMAT_MMQ_Q8_1 + mmq_q8_1_ds_layout),
// so the lookup can move onto upstream's ggml_cuda_convert_lookup once the pin carries it.
enum localai_pf_format : int32_t {
    LOCALAI_PF_FMT_NONE      = 0,
    LOCALAI_PF_FMT_MMQ_Q8_1  = 1 << 16,                   // + mmq_q8_1_ds_layout: block_q8_1_mmq tiles of 128 values
    LOCALAI_PF_FMT_MMQ_NVFP4 = LOCALAI_PF_FMT_MMQ_Q8_1 + 16, // reserved: FP4 MMQ tiles and column scales
    LOCALAI_PF_FMT_I8_ROW    = LOCALAI_PF_FMT_MMQ_Q8_1 + 32, // reserved: int8 rows with a float scale per row
};

static inline int32_t localai_pf_fmt_mmq_q8_1(const int ds_layout) {
    return LOCALAI_PF_FMT_MMQ_Q8_1 + ds_layout;
}

struct localai_pf_switch {
    const char * env;     // LLAMA_LOCALAI_PF_<NAME> (EXACT: A/B only) or the family's own variable (NUMERICS)
    const char * option;  // NUMERICS: its model option; EXACT: nullptr (they follow localai_prefill_fusion)
    bool         auto_on; // on when the switch is auto, on the auto devices
};

// what a family's match found for the run of nodes at `first`
struct localai_pf_plan {
    int                 nodes     = 0;       // nodes the fused launch covers: first .. first + nodes - 1
    const ggml_tensor * image_src = nullptr; // the tensor whose image the family writes (its readers' src1, or a view of it)
    int32_t             format    = LOCALAI_PF_FMT_NONE;
    size_t              nbytes    = 0;       // image size, 0: no image
    int                 last      = -1;      // the last node that may read the image
};

struct localai_pf_family {
    const char *      name;     // lower case, [a-z0-9_]; the A/B variable is LLAMA_LOCALAI_PF_<NAME upper case>
    ggml_op           anchor;   // op of the first node: the dispatcher calls match() only there
    localai_pf_class  cls;
    localai_pf_switch sw;
    int               priority; // higher first, among the families of one anchor
    // the device can run the kernels (compute capability, from ggml_cuda_info())
    bool (*device_ok)(int cc);
    // the run at node i matches; fills the plan. Called by graph_optimize (to reserve the image) and before each launch.
    bool (*match)(const ggml_cgraph * cgraph, int i, int cc, localai_pf_plan * plan);
    // launches the fused kernel; image: where to write the image (plan.nbytes bytes), or nullptr. Returns the number
    // of nodes after i it consumed (plan.nodes - 1), or -1 to decline (then the upstream path runs).
    int (*launch)(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, const localai_pf_plan & plan, void * image);
};

// a provider computes one whole op (MUL_MAT, MUL_MAT_ID, GATED_DELTA_NET) with its own kernel
struct localai_pf_provider {
    const char *      name;
    ggml_op           op;
    localai_pf_class  cls;
    localai_pf_switch sw;
    int               priority;
    bool (*device_ok)(int cc);
    // returns -1: not taken, 0: computed dst, 1: computed dst and applied the weight scale (src scale 0)
    int (*run)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

// registration, from a family file's localai_pf_family_<name>() (see above)
void localai_pf_register(const localai_pf_family & family);
void localai_pf_register_provider(const localai_pf_provider & provider);

// ---- for family kernels: helpers over upstream internals, kept here so families compile across pin bumps ----

// the tensor whose data a matmul's src1 reads: src1, or the source of a view/reshape of all of it
const ggml_tensor * localai_pf_view_source(const ggml_tensor * t);

// the dense full-MMQ path of ggml_cuda_mul_mat will run this MUL_MAT and quantize its src1 to q8_1 MMQ tiles
bool localai_pf_mmq_dense_reads_q8_1(const ggml_tensor * mm, int cc);
// the MMQ path of ggml_cuda_mul_mat_id will run this MUL_MAT_ID and quantize its src1 to q8_1 MMQ tiles
bool localai_pf_mmq_id_reads_q8_1(const ggml_tensor * mm, int cc);
// the mmq_q8_1_ds_layout the MMQ kernels of a weight type read
int localai_pf_mmq_ds_layout(ggml_type type_src0);

// bytes of a q8_1 MMQ image of nrows rows of ncols values (ncols % 512 == 0), with the padding a tile may read past the end
size_t localai_pf_mmq_q8_1_nbytes(int64_t ncols, int64_t nrows);

// the last node a fused reader at node j may still read its src1 from (it can write the dst of later nodes)
int localai_pf_reader_chain_end(const ggml_cgraph * cgraph, int j);

// ---- hooks, called from upstream files (see the list above) ----

struct localai_pf_state;

// H1: returns the number of nodes after i that a family consumed, 0 if none fired
int  localai_pf_try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
// H2: images allowed: graph_optimize does not reorder the nodes onto concurrent streams
void localai_pf_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params, bool images);
// H3: the image of src1 in a format, written in this graph_compute call, or nullptr
const void * localai_pf_image_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int32_t format);
// H4: MUL_MAT_ID: copy the image rows of src1 into the gathered MMQ src1 (the layout quantize_mmq_q8_1 writes with ids,
// or with the token-to-slot scatter when inverse is set). Returns false if there is no image (then quantize as usual).
bool localai_pf_image_gather(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int32_t format, const int32_t * ids_src1,
                             bool inverse, int64_t n_expert_used, void * dst, int64_t ne11_flat, int64_t ne10_padded, cudaStream_t stream);
// H5
extern bool localai_pf_has_providers; // set once a provider registered
int  localai_pf_provide_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
static inline int localai_pf_provide(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return localai_pf_has_providers ? localai_pf_provide_impl(ctx, dst) : -1;
}
// H7
void localai_pf_end_compute(ggml_backend_cuda_context * ctx);
void localai_pf_free(localai_pf_state * state);
// H8: JSON {"api":1,"mode":"auto"|"on"|"off","families":[{"name","class","enabled","planned","fired","image_reads"}...]},
// fresh on each call; for one device the name of the first CUDA device that ran a graph
const char * ggml_backend_localai_pf_report(void);
// the row of the 0090 patch report: state on/off/not_used and a detail line
const char * localai_pf_report_state(int device, std::string & detail);
