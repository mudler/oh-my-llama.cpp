// LocalAI: fit_stream, the part of the memory fit that looks at host memory
// (patches/0061).
//
// Upstream's fit (common/fit.cpp) checks only the free memory of the GPUs and
// assumes that host memory is unlimited. After it ran, fit_stream:
//   1. reserves a MoE expert cache (moe_cache_size) and fits again, when expert
//      weights stay in host memory and no cache is set;
//   2. when the weights, context and compute buffers in host memory do not fit
//      in the available RAM (MemAvailable and the cgroup limit, less 2 GiB),
//      maps the model file and keeps the host weights in the mapping (no
//      repack, no pinned host buffer), so the kernel reads them on demand
//      instead of the load running out of memory; the loader then maps the
//      expert tensors with random access advice (src/localai-stream.h);
//   3. records what it did in common_params::localai_fit.
// Switch: common_params::localai_fit_stream (0 off, 1 auto, 2 on; -1 is unset: the
// environment variable LLAMA_LOCALAI_FIT_STREAM gives the default, then auto). The
// field wins over the environment.
//   auto  streams only when the host weights do not fit in the available RAM
//   on    always streams the host weights
//   off   neither streams nor lets the kernel page the model in from disk: a load whose
//         host weights do not fit in the available RAM is refused with a message
//         (localai_fit.refusal). A model that fits is loaded as upstream does.
// Nothing here writes to disk: the model file is only read.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>

struct common_params;

enum localai_fit_stream_mode {
    LOCALAI_FIT_STREAM_OFF  = 0,
    LOCALAI_FIT_STREAM_AUTO = 1, // stream only when the host weights do not fit in RAM
    LOCALAI_FIT_STREAM_ON   = 2, // always stream the host weights
};

// parses off|auto|on (also 0|false as off, 1|true as on); -1 for anything else
int localai_fit_stream_from_str(const std::string & value);

// runs after common_fit_params() in common_fit_apply()
void localai_fit_auto_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams, int mode);

// Try the bundled engram placement before the general fit changes the request.
bool localai_try_engram(common_params & params, llama_model_params & mparams, llama_context_params & cparams, int mode);

int localai_resolve_fit_stream(const common_params & params);
