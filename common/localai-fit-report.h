// LocalAI: a record of what --fit decided for a load (patches/0060).
//
// common_fit_apply() fills common_params::localai_fit, so the caller can read
// the outcome after common_init_from_params() instead of parsing log lines.
// It only records: it changes no decision of the fit.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct localai_fit_report {
    bool        ran             = false; // fit_params was on and the fit ran
    int         status          = -1;    // common_params_fit_status: 0 success, 1 failure, 2 error
    std::string message;                 // why the fit gave up (status 1 or 2), empty on success
    int32_t     n_gpu_layers_in = 0;     // n_gpu_layers before the fit (-1 = auto)
    int32_t     n_gpu_layers    = 0;     // n_gpu_layers after the fit (-1 = auto: all layers)
    uint32_t    n_ctx_in        = 0;     // context size before the fit (0 = from the model)
    uint32_t    n_ctx           = 0;     // context size after the fit
    uint32_t    n_ctx_loaded    = 0;     // context size of the context that was created
    std::vector<float> tensor_split;     // tensor_split after the fit (layer counts when the fit placed layers)
    std::vector<std::pair<std::string, bool>> overrides; // tensor buffer type overrides after the fit: pattern, to host memory

    // fit_stream (patches/0061, common/localai-fit-auto.cpp)
    std::string fit_stream;               // off, auto or on; empty without 0061
    int64_t     moe_cache_mib    = 0;     // MoE cache size in use
    bool        moe_cache_auto   = false; // the MoE cache size was chosen by fit_stream
    std::string load_mode;                // load mode after fit_stream
    bool        repack           = true;  // weight repacking (extra buffer types)
    bool        no_host          = false; // host weights bypass the pinned host buffer
    int64_t     host_weights_mib = -1;    // weights + context + compute in host memory, -1 = not measured
    int64_t     ram_avail_mib    = -1;    // RAM available to this process, -1 = unknown
    bool        streaming        = false; // the host weights are read from the mapped file on demand
    std::vector<std::string> reasons;     // why fit_stream changed what it changed
    std::string refusal;                  // fit_stream off: why the load was refused (host weights do not fit in RAM)

    // MoE streaming tiers (patches/0083, common/localai-moe-stream-fit.cpp)
    int64_t     moe_cache_host_mib = 0;   // host tier of the MoE cache: routed experts read from the model file, 0 = off
    int32_t     n_ubatch           = 0;   // prompt ubatch set for streaming, 0 = unchanged
};

// The reason of the last fit that gave up on this thread. fit.cpp sets it where
// it catches the exception that ends the fit.
inline std::string & localai_fit_last_message() {
    static thread_local std::string message;
    return message;
}

inline void localai_fit_report_begin(localai_fit_report & r,
        const llama_model_params & mparams, const llama_context_params & cparams) {
    r = localai_fit_report{};
    r.ran             = true;
    r.n_gpu_layers_in = mparams.n_gpu_layers;
    r.n_ctx_in        = cparams.n_ctx;
    localai_fit_last_message().clear();
}

inline void localai_fit_report_end(localai_fit_report & r, int status,
        const llama_model_params & mparams, const llama_context_params & cparams,
        const float * tensor_split, const llama_model_tensor_buft_override * overrides) {
    r.status       = status;
    r.message      = localai_fit_last_message();
    r.n_gpu_layers = mparams.n_gpu_layers;
    r.n_ctx        = cparams.n_ctx;
    r.tensor_split.assign(tensor_split, tensor_split + llama_max_devices());
    for (const auto * o = overrides; o != nullptr && o->pattern != nullptr; o++) {
        r.overrides.emplace_back(o->pattern, o->buft != nullptr && ggml_backend_buft_is_host(o->buft));
    }
}
