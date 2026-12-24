// LocalAI: fit_stream turns on the MoE streaming tiers (patches/0083).
//
// When fit_stream (common/localai-fit-auto.cpp, patches/0061) streams a MoE
// model with a GPU and a MoE cache, the disk-backed host tier of the cache
// (ggml-org/llama.cpp#33248, patches/0080) replaces the plain mapping: the
// routed experts stay in the GGUF files, the host tier (pinned RAM) and the
// device tier (the MoE cache) hold the experts in use, and prompts are read
// in large ubatches (each expert once per layer and ubatch, patches/0082).
// The decisions are in moe_stream_policy.h (unit tested). Off with
// LLAMA_LOCALAI_MOE_STREAM=0 (then fit_stream streams from the plain mapping
// as before). LLAMA_LOCALAI_MOE_STREAM_UBATCH sets the prompt ubatch (4096,
// 0 keeps the configured one).
#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

struct common_params;
struct localai_fit_report;

// The devices a load will use, chosen the way llama_model_load does it: the
// list in the model parameters when there is one, else every GPU, and the
// integrated GPUs only when there is no discrete GPU (src/llama.cpp). An
// integrated GPU next to a discrete one does not run the model.
std::vector<ggml_backend_dev_t> localai_fit_devices(const llama_model_params & mparams);

// True when the device takes its memory out of the system RAM: Apple silicon,
// and an integrated GPU whose reported memory fits in the RAM the OS sees
// (moe_stream_policy.h, igpu_shares_system_ram). An integrated GPU with a
// memory of its own (a large BIOS carve-out) and every discrete GPU: false.
bool localai_device_shares_ram(ggml_backend_dev_t dev);

// RAM available where /proc/meminfo is missing: on macOS the free, inactive,
// purgeable and speculative pages. -1 elsewhere (unknown).
int64_t localai_moe_stream_ram_available_os();

// True when the engine is on, the model has routed experts and the GPU of the
// load shares the RAM (an integrated GPU, Apple silicon). fit_stream then
// checks the RAM even when the fit put every layer on the GPU: such a GPU
// allocates from the RAM, and the free memory it reports does not see a
// cgroup limit or what the rest of the system uses.
bool localai_moe_stream_check_igpu(const common_params & params, const llama_model_params & mparams);

// Called at the start of each fit: clears what the previous load set (the
// pinned host tier with mapped host weights).
void localai_moe_stream_fit_reset(void);

// Runs in the streaming branch of fit_stream, after the MoE cache reservation.
// Returns true when the host tier is on: the load then keeps the pinned host
// buffers and repacking, since the experts no longer go through them.
bool localai_moe_stream_fit(common_params & params, llama_model_params & mparams, llama_context_params & cparams,
        int64_t ram_avail, ggml_log_level log_level, localai_fit_report & r);
