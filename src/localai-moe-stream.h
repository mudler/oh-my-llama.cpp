// LocalAI: MoE expert streaming engine (patches/0082).
//
// With the disk-backed host tier of the MoE cache (ggml-org/llama.cpp#33248,
// patches/0080) the routed expert tensors are never loaded: they stay in the
// GGUF files. Ubatches above 32 tokens (prompt processing) do not use the
// cache slots; the scheduler copy callback uploads every expert the ubatch
// uses from the lazy mapping, so the kernel faults the bytes in one page at a
// time on a single thread. The engine takes these uploads: it reads the
// ranges with a pool of threads (pread, or direct I/O when the page cache
// cannot hold the experts) into a small pinned staging buffer and uploads
// from there. The bytes are the same, so the result is the same.
//
// Switch: LLAMA_LOCALAI_MOE_STREAM=0 (model option localai_moe_stream:false)
// runs the upstream upload. Tuning, read once: LLAMA_LOCALAI_MOE_STREAM_DIRECT
// (auto|on|off), LLAMA_LOCALAI_MOE_STREAM_IO_THREADS (6),
// LLAMA_LOCALAI_MOE_STREAM_STAGING_MIB (64, two buffers),
// LLAMA_LOCALAI_MOE_STREAM_PIECE_KIB (4096), LLAMA_LOCALAI_MOE_STREAM_LOG=1
// (one line per upload).
#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>

struct llama_model;

// The engine switch (LLAMA_LOCALAI_MOE_STREAM, read once): false runs the
// upstream code, here and in fit_stream (common/localai-moe-stream-fit.cpp).
LLAMA_API bool localai_moe_stream_enabled(void);

// Set by fit_stream when it streams the host weights from the mapped file
// (no host buffer) with the host tier of the MoE cache on: the host tier stays
// in pinned memory although the model has no_host set.
LLAMA_API void localai_moe_stream_set_pinned_host_tier(bool on);
bool localai_moe_stream_pinned_host_tier(void);

// Called by the scheduler copy callback for a range [offset, offset + size)
// of dst, the device copy of src. Returns true when the engine takes the
// upload (src is a file-backed expert tensor and the engine is on); the
// caller must not upload the range then. The upload happens in
// localai_moe_stream_flush().
bool localai_moe_stream_defer(const llama_model & model, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size);

// Reads the ranges taken by localai_moe_stream_defer() since the last flush
// and queues their upload on backend. Returns once the uploads are queued.
void localai_moe_stream_flush(ggml_backend_t backend);

// patches/0084: waits for the reads of the next layer's experts and forgets the
// prefetch slots. Called when a context is freed: the model may go next.
// Switch: LLAMA_LOCALAI_MOE_PREFETCH (auto|on|off).
void localai_moe_stream_drain(void);

// patches/0084: the memory the prefetch slots may take (LLAMA_LOCALAI_MOE_PREFETCH_MIB),
// 0 when the read-ahead is off. fit_stream takes it from the tiers of the MoE cache.
LLAMA_API size_t localai_moe_stream_prefetch_bytes(void);
LLAMA_API void   localai_moe_stream_set_prefetch_bytes(size_t n);

// patches/0091: the MoE cache starts empty, so the first prompts read every
// expert they use from the model file. At load, count_usage(ctx, true) makes
// the next large batch count the experts each layer selects and copy the most
// used ones, on the device, into the slots of the cache (the same share of the
// slots per layer). count_usage(ctx, false) stops; preload_stats() returns
// the bytes copied, 0 without a MoE cache.
LLAMA_API void   localai_moe_cache_count_usage(struct llama_context * ctx, bool on);
LLAMA_API size_t localai_moe_cache_preload_stats(struct llama_context * ctx, size_t * n_experts);
