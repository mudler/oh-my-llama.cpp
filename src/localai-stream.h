// LocalAI: weight streaming hints for the model loader (patches/0061).
//
// When the memory fit decides that the host weights do not fit in the
// available RAM (common/localai-fit-auto.cpp), it maps the model and marks
// the process as streaming. The loader then maps the MoE expert tensors with
// random access advice and without MAP_POPULATE, so that the kernel reads
// only the experts in use instead of faulting the whole file in.
#pragma once

#include "llama.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

LLAMA_API void localai_stream_set_active(bool active);
LLAMA_API bool localai_stream_active(void);

// Adds the file ranges of the expert tensors of file idx to ranges (the
// ranges llama_mmap maps with random access advice and without populate).
// Map is the loader's map of tensor name to llama_tensor_weight.
template <typename Map>
void localai_stream_add_expert_ranges(const Map & weights, size_t idx, std::vector<std::pair<size_t, size_t>> & ranges) {
    for (const auto & it : weights) {
        const auto & w = it.second;
        if (w.idx == idx && it.first.find("_exps") != std::string::npos) {
            ranges.emplace_back(w.offs, w.offs + ggml_nbytes(w.tensor));
        }
    }
}
