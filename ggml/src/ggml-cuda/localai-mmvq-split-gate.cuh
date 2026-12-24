#pragma once

// LocalAI: the separate gate weight loop of the small-k quantized mat-vec kernel (MMVQ) is in the pin since
// ggml-org/llama.cpp#33019 and runs unconditionally. This header stays so that the patch report (0090, 0092) and the
// option name keep working: the switch no longer changes anything and always reports on.

#include "common.cuh"

static bool localai_split_gate_enabled(const int device, const ggml_tensor * weights = nullptr, bool indexed = false) {
    GGML_UNUSED(device);
    GGML_UNUSED(weights);
    GGML_UNUSED(indexed);
    return true;
}
