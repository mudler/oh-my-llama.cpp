#pragma once

// LocalAI: switch of the q4_0 row converter of the sparse flash attention decode (0094).
//
// Switch: LLAMA_LOCALAI_FA_Q4_0_ROWS, read once. Unset or 1 = on, 0 = ggml_get_to_fp16_rows_cuda has no q4_0
// converter, as upstream, and a q4_0 K/V cache takes the dense vec kernel.

#include <cstdlib>

static inline bool localai_fa_q4_0_rows_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_FA_Q4_0_ROWS");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}
