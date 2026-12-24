#pragma once

// LocalAI (patch 0040): on RDNA3.5 (gfx115x), Q6_K matrix multiplications with 257 to 512 columns run on MMQ
// instead of dequantizing to F16 and calling hipBLAS (upstream uses hipBLAS above 256 columns).
// LLAMA_LOCALAI_RDNA35_Q6K_MMQ=0 restores the upstream choice. Read once.

#include <cstdlib>
#include <cstring>

static inline bool localai_rdna35_q6k_mmq() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_LOCALAI_RDNA35_Q6K_MMQ");
        return v == nullptr || strcmp(v, "0") != 0;
    }();
    return on;
}
