#pragma once

// LocalAI (patch 0041): on RDNA3.5 (gfx115x), prompt flash attention without GQA (one query head per K/V head,
// head size 64 or 128, F16 K/V) runs on the WMMA kernel instead of the generic tile kernel.
// LLAMA_LOCALAI_RDNA35_FA_WMMA_NOGQA=0 restores the upstream choice. Read once.

#include <cstdlib>
#include <cstring>

static inline bool localai_rdna35_fa_wmma_nogqa() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_LOCALAI_RDNA35_FA_WMMA_NOGQA");
        return v == nullptr || strcmp(v, "0") != 0;
    }();
    return on;
}
