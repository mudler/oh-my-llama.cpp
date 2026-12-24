// LocalAI: expert-keyed read-ahead for MoE weights streamed from a mapped
// file (patches/0061).
//
// When the host weights do not fit in RAM, LocalAI's fit_stream maps the model
// and the loader marks the expert tensors MADV_RANDOM, so a page fault reads
// one page. Before a CPU MUL_MAT_ID, this asks the kernel to read the selected
// experts of the op, all at once, in 128 KiB steps (one large WILLNEED range
// is cut to the read-ahead window, see ggml-org/llama.cpp#32515). Only hints:
// the result is the same. Switch: LLAMA_LOCALAI_EXPERT_READAHEAD=1, which
// fit_stream sets when it streams; unset or 0 is the upstream path.
#pragma once

#include <stdint.h>

#if defined(__linux__)
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

static int localai_expert_readahead_on(void) {
    static atomic_int state = -1;
    int s = atomic_load(&state);
    if (s < 0) {
        const char * e = getenv("LLAMA_LOCALAI_EXPERT_READAHEAD");
        s = e != NULL && atoi(e) > 0;
        atomic_store(&state, s);
    }
    return s;
}

// counts[e] > 0 for the experts the op uses; expert e is bytes [e*nb2, (e+1)*nb2) of data
static void localai_expert_readahead(const void * data, size_t nb2, const int64_t * counts, int n_as) {
    if (data == NULL || !localai_expert_readahead_on()) {
        return;
    }
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t step = 128 * 1024;
    for (int e = 0; e < n_as; e++) {
        if (counts[e] == 0) {
            continue;
        }
        const uintptr_t end = (uintptr_t) data + (uintptr_t) e * nb2 + nb2;
        for (uintptr_t p = ((uintptr_t) data + (uintptr_t) e * nb2) & ~(page - 1); p < end; p += step) {
            const uintptr_t len = end - p < step ? end - p : step;
            madvise((void *) p, len, MADV_WILLNEED);
        }
    }
}
#else
static void localai_expert_readahead(const void * data, size_t nb2, const int64_t * counts, int n_as) {
    (void) data; (void) nb2; (void) counts; (void) n_as;
}
#endif
