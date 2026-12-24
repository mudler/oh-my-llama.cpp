#pragma once

// LocalAI 0134: the per-context state of the prefill framework, private to localai-pf-*.cu (see localai-pf.cuh).

#include "localai-pf.cuh"

#include <cstdint>
#include <unordered_map>
#include <vector>

struct localai_pf_state {
    int  device = 0;
    int  cc     = 0;
    bool active = false;               // a family or provider is on for this device
    std::vector<bool> family_on;       // by registry index
    std::vector<bool> provider_on;
    int64_t optimize_calls = 0;        // 0: the graphs of this context are computed without the scheduler

    // images written in the current graph_compute call, by the tensor they are an image of
    struct image {
        const void * data;
        int32_t      format;
        int64_t      nrows;
        int64_t      ne0;
        int          family;
    };
    std::unordered_map<const ggml_tensor *, image> written;

    // images taken from the CUDA pool (graphs computed without the scheduler), freed at the end of graph_compute
    struct pooled {
        ggml_cuda_pool * pool;
        void *           ptr;
        size_t           size;
    };
    std::vector<pooled> pool;
};

// localai-pf-image.cu
void * localai_pf_image_pool_alloc(ggml_backend_cuda_context & ctx, localai_pf_state * st, size_t nbytes);
void   localai_pf_image_pool_release_last(localai_pf_state * st);
void   localai_pf_image_written(localai_pf_state * st, const ggml_tensor * src, const void * data, int32_t format, int family);
void   localai_pf_image_clear(localai_pf_state * st);

// localai-pf-registry.cu
void   localai_pf_note_image_read(localai_pf_state * st, int family, const ggml_tensor * reader);
