// LocalAI: release the page cache copy of the weights after a buffered load (patches/0020).
#pragma once

#include "llama-mmap.h"

#include "ggml-backend.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __linux__
#    include <fcntl.h>
#endif

// Switch LLAMA_LOCALAI_DROP_PAGE_CACHE, read once. 0 = off (upstream behaviour), anything else or unset = on for
// models loaded with read() into buffers of an integrated GPU, where the page cache copy of the file and the
// device copy of the weights are two copies in the same physical memory.
static inline bool localai_page_cache_drop_enabled() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_LOCALAI_DROP_PAGE_CACHE");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return on;
}

// true when one of the buffers the weights are loaded into belongs to an integrated GPU
static inline bool localai_page_cache_unified(const std::vector<ggml_backend_buffer_t> & bufs) {
    for (ggml_backend_buffer_t buf : bufs) {
        ggml_backend_dev_t dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return true;
        }
    }
    return false;
}

// Drop the cached pages of [offset, offset + len) of a file that was read with buffered I/O. Only a hint: pages
// that are mapped or dirty stay, and a failure is ignored.
static inline void localai_page_cache_drop(const llama_file & file, size_t offset, size_t len) {
#ifdef __linux__
    if (!file.has_direct_io()) {
        posix_fadvise(file.file_id(), (off_t) offset, (off_t) len, POSIX_FADV_DONTNEED);
    }
#else
    (void) file; (void) offset; (void) len;
#endif
}
