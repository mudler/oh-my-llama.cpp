// LocalAI: MoE expert streaming engine (patches/0082). See localai-moe-stream.h.
#include "localai-moe-stream.h"

#include "localai-stream.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "moe_stream_io.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/param.h>
#include <unistd.h>
#endif

namespace {

using namespace localai_moe_stream;

struct config {
    bool   enabled   = true;
    mode   direct    = mode::automatic;
    int    n_threads = 6;
    size_t staging   = 64u << 20;
    size_t piece     = 4u << 20;
    bool   log       = false;
};

long env_long(const char * value, long def, long lo, long hi) {
    if (value == nullptr || *value == '\0') {
        return def;
    }
    char * end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || v < lo || v > hi) {
        LLAMA_LOG_WARN("localai_moe_stream: ignoring invalid value '%s'\n", value);
        return def;
    }
    return v;
}

const config & cfg() {
    static const config c = [] {
        config c;
        if (const char * e = getenv("LLAMA_LOCALAI_MOE_STREAM")) {
            c.enabled = parse_mode(e) != mode::off;
        }
        if (const char * e = getenv("LLAMA_LOCALAI_MOE_STREAM_DIRECT")) {
            const mode m = parse_mode(e);
            if (m == mode::invalid) {
                LLAMA_LOG_WARN("localai_moe_stream: ignoring invalid direct I/O mode '%s'\n", e);
            } else {
                c.direct = m;
            }
        }
        c.n_threads = (int) env_long(getenv("LLAMA_LOCALAI_MOE_STREAM_IO_THREADS"), c.n_threads, 1, 64);
        c.staging   = (size_t) env_long(getenv("LLAMA_LOCALAI_MOE_STREAM_STAGING_MIB"), (long) (c.staging >> 20), 1, 4096) << 20;
        c.piece     = (size_t) env_long(getenv("LLAMA_LOCALAI_MOE_STREAM_PIECE_KIB"), (long) (c.piece >> 10), 64, 1 << 20) << 10;
        c.log       = env_long(getenv("LLAMA_LOCALAI_MOE_STREAM_LOG"), 0, 0, 1) != 0;
        return c;
    }();
    return c;
}

constexpr uint64_t direct_align = 4096;

// a file of the model as the engine reads it
struct file_entry {
    const llama_file * file = nullptr;
    int  fd_direct = -1; // O_DIRECT (Linux) or F_NOCACHE (macOS) descriptor, -1 for buffered reads
    bool aligned   = false; // the direct descriptor needs aligned offsets, lengths and buffers
};

uint64_t physical_memory() {
#if defined(__linux__) || defined(__APPLE__)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page  = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page > 0) {
        return (uint64_t) pages * (uint64_t) page;
    }
#endif
    return 0;
}

// opens a second descriptor of the file that skips the page cache, -1 when not possible
int open_direct(const llama_file * file, bool & aligned) {
    aligned = false;
#if defined(__linux__)
    const std::string path = "/proc/self/fd/" + std::to_string(file->file_id());
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    aligned = fd >= 0;
    return fd;
#elif defined(__APPLE__)
    char path[MAXPATHLEN];
    if (fcntl(file->file_id(), F_GETPATH, path) == -1) {
        return -1;
    }
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) == -1) {
        close(fd);
        return -1;
    }
    return fd;
#else
    (void) file;
    return -1;
#endif
}

#if defined(__linux__) || defined(__APPLE__)
void pread_full(int fd, uint8_t * dst, uint64_t size, uint64_t off, uint64_t need) {
    uint64_t done = 0;
    while (done < size) {
        const ssize_t n = pread(fd, dst + done, size - done, (off_t) (off + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            throw std::runtime_error(std::string("localai_moe_stream: read error: ") + strerror(errno) +
                    " at offset " + std::to_string(off + done));
        }
        if (n == 0) {
            break; // end of file: an aligned read may ask for more than the file has
        }
        done += (uint64_t) n;
    }
    if (done < need) {
        throw std::runtime_error("localai_moe_stream: unexpected end of file at offset " + std::to_string(off + done));
    }
}
#endif

#if defined(__linux__) || defined(__APPLE__)
// per I/O thread: the aligned bounce buffer of direct reads
struct bounce {
    uint8_t * data = nullptr;
    size_t    size = 0;
    ~bounce() { std::free(data); }
    uint8_t * get(size_t n) {
        if (n > size) {
            std::free(data);
            size = (size_t) align_up(n, direct_align);
            data = (uint8_t *) aligned_alloc(direct_align, size);
            if (data == nullptr) {
                size = 0;
                throw std::bad_alloc();
            }
        }
        return data;
    }
};
#endif

void read_piece(const file_entry & f, const staged_piece & p, uint8_t * dst) {
#if defined(__linux__) || defined(__APPLE__)
    if (f.fd_direct >= 0) {
        if (!f.aligned) {
            pread_full(f.fd_direct, dst, p.size, p.file_off, p.size);
            return;
        }
        thread_local bounce b;
        const direct_span s = direct_span_for(p.file_off, p.size, direct_align);
        uint8_t * buf = b.get(s.length);
        pread_full(f.fd_direct, buf, s.length, s.begin, s.skip + p.size);
        std::memcpy(dst, buf + s.skip, p.size);
        return;
    }
#endif
    f.file->read_at(dst, p.size, p.file_off);
}

// the I/O threads; the caller runs pieces too
struct io_pool {
    explicit io_pool(int n) {
        for (int i = 0; i < n - 1; ++i) {
            threads.emplace_back([this] { worker(); });
        }
    }

    ~io_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void run(const std::vector<file_entry> & files, const std::vector<staged_piece> & pieces, uint8_t * base) {
        if (pieces.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            cur_files  = &files;
            cur_pieces = &pieces;
            cur_base   = base;
            next       = 0;
            pending    = pieces.size();
            error      = nullptr;
        }
        cv_work.notify_all();
        work();
        std::unique_lock<std::mutex> lock(mutex);
        cv_done.wait(lock, [this] { return pending == 0; });
        cur_pieces = nullptr;
        if (error) {
            std::rethrow_exception(error);
        }
    }

private:
    // runs pieces until none is left; returns at once when no run is active
    void work() {
        std::unique_lock<std::mutex> lock(mutex);
        while (cur_pieces != nullptr && next < cur_pieces->size()) {
            const staged_piece p = (*cur_pieces)[next++];
            const file_entry & f = (*cur_files)[p.file];
            uint8_t * dst = cur_base + p.staging_off;
            lock.unlock();
            std::exception_ptr e;
            try {
                read_piece(f, p, dst);
            } catch (...) {
                e = std::current_exception();
            }
            lock.lock();
            if (e && !error) {
                error = e;
            }
            if (--pending == 0) {
                cv_done.notify_all();
            }
        }
    }

    void worker() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv_work.wait(lock, [this] { return stop || (cur_pieces != nullptr && next < cur_pieces->size()); });
                if (stop) {
                    return;
                }
            }
            work();
        }
    }

    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    const std::vector<file_entry>   * cur_files  = nullptr;
    const std::vector<staged_piece> * cur_pieces = nullptr;
    uint8_t * cur_base = nullptr;
    size_t next    = 0;
    size_t pending = 0;
    std::exception_ptr error;
    bool stop = false;
};

// two staging buffers per device, in the device's pinned host memory when it has one.
// They live as long as the process: the backend of a device can be freed and made
// again by the next model load, and freeing pinned memory at exit can run after the
// device runtime has shut down.
struct staging {
    ggml_backend_buffer_t buf[2] = { nullptr, nullptr };
    size_t size = 0;
};

struct stats {
    uint64_t uploads = 0;
    uint64_t bytes   = 0;
    uint64_t pieces  = 0;
    double   read_s  = 0.0;
    double   total_s = 0.0;
};

struct engine {
    std::mutex mutex; // one upload at a time: the staging buffers and the pool are shared
    std::unique_ptr<io_pool> pool;
    std::map<ggml_backend_dev_t, staging> stagings;
    std::map<const llama_file *, file_entry> files;
    stats st;

    ~engine() {
        for (auto & it : files) {
#if defined(__linux__) || defined(__APPLE__)
            if (it.second.fd_direct >= 0) {
                close(it.second.fd_direct);
            }
#endif
        }
        if (st.uploads > 0) {
            LLAMA_LOG_INFO("localai_moe_stream: %llu large-batch uploads, %.2f GiB read in %llu pieces, %.2f s reading, %.2f s in total (%.0f MiB/s)\n",
                (unsigned long long) st.uploads, st.bytes / 1073741824.0, (unsigned long long) st.pieces, st.read_s, st.total_s,
                st.total_s > 0 ? st.bytes / 1048576.0 / st.total_s : 0.0);
        }
    }

    file_entry & entry(const llama_file * file) {
        auto it = files.find(file);
        if (it != files.end()) {
            return it->second;
        }
        file_entry f;
        f.file = file;
        const bool direct = choose_direct(cfg().direct, localai_stream_active(), file->size(), physical_memory());
        if (direct) {
            f.fd_direct = open_direct(file, f.aligned);
            if (f.fd_direct < 0) {
                LLAMA_LOG_WARN("localai_moe_stream: direct I/O is not available for a model file, reading through the page cache\n");
            }
        }
        LLAMA_LOG_INFO("localai_moe_stream: reading %.2f GiB model file with %s, %d threads\n", file->size() / 1073741824.0,
            f.fd_direct >= 0 ? (f.aligned ? "O_DIRECT" : "F_NOCACHE") : "buffered reads", cfg().n_threads);
        return files.emplace(file, f).first->second;
    }

    staging & stage(ggml_backend_dev_t dev) {
        staging & s = stagings[dev];
        if (s.size == 0) {
            ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (buft == nullptr) {
                buft = ggml_backend_cpu_buffer_type();
            }
            for (auto & b : s.buf) {
                b = ggml_backend_buft_alloc_buffer(buft, cfg().staging);
                if (b == nullptr) {
                    throw std::runtime_error("localai_moe_stream: cannot allocate the staging buffer");
                }
            }
            s.size = cfg().staging;
        }
        return s;
    }
};

engine & eng() {
    static engine e;
    return e;
}

// the ranges taken since the last flush, on the thread of the copy callback
struct pending_upload {
    ggml_backend_t backend = nullptr;
    ggml_tensor * dst = nullptr;
    std::vector<const llama_file *> files;
    std::vector<read_req> reqs;
};

thread_local pending_upload g_pending;

int file_index(pending_upload & p, const llama_file * file) {
    for (size_t i = 0; i < p.files.size(); ++i) {
        if (p.files[i] == file) {
            return (int) i;
        }
    }
    p.files.push_back(file);
    return (int) p.files.size() - 1;
}

} // namespace

bool localai_moe_stream_enabled(void) {
    return cfg().enabled;
}

static std::atomic<bool> g_pinned_host_tier{ false };

void localai_moe_stream_set_pinned_host_tier(bool on) {
    g_pinned_host_tier.store(on);
}

bool localai_moe_stream_pinned_host_tier(void) {
    return g_pinned_host_tier.load() && cfg().enabled;
}

bool localai_moe_stream_defer(const llama_model & model, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
    if (!cfg().enabled || size == 0) {
        return false;
    }
    const llama_moe_cache_source * source = model.moe_cache_source(src);
    if (source == nullptr || source->file == nullptr || source->stride != src->nb[2] || offset + size > ggml_nbytes(src) ||
            dst == nullptr || dst->data == nullptr || offset + size > ggml_nbytes(dst)) {
        return false;
    }
    pending_upload & p = g_pending;
    if (!p.reqs.empty() && (p.backend != backend || p.dst != dst)) {
        localai_moe_stream_flush(p.backend);
    }
    p.backend = backend;
    p.dst     = dst;
    p.reqs.push_back({ file_index(p, source->file), source->offset + offset, offset, size });
    return true;
}

void localai_moe_stream_flush(ggml_backend_t backend) {
    pending_upload & p = g_pending;
    if (p.reqs.empty()) {
        return;
    }
    GGML_ASSERT(p.backend == backend);
    const auto t0 = std::chrono::steady_clock::now();
    double read_s = 0.0;

    engine & e = eng();
    std::lock_guard<std::mutex> lock(e.mutex);
    if (!e.pool) {
        e.pool = std::make_unique<io_pool>(cfg().n_threads);
    }
    std::vector<file_entry> files;
    for (const llama_file * f : p.files) {
        files.push_back(e.entry(f));
    }
    const std::vector<read_req> reqs = coalesce(p.reqs);
    uint64_t bytes = 0;
    size_t n_pieces = 0;

    auto timed_read = [&](const std::vector<staged_piece> & pieces, uint8_t * base) {
        const auto r0 = std::chrono::steady_clock::now();
        try {
            e.pool->run(files, pieces, base);
        } catch (const std::exception & err) {
            GGML_ABORT("%s", err.what());
        }
        read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
        for (const auto & pc : pieces) {
            bytes += pc.size;
        }
        n_pieces += pieces.size();
    };

    ggml_tensor * dst = p.dst;
    // the device may still read the destination or the staging buffers of an earlier upload
    ggml_backend_synchronize(backend);
    if (ggml_backend_buffer_is_host(dst->buffer)) {
        // the destination is host memory: read straight into it
        for (const chunk & c : plan_chunks(reqs, UINT64_MAX, cfg().piece, 1)) {
            std::vector<staged_piece> pieces = c.pieces;
            for (auto & pc : pieces) {
                pc.staging_off = pc.dst_off;
            }
            timed_read(pieces, (uint8_t *) dst->data);
        }
    } else {
        staging & s = e.stage(ggml_backend_get_device(backend));
        const std::vector<chunk> chunks = plan_chunks(reqs, s.size, cfg().piece, direct_align);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i >= 2) {
                // the upload of chunk i - 2 reads this buffer
                ggml_backend_synchronize(backend);
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(s.buf[i % 2]);
            timed_read(chunks[i].pieces, base);
            // pieces that continue each other in the staging buffer and in dst go in one copy
            const auto & pcs = chunks[i].pieces;
            for (size_t j = 0; j < pcs.size();) {
                size_t k = j + 1;
                uint64_t n = pcs[j].size;
                while (k < pcs.size() && pcs[k].staging_off == pcs[j].staging_off + n && pcs[k].dst_off == pcs[j].dst_off + n) {
                    n += pcs[k].size;
                    k++;
                }
                ggml_backend_tensor_set_async(backend, dst, base + pcs[j].staging_off, pcs[j].dst_off, n);
                j = k;
            }
        }
    }

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    e.st.uploads++;
    e.st.bytes   += bytes;
    e.st.pieces  += n_pieces;
    e.st.read_s  += read_s;
    e.st.total_s += total_s;
    if (cfg().log) {
        LLAMA_LOG_INFO("localai_moe_stream: %s: %.1f MiB in %zu pieces, read %.1f ms, total %.1f ms (%.0f MiB/s)\n",
            dst->name, bytes / 1048576.0, n_pieces, read_s * 1e3, total_s * 1e3, total_s > 0 ? bytes / 1048576.0 / total_s : 0.0);
    }
    p.reqs.clear();
    p.files.clear();
    p.dst = nullptr;
    p.backend = nullptr;
}
