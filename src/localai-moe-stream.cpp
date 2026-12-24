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
#include <cstdio>
#include <deque>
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
    // patches/0084: read the next layer's experts while the current layer computes
    mode   prefetch     = mode::automatic;
    int    pf_threads   = 6;
    size_t pf_bytes     = 384u << 20; // all prefetch slots together; fit_stream takes it from the tiers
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
        if (const char * e = getenv("LLAMA_LOCALAI_MOE_PREFETCH")) {
            const mode m = parse_mode(e);
            if (m == mode::invalid) {
                LLAMA_LOG_WARN("localai_moe_stream: ignoring invalid prefetch mode '%s'\n", e);
            } else {
                c.prefetch = m;
            }
        }
        c.pf_threads = (int) env_long(getenv("LLAMA_LOCALAI_MOE_PREFETCH_THREADS"), c.pf_threads, 1, 64);
        c.pf_bytes   = (size_t) env_long(getenv("LLAMA_LOCALAI_MOE_PREFETCH_MIB"), (long) (c.pf_bytes >> 20), 0, 1 << 20) << 20;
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

#if defined(__linux__)
std::string read_small_file(const char * path) {
    std::string out;
    if (FILE * fp = std::fopen(path, "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
        std::fclose(fp);
        out.assign(buf, n);
    }
    return out;
}
#endif

// the memory a buffered read can use without pushing out other memory:
// MemAvailable of /proc/meminfo (free memory plus the page cache and the other
// memory the kernel can take back), capped by the room left under the memory
// limit of our cgroup (v2) when it has one. 0 when not known (not Linux).
uint64_t available_memory() {
#if defined(__linux__)
    const uint64_t avail = parse_mem_available(read_small_file("/proc/meminfo"));
    uint64_t cg_max = 0;
    uint64_t cg_cur = 0;
    // "0::/path" is the cgroup v2 entry of /proc/self/cgroup
    const std::string self = read_small_file("/proc/self/cgroup");
    const size_t p = self.find("0::");
    if (p != std::string::npos && (p == 0 || self[p - 1] == '\n')) {
        std::string path = self.substr(p + 3);
        path = path.substr(0, path.find('\n'));
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        cg_max = parse_cgroup_bytes(read_small_file((dir + "/memory.max").c_str()));
        if (cg_max > 0) {
            cg_cur = parse_cgroup_bytes(read_small_file((dir + "/memory.current").c_str()));
        }
    }
    return usable_memory(avail, cg_max, cg_cur);
#else
    return 0;
#endif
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

// patches/0084: one slot per expert tensor kind (gate, up, down, ...). While layer l
// computes, a background reader fills the slot with experts of layer l + 1: all of
// them, or (auto) as many as the disk reads in the compute time, the ones the layer
// read most often first. The copy callback of layer l + 1 copies the experts it needs
// from the slot and reads the others. The slot holds the same file bytes, so the
// result is the same.
struct pf_slot {
    const ggml_tensor * src = nullptr; // the tensor whose experts the slot holds or is reading
    ggml_backend_buffer_t buf = nullptr;
    uint8_t * data  = nullptr;
    size_t    cap   = 0;
    uint64_t  stride = 0;
    std::vector<int64_t> pos; // per expert: its offset in data, -1 when not in the slot
    bool      busy  = false; // a read is queued or running
    bool      ready = false; // the experts in pos are in data
};

struct pf_job {
    pf_slot * slot = nullptr;
    uint64_t  bytes = 0;
    std::vector<file_entry>   files;
    std::vector<staged_piece> pieces;
};

struct prefetcher {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<pf_job> queue;
    std::vector<pf_job> held; // jobs of the next layer, queued once the last tensor of this layer is in
    std::map<const ggml_tensor *, std::vector<uint32_t>> uses; // per tensor: how often each expert was read
    std::map<std::string, pf_slot> slots;
    std::map<const ggml_tensor *, const ggml_tensor *> next_of; // cache of next_tensor()
    std::unique_ptr<io_pool> pool;
    std::thread thread;
    bool stop = false;
    // stats
    uint64_t issued = 0, served = 0, waited = 0, bytes = 0, served_bytes = 0, skipped = 0;
    double   wait_s = 0.0, read_s = 0.0;
    // what the auto rule learns, on the thread of the copy callback: the compute time
    // between two layers (from the end of the last upload of layer l to the first of
    // layer l + 1) and the read speed of the disk
    double compute_s = 0.0;  // moving average, 0 until measured
    double read_bps  = 0.0;  // moving average, 0 until measured
    double last_end  = 0.0;
    int    last_il   = -1;
    int    kinds     = 1;    // expert tensors per layer
    int    cur_kinds = 0;
    bool   kinds_known = false; // a whole layer went by

    ~prefetcher() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
        if (issued > 0) {
            LLAMA_LOG_INFO("localai_moe_stream: prefetch: %llu tensors read ahead (%.2f GiB, %.2f s reading), %llu served (%.2f GiB), %llu waited %.2f s, %llu skipped by the auto rule\n",
                (unsigned long long) issued, bytes / 1073741824.0, read_s, (unsigned long long) served, served_bytes / 1073741824.0,
                (unsigned long long) waited, wait_s, (unsigned long long) skipped);
        }
    }

    void start() {
        if (!thread.joinable()) {
            pool   = std::make_unique<io_pool>(cfg().pf_threads);
            thread = std::thread([this] { loop(); });
        }
    }

    void loop() {
        for (;;) {
            pf_job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this] { return stop || !queue.empty(); });
                if (stop) {
                    return;
                }
                job = std::move(queue.front());
                queue.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = true;
            try {
                pool->run(job.files, job.pieces, job.slot->data);
            } catch (const std::exception & err) {
                LLAMA_LOG_WARN("localai_moe_stream: prefetch failed, reading on demand: %s\n", err.what());
                ok = false;
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lock(mutex);
                job.slot->busy  = false;
                job.slot->ready = ok;
                read_s += dt;
                if (ok && dt > 0.0) {
                    note_read(job.bytes, dt);
                }
            }
            cv.notify_all();
        }
    }

    void note_read(uint64_t n, double dt) {
        if (n >= (8u << 20)) {
            const double bps = n / dt;
            read_bps = read_bps > 0.0 ? 0.7 * read_bps + 0.3 * bps : bps;
        }
    }

    // queues the held reads (a layer may end without its last expert tensor: its
    // experts were all in the device tier)
    void release_held() {
        if (!held.empty()) {
            for (pf_job & j : held) {
                queue.push_back(std::move(j));
            }
            held.clear();
            cv.notify_all();
        }
    }

    // waits until no read runs into the slot
    void wait_idle(pf_slot & s, std::unique_lock<std::mutex> & lock) {
        if (s.busy) {
            release_held();
        }
        cv.wait(lock, [&] { return !s.busy; });
    }

    // waits for all reads and forgets what the slots hold (the tensors may be freed)
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        for (auto & it : slots) {
            wait_idle(it.second, lock);
            it.second.src   = nullptr;
            it.second.ready = false;
        }
        next_of.clear();
        held.clear();
        uses.clear();
    }
};

prefetcher & pf() {
    static prefetcher p;
    return p;
}

// "blk.<il>.<kind>" -> il and kind; false for other names
bool split_layer_name(const char * name, int & il, std::string & kind) {
    int n = 0;
    if (std::sscanf(name, "blk.%d.%n", &il, &n) != 1 || n == 0) {
        return false;
    }
    kind = name + n;
    return !kind.empty();
}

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
    uint64_t buffered_bytes = 0; // the model files read through the page cache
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
        // the first read of the file, after the model and its buffers are allocated
        const uint64_t avail = available_memory();
        const direct_choice c = choose_direct(cfg().direct, localai_stream_active(), file->size(), physical_memory(),
                                              avail, buffered_bytes);
        if (c.direct) {
            f.fd_direct = open_direct(file, f.aligned);
            if (f.fd_direct < 0) {
                LLAMA_LOG_WARN("localai_moe_stream: direct I/O is not available for a model file, reading through the page cache\n");
            }
        }
        if (f.fd_direct < 0) {
            buffered_bytes += file->size();
        }
        // a warning so that the choice shows at the default verbosity: once per file
        LLAMA_LOG_WARN("localai_moe_stream: reading %.2f GiB model file with %s, %d threads (%s %s: %.2f GiB available, "
            "%.2f GiB read through the page cache, %.2f GiB margin)\n", file->size() / 1073741824.0,
            f.fd_direct >= 0 ? (f.aligned ? "O_DIRECT" : "F_NOCACHE") : "buffered reads", cfg().n_threads,
            cfg().direct == mode::automatic ? "auto," : "LLAMA_LOCALAI_MOE_STREAM_DIRECT", direct_reason_text(c.why),
            avail / 1073741824.0, (buffered_bytes - (f.fd_direct < 0 ? file->size() : 0)) / 1073741824.0,
            page_cache_margin / 1073741824.0);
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
    const ggml_tensor * src = nullptr; // patches/0084
    const llama_model * model = nullptr;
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

// patches/0084 ---------------------------------------------------------------

// fit_stream turns the read-ahead off when the device tier has no room for the slots
std::atomic<int64_t> g_pf_bytes{ -1 };

size_t pf_bytes() {
    const int64_t v = g_pf_bytes.load();
    return v >= 0 ? (size_t) v : cfg().pf_bytes;
}

bool prefetch_on() {
    return cfg().enabled && cfg().prefetch != mode::off && pf_bytes() > 0;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// measures the compute between two layers: the time from the end of the last upload
// of layer l to the first upload of layer l + 1
void note_layer_start(const pending_upload & p) {
    int il = 0;
    std::string kind;
    if (!split_layer_name(p.src->name, il, kind)) {
        return;
    }
    prefetcher & P = pf();
    std::lock_guard<std::mutex> lock(P.mutex);
    if (il == P.last_il) {
        P.cur_kinds++;
        P.kinds = std::max(P.kinds, P.cur_kinds);
        return;
    }
    if (P.last_il >= 0) {
        P.kinds_known = true;
    }
    if (P.last_il >= 0 && il > P.last_il && P.last_end > 0.0) {
        const double c = now_s() - P.last_end;
        P.compute_s = P.compute_s > 0.0 ? 0.7 * P.compute_s + 0.3 * c : c;
    }
    P.last_il   = il;
    P.cur_kinds = 1;
}

// the same kind of expert tensor in the next layer that has one, if it is file-backed
const ggml_tensor * next_tensor(prefetcher & P, const llama_model & model, const ggml_tensor * src) {
    auto it = P.next_of.find(src);
    if (it != P.next_of.end()) {
        return it->second;
    }
    const ggml_tensor * next = nullptr;
    int il = 0;
    std::string kind;
    if (split_layer_name(src->name, il, kind)) {
        for (int d = 1; d <= 4 && next == nullptr; ++d) {
            const std::string name = "blk." + std::to_string(il + d) + "." + kind;
            const ggml_tensor * t = model.get_tensor(name.c_str());
            const llama_moe_cache_source * so = t ? model.moe_cache_source(t) : nullptr;
            if (so != nullptr && so->file != nullptr && so->stride == t->nb[2]) {
                next = t;
            }
        }
    }
    P.next_of[src] = next;
    return next;
}

// counts the experts a layer read (the ones it used that are not in the device tier of
// the cache), to pick what to read ahead next time
void note_uses(const pending_upload & p, const std::vector<read_req> & reqs) {
    const uint64_t stride = p.src->nb[2];
    const int64_t  n      = p.src->ne[2];
    prefetcher & P = pf();
    std::lock_guard<std::mutex> lock(P.mutex);
    std::vector<uint32_t> & u = P.uses[p.src];
    u.resize(n, 0);
    for (const read_req & r : reqs) {
        for (int64_t e = r.dst_off / stride; e < n && (uint64_t) e * stride < r.dst_off + r.size; ++e) {
            const uint64_t a = std::max<uint64_t>(r.dst_off, e * stride), b = std::min<uint64_t>(r.dst_off + r.size, (e + 1) * stride);
            if (b - a >= stride / 2) {
                u[e]++;
            }
        }
    }
}

// copies the parts of the ranges that the slot holds; returns the parts the caller
// must read (all of reqs when the slot does not hold src)
std::vector<read_req> serve_from_slot(const pending_upload & p, const std::vector<read_req> & reqs, uint64_t & bytes, bool & served) {
    served = false;
    int il = 0;
    std::string kind;
    if (!split_layer_name(p.src->name, il, kind)) {
        return reqs;
    }
    prefetcher & P = pf();
    std::unique_lock<std::mutex> lock(P.mutex);
    auto it = P.slots.find(kind);
    if (it == P.slots.end() || it->second.src != p.src) {
        return reqs;
    }
    pf_slot & s = it->second;
    if (s.busy) {
        const auto t0 = std::chrono::steady_clock::now();
        P.wait_idle(s, lock);
        P.waited++;
        P.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (!s.ready || s.src != p.src) {
        return reqs;
    }
    // only this thread queues reads into the slot, so it stays as it is below
    lock.unlock();
    const bool host = ggml_backend_buffer_is_host(p.dst->buffer);
    const uint64_t stride = s.stride;
    const int64_t  n      = (int64_t) s.pos.size();
    std::vector<read_req> rest;
    uint64_t from_slot = 0;
    for (const read_req & r : reqs) {
        uint64_t off = r.dst_off;
        const uint64_t end = r.dst_off + r.size;
        while (off < end) {
            const int64_t  e   = (int64_t) (off / stride);
            const uint64_t seg = std::min<uint64_t>(end, (uint64_t) (e + 1) * stride) - off;
            if (e < n && s.pos[e] >= 0) {
                const uint8_t * from = s.data + s.pos[e] + (off - (uint64_t) e * stride);
                if (host) {
                    std::memcpy((uint8_t *) p.dst->data + off, from, seg);
                } else {
                    ggml_backend_tensor_set_async(p.backend, p.dst, from, off, seg);
                }
                from_slot += seg;
            } else if (!rest.empty() && rest.back().file == r.file && rest.back().dst_off + rest.back().size == off &&
                       rest.back().file_off + rest.back().size == r.file_off + (off - r.dst_off)) {
                rest.back().size += seg;
            } else {
                rest.push_back({ r.file, r.file_off + (off - r.dst_off), off, seg });
            }
            off += seg;
        }
    }
    if (!host && from_slot > 0) {
        // the slot is refilled right after this
        ggml_backend_synchronize(p.backend);
    }
    bytes += from_slot;
    lock.lock();
    if (from_slot > 0) {
        served = true;
        P.served++;
        P.served_bytes += from_slot;
    }
    return rest;
}

// prepares the read of the next layer's tensor of the same kind into the slot; the read
// starts once the last expert tensor of this layer is in, so that it does not slow the
// reads of this layer
void prefetch_next(engine & e, const pending_upload & p) {
    if (p.model == nullptr) {
        return;
    }
    int il = 0;
    std::string kind;
    if (!split_layer_name(p.src->name, il, kind)) {
        return;
    }
    prefetcher & P = pf();
    P.start();
    std::unique_lock<std::mutex> lock(P.mutex);
    const bool last = P.cur_kinds >= P.kinds;
    const ggml_tensor * next = next_tensor(P, *p.model, p.src);
    if (next != nullptr) {
        const uint64_t stride = next->nb[2];
        const int64_t  n      = next->ne[2];
        // the slots share LLAMA_LOCALAI_MOE_PREFETCH_MIB; nothing before the number of
        // expert tensors per layer is known
        uint64_t budget = P.kinds_known ? std::min<uint64_t>(ggml_nbytes(next), pf_bytes() / std::max(1, P.kinds)) : 0;
        if (budget > 0 && cfg().prefetch == mode::automatic) {
            // as much as the disk reads while the layer computes: what is read on top
            // waits for the disk anyway
            if (P.compute_s <= 0.0 || P.read_bps <= 0.0) {
                P.skipped++;
                budget = 0;
            } else {
                budget = std::min<uint64_t>(budget, (uint64_t) (0.9 * P.compute_s * P.read_bps / std::max(1, P.kinds)));
            }
        }
        const int64_t n_pick = (int64_t) (budget / stride);
        if (n_pick > 0) {
            // the experts this layer read most often first
            std::vector<int64_t> order(n);
            for (int64_t i = 0; i < n; ++i) {
                order[i] = i;
            }
            auto ut = P.uses.find(next);
            if (ut != P.uses.end() && n_pick < n) {
                const std::vector<uint32_t> & u = ut->second;
                std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                    return (a < (int64_t) u.size() ? u[a] : 0) > (b < (int64_t) u.size() ? u[b] : 0);
                });
            }
            order.resize(n_pick);
            std::sort(order.begin(), order.end());
            const size_t need = (size_t) n_pick * stride;

            pf_slot & s = P.slots[kind];
            P.wait_idle(s, lock);
            if (s.cap < need) {
                ggml_backend_dev_t dev = ggml_backend_get_device(p.backend);
                ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
                if (buft == nullptr) {
                    buft = ggml_backend_cpu_buffer_type();
                }
                ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, need);
                if (b == nullptr) {
                    LLAMA_LOG_WARN("localai_moe_stream: cannot allocate a %.1f MiB prefetch buffer, reading on demand\n", need / 1048576.0);
                    return;
                }
                if (s.buf != nullptr) {
                    ggml_backend_buffer_free(s.buf);
                }
                s.buf  = b;
                s.data = (uint8_t *) ggml_backend_buffer_get_base(b);
                s.cap  = need;
            }
            const llama_moe_cache_source * so = p.model->moe_cache_source(next);
            s.stride = stride;
            s.pos.assign(n, -1);
            std::vector<read_req> rr;
            for (int64_t i = 0; i < n_pick; ++i) {
                s.pos[order[i]] = (int64_t) (i * stride);
                rr.push_back({ 0, so->offset + order[i] * stride, i * stride, stride });
            }
            pf_job job;
            job.slot  = &s;
            job.bytes = need;
            job.files.push_back(e.entry(so->file));
            for (const chunk & c : plan_chunks(coalesce(rr), UINT64_MAX, cfg().piece, 1)) {
                for (staged_piece pc : c.pieces) {
                    pc.staging_off = pc.dst_off;
                    job.pieces.push_back(pc);
                }
            }
            s.src   = next;
            s.ready = false;
            s.busy  = true;
            P.held.push_back(std::move(job));
            P.issued++;
            P.bytes += need;
        }
    }
    if (last) {
        P.release_held();
    }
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
    p.src     = src;    // patches/0084
    p.model   = &model;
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
    if (prefetch_on()) {
        note_layer_start(p);
    }
    bool served = false;
    std::vector<read_req> reqs_left;
    if (prefetch_on()) {
        note_uses(p, reqs);
        reqs_left = serve_from_slot(p, reqs, bytes, served); // patches/0084
    }
    const std::vector<read_req> & to_read = prefetch_on() ? reqs_left : reqs;
    const uint64_t slot_bytes = bytes;
    if (to_read.empty()) {
        // all copied from the prefetch slot
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        // the destination is host memory: read straight into it
        for (const chunk & c : plan_chunks(to_read, UINT64_MAX, cfg().piece, 1)) {
            std::vector<staged_piece> pieces = c.pieces;
            for (auto & pc : pieces) {
                pc.staging_off = pc.dst_off;
            }
            timed_read(pieces, (uint8_t *) dst->data);
        }
    } else {
        staging & s = e.stage(ggml_backend_get_device(backend));
        const std::vector<chunk> chunks = plan_chunks(to_read, s.size, cfg().piece, direct_align);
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
        LLAMA_LOG_INFO("localai_moe_stream: %s: %.1f MiB in %zu pieces, read %.1f ms, total %.1f ms (%.0f MiB/s)%s\n",
            dst->name, bytes / 1048576.0, n_pieces, read_s * 1e3, total_s * 1e3, total_s > 0 ? bytes / 1048576.0 / total_s : 0.0,
            served ? (", " + std::to_string((int) (slot_bytes / 1048576)) + " MiB from the prefetch slot").c_str() : "");
    }
    if (prefetch_on()) {
        if (read_s > 0.0) {
            std::lock_guard<std::mutex> l(pf().mutex);
            pf().note_read(bytes - slot_bytes, read_s);
        }
        prefetch_next(e, p); // patches/0084
        pf().last_end = now_s();
    }
    p.reqs.clear();
    p.files.clear();
    p.dst = nullptr;
    p.src = nullptr;
    p.model = nullptr;
    p.backend = nullptr;
}

size_t localai_moe_stream_prefetch_bytes(void) {
    return prefetch_on() ? pf_bytes() : 0;
}

void localai_moe_stream_set_prefetch_bytes(size_t n) {
    g_pf_bytes.store((int64_t) n);
}

void localai_moe_stream_drain(void) {
    if (prefetch_on()) {
        pf().drain();
    }
}
