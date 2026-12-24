#pragma once

#include "server-common.h"
#include "server-task.h"

#include "prompt_cache_policy.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

// LocalAI: a state buffer that the RAM prompt cache shares with the disk writer thread, so a large
// entry is written in the background without a copy. It is filled once (alloc, or a read from disk)
// and only read afterwards, so sharing it is safe.
struct server_state_buf {
    std::shared_ptr<common_state_data> buf = std::make_shared<common_state_data>();

    server_state_buf() = default;
    server_state_buf(common_state_data && v) : buf(std::make_shared<common_state_data>(std::move(v))) {}

    uint8_t *       data()       { return buf->data(); }
    const uint8_t * data() const { return buf->data(); }
    size_t size()  const { return buf->size(); }
    bool   empty() const { return buf->empty(); }
    void   resize(size_t n) { buf->resize(n); }
    void   assign(size_t n, uint8_t v) { buf->assign(n, v); }
    bool   operator==(const server_state_buf & o) const { return *buf == *o.buf; }
};

struct server_prompt_data {
    server_state_buf main;
    server_state_buf drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// LocalAI: one disk prompt read that runs on the reader thread, the server loop goes on meanwhile
struct server_prompt_cache_disk_read;

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;
    std::string ns; // cache namespace, from the name (LocalAI)

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

// LocalAI: retention and speed settings of the disk prompt cache
// the minimum prompt size is server_prompt_cache_disk::min_tokens
struct server_prompt_cache_disk_opts {
    int64_t  ttl_s       = 0;  // entries unused for longer are deleted and skipped, 0 = never
    uint64_t ns_quota    = 0;  // in bytes, per cache namespace, 0 = no quota
    double   read_bps    = 0;  // cold read speed of the directory, 0 = unknown
    uint64_t queue_limit = 0;  // in bytes, states waiting for the writer thread, 0 = synchronous writes
    uint32_t min_reuse   = prompt_cache_policy::default_min_reuse; // requests that must share a prefix before it is written
    size_t   max_ckpt    = prompt_cache_policy::max_checkpoints;   // checkpoints kept per file
    double   overhead_s  = prompt_cache_policy::load_overhead_s;   // fixed cost of one load in the gate
    prompt_cache_policy::watermarks free_space; // free-space thresholds, 0 = the default rule
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    ~server_prompt_cache_disk();

    // LocalAI: sets the options and starts the writer thread when opts.queue_limit > 0
    // call after min_tokens and lora are set
    void configure(const server_prompt_cache_disk_opts & opts);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    // LocalAI: returns false at once while the writer thread holds the directory, a request never waits for a write
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    // LocalAI: load() in two halves. The lookup runs on the caller, the file is read on the reader
    // thread. nullptr: nothing on disk is worth reading (or the directory is busy), as when load()
    // returns false
    std::shared_ptr<server_prompt_cache_disk_read> start_read(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min = -1.0f);

    // LocalAI: true once the read ended, waits at most wait_us for it
    bool read_done(const server_prompt_cache_disk_read & job, int64_t wait_us = 0);

    // LocalAI: the result of a read that ended, false if the file could not be read
    static bool take_read(server_prompt_cache_disk_read & job, server_prompt_cache_state & state);

    // LocalAI: hands a state that leaves the RAM cache to the writer thread, the caller does not wait
    // the oldest queued states are dropped when the queue is full, a drop is a later miss, never a stall
    // writes synchronously when there is no writer thread
    void enqueue(server_prompt_cache_state && state);

    // LocalAI: writes a state that stays in the RAM cache, in the background: the writer gets its own
    // prompt and shares the state buffers, so nothing large is copied. One such write at a time;
    // returns false when one is still pending or the state was already handed over.
    bool write_behind(const server_prompt_cache_state & state);

    // LocalAI: called by the writer thread after a background write, so the server wakes up and hands
    // over the next one (the server loop sleeps while idle); set it before configure()
    std::function<void()> on_written;

    // LocalAI: the prompt is worth a background write and was not handed over yet (server thread)
    bool wants_write_behind(const server_tokens & tokens) const;

    // LocalAI: waits until the queued states are written, at most until deadline_us (ggml_time_us())
    // a write still running at the deadline is abandoned, its partial file removed
    bool drain(int64_t deadline_us);

    // LocalAI: the state could be saved: a persistable prompt, long enough
    bool wants(const server_prompt_cache_state & state) const;

    // LocalAI: prompt speed of the model, for the read-or-recompute gate
    void observe_prefill(uint64_t n_tokens, double seconds);

    // LocalAI: counts the requests that held each prefix block, call once per request, on the server thread
    void observe_prompt(const server_tokens & tokens);

    // LocalAI: the prefix of the state was seen in at least two requests, so it is worth a write
    // call on the server thread (or once the server loop has stopped)
    bool likely_reused(const server_prompt_cache_state & state) const;

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    bool save_locked(const server_prompt_cache_state & state);

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    // LocalAI: the tokens of the state take the salt of the request
    // the known files, or the directory, may have a match: the directory lock is worth taking; mtx must be held
    bool known_match(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    // the entry to load for these tokens, entries.end() if none is worth it; mtx and the directory lock must be held,
    // the directory must be read again before
    entry_list::iterator lookup(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    // reads one file, touches nothing but its arguments, so the reader thread runs it without a lock
    void read_file(const std::string & name, const std::string & ns, size_t size, const prompt_cache_policy::salt_t & salt, server_prompt_cache_state & state) const;

    void reader_loop();

    bool read(entry_list::iterator it, const prompt_cache_policy::salt_t & salt, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    prompt_cache_policy::speeds speeds() const;

    bool past_deadline() const;

    // free space of the filesystem, the lock must be held; false when a write of `bytes` must not happen
    bool check_space(uint64_t bytes);

    void writer_loop();

    void save_speed() const;

    // min_tokens as an unsigned number
    uint64_t min_tokens_u() const { return min_tokens > 0 ? (uint64_t) min_tokens : 0; }

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    server_prompt_cache_disk_opts opts;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
    mutable server_prompt_cache_disk_stats stats_last;

    // LocalAI: guards entries, stats and the directory lock, held by the writer thread for a whole write
    mutable std::mutex mtx;

    // LocalAI: the write queue has a lock of its own, so the server thread never waits for the disk
    std::mutex                           q_mtx;
    std::condition_variable              q_cv;
    struct queued {
        server_prompt_cache_state state;
        bool wb = false; // write-behind: the buffers are shared with the RAM cache
    };
    std::deque<queued> queue;
    uint64_t           queue_bytes  = 0;
    bool               q_busy       = false;
    bool               q_wb_pending = false; // a write-behind state is queued or being written
    bool               q_stop       = false;
    std::thread        writer;

    // LocalAI: the reads that wait for the reader thread, started on the first one
    std::mutex                                                 r_mtx;
    std::condition_variable                                    r_cv;
    std::condition_variable                                    r_done_cv;
    std::deque<std::shared_ptr<server_prompt_cache_disk_read>> reads;
    bool                                                       r_stop = false;
    std::thread                                                reader;

    std::atomic<int64_t> deadline_us { 0 };
    std::atomic<double>  prefill_tps { 0 };
    prompt_cache_policy::prefill_meter meter;

    // requests that held each block of a prompt prefix, keyed by the block chain of the policy header
    prompt_cache_policy::seen_counter<uint64_t, prompt_cache_policy::u64_bucket> seen;

    prompt_cache_policy::disk_level level = prompt_cache_policy::disk_level::ok;

    // prompts already handed to the writer by write_behind (by file name), server thread only
    std::unordered_set<std::string> wb_done;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    // LocalAI: use_disk false when the disk was already looked up with start_disk_read
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, bool use_disk = true);

    // LocalAI: the disk lookup of load() with the file read on another thread, nullptr when the disk has nothing better
    std::shared_ptr<server_prompt_cache_disk_read> start_disk_read(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot);

    // LocalAI: moves the state of a read that ended to the RAM cache, call load() right after
    void finish_disk_read(server_prompt_cache_disk_read & job);

    void update();

    // LocalAI: hands the most recently used RAM entry that is worth keeping and not on disk yet to the
    // writer thread, without a copy; call when the server is idle
    void write_behind();

    // saves all the states to disk, they stay in the RAM
    // LocalAI: the most recently used first, until deadline_us (ggml_time_us(), 0 = no deadline), once per cache
    void flush_to_disk(int64_t deadline_us = 0);

    bool flushed = false;

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
