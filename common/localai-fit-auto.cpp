// LocalAI: fit_stream, the part of the memory fit that looks at host memory
// (patches/0061). See localai-fit-auto.h.
#include "localai-fit-auto.h"
#include "localai-moe-stream-fit.h" // LocalAI: MoE streaming tiers (patches/0083)

#include "common.h"
#include "fit.h"
#include "log.h"
#include "gguf.h"
#include "engram_placement.h"

#include "../src/localai-stream.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include "resident_expert_fit.h"
#include <sstream>
#include <string>
#include <vector>

static constexpr int64_t LOCALAI_MIB = 1024 * 1024;

// RAM kept free for the rest of the system when deciding to stream.
static constexpr int64_t LOCALAI_FIT_RAM_MARGIN = 2048 * LOCALAI_MIB;

// The MoE cache is sized in steps of this size.
static constexpr int64_t LOCALAI_FIT_MOE_CACHE_STEP = 256 * LOCALAI_MIB;

int localai_fit_stream_from_str(const std::string & value) {
    if (value == "off" || value == "0" || value == "false") {
        return LOCALAI_FIT_STREAM_OFF;
    }
    if (value == "auto") {
        return LOCALAI_FIT_STREAM_AUTO;
    }
    if (value == "on" || value == "1" || value == "true") {
        return LOCALAI_FIT_STREAM_ON;
    }
    return -1;
}

static const char * localai_fit_stream_name(int mode) {
    switch (mode) {
        case LOCALAI_FIT_STREAM_OFF: return "off";
        case LOCALAI_FIT_STREAM_ON:  return "on";
        default:                     return "auto";
    }
}

// The single condition for the no-repack and no-host step. Both put the host
// weights in plain memory that the mapping cannot back. A disk-backed host MoE
// cache (upstream #33248) keeps the experts out of the host buffers and uploads
// faster from pinned memory: when it is on, return false here.
static bool localai_fit_stream_plain_mmap_path(const llama_model_params & mparams) {
    return mparams.moe_cache_host_size == 0; // LocalAI: the host tier is on (patches/0083)
}

// Size the MoE cache from the GPU memory the fit left free. Turned off if it
// does not make decoding faster with the experts in host memory.
static constexpr bool LOCALAI_FIT_MOE_CACHE_AUTO = true;

static int64_t localai_read_meminfo_available() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    int64_t value = 0;
    std::string unit;
    while (in >> key >> value) {
        std::getline(in, unit);
        if (key == "MemAvailable:") {
            return value * 1024;
        }
    }
    return -1;
}

static int64_t localai_read_int(const std::string & path, bool * is_max = nullptr) {
    std::ifstream in(path);
    std::string s;
    if (!(in >> s)) {
        return -1;
    }
    if (s == "max") {
        if (is_max) {
            *is_max = true;
        }
        return -1;
    }
    return std::strtoll(s.c_str(), nullptr, 10);
}

static int64_t localai_read_stat(const std::string & path, const char * key) {
    std::ifstream in(path);
    std::string k;
    int64_t v = 0;
    while (in >> k >> v) {
        if (k == key) {
            return v;
        }
    }
    return 0;
}

// RAM this process can still use: MemAvailable, capped by the headroom of its
// cgroup (v2) and of each parent cgroup that has a memory limit. The file
// cache of a cgroup counts as free, as it does in MemAvailable.
static int64_t localai_ram_available(bool strict = false) {
    int64_t avail = localai_read_meminfo_available();
    if (avail < 0) {
        avail = localai_moe_stream_ram_available_os(); // LocalAI: macOS (patches/0083)
    }

    if (strict && avail <= 0) return -1;

    // LLAMA_LOCALAI_RAM_MIB caps the RAM that fit_stream counts on, in MiB (a RAM budget for the
    // model, and a way to test the modes on a host with plenty of RAM)
    if (const char * cap = std::getenv("LLAMA_LOCALAI_RAM_MIB"); cap != nullptr && *cap != '\0') {
        const int64_t mib = std::strtoll(cap, nullptr, 10);
        if (mib > 0) {
            avail = avail < 0 ? mib * LOCALAI_MIB : std::min(avail, mib * LOCALAI_MIB);
        }
    }

    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    std::string path;
    while (std::getline(cg, line)) {
        if (line.rfind("0::", 0) == 0) {
            path = line.substr(3);
            break;
        }
    }
    if (strict && (path.empty() || path.front() != '/' || path.find("..") != std::string::npos)) return -1;
    while (!path.empty()) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        bool unlimited = false;
        int64_t max = localai_read_int(dir + "/memory.max", &unlimited);
        if (strict) {
            // The root cgroup normally lacks limits. At any other level an
            // unreadable limit makes a pinned allocation unsafe to assume.
            if (max < 0 && !unlimited && path != "/") return -1;
            bool high_max = false;
            const auto high = localai_read_int(dir + "/memory.high", &high_max);
            if (high < 0 && !high_max && path != "/") return -1;
            if (high >= 0 && (max < 0 || high < max)) max = high;
            if (max == 0) return -1;
        }
        if (max > 0) {
            const int64_t current = localai_read_int(dir + "/memory.current");
            if (strict && current < 0) return -1;
            const int64_t file = localai_read_stat(dir + "/memory.stat", strict ? "inactive_file" : "file");
            if (current >= 0) {
                const int64_t headroom = std::max<int64_t>(0, max - std::max<int64_t>(0, current - file));
                avail = avail < 0 ? headroom : std::min(avail, headroom);
            }
        }
        if (path == "/") {
            break;
        }
        const size_t slash = path.rfind('/');
        path = slash == 0 ? "/" : path.substr(0, slash);
    }
    return avail;
}

// number of layers of the model as n_gpu_layers counts them (block_count + 1), 0 if unknown
static uint32_t localai_gguf_layers(const std::string & path) {
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), ip);
    if (ctx == nullptr) {
        return 0;
    }
    uint32_t n = 0;
    const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
        const std::string key = std::string(gguf_get_val_str(ctx, arch_id)) + ".block_count";
        const int64_t id = gguf_find_key(ctx, key.c_str());
        if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32) {
            n = gguf_get_val_u32(ctx, id) + 1;
        }
    }
    gguf_free(ctx);
    return n;
}

static bool localai_has_gpu(const llama_model_params & mparams) {
    // the devices the load will use (an integrated GPU does not count next to a discrete one): patches/0088
    for (ggml_backend_dev_t d : localai_fit_devices(mparams)) {
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return true;
        }
    }
    return false;
}

int localai_resolve_fit_stream(const common_params & params) {
    // the field wins; unset (-1), the environment variable gives the default, then auto
    int mode = params.localai_fit_stream;
    if (mode < 0) {
        mode = LOCALAI_FIT_STREAM_AUTO;
        if (const char * env = std::getenv("LLAMA_LOCALAI_FIT_STREAM"); env != nullptr && *env != '\0') {
            const int m = localai_fit_stream_from_str(env);
            if (m >= 0) {
                mode = m;
            } else {
                LOG_WRN("%s: ignoring LLAMA_LOCALAI_FIT_STREAM='%s' (expected off, auto or on)\n", __func__, env);
            }
        }
    }

    return mode;
}

bool localai_try_engram(common_params & p, llama_model_params & mp, llama_context_params & cp, int mode) {
    const auto m = engram_fit::inspect(p.model.get_paths());
    if (!m.bytes && !m.skip) return false;
    if (!engram_fit::place(m, p, mp, cp, localai_ram_available(), LOCALAI_FIT_RAM_MARGIN,
                           mode == LOCALAI_FIT_STREAM_AUTO)) return false;
    if (p.mtp_fit == localai_mtp_fit::probe) return true;
    localai_stream_set_active(false);
    localai_moe_stream_fit_reset();
    p.localai_fit.fit_stream = "auto";
    p.localai_fit.load_mode = llama_load_mode_name(mp.load_mode);
    p.localai_fit.no_host = mp.no_host;
    p.localai_fit.repack = mp.use_extra_bufts;
    p.localai_fit.moe_cache_mib = cp.moe_cache_size / LOCALAI_MIB;
    p.localai_fit.moe_cache_host_mib = mp.moe_cache_host_size / LOCALAI_MIB;
    return true;
}

// 0110: Only consider the measured, complete Q8 routed bank. Leave split
// backbones, missing metadata and mixed expert formats to the ordinary fit.
static bool localai_resident_q8(const std::vector<std::string> & paths, size_t mapped) try {
    const auto m = engram_fit::inspect(paths);
    if (!mapped || m.skip || m.bytes != mapped || m.architecture != "qwen4exp") return false;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> h(
        gguf_init_from_file(paths.front().c_str(), {true, nullptr}), gguf_free);
    if (!h) return false;
    auto is = [&](const char * name, uint32_t value) {
        const auto id = gguf_find_key(h.get(), name);
        return id >= 0 && gguf_get_kv_type(h.get(), id) == GGUF_TYPE_UINT32 && gguf_get_val_u32(h.get(), id) == value;
    };
    if (!is("general.file_type", LLAMA_FTYPE_MOSTLY_Q8_0) || !is("qwen4exp.block_count", 41) ||
        !is("qwen4exp.nextn_predict_layers", 1) || !is("qwen4exp.expert_count", 256) ||
        !is("qwen4exp.expert_used_count", 8) || !is("qwen4exp.embedding_length", 2048) ||
        !is("qwen4exp.expert_feed_forward_length", 512)) return false;
    for (int i = 0; i < 40; ++i) {
        for (const std::string part : {"gate", "up", "down"}) {
            const auto name = "blk." + std::to_string(i) + ".ffn_" + part + "_exps.weight";
            const auto id = gguf_find_tensor(h.get(), name.c_str());
            if (id < 0 || gguf_get_tensor_type(h.get(), id) != GGML_TYPE_Q8_0) return false;
            const auto * ne = gguf_get_tensor_ne(h.get(), id);
            if (ne[0] != (part == "down" ? 512 : 2048) || ne[1] != (part == "down" ? 2048 : 512) ||
                ne[2] != 256 || ne[3] != 1) return false;
        }
    }
    return true;
} catch (const std::exception &) {
    return false;
}

static bool localai_resident_device(const common_memory_breakdown_row & row) try {
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu || !llama_supports_mmap()) return false;
    ggml_backend_dev_props cpu_props{};
    ggml_backend_dev_get_props(cpu, &cpu_props);
    if (!cpu_props.caps.buffer_from_host_ptr) return false;
    auto * dev = ggml_backend_dev_by_name(row.name.c_str());
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) return false;
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    auto * reg = ggml_backend_dev_backend_reg(dev);
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") || !props.caps.host_buffer ||
        !props.caps.mmap_support || !ggml_backend_dev_host_buffer_type(dev)) return false;
    using report_fn = const char * (*)();
    auto fn = (report_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_localai_patch_report");
    const char * data = fn ? fn() : nullptr;
    if (!data) return false;
    const auto info = nlohmann::json::parse(data, nullptr, false);
    if (!info.contains("devices") || !info["devices"].is_array()) return false;
    for (const auto & d : info["devices"]) {
        if (d.contains("index") && d["index"].is_number_unsigned() &&
            row.name == "CUDA" + d["index"].dump() && d.contains("arch") && d["arch"] == "sm_120" &&
            d.contains("integrated") && d["integrated"] == false) return true;
    }
    return false;
} catch (const std::exception &) {
    return false;
}

void localai_fit_auto_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams, int mode) {
    auto & r = params.localai_fit;
    if (params.mtp_fit != localai_mtp_fit::probe) {
        localai_stream_set_active(false);
        localai_moe_stream_fit_reset(); // LocalAI: patches/0083
    }

    auto record = [&]() {
        r.fit_stream    = localai_fit_stream_name(mode);
        r.moe_cache_mib = int64_t(cparams.moe_cache_size) / LOCALAI_MIB;
        r.load_mode     = llama_load_mode_name(mparams.load_mode);
        r.repack        = mparams.use_extra_bufts;
        r.no_host       = mparams.no_host;
    };
    record();
    if (r.status == COMMON_PARAMS_FIT_STATUS_ERROR) {
        return;
    }

    bool host_override  = false;
    bool experts_host   = false;
    for (const llama_model_tensor_buft_override * o = mparams.tensor_buft_overrides; o != nullptr && o->pattern != nullptr; o++) {
        if (o->buft != nullptr && ggml_backend_buft_is_host(o->buft)) {
            host_override = true;
            experts_host  = experts_host || std::strstr(o->pattern, "exps") != nullptr;
        }
    }

    const auto paths = params.model.get_paths();
    if (paths.empty()) {
        return;
    }
    const uint32_t n_layers = localai_gguf_layers(paths[0]);
    const bool all_on_gpu = localai_has_gpu(mparams) && !host_override &&
        (mparams.n_gpu_layers < 0 || (n_layers > 0 && uint32_t(mparams.n_gpu_layers) >= n_layers));
    if (all_on_gpu && mode != LOCALAI_FIT_STREAM_ON && !localai_moe_stream_check_igpu(params, mparams)) { // LocalAI: patches/0083
        return; // nothing of note in host memory: upstream's fit is enough
    }

    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    // rows: one per device of the model, then the host, then any other buffer type; the
    // other buffer types are the CPU's extra ones (repack), which live in host memory
    std::vector<common_memory_breakdown_row> rows;
    std::vector<size_t> dev_rows;
    int64_t host_need = 0;
    size_t mapped_ple = 0;
    auto measure = [&]() -> bool {
        try {
            rows = common_fit_measure(paths, &mparams, &cparams, nullptr, nullptr, log_level, &mapped_ple);
        } catch (const std::exception & e) {
            r.reasons.push_back(std::string("could not measure the memory use: ") + e.what());
            return false;
        }
        dev_rows.clear();
        host_need = 0;
        for (size_t i = 0; i < rows.size(); i++) {
            const auto & row = rows[i];
            const int64_t used = int64_t(row.model + row.context + row.compute);
            if (row.kind == common_memory_breakdown_row::DEVICE) {
                dev_rows.push_back(i);
                // an integrated GPU allocates from the same RAM, unless it has a memory of its own (patches/0088)
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(row.name.c_str());
                if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU && localai_device_shares_ram(dev)) {
                    host_need += used;
                }
            } else {
                host_need += used;
            }
        }
        return true;
    };
    if (!measure()) {
        return;
    }
    const size_t nd = dev_rows.size();

    // 1. MoE cache. The fit fills each GPU up to its margin, so nothing is left over for a
    //    cache: fit again with the cache reserved, so that the fit gives it the memory
    //    (the cache is counted in the memory of the context). A quarter of the weights in host
    //    memory, at most 4 GiB, in steps of 256 MiB; half of that when it does not fit.
    const bool has_spec = params.speculative.has_dft() || std::find(params.speculative.types.begin(),
        params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    if (mode != LOCALAI_FIT_STREAM_OFF && LOCALAI_FIT_MOE_CACHE_AUTO && experts_host && cparams.moe_cache_size == 0 && nd > 0 && !has_spec &&
            r.ran && r.status == COMMON_PARAMS_FIT_STATUS_SUCCESS && r.n_gpu_layers_in < 0) {
        int64_t host_model = 0;
        for (const auto & row : rows) {
            if (row.kind != common_memory_breakdown_row::DEVICE) {
                host_model += int64_t(row.model);
            }
        }
        int64_t want = std::min<int64_t>(host_model / 4, 4096 * LOCALAI_MIB) / LOCALAI_FIT_MOE_CACHE_STEP * LOCALAI_FIT_MOE_CACHE_STEP;

        // the result of the first fit, to go back to
        const llama_model_params   saved_m   = mparams;
        const llama_context_params saved_c   = cparams;
        const auto                 saved_tbo = params.tensor_buft_overrides;
        float saved_split[sizeof(params.tensor_split) / sizeof(float)];
        std::memcpy(saved_split, params.tensor_split, sizeof(saved_split));
        auto restore = [&]() {
            mparams = saved_m;
            cparams = saved_c;
            params.tensor_buft_overrides = saved_tbo;
            std::memcpy(params.tensor_split, saved_split, sizeof(saved_split));
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
            mparams.tensor_split          = params.tensor_split;
        };

        bool fitted = false;
        for (int attempt = 0; attempt < 3 && want >= LOCALAI_FIT_MOE_CACHE_STEP && !fitted; attempt++) {
            for (auto & o : params.tensor_buft_overrides) {
                o = { nullptr, nullptr };
            }
            std::memset(params.tensor_split, 0, sizeof(saved_split));
            mparams.n_gpu_layers          = r.n_gpu_layers_in;
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
            mparams.tensor_split          = params.tensor_split;
            cparams.n_ctx                 = r.n_ctx_in;
            cparams.moe_cache_size        = size_t(want);
            std::vector<size_t> margins(params.fit_params_target);
            localai_fit_last_message().clear();
            const auto st = common_fit_params(paths, &mparams, &cparams, params.tensor_split,
                params.tensor_buft_overrides.data(), margins.data(), params.fit_params_min_ctx, nullptr, log_level);
            bool host_experts = false;
            for (const llama_model_tensor_buft_override * o = mparams.tensor_buft_overrides; o != nullptr && o->pattern != nullptr; o++) {
                host_experts = host_experts || (o->buft != nullptr && ggml_backend_buft_is_host(o->buft) && std::strstr(o->pattern, "exps") != nullptr);
            }
            fitted = st == COMMON_PARAMS_FIT_STATUS_SUCCESS && host_experts;
            if (!fitted) {
                restore();
                want = want / 2 / LOCALAI_FIT_MOE_CACHE_STEP * LOCALAI_FIT_MOE_CACHE_STEP;
            }
        }
        if (fitted) {
            r.moe_cache_auto = true;
            r.overrides.clear();
            localai_fit_report_end(r, COMMON_PARAMS_FIT_STATUS_SUCCESS, mparams, cparams, params.tensor_split, params.tensor_buft_overrides.data());
            r.reasons.push_back("experts in host memory: reserved " + std::to_string(cparams.moe_cache_size / LOCALAI_MIB) +
                " MiB of GPU memory for a MoE cache and fitted again");
        } else {
            cparams.moe_cache_size = 0;
        }
        if (!measure()) {
            return;
        }
    }

    // 2. host memory: stream the host weights from the mapped file when they do not fit
    const int64_t avail     = localai_ram_available();
    // 0110: the host estimate includes the full per-layer embedding. Only
    // replace a disk plan when the loader confirms this exact lazy mapping.
    const int boundary = resident_expert_fit::boundary(r.overrides);
    if (mode == LOCALAI_FIT_STREAM_AUTO && r.moe_cache_auto && r.n_gpu_layers_in == -1 &&
        !params.localai_placement_explicit && !params.localai_lazy_explicit && !has_spec &&
        !mparams.load_mtp && !mparams.no_host && !mparams.check_tensors && !mparams.moe_cache_host_size &&
        mparams.load_mode == LLAMA_LOAD_MODE_AUTO && mparams.lazy_mode == LLAMA_LAZY_MODE_AUTO &&
        mparams.split_mode == LLAMA_SPLIT_MODE_LAYER && !params.embedding && params.mmproj.path.empty() &&
        params.mmproj.url.empty() && params.mmproj.hf_repo.empty() && params.mmproj.shards.empty() &&
        params.lora_adapters.empty() && params.control_vectors.empty() &&
        (!mparams.kv_overrides || !mparams.kv_overrides[0].key[0]) &&
        !cparams.cb_eval && cparams.op_offload && cparams.moe_cache_cpu_share == 0 &&
        resident_expert_fit::context(r.n_ctx_in, cparams.n_ctx, cparams.n_seq_max) &&
        cparams.n_batch <= 2048 && cparams.n_ubatch <= 2048 && cparams.type_k == GGML_TYPE_F16 && cparams.type_v == GGML_TYPE_F16 &&
        !std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") &&
        !std::getenv("LLAMA_MOE_CACHE_TRACE") && !std::getenv("LLAMA_MOE_CACHE_IN_GRAPH") &&
        !params.fit_params_target.empty() && nd == 1 && mapped_ple && avail >= 0 &&
        host_need > avail - LOCALAI_FIT_RAM_MARGIN && boundary > 0 &&
        mparams.tensor_buft_overrides == params.tensor_buft_overrides.data() &&
        localai_resident_device(rows[dev_rows.front()]) && localai_resident_q8(paths, mapped_ple)) {
        const int64_t budget = std::min(avail, localai_ram_available(true));
        // Keep the original plan intact until every measurement succeeds.
        auto overrides = params.tensor_buft_overrides;
        auto model = mparams;
        auto ctx = cparams;
        model.load_mode = LLAMA_LOAD_MODE_NONE;
        model.tensor_buft_overrides = overrides.data();
        // Only layers with all their experts on the host can use the cache.
        // For the boundary layer, leave the shared FFN on the GPU.
        static const auto patterns = []() {
            std::vector<std::string> v;
            for (int l = 0; l < 40; ++l) v.push_back(llm_ffn_block_regex(l, LLM_FFN_EXPS_REGEX));
            return v;
        }();
        if (budget >= 0) {
            overrides.front().pattern = patterns[boundary].c_str();
            for (int attempt = 0; attempt < 4; ++attempt) {
                size_t mapped = 0;
                std::vector<common_memory_breakdown_row> trial;
                try {
                    trial = common_fit_measure(paths, &model, &ctx, nullptr, nullptr, log_level, &mapped);
                } catch (const std::exception &) {
                    break;
                }
                if (mapped != mapped_ple || trial.empty() || trial.front().name != rows[dev_rows.front()].name) break;
                const auto & dev = trial.front();
                int64_t host = 0;
                bool verified = false;
                for (const auto & row : trial) {
                    if (row.kind == common_memory_breakdown_row::HOST && row.model >= mapped) verified = true;
                    if (row.kind != common_memory_breakdown_row::DEVICE) host += int64_t(row.model + row.context + row.compute);
                }
                if (!verified || mapped > INT64_MAX) break;
                const auto decision = resident_expert_fit::check(host, int64_t(mapped), budget,
                    int64_t(dev.model + dev.context + dev.compute), dev.free, params.fit_params_target[0]);
                if (decision == resident_expert_fit::outcome::skip) break;
                if (decision == resident_expert_fit::outcome::fits) {
                    params.tensor_buft_overrides.front().pattern = overrides.front().pattern;
                    mparams.load_mode = model.load_mode;
                    cparams.moe_cache_size = ctx.moe_cache_size;
                    if (params.mtp_fit == localai_mtp_fit::probe) params.mtp_fit = localai_mtp_fit::prepared;
                    host_need = host - int64_t(mapped);
                    r.overrides.front().first = overrides.front().pattern;
                    r.reasons.push_back("lazy embedding table: " + std::to_string(mapped / LOCALAI_MIB) +
                        " MiB mapped. Keep routed experts in host memory, GPU cache " +
                        std::to_string(ctx.moe_cache_size / LOCALAI_MIB) + " MiB, 512 MiB extra device margin");
                    break;
                }
                if (ctx.moe_cache_size <= LOCALAI_FIT_MOE_CACHE_STEP) break;
                ctx.moe_cache_size -= LOCALAI_FIT_MOE_CACHE_STEP;
            }
        }
    }
    r.host_weights_mib = host_need / LOCALAI_MIB; // with the memory of integrated GPUs
    r.ram_avail_mib    = avail >= 0 ? avail / LOCALAI_MIB : -1;

    const bool over = avail >= 0 && host_need > avail - LOCALAI_FIT_RAM_MARGIN;
    // A rejected probe must not select a disk tier or change read-ahead.
    if (params.mtp_fit == localai_mtp_fit::probe) return;
    if (mode == LOCALAI_FIT_STREAM_OFF) {
        // off is no streaming and no silent paging from disk either: a load that would map a file
        // larger than the RAM is refused, so that it does not read the disk under the user's feet
        if (over) {
            r.refusal = "model does not fit in memory and disk streaming is disabled (fit_stream: off): it needs " +
                std::to_string(host_need / LOCALAI_MIB) + " MiB of host memory and " + std::to_string(avail / LOCALAI_MIB) +
                " MiB are available (2048 MiB are kept free)";
            LOG_ERR("%s: %s\n", __func__, r.refusal.c_str());
        }
        record();
        return;
    }
    if (mode == LOCALAI_FIT_STREAM_ON || over) {
        const std::string why = mode == LOCALAI_FIT_STREAM_ON && !over ? "fit_stream on" :
            "host memory needs " + std::to_string(host_need / LOCALAI_MIB) + " MiB, " +
            std::to_string(avail / LOCALAI_MIB) + " MiB available less 2048 MiB";
        switch (mparams.load_mode) {
            case LLAMA_LOAD_MODE_AUTO:
            case LLAMA_LOAD_MODE_NONE:
                mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
                break;
            case LLAMA_LOAD_MODE_MMAP:
                break;
            default:
                LOG_WRN("%s: %s, but load mode %s is set: not streaming\n", __func__, why.c_str(), llama_load_mode_name(mparams.load_mode));
                r.reasons.push_back(why + ": load mode " + llama_load_mode_name(mparams.load_mode) + " set by the user, kept, not streaming");
                record();
                return;
        }
        localai_moe_stream_fit(params, mparams, cparams, avail, log_level, r); // LocalAI: MoE streaming tiers (patches/0083)
        if (localai_fit_stream_plain_mmap_path(mparams)) {
            mparams.use_extra_bufts = false;
            mparams.no_host         = true;
        }
        // map the experts for random access; LLAMA_LOCALAI_STREAM_MADV=0 keeps upstream's advice
        const char * madv = std::getenv("LLAMA_LOCALAI_STREAM_MADV");
        localai_stream_set_active(madv == nullptr || std::strcmp(madv, "0") != 0);
#ifndef _WIN32
        setenv("LLAMA_LOCALAI_EXPERT_READAHEAD", "1", 0); // ggml-cpu reads the selected experts ahead; an explicit 0 wins
#endif
        r.streaming = true;
        r.reasons.push_back(why + (mparams.moe_cache_host_size > 0 ? ": streaming the experts from the model file (MoE cache tiers)" : // LocalAI: patches/0083
            ": streaming the host weights from the mapped file (mmap, no repack, no host buffer)"));
        LOG_WRN("%s: %s: streaming the host weights from the mapped file\n", __func__, why.c_str());
    }
    record();
}

// The caller discards the copy on failure. Rebuild the model and context
// parameters from its owning buffers at load, never retain a trial pointer.
bool localai_probe_resident_experts(common_params & trial) try {
    if (!trial.fit_params || trial.localai_placement_explicit || trial.localai_lazy_explicit ||
        trial.n_gpu_layers != -1 || trial.load_mode != LLAMA_LOAD_MODE_AUTO ||
        localai_resolve_fit_stream(trial) != LOCALAI_FIT_STREAM_AUTO ||
        !resident_expert_fit::context(trial.n_ctx, trial.n_ctx, trial.n_parallel)) return false;
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) return false;
    common_memory_breakdown_row row;
    row.name = ggml_backend_dev_name(dev);
    if (!localai_resident_device(row)) return false;
    const auto info = engram_fit::inspect(trial.model.get_paths());
    if (info.skip || !info.bytes || !localai_resident_q8(trial.model.get_paths(), info.bytes)) return false;

    trial.mtp_fit = localai_mtp_fit::probe;
    auto model = common_model_params_to_llama(trial);
    auto ctx = common_context_params_to_llama(trial);
    common_fit_apply(trial, model, ctx);
    if (trial.mtp_fit != localai_mtp_fit::prepared || trial.localai_fit.streaming ||
        !trial.localai_fit.refusal.empty() || !ctx.moe_cache_size) return false;

    trial.n_gpu_layers = model.n_gpu_layers;
    trial.load_mode = model.load_mode;
    trial.moe_cache_size = ctx.moe_cache_size;
    trial.localai_fit.reasons.push_back("keep routed experts in RAM instead of using the automatic embedded MTP head");
    localai_stream_set_active(false);
    localai_moe_stream_fit_reset();
    return true;
} catch (const std::exception &) {
    return false;
}
