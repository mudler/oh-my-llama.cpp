// LocalAI: fit_stream turns on the MoE streaming tiers (patches/0083). See localai-moe-stream-fit.h.
#include "localai-moe-stream-fit.h"

#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "log.h"
#include "moe_stream_policy.h"

#include "../src/localai-moe-stream.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#if defined(__linux__)
#include <sys/sysinfo.h>
#endif
#include <set>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace lms = localai_moe_stream;

// lazily read tensors that are not routed experts: the loader reads marked tensors above 4 GiB on demand
// (for example the per-layer embedding table of some models), so they hold no RAM either
static constexpr int64_t LOCALAI_LAZY_MIN = 4ll * 1024 * 1024 * 1024;

// RAM kept free for the rest of the system, as in localai-fit-auto.cpp
static constexpr int64_t LOCALAI_RAM_MARGIN = 2048 * lms::MiB;
// page cache kept for the host weights read from the mapped file (token embeddings and other input tables)
static constexpr int64_t LOCALAI_MAPPED_PAGE_CACHE = 1024 * lms::MiB;

struct localai_gguf_moe {
    int64_t n_expert      = 0;
    int64_t n_expert_used = 0;
    int64_t expert_total  = 0; // bytes of all routed expert weights
    int64_t lazy_other    = 0; // bytes of other tensors large enough to be read lazily
    std::set<int> layers;
};

static void localai_read_gguf_moe(const std::vector<std::string> & paths, localai_gguf_moe & m) {
    for (size_t ip = 0; ip < paths.size(); ip++) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * ctx = gguf_init_from_file(paths[ip].c_str(), gp);
        if (ctx == nullptr) {
            continue;
        }
        const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
        if (ip == 0 && arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
            const std::string arch = gguf_get_val_str(ctx, arch_id);
            for (auto [key, out] : { std::pair<const char *, int64_t *>{ ".expert_count", &m.n_expert }, { ".expert_used_count", &m.n_expert_used } }) {
                const int64_t id = gguf_find_key(ctx, (arch + key).c_str());
                if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32) {
                    *out = gguf_get_val_u32(ctx, id);
                }
            }
        }
        for (int64_t it = 0; it < gguf_get_n_tensors(ctx); it++) {
            const char * name = gguf_get_tensor_name(ctx, it);
            const int64_t size = (int64_t) gguf_get_tensor_size(ctx, it);
            const char * exps = std::strstr(name, "_exps.weight");
            if (exps != nullptr && exps[std::strlen("_exps.weight")] == '\0') {
                m.expert_total += size;
                int il = -1;
                if (std::sscanf(name, "blk.%d.", &il) == 1) {
                    m.layers.insert(il);
                }
            } else if (size > LOCALAI_LAZY_MIN) {
                m.lazy_other += size;
            }
        }
        gguf_free(ctx);
    }
}

static int64_t localai_env_int(const char * name, const char * v, int64_t def) {
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || x < 0) {
        LOG_WRN("%s: ignoring invalid value '%s'\n", name, v);
        return def;
    }
    return x;
}

// LLAMA_LOCALAI_MOE_STREAM_UBATCH_FIRST (patches/0089): auto (default), on or off
static void localai_ubatch_first_mode(bool & on, bool & automatic) {
    const char * v = std::getenv("LLAMA_LOCALAI_MOE_STREAM_UBATCH_FIRST");
    on = false;
    automatic = true;
    if (v == nullptr || *v == '\0' || std::strcmp(v, "auto") == 0) {
        return;
    }
    if (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0) {
        on = true;
        automatic = false;
    } else if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0) {
        automatic = false;
    } else {
        LOG_WRN("LLAMA_LOCALAI_MOE_STREAM_UBATCH_FIRST: ignoring invalid value '%s'\n", v);
    }
}

static bool localai_has_spec(const common_params & params) {
    return params.speculative.has_dft() || std::find(params.speculative.types.begin(),
        params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
}

std::vector<ggml_backend_dev_t> localai_fit_devices(const llama_model_params & mparams) {
    std::vector<ggml_backend_dev_t> devs;
    if (mparams.devices != nullptr) {
        for (ggml_backend_dev_t * d = mparams.devices; *d != nullptr; d++) {
            devs.push_back(*d);
        }
        return devs;
    }
    // as src/llama.cpp: GPUs and RPC servers always, integrated GPUs only when no GPU is there
    // (an RPC server does not count) and only those of one backend
    std::vector<ggml_backend_dev_t> igpus;
    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        switch (ggml_backend_dev_type(d)) {
            case GGML_BACKEND_DEVICE_TYPE_GPU: {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                has_gpu = has_gpu || reg == nullptr || std::strcmp(ggml_backend_reg_name(reg), "RPC") != 0;
                devs.push_back(d);
                break;
            }
            case GGML_BACKEND_DEVICE_TYPE_IGPU:
                if (igpus.empty() || ggml_backend_dev_backend_reg(d) == ggml_backend_dev_backend_reg(igpus.back())) {
                    igpus.push_back(d);
                }
                break;
            default:
                break;
        }
    }
    if (!has_gpu) {
        devs.insert(devs.end(), igpus.begin(), igpus.end());
    }
    return devs;
}

// The RAM of the machine, in bytes; -1 where unknown. MemTotal of /proc/meminfo, which lxcfs and similar
// tools replace with the limit of the container, and sysinfo(2), which they leave alone: the larger one
// wins (lms::system_ram_total).
static int64_t localai_mem_total() {
    int64_t meminfo = -1, sys = -1;
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");
    std::string key;
    int64_t value = 0;
    std::string unit;
    while (in >> key >> value) {
        std::getline(in, unit);
        if (key == "MemTotal:") {
            meminfo = value * 1024;
            break;
        }
    }
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        sys = int64_t(si.totalram) * int64_t(si.mem_unit);
    }
#endif
    return lms::system_ram_total(meminfo, sys);
}

bool localai_device_shares_ram(ggml_backend_dev_t dev) {
#if defined(__APPLE__)
    GGML_UNUSED(dev);
    return true; // Metal reports a GPU, which shares the RAM on Apple silicon
#else
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return lms::igpu_shares_system_ram(int64_t(total), localai_mem_total());
#endif
}

static lms::model_facts localai_moe_facts(const common_params & params, const llama_model_params & mparams,
        const std::vector<std::string> & paths, localai_gguf_moe & g) {
    localai_read_gguf_moe(paths, g);
    lms::model_facts f;
    f.spec = localai_has_spec(params);
    for (ggml_backend_dev_t d : localai_fit_devices(mparams)) {
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            f.gpu     = true;
            f.igpu    = f.igpu || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
            f.unified = f.unified || localai_device_shares_ram(d);
#if defined(__APPLE__)
            f.apple   = true; // Metal on Apple silicon (patches/0089)
#endif
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        f.rpc = f.rpc || (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0);
    }
    f.n_expert      = g.n_expert;
    f.n_expert_used = g.n_expert_used;
    f.n_moe_layers  = (int64_t) g.layers.size();
    f.expert_bytes  = f.n_expert > 0 && f.n_moe_layers > 0 ? g.expert_total / (f.n_expert * f.n_moe_layers) : 0;
    return f;
}

int64_t localai_moe_stream_ram_available_os() {
#if defined(__APPLE__)
    // free, inactive, purgeable and speculative pages: what macOS can hand out without swapping
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page = 0;
    if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS ||
            host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return -1;
    }
    const uint64_t pages = uint64_t(vm.free_count) + vm.inactive_count + vm.purgeable_count + vm.speculative_count;
    return int64_t(pages * page);
#else
    return -1;
#endif
}

void localai_moe_stream_fit_reset(void) {
    localai_moe_stream_set_pinned_host_tier(false);
}

bool localai_moe_stream_check_igpu(const common_params & params, const llama_model_params & mparams) {
    if (!localai_moe_stream_enabled()) {
        return false;
    }
    const auto paths = params.model.get_paths();
    if (paths.empty()) {
        return false;
    }
    localai_gguf_moe g;
    const lms::model_facts f = localai_moe_facts(params, mparams, paths, g);
    return f.unified && lms::choose_host_tier(f, 0).on;
}

bool localai_moe_stream_fit(common_params & params, llama_model_params & mparams, llama_context_params & cparams,
        int64_t ram_avail, ggml_log_level log_level, localai_fit_report & r) {
    if (!localai_moe_stream_enabled()) {
        return false;
    }
    if (mparams.moe_cache_host_size > 0 && cparams.moe_cache_size == 0) {
        r.reasons.push_back("host tier of the MoE cache set without a device tier: not used");
        mparams.moe_cache_host_size = 0;
        return false;
    }
    if (mparams.moe_cache_host_size > 0) {
        r.moe_cache_host_mib = int64_t(mparams.moe_cache_host_size) / lms::MiB;
        r.reasons.push_back("host tier of the MoE cache set by the user: " + std::to_string(r.moe_cache_host_mib) + " MiB");
        return true;
    }
    const auto paths = params.model.get_paths();
    localai_gguf_moe g;
    const lms::model_facts f = localai_moe_facts(params, mparams, paths, g);
    const lms::host_tier_choice eligible = lms::choose_host_tier(f, 0);
    if (!eligible.on) {
        r.reasons.push_back("host tier of the MoE cache not used: " + eligible.reason);
        return false;
    }

    // on unified memory the host weights stay in the mapped file as on the plain streaming path (no copy
    // into a pinned host buffer, no repack): a large input table, for example, would otherwise take its
    // full size in RAM. Only the host tier is pinned. The mapped weights are page cache, so the RAM check
    // leaves them out. Not on a discrete GPU: see lms::keep_host_weights_mapped.
    const bool mapped = lms::keep_host_weights_mapped(f, mparams.load_mode == LLAMA_LOAD_MODE_MMAP);
    if (mapped) {
        mparams.no_host         = true;
        mparams.use_extra_bufts = false;
    }

    // no device tier yet (the fit kept the experts on the GPU, for example on an integrated GPU whose
    // memory the fit counts as free): with the host tier on the experts leave the device buffers, so fit
    // the rest again with the smallest device tier reserved. Only when the fit placed the model itself.
    if (cparams.moe_cache_size == 0) {
        if (!r.ran || r.status != COMMON_PARAMS_FIT_STATUS_SUCCESS || r.n_gpu_layers_in >= 0) {
            r.reasons.push_back("no MoE cache in GPU memory and the layers were placed by hand: experts stream from the mapped file");
            return false;
        }
        const llama_model_params   m0  = mparams;
        const llama_context_params c0  = cparams;
        const auto                 tbo = params.tensor_buft_overrides;
        float split[sizeof(params.tensor_split) / sizeof(float)];
        std::memcpy(split, params.tensor_split, sizeof(split));
        for (auto & o : params.tensor_buft_overrides) {
            o = { nullptr, nullptr };
        }
        std::memset(params.tensor_split, 0, sizeof(split));
        mparams.n_gpu_layers          = r.n_gpu_layers_in;
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
        mparams.tensor_split          = params.tensor_split;
        mparams.moe_cache_host_size   = (size_t) lms::min_host_tier(f);
        cparams.n_ctx                 = r.n_ctx_in;
        cparams.moe_cache_size        = (size_t) lms::min_device_tier(f);
        std::vector<size_t> margins(params.fit_params_target);
        const auto st = common_fit_params(paths, &mparams, &cparams, params.tensor_split,
            params.tensor_buft_overrides.data(), margins.data(), params.fit_params_min_ctx, nullptr, log_level);
        if (st != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            mparams = m0;
            cparams = c0;
            params.tensor_buft_overrides = tbo;
            std::memcpy(params.tensor_split, split, sizeof(split));
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
            mparams.tensor_split          = params.tensor_split;
            r.reasons.push_back("host tier of the MoE cache: the model does not fit again with a device tier, not used");
            return false;
        }
        r.moe_cache_auto = true;
        r.overrides.clear();
        localai_fit_report_end(r, COMMON_PARAMS_FIT_STATUS_SUCCESS, mparams, cparams, params.tensor_split, params.tensor_buft_overrides.data());
        r.reasons.push_back("experts leave the GPU buffers: reserved a device tier of " +
            std::to_string(int64_t(cparams.moe_cache_size) / lms::MiB) + " MiB and fitted again");
    }

    // measure with the smallest host tier: the experts become lazy and leave the device and host buffers
    const llama_model_params   saved_m = mparams;
    const llama_context_params saved_c = cparams;
    const int32_t saved_batch  = params.n_batch;
    const int32_t saved_ubatch = params.n_ubatch;
    mparams.moe_cache_host_size = (size_t) lms::min_host_tier(f);

    const int64_t lazy = g.expert_total + (mparams.lazy_mode != LLAMA_LAZY_MODE_OFF ? g.lazy_other : 0);
    struct usage {
        bool    ok         = false;
        int64_t dev_free   = 0;
        int64_t dev_used   = 0; // without the device tier
        int64_t host_used  = 0; // without the host tier and the lazily read tensors
        size_t  n_dev      = 0;
    };
    auto measure = [&]() {
        usage u;
        std::vector<common_memory_breakdown_row> rows;
        try {
            rows = common_fit_measure(paths, &mparams, &cparams, nullptr, nullptr, log_level);
        } catch (const std::exception & e) {
            r.reasons.push_back(std::string("host tier of the MoE cache: could not measure the memory use: ") + e.what());
            return u;
        }
        for (const auto & row : rows) {
            if (row.kind == common_memory_breakdown_row::DEVICE) {
                u.n_dev++;
                u.dev_free += row.free;
                u.dev_used += int64_t(row.model + row.context + row.compute);
            } else {
                u.host_used += lms::host_ram_used(mapped, int64_t(row.model), int64_t(row.context), int64_t(row.compute));
            }
        }
        u.dev_used  -= int64_t(cparams.moe_cache_size);
        u.host_used -= int64_t(mparams.moe_cache_host_size) + (mapped ? 0 : lazy);
        u.host_used  = std::max<int64_t>(0, u.host_used);
        u.ok = u.n_dev > 0;
        return u;
    };
    usage u = measure();
    if (!u.ok) {
        mparams = saved_m;
        return false;
    }

    // RAM left for the two tiers: on unified memory the device allocations come from it too
    const int64_t margin = params.fit_params_target.empty() ? 1024 * lms::MiB : int64_t(params.fit_params_target[0]);
    auto ram_left = [&](const usage & x) {
        if (ram_avail < 0) {
            return int64_t(-1);
        }
        return ram_avail - LOCALAI_RAM_MARGIN - (mapped ? LOCALAI_MAPPED_PAGE_CACHE : 0) - x.host_used - (f.unified ? x.dev_used : 0);
    };

    const int64_t left0 = ram_left(u);
    const lms::host_tier_choice host = lms::choose_host_tier(f, left0 < 0 && ram_avail < 0 ? 0 : left0);
    int64_t dev_tier = int64_t(cparams.moe_cache_size);
    if (u.n_dev == 1) {
        const int64_t want = lms::device_tier_bytes(f, u.dev_free, u.dev_used, margin,
            ram_avail < 0 ? INT64_MAX / 2 : left0, host.bytes);
        dev_tier = std::max(dev_tier, want);
    }

    // prompts: read each expert once per layer and ubatch, so a large ubatch reads less
    const int64_t ub_target = localai_env_int("LLAMA_LOCALAI_MOE_STREAM_UBATCH", std::getenv("LLAMA_LOCALAI_MOE_STREAM_UBATCH"), 4096);
    lms::batch_choice b{ cparams.n_batch, cparams.n_ubatch, false };
    if (ub_target > 0) {
        b = lms::choose_batch(cparams.n_batch, cparams.n_ubatch, cparams.n_ctx, (uint32_t) ub_target);
    }

    auto apply = [&](int64_t dev, const lms::batch_choice & bc) {
        mparams.moe_cache_host_size = (size_t) host.bytes;
        cparams.moe_cache_size      = (size_t) dev;
        cparams.n_batch             = bc.n_batch;
        cparams.n_ubatch            = bc.n_ubatch;
    };
    apply(dev_tier, b);

    // the larger compute buffer of a large ubatch comes out of the device tier; a smaller ubatch when the
    // tier gets too small. patches/0089: with ubatch first the tier may give up to 1 GiB of the tier the fit
    // reserved before the ubatch is lowered (on Apple silicon by default); when that still ends at the
    // configured ubatch, the smaller tier buys nothing and the fit runs again with the reserved tier as floor
    bool ub_first_set = false, ub_first_auto = true;
    localai_ubatch_first_mode(ub_first_set, ub_first_auto);
    bool          ub_first   = lms::ubatch_first_on(ub_first_set, ub_first_auto, f);
    int64_t       tier_floor = lms::ubatch_tier_floor(f, int64_t(saved_c.moe_cache_size), ub_first);
    const int64_t dev_tier0  = dev_tier;
    const lms::batch_choice b0 = b;
    auto fit_compute = [&]() {
        for (int attempt = 0; attempt < 3; attempt++) {
            const usage v = measure();
            if (!v.ok) {
                break;
            }
            int64_t over = v.dev_used + dev_tier + margin - v.dev_free;
            if (f.unified && ram_avail >= 0) {
                over = std::max(over, v.dev_used + v.host_used + dev_tier + host.bytes + LOCALAI_RAM_MARGIN +
                    (mapped ? LOCALAI_MAPPED_PAGE_CACHE : 0) - ram_avail);
            }
            if (over <= 0 || u.n_dev != 1) {
                break;
            }
            const lms::over_step st = lms::shrink_for_over(dev_tier, over, tier_floor, b, saved_c.n_batch, saved_c.n_ubatch, cparams.n_ctx);
            dev_tier = st.dev_tier;
            b        = st.batch;
            apply(dev_tier, b);
        }
    };
    fit_compute();
    std::string ub_reason;
    if (ub_first && !lms::ubatch_first_pays(b.n_ubatch, saved_c.n_ubatch)) {
        ub_reason  = " (ubatch first: no larger ubatch fits, the device tier keeps its floor)";
        ub_first   = false;
        tier_floor = lms::ubatch_tier_floor(f, int64_t(saved_c.moe_cache_size), false);
        dev_tier   = dev_tier0;
        b          = b0;
        apply(dev_tier, b);
        fit_compute();
    }

    // patches/0084: the prefetch slots come out of the device tier, so the memory stays as fitted
    // (the tier fit_auto reserved included: on Apple silicon 16 GB a 3712 MiB tier with 384 MiB
    // of slots read prompts 1.14x to 1.21x faster than a 4096 MiB tier without)
    std::string pf_reason;
    if (const int64_t pf = int64_t(localai_moe_stream_prefetch_bytes()); pf > 0 && u.n_dev == 1) {
        const int64_t t = dev_tier - pf;
        if (t >= lms::min_device_tier(f)) {
            dev_tier = t;
            apply(dev_tier, b);
            pf_reason = ", prompt read-ahead " + std::to_string(pf / lms::MiB) + " MiB";
        } else {
            localai_moe_stream_set_prefetch_bytes(0);
            pf_reason = ", prompt read-ahead off (no room in the device tier)";
        }
    }

    params.n_batch  = (int32_t) cparams.n_batch;
    params.n_ubatch = (int32_t) cparams.n_ubatch;

    localai_moe_stream_set_pinned_host_tier(mapped);
    r.moe_cache_host_mib = int64_t(mparams.moe_cache_host_size) / lms::MiB;
    r.n_ubatch           = (int32_t) cparams.n_ubatch;
    r.reasons.push_back("experts stay in the model file: host tier " + std::to_string(r.moe_cache_host_mib) + " MiB (" + host.reason +
        "), device tier " + std::to_string(int64_t(cparams.moe_cache_size) / lms::MiB) + " MiB" +
        (params.n_ubatch != saved_ubatch || params.n_batch != saved_batch ? ", prompt ubatch " + std::to_string(params.n_ubatch) : std::string()) +
        (ub_first ? " (ubatch before the device tier, down to " + std::to_string(tier_floor / lms::MiB) + " MiB)" : ub_reason) +
        pf_reason);
    LOG_INF("%s: %s\n", __func__, r.reasons.back().c_str());
    return true;
}
