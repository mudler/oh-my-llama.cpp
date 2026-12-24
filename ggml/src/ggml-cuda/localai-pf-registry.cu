// LocalAI: the registry, switches, dispatcher and report of the prefill framework (patch 0134), see localai-pf.cuh.

#include "localai-pf.cuh"
#include "localai-pf-state.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// The family files of the patch series. prepare.sh writes localai-pf-families.inc, one LOCALAI_PF_FAMILY(name) line per
// localai-pf-fam-<name>.cu file; without it (a build that did not run prepare.sh) no family is registered.
#if __has_include("localai-pf-families.inc")
#define LOCALAI_PF_FAMILY(name) void localai_pf_family_##name(void);
#include "localai-pf-families.inc"
#undef LOCALAI_PF_FAMILY
#define LOCALAI_PF_HAS_FAMILY_LIST 1
#endif

bool localai_pf_has_providers = false;

namespace {

struct family_entry {
    localai_pf_family     f;
    std::atomic<int64_t>  planned{0};
    std::atomic<int64_t>  fired{0};
    std::atomic<int64_t>  image_reads{0};
    family_entry(const localai_pf_family & f) : f(f) {}
};

struct provider_entry {
    localai_pf_provider  p;
    std::atomic<int64_t> fired{0};
    provider_entry(const localai_pf_provider & p) : p(p) {}
};

std::vector<family_entry *> & families() {
    static std::vector<family_entry *> v;
    return v;
}

std::vector<provider_entry *> & providers() {
    static std::vector<provider_entry *> v;
    return v;
}

std::once_flag g_init;
bool           g_registering = false;
int            g_report_device = -1; // the first device that ran a graph with the framework

void init() {
    std::call_once(g_init, [] {
        g_registering = true;
#ifdef LOCALAI_PF_HAS_FAMILY_LIST
#define LOCALAI_PF_FAMILY(name) localai_pf_family_##name();
#include "localai-pf-families.inc"
#undef LOCALAI_PF_FAMILY
#endif
        g_registering = false;
        std::stable_sort(families().begin(), families().end(),
            [](const family_entry * a, const family_entry * b) { return a->f.priority > b->f.priority; });
        std::stable_sort(providers().begin(), providers().end(),
            [](const provider_entry * a, const provider_entry * b) { return a->p.priority > b->p.priority; });
        localai_pf_has_providers = !providers().empty();
    });
}

// -1 auto, 0 off, 1 on
int parse_mode(const char * v) {
    if (v == nullptr || *v == '\0' || strcmp(v, "auto") == 0 || strcmp(v, "-1") == 0) {
        return -1;
    }
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0) {
        return 0;
    }
    return 1;
}

int framework_mode() {
    static const int mode = parse_mode(getenv("LLAMA_LOCALAI_PREFILL_FUSION"));
    return mode;
}

bool trace_on() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_LOCALAI_PF_TRACE");
        return v != nullptr && atoi(v) != 0;
    }();
    return on;
}

// the devices the framework was measured on: NVIDIA GB10 (sm_121) and Thor (sm_110)
bool auto_device(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && (cc == GGML_CUDA_CC_GB10 || cc == 1100);
}

// the A/B variable of a family: LLAMA_LOCALAI_PF_<NAME>, or the family's own variable when it names one
int own_mode(const localai_pf_switch & sw, const char * name) {
    if (sw.env != nullptr) {
        return parse_mode(getenv(sw.env));
    }
    std::string var = "LLAMA_LOCALAI_PF_";
    for (const char * c = name; *c; ++c) {
        var += (char) toupper((unsigned char) *c);
    }
    return parse_mode(getenv(var.c_str()));
}

bool switch_enabled(const localai_pf_class cls, const localai_pf_switch & sw, const char * name, bool (*device_ok)(int), const int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || (device_ok != nullptr && !device_ok(cc))) {
        return false;
    }
    const int own = own_mode(sw, name);
    if (own >= 0) {
        return own == 1;
    }
    if (cls == LOCALAI_PF_EXACT) {
        const int mode = framework_mode();
        if (mode >= 0) {
            return mode == 1;
        }
    }
    // auto: only the families marked for it, on the measured devices
    return sw.auto_on && auto_device(cc);
}

localai_pf_state * state_of(ggml_backend_cuda_context * ctx) {
    if (ctx->localai_pf != nullptr) {
        return ctx->localai_pf->active ? ctx->localai_pf : nullptr;
    }
    init();
    localai_pf_state * st = new localai_pf_state();
    st->device = ctx->device;
    st->cc     = ggml_cuda_info().devices[ctx->device].cc;
    st->family_on.resize(families().size());
    for (size_t k = 0; k < families().size(); ++k) {
        const localai_pf_family & f = families()[k]->f;
        st->family_on[k] = switch_enabled(f.cls, f.sw, f.name, f.device_ok, st->cc);
        st->active = st->active || st->family_on[k];
    }
    st->provider_on.resize(providers().size());
    for (size_t k = 0; k < providers().size(); ++k) {
        const localai_pf_provider & p = providers()[k]->p;
        st->provider_on[k] = switch_enabled(p.cls, p.sw, p.name, p.device_ok, st->cc);
        st->active = st->active || st->provider_on[k];
    }
    ctx->localai_pf = st;
    if (st->active && g_report_device < 0) {
        g_report_device = st->device;
    }
    return st->active ? st : nullptr;
}

// the magic in the op params of an image scratch, next to the format
constexpr int32_t PF_SCRATCH_MAGIC = 0x4c504631; // "LPF1"
enum { PF_PARAM_MAGIC = 0, PF_PARAM_FORMAT = 1, PF_PARAM_FAMILY = 2 };

// the image scratch graph_optimize linked to the anchor node, or nullptr
ggml_tensor * linked_scratch(const ggml_tensor * anchor) {
    ggml_tensor * s = (ggml_tensor *) anchor->extra;
    if (s == nullptr || s->op != GGML_OP_NONE || s->type != GGML_TYPE_I8 || s->extra != anchor ||
            ggml_get_op_params_i32(s, PF_PARAM_MAGIC) != PF_SCRATCH_MAGIC) {
        return nullptr;
    }
    return s;
}

} // namespace

void localai_pf_register(const localai_pf_family & family) {
    GGML_ASSERT(g_registering && "localai_pf_register: call it from a localai_pf_family_<name>() listed in localai-pf-families.inc");
    // MUL and GLU nodes carry upstream's convert scratch in extra; the framework links its scratch to the anchor's extra
    GGML_ASSERT(family.anchor != GGML_OP_MUL && family.anchor != GGML_OP_GLU && family.anchor != GGML_OP_NONE);
    GGML_ASSERT(family.match != nullptr && family.launch != nullptr && family.name != nullptr);
    families().push_back(new family_entry(family));
}

void localai_pf_register_provider(const localai_pf_provider & provider) {
    GGML_ASSERT(g_registering && "localai_pf_register_provider: call it from a localai_pf_family_<name>() listed in localai-pf-families.inc");
    GGML_ASSERT(provider.run != nullptr && provider.name != nullptr);
    providers().push_back(new provider_entry(provider));
}

int localai_pf_try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    localai_pf_state * st = state_of(ctx);
    if (st == nullptr || ctx->curr_stream_no != 0) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    for (size_t k = 0; k < families().size(); ++k) {
        family_entry & e = *families()[k];
        if (!st->family_on[k] || e.f.anchor != node->op) {
            continue;
        }
        localai_pf_plan plan;
        if (!e.f.match(cgraph, i, st->cc, &plan) || plan.nodes < 2) {
            continue;
        }

        void * image = nullptr;
        bool   pooled = false;
        if (plan.nbytes > 0) {
            if (const ggml_tensor * s = linked_scratch(node)) {
                if (ggml_get_op_params_i32(s, PF_PARAM_FORMAT) == plan.format && ggml_nbytes(s) >= plan.nbytes) {
                    image = s->data;
                }
            } else if (st->optimize_calls == 0) {
                // a graph computed without the scheduler: the image comes from the pool until the end of graph_compute
                image  = localai_pf_image_pool_alloc(*ctx, st, plan.nbytes);
                pooled = true;
            }
        }

        const int n = e.f.launch(*ctx, cgraph, i, plan, image);
        if (n < 1) {
            if (pooled) {
                localai_pf_image_pool_release_last(st);
            }
            continue;
        }
        GGML_ASSERT(n == plan.nodes - 1);
        if (image != nullptr) {
            localai_pf_image_written(st, plan.image_src, image, plan.format, (int) k);
        }
        e.fired.fetch_add(1, std::memory_order_relaxed);
        if (trace_on()) {
            GGML_LOG_INFO("localai-pf: fired %s at %s (%s), %d nodes, image %s %zu bytes\n", e.f.name, node->name, ggml_op_name(node->op),
                n + 1, image == nullptr ? "none" : pooled ? "pool" : "scratch", image == nullptr ? (size_t) 0 : plan.nbytes);
        }
        return n;
    }
    return 0;
}

void localai_pf_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params, const bool images) {
    localai_pf_state * st = state_of(ctx);
    if (st == nullptr) {
        return;
    }
    st->optimize_calls++;

    // links left from an earlier split of the same graph
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        for (size_t k = 0; k < families().size(); ++k) {
            if (st->family_on[k] && families()[k]->f.anchor == node->op) {
                node->extra = nullptr;
                break;
            }
        }
    }
    if (!images || params == nullptr || params->add_scratch == nullptr) {
        return;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        for (size_t k = 0; k < families().size(); ++k) {
            family_entry & e = *families()[k];
            if (!st->family_on[k] || e.f.anchor != node->op) {
                continue;
            }
            localai_pf_plan plan;
            if (!e.f.match(cgraph, i, st->cc, &plan) || plan.nodes < 2) {
                continue;
            }
            e.planned.fetch_add(1, std::memory_order_relaxed);
            if (plan.nbytes > 0 && plan.last > i && plan.last < cgraph->n_nodes) {
                ggml_tensor * s = params->add_scratch(params->user_data, plan.nbytes, node, cgraph->nodes[plan.last]);
                ggml_set_op_params_i32(s, PF_PARAM_MAGIC,  PF_SCRATCH_MAGIC);
                ggml_set_op_params_i32(s, PF_PARAM_FORMAT, plan.format);
                ggml_set_op_params_i32(s, PF_PARAM_FAMILY, (int32_t) k);
                s->extra    = node;
                node->extra = s;
            }
            break;
        }
    }
}

int localai_pf_provide_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    localai_pf_state * st = state_of(&ctx);
    if (st == nullptr || ctx.curr_stream_no != 0) {
        return -1;
    }
    for (size_t k = 0; k < providers().size(); ++k) {
        provider_entry & e = *providers()[k];
        if (!st->provider_on[k] || e.p.op != dst->op) {
            continue;
        }
        const int r = e.p.run(ctx, dst);
        if (r >= 0) {
            e.fired.fetch_add(1, std::memory_order_relaxed);
            if (trace_on()) {
                GGML_LOG_INFO("localai-pf: provider %s ran %s (%s)\n", e.p.name, dst->name, ggml_op_name(dst->op));
            }
            return r;
        }
    }
    return -1;
}

void localai_pf_note_image_read(localai_pf_state * st, const int family, const ggml_tensor * reader) {
    if (family >= 0 && family < (int) families().size()) {
        families()[family]->image_reads.fetch_add(1, std::memory_order_relaxed);
    }
    if (trace_on()) {
        GGML_LOG_INFO("localai-pf: image read by %s (%s)\n", reader->name, ggml_op_name(reader->op));
    }
    GGML_UNUSED(st);
}

void localai_pf_end_compute(ggml_backend_cuda_context * ctx) {
    if (ctx->localai_pf != nullptr) {
        localai_pf_image_clear(ctx->localai_pf);
    }
}

void localai_pf_free(localai_pf_state * state) {
    if (state != nullptr) {
        localai_pf_image_clear(state);
    }
    delete state;
}

static const char * class_name(const localai_pf_class cls) {
    switch (cls) {
        case LOCALAI_PF_EXACT:    return "exact";
        case LOCALAI_PF_SHAPE:    return "shape";
        case LOCALAI_PF_NUMERICS: return "numerics";
    }
    return "unknown";
}

const char * ggml_backend_localai_pf_report(void) {
    init();
    static std::mutex  mu;
    static std::string out;
    std::lock_guard<std::mutex> lock(mu);

    const int dev = g_report_device >= 0 ? g_report_device : (ggml_cuda_info().device_count > 0 ? 0 : -1);
    const int cc  = dev >= 0 ? ggml_cuda_info().devices[dev].cc : 0;
    const int mode = framework_mode();

    out  = "{\"api\":" + std::to_string(LOCALAI_PF_API);
    out += ",\"mode\":\"";
    out += mode < 0 ? "auto" : mode == 1 ? "on" : "off";
    out += "\",\"device\":" + std::to_string(dev);
    out += ",\"families\":[";
    for (size_t k = 0; k < families().size(); ++k) {
        const family_entry & e = *families()[k];
        const bool on = dev >= 0 && switch_enabled(e.f.cls, e.f.sw, e.f.name, e.f.device_ok, cc);
        out += k ? "," : "";
        out += "{\"name\":\"" + std::string(e.f.name) + "\",\"kind\":\"family\",\"class\":\"" + class_name(e.f.cls) + "\"";
        out += ",\"enabled\":" + std::string(on ? "true" : "false");
        out += ",\"planned\":" + std::to_string(e.planned.load());
        out += ",\"fired\":" + std::to_string(e.fired.load());
        out += ",\"image_reads\":" + std::to_string(e.image_reads.load()) + "}";
    }
    for (size_t k = 0; k < providers().size(); ++k) {
        const provider_entry & e = *providers()[k];
        const bool on = dev >= 0 && switch_enabled(e.p.cls, e.p.sw, e.p.name, e.p.device_ok, cc);
        out += families().empty() && k == 0 ? "" : ",";
        out += "{\"name\":\"" + std::string(e.p.name) + "\",\"kind\":\"provider\",\"class\":\"" + class_name(e.p.cls) + "\"";
        out += ",\"enabled\":" + std::string(on ? "true" : "false");
        out += ",\"fired\":" + std::to_string(e.fired.load()) + "}";
    }
    out += "]}";
    return out.c_str();
}

const char * localai_pf_report_state(const int device, std::string & detail) {
    init();
    const int cc = ggml_cuda_info().devices[device].cc;
    bool usable = false;
    std::string on, off;
    for (const family_entry * e : families()) {
        if (e->f.cls != LOCALAI_PF_EXACT || !GGML_CUDA_CC_IS_NVIDIA(cc) || (e->f.device_ok && !e->f.device_ok(cc))) {
            continue;
        }
        usable = true;
        std::string & list = switch_enabled(e->f.cls, e->f.sw, e->f.name, e->f.device_ok, cc) ? on : off;
        list += list.empty() ? "" : ", ";
        list += e->f.name;
        if (e->planned.load() > 0 || e->fired.load() > 0) {
            list += " (planned " + std::to_string(e->planned.load()) + ", fired " + std::to_string(e->fired.load()) + ")";
        }
    }
    if (!usable) {
        detail = "no exact fusion for this GPU";
        return "not_used";
    }
    detail = "on: " + (on.empty() ? std::string("none") : on) + "; off: " + (off.empty() ? std::string("none") : off);
    return on.empty() ? "off" : "on";
}
