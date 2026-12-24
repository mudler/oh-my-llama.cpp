#include "common-arch.cuh"
#include "common-context.cuh"
// Chunked gated delta net (GDN) kernels for prompt processing.
//
// Derived from NInfer, https://github.com/Neroued/ninfer, commit
// 10fed7e83b7c219f5c94af41de441cf2ad24c608, licensed under the Apache License 2.0
// (see localai-gdn-ninfer.LICENSE and backend/cpp/llama-cpp/THIRD_PARTY_NOTICES.md).
// The NInfer files carry no copyright line and name no holder.
//
// Source files:
//   src/ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_prepare.cuh (register_direct)
//   src/ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_recurrence.cuh (register_direct)
//   src/ops/linear_attention/gated_delta_net/recurrence/chunked/workspace.h
//   src/ops/linear_attention/gated_delta_net/recurrence/dgx_spark/plan.cpp (value tile choice)
//   src/ops/common/cuda/{mma,pipeline,memory}.cuh, src/ops/common/numeric/{convert,math}.cuh (helpers)
//
// Changes made by LocalAI (the 0128 patch):
//   - Merged the prepare and recurrence kernels and their helpers into one file for ggml.
//   - Inputs are the FP32 q, k, v, g and beta tensors of GGML_OP_GATED_DELTA_NET with their strides.
//     The prepare kernel rounds q and k to BF16 while it packs the chunk packets. The recurrence
//     producer warp converts the v tile from FP32 to BF16 in shared memory.
//   - Output is FP32 with the ggml layout. The state is FP32 and updated in place.
//   - Head order: NInfer maps value head j to q/k head j / group (interleaved). ggml maps value
//     head h to q/k head h % H_k (tiled). The kernels keep NInfer's internal order j and address
//     g, beta, v, output and state with the ggml head h = (j % group) * H_k + j / group.
//   - Added a sequence index to the grid, the q/k broadcast of ggml (rq3) and the workspace
//     management. Removed the ragged and packed variants, the BF16 state variant and the
//     in-kernel q/k normalisation (the model graph normalises q and k before the op).
//   - The v tile has two mbarrier arrivals per lane (64 per stage): the cp.async completion of the
//     q/k and control packets, and an explicit arrival after the converted v tile is stored.

#include "localai-gdn-ninfer.cuh"
#include "gated-delta-net-mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

namespace localai_gdn_ninfer {

constexpr int   kStateDim = 128;
constexpr int   kChunk    = 16;
constexpr int   kStages   = 3;
constexpr float kLog2E    = 1.4426950408889634f;

// ----- helpers (from ops/common) -----

__device__ __forceinline__ unsigned smem_addr(const void * ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}

__device__ __forceinline__ void ldmatrix_x2(unsigned & r0, unsigned & r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float & c0, float & c1, float & c2, float & c3, unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32_bits(float & c0, float & c1, float & c2, float & c3, unsigned a0, unsigned a1,
                                              unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int Width, class T>
__device__ __forceinline__ T warp_sum(T x) {
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, Width);
    }
    return x;
}

__device__ __forceinline__ void cp_async_cg16(void * dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr(dst)), "l"(src));
}

__device__ __forceinline__ void mbarrier_init(uint64_t * barrier, uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(smem_addr(barrier)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t * barrier, uint32_t phase) {
    constexpr uint32_t kSuspendTicks = 0x989680;
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_loop_%=: \n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\n"
                 "bra wait_loop_%=;\n"
                 "wait_done_%=: \n"
                 "}\n"
                 : : "r"(smem_addr(barrier)), "r"(phase), "r"(kSuspendTicks) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t * barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_addr(barrier)) : "memory");
}

__device__ __forceinline__ void mbarrier_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
}

// ----- packets (from chunked/workspace.h) -----

// Q/K are independent of value-head gates. One packet is shared by the entire Q/K group.
struct alignas(256) QkChunk {
    __nv_bfloat16 q[kChunk * kStateDim];
    __nv_bfloat16 k[kChunk * kStateDim];
};

struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // solve = (I+L)^-1 diag(beta), mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i.
    float solve[kChunk * kChunk];
    float mqk[kChunk * kChunk];
    float prefix[kChunk];  // exp(G_i)
    float suffix[kChunk];  // exp(G_last-G_i)
    float key_prefix[kChunk];
    float query_prefix[kChunk];
};

static_assert(sizeof(QkChunk) == 8192);
static_assert(sizeof(ControlChunk) == 2304);

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kChunk + (col ^ (((row >> 1) & 3) * 4));
}

// TF32 MMA A registers are ordered by lane, row half and even/odd inner coordinate.
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

struct Args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    const float * state;
    float *       state_out;
    float *       out;
    int           H, H_k, tokens, n_seqs, rq3, chunks;
    int64_t       sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
    float         scale;
};

__device__ __forceinline__ int ggml_head(int j, int group, int H_k) {
    return (j % group) * H_k + j / group;
}

// ----- prepare: Gram matrices, gates and the triangular solve of one chunk -----

struct PrepareShared {
    QkChunk qk;
    float   kk[kChunk * kChunk];
    float   qk_dot[kChunk * kChunk];
    float   prefix[2][kChunk];
    float   beta[2][kChunk];
    float   lower[2][kChunk * kChunk];
};

__global__ __launch_bounds__(256, 2) void prepare_kernel(Args args, QkChunk * __restrict__ qk_workspace,
                                                         ControlChunk * __restrict__ control_workspace) {
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int qh    = blockIdx.x % args.H_k;
    const int rest  = blockIdx.x / args.H_k;
    const int chunk = rest % args.chunks;
    const int seq   = rest / args.chunks;
    const int start = chunk * kChunk;
    const int length = min(kChunk, args.tokens - start);
    const int group = args.H / args.H_k;
    const int row = tid / 16, col = (tid % 16) * 8;

    float q[8]{}, k[8]{};
    if (row < length) {
        const int64_t qo = (int64_t) (seq / args.rq3) * args.sq3 + (int64_t) (start + row) * args.sq2 + (int64_t) qh * args.sq1 + col;
        const float4 q0 = *reinterpret_cast<const float4 *>(args.q + qo);
        const float4 q1 = *reinterpret_cast<const float4 *>(args.q + qo + 4);
        const float4 k0 = *reinterpret_cast<const float4 *>(args.k + qo);
        const float4 k1 = *reinterpret_cast<const float4 *>(args.k + qo + 4);
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w; q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
        k[0] = k0.x; k[1] = k0.y; k[2] = k0.z; k[3] = k0.w; k[4] = k1.x; k[5] = k1.y; k[6] = k1.z; k[7] = k1.w;
    }
    // The graph normalises q and k before the op, so no scaling is needed here.
    uint4 qv, kv;
    auto * qw = reinterpret_cast<unsigned *>(&qv);
    auto * kw = reinterpret_cast<unsigned *>(&kv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qw[i] = pack_bf16x2(q[2 * i], q[2 * i + 1]);
        kw[i] = pack_bf16x2(k[2 * i], k[2 * i + 1]);
    }
    const int chunks = args.chunks;
    auto &    packet = qk_workspace[((int64_t) seq * args.H_k + qh) * chunks + chunk];
    const int idx    = vector_index(row, col);
    *reinterpret_cast<uint4 *>(sm.qk.q + idx) = qv;
    *reinterpret_cast<uint4 *>(sm.qk.k + idx) = kv;
    *reinterpret_cast<uint4 *>(packet.q + idx) = qv;
    *reinterpret_cast<uint4 *>(packet.k + idx) = kv;
    __syncthreads();
    // Form the two Gram matrices once per Q/K head, before applying any value-head gates.
    constexpr int tiles = kChunk / 16 * (kChunk / 8);
    for (int tile = tid / 32; tile < 2 * tiles; tile += 8) {
        const bool query = tile >= tiles;
        const int  r0    = (tile % tiles) / (kChunk / 8) * 16;
        const int  c0    = (tile % (kChunk / 8)) * 8;
        const auto * left = query ? sm.qk.q : sm.qk.k;
        float acc[4]{};
#pragma unroll
        for (int kk = 0; kk < kStateDim; kk += 16) {
            unsigned af[4], bf[2];
            ldmatrix_x4(af[0], af[1], af[2], af[3], smem_addr(left + vector_index(r0 + (lane & 15), kk + (lane >> 4) * 8)));
            ldmatrix_x2(bf[0], bf[1], smem_addr(sm.qk.k + vector_index(c0 + (lane & 7), kk + ((lane >> 3) & 1) * 8)));
            mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + lane / 4 + (i / 2) * 8, c = c0 + (lane & 3) * 2 + i % 2;
            (query ? sm.qk_dot : sm.kk)[r * kChunk + c] = acc[i];
        }
    }
    const int h = tid / 128, lt = tid % 128;
    for (int base = qh * group; base < (qh + 1) * group; base += 2) {
        const int  head = base + h;
        const bool live = head < (qh + 1) * group;
        const int  hg   = ggml_head(live ? head : base, group, args.H_k);
        auto * control  = control_workspace + ((int64_t) seq * args.H + (live ? head : base)) * chunks + chunk;
        if (live && lt < kChunk) {
            const int64_t off = (int64_t) seq * args.sb3 + (int64_t) hg * args.sb1 + (int64_t) (start + (lt < length ? lt : 0)) * args.sb2;
            float gate     = lt < length ? args.g[off] : 0.f;
            sm.beta[h][lt] = lt < length ? args.beta[off] : 0.f;
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const float prev = __shfl_up_sync(0xffff, gate, stride, 16);
                if (lt >= stride) {
                    gate += prev;
                }
            }
            sm.prefix[h][lt]          = gate;
            const float prefix        = exp2_approx(gate * kLog2E);
            control->prefix[lt]       = prefix;
            control->key_prefix[lt]   = prefix;
            control->query_prefix[lt] = prefix;
            const float last          = __shfl_sync(0xffff, gate, 15, 16);
            control->suffix[lt]       = exp2_approx((last - gate) * kLog2E);
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int   r = lt / 16 + n * 8, c = lt % 16;
                const float decay = r >= c ? exp2_approx((sm.prefix[h][r] - sm.prefix[h][c]) * kLog2E) : 0.f;
                sm.lower[h][r * 16 + c] = r > c ? sm.beta[h][r] * sm.kk[r * 16 + c] * decay : 0.f;
                control->mqk[control_fragment_index(r, c)] = sm.qk_dot[r * 16 + c] * decay;
            }
        }
        __syncthreads();
        if (live) {
            const int c = lt % 16;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = lt / 16 + n * 8;
                float     v = float(c == r);
                for (int j = r; j > 0; --j) {
                    const float coeff = __shfl_sync(0xffffU << (lane & 16), v, j, 16);
                    v                 = fmaf(-coeff, sm.lower[h][j * 16 + c], v);
                }
                control->solve[control_fragment_index(r, c)] = v * sm.beta[h][c];
            }
        }
        __syncthreads();
    }
}

// ----- recurrence: one block per (sequence, value head, value stripe) -----

template <int DV> inline constexpr int kThreads = (DV / 8 + 1) * 32;

__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16 * p, int k, int lane, unsigned (&a)[4]) {
    ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16 * p, int key, int lane, unsigned (&a)[4]) {
    ldmatrix_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}

__device__ unsigned transpose_word(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(v) : "r"(pair));
    return v;
}

__device__ __forceinline__ unsigned transposed_pair(float x, float y) {
    return transpose_word(pack_bf16x2(x, y));
}

// Transpose the two 16-bit halves independently to preserve FP32 residuals
// on their way from an accumulator to the two TF32 B registers.
__device__ void transpose_fp32(float x, float y, unsigned & lo, unsigned & hi) {
    const auto a = __float_as_uint(x), b = __float_as_uint(y);
    const auto low = transpose_word(__byte_perm(a, b, 0x5410)), high = transpose_word(__byte_perm(a, b, 0x7632));
    lo = __byte_perm(low, high, 0x5410);
    hi = __byte_perm(low, high, 0x7632);
}

__device__ void warp_product(float (&c)[4], const float (&v)[4], const float * matrix, int lane) {
    unsigned b[4];
    transpose_fp32(v[0], v[1], b[0], b[1]);
    transpose_fp32(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 a = *reinterpret_cast<const uint4 *>(matrix + (k * 32 + lane) * 4);
        mma_tf32_bits(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b[2 * k], b[2 * k + 1]);
    }
}

template <int DV> struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk       qk;
        ControlChunk  control;
        __nv_bfloat16 value[kChunk * DV];
    } stage[kStages];

    uint64_t full[kStages], empty[kStages];
};

template <int DV> __device__ __forceinline__ void consume(RecurrenceShared<DV> & sm, const Args & args, int seq, int head,
                                                          int hg, int value_start, int chunks, int warp, int lane) {
    const int g = lane / 4, t = lane & 3;
    const int64_t state_base = ((int64_t) seq * args.H + hg) * kStateDim * kStateDim;
    const float * state_in   = args.state + state_base;
    float *       state_out  = args.state_out + state_base;

    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[kStateDim / 16][4];
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key   = mi * 16 + g;
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            state[mi][i] = state_in[(value + i % 2) * kStateDim + key + i / 2 * 8];
        }
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kStages;
        mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
        const auto & stage = sm.stage[slot];
        const auto & p     = stage.control;
        float prediction[4]{}, history[4]{};
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            const int key = mi * 16;
            unsigned  k[4], q[4];
            load_vector_bf16_a(stage.qk.k, key, lane, k);
            load_vector_bf16_a(stage.qk.q, key, lane, q);
            const auto & st = state[mi];
            const unsigned b0 = transposed_pair(st[0], st[1]), b1 = transposed_pair(st[2], st[3]);
            mma_bf16(prediction[0], prediction[1], prediction[2], prediction[3], k[0], k[1], k[2], k[3], b0, b1);
            mma_bf16(history[0], history[1], history[2], history[3], q[0], q[1], q[2], q[3], b0, b1);
        }
        // The warp owns all 128 keys of its eight value columns. Both
        // triangular products consume transposed accumulator pairs directly.
        const int col = warp * 8 + 2 * t;
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(stage.value + g * DV + col));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(stage.value + (g + 8) * DV + col));
        float r[4]{v0.x - p.key_prefix[g] * prediction[0], v0.y - p.key_prefix[g] * prediction[1],
                   v1.x - p.key_prefix[g + 8] * prediction[2], v1.y - p.key_prefix[g + 8] * prediction[3]};
        float delta[4]{};
        warp_product(delta, r, p.solve, lane);
        history[0] *= p.query_prefix[g];
        history[1] *= p.query_prefix[g];
        history[2] *= p.query_prefix[g + 8];
        history[3] *= p.query_prefix[g + 8];
        warp_product(history, delta, p.mqk, lane);
        {
            // FP32 output in the ggml layout [seq][token][head][value].
            const int row = lane / 4, ocol = value_start + warp * 8 + (lane & 3) * 2;
            const int t0  = chunk * kChunk + row;
            const int64_t o0 = (((int64_t) seq * args.tokens + t0) * args.H + hg) * kStateDim + ocol;
            if (t0 < args.tokens) {
                *reinterpret_cast<float2 *>(args.out + o0) = make_float2(history[0] * args.scale, history[1] * args.scale);
            }
            if (t0 + 8 < args.tokens) {
                *reinterpret_cast<float2 *>(args.out + o0 + (int64_t) 8 * args.H * kStateDim) =
                    make_float2(history[2] * args.scale, history[3] * args.scale);
            }
        }
        const unsigned d0 = transposed_pair(delta[0] * p.suffix[g], delta[1] * p.suffix[g]);
        const unsigned d1 = transposed_pair(delta[2] * p.suffix[g + 8], delta[3] * p.suffix[g + 8]);
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            auto & st = state[mi];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                st[i] *= p.prefix[kChunk - 1];
            }
            unsigned af[4];
            load_transposed_bf16_a(stage.qk.k, mi * 16, lane, af);
            mma_bf16(st[0], st[1], st[2], st[3], af[0], af[1], af[2], af[3], d0, d1);
        }
        __syncwarp();
        if (!lane) {
            mbarrier_arrive(&sm.empty[slot]);
        }
    }
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int value = value_start + warp * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            state_out[(value + i % 2) * kStateDim + mi * 16 + g + i / 2 * 8] = state[mi][i];
        }
    }
}

template <int DV> __global__ __launch_bounds__(kThreads<DV>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    Args args, const QkChunk * __restrict__ qk_workspace, const ControlChunk * __restrict__ control_workspace) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return;  // mbarrier.try_wait.parity and the cluster fence need sm_90; the host never launches this below compute capability 9.0
#else
    constexpr int consumers = DV / 8;
    constexpr int stripes   = kStateDim / DV;
    extern __shared__ __align__(256) unsigned char backing[];
    auto &    sm  = *reinterpret_cast<RecurrenceShared<DV> *>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int stripe = blockIdx.x % stripes;
    const int head   = (blockIdx.x / stripes) % args.H;
    const int seq    = blockIdx.x / (stripes * args.H);
    const int group  = args.H / args.H_k;
    const int qh     = head / group;
    const int hg     = ggml_head(head, group, args.H_k);
    const int value_start = stripe * DV;
    const int chunks      = args.chunks;
    const QkChunk *      qk_packets      = qk_workspace + ((int64_t) seq * args.H_k + qh) * chunks;
    const ControlChunk * control_packets = control_workspace + ((int64_t) seq * args.H + head) * chunks;
    if (!tid) {
        for (int j = 0; j < kStages; ++j) {
            mbarrier_init(&sm.full[j], 64);
            mbarrier_init(&sm.empty[j], consumers);
        }
        mbarrier_fence_init();
    }
    __syncthreads();
    // One warp produces packets. Each consumer owns all keys of eight
    // value columns, so both state projections and their solves stay warp-local.
    if (warp == consumers) {
        constexpr int vectors = kChunk * DV / 4;       // float4 vectors of one v tile
        constexpr int per_lane = (vectors + 31) / 32;  // vectors per lane
        float4 vreg[per_lane];
        auto load_v = [&](int chunk) {
#pragma unroll
            for (int m = 0; m < per_lane; ++m) {
                const int i = lane + 32 * m;
                vreg[m]     = make_float4(0.f, 0.f, 0.f, 0.f);
                if (i < vectors) {
                    const int row = i / (DV / 4), c4 = (i % (DV / 4)) * 4;
                    const int token = chunk * kChunk + row;
                    if (token < args.tokens) {
                        const int64_t off = (int64_t) seq * args.sv3 + (int64_t) token * args.sv2 + (int64_t) hg * args.sv1 + value_start + c4;
                        vreg[m] = *reinterpret_cast<const float4 *>(args.v + off);
                    }
                }
            }
        };
        if (chunks > 0) {
            load_v(0);
        }
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages;
            if (chunk >= kStages) {
                mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            }
            auto & stage = sm.stage[slot];
            const auto * qk_src = reinterpret_cast<const uint4 *>(qk_packets + chunk);
            auto * qk_dst       = reinterpret_cast<uint4 *>(&stage.qk);
#pragma unroll
            for (int i = lane; i < (int) (sizeof(QkChunk) / 16); i += 32) {
                cp_async_cg16(qk_dst + i, qk_src + i);
            }
            const auto * ctrl_src = reinterpret_cast<const uint4 *>(control_packets + chunk);
            auto * ctrl_dst       = reinterpret_cast<uint4 *>(&stage.control);
#pragma unroll
            for (int i = lane; i < (int) (sizeof(ControlChunk) / 16); i += 32) {
                cp_async_cg16(ctrl_dst + i, ctrl_src + i);
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(&sm.full[slot])) : "memory");
#pragma unroll
            for (int m = 0; m < per_lane; ++m) {
                const int i = lane + 32 * m;
                if (i < vectors) {
                    const int row = i / (DV / 4), c4 = (i % (DV / 4)) * 4;
                    uint2 packed;
                    packed.x = pack_bf16x2(vreg[m].x, vreg[m].y);
                    packed.y = pack_bf16x2(vreg[m].z, vreg[m].w);
                    *reinterpret_cast<uint2 *>(stage.value + row * DV + c4) = packed;
                }
            }
            mbarrier_arrive(&sm.full[slot]);
            if (chunk + 1 < chunks) {
                load_v(chunk + 1);
            }
        }
    } else {
        consume<DV>(sm, args, seq, head, hg, value_start, chunks, warp, lane);
    }
    __syncthreads();
#endif
}

// ----- host side -----

// Value tile of a launch (from plan.cpp: narrow stripes fill a small grid, wide ones cut packet reads).
static int select_value_tile(int H, int tokens, int n_seqs, int chunks_per_seq, int sm_count) {
    if (n_seqs == 1) {
        if (tokens <= 32) {
            return 16;
        }
        return tokens < 2048 ? 32 : 64;
    }
    const int64_t head_groups = (int64_t) n_seqs * H;
    if (head_groups <= sm_count / 16) {
        return 8;
    }
    int    best      = 64;
    double best_work = 1e300;
    struct Choice { int tile, cost; };
    for (const Choice c : { Choice{ 64, 34 }, Choice{ 32, 20 }, Choice{ 16, 13 } }) {
        const int    stripes    = kStateDim / c.tile;
        const double blocks     = (double) head_groups * stripes;
        const double waves      = std::ceil(blocks / sm_count);
        const double tail_waves = std::ceil((double) H * stripes / sm_count);
        const double work       = std::max(waves * chunks_per_seq, tail_waves * chunks_per_seq) * c.cost;
        if (work < best_work) {
            best      = c.tile;
            best_work = work;
        }
    }
    return best;
}

template <int DV> static void launch_recurrence(const Args & args, const QkChunk * qk, const ControlChunk * control,
                                                cudaStream_t stream) {
    constexpr size_t shared_bytes = sizeof(RecurrenceShared<DV>);
    static_assert(shared_bytes <= 48 * 1024);
    const int64_t blocks = (int64_t) args.n_seqs * args.H * (kStateDim / DV);
    chunk_recurrence_kernel<DV><<<(unsigned) blocks, kThreads<DV>, shared_bytes, stream>>>(args, qk, control);
}

struct Workspace {
    char * ptr  = nullptr;
    size_t size = 0;
};

static std::mutex                                  g_ws_mutex;
static std::map<std::pair<int, cudaStream_t>, Workspace> g_ws;

}  // namespace localai_gdn_ninfer

using namespace localai_gdn_ninfer;

bool localai_gdn_ninfer_shape_ok(const ggml_cuda_gdn_mma_args<float> & a) {
    if (!a.eligible || a.H_k != 16 || a.H != 32 || a.n_tokens < 64 || a.n_tokens > (1 << 24) || a.rq3 <= 0 ||
        a.n_seqs <= 0 || a.n_seqs > 4096) {
        return false;
    }
    // 16-byte loads of q, k and v.
    const uintptr_t p = (uintptr_t) a.q | (uintptr_t) a.k | (uintptr_t) a.v;
    if ((p & 15) != 0 || (a.sq1 | a.sq2 | a.sq3 | a.sv1 | a.sv2 | a.sv3) & 3) {
        return false;
    }
    return true;
}

bool localai_gdn_ninfer_launch(int device, const ggml_cuda_gdn_mma_args<float> & a, cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int chunks = (int) ((a.n_tokens + kChunk - 1) / kChunk);
    const size_t qk_bytes      = (size_t) a.n_seqs * a.H_k * chunks * sizeof(QkChunk);
    const size_t control_bytes = (size_t) a.n_seqs * a.H * chunks * sizeof(ControlChunk);
    const size_t need          = qk_bytes + control_bytes;
    char * ws = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ws_mutex);
        Workspace & w = g_ws[{ device, stream }];
        if (w.size < need) {
            if (w.ptr) {
                (void) cudaStreamSynchronize(stream);
                cudaFree(w.ptr);
                w = Workspace{};
            }
            if (cudaMalloc((void **) &w.ptr, need) != cudaSuccess) {
                (void) cudaGetLastError();
                w = Workspace{};
                return false;
            }
            w.size = need;
        }
        ws = w.ptr;
    }
    Args args = { a.q, a.k, a.v, a.g, a.beta, a.state, a.state_out, a.dst, (int) a.H, (int) a.H_k, (int) a.n_tokens,
                  (int) a.n_seqs, (int) a.rq3, chunks, a.sq1, a.sq2, a.sq3, a.sv1, a.sv2, a.sv3, a.sb1, a.sb2, a.sb3, a.scale };
    auto * qk      = reinterpret_cast<QkChunk *>(ws);
    auto * control = reinterpret_cast<ControlChunk *>(ws + qk_bytes);
    const int64_t blocks = (int64_t) a.H_k * chunks * a.n_seqs;
    prepare_kernel<<<(unsigned) blocks, 256, 0, stream>>>(args, qk, control);
    const int sm_count = ggml_cuda_info().devices[device].nsm;
    switch (select_value_tile((int) a.H, (int) a.n_tokens, (int) a.n_seqs, chunks, sm_count)) {
        case 64: launch_recurrence<64>(args, qk, control, stream); break;
        case 32: launch_recurrence<32>(args, qk, control, stream); break;
        case 16: launch_recurrence<16>(args, qk, control, stream); break;
        default: launch_recurrence<8>(args, qk, control, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool localai_gdn_ninfer_shape_ok(const ggml_cuda_gdn_mma_args<float> &) { return false; }
bool localai_gdn_ninfer_launch(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t) { return false; }

#endif
