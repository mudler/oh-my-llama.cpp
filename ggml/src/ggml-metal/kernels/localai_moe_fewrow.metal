// LocalAI: few-row MUL_MAT_ID kernel, added by LocalAI's backend/cpp/llama-cpp/patches/0070-metal-moe-fewrow.patch
//
// Below 32 tokens, upstream runs kernel_mul_mv_id: one mat-vec per (token, slot) pair, so the
// pairs routed to the same expert each read and dequantize the rows of that expert. A
// speculative verify window or a few decoding sequences routes several of its tokens to the
// same experts, and pays for those reads again per token.
//
// This kernel keeps the grid of kernel_mul_mv_id (row blocks x pairs). The threadgroup of the
// first pair of an expert (the leader) computes the rows of every pair routed to that expert: the
// 32 threads of a simdgroup split K, load the src1 chunk of up to 4 pairs once and use it for 4
// src0 rows. The threadgroups of the other pairs of that expert exit at once. Every output row is
// written by exactly one threadgroup.

#include "common.h"
#include "dequantize.h"

#define FC_LOCALAI_MOE_FEWROW 9000

constant short FC_localai_moe_fewrow_nsg [[function_constant(FC_LOCALAI_MOE_FEWROW + 0)]]; // simdgroups per threadgroup
constant short FC_localai_moe_fewrow_nrl [[function_constant(FC_LOCALAI_MOE_FEWROW + 1)]]; // row blocks per threadgroup

// src0 rows per simdgroup: the 32 threads of a simdgroup split K and share each src1 chunk over these rows
constant constexpr short LOCALAI_MOE_NR0 = 4;

// the most (token, slot) pairs of the op (the host checks it), and the most pairs per pass over the weights
constant constexpr short LOCALAI_MOE_NPAIR = 256;
constant constexpr short LOCALAI_MOE_RMAX  = 4;

// one pass over the K dimension of the LOCALAI_MOE_NR0 src0 rows from i01 for the R pairs at yoff/doff (n valid)
template<short R, typename block_q, short nl, void (*deq)(device const block_q *, short, thread float4x4 &)>
static inline void localai_moe_rows(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * x0,
        device const char * src1,
        device       char * dst,
        threadgroup const uint32_t * yoff,
        threadgroup const uint32_t * doff,
        short n,
        int   i01,
        ushort tiisg) {
    device const float4x4 * y[R];

    FOR_UNROLL (short r = 0; r < R; ++r) {
        // the padding pairs repeat the last valid pair, their sums are not stored
        y[r] = (device const float4x4 *) (src1 + yoff[r < n ? r : n - 1]);
    }

    device const block_q * x[LOCALAI_MOE_NR0];

    FOR_UNROLL (short j = 0; j < LOCALAI_MOE_NR0; ++j) {
        // rows past the end read the last row and are not stored
        x[j] = (device const block_q *) (x0 + min(i01 + j, args.ne01 - 1)*args.nb01);
    }

    float sumf[LOCALAI_MOE_NR0][R];

    FOR_UNROLL (short j = 0; j < LOCALAI_MOE_NR0; ++j) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            sumf[j][r] = 0.0f;
        }
    }

    // chunks of 16 weights, one per thread and step
    const int nch = args.ne00/16;

    for (int ich = tiisg; ich < nch; ich += N_SIMDWIDTH) {
        float4x4 yc[R];

        FOR_UNROLL (short r = 0; r < R; ++r) {
            yc[r] = y[r][ich];
        }

        FOR_UNROLL (short j = 0; j < LOCALAI_MOE_NR0; ++j) {
            float4x4 w;
            deq(x[j] + ich/nl, ich%nl, w);

            FOR_UNROLL (short r = 0; r < R; ++r) {
                sumf[j][r] += dot(w[0], yc[r][0]) + dot(w[1], yc[r][1]) + dot(w[2], yc[r][2]) + dot(w[3], yc[r][3]);
            }
        }
    }

    FOR_UNROLL (short j = 0; j < LOCALAI_MOE_NR0; ++j) {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            const float sum = simd_sum(sumf[j][r]);

            if (tiisg == 0 && r < n && i01 + j < args.ne01) {
                ((device float *) dst + doff[r])[i01 + j] = sum;
            }
        }
    }
}

template<typename block_q, short nl, void (*deq)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_localai_mul_mv_id_fewrow(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_localai_moe_fewrow_nsg;
    const short NRL = FC_localai_moe_fewrow_nrl;

    const int z     = tgpig.z;
    const int npair = args.nei0*args.nei1;

    // the expert ids of all pairs, then per simdgroup the src1 and dst offsets of the pairs of this expert
    threadgroup int16_t  * sids = (threadgroup int16_t  *) shmem;
    threadgroup uint32_t * yoff = (threadgroup uint32_t *) (shmem + 2*LOCALAI_MOE_NPAIR) + sgitg*2*LOCALAI_MOE_NPAIR;
    threadgroup uint32_t * doff = yoff + LOCALAI_MOE_NPAIR;

    for (int k = tiitg; k < npair; k += NSG*N_SIMDWIDTH) {
        const int it = k/args.nei0;
        const int is = k - it*args.nei0;

        sids[k] = (int16_t) ((device const int32_t *) (ids + it*args.nbi1))[is];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int16_t e = sids[z];

    if (e < 0) {
        // a skipped slot: zero its output row, as kernel_mul_mv_id does
        device float * dst_row = (device float *) dst + (int64_t) (z%args.nei0)*args.ne0 + (int64_t) (z/args.nei0)*args.ne1*args.ne0;

        for (short rl = 0; rl < NRL; ++rl) {
            const int i01 = ((tgpig.x*NRL + rl)*NSG + sgitg)*LOCALAI_MOE_NR0;
            for (short j = tiisg; j < LOCALAI_MOE_NR0; j += N_SIMDWIDTH) {
                if (i01 + j < args.ne01) {
                    dst_row[i01 + j] = 0.0f;
                }
            }
        }
        return;
    }

    // only the first pair of an expert does the work
    {
        bool dup = false;
        for (int k = tiisg; k < z; k += N_SIMDWIDTH) {
            dup = dup || sids[k] == e;
        }
        if (simd_any(dup)) {
            return;
        }
    }

    // the pairs of this expert, in order
    short n = 0;

    for (int base = z; base < npair; base += N_SIMDWIDTH) {
        const int  k   = base + tiisg;
        const bool hit = k < npair && sids[k] == e;

        const short pos = simd_prefix_exclusive_sum((short) hit);

        if (hit) {
            const short j  = n + pos;
            const int   it = k/args.nei0;
            const int   is = k - it*args.nei0;

            yoff[j] = (is%args.ne11)*args.nb11 + it*args.nb12;
            doff[j] = is*args.ne0 + it*args.ne1*args.ne0;
        }

        n += simd_sum((short) hit);
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const char * x0 = src0s + e*args.nb02;

    for (short rl = 0; rl < NRL; ++rl) {
        const int i01 = ((tgpig.x*NRL + rl)*NSG + sgitg)*LOCALAI_MOE_NR0;

        for (short p = 0; p < n; p += LOCALAI_MOE_RMAX) {
            const short c = n - p < LOCALAI_MOE_RMAX ? n - p : LOCALAI_MOE_RMAX;

            if (c == 1) {
                localai_moe_rows<1, block_q, nl, deq>(args, x0, src1, dst, yoff + p, doff + p, c, i01, tiisg);
            } else if (c == 2) {
                localai_moe_rows<2, block_q, nl, deq>(args, x0, src1, dst, yoff + p, doff + p, c, i01, tiisg);
            } else {
                localai_moe_rows<4, block_q, nl, deq>(args, x0, src1, dst, yoff + p, doff + p, c, i01, tiisg);
            }
        }
    }
}

typedef decltype(kernel_localai_mul_mv_id_fewrow<block_q8_0, 2, dequantize_q8_0>) kernel_localai_mul_mv_id_fewrow_t;

template [[host_name("kernel_localai_mul_mv_id_fewrow_q8_0")]] kernel kernel_localai_mul_mv_id_fewrow_t kernel_localai_mul_mv_id_fewrow<block_q8_0, 2, dequantize_q8_0>;
