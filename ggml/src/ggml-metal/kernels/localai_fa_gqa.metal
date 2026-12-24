// LocalAI: GQA decode flash attention, added by LocalAI's backend/cpp/llama-cpp/patches/0071-metal-fa-gqa-rows.patch
//
// kernel_flash_attn_ext_vec runs one threadgroup per query head, so with GQA every head of a
// group reads the K/V of the group again, and every block of query rows reads it again too.
// Here a threadgroup takes R (query row, head) pairs of one KV head - the heads of the group
// and the rows of the batch - and each simdgroup loads and dequantizes every K/V element once
// for all R pairs. The host uses it only where it measured faster (ggml-metal-localai-fa.cpp).
// The math is the one of kernel_flash_attn_ext_vec: the same online softmax,
// the same split of the KV over NWG workgroups and the same output layout, so the upstream
// kernel_flash_attn_ext_vec_reduce combines the workgroups.

#include "common.h"
#include "dequantize.h"

#define FC_LOCALAI_FA_GQA 9100

constant bool    FC_localai_fa_gqa_has_mask  [[function_constant(FC_LOCALAI_FA_GQA + 0)]];
constant bool    FC_localai_fa_gqa_has_sinks [[function_constant(FC_LOCALAI_FA_GQA + 1)]];
constant bool    FC_localai_fa_gqa_has_scap  [[function_constant(FC_LOCALAI_FA_GQA + 2)]];
constant bool    FC_localai_fa_gqa_has_kvpad [[function_constant(FC_LOCALAI_FA_GQA + 3)]];
constant int32_t FC_localai_fa_gqa_nsg       [[function_constant(FC_LOCALAI_FA_GQA + 4)]];
constant int32_t FC_localai_fa_gqa_nwg       [[function_constant(FC_LOCALAI_FA_GQA + 5)]];

template<
    typename kd4_t, short nl_k, void (*deq_k)(device const kd4_t *, short, thread half4 &),
    typename vd4_t, short nl_v, void (*deq_v)(device const vd4_t *, short, thread half4 &),
    short DK,  // K head size
    short DV,  // V head size
    short NE,  // KV rows per simdgroup step (lanes along the head: 32/NE)
    short R>   // (query row, head) pairs per threadgroup
kernel void kernel_localai_fa_gqa(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short C   = 32; // KV rows per simdgroup per step
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE;
    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;
    constexpr short PK4 = PAD2(DK, 128)/4;
    constexpr short PV4 = PAD2(DV, 128)/4;
    constexpr short SH  = 4*R*C; // scratch halfs per simdgroup: scores (float) and mask (half)

    static_assert(DK4 % NL == 0 && DV4 % NL == 0, "head size must be a multiple of 4*NL");

    const short NSG = FC_localai_fa_gqa_nsg;
    const short NWG = FC_localai_fa_gqa_nwg;

    const short iwg  = tgpig.z%NWG;
    const int   iq3  = tgpig.z/NWG;
    const int   ikv2 = tgpig.y;
    const int   ikv3 = iq3/(args.ne03/args.ne_12_3);

    const int G  = args.ne02/args.ne_12_2; // query heads per KV head
    const int NV = G*args.ne01;            // pairs of this KV head

    // pair r of this threadgroup: query row vi[r], head vh[r]
    int  vi[R];
    int  vh[R];
    bool vok[R];

    FOR_UNROLL (short r = 0; r < R; ++r) {
        const int  pv = tgpig.x*R + r;
        const bool ok = pv < NV;
        const int  pc = ok ? pv : tgpig.x*R;

        vok[r] = ok;
        vi[r]  = pc/G;
        vh[r]  = ikv2*G + pc%G;
    }

    threadgroup half4  * sq4 = (threadgroup half4  *) shmem;
    threadgroup float  * ss  = (threadgroup float  *) (shmem + R*4*PK4 + sgitg*SH);
    threadgroup half   * sm  = (threadgroup half   *) (shmem + R*4*PK4 + sgitg*SH + 2*R*C);
    threadgroup float4 * so4 = (threadgroup float4 *) (shmem + R*4*PK4 + NSG*SH + 2*sgitg*R*4*PV4);

    // load the queries, all simdgroups together
    for (int j = sgitg*NW + tiisg; j < R*PK4; j += NSG*NW) {
        const short r = j/PK4;
        const short i = j%PK4;

        half4 val = 0.0h;
        if (i < DK4) {
            for (short rr = 0; rr < R; ++rr) {
                if (rr == r && vok[rr]) {
                    val = (half4) ((device const float4 *) (q + vi[rr]*args.nb01 + vh[rr]*args.nb02 + iq3*args.nb03))[i];
                }
            }
        }
        sq4[j] = val;
    }

    for (short i = tiisg; i < R*DV4; i += NW) {
        so4[i] = 0.0f;
    }

    for (short i = tiisg; i < SH/2; i += NW) {
        ss[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tx = tiisg%NL;
    const short ty = tiisg/NL;

    {
        float S[R];
        float M[R];

        FOR_UNROLL (short r = 0; r < R; ++r) {
            S[r] = 0.0f;
            M[r] = -FLT_MAX/2;
        }

        device const char * kh = k + ikv2*args.nb12 + ikv3*args.nb13;
        device const char * vhd = v + ikv2*args.nb22 + ikv3*args.nb23;

        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            const int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            device const char * kc = kh + ic*args.nb11;
            device const char * vc = vhd + ic*args.nb21;

            // the last partial block reads K, V and the mask from the pad buffer
            const bool padded = FC_localai_fa_gqa_has_kvpad && ic + C > args.ne11;

            device const half * pmask = (device const half *) mask;

            if (padded) {
                device const char * kp = pad;
                device const char * vp = kp + args.nb11*C*args.ne_12_2*args.ne_12_3;

                pmask = (device const half *) (vp + args.nb21*C*args.ne_12_2*args.ne_12_3);

                kc = kp + (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                vc = vp + (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;
            }

            FOR_UNROLL (short r = 0; r < R; ++r) {
                half mv = 0.0h;

                if (!vok[r]) {
                    mv = -MAXHALF;
                } else if (FC_localai_fa_gqa_has_mask) {
                    if (padded) {
                        mv = pmask[vi[r]*C + (vh[r]%args.ne32)*(C*args.ne31) + (iq3%args.ne33)*(C*args.ne31*args.ne32) + tiisg];
                    } else {
                        mv = ((device const half *) (mask + vi[r]*args.nb31 + (vh[r]%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33))[ic + tiisg];
                    }
                } else if (padded && ic + tiisg >= args.ne11) {
                    mv = -MAXHALF;
                }

                sm[r*C + tiisg] = mv;
            }

            // skip the block when the mask hides it for all pairs
            {
                bool any_finite = false;
                FOR_UNROLL (short r = 0; r < R; ++r) {
                    if (simd_max(sm[r*C + tiisg]) > -MAXHALF) {
                        any_finite = true;
                    }
                }
                if (!any_finite) {
                    continue;
                }
            }

            // Q*K^T: each K element is dequantized once for all R pairs
            {
                float mqk[R][C/NE];

                FOR_UNROLL (short r = 0; r < R; ++r) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        mqk[r][cc] = 0.0f;
                    }
                }

                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    device const kd4_t * pk = (device const kd4_t *) (kc + (NE*cc + ty)*args.nb11);

                    FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                        const short i = ii*NL + tx;

                        half4 mk;
                        deq_k(pk + i/nl_k, i%nl_k, mk);

                        FOR_UNROLL (short r = 0; r < R; ++r) {
                            mqk[r][cc] += dot((float4) mk, (float4) sq4[r*PK4 + i]);
                        }
                    }

                    // sum over the NL lanes of each KV row, then broadcast
                    FOR_UNROLL (short r = 0; r < R; ++r) {
                        FOR_UNROLL (short off = NL/2; off > 0; off /= 2) {
                            mqk[r][cc] += simd_shuffle_down(mqk[r][cc], off);
                        }
                        mqk[r][cc] = simd_shuffle(mqk[r][cc], NL*ty);
                    }
                }

                FOR_UNROLL (short r = 0; r < R; ++r) {
                    float s = mqk[r][tx]*args.scale;

                    if (FC_localai_fa_gqa_has_scap) {
                        s = args.logit_softcap*precise::tanh(s);
                    }

                    ss[r*C + NE*tx + ty] = s + (float) sm[r*C + NE*tx + ty];
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            FOR_UNROLL (short r = 0; r < R; ++r) {
                const float m = M[r];
                const float s = ss[r*C + tiisg];

                M[r] = simd_max(max(M[r], s));

                const float ms = exp(m - M[r]);
                const float vs = exp(s - M[r]);

                S[r] = S[r]*ms + simd_sum(vs);

                ss[r*C + tiisg] = vs;

                if (ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[r*DV4 + ii*NL + tx] *= ms;
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O += P*V: each V element is dequantized once for all R pairs
            {
                float4 lo[R][DV4/NL];

                FOR_UNROLL (short r = 0; r < R; ++r) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        lo[r][ii] = 0.0f;
                    }
                }

                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    device const vd4_t * pv = (device const vd4_t *) (vc + (NE*cc + ty)*args.nb21);

                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        const short i = ii*NL + tx;

                        half4 mv;
                        deq_v(pv + i/nl_v, i%nl_v, mv);

                        FOR_UNROLL (short r = 0; r < R; ++r) {
                            lo[r][ii] += (float4) mv*ss[r*C + NE*cc + ty];
                        }
                    }
                }

                // sum over the NE KV rows of each step
                FOR_UNROLL (short r = 0; r < R; ++r) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        FOR_UNROLL (short off = NW/2; off >= NL; off /= 2) {
                            lo[r][ii][0] += simd_shuffle_down(lo[r][ii][0], off);
                            lo[r][ii][1] += simd_shuffle_down(lo[r][ii][1], off);
                            lo[r][ii][2] += simd_shuffle_down(lo[r][ii][2], off);
                            lo[r][ii][3] += simd_shuffle_down(lo[r][ii][3], off);
                        }
                    }
                }

                if (ty == 0) {
                    FOR_UNROLL (short r = 0; r < R; ++r) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[r*DV4 + ii*NL + tx] += lo[r][ii];
                        }
                    }
                }
            }
        }

        if (FC_localai_fa_gqa_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short r = 0; r < R; ++r) {
                const float m = M[r];
                const float s = tiisg == 0 ? ((device const float *) sinks)[vh[r]] : -FLT_MAX/2;

                M[r] = simd_max(max(M[r], s));

                const float ms = exp(m - M[r]);
                const float vs = exp(s - M[r]);

                S[r] = S[r]*ms + simd_sum(vs);

                if (ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[r*DV4 + ii*NL + tx] *= ms;
                    }
                }
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            FOR_UNROLL (short r = 0; r < R; ++r) {
                ss[2*r + 0] = S[r];
                ss[2*r + 1] = M[r];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // combine the simdgroups
    for (short rs = NSG/2; rs > 0; rs >>= 1) {
        if (sgitg < rs) {
            FOR_UNROLL (short r = 0; r < R; ++r) {
                const float S0 = ss[               2*r + 0];
                const float S1 = ss[rs*(SH/2) +    2*r + 0];
                const float M0 = ss[               2*r + 1];
                const float M1 = ss[rs*(SH/2) +    2*r + 1];

                const float Mx  = max(M0, M1);
                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                if (tiisg == 0) {
                    ss[2*r + 0] = S0*ms0 + S1*ms1;
                    ss[2*r + 1] = Mx;
                }

                for (short i = tiisg; i < DV4; i += NW) {
                    so4[r*DV4 + i] = so4[r*DV4 + i]*ms0 + so4[r*DV4 + i + rs*R*PV4]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // store, with the layout of kernel_flash_attn_ext_vec
    if (sgitg == 0) {
        const int64_t nrows = (int64_t) args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG;

        FOR_UNROLL (short r = 0; r < R; ++r) {
            if (!vok[r]) {
                continue;
            }

            const int64_t rid = (int64_t) iq3*args.ne2*args.ne1 + vh[r] + (int64_t) vi[r]*args.ne1;

            const float Sval = NWG == 1 ? (ss[2*r + 0] == 0.0f ? 0.0f : 1.0f/ss[2*r + 0]) : 1.0f;

            for (short i = tiisg; i < DV4; i += NW) {
                dst4[rid*DV4*NWG + NWG*i + iwg] = so4[r*DV4 + i]*Sval;
            }

            if (NWG > 1 && tiisg == 0) {
                dst1[rid*(2*NWG) + 2*iwg + 0] = ss[2*r + 0];
                dst1[rid*(2*NWG) + 2*iwg + 1] = ss[2*r + 1];
            }
        }
    }
}

#define LOCALAI_FA_GQA_F16(D, NE, R) \
template [[host_name("kernel_localai_fa_gqa_f16_dk" #D "_ne" #NE "_r" #R)]]  kernel decltype(kernel_localai_fa_gqa<half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, D, D, NE, R>) kernel_localai_fa_gqa<half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, D, D, NE, R>;

#define LOCALAI_FA_GQA_Q8_0(D, NE, R) \
template [[host_name("kernel_localai_fa_gqa_q8_0_dk" #D "_ne" #NE "_r" #R)]] kernel decltype(kernel_localai_fa_gqa<block_q8_0, 8, dequantize_q8_0_t4, block_q8_0, 8, dequantize_q8_0_t4, D, D, NE, R>) kernel_localai_fa_gqa<block_q8_0, 8, dequantize_q8_0_t4, block_q8_0, 8, dequantize_q8_0_t4, D, D, NE, R>;

// the variants ggml_metal_localai_fa_gqa picks
LOCALAI_FA_GQA_Q8_0( 64, 4, 4)
LOCALAI_FA_GQA_Q8_0(128, 4, 2)
LOCALAI_FA_GQA_F16 ( 64, 4, 2)
