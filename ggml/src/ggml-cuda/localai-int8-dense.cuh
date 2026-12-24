#pragma once

// LocalAI: int8 W8A8 for the dense projections of a prompt batch (0122).
//
// MMQ multiplies the quantized weights with an activation that it quantizes to Q8_1 (one scale per 32 values),
// and unpacks the K-quant or Q8_0 blocks on the fly, which keeps the tensor cores of Blackwell at 40 to 60 TOPS.
// With this switch the dense projections named below run a plain int8 GEMM instead: the weights are turned into
// int8 rows with one scale per row the first time they are used (from the existing Q5_K, Q6_K or Q8_0 data, no new
// file), each activation row gets one scale per token, and mma.sync m16n8k32 s8 sums exactly in int32 over all of K.
// It reaches 100 to 135 TOPS on GB10 and 66 to 69 on Thor. The result is not the result of MMQ: the activation
// error is larger (one scale per token instead of per 32 values) and the weight rows are rounded a second time.
//
// Which matmuls: src1 F32 with at least 128 columns (prompt batches, not decode), K a multiple of 64 and N a
// multiple of 128, a weight that is a whole tensor (no view) of type Q5_K, Q6_K or Q8_0, named attn_qkv_gate,
// attn_q, attn_output or ssm_out, from block LOCALAI_INT8_DENSE_FIRST_LAYER on. The other dense matmuls, the
// routed experts and the output head keep MMQ.
//
// Switch: LLAMA_LOCALAI_INT8_DENSE, read once. 0 = MMQ everywhere, 1 = on for every NVIDIA GPU of compute
// capability 8.0 or newer, unset = on for NVIDIA Thor (cc 11.0) and GB10 (cc 12.1) only, the GPUs where it measured
// faster. LLAMA_LOCALAI_INT8_DENSE_FIRST sets the first block (default LOCALAI_INT8_DENSE_FIRST_LAYER), for tests.
//
// The int8 rows live in device memory next to the weights (about 1 byte per weight plus 4 bytes per row). They are
// built outside CUDA graph capture; a matmul whose rows are not built yet while a graph is captured stays on MMQ.
// A budget (LOCALAI_INT8_DENSE_BUDGET) stops the build, so a model with many large dense weights keeps MMQ for the
// rest. The rows of a backend buffer are freed with the buffer.

#include "common.cuh"
#include "convert.cuh"
#include "localai-int8-dense-policy.cuh"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

__device__ __forceinline__ uint32_t li8d_smem_u32(const void* p){ return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void li8d_cp16(uint32_t dst, const void* src){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src)); }
__device__ __forceinline__ void li8d_cp_commit(){ asm volatile("cp.async.commit_group;\n"::); }
template<int N> __device__ __forceinline__ void li8d_cp_wait(){ asm volatile("cp.async.wait_group %0;\n"::"n"(N)); }
__device__ __forceinline__ void li8d_ldsm4(uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d,uint32_t addr){
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(addr)); }
__device__ __forceinline__ void li8d_mma_s8(int* c,const uint32_t* a,uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1)); }

template<int BN, int STAGES>
__global__ __launch_bounds__(256) void li8d_gemm(const int8_t* __restrict__ W,const float* __restrict__ ws,
    const int8_t* __restrict__ X,const float* __restrict__ xs,float* __restrict__ Y,int N,int K,int T,int Tvalid){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM=128, BK=64, WN=BN/4, NI=WN/8;
  extern __shared__ __align__(128) uint8_t sm[];
  const int nT=T/BN; const int tn=blockIdx.x/nT, tt=blockIdx.x%nT;   // token tile fastest: weight tile read once
  const int n0=tn*BM, t0=tt*BN;
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, wm=warp&1, wn=warp>>1;
  const int8_t* Wg=W+(size_t)n0*K; const int8_t* Xg=X+(size_t)t0*K;
  constexpr int A_BYTES=BM*BK, B_BYTES=BN*BK, ST=A_BYTES+B_BYTES;
  auto load=[&](int stage,int kt){
    uint8_t* sA=sm+stage*ST; uint8_t* sB=sA+A_BYTES;
    #pragma unroll
    for(int i=0;i<BM*4/256;i++){ int ch=tid+i*256; int r=ch>>2,c=ch&3; li8d_cp16(li8d_smem_u32(sA+r*64+((c^((r>>1)&3))<<4)), Wg+(size_t)r*K+kt*BK+c*16); }
    #pragma unroll
    for(int i=0;i<BN*4/256;i++){ int ch=tid+i*256; int r=ch>>2,c=ch&3; li8d_cp16(li8d_smem_u32(sB+r*64+((c^((r>>1)&3))<<4)), Xg+(size_t)r*K+kt*BK+c*16); }
  };
  int acc[4][NI][4]; 
  #pragma unroll
  for(int i=0;i<4;i++)
    #pragma unroll
    for(int j=0;j<NI;j++)
      #pragma unroll
      for(int q=0;q<4;q++) acc[i][j][q]=0;
  const int KT=K/BK;
  #pragma unroll
  for(int s=0;s<STAGES-1;s++){ if(s<KT) load(s,s); li8d_cp_commit(); }
  for(int kt=0;kt<KT;kt++){
    li8d_cp_wait<STAGES-2>(); __syncthreads();
    { int nk=kt+STAGES-1; if(nk<KT) load(nk%STAGES,nk); li8d_cp_commit(); }
    const uint8_t* sA=sm+(kt%STAGES)*ST; const uint8_t* sB=sA+A_BYTES;
    #pragma unroll
    for(int ks=0;ks<2;ks++){
      uint32_t a[4][4];
      #pragma unroll
      for(int mi=0;mi<4;mi++){ int r=wm*64+mi*16+(lane&15); int c=ks*2+(lane>>4);
        li8d_ldsm4(a[mi][0],a[mi][1],a[mi][2],a[mi][3],li8d_smem_u32(sA+r*64+((c^((r>>1)&3))<<4))); }
      uint32_t b[NI][2];
      #pragma unroll
      for(int nj=0;nj<NI;nj+=2){ int r=wn*WN+nj*8+(lane&7)+((lane>>4)<<3); int c=ks*2+((lane>>3)&1);
        li8d_ldsm4(b[nj][0],b[nj][1],b[nj+1][0],b[nj+1][1],li8d_smem_u32(sB+r*64+((c^((r>>1)&3))<<4))); }
      #pragma unroll
      for(int mi=0;mi<4;mi++)
        #pragma unroll
        for(int nj=0;nj<NI;nj++) li8d_mma_s8(acc[mi][nj],a[mi],b[nj][0],b[nj][1]);
    }
  }
  const int g=lane>>2, q=lane&3;
  #pragma unroll
  for(int mi=0;mi<4;mi++){
    int nr0=n0+wm*64+mi*16+g, nr1=nr0+8; float s0=ws[nr0], s1=ws[nr1];
    #pragma unroll
    for(int nj=0;nj<NI;nj++){
      int tc=t0+wn*WN+nj*8+q*2; float x0=xs[tc], x1=xs[tc+1];
      if(tc<Tvalid){ Y[(size_t)tc*N+nr0]=acc[mi][nj][0]*s0*x0; Y[(size_t)tc*N+nr1]=acc[mi][nj][2]*s1*x0; }
      if(tc+1<Tvalid){ Y[(size_t)(tc+1)*N+nr0]=acc[mi][nj][1]*s0*x1; Y[(size_t)(tc+1)*N+nr1]=acc[mi][nj][3]*s1*x1; }
    }
  }
#else
  NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 800
}

// per-token int8 quantise: one block per token
static __global__ void li8d_quant_tok(const float* __restrict__ x,int8_t* __restrict__ q,float* __restrict__ s,int K){
  const float4* xr=(const float4*)(x+(size_t)blockIdx.x*K); float m=0;
  for(int i=threadIdx.x;i<K/4;i+=blockDim.x){ float4 v=xr[i]; m=fmaxf(m,fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)))); }
  __shared__ float red[32];
  for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,o));
  if((threadIdx.x&31)==0) red[threadIdx.x>>5]=m; __syncthreads();
  if(threadIdx.x<32){ m=threadIdx.x<(blockDim.x>>5)?red[threadIdx.x]:0; for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,o)); if(threadIdx.x==0) red[0]=m; }
  __syncthreads(); m=red[0]; float sc=m/127.f, inv=m>0?127.f/m:0; if(threadIdx.x==0) s[blockIdx.x]=sc;
  char4* qr=(char4*)(q+(size_t)blockIdx.x*K);
  for(int i=threadIdx.x;i<K/4;i+=blockDim.x){ float4 v=xr[i]; char4 o; o.x=(signed char)lrintf(v.x*inv); o.y=(signed char)lrintf(v.y*inv); o.z=(signed char)lrintf(v.z*inv); o.w=(signed char)lrintf(v.w*inv); qr[i]=o; }
}

// per-token int8 quantise, one warp per token with the row in registers: NV float4 per lane, K = NV * 128. Same arithmetic as
// li8d_quant_tok (the maximum is exact, the scale and the rounding are the same expressions), so the same bytes; no shared memory,
// no block barrier. 8 tokens per block.
template<int NV>
static __global__ void li8d_quant_tok_w(const float* __restrict__ x,int8_t* __restrict__ q,float* __restrict__ s,int T){
  const int tok=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
  if(tok>=T) return;
  const float4* xr=(const float4*)(x+(size_t)tok*(NV*128)); float4 v[NV]; float m=0;
  #pragma unroll
  for(int i=0;i<NV;i++){ v[i]=xr[lane+i*32]; m=fmaxf(m,fmaxf(fmaxf(fabsf(v[i].x),fabsf(v[i].y)),fmaxf(fabsf(v[i].z),fabsf(v[i].w)))); }
  #pragma unroll
  for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,o));
  float sc=m/127.f, inv=m>0?127.f/m:0; if(lane==0) s[tok]=sc;
  char4* qr=(char4*)(q+(size_t)tok*(NV*128));
  #pragma unroll
  for(int i=0;i<NV;i++){ char4 o; o.x=(signed char)lrintf(v[i].x*inv); o.y=(signed char)lrintf(v[i].y*inv); o.z=(signed char)lrintf(v[i].z*inv); o.w=(signed char)lrintf(v[i].w*inv); qr[lane+i*32]=o; }
}

static void li8d_quantise_tokens(const float* x,int8_t* q,float* s,int K,int T,cudaStream_t st){
  const int blocks=(T+7)/8;
  if(!localai_int8_dense_warp_quant_enabled()){ li8d_quant_tok<<<T,256,0,st>>>(x,q,s,K); return; }
  switch(K){
    case 256:  li8d_quant_tok_w<2><<<blocks,256,0,st>>>(x,q,s,T); return;
    case 512:  li8d_quant_tok_w<4><<<blocks,256,0,st>>>(x,q,s,T); return;
    case 1024: li8d_quant_tok_w<8><<<blocks,256,0,st>>>(x,q,s,T); return;
    case 2048: li8d_quant_tok_w<16><<<blocks,256,0,st>>>(x,q,s,T); return;
    case 4096: li8d_quant_tok_w<32><<<blocks,256,0,st>>>(x,q,s,T); return;
    default:   li8d_quant_tok<<<T,256,0,st>>>(x,q,s,K); return;
  }
}

// row-wise int8 quantise of a float weight matrix [N][K]: one block per row
static __global__ void li8d_quant_rows(const float* __restrict__ w,int8_t* __restrict__ q,float* __restrict__ s,int K){
  const float4* xr=(const float4*)(w+(size_t)blockIdx.x*K); float m=0;
  for(int i=threadIdx.x;i<K/4;i+=blockDim.x){ float4 v=xr[i]; m=fmaxf(m,fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)))); }
  __shared__ float red[32];
  for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,o));
  if((threadIdx.x&31)==0) red[threadIdx.x>>5]=m; __syncthreads();
  if(threadIdx.x<32){ m=threadIdx.x<(blockDim.x>>5)?red[threadIdx.x]:0; for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(~0u,m,o)); if(threadIdx.x==0) red[0]=m; }
  __syncthreads(); m=red[0]; float inv=m>0?127.f/m:0; if(threadIdx.x==0) s[blockIdx.x]=m/127.f;
  char4* qr=(char4*)(q+(size_t)blockIdx.x*K);
  for(int i=threadIdx.x;i<K/4;i+=blockDim.x){ float4 v=xr[i]; char4 o; o.x=(signed char)lrintf(v.x*inv); o.y=(signed char)lrintf(v.y*inv); o.z=(signed char)lrintf(v.z*inv); o.w=(signed char)lrintf(v.w*inv); qr[i]=o; }
}

struct localai_int8_dense_weight { int8_t * q; float * s; size_t bytes; };

struct localai_int8_dense_cache {
    std::mutex mtx;
    std::unordered_map<const void *, localai_int8_dense_weight> map; // key: the device pointer of the weight
    size_t bytes = 0;
};

// The int8 image of the activation of the last matmul that went through this path (0146): the next matmul that reads the
// same tensor (the two input projections of a GDN layer, q, k and v, the gate and up of the shared expert) takes it
// instead of quantising the tensor again. Per backend context; dropped at the start of every graph.
struct localai_int8_dense_keep {
    bool valid = false;
    const ggml_tensor * src1 = nullptr;
    const void * data = nullptr;
    int64_t K = 0, T = 0;
    size_t nb1 = 0;
    cudaStream_t stream = nullptr;
    int8_t * xq = nullptr;
    float * xs = nullptr;
    size_t cap_q = 0, cap_s = 0;
};

// inline: ggml-cuda.cu (forget) and mm.cu (matmul) must share one cache
inline localai_int8_dense_cache & localai_int8_dense_state() {
    static localai_int8_dense_cache * cache = new localai_int8_dense_cache; // never destroyed: the CUDA context may be gone at exit
    return *cache;
}

// Backend buffer freed: forget and free the int8 rows of the weights inside it.
static void localai_int8_dense_forget(const void * base, const size_t size) {
    localai_int8_dense_cache & c = localai_int8_dense_state();
    std::lock_guard<std::mutex> lock(c.mtx);
    for (auto it = c.map.begin(); it != c.map.end();) {
        const char * p = (const char *) it->first;
        if (p >= (const char *) base && p < (const char *) base + size) {
            cudaFree(it->second.q);
            cudaFree(it->second.s);
            c.bytes -= it->second.bytes;
            it = c.map.erase(it);
        } else {
            ++it;
        }
    }
}

// 1: a class of 0122. A bit of LOCALAI_INT8_WIDE_*: a class of 0146. 0: not for this path.
inline localai_int8_dense_keep & localai_int8_dense_keep_of(ggml_backend_cuda_context & ctx) {
    static std::mutex mtx;
    static std::unordered_map<const void *, localai_int8_dense_keep *> * m = new std::unordered_map<const void *, localai_int8_dense_keep *>;
    std::lock_guard<std::mutex> lock(mtx);
    localai_int8_dense_keep *& k = (*m)[&ctx];
    if (k == nullptr) {
        k = new localai_int8_dense_keep;
    }
    return *k;
}

// Start of a graph: a tensor of the last graph may have the address of one of this graph.
static void localai_int8_dense_graph_begin(ggml_backend_cuda_context * ctx) {
    if (localai_int8_dense_wide_mask() != 0 || localai_int8_dense_mode() != 0) {
        localai_int8_dense_keep_of(*ctx).valid = false;
    }
}

static int localai_int8_dense_class(const char * name) {
    if (strstr(name, "attn_qkv_gate") || strstr(name, ".attn_q.") || strstr(name, "attn_output") || strstr(name, "ssm_out")) {
        return 1;
    }
    if (strstr(name, "attn_qkv") || strstr(name, "attn_gate") || strstr(name, ".attn_k.") || strstr(name, ".attn_v.") ||
            strstr(name, "indexer.q_proj") || strstr(name, "indexer.k_proj")) {
        return LOCALAI_INT8_WIDE_ATTN;
    }
    if (strstr(name, "ffn_gate_shexp") || strstr(name, "ffn_up_shexp") || strstr(name, "ffn_down_shexp")) {
        return LOCALAI_INT8_WIDE_SHEXP;
    }
    if (strstr(name, "hc_attn_down.") || strstr(name, "hc_ffn_down.") || strstr(name, "hc_attn_up.") || strstr(name, "hc_ffn_up.")) {
        return LOCALAI_INT8_WIDE_HC;
    }
    return 0;
}

// Returns true when it computed dst = src0 * src1 with the int8 path.
static bool localai_int8_dense_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool wide = localai_int8_dense_wide_enabled(cc);
    if (!wide && !localai_int8_dense_enabled(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q5_K) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], T = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (K % 64 != 0 || N % 128 != 0 || T < 128 || N * K > (int64_t) 1 << 31) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src1->nb[0] != 4 || src1->nb[1] != (size_t) K * 4 || dst->nb[0] != 4 || dst->nb[1] != (size_t) N * 4) {
        return false;
    }
    const int cls = src0->view_src != nullptr ? 0 : localai_int8_dense_class(src0->name);
    if (cls == 0) {
        return false;
    }
    const int mask = wide ? localai_int8_dense_wide_mask() : 0;
    if (cls == 1 ? !(wide || localai_int8_dense_enabled(cc)) : !(mask & cls)) {
        return false;
    }
    const char * blk = strstr(src0->name, "blk.");
    if (blk != nullptr && atoi(blk + 4) < ((mask & LOCALAI_INT8_WIDE_EARLY) ? 0 : localai_int8_dense_first_layer())) {
        return false;
    }

    cudaStream_t st = ctx.stream();
    localai_int8_dense_cache & c = localai_int8_dense_state();
    localai_int8_dense_weight w = {};
    {
        std::lock_guard<std::mutex> lock(c.mtx);
        const auto it = c.map.find(src0->data);
        if (it != c.map.end()) {
            w = it->second;
        }
    }
    if (w.q == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            return false; // the rows are built outside graph capture
        }
        const size_t bytes = (size_t) N * K + (size_t) N * sizeof(float);
        {
            std::lock_guard<std::mutex> lock(c.mtx);
            if (c.bytes + bytes > LOCALAI_INT8_DENSE_BUDGET) {
                return false;
            }
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < bytes + ((size_t) 1 << 30)) {
            return false;
        }
        if (cudaMalloc(&w.q, (size_t) N * K) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&w.s, (size_t) N * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(w.q);
            return false;
        }
        w.bytes = bytes;
        {
            ggml_cuda_pool_alloc<float> tmp(ctx.pool(), N * K);
            ggml_get_to_fp32_cuda(src0->type)(src0->data, tmp.get(), N * K, st);
            li8d_quant_rows<<<N, 256, 0, st>>>(tmp.get(), w.q, w.s, (int) K);
        }
        std::lock_guard<std::mutex> lock(c.mtx);
        c.map.emplace(src0->data, w);
        c.bytes += bytes;
    }

    const int bn = localai_int8_dense_tile(T);
    const int64_t Tpad = (T + bn - 1) / bn * bn;
    const int8_t * xq_ptr = nullptr;
    const float *  xs_ptr = nullptr;
    ggml_cuda_pool_alloc<int8_t> xq_pool;
    ggml_cuda_pool_alloc<float>  xs_pool;
    cudaStreamCaptureStatus cap_now = cudaStreamCaptureStatusNone;
    const bool keep_ok = localai_int8_dense_share_enabled() && cudaStreamIsCapturing(st, &cap_now) == cudaSuccess && cap_now == cudaStreamCaptureStatusNone;
    if (keep_ok) {
        localai_int8_dense_keep & k = localai_int8_dense_keep_of(ctx);
        const bool hit = k.valid && k.src1 == src1 && k.data == src1->data && k.K == K && k.T == T && k.nb1 == src1->nb[1] && k.stream == st && k.cap_q >= (size_t) (Tpad * K) && k.cap_s >= (size_t) Tpad;
        if (!hit) {
            const size_t need_q = (size_t) (Tpad * K), need_s = (size_t) Tpad;
            if (k.cap_q < need_q || k.cap_s < need_s) {
                ggml_cuda_set_device(ctx.device);
                cudaFree(k.xq); cudaFree(k.xs);
                k.xq = nullptr; k.xs = nullptr; k.cap_q = 0; k.cap_s = 0;
                if (cudaMalloc(&k.xq, need_q + need_q / 4) != cudaSuccess || cudaMalloc(&k.xs, need_s * 2 * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(k.xq); k.xq = nullptr; k.xs = nullptr; k.valid = false;
                    return false;
                }
                k.cap_q = need_q + need_q / 4; k.cap_s = need_s * 2;
            }
            li8d_quantise_tokens((const float *) src1->data, k.xq, k.xs, (int) K, (int) T, st);
            if (Tpad > T) {
                CUDA_CHECK(cudaMemsetAsync(k.xq + T * K, 0, (Tpad - T) * K, st));
                CUDA_CHECK(cudaMemsetAsync(k.xs + T, 0, (Tpad - T) * sizeof(float), st));
            }
            k.valid = true; k.src1 = src1; k.data = src1->data; k.K = K; k.T = T; k.nb1 = src1->nb[1]; k.stream = st;
        }
        xq_ptr = k.xq; xs_ptr = k.xs;
    } else {
        xq_pool.alloc(ctx.pool(), Tpad * K);
        xs_pool.alloc(ctx.pool(), Tpad);
        li8d_quantise_tokens((const float *) src1->data, xq_pool.get(), xs_pool.get(), (int) K, (int) T, st);
        if (Tpad > T) {
            CUDA_CHECK(cudaMemsetAsync(xq_pool.get() + T * K, 0, (Tpad - T) * K, st));
            CUDA_CHECK(cudaMemsetAsync(xs_pool.get() + T, 0, (Tpad - T) * sizeof(float), st));
        }
        xq_ptr = xq_pool.get(); xs_ptr = xs_pool.get();
    }
    constexpr int STAGES = 4;
    if (bn == 128) {
        constexpr size_t sh = STAGES * (128 * 64 + 128 * 64);
        static bool set128 = false;
        if (!set128) { CUDA_CHECK(cudaFuncSetAttribute(li8d_gemm<128, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh)); set128 = true; }
        li8d_gemm<128, STAGES><<<(N / 128) * (Tpad / 128), 256, sh, st>>>(w.q, w.s, xq_ptr, xs_ptr, (float *) dst->data, (int) N, (int) K, (int) Tpad, (int) T);
    } else {
        constexpr size_t sh = STAGES * (128 * 64 + 64 * 64);
        static bool set64 = false;
        if (!set64) { CUDA_CHECK(cudaFuncSetAttribute(li8d_gemm<64, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sh)); set64 = true; }
        li8d_gemm<64, STAGES><<<(N / 128) * (Tpad / 64), 256, sh, st>>>(w.q, w.s, xq_ptr, xs_ptr, (float *) dst->data, (int) N, (int) K, (int) Tpad, (int) T);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else // HIP and MUSA: not built

static void localai_int8_dense_forget(const void *, const size_t) {}
static void localai_int8_dense_graph_begin(ggml_backend_cuda_context *) {}
static bool localai_int8_dense_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }

#endif
