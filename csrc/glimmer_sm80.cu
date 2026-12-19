#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

template <int THREADS>
__device__ __forceinline__ float block_reduce_inv_rms(float val, float inv_H, float eps, float* smem) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    val = warp_reduce_sum(val);
    if (lane_id == 0) smem[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < (THREADS >> 5)) ? smem[lane_id] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane_id == 0) smem[0] = rsqrtf(v * inv_H + eps);
    }
    __syncthreads();
    return smem[0];
}

template <int THREADS>
__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    val = warp_reduce_max(val);
    if (lane_id == 0) smem[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < (THREADS >> 5)) ? smem[lane_id] : 0.0f;
        v = warp_reduce_max(v);
        if (lane_id == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

template <typename T2, bool IS_BF16>
__device__ __forceinline__ float2 to_float2(T2 v) {
    if constexpr (IS_BF16) return __bfloat1622float2(v);
    else return __half22float2(v);
}

template <typename T2, bool IS_BF16>
__device__ __forceinline__ T2 from_float2(float2 v) {
    if constexpr (IS_BF16) return __float22bfloat162_rn(v);
    else return __float22half2_rn(v);
}

__device__ __forceinline__ int8_t quant_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

// ============================================================================
// 1. Pure-functional Sandwich RMSNorm (out-of-place residual_out, 0 aliasing)
//    Optional INT8 output (OUT_INT8=true) eliminates scaled_int8_quant launch!
// ============================================================================
template <typename T, typename T2, bool IS_BF16, int THREADS, int MAX_K, bool EXACT_H, bool OUT_INT8>
__global__ void fused_sandwich_rms_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ residual_in,
    T* __restrict__ residual_out,
    void* __restrict__ out_ptr,
    float* __restrict__ out_scale,
    const T* __restrict__ w_post,
    const T* __restrict__ w_pre,
    int H,
    float eps_post,
    float eps_pre
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int H8 = H >> 3;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * H);
    const float4* rin4 = reinterpret_cast<const float4*>(residual_in + static_cast<int64_t>(row) * H);
    float4* rout4 = reinterpret_cast<float4*>(residual_out + static_cast<int64_t>(row) * H);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_pre);

    float4 xv[MAX_K];
    float sum_x2 = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (EXACT_H || idx < H8) {
            float4 v = x4[idx];
            xv[k] = v;
            const T2* h = reinterpret_cast<const T2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = to_float2<T2, IS_BF16>(h[j]);
                sum_x2 += f.x * f.x + f.y * f.y;
            }
        }
    }

    __shared__ float smem[32];
    const float inv_H = 1.0f / static_cast<float>(H);
    const float inv_rms_post = block_reduce_inv_rms<THREADS>(sum_x2, inv_H, eps_post, smem);

    float4 rv[MAX_K];
    float sum_r2 = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (EXACT_H || idx < H8) {
            float4 r = rin4[idx];
            float4 wp = wp4[idx];
            const T2* xh = reinterpret_cast<const T2*>(&xv[k]);
            const T2* wph = reinterpret_cast<const T2*>(&wp);
            T2* rh = reinterpret_cast<T2*>(&r);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = to_float2<T2, IS_BF16>(xh[j]);
                float2 wpf = to_float2<T2, IS_BF16>(wph[j]);
                float2 rf = to_float2<T2, IS_BF16>(rh[j]);
                T2 post_h = from_float2<T2, IS_BF16>(
                    make_float2(xf.x * inv_rms_post * wpf.x, xf.y * inv_rms_post * wpf.y)
                );
                float2 pf = to_float2<T2, IS_BF16>(post_h);
                T2 nh = from_float2<T2, IS_BF16>(make_float2(rf.x + pf.x, rf.y + pf.y));
                rh[j] = nh;
                float2 nhf = to_float2<T2, IS_BF16>(nh);
                sum_r2 += nhf.x * nhf.x + nhf.y * nhf.y;
            }
            rv[k] = r;
            rout4[idx] = r;
        }
    }

    const float inv_rms_pre = block_reduce_inv_rms<THREADS>(sum_r2, inv_H, eps_pre, smem);

    if constexpr (!OUT_INT8) {
        float4* out4 = reinterpret_cast<float4*>(static_cast<T*>(out_ptr) + static_cast<int64_t>(row) * H);
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int idx = tid + k * THREADS;
            if (EXACT_H || idx < H8) {
                float4 wn = wn4[idx];
                const T2* rh = reinterpret_cast<const T2*>(&rv[k]);
                const T2* wnh = reinterpret_cast<const T2*>(&wn);
                float4 ov;
                T2* oh = reinterpret_cast<T2*>(&ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 rf = to_float2<T2, IS_BF16>(rh[j]);
                    float2 wnf = to_float2<T2, IS_BF16>(wnh[j]);
                    oh[j] = from_float2<T2, IS_BF16>(
                        make_float2(rf.x * inv_rms_pre * wnf.x, rf.y * inv_rms_pre * wnf.y)
                    );
                }
                out4[idx] = ov;
            }
        }
    } else {
        float4 ov_arr[MAX_K];
        float local_amax = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int idx = tid + k * THREADS;
            if (EXACT_H || idx < H8) {
                float4 wn = wn4[idx];
                const T2* rh = reinterpret_cast<const T2*>(&rv[k]);
                const T2* wnh = reinterpret_cast<const T2*>(&wn);
                T2* oh = reinterpret_cast<T2*>(&ov_arr[k]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 rf = to_float2<T2, IS_BF16>(rh[j]);
                    float2 wnf = to_float2<T2, IS_BF16>(wnh[j]);
                    float2 outf = make_float2(rf.x * inv_rms_pre * wnf.x, rf.y * inv_rms_pre * wnf.y);
                    T2 outh = from_float2<T2, IS_BF16>(outf);
                    oh[j] = outh;
                    float2 hf = to_float2<T2, IS_BF16>(outh);
                    local_amax = fmaxf(local_amax, fmaxf(fabsf(hf.x), fabsf(hf.y)));
                }
            }
        }
        const float amax = block_reduce_max<THREADS>(local_amax, smem);
        const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
        const float inv_scale = 127.0f / fmaxf(amax, 1e-8f);
        if (tid == 0) out_scale[row] = scale;

        int2* out_i8 = reinterpret_cast<int2*>(static_cast<int8_t*>(out_ptr) + static_cast<int64_t>(row) * H);
#pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int idx = tid + k * THREADS;
            if (EXACT_H || idx < H8) {
                const T2* oh = reinterpret_cast<const T2*>(&ov_arr[k]);
                int8_t q[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = to_float2<T2, IS_BF16>(oh[j]);
                    q[2 * j] = quant_i8(hf.x, inv_scale);
                    q[2 * j + 1] = quant_i8(hf.y, inv_scale);
                }
                out_i8[idx] = *reinterpret_cast<const int2*>(q);
            }
        }
    }
}

// ============================================================================
// 2. Fused SiluAndMul + Dynamic Per-Token INT8 Quant
//    Input: x [M, 2*I] (f16/bf16) -> Output: out_i8 [M, I] (int8), out_scale [M] (fp32)
//    For Muse Glimmer I=19968: I/8 = 2496 float4s -> 512 threads, MAX_K=5 (20 regs/thread)
// ============================================================================
template <typename T, typename T2, bool IS_BF16, int THREADS, int MAX_K>
__global__ void fused_silu_and_mul_i8_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int I
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int I8 = I >> 3;

    const int64_t base = static_cast<int64_t>(row) * (2 * I);
    const float4* g4 = reinterpret_cast<const float4*>(x + base);
    const float4* u4 = reinterpret_cast<const float4*>(x + base + I);

    float4 av[MAX_K];
    float local_amax = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (idx < I8) {
            float4 gv = g4[idx];
            float4 uv = u4[idx];
            const T2* gh = reinterpret_cast<const T2*>(&gv);
            const T2* uh = reinterpret_cast<const T2*>(&uv);
            T2* ah = reinterpret_cast<T2*>(&av[k]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = to_float2<T2, IS_BF16>(gh[j]);
                float2 uf = to_float2<T2, IS_BF16>(uh[j]);
                float sx = gf.x / (1.0f + __expf(-gf.x)) * uf.x;
                float sy = gf.y / (1.0f + __expf(-gf.y)) * uf.y;
                T2 sh = from_float2<T2, IS_BF16>(make_float2(sx, sy));
                ah[j] = sh;
                float2 sf = to_float2<T2, IS_BF16>(sh);
                local_amax = fmaxf(local_amax, fmaxf(fabsf(sf.x), fabsf(sf.y)));
            }
        }
    }

    __shared__ float smem[32];
    const float amax = block_reduce_max<THREADS>(local_amax, smem);
    const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_scale = 127.0f / fmaxf(amax, 1e-8f);
    if (tid == 0) out_scale[row] = scale;

    int2* o8 = reinterpret_cast<int2*>(out_i8 + static_cast<int64_t>(row) * I);
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (idx < I8) {
            const T2* ah = reinterpret_cast<const T2*>(&av[k]);
            int8_t q[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = to_float2<T2, IS_BF16>(ah[j]);
                q[2 * j] = quant_i8(sf.x, inv_scale);
                q[2 * j + 1] = quant_i8(sf.y, inv_scale);
            }
            o8[idx] = *reinterpret_cast<const int2*>(q);
        }
    }
}

// ============================================================================
// 3. Fused Sigmoid(gate) * attn_output + Dynamic Per-Token INT8 Quant
//    Input: attn [M, D], gate [M, D] (note gate may be strided from qkvg.split!)
//    For Muse Glimmer D=4096: D/8 = 512 float4s -> 512 threads, MAX_K=1, ZERO branches!
// ============================================================================
template <typename T, typename T2, bool IS_BF16, int THREADS, int MAX_K, bool EXACT_D>
__global__ void fused_sigmoid_mul_i8_kernel(
    const T* __restrict__ attn,
    const T* __restrict__ gate,
    int64_t gate_row_stride,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int D8 = D >> 3;

    const float4* a4 = reinterpret_cast<const float4*>(attn + static_cast<int64_t>(row) * D);
    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<int64_t>(row) * gate_row_stride);

    float4 av[MAX_K];
    float local_amax = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (EXACT_D || idx < D8) {
            float4 a = a4[idx];
            float4 g = g4[idx];
            const T2* ah = reinterpret_cast<const T2*>(&a);
            const T2* gh = reinterpret_cast<const T2*>(&g);
            T2* ov = reinterpret_cast<T2*>(&av[k]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = to_float2<T2, IS_BF16>(ah[j]);
                float2 gf = to_float2<T2, IS_BF16>(gh[j]);
                float sx = af.x / (1.0f + __expf(-gf.x));
                float sy = af.y / (1.0f + __expf(-gf.y));
                T2 sh = from_float2<T2, IS_BF16>(make_float2(sx, sy));
                ov[j] = sh;
                float2 sf = to_float2<T2, IS_BF16>(sh);
                local_amax = fmaxf(local_amax, fmaxf(fabsf(sf.x), fabsf(sf.y)));
            }
        }
    }

    __shared__ float smem[32];
    const float amax = block_reduce_max<THREADS>(local_amax, smem);
    const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_scale = 127.0f / fmaxf(amax, 1e-8f);
    if (tid == 0) out_scale[row] = scale;

    int2* o8 = reinterpret_cast<int2*>(out_i8 + static_cast<int64_t>(row) * D);
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int idx = tid + k * THREADS;
        if (EXACT_D || idx < D8) {
            const T2* ov = reinterpret_cast<const T2*>(&av[k]);
            int8_t q[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = to_float2<T2, IS_BF16>(ov[j]);
                q[2 * j] = quant_i8(sf.x, inv_scale);
                q[2 * j + 1] = quant_i8(sf.y, inv_scale);
            }
            o8[idx] = *reinterpret_cast<const int2*>(q);
        }
    }
}

template <typename T, typename T2, bool IS_BF16, bool OUT_INT8>
void dispatch_sandwich(
    const void* x, const void* res_in, void* res_out,
    void* out, float* out_scale,
    const void* w_post, const void* w_pre,
    int M, int H, float eps_post, float eps_pre, cudaStream_t stream
) {
    if (M == 0) return;
    const T* xp = static_cast<const T*>(x);
    const T* rip = static_cast<const T*>(res_in);
    T* rop = static_cast<T*>(res_out);
    const T* wpp = static_cast<const T*>(w_post);
    const T* wnp = static_cast<const T*>(w_pre);

    if (H == 6656) {
        if (M <= 128) {
            fused_sandwich_rms_norm_kernel<T, T2, IS_BF16, 832, 1, true, OUT_INT8><<<M, 832, 0, stream>>>(
                xp, rip, rop, out, out_scale, wpp, wnp, H, eps_post, eps_pre);
        } else {
            fused_sandwich_rms_norm_kernel<T, T2, IS_BF16, 512, 2, false, OUT_INT8><<<M, 512, 0, stream>>>(
                xp, rip, rop, out, out_scale, wpp, wnp, H, eps_post, eps_pre);
        }
    } else if (H <= 4096) {
        fused_sandwich_rms_norm_kernel<T, T2, IS_BF16, 512, 1, false, OUT_INT8><<<M, 512, 0, stream>>>(
            xp, rip, rop, out, out_scale, wpp, wnp, H, eps_post, eps_pre);
    } else if (H <= 8192) {
        fused_sandwich_rms_norm_kernel<T, T2, IS_BF16, 512, 2, false, OUT_INT8><<<M, 512, 0, stream>>>(
            xp, rip, rop, out, out_scale, wpp, wnp, H, eps_post, eps_pre);
    } else {
        fused_sandwich_rms_norm_kernel<T, T2, IS_BF16, 512, 4, false, OUT_INT8><<<M, 512, 0, stream>>>(
            xp, rip, rop, out, out_scale, wpp, wnp, H, eps_post, eps_pre);
    }
}

}  // namespace

extern "C" {

void glimmer_sandwich_rms_norm_f16(
    const void* x, const void* res_in, void* res_out, void* out,
    const void* w_post, const void* w_pre,
    int M, int H, float eps_post, float eps_pre, void* stream
) {
    dispatch_sandwich<half, half2, false, false>(
        x, res_in, res_out, out, nullptr, w_post, w_pre, M, H, eps_post, eps_pre,
        static_cast<cudaStream_t>(stream));
}

void glimmer_sandwich_rms_norm_bf16(
    const void* x, const void* res_in, void* res_out, void* out,
    const void* w_post, const void* w_pre,
    int M, int H, float eps_post, float eps_pre, void* stream
) {
    dispatch_sandwich<__nv_bfloat16, __nv_bfloat162, true, false>(
        x, res_in, res_out, out, nullptr, w_post, w_pre, M, H, eps_post, eps_pre,
        static_cast<cudaStream_t>(stream));
}

void glimmer_sandwich_rms_norm_i8_f16(
    const void* x, const void* res_in, void* res_out, void* out_i8, void* out_scale,
    const void* w_post, const void* w_pre,
    int M, int H, float eps_post, float eps_pre, void* stream
) {
    dispatch_sandwich<half, half2, false, true>(
        x, res_in, res_out, out_i8, static_cast<float*>(out_scale), w_post, w_pre,
        M, H, eps_post, eps_pre, static_cast<cudaStream_t>(stream));
}

void glimmer_sandwich_rms_norm_i8_bf16(
    const void* x, const void* res_in, void* res_out, void* out_i8, void* out_scale,
    const void* w_post, const void* w_pre,
    int M, int H, float eps_post, float eps_pre, void* stream
) {
    dispatch_sandwich<__nv_bfloat16, __nv_bfloat162, true, true>(
        x, res_in, res_out, out_i8, static_cast<float*>(out_scale), w_post, w_pre,
        M, H, eps_post, eps_pre, static_cast<cudaStream_t>(stream));
}

void glimmer_silu_and_mul_i8_f16(
    const void* x, void* out_i8, void* out_scale, int M, int I, void* stream
) {
    if (M == 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (I <= 12288) {
        fused_silu_and_mul_i8_kernel<half, half2, false, 512, 3><<<M, 512, 0, s>>>(
            static_cast<const half*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    } else if (I <= 20480) {
        fused_silu_and_mul_i8_kernel<half, half2, false, 512, 5><<<M, 512, 0, s>>>(
            static_cast<const half*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    } else {
        fused_silu_and_mul_i8_kernel<half, half2, false, 512, 8><<<M, 512, 0, s>>>(
            static_cast<const half*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    }
}

void glimmer_silu_and_mul_i8_bf16(
    const void* x, void* out_i8, void* out_scale, int M, int I, void* stream
) {
    if (M == 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (I <= 12288) {
        fused_silu_and_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 3><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    } else if (I <= 20480) {
        fused_silu_and_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 5><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    } else {
        fused_silu_and_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 8><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<int8_t*>(out_i8),
            static_cast<float*>(out_scale), I);
    }
}

void glimmer_sigmoid_mul_i8_f16(
    const void* attn, const void* gate, int64_t gate_row_stride,
    void* out_i8, void* out_scale, int M, int D, void* stream
) {
    if (M == 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (D == 4096) {
        fused_sigmoid_mul_i8_kernel<half, half2, false, 512, 1, true><<<M, 512, 0, s>>>(
            static_cast<const half*>(attn), static_cast<const half*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    } else if (D <= 4096) {
        fused_sigmoid_mul_i8_kernel<half, half2, false, 512, 1, false><<<M, 512, 0, s>>>(
            static_cast<const half*>(attn), static_cast<const half*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    } else {
        fused_sigmoid_mul_i8_kernel<half, half2, false, 512, 2, false><<<M, 512, 0, s>>>(
            static_cast<const half*>(attn), static_cast<const half*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    }
}

void glimmer_sigmoid_mul_i8_bf16(
    const void* attn, const void* gate, int64_t gate_row_stride,
    void* out_i8, void* out_scale, int M, int D, void* stream
) {
    if (M == 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (D == 4096) {
        fused_sigmoid_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 1, true><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(attn), static_cast<const __nv_bfloat16*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    } else if (D <= 4096) {
        fused_sigmoid_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 1, false><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(attn), static_cast<const __nv_bfloat16*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    } else {
        fused_sigmoid_mul_i8_kernel<__nv_bfloat16, __nv_bfloat162, true, 512, 2, false><<<M, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(attn), static_cast<const __nv_bfloat16*>(gate), gate_row_stride,
            static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), D);
    }
}

}  // extern "C"
