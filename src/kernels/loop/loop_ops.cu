#include "kernels/loop/loop_ops.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <cmath>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kElemsPerThread = dims::kHidden / kBlockThreads;  // 2048 / 256 = 8
static_assert(dims::kHidden % kBlockThreads == 0);
constexpr float kRmsEps = dims::kRmsEps;  // 1e-6f

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < (kBlockThreads / 32)) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__global__ void workspace_entry_prep_kernel(const float* __restrict__ anchor,
                                            const float* __restrict__ s_prev,
                                            const float* __restrict__ norm_s_1p,
                                            const float* __restrict__ norm_a_1p,
                                            const float* __restrict__ gs_tanh,
                                            bool mul_ref_rms,
                                            __nv_bfloat16* __restrict__ cat_bf16,
                                            float* __restrict__ mixed_f32) {
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;  // 0..3
    const int tid = threadIdx.x;

    const std::size_t row_off    = static_cast<std::size_t>(t) * dims::kStreamHidden;
    const std::size_t stream_off = static_cast<std::size_t>(h) * dims::kHidden;
    const float* a_ptr           = anchor + row_off + stream_off;
    const float* s_ptr           = s_prev + row_off + stream_off;
    const float* ns_w            = norm_s_1p + stream_off;
    const float* na_w            = norm_a_1p + stream_off;
    const float* gs_w            = gs_tanh + stream_off;
    float* out_ptr               = mixed_f32 + row_off + stream_off;
    __nv_bfloat16* cat_s         = cat_bf16 + static_cast<std::size_t>(t) * (2 * dims::kStreamHidden) + stream_off;
    __nv_bfloat16* cat_a         = cat_s + dims::kStreamHidden;

    float af[kElemsPerThread];
    float sf[kElemsPerThread];
    float sum_a2 = 0.0f;
    float sum_s2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d = tid + i * kBlockThreads;
        const float av = a_ptr[d];
        const float sv = s_ptr[d];
        af[i] = av;
        sf[i] = sv;
        sum_a2 += av * av;
        sum_s2 += sv * sv;
    }

    const float mean_a2   = block_reduce_sum(sum_a2, smem) * (1.0f / static_cast<float>(dims::kHidden));
    const float mean_s2   = block_reduce_sum(sum_s2, smem) * (1.0f / static_cast<float>(dims::kHidden));
    const float rms_a     = sqrtf(mean_a2 + kRmsEps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = rsqrtf(mean_s2 + kRmsEps);

    float ns[kElemsPerThread];
    float sum_ns2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d   = tid + i * kBlockThreads;
        const float v_ns = sf[i] * inv_rms_s * ns_w[d];
        const float v_na = af[i] * inv_rms_a * na_w[d];
        ns[i]    = v_ns;
        sum_ns2 += v_ns * v_ns;
        cat_s[d] = __float2bfloat16(v_ns);
        cat_a[d] = __float2bfloat16(v_na);
    }

    float s_scale = rms_a;
    if (!mul_ref_rms) {
        const float mean_ns2 =
            block_reduce_sum(sum_ns2, smem) * (1.0f / static_cast<float>(dims::kHidden));
        s_scale = rms_a / sqrtf(mean_ns2 + kRmsEps);
    }

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d      = tid + i * kBlockThreads;
        const float shat = ns[i] * s_scale;
        out_ptr[d]       = af[i] + gs_w[d] * (shat - af[i]);
    }
}

__global__ void workspace_entry_finish_kernel(const float* __restrict__ anchor,
                                              const float* __restrict__ mixed_f32,
                                              const __nv_bfloat16* __restrict__ delta_bf16,
                                              const float* __restrict__ gm_eff,
                                              bool delta_rms_match,
                                              float* __restrict__ x_out) {
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;

    const std::size_t row_off    = static_cast<std::size_t>(t) * dims::kStreamHidden;
    const std::size_t stream_off = static_cast<std::size_t>(h) * dims::kHidden;
    const float* a_ptr           = anchor + row_off + stream_off;
    const float* m_ptr           = mixed_f32 + row_off + stream_off;
    const __nv_bfloat16* d_ptr   = delta_bf16 + row_off + stream_off;
    const float* gm_w            = gm_eff + stream_off;
    float* out_ptr               = x_out + row_off + stream_off;

    float df[kElemsPerThread];
    float sum_a2 = 0.0f;
    float sum_d2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d    = tid + i * kBlockThreads;
        const float dv = __bfloat162float(d_ptr[d]);
        df[i]          = dv;
        if (delta_rms_match) {
            const float av = a_ptr[d];
            sum_a2 += av * av;
            sum_d2 += dv * dv;
        }
    }

    float scale = 1.0f;
    if (delta_rms_match) {
        const float mean_a2 =
            block_reduce_sum(sum_a2, smem) * (1.0f / static_cast<float>(dims::kHidden));
        const float mean_d2 =
            block_reduce_sum(sum_d2, smem) * (1.0f / static_cast<float>(dims::kHidden));
        scale = sqrtf(mean_a2 + kRmsEps) / sqrtf(mean_d2 + kRmsEps);
    }

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d = tid + i * kBlockThreads;
        out_ptr[d]  = m_ptr[d] + gm_w[d] * (df[i] * scale);
    }
}

__global__ void mixer_norm_kernel(const float* __restrict__ m_source,
                                  const float* __restrict__ norm_1p,
                                  __nv_bfloat16* __restrict__ u_bf16) {
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;

    const std::size_t row_off    = static_cast<std::size_t>(t) * dims::kStreamHidden;
    const std::size_t stream_off = static_cast<std::size_t>(h) * dims::kHidden;
    const float* m_ptr           = m_source + row_off + stream_off;
    const float* nw_ptr          = norm_1p + stream_off;
    __nv_bfloat16* u_ptr         = u_bf16 + row_off + stream_off;

    float mf[kElemsPerThread];
    float sum_m2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d    = tid + i * kBlockThreads;
        const float mv = m_ptr[d];
        mf[i]          = mv;
        sum_m2 += mv * mv;
    }

    const float mean_m2   = block_reduce_sum(sum_m2, smem) * (1.0f / static_cast<float>(dims::kHidden));
    const float inv_rms_m = rsqrtf(mean_m2 + kRmsEps);

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d = tid + i * kBlockThreads;
        u_ptr[d]    = __float2bfloat16(mf[i] * inv_rms_m * nw_ptr[d]);
    }
}

__global__ void mixer_finish_kernel(float* __restrict__ x_inout,
                                    const __nv_bfloat16* __restrict__ delta_bf16,
                                    const float* __restrict__ one_plus_dkappa,
                                    const float* __restrict__ gamma_eff,
                                    bool delta_rms_match) {
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;

    const std::size_t row_off    = static_cast<std::size_t>(t) * dims::kStreamHidden;
    const std::size_t stream_off = static_cast<std::size_t>(h) * dims::kHidden;
    float* x_ptr                 = x_inout + row_off + stream_off;
    const __nv_bfloat16* d_ptr   = delta_bf16 + row_off + stream_off;
    const float* dk_w            = one_plus_dkappa + stream_off;
    const float* gm_w            = gamma_eff + stream_off;

    float xf[kElemsPerThread];
    float df[kElemsPerThread];
    float sum_x2 = 0.0f;
    float sum_d2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d    = tid + i * kBlockThreads;
        const float xv = x_ptr[d];
        const float dv = __bfloat162float(d_ptr[d]);
        xf[i]          = xv;
        df[i]          = dv;
        if (delta_rms_match) {
            sum_x2 += xv * xv;
            sum_d2 += dv * dv;
        }
    }

    float scale = 1.0f;
    if (delta_rms_match) {
        const float mean_x2 =
            block_reduce_sum(sum_x2, smem) * (1.0f / static_cast<float>(dims::kHidden));
        const float mean_d2 =
            block_reduce_sum(sum_d2, smem) * (1.0f / static_cast<float>(dims::kHidden));
        scale = sqrtf(mean_x2 + kRmsEps) / sqrtf(mean_d2 + kRmsEps);
    }

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d = tid + i * kBlockThreads;
        x_ptr[d]    = dk_w[d] * xf[i] + gm_w[d] * (df[i] * scale);
    }
}

__global__ void loop_cd_per_stream_kernel(float* __restrict__ s_final,
                                          const float* __restrict__ s_ref, float omega,
                                          const float* __restrict__ omega_dev) {
    const float w = (omega_dev != nullptr) ? *omega_dev : omega;
    if (w == 0.0f) return;
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;

    const std::size_t off = static_cast<std::size_t>(t) * dims::kStreamHidden +
                            static_cast<std::size_t>(h) * dims::kHidden;
    float* mf_ptr         = s_final + off;
    const float* rf_ptr   = s_ref + off;

    float raw[kElemsPerThread];
    float sum_m2   = 0.0f;
    float sum_raw2 = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d    = tid + i * kBlockThreads;
        const float mv = mf_ptr[d];
        const float rv = rf_ptr[d];
        const float ev = mv + w * (mv - rv);
        raw[i]         = ev;
        sum_m2 += mv * mv;
        sum_raw2 += ev * ev;
    }

    const float mean_m2   = block_reduce_sum(sum_m2, smem) * (1.0f / static_cast<float>(dims::kHidden));
    const float mean_raw2 = block_reduce_sum(sum_raw2, smem) * (1.0f / static_cast<float>(dims::kHidden));
    const float scale     = sqrtf(mean_m2 + kRmsEps) / sqrtf(mean_raw2 + kRmsEps);

#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        const int d = tid + i * kBlockThreads;
        mf_ptr[d]   = raw[i] * scale;
    }
}

__global__ void loop_cd_global_kernel(float* __restrict__ s_final,
                                      const float* __restrict__ s_ref, float omega,
                                      const float* __restrict__ omega_dev) {
    const float w = (omega_dev != nullptr) ? *omega_dev : omega;
    if (w == 0.0f) return;
    __shared__ float smem[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    const std::size_t off = static_cast<std::size_t>(t) * dims::kStreamHidden;
    float* mf_ptr         = s_final + off;
    const float* rf_ptr   = s_ref + off;

    float sum_m2   = 0.0f;
    float sum_raw2 = 0.0f;
    for (int d = tid; d < dims::kStreamHidden; d += kBlockThreads) {
        const float mv = mf_ptr[d];
        const float rv = rf_ptr[d];
        const float ev = mv + w * (mv - rv);
        sum_m2 += mv * mv;
        sum_raw2 += ev * ev;
    }

    const float mean_m2 =
        block_reduce_sum(sum_m2, smem) * (1.0f / static_cast<float>(dims::kStreamHidden));
    const float mean_raw2 =
        block_reduce_sum(sum_raw2, smem) * (1.0f / static_cast<float>(dims::kStreamHidden));
    const float scale = sqrtf(mean_m2 + kRmsEps) / sqrtf(mean_raw2 + kRmsEps);

    for (int d = tid; d < dims::kStreamHidden; d += kBlockThreads) {
        const float mv = mf_ptr[d];
        const float rv = rf_ptr[d];
        mf_ptr[d]      = (mv + w * (mv - rv)) * scale;
    }
}

}  // namespace

void loop_workspace_entry_prep(const float* anchor, const float* s_prev,
                               const float* norm_s_1p, const float* norm_a_1p,
                               const float* gs_tanh, bool mul_ref_rms, std::int32_t tokens,
                               __nv_bfloat16* cat_bf16, float* mixed_f32, cudaStream_t stream) {
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(dims::kStreams));
    workspace_entry_prep_kernel<<<grid, kBlockThreads, 0, stream>>>(
        anchor, s_prev, norm_s_1p, norm_a_1p, gs_tanh, mul_ref_rms, cat_bf16, mixed_f32);
    CUDA_CHECK(cudaGetLastError());
}

void loop_workspace_entry_finish(const float* anchor, const float* mixed_f32,
                                 const __nv_bfloat16* delta_bf16, const float* gm_eff,
                                 bool delta_rms_match, std::int32_t tokens, float* x_out,
                                 cudaStream_t stream) {
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(dims::kStreams));
    workspace_entry_finish_kernel<<<grid, kBlockThreads, 0, stream>>>(
        anchor, mixed_f32, delta_bf16, gm_eff, delta_rms_match, x_out);
    CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_norm(const float* m_source, const float* norm_1p, std::int32_t tokens,
                     __nv_bfloat16* u_bf16, cudaStream_t stream) {
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(dims::kStreams));
    mixer_norm_kernel<<<grid, kBlockThreads, 0, stream>>>(m_source, norm_1p, u_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_finish(float* x_inout, const __nv_bfloat16* delta_bf16,
                       const float* one_plus_dkappa_eff, const float* gamma_eff,
                       bool delta_rms_match, std::int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(dims::kStreams));
    mixer_finish_kernel<<<grid, kBlockThreads, 0, stream>>>(
        x_inout, delta_bf16, one_plus_dkappa_eff, gamma_eff, delta_rms_match);
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden(float* s_final_inout, const float* s_ref, float omega, bool global_rms,
                    std::int32_t tokens, cudaStream_t stream, const float* omega_dev) {
    if (tokens <= 0 || (omega_dev == nullptr && omega == 0.0f)) return;
    if (global_rms) {
        loop_cd_global_kernel<<<static_cast<unsigned>(tokens), kBlockThreads, 0, stream>>>(
            s_final_inout, s_ref, omega, omega_dev);
    } else {
        const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(dims::kStreams));
        loop_cd_per_stream_kernel<<<grid, kBlockThreads, 0, stream>>>(s_final_inout, s_ref, omega,
                                                                      omega_dev);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
