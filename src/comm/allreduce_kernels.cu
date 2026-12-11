#include "comm/allreduce_kernels.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::comm {
namespace {

constexpr int kFusedThreads  = 512;
constexpr int kBulkThreads   = 256;
constexpr int kMaxBulkBlocks = 512;

__device__ __forceinline__ void st_release_sys_u64(std::uint64_t* ptr, std::uint64_t val) {
    const unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_acquire_sys_u64(const std::uint64_t* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint64_t ld_cv_u64(const void* ptr) {
    unsigned long long v = 0;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint64_t>(v);
}

__device__ __forceinline__ std::uint16_t ld_cv_u16(const void* ptr) {
    unsigned short v = 0;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint16_t>(v);
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ std::uint32_t add_bf16x2_bits(std::uint32_t a, std::uint32_t b) {
    const __nv_bfloat162 va = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 vb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 vr = __hadd2(va, vb);
    return *reinterpret_cast<const std::uint32_t*>(&vr);
}

__device__ __forceinline__ __nv_bfloat16 add_bf16_scalar(__nv_bfloat16 a, std::uint16_t b_bits) {
    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&b_bits);
    return __hadd(a, b);
}

__device__ __forceinline__ float2 add_bf16x2_to_f32(std::uint32_t a, std::uint32_t b) {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return make_float2(fa.x + fb.x, fa.y + fb.y);
}

__device__ __forceinline__ std::uint32_t add_scale_bf16x2_bits(std::uint32_t a,
                                                               std::uint32_t b,
                                                               std::uint32_t res,
                                                               bool has_res,
                                                               float scale) {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    float2 out;
    if (has_res) {
        const float2 fr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res));
        out.x           = fmaf(scale, fa.x + fb.x, fr.x);
        out.y           = fmaf(scale, fa.y + fb.y, fr.y);
    } else {
        out.x = scale * (fa.x + fb.x);
        out.y = scale * (fa.y + fb.y);
    }
    const __nv_bfloat162 vr = __float22bfloat162_rn(out);
    return *reinterpret_cast<const std::uint32_t*>(&vr);
}

__device__ __forceinline__ void wait_for_trailer_ns(const std::uint64_t* trailer,
                                                    std::uint64_t expected_tag,
                                                    unsigned sleep_ns) {
    const std::uint64_t first = ld_acquire_sys_u64(trailer);
    if (first == expected_tag) return;
    const std::uint64_t expected_seq = trailer_tag_seq(expected_tag);
    // Untouched trailers start at 0 while every valid tag has bytes >= 1 (tag != 0),
    // so requiring first != 0 avoids false mismatch traps if the 38-bit seq wraps to 0.
    if (first != 0ull && trailer_tag_seq(first) == expected_seq) asm volatile("trap;");
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (unsigned polls = 1;; ++polls) {
        const std::uint64_t obs = ld_acquire_sys_u64(trailer);
        if (obs == expected_tag) return;
        // Same collective sequence arrived with different byte count or rail mode:
        // peer launched a different collective shape -> trap immediately rather than
        // silently mixing rows across sequences or waiting 60 s.
        if (obs != 0ull && trailer_tag_seq(obs) == expected_seq) asm volatile("trap;");
        if ((polls & 255u) == 0) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            // No later kernel may consume this slot after an incomplete collective.
            if (now - start >= 60'000'000'000ULL) asm volatile("trap;");
        }
        __nanosleep(sleep_ns);
    }
}

__device__ __forceinline__ void wait_for_trailer(const std::uint64_t* trailer,
                                                 std::uint64_t expected_tag) {
    wait_for_trailer_ns(trailer, expected_tag, 32u);
}

template <bool SmallBf16 = false>
__device__ __forceinline__ void signal_and_wait_device(const DeviceCommHandle& handle,
                                                       std::uint32_t slot,
                                                       std::uint32_t bytes) {
    const std::uint64_t seq = (*handle.d_ar_seq) + 1ull;
    *handle.d_ar_seq        = seq;

    const DualRailSplit split = compute_dual_rail_split(
        bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint64_t expected_tag = make_trailer_tag(seq, bytes, split.use_dual_rail);

    RingCmd* cmd     = &handle.d_ring[ring_index(seq)];
    cmd->slot        = slot;
    cmd->bytes       = bytes;
    cmd->flags       = split.use_dual_rail ? kRingFlagDualRail : 0u;
    cmd->trailer_tag = expected_tag;

    // The proxy acquires seq before reading these fields. Small BF16 copy-in
    // kernels already system-fence each payload writer before the CTA barrier.
    if constexpr (!SmallBf16) __threadfence_system();
    st_release_sys_u64(&cmd->seq, seq);

    wait_for_trailer(&handle.d_rx_trailer_a[slot].seq, expected_tag);
    if (split.use_dual_rail) wait_for_trailer(&handle.d_rx_trailer_b[slot].seq, expected_tag);
}

__device__ __forceinline__ bool is_16b_aligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

// ---------------------------------------------------------------------------
// Single-CTA fused BF16 AllReduce (bytes <= 64 KiB, T <= 16 @ H=2048).
// ---------------------------------------------------------------------------
__global__ void tp2_allreduce_bf16_fused_cta_kernel(DeviceCommHandle handle,
                                                    std::uint32_t slot,
                                                    const __nv_bfloat16* __restrict__ partial_in,
                                                    __nv_bfloat16* __restrict__ reduced_out,
                                                    std::size_t num_elems,
                                                    bool direct_tx) {
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            const std::size_t vec_n = num_elems >> 3;
            const auto* src4        = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4              = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = tid; i < vec_n; i += nthreads) { dst4[i] = src4[i]; }
            for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
                tx[i] = partial_in[i];
            }
        } else {
            for (std::size_t i = tid; i < num_elems; i += nthreads) { tx[i] = partial_in[i]; }
        }
        // Flush every thread's global writes to system coherence domain before thread 0 rings proxy.
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0) {
        signal_and_wait_device<true>(handle, slot,
                               static_cast<std::uint32_t>(num_elems * sizeof(__nv_bfloat16)));
    }
    __syncthreads();

    if (is_16b_aligned(reduced_out)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        auto* out4              = reinterpret_cast<uint4*>(reduced_out);
        for (std::size_t i = tid; i < vec_n; i += nthreads) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            uint4 r;
            r.x     = add_bf16x2_bits(a.x, b.x);
            r.y     = add_bf16x2_bits(a.y, b.y);
            r.z     = add_bf16x2_bits(a.z, b.z);
            r.w     = add_bf16x2_bits(a.w, b.w);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
            reduced_out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    } else {
        for (std::size_t i = tid; i < num_elems; i += nthreads) {
            reduced_out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-CTA pipeline kernels for large prefill payloads (bytes > 64 KiB).
// ---------------------------------------------------------------------------
__global__ void tp2_copy_bf16_to_tx_kernel(const __nv_bfloat16* __restrict__ src,
                                           __nv_bfloat16* __restrict__ tx_dst,
                                           std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    if (is_16b_aligned(src)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* src4        = reinterpret_cast<const uint4*>(src);
        auto* dst4              = reinterpret_cast<uint4*>(tx_dst);
        for (std::size_t i = idx; i < vec_n; i += stride) { dst4[i] = src4[i]; }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) { tx_dst[i] = src[i]; }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) { tx_dst[i] = src[i]; }
    }
}

__global__ void tp2_signal_and_wait_kernel(DeviceCommHandle handle,
                                           std::uint32_t slot,
                                           std::uint32_t bytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        signal_and_wait_device(handle, slot, bytes);
    }
}

__global__ void tp2_signal_stripes_kernel(DeviceCommHandle handle,
                                          std::uint32_t slot,
                                          std::uint32_t num_stripes,
                                          std::uint32_t stripe_bytes,
                                          std::uint32_t trailer_slot_base) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t base_seq = *handle.d_ar_seq;
    *handle.d_ar_seq             = base_seq + static_cast<std::uint64_t>(num_stripes);

    const DualRailSplit split = compute_dual_rail_split(
        stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint32_t flags =
        (split.use_dual_rail ? kRingFlagDualRail : 0u) | kRingFlagSubStripe;

    // Flush all prior GPU TX-buffer writes to system coherence domain once before ringing proxy.
    __threadfence_system();
    for (std::uint32_t i = 0; i < num_stripes; ++i) {
        const std::uint64_t seq = base_seq + 1ull + static_cast<std::uint64_t>(i);
        RingCmd* cmd            = &handle.d_ring[ring_index(seq)];
        cmd->slot               = slot;
        cmd->bytes              = stripe_bytes;
        cmd->flags              = flags;
        cmd->byte_offset        = i * stripe_bytes;
        cmd->trailer_slot       = trailer_slot_base + i;
        cmd->trailer_tag        = make_trailer_tag(seq, stripe_bytes, split.use_dual_rail);

        st_release_sys_u64(&cmd->seq, seq);
    }
}

__global__ void tp2_signal_stripes_range_kernel(DeviceCommHandle handle,
                                                std::uint32_t slot,
                                                std::uint32_t base_byte_offset,
                                                std::uint32_t num_stripes,
                                                std::uint32_t stripe_bytes,
                                                std::uint32_t last_stripe_bytes,
                                                std::uint32_t trailer_slot_base) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t base_seq = *handle.d_ar_seq;
    *handle.d_ar_seq             = base_seq + static_cast<std::uint64_t>(num_stripes);

    __threadfence_system();
    for (std::uint32_t i = 0; i < num_stripes; ++i) {
        const std::uint32_t bytes = (i + 1u == num_stripes) ? last_stripe_bytes : stripe_bytes;
        const DualRailSplit split = compute_dual_rail_split(
            bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        const std::uint32_t flags =
            (split.use_dual_rail ? kRingFlagDualRail : 0u) | kRingFlagSubStripe;

        const std::uint64_t seq = base_seq + 1ull + static_cast<std::uint64_t>(i);
        RingCmd* cmd            = &handle.d_ring[ring_index(seq)];
        cmd->slot               = slot;
        cmd->bytes              = bytes;
        cmd->flags              = flags;
        cmd->byte_offset        = base_byte_offset + i * stripe_bytes;
        cmd->trailer_slot       = trailer_slot_base + i;
        cmd->trailer_tag        = make_trailer_tag(seq, bytes, split.use_dual_rail);

        st_release_sys_u64(&cmd->seq, seq);
    }
}

__global__ void tp2_wait_stripe_kernel(DeviceCommHandle handle,
                                       std::uint32_t trailer_slot,
                                       std::uint32_t seq_back_offset,
                                       std::uint32_t stripe_bytes) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }

    const std::uint64_t expected_seq =
        (*handle.d_ar_seq) - static_cast<std::uint64_t>(seq_back_offset);
    const DualRailSplit split = compute_dual_rail_split(
        stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
    const std::uint64_t expected_tag =
        make_trailer_tag(expected_seq, stripe_bytes, split.use_dual_rail);

    wait_for_trailer(&handle.d_rx_trailer_a[trailer_slot].seq, expected_tag);
    if (split.use_dual_rail) {
        wait_for_trailer(&handle.d_rx_trailer_b[trailer_slot].seq, expected_tag);
    }
}

__global__ void tp2_reduce_bf16_kernel(const __nv_bfloat16* __restrict__ tx,
                                       const __nv_bfloat16* __restrict__ rx,
                                       __nv_bfloat16* __restrict__ out,
                                       std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    if (is_16b_aligned(out)) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        auto* out4              = reinterpret_cast<uint4*>(out);
        for (std::size_t i = idx; i < vec_n; i += stride) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            uint4 r;
            r.x     = add_bf16x2_bits(a.x, b.x);
            r.y     = add_bf16x2_bits(a.y, b.y);
            r.z     = add_bf16x2_bits(a.z, b.z);
            r.w     = add_bf16x2_bits(a.w, b.w);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) {
            out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) {
            out[i] = add_bf16_scalar(tx[i], ld_cv_u16(rx + i));
        }
    }
}

// ---------------------------------------------------------------------------
// Optional fused AllReduce + scale + residual add kernels.
// ---------------------------------------------------------------------------
__global__ void tp2_allreduce_bf16_add_scale_fused_cta_kernel(
    DeviceCommHandle handle,
    std::uint32_t slot,
    const __nv_bfloat16* __restrict__ partial_in,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ reduced_out,
    float scale,
    std::size_t num_elems,
    bool direct_tx) {
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            const std::size_t vec_n = num_elems >> 3;
            const auto* src4        = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4              = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = tid; i < vec_n; i += nthreads) { dst4[i] = src4[i]; }
            for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
                tx[i] = partial_in[i];
            }
        } else {
            for (std::size_t i = tid; i < num_elems; i += nthreads) { tx[i] = partial_in[i]; }
        }
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0) {
        signal_and_wait_device<true>(handle, slot,
                               static_cast<std::uint32_t>(num_elems * sizeof(__nv_bfloat16)));
    }
    __syncthreads();

    const bool has_res = (residual_in != nullptr);
    const bool aligned = is_16b_aligned(reduced_out) && (!has_res || is_16b_aligned(residual_in));

    if (aligned) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        const auto* res4        = reinterpret_cast<const uint4*>(residual_in);
        auto* out4              = reinterpret_cast<uint4*>(reduced_out);
        for (std::size_t i = tid; i < vec_n; i += nthreads) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            const uint4 c = has_res ? res4[i] : make_uint4(0, 0, 0, 0);
            uint4 r;
            r.x     = add_scale_bf16x2_bits(a.x, b.x, c.x, has_res, scale);
            r.y     = add_scale_bf16x2_bits(a.y, b.y, c.y, has_res, scale);
            r.z     = add_scale_bf16x2_bits(a.z, b.z, c.z, has_res, scale);
            r.w     = add_scale_bf16x2_bits(a.w, b.w, c.w, has_res, scale);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + tid; i < num_elems; i += nthreads) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            reduced_out[i]  = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    } else {
        for (std::size_t i = tid; i < num_elems; i += nthreads) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            reduced_out[i]  = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    }
}

__global__ void tp2_reduce_bf16_add_scale_kernel(const __nv_bfloat16* __restrict__ tx,
                                                 const __nv_bfloat16* __restrict__ rx,
                                                 const __nv_bfloat16* __restrict__ residual_in,
                                                 __nv_bfloat16* __restrict__ out,
                                                 float scale,
                                                 std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool has_res       = (residual_in != nullptr);
    const bool aligned       = is_16b_aligned(out) && (!has_res || is_16b_aligned(residual_in));

    if (aligned) {
        const std::size_t vec_n = num_elems >> 3;
        const auto* tx4         = reinterpret_cast<const uint4*>(tx);
        const auto* rx4         = reinterpret_cast<const uint4*>(rx);
        const auto* res4        = reinterpret_cast<const uint4*>(residual_in);
        auto* out4              = reinterpret_cast<uint4*>(out);
        for (std::size_t i = idx; i < vec_n; i += stride) {
            const uint4 a = tx4[i];
            const uint4 b = ld_cv_u4(rx4 + i);
            const uint4 c = has_res ? res4[i] : make_uint4(0, 0, 0, 0);
            uint4 r;
            r.x     = add_scale_bf16x2_bits(a.x, b.x, c.x, has_res, scale);
            r.y     = add_scale_bf16x2_bits(a.y, b.y, c.y, has_res, scale);
            r.z     = add_scale_bf16x2_bits(a.z, b.z, c.z, has_res, scale);
            r.w     = add_scale_bf16x2_bits(a.w, b.w, c.w, has_res, scale);
            out4[i] = r;
        }
        for (std::size_t i = (vec_n << 3) + idx; i < num_elems; i += stride) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            out[i]          = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    } else {
        for (std::size_t i = idx; i < num_elems; i += stride) {
            const std::uint16_t b_bits = ld_cv_u16(rx + i);
            const float sum = __bfloat162float(tx[i]) +
                              __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b_bits));
            const float res = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
            out[i]          = __float2bfloat16_rn(fmaf(scale, sum, res));
        }
    }
}

__global__ void tp1_bf16_add_scale_kernel(const __nv_bfloat16* __restrict__ in,
                                          const __nv_bfloat16* __restrict__ residual_in,
                                          __nv_bfloat16* __restrict__ out,
                                          float scale,
                                          std::size_t num_elems) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool has_res       = (residual_in != nullptr);
    for (std::size_t i = idx; i < num_elems; i += stride) {
        const float v = __bfloat162float(in[i]);
        const float r = has_res ? __bfloat162float(residual_in[i]) : 0.0f;
        out[i]        = __float2bfloat16_rn(fmaf(scale, v, r));
    }
}

// ---------------------------------------------------------------------------
// TopKPair exchange kernels (8 bytes per TopKPair).
// ---------------------------------------------------------------------------
__global__ void tp2_exchange_topk_fused_cta_kernel(DeviceCommHandle handle,
                                                   std::uint32_t slot,
                                                   const TopKPair* __restrict__ local_topk,
                                                   TopKPair* __restrict__ peer_topk,
                                                   std::size_t count,
                                                   bool direct_tx,
                                                   bool direct_rx) {
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    auto* tx = handle.tx_buf_as<std::uint64_t>(slot);
    auto* rx = handle.rx_buf_as<const std::uint64_t>(slot);

    if (!direct_tx) {
        const auto* src = reinterpret_cast<const std::uint64_t*>(local_topk);
        for (std::size_t i = tid; i < count; i += nthreads) { tx[i] = src[i]; }
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0) {
        signal_and_wait_device(handle, slot, static_cast<std::uint32_t>(count * sizeof(TopKPair)));
    }
    __syncthreads();

    if (!direct_rx) {
        auto* dst = reinterpret_cast<std::uint64_t*>(peer_topk);
        for (std::size_t i = tid; i < count; i += nthreads) { dst[i] = ld_cv_u64(rx + i); }
    }
}

__global__ void tp2_copy_u64_to_tx_kernel(const std::uint64_t* __restrict__ src,
                                          std::uint64_t* __restrict__ dst,
                                          std::size_t count) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) { dst[i] = src[i]; }
}

__global__ void tp2_copy_rx_u64_cv_kernel(const std::uint64_t* __restrict__ rx,
                                          std::uint64_t* __restrict__ dst,
                                          std::size_t count) {
    const std::size_t idx    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < count; i += stride) { dst[i] = ld_cv_u64(rx + i); }
}

// ---------------------------------------------------------------------------
// Fused BF16 AllReduce + 4-stream GR residual write (H = 2048, 4 streams).
// ---------------------------------------------------------------------------
constexpr std::size_t kGrHidden      = 2048;
constexpr int kGrStreams             = 4;
constexpr std::size_t kGrWidth       = kGrHidden * kGrStreams;  // 8192
constexpr std::size_t kGrVecsPerRow  = kGrHidden / 8;           // 256 uint4 (8 BF16) per token
constexpr float kGrRmsEps            = 1e-6f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void gr_accum_vec8(const uint4& a, const uint4& b,
                                              const float* __restrict__ inj,
                                              float* __restrict__ X, std::size_t vec_idx) {
    const std::size_t t   = vec_idx >> 8;
    const std::size_t d8  = (vec_idx & 255u) << 3;
    const float2 f0       = add_bf16x2_to_f32(a.x, b.x);
    const float2 f1       = add_bf16x2_to_f32(a.y, b.y);
    const float2 f2       = add_bf16x2_to_f32(a.z, b.z);
    const float2 f3       = add_bf16x2_to_f32(a.w, b.w);
    const float4 inj4     = reinterpret_cast<const float4*>(inj)[t];
    const float w[4]      = {inj4.x, inj4.y, inj4.z, inj4.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        auto* x4      = reinterpret_cast<float4*>(X + (t * 4u + static_cast<std::size_t>(s)) * kGrHidden + d8);
        float4 cur0   = x4[0];
        float4 cur1   = x4[1];
        const float ws = w[s];
        cur0.x = fmaf(ws, f0.x, cur0.x);
        cur0.y = fmaf(ws, f0.y, cur0.y);
        cur0.z = fmaf(ws, f1.x, cur0.z);
        cur0.w = fmaf(ws, f1.y, cur0.w);
        cur1.x = fmaf(ws, f2.x, cur1.x);
        cur1.y = fmaf(ws, f2.y, cur1.y);
        cur1.z = fmaf(ws, f3.x, cur1.z);
        cur1.w = fmaf(ws, f3.y, cur1.w);
        x4[0]  = cur0;
        x4[1]  = cur1;
    }
}

__global__ __launch_bounds__(kFusedThreads) void tp2_allreduce_gr_write_fused_cta_kernel(
    DeviceCommHandle handle,
    std::uint32_t slot,
    const __nv_bfloat16* __restrict__ partial_in,
    const float* __restrict__ inj,
    float* __restrict__ X,
    std::int32_t T,
    bool direct_tx) {
    const int tid              = static_cast<int>(threadIdx.x);
    const int nthreads         = static_cast<int>(blockDim.x);
    const std::size_t num_vecs = static_cast<std::size_t>(T) * kGrVecsPerRow;
    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;

    auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        if (is_16b_aligned(partial_in)) {
            const auto* src4 = reinterpret_cast<const uint4*>(partial_in);
            auto* dst4       = reinterpret_cast<uint4*>(tx);
            for (std::size_t i = tid; i < num_vecs; i += nthreads) { dst4[i] = src4[i]; }
        } else {
            for (std::size_t i = tid; i < num_elems; i += nthreads) { tx[i] = partial_in[i]; }
        }
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0) {
        signal_and_wait_device<true>(handle, slot,
                               static_cast<std::uint32_t>(num_elems * sizeof(__nv_bfloat16)));
    }
    __syncthreads();

    const auto* tx4 = reinterpret_cast<const uint4*>(tx);
    const auto* rx4 = reinterpret_cast<const uint4*>(rx);
    for (std::size_t i = tid; i < num_vecs; i += nthreads) {
        const uint4 a = tx4[i];
        const uint4 b = ld_cv_u4(rx4 + i);
        gr_accum_vec8(a, b, inj, X, i);
    }
}

__global__ __launch_bounds__(kBulkThreads) void tp2_reduce_gr_write_kernel(
    const __nv_bfloat16* __restrict__ tx,
    const __nv_bfloat16* __restrict__ rx,
    const float* __restrict__ inj,
    float* __restrict__ X,
    std::int32_t T,
    const std::uint64_t* wait_trailer_a = nullptr,
    const std::uint64_t* wait_trailer_b = nullptr,
    const std::uint64_t* wait_d_ar_seq  = nullptr,
    std::uint32_t wait_seq_back         = 0u,
    std::uint32_t wait_stripe_bytes     = 0u) {
    if (wait_trailer_a != nullptr) {
        if (threadIdx.x == 0) {
            const std::uint64_t expected_seq =
                (*wait_d_ar_seq) - static_cast<std::uint64_t>(wait_seq_back);
            const std::uint64_t expected_tag =
                make_trailer_tag(expected_seq, wait_stripe_bytes, wait_trailer_b != nullptr);
            const unsigned sleep_ns = (blockIdx.x == 0) ? 32u : 256u;
            wait_for_trailer_ns(wait_trailer_a, expected_tag, sleep_ns);
            if (wait_trailer_b != nullptr) {
                wait_for_trailer_ns(wait_trailer_b, expected_tag, sleep_ns);
            }
        }
        __syncthreads();
    }
    const std::size_t idx      = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride   = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t num_vecs = static_cast<std::size_t>(T) * kGrVecsPerRow;
    const auto* tx4            = reinterpret_cast<const uint4*>(tx);
    const auto* rx4            = reinterpret_cast<const uint4*>(rx);
    for (std::size_t i = idx; i < num_vecs; i += stride) {
        const uint4 a = ld_cs_u4(tx4 + i);
        const uint4 b = ld_cv_u4(rx4 + i);
        gr_accum_vec8(a, b, inj, X, i);
    }
}

constexpr int kMoeTopK = 8;

__global__ __launch_bounds__(kBulkThreads) void tp2_moe_combine_bf16_to_tx_kernel(
    const uint4* __restrict__ moe_down,
    const float* __restrict__ moe_wts,
    const float* __restrict__ y_shared,
    __nv_bfloat16* __restrict__ tx_dst) {
    const std::size_t t  = static_cast<std::size_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const std::size_t d0 = static_cast<std::size_t>(tid) * 8u;
    float acc[8]         = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kMoeTopK; ++k) {
        const uint4 d   = ld_cs_u4(moe_down + (t * kMoeTopK + k) * kGrVecsPerRow + tid);
        const float wk  = moe_wts[t * kMoeTopK + k];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d.w));
        acc[0] = fmaf(f0.x, wk, acc[0]);
        acc[1] = fmaf(f0.y, wk, acc[1]);
        acc[2] = fmaf(f1.x, wk, acc[2]);
        acc[3] = fmaf(f1.y, wk, acc[3]);
        acc[4] = fmaf(f2.x, wk, acc[4]);
        acc[5] = fmaf(f2.y, wk, acc[5]);
        acc[6] = fmaf(f3.x, wk, acc[6]);
        acc[7] = fmaf(f3.y, wk, acc[7]);
    }
    if (y_shared != nullptr) {
        const auto* yp  = reinterpret_cast<const float4*>(y_shared + t * kGrHidden + d0);
        const float4 y0 = ld_cs_f4(yp);
        const float4 y1 = ld_cs_f4(yp + 1);
        acc[0] += y0.x;
        acc[1] += y0.y;
        acc[2] += y0.z;
        acc[3] += y0.w;
        acc[4] += y1.x;
        acc[5] += y1.y;
        acc[6] += y1.z;
        acc[7] += y1.w;
    }
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(acc[0], acc[1]));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(acc[2], acc[3]));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(acc[4], acc[5]));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(acc[6], acc[7]));
    *reinterpret_cast<uint4*>(tx_dst + t * kGrHidden + d0) = make_uint4(
        *reinterpret_cast<const std::uint32_t*>(&b0),
        *reinterpret_cast<const std::uint32_t*>(&b1),
        *reinterpret_cast<const std::uint32_t*>(&b2),
        *reinterpret_cast<const std::uint32_t*>(&b3));
}

__global__ __launch_bounds__(kBulkThreads) void tp1_bf16_gr_write_kernel(
    const __nv_bfloat16* __restrict__ partial_in,
    const float* __restrict__ inj,
    float* __restrict__ X,
    std::int32_t T) {
    const std::size_t idx       = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride    = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    for (std::size_t i = idx; i < num_elems; i += stride) {
        const std::size_t t = i / kGrHidden;
        const std::size_t d = i - t * kGrHidden;
        const float y       = __bfloat162float(partial_in[i]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            X[(t * 4u + static_cast<std::size_t>(s)) * kGrHidden + d] += inj[t * 4u + s] * y;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused BF16 AllReduce sum + 4-stream GR residual write + next-layer gr_norm
// (+ optional block-64 E4M3 A8 activation quantization & streaming X access).
// Grid: T CTAs (1 CTA per token), Block: 256 threads (8 warps, 8 contiguous dims/thread).
// Matches kernels/gr/gr.cu::gr_norm_kernel and kernels/linear/fp8/fp8_a8.cu bit-for-bit.
// Note: `inj` and `inj_out` are not __restrict__ because callers may alias inj_out == inj.
// ---------------------------------------------------------------------------
template <bool Inject, bool Tp2, bool QuantA8, bool StreamX, bool FuseWait = false>
__global__ __launch_bounds__(kBulkThreads, 4) void tp2_sum_gr_write_norm_kernel(
    const __nv_bfloat16* __restrict__ tx,
    const __nv_bfloat16* __restrict__ rx,
    const float* inj,
    float* __restrict__ X,
    const float* __restrict__ hc_norm,
    const __nv_bfloat16* __restrict__ inject,
    __nv_bfloat16* __restrict__ Xn,
    float* inj_out,
    std::uint8_t* __restrict__ xn_q_codes,
    float* __restrict__ xn_q_scales,
    std::int32_t T_tokens,
    const std::uint64_t* wait_trailer_a = nullptr,
    const std::uint64_t* wait_trailer_b = nullptr,
    const std::uint64_t* wait_d_ar_seq  = nullptr,
    std::uint32_t wait_seq_back         = 0u,
    std::uint32_t wait_stripe_bytes     = 0u) {
    constexpr int kWarps = kBulkThreads / 32;  // 8
    __shared__ float s_w[kGrStreams];
    __shared__ float s_sq[kGrStreams][kWarps];
    __shared__ float4 s_dot[Inject ? kWarps : 1];

    const std::size_t t   = static_cast<std::size_t>(blockIdx.x);
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const std::size_t d0  = static_cast<std::size_t>(tid) * 8u;
    const std::size_t vec = t * kGrVecsPerRow + static_cast<std::size_t>(tid);

    if (tid < kGrStreams) s_w[tid] = inj[t * kGrStreams + static_cast<std::size_t>(tid)];

    float y[8];
    if constexpr (Tp2) {
        if constexpr (FuseWait) {
            if (tid == 0) {
                const std::uint64_t expected_seq =
                    (*wait_d_ar_seq) - static_cast<std::uint64_t>(wait_seq_back);
                const std::uint64_t expected_tag =
                    make_trailer_tag(expected_seq, wait_stripe_bytes, wait_trailer_b != nullptr);
                const unsigned sleep_ns = (blockIdx.x == 0) ? 32u : 256u;
                wait_for_trailer_ns(wait_trailer_a, expected_tag, sleep_ns);
                if (wait_trailer_b != nullptr) {
                    wait_for_trailer_ns(wait_trailer_b, expected_tag, sleep_ns);
                }
            }
            __syncthreads();
            const uint4 tx4 =
                StreamX ? ld_cs_u4(reinterpret_cast<const uint4*>(tx) + vec)
                        : reinterpret_cast<const uint4*>(tx)[vec];
            const uint4 rx4 = ld_cv_u4(reinterpret_cast<const uint4*>(rx) + vec);
            const float2 f0 = add_bf16x2_to_f32(tx4.x, rx4.x);
            const float2 f1 = add_bf16x2_to_f32(tx4.y, rx4.y);
            const float2 f2 = add_bf16x2_to_f32(tx4.z, rx4.z);
            const float2 f3 = add_bf16x2_to_f32(tx4.w, rx4.w);
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        } else {
            (void)wait_trailer_a;
            (void)wait_trailer_b;
            (void)wait_d_ar_seq;
            (void)wait_seq_back;
            (void)wait_stripe_bytes;
            const uint4 tx4 =
                StreamX ? ld_cs_u4(reinterpret_cast<const uint4*>(tx) + vec)
                        : reinterpret_cast<const uint4*>(tx)[vec];
            const uint4 rx4 = ld_cv_u4(reinterpret_cast<const uint4*>(rx) + vec);
            __syncthreads();
            const float2 f0 = add_bf16x2_to_f32(tx4.x, rx4.x);
            const float2 f1 = add_bf16x2_to_f32(tx4.y, rx4.y);
            const float2 f2 = add_bf16x2_to_f32(tx4.z, rx4.z);
            const float2 f3 = add_bf16x2_to_f32(tx4.w, rx4.w);
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        }
    } else {
        (void)rx;
        (void)wait_trailer_a;
        (void)wait_trailer_b;
        (void)wait_d_ar_seq;
        (void)wait_seq_back;
        (void)wait_stripe_bytes;
        __syncthreads();
        if (is_16b_aligned(tx)) {
            const uint4 p4  = reinterpret_cast<const uint4*>(tx)[vec];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.w));
            y[0] = f0.x;
            y[1] = f0.y;
            y[2] = f1.x;
            y[3] = f1.y;
            y[4] = f2.x;
            y[5] = f2.y;
            y[6] = f3.x;
            y[7] = f3.y;
        } else {
            const __nv_bfloat16* p = tx + t * kGrHidden + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = __bfloat162float(p[i]);
        }
    }

    float* xt                        = X + t * kGrWidth;
    __nv_bfloat16* xnt               = Xn + t * kGrWidth;
    [[maybe_unused]] float dot[4]    = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int s = 0; s < kGrStreams; ++s) {
        const std::size_t soff = static_cast<std::size_t>(s) * kGrHidden + d0;
        auto* x4               = reinterpret_cast<float4*>(xt + soff);
        float4 cur0;
        float4 cur1;
        if constexpr (StreamX) {
            cur0 = ld_cs_f4(x4);
            cur1 = ld_cs_f4(x4 + 1);
        } else {
            cur0 = x4[0];
            cur1 = x4[1];
        }
        const float ws         = s_w[s];

        float xn_v[8];
        xn_v[0] = fmaf(ws, y[0], cur0.x);
        xn_v[1] = fmaf(ws, y[1], cur0.y);
        xn_v[2] = fmaf(ws, y[2], cur0.z);
        xn_v[3] = fmaf(ws, y[3], cur0.w);
        xn_v[4] = fmaf(ws, y[4], cur1.x);
        xn_v[5] = fmaf(ws, y[5], cur1.y);
        xn_v[6] = fmaf(ws, y[6], cur1.z);
        xn_v[7] = fmaf(ws, y[7], cur1.w);

        const float4 out0 = make_float4(xn_v[0], xn_v[1], xn_v[2], xn_v[3]);
        const float4 out1 = make_float4(xn_v[4], xn_v[5], xn_v[6], xn_v[7]);
        if constexpr (StreamX) {
            st_cs_f4(x4, out0);
            st_cs_f4(x4 + 1, out1);
        } else {
            x4[0] = out0;
            x4[1] = out1;
        }

        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xn_v[i], xn_v[i], sq);
        sq = warp_sum_f32(sq);
        if (lane == 0) s_sq[s][warp] = sq;
        __syncthreads();

        float total_sq = 0.0f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) total_sq += s_sq[s][ww];
        const float inv_rms =
            rsqrtf(total_sq * (1.0f / static_cast<float>(kGrHidden)) + kGrRmsEps);

        const auto* h4   = reinterpret_cast<const float4*>(hc_norm + soff);
        const float4 ha  = h4[0];
        const float4 hb  = h4[1];
        const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

        std::uint32_t packed[4];
        [[maybe_unused]] float rounded[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(xn_v[i] * inv_rms * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(xn_v[i + 1] * inv_rms * h[i + 1]);
            if constexpr (Inject || QuantA8) {
                rounded[i]     = __bfloat162float(lo);
                rounded[i + 1] = __bfloat162float(hi);
            }
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        *reinterpret_cast<uint4*>(xnt + soff) =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);

        if constexpr (QuantA8) {
            constexpr float kInvFp8Max = 1.0F / 448.0F;
            const float a0 = fabsf(rounded[0]), a1 = fabsf(rounded[1]);
            const float a2 = fabsf(rounded[2]), a3 = fabsf(rounded[3]);
            const float a4 = fabsf(rounded[4]), a5 = fabsf(rounded[5]);
            const float a6 = fabsf(rounded[6]), a7 = fabsf(rounded[7]);
            float maximum = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                                  fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
            const unsigned qmask = 0xffu << (static_cast<unsigned>(tid) & 24u);
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                maximum = fmaxf(maximum, __shfl_xor_sync(qmask, maximum, off, 8));
            }
            const float scale   = maximum > 0.0F ? maximum * kInvFp8Max : 0.0F;
            const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
            const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[0] * inverse, rounded[1] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[2] * inverse, rounded[3] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[4] * inverse, rounded[5] * inverse), __NV_SATFINITE, __NV_E4M3);
            const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
                make_float2(rounded[6] * inverse, rounded[7] * inverse), __NV_SATFINITE, __NV_E4M3);
            const uint2 q_packed = make_uint2(
                static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
                static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
            *reinterpret_cast<uint2*>(xn_q_codes + t * kGrWidth + soff) = q_packed;
            if ((tid & 7) == 0) {
                const std::size_t kb =
                    static_cast<std::size_t>(s) * 32u + static_cast<std::size_t>(tid >> 3);
                xn_q_scales[kb * static_cast<std::size_t>(T_tokens) + t] = scale;
            }
        }

        if constexpr (Inject) {
#pragma unroll
            for (int r = 0; r < kGrStreams; ++r) {
                const uint4 iw = *reinterpret_cast<const uint4*>(
                    inject + static_cast<std::size_t>(r) * kGrWidth + soff);
                const float2 w0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.x));
                const float2 w1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.y));
                const float2 w2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.z));
                const float2 w3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iw.w));
                const float wf[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < 8; ++i) dot[r] = fmaf(wf[i], rounded[i], dot[r]);
            }
        }
    }

    if constexpr (!QuantA8) {
        (void)xn_q_codes;
        (void)xn_q_scales;
        (void)T_tokens;
    }

    if constexpr (Inject) {
        const float d0_w = warp_sum_f32(dot[0]);
        const float d1_w = warp_sum_f32(dot[1]);
        const float d2_w = warp_sum_f32(dot[2]);
        const float d3_w = warp_sum_f32(dot[3]);
        if (lane == 0) s_dot[warp] = make_float4(d0_w, d1_w, d2_w, d3_w);
        __syncthreads();

        if (tid == 0) {
            float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww) {
                const float4 p = s_dot[ww];
                total.x += p.x;
                total.y += p.y;
                total.z += p.z;
                total.w += p.w;
            }
            reinterpret_cast<float4*>(inj_out)[t] = make_float4(
                2.0f / (1.0f + expf(-total.x * 0.25f)),
                2.0f / (1.0f + expf(-total.y * 0.25f)),
                2.0f / (1.0f + expf(-total.z * 0.25f)),
                2.0f / (1.0f + expf(-total.w * 0.25f)));
        }
    } else {
        (void)s_dot;
        (void)inject;
        (void)inj_out;
    }
}

template <bool Inject, bool QuantA8>
void launch_sum_gr_write_norm_stripe_impl(cudaStream_t stream,
                                          const __nv_bfloat16* tx,
                                          const __nv_bfloat16* rx,
                                          const float* inj,
                                          float* X,
                                          const GrNormNextQuantParams& next_norm,
                                          std::int32_t T_stripe,
                                          bool stream_x,
                                          const std::uint64_t* wait_trailer_a,
                                          const std::uint64_t* wait_trailer_b,
                                          const std::uint64_t* wait_d_ar_seq,
                                          std::uint32_t wait_seq_back,
                                          std::uint32_t wait_stripe_bytes) {
    const __nv_bfloat16* inject_ptr = Inject ? next_norm.inject : nullptr;
    float* inj_out_ptr              = Inject ? next_norm.inj_out : nullptr;
    std::uint8_t* q_codes_ptr       = QuantA8 ? next_norm.Xn_q_codes : nullptr;
    float* q_scales_ptr             = QuantA8 ? next_norm.Xn_q_scales : nullptr;
    const bool fuse_wait            = (wait_trailer_a != nullptr);
    if (stream_x) {
        if (fuse_wait) {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, true, true>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe, wait_trailer_a, wait_trailer_b,
                    wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        } else {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, true, false>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe);
        }
    } else {
        if (fuse_wait) {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, false, true>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe, wait_trailer_a, wait_trailer_b,
                    wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        } else {
            tp2_sum_gr_write_norm_kernel<Inject, true, QuantA8, false, false>
                <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
                    tx, rx, inj, X, next_norm.hc_norm, inject_ptr, next_norm.Xn, inj_out_ptr,
                    q_codes_ptr, q_scales_ptr, T_stripe);
        }
    }
}

bool is_16b_aligned_host(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

int bulk_grid_size(std::size_t work_items) {
    const std::size_t blocks = (work_items + kBulkThreads - 1) / kBulkThreads;
    return static_cast<int>(std::min<std::size_t>(std::max<std::size_t>(blocks, 1), kMaxBulkBlocks));
}

void validate_launch(const DeviceCommHandle& handle,
                     std::uint32_t slot,
                     std::size_t bytes,
                     const void* output_ptr) {
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("DeviceCommHandle is uninitialized for TP=2 launch");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("TP=2 comm launch: invalid slot " + std::to_string(slot));
    }
    if (bytes > slot_capacity(slot)) {
        throw std::invalid_argument("TP=2 comm launch: payload " + std::to_string(bytes) +
                                    " bytes exceeds slot " + std::to_string(slot) +
                                    " capacity (" + std::to_string(slot_capacity(slot)) + ")");
    }
    if (output_ptr != nullptr && output_ptr == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "TP=2 comm launch: output buffer must not alias handle.tx_buf(slot) while TX DMA may "
            "still be in flight");
    }
}

} // namespace

void launch_tp2_allreduce_bf16(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const __nv_bfloat16* partial_in,
                               __nv_bfloat16* reduced_out,
                               std::size_t num_elems) {
    if (num_elems == 0) { return; }

    if (handle.world_size <= 1) {
        if (partial_in != reduced_out) {
            const cudaError_t err = cudaMemcpyAsync(reduced_out, partial_in,
                                                    collective_bytes(num_elems, sizeof(__nv_bfloat16)),
                                                    cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaMemcpyAsync failed: ") +
                                         cudaGetErrorString(err));
            }
        }
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, reduced_out);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_allreduce_bf16_fused_cta_kernel<<<1, kFusedThreads, 0, stream>>>(
            handle, slot, partial_in, reduced_out, num_elems, direct_tx);
    } else {
        auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
        auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

        const int grid = bulk_grid_size((num_elems + 7) >> 3);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_bf16_kernel<<<grid, kBulkThreads, 0, stream>>>(tx, rx, reduced_out, num_elems);
    }
}

void launch_tp2_allreduce_bf16_add_scale(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         const __nv_bfloat16* partial_in,
                                         const __nv_bfloat16* residual_in,
                                         __nv_bfloat16* reduced_out,
                                         float scale,
                                         std::size_t num_elems) {
    if (num_elems == 0) { return; }

    if (handle.world_size <= 1) {
        const int grid = bulk_grid_size(num_elems);
        tp1_bf16_add_scale_kernel<<<grid, kBulkThreads, 0, stream>>>(
            partial_in, residual_in, reduced_out, scale, num_elems);
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, reduced_out);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_allreduce_bf16_add_scale_fused_cta_kernel<<<1, kFusedThreads, 0, stream>>>(
            handle, slot, partial_in, residual_in, reduced_out, scale, num_elems, direct_tx);
    } else {
        auto* tx = handle.tx_buf_as<__nv_bfloat16>(slot);
        auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot);

        const int grid = bulk_grid_size((num_elems + 7) >> 3);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_bf16_add_scale_kernel<<<grid, kBulkThreads, 0, stream>>>(
            tx, rx, residual_in, reduced_out, scale, num_elems);
    }
}

void launch_tp2_exchange_topk(cudaStream_t stream,
                              const DeviceCommHandle& handle,
                              std::uint32_t slot,
                              const TopKPair* local_topk,
                              TopKPair* peer_topk,
                              int T,
                              int K) {
    if (T <= 0 || K <= 0 || handle.world_size <= 1) { return; }

    const std::size_t count = static_cast<std::size_t>(T) * static_cast<std::size_t>(K);
    const std::size_t bytes = collective_bytes(count, sizeof(TopKPair));
    validate_launch(handle, slot, bytes, peer_topk);

    const bool direct_tx = (static_cast<const void*>(local_topk) == handle.tx_buf(slot));
    const bool direct_rx = (static_cast<const void*>(peer_topk) == handle.rx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_exchange_topk_fused_cta_kernel<<<1, kBulkThreads, 0, stream>>>(
            handle, slot, local_topk, peer_topk, count, direct_tx, direct_rx);
    } else {
        auto* tx       = handle.tx_buf_as<std::uint64_t>(slot);
        auto* rx       = handle.rx_buf_as<const std::uint64_t>(slot);
        const int grid = bulk_grid_size(count);
        if (!direct_tx) {
            tp2_copy_u64_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(
                reinterpret_cast<const std::uint64_t*>(local_topk), tx, count);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        if (!direct_rx) {
            tp2_copy_rx_u64_cv_kernel<<<grid, kBulkThreads, 0, stream>>>(
                rx, reinterpret_cast<std::uint64_t*>(peer_topk), count);
        }
    }
}

void launch_tp2_allreduce_gr_write(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   const float* inj,
                                   float* X,
                                   std::int32_t T) {
    if (T <= 0) { return; }

    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    if (handle.world_size <= 1) {
        const int grid = bulk_grid_size(num_elems);
        tp1_bf16_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, inj, X, T);
        return;
    }

    const std::size_t bytes = collective_bytes(num_elems, sizeof(__nv_bfloat16));
    validate_launch(handle, slot, bytes, X);

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));

    if (bytes <= kFusedSingleCtaMaxBytes) {
        tp2_allreduce_gr_write_fused_cta_kernel<<<1, kFusedThreads, 0, stream>>>(
            handle, slot, partial_in, inj, X, T, direct_tx);
    } else {
        auto* tx       = handle.tx_buf_as<__nv_bfloat16>(slot);
        auto* rx       = handle.rx_buf_as<const __nv_bfloat16>(slot);
        const int grid = bulk_grid_size(static_cast<std::size_t>(T) * kGrVecsPerRow);
        if (!direct_tx) {
            tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx,
                                                                          num_elems);
        }
        tp2_signal_and_wait_kernel<<<1, 1, 0, stream>>>(
            handle, slot, static_cast<std::uint32_t>(bytes));
        tp2_reduce_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(tx, rx, inj, X, T);
    }
}

void launch_tp2_allreduce_gr_write_norm(cudaStream_t stream,
                                        const DeviceCommHandle& handle,
                                        std::uint32_t slot,
                                        const __nv_bfloat16* partial_in,
                                        const float* inj,
                                        float* X,
                                        std::int32_t T,
                                        const GrNormNextParams& next_norm) {
    if (T <= 0) { return; }

    if (partial_in == nullptr || inj == nullptr || X == nullptr ||
        next_norm.hc_norm == nullptr || next_norm.Xn == nullptr ||
        (next_norm.inject != nullptr && next_norm.inj_out == nullptr)) {
        throw std::invalid_argument("launch_tp2_allreduce_gr_write_norm: null pointer");
    }
    if (!is_16b_aligned_host(inj) || !is_16b_aligned_host(X) ||
        !is_16b_aligned_host(next_norm.hc_norm) || !is_16b_aligned_host(next_norm.Xn) ||
        (next_norm.inject != nullptr &&
         (!is_16b_aligned_host(next_norm.inject) || !is_16b_aligned_host(next_norm.inj_out)))) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_gr_write_norm: pointers must be 16-byte aligned");
    }

    const bool has_inject = (next_norm.inject != nullptr);

    if (handle.world_size <= 1) {
        if (has_inject) {
            tp2_sum_gr_write_norm_kernel<true, false, false, false>
                <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                    partial_in, nullptr, inj, X, next_norm.hc_norm, next_norm.inject, next_norm.Xn,
                    next_norm.inj_out, nullptr, nullptr, T);
        } else {
            tp2_sum_gr_write_norm_kernel<false, false, false, false>
                <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                    partial_in, nullptr, inj, X, next_norm.hc_norm, nullptr, next_norm.Xn, nullptr,
                    nullptr, nullptr, T);
        }
        return;
    }

    const std::size_t num_elems = static_cast<std::size_t>(T) * kGrHidden;
    const std::size_t bytes     = num_elems * sizeof(__nv_bfloat16);
    validate_launch(handle, slot, bytes, X);
    if (static_cast<const void*>(next_norm.Xn) == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "launch_tp2_allreduce_gr_write_norm: Xn must not alias handle.tx_buf(slot)");
    }

    const bool direct_tx = (static_cast<const void*>(partial_in) == handle.tx_buf(slot));
    auto* tx             = handle.tx_buf_as<__nv_bfloat16>(slot);
    auto* rx             = handle.rx_buf_as<const __nv_bfloat16>(slot);

    if (!direct_tx) {
        const int grid = bulk_grid_size(static_cast<std::size_t>(T) * kGrVecsPerRow);
        tp2_copy_bf16_to_tx_kernel<<<grid, kBulkThreads, 0, stream>>>(partial_in, tx, num_elems);
    }
    tp2_signal_and_wait_kernel<<<1, 32, 0, stream>>>(
        handle, slot, static_cast<std::uint32_t>(bytes));
    if (has_inject) {
        tp2_sum_gr_write_norm_kernel<true, true, false, false>
            <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                tx, rx, inj, X, next_norm.hc_norm, next_norm.inject, next_norm.Xn,
                next_norm.inj_out, nullptr, nullptr, T);
    } else {
        tp2_sum_gr_write_norm_kernel<false, true, false, false>
            <<<static_cast<unsigned>(T), kBulkThreads, 0, stream>>>(
                tx, rx, inj, X, next_norm.hc_norm, nullptr, next_norm.Xn, nullptr,
                nullptr, nullptr, T);
    }
}

void launch_tp2_signal_stripes(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               std::uint32_t num_stripes,
                               std::uint32_t stripe_bytes,
                               std::uint32_t trailer_slot_base) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_signal_stripes: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_signal_stripes: invalid slot " + std::to_string(slot));
    }
    if (num_stripes < 1u || num_stripes > 16u) {
        throw std::invalid_argument("launch_tp2_signal_stripes: num_stripes must be in [1, 16]");
    }
    if (stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_signal_stripes: stripe_bytes must be > 0");
    }
    if (trailer_slot_base > kSmallSlots || num_stripes > kSmallSlots - trailer_slot_base) {
        throw std::out_of_range(
            "launch_tp2_signal_stripes: trailer_slot_base + num_stripes exceeds kSmallSlots");
    }
    if (static_cast<std::size_t>(num_stripes) * static_cast<std::size_t>(stripe_bytes) >
        slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes: total stripe bytes exceed slot capacity");
    }

    tp2_signal_stripes_kernel<<<1, 32, 0, stream>>>(
        handle, slot, num_stripes, stripe_bytes, trailer_slot_base);
}

void launch_tp2_signal_stripes_range(cudaStream_t stream,
                                     const DeviceCommHandle& handle,
                                     std::uint32_t slot,
                                     std::uint32_t base_byte_offset,
                                     std::uint32_t num_stripes,
                                     std::uint32_t stripe_bytes,
                                     std::uint32_t last_stripe_bytes,
                                     std::uint32_t trailer_slot_base) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_signal_stripes_range: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_signal_stripes_range: invalid slot " +
                                std::to_string(slot));
    }
    if (num_stripes < 1u || num_stripes > 16u) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes_range: num_stripes must be in [1, 16]");
    }
    if (stripe_bytes == 0u || last_stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_signal_stripes_range: stripe_bytes must be > 0");
    }
    if (trailer_slot_base > kSmallSlots || num_stripes > kSmallSlots - trailer_slot_base) {
        throw std::out_of_range(
            "launch_tp2_signal_stripes_range: trailer_slot_base + num_stripes exceeds kSmallSlots");
    }
    const std::size_t total_bytes =
        static_cast<std::size_t>(num_stripes - 1u) * static_cast<std::size_t>(stripe_bytes) +
        static_cast<std::size_t>(last_stripe_bytes);
    if (static_cast<std::size_t>(base_byte_offset) + total_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_signal_stripes_range: stripe range exceeds slot capacity");
    }

    tp2_signal_stripes_range_kernel<<<1, 32, 0, stream>>>(
        handle, slot, base_byte_offset, num_stripes, stripe_bytes, last_stripe_bytes,
        trailer_slot_base);
}

void launch_tp2_wait_stripe(cudaStream_t stream,
                            const DeviceCommHandle& handle,
                            std::uint32_t trailer_slot,
                            std::uint32_t seq_back_offset,
                            std::uint32_t stripe_bytes) {
    if (handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr) {
        throw std::logic_error("launch_tp2_wait_stripe: DeviceCommHandle is uninitialized");
    }
    if (!is_valid_slot(trailer_slot)) {
        throw std::out_of_range("launch_tp2_wait_stripe: invalid trailer_slot " +
                                std::to_string(trailer_slot));
    }
    if (stripe_bytes == 0u) {
        throw std::invalid_argument("launch_tp2_wait_stripe: stripe_bytes must be > 0");
    }

    tp2_wait_stripe_kernel<<<1, 32, 0, stream>>>(
        handle, trailer_slot, seq_back_offset, stripe_bytes);
}

void launch_tp2_moe_combine_bf16_to_tx_stripe(cudaStream_t stream,
                                              const DeviceCommHandle& handle,
                                              std::uint32_t slot,
                                              const __nv_bfloat16* moe_down,
                                              const float* moe_wts,
                                              const float* y_shared,
                                              std::int32_t token_offset,
                                              std::int32_t T_stripe) {
    if (T_stripe <= 0 || handle.world_size <= 1) { return; }
    if (handle.d_slab_base == nullptr || moe_down == nullptr || moe_wts == nullptr) {
        throw std::invalid_argument("launch_tp2_moe_combine_bf16_to_tx_stripe: null pointer");
    }
    if (!is_valid_slot(slot) || token_offset < 0) {
        throw std::out_of_range("launch_tp2_moe_combine_bf16_to_tx_stripe: invalid slot/offset");
    }
    const std::size_t end_bytes =
        (static_cast<std::size_t>(token_offset) + static_cast<std::size_t>(T_stripe)) *
        kGrHidden * sizeof(__nv_bfloat16);
    if (end_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_moe_combine_bf16_to_tx_stripe: stripe exceeds slot capacity");
    }

    const auto* down_slice = reinterpret_cast<const uint4*>(
        moe_down + static_cast<std::size_t>(token_offset) * kMoeTopK * kGrHidden);
    const float* wts_slice = moe_wts + static_cast<std::size_t>(token_offset) * kMoeTopK;
    const float* shared_slice =
        (y_shared != nullptr) ? (y_shared + static_cast<std::size_t>(token_offset) * kGrHidden)
                              : nullptr;
    auto* tx_dst = handle.tx_buf_as<__nv_bfloat16>(slot) +
                   static_cast<std::size_t>(token_offset) * kGrHidden;

    tp2_moe_combine_bf16_to_tx_kernel
        <<<static_cast<unsigned>(T_stripe), kBulkThreads, 0, stream>>>(
            down_slice, wts_slice, shared_slice, tx_dst);
}

void launch_tp2_sum_gr_write_norm_stripe(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         std::int32_t token_offset,
                                         std::int32_t T_stripe,
                                         const float* inj,
                                         float* X,
                                         const GrNormNextQuantParams& next_norm,
                                         bool stream_x,
                                         const StripeWaitParams* wait) {
    if (T_stripe <= 0) { return; }
    if (handle.world_size <= 1 || handle.d_slab_base == nullptr) {
        throw std::logic_error(
            "launch_tp2_sum_gr_write_norm_stripe requires initialized TP=2 DeviceCommHandle");
    }
    if (!is_valid_slot(slot)) {
        throw std::out_of_range("launch_tp2_sum_gr_write_norm_stripe: invalid slot " +
                                std::to_string(slot));
    }
    if (token_offset < 0) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: negative token_offset");
    }

    const std::size_t end_bytes =
        (static_cast<std::size_t>(token_offset) + static_cast<std::size_t>(T_stripe)) *
        kGrHidden * sizeof(__nv_bfloat16);
    if (end_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: stripe range exceeds slot capacity");
    }

    const bool has_inject = (next_norm.inject != nullptr);
    const bool quant_a8   = (next_norm.Xn_q_codes != nullptr);
    if (inj == nullptr || X == nullptr || next_norm.hc_norm == nullptr ||
        next_norm.Xn == nullptr || (has_inject && next_norm.inj_out == nullptr) ||
        (quant_a8 && next_norm.Xn_q_scales == nullptr)) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: null pointer");
    }
    if (!is_16b_aligned_host(inj) || !is_16b_aligned_host(X) ||
        !is_16b_aligned_host(next_norm.hc_norm) || !is_16b_aligned_host(next_norm.Xn) ||
        (has_inject &&
         (!is_16b_aligned_host(next_norm.inject) || !is_16b_aligned_host(next_norm.inj_out)))) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: pointers must be 16-byte aligned");
    }
    if (quant_a8 &&
        (((reinterpret_cast<std::uintptr_t>(next_norm.Xn_q_codes) & 7u) != 0u) ||
         ((reinterpret_cast<std::uintptr_t>(next_norm.Xn_q_scales) & 3u) != 0u))) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: Xn_q_codes/Xn_q_scales misaligned");
    }
    if (static_cast<const void*>(X) == handle.tx_buf(slot) ||
        static_cast<const void*>(next_norm.Xn) == handle.tx_buf(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_norm_stripe: output buffer must not alias handle.tx_buf(slot)");
    }

    const std::uint64_t* wait_trailer_a = nullptr;
    const std::uint64_t* wait_trailer_b = nullptr;
    const std::uint64_t* wait_d_ar_seq  = nullptr;
    std::uint32_t wait_seq_back         = 0u;
    std::uint32_t wait_stripe_bytes     = 0u;
    if (wait != nullptr) {
        if (!is_valid_slot(wait->trailer_slot) || wait->stripe_bytes == 0u) {
            throw std::invalid_argument("launch_tp2_sum_gr_write_norm_stripe: invalid wait params");
        }
        const DualRailSplit split = compute_dual_rail_split(
            wait->stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        wait_trailer_a    = &handle.d_rx_trailer_a[wait->trailer_slot].seq;
        wait_trailer_b    =
            split.use_dual_rail ? &handle.d_rx_trailer_b[wait->trailer_slot].seq : nullptr;
        wait_d_ar_seq     = handle.d_ar_seq;
        wait_seq_back     = wait->seq_back_offset;
        wait_stripe_bytes = wait->stripe_bytes;
    }

    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;

    if (has_inject) {
        if (quant_a8) {
            launch_sum_gr_write_norm_stripe_impl<true, true>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        } else {
            launch_sum_gr_write_norm_stripe_impl<true, false>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        }
    } else {
        if (quant_a8) {
            launch_sum_gr_write_norm_stripe_impl<false, true>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        } else {
            launch_sum_gr_write_norm_stripe_impl<false, false>(
                stream, tx, rx, inj, X, next_norm, T_stripe, stream_x, wait_trailer_a,
                wait_trailer_b, wait_d_ar_seq, wait_seq_back, wait_stripe_bytes);
        }
    }
}

void launch_tp2_sum_gr_write_stripe(cudaStream_t stream,
                                    const DeviceCommHandle& handle,
                                    std::uint32_t slot,
                                    std::int32_t token_offset,
                                    std::int32_t T_stripe,
                                    const float* inj,
                                    float* X,
                                    const StripeWaitParams* wait) {
    if (T_stripe <= 0) { return; }
    if (handle.world_size <= 1 || handle.d_slab_base == nullptr) {
        throw std::logic_error(
            "launch_tp2_sum_gr_write_stripe requires initialized TP=2 DeviceCommHandle");
    }
    if (!is_valid_slot(slot) || token_offset < 0) {
        throw std::out_of_range("launch_tp2_sum_gr_write_stripe: invalid slot or token_offset");
    }
    if (inj == nullptr || X == nullptr) {
        throw std::invalid_argument("launch_tp2_sum_gr_write_stripe: null pointer");
    }
    const std::size_t end_bytes =
        (static_cast<std::size_t>(token_offset) + static_cast<std::size_t>(T_stripe)) *
        kGrHidden * sizeof(__nv_bfloat16);
    if (end_bytes > slot_capacity(slot)) {
        throw std::invalid_argument(
            "launch_tp2_sum_gr_write_stripe: stripe range exceeds slot capacity");
    }

    const std::uint64_t* wait_trailer_a = nullptr;
    const std::uint64_t* wait_trailer_b = nullptr;
    const std::uint64_t* wait_d_ar_seq  = nullptr;
    std::uint32_t wait_seq_back         = 0u;
    std::uint32_t wait_stripe_bytes     = 0u;
    if (wait != nullptr) {
        if (!is_valid_slot(wait->trailer_slot) || wait->stripe_bytes == 0u) {
            throw std::invalid_argument("launch_tp2_sum_gr_write_stripe: invalid wait params");
        }
        const DualRailSplit split = compute_dual_rail_split(
            wait->stripe_bytes, handle.dual_rail_threshold_bytes, handle.dual_rail_active != 0u);
        wait_trailer_a    = &handle.d_rx_trailer_a[wait->trailer_slot].seq;
        wait_trailer_b    =
            split.use_dual_rail ? &handle.d_rx_trailer_b[wait->trailer_slot].seq : nullptr;
        wait_d_ar_seq     = handle.d_ar_seq;
        wait_seq_back     = wait->seq_back_offset;
        wait_stripe_bytes = wait->stripe_bytes;
    }

    const auto* tx = handle.tx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const auto* rx = handle.rx_buf_as<const __nv_bfloat16>(slot) +
                     static_cast<std::size_t>(token_offset) * kGrHidden;
    const int grid = bulk_grid_size(static_cast<std::size_t>(T_stripe) * kGrVecsPerRow);
    tp2_reduce_gr_write_kernel<<<grid, kBulkThreads, 0, stream>>>(
        tx, rx, inj, X, T_stripe, wait_trailer_a, wait_trailer_b, wait_d_ar_seq, wait_seq_back,
        wait_stripe_bytes);
}

} // namespace qwengine::comm
