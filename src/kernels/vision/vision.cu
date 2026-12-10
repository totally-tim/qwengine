#include "kernels/vision/vision.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/vision/vision_dims.h"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qwengine::kernels {
namespace {

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision cuBLASLt ") + what + " failed: " +
                                 std::to_string(static_cast<int>(st)));
    }
}

constexpr int kVisHidden   = vision_dims::kVisionHidden;    // 1152
constexpr int kVisHeads    = vision_dims::kVisionHeads;     // 16
constexpr int kVisHeadDim  = vision_dims::kVisionHeadDim;   // 72
constexpr int kVisQkvRows  = vision_dims::kVisionQkvRows;   // 3456
constexpr int kVisGridSide = vision_dims::kVisionGridSide;  // 48

// ---------------------------------------------------------------------------------------------
// 1. Patch bias + bilinearly interpolated 48x48 pos_embed (align_corners=True) in 2x2 merge order.
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_pos_embed_add_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ patch_bias,
    const __nv_bfloat16* __restrict__ pos_embed, int32_t grid_h, int32_t grid_w) {
    const int32_t p = static_cast<int32_t>(blockIdx.x);
    const int32_t n = grid_h * grid_w;
    if (p >= n) return;

    const int32_t merged_w = grid_w >> 1;
    const int32_t block_id = p >> 2;
    const int32_t sub      = p & 3;
    const int32_t mh       = block_id / merged_w;
    const int32_t mw       = block_id - mh * merged_w;
    const int32_t row      = (mh << 1) + (sub >> 1);
    const int32_t col      = (mw << 1) + (sub & 1);

    const float h_idx =
        grid_h > 1 ? static_cast<float>(row) * static_cast<float>(kVisGridSide - 1) /
                         static_cast<float>(grid_h - 1)
                   : 0.0f;
    const float w_idx =
        grid_w > 1 ? static_cast<float>(col) * static_cast<float>(kVisGridSide - 1) /
                         static_cast<float>(grid_w - 1)
                   : 0.0f;

    const int32_t h0 = min(static_cast<int32_t>(floorf(h_idx)), kVisGridSide - 1);
    const int32_t w0 = min(static_cast<int32_t>(floorf(w_idx)), kVisGridSide - 1);
    const int32_t h1 = min(h0 + 1, kVisGridSide - 1);
    const int32_t w1 = min(w0 + 1, kVisGridSide - 1);
    const float dh   = h_idx - static_cast<float>(h0);
    const float dw   = w_idx - static_cast<float>(w0);

    const float w11 = dh * dw;
    const float w10 = dh - w11;
    const float w01 = dw - w11;
    const float w00 = 1.0f - dh - w01;

    const __nv_bfloat16* e00 = pos_embed + static_cast<int64_t>(h0 * kVisGridSide + w0) * kVisHidden;
    const __nv_bfloat16* e01 = pos_embed + static_cast<int64_t>(h0 * kVisGridSide + w1) * kVisHidden;
    const __nv_bfloat16* e10 = pos_embed + static_cast<int64_t>(h1 * kVisGridSide + w0) * kVisHidden;
    const __nv_bfloat16* e11 = pos_embed + static_cast<int64_t>(h1 * kVisGridSide + w1) * kVisHidden;
    __nv_bfloat16* row_x     = x + static_cast<int64_t>(p) * kVisHidden;

    for (int d = static_cast<int>(threadIdx.x); d < kVisHidden; d += static_cast<int>(blockDim.x)) {
        const float pe = w00 * __bfloat162float(e00[d]) + w01 * __bfloat162float(e01[d]) +
                         w10 * __bfloat162float(e10[d]) + w11 * __bfloat162float(e11[d]);
        const float pe_bf16 = __bfloat162float(__float2bfloat16_rn(pe));
        const float px      = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(row_x[d]) + __bfloat162float(patch_bias[d])));
        row_x[d]            = __float2bfloat16_rn(px + pe_bf16);
    }
}

// ---------------------------------------------------------------------------------------------
// 2. LayerNorm(1152, eps=1e-6) with FP32 mean/var reduction.
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, int32_t rows) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* src = x + static_cast<int64_t>(r) * kVisHidden;
    __nv_bfloat16* dst       = out + static_cast<int64_t>(r) * kVisHidden;

    const int tid = static_cast<int>(threadIdx.x);
    // 1152 / 256 = 4.5 -> at most 5 elements per thread.
    float vals[5];
    int count = 0;
    float sum = 0.0f;
#pragma unroll
    for (int d = tid; d < kVisHidden; d += 256) {
        const float v = __bfloat162float(src[d]);
        vals[count++] = v;
        sum += v;
    }

    __shared__ float smem[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    sum            = warp_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? smem[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) s_mean = s / static_cast<float>(kVisHidden);
    }
    __syncthreads();
    const float mean = s_mean;

    float var = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float diff = vals[i] - mean;
        var += diff * diff;
    }
    var = warp_sum(var);
    if (lane == 0) smem[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? smem[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) s_inv_std = rsqrtf(s / static_cast<float>(kVisHidden) + vision_dims::kVisionLayerNormEps);
    }
    __syncthreads();
    const float inv_std = s_inv_std;

    int idx = 0;
#pragma unroll
    for (int d = tid; d < kVisHidden; d += 256) {
        const float y = (vals[idx++] - mean) * inv_std * __bfloat162float(weight[d]) +
                        __bfloat162float(bias[d]);
        dst[d] = __float2bfloat16_rn(y);
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Fused QKV bias + split [N, 3, 16, 72] -> Q/K/V [16, N, 72] + 2D axial NeoX RoPE.
// ---------------------------------------------------------------------------------------------
// Precomputed inv_freq[i] = 1.0f / powf(10000.0f, 2*i / 36.0f) for i = 0..17.
__device__ __forceinline__ float vision_inv_freq(int i) {
    return powf(vision_dims::kVisionRopeTheta, -static_cast<float>(2 * i) / 36.0f);
}

__global__ __launch_bounds__(256) void vision_qkv_rope_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qkv_bias,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int32_t grid_h, int32_t grid_w) {
    const int32_t n = grid_h * grid_w;
    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= n) return;

    const int32_t merged_w = grid_w >> 1;
    const int32_t block_id = p >> 2;
    const int32_t sub      = p & 3;
    const int32_t mh       = block_id / merged_w;
    const int32_t mw       = block_id - mh * merged_w;
    const float row_f      = static_cast<float>((mh << 1) + (sub >> 1));
    const float col_f      = static_cast<float>((mw << 1) + (sub & 1));

    // Precompute cos/sin[36] for this patch in shared memory (18 H freqs + 18 W freqs).
    __shared__ float s_cos[36];
    __shared__ float s_sin[36];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 36) {
        const float pos   = tid < 18 ? row_f : col_f;
        const int f_idx   = tid < 18 ? tid : tid - 18;
        const float angle = pos * vision_inv_freq(f_idx);
        float s, c;
        sincosf(angle, &s, &c);
        s_sin[tid] = s;
        s_cos[tid] = c;
    }
    __syncthreads();

    const __nv_bfloat16* row_in = qkv + static_cast<int64_t>(p) * kVisQkvRows;

    // 16 heads * 36 half-pairs = 576 pairs total.
    constexpr int kTotalPairs = kVisHeads * (kVisHeadDim / 2);  // 576
    for (int idx = tid; idx < kTotalPairs; idx += static_cast<int>(blockDim.x)) {
        const int h  = idx / 36;
        const int d  = idx - h * 36;
        const int c0 = h * kVisHeadDim + d;
        const int c1 = c0 + 36;
        const float cs = s_cos[d];
        const float sn = s_sin[d];

        // Q (offset 0)
        const float q0 = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(row_in[c0]) + __bfloat162float(qkv_bias[c0])));
        const float q1 = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(row_in[c1]) + __bfloat162float(qkv_bias[c1])));
        const int64_t dst_base = (static_cast<int64_t>(h) * n + p) * kVisHeadDim;
        q_out[dst_base + d]      = __float2bfloat16_rn(q0 * cs - q1 * sn);
        q_out[dst_base + d + 36] = __float2bfloat16_rn(q1 * cs + q0 * sn);

        // K (offset 1152)
        const int kc0 = kVisHidden + c0;
        const int kc1 = kVisHidden + c1;
        const float k0 = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(row_in[kc0]) + __bfloat162float(qkv_bias[kc0])));
        const float k1 = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(row_in[kc1]) + __bfloat162float(qkv_bias[kc1])));
        k_out[dst_base + d]      = __float2bfloat16_rn(k0 * cs - k1 * sn);
        k_out[dst_base + d + 36] = __float2bfloat16_rn(k1 * cs + k0 * sn);

        // V (offset 2304)
        const int vc0 = 2 * kVisHidden + c0;
        const int vc1 = 2 * kVisHidden + c1;
        v_out[dst_base + d]      = __float2bfloat16_rn(__bfloat162float(row_in[vc0]) +
                                                       __bfloat162float(qkv_bias[vc0]));
        v_out[dst_base + d + 36] = __float2bfloat16_rn(__bfloat162float(row_in[vc1]) +
                                                       __bfloat162float(qkv_bias[vc1]));
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Bidirectional Tiled BF16 FlashAttention (head_dim=72, m16n8k16 MMA, FP32 online softmax).
//    Input Q/K/V: [16, N, 72] BF16 -> Output O: [N, 1152] BF16 (token-major).
// ---------------------------------------------------------------------------------------------
constexpr int kFaWarps   = 4;
constexpr int kFaBr      = 64;   // 4 warps x 16 queries
constexpr int kFaBc      = 64;   // 64 keys/values per KV tile
constexpr int kFaDPad    = 80;   // 5 x 16 for m16n8k16 K-tiles (dims 72..79 zero-padded)
constexpr int kFaDBlocks = 9;    // 72 / 8 N-tiles for O output
constexpr int kFaKt      = 5;    // 80 / 16 K-tiles for Q*K^T
constexpr int kFaVtStride = 72;  // 64 + 8 padding to avoid SMEM bank conflicts

__device__ __forceinline__ unsigned pack_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    unsigned u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__global__ __launch_bounds__(kFaWarps * 32) void vision_flash_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, int32_t N) {
    __shared__ alignas(16) __nv_bfloat16 sK[kFaBc][kFaDPad];      // 64 x 80 x 2B = 10,240 B
    __shared__ alignas(16) __nv_bfloat16 sVt[kVisHeadDim][kFaVtStride];  // 72 x 72 x 2B = 10,368 B

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;  // 0..7
    const int c        = lane & 3;   // 0..3
    const int head     = static_cast<int>(blockIdx.y);
    const int q_block  = static_cast<int>(blockIdx.x) * kFaBr;
    const int q_base   = q_block + warp * 16;

    const __nv_bfloat16* Q_h = Q + static_cast<int64_t>(head) * N * kVisHeadDim;
    const __nv_bfloat16* K_h = K + static_cast<int64_t>(head) * N * kVisHeadDim;
    const __nv_bfloat16* V_h = V + static_cast<int64_t>(head) * N * kVisHeadDim;

    // Load Q fragment for this warp (16 rows x 80 padded cols) directly into registers.
    unsigned q_frag[kFaKt][4];
    const int q_row0  = q_base + g;
    const int q_row1  = q_base + g + 8;
    const bool q_ok0  = q_row0 < N;
    const bool q_ok1  = q_row1 < N;
#pragma unroll
    for (int kt = 0; kt < kFaKt; ++kt) {
        const int col0 = kt * 16 + 2 * c;
        const int col1 = col0 + 8;
        auto load_pair = [&](int row, bool ok, int col) -> unsigned {
            if (!ok || col >= kVisHeadDim) return 0u;
            const __nv_bfloat16* ptr = Q_h + static_cast<int64_t>(row) * kVisHeadDim + col;
            unsigned u;
            memcpy(&u, ptr, sizeof(u));
            return u;
        };
        q_frag[kt][0] = load_pair(q_row0, q_ok0, col0);
        q_frag[kt][1] = load_pair(q_row1, q_ok1, col0);
        q_frag[kt][2] = load_pair(q_row0, q_ok0, col1);
        q_frag[kt][3] = load_pair(q_row1, q_ok1, col1);
    }

    // Running online softmax state for the two rows owned by this thread (row g and row g + 8).
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[kFaDBlocks][4];
#pragma unroll
    for (int db = 0; db < kFaDBlocks; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }

    const float scale = rsqrtf(static_cast<float>(kVisHeadDim));  // 1 / sqrt(72)

    for (int j = 0; j < N; j += kFaBc) {
        // Cooperatively load K[j..j+63, 0..71] -> sK[64][80] and V[j..j+63, 0..71] -> sVt[72][72].
        // 64 * 80 / 2 = 2560 bf162 pairs -> 128 threads x 20 iterations.
        for (int idx = tid; idx < kFaBc * (kFaDPad / 2); idx += kFaWarps * 32) {
            const int r   = idx / (kFaDPad / 2);
            const int col = (idx % (kFaDPad / 2)) * 2;
            const int kv  = j + r;
            __nv_bfloat162 val = __floats2bfloat162_rn(0.0f, 0.0f);
            if (kv < N && col < kVisHeadDim) {
                memcpy(&val, K_h + static_cast<int64_t>(kv) * kVisHeadDim + col, sizeof(val));
            }
            memcpy(&sK[r][col], &val, sizeof(val));
        }
        // Load V transposed into sVt[d][r]: 64 * 36 bf162 pairs = 2304 pairs -> 128 threads x 18 iters.
        for (int idx = tid; idx < kFaBc * (kVisHeadDim / 2); idx += kFaWarps * 32) {
            const int r   = idx / (kVisHeadDim / 2);
            const int col = (idx % (kVisHeadDim / 2)) * 2;
            const int kv  = j + r;
            __nv_bfloat162 val = __floats2bfloat162_rn(0.0f, 0.0f);
            if (kv < N) {
                memcpy(&val, V_h + static_cast<int64_t>(kv) * kVisHeadDim + col, sizeof(val));
            }
            sVt[col][r]     = val.x;
            sVt[col + 1][r] = val.y;
        }
        __syncthreads();

        // 1. Compute S[16, 64] = Q_warp[16, 80] * sK[64, 80]^T.
        float S[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f;
            S[nt][1] = 0.0f;
            S[nt][2] = 0.0f;
            S[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < kFaKt; ++kt) {
            const int col0 = kt * 16 + 2 * c;
            const int col1 = col0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + g;
                unsigned b0, b1;
                memcpy(&b0, &sK[k_row][col0], sizeof(b0));
                memcpy(&b1, &sK[k_row][col1], sizeof(b1));
                mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                         q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], b0, b1);
            }
        }

        // 2. Scale, mask out-of-bounds keys (j + col >= N), find tile row max.
        float tile_m0 = -1e30f;
        float tile_m1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = j + nt * 8 + 2 * c;
            const int c1 = c0 + 1;
            S[nt][0] = (c0 < N) ? S[nt][0] * scale : -1e30f;
            S[nt][1] = (c1 < N) ? S[nt][1] * scale : -1e30f;
            S[nt][2] = (c0 < N) ? S[nt][2] * scale : -1e30f;
            S[nt][3] = (c1 < N) ? S[nt][3] * scale : -1e30f;
            tile_m0  = fmaxf(tile_m0, fmaxf(S[nt][0], S[nt][1]));
            tile_m1  = fmaxf(tile_m1, fmaxf(S[nt][2], S[nt][3]));
        }
        // Reduce max across the 4 threads sharing each row (lanes 4g..4g+3).
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 2));

        const float new_m0 = fmaxf(m0, tile_m0);
        const float new_m1 = fmaxf(m1, tile_m1);
        const float alpha0 = expf(m0 - new_m0);
        const float alpha1 = expf(m1 - new_m1);

        // Rescale previous O accumulator.
#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            o_acc[db][0] *= alpha0;
            o_acc[db][1] *= alpha0;
            o_acc[db][2] *= alpha1;
            o_acc[db][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = new_m0;
        m1 = new_m1;

        // Compute P = exp(S - new_m), accumulate row sums, and pack into BF16 A-fragments.
        float tile_l0 = 0.0f;
        float tile_l1 = 0.0f;
        unsigned p_frag[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int n0 = 2 * ks;
            const int n1 = 2 * ks + 1;
            const float p00 = expf(S[n0][0] - new_m0);
            const float p01 = expf(S[n0][1] - new_m0);
            const float p02 = expf(S[n0][2] - new_m1);
            const float p03 = expf(S[n0][3] - new_m1);
            const float p10 = expf(S[n1][0] - new_m0);
            const float p11 = expf(S[n1][1] - new_m0);
            const float p12 = expf(S[n1][2] - new_m1);
            const float p13 = expf(S[n1][3] - new_m1);
            tile_l0 += (p00 + p01) + (p10 + p11);
            tile_l1 += (p02 + p03) + (p12 + p13);
            p_frag[ks][0] = pack_bf162_u32(p00, p01);
            p_frag[ks][1] = pack_bf162_u32(p02, p03);
            p_frag[ks][2] = pack_bf162_u32(p10, p11);
            p_frag[ks][3] = pack_bf162_u32(p12, p13);
        }
        tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 1);
        tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 2);
        tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 1);
        tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 2);
        l0 += tile_l0;
        l1 += tile_l1;

        // 3. O_acc[16, 72] += P[16, 64] * V[64, 72].
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + 2 * c;
            const int k1 = k0 + 8;
#pragma unroll
            for (int db = 0; db < kFaDBlocks; ++db) {
                const int d_row = db * 8 + g;
                unsigned b0, b1;
                memcpy(&b0, &sVt[d_row][k0], sizeof(b0));
                memcpy(&b1, &sVt[d_row][k1], sizeof(b1));
                mma_bf16(o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                         p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
            }
        }
        __syncthreads();
    }

    // Normalize by 1/l and write directly into token-major O[N, 16 * 72 = 1152].
    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const int head_col = head * kVisHeadDim;
    if (q_ok0) {
        __nv_bfloat16* dst0 = O + static_cast<int64_t>(q_row0) * kVisHidden + head_col;
#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            const int col        = db * 8 + 2 * c;
            const __nv_bfloat162 v = __floats2bfloat162_rn(o_acc[db][0] * inv_l0, o_acc[db][1] * inv_l0);
            memcpy(dst0 + col, &v, sizeof(v));
        }
    }
    if (q_ok1) {
        __nv_bfloat16* dst1 = O + static_cast<int64_t>(q_row1) * kVisHidden + head_col;
#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            const int col        = db * 8 + 2 * c;
            const __nv_bfloat162 v = __floats2bfloat162_rn(o_acc[db][2] * inv_l1, o_acc[db][3] * inv_l1);
            memcpy(dst1 + col, &v, sizeof(v));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Pointwise epilogues (bias + residual, bias + GELU tanh/erf, bias add).
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_bias_residual_add_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias, int64_t total, int32_t cols) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int32_t c = static_cast<int32_t>(i % cols);
    const float xb  = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) +
                                                           __bfloat162float(bias[c])));
    residual[i]     = __float2bfloat16_rn(__bfloat162float(residual[i]) + xb);
}

template <bool TanhApprox>
__global__ __launch_bounds__(256) void vision_bias_gelu_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int64_t total, int32_t cols) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int32_t c = static_cast<int32_t>(i % cols);
    const float v   = __bfloat162float(__float2bfloat16_rn(__bfloat162float(x[i]) +
                                                           __bfloat162float(bias[c])));
    float y;
    if constexpr (TanhApprox) {
        // gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner            = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        y                            = 0.5f * v * (1.0f + tanhf(inner));
    } else {
        // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        y                         = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    out[i] = __float2bfloat16_rn(y);
}

__global__ __launch_bounds__(256) void vision_bias_add_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int64_t total, int32_t cols) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int32_t c = static_cast<int32_t>(i % cols);
    out[i]          = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[c]));
}

// ---------------------------------------------------------------------------------------------
// 6. Scatter BF16 vision embeddings [count][2048] into the 4 FP32 residual streams of X.
// ---------------------------------------------------------------------------------------------
constexpr int kEmbedChunks = dims::kHidden / 8;  // 256 x 16-byte chunks per 2048-dim row

__global__ __launch_bounds__(kEmbedChunks) void vision_embed_scatter_kernel(
    const uint4* __restrict__ embeds, const int32_t* __restrict__ chunk_pos, float* __restrict__ X) {
    const int idx   = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(threadIdx.x);
    const int t     = chunk_pos[idx];
    const uint4 packed = embeds[static_cast<int64_t>(idx) * kEmbedChunks + chunk];
    const auto* pairs  = reinterpret_cast<const __nv_bfloat162*>(&packed);
    float4 lo, hi;
    float2 f = __bfloat1622float2(pairs[0]);
    lo.x     = f.x;
    lo.y     = f.y;
    f        = __bfloat1622float2(pairs[1]);
    lo.z     = f.x;
    lo.w     = f.y;
    f        = __bfloat1622float2(pairs[2]);
    hi.x     = f.x;
    hi.y     = f.y;
    f        = __bfloat1622float2(pairs[3]);
    hi.z     = f.x;
    hi.w     = f.y;
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        auto* dst = reinterpret_cast<float4*>(
            X + (static_cast<int64_t>(t) * dims::kStreams + s) * dims::kHidden + chunk * 8);
        dst[0] = lo;
        dst[1] = hi;
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// VisionCublas
// ---------------------------------------------------------------------------------------------
struct VisionCublas::Impl {
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<int32_t, int32_t, int32_t>, cublasLtMatmulAlgo_t> algos;
};

VisionCublas::VisionCublas() : impl_(new Impl) {
    try {
        cublas_check(cublasLtCreate(&impl_->handle), "create");
    } catch (...) {
        delete impl_;
        throw;
    }
}

VisionCublas::~VisionCublas() {
    if (impl_ && impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
}

void VisionCublas::gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                             int32_t m, int32_t n, int32_t k, void* workspace,
                             std::size_t workspace_bytes, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc create");
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    try {
        cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a,
                                                    sizeof(trans_a)),
                     "transa");
        cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b,
                                                    sizeof(trans_b)),
                     "transb");
        cublas_check(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k), "layout a");
        cublas_check(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k), "layout b");
        cublas_check(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, n, m, n), "layout d");

        const auto key = std::make_tuple(m, n, k);
        auto it        = impl_->algos.find(key);
        if (it == impl_->algos.end()) {
            cublasLtMatmulPreference_t pref = nullptr;
            cublas_check(cublasLtMatmulPreferenceCreate(&pref), "pref create");
            const std::uint64_t ws = workspace_bytes;
            cublas_check(cublasLtMatmulPreferenceSetAttribute(
                             pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)),
                         "pref ws");
            const std::uint32_t red_mask =
                CUBLASLT_REDUCTION_SCHEME_MASK & ~CUBLASLT_REDUCTION_SCHEME_INPLACE;
            cublas_check(cublasLtMatmulPreferenceSetAttribute(
                             pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
                             sizeof(red_mask)),
                         "pref reduction");
            cublasLtMatmulHeuristicResult_t res{};
            int found = 0;
            const cublasStatus_t st =
                cublasLtMatmulAlgoGetHeuristic(impl_->handle, op, a, b, d, d, pref, 1, &res, &found);
            cublasLtMatmulPreferenceDestroy(pref);
            cublas_check(st, "heuristic");
            if (found == 0) {
                throw std::runtime_error("vision cuBLASLt: no algorithm for M=" +
                                         std::to_string(m) + " N=" + std::to_string(n) +
                                         " K=" + std::to_string(k));
            }
            it = impl_->algos.emplace(key, res.algo).first;
        }
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        cublas_check(cublasLtMatmul(impl_->handle, op, &alpha, w, a, x, b, &beta, out, d, out, d,
                                    &it->second, workspace, workspace_bytes, stream),
                     "matmul");
    } catch (...) {
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (d) cublasLtMatrixLayoutDestroy(d);
        cublasLtMatmulDescDestroy(op);
        throw;
    }
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(d);
    cublasLtMatmulDescDestroy(op);
}

// ---------------------------------------------------------------------------------------------
// Kernel Launch Wrappers
// ---------------------------------------------------------------------------------------------
void vision_pos_embed_add(__nv_bfloat16* x, const __nv_bfloat16* patch_bias,
                          const __nv_bfloat16* pos_embed, int32_t grid_h, int32_t grid_w,
                          cudaStream_t stream) {
    const int32_t n = grid_h * grid_w;
    if (n <= 0) return;
    vision_pos_embed_add_kernel<<<dim3(static_cast<unsigned>(n)), dim3(256), 0, stream>>>(
        x, patch_bias, pos_embed, grid_h, grid_w);
    CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, int32_t rows,
                      cudaStream_t stream) {
    if (rows <= 0) return;
    vision_layernorm_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream>>>(
        x, weight, bias, out, rows);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_rope_split(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                           __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                           int32_t grid_h, int32_t grid_w, cudaStream_t stream) {
    const int32_t n = grid_h * grid_w;
    if (n <= 0) return;
    vision_qkv_rope_split_kernel<<<dim3(static_cast<unsigned>(n)), dim3(256), 0, stream>>>(
        qkv, qkv_bias, q_out, k_out, v_out, grid_h, grid_w);
    CUDA_CHECK(cudaGetLastError());
}

void vision_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, __nv_bfloat16* out, int32_t n_patches,
                                 cudaStream_t stream) {
    if (n_patches <= 0) return;
    const dim3 grid(static_cast<unsigned>(div_up(n_patches, kFaBr)),
                    static_cast<unsigned>(kVisHeads));
    vision_flash_attention_bf16_kernel<<<grid, dim3(kFaWarps * 32), 0, stream>>>(
        q, k, v, out, n_patches);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_residual_add(__nv_bfloat16* residual, const __nv_bfloat16* x,
                              const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                              cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    vision_bias_residual_add_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256),
                                      0, stream>>>(residual, x, bias, total, cols);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                      int32_t rows, int32_t cols, bool tanh_approx, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (tanh_approx) {
        vision_bias_gelu_kernel<true><<<grid, dim3(256), 0, stream>>>(x, bias, out, total, cols);
    } else {
        vision_bias_gelu_kernel<false><<<grid, dim3(256), 0, stream>>>(x, bias, out, total, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_add(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                     int32_t rows, int32_t cols, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    vision_bias_add_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0,
                             stream>>>(x, bias, out, total, cols);
    CUDA_CHECK(cudaGetLastError());
}

void vision_embed_scatter(const __nv_bfloat16* embeds, const int32_t* chunk_pos, int32_t count,
                          float* X, cudaStream_t stream) {
    if (count <= 0) return;
    vision_embed_scatter_kernel<<<dim3(static_cast<unsigned>(count)), dim3(kEmbedChunks), 0,
                                  stream>>>(reinterpret_cast<const uint4*>(embeds), chunk_pos, X);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
