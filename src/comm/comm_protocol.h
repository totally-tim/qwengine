#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define QWENGINE_COMM_HD __host__ __device__ __forceinline__
#else
#define QWENGINE_COMM_HD constexpr
#endif

namespace qwengine::comm {

// Slot pool geometry:
// - 128 small slots x 1 MiB each (handles T <= 256 tokens at H = 2048 BF16).
// - 2 large slots x 16 MiB each (handles prefill T <= 4096 at H = 2048 BF16, double-buffered).
// Note: Callers must not reuse the exact same slot index on two immediately consecutive ops
// (seq and seq+1). Alternating >= 2 slots guarantees both TX DMA and RX consumption are 100%
// hazard-free without extra barriers.
inline constexpr std::uint32_t kSmallSlots          = 128;
inline constexpr std::size_t kSmallSlotBytes        = 1024ULL * 1024ULL;
inline constexpr std::uint32_t kLargeSlots          = 2;
inline constexpr std::size_t kLargeSlotBytes        = 16ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kTotalSlots          = kSmallSlots + kLargeSlots;

// Lock-free GPU -> CPU proxy command ring. Power-of-two size strictly greater than kTotalSlots.
inline constexpr std::uint32_t kRingSize            = 256;
inline constexpr std::uint32_t kRingMask            = kRingSize - 1;
static_assert((kRingSize & kRingMask) == 0, "kRingSize must be a power of two");
static_assert(kRingSize > kTotalSlots, "kRingSize must exceed kTotalSlots");

inline constexpr std::size_t kPageAlign             = 4096;
inline constexpr std::size_t kCacheLineBytes        = 64;
inline constexpr std::uint32_t kDualRailSplitAlign  = 16;

// Single-CTA fused AllReduce threshold (64 KiB = T <= 16 at H = 2048 BF16).
inline constexpr std::size_t kFusedSingleCtaMaxBytes = 65536;

// RingCmd::flags bits.
inline constexpr std::uint32_t kRingFlagDualRail    = 1u << 0;
inline constexpr std::uint32_t kRingFlagSubStripe   = 1u << 1;

// 64-byte cache-line-aligned GPU -> proxy doorbell command.
// GPU writes slot, bytes, flags, trailer_tag (and byte_offset/trailer_slot when kRingFlagSubStripe
// is set), then fence_system, then release-stores seq.
// Proxy polls ring[expected_seq & kRingMask].seq with acquire semantics and RDMA-writes
// trailer_tag into the peer's SlotTrailer::seq so both ranks verify exact seq + bytes + rail mode.
struct alignas(64) RingCmd {
    std::uint64_t seq;
    std::uint32_t slot;
    std::uint32_t bytes;
    std::uint32_t flags;
    std::uint32_t byte_offset;   // used when (flags & kRingFlagSubStripe) != 0
    std::uint32_t trailer_slot;  // used when (flags & kRingFlagSubStripe) != 0
    std::uint32_t pad0;
    std::uint64_t trailer_tag;   // make_trailer_tag(seq, bytes, use_dual_rail)
    std::uint32_t pad[6];
};
static_assert(sizeof(RingCmd) == 64, "RingCmd must occupy exactly one 64-byte cache line");

// 64-byte cache-line-aligned per-slot RDMA completion trailer written by remote NIC.
// `seq` carries the packed 64-bit trailer_tag (38-bit seq | 1-bit dual_rail | 25-bit bytes).
struct alignas(64) SlotTrailer {
    std::uint64_t seq;
    std::uint64_t pad[7];
};
static_assert(sizeof(SlotTrailer) == 64, "SlotTrailer must occupy exactly one 64-byte cache line");

// Packed 64-bit RDMA trailer tag:
//   bits [63:26] = low 38 bits of monotonic collective seq (~274B ops before wrap)
//   bit  [25]    = 1 if dual-rail split is active for this collective
//   bits [24:0]  = collective payload byte count (up to kLargeSlotBytes = 16 MiB)
// Carried atomically in the existing 8-byte inline RDMA trailer so peer mismatches on payload
// length or rail mode trap immediately instead of silently mixing rows or timing out after 60 s.
inline constexpr std::uint32_t kTrailerBytesBits = 25u;
inline constexpr std::uint32_t kTrailerDualBit   = 25u;
inline constexpr std::uint32_t kTrailerSeqShift  = 26u;
inline constexpr std::uint64_t kTrailerBytesMask = (1ull << kTrailerBytesBits) - 1ull;
inline constexpr std::uint64_t kTrailerDualMask  = 1ull << kTrailerDualBit;
inline constexpr std::uint64_t kTrailerSeqMask   = (1ull << (64u - kTrailerSeqShift)) - 1ull;

QWENGINE_COMM_HD std::uint64_t make_trailer_tag(std::uint64_t seq,
                                                std::uint32_t bytes,
                                                bool use_dual_rail) noexcept {
    return ((seq & kTrailerSeqMask) << kTrailerSeqShift) |
           (use_dual_rail ? kTrailerDualMask : 0ull) |
           (static_cast<std::uint64_t>(bytes) & kTrailerBytesMask);
}

QWENGINE_COMM_HD std::uint64_t trailer_tag_seq(std::uint64_t tag) noexcept {
    return tag >> kTrailerSeqShift;
}

QWENGINE_COMM_HD std::uint32_t trailer_tag_bytes(std::uint64_t tag) noexcept {
    return static_cast<std::uint32_t>(tag & kTrailerBytesMask);
}

QWENGINE_COMM_HD bool trailer_tag_dual_rail(std::uint64_t tag) noexcept {
    return (tag & kTrailerDualMask) != 0ull;
}

// 64-byte cache-line-aligned monotonic device sequence counter.
struct alignas(64) DeviceSeqState {
    std::uint64_t ar_seq;
    std::uint64_t pad[7];
};
static_assert(sizeof(DeviceSeqState) == 64, "DeviceSeqState must occupy one cache line");

// Logit + token ID pair exchanged across TP=2 ranks for distributed sampling/argmax.
// Binary- and alignment-compatible with kernels::LocalTopKEntry.
struct alignas(8) TopKPair {
    float logit;
    std::int32_t token_id;
};
static_assert(sizeof(TopKPair) == 8, "TopKPair must be tightly packed 8 bytes");
static_assert(alignof(TopKPair) == 8, "TopKPair must be 8-byte aligned for uint64_t copies");
static_assert(offsetof(TopKPair, logit) == 0, "TopKPair::logit at offset 0");
static_assert(offsetof(TopKPair, token_id) == 4, "TopKPair::token_id at offset 4");

QWENGINE_COMM_HD std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

QWENGINE_COMM_HD std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

QWENGINE_COMM_HD std::uint32_t ring_index(std::uint64_t seq) noexcept {
    return static_cast<std::uint32_t>(seq & static_cast<std::uint64_t>(kRingMask));
}

QWENGINE_COMM_HD bool is_valid_slot(std::uint32_t slot) noexcept {
    return slot < kTotalSlots;
}

QWENGINE_COMM_HD std::size_t slot_capacity(std::uint32_t slot) noexcept {
    return slot < kSmallSlots ? kSmallSlotBytes : kLargeSlotBytes;
}

inline std::size_t collective_bytes(std::size_t count, std::size_t element_size) {
    if (element_size && count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::length_error("collective payload size overflow");
    }
    return count * element_size;
}

struct DualRailSplit {
    std::uint32_t rail_a_bytes;
    std::uint32_t rail_b_offset;
    std::uint32_t rail_b_bytes;
    bool use_dual_rail;
};

// Computes exact byte split across Rail A and Rail B. Both GPU kernel and CPU proxy call this
// identical function so they always agree on whether Rail B is active and where its half begins.
QWENGINE_COMM_HD DualRailSplit compute_dual_rail_split(std::uint32_t bytes,
                                                       std::uint32_t threshold_bytes,
                                                       bool dual_rail_active) noexcept {
    if (!dual_rail_active || bytes <= threshold_bytes) {
        return DualRailSplit{bytes, bytes, 0u, false};
    }
    const std::uint32_t half = align_up_u32(bytes / 2u, kDualRailSplitAlign);
    if (half == 0u || half >= bytes) {
        return DualRailSplit{bytes, bytes, 0u, false};
    }
    return DualRailSplit{half, half, bytes - half, true};
}

// Single contiguous page-aligned slab layout registered once with CUDA and both RDMA MRs.
struct SlabLayout {
    std::size_t tx_small_offset  = 0;
    std::size_t rx_small_offset  = 0;
    std::size_t tx_large_offset  = 0;
    std::size_t rx_large_offset  = 0;
    std::size_t ring_offset      = 0;
    std::size_t trailer_a_offset = 0;
    std::size_t trailer_b_offset = 0;
    std::size_t seq_state_offset = 0;
    std::size_t total_bytes      = 0;

    QWENGINE_COMM_HD std::size_t tx_offset(std::uint32_t slot) const noexcept {
        return slot < kSmallSlots
                   ? tx_small_offset + static_cast<std::size_t>(slot) * kSmallSlotBytes
                   : tx_large_offset +
                         static_cast<std::size_t>(slot - kSmallSlots) * kLargeSlotBytes;
    }

    QWENGINE_COMM_HD std::size_t rx_offset(std::uint32_t slot) const noexcept {
        return slot < kSmallSlots
                   ? rx_small_offset + static_cast<std::size_t>(slot) * kSmallSlotBytes
                   : rx_large_offset +
                         static_cast<std::size_t>(slot - kSmallSlots) * kLargeSlotBytes;
    }

    QWENGINE_COMM_HD std::size_t trailer_a_offset_for(std::uint32_t slot) const noexcept {
        return trailer_a_offset + static_cast<std::size_t>(slot) * sizeof(SlotTrailer);
    }

    QWENGINE_COMM_HD std::size_t trailer_b_offset_for(std::uint32_t slot) const noexcept {
        return trailer_b_offset + static_cast<std::size_t>(slot) * sizeof(SlotTrailer);
    }
};

QWENGINE_COMM_HD SlabLayout make_slab_layout() noexcept {
    SlabLayout l{};
    std::size_t off = 0;

    l.tx_small_offset = off;
    off += static_cast<std::size_t>(kSmallSlots) * kSmallSlotBytes;

    l.rx_small_offset = off;
    off += static_cast<std::size_t>(kSmallSlots) * kSmallSlotBytes;

    l.tx_large_offset = off;
    off += static_cast<std::size_t>(kLargeSlots) * kLargeSlotBytes;

    l.rx_large_offset = off;
    off += static_cast<std::size_t>(kLargeSlots) * kLargeSlotBytes;

    l.ring_offset = align_up(off, kPageAlign);
    off           = l.ring_offset + static_cast<std::size_t>(kRingSize) * sizeof(RingCmd);

    l.trailer_a_offset = align_up(off, kPageAlign);
    off                = l.trailer_a_offset + static_cast<std::size_t>(kTotalSlots) * sizeof(SlotTrailer);

    l.trailer_b_offset = align_up(off, kPageAlign);
    off                = l.trailer_b_offset + static_cast<std::size_t>(kTotalSlots) * sizeof(SlotTrailer);

    l.seq_state_offset = align_up(off, kPageAlign);
    off                = l.seq_state_offset + sizeof(DeviceSeqState);

    l.total_bytes = align_up(off, kPageAlign);
    return l;
}

// Total-order comparison for TopKPair matching kernels/common/score_id_order.cuh:
// higher logit wins; exact ties break by lower token_id.
QWENGINE_COMM_HD bool topk_pair_greater(const TopKPair& a, const TopKPair& b) noexcept {
    if (a.logit != b.logit) { return a.logit > b.logit; }
    return a.token_id < b.token_id;
}

// Host CPU reference oracle: merges rank-local and peer Top-K candidates into the global Top-K.
inline std::vector<TopKPair> merge_topk_pairs_cpu(const TopKPair* local_topk,
                                                  const TopKPair* peer_topk,
                                                  int k) {
    std::vector<TopKPair> merged;
    if (k <= 0) { return merged; }
    merged.reserve(static_cast<std::size_t>(k) * 2u);
    for (int i = 0; i < k; ++i) { merged.push_back(local_topk[i]); }
    for (int i = 0; i < k; ++i) { merged.push_back(peer_topk[i]); }
    std::sort(merged.begin(), merged.end(), topk_pair_greater);
    merged.resize(static_cast<std::size_t>(k));
    return merged;
}

} // namespace qwengine::comm
