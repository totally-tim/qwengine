#include "model/batch_step_runner.h"

#include "comm/allreduce_kernels.cuh"
#include "comm/rdma_transport.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <spdlog/spdlog.h>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr std::array<int32_t, 9> kDefaultBatchBuckets{1, 2, 4, 6, 8, 12, 16, 24, 32};
constexpr std::uint32_t kTp2DigestMagic = 0x54503244u;  // "TP2D"

std::uint64_t fnv1a64_bytes(const void* data, std::size_t bytes,
                            std::uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::uint64_t fnv1a64_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t s) {
    if (dev_ptr == nullptr || bytes == 0) return 0ull;
    static thread_local std::vector<std::uint8_t> tmp;
    tmp.resize(bytes);
    CUDA_CHECK(cudaMemcpyAsync(tmp.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return fnv1a64_bytes(tmp.data(), bytes);
}

struct Tp2GroupHeader {
    std::uint8_t use_tree       = 0;
    std::uint8_t pad[3]{};
    std::int32_t primary_T      = 1;
    std::uint32_t count         = 0;
    std::uint32_t soft_dists    = 0;
};
static_assert(sizeof(Tp2GroupHeader) == 16);

struct Tp2TreeDecision {
    std::int32_t M_bucket       = 0;
    std::uint8_t used_pure_lk   = 0;
    std::uint8_t dist_count     = 0;
    std::uint8_t pad[2]{};
    k::SpecTreeDesc tree{};
};

struct Tp2BucketDigest {
    std::uint32_t magic        = kTp2DigestMagic;
    std::uint32_t pad0         = 0;
    std::uint64_t step_seq     = 0;
    std::int32_t B_actual      = 0;
    std::int32_t B_bucket      = 0;
    std::int32_t T_bucket      = 0;
    std::int32_t dflash_mode   = 0;
    std::uint64_t h_in_tokens  = 0;
    std::uint64_t h_in_supp    = 0;
    std::uint64_t h_slot_conf  = 0;
    std::uint64_t h_ple_hist   = 0;
    std::uint64_t h_verify_X   = 0;
    std::uint64_t h_verify_mix = 0;
    std::uint64_t h_licensed   = 0;
    std::uint64_t h_tail_draft = 0;
    std::uint64_t h_tail_conf  = 0;
    std::uint64_t h_tail_dists = 0;
};

struct alignas(16) DraftInitScratch {
    int32_t anchor;
    int32_t pos0;
    uint32_t seq;
    int32_t active_slot;
    int32_t supp_count;
    int32_t pad0[3];
    k::SamplingConfig cfg;
    int32_t drafts[k::kDflashDraftSlots];
    float draft_conf[k::kDflashDraftSlots];
    float draft_conf_expected[k::kDflashDraftSlots];
    int32_t pad1;
    int32_t supp_ids[k::kDflashMaxSupplement];
};

struct alignas(16) BatchDraftInitScratch {
    int32_t active_slots[kMaxBatchSeqs];
    int32_t anchor[kMaxBatchSeqs];
    int32_t pos0[kMaxBatchSeqs];
    int32_t enable_dflash[kMaxBatchSeqs];
    uint32_t seq[kMaxBatchSeqs];
    int32_t supp_ids[k::kDflashMaxSupplement];
    int32_t supp_count;
    int32_t supp_pad[3];
    k::SamplingConfig cfgs[kMaxBatchSeqs];
    int32_t drafts[kMaxBatchSeqs * k::kDflashDraftSlots];
    float draft_conf[kMaxBatchSeqs * k::kDflashDraftSlots];
    float draft_conf_expected[kMaxBatchSeqs * k::kDflashDraftSlots];
};

struct BatchDevLayout {
    std::size_t in, out, seq_cfgs, row_cfgs, block_tables, batch_dists, slot_dists, counts,
        draft_init, draft_init_batch, tree_in, tree_out, tmp_tree_dists, slot_tree_dists, total;
};

BatchDevLayout build_dev_layout(int32_t max_running, int32_t max_pages_per_seq) {
    BatchDevLayout l{};
    std::size_t off = 0;
    l.in           = off; off = align_up(off + sizeof(BatchStepInDev));
    l.out          = off; off = align_up(off + sizeof(BatchStepOutDev));
    l.seq_cfgs     = off; off = align_up(off + sizeof(k::SamplingConfig) * kMaxBatchSeqs);
    l.row_cfgs     = off; off = align_up(off + sizeof(k::SamplingConfig) * kMaxBatchTokens);
    l.block_tables = off;
    off = align_up(off + sizeof(int32_t) * std::size_t(kMaxBatchSeqs) *
                             std::size_t(std::max<int32_t>(1, max_pages_per_seq)));
    l.batch_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * kMaxBatchSeqs * k::kDflashDraftSlots);
    l.slot_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_running) * kStepMaxTokens);
    l.counts = off;
    off = align_up(off + sizeof(int32_t) * std::size_t(max_running) * dims::kVocab);
    l.draft_init = off;
    off = align_up(off + sizeof(DraftInitScratch));
    l.draft_init_batch = off;
    off = align_up(off + sizeof(BatchDraftInitScratch));
    l.tree_in = off;
    off = align_up(off + sizeof(TreeStepInDev));
    l.tree_out = off;
    off = align_up(off + sizeof(TreeStepOutDev));
    l.tmp_tree_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * k::kSpecTreeMaxNodes);
    l.slot_tree_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_running) *
                             k::kSpecTreeMaxNodes);
    l.total = off;
    return l;
}

bool has_penalties(const k::SamplingConfig& cfg) noexcept {
    return cfg.repetition_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
}

int32_t cd_mode_for(const ResolvedLoopParameters& p) noexcept {
    if (p.depth < 2 || p.cd_omega == 0.0f) return 0;
    return (p.cd_ref_first || p.depth == 2) ? 1 : 2;
}

ResolvedLoopParameters resolve_entry_loop(const ModelRuntime& rt,
                                          const ResolvedLoopParameters& p) {
    if (p.depth <= 0) return rt.default_loop_params();
    const ResolvedLoopParameters n = p.normalized();
    const int32_t max_p            = rt.has_loop() ? rt.loop_weights().num_passes() : 1;
    if (n.depth > max_p) {
        throw std::invalid_argument("BatchStepRunner: entry loop_depth exceeds loaded adapter");
    }
    return n;
}

std::vector<BatchSpecRule> parse_batch_spec_rules(const char* env) {
    std::vector<BatchSpecRule> out;
    if (env == nullptr || env[0] == '\0') return out;
    std::string_view sv(env);
    if (sv == "0" || sv == "off" || sv == "none") return out;
    while (!sv.empty()) {
        const std::size_t comma = sv.find(',');
        const std::string_view tok =
            (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
        const std::size_t colon = tok.find(':');
        if (colon != std::string_view::npos && colon > 0 && colon + 1 < tok.size()) {
            const int32_t max_b = std::atoi(std::string(tok.substr(0, colon)).c_str());
            const std::string rest(tok.substr(colon + 1));
            char* p1         = nullptr;
            const double tau = std::strtod(rest.c_str(), &p1);
            int32_t kmin     = 2;
            int32_t kmax     = k::kDflashDraftSlots;
            if (p1 != nullptr && *p1 == '/') {
                char* p2 = nullptr;
                kmin     = static_cast<int32_t>(std::strtol(p1 + 1, &p2, 10));
                if (p2 != nullptr && *p2 == '/') {
                    kmax = static_cast<int32_t>(std::strtol(p2 + 1, nullptr, 10));
                }
            }
            if (max_b >= 2) {
                kmax = std::clamp<int32_t>(kmax, 1, k::kDflashDraftSlots);
                kmin = std::clamp<int32_t>(kmin, 1, kmax);
                out.push_back(BatchSpecRule{max_b, tau, kmin, kmax});
            }
        }
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
    }
    std::sort(out.begin(), out.end(),
              [](const BatchSpecRule& a, const BatchSpecRule& b) { return a.max_b < b.max_b; });
    return out;
}

}  // namespace

BatchStepRunner::BatchStepRunner(ModelRuntime& rt, bool use_graphs)
    : rt_(rt),
      use_graphs_(use_graphs),
      max_running_(rt.state().max_running()),
      eos_token_(rt.config().eos_token_ids.empty() ? dims::kEosToken
                                                   : rt.config().eos_token_ids.front()) {
    if (max_running_ < 1 || max_running_ > kMaxBatchSeqs) {
        throw std::invalid_argument("BatchStepRunner: state max_running must be in [1, 32]");
    }
    {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            bg_fold_ctas_b1_ = std::max(8, sms / 4);
        }
        if (const char* env = std::getenv("QWENGINE_BG_FOLD_CTAS_B1"); env && env[0]) {
            bg_fold_ctas_b1_ = std::max(0, std::atoi(env));
        }
        if (const char* env = std::getenv("QWENGINE_BG_FOLD_CTAS_BATCH"); env && env[0]) {
            bg_fold_ctas_batch_ = std::max(0, std::atoi(env));
        }
        if (const char* env = std::getenv("QWENGINE_DFLASH_PRUNE_SLOTS"); env && env[0]) {
            prune_dflash_slots_ = (env[0] != '0');
        }
        if (const char* env = std::getenv("QWENGINE_STEP_PIPELINE"); env && env[0]) {
            step_pipeline_enabled_ = (env[0] != '0');
        }
    }

    CUDA_CHECK(cudaEventCreateWithFlags(&verify_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&tail_done_, cudaEventDisableTiming));

    const BatchDevLayout l = build_dev_layout(max_running_, rt_.state().max_pages_per_seq());
    dev_                   = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b                 = static_cast<unsigned char*>(dev_.p);
    in_dev_                 = reinterpret_cast<BatchStepInDev*>(b + l.in);
    out_dev_                = reinterpret_cast<BatchStepOutDev*>(b + l.out);
    seq_cfgs_dev_           = reinterpret_cast<k::SamplingConfig*>(b + l.seq_cfgs);
    row_cfgs_dev_           = reinterpret_cast<k::SamplingConfig*>(b + l.row_cfgs);
    batch_block_tables_dev_ = reinterpret_cast<int32_t*>(b + l.block_tables);
    batch_draft_dists_dev_  = reinterpret_cast<k::DraftDistribution*>(b + l.batch_dists);
    slot_draft_dists_dev_   = reinterpret_cast<k::DraftDistribution*>(b + l.slot_dists);
    slot_token_counts_dev_  = reinterpret_cast<int32_t*>(b + l.counts);
    draft_init_dev_         = b + l.draft_init;
    draft_init_batch_dev_   = b + l.draft_init_batch;
    tree_in_dev_            = reinterpret_cast<TreeStepInDev*>(b + l.tree_in);
    tree_out_dev_           = reinterpret_cast<TreeStepOutDev*>(b + l.tree_out);
    tmp_tree_dists_dev_     = reinterpret_cast<k::DraftDistribution*>(b + l.tmp_tree_dists);
    slot_tree_dists_dev_    = reinterpret_cast<k::DraftDistribution*>(b + l.slot_tree_dists);

    const std::size_t host_in_off       = 0;
    const std::size_t host_out_off      = align_up(sizeof(BatchStepInDev));
    const std::size_t host_tree_in_off  = host_out_off + align_up(sizeof(BatchStepOutDev));
    const std::size_t host_tree_out_off = host_tree_in_off + align_up(sizeof(TreeStepInDev));
    const std::size_t host_total        = host_tree_out_off + sizeof(TreeStepOutDev);
    host_                               = MappedHostBuffer(host_total);
    auto* hb                            = static_cast<unsigned char*>(host_.data());
    auto* db                            = static_cast<unsigned char*>(host_.device_ptr());
    in_host_                            = reinterpret_cast<BatchStepInDev*>(hb + host_in_off);
    out_host_                           = reinterpret_cast<BatchStepOutDev*>(hb + host_out_off);
    in_mapped_                          = reinterpret_cast<const BatchStepInDev*>(db + host_in_off);
    out_mapped_                         = reinterpret_cast<BatchStepOutDev*>(db + host_out_off);
    tree_in_host_                       = reinterpret_cast<TreeStepInDev*>(hb + host_tree_in_off);
    tree_out_host_                      = reinterpret_cast<TreeStepOutDev*>(hb + host_tree_out_off);
    tree_in_mapped_                     = reinterpret_cast<const TreeStepInDev*>(db + host_tree_in_off);
    tree_out_mapped_                    = reinterpret_cast<TreeStepOutDev*>(db + host_tree_out_off);

    local_mask_words_ = (static_cast<std::size_t>(dims::kVocab / rt_.tp_size()) + 31u) / 32u;
    const std::size_t mask_pool_bytes =
        static_cast<std::size_t>(kMaxBatchTokens) * local_mask_words_ * sizeof(uint32_t);
    logit_masks_dev_   = DeviceBuffer(mask_pool_bytes);
    logit_masks_stage_ = std::make_unique<PinnedHostBuffer>(mask_pool_bytes);
    logit_masks_dev_.fill(0xFF);
    if (rt_.tp_size() > 1) {
        const std::size_t max_synced_dists =
            std::max<std::size_t>(static_cast<std::size_t>(kMaxBatchSeqs) * k::kDflashDraftSlots,
                                  static_cast<std::size_t>(k::kSpecTreeMaxNodes));
        tp2_dists_stage_ =
            std::make_unique<PinnedHostBuffer>(max_synced_dists * sizeof(k::DraftDistribution));
    }

    slot_drafts_.assign(std::size_t(max_running_), {});
    slot_draft_conf_.assign(std::size_t(max_running_), {});
    slot_draft_expected_.assign(std::size_t(max_running_), {});
    for (int32_t s = 0; s < max_running_; ++s) {
        slot_draft_conf_[std::size_t(s)].fill(1.0f);
        slot_draft_expected_[std::size_t(s)].fill(1.0f);
    }
    slot_draft_count_.assign(std::size_t(max_running_), 0);
    slot_tree_.assign(std::size_t(max_running_), {});
    slot_has_tree_.assign(std::size_t(max_running_), false);
    slot_counts_dirty_.assign(std::size_t(max_running_), false);
    slot_ple_history_.assign(std::size_t(max_running_), io::NgramHistory::start(eos_token_));

    // Per-slot & checkpoint-mirrored 512-token DFlash2 prompt supplement (works on TP=1 & TP=2).
    supp_enabled_ = rt_.has_dflash() && !rt_.dflash_in_draft_vocab().empty() &&
                    (rt_.weights().full_lm_head().codes != nullptr);
    if (const char* env = std::getenv("QWENGINE_DFLASH_SUPP"); env && env[0]) {
        if (env[0] == '0') supp_enabled_ = false;
    }
    if (supp_enabled_) {
        slot_supp_.assign(std::size_t(max_running_), {});
        slot_supp_stamp_.assign(std::size_t(max_running_), std::vector<uint32_t>(dims::kVocab, 0u));
        slot_supp_epoch_.assign(std::size_t(max_running_), 1u);
        const int32_t ckpts = std::max<int32_t>(0, rt_.state().gdn_ckpt_slots());
        ckpt_supp_.assign(std::size_t(ckpts), {});
        union_supp_stamp_.assign(dims::kVocab, 0u);
        union_supp_epoch_ = 1u;
    }

    // Dynamic lossless speculative tree verification (QWENGINE_SPEC_TREE=0|auto|1):
    // Default `auto` on TP>1 + DFlash2: uses Adaptive Sequoia Tree (M in [3..8]) on greedy/low-temp
    // decoding (temp <= 0.35) and high-confidence PromptLookup matches (when B=1 and no conflicting
    // constraints), while keeping the calibrated SPEC_CONF linear/batch path otherwise.
    if (rt_.has_dflash()) {
        if (rt_.options().tp_size > 1) {
            spec_tree_mode_ = k::SpecTreeMode::Auto;
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE"); env != nullptr && env[0] != '\0') {
            const std::string_view sv(env);
            if (sv == "0" || sv == "off" || sv == "false") {
                spec_tree_mode_ = k::SpecTreeMode::Off;
            } else if (sv == "auto") {
                spec_tree_mode_ = k::SpecTreeMode::Auto;
            } else {
                spec_tree_mode_ = k::SpecTreeMode::All;
            }
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_LINEAR"); env && env[0]) {
            spec_tree_force_linear_ = (env[0] != '0');
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_MAX_M"); env && env[0]) {
            spec_tree_max_m_ =
                std::clamp<int32_t>(std::atoi(env), 3, k::kSpecTreeMaxNodes);
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_MIN_M"); env && env[0]) {
            spec_tree_min_m_ =
                std::clamp<int32_t>(std::atoi(env), 3, spec_tree_max_m_);
        }
        if (spec_tree_min_m_ > spec_tree_max_m_) spec_tree_min_m_ = spec_tree_max_m_;
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_TEMP"); env && env[0]) {
            spec_tree_greedy_temp_ = std::max(0.05f, std::strtof(env, nullptr));
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_SHAPE"); env && env[0]) {
            char* end         = nullptr;
            const float sc    = std::strtof(env, &end);
            const float cut   = (end && *end == '/') ? std::strtof(end + 1, nullptr) : 1.0f;
            if (sc >= 0.0f) spec_tree_sampled_scale_ = sc;
            if (cut > 0.0f) spec_tree_sampled_cut_ = cut;
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_LAT_SLOPE"); env && env[0]) {
            spec_tree_lat_slope_ = std::clamp(std::strtof(env, nullptr), 0.1f, 2.5f);
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_PL_MIN_P"); env && env[0]) {
            spec_tree_pl_min_prob_ = std::clamp(std::strtof(env, nullptr), 0.0f, 1.1f);
        }
        if (spec_tree_enabled()) {
            const char* mode_str = (spec_tree_mode_ == k::SpecTreeMode::Auto) ? "auto" : "all";
            spdlog::info(
                "BatchStepRunner B=1 spec tree ({}): M=[{}, {}], greedy_T={:.2f}, "
                "shape={:.2f}/{:.2f}, lat_slope={:.2f}, pl_min_p={:.2f}, linear={}",
                mode_str, spec_tree_min_m_, spec_tree_max_m_, spec_tree_greedy_temp_,
                spec_tree_sampled_scale_, spec_tree_sampled_cut_, spec_tree_lat_slope_,
                spec_tree_pl_min_prob_, spec_tree_force_linear_ ? 1 : 0);
        }
    }

    // Causal confidence-based verify width (lossless under Leviathan speculative sampling:
    // verifies draft j while batch-mean(prod_{i<j} q_i(d_i) * sum_x q_j(x)^2) >= tau).
    // Calibrated from measured TP=2 GB10 live L(B,T) slopes: B>=2 stays <= kmax=3 (kBlk=4, single
    // SWA q_half); B<=8 trims moderate-confidence steps to T=3 (M=24 moe_decode); B<=32 trims
    // low-confidence steps to T=2..3.
    if (rt_.options().tp_size > 1 && rt_.has_dflash()) {
        spec_rule_b1_ = BatchSpecRule{1, 0.20, 2, k::kDflashDraftSlots};
        batch_spec_rules_ = {
            BatchSpecRule{2, 0.28, 2, 3},
            BatchSpecRule{4, 0.32, 2, 3},
            BatchSpecRule{8, 0.45, 1, 3},
            BatchSpecRule{32, 0.35, 1, 3},
        };
    }
    if (const char* env = std::getenv("QWENGINE_SPEC_CONF"); env != nullptr && env[0] != '\0') {
        char* end        = nullptr;
        const double tau = std::strtod(env, &end);
        int32_t kmin     = 2;
        int32_t kmax     = k::kDflashDraftSlots;
        if (end != nullptr && *end == '/') {
            char* end2 = nullptr;
            kmin       = static_cast<int32_t>(std::strtol(end + 1, &end2, 10));
            if (end2 != nullptr && *end2 == '/') {
                kmax = static_cast<int32_t>(std::strtol(end2 + 1, nullptr, 10));
            }
        }
        if (tau > 0.0) {
            kmax          = std::clamp<int32_t>(kmax, 1, k::kDflashDraftSlots);
            kmin          = std::clamp<int32_t>(kmin, 1, kmax);
            spec_rule_b1_ = BatchSpecRule{1, tau, kmin, kmax};
        } else {
            spec_rule_b1_.tau = 0.0;
        }
    }
    if (const char* env = std::getenv("QWENGINE_BATCH_SPEC_CONF"); env != nullptr && env[0] != '\0') {
        batch_spec_rules_ = parse_batch_spec_rules(env);
    }

    {
        std::ostringstream oss;
        if (spec_rule_b1_.tau > 0.0) {
            oss << "B=1:" << spec_rule_b1_.tau << "/" << spec_rule_b1_.kmin << "/"
                << spec_rule_b1_.kmax;
        } else {
            oss << "B=1:off";
        }
        for (const auto& r : batch_spec_rules_) {
            oss << ",B<=" << r.max_b << ":" << r.tau << "/" << r.kmin << "/" << r.kmax;
        }
        spdlog::info("BatchStepRunner: spec_conf=[{}], dflash_supp={}, step_pipeline={}",
                     oss.str(), supp_enabled_ ? "on(512)" : "off",
                     step_pipeline_enabled_ ? "on" : "off");
    }
}

BatchStepRunner::~BatchStepRunner() {
    if (pending_tail_.active && tail_done_ != nullptr) {
        cudaEventSynchronize(tail_done_);
        pending_tail_.active = false;
    }
    if (verify_done_ != nullptr) {
        cudaEventDestroy(verify_done_);
        verify_done_ = nullptr;
    }
    if (tail_done_ != nullptr) {
        cudaEventDestroy(tail_done_);
        tail_done_ = nullptr;
    }
}

std::span<const int32_t> BatchStepRunner::peek_slot_drafts(int32_t active_slot) const noexcept {
    if (active_slot < 0 || active_slot >= max_running_) return {};
    const int32_t n = slot_draft_count_[std::size_t(active_slot)];
    if (n <= 0) return {};
    return {slot_drafts_[std::size_t(active_slot)].data(), static_cast<std::size_t>(n)};
}

int32_t BatchStepRunner::select_batch_bucket(int32_t actual_b) const {
    for (const int32_t b : kDefaultBatchBuckets) {
        if (b >= actual_b && b <= max_running_) return b;
    }
    return max_running_;
}

const BatchSpecRule* BatchStepRunner::spec_rule_for(int32_t B_bucket) const noexcept {
    if (B_bucket <= 1) {
        return spec_rule_b1_.tau > 0.0 ? &spec_rule_b1_ : nullptr;
    }
    for (const auto& r : batch_spec_rules_) {
        if (B_bucket <= r.max_b) {
            return r.tau > 0.0 ? &r : nullptr;
        }
    }
    return nullptr;
}

int32_t BatchStepRunner::draft_slots_for(int32_t B_bucket, int32_t T_bucket) const noexcept {
    if (B_bucket <= 1) {
        return spec_rule_b1_.tau > 0.0 ? spec_rule_b1_.kmax : k::kDflashDraftSlots;
    }
    if (const BatchSpecRule* rule = spec_rule_for(B_bucket)) {
        return std::clamp<int32_t>(rule->kmax, 1, k::kDflashDraftSlots);
    }
    if (!prune_dflash_slots_ || T_bucket >= 8 || T_bucket <= 1) {
        return k::kDflashDraftSlots;
    }
    return std::clamp<int32_t>(std::max<int32_t>(3, T_bucket - 1), 1, k::kDflashDraftSlots);
}

void BatchStepRunner::clear_slot_supplement(int32_t active_slot) {
    if (!supp_enabled_ || active_slot < 0 || active_slot >= max_running_) return;
    const std::size_t si = static_cast<std::size_t>(active_slot);
    if (++slot_supp_epoch_[si] == 0u) {
        std::fill(slot_supp_stamp_[si].begin(), slot_supp_stamp_[si].end(), 0u);
        slot_supp_epoch_[si] = 1u;
    }
    slot_supp_[si].count     = 0;
    slot_supp_[si].write_pos = 0;
}

void BatchStepRunner::note_slot_tokens(int32_t active_slot, std::span<const int32_t> tokens) {
    if (!supp_enabled_ || tokens.empty() || active_slot < 0 || active_slot >= max_running_) return;
    const auto& in_vocab = rt_.dflash_in_draft_vocab();
    const std::size_t si = static_cast<std::size_t>(active_slot);
    SlotSupplement& s    = slot_supp_[si];
    auto& stamp          = slot_supp_stamp_[si];
    const uint32_t ep    = slot_supp_epoch_[si];
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (in_vocab[static_cast<std::size_t>(tok)]) continue;
        if (stamp[static_cast<std::size_t>(tok)] == ep) continue;
        if (s.count < k::kDflashMaxSupplement) {
            s.ids[static_cast<std::size_t>(s.write_pos)] = tok;
            s.write_pos = (s.write_pos + 1) & (k::kDflashMaxSupplement - 1);
            ++s.count;
        } else {
            const int32_t old_tok = s.ids[static_cast<std::size_t>(s.write_pos)];
            stamp[static_cast<std::size_t>(old_tok)]     = 0u;
            s.ids[static_cast<std::size_t>(s.write_pos)] = tok;
            s.write_pos = (s.write_pos + 1) & (k::kDflashMaxSupplement - 1);
        }
        stamp[static_cast<std::size_t>(tok)] = ep;
    }
}

void BatchStepRunner::save_slot_supplement(int32_t active_slot, int32_t ckpt_slot) {
    if (!supp_enabled_ || active_slot < 0 || active_slot >= max_running_) return;
    if (ckpt_slot < 0 || static_cast<std::size_t>(ckpt_slot) >= ckpt_supp_.size()) return;
    ckpt_supp_[static_cast<std::size_t>(ckpt_slot)] = slot_supp_[static_cast<std::size_t>(active_slot)];
}

void BatchStepRunner::restore_slot_supplement(int32_t ckpt_slot, int32_t active_slot) {
    if (!supp_enabled_ || active_slot < 0 || active_slot >= max_running_) return;
    if (ckpt_slot < 0 || static_cast<std::size_t>(ckpt_slot) >= ckpt_supp_.size()) return;
    const std::size_t si = static_cast<std::size_t>(active_slot);
    if (++slot_supp_epoch_[si] == 0u) {
        std::fill(slot_supp_stamp_[si].begin(), slot_supp_stamp_[si].end(), 0u);
        slot_supp_epoch_[si] = 1u;
    }
    slot_supp_[si]       = ckpt_supp_[static_cast<std::size_t>(ckpt_slot)];
    auto& stamp          = slot_supp_stamp_[si];
    const uint32_t ep    = slot_supp_epoch_[si];
    const int32_t count  = std::clamp<int32_t>(slot_supp_[si].count, 0, k::kDflashMaxSupplement);
    slot_supp_[si].count = count;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t tok = slot_supp_[si].ids[static_cast<std::size_t>(i)];
        if (tok >= 0 && tok < dims::kVocab) {
            stamp[static_cast<std::size_t>(tok)] = ep;
        }
    }
}

int32_t BatchStepRunner::fill_batch_supplement(std::span<const int32_t> active_slots,
                                               int32_t* out_ids) {
    if (!supp_enabled_ || active_slots.empty()) return 0;
    if (active_slots.size() == 1u) {
        const int32_t slot = active_slots[0];
        if (slot < 0 || slot >= max_running_) return 0;
        const SlotSupplement& s = slot_supp_[static_cast<std::size_t>(slot)];
        if (s.count > 0) {
            std::memcpy(out_ids, s.ids.data(), sizeof(int32_t) * static_cast<std::size_t>(s.count));
        }
        return s.count;
    }
    if (++union_supp_epoch_ == 0u) {
        std::fill(union_supp_stamp_.begin(), union_supp_stamp_.end(), 0u);
        union_supp_epoch_ = 1u;
    }
    const uint32_t ep = union_supp_epoch_;
    int32_t max_cnt   = 0;
    for (const int32_t slot : active_slots) {
        if (slot >= 0 && slot < max_running_) {
            max_cnt = std::max(max_cnt, slot_supp_[static_cast<std::size_t>(slot)].count);
        }
    }
    int32_t n_out = 0;
    constexpr int32_t kMask = k::kDflashMaxSupplement - 1;
    // Newest-first round-robin union across active slots so every slot contributes its freshest
    // domain tokens up to the 512-token supplement cap (deterministic across Rank 0 & Rank 1).
    for (int32_t age = 0; age < max_cnt && n_out < k::kDflashMaxSupplement; ++age) {
        for (const int32_t slot : active_slots) {
            if (slot < 0 || slot >= max_running_) continue;
            slot_has_tree_[std::size_t(slot)] = false;
            const SlotSupplement& s = slot_supp_[static_cast<std::size_t>(slot)];
            if (age >= s.count) continue;
            const int32_t idx = (s.write_pos - 1 - age) & kMask;
            const int32_t tok = s.ids[static_cast<std::size_t>(idx)];
            if (union_supp_stamp_[static_cast<std::size_t>(tok)] != ep) {
                union_supp_stamp_[static_cast<std::size_t>(tok)] = ep;
                out_ids[n_out++]                                 = tok;
                if (n_out == k::kDflashMaxSupplement) break;
            }
        }
    }
    return n_out;
}

void BatchStepRunner::finish_pending_tail() {
    if (!pending_tail_.active) return;
    CUDA_CHECK(cudaEventSynchronize(tail_done_));
    if (pending_tail_.has_dflash) {
        for (int32_t b = 0; b < pending_tail_.B_actual; ++b) {
            const int32_t slot = pending_tail_.slots[static_cast<std::size_t>(b)];
            if (slot < 0 || slot >= max_running_) continue;
            slot_has_tree_[std::size_t(slot)] = false;
            if (pending_tail_.enable_dflash[static_cast<std::size_t>(b)] != 0u) {
                const std::size_t off = static_cast<std::size_t>(b) * k::kDflashDraftSlots;
                std::memcpy(slot_drafts_[static_cast<std::size_t>(slot)].data(),
                            out_host_->next_drafts + off,
                            sizeof(int32_t) * k::kDflashDraftSlots);
                std::memcpy(slot_draft_conf_[static_cast<std::size_t>(slot)].data(),
                            out_host_->draft_conf + off,
                            sizeof(float) * k::kDflashDraftSlots);
                std::memcpy(slot_draft_expected_[static_cast<std::size_t>(slot)].data(),
                            out_host_->draft_conf_expected + off,
                            sizeof(float) * k::kDflashDraftSlots);
                slot_draft_count_[static_cast<std::size_t>(slot)] = pending_tail_.d_slots;
            } else {
                slot_draft_conf_[static_cast<std::size_t>(slot)].fill(1.0f);
                slot_draft_expected_[static_cast<std::size_t>(slot)].fill(1.0f);
                slot_draft_count_[static_cast<std::size_t>(slot)] = 0;
            }
        }
    }
    pending_tail_.active = false;
}

void BatchStepRunner::reset_slot(int32_t active_slot, const io::NgramHistory& history,
                                 cudaStream_t s) {
    finish_pending_tail();
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::reset_slot: active_slot out of range");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    if (slot_counts_dirty_[std::size_t(active_slot)]) {
        CUDA_CHECK(cudaMemsetAsync(
            slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab, 0,
            sizeof(int32_t) * dims::kVocab, stream));
        slot_counts_dirty_[std::size_t(active_slot)] = false;
    }
    if (slot_draft_count_[std::size_t(active_slot)] > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            slot_draft_dists_dev_ + std::size_t(active_slot) * kStepMaxTokens, 0,
            sizeof(k::DraftDistribution) * kStepMaxTokens, stream));
    }
    const int32_t hpair[2] = {history.prev1, history.prev2};
    CUDA_CHECK(cudaMemcpyAsync(rt_.state().ple_history_slot(active_slot), hpair, sizeof(hpair),
                               cudaMemcpyHostToDevice, stream));
    slot_drafts_[std::size_t(active_slot)].fill(0);
    slot_draft_conf_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_expected_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_count_[std::size_t(active_slot)] = 0;
    slot_has_tree_[std::size_t(active_slot)]    = false;
    slot_ple_history_[std::size_t(active_slot)] = history;
    clear_slot_supplement(active_slot);
}

int32_t* BatchStepRunner::restore_penalties(int32_t slot, std::span<const int32_t> prompt,
                                           std::span<const int32_t> history,
                                            cudaStream_t stream) {
    finish_pending_tail();
    if (prompt.empty() && history.empty()) return nullptr;
    std::vector<int32_t> counts(dims::kVocab);
    for (auto tok : prompt) counts.at(static_cast<std::size_t>(tok)) = k::kPromptSeen;
    for (auto tok : history) ++counts.at(static_cast<std::size_t>(tok));
    auto* dest = slot_token_counts_dev_ + std::size_t(slot) * dims::kVocab;
    CUDA_CHECK(cudaMemcpyAsync(dest, counts.data(), counts.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_counts_dirty_[std::size_t(slot)] = true;
    return dest;
}

void BatchStepRunner::draft_after_prefill(int32_t active_slot, int32_t first_token,
                                          int32_t prompt_len, const k::SamplingConfig& sampling,
                                          cudaStream_t s) {
    finish_pending_tail();
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::draft_after_prefill: active_slot out of range");
    }
    cudaStream_t stream     = s ? s : rt_.stream();
    const bool use_pen      = has_penalties(sampling);
    auto* d_init            = static_cast<DraftInitScratch*>(draft_init_dev_);
    DraftInitScratch h_init{};
    h_init.anchor           = first_token;
    h_init.pos0             = prompt_len;
    h_init.seq              = rt_.next_seq();
    h_init.active_slot      = active_slot;
    const int32_t one[1]    = {active_slot};
    h_init.supp_count       = fill_batch_supplement(one, h_init.supp_ids);
    h_init.cfg              = sampling;
    h_init.cfg.token_counts = use_pen ? (slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab)
                                      : nullptr;
    if (use_pen) {
        slot_counts_dirty_[std::size_t(active_slot)] = true;
    }
    if (!use_pen && !rt_.has_dflash()) {
        slot_draft_count_[std::size_t(active_slot)] = 0;
        slot_has_tree_[std::size_t(active_slot)]    = false;
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_init, &h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream));
    if (use_pen) {
        k::increment_token_counts(&d_init->anchor, 1, h_init.cfg.token_counts, stream);
    }

    if (!rt_.has_dflash()) {
        slot_draft_count_[std::size_t(active_slot)] = 0;
        slot_has_tree_[std::size_t(active_slot)]    = false;
        return;
    }

    if (rt_.default_loop_params().depth <= 1 && sampling.target_filter.size == 0 &&
        k::spec_tree_should_dispatch(spec_tree_mode_, sampling.temperature, false, 0)) {
        rt_.forward().dflash_draft_tree(
            &d_init->active_slot, &d_init->anchor, &d_init->pos0, nullptr, &d_init->seq,
            &d_init->cfg, spec_tree_max_m_, spec_tree_greedy_temp_, spec_tree_sampled_scale_,
            spec_tree_sampled_cut_, &tree_out_dev_->next_tree, tmp_tree_dists_dev_,
            tree_out_dev_->next_spine_drafts, rt_.options().dflash_use_draft_head, stream);
        step_scatter_slot_tree_dists(&d_init->active_slot, nullptr, &tree_out_dev_->next_tree,
                                     tmp_tree_dists_dev_, slot_tree_dists_dev_,
                                     slot_draft_dists_dev_, stream);
        CUDA_CHECK(cudaMemcpyAsync(&slot_tree_[std::size_t(active_slot)], &tree_out_dev_->next_tree,
                                   sizeof(k::SpecTreeDesc), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot_drafts_[std::size_t(active_slot)].data(),
                                   tree_out_dev_->next_spine_drafts,
                                   sizeof(int32_t) * k::kDflashDraftSlots, cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slot_draft_conf_[std::size_t(active_slot)].fill(1.0f);
        slot_draft_expected_[std::size_t(active_slot)].fill(1.0f);
        slot_draft_count_[std::size_t(active_slot)] = std::clamp<int32_t>(
            slot_tree_[std::size_t(active_slot)].linear_depth, 0, k::kDflashDraftSlots);
        slot_has_tree_[std::size_t(active_slot)] = true;
        return;
    }

    k::DraftDistribution* slot_dists =
        slot_draft_dists_dev_ + std::size_t(active_slot) * kStepMaxTokens;
    rt_.forward().dflash_draft_block(&d_init->anchor, &d_init->pos0, nullptr, &d_init->seq,
                                     &d_init->cfg, d_init->drafts, slot_dists,
                                     rt_.options().dflash_use_draft_head, stream, active_slot,
                                     supp_enabled_ ? d_init->supp_ids : nullptr,
                                     supp_enabled_ ? &d_init->supp_count : nullptr);
    step_draft_confidence_raw(slot_dists, d_init->drafts, d_init->draft_conf,
                              d_init->draft_conf_expected, k::kDflashDraftSlots, stream);
    CUDA_CHECK(cudaMemcpyAsync(slot_drafts_[std::size_t(active_slot)].data(), d_init->drafts,
                               sizeof(int32_t) * k::kDflashDraftSlots, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_draft_conf_[std::size_t(active_slot)].data(),
                               d_init->draft_conf, sizeof(float) * k::kDflashDraftSlots,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_draft_expected_[std::size_t(active_slot)].data(),
                               d_init->draft_conf_expected, sizeof(float) * k::kDflashDraftSlots,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_draft_count_[std::size_t(active_slot)] = k::kDflashDraftSlots;
    slot_has_tree_[std::size_t(active_slot)]    = false;
}

void BatchStepRunner::draft_after_prefill_batch(std::span<const PrefillDraftItem> items,
                                                cudaStream_t s) {
    finish_pending_tail();
    if (items.empty()) return;
    if (items.size() == 1u && rt_.has_dflash() && items[0].enable_dflash &&
        rt_.default_loop_params().depth <= 1 && items[0].sampling.target_filter.size == 0 &&
        k::spec_tree_should_dispatch(spec_tree_mode_, items[0].sampling.temperature, false, 0)) {
        draft_after_prefill(items[0].active_slot, items[0].first_token, items[0].prompt_len,
                            items[0].sampling, s);
        return;
    }
    const int32_t K = static_cast<int32_t>(items.size());
    if (K > max_running_) {
        throw std::invalid_argument("BatchStepRunner::draft_after_prefill_batch: K > max_running");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    auto* d_batch       = static_cast<BatchDraftInitScratch*>(draft_init_batch_dev_);
    BatchDraftInitScratch h_batch{};
    bool any_dflash = false;
    bool any_pen    = false;

    for (int32_t i = 0; i < K; ++i) {
        const auto& it = items[std::size_t(i)];
        if (it.active_slot < 0 || it.active_slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::draft_after_prefill_batch: slot out of range");
        }
        const bool use_pen        = has_penalties(it.sampling);
        h_batch.active_slots[i]   = it.active_slot;
        h_batch.anchor[i]         = it.first_token;
        h_batch.pos0[i]           = it.prompt_len;
        h_batch.enable_dflash[i]  = (rt_.has_dflash() && it.enable_dflash) ? 1 : 0;
        h_batch.seq[i]            = rt_.next_seq();
        h_batch.cfgs[i]           = it.sampling;
        h_batch.cfgs[i].token_counts =
            use_pen ? (slot_token_counts_dev_ + std::size_t(it.active_slot) * dims::kVocab)
                    : nullptr;
        if (use_pen) {
            slot_counts_dirty_[std::size_t(it.active_slot)] = true;
            any_pen                                         = true;
        }
        if (h_batch.enable_dflash[i] != 0) any_dflash = true;
    }

    if (!any_pen && !any_dflash) {
        for (const auto& it : items) {
            slot_draft_count_[std::size_t(it.active_slot)] = 0;
            slot_has_tree_[std::size_t(it.active_slot)]    = false;
        }
        return;
    }

    h_batch.supp_count = fill_batch_supplement(
        std::span<const int32_t>(h_batch.active_slots, static_cast<std::size_t>(K)),
        h_batch.supp_ids);

    CUDA_CHECK(cudaMemcpyAsync(d_batch, &h_batch, sizeof(h_batch), cudaMemcpyHostToDevice, stream));
    if (any_pen) {
        for (int32_t i = 0; i < K; ++i) {
            if (h_batch.cfgs[i].token_counts != nullptr) {
                k::increment_token_counts(&d_batch->anchor[i], 1, h_batch.cfgs[i].token_counts,
                                          stream);
            }
        }
    }

    if (!any_dflash) {
        for (const auto& it : items) {
            slot_draft_count_[std::size_t(it.active_slot)] = 0;
            slot_has_tree_[std::size_t(it.active_slot)]    = false;
        }
        return;
    }

    const int32_t d_slots = draft_slots_for(select_batch_bucket(K), kStepMaxTokens);
    rt_.forward().batched_dflash_draft(K, d_batch->active_slots, d_batch->anchor, d_batch->pos0,
                                       nullptr, d_batch->seq, d_batch->cfgs, d_batch->drafts,
                                       batch_draft_dists_dev_, rt_.options().dflash_use_draft_head,
                                       stream, d_slots,
                                       supp_enabled_ ? d_batch->supp_ids : nullptr,
                                       supp_enabled_ ? &d_batch->supp_count : nullptr);
    step_scatter_slot_drafts_raw(K, d_batch->active_slots, d_batch->enable_dflash,
                                 batch_draft_dists_dev_, d_batch->drafts, slot_draft_dists_dev_,
                                 d_batch->draft_conf, d_batch->draft_conf_expected, stream);

    const std::size_t n_elems = static_cast<std::size_t>(K) * k::kDflashDraftSlots;
    std::array<int32_t, kMaxBatchSeqs * k::kDflashDraftSlots> h_drafts{};
    std::array<float, kMaxBatchSeqs * k::kDflashDraftSlots> h_conf{};
    std::array<float, kMaxBatchSeqs * k::kDflashDraftSlots> h_exp{};
    CUDA_CHECK(cudaMemcpyAsync(h_drafts.data(), d_batch->drafts, sizeof(int32_t) * n_elems,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_conf.data(), d_batch->draft_conf, sizeof(float) * n_elems,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_exp.data(), d_batch->draft_conf_expected, sizeof(float) * n_elems,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int32_t i = 0; i < K; ++i) {
        const int32_t slot = items[std::size_t(i)].active_slot;
        slot_has_tree_[std::size_t(slot)] = false;
        if (h_batch.enable_dflash[i] != 0) {
            const std::size_t off = static_cast<std::size_t>(i) * k::kDflashDraftSlots;
            std::memcpy(slot_drafts_[std::size_t(slot)].data(), h_drafts.data() + off,
                        sizeof(int32_t) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_conf_[std::size_t(slot)].data(), h_conf.data() + off,
                        sizeof(float) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_expected_[std::size_t(slot)].data(), h_exp.data() + off,
                        sizeof(float) * k::kDflashDraftSlots);
            slot_draft_count_[std::size_t(slot)] = d_slots;
        } else {
            slot_draft_conf_[std::size_t(slot)].fill(1.0f);
            slot_draft_expected_[std::size_t(slot)].fill(1.0f);
            slot_draft_count_[std::size_t(slot)] = 0;
        }
    }
}

void BatchStepRunner::reset_graphs() {
    finish_pending_tail();
    graphs_.clear();
    tree_graphs_.clear();
}

int32_t BatchStepRunner::select_tree_bucket(const k::SpecTreeDesc& tree) const noexcept {
    // Empirically measured B=1 real-text step latency relative to M=8 (17.5 ms) on 2x DGX Spark:
    // reflects unique-expert LPDDR5X scaling (M=4 ~13.8ms, M=8 ~17.5ms, M=12 ~22.5ms, M=16 ~25.5ms).
    static constexpr float kLatRel[k::kSpecTreeMaxNodes + 1] = {
        1.000f,
        0.634f, 0.686f, 0.737f, 0.789f, 0.846f, 0.897f, 0.949f, 1.000f,
        1.074f, 1.143f, 1.214f, 1.286f, 1.331f, 1.374f, 1.417f, 1.457f,
    };
    static constexpr int32_t kBuckets[] = {3, 4, 5, 6, 7, 8, 10, 12, 16};
    const int32_t min_m = spec_tree_min_m_;
    const int32_t max_m = std::min<int32_t>(spec_tree_max_m_, k::kSpecTreeMaxNodes);
    if (min_m >= max_m) return max_m;

    int32_t best_m   = min_m;
    float best_score = -1.0f;
    for (const int32_t m : kBuckets) {
        if (m < min_m || m > max_m) continue;
        const int32_t idx = std::min<int32_t>(m, tree.num_nodes) - 1;
        const float gain  = (idx >= 0) ? tree.expected_gain[idx] : 0.0f;
        const float rel   = 1.0f + spec_tree_lat_slope_ * (kLatRel[m] - 1.0f);
        const float score = (1.0f + gain) / std::max(0.25f, rel);
        if (score > best_score) {
            best_score = score;
            best_m     = m;
        }
    }
    return best_m;
}

std::vector<std::pair<int32_t, int32_t>> BatchStepRunner::recommended_warmup_pairs(
    std::span<const int32_t> hot_b, bool warmup_t8) const {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    const bool dflash = rt_.has_dflash();
    pairs.emplace_back(1, 1);
    if (dflash) {
        if (spec_rule_b1_.tau > 0.0) {
            for (int32_t t = 2; t <= spec_rule_b1_.kmax + 1; ++t) {
                pairs.emplace_back(1, t);
            }
        } else {
            pairs.emplace_back(1, 4);
            pairs.emplace_back(1, 8);
        }
    }
    for (const int32_t b : hot_b) {
        if (b < 2 || b > max_running_) continue;
        pairs.emplace_back(b, 1);
        if (!dflash) continue;
        if (const BatchSpecRule* rule = spec_rule_for(b)) {
            for (int32_t t = std::max<int32_t>(2, rule->kmin + 1); t <= rule->kmax + 1; ++t) {
                pairs.emplace_back(b, t);
            }
        } else {
            pairs.emplace_back(b, 4);
            if (b == 2 || warmup_t8) {
                pairs.emplace_back(b, 8);
            }
        }
    }
    return pairs;
}

BatchStepRunner::SplitGraph& BatchStepRunner::get_or_capture_graph(int32_t B_bucket,
                                                                   int32_t T_bucket,
                                                                   int32_t dflash_mode,
                                                                   int32_t loop_depth,
                                                                   int32_t cd_mode,
                                                                   cudaStream_t s) {
    const int32_t mode = rt_.has_dflash() ? dflash_mode : 0;
    const GraphKey key{B_bucket, T_bucket, mode, loop_depth, cd_mode};
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second;

    SplitGraph sg;
    {
        DecodeGraphDefinition def;
        def.capture(s, [&] {
            enqueue_verify_step(B_bucket, T_bucket, mode, loop_depth, cd_mode, s);
        });
        sg.verify = std::make_unique<DecodeGraphExecutable>();
        sg.verify->instantiate(def);
        sg.verify->upload(s);
    }
    const bool has_tail = (T_bucket > 1) || (mode != 0);
    if (has_tail) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_tail_step(B_bucket, T_bucket, mode, loop_depth, s); });
        sg.tail = std::make_unique<DecodeGraphExecutable>();
        sg.tail->instantiate(def);
        sg.tail->upload(s);
    }
    return graphs_.emplace(key, std::move(sg)).first->second;
}

void BatchStepRunner::warmup_graph_pairs(std::span<const std::pair<int32_t, int32_t>> pairs,
                                         int32_t loop_depth, int32_t cd_mode) {
    finish_pending_tail();
    if (!use_graphs_ || pairs.empty()) return;
    cudaStream_t s                      = rt_.stream();
    const int32_t df_mode               = rt_.has_dflash() ? 1 : 0;
    const ResolvedLoopParameters def_lp = rt_.default_loop_params();
    const int32_t eff_depth             = (loop_depth > 0) ? loop_depth : def_lp.depth;
    const int32_t eff_cd =
        (eff_depth < 2) ? 0 : (cd_mode >= 0 ? cd_mode : cd_mode_for(def_lp));
    for (const auto& [B, T] : pairs) {
        if (B < 1 || B > max_running_) continue;
        if (T < 1 || T > kStepMaxTokens) continue;
        if (T > 1 && df_mode == 0) continue;
        (void)get_or_capture_graph(B, T, df_mode, eff_depth, eff_cd, s);
    }
    if (spec_tree_enabled() && df_mode != 0 && eff_depth <= 1) {
        for (const int32_t M : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
            if (M < spec_tree_min_m_ || M > spec_tree_max_m_) continue;
            const TreeGraphKey tkey{M, 1};
            if (tree_graphs_.count(tkey)) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M, true, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            tree_graphs_.emplace(tkey, std::move(g));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchStepRunner::warmup_graphs(std::span<const int32_t> batch_buckets,
                                    std::span<const int32_t> width_buckets, int32_t loop_depth,
                                    int32_t cd_mode) {
    finish_pending_tail();
    if (!use_graphs_) return;
    std::vector<int32_t> bs;
    if (batch_buckets.empty()) {
        for (const int32_t b : kDefaultBatchBuckets) {
            if (b <= max_running_) bs.push_back(b);
        }
        if (bs.empty() || bs.back() != max_running_) bs.push_back(max_running_);
    } else {
        for (const int32_t b : batch_buckets) {
            if (b >= 1 && b <= max_running_) bs.push_back(b);
        }
    }
    std::vector<int32_t> ts;
    if (width_buckets.empty()) {
        if (rt_.has_dflash()) {
            ts = {1, 4, 8};
        } else {
            ts = {1};
        }
    } else {
        ts.assign(width_buckets.begin(), width_buckets.end());
    }

    const ResolvedLoopParameters def_lp = rt_.default_loop_params();
    const int32_t eff_depth             = (loop_depth > 0) ? loop_depth : def_lp.depth;
    const int32_t eff_cd =
        (eff_depth < 2) ? 0 : (cd_mode >= 0 ? cd_mode : cd_mode_for(def_lp));

    cudaStream_t s   = rt_.stream();
    const bool df_en = rt_.has_dflash();
    for (const int32_t B : bs) {
        std::vector<int32_t> b_ts = ts;
        if (width_buckets.empty() && df_en) {
            if (const BatchSpecRule* rule = spec_rule_for(B)) {
                b_ts.clear();
                b_ts.push_back(1);
                for (int32_t t = std::max<int32_t>(2, rule->kmin + 1); t <= rule->kmax + 1; ++t) {
                    b_ts.push_back(t);
                }
            }
        }
        for (const int32_t T : b_ts) {
            if (T < 1 || T > kStepMaxTokens) continue;
            if (T > 1 && !df_en) continue;
            (void)get_or_capture_graph(B, T, df_en ? 1 : 0, eff_depth, eff_cd, s);
        }
    }
    if (spec_tree_enabled() && rt_.has_dflash() && eff_depth <= 1) {
        for (const int32_t M : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
            if (M < spec_tree_min_m_ || M > spec_tree_max_m_) continue;
            const TreeGraphKey tkey{M, 1};
            if (tree_graphs_.count(tkey)) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M, true, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            tree_graphs_.emplace(tkey, std::move(g));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchStepRunner::enqueue_verify_step(int32_t B_bucket, int32_t T_bucket, int32_t dflash_mode,
                                          int32_t loop_depth, int32_t cd_mode, cudaStream_t s) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    const int32_t M = B_bucket * T_bucket;

    step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, s);
    step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                    st.max_pages_per_seq(), seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_,
                    s);

    BatchStepIo bio;
    bio.B                 = B_bucket;
    bio.T_per_seq         = T_bucket;
    bio.tokens            = in_dev_->tokens;
    bio.positions         = in_dev_->positions;
    bio.active_slots      = in_dev_->active_slots;
    bio.block_tables      = batch_block_tables_dev_;
    bio.max_pages_per_seq = st.max_pages_per_seq();
    bio.ple_history_dev   = st.ple_history_dev();
    bio.rope_deltas       = in_dev_->rope_deltas;
    bio.ple_rows          = rt_.ple_in_vram() ? nullptr : rt_.ple_staging_device();
    bio.is_verify         = (T_bucket > 1);
    bio.capture_dflash    = (dflash_mode != 0) && rt_.has_dflash();
    bio.loop_depth        = loop_depth;
    if (loop_depth >= 2 && cd_mode != 0) {
        bio.loop_cd_omega     = 1.0f;
        bio.loop_cd_ref_first = (cd_mode == 1) ? 1 : 0;
        bio.loop_cd_omega_dev = &in_dev_->loop_cd_omega;
    } else {
        bio.loop_cd_omega     = 0.0f;
        bio.loop_cd_ref_first = 1;
        bio.loop_cd_omega_dev = nullptr;
    }

    fwd.batched_step(bio, s);

    // Exact Top-20 extraction (multi-CTA split-V when M <= 24) + TP=2 RDMA exchange + verify-accept.
    const int32_t v_local = dims::kVocab / rt_.tp_size();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    constexpr int32_t kK  = 20;
    k::head_local_topk_batched(ws.logits, M, v_local, v_off, kK, row_cfgs_dev_, nullptr,
                               ws.local_topk, s, in_dev_->drafts, T_bucket,
                               static_cast<unsigned long long*>(ws.sample_ws),
                               static_cast<const uint32_t*>(logit_masks_dev_.p),
                               in_dev_->mask_row_idx, static_cast<int32_t>(local_mask_words_));
    if (rt_.tp_size() > 1) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), 80u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M, kK);
    }
    step_batched_verify_accept(ws.local_topk, rt_.tp_size() > 1 ? ws.peer_topk : nullptr, B_bucket,
                               T_bucket, kK, in_dev_, seq_cfgs_dev_, out_dev_,
                               slot_draft_dists_dev_, st.ple_history_dev(), eos_token_, s);

    // Copy verify outputs to mapped host memory immediately so CPU can detokenize, stream SSE,
    // and prepare/broadcast the next StepPlan overlapped with the tail (GDN fold + DFlash2).
    step_copy_batch_out(out_mapped_, out_dev_, B_bucket, T_bucket, /*copy_drafts=*/false, s);
}

void BatchStepRunner::enqueue_tail_step(int32_t B_bucket, int32_t T_bucket, int32_t dflash_mode,
                                        int32_t loop_depth, cudaStream_t s) {
    Forward& fwd           = rt_.forward();
    Workspace& ws          = rt_.ws();
    ModelState& st         = rt_.state();
    const bool run_ctx_mat = (dflash_mode != 0) && rt_.has_dflash();
    const bool run_draft   = (dflash_mode == 1) && rt_.has_dflash();

    if (T_bucket > 1) {
        const cudaStream_t bg = run_ctx_mat ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fs = bg ? bg : s;
        const int32_t fold_ctas =
            bg ? ((B_bucket == 1) ? bg_fold_ctas_b1_ : bg_fold_ctas_batch_) : 0;
        k::gdn_fold_batched(st.gdn_pool(0), st.gdn_records(0), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, fs, fold_ctas);
        if (loop_depth > 1 && rt_.has_loop() && st.core_gdn_count() > 0) {
            const int32_t core_lo  = st.core_gdn_first();
            const int32_t core_hi  = core_lo + st.core_gdn_count();
            const int32_t n_passes = std::min(loop_depth, st.num_loop_passes());
            for (int32_t p = 1; p < n_passes; ++p) {
                k::gdn_fold_batched(st.gdn_pool(p), st.gdn_records(p), B_bucket, T_bucket,
                                    in_dev_->active_slots, out_dev_->licensed_count, fs, fold_ctas,
                                    core_lo, core_hi);
            }
        }
        k::ple_fold_batched(st.ple_conv_state_pool(), ws.c_record, in_dev_->active_slots,
                            out_dev_->licensed_count, B_bucket, T_bucket, fs, T_bucket);
    }

    if (run_ctx_mat) {
        fwd.batched_dflash_context_materialize(B_bucket, T_bucket, in_dev_->active_slots,
                                               in_dev_->pos0, out_dev_->licensed_count, s);
    }
    if (run_draft) {
        const int32_t d_slots = draft_slots_for(B_bucket, T_bucket);
        fwd.batched_dflash_draft(B_bucket, in_dev_->active_slots, out_dev_->anchor, in_dev_->pos0,
                                 out_dev_->licensed_count, in_dev_->seq_steps, seq_cfgs_dev_,
                                 out_dev_->next_drafts, batch_draft_dists_dev_,
                                 rt_.options().dflash_use_draft_head, s, d_slots,
                                 supp_enabled_ ? in_dev_->supp_ids : nullptr,
                                 supp_enabled_ ? &in_dev_->supp_count : nullptr);
        step_scatter_slot_drafts(B_bucket, in_dev_->active_slots, in_dev_->enable_dflash,
                                 batch_draft_dists_dev_, slot_draft_dists_dev_, s, out_dev_);
    }

    fwd.join_background(s);
    if (run_draft) {
        step_copy_batch_draft_out(out_mapped_, out_dev_, B_bucket, s);
    }
}

void BatchStepRunner::enqueue_tree_step(int32_t M_bucket, bool dflash_en, cudaStream_t s) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();

    step_copy(tree_in_dev_, tree_in_mapped_, sizeof(TreeStepInDev), s);
    step_tree_prep(tree_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                   st.max_pages_per_seq(), seq_cfgs_dev_, batch_block_tables_dev_, s);

    TreeStepIo tio;
    tio.M               = M_bucket;
    tio.tree            = &tree_in_dev_->tree;
    tio.tokens          = tree_in_dev_->tree.tokens;
    tio.positions       = tree_in_dev_->positions;
    tio.block_table     = batch_block_tables_dev_;
    tio.ple_history_dev = st.ple_history_dev();
    tio.rope_delta_dev  = &tree_in_dev_->rope_delta;
    tio.ple_rows        = rt_.ple_in_vram() ? nullptr : rt_.ple_staging_device();
    tio.capture_dflash  = dflash_en && rt_.has_dflash();

    fwd.tree_step(tio, s);

    const int32_t v_local = dims::kVocab / rt_.tp_size();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    constexpr int32_t kK  = 20;
    k::head_local_topk_tree(ws.logits, M_bucket, v_local, v_off, kK, seq_cfgs_dev_,
                            &tree_in_dev_->tree, ws.local_topk, s);
    if (rt_.tp_size() > 1) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), 80u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M_bucket,
                                       kK);
    }
    step_tree_verify_accept(ws.local_topk, rt_.tp_size() > 1 ? ws.peer_topk : nullptr, kK,
                            tree_in_dev_, seq_cfgs_dev_, tree_out_dev_, slot_tree_dists_dev_,
                            st.ple_history_dev(), eos_token_, s);

    const bool run_dflash = dflash_en && rt_.has_dflash();
    const cudaStream_t bg = run_dflash ? fwd.fork_background(s) : nullptr;
    const cudaStream_t fs = bg ? bg : s;
    const int32_t fold_ctas = bg ? bg_fold_ctas_b1_ : 0;
    k::gdn_fold_tree(st.gdn_pool(0), st.gdn_records(0), &tree_out_dev_->commit, M_bucket, fs,
                     fold_ctas);
    k::ple_fold_tree(st.ple_conv_state_pool(), ws.c_record, &tree_out_dev_->commit, fs);
    fwd.qsa_tree_commit_all(&tree_out_dev_->commit, batch_block_tables_dev_, fs);

    if (run_dflash) {
        fwd.dflash_tree_context_materialize(&tree_in_dev_->tree.active_slot,
                                            &tree_in_dev_->tree.pos0, &tree_out_dev_->commit, s);
        fwd.dflash_draft_tree(&tree_in_dev_->tree.active_slot, &tree_out_dev_->anchor,
                              &tree_in_dev_->tree.pos0, &tree_out_dev_->licensed_count,
                              &tree_in_dev_->seq_step, seq_cfgs_dev_, spec_tree_max_m_,
                              spec_tree_greedy_temp_, spec_tree_sampled_scale_,
                              spec_tree_sampled_cut_, &tree_out_dev_->next_tree,
                              tmp_tree_dists_dev_, tree_out_dev_->next_spine_drafts,
                              rt_.options().dflash_use_draft_head, s);
        step_scatter_slot_tree_dists(&tree_in_dev_->tree.active_slot, &tree_in_dev_->enable_dflash,
                                     &tree_out_dev_->next_tree, tmp_tree_dists_dev_,
                                     slot_tree_dists_dev_, slot_draft_dists_dev_, s);
    }

    fwd.join_background(s);
    step_copy(tree_out_mapped_, tree_out_dev_, sizeof(TreeStepOutDev), s);
}

void BatchStepRunner::execute_tree_step(const BatchDecodeEntry& e, BatchDecodeOutput& out) {
    finish_pending_tail();
    const int32_t slot = e.active_slot;
    cudaStream_t s     = rt_.stream();
    if (has_penalties(e.sampling)) {
        slot_counts_dirty_[std::size_t(slot)] = true;
    }

    // Obtain current SpecTreeDesc (upgrade linear drafts if coming from B>1 batch).
    k::SpecTreeDesc tree;
    const bool greedy = !(e.sampling.temperature > 0.0f);
    if (slot_has_tree_[std::size_t(slot)] && !spec_tree_force_linear_) {
        tree           = slot_tree_[std::size_t(slot)];
        tree.tokens[0] = e.anchor;
    } else {
        const int32_t avail = std::min<int32_t>(slot_draft_count_[std::size_t(slot)],
                                                k::kDflashDraftSlots);
        tree = k::spec_tree_make_linear(e.anchor, slot_drafts_[std::size_t(slot)].data(), avail,
                                        greedy);
        if (!greedy && avail > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                slot_tree_dists_dev_ + std::size_t(slot) * k::kSpecTreeMaxNodes,
                slot_draft_dists_dev_ + std::size_t(slot) * kStepMaxTokens,
                sizeof(k::DraftDistribution) * std::size_t(avail), cudaMemcpyDeviceToDevice, s));
            for (int32_t i = 0; i < avail; ++i) tree.dist_slot[i] = static_cast<int8_t>(i);
        }
        for (int32_t i = 1; i < k::kSpecTreeMaxNodes; ++i) {
            tree.expected_gain[i] = float(std::min<int32_t>(i, avail)) * 0.65f;
        }
    }

    int32_t M_bucket = spec_tree_force_linear_ ? std::min<int32_t>(8, spec_tree_max_m_)
                                               : select_tree_bucket(tree);
    if (tree.num_nodes > M_bucket) {
        tree = k::spec_tree_truncate(tree, M_bucket);
    }

    // Dual-source hybrid speculation:
    //   1. High-confidence PromptLookup (pl_p >= 0.96, >= 4 toks): replace with a pure M<=8
    //      lookup chain (100% lossless via child_is_point_mass = 1, avoids M>8 latency cliff).
    //   2. Medium-confidence PromptLookup (pl_p >= pl_min_p): graft lookup branch into the tree.
    bool used_pure_lookup = false;
    if (!spec_tree_force_linear_ && e.lookup_count > 0) {
        const float pl_p = (e.lookup_prob > 0.0f) ? e.lookup_prob : std::exp(e.lookup_log_prob);
        if (e.lookup_confident && e.lookup_count >= 4) {
            const int32_t pl_len = std::min<int32_t>(
                e.lookup_count, std::min<int32_t>(k::kDflashDraftSlots, spec_tree_max_m_ - 1));
            tree             = k::spec_tree_make_linear(e.anchor, e.lookup_drafts, pl_len, true);
            M_bucket         = std::clamp<int32_t>(tree.num_nodes, spec_tree_min_m_,
                                                   std::min<int32_t>(8, spec_tree_max_m_));
            used_pure_lookup = true;
        } else if (pl_p >= spec_tree_pl_min_prob_) {
            const int32_t graft_cap =
                (pl_p >= 0.75f) ? std::min<int32_t>(spec_tree_max_m_, k::kSpecTreeMaxNodes)
                                : std::min<int32_t>(8, spec_tree_max_m_);
            k::spec_tree_graft_lookup(tree, e.lookup_drafts, e.lookup_count, graft_cap);
            if (tree.num_nodes > M_bucket) {
                for (const int32_t bm : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
                    if (bm >= tree.num_nodes && bm <= spec_tree_max_m_) {
                        M_bucket = bm;
                        break;
                    }
                }
                if (tree.num_nodes > M_bucket) tree = k::spec_tree_truncate(tree, M_bucket);
            }
        }
    }

    // TP=2 lockstep: Rank 0 is authoritative for B=1 speculative tree topology, bucket size,
    // and any soft proposal distributions referenced by tree.dist_slot[].
    if (comm::RdmaTransport* comm = rt_.comm(); comm != nullptr && comm->is_distributed()) {
        int32_t dist_cnt = 0;
        if (!greedy && !used_pure_lookup) {
            for (int32_t u = 0; u < tree.num_nodes; ++u) {
                if (tree.dist_slot[u] >= 0) {
                    dist_cnt = std::max<int32_t>(dist_cnt, static_cast<int32_t>(tree.dist_slot[u]) + 1);
                }
            }
            dist_cnt = std::min<int32_t>(dist_cnt, k::kSpecTreeMaxNodes);
        }
        Tp2TreeDecision local_dec{
            M_bucket, static_cast<std::uint8_t>(used_pure_lookup ? 1u : 0u),
            static_cast<std::uint8_t>(dist_cnt), {}, tree};
        auto* dist_buf = static_cast<k::DraftDistribution*>(tp2_dists_stage_->data());
        auto* slot_tree_dists =
            slot_tree_dists_dev_ + static_cast<std::size_t>(slot) * k::kSpecTreeMaxNodes;
        if (rt_.tp_rank() == 0) {
            if (dist_cnt > 0) {
                CUDA_CHECK(cudaMemcpyAsync(dist_buf, slot_tree_dists,
                                           sizeof(k::DraftDistribution) * std::size_t(dist_cnt),
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
            }
            std::array<std::uint8_t, sizeof(Tp2TreeDecision) +
                                         k::kSpecTreeMaxNodes * sizeof(k::DraftDistribution)>
                wire{};
            std::memcpy(wire.data(), &local_dec, sizeof(local_dec));
            const std::size_t dist_bytes = sizeof(k::DraftDistribution) * std::size_t(dist_cnt);
            if (dist_bytes > 0) {
                std::memcpy(wire.data() + sizeof(local_dec), dist_buf, dist_bytes);
            }
            comm->send_control(wire.data(), sizeof(local_dec) + dist_bytes);
        } else {
            Tp2TreeDecision r0_dec{};
            comm->recv_control(&r0_dec, sizeof(r0_dec));
            if (r0_dec.M_bucket < 1 || r0_dec.M_bucket > k::kSpecTreeMaxNodes ||
                r0_dec.used_pure_lk > 1u || r0_dec.dist_count > k::kSpecTreeMaxNodes ||
                r0_dec.tree.num_nodes < 1 || r0_dec.tree.num_nodes > r0_dec.M_bucket ||
                r0_dec.tree.parent[0] != -1 || r0_dec.tree.depth[0] != 0) {
                throw std::runtime_error("BatchStepRunner: invalid TP=2 tree decision bounds");
            }
            for (int32_t u = 0; u < r0_dec.tree.num_nodes; ++u) {
                if (u > 0 && (r0_dec.tree.parent[u] < 0 || r0_dec.tree.parent[u] >= u)) {
                    throw std::runtime_error("BatchStepRunner: invalid TP=2 tree parent index");
                }
                if (r0_dec.tree.depth[u] < 0 || r0_dec.tree.depth[u] >= k::kSpecTreeMaxDepth) {
                    throw std::runtime_error("BatchStepRunner: invalid TP=2 tree node depth");
                }
                if (r0_dec.tree.dist_slot[u] < -1 ||
                    r0_dec.tree.dist_slot[u] >= static_cast<int8_t>(r0_dec.dist_count)) {
                    throw std::runtime_error("BatchStepRunner: invalid TP=2 tree dist_slot index");
                }
            }
            const std::size_t dist_bytes =
                sizeof(k::DraftDistribution) * std::size_t(r0_dec.dist_count);
            if (dist_bytes > 0) {
                comm->recv_control(dist_buf, dist_bytes);
            }
            if (r0_dec.M_bucket != local_dec.M_bucket ||
                r0_dec.used_pure_lk != local_dec.used_pure_lk ||
                r0_dec.dist_count != local_dec.dist_count ||
                std::memcmp(&r0_dec.tree, &local_dec.tree, sizeof(k::SpecTreeDesc)) != 0) {
                spdlog::warn(
                    "[tp2-lockstep] tree mismatch slot={} pos={}: r0(M={},lk={},nodes={},d={}) vs "
                    "r1(M={},lk={},nodes={},d={}); adopting rank 0",
                    slot, e.position, r0_dec.M_bucket, r0_dec.used_pure_lk, r0_dec.tree.num_nodes,
                    r0_dec.dist_count, local_dec.M_bucket, local_dec.used_pure_lk,
                    local_dec.tree.num_nodes, local_dec.dist_count);
            }
            M_bucket         = r0_dec.M_bucket;
            used_pure_lookup = (r0_dec.used_pure_lk != 0u);
            tree             = r0_dec.tree;
            if (dist_bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(slot_tree_dists, dist_buf, dist_bytes,
                                           cudaMemcpyHostToDevice, s));
            }
        }
    }

    tree.active_slot          = slot;
    tree.pos0                 = e.position;
    tree_in_host_->tree       = tree;
    tree_in_host_->forced_token  = e.forced_token;
    tree_in_host_->enable_dflash = e.enable_dflash ? 1 : 0;
    tree_in_host_->seq_step      = e.seq_step != 0 ? e.seq_step : rt_.next_seq();
    tree_in_host_->rope_delta    = e.rope_delta;
    tree_in_host_->cfg           = e.sampling;
    for (int32_t u = 0; u < k::kSpecTreeMaxNodes; ++u) {
        tree_in_host_->positions[u] = (u < tree.num_nodes) ? (e.position + tree.depth[u]) : -1;
    }

    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(M_bucket) * io::kNgramHeads);
    } else {
        rt_.sync_stage_slot(0);
        const std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
        uint8_t* ple_dst            = rt_.ple_staging_host();
        rt_.ple_store().gather_tree_tokens(tree.tokens, tree.parent, tree.num_nodes,
                                           slot_ple_history_[std::size_t(slot)], ple_dst);
        if (M_bucket > tree.num_nodes) {
            std::memset(ple_dst + std::size_t(tree.num_nodes) * row_bytes, 0,
                        std::size_t(M_bucket - tree.num_nodes) * row_bytes);
        }
    }

    const bool dflash_en = e.enable_dflash && rt_.has_dflash();
    const TreeGraphKey tkey{M_bucket, dflash_en ? 1 : 0};
    DecodeGraphExecutable* graph_ptr = nullptr;
    if (use_graphs_) {
        auto it = tree_graphs_.find(tkey);
        if (it == tree_graphs_.end()) {
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M_bucket, dflash_en, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            it = tree_graphs_.emplace(tkey, std::move(g)).first;
        }
        graph_ptr = it->second.get();
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (graph_ptr != nullptr) {
        graph_ptr->launch(s);
    } else {
        enqueue_tree_step(M_bucket, dflash_en, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    out.active_slot     = slot;
    out.accepted_count  = tree_out_host_->licensed_count;
    out.drafts_accepted = tree_out_host_->accepted;
    out.drafts_verified = std::max<int32_t>(0, tree.num_nodes - 1);
    out.used_lookup     = used_pure_lookup;
    out.seconds         = secs;
    if (out.accepted_count < 1 || out.accepted_count > k::kSpecTreeMaxDepth) {
        throw std::runtime_error("BatchStepRunner::execute_tree_step: invalid accepted_count");
    }
    std::memcpy(out.accepted_tokens, tree_out_host_->licensed,
                sizeof(int32_t) * std::size_t(out.accepted_count));
    note_slot_tokens(slot, out.tokens());

    if (dflash_en) {
        slot_tree_[std::size_t(slot)]     = tree_out_host_->next_tree;
        slot_has_tree_[std::size_t(slot)] = true;
        std::memcpy(slot_drafts_[std::size_t(slot)].data(), tree_out_host_->next_spine_drafts,
                    sizeof(int32_t) * k::kDflashDraftSlots);
        std::memcpy(out.next_drafts, tree_out_host_->next_spine_drafts,
                    sizeof(int32_t) * k::kDflashDraftSlots);
        slot_draft_conf_[std::size_t(slot)].fill(1.0f);
        slot_draft_expected_[std::size_t(slot)].fill(1.0f);
        const int32_t ld = std::clamp<int32_t>(tree_out_host_->next_tree.linear_depth, 0,
                                               k::kDflashDraftSlots);
        slot_draft_count_[std::size_t(slot)] = ld;
        out.next_draft_count                 = ld;
    } else {
        slot_has_tree_[std::size_t(slot)]    = false;
        slot_draft_count_[std::size_t(slot)] = 0;
        out.next_draft_count                 = 0;
    }

    int32_t committed_in[k::kSpecTreeMaxDepth];
    for (int32_t i = 0; i < out.accepted_count; ++i) {
        committed_in[i] = tree.tokens[tree_out_host_->commit.path[i]];
    }
    slot_ple_history_[std::size_t(slot)] = slot_ple_history_[std::size_t(slot)].advanced(
        committed_in, out.accepted_count, eos_token_);
}

void BatchStepRunner::execute_bucket(const std::vector<const BatchDecodeEntry*>& group,
                                     const std::vector<SyncedSlotPlan>& slot_plans, int32_t T_bucket,
                                     const std::vector<std::size_t>& orig_indices,
                                     const ResolvedLoopParameters& loop_cfg,
                                     std::vector<BatchDecodeOutput>& outputs, bool defer_tail,
                                     std::chrono::steady_clock::time_point t_step_begin) {
    finish_pending_tail();
    const int32_t B_actual = static_cast<int32_t>(group.size());
    const int32_t B_bucket = select_batch_bucket(B_actual);
    const int32_t cd_mode  = cd_mode_for(loop_cfg);
    in_host_->loop_cd_omega = (cd_mode != 0) ? loop_cfg.cd_omega : 0.0f;
    bool any_dflash        = false;
    bool all_conf_lookup   = true;
    if (rt_.has_dflash()) {
        for (int32_t b = 0; b < B_actual; ++b) {
            const BatchDecodeEntry& e = *group[std::size_t(b)];
            const SyncedSlotPlan& sp  = slot_plans[std::size_t(b)];
            if (e.enable_dflash) {
                any_dflash = true;
                const bool slot_conf_lk = (T_bucket > 1) && (sp.use_lookup != 0u) &&
                                          (sp.lookup_confident != 0u) && (sp.avail_drafts > 0);
                if (!slot_conf_lk) all_conf_lookup = false;
            }
        }
    } else {
        all_conf_lookup = false;
    }
    const int32_t dflash_mode = !any_dflash ? 0 : (all_conf_lookup ? 2 : 1);
    const bool run_draft      = (dflash_mode == 1) && rt_.has_dflash();

    std::array<int32_t, kMaxBatchSeqs> supp_slots{};
    int32_t n_supp_slots = 0;

    int32_t num_masked_rows = 0;
    auto* mask_stage_u32    = static_cast<uint32_t*>(logit_masks_stage_->data());

    for (int32_t b = 0; b < B_actual; ++b) {
        const BatchDecodeEntry& e = *group[std::size_t(b)];
        const SyncedSlotPlan& sp  = slot_plans[std::size_t(b)];
        const int32_t slot        = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        in_host_->active_slots[b]  = slot;
        in_host_->pos0[b]          = e.position;
        in_host_->forced_tokens[b] =
            (e.forced_token >= 0)
                ? e.forced_token
                : ((T_bucket == 1 && e.forced_count > 0 && e.has_override_drafts)
                       ? e.override_drafts[0]
                       : -1);
        in_host_->enable_dflash[b] = (run_draft && e.enable_dflash) ? 1 : 0;
        in_host_->seq_steps[b]     = e.seq_step != 0 ? e.seq_step : rt_.next_seq();
        in_host_->rope_deltas[b]   = e.rope_delta;
        in_host_->cfgs[b]          = e.sampling;
        if (has_penalties(e.sampling)) {
            slot_counts_dirty_[std::size_t(slot)] = true;
        }
        if (run_draft && e.enable_dflash) {
            supp_slots[static_cast<std::size_t>(n_supp_slots++)] = slot;
        }

        const int32_t avail_drafts =
            (T_bucket > 1 && e.forced_token < 0)
                ? std::min<int32_t>(sp.avail_drafts, T_bucket - 1)
                : 0;
        const int32_t forced_cnt =
            (T_bucket > 1 && e.forced_token < 0 && e.has_override_drafts)
                ? std::clamp(e.forced_count, 0, avail_drafts)
                : 0;
        in_host_->forced_count[b] = forced_cnt;
        in_host_->draft_counts[b] = avail_drafts;
        // draft_kind == 0 => exact one-hot residual verification (PromptLookup / override without dists)
        // draft_kind == 1 => exact DFlash2 soft-distribution verification
        in_host_->draft_kind[b] = (avail_drafts > 0) ? static_cast<int32_t>(sp.draft_kind) : 0;

        in_host_->tokens[b * T_bucket + 0]    = e.anchor;
        in_host_->positions[b * T_bucket + 0] = e.position;
        in_host_->drafts[b * T_bucket + 0]    = 0;
        for (int32_t j = 1; j < T_bucket; ++j) {
            const int32_t tok = (j <= avail_drafts) ? sp.drafts[j - 1] : e.anchor;
            in_host_->tokens[b * T_bucket + j]       = tok;
            in_host_->drafts[b * T_bucket + (j - 1)] = tok;
            in_host_->positions[b * T_bucket + j]    = e.position + j;
        }
        if (T_bucket > 1) {
            in_host_->drafts[b * T_bucket + (T_bucket - 1)] = 0;
        }
        for (int32_t col = 0; col < T_bucket; ++col) {
            const uint32_t* cmask =
                (e.forced_token < 0 && col >= forced_cnt && col <= avail_drafts)
                    ? e.column_masks[std::size_t(col)]
                    : nullptr;
            if (cmask != nullptr) {
                std::memcpy(mask_stage_u32 + std::size_t(num_masked_rows) * local_mask_words_,
                            cmask, local_mask_words_ * sizeof(uint32_t));
                in_host_->mask_row_idx[b * T_bucket + col] = num_masked_rows++;
            } else {
                in_host_->mask_row_idx[b * T_bucket + col] = -1;
            }
        }
    }
    for (int32_t b = B_actual; b < B_bucket; ++b) {
        in_host_->active_slots[b]  = -1;
        in_host_->pos0[b]          = -1;
        in_host_->forced_tokens[b] = -1;
        in_host_->forced_count[b]  = 0;
        in_host_->draft_counts[b]  = 0;
        in_host_->draft_kind[b]    = 0;
        in_host_->enable_dflash[b] = 0;
        in_host_->seq_steps[b]     = 0;
        in_host_->rope_deltas[b]   = 0;
        in_host_->cfgs[b]          = k::SamplingConfig{};
        for (int32_t j = 0; j < T_bucket; ++j) {
            in_host_->tokens[b * T_bucket + j]       = 0;
            in_host_->positions[b * T_bucket + j]    = -1;
            in_host_->drafts[b * T_bucket + j]       = 0;
            in_host_->mask_row_idx[b * T_bucket + j] = -1;
        }
    }
    in_host_->supp_count = (run_draft && supp_enabled_)
                               ? fill_batch_supplement(
                                     std::span<const int32_t>(supp_slots.data(),
                                                              static_cast<std::size_t>(n_supp_slots)),
                                     in_host_->supp_ids)
                               : 0;

    cudaStream_t s = rt_.stream();
    if (num_masked_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            logit_masks_dev_.p, logit_masks_stage_->data(),
            static_cast<std::size_t>(num_masked_rows) * local_mask_words_ * sizeof(uint32_t),
            cudaMemcpyHostToDevice, s));
    }
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B_bucket) * T_bucket *
                                     io::kNgramHeads);
    } else {
        rt_.sync_stage_slot(0);
        const std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
        uint8_t* ple_dst            = rt_.ple_staging_host();
        for (int32_t b = 0; b < B_actual; ++b) {
            const int32_t slot = group[std::size_t(b)]->active_slot;
            rt_.ple_store().gather_tokens(in_host_->tokens + b * T_bucket, T_bucket,
                                          slot_ple_history_[std::size_t(slot)],
                                          ple_dst + std::size_t(b) * T_bucket * row_bytes);
        }
        if (B_bucket > B_actual) {
            std::memset(ple_dst + std::size_t(B_actual) * T_bucket * row_bytes, 0,
                        std::size_t(B_bucket - B_actual) * T_bucket * row_bytes);
        }
    }

    const bool debug_hash =
        tp2_debug_hash_ && (rt_.comm() != nullptr) && rt_.comm()->is_distributed();
    const bool has_tail = (T_bucket > 1) || (dflash_mode != 0 && rt_.has_dflash());
    const bool do_defer = !debug_hash && defer_tail && step_pipeline_enabled_ && has_tail;

    Tp2BucketDigest dbg{};
    if (debug_hash) {
        dbg.step_seq    = ++dbg_step_seq_;
        dbg.B_actual    = B_actual;
        dbg.B_bucket    = B_bucket;
        dbg.T_bucket    = T_bucket;
        dbg.dflash_mode = dflash_mode;
        dbg.h_in_tokens = fnv1a64_bytes(
            in_host_->tokens, sizeof(int32_t) * std::size_t(B_bucket) * std::size_t(T_bucket));
        dbg.h_in_supp = fnv1a64_bytes(&in_host_->supp_count, sizeof(int32_t));
        if (in_host_->supp_count > 0) {
            dbg.h_in_supp = fnv1a64_bytes(
                in_host_->supp_ids, sizeof(int32_t) * std::size_t(in_host_->supp_count),
                dbg.h_in_supp);
        }
        std::uint64_t hc = 14695981039346656037ULL;
        std::uint64_t hp = 14695981039346656037ULL;
        for (int32_t b = 0; b < B_actual; ++b) {
            const int32_t slot = group[std::size_t(b)]->active_slot;
            hc = fnv1a64_bytes(slot_draft_conf_[std::size_t(slot)].data(),
                               sizeof(float) * k::kDflashDraftSlots, hc);
            hc = fnv1a64_bytes(slot_draft_expected_[std::size_t(slot)].data(),
                               sizeof(float) * k::kDflashDraftSlots, hc);
            hp = fnv1a64_bytes(&slot_ple_history_[std::size_t(slot)], sizeof(io::NgramHistory), hp);
        }
        dbg.h_slot_conf = hc;
        dbg.h_ple_hist  = hp;
    }

    SplitGraph* sg_ptr = nullptr;
    if (use_graphs_) {
        const int32_t gmode   = rt_.has_dflash() ? dflash_mode : 0;
        const bool was_cached = graphs_.count(GraphKey{B_bucket, T_bucket, gmode, loop_cfg.depth, cd_mode}) != 0;
        sg_ptr                = &get_or_capture_graph(B_bucket, T_bucket, gmode, loop_cfg.depth, cd_mode, s);
        if (!was_cached) CUDA_CHECK(cudaStreamSynchronize(s));
    }

    const auto t_launch = std::chrono::steady_clock::now();
    if (sg_ptr != nullptr) {
        sg_ptr->verify->launch(s);
        if (do_defer || debug_hash) CUDA_CHECK(cudaEventRecord(verify_done_, s));
        if (debug_hash) {
            CUDA_CHECK(cudaEventSynchronize(verify_done_));
            const std::size_t M_rows = std::size_t(B_bucket) * std::size_t(T_bucket);
            dbg.h_verify_X = fnv1a64_dev(rt_.ws().X, M_rows * dims::kStreamHidden * sizeof(float), s);
            dbg.h_verify_mix = fnv1a64_dev(rt_.ws().mix, M_rows * dims::kHidden * sizeof(__nv_bfloat16), s);
            dbg.h_licensed = fnv1a64_bytes(out_host_->licensed_count, sizeof(int32_t) * std::size_t(B_actual));
            for (int32_t b = 0; b < B_actual; ++b) {
                const int32_t cnt = std::clamp(out_host_->licensed_count[b], 0, T_bucket);
                dbg.h_licensed = fnv1a64_bytes(out_host_->licensed + b * T_bucket,
                                               sizeof(int32_t) * std::size_t(cnt), dbg.h_licensed);
            }
        }
        if (sg_ptr->tail != nullptr) {
            sg_ptr->tail->launch(s);
            CUDA_CHECK(cudaEventRecord(tail_done_, s));
        }
    } else {
        enqueue_verify_step(B_bucket, T_bucket, dflash_mode, loop_cfg.depth, cd_mode, s);
        if (do_defer || debug_hash) CUDA_CHECK(cudaEventRecord(verify_done_, s));
        if (debug_hash) {
            CUDA_CHECK(cudaEventSynchronize(verify_done_));
            const std::size_t M_rows = std::size_t(B_bucket) * std::size_t(T_bucket);
            dbg.h_verify_X = fnv1a64_dev(rt_.ws().X, M_rows * dims::kStreamHidden * sizeof(float), s);
            dbg.h_verify_mix = fnv1a64_dev(rt_.ws().mix, M_rows * dims::kHidden * sizeof(__nv_bfloat16), s);
            dbg.h_licensed = fnv1a64_bytes(out_host_->licensed_count, sizeof(int32_t) * std::size_t(B_actual));
            for (int32_t b = 0; b < B_actual; ++b) {
                const int32_t cnt = std::clamp(out_host_->licensed_count[b], 0, T_bucket);
                dbg.h_licensed = fnv1a64_bytes(out_host_->licensed + b * T_bucket,
                                               sizeof(int32_t) * std::size_t(cnt), dbg.h_licensed);
            }
        }
        if (has_tail) {
            enqueue_tail_step(B_bucket, T_bucket, dflash_mode, loop_cfg.depth, s);
            CUDA_CHECK(cudaEventRecord(tail_done_, s));
        }
    }

    if (do_defer) {
        CUDA_CHECK(cudaEventSynchronize(verify_done_));
    } else if (has_tail) {
        CUDA_CHECK(cudaEventSynchronize(tail_done_));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    if (debug_hash) {
        if (run_draft) {
            const std::size_t n_df = std::size_t(B_actual) * k::kDflashDraftSlots;
            dbg.h_tail_draft = fnv1a64_bytes(out_host_->next_drafts, sizeof(int32_t) * n_df);
            std::uint64_t hc = fnv1a64_bytes(out_host_->draft_conf, sizeof(float) * n_df);
            hc               = fnv1a64_bytes(out_host_->draft_conf_expected, sizeof(float) * n_df, hc);
            dbg.h_tail_conf  = hc;
            std::uint64_t hd = 14695981039346656037ULL;
            for (int32_t b = 0; b < B_actual; ++b) {
                const int32_t slot = group[std::size_t(b)]->active_slot;
                const std::uint64_t hslot = fnv1a64_dev(
                    slot_draft_dists_dev_ + std::size_t(slot) * kStepMaxTokens,
                    sizeof(k::DraftDistribution) * k::kDflashDraftSlots, s);
                hd = fnv1a64_bytes(&hslot, sizeof(hslot), hd);
            }
            dbg.h_tail_dists = hd;
        }
        comm::RdmaTransport* comm = rt_.comm();
        if (rt_.tp_rank() == 0) {
            comm->send_control(&dbg, sizeof(dbg));
        } else {
            Tp2BucketDigest r0{};
            comm->recv_control(&r0, sizeof(r0));
            if (r0.magic != kTp2DigestMagic || r0.step_seq != dbg.step_seq) {
                throw std::runtime_error("BatchStepRunner: TP=2 debug digest framing mismatch");
            }
            if (r0.h_in_tokens != dbg.h_in_tokens || r0.h_in_supp != dbg.h_in_supp ||
                r0.h_slot_conf != dbg.h_slot_conf || r0.h_ple_hist != dbg.h_ple_hist ||
                r0.h_verify_X != dbg.h_verify_X || r0.h_verify_mix != dbg.h_verify_mix ||
                r0.h_licensed != dbg.h_licensed || r0.h_tail_draft != dbg.h_tail_draft ||
                r0.h_tail_conf != dbg.h_tail_conf || r0.h_tail_dists != dbg.h_tail_dists) {
                spdlog::error(
                    "[tp2-hash-MISMATCH] decode seq={} B={}/{} T={} dfm={} "
                    "in_tok({:x}/{:x}) supp({:x}/{:x}) conf_in({:x}/{:x}) ple({:x}/{:x}) "
                    "verX({:x}/{:x}) verMix({:x}/{:x}) lic({:x}/{:x}) "
                    "tDraft({:x}/{:x}) tConf({:x}/{:x}) tDists({:x}/{:x})",
                    dbg.step_seq, B_actual, B_bucket, T_bucket, dflash_mode,
                    r0.h_in_tokens, dbg.h_in_tokens, r0.h_in_supp, dbg.h_in_supp,
                    r0.h_slot_conf, dbg.h_slot_conf, r0.h_ple_hist, dbg.h_ple_hist,
                    r0.h_verify_X, dbg.h_verify_X, r0.h_verify_mix, dbg.h_verify_mix,
                    r0.h_licensed, dbg.h_licensed, r0.h_tail_draft, dbg.h_tail_draft,
                    r0.h_tail_conf, dbg.h_tail_conf, r0.h_tail_dists, dbg.h_tail_dists);
            }
        }
    }

    const auto t_done = std::chrono::steady_clock::now();
    const double secs =
        std::chrono::duration<double>(t_done - (do_defer ? t_step_begin : t_launch)).count();

    const int32_t d_slots = draft_slots_for(B_bucket, T_bucket);
    if (do_defer) {
        pending_tail_.active     = true;
        pending_tail_.has_dflash = run_draft;
        pending_tail_.B_actual   = B_actual;
        pending_tail_.B_bucket   = B_bucket;
        pending_tail_.T_bucket   = T_bucket;
        pending_tail_.d_slots    = d_slots;
    }

    for (int32_t b = 0; b < B_actual; ++b) {
        const BatchDecodeEntry& e = *group[std::size_t(b)];
        const int32_t slot        = e.active_slot;
        BatchDecodeOutput& out    = outputs[orig_indices[std::size_t(b)]];
        out.active_slot           = slot;
        out.accepted_count        = out_host_->licensed_count[b];
        out.drafts_accepted       = out_host_->accepted[b];
        out.drafts_verified       = in_host_->draft_counts[b];
        out.used_lookup           = (slot_plans[std::size_t(b)].use_lookup != 0u) &&
                                    !e.has_override_drafts && (in_host_->draft_counts[b] > 0) &&
                                    (in_host_->draft_kind[b] == 0);
        out.seconds               = secs;
        if (out.accepted_count < 1 || out.accepted_count > T_bucket) {
            throw std::runtime_error("BatchStepRunner::step: invalid accepted_count");
        }
        std::memcpy(out.accepted_tokens, out_host_->licensed + b * T_bucket,
                    sizeof(int32_t) * std::size_t(out.accepted_count));
        note_slot_tokens(slot, out.tokens());
        slot_has_tree_[std::size_t(slot)] = false;

        if (!run_draft) {
            slot_draft_conf_[std::size_t(slot)].fill(1.0f);
            slot_draft_expected_[std::size_t(slot)].fill(1.0f);
            slot_draft_count_[std::size_t(slot)] = 0;
            out.next_draft_count                 = 0;
            if (do_defer) {
                pending_tail_.slots[static_cast<std::size_t>(b)]         = slot;
                pending_tail_.enable_dflash[static_cast<std::size_t>(b)] = 0u;
            }
        } else if (do_defer) {
            pending_tail_.slots[static_cast<std::size_t>(b)]         = slot;
            pending_tail_.enable_dflash[static_cast<std::size_t>(b)] = e.enable_dflash ? 1u : 0u;
            out.next_draft_count                                     = e.enable_dflash ? d_slots : 0;
        } else if (e.enable_dflash) {
            const std::size_t off = std::size_t(b) * k::kDflashDraftSlots;
            const int32_t* nd     = out_host_->next_drafts + off;
            std::memcpy(slot_drafts_[std::size_t(slot)].data(), nd,
                        sizeof(int32_t) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_conf_[std::size_t(slot)].data(), out_host_->draft_conf + off,
                        sizeof(float) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_expected_[std::size_t(slot)].data(),
                        out_host_->draft_conf_expected + off,
                        sizeof(float) * k::kDflashDraftSlots);
            std::memcpy(out.next_drafts, nd, sizeof(int32_t) * k::kDflashDraftSlots);
            slot_draft_count_[std::size_t(slot)] = d_slots;
            slot_has_tree_[std::size_t(slot)]    = false;
            out.next_draft_count                 = d_slots;
        } else {
            slot_draft_conf_[std::size_t(slot)].fill(1.0f);
            slot_draft_expected_[std::size_t(slot)].fill(1.0f);
            slot_draft_count_[std::size_t(slot)] = 0;
            slot_has_tree_[std::size_t(slot)]    = false;
            out.next_draft_count                 = 0;
        }

        // Keep host PLE history mirrored for non-VRAM PLE fallback.
        int32_t committed_in[kStepMaxTokens];
        for (int32_t i = 0; i < out.accepted_count; ++i) {
            committed_in[i] = in_host_->tokens[b * T_bucket + i];
        }
        slot_ple_history_[std::size_t(slot)] = slot_ple_history_[std::size_t(slot)].advanced(
            committed_in, out.accepted_count, eos_token_);
    }
}

void BatchStepRunner::step_uniform_group(const std::vector<const BatchDecodeEntry*>& entries,
                                         const std::vector<std::size_t>& orig_indices,
                                         const ResolvedLoopParameters& loop_cfg,
                                         std::vector<BatchDecodeOutput>& outputs, bool defer_tail,
                                         std::chrono::steady_clock::time_point t_step_begin) {
    const int32_t max_ctx     = rt_.options().max_context;
    const int32_t B_actual    = static_cast<int32_t>(entries.size());
    const int32_t B_bucket    = select_batch_bucket(B_actual);
    const BatchSpecRule* rule = spec_rule_for(B_bucket);

    // Strictly causal per-slot source choice (PromptLookup vs DFlash2):
    // uses only committed-history lookup_prob and draw-independent slot_draft_expected_.
    std::array<uint8_t, kMaxBatchSeqs> slot_use_lookup{};
    int32_t max_kd_batch     = 0;
    int32_t max_forced_batch = 0;
    int32_t static_T         = 1;

    // B == 1 lossless dynamic speculative tree verification (QWENGINE_SPEC_TREE=0|auto|1):
    // Requires spec_width >= 8 so depth-7 tree paths stay strictly within remaining budget,
    // checkpoint boundaries, and max_context. Falls back cleanly to linear verification whenever
    // loop_depth > 1, structured output masks, token filters, forced tokens, or override drafts
    // are active so there are zero cross-feature hazards.
    bool can_tree = false;
    if (entries.size() == 1u && spec_tree_enabled() && rt_.has_dflash() && loop_cfg.depth <= 1) {
        const auto& e      = *entries[0];
        const int32_t slot = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        const bool has_col_masks = std::any_of(
            e.column_masks.begin(), e.column_masks.end(),
            [](const uint32_t* p) { return p != nullptr; });
        const bool tree_safe =
            (e.forced_token < 0) && (e.forced_count == 0) && !e.has_override_drafts &&
            (e.max_valid_drafts < 0) && !has_col_masks &&
            (e.sampling.target_filter.size == 0);
        const bool want_tree =
            tree_safe && k::spec_tree_should_dispatch(spec_tree_mode_, e.sampling.temperature,
                                                      e.lookup_confident, e.lookup_count);
        can_tree = want_tree && e.enable_dflash &&
                   e.spec_width >= k::kSpecTreeMaxDepth &&
                   (slot_has_tree_[std::size_t(slot)] ||
                    slot_draft_count_[std::size_t(slot)] > 0) &&
                   (std::int64_t(e.position) + k::kSpecTreeMaxDepth <= max_ctx);
    }

    int32_t primary_T = 1;
    std::vector<SyncedSlotPlan> slot_plans;
    if (!can_tree) {
        for (int32_t b = 0; b < B_actual; ++b) {
            const auto& e      = *entries[std::size_t(b)];
            const int32_t slot = e.active_slot;
            if (slot < 0 || slot >= max_running_) {
                throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
            }
            if (e.forced_token >= 0) continue;
            const int32_t req_T = std::clamp<int32_t>(e.spec_width, 1, kStepMaxTokens);
            if (req_T <= 1 || std::int64_t(e.position) + 2 > max_ctx) continue;

            const int32_t room_kd = static_cast<int32_t>(
                std::min<std::int64_t>(k::kDflashDraftSlots, std::int64_t(max_ctx) - e.position - 1));
            const int32_t cap_max =
                std::min({req_T - 1, room_kd,
                          rule ? std::max(rule->kmax, e.forced_count) : k::kDflashDraftSlots});
            int32_t df_k = 0;
            if (e.has_override_drafts) {
                const int32_t base_avail =
                    (e.max_valid_drafts >= 0) ? e.max_valid_drafts : e.forced_count;
                df_k = std::min(base_avail, cap_max);
            } else if (rt_.has_dflash() && e.enable_dflash) {
                const int32_t base_avail =
                    (e.max_valid_drafts >= 0)
                        ? std::min(slot_draft_count_[std::size_t(slot)], e.max_valid_drafts)
                        : slot_draft_count_[std::size_t(slot)];
                df_k = std::min(base_avail, cap_max);
            }
            int32_t lk_k = (!e.has_override_drafts && e.lookup_count > 0)
                               ? std::min(e.lookup_count, cap_max)
                               : 0;
            if (e.max_valid_drafts >= 0) {
                lk_k = std::min(lk_k, e.max_valid_drafts);
            }

            bool pick_lk = false;
            if (lk_k > 0) {
                if (df_k == 0) {
                    // Either --spec lookup (no DFlash2) or immediately after a confident lookup step.
                    pick_lk = !rt_.has_dflash() || (e.lookup_prob >= 0.40f);
                } else if (e.lookup_prob >= 0.88f) {
                    double e_lk = 0.0;
                    double p_lk = 1.0;
                    for (int32_t j = 0; j < lk_k; ++j) {
                        p_lk *= double(e.lookup_prob);
                        e_lk += p_lk;
                    }
                    double e_df = 0.0;
                    double p_df = 1.0;
                    for (int32_t j = 0; j < df_k; ++j) {
                        p_df *= double(slot_draft_expected_[std::size_t(slot)][std::size_t(j)]);
                        e_df += p_df;
                    }
                    // Only override soft DFlash2 on high-confidence verbatim copies/repetitions so
                    // short spurious n-gram matches never displace stronger DFlash2 soft proposals.
                    const double margin = (e.sampling.temperature <= 0.0f) ? 0.15 : 0.40;
                    pick_lk             = (e_lk > e_df + margin);
                }
            }
            slot_use_lookup[std::size_t(b)] = pick_lk ? 1u : 0u;
            const int32_t kd_b              = pick_lk ? lk_k : df_k;
            if (kd_b <= 0) continue;
            if (kd_b > max_kd_batch) max_kd_batch = kd_b;
            const int32_t forced_b =
                e.has_override_drafts ? std::clamp(e.forced_count, 0, kd_b) : 0;
            if (forced_b > max_forced_batch) max_forced_batch = forced_b;
            const int32_t eff_T = std::min(req_T, kd_b + 1);
            if (std::int64_t(e.position) + eff_T <= max_ctx && eff_T > static_T) {
                static_T = eff_T;
            }
        }

        primary_T = static_T;
        if (rule != nullptr && max_kd_batch >= 1) {
            const int32_t cap_kd = std::min(max_kd_batch, std::max(rule->kmax, max_forced_batch));
            std::array<double, kMaxBatchSeqs> run{};
            run.fill(1.0);
            int32_t chosen_k = 0;
            for (int32_t k = 0; k < cap_kd; ++k) {
                double sum_g     = 0.0;
                bool any_forced  = false;
                for (int32_t b = 0; b < B_actual; ++b) {
                    const auto& e      = *entries[std::size_t(b)];
                    if (e.forced_token >= 0) continue;
                    const int32_t slot = e.active_slot;
                    const bool use_lk  = slot_use_lookup[std::size_t(b)] != 0u;
                    int32_t avail_b    = 0;
                    if (e.has_override_drafts) {
                        avail_b = (e.max_valid_drafts >= 0) ? e.max_valid_drafts : e.forced_count;
                    } else if (use_lk) {
                        avail_b = e.lookup_count;
                        if (e.max_valid_drafts >= 0) avail_b = std::min(avail_b, e.max_valid_drafts);
                    } else if (rt_.has_dflash() && e.enable_dflash) {
                        avail_b = slot_draft_count_[std::size_t(slot)];
                        if (e.max_valid_drafts >= 0) avail_b = std::min(avail_b, e.max_valid_drafts);
                    }
                    const int32_t cap_b =
                        (e.spec_width > 1 && std::int64_t(e.position) + (k + 2) <= max_ctx)
                            ? std::min({avail_b, e.spec_width - 1,
                                        std::max(rule->kmax, e.forced_count)})
                            : 0;
                    if (k < cap_b) {
                        if (e.has_override_drafts && k < e.forced_count) {
                            any_forced = true;
                            sum_g += 1.0;
                        } else if (!e.has_override_drafts || e.override_keep_dflash_dists) {
                            const double exp_k =
                                use_lk ? double(e.lookup_prob)
                                       : double(slot_draft_expected_[std::size_t(slot)][std::size_t(k)]);
                            sum_g += run[std::size_t(b)] * exp_k;
                        }
                    }
                }
                if (!any_forced && sum_g / double(B_actual) < rule->tau) break;
                for (int32_t b = 0; b < B_actual; ++b) {
                    const auto& e      = *entries[std::size_t(b)];
                    const int32_t slot = e.active_slot;
                    const bool use_lk  = slot_use_lookup[std::size_t(b)] != 0u;
                    const double step_p =
                        (e.has_override_drafts && k < e.forced_count)
                            ? 1.0
                            : (use_lk ? double(e.lookup_prob)
                                      : double(slot_draft_conf_[std::size_t(slot)][std::size_t(k)]));
                    run[std::size_t(b)] *= step_p;
                }
                chosen_k = k + 1;
            }
            const int32_t kd = std::min(cap_kd, std::max({chosen_k, rule->kmin, max_forced_batch}));
            primary_T        = kd + 1;
        }

        slot_plans.resize(static_cast<std::size_t>(B_actual));
        for (int32_t b = 0; b < B_actual; ++b) {
            const auto& e      = *entries[std::size_t(b)];
            const int32_t slot = e.active_slot;
            SyncedSlotPlan sp{};
            const bool slot_lk = (primary_T > 1) && (e.forced_token < 0) &&
                                 !e.has_override_drafts && (slot_use_lookup[std::size_t(b)] != 0u) &&
                                 (e.lookup_count > 0) && (e.spec_width > 1);
            int32_t avail_drafts = 0;
            if (primary_T > 1 && e.forced_token < 0) {
                if (e.has_override_drafts) {
                    const int32_t cap =
                        (e.max_valid_drafts >= 0) ? e.max_valid_drafts : e.forced_count;
                    avail_drafts = std::min({cap, std::max<int32_t>(0, e.spec_width - 1),
                                             primary_T - 1,
                                             static_cast<int32_t>(k::kDflashDraftSlots)});
                } else if (slot_lk) {
                    avail_drafts = std::min({e.lookup_count,
                                             std::max<int32_t>(0, e.spec_width - 1),
                                             primary_T - 1});
                    if (e.max_valid_drafts >= 0) {
                        avail_drafts = std::min(avail_drafts, e.max_valid_drafts);
                    }
                } else if (e.enable_dflash && rt_.has_dflash()) {
                    avail_drafts = std::min({slot_draft_count_[std::size_t(slot)],
                                             std::max<int32_t>(0, e.spec_width - 1),
                                             primary_T - 1});
                    if (e.max_valid_drafts >= 0) {
                        avail_drafts = std::min(avail_drafts, e.max_valid_drafts);
                    }
                }
            }
            sp.use_lookup       = slot_lk ? 1u : 0u;
            sp.lookup_confident = (slot_lk && e.lookup_confident) ? 1u : 0u;
            sp.avail_drafts     = static_cast<uint8_t>(avail_drafts);
            sp.draft_kind =
                (!slot_lk && avail_drafts > 0 &&
                 (!e.has_override_drafts || e.override_keep_dflash_dists))
                    ? 1u
                    : 0u;
            for (int32_t j = 0; j < avail_drafts; ++j) {
                sp.drafts[j] =
                    e.has_override_drafts
                        ? e.override_drafts[std::size_t(j)]
                        : (slot_lk ? e.lookup_drafts[j]
                                   : slot_drafts_[std::size_t(slot)][std::size_t(j)]);
            }
            slot_plans[std::size_t(b)] = sp;
        }
    }

    // TP=2 lockstep: Rank 0 is authoritative for tree dispatch, verify width T, lookup/DFlash
    // source selection, draft tokens, and soft verification distributions so both ranks launch
    // identical collectives and accept identical token prefixes.
    if (comm::RdmaTransport* comm = rt_.comm(); comm != nullptr && comm->is_distributed()) {
        cudaStream_t s = rt_.stream();
        auto* dist_buf = static_cast<k::DraftDistribution*>(tp2_dists_stage_->data());
        constexpr std::size_t kMaxLinearDists =
            static_cast<std::size_t>(kMaxBatchSeqs) * k::kDflashDraftSlots;
        if (rt_.tp_rank() == 0) {
            std::uint32_t soft_dists = 0u;
            if (!can_tree) {
                for (int32_t b = 0; b < B_actual; ++b) {
                    const SyncedSlotPlan& sp = slot_plans[std::size_t(b)];
                    if (sp.draft_kind != 0u && sp.avail_drafts > 0u) {
                        const int32_t slot = entries[std::size_t(b)]->active_slot;
                        CUDA_CHECK(cudaMemcpyAsync(
                            dist_buf + soft_dists,
                            slot_draft_dists_dev_ + std::size_t(slot) * kStepMaxTokens,
                            sizeof(k::DraftDistribution) * std::size_t(sp.avail_drafts),
                            cudaMemcpyDeviceToHost, s));
                        soft_dists += sp.avail_drafts;
                    }
                }
                if (soft_dists > 0u) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                }
            }
            Tp2GroupHeader hdr{};
            hdr.use_tree   = can_tree ? 1u : 0u;
            hdr.primary_T  = primary_T;
            hdr.count      = can_tree ? 0u : static_cast<std::uint32_t>(B_actual);
            hdr.soft_dists = soft_dists;
            if (hdr.count == 0u) {
                comm->send_control(&hdr, sizeof(hdr));
            } else {
                const std::size_t plan_bytes =
                    static_cast<std::size_t>(hdr.count) * sizeof(SyncedSlotPlan);
                const std::size_t dist_bytes =
                    static_cast<std::size_t>(soft_dists) * sizeof(k::DraftDistribution);
                std::vector<std::uint8_t> wire(sizeof(hdr) + plan_bytes + dist_bytes);
                std::memcpy(wire.data(), &hdr, sizeof(hdr));
                std::memcpy(wire.data() + sizeof(hdr), slot_plans.data(), plan_bytes);
                if (dist_bytes > 0u) {
                    std::memcpy(wire.data() + sizeof(hdr) + plan_bytes, dist_buf, dist_bytes);
                }
                comm->send_control(wire.data(), wire.size());
            }
        } else {
            Tp2GroupHeader hdr{};
            comm->recv_control(&hdr, sizeof(hdr));
            const bool r0_tree = (hdr.use_tree != 0u);
            if (r0_tree != can_tree) {
                spdlog::warn("[tp2-lockstep] tree dispatch mismatch B={}: r0={} vs r1={}; adopting r0",
                             B_actual, r0_tree, can_tree);
            }
            if (r0_tree) {
                if (entries.size() != 1u) {
                    throw std::runtime_error("BatchStepRunner: TP=2 tree dispatch requires B == 1");
                }
                can_tree = true;
            } else {
                if (hdr.primary_T < 1 || hdr.primary_T > kStepMaxTokens ||
                    hdr.count != static_cast<std::uint32_t>(B_actual)) {
                    throw std::runtime_error(
                        "BatchStepRunner: TP=2 lockstep header invalid (T=" +
                        std::to_string(hdr.primary_T) + ", count=" + std::to_string(hdr.count) +
                        ", B=" + std::to_string(B_actual) + ")");
                }
                std::vector<SyncedSlotPlan> r0_plans(hdr.count);
                if (hdr.count > 0u) {
                    comm->recv_control(r0_plans.data(),
                                       static_cast<std::size_t>(hdr.count) * sizeof(SyncedSlotPlan));
                }
                std::uint32_t expected_soft = 0u;
                for (int32_t b = 0; b < B_actual; ++b) {
                    const SyncedSlotPlan& sp = r0_plans[std::size_t(b)];
                    const int32_t slot       = entries[std::size_t(b)]->active_slot;
                    if (slot < 0 || slot >= max_running_ || sp.use_lookup > 1u ||
                        sp.lookup_confident > 1u || sp.draft_kind > 1u ||
                        sp.avail_drafts > static_cast<uint8_t>(k::kDflashDraftSlots) ||
                        static_cast<int32_t>(sp.avail_drafts) >= hdr.primary_T) {
                        throw std::runtime_error(
                            "BatchStepRunner: TP=2 lockstep per-row plan out of bounds");
                    }
                    if (sp.draft_kind != 0u && sp.avail_drafts > 0u) {
                        expected_soft += sp.avail_drafts;
                    }
                }
                if (hdr.soft_dists != expected_soft || hdr.soft_dists > kMaxLinearDists) {
                    throw std::runtime_error(
                        "BatchStepRunner: TP=2 lockstep soft_dists mismatch (got=" +
                        std::to_string(hdr.soft_dists) + ", expected=" +
                        std::to_string(expected_soft) + ")");
                }
                if (hdr.soft_dists > 0u) {
                    comm->recv_control(dist_buf,
                                       static_cast<std::size_t>(hdr.soft_dists) *
                                           sizeof(k::DraftDistribution));
                    std::uint32_t off = 0u;
                    for (int32_t b = 0; b < B_actual; ++b) {
                        const SyncedSlotPlan& sp = r0_plans[std::size_t(b)];
                        if (sp.draft_kind != 0u && sp.avail_drafts > 0u) {
                            const int32_t slot = entries[std::size_t(b)]->active_slot;
                            CUDA_CHECK(cudaMemcpyAsync(
                                slot_draft_dists_dev_ + std::size_t(slot) * kStepMaxTokens,
                                dist_buf + off,
                                sizeof(k::DraftDistribution) * std::size_t(sp.avail_drafts),
                                cudaMemcpyHostToDevice, s));
                            off += sp.avail_drafts;
                        }
                    }
                }
                if (!can_tree && !r0_plans.empty()) {
                    const bool t_diff = (hdr.primary_T != primary_T);
                    int32_t plan_diffs = 0;
                    int32_t first_diff_b = -1;
                    for (std::size_t b = 0; b < r0_plans.size(); ++b) {
                        if (std::memcmp(&r0_plans[b], &slot_plans[b], sizeof(SyncedSlotPlan)) != 0) {
                            if (first_diff_b < 0) first_diff_b = static_cast<int32_t>(b);
                            ++plan_diffs;
                        }
                    }
                    if (t_diff || plan_diffs != 0) {
                        const int32_t db = first_diff_b >= 0 ? first_diff_b : 0;
                        const int32_t dslot = entries[std::size_t(db)]->active_slot;
                        const int32_t dpos  = entries[std::size_t(db)]->position;
                        spdlog::warn(
                            "[tp2-lockstep] batch plan mismatch B={}/{}: r0_T={} r1_T={} "
                            "plan_diffs={} first_b={} slot={} pos={} r0(lk={},n={},d0={}) "
                            "r1(lk={},n={},d0={}); adopting rank 0",
                            B_actual, B_bucket, hdr.primary_T, primary_T, plan_diffs, db, dslot,
                            dpos,
                            r0_plans[std::size_t(db)].use_lookup,
                            r0_plans[std::size_t(db)].avail_drafts,
                            r0_plans[std::size_t(db)].drafts[0],
                            slot_plans[std::size_t(db)].use_lookup,
                            slot_plans[std::size_t(db)].avail_drafts,
                            slot_plans[std::size_t(db)].drafts[0]);
                    }
                }
                can_tree   = false;
                primary_T  = hdr.primary_T;
                slot_plans = std::move(r0_plans);
            }
        }
    }

    if (can_tree) {
        execute_tree_step(*entries[0], outputs[orig_indices[0]]);
        return;
    }

    // Coalesce all entries whose context window fits `primary_T` into one forward pass so mixed
    // tail/checkpoint spec_widths never trigger multiple 40-layer forward passes per step.
    std::vector<const BatchDecodeEntry*> g_main, g_fallback;
    std::vector<SyncedSlotPlan> sp_main, sp_fallback;
    std::vector<std::size_t> i_main, i_fallback;
    g_main.reserve(entries.size());
    sp_main.reserve(entries.size());
    i_main.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = *entries[i];
        if (primary_T == 1 || (std::int64_t(e.position) + primary_T <= max_ctx)) {
            g_main.push_back(&e);
            sp_main.push_back(slot_plans[i]);
            i_main.push_back(orig_indices[i]);
        } else {
            g_fallback.push_back(&e);
            sp_fallback.push_back(SyncedSlotPlan{});
            i_fallback.push_back(orig_indices[i]);
        }
    }

    const bool defer_main = defer_tail && g_fallback.empty();
    if (!g_main.empty()) {
        execute_bucket(g_main, sp_main, primary_T, i_main, loop_cfg, outputs, defer_main,
                       t_step_begin);
    }
    if (!g_fallback.empty()) {
        execute_bucket(g_fallback, sp_fallback, 1, i_fallback, loop_cfg, outputs, defer_tail,
                       t_step_begin);
    }
}

std::vector<BatchDecodeOutput> BatchStepRunner::step(std::span<const BatchDecodeEntry> entries,
                                                     bool defer_tail) {
    if (entries.empty()) return {};
    if (static_cast<int32_t>(entries.size()) > max_running_) {
        throw std::invalid_argument("BatchStepRunner::step: batch exceeds max_running");
    }

    const auto t_step_begin = std::chrono::steady_clock::now();
    // Harvest any deferred tail (next_drafts, draft_conf, draft_conf_expected) before selecting T.
    finish_pending_tail();

    std::vector<BatchDecodeOutput> outputs(entries.size());

    // Partition entries by normalized loop config (depth, cd_omega, cd_ref_first) in deterministic
    // order of first appearance so Rank 0 and Rank 1 execute identical sub-batches.
    struct LoopGroup {
        std::uint64_t key = 0;
        ResolvedLoopParameters cfg{};
        std::vector<const BatchDecodeEntry*> ptrs;
        std::vector<std::size_t> orig_indices;
    };
    std::vector<LoopGroup> groups;
    groups.reserve(4);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const ResolvedLoopParameters lp = resolve_entry_loop(rt_, entries[i].loop);
        const std::uint64_t key         = lp.cache_key();
        LoopGroup* target               = nullptr;
        for (auto& g : groups) {
            if (g.key == key) {
                target = &g;
                break;
            }
        }
        if (target == nullptr) {
            groups.push_back(LoopGroup{key, lp, {}, {}});
            target = &groups.back();
        }
        target->ptrs.push_back(&entries[i]);
        target->orig_indices.push_back(i);
    }

    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const bool defer_group = defer_tail && (gi + 1 == groups.size());
        step_uniform_group(groups[gi].ptrs, groups[gi].orig_indices, groups[gi].cfg, outputs,
                           defer_group, t_step_begin);
    }
    return outputs;
}

}  // namespace qwengine::model
