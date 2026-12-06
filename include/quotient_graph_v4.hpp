#pragma once

// ============================================================================
// NeoWGA v4.0 — Stage 1: Global Bidirected Quotient Graph Decomposer &
//                        Topological Retrotransposed Pseudogene Filter
//
// Core First-Principles Innovations over `v3.1` (`pan_pillar_partition_v3.hpp`):
//   1. Eliminates Sequential `exact_cov` Species-Wave Lock-In + Phase A/B/C +
//      565k-Row Post-Hoc Stitcher:
//      Simultaneously streams all 4,096 `.avian4b` 3-alphabet Open Syncmer buckets
//      into a global bidirected homology multigraph across all N species.
//   2. Unannotated Topological Retrotransposed Pseudogene Excision:
//      Detects chains where >= 2 consecutive coding/conserved anchor clusters
//      separated by spliceosomal introns (`delta_spliced in [85 bp, 60 kb]`) in one
//      genome collapse to `delta_collapsed <= 24 bp` in the partner genome without
//      flanking non-coding synteny -> excises the intronless cDNA decoy edge AND
//      records the pseudogene span in `retro_pseudogene_mask`!
//   3. Native `1-to-Many` Co-Ortholog Retention (`copy_rank = 0..2`):
//      Distinguishes true tandem / whole-locus gene duplications from off-synteny
//      single-domain paralog decoys, carrying up to `MAX_V4_COPIES_PER_SP = 3`
//      homologous copies per species natively inside a single `QuotientRoomV4`.
//   4. 3-Way Triangle Consistency + Endogenous `SyncBarrierV4` Co-Decomposition:
//      Synchronizes room boundaries globally across all N genomes at pan-species
//      single-copy barriers (shifted out of coding/UCE interiors) and projects
//      missing barriers across chain coordinates so primary (`copy_rank = 0`)
//      intervals are 100% pairwise disjoint with ZERO wave privilege!
// ============================================================================

#include "avian4b_syncmer_io.hpp"
#include "pan_pillar_partition_v3.hpp"
#include "phys_scale_v4.hpp"
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

namespace avian {

static constexpr uint32_t MAX_V4_COPIES_PER_SP = 3u;
// Assembly-structure constant (NOT genome-size scaled): scaffolds shorter than this are gap-filling assembly
// fragments that may legitimately carry an ortholog outside the macro-syntenic chromosome corridor.
// Shared by Stage 1 (corridor shield) and Stage 2 Pass-2A (corridor compatibility) so both use one definition.
static constexpr uint32_t GAPFILL_SCAFFOLD_MAX_BP = 140000u;

// Stage-1 topology options.
//   force_sparse_topology: never use the `N <= 16` all-pairs candidate graph nor the small-N extra-medoid
//   augmentation, so the exact sparse O(N) topology used at B10K scale (medoids + sisters + reps) is
//   exercised and auditable at any N (e.g. 10-bird and S48 regression gates).
struct QuotientGraphOptionsV4 {
    bool force_sparse_topology = false;
};

// Strict mathematical total order on intrinsic assembly quality (`100%` species-order invariant!)
inline bool v4_qc_strictly_better(const Genome& ga, const Genome& gb) noexcept {
    if (ga.qc.quality_weight != gb.qc.quality_weight) return ga.qc.quality_weight > gb.qc.quality_weight;
    if (ga.qc.contig_n50 != gb.qc.contig_n50)         return ga.qc.contig_n50 > gb.qc.contig_n50;
    if (ga.contigs.size() != gb.contigs.size())       return ga.contigs.size() < gb.contigs.size();
    if (ga.total_bp != gb.total_bp)                   return ga.total_bp > gb.total_bp;
    return ga.name < gb.name;
}

struct QuotientAnchorKnotV4 {
    uint32_t pos_u  = 0;
    uint32_t pos_v  = 0;
    uint8_t  gt     = 0; // 0=Exact21, 1=RY24, 2=AA6Frame
    uint8_t  in_uce = 0;
    uint8_t  phase_u = 0;
    uint8_t  phase_v = 0;
    uint16_t weight = 10;
};

struct BidirChainEdgeV4 {
    int      sp_u   = 0; // canonically oriented so `v4_qc_strictly_better(u, v)`
    uint32_t ctg_u  = 0;
    uint32_t lo_u   = 0;
    uint32_t hi_u   = 0;

    int      sp_v   = 0;
    uint32_t ctg_v  = 0;
    uint32_t lo_v   = 0;
    uint32_t hi_v   = 0;

    char     strand = '+'; // relative strand between u and v
    int32_t  score  = 0;
    int64_t  ctg_pair_sc = 0; // total contig-pair macro-synteny score on `(ctg_u, ctg_v)`
    uint16_t n_seeds = 0;
    uint16_t n_aa_seeds = 0;
    uint16_t n_uce_seeds = 0;
    uint16_t tri_support = 0;
    uint8_t  copy_rank_v_for_u = 0; // 0 = primary 1-to-1 ortholog, 1..2 = true co-ortholog copy in v
    uint8_t  copy_rank_u_for_v = 0; // 0 = primary 1-to-1 ortholog, 1..2 = true co-ortholog copy in u
    bool     has_flank_syn     = false;
    bool     has_shared_introns = false;
    bool     pruned = false;

    std::vector<QuotientAnchorKnotV4> knots;
};

struct RoomMemberV4 {
    int      sp        = 0;
    uint32_t ctg       = 0;
    uint32_t start     = 0;
    uint32_t end       = 0;
    char     strand    = '+'; // consistent global orientation inside this `QuotientRoomV4`
    uint8_t  copy_rank = 0;   // `0` = primary ortholog, `1..2` = tandem/duplicated co-ortholog!
    float    copy_conf = 1.0f;
    bool     has_uce   = false;
    bool     has_aa_orf = false;
    bool     is_scaf_frag = false; // secondary non-overlapping draft scaffold fragment (`copy_rank == 0`)
};

struct QuotientRoomV4 {
    uint32_t room_id = 0;
    bool     contains_uce = false;
    bool     contains_coding_aa = false;
    bool     contains_duplication = false;
    std::vector<RoomMemberV4> members;
    // Retained anchor knots projected between room member indices `(mem_i, mem_j)` to guide Stage 2/3!
    struct RoomSeedHint {
        uint16_t mem_a = 0;
        uint16_t mem_b = 0;
        uint32_t rel_a = 0; // 0-based forward offset inside `members[mem_a]`'s oriented slice
        uint32_t rel_b = 0; // 0-based forward offset inside `members[mem_b]`'s oriented slice
        uint8_t  gt    = 0;
        uint8_t  in_uce = 0;
    };
    std::vector<RoomSeedHint> seed_hints;
};

struct QuotientGraphResultV4 {
    DivergenceModel                                             div_model;
    std::vector<QuotientRoomV4>                                 rooms;
    // Per `(sp, ctg)` sorted excised retrotransposed pseudogene intervals `[lo, hi)`
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> retro_pseudogene_mask;
    size_t                                                      sparse_edges_count = 0;
    size_t                                                      total_chains_kept  = 0;
    size_t                                                      excised_retro_pseudogenes = 0;
    size_t                                                      retained_coortholog_edges = 0;
    size_t                                                      sync_barriers_placed = 0;
    bool                                                        sparse_topology = false;
    // Truth-free Stage-1 quality metric: primary syntenic anchor pairs whose two ends land in DIFFERENT rooms
    uint64_t                                                    anchor_pairs_total = 0;
    uint64_t                                                    anchor_pairs_torn  = 0;
};

// Build species-order-invariant divergence & sparse O(N) homology candidate topology from `.avian4b` bundles
inline DivergenceModel build_divergence_model_v4(const std::vector<Avian4Bundle>& bundles, bool small_n_dense_medoids = true) {
    const size_t N = bundles.size();
    DivergenceModel dm;
    dm.N = N;
    dm.legacy_on2 = false;
    if (N == 0) return dm;

    constexpr size_t K_SKETCH = 4096u;
    constexpr size_t MAX_MEDOIDS = 32u;
    constexpr double CLADE_THRESH = 0.038;

    std::vector<std::vector<uint64_t>> sketches(N);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        std::vector<uint64_t> hashed;
        hashed.reserve(K_SKETCH * 4u);
        for (size_t b = 0; b < NUM_AV4_BUCKETS; b += 8u) {
            Avian4BucketCursor cur = open_avian4_bucket(bundles[s], b);
            size_t taken = 0;
            while (cur.valid && taken < 24u) {
                if (av4_copy_mult(cur.meta8) <= 2u) {
                    hashed.push_back(av4_splitmix64(cur.key));
                    ++taken;
                }
                cur.advance();
            }
        }
        if (hashed.size() > K_SKETCH) {
            std::nth_element(hashed.begin(), hashed.begin() + K_SKETCH, hashed.end());
            hashed.resize(K_SKETCH);
        }
        std::sort(hashed.begin(), hashed.end());
        hashed.erase(std::unique(hashed.begin(), hashed.end()), hashed.end());
        sketches[s] = std::move(hashed);
    }

    std::vector<size_t> order_by_qc(N);
    std::iota(order_by_qc.begin(), order_by_qc.end(), 0u);
    std::sort(order_by_qc.begin(), order_by_qc.end(), [&](size_t a, size_t b) {
        return v4_qc_strictly_better(bundles[a].genome, bundles[b].genome);
    });

    dm.medoid_slot.assign(N, -1);
    for (size_t s : order_by_qc) {
        if (dm.medoids.size() >= MAX_MEDOIDS) break;
        if (dm.medoids.empty()) {
            dm.medoid_slot[s] = 0;
            dm.medoids.push_back(static_cast<int>(s));
            continue;
        }
        double min_d = 1.0;
        for (int m_sp : dm.medoids) {
            double d = mash_div_from_sorted_sketches(sketches[s], sketches[static_cast<size_t>(m_sp)], K_SKETCH);
            if (d < min_d) min_d = d;
        }
        if (min_d >= CLADE_THRESH) {
            dm.medoid_slot[s] = static_cast<int>(dm.medoids.size());
            dm.medoids.push_back(static_cast<int>(s));
        }
    }
    if (N <= 16u && small_n_dense_medoids) {
        for (size_t s : order_by_qc) {
            if (dm.medoid_slot[s] >= 0 || dm.medoids.size() >= MAX_MEDOIDS) continue;
            double min_d = 1.0;
            for (int m_sp : dm.medoids) {
                double d = mash_div_from_sorted_sketches(sketches[s], sketches[static_cast<size_t>(m_sp)], K_SKETCH);
                if (d < min_d) min_d = d;
            }
            if (min_d >= 0.012) {
                dm.medoid_slot[s] = static_cast<int>(dm.medoids.size());
                dm.medoids.push_back(static_cast<int>(s));
            }
        }
    }

    const size_t R = dm.medoids.size();
    dm.sp_to_med_div.assign(N, std::vector<double>(R, 0.0));
    dm.clade_of.assign(N, 0);
    dm.rep_of.assign(N, 0);

    #pragma omp parallel for schedule(static)
    for (size_t s = 0; s < N; ++s) {
        double best_d = 1e9;
        int best_c = 0;
        for (size_t m = 0; m < R; ++m) {
            size_t m_sp = static_cast<size_t>(dm.medoids[m]);
            double d = (s == m_sp) ? 0.0 : mash_div_from_sorted_sketches(sketches[s], sketches[m_sp], K_SKETCH);
            dm.sp_to_med_div[s][m] = d;
            if (d < best_d) { best_d = d; best_c = static_cast<int>(m); }
        }
        if (dm.medoid_slot[s] >= 0) best_c = dm.medoid_slot[s];
        dm.clade_of[s] = best_c;
        dm.rep_of[s] = dm.medoids[static_cast<size_t>(best_c)];
    }

    dm.clade_members.resize(R);
    for (size_t s = 0; s < N; ++s) {
        dm.clade_members[static_cast<size_t>(dm.clade_of[s])].push_back(static_cast<int>(s));
    }

    dm.sisters_of.resize(N);
    dm.peer_divs.resize(N);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        std::vector<std::pair<double, int>> cands;
        cands.reserve(N);
        for (size_t v = 0; v < N; ++v) {
            if (v == s) continue;
            if (N > 64u && dm.clade_of[v] != dm.clade_of[s] &&
                dm.sp_to_med_div[s][static_cast<size_t>(dm.clade_of[v])] > 0.18) {
                continue;
            }
            double d = mash_div_from_sorted_sketches(sketches[s], sketches[v], K_SKETCH);
            cands.push_back({d, static_cast<int>(v)});
        }
        std::sort(cands.begin(), cands.end());
        size_t keep_k = std::min<size_t>(4u, cands.size());
        for (size_t k = 0; k < keep_k; ++k) {
            dm.sisters_of[s].push_back(cands[k].second);
            dm.peer_divs[s].push_back(cands[k]);
        }
    }
    return dm;
}

namespace detail_v4 {

struct RawPairHitV4 {
    uint32_t ctg_u  = 0;
    uint32_t pos_u  = 0;
    uint32_t ctg_v  = 0;
    uint32_t pos_v  = 0;
    uint8_t  is_minus = 0;
    uint8_t  gt     = 0;
    uint8_t  in_uce = 0;
    uint8_t  phase_pack = 0; // `(phase_u << 2) | phase_v`
    uint16_t weight = 10;
};

struct SyncPillarObsV4 {
    uint16_t sp  = 0;
    uint32_t ctg = 0;
    uint32_t pos = 0;
    uint8_t  rc  = 0;
};

struct SyncPillarCandV4 {
    uint64_t hash = 0;
    double   qc_sum = 0.0;
    std::vector<SyncPillarObsV4> obs;
};

inline void merge_intervals_inplace_v4(std::vector<std::pair<uint32_t, uint32_t>>& ivs, uint32_t pad_merge = 0u) {
    if (ivs.size() <= 1u) return;
    std::sort(ivs.begin(), ivs.end());
    size_t w = 0;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].first <= ivs[w].second + pad_merge) {
            ivs[w].second = std::max(ivs[w].second, ivs[i].second);
        } else {
            ivs[++w] = ivs[i];
        }
    }
    ivs.resize(w + 1u);
}

// Sparse colinear multi-exon / synteny chainer on a single `(ctg_u, ctg_v, is_minus)` group
inline void chain_pair_ctg_hits_v4(
    int sp_u, uint32_t ctg_u, uint32_t len_u,
    int sp_v, uint32_t ctg_v, uint32_t len_v,
    bool is_minus,
    std::vector<RawPairHitV4>& hits,
    std::vector<BidirChainEdgeV4>& out_chains
) {
    if (hits.size() < 2u) return;
    std::sort(hits.begin(), hits.end(), [](const RawPairHitV4& a, const RawPairHitV4& b) {
        if (a.pos_u != b.pos_u) return a.pos_u < b.pos_u;
        if (a.pos_v != b.pos_v) return a.pos_v < b.pos_v;
        return a.gt < b.gt;
    });

    // Deduplicate near-identical overlapping syncmers (`du < 6 && dv < 6`) keeping max weight & UCE/AA flags
    size_t w = 0;
    for (size_t i = 1; i < hits.size(); ++i) {
        int64_t du = static_cast<int64_t>(hits[i].pos_u) - static_cast<int64_t>(hits[w].pos_u);
        int64_t dv = std::abs(static_cast<int64_t>(hits[i].pos_v) - static_cast<int64_t>(hits[w].pos_v));
        if (du < 6 && dv < 6) {
            hits[w].weight = std::max(hits[w].weight, hits[i].weight);
            hits[w].in_uce |= hits[i].in_uce;
            if (hits[i].gt == 2u) { hits[w].gt = 2u; hits[w].phase_pack = hits[i].phase_pack; }
        } else {
            hits[++w] = hits[i];
        }
    }
    hits.resize(w + 1u);
    const size_t M = hits.size();
    if (M < 2u) return;

    std::vector<int32_t> dp(M, 0);
    std::vector<int32_t> prv(M, -1);
    std::vector<uint8_t> used(M, 0u);

    const int64_t MAX_SPAN_GAP = static_cast<int64_t>(phys_bp(65000u)); // giant spliceosomal introns (65 kb avian, x phys scale)
    constexpr size_t  BAND_LOOKBACK = 1600u; // bridges dense high-GC microchromosome repeat specks!

    auto fast_log2_u32 = [](uint32_t x) noexcept -> float {
        union { float f; uint32_t u; } v{static_cast<float>(x)};
        int32_t e = static_cast<int32_t>((v.u >> 23) & 0xFFu) - 127;
        float m = static_cast<float>(v.u & 0x7FFFFFu) * (1.0f / 8388608.0f); // in [0, 1)
        return static_cast<float>(e) + m * (1.346f - 0.346f * m);
    };

    // O(1) 8-kb quantized diagonal corridor cache (`4,096` slots) so high-scoring syntenic chains
    // NEVER break across `2..65 kb` high-GC microchromosomal introns even when `> 1,600` off-diagonal specks intervene!
    std::array<int32_t, 4096> diag_tip;
    diag_tip.fill(-1);
    auto diag_bucket_of = [&](size_t idx) noexcept -> uint32_t {
        int64_t dv = is_minus
            ? (static_cast<int64_t>(hits[idx].pos_u) + static_cast<int64_t>(hits[idx].pos_v))
            : (static_cast<int64_t>(hits[idx].pos_u) - static_cast<int64_t>(hits[idx].pos_v));
        return static_cast<uint32_t>((dv >> 13) & 4095LL);
    };

    for (size_t i = 0; i < M; ++i) {
        int32_t base_s = static_cast<int32_t>(hits[i].weight) * 10;
        int32_t best_s = base_s;
        int32_t best_j = -1;
        size_t j_lim = (i > BAND_LOOKBACK) ? (i - BAND_LOOKBACK) : 0u;

        auto try_pred = [&](size_t j) noexcept {
            int64_t du = static_cast<int64_t>(hits[i].pos_u) - static_cast<int64_t>(hits[j].pos_u);
            if (du <= 0 || du > MAX_SPAN_GAP) return;
            int64_t dv = is_minus
                ? (static_cast<int64_t>(hits[j].pos_v) - static_cast<int64_t>(hits[i].pos_v))
                : (static_cast<int64_t>(hits[i].pos_v) - static_cast<int64_t>(hits[j].pos_v));
            if (dv <= 0 || dv > MAX_SPAN_GAP) return;

            int32_t gain = base_s;
            if (du < 24 && dv < 24) {
                gain = static_cast<int32_t>((base_s * std::min(du, dv)) / 24);
            }
            int64_t dd = std::abs(du - dv);
            int64_t dmax = std::max(du, dv);
            int32_t gap_pen = 0;
            if (dd > 0) {
                float lg = fast_log2_u32(static_cast<uint32_t>(1 + dd));
                gap_pen += static_cast<int32_t>(11.0f * lg + 0.0018f * static_cast<float>(dd));
            }
            if (dmax > 250) {
                gap_pen += static_cast<int32_t>(4.5f * (fast_log2_u32(static_cast<uint32_t>(dmax)) - 7.9658f));
            }
            int32_t cand = dp[j] + gain - gap_pen;
            if (cand > best_s) {
                best_s = cand;
                best_j = static_cast<int32_t>(j);
            }
        };

        for (size_t j = i; j-- > j_lim;) {
            int64_t du = static_cast<int64_t>(hits[i].pos_u) - static_cast<int64_t>(hits[j].pos_u);
            if (du <= 0) continue;
            if (du > MAX_SPAN_GAP) break;
            try_pred(j);
        }
        const uint32_t db_i = diag_bucket_of(i);
        for (int doff = -2; doff <= 2; ++doff) {
            int32_t tj = diag_tip[(db_i + static_cast<uint32_t>(doff)) & 4095u];
            if (tj >= 0 && static_cast<size_t>(tj) < j_lim) {
                try_pred(static_cast<size_t>(tj));
            }
        }
        dp[i] = best_s;
        prv[i] = best_j;
        int32_t& slot = diag_tip[db_i];
        if (slot < 0 || best_s >= dp[static_cast<size_t>(slot)] ||
            (static_cast<int64_t>(hits[i].pos_u) - static_cast<int64_t>(hits[static_cast<size_t>(slot)].pos_u)) > MAX_SPAN_GAP) {
            slot = static_cast<int32_t>(i);
        }
    }

    std::vector<size_t> order(M);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (dp[a] != dp[b]) return dp[a] > dp[b];
        return a < b;
    });

    const bool short_contig_involved = (len_u <= 60000u || len_v <= 60000u);
    const int32_t min_chain_score = short_contig_involved ? 320 : 460;

    std::vector<size_t> chain_idx;
    for (size_t end_i : order) {
        if (used[end_i] || dp[end_i] < min_chain_score) continue;
        chain_idx.clear();
        int32_t cur = static_cast<int32_t>(end_i);
        bool hit_used = false;
        while (cur >= 0) {
            if (used[static_cast<size_t>(cur)]) { hit_used = true; break; }
            chain_idx.push_back(static_cast<size_t>(cur));
            cur = prv[static_cast<size_t>(cur)];
        }
        if (chain_idx.size() < 2u) continue;
        std::reverse(chain_idx.begin(), chain_idx.end());

        // Recompute standalone sub-chain score if truncated at an already-claimed anchor
        int32_t sub_sc = static_cast<int32_t>(hits[chain_idx[0]].weight) * 10;
        if (hit_used) {
            for (size_t k = 1; k < chain_idx.size(); ++k) {
                const auto& a = hits[chain_idx[k - 1u]];
                const auto& b = hits[chain_idx[k]];
                int64_t du = static_cast<int64_t>(b.pos_u) - static_cast<int64_t>(a.pos_u);
                int64_t dv = is_minus
                    ? (static_cast<int64_t>(a.pos_v) - static_cast<int64_t>(b.pos_v))
                    : (static_cast<int64_t>(b.pos_v) - static_cast<int64_t>(a.pos_v));
                int32_t gain = static_cast<int32_t>(b.weight) * 10;
                if (du < 24 && dv < 24) gain = static_cast<int32_t>((gain * std::min(du, dv)) / 24);
                int64_t dd = std::abs(du - dv);
                int32_t pen = (dd > 0) ? static_cast<int32_t>(11.0 * std::log2(1.0 + static_cast<double>(dd))) : 0;
                sub_sc += gain - pen;
            }
            if (sub_sc < min_chain_score) continue;
        } else {
            sub_sc = dp[end_i];
        }

        uint32_t u0 = hits[chain_idx.front()].pos_u;
        uint32_t u1 = std::min(len_u, hits[chain_idx.back()].pos_u + 27u);
        uint32_t v0 = is_minus ? hits[chain_idx.back()].pos_v : hits[chain_idx.front()].pos_v;
        uint32_t v1 = std::min(len_v, (is_minus ? hits[chain_idx.front()].pos_v : hits[chain_idx.back()].pos_v) + 27u);
        if (u1 <= u0 + 20u || v1 <= v0 + 20u) continue;

        // Bound chain score density by physical non-redundant span so compact VNTR satellites cannot inflate `score`!
        int32_t span_cap = static_cast<int32_t>(std::min(u1 - u0, v1 - v0)) * 2 + 160;
        if (sub_sc > span_cap) sub_sc = span_cap;
        if (sub_sc < min_chain_score) continue;

        for (size_t idx : chain_idx) used[idx] = 1u;

        BidirChainEdgeV4 ce;
        ce.sp_u   = sp_u;
        ce.ctg_u  = ctg_u;
        ce.lo_u   = u0;
        ce.hi_u   = u1;
        ce.sp_v   = sp_v;
        ce.ctg_v  = ctg_v;
        ce.lo_v   = v0;
        ce.hi_v   = v1;
        ce.strand = is_minus ? '-' : '+';
        ce.score  = sub_sc;
        ce.n_seeds = static_cast<uint16_t>(std::min<size_t>(65535u, chain_idx.size()));
        ce.knots.reserve(chain_idx.size());

        for (size_t idx : chain_idx) {
            const auto& h = hits[idx];
            if (h.gt == 2u) ++ce.n_aa_seeds;
            if (h.in_uce)   ++ce.n_uce_seeds;
            ce.knots.push_back(QuotientAnchorKnotV4{
                h.pos_u, h.pos_v, h.gt, h.in_uce,
                static_cast<uint8_t>((h.phase_pack >> 2) & 3u),
                static_cast<uint8_t>(h.phase_pack & 3u),
                h.weight
            });
        }
        out_chains.push_back(std::move(ce));
    }
}

// Detect whether a chain exhibits spliceosomal intron collapse (`retrotransposed mRNA pseudogene`):
// Returns: `0` = normal orthologous/paralogous chain,
//          `1` = `u` side is intron-collapsed retro-pseudogene (`v` is spliced parent),
//          `2` = `v` side is intron-collapsed retro-pseudogene (`u` is spliced parent).
inline int detect_intron_collapsed_retro_pseudogene_v4(
    const BidirChainEdgeV4& e,
    bool u_has_flanking_synteny,
    bool v_has_flanking_synteny,
    bool* out_has_shared_introns = nullptr
) noexcept {
    if (out_has_shared_introns) *out_has_shared_introns = false;
    if (e.knots.size() < 3u) return 0;
    const bool is_minus = (e.strand == '-');
    uint32_t collapsed_in_u = 0, collapsed_in_v = 0;
    uint32_t max_intron_v = 0, max_intron_u = 0;
    uint32_t max_gap_u = 0, max_gap_v = 0;
    uint32_t normal_introns_both = 0;

    for (size_t k = 1; k < e.knots.size(); ++k) {
        const auto& a = e.knots[k - 1u];
        const auto& b = e.knots[k];
        int64_t du = static_cast<int64_t>(b.pos_u) - static_cast<int64_t>(a.pos_u);
        int64_t dv = is_minus
            ? (static_cast<int64_t>(a.pos_v) - static_cast<int64_t>(b.pos_v))
            : (static_cast<int64_t>(b.pos_v) - static_cast<int64_t>(a.pos_v));
        if (du <= 0 || dv <= 0) continue;

        // Subtract seed length (`~24 bp`) to measure true inter-seed gap (`intron_len` vs `0 bp` exon-exon junction!)
        int64_t gap_u = std::max<int64_t>(0, du - 24);
        int64_t gap_v = std::max<int64_t>(0, dv - 24);
        max_gap_u = std::max<uint32_t>(max_gap_u, static_cast<uint32_t>(gap_u));
        max_gap_v = std::max<uint32_t>(max_gap_v, static_cast<uint32_t>(gap_v));

        if (gap_u >= 120 && gap_v >= 120 && std::min(gap_u, gap_v) * 3 >= std::max(gap_u, gap_v)) {
            ++normal_introns_both;
        }
        const bool coding_junc = (a.gt == 2u || b.gt == 2u || e.n_aa_seeds >= 4u);
        // Intron present in `v` (`>= 120 bp`) completely collapsed in `u` (`<= 28 bp` coding exon-exon junction)!
        if (coding_junc && gap_v >= 120 && gap_u <= 28 && gap_v >= gap_u * 5 + 90) {
            ++collapsed_in_u;
            max_intron_v = std::max<uint32_t>(max_intron_v, static_cast<uint32_t>(gap_v));
        }
        // Intron present in `u` (`>= 120 bp`) completely collapsed in `v` (`<= 28 bp` coding exon-exon junction)!
        if (coding_junc && gap_u >= 120 && gap_v <= 28 && gap_u >= gap_v * 5 + 90) {
            ++collapsed_in_v;
            max_intron_u = std::max<uint32_t>(max_intron_u, static_cast<uint32_t>(gap_u));
        }
    }

    if (out_has_shared_introns) *out_has_shared_introns = (normal_introns_both > 0u);
    if (e.n_aa_seeds < 2u || normal_introns_both > 0u) return 0;

    // A genuine reverse-transcribed mRNA retro-pseudogene NEVER has conserved flanking synteny to the parent chromosome,
    // has compact spliced cDNA span (`<= 9.5 kb`), and lacks uncollapsed spliceosomal introns (`max_gap <= 650 bp`)!
    if (!v_has_flanking_synteny && collapsed_in_v > 0u && collapsed_in_u == 0u &&
        (e.hi_v - e.lo_v) <= 9500u && max_gap_v <= 650u) {
        if (collapsed_in_v >= 2u || max_intron_u >= 180u) {
            return 2; // `v` is intronless processed pseudogene!
        }
    }
    if (!u_has_flanking_synteny && collapsed_in_u > 0u && collapsed_in_v == 0u &&
        (e.hi_u - e.lo_u) <= 9500u && max_gap_u <= 650u) {
        if (collapsed_in_u >= 2u || max_intron_v >= 180u) {
            return 1; // `u` is intronless processed pseudogene!
        }
    }
    return 0;
}

} // namespace detail_v4

// ============================================================================
// Master Stage-1 Builder: Streams `.avian4b` -> Global Bidirected Quotient Graph
//                         -> Excises Retro-Pseudogenes -> Retains 1-to-Many Co-Orthologs
//                         -> Decomposes into Disjoint Frame-Free `QuotientRoomV4`s!
// ============================================================================
inline QuotientGraphResultV4 build_global_quotient_graph_v4(
    std::vector<Avian4Bundle>& bundles,
    double* out_deferred_seq_load_sec = nullptr,
    const QuotientGraphOptionsV4& opts = QuotientGraphOptionsV4{}
) {
    QuotientGraphResultV4 res;
    const size_t N = bundles.size();
    if (N == 0) return res;

    const bool dense_small_n = (N <= 16u) && !opts.force_sparse_topology;
    res.sparse_topology = !dense_small_n;
    res.div_model = build_divergence_model_v4(bundles, /*small_n_dense_medoids=*/dense_small_n);
    const auto& dm = res.div_model;

    res.retro_pseudogene_mask.resize(N);
    for (size_t s = 0; s < N; ++s) {
        res.retro_pseudogene_mask[s].resize(bundles[s].genome.contigs.size());
    }

    // 1. Construct Sparse O(N) Symmetric Homology Candidate Edge List (`u_hi -> v_lo` by strict QC order)
    //    Stored as per-species sorted adjacency `(partner, pid)` (O(N * degree) memory, no N x N matrix),
    //    so N = 363 .. 10,000 never allocates a quadratic table.
    struct PairSlot {
        int u = 0;
        int v = 0;
    };
    std::vector<std::vector<std::pair<int, int>>> pair_adj(N); // sorted by partner
    std::vector<PairSlot> active_pairs;
    auto pid_of = [&](int a, int b) noexcept -> int {
        const auto& adj = pair_adj[static_cast<size_t>(a)];
        auto it = std::lower_bound(adj.begin(), adj.end(), std::make_pair(b, INT32_MIN));
        return (it != adj.end() && it->first == b) ? it->second : -1;
    };
    auto add_cand_pair = [&](int a, int b) {
        if (a == b) return;
        int u = v4_qc_strictly_better(bundles[static_cast<size_t>(a)].genome, bundles[static_cast<size_t>(b)].genome) ? a : b;
        int v = (u == a) ? b : a;
        if (pid_of(u, v) >= 0) return;
        int pid = static_cast<int>(active_pairs.size());
        auto& au = pair_adj[static_cast<size_t>(u)];
        au.insert(std::lower_bound(au.begin(), au.end(), std::make_pair(v, INT32_MIN)), std::make_pair(v, pid));
        auto& av = pair_adj[static_cast<size_t>(v)];
        av.insert(std::lower_bound(av.begin(), av.end(), std::make_pair(u, INT32_MIN)), std::make_pair(u, pid));
        active_pairs.push_back(PairSlot{u, v});
    };

    if (dense_small_n) {
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = i + 1u; j < N; ++j) {
                add_cand_pair(static_cast<int>(i), static_cast<int>(j));
            }
        }
    } else {
        for (size_t i = 0; i < dm.medoids.size(); ++i) {
            for (size_t j = i + 1u; j < dm.medoids.size(); ++j) {
                add_cand_pair(dm.medoids[i], dm.medoids[j]);
            }
        }
        std::vector<size_t> top_qc(N);
        std::iota(top_qc.begin(), top_qc.end(), 0u);
        std::sort(top_qc.begin(), top_qc.end(), [&](size_t a, size_t b) {
            return v4_qc_strictly_better(bundles[a].genome, bundles[b].genome);
        });
        for (size_t s = 0; s < N; ++s) {
            add_cand_pair(static_cast<int>(s), dm.rep_of[s]);
            for (int sis : dm.sisters_of[s]) add_cand_pair(static_cast<int>(s), sis);
            for (size_t q = 0; q < std::min<size_t>(2u, top_qc.size()); ++q) {
                add_cand_pair(static_cast<int>(s), static_cast<int>(top_qc[q]));
            }
            // Closest 2 inter-clade medoids
            std::vector<std::pair<double, int>> m_ord;
            for (size_t m = 0; m < dm.medoids.size(); ++m) {
                m_ord.push_back({dm.sp_to_med_div[s][m], dm.medoids[m]});
            }
            std::sort(m_ord.begin(), m_ord.end());
            for (size_t k = 0; k < std::min<size_t>(3u, m_ord.size()); ++k) {
                add_cand_pair(static_cast<int>(s), m_ord[k].second);
            }
        }
    }
    res.sparse_edges_count = active_pairs.size();
    const size_t P = active_pairs.size();

    // Per-contig 64-bp endogenous UCE/coding conservation profile for content-defined barrier placement!
    std::vector<std::vector<std::vector<uint16_t>>> ctg_cons_bins(N);
    for (size_t s = 0; s < N; ++s) {
        ctg_cons_bins[s].resize(bundles[s].genome.contigs.size());
        for (size_t c = 0; c < bundles[s].genome.contigs.size(); ++c) {
            size_t n_b = (bundles[s].genome.contigs[c].seq_len() + 63u) >> 6;
            ctg_cons_bins[s][c].assign(n_b, 0u);
        }
    }

    // 2. Stream all 4,096 `.avian4b` buckets in 256-bucket waves to extract multi-alphabet pair hits
    //    AND strict single-copy pan-species `SyncPillarCandV4` barrier candidates!
    std::vector<std::vector<detail_v4::RawPairHitV4>> pair_hits(P);
    std::vector<detail_v4::SyncPillarCandV4> barrier_pillars;
    barrier_pillars.reserve(131072u);

    constexpr size_t BUCKET_WAVE = 256u;
    for (size_t b_base = 0; b_base < NUM_AV4_BUCKETS; b_base += BUCKET_WAVE) {
        const size_t b_end = std::min(NUM_AV4_BUCKETS, b_base + BUCKET_WAVE);
        const size_t n_b = b_end - b_base;

        std::vector<std::vector<std::vector<detail_v4::RawPairHitV4>>> wave_hits(n_b);
        std::vector<std::vector<detail_v4::SyncPillarCandV4>> wave_pillars(n_b);

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t bi = 0; bi < n_b; ++bi) {
            const size_t bucket_id = b_base + bi;
            wave_hits[bi].resize(P);

            std::vector<Avian4BucketCursor> curs(N);
            for (size_t s = 0; s < N; ++s) {
                curs[s] = open_avian4_bucket(bundles[s], bucket_id);
            }

            struct SpOcc {
                uint16_t sp;
                uint32_t ctg;
                uint32_t pos;
                uint8_t  meta8;
            };
            std::vector<SpOcc> occs;
            occs.reserve(N * 4u);
            std::vector<uint16_t> run_sp;
            std::vector<uint32_t> run_beg;
            std::vector<int32_t>  run_of_sp(N, -1);

            while (true) {
                uint64_t min_k = UINT64_MAX;
                for (size_t s = 0; s < N; ++s) {
                    if (curs[s].valid && curs[s].key < min_k) min_k = curs[s].key;
                }
                if (min_k == UINT64_MAX) break;

                occs.clear();
                uint32_t sp_present = 0u;
                uint32_t sp_high_mult = 0u;
                bool all_single_copy = true;
                bool has_tandem_self_repeat = false;
                for (size_t s = 0; s < N; ++s) {
                    if (curs[s].valid && curs[s].key == min_k) {
                        ++sp_present;
                        uint32_t mult_s = av4_copy_mult(curs[s].meta8);
                        if (mult_s > 1u) all_single_copy = false;
                        if (mult_s >= 4u) ++sp_high_mult;
                        uint32_t prev_ctg = UINT32_MAX, prev_pos = 0u;
                        while (curs[s].valid && curs[s].key == min_k) {
                            if (curs[s].ctg == prev_ctg && curs[s].pos <= prev_pos + 320u) {
                                has_tandem_self_repeat = true;
                            }
                            prev_ctg = curs[s].ctg;
                            prev_pos = curs[s].pos;
                            occs.push_back(SpOcc{static_cast<uint16_t>(s), curs[s].ctg, curs[s].pos, curs[s].meta8});
                            curs[s].advance();
                        }
                    }
                }

                if (sp_present < 2u || has_tandem_self_repeat) continue;
                const uint32_t gt = av4_grammar(min_k);
                // Reject widespread non-coding transposon bursts (`mult >= 4` in >35% of present species)
                if (gt != 2u && sp_high_mult * 3u > sp_present) continue;
                if (occs.size() > N * 6u) continue;

                // Mark conserved syncmer bins (`sp_present >= 2` for AA/UCE, `>= 3` otherwise)
                if (gt == 2u || sp_present >= std::min<uint32_t>(3u, static_cast<uint32_t>(N))) {
                    for (const auto& o : occs) {
                        if (av4_copy_mult(o.meta8) <= 2u || gt == 2u) {
                            size_t bin = o.pos >> 6;
                            auto& vec = ctg_cons_bins[o.sp][o.ctg];
                            if (bin < vec.size()) {
                                // Unbounded commutative uint16_t atomic sum (100% thread-count invariant!)
                                uint16_t add_v = static_cast<uint16_t>((gt == 2u || av4_in_uce(o.meta8)) ? 2u : 1u);
                                #pragma omp atomic update
                                vec[bin] += add_v;
                            }
                        }
                    }
                }

                // Harvest strict single-copy pan-species `SyncPillarCandV4` (`Grammar 0/1`, thinned 1/2)
                const uint32_t min_bar_sp = (N >= 6u) ? std::min<uint32_t>(4u, static_cast<uint32_t>(N / 2u)) : 2u;
                if (all_single_copy && gt != 2u && sp_present >= min_bar_sp) {
                    uint64_t hk = av4_splitmix64(min_k);
                    if ((hk & 1ULL) == 0ULL) {
                        detail_v4::SyncPillarCandV4 pc;
                        pc.hash = hk;
                        pc.obs.reserve(occs.size());
                        for (const auto& o : occs) {
                            pc.qc_sum += bundles[o.sp].genome.qc.quality_weight;
                            pc.obs.push_back(detail_v4::SyncPillarObsV4{o.sp, o.ctg, o.pos, av4_is_rc(o.meta8)});
                        }
                        wave_pillars[bi].push_back(std::move(pc));
                    }
                }

                // Emit pair hits across active sparse edges in O(|occs| * degree) (NOT O(|occs|^2)):
                // `occs` is grouped by ascending species, so for each present species `a` we visit only its
                // sparse partners `b > a`. Per-pid emission order is identical to the former all-pairs scan.
                const uint16_t base_w = (gt == 2u) ? 20u : (gt == 0u ? 18u : 16u);
                run_sp.clear(); run_beg.clear();
                for (size_t i = 0; i < occs.size(); ++i) {
                    if (run_sp.empty() || run_sp.back() != occs[i].sp) {
                        run_sp.push_back(occs[i].sp);
                        run_beg.push_back(static_cast<uint32_t>(i));
                    }
                }
                run_beg.push_back(static_cast<uint32_t>(occs.size()));
                for (size_t ri = 0; ri < run_sp.size(); ++ri) run_of_sp[run_sp[ri]] = static_cast<int32_t>(ri);

                for (size_t ra = 0; ra < run_sp.size(); ++ra) {
                    const int sa = static_cast<int>(run_sp[ra]);
                    const auto& adj = pair_adj[static_cast<size_t>(sa)];
                    auto ait = std::upper_bound(adj.begin(), adj.end(), std::make_pair(sa, INT32_MAX));
                    for (; ait != adj.end(); ++ait) {
                        const int sb = ait->first;
                        const int32_t rb = run_of_sp[static_cast<size_t>(sb)];
                        if (rb < 0) continue;
                        const int pid = ait->second;
                        const auto& ps = active_pairs[static_cast<size_t>(pid)];
                        for (uint32_t i = run_beg[ra]; i < run_beg[ra + 1u]; ++i) {
                            const auto& oa = occs[i];
                            for (uint32_t j = run_beg[static_cast<size_t>(rb)]; j < run_beg[static_cast<size_t>(rb) + 1u]; ++j) {
                                const auto& ob = occs[j];
                                const SpOcc& uo = (static_cast<int>(oa.sp) == ps.u) ? oa : ob;
                                const SpOcc& vo = (static_cast<int>(oa.sp) == ps.u) ? ob : oa;

                                uint32_t mu = av4_copy_mult(uo.meta8);
                                uint32_t mv = av4_copy_mult(vo.meta8);
                                // Skip multi-copy non-coding repeat cross-products (`mu >= 3 && mv >= 3`) & extreme coding bursts
                                if ((gt != 2u && mu >= 3u && mv >= 3u) || (mu >= 5u && mv >= 5u)) continue;

                                uint8_t uce_f = av4_in_uce(uo.meta8) | av4_in_uce(vo.meta8);
                                uint16_t w = static_cast<uint16_t>((base_w + (uce_f ? 8u : 0u)) / std::max<uint32_t>(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(mu * mv)))));
                                if (w < 4u) w = 4u;

                                uint8_t is_minus = av4_is_rc(uo.meta8) ^ av4_is_rc(vo.meta8);
                                uint8_t ph_pack = static_cast<uint8_t>((av4_orf_phase(uo.meta8) << 2) | av4_orf_phase(vo.meta8));
                                wave_hits[bi][static_cast<size_t>(pid)].push_back(detail_v4::RawPairHitV4{
                                    uo.ctg, uo.pos, vo.ctg, vo.pos,
                                    is_minus, static_cast<uint8_t>(gt), uce_f, ph_pack, w
                                });
                            }
                        }
                    }
                }
                for (uint16_t sp_r : run_sp) run_of_sp[sp_r] = -1;
            }
        }

        // Append `wave_hits` into `pair_hits` in parallel over `pid`, and release mmap pages!
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t pid = 0; pid < P; ++pid) {
            size_t add_n = 0;
            for (size_t bi = 0; bi < n_b; ++bi) add_n += wave_hits[bi][pid].size();
            pair_hits[pid].reserve(pair_hits[pid].size() + add_n);
            for (size_t bi = 0; bi < n_b; ++bi) {
                auto& src = wave_hits[bi][pid];
                pair_hits[pid].insert(pair_hits[pid].end(), src.begin(), src.end());
                std::vector<detail_v4::RawPairHitV4>().swap(src);
            }
        }
        for (size_t bi = 0; bi < n_b; ++bi) {
            for (auto& pc : wave_pillars[bi]) barrier_pillars.push_back(std::move(pc));
        }
        for (size_t s = 0; s < N; ++s) {
            bundles[s].advise_release_bucket_range(b_base, b_end);
        }
    }

    // Load deferred `PackedDNA2Bit` sequences now and release `.avian4b` anchor mmaps!
    auto t_seq0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < N; ++s) {
        bundles[s].load_deferred_sequences();
        bundles[s].release_mmap();
    }
    if (out_deferred_seq_load_sec) {
        *out_deferred_seq_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_seq0).count();
    }

    // 3. Multi-Exon / Synteny Chaining + Topological Intron-Collapsed Retro-Pseudogene Excision
    //    + `1-to-Many` Co-Ortholog Classification across all active pairs!
    std::vector<std::vector<BidirChainEdgeV4>> pair_chains(P);
    std::vector<std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>>> pair_retro_u(P), pair_retro_v(P);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t pid = 0; pid < P; ++pid) {
        auto& raw = pair_hits[pid];
        if (raw.size() < 2u) {
            std::vector<detail_v4::RawPairHitV4>().swap(raw);
            continue;
        }
        const int sp_u = active_pairs[pid].u;
        const int sp_v = active_pairs[pid].v;
        const auto& gu = bundles[static_cast<size_t>(sp_u)].genome;
        const auto& gv = bundles[static_cast<size_t>(sp_v)].genome;

        // Sort by `(ctg_u, ctg_v, is_minus)`
        std::sort(raw.begin(), raw.end(), [](const detail_v4::RawPairHitV4& a, const detail_v4::RawPairHitV4& b) {
            if (a.ctg_u != b.ctg_u) return a.ctg_u < b.ctg_u;
            if (a.ctg_v != b.ctg_v) return a.ctg_v < b.ctg_v;
            return a.is_minus < b.is_minus;
        });

        std::vector<BidirChainEdgeV4> cand_chains;
        std::vector<detail_v4::RawPairHitV4> grp;
        size_t i = 0;
        while (i < raw.size()) {
            size_t j = i + 1u;
            while (j < raw.size() && raw[j].ctg_u == raw[i].ctg_u &&
                   raw[j].ctg_v == raw[i].ctg_v && raw[j].is_minus == raw[i].is_minus) {
                ++j;
            }
            if (j - i >= 2u) {
                grp.assign(raw.begin() + static_cast<ptrdiff_t>(i), raw.begin() + static_cast<ptrdiff_t>(j));
                detail_v4::chain_pair_ctg_hits_v4(
                    sp_u, raw[i].ctg_u, static_cast<uint32_t>(gu.contigs[raw[i].ctg_u].seq_len()),
                    sp_v, raw[i].ctg_v, static_cast<uint32_t>(gv.contigs[raw[i].ctg_v].seq_len()),
                    raw[i].is_minus != 0u, grp, cand_chains
                );
            }
            i = j;
        }
        std::vector<detail_v4::RawPairHitV4>().swap(raw);
        if (cand_chains.empty()) continue;

        // Index colinear macro-synteny support per `(ctg_u, ctg_v)` so flanking synteny is known in O(log C)!
        std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> by_ctg_pair;
        for (size_t ci = 0; ci < cand_chains.size(); ++ci) {
            by_ctg_pair[{cand_chains[ci].ctg_u, cand_chains[ci].ctg_v}].push_back(ci);
        }

        // Step 3A: Excise periodic VNTR / low-complexity satellite chains & intron-collapsed retro-pseudogenes!
        std::vector<uint8_t> vntr_buf;
        auto is_periodic_vntr_locus = [&](const Contig& ctg, uint32_t lo, uint32_t hi) -> bool {
            uint32_t wl = std::min<uint32_t>(hi - lo, 256u);
            if (wl < 24u) return false;
            ctg.unpack_oriented_seq('+', lo, lo + wl, vntr_buf, 8u);
            if (is_low_complexity_window(vntr_buf.data(), static_cast<int>(wl))) return true;
            // Check short tandem satellite periodicity (`period = 1..14`, e.g. `CCCAT` / `CCCTAA` / `CNM`)!
            for (uint32_t per = 1u; per <= 14u; ++per) {
                uint32_t eq = 0u, tot = 0u;
                for (uint32_t k = per; k < wl; ++k) {
                    if (vntr_buf[k] < 4u && vntr_buf[k - per] < 4u) {
                        ++tot;
                        if (vntr_buf[k] == vntr_buf[k - per]) ++eq;
                    }
                }
                if (tot >= 20u && eq * 100u >= tot * 72u) return true;
            }
            return false;
        };

        std::vector<BidirChainEdgeV4> clean_chains;
        clean_chains.reserve(cand_chains.size());
        for (size_t ci = 0; ci < cand_chains.size(); ++ci) {
            const auto& e = cand_chains[ci];
            bool flank_syn = false;
            const auto& sibs = by_ctg_pair[{e.ctg_u, e.ctg_v}];
            if (sibs.size() >= 2u) {
                for (size_t sj : sibs) {
                    if (sj == ci || cand_chains[sj].strand != e.strand) continue;
                    const auto& o = cand_chains[sj];
                    int64_t dist_u = (o.hi_u <= e.lo_u) ? (e.lo_u - o.hi_u) : ((e.hi_u <= o.lo_u) ? (o.lo_u - e.hi_u) : -1);
                    int64_t dist_v = (o.hi_v <= e.lo_v) ? (e.lo_v - o.hi_v) : ((e.hi_v <= o.lo_v) ? (o.lo_v - e.hi_v) : -1);
                    if (dist_u >= 200 && dist_u <= static_cast<int64_t>(phys_bp(120000u)) && dist_v >= 200 && dist_v <= static_cast<int64_t>(phys_bp(120000u))) {
                        flank_syn = true;
                        break;
                    }
                }
            }
            if ((e.hi_u - e.lo_u) < 900u || (e.hi_v - e.lo_v) < 900u) {
                if (is_periodic_vntr_locus(gu.contigs[e.ctg_u], e.lo_u, e.hi_u) ||
                    is_periodic_vntr_locus(gv.contigs[e.ctg_v], e.lo_v, e.hi_v)) {
                    continue;
                }
            }
            bool has_introns = false;
            int retro = detail_v4::detect_intron_collapsed_retro_pseudogene_v4(e, flank_syn, flank_syn, &has_introns);
            if (retro == 1) {
                pair_retro_u[pid].push_back({e.ctg_u, {e.lo_u, e.hi_u}});
                continue;
            } else if (retro == 2) {
                pair_retro_v[pid].push_back({e.ctg_v, {e.lo_v, e.hi_v}});
                continue;
            }
            cand_chains[ci].has_flank_syn = flank_syn;
            cand_chains[ci].has_shared_introns = has_introns;
            clean_chains.push_back(std::move(cand_chains[ci]));
        }
        if (clean_chains.empty()) continue;

        // Step 3A-bis: Colinear Syntenic Super-Chain Coalescence (`<= 180 kb` gap):
        //   Coalesce consecutive colinear chains on `(ctg_u, ctg_v, strand)` separated by `<= 180 kb`
        //   (`|gu - gv| <= max(36 kb, 0.45 * max(gu, gv))`) whenever NO local opposite-strand inversion
        //   or strong (`>= 1500`-score) translocation sits inside the intervening gap!
        if (clean_chains.size() >= 2u) {
            std::sort(clean_chains.begin(), clean_chains.end(), [](const BidirChainEdgeV4& a, const BidirChainEdgeV4& b) {
                if (a.ctg_u != b.ctg_u)   return a.ctg_u < b.ctg_u;
                if (a.ctg_v != b.ctg_v)   return a.ctg_v < b.ctg_v;
                if (a.strand != b.strand) return a.strand < b.strand;
                if (a.lo_u != b.lo_u)     return a.lo_u < b.lo_u;
                return a.lo_v < b.lo_v;
            });

            auto has_gap_rearrangement = [&](uint32_t cu, uint32_t u_gap_lo, uint32_t u_gap_hi,
                                             uint32_t cv, uint32_t v_gap_lo, uint32_t v_gap_hi, char st) -> bool {
                for (const auto& m : clean_chains) {
                    if (m.ctg_u != cu) continue;
                    if (m.hi_u <= u_gap_lo || m.lo_u >= u_gap_hi) continue;
                    // 1) Any local opposite-strand chain inside the `(u, v)` corridor = genuine inversion -> NEVER bridge over!
                    if (m.ctg_v == cv && m.strand != st) {
                        uint32_t pad_v = phys_bp(40000u);
                        uint32_t chk_lo = (v_gap_lo > pad_v) ? (v_gap_lo - pad_v) : 0u;
                        uint32_t chk_hi = v_gap_hi + pad_v;
                        if (m.hi_v > chk_lo && m.lo_v < chk_hi) return true;
                    }
                    // 2) Strong non-colinear translocation inside the gap (`score >= 1500`, `>= 900 bp`)
                    if ((m.ctg_v != cv || m.strand != st) && m.score >= 1500 && (m.hi_u - m.lo_u) >= 900u &&
                        m.lo_u >= u_gap_lo && m.hi_u <= u_gap_hi) {
                        return true;
                    }
                }
                return false;
            };

            std::vector<BidirChainEdgeV4> super_chains;
            super_chains.reserve(clean_chains.size());
            size_t grp_beg = 0u;
            while (grp_beg < clean_chains.size()) {
                size_t grp_end = grp_beg + 1u;
                while (grp_end < clean_chains.size() &&
                       clean_chains[grp_end].ctg_u == clean_chains[grp_beg].ctg_u &&
                       clean_chains[grp_end].ctg_v == clean_chains[grp_beg].ctg_v &&
                       clean_chains[grp_end].strand == clean_chains[grp_beg].strand) {
                    ++grp_end;
                }
                const size_t open_base = super_chains.size();
                for (size_t gi = grp_beg; gi < grp_end; ++gi) {
                    auto& cur = clean_chains[gi];
                    if (cur.knots.empty()) continue;
                    int64_t best_join_gain = INT64_MIN;
                    size_t  best_si        = SIZE_MAX;
                    for (size_t si = super_chains.size(); si > open_base; --si) {
                        const auto& prv = super_chains[si - 1u];
                        if (prv.knots.empty()) continue;
                        int64_t du = static_cast<int64_t>(cur.knots.front().pos_u) - static_cast<int64_t>(prv.knots.back().pos_u);
                        if (du <= 0) continue;
                        if (du > static_cast<int64_t>(phys_bp(180000u))) break;
                        int64_t dv = (cur.strand == '-')
                            ? (static_cast<int64_t>(prv.knots.back().pos_v) - static_cast<int64_t>(cur.knots.front().pos_v))
                            : (static_cast<int64_t>(cur.knots.front().pos_v) - static_cast<int64_t>(prv.knots.back().pos_v));
                        if (dv <= 0 || dv > static_cast<int64_t>(phys_bp(180000u))) continue;
                        int64_t max_g = std::max(du, dv);
                        int64_t dd = std::abs(du - dv);
                        int64_t max_dd = std::max<int64_t>(static_cast<int64_t>(phys_bp(36000u)), (max_g * 45) / 100);
                        if (dd > max_dd) continue;

                        uint32_t u_glo = std::min(prv.hi_u, cur.lo_u);
                        uint32_t u_ghi = std::max(prv.hi_u, cur.lo_u);
                        uint32_t v_glo = (cur.strand == '-') ? std::min(cur.hi_v, prv.lo_v) : std::min(prv.hi_v, cur.lo_v);
                        uint32_t v_ghi = (cur.strand == '-') ? std::max(cur.hi_v, prv.lo_v) : std::max(prv.hi_v, cur.lo_v);
                        if (u_ghi > u_glo + 400u && has_gap_rearrangement(cur.ctg_u, u_glo, u_ghi, cur.ctg_v, v_glo, v_ghi, cur.strand)) {
                            continue;
                        }
                        int64_t pen = (dd > 0) ? static_cast<int64_t>(11.0 * std::log2(1.0 + static_cast<double>(dd))) : 0;
                        int64_t gain = static_cast<int64_t>(prv.score) - pen - (du + dv) / 128;
                        if (gain > best_join_gain) {
                            best_join_gain = gain;
                            best_si = si - 1u;
                        }
                    }
                    if (best_si != SIZE_MAX) {
                        auto& dst = super_chains[best_si];
                        int64_t du = static_cast<int64_t>(cur.knots.front().pos_u) - static_cast<int64_t>(dst.knots.back().pos_u);
                        int64_t dv = (cur.strand == '-')
                            ? (static_cast<int64_t>(dst.knots.back().pos_v) - static_cast<int64_t>(cur.knots.front().pos_v))
                            : (static_cast<int64_t>(cur.knots.front().pos_v) - static_cast<int64_t>(dst.knots.back().pos_v));
                        int64_t dd = std::abs(du - dv);
                        int32_t pen = (dd > 0) ? static_cast<int32_t>(11.0 * std::log2(1.0 + static_cast<double>(dd))) : 0;
                        dst.lo_u = std::min(dst.lo_u, cur.lo_u);
                        dst.hi_u = std::max(dst.hi_u, cur.hi_u);
                        dst.lo_v = std::min(dst.lo_v, cur.lo_v);
                        dst.hi_v = std::max(dst.hi_v, cur.hi_v);
                        dst.score = std::max(dst.score, dst.score + cur.score - pen);
                        dst.n_seeds = static_cast<uint16_t>(std::min<uint32_t>(65535u, static_cast<uint32_t>(dst.n_seeds) + cur.n_seeds));
                        dst.n_aa_seeds = static_cast<uint16_t>(std::min<uint32_t>(65535u, static_cast<uint32_t>(dst.n_aa_seeds) + cur.n_aa_seeds));
                        dst.n_uce_seeds = static_cast<uint16_t>(std::min<uint32_t>(65535u, static_cast<uint32_t>(dst.n_uce_seeds) + cur.n_uce_seeds));
                        dst.has_flank_syn = true;
                        dst.has_shared_introns |= cur.has_shared_introns;
                        dst.knots.insert(dst.knots.end(), cur.knots.begin(), cur.knots.end());
                    } else {
                        super_chains.push_back(std::move(cur));
                    }
                }
                grp_beg = grp_end;
            }
            clean_chains = std::move(super_chains);
        }

        // Compute contig-pair macro-synteny score (`sum of chain scores` on `(ctg_u, ctg_v)`)
        std::map<std::pair<uint32_t, uint32_t>, int64_t> ctg_pair_tot;
        for (const auto& e : clean_chains) {
            ctg_pair_tot[{e.ctg_u, e.ctg_v}] += e.score;
        }
        for (auto& e : clean_chains) {
            e.ctg_pair_sc = ctg_pair_tot[{e.ctg_u, e.ctg_v}];
        }

        // Step 3B: Reciprocal Primary + `1-to-Many` Co-Ortholog Ranking (`copy_rank = 0..2`)!
        // Sort chains by macro-syntenic weighted score (`score + 0.12 * min(ctg_pair_tot, 25000)`)
        std::sort(clean_chains.begin(), clean_chains.end(), [&](const BidirChainEdgeV4& a, const BidirChainEdgeV4& b) {
            int64_t sa = a.score + std::min<int64_t>(4500, a.ctg_pair_sc / 12);
            int64_t sb = b.score + std::min<int64_t>(4500, b.ctg_pair_sc / 12);
            if (sa != sb) return sa > sb;
            if (a.ctg_u != b.ctg_u) return a.ctg_u < b.ctg_u;
            if (a.lo_u != b.lo_u)   return a.lo_u < b.lo_u;
            if (a.ctg_v != b.ctg_v) return a.ctg_v < b.ctg_v;
            return a.lo_v < b.lo_v;
        });

        struct AcceptedRef {
            size_t   chain_idx;
            uint32_t ctg;
            uint32_t lo, hi;
            uint32_t partner_ctg;
            uint32_t partner_lo, partner_hi;
            char     strand;
            int32_t  score;
        };
        std::vector<BidirChainEdgeV4> kept;
        kept.reserve(clean_chains.size());
        std::vector<std::vector<AcceptedRef>> cov_u(gu.contigs.size());
        std::vector<std::vector<AcceptedRef>> cov_v(gv.contigs.size());

        auto local_knot_support = [&](size_t cidx, bool is_u_side, uint32_t q_lo, uint32_t q_hi, uint32_t& out_kcnt) -> int32_t {
            out_kcnt = 0u;
            int32_t wsum = 0;
            int64_t prev_p = -1000;
            const auto& kns = kept[cidx].knots;
            for (const auto& kn : kns) {
                uint32_t p = is_u_side ? kn.pos_u : kn.pos_v;
                if (p + 24u > q_lo && p < q_hi) {
                    ++out_kcnt;
                    int32_t gain = static_cast<int32_t>(kn.weight) * 10;
                    int64_t dp_loc = std::abs(static_cast<int64_t>(p) - prev_p);
                    // Match `chain_pair_ctg_hits_v4` overlapping Open-Syncmer discount (`dp_loc < 24`)!
                    if (prev_p >= 0 && dp_loc < 24) {
                        gain = static_cast<int32_t>((gain * std::max<int64_t>(1, dp_loc)) / 24);
                    }
                    wsum += gain;
                    prev_p = static_cast<int64_t>(p);
                }
            }
            return wsum;
        };

        auto check_side_rank = [&](
            bool is_u_side,
            uint32_t lo, uint32_t hi,
            uint32_t p_ctg, uint32_t p_lo, uint32_t p_hi,
            char strand, int32_t sc, uint32_t cand_kcnt, uint32_t partner_ctg_len,
            bool cand_flank_syn,
            const std::vector<AcceptedRef>& existing,
            uint8_t& out_rank
        ) -> bool {
            uint8_t ov_count = 0;
            int32_t best_local_ov_sc = 0;
            bool proximal_tandem = false;
            for (const auto& ex : existing) {
                uint32_t o_lo = std::max(lo, ex.lo);
                uint32_t o_hi = std::min(hi, ex.hi);
                if (o_hi <= o_lo) continue;

                uint32_t ex_kcnt = 0u;
                int32_t ex_loc_sc = local_knot_support(ex.chain_idx, is_u_side, lo, hi, ex_kcnt);
                if (ex_kcnt < 2u || ex_kcnt * 4u < cand_kcnt) continue;

                if (ex.partner_ctg == p_ctg) {
                    uint32_t pk_cnt = 0u;
                    (void)local_knot_support(ex.chain_idx, !is_u_side, p_lo, p_hi, pk_cnt);
                    if (ex.strand == strand && pk_cnt >= 2u && pk_cnt * 3u >= cand_kcnt) {
                        return false;
                    }
                    uint32_t p_dist = (p_hi <= ex.partner_lo) ? (ex.partner_lo - p_hi)
                                    : ((ex.partner_hi <= p_lo) ? (p_lo - ex.partner_hi) : 0u);
                    if (p_dist <= phys_bp(250000u) || (ex.partner_lo <= p_hi + phys_bp(250000u) && p_lo <= ex.partner_hi + phys_bp(250000u))) {
                        proximal_tandem = true;
                    }
                }
                best_local_ov_sc = std::max(best_local_ov_sc, std::max<int32_t>(350, ex_loc_sc));
                ++ov_count;
            }
            if (ov_count == 0u) {
                // Single- OR Multi-Chain Syntenic Corridor Protection (including 2R-WGD Ohnolog Shield):
                // When accepted macro-syntenic chains on a chromosome corridor `(cor_ctg, cor_strand)` bracket `[lo, hi]`
                // within `<= 180 kb` on BOTH left and right (`e.g. chr27 tot_sc = 450,000`), block BOTH short transposons
                // AND isolated cross-chromosome 2R-WGD ohnolog genes (`sc < min(14000, ca.tot_sc / 4)` & `!cand_flank_syn`)
                // on unrelated long scaffolds (`> 140 kb`) from claiming `copy_rank = 0` inside the chromosome corridor!
                const bool gap_fill_scaf = (partner_ctg_len <= GAPFILL_SCAFFOLD_MAX_BP) || (p_lo <= 6000u) || (p_hi + 6000u >= partner_ctg_len);
                if (!gap_fill_scaf && !cand_flank_syn && !existing.empty()) {
                    struct CorAcc {
                        int64_t  tot_sc  = 0;
                        uint32_t left_d  = UINT32_MAX, right_d = UINT32_MAX;
                        uint32_t pk_l    = 0u, pk_r = 0u;
                    };
                    std::map<std::pair<uint32_t, char>, CorAcc> cor_map;
                    for (const auto& ex : existing) {
                        if (ex.hi + phys_bp(180000u) < lo || ex.lo > hi + phys_bp(180000u)) continue;
                        auto& ca = cor_map[{ex.partner_ctg, ex.strand}];
                        ca.tot_sc += ex.score;
                        for (const auto& kn : kept[ex.chain_idx].knots) {
                            uint32_t kp = is_u_side ? kn.pos_u : kn.pos_v;
                            uint32_t pp = is_u_side ? kn.pos_v : kn.pos_u;
                            if (kp <= lo && lo - kp < ca.left_d)  { ca.left_d = lo - kp; ca.pk_l = pp; }
                            if (kp >= hi && kp - hi < ca.right_d) { ca.right_d = kp - hi; ca.pk_r = pp; }
                        }
                    }
                    for (const auto& [ckey, ca] : cor_map) {
                        int64_t shield_cap = std::max<int64_t>(2600, std::min<int64_t>(14000, ca.tot_sc / 4));
                        if (ca.tot_sc >= 2200 && sc < shield_cap && ca.left_d <= phys_bp(180000u) && ca.right_d <= phys_bp(180000u)) {
                            uint32_t exp_lo = std::min(ca.pk_l, ca.pk_r), exp_hi = std::max(ca.pk_l, ca.pk_r);
                            bool near_corridor = (p_ctg == ckey.first) &&
                                                 (p_hi + phys_bp(260000u) >= exp_lo && p_lo <= exp_hi + phys_bp(260000u));
                            if (!near_corridor) return false;
                        }
                    }
                }
                out_rank = 0u;
                return true;
            }
            if (ov_count >= MAX_V4_COPIES_PER_SP) return false;
            if (proximal_tandem && sc * 100 >= best_local_ov_sc * 38 && sc >= 480) {
                out_rank = ov_count;
                return true;
            }
            if (partner_ctg_len <= 45000u && sc * 100 >= best_local_ov_sc * 65 && sc >= 620) {
                out_rank = ov_count;
                return true;
            }
            if ((hi - lo) >= 900u && (p_hi - p_lo) >= 900u && sc * 100 >= best_local_ov_sc * 78 && sc >= 1050) {
                out_rank = ov_count;
                return true;
            }
            return false;
        };

        for (auto& e : clean_chains) {
            uint8_t rk_v_for_u = 0u, rk_u_for_v = 0u;
            uint32_t len_cu = static_cast<uint32_t>(gu.contigs[e.ctg_u].seq_len());
            uint32_t len_cv = static_cast<uint32_t>(gv.contigs[e.ctg_v].seq_len());
            uint32_t kcnt = static_cast<uint32_t>(e.knots.size());
            if (!check_side_rank(true, e.lo_u, e.hi_u, e.ctg_v, e.lo_v, e.hi_v, e.strand, e.score, kcnt, len_cv, e.has_flank_syn, cov_u[e.ctg_u], rk_v_for_u)) {
                continue;
            }
            if (!check_side_rank(false, e.lo_v, e.hi_v, e.ctg_u, e.lo_u, e.hi_u, e.strand, e.score, kcnt, len_cu, e.has_flank_syn, cov_v[e.ctg_v], rk_u_for_v)) {
                continue;
            }
            if (rk_v_for_u > 0u && rk_u_for_v > 0u && e.score < 800) continue;

            e.copy_rank_v_for_u = rk_v_for_u;
            e.copy_rank_u_for_v = rk_u_for_v;
            size_t cidx = kept.size();
            cov_u[e.ctg_u].push_back(AcceptedRef{cidx, e.ctg_u, e.lo_u, e.hi_u, e.ctg_v, e.lo_v, e.hi_v, e.strand, e.score});
            cov_v[e.ctg_v].push_back(AcceptedRef{cidx, e.ctg_v, e.lo_v, e.hi_v, e.ctg_u, e.lo_u, e.hi_u, e.strand, e.score});
            kept.push_back(std::move(e));
        }
        pair_chains[pid] = std::move(kept);
    }

    // Aggregate verified syntenic multi-intron gene mask FIRST so a truncated single-gene draft scaffold
    // (`sibs.size() == 1`) can NEVER falsely brand a real syntenic chromosome gene as a retro-pseudogene!
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> syntenic_gene_mask(N);
    for (size_t s = 0; s < N; ++s) {
        syntenic_gene_mask[s].resize(bundles[s].genome.contigs.size());
    }
    size_t tot_edges = 0;
    for (size_t pid = 0; pid < P; ++pid) {
        tot_edges += pair_chains[pid].size();
        for (const auto& e : pair_chains[pid]) {
            if (e.has_flank_syn && (e.has_shared_introns || (e.hi_u - e.lo_u) >= 3000u || (e.hi_v - e.lo_v) >= 3000u)) {
                syntenic_gene_mask[static_cast<size_t>(e.sp_u)][e.ctg_u].push_back({e.lo_u, e.hi_u});
                syntenic_gene_mask[static_cast<size_t>(e.sp_v)][e.ctg_v].push_back({e.lo_v, e.hi_v});
            }
        }
    }
    for (size_t s = 0; s < N; ++s) {
        for (auto& ivs : syntenic_gene_mask[s]) {
            detail_v4::merge_intervals_inplace_v4(ivs, 32u);
        }
    }
    auto is_verified_syntenic_locus = [&](size_t s, uint32_t ctg, uint32_t lo, uint32_t hi) noexcept -> bool {
        if (hi <= lo) return false;
        const auto& mvec = syntenic_gene_mask[s][ctg];
        uint32_t ov = 0u;
        for (const auto& [mlo, mhi] : mvec) {
            if (mhi <= lo) continue;
            if (mlo >= hi) break;
            ov += std::min(hi, mhi) - std::max(lo, mlo);
        }
        return ov * 10u >= (hi - lo) * 3u;
    };

    // Aggregate retrotransposed pseudogene masks & flatten `all_edges`
    for (size_t pid = 0; pid < P; ++pid) {
        int sp_u = active_pairs[pid].u;
        int sp_v = active_pairs[pid].v;
        for (const auto& [ctg, iv] : pair_retro_u[pid]) {
            if (!is_verified_syntenic_locus(static_cast<size_t>(sp_u), ctg, iv.first, iv.second)) {
                res.retro_pseudogene_mask[static_cast<size_t>(sp_u)][ctg].push_back(iv);
                ++res.excised_retro_pseudogenes;
            }
        }
        for (const auto& [ctg, iv] : pair_retro_v[pid]) {
            if (!is_verified_syntenic_locus(static_cast<size_t>(sp_v), ctg, iv.first, iv.second)) {
                res.retro_pseudogene_mask[static_cast<size_t>(sp_v)][ctg].push_back(iv);
                ++res.excised_retro_pseudogenes;
            }
        }
    }
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>().swap(syntenic_gene_mask);
    for (size_t s = 0; s < N; ++s) {
        for (auto& ivs : res.retro_pseudogene_mask[s]) {
            detail_v4::merge_intervals_inplace_v4(ivs, 64u);
        }
    }

    std::vector<BidirChainEdgeV4> all_edges;
    all_edges.reserve(tot_edges);
    for (size_t pid = 0; pid < P; ++pid) {
        for (auto& e : pair_chains[pid]) {
            if (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) ++res.retained_coortholog_edges;
            all_edges.push_back(std::move(e));
        }
        std::vector<BidirChainEdgeV4>().swap(pair_chains[pid]);
    }

    // Also prune any residual non-syntenic chain that lands >= 60% inside a globally identified retro-pseudogene locus!
    for (auto& e : all_edges) {
        if (e.has_flank_syn) continue;
        auto in_retro = [&](int sp, uint32_t ctg, uint32_t lo, uint32_t hi) -> bool {
            const auto& mvec = res.retro_pseudogene_mask[static_cast<size_t>(sp)][ctg];
            if (mvec.empty()) return false;
            uint32_t ov = 0;
            for (const auto& [mlo, mhi] : mvec) {
                if (mhi <= lo) continue;
                if (mlo >= hi) break;
                ov += std::min(hi, mhi) - std::max(lo, mlo);
            }
            return ov * 10u >= (hi - lo) * 6u;
        };
        if (in_retro(e.sp_u, e.ctg_u, e.lo_u, e.hi_u) || in_retro(e.sp_v, e.ctg_v, e.lo_v, e.hi_v)) {
            e.pruned = true;
        }
    }

    // 4. Global 3-Way Triangle Consistency Verification (`16 kb` knot-sampled genomic bins — works across
    //    both `1 Mb` macrochromosome chains and `2 kb` draft scaffold chains!)
    if (N >= 3u && !all_edges.empty()) {
        auto pack_bin = [](int sp, uint32_t ctg, uint32_t bin16k) -> uint64_t {
            return (static_cast<uint64_t>(static_cast<uint32_t>(sp)) << 48) |
                   (static_cast<uint64_t>(ctg & 0xFFFFFu) << 28) |
                   static_cast<uint64_t>(bin16k & 0xFFFFFFFu);
        };
        std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint8_t>>> bin_adj;
        bin_adj.reserve(all_edges.size() * 4u + 1024u);
        for (const auto& e : all_edges) {
            if (e.pruned || e.knots.empty()) continue;
            uint8_t st = (e.strand == '-') ? 1u : 0u;
            uint64_t prev_ku = UINT64_MAX, prev_kv = UINT64_MAX;
            for (const auto& kn : e.knots) {
                uint64_t ku = pack_bin(e.sp_u, e.ctg_u, kn.pos_u >> 14);
                uint64_t kv = pack_bin(e.sp_v, e.ctg_v, kn.pos_v >> 14);
                if (ku == prev_ku && kv == prev_kv) continue;
                prev_ku = ku; prev_kv = kv;
                bin_adj[ku].push_back({kv, st});
                bin_adj[kv].push_back({ku, st});
            }
        }
        for (auto& kv : bin_adj) {
            auto& vec = kv.second;
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        }

        #pragma omp parallel for schedule(dynamic, 64)
        for (size_t ei = 0; ei < all_edges.size(); ++ei) {
            auto& e = all_edges[ei];
            if (e.pruned || e.knots.empty()) continue;
            uint16_t best_tri = 0u;
            size_t max_u_deg = 0u, max_v_deg = 0u;
            const size_t K_n = e.knots.size();
            const size_t step = std::max<size_t>(1u, K_n / 8u);
            for (size_t ki = 0; ki < K_n; ki += step) {
                uint32_t bu = e.knots[ki].pos_u >> 14;
                uint32_t bv = e.knots[ki].pos_v >> 14;
                uint64_t ku = pack_bin(e.sp_u, e.ctg_u, bu);
                uint64_t kv = pack_bin(e.sp_v, e.ctg_v, bv);
                auto itu = bin_adj.find(ku);
                auto itv = bin_adj.find(kv);
                if (itu == bin_adj.end() || itv == bin_adj.end()) continue;
                max_u_deg = std::max(max_u_deg, itu->second.size());
                max_v_deg = std::max(max_v_deg, itv->second.size());

                uint16_t tri = 0u;
                for (const auto& [w_bin, st_uw] : itu->second) {
                    int sp_w = static_cast<int>(w_bin >> 48);
                    if (sp_w == e.sp_u || sp_w == e.sp_v) continue;
                    uint8_t req_wv = st_uw ^ ((e.strand == '-') ? 1u : 0u);
                    uint32_t w_ctg = static_cast<uint32_t>((w_bin >> 28) & 0xFFFFFu);
                    uint32_t w_b0  = static_cast<uint32_t>(w_bin & 0xFFFFFFFu);
                    bool matched = false;
                    for (int db = -1; db <= 1 && !matched; ++db) {
                        if (db < 0 && w_b0 == 0u) continue;
                        uint64_t kw2 = pack_bin(sp_w, w_ctg, static_cast<uint32_t>(static_cast<int32_t>(w_b0) + db));
                        if (std::binary_search(itv->second.begin(), itv->second.end(), std::make_pair(kw2, req_wv))) {
                            matched = true;
                        }
                    }
                    if (matched) ++tri;
                }
                best_tri = std::max(best_tri, tri);
            }
            e.tri_support = best_tri;
            // Prune isolated weak 0-triangle off-synteny bridges when both loci otherwise participate in strong cliques!
            if (best_tri == 0u && e.score < 560 && !e.has_flank_syn && max_u_deg >= 4u && max_v_deg >= 4u &&
                e.copy_rank_v_for_u == 0u && e.copy_rank_u_for_v == 0u) {
                e.pruned = true;
            }
        }
    }

    // 5. Global Endogenous `SyncBarrierV4` Co-Segmentation (`6.5–15 kb` target room width)
    //    Sort pan-species single-copy `barrier_pillars` canonically (`100%` permutation-invariant!)
    std::sort(barrier_pillars.begin(), barrier_pillars.end(), [](const detail_v4::SyncPillarCandV4& a, const detail_v4::SyncPillarCandV4& b) {
        if (a.obs.size() != b.obs.size()) return a.obs.size() > b.obs.size();
        if (a.qc_sum != b.qc_sum)         return a.qc_sum > b.qc_sum;
        return a.hash < b.hash;
    });

    std::vector<std::vector<std::vector<uint32_t>>> ctg_cuts(N);
    for (size_t s = 0; s < N; ++s) {
        const auto& g = bundles[s].genome;
        ctg_cuts[s].resize(g.contigs.size());
        for (size_t c = 0; c < g.contigs.size(); ++c) {
            uint32_t L = static_cast<uint32_t>(g.contigs[c].seq_len());
            ctg_cuts[s][c].push_back(0u);
            if (L > 0u) ctg_cuts[s][c].push_back(L);
            // Only cut at large (`>= 2,500 bp`) hard scaffold 'N'-gaps; short 100-500 bp assembly micro-gaps
            // stay inside their 8-way syntenic room so Pass-2 `PanProfileIndexV4` can graft missing exons cleanly!
            if (g.contigs[c].packed_seq.has_n_mask() && L >= 6000u) {
                uint32_t run = 0;
                for (uint32_t p = 0; p < L; ++p) {
                    if (g.contigs[c].packed_seq.n_mask_[p]) {
                        ++run;
                    } else {
                        if (run >= 2500u) {
                            uint32_t mid = p - (run >> 1);
                            if (mid >= 1200u && mid + 1200u <= L) ctg_cuts[s][c].push_back(mid);
                        }
                        run = 0;
                    }
                }
            }
            std::sort(ctg_cuts[s][c].begin(), ctg_cuts[s][c].end());
        }
    }

    // Endogenous Intra-Contig Structural Inversion & Cis-Tandem Duplication Breakpoint Cuts:
    // CRITICAL: On real multi-scaffold genomes, ~50% of partner scaffolds are assembled in reverse-complement (`'-'`)
    // orientation across their ENTIRE length — those are NOT structural inversions (`dsu_flip` orients them in 1 bit)!
    // A genuine intra-contig inversion ONLY occurs when the EXACT SAME contig pair `(sp_u, ctg_u, sp_v, ctg_v)` carries
    // BOTH `'+'` and `'-'` primary synteny (`plus_w >= 800 && minus_w >= 800`), on the minority-weight strand!
    // Likewise, co-ortholog cuts are placed ONLY for proximal CIS-tandem copies on the SAME contig (`>= 1800 bp` min_sep
    // so `run_cut_projection_pass` projects every cut cleanly with ZERO out-of-phase staggered tiles)!
    {
        struct PairCtgKey {
            int sp_u; uint32_t ctg_u; int sp_v; uint32_t ctg_v;
            bool operator<(const PairCtgKey& o) const noexcept {
                if (sp_u != o.sp_u) return sp_u < o.sp_u;
                if (ctg_u != o.ctg_u) return ctg_u < o.ctg_u;
                if (sp_v != o.sp_v) return sp_v < o.sp_v;
                return ctg_v < o.ctg_v;
            }
        };
        std::map<PairCtgKey, std::pair<int64_t, int64_t>> pair_strand_w; // {plus_w, minus_w}
        std::map<PairCtgKey, std::vector<std::pair<uint32_t, uint32_t>>> prim_u_ivs, prim_v_ivs;
        std::map<PairCtgKey, std::vector<size_t>> prim_by_pk;
        for (size_t ei = 0; ei < all_edges.size(); ++ei) {
            const auto& e = all_edges[ei];
            if (e.pruned || e.score < 380) continue;
            PairCtgKey pk{e.sp_u, e.ctg_u, e.sp_v, e.ctg_v};
            if (e.copy_rank_u_for_v == 0u && e.copy_rank_v_for_u == 0u) {
                if (e.strand == '+') pair_strand_w[pk].first += e.score;
                else                 pair_strand_w[pk].second += e.score;
                if (e.score >= 560) {
                    prim_u_ivs[pk].push_back({e.lo_u, e.hi_u});
                    prim_v_ivs[pk].push_back({e.lo_v, e.hi_v});
                }
                prim_by_pk[pk].push_back(ei);
            }
        }
        auto try_add_struct_cut = [&](size_t sp, uint32_t ctg, uint32_t pos, uint32_t min_sep) {
            uint32_t L = static_cast<uint32_t>(bundles[sp].genome.contigs[ctg].seq_len());
            if (pos < 350u || pos + 350u > L) return;
            auto& cuts = ctg_cuts[sp][ctg];
            auto it = std::lower_bound(cuts.begin(), cuts.end(), pos);
            uint32_t d_hi = (it != cuts.end()) ? (*it - pos) : UINT32_MAX;
            uint32_t d_lo = (it != cuts.begin()) ? (pos - *std::prev(it)) : UINT32_MAX;
            if (std::min(d_lo, d_hi) >= min_sep) {
                cuts.insert(it, pos);
            }
        };
        for (const auto& e : all_edges) {
            if (e.pruned || e.score < 380) continue;
            PairCtgKey pk{e.sp_u, e.ctg_u, e.sp_v, e.ctg_v};
            auto itw = pair_strand_w.find(pk);
            bool true_intra_inv = false;
            if (itw != pair_strand_w.end() && e.copy_rank_u_for_v == 0u && e.copy_rank_v_for_u == 0u) {
                int64_t pw = itw->second.first, mw = itw->second.second;
                if (std::max(pw, mw) >= 1600 && std::min(pw, mw) >= 380) {
                    true_intra_inv = (e.strand == '-') ? (mw <= pw) : (pw < mw);
                }
            }
            if (true_intra_inv) {
                // CRITICAL: `min_sep = 380u` (NOT `1800u`!) so `400..1799 bp` avian micro-inversions receive BOTH
                // left AND right breakpoint cuts (`instead of cutting lo and self-blocking hi`)!
                try_add_struct_cut(static_cast<size_t>(e.sp_u), e.ctg_u, e.lo_u, 380u);
                try_add_struct_cut(static_cast<size_t>(e.sp_u), e.ctg_u, e.hi_u, 380u);
                try_add_struct_cut(static_cast<size_t>(e.sp_v), e.ctg_v, e.lo_v, 380u);
                try_add_struct_cut(static_cast<size_t>(e.sp_v), e.ctg_v, e.hi_v, 380u);
            }
            // Cis-tandem duplication cut: ONLY cut between adjacent cis copies on the SAME contig!
            if (e.score >= 560 && e.copy_rank_v_for_u > 0u) {
                auto itp = prim_v_ivs.find(pk);
                if (itp != prim_v_ivs.end()) {
                    for (const auto& [p_lo, p_hi] : itp->second) {
                        if (p_hi <= e.lo_v && e.lo_v - p_hi <= phys_bp(65000u)) {
                            try_add_struct_cut(static_cast<size_t>(e.sp_v), e.ctg_v, (p_hi + e.lo_v) >> 1, 900u);
                        } else if (e.hi_v <= p_lo && p_lo - e.hi_v <= phys_bp(65000u)) {
                            try_add_struct_cut(static_cast<size_t>(e.sp_v), e.ctg_v, (e.hi_v + p_lo) >> 1, 900u);
                        }
                    }
                }
            }
            if (e.score >= 560 && e.copy_rank_u_for_v > 0u) {
                auto itp = prim_u_ivs.find(pk);
                if (itp != prim_u_ivs.end()) {
                    for (const auto& [p_lo, p_hi] : itp->second) {
                        if (p_hi <= e.lo_u && e.lo_u - p_hi <= phys_bp(65000u)) {
                            try_add_struct_cut(static_cast<size_t>(e.sp_u), e.ctg_u, (p_hi + e.lo_u) >> 1, 900u);
                        } else if (e.hi_u <= p_lo && p_lo - e.hi_u <= phys_bp(65000u)) {
                            try_add_struct_cut(static_cast<size_t>(e.sp_u), e.ctg_u, (e.hi_u + p_lo) >> 1, 900u);
                        }
                    }
                }
            }
        }
        // Place structural cuts ONLY at genuine multi-kb (`score >= 2200`, `>= 2.5 kb`) out-of-order scaffold jumps!
        for (auto& [pk, idxs] : prim_by_pk) {
            auto itw = pair_strand_w.find(pk);
            if (itw == pair_strand_w.end() || (itw->second.first + itw->second.second) < 8000 || idxs.size() < 2u) continue;
            std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                if (all_edges[a].lo_u != all_edges[b].lo_u) return all_edges[a].lo_u < all_edges[b].lo_u;
                return all_edges[a].hi_u < all_edges[b].hi_u;
            });
            for (size_t k = 1u; k < idxs.size(); ++k) {
                const auto& ea = all_edges[idxs[k - 1u]];
                const auto& eb = all_edges[idxs[k]];
                if (ea.score < 2200 || eb.score < 2200) continue;
                if ((ea.hi_u - ea.lo_u) < 2500u || (eb.hi_u - eb.lo_u) < 2500u) continue;
                int64_t du = static_cast<int64_t>(eb.lo_u) - static_cast<int64_t>(ea.hi_u);
                if (du < 0 || du > static_cast<int64_t>(phys_bp(45000u))) continue;
                int64_t dv = (ea.strand == '-')
                    ? (static_cast<int64_t>(ea.lo_v) - static_cast<int64_t>(eb.hi_v))
                    : (static_cast<int64_t>(eb.lo_v) - static_cast<int64_t>(ea.hi_v));
                if (ea.strand == eb.strand && dv < -4000) {
                    try_add_struct_cut(static_cast<size_t>(pk.sp_u), pk.ctg_u, (ea.hi_u + eb.lo_u) >> 1, 3200u);
                    try_add_struct_cut(static_cast<size_t>(pk.sp_v), pk.ctg_v, ea.hi_v, 3200u);
                    try_add_struct_cut(static_cast<size_t>(pk.sp_v), pk.ctg_v, eb.lo_v, 3200u);
                }
            }
        }
    }

    constexpr uint32_t MIN_BARRIER_SEP = 6800u;
    constexpr uint32_t MAX_SEG_SPAN    = 14500u;

    auto shift_to_neutral_trough = [&](size_t sp, uint32_t ctg, uint32_t raw_pos) -> uint32_t {
        uint32_t L = static_cast<uint32_t>(bundles[sp].genome.contigs[ctg].seq_len());
        if (L <= 1200u) return raw_pos;
        const auto& cbins = ctg_cons_bins[sp][ctg];
        uint32_t b0 = raw_pos >> 6;
        uint32_t best_b = b0;
        uint32_t best_v = (b0 < cbins.size()) ? cbins[b0] : 0u;
        for (uint32_t r = 1u; r <= 10u && best_v > 0u; ++r) {
            if (b0 >= r && cbins[b0 - r] < best_v) { best_v = cbins[b0 - r]; best_b = b0 - r; }
            if (b0 + r < cbins.size() && cbins[b0 + r] < best_v) { best_v = cbins[b0 + r]; best_b = b0 + r; }
        }
        uint32_t pos = std::min(L - 64u, std::max(64u, (best_b << 6) + 32u));
        return pos;
    };

    // Sort per-contig edge adjacency by `score DESC` so high-confidence macro-syntenic corridors project cuts first!
    std::vector<std::vector<std::vector<size_t>>> ctg_edge_adj(N);
    for (size_t s = 0; s < N; ++s) ctg_edge_adj[s].resize(bundles[s].genome.contigs.size());
    for (size_t ei = 0; ei < all_edges.size(); ++ei) {
        const auto& e = all_edges[ei];
        if (e.pruned || e.score < 360 || e.knots.size() < 2u) continue;
        ctg_edge_adj[static_cast<size_t>(e.sp_u)][e.ctg_u].push_back(ei);
        ctg_edge_adj[static_cast<size_t>(e.sp_v)][e.ctg_v].push_back(ei);
    }
    for (size_t s = 0; s < N; ++s) {
        for (auto& adj : ctg_edge_adj[s]) {
            std::sort(adj.begin(), adj.end(), [&](size_t a, size_t b) {
                if (all_edges[a].score != all_edges[b].score) return all_edges[a].score > all_edges[b].score;
                return a < b;
            });
        }
    }

    // Exact Inter-Knot Topological Cut Projection:
    //   Given a cut `sc` on `src` of syntenic edge `e`, find the unique adjacent pair of shared homologous
    //   anchor knots `(k_prev, k_next)` bracketing `sc` (`spos(k_prev) < sc <= spos(k_next)`).
    //   Theorem (Inter-Knot Homology Equivalence):
    //     Let `a_d = dpos(k_prev)`, `b_d = dpos(k_next)`.
    //     - On '+' strand (`a_d <= b_d`): ANY cut `vc` in `[a_d + 1, b_d]` induces the EXACT same binary
    //       partition `(L, R)` of ALL knots on edge `e` (under `upper_bound` tile lookup `cuts[i] <= pos < cuts[i+1]`).
    //     - On '-' strand (`a_d >= b_d`): ANY cut `vc` in `[b_d + 1, a_d]` induces the EXACT same partition
    //       (mapping `R` to `pos_v < vc` and `L` to `pos_v >= vc`).
    //   Therefore:
    //     1. Projecting `sc` into `[eq_lo, eq_hi]` NEVER jumps past any shared knot (zero indel-drift tearing).
    //     2. Checking whether `dcuts` ALREADY contains any cut in `[eq_lo, eq_hi]` gives an exact, scale-free
    //        topological equivalence test with ZERO echo multiplication!
    auto interp_cut_on_edge_topo = [&](const BidirChainEdgeV4& e, bool src_is_u, uint32_t sc, uint32_t dst_L,
                                       uint32_t& out_proj, uint32_t& out_eq_lo, uint32_t& out_eq_hi) -> bool {
        uint32_t src_lo = src_is_u ? e.lo_u : e.lo_v;
        uint32_t src_hi = src_is_u ? e.hi_u : e.hi_v;
        if (sc <= src_lo + 250u || sc + 250u >= src_hi || e.knots.size() < 2u) return false;
        const bool minus = (e.strand == '-');
        const auto& K = e.knots;
        const size_t nk = K.size();
        const bool asc = src_is_u || !minus;
        auto spos = [&](size_t k) noexcept -> uint32_t { return src_is_u ? K[k].pos_u : K[k].pos_v; };
        auto dpos = [&](size_t k) noexcept -> uint32_t { return src_is_u ? K[k].pos_v : K[k].pos_u; };

        // Locate the tightest knot bracket `a_s < sc <= b_s` in ascending `spos` order.
        size_t k_prev = SIZE_MAX, k_next = SIZE_MAX;
        if (asc) {
            size_t lo = 0u, hi = nk;
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (spos(mid) < sc) lo = mid + 1u; else hi = mid;
            }
            if (lo == 0u || lo >= nk) return false;
            k_prev = lo - 1u;
            k_next = lo;
        } else {
            // `spos` is strictly/monotonically descending as `k` increases:
            // `k_next` is the LAST index with `spos(k) >= sc`, `k_prev` is the FIRST index with `spos(k) < sc`.
            size_t lo = 0u, hi = nk;
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (spos(mid) >= sc) lo = mid + 1u; else hi = mid;
            }
            if (lo == 0u || lo >= nk) return false;
            k_next = lo - 1u;
            k_prev = lo;
        }
        const uint32_t a_s = spos(k_prev), b_s = spos(k_next);
        if (!(a_s < sc && sc <= b_s)) return false;
        const uint32_t a_d = dpos(k_prev), b_d = dpos(k_next);
        const uint32_t eq_lo = minus ? (b_d + 1u) : (a_d + 1u);
        const uint32_t eq_hi = minus ? a_d : b_d;
        if (eq_lo > eq_hi) return false;

        int64_t pd = 0;
        if (sc == b_s) {
            // Exact pan-species anchor cut: land on the exact homologous boundary without interpolation drift.
            pd = minus ? static_cast<int64_t>(b_d) + 1 : static_cast<int64_t>(b_d);
        } else {
            double frac = static_cast<double>(sc - a_s) / static_cast<double>(b_s - a_s);
            pd = static_cast<int64_t>(a_d) +
                 static_cast<int64_t>(std::llround(frac * static_cast<double>(static_cast<int64_t>(b_d) - static_cast<int64_t>(a_d))));
            if (eq_hi >= eq_lo + 128u) {
                pd = std::clamp<int64_t>(pd, static_cast<int64_t>(eq_lo) + 48, static_cast<int64_t>(eq_hi) - 48);
            }
        }
        pd = std::clamp<int64_t>(pd, static_cast<int64_t>(eq_lo), static_cast<int64_t>(eq_hi));
        if (pd >= 350 && pd + 350 <= static_cast<int64_t>(dst_L)) {
            out_proj  = static_cast<uint32_t>(pd);
            out_eq_lo = eq_lo;
            out_eq_hi = eq_hi;
            return true;
        }
        return false;
    };

    auto interp_cut_on_edge = [&](const BidirChainEdgeV4& e, bool src_is_u, uint32_t sc, uint32_t dst_L,
                                  uint32_t& out_proj) -> bool {
        uint32_t eq_lo = 0u, eq_hi = 0u;
        return interp_cut_on_edge_topo(e, src_is_u, sc, dst_L, out_proj, eq_lo, eq_hi);
    };

    auto has_cut_in_interval = [](const std::vector<uint32_t>& cuts, uint32_t L,
                                  uint32_t eq_lo, uint32_t eq_hi) noexcept -> bool {
        if (cuts.size() <= 2u || eq_lo > eq_hi) return false;
        auto it = std::lower_bound(cuts.begin(), cuts.end(), eq_lo);
        return (it != cuts.end() && *it <= eq_hi && *it > 0u && *it < L);
    };

    auto min_dist_to_interior_cut = [](const std::vector<uint32_t>& cuts, uint32_t L, uint32_t pos) noexcept -> uint32_t {
        if (cuts.size() <= 2u) return UINT32_MAX;
        auto it = std::lower_bound(cuts.begin(), cuts.end(), pos);
        uint32_t d_hi = (it != cuts.end() && *it > 0u && *it < L) ? (*it - pos) : UINT32_MAX;
        uint32_t d_lo = UINT32_MAX;
        if (it != cuts.begin()) {
            uint32_t pv = *std::prev(it);
            if (pv > 0u && pv < L) d_lo = pos - pv;
        }
        return std::min(d_lo, d_hi);
    };

    // Step 5A: Synchronize genuine structural inversion / cis-tandem breakpoints once BEFORE `SyncBarrierV4` grid!
    {
        std::vector<std::vector<std::vector<uint32_t>>> struct_pend(N);
        for (size_t s = 0; s < N; ++s) struct_pend[s].resize(bundles[s].genome.contigs.size());
        for (const auto& e : all_edges) {
            if (e.pruned || e.score < 560 || e.knots.size() < 2u) continue;
            if (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) continue;
            auto proj_struct_side = [&](int src_sp, uint32_t src_ctg, uint32_t src_lo, uint32_t src_hi,
                                        int dst_sp, uint32_t dst_ctg, bool src_is_u) {
                uint32_t dst_L = static_cast<uint32_t>(bundles[static_cast<size_t>(dst_sp)].genome.contigs[dst_ctg].seq_len());
                if (dst_L < 1600u) return;
                const auto& scuts = ctg_cuts[static_cast<size_t>(src_sp)][src_ctg];
                auto it0 = std::upper_bound(scuts.begin(), scuts.end(), src_lo + 300u);
                for (auto it = it0; it != scuts.end() && *it + 300u < src_hi; ++it) {
                    uint32_t proj = 0u;
                    if (interp_cut_on_edge(e, src_is_u, *it, dst_L, proj)) {
                        if (min_dist_to_interior_cut(ctg_cuts[static_cast<size_t>(dst_sp)][dst_ctg], dst_L, proj) >= 2800u) {
                            struct_pend[static_cast<size_t>(dst_sp)][dst_ctg].push_back(proj);
                        }
                    }
                }
            };
            proj_struct_side(e.sp_u, e.ctg_u, e.lo_u, e.hi_u, e.sp_v, e.ctg_v, true);
            proj_struct_side(e.sp_v, e.ctg_v, e.lo_v, e.hi_v, e.sp_u, e.ctg_u, false);
        }
        for (size_t s = 0; s < N; ++s) {
            for (size_t c = 0; c < ctg_cuts[s].size(); ++c) {
                auto& pend = struct_pend[s][c];
                if (pend.empty()) continue;
                std::sort(pend.begin(), pend.end());
                uint32_t c_L = static_cast<uint32_t>(bundles[s].genome.contigs[c].seq_len());
                auto& cuts = ctg_cuts[s][c];
                for (uint32_t p : pend) {
                    if (min_dist_to_interior_cut(cuts, c_L, p) >= 2600u) {
                        auto dit = std::lower_bound(cuts.begin(), cuts.end(), p);
                        if (dit == cuts.end() || *dit != p) cuts.insert(dit, p);
                    }
                }
            }
        }
    }

    // Step 5B: Place multi-species `SyncBarrierV4` cuts with FULL TRANSITIVE BFS (`si < synced.size()`)
    // across `ctg_edge_adj` — preventing peripheral 2-species twigs from seeding out-of-phase brick walls!
    const size_t min_pillar_sp = (N <= 4u) ? 2u : std::min<size_t>(N, std::max<size_t>(3u, (N + 2u) / 3u));
    for (const auto& pc : barrier_pillars) {
        if (pc.obs.size() < min_pillar_sp) continue;
        const auto& o0 = pc.obs[0];

        bool ok = true;
        uint32_t active_long = 0u;
        std::vector<std::tuple<size_t, uint32_t, uint32_t>> synced;
        synced.reserve(N);
        std::vector<uint8_t> sp_covered(N, 0u);

        for (const auto& o : pc.obs) {
            sp_covered[o.sp] = 1u;
            uint32_t L = static_cast<uint32_t>(bundles[o.sp].genome.contigs[o.ctg].seq_len());
            if (L < 1600u) continue;
            uint32_t sp_pos = (o.rc == o0.rc) ? o.pos : std::min(L, o.pos + 21u);
            if (min_dist_to_interior_cut(ctg_cuts[o.sp][o.ctg], L, sp_pos) < MIN_BARRIER_SEP) {
                ok = false;
                break;
            }
            if (sp_pos >= 350u && sp_pos + 350u <= L) {
                synced.emplace_back(o.sp, o.ctg, sp_pos);
                if (L >= 10000u) ++active_long;
            } else if (L >= 10000u) {
                ++active_long;
            }
        }
        if (!ok || (active_long < 2u && synced.size() < 2u)) continue;

        // Full transitive BFS (`si < synced.size()`) so every accepted `SyncBarrierV4` atomically reaches ALL connected clades!
        for (size_t si = 0u; si < synced.size() && ok; ++si) {
            auto [src_sp, src_ctg, src_pos] = synced[si];
            for (size_t ei : ctg_edge_adj[src_sp][src_ctg]) {
                const auto& e = all_edges[ei];
                if (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) continue;
                bool src_is_u = (static_cast<size_t>(e.sp_u) == src_sp && e.ctg_u == src_ctg);
                size_t dst_sp = static_cast<size_t>(src_is_u ? e.sp_v : e.sp_u);
                if (sp_covered[dst_sp]) continue;
                uint32_t dst_ctg = src_is_u ? e.ctg_v : e.ctg_u;
                uint32_t dst_L = static_cast<uint32_t>(bundles[dst_sp].genome.contigs[dst_ctg].seq_len());
                if (dst_L < 1600u) continue;
                uint32_t proj = 0u;
                if (interp_cut_on_edge(e, src_is_u, src_pos, dst_L, proj)) {
                    if (min_dist_to_interior_cut(ctg_cuts[dst_sp][dst_ctg], dst_L, proj) < MIN_BARRIER_SEP - 1600u) {
                        ok = false;
                        break;
                    }
                    sp_covered[dst_sp] = 1u;
                    if (proj >= 350u && proj + 350u <= dst_L) {
                        synced.emplace_back(dst_sp, dst_ctg, proj);
                    }
                }
            }
        }
        if (ok) {
            for (const auto& [sp, ctg, sp_pos] : synced) {
                auto& cuts = ctg_cuts[sp][ctg];
                auto it = std::lower_bound(cuts.begin(), cuts.end(), sp_pos);
                if (it == cuts.end() || *it != sp_pos) {
                    cuts.insert(it, sp_pos);
                    ++res.sync_barriers_placed;
                }
            }
        }
    }
    std::vector<detail_v4::SyncPillarCandV4>().swap(barrier_pillars);

    // Step 5C: Acyclic Top-Down QC-Ordered Span Subdivision (`<= MAX_SEG_SPAN`) with Atomic Transitive BFS!
    //   Whenever species `s` subdivides `[a, b]` at a pan-species anchor `cut_p`, an atomic transitive BFS
    //   places the topologically homologous cut on all partner contigs.
    //   Exact Topological Equivalence Rule: if `dcuts` ALREADY has an interior cut in `[eq_lo, eq_hi]`
    //   (between the exact same bracketing homologous knots on edge `e`), `dst` already partitions 100% of
    //   `e`'s knots identically to `src` -> zero echo insertion! Otherwise, a real phase mismatch exists
    //   and we insert `proj` (with a `400 bp` anti-sliver floor so conserved exons are never micro-shattered).
    constexpr uint32_t MIN_TOPO_TILE_SEP = 400u;
    auto insert_cut_and_bfs_sync = [&](size_t root_sp, uint32_t root_ctg, uint32_t root_pos) {
        std::vector<std::tuple<size_t, uint32_t, uint32_t>> q_bfs;
        std::vector<uint8_t> vis_sp(N, 0u);
        vis_sp[root_sp] = 1u;
        q_bfs.emplace_back(root_sp, root_ctg, root_pos);
        for (size_t qi = 0u; qi < q_bfs.size(); ++qi) {
            auto [src_sp, src_ctg, src_pos] = q_bfs[qi];
            for (size_t ei : ctg_edge_adj[src_sp][src_ctg]) {
                const auto& e = all_edges[ei];
                bool is_dup_edge = (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u);
                bool src_is_u = (static_cast<size_t>(e.sp_u) == src_sp && e.ctg_u == src_ctg);
                if (is_dup_edge) {
                    uint8_t dst_rank = src_is_u ? e.copy_rank_v_for_u : e.copy_rank_u_for_v;
                    if (dst_rank == 0u) continue;
                }
                size_t dst_sp = static_cast<size_t>(src_is_u ? e.sp_v : e.sp_u);
                if (!is_dup_edge && vis_sp[dst_sp]) continue;
                uint32_t dst_ctg = src_is_u ? e.ctg_v : e.ctg_u;
                uint32_t dst_L = static_cast<uint32_t>(bundles[dst_sp].genome.contigs[dst_ctg].seq_len());
                if (dst_L < 1600u) continue;
                uint32_t proj = 0u, eq_lo = 0u, eq_hi = 0u;
                if (interp_cut_on_edge_topo(e, src_is_u, src_pos, dst_L, proj, eq_lo, eq_hi)) {
                    auto& dcuts = ctg_cuts[dst_sp][dst_ctg];
                    if (has_cut_in_interval(dcuts, dst_L, eq_lo, eq_hi)) {
                        if (!is_dup_edge) vis_sp[dst_sp] = 1u; // already in exact knot-topological phase!
                    } else if (min_dist_to_interior_cut(dcuts, dst_L, proj) >= MIN_TOPO_TILE_SEP) {
                        auto dit = std::lower_bound(dcuts.begin(), dcuts.end(), proj);
                        if (dit == dcuts.end() || *dit != proj) dcuts.insert(dit, proj);
                        if (!is_dup_edge) {
                            vis_sp[dst_sp] = 1u;
                            q_bfs.emplace_back(dst_sp, dst_ctg, proj);
                        }
                    } else if (!is_dup_edge) {
                        vis_sp[dst_sp] = 1u;
                    }
                }
            }
        }
    };

    std::vector<size_t> qc_sp_order(N);
    std::iota(qc_sp_order.begin(), qc_sp_order.end(), 0u);
    std::sort(qc_sp_order.begin(), qc_sp_order.end(), [&](size_t a, size_t b) {
        return v4_qc_strictly_better(bundles[a].genome, bundles[b].genome);
    });
    for (size_t s : qc_sp_order) {
        for (size_t c = 0; c < ctg_cuts[s].size(); ++c) {
            if (ctg_cuts[s][c].size() < 2u) continue;
            size_t idx = 1u;
            while (idx < ctg_cuts[s][c].size()) {
                uint32_t a = ctg_cuts[s][c][idx - 1u];
                uint32_t b = ctg_cuts[s][c][idx];
                if (b - a <= MAX_SEG_SPAN) {
                    ++idx;
                    continue;
                }
                uint32_t target = a + 10000u;
                if (target + 4500u > b) target = a + ((b - a) >> 1);
                // Place subdivision cuts in neutral intergenic/intronic troughs (never slicing inside a
                // conserved exon, UCE, or tandem gene!), then synchronize across all partner species via
                // Exact Inter-Knot Topological Projection so every exon stays whole in the same room!
                uint32_t cut_p = shift_to_neutral_trough(s, static_cast<uint32_t>(c), target);
                if (cut_p <= a + 2400u || cut_p + 2400u >= b) cut_p = target;
                auto& cuts = ctg_cuts[s][c];
                auto it = std::lower_bound(cuts.begin(), cuts.end(), cut_p);
                if (it == cuts.end() || *it != cut_p) cuts.insert(it, cut_p);
                insert_cut_and_bfs_sync(s, static_cast<uint32_t>(c), cut_p);
            }
        }
    }

    // Step 5D: Exact Inter-Knot Cut-Set Closure (<= 2 passes):
    //   For every primary syntenic chain, check whether each interior cut on one side has a topologically
    //   equivalent cut in `[eq_lo, eq_hi]` on the partner side. If NO cut exists in `[eq_lo, eq_hi]`, at least
    //   one shared homologous anchor knot is torn across rooms -> insert the bracketed projection `proj`
    //   (guarded by `MIN_TOPO_TILE_SEP` to prevent micro-slivers). Zero echo multiplication by construction!
    {
        std::vector<size_t> prim_ord;
        prim_ord.reserve(all_edges.size());
        for (size_t ei = 0; ei < all_edges.size(); ++ei) {
            const auto& e = all_edges[ei];
            if (e.pruned || e.knots.size() < 2u) continue;
            if (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) continue;
            if (e.score >= 1200 || e.has_flank_syn) prim_ord.push_back(ei);
        }
        std::sort(prim_ord.begin(), prim_ord.end(), [&](size_t a, size_t b) {
            if (all_edges[a].score != all_edges[b].score) return all_edges[a].score > all_edges[b].score;
            return a < b;
        });

        std::vector<uint32_t> pend;
        for (int rpass = 0; rpass < 2; ++rpass) {
            size_t n_ins = 0u;
            for (size_t ei : prim_ord) {
                const auto& e = all_edges[ei];
                for (int dir = 0; dir < 2; ++dir) {
                    const bool src_is_u = (dir == 0);
                    const size_t src_sp = static_cast<size_t>(src_is_u ? e.sp_u : e.sp_v);
                    const size_t dst_sp = static_cast<size_t>(src_is_u ? e.sp_v : e.sp_u);
                    const uint32_t src_ctg = src_is_u ? e.ctg_u : e.ctg_v;
                    const uint32_t dst_ctg = src_is_u ? e.ctg_v : e.ctg_u;
                    const uint32_t src_lo = src_is_u ? e.lo_u : e.lo_v, src_hi = src_is_u ? e.hi_u : e.hi_v;
                    const uint32_t L_s = static_cast<uint32_t>(bundles[src_sp].genome.contigs[src_ctg].seq_len());
                    const uint32_t L_d = static_cast<uint32_t>(bundles[dst_sp].genome.contigs[dst_ctg].seq_len());
                    if (L_s < 2400u || L_d < 2400u) continue;
                    const auto& scuts = ctg_cuts[src_sp][src_ctg];
                    auto& dcuts = ctg_cuts[dst_sp][dst_ctg];
                    pend.clear();
                    auto it = std::upper_bound(scuts.begin(), scuts.end(), src_lo + 250u);
                    for (; it != scuts.end() && *it + 250u < src_hi; ++it) {
                        if (*it == 0u || *it >= L_s) continue;
                        uint32_t proj = 0u, eq_lo = 0u, eq_hi = 0u;
                        if (!interp_cut_on_edge_topo(e, src_is_u, *it, L_d, proj, eq_lo, eq_hi)) continue;
                        if (proj < 450u || proj + 450u > L_d) continue;
                        if (has_cut_in_interval(dcuts, L_d, eq_lo, eq_hi)) continue;
                        if (min_dist_to_interior_cut(dcuts, L_d, proj) >= MIN_TOPO_TILE_SEP) pend.push_back(proj);
                    }
                    for (uint32_t pv : pend) {
                        if (min_dist_to_interior_cut(dcuts, L_d, pv) < MIN_TOPO_TILE_SEP) continue;
                        auto dit = std::lower_bound(dcuts.begin(), dcuts.end(), pv);
                        if (dit == dcuts.end() || *dit != pv) { dcuts.insert(dit, pv); ++n_ins; }
                    }
                }
            }
            if (n_ins == 0u) break;
        }
    }
    std::vector<std::vector<std::vector<size_t>>>().swap(ctg_edge_adj);

    // 6. Materialize Atomic Contig Tiles (`SegTileV4`) & Signed Bidirected Quotient Union-Find!
    //    Defer ultra-short `< 1,600 bp` unplaced single-exon draft contigs cleanly to Pass-2 `PanProfileIndexV4`
    //    (when the assembly has `>= 20 kb` total sequence) so two draft fragments never steal each other into
    //    an isolated 2-species block instead of grafting onto the full multi-species ancestral exon profile!
    struct SegTileV4 {
        int      sp  = 0;
        uint32_t ctg = 0;
        uint32_t lo  = 0;
        uint32_t hi  = 0;
    };
    std::vector<SegTileV4> tiles;
    std::vector<std::vector<uint32_t>> tile_base(N);
    std::vector<std::vector<uint8_t>> defer_short_ctg(N);
    for (size_t s = 0; s < N; ++s) {
        const uint64_t g_tot = bundles[s].genome.total_bp;
        tile_base[s].resize(ctg_cuts[s].size(), UINT32_MAX);
        defer_short_ctg[s].assign(ctg_cuts[s].size(), 0u);
        for (size_t c = 0; c < ctg_cuts[s].size(); ++c) {
            uint32_t L = static_cast<uint32_t>(bundles[s].genome.contigs[c].seq_len());
            if (g_tot >= 20000ULL && L < 1600u) {
                defer_short_ctg[s][c] = 1u;
                continue;
            }
            tile_base[s][c] = static_cast<uint32_t>(tiles.size());
            const auto& cuts = ctg_cuts[s][c];
            for (size_t i = 1; i < cuts.size(); ++i) {
                if (cuts[i] > cuts[i - 1u]) {
                    tiles.push_back(SegTileV4{static_cast<int>(s), static_cast<uint32_t>(c), cuts[i - 1u], cuts[i]});
                }
            }
        }
    }
    const size_t T = tiles.size();
    if (T == 0u) return res;

    auto find_tile_at = [&](int sp, uint32_t ctg, uint32_t pos) -> uint32_t {
        if (defer_short_ctg[static_cast<size_t>(sp)][ctg]) return UINT32_MAX;
        const auto& cuts = ctg_cuts[static_cast<size_t>(sp)][ctg];
        if (cuts.size() < 2u) return UINT32_MAX;
        auto it = std::upper_bound(cuts.begin(), cuts.end(), pos);
        size_t idx = (it == cuts.begin()) ? 0u : static_cast<size_t>(it - cuts.begin() - 1);
        if (idx + 1u >= cuts.size()) idx = cuts.size() - 2u;
        return tile_base[static_cast<size_t>(sp)][ctg] + static_cast<uint32_t>(idx);
    };

    // Slice every `BidirChainEdgeV4` across `(tile_u, tile_v)` pairs!
    struct TileLinkV4 {
        uint32_t tu     = 0;
        uint32_t tv     = 0;
        uint8_t  minus  = 0;
        uint8_t  is_dup = 0; // 1 if secondary co-ortholog link
        uint8_t  syn_tier = 1; // 0 = verified macro-syntenic corridor (`max_edge_sc >= 2200 || has_flank_syn`), 1 = isolated
        int32_t  weight = 0;
        int32_t  max_edge_sc = 0;
        int64_t  max_ctg_pair_sc = 0;
        uint32_t u_min  = UINT32_MAX, u_max = 0;
        uint32_t v_min  = UINT32_MAX, v_max = 0;
        uint16_t max_tri = 0;
        bool     has_flank_syn = false;
        bool     has_uce = false;
        bool     has_aa  = false;
        std::vector<QuotientAnchorKnotV4> knots;
    };

    std::unordered_map<uint64_t, size_t> link_map;
    std::vector<TileLinkV4> tile_links;
    tile_links.reserve(all_edges.size() * 2u);

    for (const auto& e : all_edges) {
        if (e.pruned || e.knots.empty()) continue;
        ++res.total_chains_kept;
        const uint8_t minus = (e.strand == '-') ? 1u : 0u;
        const uint8_t is_dup = (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) ? 1u : 0u;
        for (const auto& kn : e.knots) {
            uint32_t tu = find_tile_at(e.sp_u, e.ctg_u, kn.pos_u);
            uint32_t tv = find_tile_at(e.sp_v, e.ctg_v, kn.pos_v);
            if (tu == UINT32_MAX || tv == UINT32_MAX) continue;
            uint64_t key = (static_cast<uint64_t>(tu) << 33) | (static_cast<uint64_t>(tv) << 1) | minus;
            auto [it, ins] = link_map.emplace(key, tile_links.size());
            if (ins) {
                TileLinkV4 tl;
                tl.tu = tu; tl.tv = tv; tl.minus = minus; tl.is_dup = is_dup;
                tile_links.push_back(std::move(tl));
            }
            auto& tl = tile_links[it->second];
            tl.is_dup = std::min(tl.is_dup, is_dup); // if ANY primary edge supports `(tu, tv)`, treat as primary!
            if (is_dup == 0u) {
                tl.max_edge_sc     = std::max(tl.max_edge_sc, e.score);
                tl.max_ctg_pair_sc = std::max(tl.max_ctg_pair_sc, e.ctg_pair_sc);
            }
            tl.weight += static_cast<int32_t>(kn.weight);
            tl.max_tri = std::max(tl.max_tri, e.tri_support);
            tl.has_flank_syn |= e.has_flank_syn;
            tl.u_min = std::min(tl.u_min, kn.pos_u);
            tl.u_max = std::max(tl.u_max, kn.pos_u + 27u);
            tl.v_min = std::min(tl.v_min, kn.pos_v);
            tl.v_max = std::max(tl.v_max, kn.pos_v + 27u);
            if (kn.in_uce) tl.has_uce = true;
            if (kn.gt == 2u) tl.has_aa = true;
            tl.knots.push_back(kn);
        }

        // Interpolated Syntenic Corridor Bridge Links Across Zero-Syncmer Interior Tiles:
        //   On high-GC (`80%+`) avian microchromosomes where Stage-0 syncmer subsampling leaves a `6..12 kb`
        //   interior tile with `0` Stage-0 syncmers even though `e.knots[k-1]` and `e.knots[k]` flank it
        //   colinearly in adjacent synchronized tiles, emit an interior `(tu_mid, tv_mid)` corridor link so
        //   Stage 3 (`align_profiles_dual_gear_v4`) aligns all fast-evolving exons inside that tile!
        if (is_dup == 0u && (e.score >= 1100 || e.has_flank_syn) && e.knots.size() >= 2u) {
            for (size_t k = 1u; k < e.knots.size(); ++k) {
                const auto& ka = e.knots[k - 1u];
                const auto& kb = e.knots[k];
                if (kb.pos_u <= ka.pos_u) continue;
                uint32_t du = kb.pos_u - ka.pos_u;
                uint32_t dv = minus
                    ? ((ka.pos_v >= kb.pos_v) ? (ka.pos_v - kb.pos_v) : UINT32_MAX)
                    : ((kb.pos_v >= ka.pos_v) ? (kb.pos_v - ka.pos_v) : UINT32_MAX);
                if (du < 2400u || du > phys_bp(65000u) || dv == UINT32_MAX || dv < 2400u || dv > phys_bp(65000u)) continue;
                uint32_t dd = (du > dv) ? (du - dv) : (dv - du);
                if (dd > std::max<uint32_t>(phys_bp(14000u), (std::max(du, dv) * 35u) / 100u)) continue;

                uint32_t tu_a = find_tile_at(e.sp_u, e.ctg_u, ka.pos_u);
                uint32_t tu_b = find_tile_at(e.sp_u, e.ctg_u, kb.pos_u);
                uint32_t tv_a = find_tile_at(e.sp_v, e.ctg_v, ka.pos_v);
                uint32_t tv_b = find_tile_at(e.sp_v, e.ctg_v, kb.pos_v);
                if (tu_a == UINT32_MAX || tu_b == UINT32_MAX || tv_a == UINT32_MAX || tv_b == UINT32_MAX) continue;
                if (tu_b <= tu_a + 1u) continue;

                for (uint32_t tu_m = tu_a + 1u; tu_m < tu_b; ++tu_m) {
                    if (tiles[tu_m].sp != e.sp_u || tiles[tu_m].ctg != e.ctg_u) continue;
                    uint32_t mid_u = (tiles[tu_m].lo + tiles[tu_m].hi) >> 1;
                    if (mid_u <= ka.pos_u || mid_u >= kb.pos_u) continue;
                    double frac = static_cast<double>(mid_u - ka.pos_u) / static_cast<double>(du);
                    int64_t mv = static_cast<int64_t>(ka.pos_v) + static_cast<int64_t>(
                        std::llround(frac * (minus ? -static_cast<double>(dv) : static_cast<double>(dv))));
                    if (mv < 0) continue;
                    uint32_t tv_m = find_tile_at(e.sp_v, e.ctg_v, static_cast<uint32_t>(mv));
                    if (tv_m == UINT32_MAX || tiles[tv_m].sp != e.sp_v || tiles[tv_m].ctg != e.ctg_v) continue;
                    bool strictly_interior_v = minus ? (tv_b < tv_m && tv_m < tv_a) : (tv_a < tv_m && tv_m < tv_b);
                    if (!strictly_interior_v) continue;

                    uint64_t key = (static_cast<uint64_t>(tu_m) << 33) | (static_cast<uint64_t>(tv_m) << 1) | minus;
                    auto [it, ins] = link_map.emplace(key, tile_links.size());
                    if (ins) {
                        TileLinkV4 tl;
                        tl.tu = tu_m; tl.tv = tv_m; tl.minus = minus; tl.is_dup = 0u;
                        tile_links.push_back(std::move(tl));
                    }
                    auto& tl = tile_links[it->second];
                    tl.is_dup = 0u;
                    tl.max_edge_sc     = std::max(tl.max_edge_sc, e.score);
                    tl.max_ctg_pair_sc = std::max(tl.max_ctg_pair_sc, e.ctg_pair_sc);
                    tl.weight += 28;
                    tl.max_tri = std::max(tl.max_tri, e.tri_support);
                    tl.has_flank_syn = true;
                    tl.u_min = std::min(tl.u_min, tiles[tu_m].lo);
                    tl.u_max = std::max(tl.u_max, tiles[tu_m].hi);
                    tl.v_min = std::min(tl.v_min, tiles[tv_m].lo);
                    tl.v_max = std::max(tl.v_max, tiles[tv_m].hi);
                }
            }
        }
    }
    // Bound raw knot weight sum by physical span inside the tile, then apply 3-way triangle & macro-synteny corridor priority!
    for (auto& tl : tile_links) {
        uint32_t sp_u = (tl.u_max > tl.u_min) ? (tl.u_max - tl.u_min) : 24u;
        uint32_t sp_v = (tl.v_max > tl.v_min) ? (tl.v_max - tl.v_min) : 24u;
        int32_t raw_cap = static_cast<int32_t>(std::min(sp_u, sp_v)) * 2 + 80;
        int32_t base_w  = std::min(tl.weight, raw_cap);
        // Require genuine chromosome/scaffold synteny (`max_ctg_pair_sc >= 8000 || has_flank_syn || max_edge_sc >= 6500`)
        // for `syn_tier == 0` so isolated 2R-WGD ohnolog singletons (`score ~ 3,000`) NEVER outrank true syntenic tiles!
        tl.syn_tier = (tl.is_dup == 0u && (tl.max_ctg_pair_sc >= 8000 || tl.has_flank_syn || tl.max_edge_sc >= 6500)) ? 0u : 1u;
        if (tl.syn_tier == 0u && base_w < 20) base_w = 20;
        int32_t syn_mult = (tl.max_ctg_pair_sc >= 18000 || tl.max_edge_sc >= 6500) ? 3 : (tl.syn_tier == 0u ? 2 : 1);
        tl.weight = base_w * (1 + std::min<uint16_t>(3u, tl.max_tri)) * syn_mult;
    }
    std::unordered_map<uint64_t, size_t>().swap(link_map);

    // Sort `tile_links`: 1) Primary before Dup, 2) Macro-Syntenic Corridor (`syn_tier == 0`) before isolated links, 3) Weight DESC!
    std::vector<size_t> tl_ord(tile_links.size());
    std::iota(tl_ord.begin(), tl_ord.end(), 0u);
    std::sort(tl_ord.begin(), tl_ord.end(), [&](size_t a, size_t b) {
        const auto& la = tile_links[a];
        const auto& lb = tile_links[b];
        if (la.is_dup != lb.is_dup)     return la.is_dup < lb.is_dup;
        if (la.syn_tier != lb.syn_tier) return la.syn_tier < lb.syn_tier;
        if (la.weight != lb.weight)     return la.weight > lb.weight;
        const auto& ua = tiles[la.tu], &ub = tiles[lb.tu];
        if (ua.sp != ub.sp)   return ua.sp < ub.sp;
        if (ua.ctg != ub.ctg) return ua.ctg < ub.ctg;
        if (ua.lo != ub.lo)   return ua.lo < ub.lo;
        const auto& va = tiles[la.tv], &vb = tiles[lb.tv];
        if (va.sp != vb.sp)   return va.sp < vb.sp;
        if (va.ctg != vb.ctg) return va.ctg < vb.ctg;
        return va.lo < vb.lo;
    });

    // Signed DSU with per-component species-copy counter (`forbids merging two DIFFERENT primary tiles`
    // of the same species into one room, preventing staggered transitive collapse across chromosomes,
    // while allowing genuine `is_dup == 1` co-ortholog tiles up to `MAX_V4_COPIES_PER_SP`!)
    std::vector<uint32_t> dsu_par(T);
    std::vector<uint8_t>  dsu_flip(T, 0u); // parity relative to parent (`0` = '+', `1` = '-')
    std::vector<std::vector<uint32_t>> comp_members(T);
    for (uint32_t i = 0; i < T; ++i) {
        dsu_par[i] = i;
        comp_members[i].push_back(i);
    }

    auto find_root = [&](uint32_t x) -> std::pair<uint32_t, uint8_t> {
        uint8_t parity = 0u;
        uint32_t cur = x;
        while (dsu_par[cur] != cur) {
            parity ^= dsu_flip[cur];
            cur = dsu_par[cur];
        }
        // Path compression
        uint32_t p = x;
        uint8_t acc = 0u;
        while (dsu_par[p] != cur) {
            uint32_t nxt = dsu_par[p];
            uint8_t f = dsu_flip[p];
            dsu_par[p] = cur;
            dsu_flip[p] = parity ^ acc;
            acc ^= f;
            p = nxt;
        }
        return {cur, parity};
    };

    // Precompute reciprocal best primary weight `best_prim_w[(tile_id, target_sp, target_ctg)]` so minor intra-contig
    // boundary-knot spillover (`< 45%` onto an adjacent tile of `target_ctg`) can NEVER glue `Tile_B0` to `Tile_A1`,
    // while preserving non-overlapping multi-scaffold draft tiling (`scaf_A` + `scaf_B` on distinct contigs)!
    auto pack_tile_sp_ctg = [](uint32_t tid, int sp, uint32_t ctg) noexcept -> uint64_t {
        return (static_cast<uint64_t>(tid & 0x3FFFFFFu) << 38) |
               (static_cast<uint64_t>(static_cast<uint32_t>(sp) & 0x3FFFu) << 24) |
               static_cast<uint64_t>(ctg & 0xFFFFFFu);
    };
    auto is_scaf_boundary_or_short = [&](uint32_t tid) noexcept -> bool {
        const auto& t = tiles[tid];
        uint32_t Lc = static_cast<uint32_t>(bundles[static_cast<size_t>(t.sp)].genome.contigs[t.ctg].seq_len());
        return (Lc <= 75000u) || (t.lo <= 3200u) || (t.hi + 3200u >= Lc);
    };
    std::unordered_map<uint64_t, int32_t> best_prim_w;
    best_prim_w.reserve(tile_links.size() * 2u + 64u);
    for (const auto& tl : tile_links) {
        if (tl.is_dup != 0u) continue;
        uint64_t ku = pack_tile_sp_ctg(tl.tu, tiles[tl.tv].sp, tiles[tl.tv].ctg);
        uint64_t kv = pack_tile_sp_ctg(tl.tv, tiles[tl.tu].sp, tiles[tl.tu].ctg);
        auto& wu = best_prim_w[ku]; wu = std::max(wu, tl.weight);
        auto& wv = best_prim_w[kv]; wv = std::max(wv, tl.weight);
    }

    for (size_t li : tl_ord) {
        const auto& tl = tile_links[li];
        if (tl.knots.size() < 2u && tl.weight < 36) continue;
        if (tl.is_dup == 0u) {
            uint64_t ku = pack_tile_sp_ctg(tl.tu, tiles[tl.tv].sp, tiles[tl.tv].ctg);
            uint64_t kv = pack_tile_sp_ctg(tl.tv, tiles[tl.tu].sp, tiles[tl.tu].ctg);
            if (tl.weight * 100 < best_prim_w[ku] * 45 || tl.weight * 100 < best_prim_w[kv] * 45) {
                continue; // intra-contig boundary spillover link — skip!
            }
        }
        auto [ru, pu] = find_root(tl.tu);
        auto [rv, pv] = find_root(tl.tv);
        if (ru == rv) continue;

        // Check species collision rules between `comp_members[ru]` and `comp_members[rv]`:
        //   - For `is_dup == 0` (primary orthology): NEVER merge two tiles on the SAME contig (`0%` intra-contig collapse!),
        //     and ONLY allow distinct-contig co-residence (`<= 3` fragments) when BOTH tiles are scaffold-end or `<= 55 kb`
        //     draft scaffolds meeting at an assembly gap inside a single chromosome locus!
        //   - For `is_dup == 1` (tandem / duplicated co-ortholog): allow up to `MAX_V4_COPIES_PER_SP` copies of
        //     the duplicated species, provided NO other species exceeds 1 copy without duplication support!
        bool can_merge = true;
        if (tl.is_dup == 0u) {
            for (uint32_t ma : comp_members[ru]) {
                int spa = tiles[ma].sp;
                uint32_t sp_cnt_union = 0u;
                for (uint32_t mx : comp_members[ru]) if (tiles[mx].sp == spa) ++sp_cnt_union;
                for (uint32_t mb : comp_members[rv]) {
                    if (tiles[mb].sp != spa) continue;
                    ++sp_cnt_union;
                    if (tiles[ma].ctg == tiles[mb].ctg || sp_cnt_union > 12u ||
                        !is_scaf_boundary_or_short(ma) || !is_scaf_boundary_or_short(mb)) {
                        can_merge = false;
                        break;
                    }
                }
                if (!can_merge) break;
            }
        } else {
            // Strict Phylogenetic `1-to-Many` Co-Ortholog Merge (`tl.is_dup == 1`):
            // Unite a duplicated co-ortholog component `small_r` (`Copy 2`) with the orthologous component `big_r` (`Copy 1`)
            // ONLY when:
            //   1) `tl.weight >= 160` (multi-anchor gene homology),
            //   2) Every species in `small_r` ALREADY has its primary `Copy 1` inside `big_r` (strict lineage/clade subset —
            //      never steals a species's sole orthologous tile into an ancient paralog room!),
            //   3) At least half of the species in `big_r` are single-copy outgroups (`pop_small * 2 <= pop_big` when `N > 2`),
            //   4) Every tile in `small_r` is either CIS-tandem (`<= 180 kb` on the same contig as `Copy 1` in `big_r`)
            //      or on a `<= 120 kb` draft scaffold!
            if (tl.weight < 160) continue;
            std::vector<uint8_t> cnt_u(N, 0u), cnt_v(N, 0u);
            uint32_t pop_u = 0u, pop_v = 0u;
            for (uint32_t ma : comp_members[ru]) if (++cnt_u[static_cast<size_t>(tiles[ma].sp)] == 1u) ++pop_u;
            for (uint32_t mb : comp_members[rv]) if (++cnt_v[static_cast<size_t>(tiles[mb].sp)] == 1u) ++pop_v;

            const bool u_is_big = (pop_u >= pop_v);
            const auto& big_mems   = u_is_big ? comp_members[ru] : comp_members[rv];
            const auto& small_mems = u_is_big ? comp_members[rv] : comp_members[ru];
            const auto& cnt_big    = u_is_big ? cnt_u : cnt_v;
            const auto& cnt_small  = u_is_big ? cnt_v : cnt_u;
            const uint32_t pop_big   = u_is_big ? pop_u : pop_v;
            const uint32_t pop_small = u_is_big ? pop_v : pop_u;

            if (pop_big < 2u || (N > 2u && pop_small * 2u > pop_big)) {
                can_merge = false;
            } else {
                for (size_t s = 0; s < N; ++s) {
                    if (cnt_u[s] + cnt_v[s] > MAX_V4_COPIES_PER_SP) { can_merge = false; break; }
                    if (cnt_small[s] > 0u && cnt_big[s] == 0u) { can_merge = false; break; }
                }
            }
            if (can_merge) {
                for (uint32_t ms : small_mems) {
                    const auto& ts = tiles[ms];
                    uint32_t Ls = static_cast<uint32_t>(bundles[static_cast<size_t>(ts.sp)].genome.contigs[ts.ctg].seq_len());
                    if (Ls <= 120000u) continue;
                    bool cis_prox = false;
                    for (uint32_t mb : big_mems) {
                        const auto& tb = tiles[mb];
                        if (tb.sp != ts.sp || tb.ctg != ts.ctg) continue;
                        uint32_t dist = (tb.hi <= ts.lo) ? (ts.lo - tb.hi) : ((ts.hi <= tb.lo) ? (tb.lo - ts.hi) : 0u);
                        if (dist <= phys_bp(180000u)) { cis_prox = true; break; }
                    }
                    if (!cis_prox) { can_merge = false; break; }
                }
            }
        }
        if (!can_merge) continue;

        if (comp_members[ru].size() < comp_members[rv].size()) {
            std::swap(ru, rv);
            std::swap(pu, pv);
        }
        dsu_par[rv] = ru;
        dsu_flip[rv] = pu ^ pv ^ tl.minus;
        comp_members[ru].insert(comp_members[ru].end(), comp_members[rv].begin(), comp_members[rv].end());
        std::vector<uint32_t>().swap(comp_members[rv]);
    }

    // 6b. Topological Two-Sided Colinear Synteny Sandwich Unification (`100%` species-order & thread invariant!):
    //     Whenever an interior tile `t` (`<= 24 kb`, e.g. a rapidly evolving microchromosomal neutral tile in
    //     `Palaeognathae` or a singleton long-branch species `melUnd1` / `N3a_hummingbird` / `SpG_palaeo`) is
    //     immediately bounded on the SAME contig by `t - 1` in multi-species `Room L` and `t + 1` in multi-species
    //     `Room R` (`R_L != R_R`), group all tiles sharing the canonical oriented sandwich key `(min(R_L, R_R), max(R_L, R_R))`
    //     and unite species-disjoint syntenic partners!
    std::vector<uint8_t> sandwich_bridged(T, 0u);
    {
        struct SandwichEntry {
            uint32_t tid;
            uint8_t  rel_orient; // 0 if `(R_prev < R_next)` forward, 1 if `(R_next < R_prev)` inverted
        };
        std::map<std::pair<uint32_t, uint32_t>, std::vector<SandwichEntry>> by_flanks;
        for (uint32_t tid = 1u; tid + 1u < T; ++tid) {
            const auto& tc = tiles[tid];
            if (tc.hi - tc.lo > 42000u) continue;
            const auto& tp = tiles[tid - 1u];
            const auto& tn = tiles[tid + 1u];
            if (tp.sp != tc.sp || tp.ctg != tc.ctg || tp.hi != tc.lo) continue;
            if (tn.sp != tc.sp || tn.ctg != tc.ctg || tc.hi != tn.lo) continue;
            auto [rp, pp] = find_root(tid - 1u);
            auto [rn, pn] = find_root(tid + 1u);
            if (rp == rn || comp_members[rp].size() < 2u || comp_members[rn].size() < 2u) continue;
            // Require consistent relative parity across `(prev, next)` (`pp == pn` along a non-inverting synteny corridor)
            if (pp != pn) continue;
            if (rp < rn) {
                by_flanks[{rp, rn}].push_back(SandwichEntry{tid, pp});
            } else {
                by_flanks[{rn, rp}].push_back(SandwichEntry{tid, static_cast<uint8_t>(pp ^ 1u)});
            }
        }
        for (const auto& [flk_pair, entries] : by_flanks) {
            (void)flk_pair;
            if (entries.size() < 2u) continue;
            for (size_t i = 1u; i < entries.size(); ++i) {
                uint32_t ta = entries[0].tid, tb = entries[i].tid;
                uint8_t  req_minus = entries[0].rel_orient ^ entries[i].rel_orient;
                auto [ru, pu] = find_root(ta);
                auto [rv, pv] = find_root(tb);
                if (ru == rv) continue;
                bool disjoint_sp = true;
                for (uint32_t ma : comp_members[ru]) {
                    int spa = tiles[ma].sp;
                    for (uint32_t mb : comp_members[rv]) {
                        if (tiles[mb].sp == spa) { disjoint_sp = false; break; }
                    }
                    if (!disjoint_sp) break;
                }
                if (!disjoint_sp) continue;
                if (comp_members[ru].size() < comp_members[rv].size()) {
                    std::swap(ru, rv);
                    std::swap(pu, pv);
                }
                dsu_par[rv] = ru;
                dsu_flip[rv] = pu ^ pv ^ req_minus;
                comp_members[ru].insert(comp_members[ru].end(), comp_members[rv].begin(), comp_members[rv].end());
                std::vector<uint32_t>().swap(comp_members[rv]);
                sandwich_bridged[ta] = 1u;
                sandwich_bridged[tb] = 1u;
            }
        }
    }

    // Truth-free Stage-1 tearing metric: fraction of primary syntenic anchor pairs (exact homologous base pairs on
    // well-supported 1-to-1 chains) whose two ends were assigned to DIFFERENT rooms. This measures cut misplacement
    // directly, independent of any annotation, and is reported in `stats.json` as `stage1_anchor_tearing_pct`.
    for (const auto& e : all_edges) {
        if (e.pruned || e.knots.size() < 2u) continue;
        if (e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u) continue;
        if (e.score < 1200 && !e.has_flank_syn) continue;
        for (const auto& kn : e.knots) {
            uint32_t tu = find_tile_at(e.sp_u, e.ctg_u, kn.pos_u);
            uint32_t tv = find_tile_at(e.sp_v, e.ctg_v, kn.pos_v);
            if (tu == UINT32_MAX || tv == UINT32_MAX) continue;
            ++res.anchor_pairs_total;
            if (find_root(tu).first != find_root(tv).first) ++res.anchor_pairs_torn;
        }
    }

    // 7. Materialize Frame-Free `QuotientRoomV4`s from Multi-Tile Connected Components!
    //    Compute tight coordinate bounds `[tight_lo, tight_hi)` per tile from incident `tile_links`
    //    (padded by `+-900 bp` inside the tile's exclusive `[lo, hi)` domain so adjacent exons/flanks
    //    are never clipped while remaining 100% disjoint from neighboring tiles!).
    struct TileSpanAcc {
        uint32_t min_p = UINT32_MAX;
        uint32_t max_p = 0u;
        int64_t  total_w = 0;
        int64_t  prim_w  = 0;
        int64_t  dup_w   = 0;
        bool     has_uce = false;
        bool     has_aa  = false;
        bool     has_prim_link = false;
        bool     has_dup_link  = false;
    };
    std::vector<TileSpanAcc> tile_acc(T);
    std::unordered_map<uint32_t, std::vector<size_t>> comp_links;

    for (uint32_t tid = 0u; tid < T; ++tid) {
        if (sandwich_bridged[tid]) {
            auto [rt, _] = find_root(tid);
            comp_links[rt]; // ensure sandwich-unified rooms exist even if a bridged tile had 0 Stage-0 syncmers!
            tile_acc[tid].min_p = tiles[tid].lo;
            tile_acc[tid].max_p = tiles[tid].hi;
            tile_acc[tid].total_w = std::max<int64_t>(tile_acc[tid].total_w, 50);
            tile_acc[tid].prim_w  = std::max<int64_t>(tile_acc[tid].prim_w, 50);
            tile_acc[tid].has_prim_link = true;
        }
    }

    for (size_t li = 0; li < tile_links.size(); ++li) {
        const auto& tl = tile_links[li];
        auto [ru, pu] = find_root(tl.tu);
        auto [rv, pv] = find_root(tl.tv);
        if (ru != rv) continue;
        if ((pu ^ pv) != tl.minus) continue; // enforce 100% consistent bidirected orientation!

        comp_links[ru].push_back(li);
        auto& au = tile_acc[tl.tu];
        au.min_p = std::min(au.min_p, tl.u_min);
        au.max_p = std::max(au.max_p, tl.u_max);
        au.total_w += tl.weight;
        if (tl.is_dup == 0u) au.prim_w += tl.weight; else au.dup_w += tl.weight;
        au.has_uce |= tl.has_uce;
        au.has_aa  |= tl.has_aa;
        au.has_prim_link |= (tl.is_dup == 0u);
        au.has_dup_link  |= (tl.is_dup != 0u);

        auto& av = tile_acc[tl.tv];
        av.min_p = std::min(av.min_p, tl.v_min);
        av.max_p = std::max(av.max_p, tl.v_max);
        av.total_w += tl.weight;
        if (tl.is_dup == 0u) av.prim_w += tl.weight; else av.dup_w += tl.weight;
        av.has_uce |= tl.has_uce;
        av.has_aa  |= tl.has_aa;
        av.has_prim_link |= (tl.is_dup == 0u);
        av.has_dup_link  |= (tl.is_dup != 0u);
    }

    // Step 7A: Detect straddling overhangs on `copy_rank == 0` tiles (`when a tile has primary links to an adjacent
    // multi-species DSU component r_other != r_self`), splitting cleanly at the exact inter-room knot midpoint so
    // the straddling half is released unclaimed for `r_other` instead of being trapped unaligned!
    std::vector<uint32_t> straddle_left_max(T, 0u);
    std::vector<uint32_t> straddle_right_min(T, UINT32_MAX);
    for (const auto& tl : tile_links) {
        if (tl.is_dup != 0u || tl.weight < 36) continue;
        auto [ru, _pu] = find_root(tl.tu);
        auto [rv, _pv] = find_root(tl.tv);
        if (ru == rv) continue;
        if (comp_members[rv].size() >= 2u && tile_acc[tl.tu].max_p > tile_acc[tl.tu].min_p) {
            if (tl.u_max <= tile_acc[tl.tu].min_p) straddle_left_max[tl.tu] = std::max(straddle_left_max[tl.tu], tl.u_max);
            if (tl.u_min >= tile_acc[tl.tu].max_p) straddle_right_min[tl.tu] = std::min(straddle_right_min[tl.tu], tl.u_min);
        }
        if (comp_members[ru].size() >= 2u && tile_acc[tl.tv].max_p > tile_acc[tl.tv].min_p) {
            if (tl.v_max <= tile_acc[tl.tv].min_p) straddle_left_max[tl.tv] = std::max(straddle_left_max[tl.tv], tl.v_max);
            if (tl.v_min >= tile_acc[tl.tv].max_p) straddle_right_min[tl.tv] = std::min(straddle_right_min[tl.tv], tl.v_min);
        }
    }

    std::vector<QuotientRoomV4> built_rooms;
    built_rooms.reserve(comp_links.size());

    for (auto& [root_id, l_indices] : comp_links) {
        const auto& tvec = comp_members[root_id];
        if (tvec.size() < 2u) continue;

        QuotientRoomV4 room;
        // Canonical orientation of the room: ensure the highest-QC member in the room has `strand == '+'`!
        size_t best_mem_idx = 0u;
        for (size_t i = 1; i < tvec.size(); ++i) {
            const auto& ga = bundles[static_cast<size_t>(tiles[tvec[i]].sp)].genome;
            const auto& gb = bundles[static_cast<size_t>(tiles[tvec[best_mem_idx]].sp)].genome;
            if (v4_qc_strictly_better(ga, gb) ||
                (tiles[tvec[i]].sp == tiles[tvec[best_mem_idx]].sp && tile_acc[tvec[i]].total_w > tile_acc[tvec[best_mem_idx]].total_w)) {
                best_mem_idx = i;
            }
        }
        uint8_t ref_par = find_root(tvec[best_mem_idx]).second;

        // Assign `copy_rank` (`0, 1, 2`) when a species has >= 2 tiles in this room, ordered by `total_w DESC`!
        std::vector<uint32_t> sorted_tiles = tvec;
        std::sort(sorted_tiles.begin(), sorted_tiles.end(), [&](uint32_t a, uint32_t b) {
            if (tiles[a].sp != tiles[b].sp)     return tiles[a].sp < tiles[b].sp;
            if (tile_acc[a].total_w != tile_acc[b].total_w) return tile_acc[a].total_w > tile_acc[b].total_w;
            if (tiles[a].ctg != tiles[b].ctg)   return tiles[a].ctg < tiles[b].ctg;
            return tiles[a].lo < tiles[b].lo;
        });

        std::unordered_map<uint32_t, uint16_t> tile_to_mem;
        int prev_sp = -1;
        uint8_t cur_dup_rank = 0u;
        uint8_t sp_tile_cnt  = 0u;
        uint32_t prim_tid    = 0u;
        int64_t primary_w    = 1;
        std::vector<uint32_t> eff0_ctgs;

        for (uint32_t tid : sorted_tiles) {
            const auto& acc = tile_acc[tid];
            if (acc.max_p <= acc.min_p) continue;
            const auto& tl = tiles[tid];
            bool as_scaf_frag = false;
            uint8_t eff_rank = 0u;
            if (tl.sp != prev_sp) {
                prev_sp      = tl.sp;
                cur_dup_rank = 0u;
                sp_tile_cnt  = 1u;
                prim_tid     = tid;
                primary_w    = std::max<int64_t>(1, acc.total_w);
                eff0_ctgs.assign(1u, tl.ctg);
            } else {
                ++sp_tile_cnt;
                if (sp_tile_cnt > 12u) continue;
                const bool distinct_eff0_ctg = (std::find(eff0_ctgs.begin(), eff0_ctgs.end(), tl.ctg) == eff0_ctgs.end());
                if (distinct_eff0_ctg && acc.has_prim_link && acc.prim_w >= acc.dup_w &&
                    is_scaf_boundary_or_short(tid) && is_scaf_boundary_or_short(prim_tid)) {
                    as_scaf_frag = true;
                    eff_rank = 0u;
                    eff0_ctgs.push_back(tl.ctg);
                } else {
                    ++cur_dup_rank;
                    if (cur_dup_rank >= MAX_V4_COPIES_PER_SP) continue;
                    eff_rank = cur_dup_rank;
                    room.contains_duplication = true;
                }
            }

            uint32_t ctg_len = static_cast<uint32_t>(bundles[static_cast<size_t>(tl.sp)].genome.contigs[tl.ctg].seq_len());
            uint32_t s_lo = tl.lo;
            uint32_t s_hi = tl.hi;
            if (eff_rank > 0u) {
                // For secondary (`copy_rank >= 1`) segmental duplications, bound tightly around the duplicated locus!
                uint32_t pad = (ctg_len <= 18000u) ? 2400u : 1400u;
                s_lo = (acc.min_p > tl.lo + pad) ? (acc.min_p - pad) : tl.lo;
                s_hi = std::min(tl.hi, acc.max_p + pad);
                if ((s_hi - s_lo) * 10u >= (tl.hi - tl.lo) * 6u) {
                    s_lo = tl.lo;
                    s_hi = tl.hi;
                }
            } else {
                if (straddle_left_max[tid] > tl.lo && straddle_left_max[tid] <= acc.min_p) {
                    s_lo = straddle_left_max[tid] + ((acc.min_p - straddle_left_max[tid]) >> 1);
                } else if (ctg_len > 18000u && tl.lo == 0u && acc.min_p > 3600u) {
                    s_lo = acc.min_p - 3600u;
                }
                if (straddle_right_min[tid] < tl.hi && straddle_right_min[tid] >= acc.max_p) {
                    s_hi = acc.max_p + ((straddle_right_min[tid] - acc.max_p) >> 1);
                } else if (ctg_len > 18000u && tl.hi == ctg_len && acc.max_p + 3600u < tl.hi) {
                    s_hi = acc.max_p + 3600u;
                }
            }
            if (s_hi <= s_lo + 20u) continue;

            uint8_t p_t = find_root(tid).second ^ ref_par;
            RoomMemberV4 rm;
            rm.sp        = tl.sp;
            rm.ctg       = tl.ctg;
            rm.start     = s_lo;
            rm.end       = s_hi;
            rm.strand    = p_t ? '-' : '+';
            rm.copy_rank = eff_rank;
            rm.copy_conf = (eff_rank == 0u) ? 1.0f : std::clamp(static_cast<float>(acc.total_w) / static_cast<float>(primary_w), 0.25f, 0.99f);
            rm.has_uce   = acc.has_uce;
            rm.has_aa_orf = acc.has_aa;
            rm.is_scaf_frag = as_scaf_frag;

            room.contains_uce |= rm.has_uce;
            room.contains_coding_aa |= rm.has_aa_orf;
            tile_to_mem[tid] = static_cast<uint16_t>(room.members.size());
            room.members.push_back(rm);
        }

        // Require at least 2 distinct species in a valid `QuotientRoomV4`
        int first_sp = room.members.empty() ? -1 : room.members[0].sp;
        bool multi_sp = false;
        for (const auto& m : room.members) if (m.sp != first_sp) { multi_sp = true; break; }
        if (!multi_sp) continue;

        // Convert `tile_links` knots into room-relative `RoomSeedHint`s for Stage 2/3!
        for (size_t li : l_indices) {
            const auto& tl = tile_links[li];
            auto ita = tile_to_mem.find(tl.tu);
            auto itb = tile_to_mem.find(tl.tv);
            if (ita == tile_to_mem.end() || itb == tile_to_mem.end()) continue;
            const auto& ma = room.members[ita->second];
            const auto& mb = room.members[itb->second];
            for (const auto& kn : tl.knots) {
                const uint32_t klen = (kn.gt == 0u) ? 21u : ((kn.gt == 1u) ? 24u : 27u);
                if (kn.pos_u < ma.start || kn.pos_u + klen > ma.end) continue;
                if (kn.pos_v < mb.start || kn.pos_v + klen > mb.end) continue;
                uint32_t ra = (ma.strand == '+') ? (kn.pos_u - ma.start) : (ma.end - (kn.pos_u + klen));
                uint32_t rb = (mb.strand == '+') ? (kn.pos_v - mb.start) : (mb.end - (kn.pos_v + klen));
                room.seed_hints.push_back(QuotientRoomV4::RoomSeedHint{
                    ita->second, itb->second, ra, rb, kn.gt, kn.in_uce
                });
            }
        }
        if (room.seed_hints.size() > 1u) {
            std::sort(room.seed_hints.begin(), room.seed_hints.end(),
                      [](const QuotientRoomV4::RoomSeedHint& x, const QuotientRoomV4::RoomSeedHint& y) {
                          if (x.mem_a != y.mem_a) return x.mem_a < y.mem_a;
                          if (x.mem_b != y.mem_b) return x.mem_b < y.mem_b;
                          if (x.rel_a != y.rel_a) return x.rel_a < y.rel_a;
                          if (x.rel_b != y.rel_b) return x.rel_b < y.rel_b;
                          return x.gt < y.gt;
                      });
        }
        built_rooms.push_back(std::move(room));
    }

    // Canonically sort initial DSU rooms before Step 7B (`100%` deterministic!)
    std::sort(built_rooms.begin(), built_rooms.end(), [](const QuotientRoomV4& a, const QuotientRoomV4& b) {
        const auto& ma = a.members[0];
        const auto& mb = b.members[0];
        if (ma.sp != mb.sp)       return ma.sp < mb.sp;
        if (ma.ctg != mb.ctg)     return ma.ctg < mb.ctg;
        if (ma.start != mb.start) return ma.start < mb.start;
        return ma.end < mb.end;
    });

    // Step 7B: Disjoint Primary Syntenic Room Completion & Orphaned Syntenic Gap Rescue!
    //   1) Completes existing `QuotientRoomV4`s that lost a species due to straddling tile boundaries by projecting
    //      along verified `is_dup == 0` primary chains into `claimed_ivs`-free gaps (`0-bp` primary overlap!).
    //   2) Rescues multi-species syntenic gaps where an entire tile became a 1-species singleton in DSU (`recovering
    //      the missing 10..20% orthologous chromosome spans cleanly in Stage 1 for full Pass-1 WFA+HMM+POG alignment!`).
    {
        auto merge_disjoint_ivs = [](std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
            if (ivs.empty()) return;
            std::sort(ivs.begin(), ivs.end());
            size_t w = 0u;
            for (size_t i = 1u; i < ivs.size(); ++i) {
                if (ivs[i].first <= ivs[w].second) {
                    ivs[w].second = std::max(ivs[w].second, ivs[i].second);
                } else {
                    ivs[++w] = ivs[i];
                }
            }
            ivs.resize(w + 1u);
        };

        std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> claimed_ivs(N);
        for (size_t s = 0; s < N; ++s) {
            claimed_ivs[s].resize(bundles[s].genome.contigs.size());
            if (s < res.retro_pseudogene_mask.size()) {
                for (size_t c = 0; c < std::min(claimed_ivs[s].size(), res.retro_pseudogene_mask[s].size()); ++c) {
                    for (const auto& kv : res.retro_pseudogene_mask[s][c]) {
                        if (kv.second > kv.first) claimed_ivs[s][c].push_back(kv);
                    }
                }
            }
        }
        for (const auto& rm : built_rooms) {
            for (const auto& m : rm.members) {
                if (m.copy_rank == 0u && m.end > m.start) {
                    claimed_ivs[static_cast<size_t>(m.sp)][m.ctg].emplace_back(m.start, m.end);
                }
            }
        }
        for (size_t s = 0; s < N; ++s) {
            for (auto& v : claimed_ivs[s]) merge_disjoint_ivs(v);
        }

        auto best_unclaimed_subiv = [](const std::vector<std::pair<uint32_t, uint32_t>>& ivs,
                                       uint32_t lo, uint32_t hi) noexcept -> std::pair<uint32_t, uint32_t> {
            if (hi <= lo) return {0u, 0u};
            if (ivs.empty()) return {lo, hi};
            auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(lo, UINT32_MAX));
            if (it != ivs.begin()) {
                auto pv = std::prev(it);
                if (pv->second > lo) it = pv;
            }
            uint32_t cur = lo;
            uint32_t best_s = 0u, best_e = 0u;
            for (; it != ivs.end() && it->first < hi; ++it) {
                if (it->first > cur) {
                    uint32_t seg_e = std::min(hi, it->first);
                    if (seg_e - cur > best_e - best_s) { best_s = cur; best_e = seg_e; }
                }
                if (it->second > cur) cur = it->second;
                if (cur >= hi) break;
            }
            if (cur < hi && (hi - cur > best_e - best_s)) { best_s = cur; best_e = hi; }
            return {best_s, best_e};
        };

        auto claim_subiv = [](std::vector<std::pair<uint32_t, uint32_t>>& ivs, uint32_t lo, uint32_t hi) {
            if (hi <= lo) return;
            auto it = std::lower_bound(ivs.begin(), ivs.end(), std::make_pair(lo, hi));
            ivs.insert(it, {lo, hi});
            size_t w = 0u;
            for (size_t i = 1u; i < ivs.size(); ++i) {
                if (ivs[i].first <= ivs[w].second) ivs[w].second = std::max(ivs[w].second, ivs[i].second);
                else ivs[++w] = ivs[i];
            }
            ivs.resize(w + 1u);
        };

        std::vector<std::vector<std::vector<size_t>>> prim_adj(N);
        for (size_t s = 0; s < N; ++s) prim_adj[s].resize(bundles[s].genome.contigs.size());
        for (size_t ei = 0; ei < all_edges.size(); ++ei) {
            const auto& e = all_edges[ei];
            if (e.pruned || e.copy_rank_v_for_u > 0u || e.copy_rank_u_for_v > 0u || e.knots.size() < 2u) continue;
            if (e.score < 950 && !e.has_flank_syn) continue;
            prim_adj[static_cast<size_t>(e.sp_u)][e.ctg_u].push_back(ei);
            prim_adj[static_cast<size_t>(e.sp_v)][e.ctg_v].push_back(ei);
        }
        for (size_t s = 0; s < N; ++s) {
            for (auto& adj : prim_adj[s]) {
                std::sort(adj.begin(), adj.end(), [&](size_t a, size_t b) {
                    const auto& ea = all_edges[a], &eb = all_edges[b];
                    if (ea.ctg_pair_sc != eb.ctg_pair_sc) return ea.ctg_pair_sc > eb.ctg_pair_sc;
                    if (ea.score != eb.score) return ea.score > eb.score;
                    return a < b;
                });
            }
        }

        auto project_chain_slice = [](const BidirChainEdgeV4& e, bool src_is_u,
                                      uint32_t s_lo, uint32_t s_hi, uint32_t pad_bp,
                                      uint32_t dst_L) noexcept -> std::pair<uint32_t, uint32_t> {
            if (s_hi <= s_lo || e.knots.size() < 2u || dst_L < 120u) return {0u, 0u};
            uint32_t c_lo = src_is_u ? e.lo_u : e.lo_v;
            uint32_t c_hi = src_is_u ? e.hi_u : e.hi_v;
            uint32_t ext_lo = (c_lo > 1200u) ? (c_lo - 1200u) : 0u;
            uint32_t ext_hi = c_hi + 1200u;
            uint32_t qa = std::max(s_lo, ext_lo);
            uint32_t qb = std::min(s_hi, ext_hi);
            if (qb <= qa + 150u) return {0u, 0u};
            uint32_t core_a = std::max(s_lo, c_lo), core_b = std::min(s_hi, c_hi);
            if (core_b <= core_a + 80u && e.score < 2200) return {0u, 0u};

            const bool minus = (e.strand == '-');
            auto map_pt = [&](uint32_t q) noexcept -> int64_t {
                if (src_is_u) {
                    const auto& kf = e.knots.front();
                    const auto& kb = e.knots.back();
                    if (q <= kf.pos_u) {
                        int64_t du = std::min<uint32_t>(1800u, kf.pos_u - q);
                        return static_cast<int64_t>(kf.pos_v) + (minus ? +du : -du);
                    }
                    if (q >= kb.pos_u) {
                        int64_t du = std::min<uint32_t>(1800u, q - kb.pos_u);
                        return static_cast<int64_t>(kb.pos_v) + (minus ? -du : +du);
                    }
                    for (size_t k = 1u; k < e.knots.size(); ++k) {
                        if (q >= e.knots[k - 1u].pos_u && q <= e.knots[k].pos_u) {
                            uint32_t du = e.knots[k].pos_u - e.knots[k - 1u].pos_u;
                            if (du == 0u) return static_cast<int64_t>(e.knots[k - 1u].pos_v);
                            double fr = static_cast<double>(q - e.knots[k - 1u].pos_u) / static_cast<double>(du);
                            int64_t dv = static_cast<int64_t>(e.knots[k].pos_v) - static_cast<int64_t>(e.knots[k - 1u].pos_v);
                            return static_cast<int64_t>(e.knots[k - 1u].pos_v) + static_cast<int64_t>(std::llround(fr * static_cast<double>(dv)));
                        }
                    }
                    return static_cast<int64_t>(kb.pos_v);
                } else {
                    const auto& v_min_k = minus ? e.knots.back()  : e.knots.front();
                    const auto& v_max_k = minus ? e.knots.front() : e.knots.back();
                    if (q <= v_min_k.pos_v) {
                        int64_t dv = std::min<uint32_t>(1800u, v_min_k.pos_v - q);
                        return static_cast<int64_t>(v_min_k.pos_u) + (minus ? +dv : -dv);
                    }
                    if (q >= v_max_k.pos_v) {
                        int64_t dv = std::min<uint32_t>(1800u, q - v_max_k.pos_v);
                        return static_cast<int64_t>(v_max_k.pos_u) + (minus ? -dv : +dv);
                    }
                    for (size_t k = 1u; k < e.knots.size(); ++k) {
                        uint32_t v0 = e.knots[k - 1u].pos_v, v1 = e.knots[k].pos_v;
                        uint32_t vlo = std::min(v0, v1), vhi = std::max(v0, v1);
                        if (q >= vlo && q <= vhi) {
                            if (vhi == vlo) return static_cast<int64_t>(e.knots[k - 1u].pos_u);
                            double fr = static_cast<double>(static_cast<int64_t>(q) - static_cast<int64_t>(v0)) /
                                        static_cast<double>(static_cast<int64_t>(v1) - static_cast<int64_t>(v0));
                            int64_t du = static_cast<int64_t>(e.knots[k].pos_u) - static_cast<int64_t>(e.knots[k - 1u].pos_u);
                            return static_cast<int64_t>(e.knots[k - 1u].pos_u) + static_cast<int64_t>(std::llround(fr * static_cast<double>(du)));
                        }
                    }
                    return static_cast<int64_t>(v_max_k.pos_u);
                }
            };

            int64_t p1 = map_pt(qa);
            int64_t p2 = map_pt(qb);
            int64_t rlo = std::max<int64_t>(0, std::min(p1, p2) - static_cast<int64_t>(pad_bp));
            int64_t rhi = std::min<int64_t>(static_cast<int64_t>(dst_L), std::max(p1, p2) + 27 + static_cast<int64_t>(pad_bp));
            if (rhi <= rlo + 140 || rhi - rlo > 26000) return {0u, 0u};
            return {static_cast<uint32_t>(rlo), static_cast<uint32_t>(rhi)};
        };

        auto canonicalize_room_members_and_hints = [&](QuotientRoomV4& room, const std::vector<std::tuple<uint16_t, uint16_t, size_t>>& new_edge_links) {
            if (room.members.size() < 2u) return;
            // 1. Ensure highest-QC member has `strand == '+'`!
            size_t best_m = 0u;
            for (size_t i = 1u; i < room.members.size(); ++i) {
                const auto& ga = bundles[static_cast<size_t>(room.members[i].sp)].genome;
                const auto& gb = bundles[static_cast<size_t>(room.members[best_m].sp)].genome;
                if (v4_qc_strictly_better(ga, gb) ||
                    (room.members[i].sp == room.members[best_m].sp && room.members[i].copy_rank < room.members[best_m].copy_rank)) {
                    best_m = i;
                }
            }
            const bool flip_all = (room.members[best_m].strand == '-');
            if (flip_all) {
                for (auto& sh : room.seed_hints) {
                    const uint32_t klen = (sh.gt == 0u) ? 21u : ((sh.gt == 1u) ? 24u : 27u);
                    uint32_t la = room.members[sh.mem_a].end - room.members[sh.mem_a].start;
                    uint32_t lb = room.members[sh.mem_b].end - room.members[sh.mem_b].start;
                    sh.rel_a = (la >= klen + sh.rel_a) ? (la - klen - sh.rel_a) : 0u;
                    sh.rel_b = (lb >= klen + sh.rel_b) ? (lb - klen - sh.rel_b) : 0u;
                }
                for (auto& m : room.members) m.strand = (m.strand == '+') ? '-' : '+';
            }

            // 2. Append `RoomSeedHint`s from `new_edge_links` (now in flipped/canonical strand coordinates!)
            for (const auto& [ia, ib, ei] : new_edge_links) {
                const auto& ma = room.members[ia];
                const auto& mb = room.members[ib];
                const auto& e  = all_edges[ei];
                const bool a_is_u = (ma.sp == e.sp_u && ma.ctg == e.ctg_u);
                for (const auto& kn : e.knots) {
                    const uint32_t klen = (kn.gt == 0u) ? 21u : ((kn.gt == 1u) ? 24u : 27u);
                    uint32_t pa = a_is_u ? kn.pos_u : kn.pos_v;
                    uint32_t pb = a_is_u ? kn.pos_v : kn.pos_u;
                    if (pa < ma.start || pa + klen > ma.end) continue;
                    if (pb < mb.start || pb + klen > mb.end) continue;
                    uint32_t ra = (ma.strand == '+') ? (pa - ma.start) : (ma.end - (pa + klen));
                    uint32_t rb = (mb.strand == '+') ? (pb - mb.start) : (mb.end - (pb + klen));
                    room.seed_hints.push_back(QuotientRoomV4::RoomSeedHint{ia, ib, ra, rb, kn.gt, kn.in_uce});
                }
            }

            // 3. Sort `room.members` canonically and remap `mem_a`, `mem_b` in `room.seed_hints`!
            std::vector<size_t> perm(room.members.size());
            std::iota(perm.begin(), perm.end(), 0u);
            std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
                const auto& x = room.members[a], &y = room.members[b];
                if (x.sp != y.sp) return x.sp < y.sp;
                if (x.copy_rank != y.copy_rank) return x.copy_rank < y.copy_rank;
                if (x.is_scaf_frag != y.is_scaf_frag) return x.is_scaf_frag < y.is_scaf_frag;
                if (x.ctg != y.ctg) return x.ctg < y.ctg;
                return x.start < y.start;
            });
            std::vector<uint16_t> old2new(room.members.size(), 0u);
            std::vector<RoomMemberV4> sorted_m(room.members.size());
            for (size_t ni = 0u; ni < perm.size(); ++ni) {
                old2new[perm[ni]] = static_cast<uint16_t>(ni);
                sorted_m[ni] = room.members[perm[ni]];
            }
            room.members = std::move(sorted_m);
            for (auto& sh : room.seed_hints) {
                sh.mem_a = old2new[sh.mem_a];
                sh.mem_b = old2new[sh.mem_b];
            }
            if (room.seed_hints.size() > 1u) {
                std::sort(room.seed_hints.begin(), room.seed_hints.end(),
                          [](const QuotientRoomV4::RoomSeedHint& x, const QuotientRoomV4::RoomSeedHint& y) {
                              if (x.mem_a != y.mem_a) return x.mem_a < y.mem_a;
                              if (x.mem_b != y.mem_b) return x.mem_b < y.mem_b;
                              if (x.rel_a != y.rel_a) return x.rel_a < y.rel_a;
                              if (x.rel_b != y.rel_b) return x.rel_b < y.rel_b;
                              return x.gt < y.gt;
                          });
            }
        };

        // Phase 7B-1: Complete missing species AND multi-scaffold split draft gaps inside existing `built_rooms`
        // (`up to 2 hops` through primary syntenic chains)!
        for (auto& room : built_rooms) {
            std::vector<uint8_t> prim_cnt_sp(N, 0u);
            std::vector<uint32_t> prim_bp_sp(N, 0u);
            for (const auto& m : room.members) {
                if (m.copy_rank == 0u) {
                    ++prim_cnt_sp[static_cast<size_t>(m.sp)];
                    prim_bp_sp[static_cast<size_t>(m.sp)] += (m.end - m.start);
                }
            }
            std::vector<std::tuple<uint16_t, uint16_t, size_t>> new_links;
            bool added_any = false;

            for (int hop = 0; hop < 2; ++hop) {
                bool hop_added = false;
                // Order present primary members by QC DESC so highest-quality assemblies project first!
                std::vector<uint16_t> src_mems;
                for (uint16_t mi = 0u; mi < room.members.size(); ++mi) {
                    if (room.members[mi].copy_rank == 0u && !room.members[mi].is_scaf_frag) src_mems.push_back(mi);
                }
                std::sort(src_mems.begin(), src_mems.end(), [&](uint16_t a, uint16_t b) {
                    const auto& ga = bundles[static_cast<size_t>(room.members[a].sp)].genome;
                    const auto& gb = bundles[static_cast<size_t>(room.members[b].sp)].genome;
                    if (room.members[a].sp != room.members[b].sp) return v4_qc_strictly_better(ga, gb);
                    return (room.members[a].end - room.members[a].start) > (room.members[b].end - room.members[b].start);
                });

                for (size_t t : qc_sp_order) {
                    if (prim_cnt_sp[t] >= 3u) continue;
                    for (uint16_t mi : src_mems) {
                        const auto m = room.members[mi]; // copy by value before push_back!
                        const uint32_t m_span = m.end - m.start;
                        const bool as_frag = (prim_cnt_sp[t] > 0u);
                        if (as_frag && (m_span < 1200u || prim_bp_sp[t] * 10u >= m_span * 6u)) continue;
                        bool placed_t = false;
                        for (size_t ei : prim_adj[static_cast<size_t>(m.sp)][m.ctg]) {
                            const auto& e = all_edges[ei];
                            bool src_is_u = (e.sp_u == m.sp && e.ctg_u == m.ctg);
                            int dst_sp = src_is_u ? e.sp_v : e.sp_u;
                            if (static_cast<size_t>(dst_sp) != t) continue;
                            uint32_t dst_ctg = src_is_u ? e.ctg_v : e.ctg_u;
                            if (as_frag) {
                                bool ctg_already_in_rm = false;
                                for (const auto& em : room.members) {
                                    if (static_cast<size_t>(em.sp) == t && em.ctg == dst_ctg) { ctg_already_in_rm = true; break; }
                                }
                                if (ctg_already_in_rm) continue;
                            }
                            uint32_t dst_L = static_cast<uint32_t>(bundles[t].genome.contigs[dst_ctg].seq_len());
                            auto [plo, phi] = project_chain_slice(e, src_is_u, m.start, m.end, 260u, dst_L);
                            if (phi <= plo) continue;
                            auto [ulo, uhi] = best_unclaimed_subiv(claimed_ivs[t][dst_ctg], plo, phi);
                            if (uhi < ulo + (as_frag ? 240u : 180u) || uhi - ulo > 24000u) continue;
                            if (as_frag && dst_L > 180000u && ulo > 4000u && uhi + 4000u < dst_L) continue;

                            char rel_st = (e.strand == '+') ? m.strand : ((m.strand == '+') ? '-' : '+');
                            uint16_t new_mi = static_cast<uint16_t>(room.members.size());
                            RoomMemberV4 nm{};
                            nm.sp = static_cast<int>(t);
                            nm.ctg = dst_ctg;
                            nm.start = ulo;
                            nm.end = uhi;
                            nm.strand = rel_st;
                            nm.copy_rank = 0u;
                            nm.copy_conf = 1.0f;
                            nm.has_uce = (e.n_uce_seeds > 0u);
                            nm.has_aa_orf = (e.n_aa_seeds > 0u);
                            nm.is_scaf_frag = as_frag;
                            room.contains_uce |= nm.has_uce;
                            room.contains_coding_aa |= nm.has_aa_orf;
                            room.members.push_back(nm);
                            new_links.emplace_back(mi, new_mi, ei);
                            claim_subiv(claimed_ivs[t][dst_ctg], ulo, uhi);
                            ++prim_cnt_sp[t];
                            prim_bp_sp[t] += (uhi - ulo);
                            added_any = true;
                            hop_added = true;
                            placed_t = true;
                            break;
                        }
                        if (placed_t && prim_cnt_sp[t] >= 3u) break;
                    }
                }
                if (!hop_added) break;
            }
            if (added_any) {
                canonicalize_room_members_and_hints(room, new_links);
            }
        }

        // Phase 7B-2: Rescue Orphaned Syntenic Gap Rooms (`in canonical QC species order`)!
        for (size_t s : qc_sp_order) {
            const size_t n_ctgs = bundles[s].genome.contigs.size();
            for (size_t c = 0; c < n_ctgs; ++c) {
                uint32_t L = static_cast<uint32_t>(bundles[s].genome.contigs[c].seq_len());
                if (L < 900u || prim_adj[s][c].empty()) continue;

                // Snapshot unclaimed intervals >= 650 bp on `(s, c)`
                std::vector<std::pair<uint32_t, uint32_t>> raw_gaps;
                uint32_t cur = 0u;
                for (const auto& [is, ie] : claimed_ivs[s][c]) {
                    if (is > cur + 650u) raw_gaps.emplace_back(cur, is);
                    if (ie > cur) cur = ie;
                }
                if (L > cur + 650u) raw_gaps.emplace_back(cur, L);

                for (const auto& [rg_s, rg_e] : raw_gaps) {
                    constexpr uint32_t W_STEP = 12000u;
                    for (uint32_t g_lo = rg_s; g_lo < rg_e; g_lo += W_STEP) {
                        uint32_t g_hi = std::min(rg_e, g_lo + W_STEP);
                        if (g_hi < g_lo + 550u) continue;
                        // Re-verify still unclaimed (`in case an earlier species/contig already claimed part of it`)
                        auto [s_ulo, s_uhi] = best_unclaimed_subiv(claimed_ivs[s][c], g_lo, g_hi);
                        if (s_uhi < s_ulo + 550u) continue;

                        QuotientRoomV4 gap_rm;
                        RoomMemberV4 m0{};
                        m0.sp = static_cast<int>(s);
                        m0.ctg = static_cast<uint32_t>(c);
                        m0.start = s_ulo;
                        m0.end = s_uhi;
                        m0.strand = '+';
                        m0.copy_rank = 0u;
                        m0.copy_conf = 1.0f;
                        gap_rm.members.push_back(m0);

                        std::vector<uint8_t> has_sp(N, 0u);
                        has_sp[s] = 1u;
                        std::vector<std::tuple<uint16_t, uint16_t, size_t>> gap_links;

                        for (int hop = 0; hop < 2; ++hop) {
                            bool hop_new = false;
                            size_t cur_m_cnt = gap_rm.members.size();
                            for (size_t t : qc_sp_order) {
                                if (has_sp[t]) continue;
                                for (size_t mi = 0u; mi < cur_m_cnt; ++mi) {
                                    const auto ms = gap_rm.members[mi];
                                    bool got_t = false;
                                    for (size_t ei : prim_adj[static_cast<size_t>(ms.sp)][ms.ctg]) {
                                        const auto& e = all_edges[ei];
                                        if (e.score < 1250 && !e.has_flank_syn) continue;
                                        bool src_is_u = (e.sp_u == ms.sp && e.ctg_u == ms.ctg);
                                        int dst_sp = src_is_u ? e.sp_v : e.sp_u;
                                        if (static_cast<size_t>(dst_sp) != t) continue;
                                        uint32_t dst_ctg = src_is_u ? e.ctg_v : e.ctg_u;
                                        uint32_t dst_L = static_cast<uint32_t>(bundles[t].genome.contigs[dst_ctg].seq_len());
                                        auto [plo, phi] = project_chain_slice(e, src_is_u, ms.start, ms.end, 300u, dst_L);
                                        if (phi <= plo) continue;
                                        auto [ulo, uhi] = best_unclaimed_subiv(claimed_ivs[t][dst_ctg], plo, phi);
                                        if (uhi < ulo + 240u || uhi - ulo > 22000u) continue;

                                        char rel_st = (e.strand == '+') ? ms.strand : ((ms.strand == '+') ? '-' : '+');
                                        uint16_t nmi = static_cast<uint16_t>(gap_rm.members.size());
                                        RoomMemberV4 nm{};
                                        nm.sp = static_cast<int>(t);
                                        nm.ctg = dst_ctg;
                                        nm.start = ulo;
                                        nm.end = uhi;
                                        nm.strand = rel_st;
                                        nm.copy_rank = 0u;
                                        nm.copy_conf = 1.0f;
                                        nm.has_uce = (e.n_uce_seeds > 0u);
                                        nm.has_aa_orf = (e.n_aa_seeds > 0u);
                                        gap_rm.contains_uce |= nm.has_uce;
                                        gap_rm.contains_coding_aa |= nm.has_aa_orf;
                                        gap_rm.members.push_back(nm);
                                        gap_links.emplace_back(static_cast<uint16_t>(mi), nmi, ei);
                                        has_sp[t] = 1u;
                                        hop_new = true;
                                        got_t = true;
                                        break;
                                    }
                                    if (got_t) break;
                                }
                            }
                            if (!hop_new || gap_rm.members.size() < 2u) break;
                        }

                        if (gap_rm.members.size() >= 2u) {
                            for (const auto& m : gap_rm.members) {
                                claim_subiv(claimed_ivs[static_cast<size_t>(m.sp)][m.ctg], m.start, m.end);
                            }
                            canonicalize_room_members_and_hints(gap_rm, gap_links);
                            built_rooms.push_back(std::move(gap_rm));
                        }
                    }
                }
            }
        }
    }
    std::vector<BidirChainEdgeV4>().swap(all_edges);

    // Final canonical sort of `built_rooms` so `.nwg` archive order is 100% deterministic (`SHA-256` invariant!)
    std::sort(built_rooms.begin(), built_rooms.end(), [](const QuotientRoomV4& a, const QuotientRoomV4& b) {
        const auto& ma = a.members[0];
        const auto& mb = b.members[0];
        if (ma.sp != mb.sp)       return ma.sp < mb.sp;
        if (ma.ctg != mb.ctg)     return ma.ctg < mb.ctg;
        if (ma.start != mb.start) return ma.start < mb.start;
        return ma.end < mb.end;
    });
    for (size_t i = 0; i < built_rooms.size(); ++i) {
        built_rooms[i].room_id = static_cast<uint32_t>(i);
    }
    res.rooms = std::move(built_rooms);
    return res;
}

} // namespace avian
