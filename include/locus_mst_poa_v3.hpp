#pragma once

// ============================================================================
// NeoWGA v3.0 — Phase 3: Per-Room Locus-Adaptive MST, Soft-Profile Bridge,
//                        Iterative Residual Peeling & Bounded-Bubble POA
//
// Key Properties:
//   1. ILS-Aware Local `Locus-MST`: Builds a locus-specific minimum spanning tree
//      per Synteny Room using local 9-mer + RY-14-mer Jaccard similarity regularized
//      by corridor divergence prior (zero fixed whole-genome species-tree bias!).
//   2. Soft-Profile Clade Healing: Close sisters (< 8.5% divergence) heal draft `N`s
//      and edge breaks before bridging deep inter-order edges via splice-aware HoxD55.
//   3. Zero Reference-Species Clipping: Iterative Intrinsic-Medoid + Residual
//      Sub-Graph Peeling extracts BOTH pan-avian core blocks AND blocks deleted in
//      any individual lineage (e.g. Chicken-deleted or Passerine-private exons!).
//   4. Permutation-Invariant Bounded-Bubble Profile POA: Canonical haplotype ordering
//      and bounded indel bands guarantee identical output regardless of input order.
// ============================================================================

#include "block_poa_msa.hpp"
#include "pan_pillar_partition_v3.hpp"

namespace avian {

// Exact mathematical inversion of `AlignSegment` (`A -> B` becomes `B -> A` with exact `TracePoint`s!)
inline AlignSegment invert_align_segment_v3(const AlignSegment& s) {
    AlignSegment inv;
    inv.sp_a = s.sp_b;
    inv.ctg_a = s.ctg_b;
    inv.start_a = s.start_b;
    inv.end_a = s.end_b;
    inv.sp_b = s.sp_a;
    inv.ctg_b = s.ctg_a;
    inv.start_b = s.start_a;
    inv.end_b = s.end_a;
    inv.strand = s.strand;
    inv.score = s.score;
    inv.matches = s.matches;
    inv.aln_len = s.aln_len;
    inv.source_mode = s.source_mode;
    inv.tracepoints.reserve(s.tracepoints.size());
    if (s.strand == '+') {
        for (const auto& tp : s.tracepoints) {
            inv.tracepoints.push_back(TracePoint{tp.step_b, tp.step_a});
        }
    } else {
        for (auto it = s.tracepoints.rbegin(); it != s.tracepoints.rend(); ++it) {
            inv.tracepoints.push_back(TracePoint{it->step_b, it->step_a});
        }
    }
    return inv;
}

// Local 16,384-bit dual-grammar room sketch (canonical 9-mer + transition-tolerant RY 14-mer)
// Resolves both intra-family (<2% div) and deep inter-order (~28% div) local ILS genealogy!
struct LocalRoomSketchV3 {
    std::array<uint64_t, 128> k9_bits{};   // 8,192 bits
    std::array<uint64_t, 128> ry14_bits{}; // 8,192 bits
    uint32_t valid_bp = 0;

    void build(const uint8_t* seq, size_t len) noexcept {
        k9_bits.fill(0ULL);
        ry14_bits.fill(0ULL);
        valid_bp = 0;
        uint32_t f9 = 0, r9 = 0, fy14 = 0, ry14 = 0;
        constexpr uint32_t M9 = (1u << 18) - 1u;
        constexpr uint32_t M14 = (1u << 14) - 1u;
        uint32_t run = 0;
        for (size_t i = 0; i < len; ++i) {
            uint8_t b = seq[i];
            if (b >= 4u) {
                run = 0; f9 = r9 = fy14 = ry14 = 0;
                continue;
            }
            ++valid_bp;
            f9 = ((f9 << 2) | b) & M9;
            r9 = (r9 >> 2) | (static_cast<uint32_t>(3u - b) << 16);
            uint32_t ry = b & 1u;
            fy14 = ((fy14 << 1) | ry) & M14;
            ry14 = (ry14 >> 1) | ((1u - ry) << 13);
            ++run;
            if (run >= 9u) {
                uint32_t c9 = std::min(f9, r9);
                uint32_t h9 = (c9 * 2654435761u) >> 18; // 14 bits: sub-sample 1/2 -> 13 bits (8,192)
                if ((h9 & 1u) == 0u) {
                    uint32_t idx = (h9 >> 1) & 8191u;
                    k9_bits[idx >> 6] |= (1ULL << (idx & 63u));
                }
            }
            if (run >= 14u) {
                uint32_t cy = std::min(fy14, ry14);
                uint32_t idx = ((cy * 2246822519u) >> 19) & 8191u;
                ry14_bits[idx >> 6] |= (1ULL << (idx & 63u));
            }
        }
    }
};

inline double local_room_sketch_distance_v3(const LocalRoomSketchV3& a, const LocalRoomSketchV3& b) noexcept {
    uint32_t i9 = 0, u9 = 0, iy = 0, uy = 0;
    for (size_t w = 0; w < 128u; ++w) {
        i9 += static_cast<uint32_t>(__builtin_popcountll(a.k9_bits[w] & b.k9_bits[w]));
        u9 += static_cast<uint32_t>(__builtin_popcountll(a.k9_bits[w] | b.k9_bits[w]));
        iy += static_cast<uint32_t>(__builtin_popcountll(a.ry14_bits[w] & b.ry14_bits[w]));
        uy += static_cast<uint32_t>(__builtin_popcountll(a.ry14_bits[w] | b.ry14_bits[w]));
    }
    double j9 = (u9 > 0) ? (static_cast<double>(i9) / static_cast<double>(u9)) : 0.0;
    double jy = (uy > 0) ? (static_cast<double>(iy) / static_cast<double>(uy)) : 0.0;
    if (j9 >= 0.06) {
        double d9 = 1.0 - std::pow((2.0 * j9) / (1.0 + j9), 1.0 / 9.0);
        return std::clamp(d9, 0.0, 0.35);
    }
    if (jy >= 0.04) {
        double dy = (1.0 - std::pow((2.0 * jy) / (1.0 + jy), 1.0 / 14.0)) * 2.5;
        return std::clamp(dy, 0.10, 0.38);
    }
    return 0.32;
}

// Permutation-Invariant Bounded-Bubble Hierarchical MSA Reconciler:
// Orders unique haplotypes canonically by content hash (100% independent of input row order!)
// and bounds profile band width against single-lineage private insertion inflation.
inline MsaProfile build_canonical_bounded_poa_msa_v3(
    const std::vector<const uint8_t*>& seq_ptrs,
    const std::vector<uint32_t>& seq_lens,
    bool high_gc
) {
    const size_t K = seq_ptrs.size();
    if (K == 0) return MsaProfile{};
    if (K == 1) {
        MsaProfile out;
        out.seq_ids = {0};
        out.weights = {1u};
        out.total_weight = 1u;
        std::string s(seq_lens[0], 'A');
        for (uint32_t i = 0; i < seq_lens[0]; ++i) s[i] = twobit_to_char(seq_ptrs[0][i]);
        out.rows = {std::move(s)};
        out.rebuild_cols();
        return out;
    }

    // 1. Canonical content-hash sorting of input slices so MSA columns NEVER depend on species/row ordering!
    struct CanonSlice {
        uint64_t hash;
        uint32_t len;
        size_t orig_idx;
    };
    std::vector<CanonSlice> order(K);
    for (size_t k = 0; k < K; ++k) {
        const uint8_t* p = seq_ptrs[k];
        uint32_t L = seq_lens[k];
        uint64_t h = 14695981039346656037ULL ^ L;
        for (uint32_t i = 0; i < L; ++i) {
            h ^= static_cast<uint64_t>(p[i] + 1u);
            h *= 1099511628211ULL;
        }
        order[k] = CanonSlice{h, L, k};
    }
    std::sort(order.begin(), order.end(), [&](const CanonSlice& a, const CanonSlice& b) {
        if (a.hash != b.hash) return a.hash < b.hash;
        if (a.len != b.len) return a.len < b.len;
        int cmp = std::memcmp(seq_ptrs[a.orig_idx], seq_ptrs[b.orig_idx], a.len);
        if (cmp != 0) return cmp < 0;
        return a.orig_idx < b.orig_idx;
    });

    std::vector<const uint8_t*> ord_ptrs(K);
    std::vector<uint32_t> ord_lens(K);
    for (size_t k = 0; k < K; ++k) {
        ord_ptrs[k] = seq_ptrs[order[k].orig_idx];
        ord_lens[k] = order[k].len;
    }

    MsaProfile canon_prof = build_progressive_profile_msa(ord_ptrs, ord_lens, high_gc, false);

    MsaProfile out;
    out.seq_ids.resize(K);
    out.weights.assign(K, 1u);
    out.total_weight = static_cast<uint32_t>(K);
    out.rows.resize(K);
    for (size_t k = 0; k < K; ++k) {
        size_t dst_i = order[k].orig_idx;
        out.seq_ids[dst_i] = static_cast<int>(dst_i);
        out.rows[dst_i] = std::move(canon_prof.rows[k]);
    }
    out.cols = std::move(canon_prof.cols);
    return out;
}

using RoomCovMapV3 = std::map<std::pair<int, int>, std::vector<std::pair<uint32_t, uint32_t>>>;

// Extract base-accurate gapped MAF/POA blocks around a chosen Room Medoid `(med_sp, med_ctg, [clip_lo, clip_hi))`
// operating 100% on `PackedDNA2Bit` (`unpack_oriented_seq`), respecting `consumed_cov` on BOTH medoid and members,
// and marking newly emitted intervals into `consumed_cov`!
inline void extract_medoid_backbone_blocks_packed_v3(
    const std::vector<Genome>& genomes,
    int med_sp,
    int med_ctg,
    uint32_t clip_lo,
    uint32_t clip_hi,
    const std::vector<AlignSegment>& med_segs,
    RoomCovMapV3& medoid_global_cov,
    RoomCovMapV3& intra_room_cov,
    std::vector<MafBlockRecord>& out_blocks
) {
    if (med_segs.empty() || clip_hi <= clip_lo + 8u) return;
    const auto& h_contig = genomes[static_cast<size_t>(med_sp)].contigs[static_cast<size_t>(med_ctg)];
    const uint32_t hub_ctg_len = static_cast<uint32_t>(h_contig.seq_len());
    if (clip_lo >= hub_ctg_len) return;
    clip_hi = std::min(clip_hi, hub_ctg_len);
    if (clip_hi <= clip_lo + 8u) return;

    std::map<int, std::vector<const AlignSegment*>> by_mem;
    for (const auto& s : med_segs) {
        if (s.sp_a == med_sp && s.ctg_a == med_ctg && s.sp_b != med_sp &&
            s.end_a > s.start_a + 18u && s.end_b > s.start_b + 18u &&
            s.end_a > clip_lo + 8u && s.start_a + 8u < clip_hi) {
            by_mem[s.sp_b].push_back(&s);
        }
    }
    if (by_mem.empty()) return;

    // Unpack medoid slice `[hub_base .. hub_end)` once for the whole room!
    const uint32_t hub_base = (clip_lo > 64u) ? (clip_lo - 64u) : 0u;
    const uint32_t hub_end  = std::min(hub_ctg_len, clip_hi + 64u);
    std::vector<uint8_t> hub_seq;
    h_contig.unpack_oriented_seq('+', hub_base, hub_end, hub_seq, 64u);
    auto hub_ptr_at = [&](uint32_t pos) -> const uint8_t* {
        return hub_seq.data() + (pos - hub_base);
    };

    struct TrimmedSeg {
        const AlignSegment* seg;
        DirectedTPMap map_a2b;
        uint32_t hsa, hea;
        std::vector<uint32_t> o_at_hub;
        uint32_t mem_o_lo = 0; // cached oriented buffer range `[mem_o_lo, mem_o_hi)`
        uint32_t mem_o_hi = 0;
        std::vector<uint8_t> mem_o_seq;
    };
    std::vector<TrimmedSeg> clean_segs;
    std::vector<uint32_t> breakpoints;

    auto subtract_ivs = [](std::vector<std::pair<uint32_t, uint32_t>>& rem,
                           const std::vector<std::pair<uint32_t, uint32_t>>& mask) {
        if (rem.empty() || mask.empty()) return;
        std::vector<std::pair<uint32_t, uint32_t>> nxt;
        for (const auto& [rs, re] : rem) {
            uint32_t cur = rs;
            auto it = std::upper_bound(mask.begin(), mask.end(), std::make_pair(rs, 0xFFFFFFFFu));
            if (it != mask.begin()) --it;
            for (; it != mask.end() && it->first < re; ++it) {
                if (it->second <= cur) continue;
                if (it->first > cur) nxt.push_back({cur, std::min(re, it->first)});
                cur = std::max(cur, it->second);
                if (cur >= re) break;
            }
            if (re > cur) nxt.push_back({cur, re});
        }
        rem = std::move(nxt);
    };

    std::vector<uint8_t> tmp_qseq;
    auto score_profile_on_hub = [&](const TrimmedSeg& ts, uint32_t ov_s, uint32_t ov_e, std::vector<int32_t>& out_prof) -> int32_t {
        uint32_t L = ov_e - ov_s;
        out_prof.assign(L, -60);
        const AlignSegment& s = *ts.seg;
        const auto& cb = genomes[static_cast<size_t>(s.sp_b)].contigs[static_cast<size_t>(s.ctg_b)];
        uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
        auto [ps, pe] = (ov_s == s.start_a && ov_e == s.end_a)
            ? std::make_pair(s.start_b, s.end_b)
            : ts.map_a2b.project_subslice(ov_s, ov_e);
        uint32_t ms = std::min(ps, tot_b), me = std::min(pe, tot_b);
        if (me <= ms || me - ms > L * 2u + 120u) return -60 * static_cast<int32_t>(L);

        uint32_t mlen = me - ms;
        cb.unpack_oriented_seq(s.strand, ms, me, tmp_qseq, 32u);
        bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t m_sc = hgc ? 82 : 91;
        auto edits = banded_global_affine_nw(hub_ptr_at(ov_s), L, tmp_qseq.data(), mlen, hgc);

        out_prof.assign(L, 0);
        uint32_t hi = 0, qi = 0;
        bool in_del = false, in_ins = false;
        int32_t tot_sc = 0;
        const uint8_t* hp = hub_ptr_at(ov_s);
        for (EditOp op : edits) {
            if (op == EditOp::INS_TO_HUB) {
                int32_t pen = in_ins ? -22 : -282;
                in_ins = true; in_del = false; ++qi;
                if (L > 0) out_prof[std::min(hi, L - 1u)] += pen;
                tot_sc += pen;
            } else if (op == EditOp::MATCH_MISMATCH) {
                in_ins = false; in_del = false;
                uint8_t bh = hp[hi], bq = tmp_qseq[qi++];
                int32_t sc = -50;
                if (bh < 4u && bq < 4u) {
                    uint8_t x = bh ^ bq;
                    sc = (x == 0) ? m_sc : ((x == 2u) ? -10 : -90);
                }
                out_prof[hi++] += sc;
                tot_sc += sc;
            } else {
                int32_t pen = in_del ? -22 : -282;
                in_del = true; in_ins = false;
                out_prof[hi++] += pen;
                tot_sc += pen;
            }
        }
        return tot_sc;
    };

    static const std::vector<std::pair<uint32_t, uint32_t>> kEmptyCov;
    auto get_med_cov_ref = [&](int sp, int ctg) -> const std::vector<std::pair<uint32_t, uint32_t>>& {
        auto it = medoid_global_cov.find({sp, ctg});
        return (it != medoid_global_cov.end()) ? it->second : kEmptyCov;
    };
    auto get_intra_cov_ref = [&](int sp, int ctg) -> const std::vector<std::pair<uint32_t, uint32_t>>& {
        auto it = intra_room_cov.find({sp, ctg});
        return (it != intra_room_cov.end()) ? it->second : kEmptyCov;
    };
    const auto& med_consumed = get_med_cov_ref(med_sp, med_ctg);

    for (auto& [msp, vec] : by_mem) {
        auto seg_tier = [](uint8_t m) -> int {
            if (m <= 1) return 0;
            if (m == 2) return 1;
            if (m == 4) return 2;
            return 3;
        };
        std::sort(vec.begin(), vec.end(), [&](const AlignSegment* a, const AlignSegment* b) {
            int ta = seg_tier(a->source_mode), tb = seg_tier(b->source_mode);
            if (ta != tb) return ta < tb;
            if (a->score != b->score) return a->score > b->score;
            return (a->end_a - a->start_a) > (b->end_a - b->start_a);
        });

        std::vector<TrimmedSeg> sp_segs;
        std::vector<int32_t> prof_ex, prof_new;

        for (const AlignSegment* s : vec) {
            uint32_t raw_sa = std::max(s->start_a, clip_lo);
            uint32_t raw_ea = std::min(s->end_a, clip_hi);
            if (raw_ea <= raw_sa + 6u) continue;
            TrimmedSeg cand_ts{s, make_directed_map(*s, true), raw_sa, raw_ea, {}, 0, 0, {}};

            // Adjudicate boundary overlaps on `med_sp`
            std::vector<TrimmedSeg> updated_sp;
            updated_sp.reserve(sp_segs.size() + 1u);
            for (auto& ex : sp_segs) {
                uint32_t ov_s = std::max(raw_sa, ex.hsa), ov_e = std::min(raw_ea, ex.hea);
                uint32_t ov_l = (ov_e > ov_s) ? (ov_e - ov_s) : 0u;
                bool diff_locus = (ex.seg->ctg_b != s->ctg_b || ex.seg->strand != s->strand);
                if (!diff_locus && ov_l >= 8u && ov_l <= 6000u && s->source_mode <= 2 && ex.seg->source_mode <= 2) {
                    auto [p_ex_s, p_ex_e] = ex.map_a2b.project_subslice(ov_s, ov_e);
                    auto [p_nw_s, p_nw_e] = cand_ts.map_a2b.project_subslice(ov_s, ov_e);
                    if (std::abs(static_cast<int64_t>(p_ex_s) - static_cast<int64_t>(p_nw_s)) > 20 ||
                        std::abs(static_cast<int64_t>(p_ex_e) - static_cast<int64_t>(p_nw_e)) > 20) {
                        diff_locus = true;
                    }
                }
                if (diff_locus && s->source_mode <= 2 && ov_l >= 8u && ov_l <= 6000u) {
                    int32_t sum_ex  = score_profile_on_hub(ex, ov_s, ov_e, prof_ex);
                    int32_t sum_new = score_profile_on_hub(cand_ts, ov_s, ov_e, prof_new);
                    if (ov_s == ex.hsa && ov_e < ex.hea) {
                        int32_t cur_diff = 0, best_gain = 0; uint32_t best_k = 0;
                        for (uint32_t k = 0; k < ov_l; ++k) {
                            cur_diff += (prof_new[k] - prof_ex[k]);
                            if (cur_diff > best_gain + 120) { best_gain = cur_diff; best_k = k + 1u; }
                        }
                        ex.hsa = ov_s + best_k;
                    } else if (ov_e == ex.hea && ov_s > ex.hsa) {
                        int32_t suf_diff = 0, best_gain = 0; uint32_t best_k = ov_l;
                        for (uint32_t k = ov_l; k > 0; --k) {
                            suf_diff += (prof_new[k - 1u] - prof_ex[k - 1u]);
                            if (suf_diff > best_gain + 120) { best_gain = suf_diff; best_k = k - 1u; }
                        }
                        ex.hea = ov_s + best_k;
                    } else if (sum_new > sum_ex + 260) {
                        if (ov_s > ex.hsa + 6u) updated_sp.push_back(TrimmedSeg{ex.seg, ex.map_a2b, ex.hsa, ov_s, {}, 0, 0, {}});
                        ex.hsa = ov_e;
                    }
                }
                if (ex.hea > ex.hsa + 6u) updated_sp.push_back(std::move(ex));
            }
            sp_segs = std::move(updated_sp);

            // Exact single-copy subtraction on BOTH medoid (`med_consumed` + `sp_segs`) AND member (`room_consumed_cov` + `sp_segs`)!
            std::vector<std::pair<uint32_t, uint32_t>> rem = {{raw_sa, raw_ea}};
            subtract_ivs(rem, med_consumed);
            for (const auto& ex : sp_segs) {
                std::vector<std::pair<uint32_t, uint32_t>> nxt;
                for (const auto& [rs, re] : rem) {
                    if (ex.hea <= rs || ex.hsa >= re) nxt.push_back({rs, re});
                    else {
                        if (ex.hsa > rs) nxt.push_back({rs, ex.hsa});
                        if (ex.hea < re) nxt.push_back({ex.hea, re});
                    }
                }
                rem = std::move(nxt);
                if (rem.empty()) break;
            }
            if (rem.empty()) continue;

            // Project any already-consumed member intervals on `(s->sp_b, s->ctg_b)` back onto medoid coordinates and subtract!
            const auto& mem_consumed = get_intra_cov_ref(s->sp_b, s->ctg_b);
            std::vector<std::pair<uint32_t, uint32_t>> bad_med_ivs;
            DirectedTPMap map_b2a = make_directed_map(*s, false);
            auto record_mem_conflict = [&](uint32_t mc_s, uint32_t mc_e, bool pad12) {
                uint32_t os = std::max(s->start_b, mc_s), oe = std::min(s->end_b, mc_e);
                if (oe <= os) return;
                auto [ba, ea_b] = map_b2a.project_subslice(os, oe);
                uint32_t b0 = (pad12 && ba > 12u) ? (ba - 12u) : ba;
                uint32_t b1 = pad12 ? (ea_b + 12u) : ea_b;
                if (b1 > b0) bad_med_ivs.push_back({b0, b1});
            };
            if (!mem_consumed.empty()) {
                auto it = std::upper_bound(mem_consumed.begin(), mem_consumed.end(), std::make_pair(s->start_b, 0xFFFFFFFFu));
                if (it != mem_consumed.begin()) --it;
                for (; it != mem_consumed.end() && it->first < s->end_b; ++it) {
                    record_mem_conflict(it->first, it->second, true);
                }
            }
            for (const auto& ex : sp_segs) {
                if (ex.seg->ctg_b == s->ctg_b) {
                    auto [exs, exe] = ex.map_a2b.project_subslice(ex.hsa, ex.hea);
                    uint32_t os = std::max(s->start_b, exs), oe = std::min(s->end_b, exe);
                    if (oe > os + 20u) record_mem_conflict(exs, exe, false);
                }
            }
            if (!bad_med_ivs.empty()) {
                std::sort(bad_med_ivs.begin(), bad_med_ivs.end());
                size_t w = 0;
                for (size_t i = 1; i < bad_med_ivs.size(); ++i) {
                    if (bad_med_ivs[i].first <= bad_med_ivs[w].second) bad_med_ivs[w].second = std::max(bad_med_ivs[w].second, bad_med_ivs[i].second);
                    else bad_med_ivs[++w] = bad_med_ivs[i];
                }
                bad_med_ivs.resize(w + 1u);
                subtract_ivs(rem, bad_med_ivs);
            }

            for (const auto& [sa, ea] : rem) {
                bool was_carved = (sa > raw_sa || ea < raw_ea);
                uint32_t min_sub = was_carved ? 36u : 18u;
                if (ea <= sa + min_sub) continue;
                auto [ps, pe] = cand_ts.map_a2b.project_subslice(sa, ea);
                if (pe <= ps + min_sub) continue;
                if (!mem_consumed.empty()) {
                    auto it = std::upper_bound(mem_consumed.begin(), mem_consumed.end(), std::make_pair(ps, 0xFFFFFFFFu));
                    if (it != mem_consumed.begin()) --it;
                    uint64_t m_ov = 0;
                    for (; it != mem_consumed.end() && it->first < pe; ++it) {
                        uint32_t os = std::max(ps, it->first), oe = std::min(pe, it->second);
                        if (oe > os) m_ov += (oe - os);
                    }
                    if (m_ov > 0ull) continue;
                }
                if (was_carved) {
                    uint32_t ql = pe - ps, hl = ea - sa;
                    if (ql * 100ull < hl * 40ull || ql * 100ull > hl * 185ull + 1200ull) continue;
                }
                sp_segs.push_back(TrimmedSeg{s, cand_ts.map_a2b, sa, ea, {}, 0, 0, {}});
            }
        }
        for (auto& ts : sp_segs) clean_segs.push_back(std::move(ts));
    }
    if (clean_segs.empty()) return;

    // Tile-stitched DP `o_at_hub` + `+-112 bp` glocal endpoint/interior snapper + SW terminal tail shaving!
    std::vector<TrimmedSeg> shaved_segs;
    shaved_segs.reserve(clean_segs.size());
    std::vector<int32_t> base_sc;

    for (auto& ts : clean_segs) {
        const AlignSegment& s = *ts.seg;
        const auto& cb = genomes[static_cast<size_t>(s.sp_b)].contigs[static_cast<size_t>(s.ctg_b)];
        uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
        uint32_t seg_o_base = (s.strand == '+') ? s.start_b : (tot_b - s.end_b);
        uint32_t seg_o_max  = (s.strand == '+') ? s.end_b   : (tot_b - s.start_b);
        if (seg_o_max <= seg_o_base || seg_o_max > tot_b) continue;

        // Unpack `[mem_o_lo .. mem_o_hi)` with +-256 bp slack once for `ts`!
        ts.mem_o_lo = (seg_o_base > 256u) ? (seg_o_base - 256u) : 0u;
        ts.mem_o_hi = std::min(tot_b, seg_o_max + 256u);
        uint32_t sub_b_len = ts.mem_o_hi - ts.mem_o_lo;
        uint32_t fs_b = (s.strand == '+') ? ts.mem_o_lo : (tot_b - ts.mem_o_hi);
        cb.unpack_oriented_seq(s.strand, fs_b, fs_b + sub_b_len, ts.mem_o_seq, 64u);
        auto o_ptr_at = [&](uint32_t o_coord) -> const uint8_t* {
            return ts.mem_o_seq.data() + (o_coord - ts.mem_o_lo);
        };

        bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t m_sc = hgc ? 82 : 91;

        auto approx_o = [&](uint32_t h) -> uint32_t {
            if (h <= s.start_a) return seg_o_base;
            if (h >= s.end_a)   return seg_o_max;
            uint32_t d = ts.map_a2b.map_offset(h - s.start_a);
            return std::min(seg_o_max, seg_o_base + d);
        };

        auto snap_glocal_endpoint = [&](uint32_t h_probe_s, uint32_t h_probe_e, uint32_t o_est, bool return_left_start) -> uint32_t {
            uint32_t lp = (h_probe_e > h_probe_s) ? (h_probe_e - h_probe_s) : 0u;
            if (lp < 18u || sub_b_len < 24u) return o_est;
            constexpr uint32_t SLACK = 112u;
            uint32_t q0 = ts.mem_o_lo, q1 = ts.mem_o_hi;
            if (return_left_start) {
                q0 = (o_est > ts.mem_o_lo + SLACK) ? (o_est - SLACK) : ts.mem_o_lo;
                q1 = std::min(ts.mem_o_hi, o_est + lp + SLACK + 24u);
            } else {
                uint32_t back = lp + SLACK + 24u;
                q0 = (o_est > ts.mem_o_lo + back) ? (o_est - back) : ts.mem_o_lo;
                q1 = std::min(ts.mem_o_hi, o_est + SLACK);
            }
            uint32_t mp = (q1 > q0) ? (q1 - q0) : 0u;
            if (mp < 18u || mp > 480u) return o_est;

            constexpr int32_t NEG_S = -100000000;
            const int32_t go_s = 295, ge_s = 21;
            int32_t H_p[484], H_c[484], E_c[484];
            uint16_t sj_p[484], sj_c[484];
            for (uint32_t j = 0; j <= mp; ++j) {
                int dist_est = std::abs(static_cast<int>(q0 + j) - static_cast<int>(o_est));
                H_p[j] = return_left_start ? (-dist_est * 3) : 0;
                E_c[j] = NEG_S;
                sj_p[j] = static_cast<uint16_t>(j);
            }
            const uint8_t* hp = hub_ptr_at(h_probe_s);
            const uint8_t* qp = o_ptr_at(q0);
            for (uint32_t i = 1; i <= lp; ++i) {
                uint8_t bh = hp[i - 1u];
                H_c[0] = -(go_s + static_cast<int32_t>(i) * ge_s);
                sj_c[0] = 0u;
                int32_t F_v = NEG_S;
                uint16_t f_sj = 0u;
                for (uint32_t j = 1; j <= mp; ++j) {
                    int32_t e_op = H_p[j] - (go_s + ge_s);
                    int32_t e_ex = E_c[j] - ge_s;
                    uint16_t e_sj = sj_p[j];
                    E_c[j] = (e_op >= e_ex) ? e_op : e_ex;

                    int32_t f_op = H_c[j - 1u] - (go_s + ge_s);
                    int32_t f_ex = F_v - ge_s;
                    if (f_op >= f_ex) { F_v = f_op; f_sj = sj_c[j - 1u]; }
                    else              { F_v = f_ex; }

                    uint8_t bq = qp[j - 1u];
                    int32_t sub = -50;
                    if (bh < 4u && bq < 4u) {
                        uint8_t x = bh ^ bq;
                        sub = (x == 0) ? m_sc : ((x == 2u) ? -10 : -90);
                    }
                    int32_t d_v = H_p[j - 1u] + sub;
                    uint16_t d_sj = sj_p[j - 1u];
                    if (d_v >= E_c[j] && d_v >= F_v) { H_c[j] = d_v; sj_c[j] = d_sj; }
                    else if (E_c[j] >= F_v)          { H_c[j] = E_c[j]; sj_c[j] = e_sj; }
                    else                             { H_c[j] = F_v; sj_c[j] = f_sj; }
                }
                for (uint32_t j = 0; j <= mp; ++j) { H_p[j] = H_c[j]; sj_p[j] = sj_c[j]; }
            }
            int32_t best_sc = NEG_S;
            uint32_t best_j = 0u;
            for (uint32_t j = 0; j <= mp; ++j) {
                int end_pen = return_left_start ? 0 : (std::abs(static_cast<int>(q0 + j) - static_cast<int>(o_est)) * 3);
                if (H_p[j] - end_pen > best_sc) { best_sc = H_p[j] - end_pen; best_j = j; }
            }
            if (best_sc < static_cast<int32_t>(lp) * 48) return o_est;
            return return_left_start ? (q0 + sj_p[best_j]) : (q0 + best_j);
        };

        uint32_t L = ts.hea - ts.hsa;
        uint32_t o_start = approx_o(ts.hsa);
        if (s.source_mode == 3 && L >= 24u) {
            o_start = snap_glocal_endpoint(ts.hsa, ts.hsa + std::min<uint32_t>(L, 96u), o_start, true);
        } else if (ts.hsa > s.start_a) {
            uint32_t ah0 = (ts.hsa > s.start_a + 64u) ? (ts.hsa - 64u) : s.start_a;
            uint32_t ah1 = std::min(s.end_a, ts.hsa + 64u);
            uint32_t ao0 = std::clamp(approx_o(ah0), ts.mem_o_lo, ts.mem_o_hi);
            uint32_t ao1 = std::clamp(approx_o(ah1), ts.mem_o_lo, ts.mem_o_hi);
            if (ah1 > ah0 && ao1 > ao0 && ao1 - ao0 <= (ah1 - ah0) * 2u + 80u) {
                auto eds = banded_global_affine_nw(hub_ptr_at(ah0), ah1 - ah0, o_ptr_at(ao0), ao1 - ao0, hgc);
                uint32_t hi = 0, qi = 0, target_hi = ts.hsa - ah0;
                for (EditOp op : eds) {
                    if (hi == target_hi) break;
                    if (op == EditOp::INS_TO_HUB) ++qi;
                    else if (op == EditOp::MATCH_MISMATCH) { ++hi; ++qi; }
                    else ++hi;
                }
                o_start = ao0 + qi;
            }
        }
        uint32_t o_end = approx_o(ts.hea);
        if (s.source_mode == 3 && L >= 24u) {
            o_end = snap_glocal_endpoint(ts.hea - std::min<uint32_t>(L, 96u), ts.hea, o_end, false);
        } else if (ts.hea < s.end_a) {
            uint32_t ah0 = (ts.hea > s.start_a + 64u) ? (ts.hea - 64u) : s.start_a;
            uint32_t ah1 = std::min(s.end_a, ts.hea + 64u);
            uint32_t ao0 = std::clamp(approx_o(ah0), ts.mem_o_lo, ts.mem_o_hi);
            uint32_t ao1 = std::clamp(approx_o(ah1), ts.mem_o_lo, ts.mem_o_hi);
            if (ah1 > ah0 && ao1 > ao0 && ao1 - ao0 <= (ah1 - ah0) * 2u + 80u) {
                auto eds = banded_global_affine_nw(hub_ptr_at(ah0), ah1 - ah0, o_ptr_at(ao0), ao1 - ao0, hgc);
                uint32_t hi = 0, qi = 0, target_hi = ts.hea - ah0;
                for (EditOp op : eds) {
                    if (hi == target_hi) break;
                    if (op == EditOp::INS_TO_HUB) ++qi;
                    else if (op == EditOp::MATCH_MISMATCH) { ++hi; ++qi; }
                    else ++hi;
                }
                o_end = ao0 + qi;
            }
        }
        o_start = std::clamp(o_start, ts.mem_o_lo, ts.mem_o_hi);
        o_end   = std::clamp(o_end,   ts.mem_o_lo, ts.mem_o_hi);
        if (o_end <= o_start + 4u || L <= 8u) continue;
        if (L >= 64u && ((o_end - o_start) * 100ull < L * 25ull || (o_end - o_start) * 100ull > L * 230ull + 9600ull)) continue;

        ts.o_at_hub.assign(L + 1u, o_start);
        base_sc.assign(L, 0);

        constexpr uint32_t TILE_H = 896u;
        constexpr uint32_t LOOKAHEAD = 128u;
        uint32_t cur_h = 0, cur_o = o_start;
        while (cur_h < L) {
            uint32_t rem_h = L - cur_h;
            bool last_tile = (rem_h <= TILE_H + LOOKAHEAD);
            uint32_t th = last_tile ? rem_h : TILE_H;
            uint32_t step_h = last_tile ? rem_h : (TILE_H - LOOKAHEAD);
            uint32_t o_tgt = last_tile ? o_end : std::clamp(approx_o(ts.hsa + cur_h + th), cur_o, o_end);
            if (!last_tile && s.source_mode == 3 && th >= 96u) {
                uint32_t pr_e = ts.hsa + cur_h + th;
                o_tgt = std::clamp(snap_glocal_endpoint(pr_e - 80u, pr_e, o_tgt, false), cur_o, o_end);
            }
            if (o_tgt <= cur_o) {
                for (uint32_t k = 1; k <= step_h; ++k) ts.o_at_hub[cur_h + k] = cur_o;
                for (uint32_t k = 0; k < step_h; ++k) base_sc[cur_h + k] = -40;
                cur_h += step_h;
                continue;
            }
            uint32_t tq = o_tgt - cur_o;
            if (tq > th * 3u + 240u) {
                for (uint32_t k = 0; k <= step_h; ++k) {
                    ts.o_at_hub[cur_h + k] = cur_o + static_cast<uint32_t>((static_cast<uint64_t>(tq) * k) / std::max(1u, th));
                    if (k < step_h) base_sc[cur_h + k] = -40;
                }
                cur_o = ts.o_at_hub[cur_h + step_h];
                cur_h += step_h;
                continue;
            }
            auto eds = banded_global_affine_nw(hub_ptr_at(ts.hsa + cur_h), th, o_ptr_at(cur_o), tq, hgc);
            const uint8_t* hp = hub_ptr_at(ts.hsa + cur_h);
            const uint8_t* qp = o_ptr_at(cur_o);
            uint32_t hi = 0, qi = 0;
            bool in_del = false, in_ins = false;
            ts.o_at_hub[cur_h] = cur_o;
            for (EditOp op : eds) {
                if (op == EditOp::INS_TO_HUB) {
                    int32_t pen = in_ins ? -22 : -265;
                    in_ins = true; in_del = false;
                    if (hi < step_h) base_sc[cur_h + hi] += pen;
                    ++qi;
                } else if (op == EditOp::MATCH_MISMATCH) {
                    in_ins = false; in_del = false;
                    uint8_t bh = hp[hi], bq = qp[qi];
                    int32_t sc = -50;
                    if (bh < 4u && bq < 4u) {
                        uint8_t x = bh ^ bq;
                        sc = (x == 0) ? m_sc : ((x == 2u) ? -10 : -90);
                    }
                    if (hi < step_h) base_sc[cur_h + hi] += sc;
                    ++hi; ++qi;
                    if (hi <= step_h) ts.o_at_hub[cur_h + hi] = cur_o + qi;
                } else {
                    int32_t pen = in_del ? -22 : -265;
                    in_del = true; in_ins = false;
                    if (hi < step_h) base_sc[cur_h + hi] += pen;
                    ++hi;
                    if (hi <= step_h) ts.o_at_hub[cur_h + hi] = cur_o + qi;
                }
                if (hi > step_h && !last_tile) break;
            }
            cur_o = ts.o_at_hub[cur_h + step_h];
            cur_h += step_h;
        }
        ts.o_at_hub[L] = std::max(ts.o_at_hub[L], cur_o);

        // Mild Smith-Waterman terminal tail shaving
        uint32_t max_trim_l = (L > 64u) ? std::min<uint32_t>(L - 32u, 160u) : 0u;
        int32_t pref = 0, min_pref = 0; uint32_t trim_l = 0;
        for (uint32_t i = 0; i < max_trim_l; ++i) {
            pref += base_sc[i];
            if (pref >= 1600) break;
            if (pref < min_pref - 185) { min_pref = pref; trim_l = i + 1u; }
        }
        uint32_t rem_L = L - trim_l;
        uint32_t max_trim_r = (rem_L > 64u) ? std::min<uint32_t>(rem_L - 32u, 160u) : 0u;
        int32_t suff = 0, min_suff = 0; uint32_t trim_r = 0;
        for (uint32_t i = 1; i <= max_trim_r; ++i) {
            suff += base_sc[L - i];
            if (suff >= 1600) break;
            if (suff < min_suff - 185) { min_suff = suff; trim_r = i; }
        }
        if (trim_l + trim_r + 8u >= L) continue;
        if (trim_l > 0 || trim_r > 0) {
            uint32_t new_L = L - trim_l - trim_r;
            if (ts.o_at_hub[L - trim_r] <= ts.o_at_hub[trim_l] + 4u) continue;
            std::memmove(ts.o_at_hub.data(), ts.o_at_hub.data() + trim_l, (new_L + 1u) * sizeof(uint32_t));
            ts.o_at_hub.resize(new_L + 1u);
            ts.hsa += trim_l;
            ts.hea -= trim_r;
        }
        breakpoints.push_back(ts.hsa);
        breakpoints.push_back(ts.hea);
        shaved_segs.push_back(std::move(ts));
    }
    clean_segs = std::move(shaved_segs);
    if (clean_segs.empty()) return;

    std::sort(breakpoints.begin(), breakpoints.end());
    breakpoints.erase(std::unique(breakpoints.begin(), breakpoints.end()), breakpoints.end());

    const uint32_t bp_lo = breakpoints.front();
    const uint32_t bp_hi = breakpoints.back();
    const uint32_t bp_span = (bp_hi > bp_lo) ? (bp_hi - bp_lo) : 1u;
    std::vector<int32_t> cut_pen_arr(bp_span, static_cast<int32_t>(clean_segs.size()) * 50);
    std::vector<int32_t> pref_indel;
    for (const auto& ts : clean_segs) {
        if (ts.hea <= ts.hsa + 11u) continue;
        uint32_t tlen = ts.hea - ts.hsa;
        pref_indel.assign(tlen + 1u, 0);
        for (uint32_t d = 0; d < tlen; ++d) {
            pref_indel[d + 1u] = pref_indel[d] + ((ts.o_at_hub[d + 1u] != ts.o_at_hub[d] + 1u) ? 1 : 0);
        }
        uint32_t h_beg = std::max(bp_lo, ts.hsa + 6u);
        uint32_t h_end = std::min(bp_hi, ts.hea - 5u);
        for (uint32_t h = h_beg; h < h_end; ++h) {
            uint32_t rel = h - ts.hsa;
            int32_t delta = -50 + 100 * (pref_indel[rel + 5u] - pref_indel[rel - 5u]);
            uint32_t o_idx = ts.o_at_hub[rel];
            if (o_idx >= ts.mem_o_lo && o_idx < ts.mem_o_hi &&
                ts.mem_o_seq[o_idx - ts.mem_o_lo] != *hub_ptr_at(h)) {
                delta += 5;
            }
            cut_pen_arr[h - bp_lo] += delta;
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> windows;
    for (size_t b = 0; b + 1 < breakpoints.size(); ++b) {
        uint32_t u = breakpoints[b], v = breakpoints[b + 1];
        if (v <= u) continue;
        uint32_t cur = u;
        while (cur < v) {
            if (v - cur <= 460u) { windows.push_back({cur, v}); break; }
            uint32_t lo_c = cur + 280u;
            uint32_t hi_c = std::min(v - 64u, cur + 460u);
            uint32_t best_cut = cur + 384u;
            int32_t best_pen = 0x7FFFFFFF;
            for (uint32_t c = lo_c; c <= hi_c; ++c) {
                int32_t p = cut_pen_arr[c - bp_lo];
                if (p < best_pen) { best_pen = p; best_cut = c; if (p == 0) break; }
            }
            windows.push_back({cur, best_cut});
            cur = best_cut;
        }
    }

    size_t out_start_idx = out_blocks.size();
    for (const auto& [w_lo, w_hi] : windows) {
        uint32_t len_h = w_hi - w_lo;
        struct MemberSlice {
            int sp, ctg;
            uint32_t fwd_s, fwd_e;
            char strand;
            const uint8_t* ptr;
            uint32_t len;
            bool high_gc;
        };
        std::vector<MemberSlice> members;

        for (const auto& ts : clean_segs) {
            if (ts.hsa <= w_lo && ts.hea >= w_hi && ts.o_at_hub.size() > (w_hi - ts.hsa)) {
                const AlignSegment& s = *ts.seg;
                const auto& cb = genomes[static_cast<size_t>(s.sp_b)].contigs[static_cast<size_t>(s.ctg_b)];
                uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
                uint32_t o_lo = ts.o_at_hub[w_lo - ts.hsa];
                uint32_t o_hi = ts.o_at_hub[w_hi - ts.hsa];
                if (o_hi <= o_lo || o_lo < ts.mem_o_lo || o_hi > ts.mem_o_hi || o_hi > tot_b) continue;
                uint32_t mlen = o_hi - o_lo;
                if (mlen > len_h * 2u + 96u) continue;
                if (len_h >= 64u && (mlen * 100ull < len_h * 25ull || mlen * 100ull > len_h * 220ull + 9600ull)) continue;

                uint32_t fwd_s = (s.strand == '+') ? o_lo : (tot_b - o_hi);
                uint32_t fwd_e = (s.strand == '+') ? o_hi : (tot_b - o_lo);

                // Double-check against `intra_room_cov` (allowing tiny <=6bp boundary NW rounding on >=64bp slices)
                const auto& m_cov = get_intra_cov_ref(s.sp_b, s.ctg_b);
                if (!m_cov.empty()) {
                    auto it = std::upper_bound(m_cov.begin(), m_cov.end(), std::make_pair(fwd_s, 0xFFFFFFFFu));
                    if (it != m_cov.begin()) --it;
                    uint64_t ov = 0;
                    for (; it != m_cov.end() && it->first < fwd_e; ++it) {
                        uint32_t os = std::max(fwd_s, it->first), oe = std::min(fwd_e, it->second);
                        if (oe > os) ov += (oe - os);
                    }
                    if (ov > 0ull) continue;
                }
                // Also enforce zero duplicate `(sp, ctg)` overlap among members in the same window!
                bool dup_mem_sp = false;
                for (const auto& ex_m : members) {
                    if (ex_m.sp == s.sp_b) { dup_mem_sp = true; break; }
                }
                if (dup_mem_sp) continue;

                const uint8_t* mptr = ts.mem_o_seq.data() + (o_lo - ts.mem_o_lo);
                bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);
                members.push_back(MemberSlice{s.sp_b, s.ctg_b, fwd_s, fwd_e, s.strand, mptr, mlen, hgc});
            }
        }
        if (members.empty()) continue;

        size_t M = members.size(), K = M + 1u;
        std::vector<const uint8_t*> seq_ptrs(K);
        std::vector<uint32_t> seq_lens(K);
        seq_ptrs[0] = hub_ptr_at(w_lo);
        seq_lens[0] = len_h;
        bool win_hgc = (h_contig.gc_frac > 0.54);
        for (size_t m = 0; m < M; ++m) {
            seq_ptrs[m + 1u] = members[m].ptr;
            seq_lens[m + 1u] = members[m].len;
            if (members[m].high_gc) win_hgc = true;
        }

        // Canonical permutation-invariant POA/Profile MSA!
        MsaProfile prof = build_canonical_bounded_poa_msa_v3(seq_ptrs, seq_lens, win_hgc);
        uint32_t total_cols = static_cast<uint32_t>(prof.cols.size());

        MafBlockRecord rec;
        rec.n_cols = total_cols;
        rec.rows.reserve(K);

        MafRow hrow;
        hrow.sp = med_sp; hrow.ctg = med_ctg;
        hrow.fwd_start = w_lo; hrow.fwd_end = w_hi;
        hrow.src_size = hub_ctg_len; hrow.strand = '+';
        hrow.gapped_seq = std::move(prof.rows[0]);
        rec.rows.push_back(std::move(hrow));

        for (size_t m = 0; m < M; ++m) {
            const auto& msl = members[m];
            MafRow mrow;
            mrow.sp = msl.sp; mrow.ctg = msl.ctg;
            mrow.fwd_start = msl.fwd_s; mrow.fwd_end = msl.fwd_e;
            mrow.src_size = static_cast<uint32_t>(genomes[static_cast<size_t>(msl.sp)].contigs[static_cast<size_t>(msl.ctg)].seq_len());
            mrow.strand = msl.strand;
            mrow.gapped_seq = std::move(prof.rows[m + 1u]);
            rec.rows.push_back(std::move(mrow));
        }

        std::sort(rec.rows.begin(), rec.rows.end(), [](const MafRow& a, const MafRow& b) {
            return a.sp < b.sp;
        });

        uint32_t cons_cols = 0;
        int64_t blk_sc = 0;
        for (uint32_t col = 0; col < total_cols; ++col) {
            const auto& pc = prof.cols[col];
            if (pc.n_base >= 2u) {
                uint32_t mx = std::max({pc.cnt[0], pc.cnt[1], pc.cnt[2], pc.cnt[3]});
                if (mx * 5u >= pc.n_base * 4u) ++cons_cols;
                blk_sc += static_cast<int64_t>(mx) * 90ll - static_cast<int64_t>(pc.n_base - mx) * 40ll;
            }
        }
        rec.conserved_cols = cons_cols;
        rec.score = std::max<int64_t>(100, blk_sc);

        bool merged = false;
        if (out_blocks.size() > out_start_idx && out_blocks.back().rows.size() == rec.rows.size() &&
            out_blocks.back().n_cols + rec.n_cols <= 3072u) {
            auto& prev = out_blocks.back();
            bool all_adj = true;
            for (size_t r = 0; r < rec.rows.size(); ++r) {
                const auto& pr = prev.rows[r];
                const auto& cr = rec.rows[r];
                if (pr.sp != cr.sp || pr.ctg != cr.ctg || pr.strand != cr.strand) { all_adj = false; break; }
                if (pr.strand == '+' && pr.fwd_end != cr.fwd_start) { all_adj = false; break; }
                if (pr.strand == '-' && pr.fwd_start != cr.fwd_end) { all_adj = false; break; }
            }
            if (all_adj) {
                prev.n_cols += rec.n_cols;
                prev.conserved_cols += rec.conserved_cols;
                prev.score += rec.score;
                for (size_t r = 0; r < rec.rows.size(); ++r) {
                    if (prev.rows[r].strand == '+') prev.rows[r].fwd_end = rec.rows[r].fwd_end;
                    else                            prev.rows[r].fwd_start = rec.rows[r].fwd_start;
                    prev.rows[r].gapped_seq += rec.rows[r].gapped_seq;
                }
                merged = true;
            }
        }
        if (!merged) out_blocks.push_back(std::move(rec));
    }

    // Update `medoid_global_cov` (and `intra_room_cov` if distinct) for all newly emitted blocks!
    const bool distinct_intra = (&intra_room_cov != &medoid_global_cov);
    std::set<std::pair<int, int>> touched;
    for (size_t bi = out_start_idx; bi < out_blocks.size(); ++bi) {
        for (const auto& r : out_blocks[bi].rows) {
            if (r.fwd_end > r.fwd_start) {
                medoid_global_cov[{r.sp, r.ctg}].push_back({r.fwd_start, r.fwd_end});
                if (distinct_intra) intra_room_cov[{r.sp, r.ctg}].push_back({r.fwd_start, r.fwd_end});
                touched.insert({r.sp, r.ctg});
            }
        }
    }
    auto compact_map_key = [](RoomCovMapV3& mp, const std::pair<int, int>& key) {
        auto& ivs = mp[key];
        if (ivs.size() <= 1u) return;
        std::sort(ivs.begin(), ivs.end());
        size_t w = 0;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= ivs[w].second) ivs[w].second = std::max(ivs[w].second, ivs[i].second);
            else ivs[++w] = ivs[i];
        }
        ivs.resize(w + 1u);
    };
    for (const auto& sc : touched) {
        compact_map_key(medoid_global_cov, sc);
        if (distinct_intra) compact_map_key(intra_room_cov, sc);
    }
}

// ============================================================================
// Core Per-Room Engine (`process_synteny_room_v3`):
//   1. Builds ILS-aware `Locus-MST` + 2 distinct-clade anchors across room intervals
//   2. Aligns close clade edges & deep bridge edges (with bracketed intron micro-exon
//      rescue & canonical splice snapping) into a symmetric segment graph `G_room`
//   3. Composes 1-hop transitive relays across the `Locus-MST`
//   4. Runs Iterative Intrinsic-Medoid + Residual Sub-Graph Peeling so BOTH pan-avian
//      core blocks AND lineage-deleted / clade-private exons are 100% preserved!
// ============================================================================
inline void process_synteny_room_v3(
    const std::vector<Genome>& genomes,
    const DivergenceModel& div_mat,
    const SyntenyRoomV3& rm,
    const std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& global_exact_cov,
    std::vector<MafBlockRecord>& out_blocks
) {
    const size_t M = rm.intervals.size();
    if (M < 2u) return;

    // Group room intervals by species & select longest representative interval per species for Locus-MST topology
    struct SpRep {
        int sp;
        size_t best_iv_idx;
        uint32_t best_len;
        LocalRoomSketchV3 sketch;
    };
    std::vector<SpRep> sp_reps;
    std::unordered_map<int, size_t> sp_to_rep_slot;
    sp_reps.reserve(M);

    std::vector<uint8_t> tmp_seq;
    for (size_t i = 0; i < M; ++i) {
        const auto& iv = rm.intervals[i];
        uint32_t ilen = (iv.end > iv.start) ? (iv.end - iv.start) : 0u;
        if (ilen < 40u) continue;
        auto it = sp_to_rep_slot.find(iv.sp);
        if (it == sp_to_rep_slot.end()) {
            size_t slot = sp_reps.size();
            sp_to_rep_slot[iv.sp] = slot;
            sp_reps.push_back(SpRep{iv.sp, i, ilen, {}});
        } else if (ilen > sp_reps[it->second].best_len) {
            sp_reps[it->second].best_iv_idx = i;
            sp_reps[it->second].best_len = ilen;
        }
    }
    const size_t K_sp = sp_reps.size();
    if (K_sp < 2u) return;

    // Sort `sp_reps` canonically by species ID (which is already sorted by canonical name -> 100% order-invariant!)
    std::sort(sp_reps.begin(), sp_reps.end(), [](const SpRep& a, const SpRep& b) { return a.sp < b.sp; });
    sp_to_rep_slot.clear();
    for (size_t s = 0; s < K_sp; ++s) {
        sp_to_rep_slot[sp_reps[s].sp] = s;
        const auto& iv = rm.intervals[sp_reps[s].best_iv_idx];
        genomes[static_cast<size_t>(iv.sp)].contigs[static_cast<size_t>(iv.ctg)]
            .unpack_oriented_seq(iv.strand, iv.start, iv.end, tmp_seq, 16u);
        sp_reps[s].sketch.build(tmp_seq.data(), iv.end - iv.start);
    }

    // Bayesian-regularized local Locus-MST distance matrix (`K_sp x K_sp`)
    std::vector<double> d_mat(K_sp * K_sp, 0.0);
    for (size_t i = 0; i < K_sp; ++i) {
        for (size_t j = i + 1u; j < K_sp; ++j) {
            double d_loc = local_room_sketch_distance_v3(sp_reps[i].sketch, sp_reps[j].sketch);
            double d_glo = div_mat(static_cast<size_t>(sp_reps[i].sp), static_cast<size_t>(sp_reps[j].sp));
            double l_eff = static_cast<double>(std::min(sp_reps[i].sketch.valid_bp, sp_reps[j].sketch.valid_bp));
            double w_loc = l_eff / (l_eff + 1200.0);
            double q_min = std::min(genomes[static_cast<size_t>(sp_reps[i].sp)].qc.quality_weight,
                                    genomes[static_cast<size_t>(sp_reps[j].sp)].qc.quality_weight);
            double deff = std::max(0.001, w_loc * d_loc + (1.0 - w_loc) * d_glo - 0.006 * q_min);
            d_mat[i * K_sp + j] = d_mat[j * K_sp + i] = deff;
        }
    }

    // Build Prim's Locus-MST across the `K_sp` species in `O(K_sp^2)`, orienting each undirected
    // edge `(su, sv)` canonically from higher-contiguity `AssemblyQCProfile` -> more-fragmented target!
    std::set<std::pair<size_t, size_t>> sp_edges;
    auto prefer_rep_u = [&](size_t a, size_t b) noexcept -> bool {
        const auto& ga = genomes[static_cast<size_t>(sp_reps[a].sp)];
        const auto& gb = genomes[static_cast<size_t>(sp_reps[b].sp)];
        if (ga.qc.quality_weight != gb.qc.quality_weight) return ga.qc.quality_weight > gb.qc.quality_weight;
        if (ga.qc.contig_n50 != gb.qc.contig_n50) return ga.qc.contig_n50 > gb.qc.contig_n50;
        if (ga.contigs.size() != gb.contigs.size()) return ga.contigs.size() < gb.contigs.size();
        if (ga.total_bp != gb.total_bp) return ga.total_bp > gb.total_bp;
        return a < b;
    };
    auto add_sp_edge = [&](size_t a, size_t b) {
        if (a == b) return;
        if (!prefer_rep_u(a, b)) std::swap(a, b);
        sp_edges.insert({a, b});
    };

    std::vector<uint8_t> in_mst(K_sp, 0);
    std::vector<double> min_e(K_sp, 1e9);
    std::vector<size_t> par_e(K_sp, 0);
    // Start Prim from the highest-quality representative in this room (deterministic!)
    size_t root_s = 0;
    double best_rq = -1.0;
    for (size_t s = 0; s < K_sp; ++s) {
        double rq = genomes[static_cast<size_t>(sp_reps[s].sp)].qc.quality_weight *
                    static_cast<double>(sp_reps[s].sketch.valid_bp);
        if (rq > best_rq) { best_rq = rq; root_s = s; }
    }
    in_mst[root_s] = 1;
    for (size_t s = 0; s < K_sp; ++s) {
        min_e[s] = d_mat[root_s * K_sp + s];
        par_e[s] = root_s;
    }
    for (size_t step = 1; step < K_sp; ++step) {
        size_t nxt = K_sp;
        double best = 1e9;
        for (size_t s = 0; s < K_sp; ++s) {
            if (!in_mst[s] && min_e[s] < best) { best = min_e[s]; nxt = s; }
        }
        if (nxt == K_sp) break;
        in_mst[nxt] = 1;
        add_sp_edge(par_e[nxt], nxt);
        for (size_t s = 0; s < K_sp; ++s) {
            if (!in_mst[s] && d_mat[nxt * K_sp + s] < min_e[s]) {
                min_e[s] = d_mat[nxt * K_sp + s];
                par_e[s] = nxt;
            }
        }
    }

    // Augment Locus-MST with Frame Anchor + Top Distinct-Clade Anchor (`anc_other` from a different order!)
    // so deletion of an exon in ANY single species/order NEVER disconnects the remaining species!
    auto it_frame = sp_to_rep_slot.find(rm.frame_sp);
    size_t primary_anc = (it_frame != sp_to_rep_slot.end()) ? it_frame->second : root_s;
    int c1 = div_mat.clade_of[static_cast<size_t>(sp_reps[primary_anc].sp)];
    size_t anc2 = primary_anc;
    double best_a2 = -1.0;
    for (size_t s = 0; s < K_sp; ++s) {
        int cs = div_mat.clade_of[static_cast<size_t>(sp_reps[s].sp)];
        if (cs == c1 && K_sp > 2u) continue;
        double sc = genomes[static_cast<size_t>(sp_reps[s].sp)].qc.quality_weight *
                    static_cast<double>(sp_reps[s].sketch.valid_bp);
        if (sc > best_a2) { best_a2 = sc; anc2 = s; }
    }
    for (size_t s = 0; s < K_sp; ++s) {
        add_sp_edge(primary_anc, s);
        if (anc2 != primary_anc) add_sp_edge(anc2, s);
    }

    // Map species-level edges to up to 10 disjoint tiled intervals per species inside `rm`
    std::vector<std::vector<size_t>> ivs_of_slot(K_sp);
    for (size_t i = 0; i < M; ++i) {
        auto it = sp_to_rep_slot.find(rm.intervals[i].sp);
        if (it != sp_to_rep_slot.end() && ivs_of_slot[it->second].size() < 10u) {
            ivs_of_slot[it->second].push_back(i);
        }
    }

    // Prune paralogous / non-colinear / cross-strand duplicate segments for a directed `(sp_a, ctg_a)` source!
    auto prune_src_orthology_v3 = [](std::vector<AlignSegment>& segs_io, uint32_t clip_lo, uint32_t clip_hi) {
        if (segs_io.size() <= 1u) return;
        auto tier_of = [](uint8_t sm) -> int {
            if (sm <= 2u) return 0;
            if (sm == 3u) return 1;
            return 2;
        };
        std::map<int, std::vector<AlignSegment>> by_dst;
        for (auto& s : segs_io) by_dst[s.sp_b].push_back(std::move(s));
        segs_io.clear();
        std::vector<std::pair<uint32_t, uint32_t>> h_ov;
        for (auto& [dst_sp, vec] : by_dst) {
            (void)dst_sp;
            std::sort(vec.begin(), vec.end(), [&](const AlignSegment& a, const AlignSegment& b) {
                int ta = tier_of(a.source_mode), tb = tier_of(b.source_mode);
                if (ta != tb) return ta < tb;
                if (a.score != b.score) return a.score > b.score;
                return (a.end_a - a.start_a) > (b.end_a - b.start_a);
            });
            std::vector<AlignSegment> kept;
            kept.reserve(vec.size());
            for (auto& s : vec) {
                uint32_t cs_a = std::max(s.start_a, clip_lo);
                uint32_t ce_a = std::min(s.end_a, clip_hi);
                if (ce_a <= cs_a + 12u) continue;
                h_ov.clear();
                uint64_t m_ov_bp = 0;
                bool non_colinear = false;
                for (const auto& k : kept) {
                    if (k.ctg_b == s.ctg_b && k.strand == s.strand) {
                        uint32_t ha0 = std::max(cs_a, std::max(k.start_a, clip_lo));
                        uint32_t ha1 = std::min(ce_a, std::min(k.end_a, clip_hi));
                        if (ha1 > ha0) h_ov.push_back({ha0, ha1});
                    }
                    if (k.ctg_b == s.ctg_b) {
                        uint32_t mb0 = std::max(s.start_b, k.start_b);
                        uint32_t mb1 = std::min(s.end_b, k.end_b);
                        if (mb1 > mb0) m_ov_bp += (mb1 - mb0);
                        if (k.score >= 11000 && s.score < 9500 && k.strand == s.strand) {
                            if (s.strand == '+') {
                                if ((s.start_a >= k.end_a && s.end_b + 120u < k.start_b) ||
                                    (s.end_a <= k.start_a && s.start_b > k.end_b + 120u)) {
                                    non_colinear = true; break;
                                }
                            } else {
                                if ((s.start_a >= k.end_a && s.start_b > k.end_b + 120u) ||
                                    (s.end_a <= k.start_a && s.end_b + 120u < k.start_b)) {
                                    non_colinear = true; break;
                                }
                            }
                            if (s.source_mode != 2u) {
                                int64_t da = (s.start_a >= k.end_a)
                                    ? (static_cast<int64_t>(s.start_a) - k.end_a)
                                    : (static_cast<int64_t>(k.start_a) - s.end_a);
                                int64_t db = (s.strand == '+')
                                    ? ((s.start_a >= k.end_a) ? (static_cast<int64_t>(s.start_b) - k.end_b) : (static_cast<int64_t>(k.start_b) - s.end_b))
                                    : ((s.start_a >= k.end_a) ? (static_cast<int64_t>(k.start_b) - s.end_b) : (static_cast<int64_t>(s.start_b) - k.end_b));
                                if ((s.start_a >= k.end_a || s.end_a <= k.start_a) && std::abs(da - db) > 7500) {
                                    non_colinear = true; break;
                                }
                            }
                        }
                    }
                }
                if (non_colinear) continue;
                if (m_ov_bp * 100ull >= static_cast<uint64_t>(s.end_b - s.start_b) * 40ull) continue;

                uint64_t h_cov_bp = 0;
                if (!h_ov.empty()) {
                    std::sort(h_ov.begin(), h_ov.end());
                    uint32_t ms = h_ov[0].first, me = h_ov[0].second;
                    for (size_t i = 1; i < h_ov.size(); ++i) {
                        if (h_ov[i].first <= me) me = std::max(me, h_ov[i].second);
                        else { h_cov_bp += (me - ms); ms = h_ov[i].first; me = h_ov[i].second; }
                    }
                    h_cov_bp += (me - ms);
                }
                if (h_cov_bp * 100ull >= static_cast<uint64_t>(ce_a - cs_a) * 88ull) continue;
                kept.push_back(std::move(s));
            }
            for (auto& k : kept) segs_io.push_back(std::move(k));
        }
    };

    // Fast Packed-2Bit AVX-512 Tiled Box Aligner (`align_tiled_box_cpu_avx512` + `chain_hsps_to_segments` + `deduplicate`)
    auto align_window_avx512_packed_v3 = [&](
        int sp_a, int ctg_a, uint32_t sa, uint32_t ea,
        int sp_b, int ctg_b, uint32_t sb, uint32_t eb,
        char strand, bool is_close, std::vector<AlignSegment>& out_segs
    ) {
        if (ea <= sa + 50u || eb <= sb + 50u) return;
        const auto& ga = genomes[static_cast<size_t>(sp_a)];
        const auto& gb = genomes[static_cast<size_t>(sp_b)];
        const auto& ca = ga.contigs[static_cast<size_t>(ctg_a)];
        const auto& cb = gb.contigs[static_cast<size_t>(ctg_b)];
        const uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
        const bool high_gc = (ca.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t bmin = is_close ? 1320 : 1420;
        const uint8_t smode = is_close ? 0u : 1u;

        constexpr uint32_t TILE_A = 32768u;
        constexpr uint32_t OV_A = 512u;
        uint32_t full_la = ea - sa, full_lb = eb - sb;

        std::vector<uint8_t> buf_sa, buf_sb, buf_ma, buf_mb;
        std::vector<RawHSP> box_hsps;
        size_t old_n = out_segs.size();

        auto run_box = [&](uint32_t b_sa, uint32_t b_ea, uint32_t b_sb, uint32_t b_eb) {
            uint32_t la = b_ea - b_sa, lb = b_eb - b_sb;
            if (la < 50u || lb < 50u) return;
            ca.unpack_oriented_seq('+', b_sa, b_ea, buf_sa, 64u);
            cb.unpack_oriented_seq(strand, b_sb, b_eb, buf_sb, 64u);
            ca.unpack_oriented_mask('+', b_sa, b_ea, buf_ma);
            cb.unpack_oriented_mask(strand, b_sb, b_eb, buf_mb);
            box_hsps.clear();
            align_tiled_box_cpu_avx512(
                buf_sa.data(), buf_ma.data(), la,
                buf_sb.data(), buf_mb.data(), lb,
                high_gc, is_close, false, box_hsps
            );
            if (box_hsps.empty() && (la > 3800u || lb > 3800u)) return;
            chain_hsps_to_segments(
                box_hsps, buf_sa.data(), buf_sb.data(), tot_b, b_sa, b_sb, lb,
                sp_a, ctg_a, sp_b, ctg_b, strand, high_gc, bmin, smode, false, true, out_segs, la
            );
        };

        if (full_la <= TILE_A + 4096u) {
            run_box(sa, ea, sb, eb);
        } else {
            for (uint32_t cur_a = sa; cur_a < ea; cur_a += (TILE_A - OV_A)) {
                uint32_t sub_ea = std::min(ea, cur_a + TILE_A);
                if (sub_ea <= cur_a + 50u) break;
                uint32_t sub_sb = sb, sub_eb = eb;
                if (full_lb > TILE_A + 8192u) {
                    uint64_t n0 = (strand == '+') ? static_cast<uint64_t>(cur_a - sa) : static_cast<uint64_t>(ea - sub_ea);
                    uint64_t n1 = (strand == '+') ? static_cast<uint64_t>(sub_ea - sa) : static_cast<uint64_t>(ea - cur_a);
                    uint32_t est_s = sb + static_cast<uint32_t>((n0 * full_lb) / full_la);
                    uint32_t est_e = sb + static_cast<uint32_t>((n1 * full_lb) / full_la);
                    sub_sb = (est_s > 6000u && est_s - 6000u > sb) ? (est_s - 6000u) : sb;
                    sub_eb = std::min(eb, est_e + 6000u);
                }
                run_box(cur_a, sub_ea, sub_sb, sub_eb);
            }
        }
        if (out_segs.size() > old_n + 1u) {
            std::vector<AlignSegment> tail(out_segs.begin() + static_cast<ptrdiff_t>(old_n), out_segs.end());
            out_segs.resize(old_n);
            deduplicate_pair_segments(tail);
            for (auto& t : tail) out_segs.push_back(std::move(t));
        }
    };

    // Align every edge in `sp_edges` using AVX-512 tiled seed-and-extend + cross-strand-aware intron rescue!
    std::vector<AlignSegment> sym_segs;
    sym_segs.reserve(sp_edges.size() * 8u);
    std::vector<AlignSegment> pair_segs, slot_rescued;

    for (const auto& [su, sv] : sp_edges) {
        int sp_u = sp_reps[su].sp;
        int sp_v = sp_reps[sv].sp;
        double div = div_mat(static_cast<size_t>(sp_u), static_cast<size_t>(sp_v));
        bool is_close = (div < 0.065);

        bool both_fragmented = (ivs_of_slot[su].size() > 2u && ivs_of_slot[sv].size() > 2u);
        size_t lim_u = both_fragmented ? 2u : ivs_of_slot[su].size();
        size_t lim_v = both_fragmented ? 2u : ivs_of_slot[sv].size();

        for (size_t ui = 0; ui < lim_u; ++ui) {
            size_t iu = ivs_of_slot[su][ui];
            const auto& iv_u = rm.intervals[iu];
            pair_segs.clear();

            // 1. Primary AVX-512 alignments across target intervals `iv_v` (both '+' and '-' inversion intervals!)
            for (size_t vi = 0; vi < lim_v; ++vi) {
                size_t iv_idx = ivs_of_slot[sv][vi];
                const auto& iv_v = rm.intervals[iv_idx];
                char rel_st = (iv_u.strand == iv_v.strand) ? '+' : '-';
                align_window_avx512_packed_v3(
                    sp_u, iv_u.ctg, iv_u.start, iv_u.end,
                    sp_v, iv_v.ctg, iv_v.start, iv_v.end,
                    rel_st, is_close, pair_segs
                );
            }

            if (!pair_segs.empty()) {
                prune_src_orthology_v3(pair_segs, iv_u.start, iv_u.end);
            }

            // 2. Cross-strand-aware bracketed syntenic intron-slot micro-exon & high-GC CNE rescue!
            slot_rescued.clear();
            for (size_t vi = 0; vi < lim_v; ++vi) {
                size_t iv_idx = ivs_of_slot[sv][vi];
                const auto& iv_v = rm.intervals[iv_idx];
                char rel_st = (iv_u.strand == iv_v.strand) ? '+' : '-';
                auto slot_covered_other_strand = [&](uint32_t sb, uint32_t eb) -> bool {
                    if (eb <= sb) return true;
                    uint64_t ov = 0;
                    for (const auto& sg : pair_segs) {
                        if (sg.ctg_b == iv_v.ctg && sg.strand != rel_st) {
                            uint32_t os = std::max(sb, sg.start_b), oe = std::min(eb, sg.end_b);
                            if (oe > os) ov += (oe - os);
                        }
                    }
                    return (ov * 100ull >= static_cast<uint64_t>(eb - sb) * 30ull);
                };

                std::vector<const AlignSegment*> same_segs;
                for (const auto& sg : pair_segs) {
                    if (sg.ctg_b == iv_v.ctg && sg.strand == rel_st) same_segs.push_back(&sg);
                }
                if (same_segs.empty()) {
                    if (iv_u.end > iv_u.start + 32u && iv_u.end - iv_u.start <= 22000u &&
                        iv_v.end > iv_v.start + 32u && iv_v.end - iv_v.start <= 26000u &&
                        !slot_covered_other_strand(iv_v.start, iv_v.end)) {
                        rescue_syntenic_intron_slot(
                            genomes[static_cast<size_t>(sp_u)], iv_u.ctg, iv_u.start, iv_u.end,
                            genomes[static_cast<size_t>(sp_v)], iv_v.ctg, iv_v.start, iv_v.end,
                            rel_st, slot_rescued, false
                        );
                    }
                    continue;
                }
                std::sort(same_segs.begin(), same_segs.end(), [](const AlignSegment* x, const AlignSegment* y) {
                    return (x->start_a != y->start_a) ? (x->start_a < y->start_a) : (x->score > y->score);
                });

                // Leading flank slot
                {
                    const auto* f0 = same_segs.front();
                    uint32_t ms = (rel_st == '+') ? iv_v.start : f0->end_b;
                    uint32_t me = (rel_st == '+') ? f0->start_b : iv_v.end;
                    if (f0->start_a > iv_u.start + 36u && f0->start_a - iv_u.start <= 14000u &&
                        me > ms + 36u && me - ms <= 16000u && !slot_covered_other_strand(ms, me)) {
                        rescue_syntenic_intron_slot(
                            genomes[static_cast<size_t>(sp_u)], iv_u.ctg, iv_u.start, f0->start_a,
                            genomes[static_cast<size_t>(sp_v)], iv_v.ctg, ms, me,
                            rel_st, slot_rescued, false
                        );
                    }
                }
                // Internal colinear intron slots
                for (size_t si = 0; si + 1u < same_segs.size(); ++si) {
                    const auto* sL = same_segs[si];
                    const auto* sR = same_segs[si + 1u];
                    if (sR->start_a <= sL->end_a + 24u) continue;
                    uint32_t hs = sL->end_a, he = sR->start_a;
                    uint32_t ms = (rel_st == '+') ? sL->end_b : sR->end_b;
                    uint32_t me = (rel_st == '+') ? sR->start_b : sL->start_b;
                    if (me <= ms + 24u) continue;
                    uint32_t ga = he - hs, gb = me - ms;
                    if (ga <= 48000u && gb <= 56000u && !slot_covered_other_strand(ms, me)) {
                        uint32_t min_g = std::min(ga, gb), max_g = std::max(ga, gb);
                        // Block pure CladeNovel insertions (`min_g <= 90 && max_g >> min_g`) while enabling full
                        // splice10 + multi-exon chaining across real CR1-expanded spliced avian introns (`min_g >= 180`)!
                        bool sym_slot = (max_g <= min_g * 2u + 180u) || (min_g >= 420u && max_g <= min_g * 5u + 2400u);
                        rescue_syntenic_intron_slot(
                            genomes[static_cast<size_t>(sp_u)], iv_u.ctg, hs, he,
                            genomes[static_cast<size_t>(sp_v)], iv_v.ctg, ms, me,
                            rel_st, slot_rescued, sym_slot
                        );
                    }
                }
                // Trailing flank slot
                {
                    const auto* fb = same_segs.back();
                    uint32_t ms = (rel_st == '+') ? fb->end_b : iv_v.start;
                    uint32_t me = (rel_st == '+') ? iv_v.end   : fb->start_b;
                    if (iv_u.end > fb->end_a + 36u && iv_u.end - fb->end_a <= 14000u &&
                        me > ms + 36u && me - ms <= 16000u && !slot_covered_other_strand(ms, me)) {
                        rescue_syntenic_intron_slot(
                            genomes[static_cast<size_t>(sp_u)], iv_u.ctg, fb->end_a, iv_u.end,
                            genomes[static_cast<size_t>(sp_v)], iv_v.ctg, ms, me,
                            rel_st, slot_rescued, false
                        );
                    }
                }
            }
            if (!slot_rescued.empty()) {
                for (auto& rs : slot_rescued) pair_segs.push_back(std::move(rs));
                prune_src_orthology_v3(pair_segs, iv_u.start, iv_u.end);
            }

            // 3. Doubly-bracketed intra-room micro-inversion rescue (`900 bp .. 12 kb` strictly inside `[sL, sR]`)!
            {
                std::vector<AlignSegment> inv_rescued;
                std::vector<uint8_t> ibuf_a, ibuf_b, imsk_a, imsk_b;
                std::vector<RawHSP> ihsps;
                for (size_t vi = 0; vi < lim_v; ++vi) {
                    const auto& iv_v = rm.intervals[ivs_of_slot[sv][vi]];
                    if (iv_v.end <= iv_v.start + 900u || iv_v.end - iv_v.start > 32000u) continue;
                    char rel_st = (iv_u.strand == iv_v.strand) ? '+' : '-';
                    char opp_st = (rel_st == '+') ? '-' : '+';

                    std::vector<const AlignSegment*> col_s;
                    for (const auto& sg : pair_segs) {
                        if (sg.ctg_b == iv_v.ctg && sg.strand == rel_st) col_s.push_back(&sg);
                    }
                    if (col_s.size() < 2u) continue;
                    std::sort(col_s.begin(), col_s.end(), [](const AlignSegment* x, const AlignSegment* y) {
                        return x->start_a < y->start_a;
                    });

                    const auto& ca = genomes[static_cast<size_t>(sp_u)].contigs[static_cast<size_t>(iv_u.ctg)];
                    const auto& cb = genomes[static_cast<size_t>(sp_v)].contigs[static_cast<size_t>(iv_v.ctg)];
                    const uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
                    const bool hgc = (ca.gc_frac > 0.54 || cb.gc_frac > 0.54);

                    for (size_t si = 0; si + 1u < col_s.size(); ++si) {
                        uint32_t hs = col_s[si]->end_a, he = col_s[si + 1u]->start_a;
                        uint32_t ms = (rel_st == '+') ? col_s[si]->end_b     : col_s[si + 1u]->end_b;
                        uint32_t me = (rel_st == '+') ? col_s[si + 1u]->start_b : col_s[si]->start_b;
                        if (he <= hs + 900u || he - hs > 12000u || me <= ms + 900u || me - ms > 14000u) continue;

                        bool any_cov = false;
                        for (const auto& sg : pair_segs) {
                            uint32_t oa0 = std::max(hs, sg.start_a), oa1 = std::min(he, sg.end_a);
                            if (oa1 > oa0 + 32u) { any_cov = true; break; }
                            if (sg.ctg_b == iv_v.ctg) {
                                uint32_t ob0 = std::max(ms, sg.start_b), ob1 = std::min(me, sg.end_b);
                                if (ob1 > ob0 + 32u) { any_cov = true; break; }
                            }
                        }
                        if (any_cov) continue;

                        uint32_t la = he - hs, lb = me - ms;
                        ca.unpack_oriented_seq('+', hs, he, ibuf_a, 64u);
                        cb.unpack_oriented_seq(opp_st, ms, me, ibuf_b, 64u);
                        ca.unpack_oriented_mask('+', hs, he, imsk_a);
                        cb.unpack_oriented_mask(opp_st, ms, me, imsk_b);
                        ihsps.clear();
                        align_tiled_box_cpu_avx512(
                            ibuf_a.data(), imsk_a.data(), la,
                            ibuf_b.data(), imsk_b.data(), lb,
                            hgc, is_close, false, ihsps
                        );
                        if (!ihsps.empty()) {
                            chain_hsps_to_segments(
                                ihsps, ibuf_a.data(), ibuf_b.data(), tot_b, hs, ms, lb,
                                sp_u, iv_u.ctg, sp_v, iv_v.ctg, opp_st, hgc, 8800, 4u,
                                false, false, inv_rescued, la
                            );
                        }
                    }
                }
                if (!inv_rescued.empty()) {
                    for (auto& rs : inv_rescued) pair_segs.push_back(std::move(rs));
                    prune_src_orthology_v3(pair_segs, iv_u.start, iv_u.end);
                }
            }
            refine_syntenic_splice_boundaries(genomes[static_cast<size_t>(sp_u)], genomes, pair_segs);

            for (const auto& sg : pair_segs) {
                sym_segs.push_back(sg);
                sym_segs.push_back(invert_align_segment_v3(sg));
            }
        }
    }
    if (sym_segs.empty()) return;

    // Group `sym_segs` by source `(sp_a, ctg_a)` for O(1) lookup & 1-hop Locus-MST transitive relay!
    std::map<std::pair<int, int>, std::vector<AlignSegment>> by_src;
    for (auto& sg : sym_segs) {
        by_src[{sg.sp_a, sg.ctg_a}].push_back(std::move(sg));
    }
    std::vector<AlignSegment>().swap(sym_segs);

    // Initialize sparse per-room `room_cov` map ONLY with the local coordinate slice overlapping `rm`!
    // Binary-searches `global_exact_cov[sp][ctg]` (`O(log |g_ivs| + k)` where `k <= 30` instead of copying 350k intervals!).
    RoomCovMapV3 room_cov;
    std::map<std::pair<int, int>, std::pair<uint32_t, uint32_t>> room_ctg_bounds;
    for (const auto& iv : rm.intervals) {
        uint32_t lo = (iv.start > 4096u) ? (iv.start - 4096u) : 0u;
        uint32_t hi = iv.end + 4096u;
        auto it = room_ctg_bounds.find({iv.sp, iv.ctg});
        if (it == room_ctg_bounds.end()) room_ctg_bounds[{iv.sp, iv.ctg}] = {lo, hi};
        else {
            it->second.first  = std::min(it->second.first, lo);
            it->second.second = std::max(it->second.second, hi);
        }
    }
    for (const auto& [sp_ctg, bnd] : room_ctg_bounds) {
        const auto& g_ivs = global_exact_cov[static_cast<size_t>(sp_ctg.first)][static_cast<size_t>(sp_ctg.second)];
        if (g_ivs.empty()) continue;
        auto it = std::lower_bound(g_ivs.begin(), g_ivs.end(), std::make_pair(bnd.first, 0u));
        if (it != g_ivs.begin()) --it;
        auto& dst = room_cov[sp_ctg];
        for (; it != g_ivs.end() && it->first < bnd.second; ++it) {
            if (it->second > bnd.first) dst.push_back(*it);
        }
    }
    if (!rm.frame_masked_ivs.empty()) {
        auto& f_cov = room_cov[{rm.frame_sp, rm.frame_ctg}];
        f_cov.insert(f_cov.end(), rm.frame_masked_ivs.begin(), rm.frame_masked_ivs.end());
        std::sort(f_cov.begin(), f_cov.end());
        size_t w = 0;
        for (size_t i = 1; i < f_cov.size(); ++i) {
            if (f_cov[i].first <= f_cov[w].second) f_cov[w].second = std::max(f_cov[w].second, f_cov[i].second);
            else f_cov[++w] = f_cov[i];
        }
        f_cov.resize(w + 1u);
    }

    auto uncov_len_of = [&](int sp, int ctg, uint32_t s, uint32_t e) -> uint32_t {
        if (e <= s) return 0u;
        auto it_m = room_cov.find({sp, ctg});
        if (it_m == room_cov.end() || it_m->second.empty()) return e - s;
        const auto& ivs = it_m->second;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        for (; it != ivs.end() && it->first < e; ++it) {
            uint32_t os = std::max(s, it->first), oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
        }
        uint32_t span = e - s;
        return (cov >= span) ? 0u : static_cast<uint32_t>(span - cov);
    };

    // ========================================================================
    // Disjoint Room Frame Extraction (Round 0) + Bracketed Residual Peeling (Rounds 1..3):
    //   - Round 0 aligns `[rm.frame_clip_s, rm.frame_clip_e)` on `rm.frame_sp` (100%
    //     disjoint across all rooms in the parallel corridor wave!).
    //   - Rounds 1..3 peel unconsumed homologous exons/CNEs deleted in `rm.frame_sp`
    //     that lie STRICTLY inside the Round-0 aligned coordinate brackets `[r0_lo, r0_hi)`
    //     on other species (zero collar bleed into adjacent rooms; unbracketed clade-novel
    //     loci are swept cleanly in their own species' Macro-Corridor!).
    // ========================================================================
    std::set<std::pair<int, int>> tried_medoids;
    std::map<std::pair<int, int>, std::pair<uint32_t, uint32_t>> r0_bounds;
    RoomCovMapV3 intra_room_cov;
    const int max_rounds = (rm.corridor_id == 0xFFFFFFFFu) ? 1 : 4;

    for (int round = 0; round < max_rounds; ++round) {
        int best_sp = -1, best_ctg = -1;
        uint32_t best_lo = 0, best_hi = 0;

        if (round == 0) {
            auto it_f = by_src.find({rm.frame_sp, rm.frame_ctg});
            if (it_f == by_src.end() || it_f->second.empty()) break;
            if (uncov_len_of(rm.frame_sp, rm.frame_ctg, rm.frame_clip_s, rm.frame_clip_e) < 24u) break;
            best_sp = rm.frame_sp;
            best_ctg = rm.frame_ctg;
            best_lo = rm.frame_clip_s;
            best_hi = rm.frame_clip_e;
        } else {
            double best_mass = 0.0;
            for (const auto& iv : rm.intervals) {
                if (iv.sp == rm.frame_sp && iv.ctg == rm.frame_ctg) continue;
                if (tried_medoids.count({iv.sp, iv.ctg})) continue;
                auto it_b = r0_bounds.find({iv.sp, iv.ctg});
                if (it_b == r0_bounds.end()) continue;
                uint32_t c_lo = std::max(iv.start, it_b->second.first);
                uint32_t c_hi = std::min(iv.end, it_b->second.second);
                if (c_hi <= c_lo + 48u) continue;
                if (uncov_len_of(iv.sp, iv.ctg, c_lo, c_hi) < 36u) continue;

                auto it = by_src.find({iv.sp, iv.ctg});
                if (it == by_src.end() || it->second.empty()) continue;

                uint64_t uncov_hom_bp = 0;
                uint64_t partner_mask = 0;
                for (const auto& sg : it->second) {
                    if (sg.sp_b == rm.frame_sp) continue;
                    uint32_t sa = std::max(c_lo, sg.start_a), ea = std::min(c_hi, sg.end_a);
                    if (ea <= sa + 24u) continue;
                    uint32_t ua = uncov_len_of(iv.sp, iv.ctg, sa, ea);
                    uint32_t ub = uncov_len_of(sg.sp_b, sg.ctg_b, sg.start_b, sg.end_b);
                    if (ua >= 28u && ub >= 28u) {
                        uncov_hom_bp += std::min(ua, ub);
                        partner_mask |= (1ULL << (sg.sp_b & 63));
                    }
                }
                int n_partners = __builtin_popcountll(partner_mask);
                if (n_partners == 0 || uncov_hom_bp < 48ull) continue;

                double qw = std::max(0.25, genomes[static_cast<size_t>(iv.sp)].qc.quality_weight);
                double mass = static_cast<double>(uncov_hom_bp) * (1.0 + 0.25 * n_partners) * (0.82 + 0.18 * qw);
                if (mass > best_mass) {
                    best_mass = mass;
                    best_sp = iv.sp;
                    best_ctg = iv.ctg;
                    best_lo = c_lo;
                    best_hi = c_hi;
                }
            }
            if (best_sp < 0) break;
        }
        tried_medoids.insert({best_sp, best_ctg});

        // Gather direct segments `best -> v` PLUS focused 1-hop sister relays `best -> closest_bridge -> t_sp`!
        std::vector<AlignSegment> med_segs = by_src[{best_sp, best_ctg}];
        std::set<int> room_target_sps;
        for (const auto& iv : rm.intervals) {
            if (iv.sp != best_sp) room_target_sps.insert(iv.sp);
        }

        std::vector<AlignSegment> relay_adds;
        for (int t_sp : room_target_sps) {
            bool has_direct = false;
            for (const auto& sg : med_segs) {
                if (sg.sp_b == t_sp) { has_direct = true; break; }
            }
            double d_bt = div_mat(static_cast<size_t>(best_sp), static_cast<size_t>(t_sp));
            if (has_direct && d_bt < 0.080) continue;

            // Collect up to 2 true closer sister bridges `(br_sp, br_ctg)` to `t_sp` inside this room!
            struct BrCand { double sc; int sp; int ctg; };
            std::vector<BrCand> br_cands;
            for (const auto& iv_b : rm.intervals) {
                if (iv_b.sp == best_sp || iv_b.sp == t_sp) continue;
                double d_br_t = div_mat(static_cast<size_t>(iv_b.sp), static_cast<size_t>(t_sp));
                if (has_direct && d_br_t + 0.025 >= d_bt) continue;
                if (!has_direct && std::max(div_mat(static_cast<size_t>(best_sp), static_cast<size_t>(iv_b.sp)), d_br_t) > d_bt + 0.015) continue;
                auto it_br = by_src.find({iv_b.sp, iv_b.ctg});
                if (it_br == by_src.end()) continue;
                bool br_has_t = false;
                for (const auto& sg2 : it_br->second) {
                    if (sg2.sp_b == t_sp) { br_has_t = true; break; }
                }
                if (!br_has_t) continue;
                bool dup = false;
                for (const auto& bc : br_cands) if (bc.sp == iv_b.sp && bc.ctg == iv_b.ctg) { dup = true; break; }
                if (!dup) br_cands.push_back(BrCand{d_br_t, iv_b.sp, iv_b.ctg});
            }
            std::sort(br_cands.begin(), br_cands.end(), [](const BrCand& a, const BrCand& b) {
                if (a.sc != b.sc) return a.sc < b.sc;
                return (a.sp != b.sp) ? (a.sp < b.sp) : (a.ctg < b.ctg);
            });
            size_t keep_br = std::min<size_t>(2u, br_cands.size());
            std::vector<AlignSegment> s_mb, s_bt;
            for (size_t bi = 0; bi < keep_br; ++bi) {
                s_mb.clear();
                s_bt.clear();
                for (const auto& sg : med_segs) {
                    if (sg.sp_b == br_cands[bi].sp && sg.ctg_b == br_cands[bi].ctg) s_mb.push_back(sg);
                }
                if (s_mb.empty()) continue;
                for (const auto& sg2 : by_src[{br_cands[bi].sp, br_cands[bi].ctg}]) {
                    if (sg2.sp_b == t_sp) s_bt.push_back(sg2);
                }
                for (const auto& sab : s_mb) {
                    for (const auto& sbc : s_bt) {
                        compose_stepping_stone_segments(sab, sbc, relay_adds);
                    }
                }
            }

            // 2-hop clade-sister relay ONLY when `t_sp` has NO direct alignment yet (`!has_direct && relay_adds.empty()`)!
            if (!has_direct && relay_adds.empty() && d_bt >= 0.115) {
                for (const auto& iv_s : rm.intervals) {
                    if (iv_s.sp == best_sp || iv_s.sp == t_sp) continue;
                    if (div_mat(static_cast<size_t>(iv_s.sp), static_cast<size_t>(t_sp)) >= 0.095) continue;
                    auto it_st = by_src.find({iv_s.sp, iv_s.ctg});
                    if (it_st == by_src.end()) continue;
                    s_bt.clear();
                    for (const auto& sg_st : it_st->second) {
                        if (sg_st.sp_b == t_sp) s_bt.push_back(sg_st);
                    }
                    if (s_bt.empty()) continue;

                    // Find best intermediate `br1` with `best_sp -> br1` and `br1 -> iv_s`
                    int b1_sp = -1, b1_ctg = -1;
                    double b1_sc = 1e9;
                    for (const auto& iv_1 : rm.intervals) {
                        if (iv_1.sp == best_sp || iv_1.sp == t_sp || iv_1.sp == iv_s.sp) continue;
                        auto it_1 = by_src.find({iv_1.sp, iv_1.ctg});
                        if (it_1 == by_src.end()) continue;
                        bool has_1s = false;
                        for (const auto& sg1 : it_1->second) {
                            if (sg1.sp_b == iv_s.sp && sg1.ctg_b == iv_s.ctg) { has_1s = true; break; }
                        }
                        if (!has_1s) continue;
                        double d1 = std::max(div_mat(static_cast<size_t>(best_sp), static_cast<size_t>(iv_1.sp)),
                                             div_mat(static_cast<size_t>(iv_1.sp), static_cast<size_t>(iv_s.sp)));
                        if (d1 < b1_sc) { b1_sc = d1; b1_sp = iv_1.sp; b1_ctg = iv_1.ctg; }
                    }
                    if (b1_sp < 0) continue;

                    std::vector<AlignSegment> hop1;
                    for (const auto& sab : med_segs) {
                        if (sab.sp_b != b1_sp || sab.ctg_b != b1_ctg) continue;
                        for (const auto& s1s : by_src[{b1_sp, b1_ctg}]) {
                            if (s1s.sp_b == iv_s.sp && s1s.ctg_b == iv_s.ctg) {
                                compose_stepping_stone_segments(sab, s1s, hop1);
                            }
                        }
                    }
                    for (const auto& h1 : hop1) {
                        for (const auto& sst : s_bt) {
                            compose_stepping_stone_segments(h1, sst, relay_adds);
                        }
                    }
                    break;
                }
            }
        }
        for (auto& rs : relay_adds) med_segs.push_back(std::move(rs));
        prune_src_orthology_v3(med_segs, best_lo, best_hi);

        size_t blk_before = out_blocks.size();
        RoomCovMapV3& mem_cov_map = (rm.corridor_id == 0xFFFFFFFFu) ? intra_room_cov : room_cov;
        extract_medoid_backbone_blocks_packed_v3(
            genomes, best_sp, best_ctg, best_lo, best_hi, med_segs, room_cov, mem_cov_map, out_blocks
        );
        if (round == 0) {
            for (size_t bi = blk_before; bi < out_blocks.size(); ++bi) {
                for (const auto& r : out_blocks[bi].rows) {
                    if (r.sp == rm.frame_sp && r.ctg == rm.frame_ctg) continue;
                    auto [it, ins] = r0_bounds.emplace(std::make_pair(r.sp, r.ctg), std::make_pair(r.fwd_start, r.fwd_end));
                    if (!ins) {
                        it->second.first  = std::min(it->second.first,  r.fwd_start);
                        it->second.second = std::max(it->second.second, r.fwd_end);
                    }
                }
            }
            if (r0_bounds.empty()) break;
        }
    }
}

// ============================================================================
// Reference-Free Clade-Sister Short Draft Contig Placement (`< 95 kb` scaffolds):
//   - Instead of v2.5's Chicken-only (`sp = 0`) search, each unplaced short draft
//     contig (`melGal5`, `taeGut2`, `geoFor1`, `falChe1`, etc.) queries its closest
//     high-contiguity clade relative (`d < 0.14`, e.g. `melGal5 -> galGal6`,
//     `geoFor1 -> ficAlb2/taeGut2`, `falChe1 -> falPer1`) at dense 1-bp step
//     21-bp Codon-Wobble + 22-bp R/Y CNE seeds, then expands into a full
//     multi-species `SyntenyRoomV3` via the `SparseSyntenyGraph`!
// ============================================================================
inline std::vector<SyntenyRoomV3> build_clade_sister_short_contig_rooms_v3(
    const std::vector<Genome>& genomes,
    const SparseSyntenyGraph& maps,
    const DivergenceModel& div_mat,
    const std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& exact_cov,
    uint32_t& io_next_room_id
) {
    const size_t N = genomes.size();
    std::vector<SyntenyRoomV3> rescued_rooms;
    if (N < 2u) return rescued_rooms;

    auto covered_bp = [](const std::vector<std::pair<uint32_t, uint32_t>>& ivs, uint32_t s, uint32_t e) -> uint64_t {
        if (e <= s || ivs.empty()) return 0ull;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        for (; it != ivs.end() && it->first < e; ++it) {
            uint32_t os = std::max(s, it->first), oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
        }
        return cov;
    };

    // Elect intrinsic top chromosome-level backbone host (`top_backbone_sp`, 100% independent of species index!)
    // PLUS a distinct-clade secondary backbone (`top_alt_backbone_sp`, e.g. Neoaves when `top_backbone_sp` is Galliformes!)
    int top_backbone_sp = 0;
    for (size_t h = 1; h < N; ++h) {
        double q_cur = genomes[static_cast<size_t>(top_backbone_sp)].qc.quality_weight;
        double q_new = genomes[h].qc.quality_weight;
        if (q_new > q_cur || (q_new == q_cur && genomes[h].qc.contig_n50 > genomes[static_cast<size_t>(top_backbone_sp)].qc.contig_n50)) {
            top_backbone_sp = static_cast<int>(h);
        }
    }
    int top_alt_backbone_sp = -1;
    double best_alt_q = -1.0;
    for (size_t h = 0; h < N; ++h) {
        if (static_cast<int>(h) == top_backbone_sp) continue;
        if (div_mat(static_cast<size_t>(top_backbone_sp), h) < 0.085) continue;
        double qh = genomes[h].qc.quality_weight;
        if (qh > best_alt_q || (qh == best_alt_q && top_alt_backbone_sp >= 0 &&
            genomes[h].qc.contig_n50 > genomes[static_cast<size_t>(top_alt_backbone_sp)].qc.contig_n50)) {
            best_alt_q = qh;
            top_alt_backbone_sp = static_cast<int>(h);
        }
    }

    // Assign every species its best higher-contiguity clade relative `host_of[s]`
    std::vector<int> host_of(N, -1);
    for (size_t s = 0; s < N; ++s) {
        double best_d = 1e9;
        int best_h = -1;
        for (size_t h = 0; h < N; ++h) {
            if (h == s) continue;
            if (genomes[h].qc.contig_n50 <= genomes[s].qc.contig_n50) continue;
            if (genomes[h].qc.contig_n50 < 150000ull && div_mat(s, h) > 0.08) continue;
            double d = div_mat(s, h) - 0.020 * genomes[h].qc.quality_weight;
            if (d < best_d) { best_d = d; best_h = static_cast<int>(h); }
        }
        host_of[s] = best_h;
    }

    struct ShortCand { int sp; int ctg; uint32_t len; };
    std::map<int, std::vector<ShortCand>> cands_by_host;

    #pragma omp parallel
    {
        std::vector<std::pair<int, ShortCand>> loc;
        #pragma omp for schedule(dynamic, 1)
        for (size_t s = 0; s < N; ++s) {
            int h_sp = host_of[s];
            if (h_sp < 0) continue;
            for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
                uint32_t L = static_cast<uint32_t>(genomes[s].contigs[c].seq_len());
                if (L < 260u || L > 95000u) continue;
                uint64_t cov = covered_bp(exact_cov[s][c], 0u, L);
                if (cov * 100ull >= static_cast<uint64_t>(L) * 42ull) continue;
                loc.push_back({h_sp, ShortCand{static_cast<int>(s), static_cast<int>(c), L}});
            }
        }
        #pragma omp critical(short_cand_collect_v3)
        {
            for (const auto& kv : loc) cands_by_host[kv.first].push_back(kv.second);
        }
    }
    if (cands_by_host.empty()) return rescued_rooms;

    // Lossless 32-bit Codon-Wobble (`28 exact + 4 R/Y = 32 bits`) + CNE (`24 exact + 8 R/Y = 32 bits`) encoders!
    auto enc_wob21_32 = [](const uint8_t* p, uint32_t& out_k) noexcept -> bool {
        uint32_t ex = 0, ry = 0;
        for (int c = 0; c < 7; ++c) {
            uint8_t b0 = p[3 * c], b1 = p[3 * c + 1], b2 = p[3 * c + 2];
            if ((b0 | b1 | b2) >= 4u) return false;
            ex = (ex << 4) | (static_cast<uint32_t>(b0) << 2) | static_cast<uint32_t>(b1);
            if ((c & 1) == 0) ry = (ry << 1) | static_cast<uint32_t>(b2 & 1u);
        }
        out_k = (ex << 4) | ry;
        return true;
    };
    auto enc_cne22_32 = [](const uint8_t* p, uint32_t& out_k) noexcept -> bool {
        static constexpr int EX12[12] = {0, 1, 3, 4, 7, 8, 13, 14, 17, 18, 20, 21};
        static constexpr int RY8[8]   = {2, 5, 6, 10, 11, 15, 16, 19};
        uint32_t ex = 0, ry = 0;
        for (int i = 0; i < 12; ++i) {
            uint8_t b = p[EX12[i]];
            if (b >= 4u) return false;
            ex = (ex << 2) | static_cast<uint32_t>(b);
        }
        for (int i = 0; i < 8; ++i) {
            uint8_t b = p[RY8[i]];
            if (b >= 4u) return false;
            ry = (ry << 1) | static_cast<uint32_t>(b & 1u);
        }
        out_k = (ex << 8) | ry;
        return true;
    };
    auto is_tandem = [](const uint8_t* p) noexcept -> bool {
        return (p[0] == p[2] && p[1] == p[3] && p[2] == p[4] && p[3] == p[5]) ||
               (p[0] == p[3] && p[1] == p[4] && p[2] == p[5] && p[3] == p[6]);
    };
    auto bucket_of_k33 = [](uint64_t k33) noexcept -> size_t {
        uint64_t h = (k33 ^ (k33 >> 17)) * 0x9e3779b97f4a7c15ULL;
        return static_cast<size_t>(h >> 56);
    };

    std::vector<ShortCand> fallback_backbone_cands;
    std::vector<ShortCand> fallback_alt_cands;
    auto run_host_placement = [&](int host_sp, std::vector<ShortCand>& cands, int fallback_stage) {
        if (cands.empty()) return;
        std::sort(cands.begin(), cands.end(), [](const ShortCand& a, const ShortCand& b) {
            return (a.sp != b.sp) ? (a.sp < b.sp) : (a.ctg < b.ctg);
        });

        const auto& hg = genomes[static_cast<size_t>(host_sp)];
        const size_t n_hctgs = hg.contigs.size();
        std::vector<uint32_t> h_ctg_off(n_hctgs + 1u, 0u);
        for (size_t hc = 0; hc < n_hctgs; ++hc) {
            uint64_t nxt = static_cast<uint64_t>(h_ctg_off[hc]) + hg.contigs[hc].seq_len();
            h_ctg_off[hc + 1u] = static_cast<uint32_t>(std::min<uint64_t>(nxt, (1ull << 31) - 1ull));
        }

        struct HWin { uint32_t ctg, s, e; };
        std::vector<HWin> hwins;
        for (uint32_t hc = 0; hc < static_cast<uint32_t>(n_hctgs); ++hc) {
            uint32_t clen = static_cast<uint32_t>(hg.contigs[hc].seq_len());
            if (static_cast<uint64_t>(h_ctg_off[hc]) + clen >= (1ull << 31)) break;
            for (uint32_t s = 0; s < clen; s += 2048u) {
                hwins.push_back(HWin{hc, s, std::min(clen, s + 2048u)});
            }
        }
        if (hwins.empty()) return;

        constexpr size_t N_BK = 256;
        int n_thr = std::max(1, omp_get_max_threads());
        std::vector<std::vector<std::vector<uint64_t>>> tls_bk(
            static_cast<size_t>(n_thr), std::vector<std::vector<uint64_t>>(N_BK)
        );

        #pragma omp parallel num_threads(n_thr)
        {
            int tid = omp_get_thread_num();
            auto& loc_bk = tls_bk[static_cast<size_t>(tid)];
            std::vector<uint8_t> wseq;
            #pragma omp for schedule(dynamic, 32)
            for (size_t wi = 0; wi < hwins.size(); ++wi) {
                uint32_t hc = hwins[wi].ctg;
                uint32_t clen = static_cast<uint32_t>(hg.contigs[hc].seq_len());
                uint32_t s = hwins[wi].s;
                uint32_t e_ext = std::min(clen, hwins[wi].e + 24u);
                if (e_ext <= s + 21u) continue;
                hg.contigs[hc].unpack_oriented_seq('+', s, e_ext, wseq, 16u);
                uint32_t lim = hwins[wi].e - s;
                uint32_t base_g = h_ctg_off[hc] + s;
                for (uint32_t lp = 0; lp < lim && s + lp + 21u <= clen; ++lp) {
                    const uint8_t* ptr = wseq.data() + lp;
                    if (is_tandem(ptr)) continue;
                    uint32_t kw = 0;
                    if (enc_wob21_32(ptr, kw) && (((kw ^ (kw >> 17)) & 1u) == 0u)) {
                        uint64_t k33 = static_cast<uint64_t>(kw);
                        loc_bk[bucket_of_k33(k33)].push_back((k33 << 31) | static_cast<uint64_t>(base_g + lp));
                    }
                    if (s + lp + 22u <= clen) {
                        uint32_t kr = 0;
                        if (enc_cne22_32(ptr, kr) && (((kr * 2654435761u) >> 30) == 0u)) {
                            uint64_t k33 = (1ull << 32) | static_cast<uint64_t>(kr);
                            loc_bk[bucket_of_k33(k33)].push_back((k33 << 31) | static_cast<uint64_t>(base_g + lp));
                        }
                    }
                }
            }
        }

        std::vector<std::vector<uint64_t>> host_buckets(N_BK);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t bk = 0; bk < N_BK; ++bk) {
            size_t tot = 0;
            for (int t = 0; t < n_thr; ++t) tot += tls_bk[static_cast<size_t>(t)][bk].size();
            if (tot == 0) continue;
            std::vector<uint64_t> raw;
            raw.reserve(tot);
            for (int t = 0; t < n_thr; ++t) {
                auto& src = tls_bk[static_cast<size_t>(t)][bk];
                raw.insert(raw.end(), src.begin(), src.end());
                std::vector<uint64_t>().swap(src);
            }
            std::sort(raw.begin(), raw.end());
            auto& dst = host_buckets[bk];
            dst.reserve(raw.size());
            size_t i = 0;
            while (i < raw.size()) {
                uint64_t k33 = raw[i] >> 31;
                size_t j = i + 1u;
                while (j < raw.size() && (raw[j] >> 31) == k33) ++j;
                if (j - i <= 2u) {
                    for (size_t m = i; m < j; ++m) dst.push_back(raw[m]);
                }
                i = j;
            }
        }
        std::vector<std::vector<std::vector<uint64_t>>>().swap(tls_bk);

        auto decode_gpos = [&](uint32_t gpos) -> std::pair<uint32_t, uint32_t> {
            auto it = std::upper_bound(h_ctg_off.begin(), h_ctg_off.end(), gpos);
            size_t hc = (it == h_ctg_off.begin()) ? 0u : static_cast<size_t>((it - h_ctg_off.begin()) - 1);
            if (hc >= n_hctgs) hc = n_hctgs - 1u;
            return {static_cast<uint32_t>(hc), gpos - h_ctg_off[hc]};
        };

        struct VoteHit { uint32_t h_ctg; uint8_t minus; int32_t dbin; uint32_t h_pos, q_pos; };
        struct VoteCluster {
            uint32_t h_ctg = 0; uint8_t minus = 0; int32_t dbin = 0;
            uint32_t min_h = 0, max_h = 0, min_q = 0, max_q = 0, last_q = 0;
            int loci = 0, raw_hits = 0;
        };
        struct Placement {
            int cand_sp, cand_ctg;
            uint32_t cand_len;
            int h_ctg;
            uint32_t aln_s, aln_e;
            char strand;
        };
        std::vector<Placement> placements(cands.size(), Placement{-1, -1, 0, -1, 0, 0, '+'});

        #pragma omp parallel
        {
            std::vector<VoteHit> votes;
            std::vector<VoteCluster> clusters;
            std::vector<uint8_t> q_seq;

            auto query_k33 = [&](uint64_t k33, uint8_t minus, uint32_t qp) {
                const auto& bvec = host_buckets[bucket_of_k33(k33)];
                if (bvec.empty()) return;
                uint64_t lo_val = k33 << 31;
                auto it = std::lower_bound(bvec.begin(), bvec.end(), lo_val);
                for (; it != bvec.end() && (*it >> 31) == k33; ++it) {
                    auto [hc, hp] = decode_gpos(static_cast<uint32_t>(*it & 0x7FFFFFFFull));
                    int32_t db = (static_cast<int32_t>(hp) - static_cast<int32_t>(qp)) >> 11;
                    votes.push_back(VoteHit{hc, minus, db, hp, qp});
                }
            };

            #pragma omp for schedule(dynamic, 8)
            for (size_t idx = 0; idx < cands.size(); ++idx) {
                const auto& cd = cands[idx];
                const auto& ctg = genomes[static_cast<size_t>(cd.sp)].contigs[static_cast<size_t>(cd.ctg)];
                uint32_t L = cd.len;
                votes.clear();

                for (uint8_t minus = 0; minus < 2u; ++minus) {
                    ctg.unpack_oriented_seq(minus == 0u ? '+' : '-', 0u, L, q_seq, 16u);
                    const uint8_t* sq = q_seq.data();
                    for (uint32_t qp = 0; qp + 21u <= L; ++qp) {
                        if (is_tandem(sq + qp)) continue;
                        uint32_t kw = 0;
                        if (enc_wob21_32(sq + qp, kw) && (((kw ^ (kw >> 17)) & 1u) == 0u)) {
                            query_k33(static_cast<uint64_t>(kw), minus, qp);
                        }
                        if (qp + 22u <= L) {
                            uint32_t kr = 0;
                            if (enc_cne22_32(sq + qp, kr) && (((kr * 2654435761u) >> 30) == 0u)) {
                                query_k33((1ull << 32) | static_cast<uint64_t>(kr), minus, qp);
                            }
                        }
                    }
                }
                if (votes.size() < 2u) continue;

                std::sort(votes.begin(), votes.end(), [](const VoteHit& a, const VoteHit& b) {
                    if (a.h_ctg != b.h_ctg) return a.h_ctg < b.h_ctg;
                    if (a.minus != b.minus) return a.minus < b.minus;
                    if (a.dbin != b.dbin) return a.dbin < b.dbin;
                    return a.q_pos < b.q_pos;
                });

                clusters.clear();
                for (const auto& vt : votes) {
                    if (!clusters.empty()) {
                        auto& bk = clusters.back();
                        if (bk.h_ctg == vt.h_ctg && bk.minus == vt.minus &&
                            std::abs(vt.dbin - bk.dbin) <= 3 &&
                            vt.h_pos <= bk.max_h + 45000u && bk.min_h <= vt.h_pos + 45000u) {
                            ++bk.raw_hits;
                            if (vt.q_pos >= bk.last_q + 15u || vt.q_pos + 15u <= bk.last_q) {
                                ++bk.loci;
                                bk.last_q = vt.q_pos;
                            }
                            bk.min_h = std::min(bk.min_h, vt.h_pos); bk.max_h = std::max(bk.max_h, vt.h_pos);
                            bk.min_q = std::min(bk.min_q, vt.q_pos); bk.max_q = std::max(bk.max_q, vt.q_pos);
                            continue;
                        }
                    }
                    clusters.push_back(VoteCluster{vt.h_ctg, vt.minus, vt.dbin, vt.h_pos, vt.h_pos, vt.q_pos, vt.q_pos, vt.q_pos, 1, 1});
                }

                std::sort(clusters.begin(), clusters.end(), [](const VoteCluster& a, const VoteCluster& b) {
                    return (a.loci * 4 + a.raw_hits) > (b.loci * 4 + b.raw_hits);
                });
                const auto& best = clusters[0];
                if (best.loci < 2 && !(L <= 8000u && best.raw_hits >= 2)) continue;
                if (best.loci == 2 && best.raw_hits < 3 && L > 14000u) continue;

                int sec_hits = 0, sec_loci = 0;
                for (size_t ci = 1; ci < clusters.size(); ++ci) {
                    if (clusters[ci].h_ctg != best.h_ctg ||
                        clusters[ci].min_h > best.max_h + 120000u ||
                        best.min_h > clusters[ci].max_h + 120000u) {
                        sec_hits = clusters[ci].raw_hits;
                        sec_loci = clusters[ci].loci;
                        break;
                    }
                }
                if (best.raw_hits * 10 < sec_hits * 17 || best.raw_hits < sec_hits + 2) continue;
                if (sec_loci > 0 && best.loci * 10 < sec_loci * 15) continue;

                uint32_t hub_clen = static_cast<uint32_t>(hg.contigs[best.h_ctg].seq_len());
                uint32_t est_s = (best.min_h > best.min_q) ? (best.min_h - best.min_q) : 0u;
                uint32_t est_e = std::min(hub_clen, est_s + L);
                uint32_t aln_s = std::min(est_s, best.min_h);
                aln_s = (aln_s > 2500u) ? (aln_s - 2500u) : 0u;
                uint32_t aln_e = std::min(hub_clen, std::max(est_e, best.max_h) + 2500u);
                if (aln_e <= aln_s + 60u) continue;

                placements[idx] = Placement{
                    cd.sp, cd.ctg, L, static_cast<int>(best.h_ctg), aln_s, aln_e, (best.minus == 0u) ? '+' : '-'
                };
            }
        }

        // Convert valid placements into multi-species `SyntenyRoomV3`s (+ 1-hop backbone relays)!
        std::vector<const DirectedSyntenyChain*> q0, q1;
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            const auto& pl = placements[idx];
            if (pl.cand_sp < 0) {
                if (fallback_stage == 0) {
                    if (host_sp != top_backbone_sp && cands[idx].sp != top_backbone_sp) {
                        fallback_backbone_cands.push_back(cands[idx]);
                    } else if (top_alt_backbone_sp >= 0 && host_sp != top_alt_backbone_sp && cands[idx].sp != top_alt_backbone_sp) {
                        fallback_alt_cands.push_back(cands[idx]);
                    }
                } else if (fallback_stage == 1 && top_alt_backbone_sp >= 0 &&
                           host_sp != top_alt_backbone_sp && cands[idx].sp != top_alt_backbone_sp) {
                    fallback_alt_cands.push_back(cands[idx]);
                }
                continue;
            }
            SyntenyRoomV3 rm;
            rm.room_id = io_next_room_id++;
            rm.corridor_id = 0xFFFFFFFFu;
            rm.frame_sp = pl.cand_sp;
            rm.frame_ctg = pl.cand_ctg;
            rm.frame_clip_s = 0u;
            rm.frame_clip_e = pl.cand_len;
            rm.intervals.push_back(SpeciesInterval{pl.cand_sp, pl.cand_ctg, 0u, pl.cand_len, '+'});
            rm.intervals.push_back(SpeciesInterval{host_sp, pl.h_ctg, pl.aln_s, pl.aln_e, pl.strand});

            for (size_t v = 0; v < N; ++v) {
                if (static_cast<int>(v) == host_sp || static_cast<int>(v) == pl.cand_sp) continue;
                bool got_v = false;
                maps.query_overlapping(static_cast<size_t>(host_sp), v, pl.h_ctg, pl.aln_s, pl.aln_e, q0);
                for (const auto* ch : q0) {
                    auto [vs, ve] = ch->project_slice(pl.aln_s, pl.aln_e, 800u);
                    if (ve > vs + 50u && ve - vs <= 64000u) {
                        char rel_st = (pl.strand == ch->strand) ? '+' : '-';
                        rm.intervals.push_back(SpeciesInterval{static_cast<int>(v), ch->dst_ctg, vs, ve, rel_st});
                        got_v = true;
                        break;
                    }
                }
                for (int rel_bb : {top_backbone_sp, top_alt_backbone_sp}) {
                    if (got_v || rel_bb < 0 || host_sp == rel_bb || static_cast<int>(v) == rel_bb) continue;
                    maps.query_overlapping(static_cast<size_t>(host_sp), static_cast<size_t>(rel_bb), pl.h_ctg, pl.aln_s, pl.aln_e, q0);
                    for (const auto* ch1 : q0) {
                        auto [bs, be] = ch1->project_slice(pl.aln_s, pl.aln_e, 300u);
                        if (be <= bs + 50u || be - bs > 48000u) continue;
                        char st_b = (pl.strand == ch1->strand) ? '+' : '-';
                        maps.query_overlapping(static_cast<size_t>(rel_bb), v, ch1->dst_ctg, bs, be, q1);
                        for (const auto* ch2 : q1) {
                            auto [vs, ve] = ch2->project_slice(bs, be, 800u);
                            if (ve > vs + 50u && ve - vs <= 64000u) {
                                char rel_st = (st_b == ch2->strand) ? '+' : '-';
                                rm.intervals.push_back(SpeciesInterval{static_cast<int>(v), ch2->dst_ctg, vs, ve, rel_st});
                                got_v = true;
                                break;
                            }
                        }
                        if (got_v) break;
                    }
                }
            }
            rescued_rooms.push_back(std::move(rm));
        }
    };

    for (auto& [host_sp, cands] : cands_by_host) {
        if (host_sp != top_backbone_sp) {
            run_host_placement(host_sp, cands, 0);
        }
    }
    auto it_tb = cands_by_host.find(top_backbone_sp);
    if (it_tb != cands_by_host.end()) {
        for (const auto& fc : fallback_backbone_cands) it_tb->second.push_back(fc);
        run_host_placement(top_backbone_sp, it_tb->second, 1);
    } else if (!fallback_backbone_cands.empty()) {
        run_host_placement(top_backbone_sp, fallback_backbone_cands, 1);
    }
    if (top_alt_backbone_sp >= 0 && !fallback_alt_cands.empty()) {
        run_host_placement(top_alt_backbone_sp, fallback_alt_cands, 2);
    }
    return rescued_rooms;
}

// ============================================================================
// NeoWGA v3.1 Phase C — Paralog-Guarded Unaligned Ortholog Hole Rescue:
//   - Elects up to 2 intrinsic hosts per species `s`: (1) closest evolutionary
//     sister/medoid `h1` (`d < 0.13`, e.g. `ficAlb2` for `taeGut2`/`geoFor1`,
//     `falChe1` <-> `falPer1`) and (2) `top_backbone_sp`.
//   - Scans unaligned holes `[g_lo, g_hi)` on ALL scaffolds of `s` (including
//     >= 95 kb chromosomes skipped by Phase B!) and triggers a multi-species room
//     ONLY when:
//       (a) `maps` has a single-copy syntenic chain `s -> h` projecting `[g_lo, g_hi)` to `[cs, ce)`,
//       (b) `exact_cov[h]` shows OTHER species already aligned a conserved locus at `[cs, ce)`, AND
//       (c) `pair_host_cov[s -> h]` proves `h` at `[cs, ce)` is not already aligned to `s`!
// ============================================================================
inline std::vector<std::array<int, 2>> elect_ortholog_hole_hosts_v31(
    const std::vector<Genome>& genomes,
    const DivergenceModel& div_mat
) {
    const size_t N = genomes.size();
    std::vector<std::array<int, 2>> hosts(N, {-1, -1});
    if (N < 2u) return hosts;

    int top_bb = 0;
    for (size_t h = 1; h < N; ++h) {
        double q0 = genomes[static_cast<size_t>(top_bb)].qc.quality_weight;
        double q1 = genomes[h].qc.quality_weight;
        if (q1 > q0 || (q1 == q0 && genomes[h].qc.contig_n50 > genomes[static_cast<size_t>(top_bb)].qc.contig_n50)) {
            top_bb = static_cast<int>(h);
        }
    }

    for (size_t s = 0; s < N; ++s) {
        int best_sis = -1;
        double best_sc = 1e9;
        for (size_t h = 0; h < N; ++h) {
            if (h == s) continue;
            double d = div_mat(s, h);
            if (d >= 0.13) continue;
            if (genomes[h].qc.quality_weight + 0.05 < genomes[s].qc.quality_weight && d > 0.055) continue;
            double sc = d - 0.022 * genomes[h].qc.quality_weight;
            if (sc < best_sc) { best_sc = sc; best_sis = static_cast<int>(h); }
        }
        if (best_sis >= 0) {
            hosts[s][0] = best_sis;
            if (top_bb != static_cast<int>(s) && top_bb != best_sis) hosts[s][1] = top_bb;
        } else if (top_bb != static_cast<int>(s)) {
            hosts[s][0] = top_bb;
        } else {
            double bd = 1e9;
            for (size_t h = 0; h < N; ++h) {
                if (h == s) continue;
                double d = div_mat(s, h) - 0.02 * genomes[h].qc.quality_weight;
                if (d < bd) { bd = d; hosts[s][0] = static_cast<int>(h); }
            }
        }
    }
    return hosts;
}

inline std::vector<SyntenyRoomV3> build_unaligned_ortholog_hole_rooms_v31(
    const std::vector<Genome>& genomes,
    const SparseSyntenyGraph& maps,
    const std::vector<std::array<int, 2>>& hosts_of,
    const std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& exact_cov,
    const std::vector<std::array<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>, 2>>& pair_host_cov,
    uint32_t& io_next_room_id
) {
    const size_t N = genomes.size();
    std::vector<SyntenyRoomV3> out_rooms;
    if (N < 2u) return out_rooms;

    auto cov_bp_in = [](const std::vector<std::pair<uint32_t, uint32_t>>& ivs, uint32_t s, uint32_t e) noexcept -> uint64_t {
        if (e <= s || ivs.empty()) return 0ull;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        for (; it != ivs.end() && it->first < e; ++it) {
            uint32_t os = std::max(s, it->first), oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
        }
        return cov;
    };

    std::vector<std::vector<SyntenyRoomV3>> per_sp_rooms(N);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        if (hosts_of[s][0] < 0 && hosts_of[s][1] < 0) continue;
        auto& dst = per_sp_rooms[s];
        std::vector<const DirectedSyntenyChain*> q0, q1;

        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            const auto& ctg = genomes[s].contigs[c];
            const uint32_t clen = static_cast<uint32_t>(ctg.seq_len());
            if (clen < 260u) continue;
            const auto& civ = exact_cov[s][c];

            std::vector<std::pair<uint32_t, uint32_t>> raw_gaps;
            uint32_t cur = 0;
            for (const auto& [is, ie] : civ) {
                if (ie <= cur) continue;
                if (is > cur + 4500u) raw_gaps.push_back({cur, is});
                cur = std::max(cur, ie);
            }
            if (clen > cur + 4500u) raw_gaps.push_back({cur, clen});
            if (raw_gaps.empty()) continue;

            for (const auto& [rg_s, rg_e] : raw_gaps) {
                constexpr uint32_t MAX_HOLE_W = 12288u;
                for (uint32_t g_lo = rg_s; g_lo < rg_e; g_lo += MAX_HOLE_W) {
                    uint32_t g_hi = std::min(rg_e, g_lo + MAX_HOLE_W);
                    if (g_hi <= g_lo + 900u) continue;

                    // Fast non-'N' base count check (`skip assembly N-gaps!`)
                    uint32_t non_n = 0;
                    for (uint32_t p = g_lo; p < g_hi; p += 4u) {
                        if (ctg.base_fwd(p) < 4u) non_n += 4u;
                    }
                    if (non_n < 600u) continue;

                    SyntenyRoomV3 rm;
                    rm.corridor_id = 0xFFFFFFFFu;
                    rm.frame_sp = static_cast<int>(s);
                    rm.frame_ctg = static_cast<int>(c);
                    rm.frame_clip_s = g_lo;
                    rm.frame_clip_e = g_hi;
                    uint32_t f_sa = (g_lo > 240u) ? (g_lo - 240u) : 0u;
                    uint32_t f_ea = std::min(clen, g_hi + 240u);
                    rm.intervals.push_back(SpeciesInterval{static_cast<int>(s), static_cast<int>(c), f_sa, f_ea, '+'});

                    int primary_h_sp = -1, primary_h_ctg = -1;
                    uint32_t primary_vs = 0, primary_ve = 0;
                    char primary_st = '+';

                    for (int h_slot = 0; h_slot < 2; ++h_slot) {
                        int h_sp = hosts_of[s][static_cast<size_t>(h_slot)];
                        if (h_sp < 0) continue;
                        maps.query_overlapping(s, static_cast<size_t>(h_sp), static_cast<int>(c), g_lo, g_hi, q0);
                        if (q0.empty()) continue;
                        const DirectedSyntenyChain* best_ch = q0[0];
                        for (size_t qi = 1; qi < q0.size(); ++qi) {
                            if (q0[qi]->weight > best_ch->weight) best_ch = q0[qi];
                        }
                        uint32_t us = std::max(g_lo, best_ch->env_src_s);
                        uint32_t ue = std::min(g_hi, best_ch->env_src_e);
                        if (ue <= us + 300u) continue;

                        auto [cs, ce] = best_ch->project_slice(g_lo, g_hi, 0u);
                        auto [vs, ve] = best_ch->project_slice(g_lo, g_hi, 800u);
                        if (ce <= cs + 300u || ve <= vs + 350u || ve - vs > 32000u) continue;

                        uint32_t c_span = ce - cs;
                        uint64_t h_any_cov = cov_bp_in(exact_cov[static_cast<size_t>(h_sp)][best_ch->dst_ctg], cs, ce);
                        uint64_t req_any = std::min<uint64_t>(240ull, (static_cast<uint64_t>(c_span) * 18ull) / 100ull);
                        if (h_any_cov < std::max<uint64_t>(80ull, req_any)) continue;

                        uint64_t h_pair_cov = cov_bp_in(
                            pair_host_cov[s][static_cast<size_t>(h_slot)][best_ch->dst_ctg], cs, ce
                        );
                        if (h_pair_cov * 100ull >= static_cast<uint64_t>(c_span) * 12ull) continue;

                        rm.intervals.push_back(SpeciesInterval{h_sp, best_ch->dst_ctg, vs, ve, best_ch->strand});
                        if (primary_h_sp < 0) {
                            primary_h_sp = h_sp;
                            primary_h_ctg = best_ch->dst_ctg;
                            primary_vs = cs;
                            primary_ve = ce;
                            primary_st = best_ch->strand;
                        }
                    }

                    if (rm.intervals.size() >= 2u && primary_h_sp >= 0) {
                        for (size_t v = 0; v < N; ++v) {
                            if (v == s) continue;
                            bool already = false;
                            for (const auto& ex : rm.intervals) if (ex.sp == static_cast<int>(v)) { already = true; break; }
                            if (already) continue;
                            maps.query_overlapping(static_cast<size_t>(primary_h_sp), v, primary_h_ctg, primary_vs, primary_ve, q1);
                            for (const auto* ch : q1) {
                                auto [vs, ve] = ch->project_slice(primary_vs, primary_ve, 600u);
                                if (ve > vs + 60u && ve - vs <= 22000u) {
                                    char rel_st = (primary_st == ch->strand) ? '+' : '-';
                                    rm.intervals.push_back(SpeciesInterval{static_cast<int>(v), ch->dst_ctg, vs, ve, rel_st});
                                    break;
                                }
                            }
                        }
                        dst.push_back(std::move(rm));
                    }
                }
            }
        }
    }

    size_t tot = 0;
    for (const auto& v : per_sp_rooms) tot += v.size();
    out_rooms.reserve(tot);
    for (auto& v : per_sp_rooms) {
        for (auto& r : v) {
            r.room_id = io_next_room_id++;
            out_rooms.push_back(std::move(r));
        }
        std::vector<SyntenyRoomV3>().swap(v);
    }
    return out_rooms;
}

} // namespace avian
