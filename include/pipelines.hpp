#pragma once

#include "align_engines.hpp"
#include "landmarks_synteny.hpp"
#include "seq_store.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <unordered_map>
#include <vector>

namespace avian {

struct PipelineStats {
    std::string mode;
    double wall_sec = 0.0;
    double landmark_sec = 0.0;
    double align_sec = 0.0;
    double graph_sec = 0.0;
    size_t direct_pairs_computed = 0;
    size_t close_pairs_computed = 0;
    size_t distant_pairs_computed = 0;
    size_t total_segments = 0;
    size_t tracepoint_bytes = 0;
    size_t est_paf_bytes = 0;
};

inline void deduplicate_pair_segments(std::vector<AlignSegment>& segs) {
    if (segs.size() <= 1) return;
    // O(M log M) sweep-line deduplication grouped by (sp_a, ctg_a, sp_b, ctg_b, strand, start_a)
    std::sort(segs.begin(), segs.end(), [](const AlignSegment& x, const AlignSegment& y) {
        if (x.sp_a != y.sp_a) return x.sp_a < y.sp_a;
        if (x.ctg_a != y.ctg_a) return x.ctg_a < y.ctg_a;
        if (x.sp_b != y.sp_b) return x.sp_b < y.sp_b;
        if (x.ctg_b != y.ctg_b) return x.ctg_b < y.ctg_b;
        if (x.strand != y.strand) return x.strand < y.strand;
        if (x.start_a != y.start_a) return x.start_a < y.start_a;
        return x.score > y.score;
    });

    auto is_covered_by = [](const AlignSegment& s, const AlignSegment& k) -> bool {
        uint32_t ov_a_s = std::max(k.start_a, s.start_a);
        uint32_t ov_a_e = std::min(k.end_a, s.end_a);
        if (ov_a_e <= ov_a_s) return false;
        uint32_t ov_b_s = std::max(k.start_b, s.start_b);
        uint32_t ov_b_e = std::min(k.end_b, s.end_b);
        if (ov_b_e <= ov_b_s) return false;
        double fa = static_cast<double>(ov_a_e - ov_a_s) / std::max<uint32_t>(1u, s.end_a - s.start_a);
        double fb = static_cast<double>(ov_b_e - ov_b_s) / std::max<uint32_t>(1u, s.end_b - s.start_b);
        return (fa > 0.78 && fb > 0.78);
    };

    std::vector<AlignSegment> kept;
    kept.reserve(segs.size());
    size_t n = segs.size();
    size_t lo = 0;
    std::vector<size_t> active;
    while (lo < n) {
        size_t hi = lo + 1;
        while (hi < n &&
               segs[hi].sp_a == segs[lo].sp_a &&
               segs[hi].ctg_a == segs[lo].ctg_a &&
               segs[hi].sp_b == segs[lo].sp_b &&
               segs[hi].ctg_b == segs[lo].ctg_b &&
               segs[hi].strand == segs[lo].strand) {
            ++hi;
        }
        active.clear();
        for (size_t i = lo; i < hi; ++i) {
            const auto& s = segs[i];
            size_t w = 0;
            bool redundant = false;
            for (size_t r = 0; r < active.size(); ++r) {
                size_t k_idx = active[r];
                if (kept[k_idx].end_a > s.start_a) {
                    active[w++] = k_idx;
                    if (!redundant && kept[k_idx].score >= s.score && is_covered_by(s, kept[k_idx])) {
                        redundant = true;
                    }
                }
            }
            active.resize(w);
            if (!redundant) {
                for (size_t f = i + 1; f < hi && segs[f].start_a < s.end_a; ++f) {
                    if (segs[f].score > s.score && is_covered_by(s, segs[f])) {
                        redundant = true;
                        break;
                    }
                }
            }
            if (!redundant) {
                active.push_back(kept.size());
                kept.push_back(std::move(segs[i]));
            }
        }
        lo = hi;
    }
    segs = std::move(kept);
}

struct PackedSlice {
    uint32_t virt_start;
    uint32_t virt_end;
    int orig_ctg;
    uint32_t orig_start;
};

inline Genome build_unmatched_pack(
    const Genome& g,
    const std::vector<std::vector<std::pair<uint32_t, uint32_t>>>& box_cov,
    std::vector<PackedSlice>& out_slices
) {
    Genome vg;
    vg.id = g.id;
    vg.name = g.name + "_pack";
    Contig vc;
    vc.name = "pack";
    size_t gc_cnt = 0, val_cnt = 0;

    auto append_interval = [&](int ctg_id, uint32_t s, uint32_t e) {
        if (e <= s + 100) return;
        const auto& src = g.contigs[ctg_id];
        uint32_t vs = static_cast<uint32_t>(vc.seq2b.size());
        vc.seq2b.insert(vc.seq2b.end(), src.seq2b.begin() + s, src.seq2b.begin() + e);
        vc.softmask.insert(vc.softmask.end(), src.softmask.begin() + s, src.softmask.begin() + e);
        for (uint32_t i = s; i < e; ++i) {
            uint8_t b = src.seq2b[i];
            if (b < 4) { ++val_cnt; if (b == 1 || b == 2) ++gc_cnt; }
        }
        uint32_t ve = static_cast<uint32_t>(vc.seq2b.size());
        out_slices.push_back({vs, ve, ctg_id, s});
        vc.seq2b.insert(vc.seq2b.end(), 32, 4);
        vc.softmask.insert(vc.softmask.end(), 32, 1);
    };

    for (size_t c = 0; c < g.contigs.size(); ++c) {
        uint32_t clen = static_cast<uint32_t>(g.contigs[c].seq2b.size());
        auto ivs = box_cov[c];
        std::sort(ivs.begin(), ivs.end());
        uint32_t cur = 0;
        for (const auto& [bs, be] : ivs) {
            if (bs > cur + 120) {
                uint32_t s_pad = (cur > 120) ? (cur - 120) : cur;
                uint32_t e_pad = std::min(clen, bs + 120);
                append_interval(static_cast<int>(c), s_pad, e_pad);
            }
            cur = std::max(cur, be);
        }
        if (clen > cur + 120) {
            uint32_t s_pad = (cur > 120) ? (cur - 120) : cur;
            append_interval(static_cast<int>(c), s_pad, clen);
        }
    }

    size_t n = vc.seq2b.size();
    vc.rc_seq2b.resize(n);
    vc.rc_mask.resize(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = vc.seq2b[n - 1 - i];
        vc.rc_seq2b[i] = (b < 4) ? (3 - b) : 4;
        vc.rc_mask[i] = vc.softmask[n - 1 - i];
    }
    vc.gc_frac = val_cnt > 0 ? static_cast<double>(gc_cnt) / static_cast<double>(val_cnt) : 0.44;
    vg.total_bp = n;
    vg.contigs.push_back(std::move(vc));
    return vg;
}

inline bool unpack_coord(const std::vector<PackedSlice>& slices, uint32_t v_s, uint32_t v_e, int& ctg_out, uint32_t& s_out, uint32_t& e_out) {
    auto it = std::upper_bound(slices.begin(), slices.end(), v_s, [](uint32_t val, const PackedSlice& sl) {
        return val < sl.virt_start;
    });
    if (it == slices.begin()) return false;
    --it;
    if (v_s < it->virt_start || v_e > it->virt_end) return false;
    ctg_out = it->orig_ctg;
    s_out = it->orig_start + (v_s - it->virt_start);
    e_out = it->orig_start + (v_e - it->virt_start);
    return true;
}

inline std::vector<AlignSegment> align_species_pair(
    const Genome& ga, const GenomeLandmarkMap& ma,
    const Genome& gb, const GenomeLandmarkMap& mb,
    double est_div,
    DistantStrategy strat
) {
    std::vector<AlignSegment> segs;
    bool is_close = (est_div < 0.135);
    int32_t box_min_score = is_close ? 1600 : 1950;
    int32_t rescue_min_score = is_close ? 2700 : 3800;

    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov_a(ga.contigs.size());
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cov_b(gb.contigs.size());

    auto boxes = build_pairwise_synteny_boxes(ga, ma, gb, mb);
    for (const auto& bx : boxes) {
        if (!bx.is_boundary_or_inversion) {
            uint32_t in_sa = std::min(bx.end_a, bx.start_a + 400);
            uint32_t in_ea = (bx.end_a > 400) ? (bx.end_a - 400) : bx.end_a;
            uint32_t in_sb = std::min(bx.end_b, bx.start_b + 400);
            uint32_t in_eb = (bx.end_b > 400) ? (bx.end_b - 400) : bx.end_b;
            if (in_ea > in_sa) cov_a[bx.ctg_a].push_back({in_sa, in_ea});
            if (in_eb > in_sb) cov_b[bx.ctg_b].push_back({in_sb, in_eb});
        }
        char opp = (bx.expected_strand == '+') ? '-' : '+';
        if (is_close) {
            align_window_close(ga, bx.ctg_a, bx.start_a, bx.end_a, gb, bx.ctg_b, bx.start_b, bx.end_b, bx.expected_strand, box_min_score, 0, false, segs);
            align_window_close(ga, bx.ctg_a, bx.start_a, bx.end_a, gb, bx.ctg_b, bx.start_b, bx.end_b, opp, box_min_score + 400, 0, false, segs);
        } else {
            align_window_distant(ga, bx.ctg_a, bx.start_a, bx.end_a, gb, bx.ctg_b, bx.start_b, bx.end_b, bx.expected_strand, false, strat, box_min_score, 1, false, segs);
            // Opposite strand inside box checks for intra-box inversions (uses fast seed check without costly full-box direct SW!)
            align_window_distant(ga, bx.ctg_a, bx.start_a, bx.end_a, gb, bx.ctg_b, bx.start_b, bx.end_b, opp, false, DistantStrategy::IDEA1_MULTISEED_GAPPED, box_min_score + 450, 1, false, segs);
        }
    }

    std::vector<PackedSlice> slices_a, slices_b;
    Genome vga = build_unmatched_pack(ga, cov_a, slices_a);
    Genome vgb = build_unmatched_pack(gb, cov_b, slices_b);
    if (!slices_a.empty() && !slices_b.empty()) {
        uint32_t la = static_cast<uint32_t>(vga.contigs[0].seq2b.size());
        uint32_t lb = static_cast<uint32_t>(vgb.contigs[0].seq2b.size());
        std::vector<AlignSegment> r_segs;
        if (is_close) {
            align_window_close(vga, 0, 0, la, vgb, 0, 0, lb, '+', rescue_min_score, 2, true, r_segs);
            align_window_close(vga, 0, 0, la, vgb, 0, 0, lb, '-', rescue_min_score, 2, true, r_segs);
        } else {
            align_window_distant(vga, 0, 0, la, vgb, 0, 0, lb, '+', true, strat, rescue_min_score, 2, true, r_segs);
            align_window_distant(vga, 0, 0, la, vgb, 0, 0, lb, '-', true, strat, rescue_min_score, 2, true, r_segs);
        }
        for (auto& rs : r_segs) {
            int ca_orig = 0, cb_orig = 0;
            uint32_t sa_o = 0, ea_o = 0, sb_o = 0, eb_o = 0;
            if (unpack_coord(slices_a, rs.start_a, rs.end_a, ca_orig, sa_o, ea_o) &&
                unpack_coord(slices_b, rs.start_b, rs.end_b, cb_orig, sb_o, eb_o)) {
                rs.sp_a = ga.id; rs.ctg_a = ca_orig; rs.start_a = sa_o; rs.end_a = ea_o;
                rs.sp_b = gb.id; rs.ctg_b = cb_orig; rs.start_b = sb_o; rs.end_b = eb_o;
                segs.push_back(std::move(rs));
            }
        }
    }

    deduplicate_pair_segments(segs);
    return segs;
}

inline void filter_paralog_noise_unbiased(std::vector<AlignSegment>& pair_segs) {
    if (pair_segs.size() <= 1) return;
    std::sort(pair_segs.begin(), pair_segs.end(), [](const AlignSegment& x, const AlignSegment& y) {
        return x.score > y.score;
    });
    std::vector<AlignSegment> filtered;
    filtered.reserve(pair_segs.size());

    for (const auto& s : pair_segs) {
        int better_a = 0, better_b = 0;
        for (const auto& k : filtered) {
            if (k.ctg_a == s.ctg_a) {
                uint32_t ov = (std::min(k.end_a, s.end_a) > std::max(k.start_a, s.start_a))
                              ? (std::min(k.end_a, s.end_a) - std::max(k.start_a, s.start_a)) : 0;
                if (ov > 0.65 * (s.end_a - s.start_a) && k.score > s.score * 1.40) ++better_a;
            }
            if (k.ctg_b == s.ctg_b) {
                uint32_t ov = (std::min(k.end_b, s.end_b) > std::max(k.start_b, s.start_b))
                              ? (std::min(k.end_b, s.end_b) - std::max(k.start_b, s.start_b)) : 0;
                if (ov > 0.65 * (s.end_b - s.start_b) && k.score > s.score * 1.40) ++better_b;
            }
        }
        if (better_a >= 1 || better_b >= 1) continue;
        filtered.push_back(s);
    }
    pair_segs = std::move(filtered);
}

// ============================================================================
// ROUTE A: Flat Full-Conservation All-to-All (Idea 1 vs Idea 2)
// ============================================================================
inline std::vector<AlignSegment> run_route_a(
    const std::vector<Genome>& genomes,
    const PanAvianLandmarkIndex& lm_idx,
    DistantStrategy strat,
    PipelineStats& stats
) {
    auto t0 = std::chrono::steady_clock::now();
    size_t N = genomes.size();
    std::vector<GenomeLandmarkMap> lmaps(N);
    std::vector<GenomeSketch> sketches(N);

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < N; ++i) {
        lmaps[i] = lm_idx.map_genome(genomes[i]);
        sketches[i] = build_genome_sketch(genomes[i]);
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<std::pair<int, int>> pairs;
    for (size_t i = 0; i < N; ++i)
        for (size_t j = i + 1; j < N; ++j)
            pairs.push_back({static_cast<int>(i), static_cast<int>(j)});

    std::vector<std::vector<AlignSegment>> per_pair(pairs.size());
    size_t close_cnt = 0, dist_cnt = 0;

    #pragma omp parallel for schedule(dynamic) reduction(+:close_cnt, dist_cnt)
    for (size_t p = 0; p < pairs.size(); ++p) {
        int i = pairs[p].first, j = pairs[p].second;
        double d = estimate_divergence(sketches[i], sketches[j]);
        if (d < 0.135) ++close_cnt; else ++dist_cnt;
        auto segs = align_species_pair(genomes[i], lmaps[i], genomes[j], lmaps[j], d, strat);
        filter_paralog_noise_unbiased(segs);
        per_pair[p] = std::move(segs);
    }
    auto t2 = std::chrono::steady_clock::now();

    std::vector<AlignSegment> all_segs;
    for (auto& v : per_pair) {
        for (auto& s : v) {
            stats.tracepoint_bytes += s.compact_bytes();
            stats.est_paf_bytes += s.estimated_paf_cigar_bytes();
            all_segs.push_back(std::move(s));
        }
    }
    auto t3 = std::chrono::steady_clock::now();

    stats.mode = (strat == DistantStrategy::IDEA1_MULTISEED_GAPPED) ? "Route_A_Idea1" : "Route_A_Idea2";
    stats.landmark_sec = std::chrono::duration<double>(t1 - t0).count();
    stats.align_sec = std::chrono::duration<double>(t2 - t1).count();
    stats.graph_sec = std::chrono::duration<double>(t3 - t2).count();
    stats.wall_sec = std::chrono::duration<double>(t3 - t0).count();
    stats.direct_pairs_computed = pairs.size();
    stats.close_pairs_computed = close_cnt;
    stats.distant_pairs_computed = dist_cnt;
    stats.total_segments = all_segs.size();
    return all_segs;
}

struct DirectedTPMap {
    int src_ctg; uint32_t src_s, src_e;
    int dst_ctg; uint32_t dst_s, dst_e;
    char strand;
    std::vector<std::pair<uint32_t, uint32_t>> pts;

    uint32_t map_offset(uint32_t off_src) const {
        if (pts.empty()) return off_src;
        auto it = std::lower_bound(pts.begin(), pts.end(), std::make_pair(off_src, 0u));
        if (it == pts.begin()) return it->second;
        if (it == pts.end()) return pts.back().second;
        auto prev = *(it - 1);
        uint32_t da = std::max<uint32_t>(1u, it->first - prev.first);
        uint32_t db = (it->second >= prev.second) ? (it->second - prev.second) : 0u;
        return prev.second + static_cast<uint32_t>(static_cast<uint64_t>(off_src - prev.first) * db / da);
    }

    std::pair<uint32_t, uint32_t> project_subslice(uint32_t ov_s, uint32_t ov_e) const {
        uint32_t off_lo = (ov_s > src_s) ? (ov_s - src_s) : 0u;
        uint32_t off_hi = (ov_e > src_s) ? (ov_e - src_s) : 0u;
        uint32_t d_lo = map_offset(off_lo);
        uint32_t d_hi = map_offset(off_hi);
        if (d_hi < d_lo) std::swap(d_lo, d_hi);
        uint32_t dst_span = dst_e - dst_s;
        d_lo = std::min(d_lo, dst_span);
        d_hi = std::min(d_hi, dst_span);
        if (strand == '+') return {dst_s + d_lo, dst_s + d_hi};
        else               return {dst_e - d_hi, dst_e - d_lo};
    }
};

inline DirectedTPMap make_directed_map(const AlignSegment& s, bool forward_a_to_b) {
    DirectedTPMap dm;
    if (forward_a_to_b) {
        dm.src_ctg = s.ctg_a; dm.src_s = s.start_a; dm.src_e = s.end_a;
        dm.dst_ctg = s.ctg_b; dm.dst_s = s.start_b; dm.dst_e = s.end_b;
        dm.strand = s.strand;
        uint32_t ca = 0, cb = 0;
        dm.pts.push_back({0, 0});
        for (const auto& tp : s.tracepoints) {
            ca += tp.step_a; cb += tp.step_b;
            dm.pts.push_back({ca, cb});
        }
    } else {
        dm.src_ctg = s.ctg_b; dm.src_s = s.start_b; dm.src_e = s.end_b;
        dm.dst_ctg = s.ctg_a; dm.dst_s = s.start_a; dm.dst_e = s.end_a;
        dm.strand = s.strand;
        if (s.strand == '+') {
            uint32_t ca = 0, cb = 0;
            dm.pts.push_back({0, 0});
            for (const auto& tp : s.tracepoints) {
                ca += tp.step_a; cb += tp.step_b;
                dm.pts.push_back({cb, ca});
            }
        } else {
            uint32_t tot_a = s.end_a - s.start_a;
            uint32_t tot_b = s.end_b - s.start_b;
            std::vector<std::pair<uint32_t, uint32_t>> rev_pts;
            uint32_t ca = 0, cb = 0;
            rev_pts.push_back({tot_b, tot_a});
            for (const auto& tp : s.tracepoints) {
                ca = std::min(tot_a, ca + tp.step_a);
                cb = std::min(tot_b, cb + tp.step_b);
                rev_pts.push_back({tot_b - cb, tot_a - ca});
            }
            std::reverse(rev_pts.begin(), rev_pts.end());
            dm.pts = std::move(rev_pts);
        }
    }
    return dm;
}

// ============================================================================
// NEW UPGRADE 3: In-Place Clade Ancestral Consensus Synthesis!
// Uses aligned sibling genomes within a close clade (<12% div) to vote out recent
// terminal mutations on `rep_sp` without shifting coordinates by a single bp!
// ============================================================================
inline void synthesize_clade_consensus_inplace(
    Genome& pan_genome,
    int rep_sp,
    const std::vector<int>& members,
    const std::vector<Genome>& genomes,
    const std::map<std::pair<int, int>, std::vector<DirectedTPMap>>& intra_proj
) {
    if (members.size() < 2) return;
    size_t primary_ctgs = genomes[rep_sp].contigs.size();

    for (size_t c = 0; c < primary_ctgs; ++c) {
        auto& ctg = pan_genome.contigs[c];
        size_t n = ctg.raw_seq.size();
        // 4 base vote counters per position: flat array [n * 4]
        std::vector<uint8_t> votes(n * 4, 0);
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = ctg.seq2b[i];
            if (b < 4) votes[i * 4 + b] = 1;
        }

        for (int sib : members) {
            if (sib == rep_sp) continue;
            auto it = intra_proj.find({rep_sp, sib});
            if (it == intra_proj.end()) continue;
            for (const auto& dm : it->second) {
                if (dm.src_ctg != static_cast<int>(c)) continue;
                const auto& sib_ctg = genomes[sib].contigs[dm.dst_ctg];
                uint32_t sib_tot = static_cast<uint32_t>(sib_ctg.seq2b.size());

                // Walk in 32-bp windows using local micro-shift [-4..+4] to lock exact ungapped register!
                for (uint32_t pos = dm.src_s; pos + 16 < dm.src_e; pos += 32) {
                    uint32_t w_end = std::min(dm.src_e, pos + 32);
                    uint32_t w_len = w_end - pos;
                    auto [sb_lo, sb_hi] = dm.project_subslice(pos, w_end);
                    const uint8_t* sib_ptr = (dm.strand == '+') ? sib_ctg.seq2b.data() : sib_ctg.rc_seq2b.data();
                    int64_t base_s = (dm.strand == '+') ? static_cast<int64_t>(sb_lo) : static_cast<int64_t>(sib_tot - sb_hi);

                    int best_sh = 0, best_m = -1;
                    for (int sh = -5; sh <= 5; ++sh) {
                        int64_t cs = base_s + sh;
                        if (cs < 0 || cs + w_len > sib_tot) continue;
                        int m_cnt = 0;
                        for (uint32_t k = 0; k < w_len; ++k) {
                            if (ctg.seq2b[pos + k] == sib_ptr[cs + k] && ctg.seq2b[pos + k] < 4) ++m_cnt;
                        }
                        if (m_cnt > best_m) { best_m = m_cnt; best_sh = sh; }
                    }
                    // Only accept sibling votes if window clearly aligns (>= 65% local identity -> in-register!)
                    if (best_m >= static_cast<int>(w_len * 0.65)) {
                        int64_t cs = base_s + best_sh;
                        for (uint32_t k = 0; k < w_len; ++k) {
                            uint8_t sb_base = sib_ptr[cs + k];
                            if (sb_base < 4 && votes[(pos + k) * 4 + sb_base] < 250) {
                                ++votes[(pos + k) * 4 + sb_base];
                            }
                        }
                    }
                }
            }
        }

        // Write majority consensus back in-place (preserving input case/softmask status!)
        for (size_t i = 0; i < n; ++i) {
            uint8_t orig_b = ctg.seq2b[i];
            if (orig_b >= 4) continue;
            uint8_t best_b = orig_b;
            uint8_t best_v = votes[i * 4 + orig_b];
            for (uint8_t b = 0; b < 4; ++b) {
                if (votes[i * 4 + b] > best_v) {
                    best_v = votes[i * 4 + b];
                    best_b = b;
                }
            }
            if (best_b != orig_b) {
                bool was_lower = (ctg.raw_seq[i] >= 'a' && ctg.raw_seq[i] <= 'z');
                char ch = twobit_to_char(best_b);
                ctg.raw_seq[i] = was_lower ? static_cast<char>(ch - 'A' + 'a') : ch;
            }
        }
        ctg.build_encodings();
    }
    pan_genome.auto_softmask_repeats(13, 5);
}

// ============================================================================
// ROUTE B: Clade Ancestral Consensus Pangenome All-to-All (Idea 1 vs Idea 2)
// ============================================================================
inline std::vector<AlignSegment> run_route_b(
    const std::vector<Genome>& genomes,
    const PanAvianLandmarkIndex& lm_idx,
    DistantStrategy strat,
    PipelineStats& stats
) {
    auto t0 = std::chrono::steady_clock::now();
    size_t N = genomes.size();
    std::vector<GenomeLandmarkMap> lmaps(N);
    std::vector<GenomeSketch> sketches(N);

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < N; ++i) {
        lmaps[i] = lm_idx.map_genome(genomes[i]);
        sketches[i] = build_genome_sketch(genomes[i]);
    }

    std::vector<std::vector<double>> dist_mat(N, std::vector<double>(N, 0.0));
    std::vector<int> parent(N);
    for (size_t i = 0; i < N; ++i) parent[i] = static_cast<int>(i);
    auto find_p = [&](auto& self, int x) -> int {
        return parent[x] == x ? x : (parent[x] = self(self, parent[x]));
    };
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            double d = estimate_divergence(sketches[i], sketches[j]);
            dist_mat[i][j] = dist_mat[j][i] = d;
            if (d < 0.125) {
                int pi = find_p(find_p, static_cast<int>(i));
                int pj = find_p(find_p, static_cast<int>(j));
                if (pi != pj) parent[pi] = pj;
            }
        }
    }

    std::map<int, std::vector<int>> comp_map;
    for (size_t i = 0; i < N; ++i) comp_map[find_p(find_p, static_cast<int>(i))].push_back(static_cast<int>(i));

    struct CladeRep {
        int rep_sp = 0;
        std::vector<int> members;
        Genome pan_genome;
        GenomeLandmarkMap pan_lmap;
        std::unordered_map<int, std::tuple<int, int, uint32_t>> aux_origin;
    };

    std::vector<CladeRep> clades;
    for (auto& [root_id, mems] : comp_map) {
        int best_sp = mems[0];
        double best_avg = 0.0;
        for (int sp : mems) {
            double avg = static_cast<double>(genomes[sp].total_bp) / std::max<size_t>(1, genomes[sp].contigs.size());
            if (avg > best_avg) { best_avg = avg; best_sp = sp; }
        }
        CladeRep cr;
        cr.rep_sp = best_sp;
        cr.members = mems;
        cr.pan_genome = genomes[best_sp];
        clades.push_back(std::move(cr));
    }
    auto t1 = std::chrono::steady_clock::now();

    // Level 1: Intra-Clade 100% Close All-to-All
    std::vector<std::pair<int, int>> intra_pairs;
    for (const auto& cr : clades) {
        for (size_t u = 0; u < cr.members.size(); ++u) {
            for (size_t v = u + 1; v < cr.members.size(); ++v) {
                int a = std::min(cr.members[u], cr.members[v]);
                int b = std::max(cr.members[u], cr.members[v]);
                intra_pairs.push_back({a, b});
            }
        }
    }

    std::vector<std::vector<AlignSegment>> intra_results(intra_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < intra_pairs.size(); ++p) {
        int i = intra_pairs[p].first, j = intra_pairs[p].second;
        auto segs = align_species_pair(genomes[i], lmaps[i], genomes[j], lmaps[j], dist_mat[i][j], strat);
        filter_paralog_noise_unbiased(segs);
        intra_results[p] = std::move(segs);
    }

    std::map<std::pair<int, int>, std::vector<DirectedTPMap>> intra_proj;
    for (const auto& vec : intra_results) {
        for (const auto& s : vec) {
            intra_proj[{s.sp_a, s.sp_b}].push_back(make_directed_map(s, true));
            intra_proj[{s.sp_b, s.sp_a}].push_back(make_directed_map(s, false));
        }
    }

    // Rejuvenate each Clade's backbone into an In-Place Ancestral Majority Consensus + append structural bubbles!
    #pragma omp parallel for schedule(dynamic)
    for (size_t c_idx = 0; c_idx < clades.size(); ++c_idx) {
        auto& cr = clades[c_idx];
        synthesize_clade_consensus_inplace(cr.pan_genome, cr.rep_sp, cr.members, genomes, intra_proj);

        for (int mem : cr.members) {
            if (mem == cr.rep_sp) continue;
            auto d_it = intra_proj.find({mem, cr.rep_sp});
            const std::vector<DirectedTPMap> empty_v;
            const auto& dsegs = (d_it != intra_proj.end()) ? d_it->second : empty_v;

            for (size_t ctg_i = 0; ctg_i < genomes[mem].contigs.size(); ++ctg_i) {
                uint32_t clen = static_cast<uint32_t>(genomes[mem].contigs[ctg_i].seq2b.size());
                std::vector<std::pair<uint32_t, uint32_t>> cov;
                for (const auto& ds : dsegs) {
                    if (ds.src_ctg == static_cast<int>(ctg_i)) cov.push_back({ds.src_s, ds.src_e});
                }
                if (cov.empty() && cr.members.size() >= 3) {
                    bool has_sib = !lmaps[mem].contig_chains[ctg_i].empty();
                    if (!has_sib) {
                        for (int sib : cr.members) {
                            if (sib == mem || sib == cr.rep_sp) continue;
                            auto s_it = intra_proj.find({mem, sib});
                            if (s_it != intra_proj.end()) {
                                for (const auto& sds : s_it->second) {
                                    if (sds.src_ctg == static_cast<int>(ctg_i)) { has_sib = true; break; }
                                }
                            }
                            if (has_sib) break;
                        }
                    }
                    if (!has_sib) continue;
                }
                std::sort(cov.begin(), cov.end());
                uint32_t cur = 0;
                for (const auto& [cs, ce] : cov) {
                    if (cs > cur + 400 && (cs - cur) < 45000) {
                        int pan_ctg_id = static_cast<int>(cr.pan_genome.contigs.size());
                        Contig aux;
                        aux.name = genomes[mem].name + "_aux_" + std::to_string(pan_ctg_id);
                        aux.raw_seq = genomes[mem].contigs[ctg_i].raw_seq.substr(cur, cs - cur);
                        aux.build_encodings();
                        cr.pan_genome.total_bp += aux.raw_seq.size();
                        cr.pan_genome.contigs.push_back(std::move(aux));
                        cr.aux_origin[pan_ctg_id] = {mem, static_cast<int>(ctg_i), cur};
                    }
                    cur = std::max(cur, ce);
                }
                if (clen > cur + 400 && (clen - cur) < 45000) {
                    int pan_ctg_id = static_cast<int>(cr.pan_genome.contigs.size());
                    Contig aux;
                    aux.name = genomes[mem].name + "_aux_" + std::to_string(pan_ctg_id);
                    aux.raw_seq = genomes[mem].contigs[ctg_i].raw_seq.substr(cur, clen - cur);
                    aux.build_encodings();
                    cr.pan_genome.total_bp += aux.raw_seq.size();
                    cr.pan_genome.contigs.push_back(std::move(aux));
                    cr.aux_origin[pan_ctg_id] = {mem, static_cast<int>(ctg_i), cur};
                }
            }
        }
        cr.pan_lmap = lm_idx.map_genome(cr.pan_genome);
    }

    // Level 2: Inter-Clade K*(K-1)/2 Deep Distant All-to-All on Rejuvenated Clade Consensus Genomes!
    std::vector<std::pair<int, int>> clade_pairs;
    for (size_t u = 0; u < clades.size(); ++u)
        for (size_t v = u + 1; v < clades.size(); ++v)
            clade_pairs.push_back({static_cast<int>(u), static_cast<int>(v)});

    std::vector<std::vector<AlignSegment>> inter_clade_results(clade_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < clade_pairs.size(); ++p) {
        int cu = clade_pairs[p].first, cv = clade_pairs[p].second;
        double d = dist_mat[clades[cu].rep_sp][clades[cv].rep_sp];
        auto segs = align_species_pair(
            clades[cu].pan_genome, clades[cu].pan_lmap,
            clades[cv].pan_genome, clades[cv].pan_lmap,
            std::max(0.16, d), strat
        );
        filter_paralog_noise_unbiased(segs);
        inter_clade_results[p] = std::move(segs);
    }
    auto t2 = std::chrono::steady_clock::now();

    // Level 3: High-Precision 64-bp Tracepoint Projection down to all N species!
    struct ProjectedSlice {
        int ctg;
        uint32_t s, e;
        char rel_strand;
        uint32_t pan_sub_s, pan_sub_e;
    };

    auto project_to_member = [&](int c_idx, int pan_ctg, uint32_t ps, uint32_t pe, int target_sp) -> std::vector<ProjectedSlice> {
        std::vector<ProjectedSlice> out_p;
        const auto& cr = clades[c_idx];
        if (pe <= ps + 32) return out_p;

        int base_sp = cr.rep_sp;
        int base_ctg = pan_ctg;
        uint32_t base_s = ps, base_e = pe;
        auto aux_it = cr.aux_origin.find(pan_ctg);
        if (aux_it != cr.aux_origin.end()) {
            auto [orig_sp, orig_ctg, orig_off] = aux_it->second;
            base_sp = orig_sp; base_ctg = orig_ctg;
            base_s = orig_off + ps; base_e = orig_off + pe;
        }

        if (target_sp == base_sp) {
            out_p.push_back({base_ctg, base_s, base_e, '+', ps, pe});
            return out_p;
        }

        auto m_it = intra_proj.find({base_sp, target_sp});
        if (m_it == intra_proj.end()) return out_p;
        uint32_t dst_tot_ctgs = static_cast<uint32_t>(genomes[target_sp].contigs.size());
        for (const auto& dm : m_it->second) {
            if (dm.src_ctg != base_ctg || static_cast<uint32_t>(dm.dst_ctg) >= dst_tot_ctgs) continue;
            uint32_t ov_s = std::max(base_s, dm.src_s);
            uint32_t ov_e = std::min(base_e, dm.src_e);
            if (ov_e > ov_s + 32) {
                auto [ts, te] = dm.project_subslice(ov_s, ov_e);
                uint32_t tot_len = static_cast<uint32_t>(genomes[target_sp].contigs[dm.dst_ctg].seq2b.size());
                // Small ±6 bp boundary tolerance absorbs single-codon / micro-indel rounding across 64-bp tracepoints!
                ts = (ts > 6) ? (ts - 6) : 0;
                te = std::min(tot_len, te + 6);
                if (te > ts + 32) {
                    uint32_t sub_ps = ps + (ov_s - base_s);
                    uint32_t sub_pe = ps + (ov_e - base_s);
                    out_p.push_back({dm.dst_ctg, ts, te, dm.strand, sub_ps, sub_pe});
                }
            }
        }
        return out_p;
    };

    std::vector<std::vector<AlignSegment>> projected_batches(clade_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < clade_pairs.size(); ++p) {
        int cu = clade_pairs[p].first, cv = clade_pairs[p].second;
        const auto& csegs = inter_clade_results[p];
        std::vector<AlignSegment> batch;

        for (const auto& cs : csegs) {
            DirectedTPMap cs_a2b = make_directed_map(cs, true);
            for (int sp_u : clades[cu].members) {
                auto slices_u = project_to_member(cu, cs.ctg_a, cs.start_a, cs.end_a, sp_u);
                if (slices_u.empty()) continue;
                for (int sp_v : clades[cv].members) {
                    auto slices_v = project_to_member(cv, cs.ctg_b, cs.start_b, cs.end_b, sp_v);
                    if (slices_v.empty()) continue;

                    for (const auto& su : slices_u) {
                        auto [req_vb_s, req_vb_e] = cs_a2b.project_subslice(su.pan_sub_s, su.pan_sub_e);
                        if (req_vb_e <= req_vb_s + 32) continue;

                        for (const auto& sv : slices_v) {
                            uint32_t ov_b_s = std::max(req_vb_s, sv.pan_sub_s);
                            uint32_t ov_b_e = std::min(req_vb_e, sv.pan_sub_e);
                            if (ov_b_e <= ov_b_s + 32) continue;

                            auto trim_slice = [](const ProjectedSlice& sl, uint32_t sub_lo, uint32_t sub_hi, bool flip_pan) -> std::pair<uint32_t, uint32_t> {
                                uint32_t p_span = std::max<uint32_t>(1u, sl.pan_sub_e - sl.pan_sub_s);
                                double f0 = std::clamp(static_cast<double>(sub_lo - sl.pan_sub_s) / p_span, 0.0, 1.0);
                                double f1 = std::clamp(static_cast<double>(sub_hi - sl.pan_sub_s) / p_span, 0.0, 1.0);
                                uint32_t L = sl.e - sl.s;
                                bool rev = (sl.rel_strand == '-') ^ flip_pan;
                                if (!rev) return {sl.s + static_cast<uint32_t>(f0 * L), sl.s + static_cast<uint32_t>(f1 * L)};
                                else      return {sl.e - static_cast<uint32_t>(f1 * L), sl.e - static_cast<uint32_t>(f0 * L)};
                            };

                            double fb0 = static_cast<double>(ov_b_s - req_vb_s) / std::max<uint32_t>(1u, req_vb_e - req_vb_s);
                            double fb1 = static_cast<double>(ov_b_e - req_vb_s) / std::max<uint32_t>(1u, req_vb_e - req_vb_s);
                            if (cs.strand == '-') {
                                double tmp0 = 1.0 - fb1, tmp1 = 1.0 - fb0;
                                fb0 = tmp0; fb1 = tmp1;
                            }
                            uint32_t u_span = su.pan_sub_e - su.pan_sub_s;
                            uint32_t ov_u_s = su.pan_sub_s + static_cast<uint32_t>(fb0 * u_span);
                            uint32_t ov_u_e = su.pan_sub_s + static_cast<uint32_t>(fb1 * u_span);

                            auto [ua_s, ua_e] = trim_slice(su, ov_u_s, ov_u_e, false);
                            auto [vb_s, vb_e] = trim_slice(sv, ov_b_s, ov_b_e, false);

                            uint32_t tot_u = static_cast<uint32_t>(genomes[sp_u].contigs[su.ctg].seq2b.size());
                            uint32_t tot_v = static_cast<uint32_t>(genomes[sp_v].contigs[sv.ctg].seq2b.size());
                            ua_s = std::min(ua_s, tot_u); ua_e = std::min(ua_e, tot_u);
                            vb_s = std::min(vb_s, tot_v); vb_e = std::min(vb_e, tot_v);
                            if (ua_e <= ua_s + 32 || vb_e <= vb_s + 32) continue;

                            char net_strand = '+';
                            if (su.rel_strand == '-') net_strand = (net_strand == '+') ? '-' : '+';
                            if (cs.strand == '-')     net_strand = (net_strand == '+') ? '-' : '+';
                            if (sv.rel_strand == '-') net_strand = (net_strand == '+') ? '-' : '+';

                            int out_a = sp_u, out_ca = su.ctg; uint32_t out_sa = ua_s, out_ea = ua_e;
                            int out_b = sp_v, out_cb = sv.ctg; uint32_t out_sb = vb_s, out_eb = vb_e;
                            if (out_a > out_b) {
                                std::swap(out_a, out_b);
                                std::swap(out_ca, out_cb);
                                std::swap(out_sa, out_sb);
                                std::swap(out_ea, out_eb);
                            }

                            AlignSegment seg;
                            seg.sp_a = out_a; seg.ctg_a = out_ca; seg.start_a = out_sa; seg.end_a = out_ea;
                            seg.sp_b = out_b; seg.ctg_b = out_cb; seg.start_b = out_sb; seg.end_b = out_eb;
                            seg.strand = net_strand;
                            double frac = static_cast<double>(out_ea - out_sa) / std::max<uint32_t>(1u, cs.end_a - cs.start_a);
                            seg.score = static_cast<int32_t>(cs.score * frac);
                            seg.aln_len = std::max(out_ea - out_sa, out_eb - out_sb);
                            seg.matches = static_cast<uint32_t>(cs.matches * frac);
                            seg.source_mode = 3;
                            uint32_t ntp = std::max<uint32_t>(1u, ((out_ea - out_sa) + 63u) / 64u);
                            seg.tracepoints.resize(ntp, {64, 64});
                            batch.push_back(std::move(seg));
                        }
                    }
                }
            }
        }
        projected_batches[p] = std::move(batch);
    }

    std::map<std::pair<int, int>, std::vector<AlignSegment>> final_pair_map;
    size_t graph_tp_bytes = 0;
    for (auto& v : intra_results) {
        for (auto& s : v) {
            graph_tp_bytes += s.compact_bytes();
            final_pair_map[{s.sp_a, s.sp_b}].push_back(std::move(s));
        }
    }
    for (const auto& v : inter_clade_results) {
        for (const auto& s : v) graph_tp_bytes += s.compact_bytes();
    }
    for (auto& b : projected_batches) {
        for (auto& s : b) final_pair_map[{s.sp_a, s.sp_b}].push_back(std::move(s));
    }

    std::vector<AlignSegment> all_segs;
    for (auto& [kv, vec] : final_pair_map) {
        deduplicate_pair_segments(vec);
        for (auto& s : vec) {
            stats.est_paf_bytes += s.estimated_paf_cigar_bytes();
            all_segs.push_back(std::move(s));
        }
    }
    auto t3 = std::chrono::steady_clock::now();

    stats.mode = (strat == DistantStrategy::IDEA1_MULTISEED_GAPPED) ? "Route_B_Idea1" : "Route_B_Idea2";
    stats.landmark_sec = std::chrono::duration<double>(t1 - t0).count();
    stats.align_sec = std::chrono::duration<double>(t2 - t1).count();
    stats.graph_sec = std::chrono::duration<double>(t3 - t2).count();
    stats.wall_sec = std::chrono::duration<double>(t3 - t0).count();
    stats.close_pairs_computed = intra_pairs.size();
    stats.distant_pairs_computed = clade_pairs.size();
    stats.direct_pairs_computed = intra_pairs.size() + clade_pairs.size();
    stats.total_segments = all_segs.size();
    stats.tracepoint_bytes = graph_tp_bytes;
    return all_segs;
}

inline void write_paf(const std::string& path, const std::vector<Genome>& genomes, const std::vector<AlignSegment>& segs) {
    std::ofstream out(path);
    for (const auto& s : segs) {
        const auto& ga = genomes[s.sp_a];
        const auto& gb = genomes[s.sp_b];
        const auto& ca = ga.contigs[s.ctg_a];
        const auto& cb = gb.contigs[s.ctg_b];
        out << ga.name << "|" << ca.name << "\t"
            << ca.seq2b.size() << "\t"
            << s.start_a << "\t"
            << s.end_a << "\t"
            << s.strand << "\t"
            << gb.name << "|" << cb.name << "\t"
            << cb.seq2b.size() << "\t"
            << s.start_b << "\t"
            << s.end_b << "\t"
            << s.matches << "\t"
            << s.aln_len << "\t"
            << "60\t"
            << "AS:i:" << s.score << "\t"
            << "md:i:" << static_cast<int>(s.source_mode) << "\n";
    }
}

} // namespace avian
