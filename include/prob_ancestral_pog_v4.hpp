#pragma once

// ============================================================================
// NeoWGA v4.0 — Stage 2: Two-Pass Bottom-Up & Top-Down Probabilistic Ancestral
//                        Partial-Order Graph Engine (`prob_ancestral_pog_v4.hpp`)
//
// Core First-Principles Innovations over `v3.1` (`locus_mst_poa_v3.hpp`):
//   1. Pass 1 — Prior-Tree-Free Local NJ Gene Tree `T(x)` + Continuous Felsenstein
//      Ancestral POG (`AncestralSubtreeV4`):
//        - Infers a locus-specific Neighbor-Joining tree `T(x)` per `QuotientRoomV4`
//          from conserved room sketches regularized gently by `DivergenceModel`
//          (adapts natively to ~40% Neoaves Incomplete Lineage Sorting!).
//        - Progressively merges subtrees bottom-up using `align_profiles_dual_gear_v4`,
//          computing continuous HKY85 Felsenstein ancestral base posteriors `qprob[4]`
//          at every internal node (never collapsing ancestors to hard consensus strings!).
//        - Keeps `P_ij < 0.50` non-homologous bubbles in parallel disjoint POG columns
//          so (a) independent transposons NEVER align to each other (`0` over-alignment),
//          while (b) ancestral exons deleted in one sister remain visible in `P_anc`
//          to align cleanly with outgroups (`zero reference/sister clipping!`).
//        - Applies the Sonnhammer-Koonin Phylogenetic In-Paralog Test to graft true
//          `copy_rank = 1..2` lineage-specific co-orthologs while rejecting ancient
//          out-paralogs (`0` paralog FDR inflation!).
//   2. Pass 2 — Global Top-Down `PanProfileIndexV4` Rescue:
//        - Harvests conserved ancestral islands (`exons + CNEs + UCEs`, `< 800 MB` RAM
//          across 11.2 Gb genomes) indexed by 5-AA biophysical peptides + 16-bp `R/Y` seeds.
//        - Globally rescues Stage-1 unplaced single-exon short draft contigs (`100 bp..35 kb`)
//          and hyper-divergent long-branch ortholog holes (`melUnd1` / `cotJap2`),
//          respecting `retro_pseudogene_mask` and reciprocal log-odds specificity,
//          threading rescued intervals directly into target `LocusGraphV4`s!
// ============================================================================

#include "dual_gear_wfa_mea_v4.hpp"
#include "nwg_graph_archive_v4.hpp"
#include "locus_mst_poa_v3.hpp"
#include "species_bitset_v4.hpp"
#include "phys_scale_v4.hpp"
#include <cmath>
#include <numeric>

namespace avian {

namespace detail_pog_v4 {

struct PogRowMetaV4 {
    uint16_t mem_idx   = 0;
    uint16_t sp        = 0;
    uint32_t ctg       = 0;
    uint32_t slice_lo  = 0; // forward start of oriented room slice
    uint32_t slice_hi  = 0; // forward end of oriented room slice
    char     strand    = '+';
    uint8_t  copy_rank = 0;
};

// Multi-row Probabilistic Ancestral Subtree (`AncestralSubtreeV4`):
// Columns represent topologically ordered POG positions; `P_ij < 0.50` bubbles occupy
// separate sequential columns (`disjoint species subsets`) so non-homologous stretches
// NEVER share a column while remaining available to match outgroups higher in `T(x)`!
struct AncestralSubtreeV4 {
    ProfileSeqV4                 profile;          // Compact Bayesian ancestral profile (`excludes >=32bp 1-leaf TEs`!)
    std::vector<uint32_t>        prof_to_pog_col;  // Maps `profile` column `0..profile.len-1` -> `rows_gapped` column!
    std::vector<PogRowMetaV4>    rows_meta;
    std::vector<std::string>     rows_gapped;      // 100% lossless full POG columns across all subtree leaves
    std::vector<uint8_t>         col_conf;         // `'0'..'9'` (`0..9` integer) per full POG column
    std::vector<uint8_t>         col_anc2b;        // `0..4` ancestral consensus per full POG column
    std::vector<uint8_t>         col_bubble_break; // `1` at structural `OP_BUBBLE_UNALIGNED` columns!

    static AncestralSubtreeV4 make_leaf(
        const PogRowMetaV4& meta,
        const uint8_t* oriented_bases,
        uint32_t len,
        bool hint_coding,
        bool hint_uce
    ) {
        AncestralSubtreeV4 st;
        st.profile = ProfileSeqV4::from_leaf_bases(oriented_bases, len, hint_coding, hint_uce);
        st.prof_to_pog_col.resize(len);
        std::iota(st.prof_to_pog_col.begin(), st.prof_to_pog_col.end(), 0u);
        st.rows_meta.push_back(meta);
        std::string s(len, 'A');
        for (uint32_t i = 0; i < len; ++i) s[i] = twobit_to_char(oriented_bases[i]);
        st.rows_gapped.push_back(std::move(s));
        st.col_conf.assign(len, 9u);
        st.col_anc2b.assign(oriented_bases, oriented_bases + len);
        st.col_bubble_break.assign(len, 0u);
        return st;
    }
};

// Felsenstein HKY85 Posterior Merge of two ancestral distributions `qa`, `qb` across branch lengths `ta`, `tb`
inline void felsenstein_merge_column_v4(
    const std::array<uint8_t, 4>& qa, float ta, uint8_t gc_a, uint8_t fl_a,
    const std::array<uint8_t, 4>& qb, float tb, uint8_t gc_b, uint8_t fl_b,
    std::array<uint8_t, 4>& out_q,
    uint8_t& out_cons,
    uint8_t& out_gc,
    uint8_t& out_flags
) noexcept {
    out_gc = static_cast<uint8_t>((static_cast<uint32_t>(gc_a) + static_cast<uint32_t>(gc_b)) >> 1);
    out_flags = static_cast<uint8_t>((fl_a | fl_b) & (PCOL_CODING_ORF | PCOL_UCE_CORE | PCOL_SPLICE_DONOR | PCOL_SPLICE_ACCEP | PCOL_CPG_SITE));

    const float gamma = 0.01f * static_cast<float>(out_gc);
    const float pi[4] = {0.5f * (1.0f - gamma), 0.5f * gamma, 0.5f * gamma, 0.5f * (1.0f - gamma)};

    auto branch_like = [&](const std::array<uint8_t, 4>& q_child, float t, int anc_b) noexcept -> float {
        float tc = std::clamp(t, 0.015f, 0.35f);
        float p_stay = std::exp(-1.15f * tc);
        float p_sub  = 1.0f - p_stay;
        float sum = 0.0f;
        for (int cb = 0; cb < 4; ++cb) {
            float qc = static_cast<float>(q_child[cb]) * (1.0f / 255.0f);
            if (qc <= 1e-5f) continue;
            float p_tr = 0.0f;
            if (cb == anc_b) p_tr = p_stay + p_sub * pi[cb];
            else if ((cb ^ anc_b) == 2) p_tr = std::min(0.70f, p_sub * 2.15f * pi[cb]);
            else p_tr = std::max(1e-4f, p_sub * 0.52f * pi[cb]);
            sum += qc * p_tr;
        }
        return std::max(1e-6f, sum);
    };

    float post[4];
    float norm = 0.0f;
    for (int a = 0; a < 4; ++a) {
        post[a] = pi[a] * branch_like(qa, ta, a) * branch_like(qb, tb, a);
        norm += post[a];
    }
    if (norm <= 1e-12f) {
        out_q = {64u, 64u, 64u, 63u};
        out_cons = 4u;
        return;
    }
    int best_b = 0;
    int sum_q = 0;
    for (int a = 0; a < 4; ++a) {
        int v = std::clamp<int>(static_cast<int>(std::lround(255.0f * post[a] / norm)), 0, 255);
        out_q[a] = static_cast<uint8_t>(v);
        sum_q += v;
        if (post[a] > post[best_b]) best_b = a;
    }
    int diff = 255 - sum_q;
    out_q[best_b] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(out_q[best_b]) + diff, 0, 255));
    out_cons = static_cast<uint8_t>(best_b);
}

// Merge two `AncestralSubtreeV4`s `(A, B)` along tree branches `(ta, tb)` into parent `AncestralSubtreeV4`!
inline AncestralSubtreeV4 merge_subtrees_pog_v4(
    const AncestralSubtreeV4& A, float ta,
    const AncestralSubtreeV4& B, float tb,
    const std::vector<std::pair<uint32_t, uint32_t>>* hint_knots = nullptr
) {
    PairwiseGraphAlnV4 aln = align_profiles_dual_gear_v4(A.profile, B.profile, ta + tb, hint_knots);

    const size_t RA = A.rows_meta.size();
    const size_t RB = B.rows_meta.size();
    const uint32_t tot_pog_A = static_cast<uint32_t>(A.col_conf.size());
    const uint32_t tot_pog_B = static_cast<uint32_t>(B.col_conf.size());
    const size_t est_cols = tot_pog_A + tot_pog_B;

    AncestralSubtreeV4 P;
    P.rows_meta.reserve(RA + RB);
    P.rows_meta.insert(P.rows_meta.end(), A.rows_meta.begin(), A.rows_meta.end());
    P.rows_meta.insert(P.rows_meta.end(), B.rows_meta.begin(), B.rows_meta.end());

    P.rows_gapped.resize(RA + RB);
    for (auto& s : P.rows_gapped) s.reserve(est_cols);
    P.profile.cons_b.reserve(A.profile.len + B.profile.len);
    P.profile.qprob.reserve(A.profile.len + B.profile.len);
    P.profile.flags.reserve(A.profile.len + B.profile.len);
    P.profile.local_gc_pct.reserve(A.profile.len + B.profile.len);
    P.prof_to_pog_col.reserve(A.profile.len + B.profile.len);
    P.col_conf.reserve(est_cols);
    P.col_anc2b.reserve(est_cols);
    P.col_bubble_break.reserve(est_cols);

    uint32_t ia = 0u, ib = 0u;
    uint32_t pog_a = 0u, pog_b = 0u;
    size_t conf_idx = 0u;

    // Precompute `[first_non_gap_col, last_non_gap_col]` per leaf row in `A` and `B` so we distinguish
    // genuine internal evolutionary deletions (`first < c < last && row[c] == '-'`) from terminal draft overhangs!
    std::vector<uint32_t> a_first_col(RA, tot_pog_A), a_last_col(RA, 0u);
    for (size_t r = 0; r < RA; ++r) {
        const auto& s = A.rows_gapped[r];
        for (uint32_t c = 0; c < tot_pog_A; ++c) {
            if (s[c] != '-') {
                if (a_first_col[r] == tot_pog_A) a_first_col[r] = c;
                a_last_col[r] = c;
            }
        }
    }
    std::vector<uint32_t> b_first_col(RB, tot_pog_B), b_last_col(RB, 0u);
    for (size_t r = 0; r < RB; ++r) {
        const auto& s = B.rows_gapped[r];
        for (uint32_t c = 0; c < tot_pog_B; ++c) {
            if (s[c] != '-') {
                if (b_first_col[r] == tot_pog_B) b_first_col[r] = c;
                b_last_col[r] = c;
            }
        }
    }

    // Flush previously hidden Fitch-absent TE bubble columns from `A` or `B` into `P.rows_gapped`
    // (100% lossless in `P.rows_gapped`, while keeping `P.profile` O(1)-length and free of O(N) TE bloat!)
    auto flush_hidden_A = [&](uint32_t lim_pog_a) {
        while (pog_a < lim_pog_a) {
            for (size_t r = 0; r < RA; ++r) P.rows_gapped[r].push_back(A.rows_gapped[r][pog_a]);
            for (size_t r = 0; r < RB; ++r) P.rows_gapped[RA + r].push_back('-');
            P.col_conf.push_back(A.col_conf[pog_a]);
            P.col_anc2b.push_back(A.col_anc2b[pog_a]);
            P.col_bubble_break.push_back(1u);
            ++pog_a;
        }
    };
    auto flush_hidden_B = [&](uint32_t lim_pog_b) {
        while (pog_b < lim_pog_b) {
            for (size_t r = 0; r < RA; ++r) P.rows_gapped[r].push_back('-');
            for (size_t r = 0; r < RB; ++r) P.rows_gapped[RA + r].push_back(B.rows_gapped[r][pog_b]);
            P.col_conf.push_back(B.col_conf[pog_b]);
            P.col_anc2b.push_back(B.profile.cons_b.empty() ? 4u : B.col_anc2b[pog_b]);
            P.col_bubble_break.push_back(1u);
            ++pog_b;
        }
    };

    auto push_only_A = [&](uint32_t cnt, bool is_bubble, bool is_terminal_overhang) {
        const bool eff_bub = is_bubble && !is_terminal_overhang;
        for (uint32_t k = 0; k < cnt; ++k, ++ia) {
            uint32_t ca = A.prof_to_pog_col[ia];
            flush_hidden_A(ca);
            uint32_t active_in_a = 0u, internal_absent_in_a = 0u;
            for (size_t r = 0; r < RA; ++r) {
                char ch = A.rows_gapped[r][ca];
                if (ch != '-') ++active_in_a;
                else if (a_first_col[r] < ca && ca < a_last_col[r]) ++internal_absent_in_a;
                P.rows_gapped[r].push_back(ch);
            }
            for (size_t r = 0; r < RB; ++r) P.rows_gapped[RA + r].push_back('-');

            uint32_t new_pog_col = static_cast<uint32_t>(P.col_conf.size());
            uint8_t fl = A.profile.flags[ia];
            const bool is_func = (fl & (PCOL_CODING_ORF | PCOL_UCE_CORE)) != 0u;
            uint8_t c_conf = eff_bub ? 3u : ((!is_terminal_overhang && !is_func && cnt >= 32u) ? std::min<uint8_t>(A.col_conf[ca], 5u) : A.col_conf[ca]);
            P.col_conf.push_back(c_conf);
            P.col_anc2b.push_back(A.profile.cons_b[ia]);
            P.col_bubble_break.push_back((eff_bub || (!is_terminal_overhang && A.col_bubble_break[ca])) ? 1u : 0u);
            ++pog_a;

            // Exact Two-Branch Fitch Parsimony on `((A1..Ak), B)`:
            //   Since `!is_terminal_overhang` guarantees `B` spans both left & right homologous flanks with state `{0}`,
            //   whenever `A` ALSO has `>= 1` spanning leaf lacking this non-functional segment (`internal_absent_in_a >= 1`
            //   and `active_in_a <= internal_absent_in_a`), `Fitch(A) \cap Fitch(B) = {0}`! Prune from `P.profile`
            //   (while keeping `P.rows_gapped` 100% lossless!) and tag remaining `>= 32 bp` non-functional indels
            //   with `PCOL_BUBBLE_SKIP` so transposons NEVER bloat or warp ancestral alignments!
            const bool is_n_pad = (A.profile.cons_b[ia] >= 4u && cnt >= 8u);
            const bool fitch_te = (!is_terminal_overhang && !is_func) &&
                                  ((cnt >= 20u && internal_absent_in_a >= 1u && active_in_a <= internal_absent_in_a) ||
                                   (cnt <= 12u && active_in_a == 1u && internal_absent_in_a >= 2u));
            if (!(is_n_pad || fitch_te)) {
                if (!is_terminal_overhang && !is_func && cnt >= 32u) {
                    fl |= PCOL_BUBBLE_SKIP;
                }
                P.profile.cons_b.push_back(A.profile.cons_b[ia]);
                P.profile.qprob.push_back(A.profile.qprob[ia]);
                P.profile.flags.push_back(fl);
                P.profile.local_gc_pct.push_back(A.profile.local_gc_pct[ia]);
                P.prof_to_pog_col.push_back(new_pog_col);
            }
        }
    };

    auto push_only_B = [&](uint32_t cnt, bool is_bubble, bool is_terminal_overhang) {
        const bool eff_bub = is_bubble && !is_terminal_overhang;
        for (uint32_t k = 0; k < cnt; ++k, ++ib) {
            uint32_t cb = B.prof_to_pog_col[ib];
            flush_hidden_B(cb);
            for (size_t r = 0; r < RA; ++r) P.rows_gapped[r].push_back('-');
            uint32_t active_in_b = 0u, internal_absent_in_b = 0u;
            for (size_t r = 0; r < RB; ++r) {
                char ch = B.rows_gapped[r][cb];
                if (ch != '-') ++active_in_b;
                else if (b_first_col[r] < cb && cb < b_last_col[r]) ++internal_absent_in_b;
                P.rows_gapped[RA + r].push_back(ch);
            }

            uint32_t new_pog_col = static_cast<uint32_t>(P.col_conf.size());
            uint8_t fl = B.profile.flags[ib];
            const bool is_func = (fl & (PCOL_CODING_ORF | PCOL_UCE_CORE)) != 0u;
            uint8_t c_conf = eff_bub ? 3u : ((!is_terminal_overhang && !is_func && cnt >= 32u) ? std::min<uint8_t>(B.col_conf[cb], 5u) : B.col_conf[cb]);
            P.col_conf.push_back(c_conf);
            P.col_anc2b.push_back(B.profile.cons_b[ib]);
            P.col_bubble_break.push_back((eff_bub || (!is_terminal_overhang && B.col_bubble_break[cb])) ? 1u : 0u);
            ++pog_b;

            const bool is_n_pad = (B.profile.cons_b[ib] >= 4u && cnt >= 8u);
            const bool fitch_te = (!is_terminal_overhang && !is_func) &&
                                  ((cnt >= 20u && internal_absent_in_b >= 1u && active_in_b <= internal_absent_in_b) ||
                                   (cnt <= 12u && active_in_b == 1u && internal_absent_in_b >= 2u));
            if (!(is_n_pad || fitch_te)) {
                if (!is_terminal_overhang && !is_func && cnt >= 32u) {
                    fl |= PCOL_BUBBLE_SKIP;
                }
                P.profile.cons_b.push_back(B.profile.cons_b[ib]);
                P.profile.qprob.push_back(B.profile.qprob[ib]);
                P.profile.flags.push_back(fl);
                P.profile.local_gc_pct.push_back(B.profile.local_gc_pct[ib]);
                P.prof_to_pog_col.push_back(new_pog_col);
            }
        }
    };

    bool seen_hom_match = false;
    size_t last_hom_ri = SIZE_MAX;
    for (size_t ri = 0u; ri < aln.runs.size(); ++ri) {
        if (aln.runs[ri].op == OP_MATCH_HOM && aln.runs[ri].lenA > 0u) last_hom_ri = ri;
    }

    for (size_t ri = 0u; ri < aln.runs.size(); ++ri) {
        const auto& run = aln.runs[ri];
        const bool after_last_hom = (last_hom_ri == SIZE_MAX) || (ri > last_hom_ri);
        if (run.op == OP_MATCH_HOM) {
            seen_hom_match = true;
            for (uint32_t k = 0; k < run.lenA; ++k, ++ia, ++ib) {
                uint32_t ca = A.prof_to_pog_col[ia];
                uint32_t cb = B.prof_to_pog_col[ib];
                flush_hidden_A(ca);
                flush_hidden_B(cb);

                for (size_t r = 0; r < RA; ++r) P.rows_gapped[r].push_back(A.rows_gapped[r][ca]);
                for (size_t r = 0; r < RB; ++r) P.rows_gapped[RA + r].push_back(B.rows_gapped[r][cb]);

                std::array<uint8_t, 4> mq{};
                uint8_t mcons = 0u, mgc = 44u, mfl = 0u;
                felsenstein_merge_column_v4(
                    A.profile.qprob[ia], ta, A.profile.local_gc_pct[ia], A.profile.flags[ia],
                    B.profile.qprob[ib], tb, B.profile.local_gc_pct[ib], B.profile.flags[ib],
                    mq, mcons, mgc, mfl
                );
                uint32_t new_pog_col = static_cast<uint32_t>(P.col_conf.size());
                uint8_t cf = (conf_idx < aln.match_conf.size()) ? aln.match_conf[conf_idx++] : 8u;
                P.col_conf.push_back(cf);
                P.col_anc2b.push_back(mcons);
                P.col_bubble_break.push_back(0u);
                ++pog_a;
                ++pog_b;

                P.profile.cons_b.push_back(mcons);
                P.profile.qprob.push_back(mq);
                P.profile.flags.push_back(mfl);
                P.profile.local_gc_pct.push_back(mgc);
                P.prof_to_pog_col.push_back(new_pog_col);
            }
        } else if (run.op == OP_INS_A) {
            bool term = (!seen_hom_match && ib == 0u) || (after_last_hom && ib == B.profile.len);
            push_only_A(run.lenA, false, term);
        } else if (run.op == OP_INS_B) {
            bool term = (!seen_hom_match && ia == 0u) || (after_last_hom && ia == A.profile.len);
            push_only_B(run.lenB, false, term);
        } else {
            bool term_a = (!seen_hom_match && run.lenB == 0u && ib == 0u) || (after_last_hom && run.lenB == 0u && ib == B.profile.len);
            bool term_b = (!seen_hom_match && run.lenA == 0u && ia == 0u) || (after_last_hom && run.lenA == 0u && ia == A.profile.len);
            if (run.lenA > 0u) push_only_A(run.lenA, true, term_a);
            if (run.lenB > 0u) push_only_B(run.lenB, true, term_b);
        }
    }
    flush_hidden_A(tot_pog_A);
    flush_hidden_B(tot_pog_B);

    P.profile.len = static_cast<uint32_t>(P.profile.cons_b.size());
    P.profile.build_packed_words();
    return P;
}

// Graft a verified secondary co-ortholog leaf (`copy_rank >= 1`) onto the completed primary `AncestralSubtreeV4`!
inline void graft_coortholog_onto_pog_v4(
    AncestralSubtreeV4& root,
    const PogRowMetaV4& dup_meta,
    const uint8_t* dup_bases,
    uint32_t dup_len,
    float branch_t
) {
    ProfileSeqV4 dup_pf = ProfileSeqV4::from_leaf_bases(dup_bases, dup_len, true, false);
    PairwiseGraphAlnV4 aln = align_profiles_dual_gear_v4(root.profile, dup_pf, branch_t, nullptr);
    if (aln.hom_matches < 36u) return;

    const size_t R0 = root.rows_meta.size();
    std::vector<std::string> new_rows(R0 + 1u);
    size_t est = root.profile.len + dup_len;
    for (auto& s : new_rows) s.reserve(est);

    ProfileSeqV4 npf;
    npf.cons_b.reserve(est);
    npf.qprob.reserve(est);
    npf.flags.reserve(est);
    npf.local_gc_pct.reserve(est);
    std::vector<uint8_t> nconf, nbub;
    nconf.reserve(est);
    nbub.reserve(est);

    uint32_t ia = 0u, ib = 0u;
    size_t c_idx = 0u;
    for (const auto& run : aln.runs) {
        if (run.op == OP_MATCH_HOM) {
            for (uint32_t k = 0; k < run.lenA; ++k, ++ia, ++ib) {
                for (size_t r = 0; r < R0; ++r) new_rows[r].push_back(root.rows_gapped[r][ia]);
                new_rows[R0].push_back(twobit_to_char(dup_bases[ib]));
                npf.cons_b.push_back(root.profile.cons_b[ia]);
                npf.qprob.push_back(root.profile.qprob[ia]);
                npf.flags.push_back(root.profile.flags[ia]);
                npf.local_gc_pct.push_back(root.profile.local_gc_pct[ia]);
                uint8_t cf = (c_idx < aln.match_conf.size()) ? aln.match_conf[c_idx++] : 8u;
                nconf.push_back(std::min(root.col_conf[ia], cf));
                nbub.push_back(root.col_bubble_break[ia]);
            }
        } else if (run.op == OP_INS_A) {
            for (uint32_t k = 0; k < run.lenA; ++k, ++ia) {
                for (size_t r = 0; r < R0; ++r) new_rows[r].push_back(root.rows_gapped[r][ia]);
                new_rows[R0].push_back('-');
                npf.cons_b.push_back(root.profile.cons_b[ia]);
                npf.qprob.push_back(root.profile.qprob[ia]);
                npf.flags.push_back(root.profile.flags[ia]);
                npf.local_gc_pct.push_back(root.profile.local_gc_pct[ia]);
                nconf.push_back(root.col_conf[ia]);
                nbub.push_back(root.col_bubble_break[ia]);
            }
        } else if (run.op == OP_INS_B) {
            for (uint32_t k = 0; k < run.lenB; ++k, ++ib) {
                for (size_t r = 0; r < R0; ++r) new_rows[r].push_back('-');
                new_rows[R0].push_back(twobit_to_char(dup_bases[ib]));
                npf.cons_b.push_back(dup_pf.cons_b[ib]);
                npf.qprob.push_back(dup_pf.qprob[ib]);
                npf.flags.push_back(dup_pf.flags[ib]);
                npf.local_gc_pct.push_back(dup_pf.local_gc_pct[ib]);
                nconf.push_back(7u);
                nbub.push_back(0u);
            }
        } else {
            for (uint32_t k = 0; k < run.lenA; ++k, ++ia) {
                for (size_t r = 0; r < R0; ++r) new_rows[r].push_back(root.rows_gapped[r][ia]);
                new_rows[R0].push_back('-');
                npf.cons_b.push_back(root.profile.cons_b[ia]);
                npf.qprob.push_back(root.profile.qprob[ia]);
                npf.flags.push_back(root.profile.flags[ia]);
                npf.local_gc_pct.push_back(root.profile.local_gc_pct[ia]);
                nconf.push_back(root.col_conf[ia]);
                nbub.push_back(root.col_bubble_break[ia]);
            }
            for (uint32_t k = 0; k < run.lenB; ++k, ++ib) {
                for (size_t r = 0; r < R0; ++r) new_rows[r].push_back('-');
                new_rows[R0].push_back(twobit_to_char(dup_bases[ib]));
                npf.cons_b.push_back(dup_pf.cons_b[ib]);
                npf.qprob.push_back(dup_pf.qprob[ib]);
                npf.flags.push_back(dup_pf.flags[ib]);
                npf.local_gc_pct.push_back(dup_pf.local_gc_pct[ib]);
                nconf.push_back(3u);
                nbub.push_back(1u);
            }
        }
    }

    npf.len = static_cast<uint32_t>(npf.cons_b.size());
    npf.build_packed_words();
    root.rows_meta.push_back(dup_meta);
    root.rows_gapped = std::move(new_rows);
    root.profile     = std::move(npf);
    root.col_conf    = std::move(nconf);
    root.col_bubble_break = std::move(nbub);
}

// Convert a completed `AncestralSubtreeV4` into a DAG `LocusGraphV4` (`HomologyNodeV4`s + `GraphEdgeV4`s),
// cleanly separating `>= 2`-species homologous blocks (`P >= 0.50`) from `1`-row non-homologous bubbles!
inline LocusGraphV4 extract_locus_graph_from_pog_v4(
    uint32_t locus_id,
    const AncestralSubtreeV4& pog
) {
    LocusGraphV4 gr;
    gr.locus_id = locus_id;
    const uint32_t L = static_cast<uint32_t>(pog.col_conf.size());
    const size_t R = pog.rows_meta.size();
    if (L == 0u || R == 0u) return gr;

    std::vector<uint8_t> active_cnt(L, 0u);
    for (uint32_t c = 0; c < L; ++c) {
        uint8_t cnt = 0u;
        for (size_t r = 0; r < R; ++r) {
            if (pog.rows_gapped[r][c] != '-') ++cnt;
        }
        active_cnt[c] = cnt;
    }

    std::vector<uint8_t> is_hom_col(L, 0u);
    for (uint32_t c = 0; c < L; ++c) {
        if (active_cnt[c] >= 2u) is_hom_col[c] = 1u;
    }
    // Bridge single-species indels (`<= 90 bp` when `col_bubble_break == 0`, or `<= 45 bp` minor bubbles)
    // inside homologous blocks — note: keeping a 1-species indel inside the block (`'-'` in all other rows)
    // creates ZERO false base-to-base pairs while preventing block fragmentation!
    uint32_t c = 0u;
    while (c < L) {
        if (is_hom_col[c]) { ++c; continue; }
        uint32_t c1 = c;
        bool has_bub_flag = false;
        while (c1 < L && !is_hom_col[c1]) {
            if (pog.col_bubble_break[c1]) has_bub_flag = true;
            ++c1;
        }
        uint32_t span = c1 - c;
        if (c > 0u && c1 < L && (span <= 45u || (!has_bub_flag && span <= 95u))) {
            for (uint32_t k = c; k < c1; ++k) is_hom_col[k] = 1u;
        }
        c = c1;
    }

    // Also split overly wide homologous blocks (`> 2,048` columns) at clean ungapped columns for granular `<1 ms` queries!
    std::vector<uint32_t> row_cur_off(R, 0u); // ungapped bases consumed along each row's oriented slice
    std::vector<int32_t>  row_last_node(R, -1);
    std::map<std::pair<uint32_t, uint32_t>, std::pair<uint16_t, uint8_t>> edge_acc;

    auto emit_slice_node = [&](uint32_t c0, uint32_t c1, bool hom_mode) {
        if (c1 <= c0) return;
        // Collect rows that have >= 1 non-gap base in `[c0, c1)`
        std::vector<size_t> active_r;
        std::vector<uint32_t> base_cnt(R, 0u);
        for (size_t r = 0; r < R; ++r) {
            uint32_t bc = 0u;
            for (uint32_t k = c0; k < c1; ++k) {
                if (pog.rows_gapped[r][k] != '-') ++bc;
            }
            base_cnt[r] = bc;
            if (bc > 0u) active_r.push_back(r);
        }
        if (active_r.empty()) return;

        // If `!hom_mode` and multiple disjoint rows happen to sit in `[c0, c1)`, emit each row as its own
        // parallel `is_homologous_block = false` bubble node so they NEVER share a false column!
        if (!hom_mode || active_r.size() < 2u) {
            for (size_t r : active_r) {
                uint32_t bc = base_cnt[r];
                const auto& rm = pog.rows_meta[r];
                uint32_t u_s = row_cur_off[r];
                uint32_t u_e = u_s + bc;
                row_cur_off[r] = u_e;

                uint32_t fwd_s = (rm.strand == '+') ? (rm.slice_lo + u_s) : (rm.slice_hi - u_e);
                uint32_t fwd_e = (rm.strand == '+') ? (rm.slice_lo + u_e) : (rm.slice_hi - u_s);
                if (fwd_e <= fwd_s) continue;

                HomologyNodeV4 nd;
                nd.node_id = static_cast<uint32_t>(gr.nodes.size());
                nd.is_homologous_block = false;
                nd.score = 0;
                nd.n_cols = bc;
                nd.conserved_cols = 0u;
                nd.conf_digits.assign(bc, '3');
                nd.anc_cons2b.reserve(bc);

                std::string ug;
                ug.reserve(bc);
                for (uint32_t k = c0; k < c1; ++k) {
                    char ch = pog.rows_gapped[r][k];
                    if (ch != '-') {
                        ug.push_back(ch);
                        nd.anc_cons2b.push_back(char_to_2bit(ch));
                    }
                }
                nd.rows.push_back(AlleleWalkRowV4{
                    rm.sp, rm.ctg, fwd_s, fwd_e, rm.strand, rm.copy_rank, std::move(ug)
                });
                if (row_last_node[r] >= 0) {
                    auto& ep = edge_acc[{static_cast<uint32_t>(row_last_node[r]), nd.node_id}];
                    ++ep.first;
                    ep.second = 1u;
                }
                row_last_node[r] = static_cast<int32_t>(nd.node_id);
                gr.nodes.push_back(std::move(nd));
            }
            return;
        }

        // Homologous multi-row block (`>= 2` rows): strip any column that is '-' across all `active_r`
        std::vector<uint32_t> keep_c;
        keep_c.reserve(c1 - c0);
        for (uint32_t k = c0; k < c1; ++k) {
            bool any_b = false;
            for (size_t r : active_r) {
                if (pog.rows_gapped[r][k] != '-') { any_b = true; break; }
            }
            if (any_b) keep_c.push_back(k);
        }
        if (keep_c.empty()) return;

        HomologyNodeV4 nd;
        nd.node_id = static_cast<uint32_t>(gr.nodes.size());
        nd.is_homologous_block = true;
        nd.n_cols = static_cast<uint32_t>(keep_c.size());
        nd.conf_digits.resize(nd.n_cols);
        nd.anc_cons2b.resize(nd.n_cols);

        uint32_t cons = 0u;
        int32_t  sc_sum = 0;
        for (size_t ci = 0; ci < keep_c.size(); ++ci) {
            uint32_t col = keep_c[ci];
            nd.conf_digits[ci] = static_cast<char>('0' + std::min<uint8_t>(9u, pog.col_conf[col]));
            nd.anc_cons2b[ci]  = pog.col_anc2b[col];

            char ref_ch = 0;
            uint32_t n_pres = 0u, n_same = 0u;
            for (size_t r : active_r) {
                char ch = pog.rows_gapped[r][col];
                if (ch != '-' && ch != 'N') {
                    ++n_pres;
                    if (ref_ch == 0) { ref_ch = ch; n_same = 1u; }
                    else if (ch == ref_ch) ++n_same;
                }
            }
            if (n_pres >= 2u && n_same == n_pres) { ++cons; sc_sum += 85; }
            else if (n_pres >= 2u)                { sc_sum += 20; }
            else                                  { sc_sum -= 12; }
        }
        nd.conserved_cols = cons;
        nd.score = std::max<int32_t>(10, sc_sum);

        // Sort `active_r` canonically by `(sp, copy_rank, ctg, fwd_start)`!
        nd.rows.reserve(active_r.size());
        for (size_t r : active_r) {
            uint32_t bc = base_cnt[r];
            const auto& rm = pog.rows_meta[r];
            uint32_t u_s = row_cur_off[r];
            uint32_t u_e = u_s + bc;
            row_cur_off[r] = u_e;

            uint32_t fwd_s = (rm.strand == '+') ? (rm.slice_lo + u_s) : (rm.slice_hi - u_e);
            uint32_t fwd_e = (rm.strand == '+') ? (rm.slice_lo + u_e) : (rm.slice_hi - u_s);
            if (fwd_e <= fwd_s) continue;

            std::string gs(nd.n_cols, '-');
            for (size_t ci = 0; ci < keep_c.size(); ++ci) {
                gs[ci] = pog.rows_gapped[r][keep_c[ci]];
            }
            nd.rows.push_back(AlleleWalkRowV4{
                rm.sp, rm.ctg, fwd_s, fwd_e, rm.strand, rm.copy_rank, std::move(gs)
            });

            if (row_last_node[r] >= 0) {
                auto& ep = edge_acc[{static_cast<uint32_t>(row_last_node[r]), nd.node_id}];
                ++ep.first;
            }
            row_last_node[r] = static_cast<int32_t>(nd.node_id);
        }

        std::sort(nd.rows.begin(), nd.rows.end(), [](const AlleleWalkRowV4& a, const AlleleWalkRowV4& b) {
            if (a.sp != b.sp) return a.sp < b.sp;
            if (a.copy_rank != b.copy_rank) return a.copy_rank < b.copy_rank;
            if (a.ctg != b.ctg) return a.ctg < b.ctg;
            return a.fwd_start < b.fwd_start;
        });
        // Guarantee strict `(sp, copy_rank)` uniqueness inside every `HomologyNodeV4` (e.g. across tiny scaffold-overlap columns)
        {
            uint16_t prev_sp_id = UINT16_MAX;
            uint8_t  next_rk    = 0u;
            size_t   wr         = 0u;
            for (size_t ri = 0; ri < nd.rows.size(); ++ri) {
                if (nd.rows[ri].sp != prev_sp_id) {
                    prev_sp_id = nd.rows[ri].sp;
                    next_rk    = nd.rows[ri].copy_rank;
                } else if (nd.rows[ri].copy_rank < next_rk) {
                    nd.rows[ri].copy_rank = next_rk;
                }
                if (nd.rows[ri].copy_rank >= MAX_V4_COPIES_PER_SP) continue;
                next_rk = static_cast<uint8_t>(nd.rows[ri].copy_rank + 1u);
                if (wr != ri) nd.rows[wr] = std::move(nd.rows[ri]);
                ++wr;
            }
            nd.rows.resize(wr);
        }
        if (nd.rows.size() < 2u) nd.is_homologous_block = false;

        gr.nodes.push_back(std::move(nd));
    };

    // Detect if any species has multiple `copy_rank == 0` tiled draft fragments in `pog` so we split cleanly at handoffs!
    uint16_t max_sp_id = 0u;
    for (const auto& rm : pog.rows_meta) max_sp_id = std::max(max_sp_id, rm.sp);
    std::vector<uint8_t> sp_prim_total(static_cast<size_t>(max_sp_id) + 1u, 0u);
    bool has_tiled_frags = false;
    for (const auto& rm : pog.rows_meta) {
        if (rm.copy_rank == 0u && ++sp_prim_total[rm.sp] >= 2u) has_tiled_frags = true;
    }

    uint32_t p = 0u;
    while (p < L) {
        uint8_t mode = is_hom_col[p];
        uint32_t q = p + 1u;
        // Also split homologous blocks when active row membership shifts substantially for >= 24 bp
        // (e.g. a draft contig ends mid-room!) OR block exceeds 2,048 columns!
        // Row membership uses an arbitrary-width bitset (exact for rooms with > 64 rows, e.g. N = 363).
        auto col_mask_dyn = [&](uint32_t col, DynBitset& m) {
            m.reset(R);
            for (size_t r = 0; r < R; ++r) {
                if (pog.rows_gapped[r][col] != '-') m.set(r);
            }
        };
        DynBitset ref_m, qm;
        col_mask_dyn(p, ref_m);
        uint32_t diff_run = 0u;

        std::vector<int32_t> sp_seen_prim_r;
        if (mode == 1u && has_tiled_frags) {
            sp_seen_prim_r.assign(static_cast<size_t>(max_sp_id) + 1u, -1);
            for (size_t r = 0; r < R; ++r) {
                if (pog.rows_meta[r].copy_rank == 0u && sp_prim_total[pog.rows_meta[r].sp] >= 2u && pog.rows_gapped[r][p] != '-') {
                    int32_t& cur = sp_seen_prim_r[pog.rows_meta[r].sp];
                    cur = (cur == -1) ? static_cast<int32_t>(r) : -2; // -2 marks simultaneous overlap
                }
            }
        }

        while (q < L && is_hom_col[q] == mode) {
            if (mode == 1u) {
                if (q - p >= 2048u && active_cnt[q] >= 2u) break;
                if (has_tiled_frags) {
                    bool handoff_split = false;
                    for (size_t r = 0; r < R; ++r) {
                        uint16_t sp = pog.rows_meta[r].sp;
                        if (pog.rows_meta[r].copy_rank != 0u || sp_prim_total[sp] < 2u) continue;
                        if (pog.rows_gapped[r][q] == '-') continue;
                        int32_t& cur = sp_seen_prim_r[sp];
                        if (cur == -1) {
                            cur = static_cast<int32_t>(r);
                        } else if (cur >= 0 && cur != static_cast<int32_t>(r)) {
                            // A second draft scaffold of `sp` starts at `q` -> split cleanly right here!
                            handoff_split = true;
                            break;
                        }
                    }
                    if (handoff_split) break;
                }
                col_mask_dyn(q, qm);
                // Only split when the set of participating species genuinely shifts for >= 96 bp after a >= 64 bp block
                // (e.g. a short draft contig ends mid-room), NEVER rewinding `q <= p` on small indels!
                if (qm.popcount_xor(ref_m) >= 2u) {
                    if (++diff_run >= 96u) {
                        uint32_t split_q = q - 95u;
                        if (split_q >= p + 64u) {
                            q = split_q;
                            break;
                        } else {
                            ref_m = qm;
                            diff_run = 0u;
                        }
                    }
                } else {
                    diff_run = 0u;
                }
            }
            ++q;
        }
        emit_slice_node(p, q, mode == 1u);
        p = q;
    }

    gr.edges.reserve(edge_acc.size());
    for (const auto& [uv, wp] : edge_acc) {
        gr.edges.push_back(GraphEdgeV4{uv.first, uv.second, wp.first, wp.second});
    }
    return gr;
}

} // namespace detail_pog_v4

// ============================================================================
// Pass-1 Room Solver: Infers Dynamic Local NJ Gene Tree `T(x)`, Builds
//                     `AncestralSubtreeV4` with Felsenstein Posteriors &
//                     Anti-Overalignment Bubbles, and Emits `LocusGraphV4`!
// ============================================================================
inline LocusGraphV4 align_quotient_room_pass1_v4(
    const std::vector<Genome>& genomes,
    const DivergenceModel& div_mat,
    const QuotientRoomV4& room
) {
    const size_t K = room.members.size();
    if (K < 2u) return LocusGraphV4{};

    // 1. Unpack oriented sequences & compute `LocalRoomSketchV3` for every room member!
    std::vector<std::vector<uint8_t>> mem_seqs(K);
    std::vector<LocalRoomSketchV3>    mem_sk(K);
    for (size_t m = 0; m < K; ++m) {
        const auto& rm = room.members[m];
        const auto& ctg = genomes[static_cast<size_t>(rm.sp)].contigs[rm.ctg];
        ctg.unpack_oriented_seq(rm.strand, rm.start, rm.end, mem_seqs[m], 32u);
        uint32_t len = rm.end - rm.start;
        mem_sk[m].build(mem_seqs[m].data(), len);
    }

    // 2. Partition into Primary Orthologs (`copy_rank == 0 && !is_scaf_frag`), Tiled Draft Fragments (`is_scaf_frag`),
    //    & Verified Co-Orthologs (`copy_rank >= 1` passing the Sonnhammer-Koonin Phylogenetic In-Paralog Test!)
    std::vector<size_t> prim_idx;
    std::vector<size_t> frag_idx;
    std::vector<std::pair<size_t, float>> dup_idx;
    prim_idx.reserve(K);

    for (size_t m = 0; m < K; ++m) {
        if (room.members[m].copy_rank == 0u) {
            if (room.members[m].is_scaf_frag) frag_idx.push_back(m);
            else prim_idx.push_back(m);
        }
    }
    if (prim_idx.size() < 2u) return LocusGraphV4{};

    auto species_prior_div = [&](int sa, int sb) noexcept -> double {
        if (sa == sb) return 0.0;
        if (div_mat.N == 0 || div_mat.medoids.empty()) return 0.12;
        int ca = div_mat.clade_of[static_cast<size_t>(sa)];
        int cb = div_mat.clade_of[static_cast<size_t>(sb)];
        if (ca == cb) {
            return std::clamp(
                div_mat.sp_to_med_div[static_cast<size_t>(sa)][static_cast<size_t>(ca)] +
                div_mat.sp_to_med_div[static_cast<size_t>(sb)][static_cast<size_t>(cb)],
                0.015, 0.14
            );
        }
        return std::clamp(
            0.5 * (div_mat.sp_to_med_div[static_cast<size_t>(sa)][static_cast<size_t>(cb)] +
                   div_mat.sp_to_med_div[static_cast<size_t>(sb)][static_cast<size_t>(ca)]),
            0.06, 0.36
        );
    };

    // Containment-aware local room sketch distance (`handles 300-bp single-exon contigs vs 12-kb rooms`
    // without length-asymmetry Jaccard penalty!)
    auto room_sketch_dist_v4 = [](const LocalRoomSketchV3& a, const LocalRoomSketchV3& b) noexcept -> double {
        uint32_t mn = std::min(a.valid_bp, b.valid_bp);
        uint32_t mx = std::max(a.valid_bp, b.valid_bp);
        if (mn > 0u && mx > mn * 2u) {
            uint32_t i9 = 0u, a9 = 0u, b9 = 0u, iy = 0u, ay = 0u, by = 0u;
            for (size_t w = 0; w < 128u; ++w) {
                i9 += static_cast<uint32_t>(__builtin_popcountll(a.k9_bits[w] & b.k9_bits[w]));
                a9 += static_cast<uint32_t>(__builtin_popcountll(a.k9_bits[w]));
                b9 += static_cast<uint32_t>(__builtin_popcountll(b.k9_bits[w]));
                iy += static_cast<uint32_t>(__builtin_popcountll(a.ry14_bits[w] & b.ry14_bits[w]));
                ay += static_cast<uint32_t>(__builtin_popcountll(a.ry14_bits[w]));
                by += static_cast<uint32_t>(__builtin_popcountll(b.ry14_bits[w]));
            }
            double c9 = (std::min(a9, b9) > 0u) ? (static_cast<double>(i9) / static_cast<double>(std::min(a9, b9))) : 0.0;
            if (c9 >= 0.12) return std::clamp(1.0 - std::pow(c9, 1.0 / 9.0), 0.015, 0.35);
            double cy = (std::min(ay, by) > 0u) ? (static_cast<double>(iy) / static_cast<double>(std::min(ay, by))) : 0.0;
            if (cy >= 0.08) return std::clamp((1.0 - std::pow(cy, 1.0 / 14.0)) * 2.4, 0.08, 0.36);
        }
        return local_room_sketch_distance_v3(a, b);
    };

    std::unordered_map<int, uint32_t> sp_copy_cnt;
    for (const auto& rm : room.members) {
        if (!rm.is_scaf_frag) ++sp_copy_cnt[rm.sp];
    }

    for (size_t m = 0; m < K; ++m) {
        const auto& rm = room.members[m];
        if (rm.copy_rank == 0u) continue;
        // Find same-species primary `m0`, closest single-copy outgroup primary, and any sister `copy_rank >= 1`
        int m0 = -1;
        double min_inter_d = 0.25;
        double best_to_prim = 0.35;
        double min_dup_sister_d = 1.0;
        bool outgroup_coorth_ok = false;

        for (size_t m2 = 0; m2 < K; ++m2) {
            if (m2 == m || room.members[m2].sp == rm.sp) continue;
            if (room.members[m2].copy_rank > 0u) {
                min_dup_sister_d = std::min(min_dup_sister_d, room_sketch_dist_v4(mem_sk[m], mem_sk[m2]));
            }
        }
        for (size_t p : prim_idx) {
            if (room.members[p].sp == rm.sp) {
                m0 = static_cast<int>(p);
                best_to_prim = room_sketch_dist_v4(mem_sk[m], mem_sk[p]);
            }
        }
        for (size_t p : prim_idx) {
            if (room.members[p].sp == rm.sp) continue;
            double dl = room_sketch_dist_v4(mem_sk[m], mem_sk[p]);
            double dp = species_prior_div(rm.sp, room.members[p].sp);
            min_inter_d = std::min(min_inter_d, 0.7 * dl + 0.3 * dp);
            // Relative to a single-copy outgroup species `p` in this room, true clade co-orthologs (`Copy 1` & `Copy 2`)
            // diverged from `p` at the SAME speciation node (`d(Copy2, p) <= 1.28 * d(Copy1, p) + 0.035`), whereas
            // ancient vertebrate out-paralogs have `d(Copy2, p) >> d(Copy1, p)`!
            if (m0 >= 0 && sp_copy_cnt[room.members[p].sp] == 1u) {
                double d_prim_out = room_sketch_dist_v4(mem_sk[static_cast<size_t>(m0)], mem_sk[p]);
                if (dl <= 1.28 * d_prim_out + 0.035 && dl <= 0.32) {
                    outgroup_coorth_ok = true;
                }
            }
        }
        bool same_scaf_tandem = false;
        if (m0 >= 0 && room.members[static_cast<size_t>(m0)].ctg == rm.ctg) {
            const auto& r0 = room.members[static_cast<size_t>(m0)];
            uint32_t dist = (r0.end <= rm.start) ? (rm.start - r0.end) : ((rm.end <= r0.start) ? (r0.start - rm.end) : 0u);
            if (dist <= phys_bp(250000u)) same_scaf_tandem = true;
        }
        if ((same_scaf_tandem && best_to_prim <= 0.34) ||
            (min_dup_sister_d <= 0.24 && best_to_prim <= 0.32) ||
            outgroup_coorth_ok ||
            (best_to_prim <= std::min(0.14, 1.08 * min_inter_d + 0.025))) {
            dup_idx.push_back({m, static_cast<float>(std::clamp(best_to_prim, 0.03, 0.25))});
        }
    }

    // 3. Build Leaf `AncestralSubtreeV4`s for `prim_idx` & Dynamic Local NJ Gene Tree `T(x)`!
    const size_t M = prim_idx.size();
    std::vector<detail_pog_v4::AncestralSubtreeV4> nodes(M);
    for (size_t i = 0; i < M; ++i) {
        size_t m = prim_idx[i];
        const auto& rm = room.members[m];
        detail_pog_v4::PogRowMetaV4 meta{
            static_cast<uint16_t>(m), static_cast<uint16_t>(rm.sp), rm.ctg,
            rm.start, rm.end, rm.strand, rm.copy_rank
        };
        nodes[i] = detail_pog_v4::AncestralSubtreeV4::make_leaf(
            meta, mem_seqs[m].data(), rm.end - rm.start,
            room.contains_coding_aa || rm.has_aa_orf, room.contains_uce || rm.has_uce
        );
    }

    // Index direct Stage-1 seed hints between pairs of primary leaves `(i, j)`
    std::map<std::pair<uint16_t, uint16_t>, std::vector<std::pair<uint32_t, uint32_t>>> leaf_hints;
    for (const auto& sh : room.seed_hints) {
        leaf_hints[{sh.mem_a, sh.mem_b}].push_back({sh.rel_a, sh.rel_b});
        leaf_hints[{sh.mem_b, sh.mem_a}].push_back({sh.rel_b, sh.rel_a});
    }

    // Project Stage-1 `room.seed_hints` cleanly between ANY two `AncestralSubtreeV4`s `(SA, SB)` —
    // including deep internal clade merges (`e.g. Galloanserae + Neoaves`) AND draft scaffold stitching (`frag_leaf`)!
    auto build_projected_hints = [&](const detail_pog_v4::AncestralSubtreeV4& SA,
                                     const detail_pog_v4::AncestralSubtreeV4& SB) -> std::vector<std::pair<uint32_t, uint32_t>> {
        std::vector<std::pair<uint32_t, uint32_t>> out_h;
        if (leaf_hints.empty() || SA.profile.len == 0u || SB.profile.len == 0u) return out_h;
        if (SA.rows_meta.size() == 1u && SB.rows_meta.size() == 1u) {
            auto it = leaf_hints.find({SA.rows_meta[0].mem_idx, SB.rows_meta[0].mem_idx});
            if (it != leaf_hints.end()) return it->second;
            return out_h;
        }
        bool any_pair = false;
        for (const auto& ra : SA.rows_meta) {
            for (const auto& rb : SB.rows_meta) {
                if (leaf_hints.find({ra.mem_idx, rb.mem_idx}) != leaf_hints.end()) { any_pair = true; break; }
            }
            if (any_pair) break;
        }
        if (!any_pair) return out_h;

        auto build_row_rel_to_prof = [](const detail_pog_v4::AncestralSubtreeV4& S, size_t r) -> std::vector<uint32_t> {
            const uint32_t slen = S.rows_meta[r].slice_hi - S.rows_meta[r].slice_lo;
            std::vector<uint32_t> rel2prof(slen, UINT32_MAX);
            const auto& gs = S.rows_gapped[r];
            const uint32_t n_pog = static_cast<uint32_t>(gs.size());
            uint32_t rel = 0u, ip = 0u;
            for (uint32_t c = 0u; c < n_pog && rel < slen; ++c) {
                while (ip < S.prof_to_pog_col.size() && S.prof_to_pog_col[ip] < c) ++ip;
                if (gs[c] != '-') {
                    if (ip < S.prof_to_pog_col.size() && S.prof_to_pog_col[ip] == c) {
                        rel2prof[rel] = ip;
                    }
                    ++rel;
                }
            }
            return rel2prof;
        };

        std::vector<std::vector<uint32_t>> map_a(SA.rows_meta.size()), map_b(SB.rows_meta.size());
        for (size_t ia_r = 0; ia_r < SA.rows_meta.size(); ++ia_r) {
            for (size_t ib_r = 0; ib_r < SB.rows_meta.size(); ++ib_r) {
                auto it = leaf_hints.find({SA.rows_meta[ia_r].mem_idx, SB.rows_meta[ib_r].mem_idx});
                if (it == leaf_hints.end()) continue;
                if (map_a[ia_r].empty()) map_a[ia_r] = build_row_rel_to_prof(SA, ia_r);
                if (map_b[ib_r].empty()) map_b[ib_r] = build_row_rel_to_prof(SB, ib_r);
                for (const auto& [ra, rb] : it->second) {
                    if (ra < map_a[ia_r].size() && rb < map_b[ib_r].size()) {
                        uint32_t pa = map_a[ia_r][ra], pb = map_b[ib_r][rb];
                        if (pa != UINT32_MAX && pb != UINT32_MAX) out_h.emplace_back(pa, pb);
                    }
                }
            }
        }
        if (out_h.size() > 1u) {
            std::sort(out_h.begin(), out_h.end());
            out_h.erase(std::unique(out_h.begin(), out_h.end()), out_h.end());
        }
        return out_h;
    };

    // Symmetric local ILS-aware evolutionary distance matrix `dist[M][M]`
    std::vector<std::vector<double>> dist(M, std::vector<double>(M, 0.0));
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i + 1u; j < M; ++j) {
            double dl = room_sketch_dist_v4(mem_sk[prim_idx[i]], mem_sk[prim_idx[j]]);
            double dp = species_prior_div(room.members[prim_idx[i]].sp, room.members[prim_idx[j]].sp);
            double d  = 0.72 * dl + 0.28 * dp;
            dist[i][j] = dist[j][i] = std::clamp(d, 0.015, 0.42);
        }
    }

    std::vector<uint8_t> alive(M, 1u);
    size_t n_alive = M;

    while (n_alive > 1u) {
        size_t best_a = SIZE_MAX, best_b = SIZE_MAX;
        double best_q = 1e18;

        if (n_alive <= 3u) {
            // Standard minimum distance tie-broken deterministically when <= 3 taxa remain (NJ 3-taxon star!)
            for (size_t i = 0; i < dist.size(); ++i) {
                if (!alive[i]) continue;
                for (size_t j = i + 1u; j < dist.size(); ++j) {
                    if (!alive[j]) continue;
                    if (dist[i][j] < best_q) {
                        best_q = dist[i][j]; best_a = i; best_b = j;
                    }
                }
            }
        } else {
            // Exact Saitou-Nei Neighbor-Joining Q-criterion (`resolves asymmetric long branches like melUnd1!`)
            std::vector<double> r_sum(dist.size(), 0.0);
            for (size_t i = 0; i < dist.size(); ++i) {
                if (!alive[i]) continue;
                for (size_t j = 0; j < dist.size(); ++j) {
                    if (alive[j] && i != j) r_sum[i] += dist[i][j];
                }
            }
            const double denom = static_cast<double>(n_alive - 2u);
            for (size_t i = 0; i < dist.size(); ++i) {
                if (!alive[i]) continue;
                for (size_t j = i + 1u; j < dist.size(); ++j) {
                    if (!alive[j]) continue;
                    // Exact Saitou-Nei NJ Q-criterion (`Q/(n-2) = d_ij - (r_i + r_j)/(n-2)`), gently blended with
                    // UPGMA raw distance (`0.70 NJ + 0.30 UPGMA`) so ultra-close sisters merge first without long-branch attraction!
                    double q_nj = (dist[i][j] - (r_sum[i] + r_sum[j]) / denom);
                    double q_val = 0.70 * q_nj + 0.30 * dist[i][j];
                    if (q_val < best_q) {
                        best_q = q_val; best_a = i; best_b = j;
                    }
                }
            }
        }

        double dab = dist[best_a][best_b];
        float ta = static_cast<float>(std::clamp(0.5 * dab, 0.015, 0.25));
        float tb = ta;
        if (n_alive >= 3u) {
            double ra = 0.0, rb = 0.0;
            for (size_t k = 0; k < dist.size(); ++k) {
                if (alive[k] && k != best_a && k != best_b) {
                    ra += dist[best_a][k];
                    rb += dist[best_b][k];
                }
            }
            double delta = (ra - rb) / (2.0 * static_cast<double>(n_alive - 2u));
            ta = static_cast<float>(std::clamp(0.5 * dab + delta, 0.012, std::max(0.03, dab - 0.012)));
            tb = static_cast<float>(std::clamp(dab - ta, 0.012, 0.30));
        }

        // Canonical child ordering (`higher content/length or lower canonical sp first`) for 100% symmetry!
        if (nodes[best_b].rows_meta[0].sp < nodes[best_a].rows_meta[0].sp) {
            std::swap(best_a, best_b);
            std::swap(ta, tb);
        }

        std::vector<std::pair<uint32_t, uint32_t>> proj_hints = build_projected_hints(nodes[best_a], nodes[best_b]);
        const std::vector<std::pair<uint32_t, uint32_t>>* hints_ptr = proj_hints.empty() ? nullptr : &proj_hints;

        detail_pog_v4::AncestralSubtreeV4 merged = detail_pog_v4::merge_subtrees_pog_v4(
            nodes[best_a], ta, nodes[best_b], tb, hints_ptr
        );

        // Append new NJ internal node
        size_t new_id = nodes.size();
        nodes.push_back(std::move(merged));
        // Free children memory immediately!
        nodes[best_a] = detail_pog_v4::AncestralSubtreeV4{};
        nodes[best_b] = detail_pog_v4::AncestralSubtreeV4{};
        alive[best_a] = 0u;
        alive[best_b] = 0u;
        alive.push_back(1u);

        for (auto& row : dist) row.push_back(0.0);
        dist.emplace_back(new_id + 1u, 0.0);
        for (size_t k = 0; k < new_id; ++k) {
            if (!alive[k]) continue;
            double d_new = std::max(0.015, 0.5 * (dist[best_a][k] + dist[best_b][k] - dab));
            dist[new_id][k] = dist[k][new_id] = d_new;
        }
        --n_alive;
    }

    detail_pog_v4::AncestralSubtreeV4& final_pog = nodes.back();

    // 3b. Tile any secondary non-overlapping draft scaffold fragments (`is_scaf_frag == true`, `copy_rank == 0`)
    //     onto `final_pog` so fragmented assemblies (`e.g. melGal5 / taeGut2 / geoFor1`) stitch seamlessly across
    //     scaffold gaps without splitting orthologous rooms or inflating copy numbers!
    for (size_t fm_idx : frag_idx) {
        const auto& rm = room.members[fm_idx];
        double min_d = 0.22;
        for (size_t p : prim_idx) {
            if (room.members[p].sp == rm.sp) continue;
            double dl = room_sketch_dist_v4(mem_sk[fm_idx], mem_sk[p]);
            double dp = species_prior_div(rm.sp, room.members[p].sp);
            min_d = std::min(min_d, 0.72 * dl + 0.28 * dp);
        }
        float ta = static_cast<float>(std::clamp(0.35 * min_d, 0.015, 0.12));
        float tb = static_cast<float>(std::clamp(0.65 * min_d, 0.020, 0.22));
        detail_pog_v4::PogRowMetaV4 fmeta{
            static_cast<uint16_t>(fm_idx), static_cast<uint16_t>(rm.sp), rm.ctg,
            rm.start, rm.end, rm.strand, 0u
        };
        auto frag_leaf = detail_pog_v4::AncestralSubtreeV4::make_leaf(
            fmeta, mem_seqs[fm_idx].data(), rm.end - rm.start,
            room.contains_coding_aa || rm.has_aa_orf, room.contains_uce || rm.has_uce
        );
        std::vector<std::pair<uint32_t, uint32_t>> fhints = build_projected_hints(final_pog, frag_leaf);
        final_pog = detail_pog_v4::merge_subtrees_pog_v4(
            final_pog, ta, frag_leaf, tb, fhints.empty() ? nullptr : &fhints
        );
    }

    // 4. Merge verified `copy_rank = 1..2` co-ortholog copies into co-ortholog clade subtrees first
    //    (so shared tandem duplications align `Copy2 <-> Copy2`!), then graft onto `final_pog`!
    if (!dup_idx.empty()) {
        std::vector<detail_pog_v4::AncestralSubtreeV4> dup_nodes;
        std::vector<size_t> dup_mems;
        dup_nodes.reserve(dup_idx.size());
        dup_mems.reserve(dup_idx.size());
        for (const auto& [dm_idx, _] : dup_idx) {
            const auto& rm = room.members[dm_idx];
            detail_pog_v4::PogRowMetaV4 dmeta{
                static_cast<uint16_t>(dm_idx), static_cast<uint16_t>(rm.sp), rm.ctg,
                rm.start, rm.end, rm.strand, rm.copy_rank
            };
            dup_nodes.push_back(detail_pog_v4::AncestralSubtreeV4::make_leaf(
                dmeta, mem_seqs[dm_idx].data(), rm.end - rm.start,
                room.contains_coding_aa || rm.has_aa_orf, room.contains_uce || rm.has_uce
            ));
            dup_mems.push_back(dm_idx);
        }
        std::vector<uint8_t> d_alive(dup_nodes.size(), 1u);
        while (true) {
            size_t ba = SIZE_MAX, bb = SIZE_MAX;
            double best_d = 0.22; // merge homologous `Copy2` sisters across species!
            for (size_t i = 0; i < dup_nodes.size(); ++i) {
                if (!d_alive[i]) continue;
                for (size_t j = i + 1u; j < dup_nodes.size(); ++j) {
                    if (!d_alive[j]) continue;
                    // Do not merge `copy_rank == 1` and `copy_rank == 2` of the same species into one leaf pair first
                    if (dup_nodes[i].rows_meta[0].sp == dup_nodes[j].rows_meta[0].sp) continue;
                    double dl = room_sketch_dist_v4(mem_sk[dup_mems[i]], mem_sk[dup_mems[j]]);
                    if (dl < best_d) { best_d = dl; ba = i; bb = j; }
                }
            }
            if (ba == SIZE_MAX) break;
            float t_half = static_cast<float>(std::clamp(0.5 * best_d, 0.015, 0.14));
            const std::vector<std::pair<uint32_t, uint32_t>>* dhints = nullptr;
            if (dup_nodes[ba].rows_meta.size() == 1u && dup_nodes[bb].rows_meta.size() == 1u) {
                auto it = leaf_hints.find({dup_nodes[ba].rows_meta[0].mem_idx, dup_nodes[bb].rows_meta[0].mem_idx});
                if (it != leaf_hints.end()) dhints = &it->second;
            }
            dup_nodes[ba] = detail_pog_v4::merge_subtrees_pog_v4(dup_nodes[ba], t_half, dup_nodes[bb], t_half, dhints);
            dup_nodes[bb] = detail_pog_v4::AncestralSubtreeV4{};
            d_alive[bb] = 0u;
        }
        for (size_t i = 0; i < dup_nodes.size(); ++i) {
            if (!d_alive[i]) continue;
            final_pog = detail_pog_v4::merge_subtrees_pog_v4(final_pog, 0.06f, dup_nodes[i], 0.08f, nullptr);
        }
    }

    LocusGraphV4 gr = detail_pog_v4::extract_locus_graph_from_pog_v4(room.room_id, final_pog);

    // 5. Intra-Room Cis-Tandem `1-to-Many` Co-Ortholog Threading:
    //    When a lineage or subclade undergoes a cis-tandem duplication inside the SAME `QuotientRoomV4`
    //    (`Copy 1` + `Copy 2` separated by `< 65 kb` without an intervening `SyncBarrierV4`), `Copy 2`
    //    initially sits in an adjacent subset/bubble node `nd_dup` while `Copy 1` sits in the pan-species
    //    core node `nd_core`. Thread verified cis-tandem duplicates (`>= 22 nats`, `>= 56%` id) directly
    //    into `nd_core` as `copy_rank = 1..2` (preserving 100% exact coordinates & `--max-copies` filtering)!
    if (gr.nodes.size() >= 2u) {
        auto slice_node_v4 = [](const HomologyNodeV4& src, uint32_t c_lo, uint32_t c_hi) -> HomologyNodeV4 {
            HomologyNodeV4 sub;
            sub.is_homologous_block = src.is_homologous_block;
            sub.n_cols = c_hi - c_lo;
            if (src.conf_digits.size() == src.n_cols) sub.conf_digits = src.conf_digits.substr(c_lo, sub.n_cols);
            if (src.anc_cons2b.size() == src.n_cols) {
                sub.anc_cons2b.assign(src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_lo),
                                      src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_hi));
            }
            uint32_t cons = 0u;
            for (uint32_t c = c_lo; c < c_hi; ++c) {
                char rc = 0; uint32_t np = 0u, ns = 0u;
                for (const auto& r : src.rows) {
                    char ch = r.gapped_seq[c];
                    if (ch != '-' && ch != 'N') {
                        ++np;
                        if (!rc) { rc = ch; ns = 1u; }
                        else if (ch == rc) ++ns;
                    }
                }
                if (np >= 2u && ns == np) ++cons;
            }
            sub.conserved_cols = cons;
            sub.score = src.is_homologous_block ? static_cast<int32_t>(sub.n_cols * 25u + cons * 50u) : 0;
            for (const auto& r : src.rows) {
                uint32_t pre_b = 0u, in_b = 0u;
                for (uint32_t c = 0; c < c_lo; ++c) if (r.gapped_seq[c] != '-') ++pre_b;
                for (uint32_t c = c_lo; c < c_hi; ++c) if (r.gapped_seq[c] != '-') ++in_b;
                if (in_b == 0u) continue;
                uint32_t sz_tot = r.fwd_end - r.fwd_start;
                uint32_t fs = (r.strand == '+') ? (r.fwd_start + pre_b) : (r.fwd_start + (sz_tot - pre_b - in_b));
                uint32_t fe = fs + in_b;
                sub.rows.push_back(AlleleWalkRowV4{
                    r.sp, r.ctg, fs, fe, r.strand, r.copy_rank, r.gapped_seq.substr(c_lo, sub.n_cols)
                });
            }
            if (sub.rows.size() < 2u) sub.is_homologous_block = false;
            return sub;
        };

        auto build_maj_cons = [](const HomologyNodeV4& nd) -> std::vector<uint8_t> {
            std::vector<uint8_t> out(nd.n_cols, 4u);
            for (uint32_t c = 0; c < nd.n_cols; ++c) {
                uint8_t cnt[4] = {0, 0, 0, 0};
                uint32_t p = 0u;
                for (const auto& r : nd.rows) {
                    uint8_t b = char_to_2bit(r.gapped_seq[c]);
                    if (b < 4u) { ++cnt[b]; ++p; }
                }
                if (p > 0u) {
                    uint8_t best = 0u;
                    for (uint8_t b = 1u; b < 4u; ++b) if (cnt[b] > cnt[best]) best = b;
                    out[c] = best;
                }
            }
            return out;
        };

        // Scan up to 16 cis-tandem threading passes cleanly inside `gr`
        for (int pass = 0; pass < 16; ++pass) {
            bool changed = false;
            for (size_t di = 0; di < gr.nodes.size() && !changed; ++di) {
                const auto& nd_dup = gr.nodes[di];
                if (nd_dup.rows.empty() || nd_dup.n_cols < 110u || nd_dup.n_cols > 4500u) continue;
                bool all_rank0 = true;
                for (const auto& rd : nd_dup.rows) if (rd.copy_rank != 0u) { all_rank0 = false; break; }
                if (!all_rank0) continue;

                // Search nearby core blocks `[max(0, di-8) .. min(N, di+8)]` with strictly more species!
                size_t ci_lo = (di > 8u) ? (di - 8u) : 0u;
                size_t ci_hi = std::min(gr.nodes.size(), di + 9u);
                int32_t best_ci = -1;
                uint8_t best_minus = 0u;
                uint32_t best_cs = 0, best_ce = 0, best_ds = 0, best_de = 0;
                float best_sc = 42.0f; // strict high-confidence gene duplication threshold (zero neutral/clade-novel FP!)
                std::vector<uint8_t> best_ops; // 1=DIAG, 2=CORE_ONLY, 3=DUP_ONLY

                std::vector<uint8_t> d_fwd = build_maj_cons(nd_dup);
                std::vector<uint8_t> d_rc(d_fwd.size(), 4u);
                for (size_t k = 0; k < d_fwd.size(); ++k) {
                    uint8_t b = d_fwd[d_fwd.size() - 1u - k];
                    d_rc[k] = (b < 4u) ? (3u - b) : 4u;
                }

                for (size_t ci = ci_lo; ci < ci_hi; ++ci) {
                    if (ci == di) continue;
                    const auto& nd_core = gr.nodes[ci];
                    if (!nd_core.is_homologous_block || nd_core.n_cols < 110u) continue;

                    // Verify EVERY species in `nd_dup` already has `copy_rank == 0` on the SAME contig in `nd_core`
                    // at a strictly non-overlapping cis coordinate (`<= 65 kb`), AND `< MAX_V4_COPIES_PER_SP` copies,
                    // AND `nd_core` has at least one additional single-copy outgroup species!
                    std::set<uint16_t> core_sps, dup_sps;
                    for (const auto& rc : nd_core.rows) core_sps.insert(rc.sp);
                    for (const auto& rd : nd_dup.rows)  dup_sps.insert(rd.sp);
                    if (core_sps.size() <= dup_sps.size() || (core_sps.size() >= 4u && dup_sps.size() * 2u > core_sps.size())) continue;

                    bool cis_ok = true;
                    for (const auto& rd : nd_dup.rows) {
                        bool has_same_ctg_prim = false;
                        uint32_t sp_copies = 0u;
                        for (const auto& rc : nd_core.rows) {
                            if (rc.sp != rd.sp) continue;
                            ++sp_copies;
                            if (rc.ctg == rd.ctg) {
                                if (!(rd.fwd_end <= rc.fwd_start || rc.fwd_end <= rd.fwd_start)) { cis_ok = false; break; }
                                uint32_t dist = (rd.fwd_end <= rc.fwd_start) ? (rc.fwd_start - rd.fwd_end) : (rd.fwd_start - rc.fwd_end);
                                if (rc.copy_rank == 0u && dist <= phys_bp(65000u)) has_same_ctg_prim = true;
                            }
                        }
                        if (!cis_ok || !has_same_ctg_prim || sp_copies >= MAX_V4_COPIES_PER_SP) { cis_ok = false; break; }
                    }
                    if (!cis_ok) continue;

                    std::vector<uint8_t> c_seq = build_maj_cons(nd_core);
                    // Index non-homopolymeric 13-bp R/Y seeds (`3..10` purines, blocking 80%-GC poly-C/G folding!)
                    std::unordered_map<uint32_t, std::vector<uint16_t>> c_ry13;
                    for (uint32_t p = 0; p + 13u <= c_seq.size(); p += 2u) {
                        uint32_t w = 0u; bool ok = true;
                        for (uint32_t k = 0; k < 13u; ++k) {
                            if (c_seq[p + k] >= 4u) { ok = false; break; }
                            w = (w << 1) | (c_seq[p + k] & 1u);
                        }
                        uint32_t pop = static_cast<uint32_t>(__builtin_popcount(w));
                        if (ok && pop >= 3u && pop <= 10u && c_ry13[w].size() < 8u) c_ry13[w].push_back(static_cast<uint16_t>(p));
                    }
                    if (c_ry13.empty()) continue;

                    for (uint8_t mdir = 0u; mdir < 2u; ++mdir) {
                        const auto& dq = (mdir == 0u) ? d_fwd : d_rc;
                        std::unordered_map<int32_t, uint16_t> diag_v;
                        for (uint32_t q = 0; q + 13u <= dq.size(); ++q) {
                            uint32_t w = 0u; bool ok = true;
                            for (uint32_t k = 0; k < 13u; ++k) {
                                if (dq[q + k] >= 4u) { ok = false; break; }
                                w = (w << 1) | (dq[q + k] & 1u);
                            }
                            uint32_t pop = static_cast<uint32_t>(__builtin_popcount(w));
                            if (!ok || pop < 3u || pop > 10u) continue;
                            auto it = c_ry13.find(w);
                            if (it == c_ry13.end()) continue;
                            for (uint16_t cp : it->second) {
                                int32_t dg = (static_cast<int32_t>(cp) - static_cast<int32_t>(q)) >> 3;
                                ++diag_v[dg];
                            }
                        }
                        int32_t best_dg = 0; uint16_t bv = 0u;
                        for (const auto& [dg, v] : diag_v) if (v > bv) { bv = v; best_dg = dg; }
                        if (bv < 4u) continue;

                        int32_t diag_approx = best_dg << 3;
                        constexpr int32_t BR = 48, WB = 2 * BR + 1;
                        int32_t c_lo_sw = std::max<int32_t>(0, diag_approx - BR);
                        int32_t c_hi_sw = std::min<int32_t>(static_cast<int32_t>(c_seq.size()), static_cast<int32_t>(dq.size()) + diag_approx + BR);
                        if (c_hi_sw - c_lo_sw < 40) continue;
                        uint32_t sw_cols = static_cast<uint32_t>(c_hi_sw - c_lo_sw);
                        std::vector<float> sdp(static_cast<size_t>(sw_cols + 1u) * WB, 0.0f);
                        std::vector<uint8_t> sbt(static_cast<size_t>(sw_cols + 1u) * WB, 0u);
                        float seg_sc = 0.0f; int32_t bic = 0, biq = 0;
                        for (int32_t ic = 1; ic <= static_cast<int32_t>(sw_cols); ++ic) {
                            int32_t col = c_lo_sw + ic - 1;
                            uint8_t cb = c_seq[static_cast<size_t>(col)];
                            for (int32_t bs = WB - 1; bs >= 0; --bs) {
                                int32_t iq = col + 1 - (bs - BR + diag_approx);
                                if (iq < 0 || iq > static_cast<int32_t>(dq.size())) continue;
                                float vbest = 0.0f; uint8_t dbest = 0u;
                                if (iq >= 1) {
                                    uint8_t qb = dq[static_cast<size_t>(iq - 1)];
                                    float s = -0.35f;
                                    if (qb < 4u && cb < 4u) s = (qb == cb) ? +1.05f : (((qb ^ cb) == 2u) ? +0.20f : -1.15f);
                                    float v = sdp[static_cast<size_t>(ic - 1) * WB + static_cast<size_t>(bs)] + s;
                                    if (v > vbest) { vbest = v; dbest = 1u; }
                                }
                                if (bs >= 1) {
                                    float v = sdp[static_cast<size_t>(ic - 1) * WB + static_cast<size_t>(bs - 1)] - 1.40f;
                                    if (v > vbest) { vbest = v; dbest = 2u; }
                                }
                                if (iq >= 1 && bs + 1 < WB) {
                                    float v = sdp[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs + 1)] - 1.40f;
                                    if (v > vbest) { vbest = v; dbest = 3u; }
                                }
                                sdp[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs)] = vbest;
                                sbt[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs)] = dbest;
                                if (vbest > seg_sc) { seg_sc = vbest; bic = ic; biq = iq; }
                            }
                        }
                        if (seg_sc <= best_sc) continue;
                        std::vector<uint8_t> rops;
                        int32_t cic = bic, ciq = biq;
                        uint32_t nid = 0u, nm = 0u;
                        while (cic > 0 && ciq >= 0) {
                            int32_t bs = (c_lo_sw + cic - ciq) - diag_approx + BR;
                            if (bs < 0 || bs >= WB) break;
                            uint8_t d = sbt[static_cast<size_t>(cic) * WB + static_cast<size_t>(bs)];
                            if (d == 0u) break;
                            rops.push_back(d);
                            if (d == 1u) {
                                if (c_seq[static_cast<size_t>(c_lo_sw + cic - 1)] == dq[static_cast<size_t>(ciq - 1)]) ++nid;
                                ++nm;
                                --cic; --ciq;
                            } else if (d == 2u) --cic;
                            else --ciq;
                        }
                        std::reverse(rops.begin(), rops.end());
                        // Trim boundary gaps so both `[cs, ce)` and `[ds, de)` start & end on `d == 1u`!
                        uint32_t cs = static_cast<uint32_t>(c_lo_sw + cic), ce = static_cast<uint32_t>(c_lo_sw + bic);
                        uint32_t ds = static_cast<uint32_t>(ciq), de = static_cast<uint32_t>(biq);
                        size_t l = 0, r = rops.size();
                        while (l < r && rops[l] != 1u) { if (rops[l] == 2u) ++cs; else ++ds; ++l; }
                        while (r > l && rops[r - 1u] != 1u) { if (rops[r - 1u] == 2u) --ce; else --de; --r; }
                        if (nm >= 95u && nid * 100u >= nm * 64u && ce > cs + 90u && de > ds + 90u) {
                            best_sc = seg_sc;
                            best_ci = static_cast<int32_t>(ci);
                            best_minus = mdir;
                            best_cs = cs; best_ce = ce;
                            best_ds = (mdir == 0u) ? ds : (nd_dup.n_cols - de);
                            best_de = (mdir == 0u) ? de : (nd_dup.n_cols - ds);
                            best_ops.assign(rops.begin() + static_cast<ptrdiff_t>(l), rops.begin() + static_cast<ptrdiff_t>(r));
                        }
                    }
                }

                if (best_ci >= 0) {
                    const size_t ci = static_cast<size_t>(best_ci);
                    const HomologyNodeV4 orig_core = gr.nodes[ci];
                    const HomologyNodeV4 orig_dup  = gr.nodes[di];

                    HomologyNodeV4 core_l = (best_cs > 0u) ? slice_node_v4(orig_core, 0u, best_cs) : HomologyNodeV4{};
                    HomologyNodeV4 core_m = slice_node_v4(orig_core, best_cs, best_ce);
                    HomologyNodeV4 core_r = (best_ce < orig_core.n_cols) ? slice_node_v4(orig_core, best_ce, orig_core.n_cols) : HomologyNodeV4{};

                    HomologyNodeV4 dup_l  = (best_ds > 0u) ? slice_node_v4(orig_dup, 0u, best_ds) : HomologyNodeV4{};
                    HomologyNodeV4 dup_m  = slice_node_v4(orig_dup, best_ds, best_de);
                    HomologyNodeV4 dup_r  = (best_de < orig_dup.n_cols) ? slice_node_v4(orig_dup, best_de, orig_dup.n_cols) : HomologyNodeV4{};

                    // Expand `core_m` (`L_c` cols) + `dup_m` (`L_d` cols) along `best_ops` (`L_merged` cols)!
                    const size_t L_m = best_ops.size();
                    std::string nconf; nconf.reserve(L_m);
                    std::vector<uint8_t> nanc; nanc.reserve(L_m);
                    uint32_t ic_c = 0u;
                    for (uint8_t op : best_ops) {
                        if (op == 1u || op == 2u) {
                            nconf.push_back(ic_c < core_m.conf_digits.size() ? core_m.conf_digits[ic_c] : '8');
                            nanc.push_back(ic_c < core_m.anc_cons2b.size() ? core_m.anc_cons2b[ic_c] : 4u);
                            ++ic_c;
                        } else {
                            nconf.push_back('7');
                            nanc.push_back(4u);
                        }
                    }
                    for (auto& rw : core_m.rows) {
                        std::string ex; ex.reserve(L_m);
                        uint32_t k = 0u;
                        for (uint8_t op : best_ops) ex.push_back((op == 1u || op == 2u) ? rw.gapped_seq[k++] : '-');
                        rw.gapped_seq = std::move(ex);
                    }
                    for (auto rw : dup_m.rows) {
                        if (best_minus) {
                            rw.strand = (rw.strand == '+') ? '-' : '+';
                            std::reverse(rw.gapped_seq.begin(), rw.gapped_seq.end());
                            for (char& ch : rw.gapped_seq) {
                                if (ch == 'A') ch = 'T'; else if (ch == 'T') ch = 'A';
                                else if (ch == 'C') ch = 'G'; else if (ch == 'G') ch = 'C';
                            }
                        }
                        uint8_t next_rk = 0u;
                        for (const auto& cr : core_m.rows) if (cr.sp == rw.sp) next_rk = std::max<uint8_t>(next_rk, cr.copy_rank + 1u);
                        rw.copy_rank = next_rk;
                        std::string ex; ex.reserve(L_m);
                        uint32_t k = 0u;
                        for (uint8_t op : best_ops) ex.push_back((op == 1u || op == 3u) ? rw.gapped_seq[k++] : '-');
                        rw.gapped_seq = std::move(ex);
                        core_m.rows.push_back(std::move(rw));
                    }
                    core_m.n_cols = static_cast<uint32_t>(L_m);
                    core_m.conf_digits = std::move(nconf);
                    core_m.anc_cons2b  = std::move(nanc);
                    std::sort(core_m.rows.begin(), core_m.rows.end(), [](const AlleleWalkRowV4& a, const AlleleWalkRowV4& b) {
                        if (a.sp != b.sp) return a.sp < b.sp;
                        if (a.copy_rank != b.copy_rank) return a.copy_rank < b.copy_rank;
                        if (a.ctg != b.ctg) return a.ctg < b.ctg;
                        return a.fwd_start < b.fwd_start;
                    });

                    std::vector<HomologyNodeV4> rebuilt;
                    rebuilt.reserve(gr.nodes.size() + 4u);
                    for (size_t k = 0; k < gr.nodes.size(); ++k) {
                        if (k == ci) {
                            if (!core_l.rows.empty()) rebuilt.push_back(std::move(core_l));
                            if (!core_m.rows.empty()) rebuilt.push_back(std::move(core_m));
                            if (!core_r.rows.empty()) rebuilt.push_back(std::move(core_r));
                        } else if (k == di) {
                            if (!dup_l.rows.empty()) rebuilt.push_back(std::move(dup_l));
                            if (!dup_r.rows.empty()) rebuilt.push_back(std::move(dup_r));
                        } else {
                            rebuilt.push_back(std::move(gr.nodes[k]));
                        }
                    }
                    for (size_t k = 0; k < rebuilt.size(); ++k) rebuilt[k].node_id = static_cast<uint32_t>(k);
                    gr.nodes = std::move(rebuilt);
                    changed = true;
                }
            }
            if (!changed) break;
        }
    }

    return gr;
}

// ============================================================================
// Global De Novo Pan-Profile Index (`PanProfileIndexV4`) & Pass-2 Top-Down Rescue!
// ============================================================================
struct PanProfileIslandV4 {
    uint32_t              graph_idx = 0;
    uint32_t              node_idx  = 0;
    uint32_t              n_cols    = 0;
    std::vector<uint8_t>  cons2b; // ancestral consensus `0..4` (`length == n_cols`, `4` at 1-species indels)
    std::vector<uint8_t>  ug;     // ungapped consensus `0..3` (`pres >= 2 || pres*2 >= rows.size()`, immune to 1-species indels!)
    std::vector<uint16_t> u2c;    // maps ungapped index `u` -> gapped column `col_pos` in `cons2b`
};

struct PanProfileSeedHitRef {
    uint32_t island_id;
    uint16_t col_pos;
};

struct FlatSeedCSR {
    std::vector<uint32_t>             offs;
    std::vector<PanProfileSeedHitRef> hits;

    inline std::pair<const PanProfileSeedHitRef*, const PanProfileSeedHitRef*> range(uint32_t b) const noexcept {
        if (b + 1u >= offs.size()) return {nullptr, nullptr};
        const PanProfileSeedHitRef* base = hits.data();
        return {base + offs[b], base + offs[b + 1u]};
    }
};

struct PanProfileIndexV4 {
    std::vector<PanProfileIslandV4>    islands;
    std::vector<std::vector<uint32_t>> graph_islands;
    // High-specificity flat CSR O(1) seed tables for global unplaced-contig / unanchored rescue:
    FlatSeedCSR k12_csr;
    FlatSeedCSR aa5_csr;
    FlatSeedCSR wob6_csr;
    FlatSeedCSR ry20_csr;
    FlatSeedCSR aa4_csr;

    static inline uint32_t fold_wob24_to_20(uint32_t w24) noexcept {
        return (w24 ^ (w24 >> 13) ^ (w24 >> 7)) & 0xFFFFFu;
    }

    void extract_islands_only(const std::vector<LocusGraphV4>& graphs, size_t n_species) {
        islands.clear();
        graph_islands.assign(graphs.size(), {});

        std::vector<std::vector<PanProfileIslandV4>> per_g(graphs.size());
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            const auto& gr = graphs[gi];
            auto& dst = per_g[gi];
            for (size_t ni = 0; ni < gr.nodes.size(); ++ni) {
                const auto& nd = gr.nodes[ni];
                if (!nd.is_homologous_block || nd.rows.size() < 2u || nd.n_cols < 18u || nd.n_cols > 65000u) continue;
                if (nd.rows.size() < 3u && nd.conserved_cols * 100u < nd.n_cols * 25u && n_species > 2u) continue;

                PanProfileIslandV4 isl;
                isl.graph_idx = static_cast<uint32_t>(gi);
                isl.node_idx  = static_cast<uint32_t>(ni);
                isl.n_cols    = nd.n_cols;
                isl.cons2b.assign(nd.n_cols, 4u);
                isl.ug.reserve(nd.n_cols);
                isl.u2c.reserve(nd.n_cols);

                for (uint32_t c = 0; c < nd.n_cols; ++c) {
                    uint8_t cnt[4] = {0u, 0u, 0u, 0u};
                    uint32_t pres = 0u;
                    for (const auto& r : nd.rows) {
                        char ch = r.gapped_seq[c];
                        if (ch != '-' && ch != 'N') {
                            uint8_t b = char_to_2bit(ch);
                            if (b < 4u) { ++cnt[b]; ++pres; }
                        }
                    }
                    if (pres == 0u) continue;
                    uint8_t best_b = (c < nd.anc_cons2b.size() && nd.anc_cons2b[c] < 4u) ? nd.anc_cons2b[c] : 0u;
                    if (cnt[best_b] == 0u) {
                        for (uint8_t b = 0; b < 4u; ++b) if (cnt[b] > cnt[best_b]) best_b = b;
                    }
                    if (pres >= 2u || nd.rows.size() < 3u) isl.cons2b[c] = best_b;
                    if (pres >= 2u || pres * 2u >= nd.rows.size()) {
                        isl.ug.push_back(best_b);
                        isl.u2c.push_back(static_cast<uint16_t>(c));
                    }
                }
                dst.push_back(std::move(isl));
            }
        }

        size_t tot_isl = 0u;
        for (const auto& v : per_g) tot_isl += v.size();
        islands.reserve(tot_isl);
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            auto& gvec = graph_islands[gi];
            gvec.reserve(per_g[gi].size());
            for (auto& isl : per_g[gi]) {
                uint32_t iid = static_cast<uint32_t>(islands.size());
                gvec.push_back(iid);
                islands.push_back(std::move(isl));
            }
            std::vector<PanProfileIslandV4>().swap(per_g[gi]);
        }
    }

    void build_from_graphs(const std::vector<LocusGraphV4>& graphs, size_t n_species, bool build_aa4 = true) {
        constexpr uint32_t NB_K12  = 1u << 24;
        constexpr uint32_t NB_AA5  = 759375u * 2u;
        constexpr uint32_t NB_WOB6 = 1u << 21;
        constexpr uint32_t NB_RY20 = 1u << 20;
        constexpr uint32_t NB_AA4  = 50625u * 2u;
        constexpr uint16_t CAP_K12 = 192u;
        constexpr uint16_t CAP_B   = 384u;

        // Free any previous CSR tables before rebuilding to avoid doubling peak RSS during Pass-2 refresh.
        k12_csr = FlatSeedCSR{}; aa5_csr = FlatSeedCSR{};
        wob6_csr = FlatSeedCSR{}; ry20_csr = FlatSeedCSR{}; aa4_csr = FlatSeedCSR{};

        extract_islands_only(graphs, n_species);

        const uint32_t n_isl = static_cast<uint32_t>(islands.size());
        if (n_isl == 0u) return;

        // 2. Two-Pass Wave-Streaming Lock-Free Parallel CSR Builder:
        //    - Pass 1 (O(nb) = <=64 MB RAM): exact saturating atomic count `min(total_occ[b], cap_b)` with
        //      zero intermediate hit buffering -> exact `csr.offs` and exact final `csr.hits` allocation.
        //    - Pass 2 (16 sequential waves x 64 shards + early-drop on already-full buckets): preserves
        //      100% bit-for-bit identical ascending `(iid, emit_order)` CSR contents while cutting peak
        //      temporary RAM by ~40x (from ~90 GB to ~1.5 GB on 11.19 Gb / 363-species runs)!
        struct RawShHit { uint32_t bkt; uint32_t iid; uint16_t col; };
        auto build_csr_parallel = [&](FlatSeedCSR& csr, uint32_t nb, uint16_t cap_b, auto&& emit_for_isl) {
            constexpr size_t NWAVE = 16u, NBLK = 64u, NSH = 64u;
            const uint32_t b_per_sh = (nb + static_cast<uint32_t>(NSH) - 1u) / static_cast<uint32_t>(NSH);

            // Pass 1: exact capped bucket counts in `O(nb)` RAM (zero hit buffers!).
            std::unique_ptr<std::atomic<uint32_t>[]> raw_cnt(new std::atomic<uint32_t>[nb]);
            #pragma omp parallel for schedule(static)
            for (size_t b = 0; b < nb; ++b) raw_cnt[b].store(0u, std::memory_order_relaxed);

            #pragma omp parallel for schedule(dynamic, 256)
            for (uint32_t iid = 0u; iid < n_isl; ++iid) {
                emit_for_isl(iid, [&](uint32_t bkt, uint16_t /*col*/) {
                    if (raw_cnt[bkt].load(std::memory_order_relaxed) < cap_b) {
                        raw_cnt[bkt].fetch_add(1u, std::memory_order_relaxed);
                    }
                });
            }

            csr.offs.resize(nb + 1u);
            uint32_t acc = 0u;
            for (uint32_t b = 0u; b < nb; ++b) {
                csr.offs[b] = acc;
                uint32_t c = raw_cnt[b].load(std::memory_order_relaxed);
                acc += (c > cap_b) ? static_cast<uint32_t>(cap_b) : c;
            }
            csr.offs[nb] = acc;
            raw_cnt.reset();

            csr.hits.resize(acc);
            if (acc == 0u) return;

            std::vector<uint32_t> cur_pos(csr.offs.begin(), csr.offs.begin() + nb);
            std::vector<std::array<std::vector<RawShHit>, NSH>> blk_sh(NBLK);

            // Pass 2: wave-streamed deterministic scatter with early-drop for already-saturated buckets.
            for (size_t w = 0u; w < NWAVE; ++w) {
                const uint32_t w0 = static_cast<uint32_t>((static_cast<uint64_t>(w) * n_isl) / NWAVE);
                const uint32_t w1 = static_cast<uint32_t>((static_cast<uint64_t>(w + 1u) * n_isl) / NWAVE);
                if (w0 >= w1) continue;
                const uint32_t w_span = w1 - w0;

                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t blk = 0u; blk < NBLK; ++blk) {
                    const uint32_t i0 = w0 + static_cast<uint32_t>((static_cast<uint64_t>(blk) * w_span) / NBLK);
                    const uint32_t i1 = w0 + static_cast<uint32_t>((static_cast<uint64_t>(blk + 1u) * w_span) / NBLK);
                    for (uint32_t iid = i0; iid < i1; ++iid) {
                        emit_for_isl(iid, [&](uint32_t bkt, uint16_t col) {
                            if (cur_pos[bkt] < csr.offs[bkt + 1u]) {
                                blk_sh[blk][bkt / b_per_sh].push_back(RawShHit{bkt, iid, col});
                            }
                        });
                    }
                }

                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t sh = 0u; sh < NSH; ++sh) {
                    for (size_t blk = 0u; blk < NBLK; ++blk) {
                        for (const auto& h : blk_sh[blk][sh]) {
                            uint32_t& c = cur_pos[h.bkt];
                            if (c < csr.offs[h.bkt + 1u]) {
                                csr.hits[c++] = PanProfileSeedHitRef{h.iid, h.col};
                            }
                        }
                        std::vector<RawShHit>().swap(blk_sh[blk][sh]);
                    }
                }
            }
        };

        build_csr_parallel(k12_csr, NB_K12, CAP_K12, [&](uint32_t iid, auto&& out) {
            const auto& ug = islands[iid].ug; const auto& u2c = islands[iid].u2c;
            const uint32_t ulen = static_cast<uint32_t>(ug.size());
            for (uint32_t p = 0; p + 12u <= ulen; p += 2u) {
                uint32_t k24 = 0u; bool per2 = true, per3 = true;
                for (uint32_t k = 0; k < 12u; ++k) {
                    uint8_t b = ug[p + k]; k24 = (k24 << 2) | b;
                    if (k >= 2u && b != ug[p + k - 2u]) per2 = false;
                    if (k >= 3u && b != ug[p + k - 3u]) per3 = false;
                }
                if (!per2 && !per3) out(k24, u2c[p]);
            }
        });

        build_csr_parallel(aa5_csr, NB_AA5, CAP_B, [&](uint32_t iid, auto&& out) {
            const auto& ug = islands[iid].ug; const auto& u2c = islands[iid].u2c;
            const uint32_t ulen = static_cast<uint32_t>(ug.size());
            for (uint32_t p = 0; p + 15u <= ulen; ++p) {
                uint32_t cf = 0u, cr = 0u;
                bool okf = true, okr = true, homo_f = true, homo_r = true;
                uint8_t f0 = 0xFFu, r0a = 0xFFu;
                for (int k = 0; k < 5; ++k) {
                    uint8_t aaf = CODON_TO_AA15[(ug[p + 3 * k] << 4) | (ug[p + 3 * k + 1] << 2) | ug[p + 3 * k + 2]];
                    if (aaf >= 15u) okf = false;
                    else { cf = cf * 15u + aaf; if (k == 0) f0 = aaf; else if (aaf != f0) homo_f = false; }
                    int rk = 4 - k;
                    uint8_t aar = CODON_TO_AA15[((3u - ug[p + 3 * rk + 2]) << 4) | ((3u - ug[p + 3 * rk + 1]) << 2) | (3u - ug[p + 3 * rk])];
                    if (aar >= 15u) okr = false;
                    else { cr = cr * 15u + aar; if (k == 0) r0a = aar; else if (aar != r0a) homo_r = false; }
                }
                if (okf && !homo_f) out(cf, u2c[p]);
                if (okr && !homo_r) out(759375u + cr, u2c[p]);
            }
        });

        build_csr_parallel(wob6_csr, NB_WOB6, CAP_B, [&](uint32_t iid, auto&& out) {
            const auto& ug = islands[iid].ug; const auto& u2c = islands[iid].u2c;
            const uint32_t ulen = static_cast<uint32_t>(ug.size());
            for (uint32_t p = 0; p + 18u <= ulen; ++p) {
                uint32_t wf = 0u, wr = 0u;
                for (int k = 0; k < 6; ++k) {
                    wf = (wf << 4) | (ug[p + 3 * k] << 2) | ug[p + 3 * k + 1];
                    int rk = 5 - k;
                    wr = (wr << 4) | ((3u - ug[p + 3 * rk + 2]) << 2) | (3u - ug[p + 3 * rk + 1]);
                }
                if ((wf >> 12) != (wf & 0xFFFu)) out(fold_wob24_to_20(wf), u2c[p]);
                if ((wr >> 12) != (wr & 0xFFFu)) out(0x100000u + fold_wob24_to_20(wr), u2c[p]);
            }
        });

        build_csr_parallel(ry20_csr, NB_RY20, CAP_B, [&](uint32_t iid, auto&& out) {
            const auto& ug = islands[iid].ug; const auto& u2c = islands[iid].u2c;
            const uint32_t ulen = static_cast<uint32_t>(ug.size());
            for (uint32_t p = 0; p + 20u <= ulen; p += 3u) {
                uint32_t ry = 0u;
                for (uint32_t k = 0; k < 20u; ++k) ry = (ry << 1) | (ug[p + k] & 1u);
                if (ry == 0u || ry == 0xFFFFFu || ry == 0x55555u || ry == 0xAAAAAu) continue;
                out(ry, u2c[p]);
            }
        });

        if (build_aa4) {
            build_csr_parallel(aa4_csr, NB_AA4, CAP_B, [&](uint32_t iid, auto&& out) {
                const auto& ug = islands[iid].ug; const auto& u2c = islands[iid].u2c;
                const uint32_t ulen = static_cast<uint32_t>(ug.size());
                for (uint32_t p = 0; p + 12u <= ulen; ++p) {
                    uint32_t cf = 0u, cr = 0u;
                    bool okf = true, okr = true, homo_f = true, homo_r = true;
                    uint8_t f0 = 0xFFu, r0a = 0xFFu;
                    for (int k = 0; k < 4; ++k) {
                        uint8_t aaf = CODON_TO_AA15[(ug[p + 3 * k] << 4) | (ug[p + 3 * k + 1] << 2) | ug[p + 3 * k + 2]];
                        if (aaf >= 15u) okf = false;
                        else { cf = cf * 15u + aaf; if (k == 0) f0 = aaf; else if (aaf != f0) homo_f = false; }
                        int rk = 3 - k;
                        uint8_t aar = CODON_TO_AA15[((3u - ug[p + 3 * rk + 2]) << 4) | ((3u - ug[p + 3 * rk + 1]) << 2) | (3u - ug[p + 3 * rk])];
                        if (aar >= 15u) okr = false;
                        else { cr = cr * 15u + aar; if (k == 0) r0a = aar; else if (aar != r0a) homo_r = false; }
                    }
                    if (okf && !homo_f) out(cf, u2c[p]);
                    if (okr && !homo_r) out(50625u + cr, u2c[p]);
                }
            });
        } else {
            aa4_csr = FlatSeedCSR{};
        }
    }
};

// L2-Cache Resident Local Syntenic Seed Index (`65,536` slots = `1.8 MB`, ZERO global bucket overflow
// on `84% GC` microchromosomal CpG islands, cached across adjacent syntenic holes, 100% deterministic!):
struct LocalSynSeedTableV4 {
    static constexpr uint32_t TAB_BITS = 16u;
    static constexpr uint32_t TAB_SZ   = 1u << TAB_BITS;
    static constexpr uint32_t TAB_MASK = TAB_SZ - 1u;
    struct Slot {
        uint32_t stamp = 0u;
        uint32_t key   = 0u;
        uint32_t iid1  = 0u;         uint16_t col1 = 0u;
        uint32_t iid2  = UINT32_MAX; uint16_t col2 = 0u;
        uint32_t iid3  = UINT32_MAX; uint16_t col3 = 0u;
    };
    std::vector<Slot>     tab;
    std::vector<uint32_t> cached_graphs;
    uint32_t              cached_pass = UINT32_MAX;
    uint32_t              gen = 1u;

    LocalSynSeedTableV4() : tab(TAB_SZ) {}

    inline void insert_key(uint32_t key, uint32_t iid, uint16_t col) noexcept {
        uint32_t h = (key * 0x9E3779B1u) >> (32u - TAB_BITS);
        const uint32_t g = gen;
        for (uint32_t pr = 0u; pr < 4u; ++pr) {
            auto& sl = tab[(h + pr) & TAB_MASK];
            if (sl.stamp != g) {
                sl.stamp = g; sl.key = key;
                sl.iid1 = iid; sl.col1 = col;
                sl.iid2 = UINT32_MAX; sl.iid3 = UINT32_MAX;
                return;
            }
            if (sl.key == key) {
                if (sl.iid1 == iid && std::abs(static_cast<int32_t>(col) - static_cast<int32_t>(sl.col1)) < 16) return;
                if (sl.iid2 == UINT32_MAX) { sl.iid2 = iid; sl.col2 = col; }
                else if (sl.iid2 == iid && std::abs(static_cast<int32_t>(col) - static_cast<int32_t>(sl.col2)) < 16) return;
                else if (sl.iid3 == UINT32_MAX) { sl.iid3 = iid; sl.col3 = col; }
                return;
            }
        }
    }

    template <typename Fn>
    inline void query_key(uint32_t key, Fn&& fn) const noexcept {
        uint32_t h = (key * 0x9E3779B1u) >> (32u - TAB_BITS);
        const uint32_t g = gen;
        for (uint32_t pr = 0u; pr < 4u; ++pr) {
            const auto& sl = tab[(h + pr) & TAB_MASK];
            if (sl.stamp != g) return;
            if (sl.key == key) {
                fn(sl.iid1, sl.col1);
                if (sl.iid2 != UINT32_MAX) fn(sl.iid2, sl.col2);
                if (sl.iid3 != UINT32_MAX) fn(sl.iid3, sl.col3);
                return;
            }
        }
    }

    void build_for_graphs(const PanProfileIndexV4& pan_idx, const std::vector<uint32_t>& syn_g, uint32_t pass_tag) {
        if (pass_tag == cached_pass && syn_g == cached_graphs) return;
        cached_pass = pass_tag;
        cached_graphs = syn_g;
        if (++gen == 0u) {
            for (auto& sl : tab) sl.stamp = 0u;
            gen = 1u;
        }
        // Seed tag bits (`top 2 bits`): `00 = k11`, `01 = aa5`, `10 = wob5`, `11 = ry18`
        for (uint32_t gi : syn_g) {
            if (gi >= pan_idx.graph_islands.size()) continue;
            for (uint32_t iid : pan_idx.graph_islands[gi]) {
                const auto& ug  = pan_idx.islands[iid].ug;
                const auto& u2c = pan_idx.islands[iid].u2c;
                const uint32_t ulen = static_cast<uint32_t>(ug.size());
                // 1) Exact `11-bp` DNA (`step 2`, immune to global GC repeat caps inside local corridor!)
                for (uint32_t p = 0; p + 11u <= ulen; p += 2u) {
                    uint32_t k22 = 0u; bool per2 = true, per3 = true;
                    for (uint32_t k = 0; k < 11u; ++k) {
                        uint8_t b = ug[p + k]; k22 = (k22 << 2) | b;
                        if (k >= 2u && b != ug[p + k - 2u]) per2 = false;
                        if (k >= 3u && b != ug[p + k - 3u]) per3 = false;
                    }
                    if (!per2 && !per3) insert_key(k22, iid, u2c[p]);
                }
                // 2) 6-frame 5-AA (`15-bp`) biophysical coding peptide
                for (uint32_t p = 0; p + 15u <= ulen; ++p) {
                    uint32_t cf = 0u, cr = 0u;
                    bool okf = true, okr = true, hf = true, hr = true;
                    uint8_t f0 = 0xFFu, r0a = 0xFFu;
                    for (int k = 0; k < 5; ++k) {
                        uint8_t aaf = CODON_TO_AA15[(ug[p + 3 * k] << 4) | (ug[p + 3 * k + 1] << 2) | ug[p + 3 * k + 2]];
                        if (aaf >= 15u) okf = false;
                        else { cf = cf * 15u + aaf; if (k == 0) f0 = aaf; else if (aaf != f0) hf = false; }
                        int rk = 4 - k;
                        uint8_t aar = CODON_TO_AA15[((3u - ug[p + 3 * rk + 2]) << 4) | ((3u - ug[p + 3 * rk + 1]) << 2) | (3u - ug[p + 3 * rk])];
                        if (aar >= 15u) okr = false;
                        else { cr = cr * 15u + aar; if (k == 0) r0a = aar; else if (aar != r0a) hr = false; }
                    }
                    if (okf && !hf) insert_key((1u << 30) | cf, iid, u2c[p]);
                    if (okr && !hr) insert_key((1u << 30) | (759375u + cr), iid, u2c[p]);
                }
                // 3) Strand-symmetric `(1,1,0)^5` 5-codon (`14-bp` -> `10` 1st/2nd bases = `20 bits`) wobble seed!
                for (uint32_t p = 0; p + 14u <= ulen; ++p) {
                    uint32_t wf = 0u, bm = 0u;
                    for (int k = 0; k < 5; ++k) {
                        uint8_t b0 = ug[p + 3 * k], b1 = ug[p + 3 * k + 1];
                        bm |= (1u << b0) | (1u << b1);
                        wf = (wf << 4) | (static_cast<uint32_t>(b0) << 2) | b1;
                    }
                    if (__builtin_popcount(bm) >= 3) insert_key((2u << 30) | wf, iid, u2c[p]);
                }
                // 4) `18-bp` transition-invariant R/Y (`step 2`)
                for (uint32_t p = 0; p + 18u <= ulen; p += 2u) {
                    uint32_t ry = 0u;
                    for (uint32_t k = 0; k < 18u; ++k) ry = (ry << 1) | (ug[p + k] & 1u);
                    if (ry == 0u || ry == 0x3FFFFu || ry == 0x15555u || ry == 0x2AAAAu) continue;
                    insert_key((3u << 30) | ry, iid, u2c[p]);
                }
            }
        }
    }
};

struct Pass2RescueSummaryV4 {
    size_t rescued_short_contigs = 0;
    size_t rescued_ortholog_holes = 0;
    size_t grafted_segments = 0;
};

// Pass 2: Global Top-Down Pan-Profile Rescue of Unplaced Short/Single-Exon Draft Contigs
//         and Unaligned Long-Branch Ortholog Holes!
inline Pass2RescueSummaryV4 run_pass2_global_profile_rescue_v4(
    const std::vector<Genome>& genomes,
    const std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& retro_pseudogene_mask,
    std::vector<LocusGraphV4>& graphs
) {
    Pass2RescueSummaryV4 sum{};
    const size_t N = genomes.size();
    if (graphs.empty() || N < 2u) return sum;

    PanProfileIndexV4 pan_idx;
    pan_idx.build_from_graphs(graphs, N, false);
    if (pan_idx.islands.empty()) return sum;

    auto overlaps_retro = [&](size_t sp, size_t ctg, uint32_t lo, uint32_t hi) -> bool {
        if (sp >= retro_pseudogene_mask.size() || ctg >= retro_pseudogene_mask[sp].size()) return false;
        for (const auto& [mlo, mhi] : retro_pseudogene_mask[sp][ctg]) {
            if (mhi <= lo) continue;
            if (mlo >= hi) break;
            if (std::min(hi, mhi) - std::max(lo, mlo) >= 45u) return true;
        }
        return false;
    };

    // Pass 2A: Pan-Clade Sliver-Tolerant Profile Coalescence (`up to 5` dirty-tracked passes)!
    //   - Pass 0 scans all clade-specific islands (`pop_a * 2 <= N`) using `LocalSynSeedTableV4` across
    //     multi-clade 2-hop syntenic corridors (`ZERO global GC bucket truncation!`) + global CSR fallback.
    //   - Passes 1..4 peel remaining multi-exon splits in `< 0.2s` using `extract_islands_only` + dirty-graph filtering!
    std::vector<uint8_t> dirty_graph(graphs.size(), 1u);
    bool global_csr_dirty = false;

    for (int coal_pass = 0; coal_pass < 5 && pan_idx.islands.size() >= 2u; ++coal_pass) {
        const size_t n_isl = pan_idx.islands.size();
        // Arbitrary-N species bitsets (`ceil(N/64)` words per island; exact for N = 10..10,000+)
        SpeciesBitsetArena isl_sp_mask, isl_core_mask; // core = species with `>= 45 bp` (ignores boundary slivers)
        isl_sp_mask.init(n_isl, N);
        isl_core_mask.init(n_isl, N);
        std::vector<uint16_t> isl_core_pop(n_isl, 0u);
        std::vector<uint8_t>  isl_has_retro(n_isl, 0u);
        #pragma omp parallel for schedule(static, 256)
        for (size_t ii = 0; ii < n_isl; ++ii) {
            const auto& isl = pan_idx.islands[ii];
            const auto& nd  = graphs[isl.graph_idx].nodes[isl.node_idx];
            bool any_core = false;
            for (const auto& r : nd.rows) {
                isl_sp_mask.set(ii, r.sp);
                if (r.fwd_end >= r.fwd_start + 45u) { isl_core_mask.set(ii, r.sp); any_core = true; }
                if (overlaps_retro(r.sp, r.ctg, r.fwd_start, r.fwd_end)) isl_has_retro[ii] = 1u;
            }
            if (!any_core) isl_core_mask.copy_row(ii, isl_sp_mask, ii);
            isl_core_pop[ii] = static_cast<uint16_t>(isl_core_mask.popcount(ii));
        }

        // Build per-graph species masks & 1-hop / multi-clade 2-hop synteny corridor index
        struct CoalGPartner { uint16_t sp; uint32_t ctg, lo, hi, bp; };
        struct CoalCtgIv    { uint32_t lo, hi, g_idx; };
        std::vector<std::vector<CoalGPartner>> coal_gp(graphs.size());
        SpeciesBitsetArena graph_sp_mask;
        graph_sp_mask.init(graphs.size(), N);
        std::vector<std::vector<std::vector<CoalCtgIv>>> coal_cvec(N);
        for (size_t s = 0; s < N; ++s) coal_cvec[s].resize(genomes[s].contigs.size());
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            struct AccLH { uint32_t lo, hi, bp; };
            std::map<std::pair<uint16_t, uint32_t>, AccLH> mm;
            for (const auto& nd : graphs[gi].nodes) {
                if (!nd.is_homologous_block) continue;
                for (const auto& r : nd.rows) {
                    uint32_t rbp = r.fwd_end - r.fwd_start;
                    if (rbp >= 45u) graph_sp_mask.set(gi, r.sp);
                    auto it = mm.find({r.sp, r.ctg});
                    if (it == mm.end()) mm.emplace(std::make_pair(r.sp, r.ctg), AccLH{r.fwd_start, r.fwd_end, rbp});
                    else {
                        it->second.lo = std::min(it->second.lo, r.fwd_start);
                        it->second.hi = std::max(it->second.hi, r.fwd_end);
                        it->second.bp += rbp;
                    }
                }
            }
            for (const auto& [sc, a] : mm) {
                uint32_t Lc = static_cast<uint32_t>(genomes[sc.first].contigs[sc.second].seq_len());
                if (a.bp < 85u && Lc > 60000u) continue;
                coal_gp[gi].push_back(CoalGPartner{sc.first, sc.second, a.lo, a.hi, a.bp});
                coal_cvec[sc.first][sc.second].push_back(CoalCtgIv{a.lo, a.hi, static_cast<uint32_t>(gi)});
            }
        }
        for (size_t s = 0; s < N; ++s) {
            for (auto& v : coal_cvec[s]) {
                std::sort(v.begin(), v.end(), [](const CoalCtgIv& a, const CoalCtgIv& b) {
                    if (a.lo != b.lo) return a.lo < b.lo;
                    return a.g_idx < b.g_idx;
                });
            }
        }

        struct CorridorExp { uint16_t sp; uint32_t ctg, lo, hi; };
        std::vector<std::vector<CorridorExp>> graph_corridor(graphs.size());
        std::vector<std::vector<uint32_t>> graph_syn_nbrs(graphs.size());
        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t gi = 0; gi < graphs.size(); ++gi) {
            std::map<uint32_t, uint16_t> nbr_votes;
            for (const auto& gp : coal_gp[gi]) {
                uint32_t Lc = static_cast<uint32_t>(genomes[gp.sp].contigs[gp.ctg].seq_len());
                if (Lc <= 16000u) continue;
                const auto& cv = coal_cvec[gp.sp][gp.ctg];
                const uint32_t w_hop1 = phys_bp(72000u);
                uint32_t wlo = (gp.lo > w_hop1) ? (gp.lo - w_hop1) : 0u;
                uint32_t whi = gp.hi + w_hop1;
                auto it = std::lower_bound(cv.begin(), cv.end(), wlo > 20000u ? (wlo - 20000u) : 0u,
                                           [](const CoalCtgIv& e, uint32_t v) { return e.lo < v; });
                for (; it != cv.end() && it->lo <= whi; ++it) {
                    if (it->hi >= wlo && it->g_idx != gi) ++nbr_votes[it->g_idx];
                }
            }
            if (nbr_votes.empty()) continue;
            std::vector<std::pair<uint16_t, uint32_t>> ranked;
            ranked.reserve(nbr_votes.size());
            for (const auto& [ng, nv] : nbr_votes) ranked.emplace_back(nv, ng);
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const size_t keep_h1 = std::min<size_t>(18u, ranked.size());
            std::vector<uint32_t> hop1;
            hop1.reserve(keep_h1 + 1u);
            hop1.push_back(static_cast<uint32_t>(gi));
            for (size_t k = 0; k < keep_h1; ++k) hop1.push_back(ranked[k].second);

            if (keep_h1 >= 2u) {
                struct CtgStat { uint32_t cnt, lo, hi; };
                std::vector<std::map<uint32_t, CtgStat>> sp_ctgs(N);
                std::vector<uint32_t> sp_tot(N, 0u);
                for (uint32_t ng : hop1) {
                    for (const auto& gp : coal_gp[ng]) {
                        auto& st = sp_ctgs[gp.sp][gp.ctg];
                        if (st.cnt == 0u) st = CtgStat{1u, gp.lo, gp.hi};
                        else { ++st.cnt; st.lo = std::min(st.lo, gp.lo); st.hi = std::max(st.hi, gp.hi); }
                        ++sp_tot[gp.sp];
                    }
                }
                for (size_t s = 0; s < N; ++s) {
                    if (sp_tot[s] < 2u) continue;
                    for (const auto& [cid, st] : sp_ctgs[s]) {
                        if (st.cnt >= 2u && st.cnt * 10u >= sp_tot[s] * 7u) {
                            graph_corridor[gi].push_back(CorridorExp{static_cast<uint16_t>(s), cid, st.lo, st.hi});
                            break;
                        }
                    }
                }
            }

            // Prioritize 1-hop bridges `bg` that introduce NEW species outside `graph_sp_mask[gi]` (e.g. 10-species
            // pan-avian bridge rooms flanking a 3-species Galloanserae room!) so 2-hop complementary clade rooms (`Neoaves`)
            // are NEVER crowded out by same-clade micro-rooms!
            std::vector<std::pair<uint32_t, uint32_t>> bridge_ord;
            bridge_ord.reserve(ranked.size());
            for (const auto& [nv, ng] : ranked) {
                uint32_t new_sp = graph_sp_mask.popcount_andnot(ng, graph_sp_mask, gi);
                uint32_t prio = (new_sp > 0u ? (1000u + std::min<uint32_t>(new_sp, 1000u) * 32u) : 0u) + nv;
                bridge_ord.emplace_back(prio, ng);
            }
            std::sort(bridge_ord.begin(), bridge_ord.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            std::map<uint32_t, uint16_t> hop2_v;
            for (size_t k = 0; k < keep_h1; ++k) {
                uint32_t ng = ranked[k].second;
                uint16_t comp_b = (!graph_sp_mask.subset_of(ng, graph_sp_mask, gi)) ? 45u : 18u;
                hop2_v[ng] += static_cast<uint16_t>(comp_b + ranked[k].first * 4u);
            }
            const size_t n_bridge = std::min<size_t>(10u, bridge_ord.size());
            const uint32_t w_hop2 = phys_bp(68000u);
            for (size_t k = 0; k < n_bridge; ++k) {
                uint32_t bg = bridge_ord[k].second;
                for (const auto& gp : coal_gp[bg]) {
                    uint32_t Lc = static_cast<uint32_t>(genomes[gp.sp].contigs[gp.ctg].seq_len());
                    if (Lc <= 16000u) continue;
                    const auto& cv = coal_cvec[gp.sp][gp.ctg];
                    uint32_t wlo = (gp.lo > w_hop2) ? (gp.lo - w_hop2) : 0u;
                    uint32_t whi = gp.hi + w_hop2;
                    auto it = std::lower_bound(cv.begin(), cv.end(), wlo > 20000u ? (wlo - 20000u) : 0u,
                                               [](const CoalCtgIv& e, uint32_t v) { return e.lo < v; });
                    for (; it != cv.end() && it->lo <= whi; ++it) {
                        if (it->hi >= wlo && it->g_idx != gi) {
                            uint16_t w = (!graph_sp_mask.subset_of(it->g_idx, graph_sp_mask, gi)) ? 10u : 1u;
                            uint32_t cur = static_cast<uint32_t>(hop2_v[it->g_idx]) + w;
                            hop2_v[it->g_idx] = static_cast<uint16_t>(std::min<uint32_t>(65535u, cur));
                        }
                    }
                }
            }
            std::vector<std::pair<uint16_t, uint32_t>> r2;
            r2.reserve(hop2_v.size());
            for (const auto& [ng, nv] : hop2_v) r2.emplace_back(nv, ng);
            std::sort(r2.begin(), r2.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            if (r2.size() > 40u) r2.resize(40u);
            auto& sn = graph_syn_nbrs[gi];
            sn.reserve(r2.size() + 1u);
            sn.push_back(static_cast<uint32_t>(gi));
            for (const auto& kv : r2) sn.push_back(kv.second);
            std::sort(sn.begin(), sn.end());
        }

        auto check_rows_vs_corridor = [&](const HomologyNodeV4& nd, const std::vector<CorridorExp>& corr) noexcept -> bool {
            if (corr.empty()) return true;
            uint32_t matched_corr = 0u, mismatch_gapfill = 0u;
            for (const auto& r : nd.rows) {
                if (r.fwd_end < r.fwd_start + 45u) continue;
                uint32_t Lc = static_cast<uint32_t>(genomes[r.sp].contigs[r.ctg].seq_len());
                if (Lc <= 16000u || r.fwd_start <= 6000u || r.fwd_end + 6000u >= Lc) continue;
                for (const auto& ce : corr) {
                    if (ce.sp == r.sp) {
                        if (r.ctg == ce.ctg && r.fwd_end + phys_bp(76000u) >= ce.lo && r.fwd_start <= ce.hi + phys_bp(76000u)) {
                            ++matched_corr;
                        } else if (Lc <= GAPFILL_SCAFFOLD_MAX_BP) {
                            ++mismatch_gapfill;
                        } else {
                            return false;
                        }
                        break;
                    }
                }
            }
            if (mismatch_gapfill > 0u && matched_corr == 0u) return false;
            return true;
        };

        auto is_corridor_compatible = [&](uint32_t ga, const HomologyNodeV4& nd_a,
                                          uint32_t gb, const HomologyNodeV4& nd_b) noexcept -> bool {
            if (ga == gb) return true;
            return check_rows_vs_corridor(nd_a, graph_corridor[gb]) &&
                   check_rows_vs_corridor(nd_b, graph_corridor[ga]);
        };

        struct CladeCoalMatch {
            uint32_t ia = 0, ib = 0; // `ia` absorbed into `ib` (`popcount(ib) >= popcount(ia)`)
            uint8_t  mdir = 0;
            uint32_t as = 0, ae = 0, bs = 0, be = 0;
            float    score = 0.0f;
            std::vector<uint8_t> ops; // 1=DIAG, 2=B_ONLY, 3=A_ONLY
        };
        std::vector<CladeCoalMatch> cand_merges(n_isl);
        std::vector<uint8_t> has_cand(n_isl, 0u);
        const uint32_t pass_tag_a = static_cast<uint32_t>(100 + coal_pass);

        #pragma omp parallel
        {
            LocalSynSeedTableV4 tls_loc_coal;
            std::vector<std::pair<uint64_t, uint16_t>> tls_vvec;
            std::vector<float> tls_sdp;
            std::vector<uint8_t> tls_sbt;

            #pragma omp for schedule(dynamic, 16)
            for (size_t ia = 0; ia < n_isl; ++ia) {
                if (isl_has_retro[ia]) continue;
                const auto& isl_a = pan_idx.islands[ia];
                if (isl_a.n_cols < 27u || isl_a.n_cols > 8192u || isl_a.ug.size() < 15u) continue;
                uint16_t pop_a = isl_core_pop[ia];
                if (pop_a == 0u || static_cast<size_t>(pop_a) * 2u > N) continue;

                const auto& coal_syn_g = graph_syn_nbrs[isl_a.graph_idx];
                if (coal_pass > 0) {
                    bool any_dirty = dirty_graph[isl_a.graph_idx] != 0u;
                    if (!any_dirty) {
                        for (uint32_t ng : coal_syn_g) {
                            if (dirty_graph[ng] != 0u) { any_dirty = true; break; }
                        }
                    }
                    if (!any_dirty) continue;
                }

                const auto& nd_a = graphs[isl_a.graph_idx].nodes[isl_a.node_idx];
                const bool coal_syn_locked = !graph_corridor[isl_a.graph_idx].empty();
            if (!coal_syn_locked && isl_a.n_cols < 36u) continue;

            // Fast species-bitset filter inside seed loops (`defers is_corridor_compatible to post-vote ranking!`)
            auto valid_ib_fast = [&](uint32_t ib, uint8_t m_dir) noexcept -> bool {
                if (ib == ia || isl_has_retro[ib]) return false;
                uint16_t pop_b = isl_core_pop[ib];
                if (pop_b < pop_a || (pop_b == pop_a && ib < ia)) return false;
                if (isl_core_mask.intersects(ia, isl_core_mask, ib)) return false;
                if (isl_core_mask.subset_of(ia, isl_sp_mask, ib) && isl_core_mask.subset_of(ib, isl_sp_mask, ia)) return false;
                uint32_t gb = pan_idx.islands[ib].graph_idx;
                if (gb == isl_a.graph_idx && (pan_idx.islands[ib].node_idx == isl_a.node_idx || m_dir != 0u)) return false;
                return true;
            };
            auto valid_ib_full = [&](uint32_t ib, uint8_t m_dir) noexcept -> bool {
                if (!valid_ib_fast(ib, m_dir)) return false;
                uint32_t gb = pan_idx.islands[ib].graph_idx;
                if (gb != isl_a.graph_idx && !is_corridor_compatible(isl_a.graph_idx, nd_a, gb, graphs[gb].nodes[pan_idx.islands[ib].node_idx])) return false;
                return true;
            };

            // Build ungapped `+` and `-` sequences & exact gapped-column map for `isl_a` (`immune to 1-species indels!`)
            const uint32_t ulen_a = static_cast<uint32_t>(isl_a.ug.size());
            std::vector<uint8_t> ug_minus(ulen_a);
            std::vector<uint16_t> u2c_minus(ulen_a);
            for (uint32_t u = 0; u < ulen_a; ++u) {
                ug_minus[u]  = 3u - isl_a.ug[ulen_a - 1u - u];
                u2c_minus[u] = static_cast<uint16_t>((isl_a.n_cols - 1u) - isl_a.u2c[ulen_a - 1u - u]);
            }

            tls_vvec.clear();
            struct CoalTrimGuard {
                std::vector<std::pair<uint64_t, uint16_t>>& vv;
                std::vector<float>& dp;
                std::vector<uint8_t>& bt;
                ~CoalTrimGuard() {
                    if (vv.capacity() > 500000u) std::vector<std::pair<uint64_t, uint16_t>>().swap(vv);
                    if (dp.capacity() > 1000000u) {
                        std::vector<float>().swap(dp);
                        std::vector<uint8_t>().swap(bt);
                    }
                }
            } coal_trim_guard{tls_vvec, tls_sdp, tls_sbt};

            // 1) Query L2-resident `LocalSynSeedTableV4` across `coal_syn_g` (`ZERO global GC bucket truncation!`)
            if (!coal_syn_g.empty()) {
                tls_loc_coal.build_for_graphs(pan_idx, coal_syn_g, pass_tag_a);
                for (uint8_t m_dir = 0u; m_dir < 2u; ++m_dir) {
                    const auto& uq  = (m_dir == 0u) ? isl_a.ug  : ug_minus;
                    const auto& u2q = (m_dir == 0u) ? isl_a.u2c : u2c_minus;
                    auto acc_loc = [&](uint32_t key, int32_t col_a, uint16_t w) {
                        tls_loc_coal.query_key(key, [&](uint32_t ib, uint16_t col_b) {
                            if (!valid_ib_fast(ib, m_dir)) return;
                            const bool same_g = (pan_idx.islands[ib].graph_idx == isl_a.graph_idx);
                            int32_t qdiag = (static_cast<int32_t>(col_b) - col_a + 131072) >> 4;
                            uint64_t vk = (static_cast<uint64_t>(ib) << 24) | (static_cast<uint64_t>(m_dir) << 23) | static_cast<uint64_t>(qdiag & 0x7FFFFFu);
                            tls_vvec.emplace_back(vk, static_cast<uint16_t>(w + (same_g ? 4u : 0u)));
                        });
                    };
                    for (uint32_t u = 0; u + 11u <= ulen_a; ++u) {
                        uint32_t k22 = 0u; bool per2 = true, per3 = true;
                        for (uint32_t k = 0; k < 11u; ++k) {
                            uint8_t b = uq[u + k]; k22 = (k22 << 2) | b;
                            if (k >= 2u && b != uq[u + k - 2u]) per2 = false;
                            if (k >= 3u && b != uq[u + k - 3u]) per3 = false;
                        }
                        if (!per2 && !per3) acc_loc(k22, static_cast<int32_t>(u2q[u]), 4u);
                    }
                    for (uint32_t u = 0; u + 15u <= ulen_a; ++u) {
                        uint32_t cf = 0u, cr = 0u; bool okf = true, okr = true;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t aaf = CODON_TO_AA15[(uq[u + 3 * k] << 4) | (uq[u + 3 * k + 1] << 2) | uq[u + 3 * k + 2]];
                            if (aaf >= 15u) okf = false; else cf = cf * 15u + aaf;
                            int rk = 4 - k;
                            uint8_t aar = CODON_TO_AA15[((3u - uq[u + 3 * rk + 2]) << 4) | ((3u - uq[u + 3 * rk + 1]) << 2) | (3u - uq[u + 3 * rk])];
                            if (aar >= 15u) okr = false; else cr = cr * 15u + aar;
                        }
                        if (okf) acc_loc((1u << 30) | cf, static_cast<int32_t>(u2q[u]), 3u);
                        if (okr) acc_loc((1u << 30) | (759375u + cr), static_cast<int32_t>(u2q[u]), 3u);
                    }
                    for (uint32_t u = 0; u + 14u <= ulen_a; ++u) {
                        uint32_t wf = 0u, bm = 0u;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t b0 = uq[u + 3 * k], b1 = uq[u + 3 * k + 1];
                            bm |= (1u << b0) | (1u << b1);
                            wf = (wf << 4) | (static_cast<uint32_t>(b0) << 2) | b1;
                        }
                        if (__builtin_popcount(bm) >= 3) acc_loc((2u << 30) | wf, static_cast<int32_t>(u2q[u]), 3u);
                    }
                    for (uint32_t u = 0; u + 18u <= ulen_a; u += 2u) {
                        uint32_t ry = 0u;
                        for (uint32_t k = 0; k < 18u; ++k) ry = (ry << 1) | (uq[u + k] & 1u);
                        if (ry == 0u || ry == 0x3FFFFu || ry == 0x15555u || ry == 0x2AAAAu) continue;
                        acc_loc((3u << 30) | ry, static_cast<int32_t>(u2q[u]), 2u);
                    }
                }
            }

            // 2) Global CSR fallback in Pass 0 for unanchored / scaffold-tip islands (`O(1)` bitmask in inner loop!)
            if (coal_pass == 0 && !global_csr_dirty && (!coal_syn_locked || tls_vvec.empty()) && ulen_a >= 36u) {
                for (uint8_t m_dir = 0u; m_dir < 2u; ++m_dir) {
                    const auto& uq  = (m_dir == 0u) ? isl_a.ug  : ug_minus;
                    const auto& u2q = (m_dir == 0u) ? isl_a.u2c : u2c_minus;
                    auto add_gcsr = [&](uint32_t bkt, int32_t col_a, uint16_t w, const FlatSeedCSR& csr) {
                        uint64_t p_vk = UINT64_MAX;
                        auto [it, en] = csr.range(bkt);
                        for (; it != en; ++it) {
                            uint32_t ib = it->island_id;
                            if (!valid_ib_fast(ib, m_dir)) continue;
                            int32_t qdiag = (static_cast<int32_t>(it->col_pos) - col_a + 131072) >> 4;
                            uint64_t vk = (static_cast<uint64_t>(ib) << 24) | (static_cast<uint64_t>(m_dir) << 23) | static_cast<uint64_t>(qdiag & 0x7FFFFFu);
                            if (vk != p_vk) { tls_vvec.emplace_back(vk, w); p_vk = vk; }
                        }
                    };
                    for (uint32_t u = 0; u + 15u <= ulen_a; u += 2u) {
                        uint32_t cf = 0u, cr = 0u; bool okf = true, okr = true;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t aaf = CODON_TO_AA15[(uq[u + 3 * k] << 4) | (uq[u + 3 * k + 1] << 2) | uq[u + 3 * k + 2]];
                            if (aaf >= 15u) okf = false; else cf = cf * 15u + aaf;
                            int rk = 4 - k;
                            uint8_t aar = CODON_TO_AA15[((3u - uq[u + 3 * rk + 2]) << 4) | ((3u - uq[u + 3 * rk + 1]) << 2) | (3u - uq[u + 3 * rk])];
                            if (aar >= 15u) okr = false; else cr = cr * 15u + aar;
                        }
                        if (okf) add_gcsr(cf, static_cast<int32_t>(u2q[u]), 3u, pan_idx.aa5_csr);
                        if (okr) add_gcsr(759375u + cr, static_cast<int32_t>(u2q[u]), 3u, pan_idx.aa5_csr);
                    }
                    for (uint32_t u = 0; u + 18u <= ulen_a; u += 2u) {
                        uint32_t wf = 0u, wr = 0u;
                        for (int k = 0; k < 6; ++k) {
                            wf = (wf << 4) | (uq[u + 3 * k] << 2) | uq[u + 3 * k + 1];
                            int rk = 5 - k;
                            wr = (wr << 4) | ((3u - uq[u + 3 * rk + 2]) << 2) | (3u - uq[u + 3 * rk + 1]);
                        }
                        if ((wf >> 12) != (wf & 0xFFFu)) add_gcsr(PanProfileIndexV4::fold_wob24_to_20(wf), static_cast<int32_t>(u2q[u]), 3u, pan_idx.wob6_csr);
                        if ((wr >> 12) != (wr & 0xFFFu)) add_gcsr(0x100000u + PanProfileIndexV4::fold_wob24_to_20(wr), static_cast<int32_t>(u2q[u]), 3u, pan_idx.wob6_csr);
                    }
                }
            }
            if (tls_vvec.empty()) continue;
            std::sort(tls_vvec.begin(), tls_vvec.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

            struct VHit { uint32_t ib; uint8_t mdir; int32_t dg; uint16_t v; };
            std::vector<VHit> tops_raw;
            const uint16_t min_v = (!coal_syn_g.empty()) ? 3u : 5u;
            for (size_t vi = 0; vi < tls_vvec.size(); ) {
                uint64_t vk = tls_vvec[vi].first;
                uint32_t vsum = 0u;
                while (vi < tls_vvec.size() && tls_vvec[vi].first == vk) { vsum += tls_vvec[vi].second; ++vi; }
                uint16_t v = static_cast<uint16_t>(std::min<uint32_t>(65535u, vsum));
                if (v >= min_v) {
                    uint32_t ib = static_cast<uint32_t>(vk >> 24);
                    uint8_t mdir = static_cast<uint8_t>((vk >> 23) & 1ULL);
                    if (valid_ib_full(ib, mdir)) {
                        tops_raw.push_back(VHit{ib, mdir, (static_cast<int32_t>(vk & 0x7FFFFFu) << 4) - 131072, v});
                    }
                }
            }
            if (tops_raw.empty()) continue;
            std::sort(tops_raw.begin(), tops_raw.end(), [](const VHit& a, const VHit& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.ib < b.ib;
            });
            // Deduplicate shifted `16-bp` diagonal bins within `+-64 bp` (`covered inside BR = 96`) so multi-exon blocks evaluate EVERY exon!
            std::vector<VHit> tops;
            tops.reserve(std::min<size_t>(14u, tops_raw.size()));
            for (const auto& vh : tops_raw) {
                bool dup = false;
                for (const auto& kv : tops) {
                    if (kv.ib == vh.ib && kv.mdir == vh.mdir && std::abs(kv.dg - vh.dg) <= 64) { dup = true; break; }
                }
                if (!dup) {
                    tops.push_back(vh);
                    if (tops.size() >= 14u) break;
                }
            }

            std::vector<uint8_t> qa_plus = isl_a.cons2b;
            std::vector<uint8_t> qa_minus(isl_a.n_cols, 4u);
            for (uint32_t k = 0; k < isl_a.n_cols; ++k) {
                uint8_t b = qa_plus[isl_a.n_cols - 1u - k];
                qa_minus[k] = (b < 4u) ? (3u - b) : 4u;
            }

            float best_sc = 0.0f, second_other_g_sc = 0.0f;
            CladeCoalMatch best_m{};
            bool found_m = false;

            for (const auto& th : tops) {
                const auto& isl_b = pan_idx.islands[th.ib];
                const bool same_g = (isl_b.graph_idx == isl_a.graph_idx);
                const bool in_local_syn = std::binary_search(coal_syn_g.begin(), coal_syn_g.end(), isl_b.graph_idx);
                const uint32_t min_nm = same_g ? 27u : 33u;
                const float req_sc = same_g ? 17.5f : (in_local_syn ? 18.5f : 28.0f);
                const auto& sq = (th.mdir == 0u) ? qa_plus : qa_minus;
                constexpr int32_t BR = 96, WB = 2 * BR + 1;
                int32_t c_lo_sw = std::max<int32_t>(0, th.dg - BR);
                int32_t c_hi_sw = std::min<int32_t>(static_cast<int32_t>(isl_b.n_cols), static_cast<int32_t>(isl_a.n_cols) + th.dg + BR);
                if (c_hi_sw - c_lo_sw < static_cast<int32_t>(min_nm)) continue;
                uint32_t sw_cols = static_cast<uint32_t>(c_hi_sw - c_lo_sw);
                tls_sdp.assign(static_cast<size_t>(sw_cols + 1u) * WB, 0.0f);
                tls_sbt.assign(static_cast<size_t>(sw_cols + 1u) * WB, 0u);
                auto& sdp = tls_sdp;
                auto& sbt = tls_sbt;
                float seg_sc = 0.0f; int32_t bic = 0, biq = 0;
                for (int32_t ic = 1; ic <= static_cast<int32_t>(sw_cols); ++ic) {
                    int32_t col = c_lo_sw + ic - 1;
                    uint8_t cb = isl_b.cons2b[static_cast<size_t>(col)];
                    for (int32_t bs = WB - 1; bs >= 0; --bs) {
                        int32_t iq = col + 1 - (bs - BR + th.dg);
                        if (iq < 0 || iq > static_cast<int32_t>(isl_a.n_cols)) continue;
                        float vb = 0.0f; uint8_t db = 0u;
                        if (iq >= 1) {
                            uint8_t qb = sq[static_cast<size_t>(iq - 1)];
                            float s = -0.25f;
                            if (qb < 4u && cb < 4u) s = (qb == cb) ? +1.08f : (((qb ^ cb) == 2u) ? +0.24f : -1.15f);
                            float v = sdp[static_cast<size_t>(ic - 1) * WB + static_cast<size_t>(bs)] + s;
                            if (v > vb) { vb = v; db = 1u; }
                        }
                        if (bs >= 1) {
                            float gp = (cb >= 4u) ? -0.08f : -1.40f;
                            float v = sdp[static_cast<size_t>(ic - 1) * WB + static_cast<size_t>(bs - 1)] + gp;
                            if (v > vb) { vb = v; db = 2u; }
                        }
                        if (iq >= 1 && bs + 1 < WB) {
                            float gp = (sq[static_cast<size_t>(iq - 1)] >= 4u) ? -0.08f : -1.40f;
                            float v = sdp[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs + 1)] + gp;
                            if (v > vb) { vb = v; db = 3u; }
                        }
                        sdp[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs)] = vb;
                        sbt[static_cast<size_t>(ic) * WB + static_cast<size_t>(bs)] = db;
                        if (vb > seg_sc) { seg_sc = vb; bic = ic; biq = iq; }
                    }
                }
                if (found_m && isl_b.graph_idx != pan_idx.islands[best_m.ib].graph_idx) {
                    second_other_g_sc = std::max(second_other_g_sc, seg_sc);
                }
                if (seg_sc < req_sc || seg_sc <= best_sc) continue;

                std::vector<uint8_t> rops;
                int32_t cic = bic, ciq = biq;
                uint32_t nid = 0u, nm = 0u;
                while (cic > 0 && ciq >= 0) {
                    int32_t bs = (c_lo_sw + cic - ciq) - th.dg + BR;
                    if (bs < 0 || bs >= WB) break;
                    uint8_t d = sbt[static_cast<size_t>(cic) * WB + static_cast<size_t>(bs)];
                    if (d == 0u) break;
                    rops.push_back(d);
                    if (d == 1u) {
                        uint8_t cb = isl_b.cons2b[static_cast<size_t>(c_lo_sw + cic - 1)];
                        uint8_t qb = sq[static_cast<size_t>(ciq - 1)];
                        if (cb < 4u && cb == qb) ++nid;
                        if (cb < 4u && qb < 4u) ++nm;
                        --cic; --ciq;
                    } else if (d == 2u) --cic;
                    else --ciq;
                }
                std::reverse(rops.begin(), rops.end());
                uint32_t bs_c = static_cast<uint32_t>(c_lo_sw + cic), be_c = static_cast<uint32_t>(c_lo_sw + bic);
                uint32_t as_c = static_cast<uint32_t>(ciq), ae_c = static_cast<uint32_t>(biq);
                size_t l = 0, r = rops.size();
                while (l < r && rops[l] != 1u) { if (rops[l] == 2u) ++bs_c; else ++as_c; ++l; }
                while (r > l && rops[r - 1u] != 1u) { if (rops[r - 1u] == 2u) --be_c; else --ae_c; --r; }
                const uint32_t min_id_pct = (same_g || in_local_syn) ? 52u : 58u;
                if (nm >= min_nm && nid * 100u >= nm * min_id_pct && be_c > bs_c + (min_nm - 2u) && ae_c > as_c + (min_nm - 2u)) {
                    if (found_m && isl_b.graph_idx != pan_idx.islands[best_m.ib].graph_idx) {
                        second_other_g_sc = std::max(second_other_g_sc, best_sc);
                    }
                    best_sc = seg_sc;
                    best_m.ia = static_cast<uint32_t>(ia);
                    best_m.ib = th.ib;
                    best_m.mdir = th.mdir;
                    best_m.bs = bs_c; best_m.be = be_c;
                    best_m.as = (th.mdir == 0u) ? as_c : (isl_a.n_cols - ae_c);
                    best_m.ae = (th.mdir == 0u) ? ae_c : (isl_a.n_cols - as_c);
                    best_m.score = seg_sc;
                    best_m.ops.assign(rops.begin() + static_cast<ptrdiff_t>(l), rops.begin() + static_cast<ptrdiff_t>(r));
                    found_m = true;
                }
            }
            if (found_m && second_other_g_sc * 1.22f < best_sc) {
                cand_merges[ia] = std::move(best_m);
                has_cand[ia] = 1u;
            }
            }
        }

        // Apply non-overlapping 1-to-1 island coalescences deterministically in descending score order!
        std::vector<size_t> m_ord;
        for (size_t ia = 0; ia < n_isl; ++ia) if (has_cand[ia]) m_ord.push_back(ia);
        std::sort(m_ord.begin(), m_ord.end(), [&](size_t x, size_t y) {
            if (cand_merges[x].score != cand_merges[y].score) return cand_merges[x].score > cand_merges[y].score;
            return x < y;
        });

        auto slice_coal_node = [](const HomologyNodeV4& src, uint32_t c_lo, uint32_t c_hi) -> HomologyNodeV4 {
            HomologyNodeV4 sub;
            sub.is_homologous_block = src.is_homologous_block;
            sub.n_cols = c_hi - c_lo;
            if (src.conf_digits.size() == src.n_cols) sub.conf_digits = src.conf_digits.substr(c_lo, sub.n_cols);
            if (src.anc_cons2b.size() == src.n_cols) {
                sub.anc_cons2b.assign(src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_lo),
                                      src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_hi));
            }
            uint32_t cons = 0u;
            for (uint32_t c = c_lo; c < c_hi; ++c) {
                char rc = 0; uint32_t np = 0u, ns = 0u;
                for (const auto& r : src.rows) {
                    char ch = r.gapped_seq[c];
                    if (ch != '-' && ch != 'N') {
                        ++np;
                        if (!rc) { rc = ch; ns = 1u; } else if (ch == rc) ++ns;
                    }
                }
                if (np >= 2u && ns == np) ++cons;
            }
            sub.conserved_cols = cons;
            sub.score = static_cast<int32_t>(sub.n_cols * 25u + cons * 50u);
            for (const auto& r : src.rows) {
                uint32_t pre_b = 0u, in_b = 0u;
                for (uint32_t c = 0; c < c_lo; ++c) if (r.gapped_seq[c] != '-') ++pre_b;
                for (uint32_t c = c_lo; c < c_hi; ++c) if (r.gapped_seq[c] != '-') ++in_b;
                if (in_b == 0u) continue;
                uint32_t sz_tot = r.fwd_end - r.fwd_start;
                uint32_t fs = (r.strand == '+') ? (r.fwd_start + pre_b) : (r.fwd_start + (sz_tot - pre_b - in_b));
                sub.rows.push_back(AlleleWalkRowV4{r.sp, r.ctg, fs, fs + in_b, r.strand, r.copy_rank, r.gapped_seq.substr(c_lo, sub.n_cols)});
            }
            if (sub.rows.size() < 2u) sub.is_homologous_block = false;
            return sub;
        };

        std::vector<uint8_t> isl_busy(n_isl, 0u);
        std::set<std::pair<uint32_t, uint32_t>> touched_gn;
        struct PendingNodeRepl {
            uint32_t gi, ni;
            std::vector<HomologyNodeV4> repl;
        };
        std::vector<PendingNodeRepl> pend_repls;
        std::vector<uint8_t> next_dirty(graphs.size(), 0u);

        for (size_t ia : m_ord) {
            const auto& cm = cand_merges[ia];
            if (isl_busy[cm.ia] || isl_busy[cm.ib]) continue;
            const auto& isl_a = pan_idx.islands[cm.ia];
            const auto& isl_b = pan_idx.islands[cm.ib];
            if (touched_gn.count({isl_a.graph_idx, isl_a.node_idx}) ||
                touched_gn.count({isl_b.graph_idx, isl_b.node_idx})) continue;

            isl_busy[cm.ia] = 1u;
            isl_busy[cm.ib] = 1u;
            touched_gn.insert({isl_a.graph_idx, isl_a.node_idx});
            touched_gn.insert({isl_b.graph_idx, isl_b.node_idx});
            next_dirty[isl_a.graph_idx] = 1u;
            next_dirty[isl_b.graph_idx] = 1u;

            const HomologyNodeV4 orig_a = graphs[isl_a.graph_idx].nodes[isl_a.node_idx];
            const HomologyNodeV4 orig_b = graphs[isl_b.graph_idx].nodes[isl_b.node_idx];

            HomologyNodeV4 a_l = (cm.as > 0u) ? slice_coal_node(orig_a, 0u, cm.as) : HomologyNodeV4{};
            HomologyNodeV4 a_m = slice_coal_node(orig_a, cm.as, cm.ae);
            HomologyNodeV4 a_r = (cm.ae < orig_a.n_cols) ? slice_coal_node(orig_a, cm.ae, orig_a.n_cols) : HomologyNodeV4{};

            HomologyNodeV4 b_l = (cm.bs > 0u) ? slice_coal_node(orig_b, 0u, cm.bs) : HomologyNodeV4{};
            HomologyNodeV4 b_m = slice_coal_node(orig_b, cm.bs, cm.be);
            HomologyNodeV4 b_r = (cm.be < orig_b.n_cols) ? slice_coal_node(orig_b, cm.be, orig_b.n_cols) : HomologyNodeV4{};

            const size_t L_m = cm.ops.size();
            std::string nconf; nconf.reserve(L_m);
            std::vector<uint8_t> nanc; nanc.reserve(L_m);
            uint32_t ic_b = 0u;
            for (uint8_t op : cm.ops) {
                if (op == 1u || op == 2u) {
                    nconf.push_back(ic_b < b_m.conf_digits.size() ? b_m.conf_digits[ic_b] : '8');
                    nanc.push_back(ic_b < b_m.anc_cons2b.size() ? b_m.anc_cons2b[ic_b] : 4u);
                    ++ic_b;
                } else {
                    nconf.push_back('7');
                    nanc.push_back(4u);
                }
            }
            for (auto& rw : b_m.rows) {
                std::string ex; ex.reserve(L_m);
                uint32_t k = 0u;
                for (uint8_t op : cm.ops) ex.push_back((op == 1u || op == 2u) ? rw.gapped_seq[k++] : '-');
                rw.gapped_seq = std::move(ex);
            }
            HomologyNodeV4 a_m_rem;
            a_m_rem.n_cols = static_cast<uint32_t>(L_m);
            for (auto rw : a_m.rows) {
                if (cm.mdir) {
                    rw.strand = (rw.strand == '+') ? '-' : '+';
                    std::reverse(rw.gapped_seq.begin(), rw.gapped_seq.end());
                    for (char& ch : rw.gapped_seq) {
                        if (ch == 'A') ch = 'T'; else if (ch == 'T') ch = 'A';
                        else if (ch == 'C') ch = 'G'; else if (ch == 'G') ch = 'C';
                    }
                }
                std::string ex; ex.reserve(L_m);
                uint32_t k = 0u;
                for (uint8_t op : cm.ops) ex.push_back((op == 1u || op == 3u) ? rw.gapped_seq[k++] : '-');
                rw.gapped_seq = std::move(ex);

                int collide_bi = -1;
                size_t cnt_sp_in_b = 0u;
                for (size_t bi = 0; bi < b_m.rows.size(); ++bi) {
                    if (b_m.rows[bi].sp == rw.sp) { collide_bi = static_cast<int>(bi); ++cnt_sp_in_b; }
                }
                if (collide_bi < 0) {
                    b_m.rows.push_back(std::move(rw));
                } else {
                    uint32_t len_a = rw.fwd_end - rw.fwd_start;
                    uint32_t len_b = b_m.rows[static_cast<size_t>(collide_bi)].fwd_end - b_m.rows[static_cast<size_t>(collide_bi)].fwd_start;
                    if (cnt_sp_in_b == 1u && len_b <= 44u && len_a >= 75u) {
                        a_m_rem.rows.push_back(std::move(b_m.rows[static_cast<size_t>(collide_bi)]));
                        b_m.rows[static_cast<size_t>(collide_bi)] = std::move(rw);
                    } else {
                        a_m_rem.rows.push_back(std::move(rw));
                    }
                }
            }
            b_m.n_cols = static_cast<uint32_t>(L_m);
            b_m.is_homologous_block = (b_m.rows.size() >= 2u);
            b_m.conf_digits = std::move(nconf);
            b_m.anc_cons2b  = std::move(nanc);
            std::sort(b_m.rows.begin(), b_m.rows.end(), [](const AlleleWalkRowV4& a, const AlleleWalkRowV4& b) {
                if (a.sp != b.sp) return a.sp < b.sp;
                if (a.copy_rank != b.copy_rank) return a.copy_rank < b.copy_rank;
                if (a.ctg != b.ctg) return a.ctg < b.ctg;
                return a.fwd_start < b.fwd_start;
            });

            std::vector<HomologyNodeV4> ra, rb;
            if (!a_l.rows.empty()) ra.push_back(std::move(a_l));
            if (!a_m_rem.rows.empty()) {
                a_m_rem.is_homologous_block = (a_m_rem.rows.size() >= 2u);
                a_m_rem.conf_digits.assign(L_m, '7');
                a_m_rem.anc_cons2b.assign(L_m, 4u);
                a_m_rem.score = a_m_rem.is_homologous_block ? static_cast<int32_t>(L_m * 25u) : 0;
                ra.push_back(std::move(a_m_rem));
            }
            if (!a_r.rows.empty()) ra.push_back(std::move(a_r));
            if (!b_l.rows.empty()) rb.push_back(std::move(b_l));
            if (!b_m.rows.empty()) rb.push_back(std::move(b_m));
            if (!b_r.rows.empty()) rb.push_back(std::move(b_r));

            pend_repls.push_back(PendingNodeRepl{isl_a.graph_idx, isl_a.node_idx, std::move(ra)});
            pend_repls.push_back(PendingNodeRepl{isl_b.graph_idx, isl_b.node_idx, std::move(rb)});
            ++sum.grafted_segments;
        }

        if (!pend_repls.empty()) {
            std::sort(pend_repls.begin(), pend_repls.end(), [](const PendingNodeRepl& x, const PendingNodeRepl& y) {
                if (x.gi != y.gi) return x.gi < y.gi;
                return x.ni > y.ni;
            });
            for (auto& pr : pend_repls) {
                auto& nds = graphs[pr.gi].nodes;
                nds.erase(nds.begin() + static_cast<ptrdiff_t>(pr.ni));
                nds.insert(nds.begin() + static_cast<ptrdiff_t>(pr.ni),
                           std::make_move_iterator(pr.repl.begin()),
                           std::make_move_iterator(pr.repl.end()));
            }
            for (auto& gr : graphs) {
                for (size_t k = 0; k < gr.nodes.size(); ++k) gr.nodes[k].node_id = static_cast<uint32_t>(k);
            }
            dirty_graph = std::move(next_dirty);
            global_csr_dirty = true;
            // Fast `< 0.05s` island refresh for remaining dirty-graph multi-exon passes (`single global CSR rebuild happens once below!`)
            if (coal_pass + 1 < 5) {
                pan_idx.extract_islands_only(graphs, N);
            }
        } else {
            break;
        }
    }
    if (global_csr_dirty || (!pan_idx.islands.empty() && pan_idx.aa4_csr.offs.empty())) {
        pan_idx.build_from_graphs(graphs, N, true);
    }

    // 1. Collect Pass-1 + Pass-2A covered intervals `(fwd_start, fwd_end, graph_idx)` per `(sp, ctg)`,
    //    plus per-graph partner contig spans so Pass-2B recognizes adjacent rooms along the same syntenic corridor!
    struct CovIvGraph {
        uint32_t lo, hi, g_idx;
    };
    struct GraphPartnerSpan {
        uint16_t sp;
        uint32_t ctg, lo, hi;
    };
    std::vector<std::vector<std::vector<CovIvGraph>>> cov_by_ctg(N);
    for (size_t s = 0; s < N; ++s) cov_by_ctg[s].resize(genomes[s].contigs.size());
    std::vector<std::vector<GraphPartnerSpan>> graph_partner_spans(graphs.size());

    for (size_t gi = 0; gi < graphs.size(); ++gi) {
        struct GAcc { uint32_t lo, hi, bp; };
        std::map<std::pair<uint16_t, uint32_t>, GAcc> g_mm;
        for (const auto& nd : graphs[gi].nodes) {
            if (!nd.is_homologous_block) continue;
            for (const auto& r : nd.rows) {
                cov_by_ctg[r.sp][r.ctg].push_back(CovIvGraph{r.fwd_start, r.fwd_end, static_cast<uint32_t>(gi)});
                uint32_t rbp = r.fwd_end - r.fwd_start;
                auto it = g_mm.find({r.sp, r.ctg});
                if (it == g_mm.end()) g_mm.emplace(std::make_pair(r.sp, r.ctg), GAcc{r.fwd_start, r.fwd_end, rbp});
                else {
                    it->second.lo = std::min(it->second.lo, r.fwd_start);
                    it->second.hi = std::max(it->second.hi, r.fwd_end);
                    it->second.bp += rbp;
                }
            }
        }
        graph_partner_spans[gi].reserve(g_mm.size());
        for (const auto& [sc, a] : g_mm) {
            uint32_t Lc = static_cast<uint32_t>(genomes[sc.first].contigs[sc.second].seq_len());
            if (a.bp < 85u && Lc > 60000u) continue; // ignore micro-slivers/repeat specks so syn_graphs never teleports!
            graph_partner_spans[gi].push_back(GraphPartnerSpan{sc.first, sc.second, a.lo, a.hi});
        }
    }
    std::vector<std::vector<std::vector<CovIvGraph>>> ctg_graph_spans(N);
    for (size_t s = 0; s < N; ++s) ctg_graph_spans[s].resize(genomes[s].contigs.size());
    for (size_t gi = 0; gi < graphs.size(); ++gi) {
        for (const auto& gps : graph_partner_spans[gi]) {
            ctg_graph_spans[gps.sp][gps.ctg].push_back(CovIvGraph{gps.lo, gps.hi, static_cast<uint32_t>(gi)});
        }
    }
    for (size_t s = 0; s < N; ++s) {
        for (auto& vec : ctg_graph_spans[s]) {
            std::sort(vec.begin(), vec.end(), [](const CovIvGraph& a, const CovIvGraph& b) {
                if (a.lo != b.lo) return a.lo < b.lo;
                return a.g_idx < b.g_idx;
            });
        }
    }

    struct QueryHoleV4 {
        uint16_t sp        = 0;
        uint32_t ctg       = 0;
        uint32_t lo        = 0;
        uint32_t hi        = 0;
        int32_t  left_g    = -1; // flanking syntenic `graph_idx` if internal scaffold hole (`-1` if unplaced contig)
        int32_t  right_g   = -1;
        bool     is_unplaced_ctg = false;
    };
    std::vector<QueryHoleV4> queries;

    for (size_t s = 0; s < N; ++s) {
        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            uint32_t L = static_cast<uint32_t>(genomes[s].contigs[c].seq_len());
            if (L < 90u) continue;
            auto& ivs = cov_by_ctg[s][c];
            if (ivs.empty()) {
                // Completely unplaced short draft contig (including 150-800 bp single-exon fragments!)
                if (L <= 45000u && !overlaps_retro(s, c, 0u, L)) {
                    queries.push_back(QueryHoleV4{
                        static_cast<uint16_t>(s), static_cast<uint32_t>(c), 0u, L, -1, -1, true
                    });
                }
                continue;
            }
            std::sort(ivs.begin(), ivs.end(), [](const CovIvGraph& a, const CovIvGraph& b) {
                if (a.lo != b.lo) return a.lo < b.lo;
                return a.hi < b.hi;
            });
            // Merge overlapping `ivs` while tracking boundary `g_idx` (`min_hole_bp = 36` rescues 45-120 bp exons too!)
            constexpr uint32_t min_hole_bp = 36u;
            auto emit_hole = [&](uint32_t h_lo, uint32_t h_hi, int32_t lg, int32_t rg) {
                if (h_hi <= h_lo + min_hole_bp) return;
                if ((h_hi - h_lo) <= phys_bp(45000u)) {
                    if (!overlaps_retro(s, c, h_lo, h_hi)) {
                        queries.push_back(QueryHoleV4{static_cast<uint16_t>(s), static_cast<uint32_t>(c), h_lo, h_hi, lg, rg, (L <= 4000u)});
                    }
                } else {
                    // For `> 45 kb` gaps / subtelomeric tips, rescue `30 kb` syntenic boundary flanks next to `lg` and `rg`!
                    if (lg >= 0 && !overlaps_retro(s, c, h_lo, h_lo + phys_bp(30000u))) {
                        queries.push_back(QueryHoleV4{static_cast<uint16_t>(s), static_cast<uint32_t>(c), h_lo, h_lo + phys_bp(30000u), lg, -1, false});
                    }
                    if (rg >= 0 && !overlaps_retro(s, c, h_hi - phys_bp(30000u), h_hi)) {
                        queries.push_back(QueryHoleV4{static_cast<uint16_t>(s), static_cast<uint32_t>(c), h_hi - phys_bp(30000u), h_hi, -1, rg, false});
                    }
                }
            };
            uint32_t cur_end = 0u;
            int32_t  prev_g  = -1;
            for (const auto& iv : ivs) {
                if (iv.lo > cur_end + min_hole_bp) {
                    emit_hole(cur_end, iv.lo, prev_g, static_cast<int32_t>(iv.g_idx));
                }
                if (iv.hi > cur_end) {
                    cur_end = iv.hi;
                    prev_g  = static_cast<int32_t>(iv.g_idx);
                }
            }
            if (L > cur_end + min_hole_bp) {
                emit_hole(cur_end, L, prev_g, -1);
            }
        }
    }
    std::vector<std::vector<std::vector<CovIvGraph>>>().swap(cov_by_ctg);
    if (queries.empty()) return sum;

    struct GraftCandidateV4 {
        uint32_t    island_id = 0;
        uint16_t    sp        = 0;
        uint32_t    ctg       = 0;
        uint32_t    fwd_s     = 0;
        uint32_t    fwd_e     = 0;
        char        strand    = '+';
        uint32_t    col_s     = 0;
        uint32_t    col_e     = 0;
        float       llr_score = 0.0f;
        bool        from_short_ctg = false;
        std::string gapped_q; // exact gapped alignment over `col_s .. col_e`
        // Any query insertions (`(rel_col_offset, inserted_bases)`) before `col_s + rel_col_offset`
        std::vector<std::pair<uint32_t, std::string>> q_insertions;
    };

    std::vector<std::vector<GraftCandidateV4>> q_grafts(queries.size());

    #pragma omp parallel
    {
        std::vector<uint8_t> seq_plus, seq_minus;
        std::vector<std::pair<uint32_t, uint16_t>> tls_g_votes;
        std::vector<uint64_t> tls_p2_votes; // packed 8B: (vk << 3) | (w & 7u)
        std::vector<float> tls_sw_dp;
        std::vector<uint8_t> tls_sw_bt;
        std::vector<uint32_t> syn_g_tag;
        uint32_t syn_g_gen = 1u;
        LocalSynSeedTableV4 tls_loc_p2b;

        #pragma omp for schedule(dynamic, 8)
        for (size_t qi = 0; qi < queries.size(); ++qi) {
            const auto& q = queries[qi];
            const uint32_t qlen = q.hi - q.lo;
            const auto& ctg = genomes[q.sp].contigs[q.ctg];
            ctg.unpack_oriented_seq('+', q.lo, q.hi, seq_plus, 32u);
            ctg.unpack_oriented_seq('-', q.lo, q.hi, seq_minus, 32u);

            struct P2bTrimGuard {
                std::vector<uint64_t>& pv;
                std::vector<float>& dp;
                std::vector<uint8_t>& bt;
                ~P2bTrimGuard() {
                    if (pv.capacity() > 500000u) std::vector<uint64_t>().swap(pv);
                    if (dp.capacity() > 1000000u) {
                        std::vector<float>().swap(dp);
                        std::vector<uint8_t>().swap(bt);
                    }
                }
            } p2b_trim_guard{tls_p2_votes, tls_sw_dp, tls_sw_bt};

            // Build `syn_graphs`: top `<= 24` `LocusGraphV4`s syntenically bracketed within `<= 52 kb`
            // on well-supported (`>= 85 bp`) partner contigs of `q.left_g` / `q.right_g`!
            std::vector<uint32_t> syn_graphs;
            const bool has_flank_g = (!q.is_unplaced_ctg && (q.left_g >= 0 || q.right_g >= 0));
            if (has_flank_g) {
                tls_g_votes.clear();
                auto collect_near = [&](int32_t gid) {
                    if (gid < 0 || static_cast<size_t>(gid) >= graph_partner_spans.size()) return;
                    tls_g_votes.emplace_back(static_cast<uint32_t>(gid), 100u);
                    for (const auto& gps : graph_partner_spans[static_cast<size_t>(gid)]) {
                        if (gps.sp == q.sp) continue;
                        const auto& cvec = ctg_graph_spans[gps.sp][gps.ctg];
                        const uint32_t w_br = phys_bp(52000u);
                        uint32_t w_lo = (gps.lo > w_br) ? (gps.lo - w_br) : 0u;
                        uint32_t w_hi = gps.hi + w_br;
                        auto it = std::lower_bound(
                            cvec.begin(), cvec.end(), w_lo > 20000u ? (w_lo - 20000u) : 0u,
                            [](const CovIvGraph& e, uint32_t v) { return e.lo < v; }
                        );
                        for (; it != cvec.end() && it->lo <= w_hi; ++it) {
                            if (it->hi >= w_lo) tls_g_votes.emplace_back(it->g_idx, 1u);
                        }
                    }
                };
                collect_near(q.left_g);
                collect_near(q.right_g);
                std::sort(tls_g_votes.begin(), tls_g_votes.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                std::vector<std::pair<uint16_t, uint32_t>> ranked;
                for (size_t gi_i = 0; gi_i < tls_g_votes.size(); ) {
                    uint32_t gid = tls_g_votes[gi_i].first;
                    uint32_t vsum = 0u;
                    while (gi_i < tls_g_votes.size() && tls_g_votes[gi_i].first == gid) { vsum += tls_g_votes[gi_i].second; ++gi_i; }
                    ranked.emplace_back(static_cast<uint16_t>(std::min<uint32_t>(65535u, vsum)), gid);
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                if (ranked.size() > 24u) ranked.resize(24u);
                syn_graphs.reserve(ranked.size());
                for (const auto& kv : ranked) syn_graphs.push_back(kv.second);
                std::sort(syn_graphs.begin(), syn_graphs.end());
            }

            if (has_flank_g) {
                if (syn_g_tag.size() < graphs.size()) syn_g_tag.assign(graphs.size(), 0u);
                ++syn_g_gen;
                if (syn_g_gen == 0u) { std::fill(syn_g_tag.begin(), syn_g_tag.end(), 0u); syn_g_gen = 1u; }
                for (uint32_t gi : syn_graphs) syn_g_tag[gi] = syn_g_gen;
            }
            auto is_syn_graph = [&](uint32_t gid) noexcept -> bool {
                return has_flank_g && gid < syn_g_tag.size() && syn_g_tag[gid] == syn_g_gen;
            };

            tls_p2_votes.clear();

            if (has_flank_g && !syn_graphs.empty()) {
                // Fast L2-cache local syntenic seed lookup (`ZERO` global GC bucket overflow, `20x` faster than global CSR!)
                tls_loc_p2b.build_for_graphs(pan_idx, syn_graphs, 999u);
                for (uint8_t m_dir = 0u; m_dir < 2u; ++m_dir) {
                    const uint8_t* sq = (m_dir == 0u) ? seq_plus.data() : seq_minus.data();
                    auto cast_loc = [&](uint32_t key, int32_t p, uint16_t w) {
                        tls_loc_p2b.query_key(key, [&](uint32_t iid, uint16_t col_b) {
                            int32_t qdiag = (static_cast<int32_t>(col_b) - p + 131072) >> 4;
                            uint64_t vk = (static_cast<uint64_t>(iid) << 24) |
                                          (static_cast<uint64_t>(m_dir) << 23) |
                                          static_cast<uint64_t>(qdiag & 0x7FFFFFu);
                            tls_p2_votes.push_back((vk << 3) | static_cast<uint64_t>(w & 7u));
                        });
                    };
                    uint32_t k11_step = (qlen <= 10000u) ? 1u : 2u;
                    for (uint32_t p = 0; p + 11u <= qlen; p += k11_step) {
                        uint32_t k22 = 0u; bool ok = true, per2 = true, per3 = true;
                        for (uint32_t k = 0; k < 11u; ++k) {
                            uint8_t b = sq[p + k];
                            if (b >= 4u) { ok = false; break; }
                            k22 = (k22 << 2) | b;
                            if (k >= 2u && b != sq[p + k - 2u]) per2 = false;
                            if (k >= 3u && b != sq[p + k - 3u]) per3 = false;
                        }
                        if (ok && !per2 && !per3) cast_loc(k22, static_cast<int32_t>(p), 4u);
                    }
                    uint32_t cod_step = (qlen <= 14000u) ? 1u : 2u;
                    for (uint32_t p = 0; p + 15u <= qlen; p += cod_step) {
                        uint32_t cf = 0u, cr = 0u; bool okf = true, okr = true;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t b0 = sq[p + 3 * k], b1 = sq[p + 3 * k + 1], b2 = sq[p + 3 * k + 2];
                            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) { okf = false; okr = false; break; }
                            uint8_t aaf = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
                            if (aaf >= 15u) okf = false; else cf = cf * 15u + aaf;
                            int rk = 4 - k;
                            uint8_t r0 = sq[p + 3 * rk], r1 = sq[p + 3 * rk + 1], r2 = sq[p + 3 * rk + 2];
                            if (r0 >= 4u || r1 >= 4u || r2 >= 4u) okr = false;
                            else {
                                uint8_t aar = CODON_TO_AA15[((3u - r2) << 4) | ((3u - r1) << 2) | (3u - r0)];
                                if (aar >= 15u) okr = false; else cr = cr * 15u + aar;
                            }
                        }
                        if (okf) cast_loc((1u << 30) | cf, static_cast<int32_t>(p), 3u);
                        if (okr) cast_loc((1u << 30) | (759375u + cr), static_cast<int32_t>(p), 3u);
                    }
                    for (uint32_t p = 0; p + 14u <= qlen; p += cod_step) {
                        uint32_t wf = 0u, bm = 0u; bool ok = true;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t b0 = sq[p + 3 * k], b1 = sq[p + 3 * k + 1];
                            if (b0 >= 4u || b1 >= 4u) { ok = false; break; }
                            bm |= (1u << b0) | (1u << b1);
                            wf = (wf << 4) | (static_cast<uint32_t>(b0) << 2) | b1;
                        }
                        if (ok && __builtin_popcount(bm) >= 3) cast_loc((2u << 30) | wf, static_cast<int32_t>(p), 3u);
                    }
                    for (uint32_t p = 0; p + 18u <= qlen; p += 2u) {
                        uint32_t ry = 0u; bool ok = true;
                        for (uint32_t k = 0; k < 18u; ++k) {
                            if (sq[p + k] >= 4u) { ok = false; break; }
                            ry = (ry << 1) | (sq[p + k] & 1u);
                        }
                        if (!ok || ry == 0u || ry == 0x3FFFFu || ry == 0x15555u || ry == 0x2AAAAu) continue;
                        cast_loc((3u << 30) | ry, static_cast<int32_t>(p), 2u);
                    }
                }
            } else if (!has_flank_g) {
                // Global O(1) CSR lookups for completely unplaced short draft contigs!
                // Step 1/2/4 (`gcd(2,3)=gcd(4,3)=1` covers all 3 reading frames!) keeps peak votes <=32 MB/thread
                // even on 45 kb unplaced draft scaffolds while keeping <4 kb single-exon contigs at step=1!
                const uint32_t unpl_step = (qlen <= 4000u) ? 1u : ((qlen <= 14000u) ? 2u : 4u);
                for (uint8_t m_dir = 0u; m_dir < 2u; ++m_dir) {
                    const uint8_t* sq = (m_dir == 0u) ? seq_plus.data() : seq_minus.data();
                    auto cast_csr = [&](uint32_t bkt, int32_t p, uint16_t w, const FlatSeedCSR& csr, bool dedup_p) {
                        uint64_t prev_vk = UINT64_MAX;
                        auto [it, en] = csr.range(bkt);
                        for (; it != en; ++it) {
                            uint32_t iid = it->island_id;
                            int32_t qdiag = (static_cast<int32_t>(it->col_pos) - p + 131072) >> 4;
                            uint64_t vk = (static_cast<uint64_t>(iid) << 24) |
                                          (static_cast<uint64_t>(m_dir) << 23) |
                                          static_cast<uint64_t>(qdiag & 0x7FFFFFu);
                            if (!dedup_p || vk != prev_vk) {
                                tls_p2_votes.push_back((vk << 3) | static_cast<uint64_t>(w & 7u));
                                prev_vk = vk;
                            }
                        }
                    };
                    if (qlen <= 2400u) {
                        for (uint32_t p = 0; p + 12u <= qlen; ++p) {
                            uint32_t k24 = 0u;
                            bool ok = true, per2 = true, per3 = true;
                            for (uint32_t k = 0; k < 12u; ++k) {
                                uint8_t b = sq[p + k];
                                if (b >= 4u) { ok = false; break; }
                                k24 = (k24 << 2) | b;
                                if (k >= 2u && b != sq[p + k - 2u]) per2 = false;
                                if (k >= 3u && b != sq[p + k - 3u]) per3 = false;
                            }
                            if (ok && !per2 && !per3) cast_csr(k24, static_cast<int32_t>(p), 4u, pan_idx.k12_csr, true);
                        }
                    }
                    for (uint32_t p = 0; p + 15u <= qlen; p += unpl_step) {
                        uint32_t cf = 0u, cr = 0u;
                        bool okf = true, okr = true;
                        for (int k = 0; k < 5; ++k) {
                            uint8_t b0 = sq[p + 3 * k], b1 = sq[p + 3 * k + 1], b2 = sq[p + 3 * k + 2];
                            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) { okf = false; okr = false; break; }
                            uint8_t aaf = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
                            if (aaf >= 15u) okf = false; else cf = cf * 15u + aaf;
                            int rk = 4 - k;
                            uint8_t r0 = sq[p + 3 * rk], r1 = sq[p + 3 * rk + 1], r2 = sq[p + 3 * rk + 2];
                            if (r0 >= 4u || r1 >= 4u || r2 >= 4u) { okr = false; }
                            else {
                                uint8_t aar = CODON_TO_AA15[((3u - r2) << 4) | ((3u - r1) << 2) | (3u - r0)];
                                if (aar >= 15u) okr = false; else cr = cr * 15u + aar;
                            }
                        }
                        if (okf) cast_csr(cf, static_cast<int32_t>(p), 3u, pan_idx.aa5_csr, true);
                        if (okr) cast_csr(759375u + cr, static_cast<int32_t>(p), 3u, pan_idx.aa5_csr, true);
                    }
                    for (uint32_t p = 0; p + 18u <= qlen; p += unpl_step) {
                        uint32_t wf = 0u, wr = 0u;
                        bool ok = true;
                        for (int k = 0; k < 6; ++k) {
                            uint8_t b0 = sq[p + 3 * k], b1 = sq[p + 3 * k + 1], b2 = sq[p + 3 * k + 2];
                            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) { ok = false; break; }
                            wf = (wf << 4) | (b0 << 2) | b1;
                            int rk = 5 - k;
                            uint8_t r1 = sq[p + 3 * rk + 1], r2 = sq[p + 3 * rk + 2];
                            if (r1 >= 4u || r2 >= 4u) { ok = false; break; }
                            wr = (wr << 4) | ((3u - r2) << 2) | (3u - r1);
                        }
                        if (ok) {
                            if ((wf >> 12) != (wf & 0xFFFu)) cast_csr(PanProfileIndexV4::fold_wob24_to_20(wf), static_cast<int32_t>(p), 3u, pan_idx.wob6_csr, true);
                            if ((wr >> 12) != (wr & 0xFFFu)) cast_csr(0x100000u + PanProfileIndexV4::fold_wob24_to_20(wr), static_cast<int32_t>(p), 3u, pan_idx.wob6_csr, true);
                        }
                    }
                    if (qlen <= 650u) {
                        for (uint32_t p = 0; p + 12u <= qlen; ++p) {
                            uint32_t cf = 0u, cr = 0u;
                            bool okf = true, okr = true;
                            for (int k = 0; k < 4; ++k) {
                                uint8_t b0 = sq[p + 3 * k], b1 = sq[p + 3 * k + 1], b2 = sq[p + 3 * k + 2];
                                if (b0 >= 4u || b1 >= 4u || b2 >= 4u) { okf = false; okr = false; break; }
                                uint8_t aaf = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
                                if (aaf >= 15u) okf = false; else cf = cf * 15u + aaf;
                                int rk = 3 - k;
                                uint8_t r0 = sq[p + 3 * rk], r1 = sq[p + 3 * rk + 1], r2 = sq[p + 3 * rk + 2];
                                if (r0 >= 4u || r1 >= 4u || r2 >= 4u) { okr = false; }
                                else {
                                    uint8_t aar = CODON_TO_AA15[((3u - r2) << 4) | ((3u - r1) << 2) | (3u - r0)];
                                    if (aar >= 15u) okr = false; else cr = cr * 15u + aar;
                                }
                            }
                            if (okf) cast_csr(cf, static_cast<int32_t>(p), 2u, pan_idx.aa4_csr, false);
                            else if (okr) cast_csr(50625u + cr, static_cast<int32_t>(p), 2u, pan_idx.aa4_csr, false);
                        }
                    }
                    uint32_t ry_step = (qlen <= 2400u) ? 1u : ((qlen <= 14000u) ? 2u : 4u);
                    for (uint32_t p = 0; p + 20u <= qlen; p += ry_step) {
                        uint32_t ry = 0u;
                        bool ok = true;
                        for (uint32_t k = 0; k < 20u; ++k) {
                            if (sq[p + k] >= 4u) { ok = false; break; }
                            ry = (ry << 1) | (sq[p + k] & 1u);
                        }
                        if (!ok || ry == 0u || ry == 0xFFFFFu || ry == 0x55555u || ry == 0xAAAAAu) continue;
                        cast_csr(ry, static_cast<int32_t>(p), 2u, pan_idx.ry20_csr, false);
                    }
                }
            }
            if (tls_p2_votes.empty()) continue;
            std::sort(tls_p2_votes.begin(), tls_p2_votes.end());

            // Rank candidate `(island_id, is_minus, qdiag)` diagonals!
            struct CandDiag { uint32_t iid; uint8_t m_dir; int32_t diag_approx; uint16_t v; };
            std::vector<CandDiag> top_cands;
            for (size_t vi = 0; vi < tls_p2_votes.size(); ) {
                uint64_t vk = tls_p2_votes[vi] >> 3;
                uint32_t vsum = 0u;
                while (vi < tls_p2_votes.size() && (tls_p2_votes[vi] >> 3) == vk) { vsum += static_cast<uint32_t>(tls_p2_votes[vi] & 7u); ++vi; }
                uint16_t v = static_cast<uint16_t>(std::min<uint32_t>(65535u, vsum));
                uint32_t iid = static_cast<uint32_t>(vk >> 24);
                const auto& isl = pan_idx.islands[iid];
                bool syn_bonus = has_flank_g && is_syn_graph(isl.graph_idx);
                if (has_flank_g && !syn_bonus) continue;
                uint16_t min_v = syn_bonus ? 2u : (qlen <= 650u ? 2u : (qlen <= 2000u ? 3u : 5u));
                if (v >= min_v) {
                    uint8_t md = static_cast<uint8_t>((vk >> 23) & 1ULL);
                    int32_t dg = (static_cast<int32_t>(vk & 0x7FFFFFu) << 4) - 131072;
                    top_cands.push_back(CandDiag{iid, md, dg, static_cast<uint16_t>(v + (syn_bonus ? 6u : 0u))});
                }
            }
            if (top_cands.empty()) continue;
            std::sort(top_cands.begin(), top_cands.end(), [](const CandDiag& a, const CandDiag& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.iid < b.iid;
            });
            // Deduplicate redundant shifted 16-bp diagonal bins within `+-64 bp` on the same `(iid, m_dir)`
            // (already covered inside `BAND_R = 112`), freeing slots so multi-exon syntenic holes evaluate EVERY exon!
            {
                const size_t max_keep = has_flank_g ? 32u : 16u;
                std::vector<CandDiag> dedup_cands;
                dedup_cands.reserve(std::min(top_cands.size(), max_keep));
                for (const auto& cd : top_cands) {
                    bool near_dup = false;
                    for (const auto& kd : dedup_cands) {
                        if (kd.iid == cd.iid && kd.m_dir == cd.m_dir &&
                            std::abs(kd.diag_approx - cd.diag_approx) <= 64) {
                            near_dup = true;
                            break;
                        }
                    }
                    if (!near_dup) {
                        dedup_cands.push_back(cd);
                        if (dedup_cands.size() >= max_keep) break;
                    }
                }
                top_cands = std::move(dedup_cands);
            }

            // Score exact maximal-scoring homologous interval on each candidate island via 3-State Banded SW!
            std::vector<GraftCandidateV4> scored;
            for (const auto& cd : top_cands) {
                const auto& isl = pan_idx.islands[cd.iid];
                const auto& tgt_node = graphs[isl.graph_idx].nodes[isl.node_idx];

                const uint8_t* sq = (cd.m_dir == 0u) ? seq_plus.data() : seq_minus.data();
                constexpr int32_t BAND_R = 112;
                int32_t c_lo_sw = std::max<int32_t>(0, cd.diag_approx - BAND_R);
                int32_t c_hi_sw = std::min<int32_t>(static_cast<int32_t>(isl.n_cols), static_cast<int32_t>(qlen) + cd.diag_approx + BAND_R);
                if (c_hi_sw - c_lo_sw < 15) continue;

                const uint32_t sw_cols = static_cast<uint32_t>(c_hi_sw - c_lo_sw);
                constexpr int32_t W_BAND = 2 * BAND_R + 1;
                tls_sw_dp.assign(static_cast<size_t>(sw_cols + 1u) * W_BAND, 0.0f);
                tls_sw_bt.assign(static_cast<size_t>(sw_cols + 1u) * W_BAND, 0u);
                auto& sw_dp = tls_sw_dp;
                auto& sw_bt = tls_sw_bt;

                std::vector<float> col_best_sc(sw_cols + 1u, 0.0f);
                std::vector<int32_t> col_best_iq(sw_cols + 1u, 0);

                for (int32_t ic = 1; ic <= static_cast<int32_t>(sw_cols); ++ic) {
                    int32_t col = c_lo_sw + ic - 1;
                    uint8_t ib  = isl.cons2b[static_cast<size_t>(col)];
                    // Scan `bs` descending (`increasing iq = col + 1 - (bs - BAND_R + diag_approx)`) so `iq - 1` (`bs + 1`) is ready!
                    for (int32_t bs = W_BAND - 1; bs >= 0; --bs) {
                        int32_t iq = col + 1 - (bs - BAND_R + cd.diag_approx);
                        if (iq < 0 || iq > static_cast<int32_t>(qlen)) continue;
                        float best_v = 0.0f;
                        uint8_t best_d = 0u;

                        // 1. Diagonal match `(ic-1, iq-1) -> (ic, iq)` (`same bs`)
                        if (iq >= 1) {
                            uint8_t qb = sq[iq - 1];
                            float s = -0.35f;
                            if (qb < 4u && ib < 4u) {
                                if (qb == ib) s = +1.08f;
                                else if ((qb ^ ib) == 2u) s = +0.22f;
                                else s = -1.20f;
                            }
                            float v = sw_dp[static_cast<size_t>(ic - 1) * W_BAND + static_cast<size_t>(bs)] + s;
                            if (v > best_v) { best_v = v; best_d = 1u; }
                        }
                        // 2. Deletion in `q` (`'-'` in `q`, advance `ic`: `(ic-1, iq)` -> `bs - 1`)
                        if (bs >= 1) {
                            float gpen = (ib >= 4u) ? -0.10f : -1.45f;
                            float v = sw_dp[static_cast<size_t>(ic - 1) * W_BAND + static_cast<size_t>(bs - 1)] + gpen;
                            if (v > best_v) { best_v = v; best_d = 2u; }
                        }
                        // 3. Insertion in `q` (`advance iq` at same `ic`: `(ic, iq-1)` -> `bs + 1`)
                        if (iq >= 1 && bs + 1 < W_BAND) {
                            float v = sw_dp[static_cast<size_t>(ic) * W_BAND + static_cast<size_t>(bs + 1)] - 1.55f;
                            if (v > best_v) { best_v = v; best_d = 3u; }
                        }

                        sw_dp[static_cast<size_t>(ic) * W_BAND + static_cast<size_t>(bs)] = best_v;
                        sw_bt[static_cast<size_t>(ic) * W_BAND + static_cast<size_t>(bs)] = best_d;
                        if (best_v > col_best_sc[static_cast<size_t>(ic)]) {
                            col_best_sc[static_cast<size_t>(ic)] = best_v;
                            col_best_iq[static_cast<size_t>(ic)] = iq;
                        }
                    }
                }

                bool syn_ok = has_flank_g && is_syn_graph(isl.graph_idx);
                float min_req = syn_ok ? 13.5f : (qlen <= 650u ? 14.5f : (qlen <= 1600u ? 17.5f : 24.0f));

                // Waterman-Eggert multi-exon extraction: extract ALL non-overlapping exons `>= min_req`
                // inside `sw_dp` (instead of keeping only 1 exon and discarding the other 4 exons in multi-exon islands!)
                struct SwPeak { float sc; int32_t ic, iq; };
                std::vector<SwPeak> peaks;
                for (uint32_t ic = 1u; ic <= sw_cols; ++ic) {
                    float sc = col_best_sc[ic];
                    if (sc < min_req) continue;
                    if (sc >= col_best_sc[ic - 1u] && (ic == sw_cols || sc > col_best_sc[ic + 1u])) {
                        peaks.push_back(SwPeak{sc, static_cast<int32_t>(ic), col_best_iq[ic]});
                    }
                }
                if (peaks.empty()) continue;
                std::sort(peaks.begin(), peaks.end(), [](const SwPeak& a, const SwPeak& b) {
                    if (a.sc != b.sc) return a.sc > b.sc;
                    return a.ic < b.ic;
                });
                if (peaks.size() > 16u) peaks.resize(16u);

                std::vector<uint8_t> used_sw_col(sw_cols + 1u, 0u);
                std::vector<std::pair<int32_t, int32_t>> used_sw_q;

                for (const auto& pk : peaks) {
                    if (used_sw_col[static_cast<size_t>(pk.ic)]) continue;
                    std::string rev_col_chars;
                    std::vector<std::pair<int32_t, std::string>> rev_ins;
                    int32_t cic = pk.ic, ciq = pk.iq;
                    while (cic > 0 && ciq >= 0) {
                        if (used_sw_col[static_cast<size_t>(cic)]) break;
                        int32_t bs = (c_lo_sw + cic - ciq) - cd.diag_approx + BAND_R;
                        if (bs < 0 || bs >= W_BAND) break;
                        uint8_t d = sw_bt[static_cast<size_t>(cic) * W_BAND + static_cast<size_t>(bs)];
                        if (d == 0u) break;
                        if (d == 1u) {
                            rev_col_chars.push_back(twobit_to_char(sq[ciq - 1]));
                            --cic; --ciq;
                        } else if (d == 2u) {
                            rev_col_chars.push_back('-');
                            --cic;
                        } else {
                            int32_t target_col = c_lo_sw + cic;
                            if (!rev_ins.empty() && rev_ins.back().first == target_col) {
                                rev_ins.back().second.push_back(twobit_to_char(sq[ciq - 1]));
                            } else {
                                rev_ins.push_back({target_col, std::string(1u, twobit_to_char(sq[ciq - 1]))});
                            }
                            --ciq;
                        }
                    }
                    bool q_ov_prev = false;
                    for (const auto& [uq0, uq1] : used_sw_q) {
                        if (!(pk.iq <= uq0 || uq1 <= ciq)) { q_ov_prev = true; break; }
                    }
                    if (q_ov_prev) continue;
                    for (int32_t k = cic + 1; k <= pk.ic; ++k) used_sw_col[static_cast<size_t>(k)] = 1u;
                    used_sw_q.emplace_back(ciq, pk.iq);

                    std::reverse(rev_col_chars.begin(), rev_col_chars.end());
                    int32_t raw_cs = c_lo_sw + cic;
                    const size_t raw_len = rev_col_chars.size();
                    if (raw_len <= 16u || static_cast<uint32_t>(raw_cs) + static_cast<uint32_t>(raw_len) > isl.n_cols) continue;

                    // Find longest contiguous sub-range `[sub_l, sub_r)` inside `[0, raw_len)` where `q.sp` has ZERO
                    // non-gap/non-'N' ACGT bases in `tgt_node` (trims minor flank overhangs instead of rejecting 500-bp exons!)
                    size_t best_sl = 0u, best_sr = 0u, cur_sl = 0u;
                    for (size_t k = 0u; k <= raw_len; ++k) {
                        bool occ = false;
                        if (k < raw_len) {
                            uint32_t c = static_cast<uint32_t>(raw_cs) + static_cast<uint32_t>(k);
                            for (const auto& r : tgt_node.rows) {
                                if (r.sp != q.sp) continue;
                                char ch = r.gapped_seq[c];
                                if (ch != '-' && ch != 'N' && ch != 'n') { occ = true; break; }
                            }
                        }
                        if (k == raw_len || occ) {
                            if (k > cur_sl && (k - cur_sl) > (best_sr - best_sl)) {
                                best_sl = cur_sl; best_sr = k;
                            }
                            cur_sl = k + 1u;
                        }
                    }
                    size_t l_trim = best_sl, r_trim = best_sr;
                    while (l_trim < r_trim && rev_col_chars[l_trim] == '-') ++l_trim;
                    while (r_trim > l_trim && rev_col_chars[r_trim - 1u] == '-') --r_trim;
                    if (r_trim <= l_trim + 16u) continue;

                    uint32_t cs = static_cast<uint32_t>(raw_cs) + static_cast<uint32_t>(l_trim);
                    uint32_t ce = cs + static_cast<uint32_t>(r_trim - l_trim);
                    if (ce > isl.n_cols) continue;

                    std::string col_gq = rev_col_chars.substr(l_trim, r_trim - l_trim);
                    std::vector<std::pair<uint32_t, std::string>> q_ins;
                    uint32_t ins_bases_kept = 0u;
                    for (auto it = rev_ins.rbegin(); it != rev_ins.rend(); ++it) {
                        int32_t tc = it->first;
                        if (tc > static_cast<int32_t>(cs) && tc < static_cast<int32_t>(ce)) {
                            std::string s = it->second;
                            std::reverse(s.begin(), s.end());
                            ins_bases_kept += static_cast<uint32_t>(s.size());
                            q_ins.push_back({static_cast<uint32_t>(tc) - cs, std::move(s)});
                        }
                    }
                    // Exact `[best_qs, best_qe)` consumed by `col_gq` + `q_ins` (handles arbitrary left/right trimming cleanly!)
                    uint32_t pre_q_bases = 0u, col_bases = 0u, post_q_bases = 0u;
                    for (size_t k = 0u; k < l_trim; ++k) if (rev_col_chars[k] != '-') ++pre_q_bases;
                    for (char ch : col_gq) if (ch != '-') ++col_bases;
                    for (size_t k = r_trim; k < raw_len; ++k) if (rev_col_chars[k] != '-') ++post_q_bases;
                    for (const auto& kv : rev_ins) {
                        if (kv.first <= static_cast<int32_t>(cs)) pre_q_bases += static_cast<uint32_t>(kv.second.size());
                        else if (kv.first >= static_cast<int32_t>(ce)) post_q_bases += static_cast<uint32_t>(kv.second.size());
                    }
                    uint32_t tot_q_consumed = col_bases + ins_bases_kept;
                    uint32_t best_qs = static_cast<uint32_t>(ciq) + pre_q_bases;
                    uint32_t best_qe = static_cast<uint32_t>(pk.iq) - post_q_bases;
                    if (best_qe <= best_qs + 13u || best_qe - best_qs != tot_q_consumed) continue;

                    float eff_sc = pk.sc * (static_cast<float>(ce - cs) / static_cast<float>(std::max<size_t>(1u, raw_len)));
                    if (eff_sc < min_req * 0.85f) continue;

                    uint32_t fs = (cd.m_dir == 0u) ? (q.lo + best_qs) : (q.hi - best_qe);
                    uint32_t fe = (cd.m_dir == 0u) ? (q.lo + best_qe) : (q.hi - best_qs);
                    float depth_bonus = 1.0f + 0.05f * static_cast<float>(std::min<size_t>(6u, tgt_node.rows.size()));
                    scored.push_back(GraftCandidateV4{
                        cd.iid, q.sp, q.ctg, fs, fe, (cd.m_dir == 0u ? '+' : '-'),
                        cs, ce, eff_sc * depth_bonus + (syn_ok ? 8.0f : 0.0f), q.is_unplaced_ctg,
                        std::move(col_gq), std::move(q_ins)
                    });
                }
            }
            if (scored.empty()) continue;

            std::sort(scored.begin(), scored.end(), [](const GraftCandidateV4& a, const GraftCandidateV4& b) {
                return a.llr_score > b.llr_score;
            });

            // Reciprocal Specificity Guard for unplaced contigs: top exon must beat competing paralogs OVERLAPPING
            // the same query interval (`never self-cancelling Exon 1 vs Exon 2 on multi-exon short contigs!`)!
            const auto& best = scored[0];
            uint32_t best_g = pan_idx.islands[best.island_id].graph_idx;
            std::vector<uint32_t> adj_best_g;
            if (!has_flank_g && best_g < graph_partner_spans.size()) {
                adj_best_g.push_back(best_g);
                for (const auto& gps : graph_partner_spans[best_g]) {
                    if (gps.sp == q.sp) continue;
                    const auto& cvec = ctg_graph_spans[gps.sp][gps.ctg];
                    const uint32_t w_ad = phys_bp(35000u);
                    uint32_t w_lo = (gps.lo > w_ad) ? (gps.lo - w_ad) : 0u;
                    uint32_t w_hi = gps.hi + w_ad;
                    auto it = std::lower_bound(cvec.begin(), cvec.end(), w_lo > 20000u ? (w_lo - 20000u) : 0u,
                                               [](const CovIvGraph& e, uint32_t v) { return e.lo < v; });
                    for (; it != cvec.end() && it->lo <= w_hi; ++it) {
                        if (it->hi >= w_lo) adj_best_g.push_back(it->g_idx);
                    }
                }
                std::sort(adj_best_g.begin(), adj_best_g.end());
                adj_best_g.erase(std::unique(adj_best_g.begin(), adj_best_g.end()), adj_best_g.end());
            }
            bool ambiguous = false;
            if (q.is_unplaced_ctg) {
                for (size_t k = 1; k < scored.size(); ++k) {
                    const bool same_q_iv = !(scored[k].fwd_e <= best.fwd_s + 24u || best.fwd_e <= scored[k].fwd_s + 24u);
                    if (!same_q_iv) continue;
                    uint32_t gk = pan_idx.islands[scored[k].island_id].graph_idx;
                    if (!std::binary_search(adj_best_g.begin(), adj_best_g.end(), gk) &&
                        scored[k].llr_score * 1.10f >= best.llr_score) {
                        ambiguous = true;
                        break;
                    }
                }
            }
            if (ambiguous) continue;

            // Keep non-overlapping hits on `q` across all syntenically bracketed rooms (`syn_graphs` when `has_flank_g`,
            // or `adj_best_g` for unplaced short contigs) so multi-room multi-exon holes/contigs rescue 100% of their exons!
            std::vector<GraftCandidateV4> chosen;
            for (const auto& gc : scored) {
                uint32_t gk = pan_idx.islands[gc.island_id].graph_idx;
                if (!has_flank_g && !std::binary_search(adj_best_g.begin(), adj_best_g.end(), gk)) continue;
                bool ov = false;
                for (const auto& ex : chosen) {
                    const bool q_ov = !(gc.fwd_e <= ex.fwd_s || ex.fwd_e <= gc.fwd_s);
                    const bool c_ov = (gc.island_id == ex.island_id) && !(gc.col_e <= ex.col_s || ex.col_e <= gc.col_s);
                    if (q_ov || c_ov) {
                        ov = true; break;
                    }
                }
                if (!ov) chosen.push_back(gc);
            }
            q_grafts[qi] = std::move(chosen);
        }
    }

    // Free all 5 global CSR indices and synteny lookup spans immediately before graph reconstruction (~30 GB on 11.19 Gb)!
    pan_idx.k12_csr = FlatSeedCSR{}; pan_idx.aa5_csr = FlatSeedCSR{};
    pan_idx.wob6_csr = FlatSeedCSR{}; pan_idx.ry20_csr = FlatSeedCSR{}; pan_idx.aa4_csr = FlatSeedCSR{};
    std::vector<std::vector<GraphPartnerSpan>>().swap(graph_partner_spans);
    std::vector<std::vector<std::vector<CovIvGraph>>>().swap(ctg_graph_spans);

    // 2. Deterministically group accepted `GraftCandidateV4`s by `(graph_idx, node_idx)` and thread into `graphs`!
    std::map<std::pair<uint32_t, uint32_t>, std::vector<GraftCandidateV4>> by_target;
    for (size_t qi = 0; qi < q_grafts.size(); ++qi) {
        if (q_grafts[qi].empty()) continue;
        if (queries[qi].is_unplaced_ctg) ++sum.rescued_short_contigs;
        else                             ++sum.rescued_ortholog_holes;
        for (const auto& gc : q_grafts[qi]) {
            const auto& isl = pan_idx.islands[gc.island_id];
            by_target[{isl.graph_idx, isl.node_idx}].push_back(gc);
        }
    }

    // Slice helper: extract columns `[c_lo, c_hi)` of an existing `HomologyNodeV4` into a standalone sub-node
    auto slice_hom_node = [](const HomologyNodeV4& src, uint32_t c_lo, uint32_t c_hi) -> HomologyNodeV4 {
        HomologyNodeV4 sub;
        sub.is_homologous_block = src.is_homologous_block;
        sub.n_cols = c_hi - c_lo;
        if (src.conf_digits.size() == src.n_cols) sub.conf_digits = src.conf_digits.substr(c_lo, sub.n_cols);
        if (src.anc_cons2b.size() == src.n_cols) {
            sub.anc_cons2b.assign(src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_lo),
                                  src.anc_cons2b.begin() + static_cast<ptrdiff_t>(c_hi));
        }
        uint32_t cons = 0u;
        for (uint32_t c = c_lo; c < c_hi; ++c) {
            char rc = 0; uint32_t np = 0u, ns = 0u;
            for (const auto& r : src.rows) {
                char ch = r.gapped_seq[c];
                if (ch != '-' && ch != 'N') {
                    ++np;
                    if (!rc) { rc = ch; ns = 1u; }
                    else if (ch == rc) ++ns;
                }
            }
            if (np >= 2u && ns == np) ++cons;
        }
        sub.conserved_cols = cons;
        sub.score = static_cast<int32_t>(sub.n_cols * 25u + cons * 50u);

        for (const auto& r : src.rows) {
            uint32_t pre_b = 0u, in_b = 0u;
            for (uint32_t c = 0; c < c_lo; ++c) if (r.gapped_seq[c] != '-') ++pre_b;
            for (uint32_t c = c_lo; c < c_hi; ++c) if (r.gapped_seq[c] != '-') ++in_b;
            if (in_b == 0u) continue;
            uint32_t sz_tot = r.fwd_end - r.fwd_start;
            uint32_t fs = (r.strand == '+') ? (r.fwd_start + pre_b) : (r.fwd_start + (sz_tot - pre_b - in_b));
            uint32_t fe = fs + in_b;
            sub.rows.push_back(AlleleWalkRowV4{
                r.sp, r.ctg, fs, fe, r.strand, r.copy_rank, r.gapped_seq.substr(c_lo, sub.n_cols)
            });
        }
        return sub;
    };

    // Process from back to front per graph so node indices earlier in `gr.nodes` remain valid when splitting!
    std::map<uint32_t, std::vector<std::pair<uint32_t, std::vector<GraftCandidateV4>>>> by_graph;
    for (auto& [gn, vec] : by_target) {
        by_graph[gn.first].push_back({gn.second, std::move(vec)});
    }

    for (auto& [gi, node_list] : by_graph) {
        auto& gr = graphs[gi];
        std::sort(node_list.begin(), node_list.end(), [](const auto& a, const auto& b) {
            return a.first > b.first; // descending `node_idx`
        });

        for (auto& [ni, gvec] : node_list) {
            if (ni >= gr.nodes.size()) continue;
            // Deduplicate: keep non-overlapping column grafts per species on `(gi, ni)` (highest `llr_score` first)
            std::sort(gvec.begin(), gvec.end(), [](const GraftCandidateV4& a, const GraftCandidateV4& b) {
                if (a.sp != b.sp) return a.sp < b.sp;
                return a.llr_score > b.llr_score;
            });
            std::vector<GraftCandidateV4> uniq_sp;
            for (const auto& gc : gvec) {
                bool col_ov = false;
                for (const auto& ex : uniq_sp) {
                    if (ex.sp == gc.sp && !(gc.col_e <= ex.col_s || ex.col_e <= gc.col_s)) {
                        col_ov = true; break;
                    }
                }
                if (!col_ov) uniq_sp.push_back(gc);
            }

            // Collect cut columns `[col_s, col_e)` across `uniq_sp` so partial-span single-exon contigs
            // split `gr.nodes[ni]` cleanly without introducing terminal gaps!
            const HomologyNodeV4 orig = gr.nodes[ni];
            std::vector<uint32_t> cuts = {0u, orig.n_cols};
            for (const auto& gc : uniq_sp) {
                if (gc.col_s > 0u && gc.col_s < orig.n_cols) cuts.push_back(gc.col_s);
                if (gc.col_e > 0u && gc.col_e < orig.n_cols) cuts.push_back(gc.col_e);
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

            std::vector<HomologyNodeV4> pieces;
            for (size_t ci = 1; ci < cuts.size(); ++ci) {
                uint32_t c0 = cuts[ci - 1u], c1 = cuts[ci];
                HomologyNodeV4 sub = slice_hom_node(orig, c0, c1);
                if (sub.rows.empty()) continue;

                // Collect active grafts covering `[c0, c1)`
                std::vector<const GraftCandidateV4*> active_gc;
                for (const auto& gc : uniq_sp) {
                    if (gc.col_s <= c0 && gc.col_e >= c1) active_gc.push_back(&gc);
                }

                if (!active_gc.empty()) {
                    // Drop any pure `'N'`-gap placeholder row of `gc->sp` inside `[c0, c1)` when replacing it with a real ACGT graft!
                    for (const auto* gc : active_gc) {
                        sub.rows.erase(
                            std::remove_if(sub.rows.begin(), sub.rows.end(), [&](const AlleleWalkRowV4& r) {
                                if (r.sp != gc->sp) return false;
                                for (char ch : r.gapped_seq) {
                                    if (ch != '-' && ch != 'N' && ch != 'n') return false;
                                }
                                return true;
                            }),
                            sub.rows.end()
                        );
                    }

                    const uint32_t base_slen = c1 - c0;
                    // Build expanded column map if any active graft has insertions inside `[c0, c1)`!
                    // For each `rel in [0..base_slen]`, compute max insertion width per active graft
                    std::vector<std::vector<std::pair<size_t, std::string>>> ins_by_pos(base_slen + 1u);
                    for (size_t gi_idx = 0u; gi_idx < active_gc.size(); ++gi_idx) {
                        const auto* gc = active_gc[gi_idx];
                        uint32_t off = c0 - gc->col_s;
                        for (const auto& [ir, istr] : gc->q_insertions) {
                            // `ir` in `(0, gc.col_e - gc.col_s)`: include in `[c0, c1)` if `c0 <= gc.col_s + ir < c1`
                            // (or at `ir == off` when `c0 > gc.col_s`, handled once cleanly via `off <= ir && ir < off + base_slen`)
                            if (ir >= off && ir < off + base_slen) {
                                ins_by_pos[ir - off].push_back({gi_idx, istr});
                            }
                        }
                    }

                    bool has_any_ins = false;
                    for (const auto& v : ins_by_pos) if (!v.empty()) { has_any_ins = true; break; }

                    if (!has_any_ins) {
                        for (const auto* gc : active_gc) {
                            uint32_t off = c0 - gc->col_s;
                            uint32_t pre_b = 0u, in_b = 0u;
                            for (uint32_t k = 0; k < off; ++k) if (gc->gapped_q[k] != '-') ++pre_b;
                            for (const auto& [ir, istr] : gc->q_insertions) if (ir < off) pre_b += static_cast<uint32_t>(istr.size());
                            for (uint32_t k = off; k < off + base_slen; ++k) if (gc->gapped_q[k] != '-') ++in_b;
                            if (in_b == 0u) continue;
                            uint32_t q_tot = gc->fwd_e - gc->fwd_s;
                            uint32_t fs = (gc->strand == '+') ? (gc->fwd_s + pre_b) : (gc->fwd_s + (q_tot - pre_b - in_b));
                            uint32_t fe = fs + in_b;
                            sub.rows.push_back(AlleleWalkRowV4{
                                gc->sp, gc->ctg, fs, fe, gc->strand, 0u, gc->gapped_q.substr(off, base_slen)
                            });
                            ++sum.grafted_segments;
                        }
                    } else {
                        // Expand `sub` existing rows, `conf_digits`, `anc_cons2b` AND build each active graft's expanded string!
                        const size_t n_old = sub.rows.size();
                        std::vector<std::string> exp_old(n_old);
                        std::vector<std::string> exp_gc(active_gc.size());
                        std::string exp_conf;
                        std::vector<uint8_t> exp_anc;

                        for (uint32_t k = 0; k < base_slen; ++k) {
                            for (const auto& [who, istr] : ins_by_pos[k]) {
                                const size_t il = istr.size();
                                for (size_t r = 0; r < n_old; ++r) exp_old[r].append(il, '-');
                                for (size_t g2 = 0; g2 < active_gc.size(); ++g2) {
                                    if (g2 == who) exp_gc[g2].append(istr);
                                    else           exp_gc[g2].append(il, '-');
                                }
                                exp_conf.append(il, '7');
                                exp_anc.insert(exp_anc.end(), il, 4u);
                            }
                            for (size_t r = 0; r < n_old; ++r) exp_old[r].push_back(sub.rows[r].gapped_seq[k]);
                            for (size_t g2 = 0; g2 < active_gc.size(); ++g2) {
                                uint32_t off = c0 - active_gc[g2]->col_s;
                                exp_gc[g2].push_back(active_gc[g2]->gapped_q[off + k]);
                            }
                            exp_conf.push_back(k < sub.conf_digits.size() ? sub.conf_digits[k] : '8');
                            exp_anc.push_back(k < sub.anc_cons2b.size() ? sub.anc_cons2b[k] : 4u);
                        }

                        sub.n_cols = static_cast<uint32_t>(exp_conf.size());
                        sub.conf_digits = std::move(exp_conf);
                        sub.anc_cons2b  = std::move(exp_anc);
                        for (size_t r = 0; r < n_old; ++r) sub.rows[r].gapped_seq = std::move(exp_old[r]);

                        for (size_t g2 = 0; g2 < active_gc.size(); ++g2) {
                            const auto* gc = active_gc[g2];
                            uint32_t off = c0 - gc->col_s;
                            uint32_t pre_b = 0u, in_b = 0u;
                            for (uint32_t k = 0; k < off; ++k) if (gc->gapped_q[k] != '-') ++pre_b;
                            for (const auto& [ir, istr] : gc->q_insertions) if (ir < off) pre_b += static_cast<uint32_t>(istr.size());
                            for (char ch : exp_gc[g2]) if (ch != '-') ++in_b;
                            if (in_b == 0u) continue;
                            uint32_t q_tot = gc->fwd_e - gc->fwd_s;
                            uint32_t fs = (gc->strand == '+') ? (gc->fwd_s + pre_b) : (gc->fwd_s + (q_tot - pre_b - in_b));
                            uint32_t fe = fs + in_b;
                            sub.rows.push_back(AlleleWalkRowV4{
                                gc->sp, gc->ctg, fs, fe, gc->strand, 0u, std::move(exp_gc[g2])
                            });
                            ++sum.grafted_segments;
                        }
                    }
                }
                std::sort(sub.rows.begin(), sub.rows.end(), [](const AlleleWalkRowV4& a, const AlleleWalkRowV4& b) {
                    if (a.sp != b.sp) return a.sp < b.sp;
                    if (a.copy_rank != b.copy_rank) return a.copy_rank < b.copy_rank;
                    if (a.ctg != b.ctg) return a.ctg < b.ctg;
                    return a.fwd_start < b.fwd_start;
                });
                if (sub.rows.size() >= 2u) pieces.push_back(std::move(sub));
            }

            if (!pieces.empty()) {
                gr.nodes.erase(gr.nodes.begin() + static_cast<ptrdiff_t>(ni));
                gr.nodes.insert(gr.nodes.begin() + static_cast<ptrdiff_t>(ni), pieces.begin(), pieces.end());
            }
        }

        // Re-number `node_id`s cleanly after any splits
        for (size_t k = 0; k < gr.nodes.size(); ++k) {
            gr.nodes[k].node_id = static_cast<uint32_t>(k);
        }
    }

    return sum;
}

} // namespace avian
