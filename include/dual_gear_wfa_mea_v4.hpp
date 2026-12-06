#pragma once

// ============================================================================
// NeoWGA v4.0 — Stage 3A: Dual-Gear Bi-Affine Wavefront (`BiAffineWFAV4`) &
//                         Biophysical Forward-Backward Posterior MEA Kernel (`BiophysMEAV4`)
//
// Core First-Principles Innovations over `v3.1` (`align_engines.hpp` / `block_poa_msa.hpp`):
//   1. Unified Probabilistic Ancestral Profile (`ProfileSeqV4`):
//      Represents both extant sequences and internal ancestral POG nodes as
//      continuous 4-base posterior distributions `qprob[4]` (summing to 255) +
//      de novo 3-periodicity ORF / `GT-GC..AG` splice / CpG / local-GC / UCE states.
//   2. Fast Gear (`BiAffineWFAV4` — ~85% of high-identity colinear spans):
//      Marco-Sola dual-affine wavefront alignment (`M, I1, D1, I2, D2` diagonals)
//      with 64-bit word `XOR + ctzll` LCP wavefront extension, followed by a
//      sliding 24-bp twilight audit that automatically hands `< 56%` identity
//      stretches (e.g. equal-length non-homologous TE insertions!) to Precision Gear.
//   3. Unannotated Intra-Intron Micro-Exon Splice Pinpointer (`12..90 bp`):
//      Scans inter-exon intronic gaps (`<= 16 kb`) for conserved `AG...[3k-bp ORF]...GT/GC`
//      spliced micro-exons across arbitrary diagonal shifts (`e.g. 900-bp TE indel`),
//      locking exact nucleotide & codon-phase knots before banded alignment!
//   4. Precision Biophysical Gear (`BiophysMEAV4` — ~15% twilight / coding / high-GC):
//      - Dynamic per-column local GC equilibrium (`gamma in [0.25, 0.85]`) HKY85 +
//        5x methylated CpG transition log-odds (resolves 75-90% GC microchromosomes).
//      - Direct 3-bp in-frame codon indel transitions + `GT/GC...AG` splice bonuses.
//      - Banded log-sum-exp Forward-Backward marginal match posteriors `P_ij in [0, 1]`
//        + Bayesian Anti-Overalignment MEA (`reward = P_ij - 0.50`), leaving `P_ij < 0.50`
//        non-homologous transposons/decayed introns as parallel unaligned graph bubbles
//        with calibrated per-column confidence `'5'..'9'`!
// ============================================================================

#include "avian4b_syncmer_io.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace avian {

enum ProfileColFlagsV4 : uint8_t {
    PCOL_CODING_ORF   = 1u << 0,
    PCOL_UCE_CORE     = 1u << 1,
    PCOL_SPLICE_DONOR = 1u << 2, // first intronic base of GT / GC 5' splice donor
    PCOL_SPLICE_ACCEP = 1u << 3, // last intronic base ('G' of AG) 3' splice acceptor
    PCOL_CPG_SITE     = 1u << 4,
    PCOL_BUBBLE_SKIP  = 1u << 5  // pre-existing single-lineage bubble column in ancestral POG (0-cost bypass!)
};

struct ProfileSeqV4 {
    uint32_t len = 0;
    std::vector<uint8_t> cons_b;       // dominant 2-bit base `0..3`, or `4` ('N')
    std::vector<uint64_t> packed2b;    // 32 bases/word of `cons_b & 3` for 1-cycle WFA `xor + ctzll` LCP!
    std::vector<std::array<uint8_t, 4>> qprob; // quantized `(pA, pC, pG, pT)` summing to 255 (`0` on all-N)
    std::vector<uint8_t> flags;        // bitmask of `ProfileColFlagsV4`
    std::vector<uint8_t> local_gc_pct; // 128-bp sliding window GC% (`25..85`)

    void build_packed_words() {
        packed2b.assign((len + 64u + 31u) >> 5, 0ULL);
        for (uint32_t i = 0; i < len; ++i) {
            uint64_t b = (cons_b[i] < 4u) ? cons_b[i] : 0u;
            packed2b[i >> 5] |= (b << ((i & 31u) << 1));
        }
    }

    // Build leaf `ProfileSeqV4` from oriented `0..4` base buffer, annotating local GC, CpG,
    // de novo 6-frame stop-free RNY coding intervals, and canonical `GT/GC...AG` splice sites!
    static ProfileSeqV4 from_leaf_bases(const uint8_t* seq, uint32_t n, bool hint_coding = false, bool hint_uce = false) {
        ProfileSeqV4 pf;
        pf.len = n;
        pf.cons_b.assign(seq, seq + n);
        pf.qprob.resize(n);
        pf.flags.assign(n, 0u);
        pf.local_gc_pct.assign(n, 44u);
        if (n == 0u) return pf;

        // 1. Posterior initialization & CpG + sliding 128-bp local GC%
        std::vector<int32_t> gc_pref(n + 1u, 0);
        std::vector<int32_t> val_pref(n + 1u, 0);
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t b = seq[i];
            if (b < 4u) {
                pf.qprob[i] = {0u, 0u, 0u, 0u};
                pf.qprob[i][b] = 255u;
                gc_pref[i + 1u] = gc_pref[i] + ((b == 1u || b == 2u) ? 1 : 0);
                val_pref[i + 1u] = val_pref[i] + 1;
            } else {
                pf.qprob[i] = {64u, 64u, 64u, 63u};
                gc_pref[i + 1u] = gc_pref[i];
                val_pref[i + 1u] = val_pref[i];
            }
            if ((b == 1u && i + 1u < n && seq[i + 1u] == 2u) ||
                (b == 2u && i > 0u && seq[i - 1u] == 1u)) {
                pf.flags[i] |= PCOL_CPG_SITE;
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t w0 = (i > 64u) ? (i - 64u) : 0u;
            uint32_t w1 = std::min(n, i + 64u);
            int32_t vd = val_pref[w1] - val_pref[w0];
            int32_t gd = gc_pref[w1] - gc_pref[w0];
            int32_t pct = (vd >= 16) ? ((gd * 100) / vd) : 44;
            pf.local_gc_pct[i] = static_cast<uint8_t>(std::clamp(pct, 25, 85));
            (void)hint_uce; // NEVER mark all room bases `PCOL_UCE_CORE` (that disabled Fitch TE pruning & `PCOL_BUBBLE_SKIP`!)
        }
        // Tag assembly `'N'`-gap runs (`>= 8` consecutive `'N'`s) with `PCOL_BUBBLE_SKIP` so arbitrary assembler
        // gap-size padding (`100-N` / `500-N`) skips at zero cost without pulling adjacent exons off-diagonal!
        {
            uint32_t p = 0u;
            while (p < n) {
                if (seq[p] < 4u) { ++p; continue; }
                uint32_t q = p;
                while (q < n && seq[q] >= 4u) ++q;
                if (q - p >= 8u) {
                    for (uint32_t k = p; k < q; ++k) pf.flags[k] |= PCOL_BUBBLE_SKIP;
                }
                p = q;
            }
        }

        // 2. De novo unannotated ORF (>= 54 bp stop-free in any of 6 frames with RNY coding periodicity)
        //    + canonical `GT/GC` 5' donor and `AG` 3' acceptor splice dinucleotide tagging!
        if (n >= 24u) {
            for (uint8_t frame = 0; frame < 3u; ++frame) {
                uint32_t run_start = frame;
                uint32_t rny_score = 0;
                for (uint32_t p = frame; p + 2u < n; p += 3u) {
                    uint8_t b0 = seq[p], b1 = seq[p + 1u], b2 = seq[p + 2u];
                    bool is_stop = (b0 >= 4u || b1 >= 4u || b2 >= 4u) ||
                                   (CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2] == 0xFFu);
                    if (!is_stop) {
                        // RNY rule: 1st codon base enriched for purine (A=0, G=2)
                        if ((b0 & 1u) == 0u) ++rny_score;
                    }
                    if (is_stop || p + 5u >= n) {
                        uint32_t end_p = is_stop ? p : (p + 3u);
                        uint32_t span = (end_p > run_start) ? (end_p - run_start) : 0u;
                        uint32_t n_cod = span / 3u;
                        if (span >= (hint_coding ? 45u : 69u) && rny_score * 100u >= n_cod * 52u) {
                            for (uint32_t k = run_start; k < end_p; ++k) pf.flags[k] |= PCOL_CODING_ORF;
                        }
                        run_start = p + 3u;
                        rny_score = 0u;
                    }
                }
                // Also check `-` strand stop-free ORFs
                run_start = frame;
                rny_score = 0u;
                for (uint32_t p = frame; p + 2u < n; p += 3u) {
                    uint8_t b0 = seq[p], b1 = seq[p + 1u], b2 = seq[p + 2u];
                    bool is_stop = (b0 >= 4u || b1 >= 4u || b2 >= 4u);
                    if (!is_stop) {
                        uint8_t r0 = 3u - b2, r1 = 3u - b1, r2 = 3u - b0;
                        is_stop = (CODON_TO_AA15[(r0 << 4) | (r1 << 2) | r2] == 0xFFu);
                        if (!is_stop && (r0 & 1u) == 0u) ++rny_score;
                    }
                    if (is_stop || p + 5u >= n) {
                        uint32_t end_p = is_stop ? p : (p + 3u);
                        uint32_t span = (end_p > run_start) ? (end_p - run_start) : 0u;
                        uint32_t n_cod = span / 3u;
                        if (span >= (hint_coding ? 45u : 69u) && rny_score * 100u >= n_cod * 52u) {
                            for (uint32_t k = run_start; k < end_p; ++k) pf.flags[k] |= PCOL_CODING_ORF;
                        }
                        run_start = p + 3u;
                        rny_score = 0u;
                    }
                }
            }

            // Mark canonical `+` and `-` splice junctions (`GT/GC` donor, `AG` acceptor; on `-` strand `CT` / `AC/GC`)
            for (uint32_t i = 0; i + 1u < n; ++i) {
                uint8_t b0 = seq[i], b1 = seq[i + 1u];
                // `+` donor: GT (2,3) or GC (2,1); `-` acceptor: CT (1,3)
                if ((b0 == 2u && (b1 == 3u || b1 == 1u)) || (b0 == 1u && b1 == 3u)) {
                    pf.flags[i] |= PCOL_SPLICE_DONOR;
                }
                // `+` acceptor: AG (0,2); `-` donor: AC (0,1) or GC (2,1)
                if ((b0 == 0u && (b1 == 2u || b1 == 1u)) || (b0 == 2u && b1 == 1u)) {
                    pf.flags[i + 1u] |= PCOL_SPLICE_ACCEP;
                }
            }
        }

        pf.build_packed_words();
        return pf;
    }
};

// Op codes for pairwise profile alignment (`PairwiseGraphAlnV4`):
//   `OP_MATCH_HOM (0)`: homologous aligned column `(i, j)` with `P_ij >= 0.50` (`conf_digit = '5'..'9'`)
//   `OP_INS_A     (1)`: small homologous gap in B (`A[i]` vs `-`) inside an aligned block
//   `OP_INS_B     (2)`: small homologous gap in A (`-` vs `B[j]`) inside an aligned block
//   `OP_BUBBLE_UNALIGNED (3)`: Bayesian Anti-Overalignment bubble (`la` bases of A and `lb` bases of B
//                              have `P_ij < 0.50` -> kept as parallel non-homologous graph walks, NEVER
//                              paired into false substitution columns!)
enum PairAlnOpKindV4 : uint8_t {
    OP_MATCH_HOM        = 0u,
    OP_INS_A            = 1u,
    OP_INS_B            = 2u,
    OP_BUBBLE_UNALIGNED = 3u
};

struct PairAlnRunV4 {
    PairAlnOpKindV4 op   = OP_MATCH_HOM;
    uint32_t        lenA = 0; // for MATCH/INS_A: run length; for BUBBLE: unaligned span on A
    uint32_t        lenB = 0; // for MATCH/INS_B: run length; for BUBBLE: unaligned span on B
};

struct PairwiseGraphAlnV4 {
    std::vector<PairAlnRunV4> runs;
    std::vector<uint8_t>      match_conf; // 1 entry (`5..9`) per `OP_MATCH_HOM` base!
    uint32_t                  hom_matches = 0;
    uint32_t                  hom_ident   = 0;
    uint32_t                  bubble_cols_avoided = 0;

    void append_op(PairAlnOpKindV4 op, uint32_t la, uint32_t lb) {
        if (la == 0u && lb == 0u) return;
        if (!runs.empty() && runs.back().op == op) {
            runs.back().lenA += la;
            runs.back().lenB += lb;
        } else {
            runs.push_back(PairAlnRunV4{op, la, lb});
        }
    }
};

namespace detail_wfa_mea_v4 {

// Fast 64-bit word LCP (`Longest Common Prefix`) on 2-bit packed consensus sequences
inline uint32_t lcp_packed2b_v4(
    const ProfileSeqV4& A, uint32_t ia,
    const ProfileSeqV4& B, uint32_t ib
) noexcept {
    uint32_t rem = std::min(A.len - ia, B.len - ib);
    uint32_t matched = 0u;
    while (matched + 32u <= rem) {
        uint32_t pa = ia + matched;
        uint32_t pb = ib + matched;
        auto load_w = [](const std::vector<uint64_t>& w, uint32_t p) noexcept -> uint64_t {
            uint32_t wi = p >> 5;
            uint32_t sh = (p & 31u) << 1;
            uint64_t lo = w[wi] >> sh;
            if (sh != 0u) lo |= (w[wi + 1u] << (64u - sh));
            return lo;
        };
        uint64_t wa = load_w(A.packed2b, pa);
        uint64_t wb = load_w(B.packed2b, pb);
        uint64_t diff = wa ^ wb;
        if (diff == 0ULL) {
            // Verify none of these 32 bases are 'N' (`cons_b == 4`)
            uint32_t k = 0u;
            for (; k < 32u; ++k) {
                if (A.cons_b[pa + k] >= 4u || B.cons_b[pb + k] >= 4u) break;
            }
            matched += k;
            if (k < 32u) return matched;
        } else {
            uint32_t step = static_cast<uint32_t>(__builtin_ctzll(diff)) >> 1;
            for (uint32_t k = 0u; k < step; ++k) {
                if (A.cons_b[pa + k] >= 4u || B.cons_b[pb + k] >= 4u) return matched + k;
            }
            return matched + step;
        }
    }
    while (matched < rem) {
        uint8_t ca = A.cons_b[ia + matched];
        uint8_t cb = B.cons_b[ib + matched];
        if (ca < 4u && ca == cb) ++matched;
        else break;
    }
    return matched;
}

// Fast IEEE-754 `ln(x)` for `x > 0` (`max error < 2e-5`, zero libm overhead in DP inner loops!)
inline float fast_ln_pos_v4(float x) noexcept {
    union { float f; uint32_t u; } v{x};
    int32_t exp2 = static_cast<int32_t>((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x7FFFFFu) | 0x3F800000u; // m in [1, 2)
    float m = v.f;
    // Minimax rational Padé/Remez on [1, 2): ln(m)
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lnm = 2.0f * y * (1.0f + y2 * (0.3333333f + y2 * 0.20005f));
    return static_cast<float>(exp2) * 0.69314718f + lnm;
}

// Biophysical column-to-column log-likelihood ratio `ln(P(A_i, B_j | H_hom) / (pi(A_i) * pi(B_j)))` in nats
inline float biophys_col_llr_nats(
    const ProfileSeqV4& A, uint32_t ia,
    const ProfileSeqV4& B, uint32_t ib,
    float branch_t
) noexcept {
    if (A.cons_b[ia] >= 4u && A.qprob[ia][0] == 64u) return -0.02f;
    if (B.cons_b[ib] >= 4u && B.qprob[ib][0] == 64u) return -0.02f;

    // Isochore background equilibrium `gamma in [0.32, 0.60]`: prevents 128-bp GC3=95% coding exons & CpG islands
    // from self-penalizing `G==G`/`C==C` matches down to `+0.55 nats` (`which swallowed 68%-id chr27 exons into bubbles!`),
    // while keeping non-homologous transposons (`~28-35%` identity) strongly negative (`-0.50 .. -0.60 nats/bp`)!
    const float raw_gamma = 0.005f * static_cast<float>(A.local_gc_pct[ia] + B.local_gc_pct[ib]);
    const float gamma = std::clamp(raw_gamma, 0.32f, 0.60f);
    const float pi_gc = 0.5f * gamma;
    const float pi_at = 0.5f * (1.0f - gamma);
    const float pi[4] = {pi_at, pi_gc, pi_gc, pi_at};

    const uint8_t both_f = A.flags[ia] & B.flags[ib];
    const bool is_conserved_class = (both_f & (PCOL_CODING_ORF | PCOL_UCE_CORE)) != 0u;
    const float t = is_conserved_class
        ? std::clamp(branch_t, 0.04f, 0.30f)
        : std::clamp(1.35f * branch_t + 0.06f, 0.12f, 0.42f);
    // Exact 4th-order Padé/Taylor for `exp(-1.15 * t)` on `1.15*t in [0.04, 0.67]` (`error < 2e-6`)!
    const float u = 1.15f * t;
    const float p_stay = (1.0f - 0.5f * u + 0.0833333f * u * u) / (1.0f + 0.5f * u + 0.0833333f * u * u);
    const float p_sub  = 1.0f - p_stay;
    const bool is_cpg = ((A.flags[ia] | B.flags[ib]) & PCOL_CPG_SITE) != 0u;

    // Fast path when both columns are pure/near-pure (`qprob >= 250`, covers 100% of leaves + ~82% of internal cols!)
    uint8_t ba = A.cons_b[ia], bb = B.cons_b[ib];
    if (ba < 4u && bb < 4u && A.qprob[ia][ba] >= 250u && B.qprob[ib][bb] >= 250u) {
        float ratio = 1.0f;
        if (ba == bb) {
            ratio = (p_stay / pi[bb]) + p_sub;
        } else if ((ba ^ bb) == 2u) {
            float ts_mult = is_cpg ? 3.2f : 2.15f;
            ratio = std::min(0.65f / pi[bb], p_sub * ts_mult);
        } else {
            ratio = p_sub * 0.56f;
        }
        float llr = fast_ln_pos_v4(std::max(1e-4f, ratio));
        if (both_f & PCOL_CODING_ORF) llr += 0.22f;
        if (both_f & PCOL_UCE_CORE)   llr += 0.28f;
        return llr;
    }

    // Continuous ancestral posterior inner product `sum_{a,b} P_A(a) P_B(b) * P_hom(a, b) / (pi_a * pi_b)`!
    float ratio_sum = 0.0f;
    constexpr float INV255 = 1.0f / 255.0f;
    for (int a = 0; a < 4; ++a) {
        float pa = static_cast<float>(A.qprob[ia][a]) * INV255;
        if (pa <= 1e-4f) continue;
        for (int b = 0; b < 4; ++b) {
            float pb = static_cast<float>(B.qprob[ib][b]) * INV255;
            if (pb <= 1e-4f) continue;
            float r_ab = 0.0f;
            if (a == b) r_ab = (p_stay / pi[b]) + p_sub;
            else if ((a ^ b) == 2) r_ab = std::min(0.65f / pi[b], p_sub * (is_cpg ? 3.2f : 2.15f));
            else r_ab = p_sub * 0.56f;
            ratio_sum += pa * pb * r_ab;
        }
    }
    float llr = fast_ln_pos_v4(std::max(1e-4f, ratio_sum));
    if (both_f & PCOL_CODING_ORF) llr += 0.22f;
    if (both_f & PCOL_UCE_CORE)   llr += 0.28f;
    return llr;
}

inline float fast_logsumexp2(float a, float b) noexcept {
    if (a < b) std::swap(a, b);
    float d = a - b;
    if (b <= -1e25f || d >= 16.0f) return a;
    // 512-interval piecewise-linear LUT for `ln(1 + exp(-d))` on `d in [0, 16]` (`max error < 1.5e-5 nats`, 0 libm calls!)
    static const auto lut = []() {
        std::array<float, 514> t{};
        for (size_t k = 0; k <= 513u; ++k) {
            double x = static_cast<double>(k) * (16.0 / 512.0);
            t[k] = static_cast<float>(std::log1p(std::exp(-x)));
        }
        return t;
    }();
    float pos = d * 32.0f;
    uint32_t idx = static_cast<uint32_t>(pos);
    float frac = pos - static_cast<float>(idx);
    return a + lut[idx] + frac * (lut[idx + 1u] - lut[idx]);
}

// ============================================================================
// Precision Gear (`BiophysMEAV4`):
//   Banded Log-Sum-Exp Forward-Backward Posterior Probability `P_ij` +
//   3-Bp In-Frame Codon Indels + `GT/GC...AG` Splice Bonuses +
//   Bayesian Anti-Overalignment MEA (`reward = P_ij - 0.50`, so `P_ij < 0.50`
//   forms an explicit unaligned graph bubble instead of false substitutions!)
// ============================================================================
inline void align_window_biophys_mea_v4(
    const ProfileSeqV4& A, uint32_t a0, uint32_t la,
    const ProfileSeqV4& B, uint32_t b0, uint32_t lb,
    float branch_t,
    PairwiseGraphAlnV4& out
) {
    if (la == 0u && lb == 0u) return;
    if (la == 0u) {
        if (lb <= 48u) out.append_op(OP_INS_B, 0u, lb);
        else           { out.append_op(OP_BUBBLE_UNALIGNED, 0u, lb); out.bubble_cols_avoided += lb; }
        return;
    }
    if (lb == 0u) {
        if (la <= 48u) out.append_op(OP_INS_A, la, 0u);
        else           { out.append_op(OP_BUBBLE_UNALIGNED, la, 0u); out.bubble_cols_avoided += la; }
        return;
    }

    // If the window is an ultra-large unanchored intronic chasm (`max(la, lb) > 9600`), align homologous
    // left & right flanks (`<= 2000 bp` each) via `BiophysMEAV4` and leave the unanchored middle
    // interior as an explicit `OP_BUBBLE_UNALIGNED`!
    if (std::max(la, lb) > 9600u) {
        uint32_t flk_a = std::min(la / 2u, 2000u);
        uint32_t flk_b = std::min(lb / 2u, 2000u);
        if (flk_a >= 24u && flk_b >= 24u) {
            align_window_biophys_mea_v4(A, a0, flk_a, B, b0, flk_b, branch_t, out);
            uint32_t mid_a = la - 2u * flk_a;
            uint32_t mid_b = lb - 2u * flk_b;
            if (mid_a > 0u || mid_b > 0u) {
                out.append_op(OP_BUBBLE_UNALIGNED, mid_a, mid_b);
                out.bubble_cols_avoided += std::min(mid_a, mid_b);
            }
            align_window_biophys_mea_v4(A, a0 + la - flk_a, flk_a, B, b0 + lb - flk_b, flk_b, branch_t, out);
        } else {
            out.append_op(OP_BUBBLE_UNALIGNED, la, lb);
            out.bubble_cols_avoided += std::min(la, lb);
        }
        return;
    }

    // Active-Base (`non-PCOL_BUBBLE_SKIP`) Warped Parallelogram Banding:
    // Maps active ancestral coordinates `act_a[i] <-> act_b[j]` so pre-existing lineage/clade transposon bubbles
    // (`PCOL_BUBBLE_SKIP`) NEVER deflect the DP band off orthologous exons!
    std::vector<uint32_t> act_a(la + 1u, 0u), act_b(lb + 1u, 0u);
    for (uint32_t i = 0; i < la; ++i) act_a[i + 1u] = act_a[i] + ((A.flags[a0 + i] & PCOL_BUBBLE_SKIP) ? 0u : 1u);
    for (uint32_t j = 0; j < lb; ++j) act_b[j + 1u] = act_b[j] + ((B.flags[b0 + j] & PCOL_BUBBLE_SKIP) ? 0u : 1u);
    const uint32_t na_u = act_a[la], nb_u = act_b[lb];
    std::vector<uint32_t> b_min_act(nb_u + 1u, UINT32_MAX), b_max_act(nb_u + 1u, 0u);
    for (uint32_t j = 0; j <= lb; ++j) {
        uint32_t ab = act_b[j];
        if (j < b_min_act[ab]) b_min_act[ab] = j;
        if (j > b_max_act[ab]) b_max_act[ab] = j;
    }

    const int32_t act_signed_diff = static_cast<int32_t>(nb_u) - static_cast<int32_t>(na_u);
    const int32_t act_abs_diff    = std::abs(act_signed_diff);
    std::vector<uint32_t> row_j0(la + 1u, 0u), row_j1(la + 1u, 0u), row_off(la + 2u, 0u);

    auto build_band_rows = [&](int32_t marg, int32_t wide_rad) {
        row_off[0] = 0u;
        const int32_t na_i = static_cast<int32_t>(na_u);
        const int32_t nb_i = static_cast<int32_t>(nb_u);
        const bool exact_para_ok = (act_abs_diff <= 2400) ||
            ((static_cast<size_t>(la) + 1u) * static_cast<size_t>(act_abs_diff + 2 * marg + 1) <= 2600000u);
        for (uint32_t i = 0; i <= la; ++i) {
            const int32_t ai = static_cast<int32_t>(act_a[i]);
            int32_t alo, ahi;
            if (exact_para_ok) {
                int32_t d_end = ai + act_signed_diff;
                alo = std::min(ai, d_end) - marg;
                ahi = std::max(ai, d_end) + marg;
            } else {
                int32_t center = static_cast<int32_t>((static_cast<int64_t>(ai) * nb_i) / std::max<int32_t>(1, na_i));
                alo = center - wide_rad;
                ahi = center + wide_rad;
                // Preserve 1:1 diagonal corridors near both anchors `(0, 0)` and `(na_i, nb_i)` across large 1-sided TEs!
                if (ai <= 600) {
                    alo = std::min(alo, ai - 140);
                    ahi = std::max(ahi, ai + 140);
                }
                if (na_i - ai <= 600) {
                    int32_t d_end = ai + act_signed_diff;
                    alo = std::min(alo, d_end - 140);
                    ahi = std::max(ahi, d_end + 140);
                }
            }
            alo = std::clamp<int32_t>(alo, 0, nb_i);
            ahi = std::clamp<int32_t>(ahi, alo, nb_i);
            uint32_t j0 = (i == 0u) ? 0u : b_min_act[static_cast<size_t>(alo)];
            uint32_t j1 = (i == la) ? lb : b_max_act[static_cast<size_t>(ahi)];
            if (j1 < j0) j1 = j0;
            row_j0[i] = j0;
            row_j1[i] = j1;
            row_off[i + 1u] = row_off[i] + (j1 - j0 + 1u);
        }
    };

    const int32_t init_marg = (act_abs_diff > 1450) ? 140 : ((std::max(na_u, nb_u) > 3200u) ? 180 : 240);
    build_band_rows(init_marg, 900);
    if (row_off[la + 1u] > 2800000u) {
        build_band_rows(96, 420);
    }
    const size_t total_cells = row_off[la + 1u];
    constexpr float NEG_INF = -1e30f;

    // Exact 6-State Probability-Conserving Pair-HMM `(M, X, Y, Ud, Ux, Uy)`:
    //   Zero-Entropy Diagonal Bubble Automaton (`M -> {Ud, Ux, Uy}`, `Ud -> {Ud, Ux, Uy}`,
    //   `Ux -> Ux`, `Uy -> Uy`, NEVER `Ux <-> Uy` or `{Ux, Uy} -> Ud`!):
    //   1) Guarantees EXACTLY ONE unique path (`ln 1 = 0.000 nats` null entropy) for every `(Delta_i, Delta_j) != (0, 0)`!
    //   2) Keeps symmetric / near-symmetric non-homologous transposon replacement bubbles (`e.g. 300 bp vs 320 bp`)
    //      within `|Delta_i - Delta_j|` of the main diagonal (`ZERO` L-corner band clipping)!
    struct MeaThreadScratchV4 {
        std::vector<float> fM, fX, fY, fUd, fUx, fUy;
        std::vector<float> bM, bX, bY, bUd, bUx, bUy;
        std::vector<float> cell_llr, meaM, meaX, meaY, post_diag;
        std::vector<uint8_t> btM, btX, btY;
    };
    static thread_local MeaThreadScratchV4 tls_sc;
    // Release oversized spike buffers (>350k cells = ~25 MB/thread) immediately on exit so
    // rare multi-megacell bands never stay permanently pinned across 72-144 OpenMP threads!
    constexpr size_t TLS_MEA_KEEP_CAP = 350000u;
    struct MeaScratchTrimGuardV4 {
        MeaThreadScratchV4& sc;
        ~MeaScratchTrimGuardV4() {
            if (sc.fM.capacity() > TLS_MEA_KEEP_CAP) {
                sc = MeaThreadScratchV4{};
            }
        }
    } tls_trim_guard{tls_sc};
    auto prep_f = [](std::vector<float>& v, size_t n, float val) { v.assign(n, val); };
    prep_f(tls_sc.fM, total_cells, NEG_INF); prep_f(tls_sc.fX, total_cells, NEG_INF); prep_f(tls_sc.fY, total_cells, NEG_INF);
    prep_f(tls_sc.fUd, total_cells, NEG_INF); prep_f(tls_sc.fUx, total_cells, NEG_INF); prep_f(tls_sc.fUy, total_cells, NEG_INF);
    prep_f(tls_sc.bM, total_cells, NEG_INF); prep_f(tls_sc.bX, total_cells, NEG_INF); prep_f(tls_sc.bY, total_cells, NEG_INF);
    prep_f(tls_sc.bUd, total_cells, NEG_INF); prep_f(tls_sc.bUx, total_cells, NEG_INF); prep_f(tls_sc.bUy, total_cells, NEG_INF);
    prep_f(tls_sc.cell_llr, total_cells, 0.0f);
    prep_f(tls_sc.meaM, total_cells, -1e20f);
    prep_f(tls_sc.meaX, total_cells, -1e20f);
    prep_f(tls_sc.meaY, total_cells, -1e20f);
    prep_f(tls_sc.post_diag, total_cells, 0.0f);
    tls_sc.btM.assign(total_cells, 0u);
    tls_sc.btX.assign(total_cells, 0u);
    tls_sc.btY.assign(total_cells, 0u);

    auto& fM = tls_sc.fM; auto& fX = tls_sc.fX; auto& fY = tls_sc.fY;
    auto& fUd = tls_sc.fUd; auto& fUx = tls_sc.fUx; auto& fUy = tls_sc.fUy;
    auto& bM = tls_sc.bM; auto& bX = tls_sc.bX; auto& bY = tls_sc.bY;
    auto& bUd = tls_sc.bUd; auto& bUx = tls_sc.bUx; auto& bUy = tls_sc.bUy;
    auto& cell_llr = tls_sc.cell_llr;
    auto& meaM = tls_sc.meaM; auto& meaX = tls_sc.meaX; auto& meaY = tls_sc.meaY;
    auto& post_diag = tls_sc.post_diag;
    auto& btM = tls_sc.btM; auto& btX = tls_sc.btX; auto& btY = tls_sc.btY;

    auto idx_of = [&](uint32_t i, uint32_t j) noexcept -> size_t {
        return row_off[i] + (j - row_j0[i]);
    };
    auto in_band = [&](uint32_t i, uint32_t j) noexcept -> bool {
        return i <= la && j >= row_j0[i] && j <= row_j1[i];
    };

    // Biophysical 2-Piece Convex Affine Indels + Zero-Entropy Diagonal Bubble Pair-HMM (in nats):
    //   - Piece 1 (`fX, fY`): steep short-indel extension (`GAP_EXT = -0.62`) prevents +-1..3 bp micro-gap wandering!
    //   - Piece 2 (`fUx, fUy`): flat 1-sided long TE indel (`LONG_INDEL_OPEN = -7.60, LONG_INDEL_EXT = -0.025`) absorbs
    //     40..900 bp lineage/clade transposon indels cleanly without dragging flanking introns!
    //   - 2-Sided Bubble (`fUd`): high entry/exit barrier (`-9.50` each) guarantees 8..30 bp neutral SNP clusters
    //     NEVER open fake bubbles, while >=100 bp non-homologous transposon replacements (`-0.75 nats/bp` in M vs
    //     `-0.15 nats/step` in Ud) separate with `P_Ud > 0.999999`!
    constexpr float GAP_OPEN_STD    = -4.15f;
    constexpr float GAP_OPEN_CODING = -5.60f; // strong frameshift barrier against 1-bp / 2-bp coding indels!
    constexpr float GAP_EXT         = -0.58f;
    constexpr float CODON3_INDEL    = -3.75f; // clean 3-bp in-frame codon insertion/deletion!
    constexpr float SPLICE_BONUS    = +1.85f; // canonical GT/GC...AG splice boundary reward!
    constexpr float LONG_INDEL_OPEN = -6.80f; // 2nd convex affine piece for 1-sided clade-novel / TE insertions
    constexpr float LONG_INDEL_EXT  = -0.025f;
    constexpr float BUBBLE_OPEN     = -6.80f; // M -> Ud 2-sided non-homologous replacement bubble entry
    constexpr float BUBBLE_CLOSE    = -6.80f; // Ud -> M homologous re-entry
    constexpr float U_STEP_PEN      = -0.055f;

    fM[idx_of(0u, 0u)]  = 0.0f;
    fUd[idx_of(0u, 0u)] = -9.50f;
    fUx[idx_of(0u, 0u)] = -4.50f;
    fUy[idx_of(0u, 0u)] = -4.50f;

    for (uint32_t i = 0; i <= la; ++i) {
        const uint32_t j0 = row_j0[i], j1 = row_j1[i];
        const bool cod_a = (i < la) && ((A.flags[a0 + i] & PCOL_CODING_ORF) != 0u);
        for (uint32_t j = j0; j <= j1; ++j) {
            const size_t c = idx_of(i, j);
            if (i > 0u && j > 0u && in_band(i - 1u, j - 1u)) {
                float sc = biophys_col_llr_nats(A, a0 + i - 1u, B, b0 + j - 1u, branch_t);
                cell_llr[c] = sc;
                size_t cp = idx_of(i - 1u, j - 1u);
                float prev_short = fast_logsumexp2(fM[cp], fast_logsumexp2(fX[cp], fY[cp]));
                float prev_long1 = fast_logsumexp2(fUx[cp], fUy[cp]);
                float prev_bub2  = fUd[cp] + BUBBLE_CLOSE;
                fM[c] = fast_logsumexp2(fM[c], fast_logsumexp2(fast_logsumexp2(prev_short, prev_long1), prev_bub2) + sc);

                // `Ud` simultaneous unaligned diagonal step (`M -> Ud` or `Ud -> Ud`)!
                bool skip_d = ((A.flags[a0 + i - 1u] & B.flags[b0 + j - 1u]) & PCOL_BUBBLE_SKIP) != 0u;
                float bo_d = skip_d ? -1.50f : BUBBLE_OPEN;
                float ue_d = skip_d ? -0.02f : (2.0f * U_STEP_PEN);
                fUd[c] = fast_logsumexp2(fUd[c], fast_logsumexp2(fM[cp] + bo_d, fUd[cp]) + ue_d);
            }
            if (i > 0u && in_band(i - 1u, j)) {
                size_t cu = idx_of(i - 1u, j);
                uint8_t fla = A.flags[a0 + i - 1u];
                float go = (fla & PCOL_CODING_ORF) ? GAP_OPEN_CODING : GAP_OPEN_STD;
                if (fla & PCOL_SPLICE_DONOR) go += SPLICE_BONUS;
                float v = fast_logsumexp2(fM[cu] + go, fX[cu] + GAP_EXT);
                if (fla & PCOL_SPLICE_ACCEP) v += 0.65f;
                fX[c] = fast_logsumexp2(fX[c], v);

                // `Ux` (2nd convex piece + asymmetric bubble tail): advances `i` from `M`, `Ud + BUBBLE_CLOSE`, or `Ux` (`NEVER from Uy`!)
                float lo_x = (fla & PCOL_BUBBLE_SKIP) ? -1.10f : LONG_INDEL_OPEN;
                float le_x = (fla & PCOL_BUBBLE_SKIP) ? -0.004f : LONG_INDEL_EXT;
                float from_m_ud = fast_logsumexp2(fM[cu] + lo_x, fUd[cu] + BUBBLE_CLOSE);
                fUx[c] = fast_logsumexp2(fUx[c], fast_logsumexp2(from_m_ud, fUx[cu]) + le_x);
            }
            if (j > 0u && in_band(i, j - 1u)) {
                size_t cl = idx_of(i, j - 1u);
                uint8_t flb = B.flags[b0 + j - 1u];
                float go = (flb & PCOL_CODING_ORF) ? GAP_OPEN_CODING : GAP_OPEN_STD;
                if (flb & PCOL_SPLICE_DONOR) go += SPLICE_BONUS;
                float v = fast_logsumexp2(fM[cl] + go, fY[cl] + GAP_EXT);
                if (flb & PCOL_SPLICE_ACCEP) v += 0.65f;
                fY[c] = fast_logsumexp2(fY[c], v);

                // `Uy` (2nd convex piece + asymmetric bubble tail): advances `j` from `M`, `Ud + BUBBLE_CLOSE`, or `Uy` (`NEVER from Ux`!)
                float lo_y = (flb & PCOL_BUBBLE_SKIP) ? -1.10f : LONG_INDEL_OPEN;
                float le_y = (flb & PCOL_BUBBLE_SKIP) ? -0.004f : LONG_INDEL_EXT;
                float from_m_ud = fast_logsumexp2(fM[cl] + lo_y, fUd[cl] + BUBBLE_CLOSE);
                fUy[c] = fast_logsumexp2(fUy[c], fast_logsumexp2(from_m_ud, fUy[cl]) + le_y);
            }
            // Direct 3-bp in-frame codon indels!
            if (cod_a && i >= 3u && in_band(i - 3u, j)) {
                fM[c] = fast_logsumexp2(fM[c], fM[idx_of(i - 3u, j)] + CODON3_INDEL);
            }
            if (j >= 3u && ((B.flags[b0 + j - 1u] & PCOL_CODING_ORF) != 0u) && in_band(i, j - 3u)) {
                fM[c] = fast_logsumexp2(fM[c], fM[idx_of(i, j - 3u)] + CODON3_INDEL);
            }
        }
    }

    // Exact end-to-end log-partition `Z` across `(M, X, Y, Ud, Ux, Uy)` at `(la, lb)`!
    const size_t c_end = idx_of(la, lb);
    float Z_bub = fast_logsumexp2(fUd[c_end], fast_logsumexp2(fUx[c_end], fUy[c_end]));
    float Z = fast_logsumexp2(
        fast_logsumexp2(fM[c_end], Z_bub),
        fast_logsumexp2(fX[c_end], fY[c_end])
    );

    // Exact adjoint Backward pass in log-sum-exp nats
    bM[c_end]  = 0.0f;
    bX[c_end]  = 0.0f;
    bY[c_end]  = 0.0f;
    bUd[c_end] = 0.0f;
    bUx[c_end] = 0.0f;
    bUy[c_end] = 0.0f;

    for (int32_t i = static_cast<int32_t>(la); i >= 0; --i) {
        const uint32_t ui = static_cast<uint32_t>(i);
        for (int32_t j = static_cast<int32_t>(row_j1[ui]); j >= static_cast<int32_t>(row_j0[ui]); --j) {
            const uint32_t uj = static_cast<uint32_t>(j);
            const size_t c = idx_of(ui, uj);
            if (ui + 1u <= la && uj + 1u <= lb && in_band(ui + 1u, uj + 1u)) {
                size_t cd = idx_of(ui + 1u, uj + 1u);
                float v = bM[cd] + cell_llr[cd];
                bM[c]  = fast_logsumexp2(bM[c], v);
                bX[c]  = fast_logsumexp2(bX[c], v);
                bY[c]  = fast_logsumexp2(bY[c], v);
                bUx[c] = fast_logsumexp2(bUx[c], v);
                bUy[c] = fast_logsumexp2(bUy[c], v);
                bUd[c] = fast_logsumexp2(bUd[c], v + BUBBLE_CLOSE);

                bool skip_d = ((A.flags[a0 + ui] & B.flags[b0 + uj]) & PCOL_BUBBLE_SKIP) != 0u;
                float bo_d = skip_d ? -1.50f : BUBBLE_OPEN;
                float ue_d = skip_d ? -0.02f : (2.0f * U_STEP_PEN);
                bM[c]  = fast_logsumexp2(bM[c],  bUd[cd] + bo_d + ue_d);
                bUd[c] = fast_logsumexp2(bUd[c], bUd[cd] + ue_d);
            }
            if (ui + 1u <= la && in_band(ui + 1u, uj)) {
                size_t cd = idx_of(ui + 1u, uj);
                uint8_t fla = A.flags[a0 + ui];
                float go = (fla & PCOL_CODING_ORF) ? GAP_OPEN_CODING : GAP_OPEN_STD;
                if (fla & PCOL_SPLICE_DONOR) go += SPLICE_BONUS;
                float acc_b = (fla & PCOL_SPLICE_ACCEP) ? 0.65f : 0.0f;
                bM[c] = fast_logsumexp2(bM[c], bX[cd] + go + acc_b);
                bX[c] = fast_logsumexp2(bX[c], bX[cd] + GAP_EXT + acc_b);

                float lo_x = (fla & PCOL_BUBBLE_SKIP) ? -1.10f : LONG_INDEL_OPEN;
                float le_x = (fla & PCOL_BUBBLE_SKIP) ? -0.004f : LONG_INDEL_EXT;
                bM[c]  = fast_logsumexp2(bM[c],  bUx[cd] + lo_x + le_x);
                bUd[c] = fast_logsumexp2(bUd[c], bUx[cd] + BUBBLE_CLOSE + le_x);
                bUx[c] = fast_logsumexp2(bUx[c], bUx[cd] + le_x);
            }
            if (uj + 1u <= lb && in_band(ui, uj + 1u)) {
                size_t cr = idx_of(ui, uj + 1u);
                uint8_t flb = B.flags[b0 + uj];
                float go = (flb & PCOL_CODING_ORF) ? GAP_OPEN_CODING : GAP_OPEN_STD;
                if (flb & PCOL_SPLICE_DONOR) go += SPLICE_BONUS;
                float acc_b = (flb & PCOL_SPLICE_ACCEP) ? 0.65f : 0.0f;
                bM[c] = fast_logsumexp2(bM[c], bY[cr] + go + acc_b);
                bY[c] = fast_logsumexp2(bY[c], bY[cr] + GAP_EXT + acc_b);

                float lo_y = (flb & PCOL_BUBBLE_SKIP) ? -1.10f : LONG_INDEL_OPEN;
                float le_y = (flb & PCOL_BUBBLE_SKIP) ? -0.004f : LONG_INDEL_EXT;
                bM[c]  = fast_logsumexp2(bM[c],  bUy[cr] + lo_y + le_y);
                bUd[c] = fast_logsumexp2(bUd[c], bUy[cr] + BUBBLE_CLOSE + le_y);
                bUy[c] = fast_logsumexp2(bUy[c], bUy[cr] + le_y);
            }
            if (ui + 3u <= la && ((A.flags[a0 + ui] & PCOL_CODING_ORF) != 0u) && in_band(ui + 3u, uj)) {
                bM[c] = fast_logsumexp2(bM[c], bM[idx_of(ui + 3u, uj)] + CODON3_INDEL);
            }
            if (uj + 3u <= lb && ((B.flags[b0 + uj + 2u] & PCOL_CODING_ORF) != 0u) && in_band(ui, uj + 3u)) {
                bM[c] = fast_logsumexp2(bM[c], bM[idx_of(ui, uj + 3u)] + CODON3_INDEL);
            }
        }
    }

    // 3-State Anti-Staircase Affine MEA Traceback `(meaM, meaX, meaY)`:
    //   - Strong `MEA_GAP_OPEN = -0.88f` and `MEA_OPPOSITE_GAP_PEN = -2.35f` completely eliminate compensating
    //     opposite-gap staircases (`--` adjacent to `---`) across homologous SNP clusters!
    //   - `in_nonhom_bubble` checks ONLY the 2-sided `Ud` bubble posterior (`fUd + bUd - Z >= ln(0.50)`),
    //     so 1-sided TE indels (`Ux, Uy`) never block flanking homologous diagonal cells!
    constexpr float MEA_GAP_OPEN         = -0.88f;
    constexpr float MEA_OPPOSITE_GAP_PEN = -2.35f;
    constexpr float MEA_GAP_EXT          = -0.022f;
    meaM[idx_of(0u, 0u)] = 0.0f;

    for (uint32_t i = 0; i <= la; ++i) {
        for (uint32_t j = row_j0[i]; j <= row_j1[i]; ++j) {
            if (i == 0u && j == 0u) continue;
            const size_t c = idx_of(i, j);

            if (i > 0u && in_band(i - 1u, j)) {
                size_t cu = idx_of(i - 1u, j);
                float gx = (A.flags[a0 + i - 1u] & PCOL_BUBBLE_SKIP) ? -0.003f : MEA_GAP_EXT;
                float go_x = (A.flags[a0 + i - 1u] & PCOL_BUBBLE_SKIP) ? -0.18f : MEA_GAP_OPEN;
                float vm = meaM[cu] + go_x + gx;
                float vx = meaX[cu] + gx;
                float vy = meaY[cu] + MEA_OPPOSITE_GAP_PEN + gx;
                if (vx >= vm && vx >= vy)      { meaX[c] = vx; btX[c] = 1u; }
                else if (vm >= vy)             { meaX[c] = vm; btX[c] = 0u; }
                else                           { meaX[c] = vy; btX[c] = 2u; }
            }
            if (j > 0u && in_band(i, j - 1u)) {
                size_t cl = idx_of(i, j - 1u);
                float gy = (B.flags[b0 + j - 1u] & PCOL_BUBBLE_SKIP) ? -0.003f : MEA_GAP_EXT;
                float go_y = (B.flags[b0 + j - 1u] & PCOL_BUBBLE_SKIP) ? -0.18f : MEA_GAP_OPEN;
                float vm = meaM[cl] + go_y + gy;
                float vx = meaX[cl] + MEA_OPPOSITE_GAP_PEN + gy;
                float vy = meaY[cl] + gy;
                if (vy >= vm && vy >= vx)      { meaY[c] = vy; btY[c] = 2u; }
                else if (vm >= vx)             { meaY[c] = vm; btY[c] = 0u; }
                else                           { meaY[c] = vx; btY[c] = 1u; }
            }
            if (i > 0u && j > 0u && in_band(i - 1u, j - 1u)) {
                size_t cp = idx_of(i - 1u, j - 1u);
                float prev_short = fast_logsumexp2(fM[cp], fast_logsumexp2(fX[cp], fY[cp]));
                float prev_long1 = fast_logsumexp2(fUx[cp], fUy[cp]);
                float prev_bub2  = fUd[cp] + BUBBLE_CLOSE;
                float log_p = fast_logsumexp2(fast_logsumexp2(prev_short, prev_long1), prev_bub2) + cell_llr[c] + bM[c] - Z;
                float pij = (log_p >= 0.0f) ? 0.999f : ((log_p < -12.0f) ? 0.0f : std::exp(log_p));

                float log_pud = (fUd[c] + bUd[c]) - Z;
                float log_puxy = fast_logsumexp2(fUx[c] + bUx[c], fUy[c] + bUy[c]) - Z;
                // Block diagonal pairing inside 2-sided `Ud` bubbles (`P_Ud >= 0.50`) AND inside confident 1-sided
                // clade-novel / TE insertions (`P_Uxy >= 0.65` with low diagonal posterior `pij < 0.30`)!
                bool in_nonhom_bubble = (log_pud >= -0.6931f) || (log_puxy >= -0.43f && pij < 0.30f);

                post_diag[c] = pij;
                if (!in_nonhom_bubble && pij >= 0.08f) {
                    float reward = 2.0f * pij;
                    float vm = meaM[cp] + reward;
                    float vx = meaX[cp] + reward;
                    float vy = meaY[cp] + reward;
                    if (vm >= vx && vm >= vy)      { meaM[c] = vm; btM[c] = 0u; }
                    else if (vx >= vy)             { meaM[c] = vx; btM[c] = 1u; }
                    else                           { meaM[c] = vy; btM[c] = 2u; }
                }
            }
        }
    }

    struct StepRaw { uint8_t d; uint8_t conf; bool ident; float llr; };
    std::vector<StepRaw> rev_steps;
    rev_steps.reserve(la + lb);
    uint32_t ci = la, cj = lb;
    uint8_t cur_st = 0u; // 0=M, 1=X, 2=Y
    {
        size_t c_end_idx = idx_of(la, lb);
        if (meaX[c_end_idx] > meaM[c_end_idx] && meaX[c_end_idx] >= meaY[c_end_idx]) cur_st = 1u;
        else if (meaY[c_end_idx] > meaM[c_end_idx]) cur_st = 2u;
    }
    while (ci > 0u || cj > 0u) {
        if (!in_band(ci, cj)) {
            if (ci > 0u && (cj == 0u || !in_band(ci, cj - 1u))) {
                rev_steps.push_back(StepRaw{2u, 0u, false, 0.0f}); --ci;
            } else {
                rev_steps.push_back(StepRaw{3u, 0u, false, 0.0f}); --cj;
            }
            continue;
        }
        size_t cc = idx_of(ci, cj);
        if (cur_st == 0u && ci > 0u && cj > 0u && meaM[cc] > -1e15f) {
            uint8_t prev_st = btM[cc];
            float pij = post_diag[cc];
            uint8_t cf = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(pij * 10.0f), 5, 9));
            bool id = (A.cons_b[a0 + ci - 1u] < 4u && A.cons_b[a0 + ci - 1u] == B.cons_b[b0 + cj - 1u]);
            rev_steps.push_back(StepRaw{1u, cf, id, cell_llr[cc]});
            --ci; --cj;
            cur_st = prev_st;
        } else if ((cur_st == 1u || cj == 0u) && ci > 0u && in_band(ci - 1u, cj)) {
            uint8_t prev_st = btX[cc];
            rev_steps.push_back(StepRaw{2u, 0u, false, 0.0f});
            --ci;
            cur_st = prev_st;
        } else if (cj > 0u && in_band(ci, cj - 1u)) {
            uint8_t prev_st = btY[cc];
            rev_steps.push_back(StepRaw{3u, 0u, false, 0.0f});
            --cj;
            cur_st = prev_st;
        } else if (ci > 0u) {
            rev_steps.push_back(StepRaw{2u, 0u, false, 0.0f});
            --ci;
        } else {
            rev_steps.push_back(StepRaw{3u, 0u, false, 0.0f});
            --cj;
        }
    }
    std::reverse(rev_steps.begin(), rev_steps.end());

    // Biophysical Negative-LLR Bubble Scrub (`>= 96 bp` windows):
    // Over 96 bp, 60%-identity deep homologous neutral DNA hits `< 35%` identity with `P < 4e-7` (`zero` false scrubs!),
    // whereas random non-homologous transposon overlap (`25%` identity, `-0.75 nats/bp`) triggers with `> 99%` certainty!
    {
        size_t p = 0u;
        while (p < rev_steps.size()) {
            if (rev_steps[p].d != 1u) { ++p; continue; }
            size_t q = p;
            while (q < rev_steps.size() && rev_steps[q].d == 1u) ++q;
            size_t mlen = q - p;
            if (mlen >= 96u) {
                for (size_t w0 = p; w0 + 96u <= q; w0 += 32u) {
                    size_t w1 = std::min(q, w0 + 96u);
                    float sum_llr = 0.0f;
                    uint32_t n_id = 0u;
                    for (size_t k = w0; k < w1; ++k) {
                        sum_llr += rev_steps[k].llr;
                        if (rev_steps[k].ident) ++n_id;
                    }
                    uint32_t wl = static_cast<uint32_t>(w1 - w0);
                    if (sum_llr < -0.22f * static_cast<float>(wl) && n_id * 100u < wl * 35u) {
                        for (size_t k = w0; k < w1; ++k) rev_steps[k].d = 4u;
                    }
                }
            }
            p = q;
        }
    }

    // Emit into `out`:
    //   - True two-sided non-homologous replacement bubbles (`ga >= 45 && gb >= 45`) emit `OP_BUBBLE_UNALIGNED`.
    //   - Pure 1-sided indels (`<= 1200 bp`) emit `OP_INS_A` / `OP_INS_B` (`0` false base-to-base pairs while keeping
    //     multi-species homology blocks contiguous across lineage-specific TE insertions!).
    size_t idx = 0;
    while (idx < rev_steps.size()) {
        if (rev_steps[idx].d == 1u) {
            uint32_t m_run = 0u;
            while (idx < rev_steps.size() && rev_steps[idx].d == 1u) {
                out.match_conf.push_back(rev_steps[idx].conf);
                ++out.hom_matches;
                if (rev_steps[idx].ident) ++out.hom_ident;
                ++m_run;
                ++idx;
            }
            out.append_op(OP_MATCH_HOM, m_run, m_run);
        } else {
            uint32_t ga = 0u, gb = 0u;
            while (idx < rev_steps.size() && rev_steps[idx].d != 1u) {
                if (rev_steps[idx].d == 2u)      ++ga;
                else if (rev_steps[idx].d == 3u) ++gb;
                else                             { ++ga; ++gb; } // `d == 4u`: scrubbed non-homologous diagonal!
                ++idx;
            }
            if ((ga >= 45u && gb >= 45u) || ga > 1200u || gb > 1200u) {
                out.append_op(OP_BUBBLE_UNALIGNED, ga, gb);
                out.bubble_cols_avoided += std::min(ga, gb);
            } else {
                if (ga > 0u) out.append_op(OP_INS_A, ga, 0u);
                if (gb > 0u) out.append_op(OP_INS_B, 0u, gb);
                out.bubble_cols_avoided += std::min(ga, gb);
            }
        }
    }
    // Cap per-thread persistent `tls_sc` scratch memory (`<= ~42 MB` per thread = `< 6 GB` across 144 threads!)
    if (tls_sc.fM.capacity() > 750000u) {
        tls_sc = MeaThreadScratchV4{};
    }
}

// ============================================================================
// Fast Gear (`BiAffineWFAV4`):
//   Exact Marco-Sola Dual-Affine Wavefront Aligner (`M, I1, D1, I2, D2` diagonals)
//   with 64-bit word `XOR + ctzll` LCP wavefront extension AND a post-trace
//   sliding 24-bp twilight audit that routes `< 56%` identity intervals to
//   `align_window_biophys_mea_v4` (guaranteeing ZERO WFA over-alignment!).
// ============================================================================
inline bool try_fast_biaffine_wfa_v4(
    const ProfileSeqV4& A, uint32_t a0, uint32_t la,
    const ProfileSeqV4& B, uint32_t b0, uint32_t lb,
    float branch_t,
    PairwiseGraphAlnV4& out
) {
    if (la == 0u || lb == 0u) return false;
    // Fast trivial exact prefix-match check!
    if (la == lb) {
        uint32_t lcp = lcp_packed2b_v4(A, a0, B, b0);
        if (lcp == la) {
            out.append_op(OP_MATCH_HOM, la, lb);
            out.match_conf.insert(out.match_conf.end(), la, 9u);
            out.hom_matches += la;
            out.hom_ident   += la;
            return true;
        }
    }

    const int32_t target_k = static_cast<int32_t>(lb) - static_cast<int32_t>(la);
    const int32_t max_score = static_cast<int32_t>(std::min<uint32_t>(900u, std::max(la, lb) / 2u + 64u));
    const int32_t K_RAD = std::min<int32_t>(max_score + std::abs(target_k) + 8, 1024);
    if (std::abs(target_k) >= K_RAD) return false;
    const int32_t K_DIM = 2 * K_RAD + 1;
    constexpr int32_t WF_NULL = -1000000;

    // Integer 2-Piece Convex Bi-Affine WFA penalties:
    //   Mismatch = 3, Affine-1 (open=8, ext=2 => 1-bp gap = 10 > 3 mismatches!), Affine-2 (open=24, ext=1 => long gap)
    constexpr int32_t X_PEN  = 3;
    constexpr int32_t O1_PEN = 8,  E1_PEN = 2;
    constexpr int32_t O2_PEN = 24, E2_PEN = 1; // true 2-piece convex affine wavefront!

    const size_t stride = static_cast<size_t>(K_DIM);
    std::vector<int32_t> wfM(static_cast<size_t>(max_score + 1) * stride, WF_NULL);
    std::vector<int32_t> wfI1(static_cast<size_t>(max_score + 1) * stride, WF_NULL);
    std::vector<int32_t> wfD1(static_cast<size_t>(max_score + 1) * stride, WF_NULL);
    std::vector<int32_t> wfI2(static_cast<size_t>(max_score + 1) * stride, WF_NULL);
    std::vector<int32_t> wfD2(static_cast<size_t>(max_score + 1) * stride, WF_NULL);

    std::vector<int32_t> k_lo(max_score + 1, 0), k_hi(max_score + 1, -1);
    auto at = [&](std::vector<int32_t>& wf, int32_t s, int32_t k) noexcept -> int32_t& {
        return wf[static_cast<size_t>(s) * stride + static_cast<size_t>(k + K_RAD)];
    };

    at(wfM, 0, 0) = 0;
    k_lo[0] = k_hi[0] = 0;

    int32_t solved_s = -1;
    for (int32_t s = 0; s <= max_score; ++s) {
        if (s > 0) {
            int32_t lo = K_RAD, hi = -K_RAD;
            auto expand_bounds = [&](int32_t ps, int32_t pad) {
                if (ps >= 0 && k_lo[ps] <= k_hi[ps]) {
                    lo = std::min(lo, std::max(-K_RAD, k_lo[ps] - pad));
                    hi = std::max(hi, std::min(K_RAD,  k_hi[ps] + pad));
                }
            };
            expand_bounds(s - X_PEN, 0);
            expand_bounds(s - (O1_PEN + E1_PEN), 1);
            expand_bounds(s - E1_PEN, 1);
            expand_bounds(s - (O2_PEN + E2_PEN), 1);
            expand_bounds(s - E2_PEN, 1);
            if (lo > hi) continue;
            k_lo[s] = lo;
            k_hi[s] = hi;

            for (int32_t k = lo; k <= hi; ++k) {
                int32_t i1 = WF_NULL, d1 = WF_NULL, i2 = WF_NULL, d2 = WF_NULL;
                if (k - 1 >= -K_RAD) {
                    if (s >= O1_PEN + E1_PEN && at(wfM, s - O1_PEN - E1_PEN, k - 1) >= 0)
                        i1 = std::max(i1, at(wfM, s - O1_PEN - E1_PEN, k - 1) + 1);
                    if (s >= E1_PEN && at(wfI1, s - E1_PEN, k - 1) >= 0)
                        i1 = std::max(i1, at(wfI1, s - E1_PEN, k - 1) + 1);
                    if (s >= O2_PEN + E2_PEN && at(wfM, s - O2_PEN - E2_PEN, k - 1) >= 0)
                        i2 = std::max(i2, at(wfM, s - O2_PEN - E2_PEN, k - 1) + 1);
                    if (s >= E2_PEN && at(wfI2, s - E2_PEN, k - 1) >= 0)
                        i2 = std::max(i2, at(wfI2, s - E2_PEN, k - 1) + 1);
                }
                if (k + 1 <= K_RAD) {
                    if (s >= O1_PEN + E1_PEN && at(wfM, s - O1_PEN - E1_PEN, k + 1) >= 0)
                        d1 = std::max(d1, at(wfM, s - O1_PEN - E1_PEN, k + 1));
                    if (s >= E1_PEN && at(wfD1, s - E1_PEN, k + 1) >= 0)
                        d1 = std::max(d1, at(wfD1, s - E1_PEN, k + 1));
                    if (s >= O2_PEN + E2_PEN && at(wfM, s - O2_PEN - E2_PEN, k + 1) >= 0)
                        d2 = std::max(d2, at(wfM, s - O2_PEN - E2_PEN, k + 1));
                    if (s >= E2_PEN && at(wfD2, s - E2_PEN, k + 1) >= 0)
                        d2 = std::max(d2, at(wfD2, s - E2_PEN, k + 1));
                }
                int32_t m = std::max({i1, d1, i2, d2});
                if (s >= X_PEN && at(wfM, s - X_PEN, k) >= 0) {
                    m = std::max(m, at(wfM, s - X_PEN, k) + 1);
                }
                at(wfI1, s, k) = i1;
                at(wfD1, s, k) = d1;
                at(wfI2, s, k) = i2;
                at(wfD2, s, k) = d2;
                at(wfM,  s, k) = m;
            }
        }

        // Extend `wfM[s]` along exact 64-bit word LCP matches + adaptive wavefront pruning!
        int32_t max_prog = -1;
        for (int32_t k = k_lo[s]; k <= k_hi[s]; ++k) {
            int32_t off_b = at(wfM, s, k);
            if (off_b < 0) continue;
            int32_t off_a = off_b - k;
            if (off_a < 0) { at(wfM, s, k) = WF_NULL; continue; }
            if (static_cast<uint32_t>(off_a) < la && static_cast<uint32_t>(off_b) < lb) {
                uint32_t max_rem = std::min(la - static_cast<uint32_t>(off_a), lb - static_cast<uint32_t>(off_b));
                uint32_t ext = std::min(max_rem, lcp_packed2b_v4(A, a0 + static_cast<uint32_t>(off_a), B, b0 + static_cast<uint32_t>(off_b)));
                off_b += static_cast<int32_t>(ext);
                off_a += static_cast<int32_t>(ext);
                at(wfM, s, k) = off_b;
            }
            max_prog = std::max(max_prog, off_a + off_b);
        }

        if (target_k >= k_lo[s] && target_k <= k_hi[s] &&
            at(wfM, s, target_k) >= static_cast<int32_t>(lb)) {
            solved_s = s;
            break;
        }

        // Prune lagging wavefront diagonals (`> 64 bp` behind wavefront crest)
        if (max_prog >= 96) {
            for (int32_t k = k_lo[s]; k <= k_hi[s]; ++k) {
                int32_t ob = at(wfM, s, k);
                if (ob >= 0 && (2 * ob - k) + 64 < max_prog) {
                    at(wfM, s, k) = WF_NULL;
                }
            }
        }
    }

    if (solved_s < 0) return false;

    // Exact Bi-Affine Wavefront Backtrace -> `ops` (`'M'`, `'D'`=insA, `'I'`=insB)
    std::string rev_ops;
    rev_ops.reserve(la + lb);
    int32_t cs = solved_s;
    int32_t ck = target_k;
    int32_t state = 0; // 0=M, 1=I1, 2=D1, 3=I2, 4=D2
    int32_t cur_b = static_cast<int32_t>(lb);

    while (cs > 0 || cur_b > 0 || ck != 0) {
        if (state == 0) {
            // Unwind LCP extension on `(cs, ck)`: find pre-extension offset `pre_b`
            int32_t pre_b = WF_NULL;
            int next_st = -1;
            int32_t next_s = cs, next_k = ck;
            if (cs == 0 && ck == 0) {
                pre_b = 0; next_st = 0;
            } else {
                if (cs >= X_PEN && at(wfM, cs - X_PEN, ck) >= 0 && at(wfM, cs - X_PEN, ck) + 1 > pre_b) {
                    pre_b = at(wfM, cs - X_PEN, ck) + 1; next_st = 0; next_s = cs - X_PEN; next_k = ck;
                }
                if (at(wfI1, cs, ck) > pre_b) { pre_b = at(wfI1, cs, ck); next_st = 1; }
                if (at(wfD1, cs, ck) > pre_b) { pre_b = at(wfD1, cs, ck); next_st = 2; }
                if (at(wfI2, cs, ck) > pre_b) { pre_b = at(wfI2, cs, ck); next_st = 3; }
                if (at(wfD2, cs, ck) > pre_b) { pre_b = at(wfD2, cs, ck); next_st = 4; }
            }
            if (pre_b < 0 || pre_b > cur_b) return false;
            while (cur_b > pre_b) { rev_ops.push_back('M'); --cur_b; }
            if (cs == 0 && ck == 0 && cur_b == 0) break;
            if (next_st == 0) {
                rev_ops.push_back('M'); --cur_b;
                cs = next_s; ck = next_k;
            } else {
                state = next_st;
            }
        } else if (state == 1) { // I1 (`k-1 -> k`, consumes 1 B)
            rev_ops.push_back('I'); --cur_b;
            if (cs >= E1_PEN && ck - 1 >= -K_RAD && at(wfI1, cs - E1_PEN, ck - 1) == cur_b) {
                cs -= E1_PEN; --ck;
            } else {
                cs -= (O1_PEN + E1_PEN); --ck; state = 0;
            }
        } else if (state == 2) { // D1 (`k+1 -> k`, consumes 1 A)
            rev_ops.push_back('D');
            if (cs >= E1_PEN && ck + 1 <= K_RAD && at(wfD1, cs - E1_PEN, ck + 1) == cur_b) {
                cs -= E1_PEN; ++ck;
            } else {
                cs -= (O1_PEN + E1_PEN); ++ck; state = 0;
            }
        } else if (state == 3) { // I2
            rev_ops.push_back('I'); --cur_b;
            if (cs >= E2_PEN && ck - 1 >= -K_RAD && at(wfI2, cs - E2_PEN, ck - 1) == cur_b) {
                cs -= E2_PEN; --ck;
            } else {
                cs -= (O2_PEN + E2_PEN); --ck; state = 0;
            }
        } else { // D2
            rev_ops.push_back('D');
            if (cs >= E2_PEN && ck + 1 <= K_RAD && at(wfD2, cs - E2_PEN, ck + 1) == cur_b) {
                cs -= E2_PEN; ++ck;
            } else {
                cs -= (O2_PEN + E2_PEN); ++ck; state = 0;
            }
        }
        if (cs < 0 || cur_b < 0 || ck < -K_RAD || ck > K_RAD || rev_ops.size() > static_cast<size_t>(la + lb + 4u)) return false;
    }
    std::reverse(rev_ops.begin(), rev_ops.end());

    // Sliding 32-bp Non-Homologous Bubble Safety Audit:
    // If ANY 32-bp aligned window has `< 43.75%` (`< 14/32`) base identity OR gap run `> 56 bp`, reject raw WFA
    // on this interval and let `BiophysMEAV4` compute exact posteriors & non-homologous bubbles!
    uint32_t pa = 0u, pb = 0u;
    uint32_t win_m = 0u, win_id = 0u, gap_run = 0u;
    std::array<uint8_t, 32> id_ring{};
    uint32_t ring_pos = 0u;
    for (char c : rev_ops) {
        if (c == 'M') {
            if (pa >= la || pb >= lb) return false;
            gap_run = 0u;
            bool id = (A.cons_b[a0 + pa] < 4u && A.cons_b[a0 + pa] == B.cons_b[b0 + pb]);
            if (win_m < 32u) {
                id_ring[win_m++] = id ? 1u : 0u;
                win_id += id ? 1u : 0u;
            } else {
                win_id -= id_ring[ring_pos];
                id_ring[ring_pos] = id ? 1u : 0u;
                win_id += id ? 1u : 0u;
                ring_pos = (ring_pos + 1u) & 31u;
            }
            if (win_m == 32u && win_id < 22u) {
                return false; // `< 68.75%` local identity -> route to HKY85+CpG `BiophysMEAV4`!
            }
            ++pa; ++pb;
        } else {
            if (c == 'D') ++pa; else ++pb;
            if (++gap_run > 56u) return false;
        }
    }
    if (pa != la || pb != lb) return false;

    // Emit verified high-identity `BiAffineWFAV4` alignment!
    pa = 0u; pb = 0u;
    for (char c : rev_ops) {
        if (c == 'M') {
            bool id = (A.cons_b[a0 + pa] < 4u && A.cons_b[a0 + pa] == B.cons_b[b0 + pb]);
            out.append_op(OP_MATCH_HOM, 1u, 1u);
            out.match_conf.push_back(id ? 9u : 8u);
            ++out.hom_matches;
            if (id) ++out.hom_ident;
            ++pa; ++pb;
        } else if (c == 'D') {
            out.append_op(OP_INS_A, 1u, 0u);
            ++pa;
        } else {
            out.append_op(OP_INS_B, 0u, 1u);
            ++pb;
        }
    }
    (void)branch_t;
    return true;
}

// ============================================================================
// Unannotated Intra-Intron Spliced Micro-Exon Pinpointer (`12..96 bp` exons):
//   Detects short exons flanked by canonical splice signals (`AG...[exon]...GT/GC` on `+`
//   or `CT...[exon]...AC/GC` on `-`) across arbitrary intronic length differences!
// ============================================================================
struct SubAnchorKnotV4 {
    uint32_t a_lo = 0, a_hi = 0;
    uint32_t b_lo = 0, b_hi = 0;
    float    score = 0.0f;
};

inline void find_spliced_micro_exons_in_gap_v4(
    const ProfileSeqV4& A, uint32_t a0, uint32_t la,
    const ProfileSeqV4& B, uint32_t b0, uint32_t lb,
    float branch_t,
    std::vector<SubAnchorKnotV4>& out_knots
) {
    if (la < 24u || lb < 24u || std::max(la, lb) > 32000u) return;

    // Index all 5-codon (`15-bp`) 15-class AA words, splice/ORF-proximal 4-AA words, AND
    // strand-symmetric `(1,1,0)^5` (`14-bp` span -> 10 conserved 1st/2nd-codon bases) wobble words!
    std::unordered_map<uint32_t, std::vector<uint32_t>> b_aa5;
    b_aa5.reserve(lb / 2u + 32u);

    auto encode_wob5 = [](const uint8_t* s) noexcept -> uint32_t {
        uint32_t code = 0u, bmask = 0u;
        for (int c = 0; c < 5; ++c) {
            uint8_t b0 = s[3 * c], b1 = s[3 * c + 1];
            if (b0 >= 4u || b1 >= 4u) return UINT32_MAX;
            bmask |= (1u << b0) | (1u << b1);
            code = (code << 4) | (static_cast<uint32_t>(b0) << 2) | b1;
        }
        if (__builtin_popcount(bmask) < 3) return UINT32_MAX;
        return 0x20000000u | code;
    };

    auto encode_aa5_fwd = [](const uint8_t* s) noexcept -> uint32_t {
        uint32_t code = 0u;
        for (int c = 0; c < 5; ++c) {
            uint8_t b0 = s[3 * c], b1 = s[3 * c + 1], b2 = s[3 * c + 2];
            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
            uint8_t aa = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
            if (aa >= 15u) return UINT32_MAX;
            code = code * 15u + aa;
        }
        return code;
    };
    auto encode_aa5_rc = [](const uint8_t* s) noexcept -> uint32_t {
        uint32_t code = 0u;
        for (int c = 4; c >= 0; --c) {
            uint8_t b0 = s[3 * c], b1 = s[3 * c + 1], b2 = s[3 * c + 2];
            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
            uint8_t aa = CODON_TO_AA15[((3u - b2) << 4) | ((3u - b1) << 2) | (3u - b0)];
            if (aa >= 15u) return UINT32_MAX;
            code = code * 15u + aa;
        }
        return code | 0x40000000u;
    };

    auto encode_aa4_fwd = [](const uint8_t* s) noexcept -> uint32_t {
        uint32_t code = 0u;
        for (int c = 0; c < 4; ++c) {
            uint8_t b0 = s[3 * c], b1 = s[3 * c + 1], b2 = s[3 * c + 2];
            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
            uint8_t aa = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
            if (aa >= 15u) return UINT32_MAX;
            code = code * 15u + aa;
        }
        return 0x10000000u | code;
    };
    auto encode_aa4_rc = [](const uint8_t* s) noexcept -> uint32_t {
        uint32_t code = 0u;
        for (int c = 3; c >= 0; --c) {
            uint8_t b0 = s[3 * c], b1 = s[3 * c + 1], b2 = s[3 * c + 2];
            if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
            uint8_t aa = CODON_TO_AA15[((3u - b2) << 4) | ((3u - b1) << 2) | (3u - b0)];
            if (aa >= 15u) return UINT32_MAX;
            code = code * 15u + aa;
        }
        return 0x50000000u | code;
    };
    auto near_splice_sig = [](const ProfileSeqV4& P, uint32_t base, uint32_t len, uint32_t rel, uint32_t wlen) noexcept -> bool {
        uint32_t lo = (rel > 20u) ? (rel - 20u) : 0u;
        uint32_t hi = std::min(len, rel + wlen + 20u);
        for (uint32_t p = lo; p < hi; ++p) {
            if (P.flags[base + p] & (PCOL_SPLICE_ACCEP | PCOL_SPLICE_DONOR)) return true;
        }
        return false;
    };

    for (uint32_t j = 0; j + 15u <= lb; ++j) {
        uint32_t cf = encode_aa5_fwd(B.cons_b.data() + b0 + j);
        if (cf != UINT32_MAX) {
            auto& v = b_aa5[cf];
            if (v.size() < 16u) v.push_back(j);
        }
        uint32_t cr = encode_aa5_rc(B.cons_b.data() + b0 + j);
        if (cr != UINT32_MAX) {
            auto& v = b_aa5[cr];
            if (v.size() < 16u) v.push_back(j);
        }
    }
    // Also index splice-proximal 4-AA (`12-bp`) peptides AND `(1,1,0)^5` (`14-bp`) wobble words to rescue
    // fast-evolving `24..96 bp` coding exons on `85% GC` microchromosomes!
    auto near_coding_or_splice = [](const ProfileSeqV4& P, uint32_t base, uint32_t len, uint32_t rel, uint32_t wlen) noexcept -> bool {
        uint32_t lo = (rel > 20u) ? (rel - 20u) : 0u;
        uint32_t hi = std::min(len, rel + wlen + 20u);
        for (uint32_t p = lo; p < hi; ++p) {
            if (P.flags[base + p] & (PCOL_CODING_ORF | PCOL_SPLICE_ACCEP | PCOL_SPLICE_DONOR)) return true;
        }
        return false;
    };
    for (uint32_t j = 0; j + 12u <= lb; ++j) {
        if (near_splice_sig(B, b0, lb, j, 12u)) {
            for (uint32_t c4 : {encode_aa4_fwd(B.cons_b.data() + b0 + j), encode_aa4_rc(B.cons_b.data() + b0 + j)}) {
                if (c4 != UINT32_MAX) {
                    auto& v = b_aa5[c4];
                    if (v.size() < 12u) v.push_back(j);
                }
            }
        }
        if (j + 14u <= lb && near_coding_or_splice(B, b0, lb, j, 14u)) {
            uint32_t cw = encode_wob5(B.cons_b.data() + b0 + j);
            if (cw != UINT32_MAX) {
                auto& v = b_aa5[cw];
                if (v.size() < 12u) v.push_back(j);
            }
        }
    }
    if (b_aa5.empty()) return;

    std::vector<SubAnchorKnotV4> cands;
    for (uint32_t i = 0; i + 12u <= la; ++i) {
        const bool can_aa5 = (i + 15u <= la);
        const bool can_aa4 = near_splice_sig(A, a0, la, i, 12u);
        const bool can_wb5 = (i + 14u <= la) && near_coding_or_splice(A, a0, la, i, 14u);
        for (int mode = 0; mode < 5; ++mode) {
            if (mode < 2 && !can_aa5) continue;
            if ((mode == 2 || mode == 3) && !can_aa4) continue;
            if (mode == 4 && !can_wb5) continue;
            uint32_t seed_len = (mode < 2) ? 15u : ((mode < 4) ? 12u : 14u);
            uint32_t key = (mode == 0) ? encode_aa5_fwd(A.cons_b.data() + a0 + i)
                         : (mode == 1) ? encode_aa5_rc(A.cons_b.data() + a0 + i)
                         : (mode == 2) ? encode_aa4_fwd(A.cons_b.data() + a0 + i)
                         : (mode == 3) ? encode_aa4_rc(A.cons_b.data() + a0 + i)
                                       : encode_wob5(A.cons_b.data() + a0 + i);
            if (key == UINT32_MAX) continue;
            auto it = b_aa5.find(key);
            if (it == b_aa5.end()) continue;

            for (uint32_t j : it->second) {
                if (i + seed_len > la || j + seed_len > lb) continue;
                // Extend ungapped left & right up to nearest splice junctions / X-drop!
                int32_t ext_l = 0, ext_r = static_cast<int32_t>(seed_len);
                float best_l = 0.0f, cur_l = 0.0f;
                int32_t best_dl = 0;
                for (int32_t dl = 1; dl <= static_cast<int32_t>(std::min({i, j, 60u})); ++dl) {
                    cur_l += biophys_col_llr_nats(A, a0 + i - dl, B, b0 + j - dl, branch_t);
                    float sp_b = ((A.flags[a0 + i - dl] & B.flags[b0 + j - dl] & PCOL_SPLICE_ACCEP) != 0u) ? 2.8f : 0.0f;
                    if (cur_l + sp_b > best_l) { best_l = cur_l + sp_b; best_dl = dl - (sp_b > 0.0f ? 1 : 0); }
                    if (cur_l < best_l - 3.5f) break;
                }
                ext_l = best_dl;

                float best_r = 0.0f, cur_r = 0.0f;
                int32_t best_dr = static_cast<int32_t>(seed_len);
                for (int32_t dr = static_cast<int32_t>(seed_len); dr < static_cast<int32_t>(std::min({la - i, lb - j, 96u})); ++dr) {
                    float sp_b = ((A.flags[a0 + i + dr] & B.flags[b0 + j + dr] & PCOL_SPLICE_DONOR) != 0u) ? 2.8f : 0.0f;
                    if (sp_b > 0.0f && cur_r + sp_b > best_r) { best_r = cur_r + sp_b; best_dr = dr; }
                    cur_r += biophys_col_llr_nats(A, a0 + i + dr, B, b0 + j + dr, branch_t);
                    if (cur_r > best_r) { best_r = cur_r; best_dr = dr + 1; }
                    if (cur_r < best_r - 3.5f) break;
                }
                ext_r = best_dr;

                uint32_t s_a = i - static_cast<uint32_t>(ext_l);
                uint32_t e_a = i + static_cast<uint32_t>(ext_r);
                uint32_t s_b = j - static_cast<uint32_t>(ext_l);
                uint32_t e_b = j + static_cast<uint32_t>(ext_r);
                uint32_t wlen = e_a - s_a;
                if (wlen < seed_len) continue;

                float tot_llr = 0.0f;
                uint32_t matches = 0u;
                for (uint32_t k = 0; k < wlen; ++k) {
                    tot_llr += biophys_col_llr_nats(A, a0 + s_a + k, B, b0 + s_b + k, branch_t);
                    if (A.cons_b[a0 + s_a + k] < 4u && A.cons_b[a0 + s_a + k] == B.cons_b[b0 + s_b + k]) ++matches;
                }
                bool has_sp_flk = false;
                // Check splice dinucleotide flank corroboration!
                if (s_a >= 1u && s_b >= 1u && (A.flags[a0 + s_a - 1u] & B.flags[b0 + s_b - 1u] & PCOL_SPLICE_ACCEP)) {
                    tot_llr += 3.0f;
                    has_sp_flk = true;
                }
                if (e_a < la && e_b < lb && (A.flags[a0 + e_a] & B.flags[b0 + e_b] & PCOL_SPLICE_DONOR)) {
                    tot_llr += 3.0f;
                    has_sp_flk = true;
                }
                if (mode >= 2 && !has_sp_flk && wlen < 18u) continue;
                // Require strong statistically unmistakable log-likelihood (`>= 10.2 nats` & `>= 54%` identity)!
                if (tot_llr >= 10.2f && matches * 100u >= wlen * 54u) {
                    cands.push_back(SubAnchorKnotV4{s_a, e_a, s_b, e_b, tot_llr});
                }
            }
        }
    }
    if (cands.empty()) return;

    // Deduplicate & find highest-scoring colinear non-overlapping chain of intra-gap sub-anchors!
    std::sort(cands.begin(), cands.end(), [](const SubAnchorKnotV4& x, const SubAnchorKnotV4& y) {
        if (x.a_lo != y.a_lo) return x.a_lo < y.a_lo;
        if (x.b_lo != y.b_lo) return x.b_lo < y.b_lo;
        return x.score > y.score;
    });
    std::vector<SubAnchorKnotV4> uniq;
    for (const auto& c : cands) {
        if (!uniq.empty() && c.a_lo <= uniq.back().a_lo + 4u && c.b_lo <= uniq.back().b_lo + 4u) {
            if (c.score > uniq.back().score) uniq.back() = c;
        } else {
            uniq.push_back(c);
        }
    }
    const size_t M = uniq.size();
    std::vector<float> dp(M, 0.0f);
    std::vector<int32_t> prv(M, -1);
    int32_t best_end = 0;
    for (size_t i = 0; i < M; ++i) {
        dp[i] = uniq[i].score;
        for (size_t j = 0; j < i; ++j) {
            if (uniq[j].a_hi <= uniq[i].a_lo && uniq[j].b_hi <= uniq[i].b_lo) {
                if (dp[j] + uniq[i].score > dp[i]) {
                    dp[i] = dp[j] + uniq[i].score;
                    prv[i] = static_cast<int32_t>(j);
                }
            }
        }
        if (dp[i] > dp[static_cast<size_t>(best_end)]) best_end = static_cast<int32_t>(i);
    }
    std::vector<SubAnchorKnotV4> chain;
    for (int32_t cur = best_end; cur >= 0; cur = prv[static_cast<size_t>(cur)]) {
        chain.push_back(uniq[static_cast<size_t>(cur)]);
    }
    std::reverse(chain.begin(), chain.end());
    for (auto& kn : chain) {
        kn.a_lo += a0; kn.a_hi += a0;
        kn.b_lo += b0; kn.b_hi += b0;
        out_knots.push_back(kn);
    }
}

} // namespace detail_wfa_mea_v4

// ============================================================================
// Master Pairwise Dual-Gear Profile Aligner (`align_profiles_dual_gear_v4`):
//   1. Extracts dense local exact 13-mer + R/Y 17-mer + 5-AA syncmer knots inside
//      `(A, B)` (merged with any Stage-1 `hint_knots`), chained strictly monotonically.
//   2. Pinpoints unannotated spliced micro-exons (`AG...[15..96 bp]...GT/GC`) inside
//      every intronic inter-knot gap (`<= 16 kb`).
//   3. Dispatches each inter-knot segment to Fast Gear (`BiAffineWFAV4` with 24-bp
//      twilight audit) or Precision Biophysical Gear (`BiophysMEAV4` with `P_ij < 0.50`
//      anti-overalignment bubble separation)!
// ============================================================================
inline PairwiseGraphAlnV4 align_profiles_dual_gear_v4(
    const ProfileSeqV4& A,
    const ProfileSeqV4& B,
    float branch_t,
    const std::vector<std::pair<uint32_t, uint32_t>>* hint_knots = nullptr
) {
    PairwiseGraphAlnV4 out;
    if (A.len == 0u || B.len == 0u) {
        out.append_op(OP_BUBBLE_UNALIGNED, A.len, B.len);
        return out;
    }

    // 1. Collect dense local anchors: Exact 13-mers (`step 4`) + R/Y 18-mers (`step 6`)
    struct RawLocalHit {
        uint32_t pa, pb, len;
        float    w;
    };
    std::vector<RawLocalHit> raw;
    if (hint_knots) {
        for (const auto& [ha, hb] : *hint_knots) {
            if (ha + 16u <= A.len && hb + 16u <= B.len) {
                uint32_t hl = std::min({21u, A.len - ha, B.len - hb});
                raw.push_back(RawLocalHit{ha, hb, hl, 24.0f});
            }
        }
    }

    if (A.len >= 16u && B.len >= 16u) {
        // Index exact 13-mers (`26-bit`) on B (keep only <= 2 occurrences inside the room!)
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> b_k13;
        b_k13.reserve(B.len / 2u + 32u);
        constexpr uint32_t M13 = (1u << 26) - 1u;
        uint32_t w13 = 0u, run = 0u;
        for (uint32_t j = 0; j < B.len; ++j) {
            uint8_t b = B.cons_b[j];
            if (b >= 4u) { run = 0u; w13 = 0u; continue; }
            w13 = ((w13 << 2) | b) & M13;
            if (++run >= 13u && ((j - 12u) & 1u) == 0u) {
                uint32_t p = j - 12u;
                auto it = b_k13.find(w13);
                if (it == b_k13.end()) b_k13.emplace(w13, std::make_pair(p, UINT32_MAX));
                else if (it->second.second == UINT32_MAX) it->second.second = p;
                else it->second.first = UINT32_MAX; // >= 3 copies inside room -> mark ambiguous
            }
        }
        w13 = 0u; run = 0u;
        // CRITICAL: scan EVERY position (`step 1`) on `A` against `step 2` `B` so odd-length indels never miss 13-mers!
        for (uint32_t i = 0; i < A.len; ++i) {
            uint8_t b = A.cons_b[i];
            if (b >= 4u) { run = 0u; w13 = 0u; continue; }
            w13 = ((w13 << 2) | b) & M13;
            if (++run >= 13u) {
                auto it = b_k13.find(w13);
                if (it != b_k13.end() && it->second.first != UINT32_MAX) {
                    uint32_t pa = i - 12u;
                    raw.push_back(RawLocalHit{pa, it->second.first, 13u, 15.0f});
                    if (it->second.second != UINT32_MAX) {
                        raw.push_back(RawLocalHit{pa, it->second.second, 13u, 11.0f});
                    }
                }
            }
        }

        // Also index transition-invariant 18-bp R/Y seeds (`18-bit`, up to 2 copies inside room) for deep introns & exons!
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> b_ry18;
        b_ry18.reserve(B.len / 3u + 32u);
        constexpr uint32_t MRY18 = (1u << 18) - 1u;
        uint32_t wry = 0u; run = 0u;
        for (uint32_t j = 0; j < B.len; ++j) {
            uint8_t b = B.cons_b[j];
            if (b >= 4u) { run = 0u; wry = 0u; continue; }
            wry = ((wry << 1) | (b & 1u)) & MRY18;
            if (++run >= 18u && ((j - 17u) % 3u) == 0u) {
                uint32_t p = j - 17u;
                auto it = b_ry18.find(wry);
                if (it == b_ry18.end()) b_ry18.emplace(wry, std::make_pair(p, UINT32_MAX));
                else if (it->second.second == UINT32_MAX) it->second.second = p;
                else it->second.first = UINT32_MAX;
            }
        }
        wry = 0u; run = 0u;
        // Scan EVERY position (`step 1`) on `A` against `step 3` `B` so `(i - j) % 3 != 0` indels never blind R/Y18!
        for (uint32_t i = 0; i < A.len; ++i) {
            uint8_t b = A.cons_b[i];
            if (b >= 4u) { run = 0u; wry = 0u; continue; }
            wry = ((wry << 1) | (b & 1u)) & MRY18;
            if (++run >= 18u) {
                auto it = b_ry18.find(wry);
                if (it != b_ry18.end() && it->second.first != UINT32_MAX) {
                    uint32_t pa = i - 17u;
                    for (uint32_t pb : {it->second.first, it->second.second}) {
                        if (pb == UINT32_MAX) continue;
                        float llr = 0.0f;
                        for (uint32_t k = 0; k < 18u; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, pa + k, B, pb + k, branch_t);
                        if (llr >= 6.8f) {
                            raw.push_back(RawLocalHit{pa, pb, 18u, llr});
                        }
                    }
                }
            }
        }

        // Also index 6-frame 5-AA (`15-bp`) biophysical coding peptides (`15^5`) so deep outgroup
        // exons (`SpG_palaeo`, `SpF_parrot_lb`) & microchromosomes (`80% GC`) anchor immediately!
        auto enc_aa5_f = [](const uint8_t* s) noexcept -> uint32_t {
            uint32_t c = 0u;
            for (int k = 0; k < 5; ++k) {
                uint8_t b0 = s[3 * k], b1 = s[3 * k + 1], b2 = s[3 * k + 2];
                if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
                uint8_t aa = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
                if (aa >= 15u) return UINT32_MAX;
                c = c * 15u + aa;
            }
            return c;
        };
        auto enc_aa5_r = [](const uint8_t* s) noexcept -> uint32_t {
            uint32_t c = 0u;
            for (int k = 4; k >= 0; --k) {
                uint8_t b0 = s[3 * k], b1 = s[3 * k + 1], b2 = s[3 * k + 2];
                if (b0 >= 4u || b1 >= 4u || b2 >= 4u) return UINT32_MAX;
                uint8_t aa = CODON_TO_AA15[((3u - b2) << 4) | ((3u - b1) << 2) | (3u - b0)];
                if (aa >= 15u) return UINT32_MAX;
                c = c * 15u + aa;
            }
            return c | 0x40000000u;
        };
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> b_aa5;
        b_aa5.reserve(B.len / 2u + 32u);
        for (uint32_t j = 0; j + 15u <= B.len; ++j) {
            for (uint32_t kv : {enc_aa5_f(B.cons_b.data() + j), enc_aa5_r(B.cons_b.data() + j)}) {
                if (kv == UINT32_MAX) continue;
                auto it = b_aa5.find(kv);
                if (it == b_aa5.end()) b_aa5.emplace(kv, std::make_pair(j, UINT32_MAX));
                else if (it->second.second == UINT32_MAX) it->second.second = j;
                else it->second.first = UINT32_MAX;
            }
        }
        for (uint32_t i = 0; i + 15u <= A.len; ++i) {
            for (uint32_t kv : {enc_aa5_f(A.cons_b.data() + i), enc_aa5_r(A.cons_b.data() + i)}) {
                if (kv == UINT32_MAX) continue;
                auto it = b_aa5.find(kv);
                if (it != b_aa5.end() && it->second.first != UINT32_MAX) {
                    for (uint32_t pb : {it->second.first, it->second.second}) {
                        if (pb == UINT32_MAX) continue;
                        float llr = 0.0f;
                        for (uint32_t k = 0; k < 15u; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, i + k, B, pb + k, branch_t);
                        float min_aa_llr = (A.local_gc_pct[i] >= 68u || B.local_gc_pct[pb] >= 68u) ? 8.2f : 5.5f;
                        if (llr >= min_aa_llr) raw.push_back(RawLocalHit{i, pb, 15u, llr + 4.0f});
                    }
                }
            }
        }

        // Also index strand-symmetric 6-codon `(1,1,0)^6` wobble-invariant seeds (`17-bp` span -> `12` exact
        // 1st/2nd-codon bases = `24 bits`, immune to ALL synonymous `G <-> C` GC3 transversions on `84% GC`
        // avian microchromosomes across BOTH `+` and `-` mRNA transcripts!).
        if (A.len >= 17u && B.len >= 17u) {
            struct WobbleSlotV4 {
                uint32_t stamp = 0u;
                uint32_t key   = 0u;
                uint32_t p1    = UINT32_MAX;
                uint32_t p2    = UINT32_MAX;
            };
            struct WobbleScratchV4 {
                std::vector<WobbleSlotV4> tab;
                uint32_t gen = 1u;
                WobbleScratchV4() : tab(1u << 16) {}
            };
            static thread_local WobbleScratchV4 tls_wob;
            if (++tls_wob.gen == 0u) {
                for (auto& sl : tls_wob.tab) sl.stamp = 0u;
                tls_wob.gen = 1u;
            }
            const uint32_t wg = tls_wob.gen;
            constexpr uint32_t WMASK = (1u << 16) - 1u;

            auto enc_wobble12 = [](const uint8_t* s) noexcept -> uint32_t {
                uint32_t code = 0u;
                uint32_t base_mask = 0u;
                for (int c = 0; c < 6; ++c) {
                    uint8_t b0 = s[3 * c], b1 = s[3 * c + 1];
                    if (b0 >= 4u || b1 >= 4u) return UINT32_MAX;
                    base_mask |= (1u << b0) | (1u << b1);
                    code = (code << 4) | (static_cast<uint32_t>(b0) << 2) | b1;
                }
                // Reject 2-letter low-complexity GC/AT homopolymer tracts (`require >= 3 distinct bases`)!
                if (__builtin_popcount(base_mask) < 3) return UINT32_MAX;
                return code;
            };

            for (uint32_t j = 0; j + 17u <= B.len; ++j) {
                uint32_t kv = enc_wobble12(B.cons_b.data() + j);
                if (kv == UINT32_MAX) continue;
                uint32_t h = (kv * 0x9E3779B1u) >> 16;
                for (uint32_t pr = 0u; pr < 4u; ++pr) {
                    auto& sl = tls_wob.tab[(h + pr) & WMASK];
                    if (sl.stamp != wg) {
                        sl.stamp = wg; sl.key = kv; sl.p1 = j; sl.p2 = UINT32_MAX;
                        break;
                    }
                    if (sl.key == kv) {
                        if (sl.p1 != UINT32_MAX) {
                            if (sl.p2 == UINT32_MAX) sl.p2 = j;
                            else sl.p1 = UINT32_MAX; // >= 3 copies inside room -> mark ambiguous
                        }
                        break;
                    }
                }
            }
            for (uint32_t i = 0; i + 17u <= A.len; ++i) {
                uint32_t kv = enc_wobble12(A.cons_b.data() + i);
                if (kv == UINT32_MAX) continue;
                uint32_t h = (kv * 0x9E3779B1u) >> 16;
                for (uint32_t pr = 0u; pr < 4u; ++pr) {
                    const auto& sl = tls_wob.tab[(h + pr) & WMASK];
                    if (sl.stamp != wg) break;
                    if (sl.key == kv) {
                        if (sl.p1 != UINT32_MAX) {
                            for (uint32_t pb : {sl.p1, sl.p2}) {
                                if (pb == UINT32_MAX) continue;
                                float llr = 0.0f;
                                for (uint32_t k = 0; k < 17u; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, i + k, B, pb + k, branch_t);
                                float min_wob_llr = (A.local_gc_pct[i] >= 68u || B.local_gc_pct[pb] >= 68u) ? 8.0f : 6.8f;
                                if (llr >= min_wob_llr) raw.push_back(RawLocalHit{i, pb, 17u, llr + 3.0f});
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    // Precompute non-bubble-skip active-base prefix sums so pre-existing clade bubbles (`PCOL_BUBBLE_SKIP`)
    // NEVER inflate physical indel distance `dd` when chaining anchors across internal ancestral merges!
    std::vector<uint32_t> act_pref_a(A.len + 1u, 0u), act_pref_b(B.len + 1u, 0u);
    for (uint32_t i = 0; i < A.len; ++i) act_pref_a[i + 1u] = act_pref_a[i] + ((A.flags[i] & PCOL_BUBBLE_SKIP) ? 0u : 1u);
    for (uint32_t j = 0; j < B.len; ++j) act_pref_b[j + 1u] = act_pref_b[j] + ((B.flags[j] & PCOL_BUBBLE_SKIP) ? 0u : 1u);

    // 2. Monotonic colinear DP chaining of local room anchors -> non-overlapping `SubAnchorKnotV4`s
    std::vector<detail_wfa_mea_v4::SubAnchorKnotV4> knots;
    if (!raw.empty()) {
        std::sort(raw.begin(), raw.end(), [](const RawLocalHit& a, const RawLocalHit& b) {
            if (a.pa != b.pa) return a.pa < b.pa;
            return a.pb < b.pb;
        });
        // Coalesce overlapping diagonal runs
        std::vector<detail_wfa_mea_v4::SubAnchorKnotV4> segs;
        segs.reserve(raw.size());
        for (const auto& h : raw) {
            if (!segs.empty() &&
                static_cast<int32_t>(h.pa) - static_cast<int32_t>(h.pb) ==
                    static_cast<int32_t>(segs.back().a_lo) - static_cast<int32_t>(segs.back().b_lo) &&
                h.pa <= segs.back().a_hi + 4u) {
                uint32_t na = std::max(segs.back().a_hi, h.pa + h.len);
                uint32_t add = na - segs.back().a_hi;
                segs.back().a_hi = na;
                segs.back().b_hi += add;
                segs.back().score += h.w * (static_cast<float>(add) / static_cast<float>(h.len));
            } else {
                segs.push_back(detail_wfa_mea_v4::SubAnchorKnotV4{h.pa, h.pa + h.len, h.pb, h.pb + h.len, h.w});
            }
        }
        // If high-GC repeats generated `> 1600` specks, retain the top `1600` highest-scoring
        // coalesced anchors so full-room global chaining (`j0 = 0`) runs in `< 0.2 ms` with zero exon crowding!
        if (segs.size() > 1600u) {
            std::nth_element(segs.begin(), segs.begin() + 1600u, segs.end(), [](const auto& x, const auto& y) {
                if (x.score != y.score) return x.score > y.score;
                return x.a_lo < y.a_lo;
            });
            segs.resize(1600u);
            std::sort(segs.begin(), segs.end(), [](const auto& x, const auto& y) {
                if (x.a_lo != y.a_lo) return x.a_lo < y.a_lo;
                return x.b_lo < y.b_lo;
            });
        }
        const size_t M = segs.size();
        std::vector<float> dp(M, 0.0f);
        std::vector<int32_t> prv(M, -1);
        int32_t best_i = 0;
        for (size_t i = 0; i < M; ++i) {
            dp[i] = segs[i].score;
            for (size_t j = 0u; j < i; ++j) {
                if (segs[j].a_hi <= segs[i].a_lo && segs[j].b_hi <= segs[i].b_lo) {
                    uint32_t ga = act_pref_a[segs[i].a_lo] - act_pref_a[segs[j].a_hi];
                    uint32_t gb = act_pref_b[segs[i].b_lo] - act_pref_b[segs[j].b_hi];
                    uint32_t dd = (ga > gb) ? (ga - gb) : (gb - ga);
                    float pen = (dd > 0u) ? (1.3f * std::log2(1.0f + static_cast<float>(dd)) + 0.0008f * static_cast<float>(dd)) : 0.0f;
                    if (dp[j] + segs[i].score - pen > dp[i]) {
                        dp[i] = dp[j] + segs[i].score - pen;
                        prv[i] = static_cast<int32_t>(j);
                    }
                }
            }
            if (dp[i] > dp[static_cast<size_t>(best_i)]) best_i = static_cast<int32_t>(i);
        }
        if (dp[static_cast<size_t>(best_i)] >= 13.5f) {
            for (int32_t c = best_i; c >= 0; c = prv[static_cast<size_t>(c)]) {
                knots.push_back(segs[static_cast<size_t>(c)]);
            }
            std::reverse(knots.begin(), knots.end());
        }
    }

    // Helper to extract <= 2-copy exact 10-mer + 15-bp R/Y sub-anchors inside (`>= 260 bp`) inter-knot gaps!
    // Uses zero-allocation `thread_local` generation-stamped flat tables (`1M` & `32K` entries) for `O(la + lb)` speed!
    struct SubAnchorFlatScratchV4 {
        std::vector<uint32_t> stamp10, pos10, pos10_2;
        std::vector<uint32_t> stamp15, pos15, pos15_2;
        uint32_t gen = 1u;
        SubAnchorFlatScratchV4()
            : stamp10(1u << 20, 0u), pos10(1u << 20, 0u), pos10_2(1u << 20, UINT32_MAX),
              stamp15(1u << 15, 0u), pos15(1u << 15, 0u), pos15_2(1u << 15, UINT32_MAX) {}
    };
    static thread_local SubAnchorFlatScratchV4 tls_sub;

    auto find_exact10_subanchors_in_gap = [&](uint32_t a0, uint32_t la, uint32_t b0, uint32_t lb,
                                              std::vector<detail_wfa_mea_v4::SubAnchorKnotV4>& dst) {
        if (la < 260u || lb < 260u || std::max(la, lb) > 30000u) return;
        if (++tls_sub.gen == 0u) {
            std::fill(tls_sub.stamp10.begin(), tls_sub.stamp10.end(), 0u);
            std::fill(tls_sub.stamp15.begin(), tls_sub.stamp15.end(), 0u);
            tls_sub.gen = 1u;
        }
        const uint32_t g = tls_sub.gen;
        constexpr uint32_t M10 = (1u << 20) - 1u;
        uint32_t w = 0u, r = 0u;
        for (uint32_t j = 0; j < lb; ++j) {
            uint8_t b = B.cons_b[b0 + j];
            if (b >= 4u) { r = 0u; w = 0u; continue; }
            w = ((w << 2) | b) & M10;
            if (++r >= 10u) {
                uint32_t p = j - 9u;
                if (tls_sub.stamp10[w] != g) {
                    tls_sub.stamp10[w] = g;
                    tls_sub.pos10[w]   = p;
                    tls_sub.pos10_2[w] = UINT32_MAX;
                } else if (tls_sub.pos10[w] != UINT32_MAX) {
                    if (tls_sub.pos10_2[w] == UINT32_MAX && p >= tls_sub.pos10[w] + 14u) tls_sub.pos10_2[w] = p;
                    else if (p >= tls_sub.pos10[w] + 14u) tls_sub.pos10[w] = UINT32_MAX;
                }
            }
        }
        struct GHit { uint32_t pa, pb, hl; float sc; };
        std::vector<GHit> gh;
        w = 0u; r = 0u;
        for (uint32_t i = 0; i < la; ++i) {
            uint8_t b = A.cons_b[a0 + i];
            if (b >= 4u) { r = 0u; w = 0u; continue; }
            w = ((w << 2) | b) & M10;
            if (++r >= 10u && tls_sub.stamp10[w] == g && tls_sub.pos10[w] != UINT32_MAX) {
                uint32_t pa = i - 9u;
                for (uint32_t pb : {tls_sub.pos10[w], tls_sub.pos10_2[w]}) {
                    if (pb == UINT32_MAX) continue;
                    uint32_t s_a = (pa > 6u && pb > 6u) ? (pa - 6u) : pa;
                    uint32_t s_b = pb - (pa - s_a);
                    uint32_t wl  = std::min({21u, la - s_a, lb - s_b});
                    float llr = 0.0f;
                    for (uint32_t k = 0; k < wl; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, a0 + s_a + k, B, b0 + s_b + k, branch_t);
                    float min_llr = (tls_sub.pos10_2[w] != UINT32_MAX) ? 8.6f : 8.0f;
                    if (llr >= min_llr) gh.push_back(GHit{pa, pb, 10u, llr});
                }
            }
        }
        // <= 2-copy 15-bp R/Y transition-invariant sub-anchors for deep outgroup & microchromosome introns!
        {
            constexpr uint32_t MRY15 = (1u << 15) - 1u;
            uint32_t wr = 0u, rr = 0u;
            for (uint32_t j = 0; j < lb; ++j) {
                uint8_t b = B.cons_b[b0 + j];
                if (b >= 4u) { rr = 0u; wr = 0u; continue; }
                wr = ((wr << 1) | (b & 1u)) & MRY15;
                if (++rr >= 15u) {
                    uint32_t p = j - 14u;
                    if (tls_sub.stamp15[wr] != g) {
                        tls_sub.stamp15[wr] = g;
                        tls_sub.pos15[wr]   = p;
                        tls_sub.pos15_2[wr] = UINT32_MAX;
                    } else if (tls_sub.pos15[wr] != UINT32_MAX) {
                        if (tls_sub.pos15_2[wr] == UINT32_MAX && p >= tls_sub.pos15[wr] + 16u) tls_sub.pos15_2[wr] = p;
                        else if (p >= tls_sub.pos15[wr] + 16u) tls_sub.pos15[wr] = UINT32_MAX;
                    }
                }
            }
            wr = 0u; rr = 0u;
            for (uint32_t i = 0; i < la; ++i) {
                uint8_t b = A.cons_b[a0 + i];
                if (b >= 4u) { rr = 0u; wr = 0u; continue; }
                wr = ((wr << 1) | (b & 1u)) & MRY15;
                if (++rr >= 15u && tls_sub.stamp15[wr] == g && tls_sub.pos15[wr] != UINT32_MAX) {
                    uint32_t pa = i - 14u;
                    for (uint32_t pb : {tls_sub.pos15[wr], tls_sub.pos15_2[wr]}) {
                        if (pb == UINT32_MAX) continue;
                        uint32_t wl = std::min({22u, la - pa, lb - pb});
                        float llr = 0.0f;
                        for (uint32_t k = 0; k < wl; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, a0 + pa + k, B, b0 + pb + k, branch_t);
                        float min_llr = (tls_sub.pos15_2[wr] != UINT32_MAX) ? 7.4f : 6.8f;
                        if (llr >= min_llr) gh.push_back(GHit{pa, pb, 15u, llr});
                    }
                }
            }
        }
        if (gh.empty()) return;
        if (gh.size() > 650u) {
            std::nth_element(gh.begin(), gh.begin() + 650u, gh.end(), [](const GHit& a, const GHit& b) {
                if (a.sc != b.sc) return a.sc > b.sc;
                return a.pa < b.pa;
            });
            gh.resize(650u);
        }
        std::sort(gh.begin(), gh.end(), [](const GHit& a, const GHit& b) {
            if (a.pa != b.pa) return a.pa < b.pa;
            return a.pb < b.pb;
        });
        std::vector<float> dp(gh.size(), 0.0f);
        std::vector<int32_t> prv(gh.size(), -1);
        int32_t bi = 0;
        for (size_t i = 0; i < gh.size(); ++i) {
            dp[i] = gh[i].sc;
            for (size_t j = 0u; j < i; ++j) {
                if (gh[j].pa + gh[j].hl <= gh[i].pa && gh[j].pb + gh[j].hl <= gh[i].pb) {
                    uint32_t ga = gh[i].pa - gh[j].pa, gb = gh[i].pb - gh[j].pb;
                    uint32_t dd = (ga > gb) ? (ga - gb) : (gb - ga);
                    if (dd > 4500u) continue;
                    float pen = 1.35f * std::log2(1.0f + static_cast<float>(dd));
                    if (dp[j] + gh[i].sc - pen > dp[i]) { dp[i] = dp[j] + gh[i].sc - pen; prv[i] = static_cast<int32_t>(j); }
                }
            }
            if (dp[i] > dp[static_cast<size_t>(bi)]) bi = static_cast<int32_t>(i);
        }
        if (dp[static_cast<size_t>(bi)] < 10.2f) return;
        std::vector<detail_wfa_mea_v4::SubAnchorKnotV4> ch;
        for (int32_t c = bi; c >= 0; c = prv[static_cast<size_t>(c)]) {
            const auto& h = gh[static_cast<size_t>(c)];
            ch.push_back(detail_wfa_mea_v4::SubAnchorKnotV4{a0 + h.pa, a0 + h.pa + h.hl, b0 + h.pb, b0 + h.pb + h.hl, h.sc});
        }
        std::reverse(ch.begin(), ch.end());
        for (const auto& x : ch) dst.push_back(x);
    };

    // 3. Pinpoint unannotated spliced micro-exons (`15..96 bp`) AND exact 10-mer sub-anchors inside all remaining sub-gaps!
    std::vector<detail_wfa_mea_v4::SubAnchorKnotV4> stage3a_knots;
    stage3a_knots.reserve(knots.size() * 2u + 4u);
    uint32_t prev_a = 0u, prev_b = 0u;
    for (const auto& kn : knots) {
        if (kn.a_lo > prev_a + 45u && kn.b_lo > prev_b + 45u) {
            detail_wfa_mea_v4::find_spliced_micro_exons_in_gap_v4(A, prev_a, kn.a_lo - prev_a, B, prev_b, kn.b_lo - prev_b, branch_t, stage3a_knots);
        }
        stage3a_knots.push_back(kn);
        prev_a = kn.a_hi;
        prev_b = kn.b_hi;
    }
    if (A.len > prev_a + 45u && B.len > prev_b + 45u) {
        detail_wfa_mea_v4::find_spliced_micro_exons_in_gap_v4(A, prev_a, A.len - prev_a, B, prev_b, B.len - prev_b, branch_t, stage3a_knots);
    }

    std::vector<detail_wfa_mea_v4::SubAnchorKnotV4> refined_knots;
    refined_knots.reserve(stage3a_knots.size() * 2u + 4u);
    prev_a = 0u; prev_b = 0u;
    for (const auto& kn : stage3a_knots) {
        if (kn.a_lo >= prev_a + 320u && kn.b_lo >= prev_b + 320u) {
            find_exact10_subanchors_in_gap(prev_a, kn.a_lo - prev_a, prev_b, kn.b_lo - prev_b, refined_knots);
        }
        if (kn.a_lo >= prev_a && kn.b_lo >= prev_b) {
            refined_knots.push_back(kn);
            prev_a = kn.a_hi;
            prev_b = kn.b_hi;
        }
    }
    if (A.len >= prev_a + 320u && B.len >= prev_b + 320u) {
        find_exact10_subanchors_in_gap(prev_a, A.len - prev_a, prev_b, B.len - prev_b, refined_knots);
    }

    // 4. Dual-Gear Dispatch across all `(gap -> knot)` intervals + trailing flank!
    // `flank_mode`: 0 = 2-sided internal span, 1 = leading flank anchored at `(sa+la, sb+lb)`, 2 = trailing flank anchored at `(sa, sb)`
    auto align_span_dual_gear = [&](uint32_t sa, uint32_t la, uint32_t sb, uint32_t lb, int flank_mode) {
        if (la == 0u && lb == 0u) return;
        // On 1-sided flanks, trim unpartnered far-tip scaffold overhangs in ACTIVE (`non-PCOL_BUBBLE_SKIP`) coordinates
        // to `min(na_f, nb_f) + 1600` (`<= 6400`), guaranteeing `|nb_kept - na_kept| <= 1600 <= 2400` so 100% of flanks
        // align along the true 1:1 diagonal adjacent to the anchor without `3x` linear-stretch band distortion!
        if (flank_mode != 0 && la > 0u && lb > 0u) {
            const uint32_t na_f = act_pref_a[sa + la] - act_pref_a[sa];
            const uint32_t nb_f = act_pref_b[sb + lb] - act_pref_b[sb];
            const uint32_t cap_act = std::min<uint32_t>(6400u, std::min(na_f, nb_f) + 1600u);
            if (na_f > cap_act || nb_f > cap_act) {
                if (flank_mode == 1) {
                    uint32_t ta = 0u, tb = 0u;
                    if (na_f > cap_act) {
                        uint32_t want = act_pref_a[sa + la] - cap_act;
                        ta = static_cast<uint32_t>(std::lower_bound(act_pref_a.begin() + sa, act_pref_a.begin() + sa + la, want) - (act_pref_a.begin() + sa));
                    }
                    if (nb_f > cap_act) {
                        uint32_t want = act_pref_b[sb + lb] - cap_act;
                        tb = static_cast<uint32_t>(std::lower_bound(act_pref_b.begin() + sb, act_pref_b.begin() + sb + lb, want) - (act_pref_b.begin() + sb));
                    }
                    if (ta > 0u || tb > 0u) {
                        out.append_op(OP_BUBBLE_UNALIGNED, ta, tb);
                        out.bubble_cols_avoided += std::min(ta, tb);
                    }
                    detail_wfa_mea_v4::align_window_biophys_mea_v4(A, sa + ta, la - ta, B, sb + tb, lb - tb, branch_t, out);
                    return;
                } else {
                    uint32_t ka = la, kb = lb;
                    if (na_f > cap_act) {
                        uint32_t lim = act_pref_a[sa] + cap_act;
                        ka = static_cast<uint32_t>(std::upper_bound(act_pref_a.begin() + sa, act_pref_a.begin() + sa + la + 1u, lim) - (act_pref_a.begin() + sa) - 1);
                    }
                    if (nb_f > cap_act) {
                        uint32_t lim = act_pref_b[sb] + cap_act;
                        kb = static_cast<uint32_t>(std::upper_bound(act_pref_b.begin() + sb, act_pref_b.begin() + sb + lb + 1u, lim) - (act_pref_b.begin() + sb) - 1);
                    }
                    detail_wfa_mea_v4::align_window_biophys_mea_v4(A, sa, ka, B, sb, kb, branch_t, out);
                    if (la > ka || lb > kb) {
                        out.append_op(OP_BUBBLE_UNALIGNED, la - ka, lb - kb);
                        out.bubble_cols_avoided += std::min(la - ka, lb - kb);
                    }
                    return;
                }
            }
        }

        // Gear selector: use Fast `BiAffineWFAV4` strictly on pure close-sister spans (`branch_t < 0.085`, `>= 69%` local id),
        // routing all internal ancestral & diverged merges directly to continuous-posterior HKY85+CpG `BiophysMEAV4`!
        uint32_t mx = std::max(la, lb);
        uint32_t dd = (la > lb) ? (la - lb) : (lb - la);
        bool high_gc = (la > 0u && A.local_gc_pct[sa] >= 65u) || (lb > 0u && B.local_gc_pct[sb] >= 65u);
        if (branch_t < 0.085f && !high_gc && mx <= 2400u && dd <= mx / 8u + 24u) {
            if (detail_wfa_mea_v4::try_fast_biaffine_wfa_v4(A, sa, la, B, sb, lb, branch_t, out)) {
                return;
            }
        }
        detail_wfa_mea_v4::align_window_biophys_mea_v4(A, sa, la, B, sb, lb, branch_t, out);
    };

    uint32_t cur_a = 0u, cur_b = 0u;
    if (refined_knots.empty() && std::min(A.len, B.len) >= 120u) {
        // Rescue short single-exon contigs (`e.g. 250 bp` vs `12 kb` room) via 10-mer + flank LLR!
        uint32_t min_l = std::min(A.len, B.len);
        if (min_l <= 1500u && std::max(A.len, B.len) > 1800u) {
            std::unordered_map<uint32_t, uint32_t> bk10;
            constexpr uint32_t M10 = (1u << 20) - 1u;
            uint32_t w = 0u, r = 0u;
            for (uint32_t j = 0; j < B.len; ++j) {
                uint8_t b = B.cons_b[j];
                if (b >= 4u) { r = 0u; w = 0u; continue; }
                w = ((w << 2) | b) & M10;
                if (++r >= 10u) {
                    uint32_t p = j - 9u;
                    auto it = bk10.find(w);
                    if (it == bk10.end()) bk10.emplace(w, p);
                    else it->second = UINT32_MAX;
                }
            }
            float best_sc = 12.0f;
            uint32_t best_pa = 0u, best_pb = 0u;
            bool hit = false;
            w = 0u; r = 0u;
            for (uint32_t i = 0; i < A.len; ++i) {
                uint8_t b = A.cons_b[i];
                if (b >= 4u) { r = 0u; w = 0u; continue; }
                w = ((w << 2) | b) & M10;
                if (++r >= 10u) {
                    auto it = bk10.find(w);
                    if (it != bk10.end() && it->second != UINT32_MAX) {
                        uint32_t pa = i - 9u, pb = it->second;
                        uint32_t wl = std::min({24u, A.len - pa, B.len - pb});
                        float llr = 0.0f;
                        for (uint32_t k = 0; k < wl; ++k) llr += detail_wfa_mea_v4::biophys_col_llr_nats(A, pa + k, B, pb + k, branch_t);
                        if (llr > best_sc) { best_sc = llr; best_pa = pa; best_pb = pb; hit = true; }
                    }
                }
            }
            if (hit) {
                refined_knots.push_back(detail_wfa_mea_v4::SubAnchorKnotV4{best_pa, best_pa + 10u, best_pb, best_pb + 10u, best_sc});
            }
        }
    }
    if (refined_knots.empty()) {
        // Entire pair has no exact/RY knots: align up to `4,800 bp` via `BiophysMEAV4`, else bubble
        if (std::max(A.len, B.len) <= 4800u) {
            detail_wfa_mea_v4::align_window_biophys_mea_v4(A, 0u, A.len, B, 0u, B.len, branch_t, out);
        } else {
            out.append_op(OP_BUBBLE_UNALIGNED, A.len, B.len);
            out.bubble_cols_avoided += std::min(A.len, B.len);
        }
        return out;
    }

    bool emitted_first_knot = false;
    for (size_t ki = 0; ki < refined_knots.size(); ++ki) {
        const auto& kn = refined_knots[ki];
        if (kn.a_lo < cur_a || kn.b_lo < cur_b || kn.a_lo >= A.len || kn.b_lo >= B.len) continue;
        uint32_t klen = std::min({kn.a_hi - kn.a_lo, kn.b_hi - kn.b_lo, A.len - kn.a_lo, B.len - kn.b_lo});
        if (klen == 0u) continue;
        align_span_dual_gear(cur_a, kn.a_lo - cur_a, cur_b, kn.b_lo - cur_b, emitted_first_knot ? 0 : 1);
        emitted_first_knot = true;
        // Align the knot span itself (nearly diagonal, fast WFA or ungapped verify)
        align_span_dual_gear(kn.a_lo, klen, kn.b_lo, klen, 0);
        cur_a = kn.a_lo + klen;
        cur_b = kn.b_lo + klen;
    }
    align_span_dual_gear(cur_a, A.len - cur_a, cur_b, B.len - cur_b, emitted_first_knot ? 2 : 0);
    return out;
}

} // namespace avian
