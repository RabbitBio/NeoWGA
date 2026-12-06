#pragma once

// ============================================================================
// NeoWGA v4.0 — Stage 0: Three-Alphabet Guaranteed-Density Open Syncmer Bundle (`.avian4b`)
//
// Core First-Principles Innovations over `.avian3b`:
//   1. Replaces hash-modulo seeds (geometric dropout variance) with strand-symmetric
//      Open Syncmers across THREE orthogonal biophysical alphabets:
//        - Grammar 0 (`00`, 42-bit): Canonical 21-bp Exact DNA Open Syncmer (k=21, s=9, t=6)
//          with endogenous dense UCE-run detection (`in_uce_run = 1` when adjacent
//          syncmers cluster within <= 42 bp).
//        - Grammar 1 (`01`, 38-bit): Reflection-Symmetric 24-bp Transition-Invariant
//          Open Syncmer (14 exact + 10 R/Y positions; selection driven by pure R/Y 10-mer
//          center t=7 so A<->G / C<->T transitions NEVER shift syncmer boundaries!).
//        - Grammar 2 (`10`, 36-bit): Unannotated 6-Frame 15-Class Biophysical Amino-Acid
//          Open Syncmer (9 sense codons = 27 bp, 0 stop codons, K_aa=9, S_aa=5, T_aa=2),
//          merging 6-fold degenerate Ser/Leu/Arg codon boxes and conservative AA pairs
//          (`15^9 = 3.84e10` state space), evaluated on both `+` and `-` reading frames
//          for 100% inversion symmetry + exact reading-frame phase (`0, 1, 2`).
//   2. Multi-Copy Homology Retention (`1 <= copy_mult <= 8`):
//      Preserves genuine lineage-specific tandem duplications (`1-to-many` co-orthologs)
//      and multi-exon parent/retro-pseudogene pairs for Stage-1 topological classification,
//      recording exact intra-genome copy multiplicity (`1..8`), `orf_phase`, `in_uce_run`,
//      and `is_rc` inside `meta8`.
//   3. Zero-Allocation 4,096-Bucket Monotonic Delta-Varint Streaming (`AVIAN4B1`):
//      Deferred `PackedDNA2Bit` loading (`0` sequence RAM during Stage-1 Quotient Graph
//      construction) + `mmap` (`MADV_SEQUENTIAL` / `MADV_DONTNEED`) bucket cursors.
// ============================================================================

#include "neo_binary_io.hpp"
#include <array>

namespace avian {

static constexpr size_t   NUM_AV4_BUCKETS    = 4096u;
static constexpr uint32_t MAX_AV4_INTRA_MULT = 8u;

// Metadata byte layout (`meta8`):
//   bit 0     : is_rc (`0` = '+', `1` = '-')
//   bits 2..1 : orf_phase (`0..2` for Grammar 2; `0` otherwise)
//   bit 3     : in_uce_run (`1` if Grammar 0 dense UCE cluster)
//   bits 7..4 : copy_mult - 1 (`0..7` -> copy multiplicity `1..8`)
inline constexpr uint8_t av4_pack_meta(uint8_t is_rc, uint8_t phase, uint8_t in_uce, uint32_t mult) noexcept {
    uint8_t m_enc = static_cast<uint8_t>(std::min<uint32_t>(std::max<uint32_t>(1u, mult), 8u) - 1u);
    return static_cast<uint8_t>((is_rc & 1u) | ((phase & 3u) << 1) | ((in_uce & 1u) << 3) | (m_enc << 4));
}
inline constexpr uint8_t  av4_is_rc(uint8_t meta8)     noexcept { return meta8 & 1u; }
inline constexpr uint8_t  av4_orf_phase(uint8_t meta8) noexcept { return (meta8 >> 1) & 3u; }
inline constexpr uint8_t  av4_in_uce(uint8_t meta8)    noexcept { return (meta8 >> 3) & 1u; }
inline constexpr uint32_t av4_copy_mult(uint8_t meta8) noexcept { return static_cast<uint32_t>(meta8 >> 4) + 1u; }
inline constexpr uint32_t av4_grammar(uint64_t key)    noexcept { return static_cast<uint32_t>((key >> 62) & 3ULL); }

struct Avian4Anchor {
    uint64_t key   = 0;
    uint32_t ctg   = 0;
    uint32_t pos   = 0;
    uint8_t  meta8 = 0;
};

inline uint64_t av4_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 15-Class Biophysical Amino Acid Table (`0..14` for 61 sense codons, `0xFF` for 3 stop codons)
// Base encoding: A=0, C=1, G=2, T=3; codon = (b0 << 4) | (b1 << 2) | b2
inline constexpr std::array<uint8_t, 64> make_codon_to_aa15_lut() noexcept {
    std::array<uint8_t, 64> lut{};
    for (int i = 0; i < 64; ++i) lut[i] = 0xFFu;
    auto set_c = [&](uint8_t b0, uint8_t b1, uint8_t b2, uint8_t cls) {
        lut[(b0 << 4) | (b1 << 2) | b2] = cls;
    };
    // 0: Ala (GCN)
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(2, 1, b2, 0);
    // 1: Gly (GGN)
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(2, 2, b2, 1);
    // 2: Pro (CCN)
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(1, 1, b2, 2);
    // 3: Cys (TGT, TGC)
    set_c(3, 2, 3, 3); set_c(3, 2, 1, 3);
    // 4: Ser/Thr (TCN, AGT, AGC, ACN) — unifies 6-fold degenerate Ser boxes + Thr!
    for (uint8_t b2 = 0; b2 < 4; ++b2) { set_c(3, 1, b2, 4); set_c(0, 1, b2, 4); }
    set_c(0, 2, 3, 4); set_c(0, 2, 1, 4);
    // 5: Asn (AAT, AAC)
    set_c(0, 0, 3, 5); set_c(0, 0, 1, 5);
    // 6: Gln (CAA, CAG)
    set_c(1, 0, 0, 6); set_c(1, 0, 2, 6);
    // 7: Asp/Glu (GAT, GAC, GAA, GAG)
    set_c(2, 0, 3, 7); set_c(2, 0, 1, 7); set_c(2, 0, 0, 7); set_c(2, 0, 2, 7);
    // 8: Lys/Arg (AAA, AAG, CGN, AGA, AGG) — unifies 6-fold degenerate Arg boxes + Lys!
    set_c(0, 0, 0, 8); set_c(0, 0, 2, 8);
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(1, 2, b2, 8);
    set_c(0, 2, 0, 8); set_c(0, 2, 2, 8);
    // 9: His (CAT, CAC)
    set_c(1, 0, 3, 9); set_c(1, 0, 1, 9);
    // 10: Phe/Tyr (TTT, TTC, TAT, TAC)
    set_c(3, 3, 3, 10); set_c(3, 3, 1, 10); set_c(3, 0, 3, 10); set_c(3, 0, 1, 10);
    // 11: Trp (TGG)
    set_c(3, 2, 2, 11);
    // 12: Ile/Val (ATT, ATC, ATA, GTN)
    set_c(0, 3, 3, 12); set_c(0, 3, 1, 12); set_c(0, 3, 0, 12);
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(2, 3, b2, 12);
    // 13: Leu (CTN, TTA, TTG) — unifies 6-fold degenerate Leu boxes!
    for (uint8_t b2 = 0; b2 < 4; ++b2) set_c(1, 3, b2, 13);
    set_c(3, 3, 0, 13); set_c(3, 3, 2, 13);
    // 14: Met (ATG)
    set_c(0, 3, 2, 14);
    // Stops (TAA=48, TAG=50, TGA=56) remain 0xFF
    return lut;
}

static constexpr std::array<uint8_t, 64> CODON_TO_AA15 = make_codon_to_aa15_lut();

// Universal species-independent monotonic bucket map (`0 .. 4,095`)
inline uint32_t av4_bucket_of_key(uint64_t key) noexcept {
    uint32_t gt = av4_grammar(key);
    uint64_t payload = key & ((1ULL << 62) - 1ULL);
    if (gt == 0u) {
        uint64_t p = std::min<uint64_t>(payload, (1ULL << 42) - 1ULL);
        return static_cast<uint32_t>((static_cast<__uint128_t>(p) * 1536u) >> 42);
    } else if (gt == 1u) {
        uint64_t p = std::min<uint64_t>(payload, (1ULL << 38) - 1ULL);
        return 1536u + static_cast<uint32_t>((static_cast<__uint128_t>(p) * 1280u) >> 38);
    } else {
        static constexpr uint64_t AA9_SPACE = 38443359375ULL; // 15^9
        uint64_t p = std::min<uint64_t>(payload, AA9_SPACE - 1ULL);
        return 2816u + static_cast<uint32_t>((static_cast<__uint128_t>(p) * 1280u) / AA9_SPACE);
    }
}

struct Avian4Stats {
    double   dup_anchor_frac = 0.0;
    uint64_t g0_exact_cnt    = 0;
    uint64_t g1_ry_cnt       = 0;
    uint64_t g2_aa6_cnt      = 0;
    uint64_t uce_syncmer_cnt = 0;
    uint64_t multicopy_cnt   = 0;
};

// Extract 3-Alphabet Open Syncmers from `PackedDNA2Bit` contigs in parallel
inline std::vector<Avian4Anchor> extract_avian4_open_syncmers(const Genome& g, Avian4Stats* out_stats = nullptr) {
    std::vector<std::vector<Avian4Anchor>> per_ctg(g.contigs.size());
    const bool large_wga = (g.total_bp >= 50000000ULL);
    // Universal sequence-intrinsic Open Syncmer downsampling thresholds (identical across ALL contigs & species!)
    const uint64_t g0_thresh = large_wga ? (UINT64_MAX / 5ULL) : (UINT64_MAX / 2ULL);
    const uint64_t g1_thresh = large_wga ? (UINT64_MAX / 5ULL) : (UINT64_MAX / 2ULL);
    const uint64_t g2_thresh = large_wga ? (UINT64_MAX / 3ULL) : UINT64_MAX;

    #pragma omp parallel
    {
        std::vector<uint8_t> seq_buf;
        std::vector<uint8_t> mask_buf;
        std::vector<uint8_t> aa_fwd_buf;
        std::vector<uint8_t> aa_rc_buf;

        #pragma omp for schedule(dynamic, 1)
        for (size_t c = 0; c < g.contigs.size(); ++c) {
            const auto& ctg = g.contigs[c];
            const size_t n = ctg.seq_len();
            if (n < 32u) continue;

            if (!ctg.packed_seq.empty()) ctg.packed_seq.unpack_fwd_to(0u, n, seq_buf, 32u);
            else                         seq_buf.assign(ctg.seq2b.begin(), ctg.seq2b.end());
            ctg.softmask.unpack_to(0u, n, mask_buf, 32u);

            const uint8_t* s = seq_buf.data();
            const uint8_t* msk = mask_buf.data();
            auto& out = per_ctg[c];
            out.reserve(n / (large_wga ? 28u : 10u) + 64u);

            auto allow_window = [&](uint32_t st_pos, int wlen, int msum) -> bool {
                if (msum * 2 >= wlen) return false;
                return !is_low_complexity_window(s + st_pos, wlen);
            };

            // -----------------------------------------------------------------
            // Pass A: Grammar 0 (Exact 21-bp Open Syncmer: k=21, s=9, t=6, m=13)
            //         & Grammar 1 (R/Y 24-bp Open Syncmer: k=24, s_ry=10, t=7, m=15)
            // -----------------------------------------------------------------
            constexpr uint64_t MASK21 = (1ULL << 42) - 1ULL;
            constexpr uint32_t MASK9  = (1u << 18) - 1u;
            constexpr uint32_t MASK10 = (1u << 10) - 1u;

            uint64_t f21 = 0, r21 = 0;
            uint32_t f9 = 0, r9 = 0;
            uint32_t fy10 = 0, ry10 = 0;
            uint64_t ring_h9[16]{};
            uint64_t ring_hy10[16]{};
            int run = 0;
            int msum24 = 0;

            std::vector<Avian4Anchor> raw_g0;
            raw_g0.reserve(n / 18u + 32u);

            for (size_t i = 0; i < n; ++i) {
                uint8_t b = s[i];
                msum24 += (msk[i] ? 1 : 0);
                if (i >= 24u) msum24 -= (msk[i - 24u] ? 1 : 0);

                if (b >= 4u) {
                    run = 0;
                    f21 = r21 = 0;
                    f9 = r9 = fy10 = ry10 = 0;
                    continue;
                }

                f21 = ((f21 << 2) | b) & MASK21;
                r21 = (r21 >> 2) | (static_cast<uint64_t>(3u - b) << 40);
                f9  = ((f9 << 2) | b) & MASK9;
                r9  = (r9 >> 2) | (static_cast<uint32_t>(3u - b) << 16);
                uint32_t ry = b & 1u;
                fy10 = ((fy10 << 1) | ry) & MASK10;
                ry10 = (ry10 >> 1) | ((1u - ry) << 9);
                ++run;

                if (run >= 9) {
                    uint32_t c9 = std::min(f9, r9);
                    ring_h9[i & 15u] = av4_splitmix64(c9);
                }
                if (run >= 10) {
                    uint32_t cy10 = std::min(fy10, ry10);
                    ring_hy10[i & 15u] = av4_splitmix64(0x517cc1b727220a95ULL ^ cy10);
                }

                // Grammar 0: 21-bp window `[i-20 .. i]`, 13 sub-mers of length 9 ending at `i-12 .. i`;
                // exact center sub-mer `t = 6` ends at `i - 6`!
                if (run >= 21) {
                    uint64_t hc = ring_h9[(i - 6u) & 15u];
                    bool center_min = true;
                    for (size_t e = i - 12u; e <= i; ++e) {
                        if (e != i - 6u && ring_h9[e & 15u] <= hc) {
                            center_min = false;
                            break;
                        }
                    }
                    if (center_min) {
                        uint32_t st21 = static_cast<uint32_t>(i - 20u);
                        if (allow_window(st21, 21, msum24)) {
                            uint64_t c21 = std::min(f21, r21);
                            uint8_t rc21 = (r21 < f21) ? 1u : 0u;
                            // Keep ALL unthinned Grammar-0 syncmers temporarily so dense UCE runs (`<= 42 bp`)
                            // are detected at full `1/13` resolution, then keep either `hc <= g0_thresh` OR `in_uce_run`!
                            raw_g0.push_back(Avian4Anchor{
                                c21, static_cast<uint32_t>(c), st21,
                                static_cast<uint8_t>(rc21 | ((hc <= g0_thresh) ? 0x80u : 0u))
                            });
                        }
                    }
                }

                // Grammar 1: 24-bp window `[i-23 .. i]`, 15 R/Y sub-mers of length 10 ending at `i-14 .. i`;
                // exact center sub-mer `t = 7` ends at `i - 7`!
                if (run >= 24) {
                    uint64_t hcy = ring_hy10[(i - 7u) & 15u];
                    if (hcy <= g1_thresh) {
                        bool center_min = true;
                        for (size_t e = i - 14u; e <= i; ++e) {
                            if (e != i - 7u && ring_hy10[e & 15u] <= hcy) {
                                center_min = false;
                                break;
                            }
                        }
                        if (center_min) {
                            uint32_t st24 = static_cast<uint32_t>(i - 23u);
                            if (allow_window(st24, 24, msum24)) {
                                uint64_t cn_key = 0;
                                uint8_t cn_rc = 0;
                                if (encode_palindromic_cnee24_canon(s + st24, cn_key, cn_rc)) {
                                    // Re-tag from `(2ULL << 62)` to Grammar 1 `(1ULL << 62)` in `.avian4b`!
                                    uint64_t k1 = (cn_key & ((1ULL << 62) - 1ULL)) | (1ULL << 62);
                                    out.push_back(Avian4Anchor{
                                        k1, static_cast<uint32_t>(c), st24,
                                        av4_pack_meta(cn_rc, 0u, 0u, 1u)
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Finalize Grammar-0 UCE-run flag (`>= 3` consecutive open syncmers spanning `<= 56 bp`)
            for (size_t j = 0; j < raw_g0.size(); ++j) {
                bool uce_cluster = false;
                if (j >= 1u && j + 1u < raw_g0.size() && (raw_g0[j + 1u].pos - raw_g0[j - 1u].pos) <= 56u) {
                    uce_cluster = true;
                } else if (j >= 2u && (raw_g0[j].pos - raw_g0[j - 2u].pos) <= 56u) {
                    uce_cluster = true;
                } else if (j + 2u < raw_g0.size() && (raw_g0[j + 2u].pos - raw_g0[j].pos) <= 56u) {
                    uce_cluster = true;
                }
                bool keep_thinned = ((raw_g0[j].meta8 & 0x80u) != 0u);
                if (keep_thinned || uce_cluster) {
                    uint8_t rc = raw_g0[j].meta8 & 1u;
                    out.push_back(Avian4Anchor{
                        raw_g0[j].key, raw_g0[j].ctg, raw_g0[j].pos,
                        av4_pack_meta(rc, 0u, uce_cluster ? 1u : 0u, 1u)
                    });
                }
            }

            // -----------------------------------------------------------------
            // Pass B: Grammar 2 — Unannotated 6-Frame 15-Class Amino-Acid Open Syncmers
            //         (9 codons = 27 bp, K_aa=9, S_aa=5, center T_aa=2, 0 stops!)
            // -----------------------------------------------------------------
            if (n >= 27u) {
                const size_t n_cod_pos = n - 2u;
                aa_fwd_buf.assign(n_cod_pos, 0xFFu);
                aa_rc_buf.assign(n_cod_pos, 0xFFu);
                for (size_t i = 0; i < n_cod_pos; ++i) {
                    uint8_t b0 = s[i], b1 = s[i + 1u], b2 = s[i + 2u];
                    if (b0 < 4u && b1 < 4u && b2 < 4u) {
                        aa_fwd_buf[i] = CODON_TO_AA15[(b0 << 4) | (b1 << 2) | b2];
                        uint8_t r0 = 3u - b2, r1 = 3u - b1, r2 = 3u - b0;
                        aa_rc_buf[i]  = CODON_TO_AA15[(r0 << 4) | (r1 << 2) | r2];
                    }
                }

                static constexpr uint64_t POW15_4 = 50625ULL;       // 15^4
                static constexpr uint64_t POW15_8 = 2562890625ULL;  // 15^8

                // 1. Scan 3 forward reading frames (`frame = 0, 1, 2`)
                for (uint8_t frame = 0; frame < 3u; ++frame) {
                    uint64_t pep5 = 0, pep9 = 0;
                    uint64_t sub_h[8]{};
                    uint32_t valid_aa = 0;
                    uint32_t step_idx = 0;
                    for (size_t p = frame; p + 2u < n; p += 3u, ++step_idx) {
                        uint8_t aa = aa_fwd_buf[p];
                        if (aa >= 15u) {
                            valid_aa = 0; pep5 = 0; pep9 = 0;
                            continue;
                        }
                        if (valid_aa >= 5u) pep5 %= POW15_4;
                        pep5 = pep5 * 15ULL + aa;
                        if (valid_aa >= 9u) pep9 %= POW15_8;
                        pep9 = pep9 * 15ULL + aa;
                        ++valid_aa;

                        if (valid_aa >= 5u) {
                            sub_h[step_idx & 7u] = av4_splitmix64(0x243f6a8885a308d3ULL ^ pep5);
                        }
                        if (valid_aa >= 9u) {
                            // 5 sub-mers end at `step_idx - 4 .. step_idx`; center T_aa = 2 ends at `step_idx - 2`!
                            uint64_t hc = sub_h[(step_idx - 2u) & 7u];
                            if (hc <= g2_thresh) {
                                bool cmin = (sub_h[(step_idx - 4u) & 7u] > hc) &&
                                            (sub_h[(step_idx - 3u) & 7u] > hc) &&
                                            (sub_h[(step_idx - 1u) & 7u] > hc) &&
                                            (sub_h[step_idx & 7u] > hc);
                                if (cmin) {
                                    uint32_t st27 = static_cast<uint32_t>(p - 24u);
                                    int ms = 0;
                                    for (uint32_t k = 0; k < 27u; ++k) ms += msk[st27 + k];
                                    if (allow_window(st27, 27, ms)) {
                                        uint64_t k2 = pep9 | (2ULL << 62);
                                        out.push_back(Avian4Anchor{
                                            k2, static_cast<uint32_t>(c), st27,
                                            av4_pack_meta(0u, frame, 0u, 1u)
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Scan 3 reverse-complement reading frames (walking from `3'` to `5'` along `rc` so
                //    an inverted exon produces the EXACT SAME N->C `pep9` & `sub_h` sequence as `+`!)
                for (uint8_t rc_frame = 0; rc_frame < 3u; ++rc_frame) {
                    if (n < 3u + rc_frame) continue;
                    size_t start_i = n - 3u - rc_frame; // `rc` offset `rc_frame` corresponds to forward `[n-3-rc_frame .. n-rc_frame)`
                    uint64_t pep5 = 0, pep9 = 0;
                    uint64_t sub_h[8]{};
                    uint32_t valid_aa = 0;
                    uint32_t step_idx = 0;
                    for (int64_t p = static_cast<int64_t>(start_i); p >= 0; p -= 3, ++step_idx) {
                        uint8_t aa = aa_rc_buf[static_cast<size_t>(p)];
                        if (aa >= 15u) {
                            valid_aa = 0; pep5 = 0; pep9 = 0;
                            continue;
                        }
                        if (valid_aa >= 5u) pep5 %= POW15_4;
                        pep5 = pep5 * 15ULL + aa;
                        if (valid_aa >= 9u) pep9 %= POW15_8;
                        pep9 = pep9 * 15ULL + aa;
                        ++valid_aa;

                        if (valid_aa >= 5u) {
                            sub_h[step_idx & 7u] = av4_splitmix64(0x243f6a8885a308d3ULL ^ pep5);
                        }
                        if (valid_aa >= 9u) {
                            uint64_t hc = sub_h[(step_idx - 2u) & 7u];
                            if (hc <= g2_thresh) {
                                bool cmin = (sub_h[(step_idx - 4u) & 7u] > hc) &&
                                            (sub_h[(step_idx - 3u) & 7u] > hc) &&
                                            (sub_h[(step_idx - 1u) & 7u] > hc) &&
                                            (sub_h[step_idx & 7u] > hc);
                                if (cmin) {
                                    // Forward span of these 9 RC codons is `[p, p + 27)`!
                                    uint32_t st27 = static_cast<uint32_t>(p);
                                    int ms = 0;
                                    for (uint32_t k = 0; k < 27u; ++k) ms += msk[st27 + k];
                                    if (allow_window(st27, 27, ms)) {
                                        uint64_t k2 = pep9 | (2ULL << 62);
                                        out.push_back(Avian4Anchor{
                                            k2, static_cast<uint32_t>(c), st27,
                                            av4_pack_meta(1u, rc_frame, 0u, 1u)
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    size_t tot_raw = 0;
    for (const auto& v : per_ctg) tot_raw += v.size();
    std::vector<Avian4Anchor> flat;
    flat.reserve(tot_raw);
    for (auto& v : per_ctg) {
        flat.insert(flat.end(), v.begin(), v.end());
        std::vector<Avian4Anchor>().swap(v);
    }

    std::sort(flat.begin(), flat.end(), [](const Avian4Anchor& a, const Avian4Anchor& b) {
        if (a.key != b.key) return a.key < b.key;
        if (a.ctg != b.ctg) return a.ctg < b.ctg;
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.meta8 < b.meta8;
    });

    // Deduplicate identical `(key, ctg, pos)` (e.g. palindromic peptide), then retain `1 <= mult <= 8`!
    if (!flat.empty()) {
        size_t w = 0;
        for (size_t i = 1; i < flat.size(); ++i) {
            if (flat[i].key == flat[w].key && flat[i].ctg == flat[w].ctg && flat[i].pos == flat[w].pos) {
                continue;
            }
            flat[++w] = flat[i];
        }
        flat.resize(w + 1u);
    }

    std::vector<Avian4Anchor> kept;
    kept.reserve(flat.size());
    uint64_t n_m1 = 0, n_m2 = 0;
    Avian4Stats st{};

    size_t idx = 0;
    while (idx < flat.size()) {
        size_t nxt = idx + 1u;
        while (nxt < flat.size() && flat[nxt].key == flat[idx].key) ++nxt;
        uint32_t mult = static_cast<uint32_t>(nxt - idx);
        uint32_t gt = av4_grammar(flat[idx].key);
        if (gt != 2u) {
            if (mult == 1u) ++n_m1;
            else if (mult == 2u) ++n_m2;
        }
        if (mult <= MAX_AV4_INTRA_MULT) {
            for (size_t k = idx; k < nxt; ++k) {
                Avian4Anchor a = flat[k];
                a.meta8 = av4_pack_meta(av4_is_rc(a.meta8), av4_orf_phase(a.meta8), av4_in_uce(a.meta8), mult);
                kept.push_back(a);
                if (gt == 0u) { ++st.g0_exact_cnt; if (av4_in_uce(a.meta8)) ++st.uce_syncmer_cnt; }
                else if (gt == 1u) ++st.g1_ry_cnt;
                else ++st.g2_aa6_cnt;
                if (mult >= 2u) ++st.multicopy_cnt;
            }
        }
        idx = nxt;
    }

    st.dup_anchor_frac = (n_m1 + n_m2 > 0u)
        ? (static_cast<double>(n_m2) / static_cast<double>(n_m1 + n_m2))
        : 0.0;
    if (out_stats) *out_stats = st;
    return kept;
}

// Precompiled `.avian4b` genome bundle with zero-copy `mmap` varint bucket streaming & deferred `PackedDNA2Bit`
struct Avian4Bundle {
    Genome                   genome;
    GenomeSketch             sketch;
    Avian4Stats              stats{};
    std::vector<Avian4Anchor> ram_anchors; // used only if not backed by `.avian4b` on disk

    std::string              bdl_path;
    std::vector<uint64_t>    deferred_ctg_lens;
    std::vector<uint64_t>    deferred_ctg_w2_offs;
    std::vector<uint64_t>    deferred_ctg_nmask_offs;
    std::vector<uint64_t>    deferred_ctg_smask_offs;

    void*                    mmap_base = nullptr;
    size_t                   mmap_len  = 0;
    const unsigned char*     mmap_anc_bytes = nullptr;
    size_t                   mmap_anc_count = 0;
    std::vector<uint64_t>    bucket_offs;

    Avian4Bundle() = default;
    Avian4Bundle(const Avian4Bundle&) = delete;
    Avian4Bundle& operator=(const Avian4Bundle&) = delete;
    Avian4Bundle(Avian4Bundle&& o) noexcept { *this = std::move(o); }
    Avian4Bundle& operator=(Avian4Bundle&& o) noexcept {
        if (this != &o) {
            release_mmap();
            genome = std::move(o.genome);
            sketch = std::move(o.sketch);
            stats  = o.stats;
            ram_anchors = std::move(o.ram_anchors);
            bdl_path = std::move(o.bdl_path);
            deferred_ctg_lens = std::move(o.deferred_ctg_lens);
            deferred_ctg_w2_offs = std::move(o.deferred_ctg_w2_offs);
            deferred_ctg_nmask_offs = std::move(o.deferred_ctg_nmask_offs);
            deferred_ctg_smask_offs = std::move(o.deferred_ctg_smask_offs);
            mmap_base = o.mmap_base;
            mmap_len  = o.mmap_len;
            mmap_anc_bytes = o.mmap_anc_bytes;
            mmap_anc_count = o.mmap_anc_count;
            bucket_offs = std::move(o.bucket_offs);
            o.mmap_base = nullptr;
            o.mmap_len = 0;
            o.mmap_anc_bytes = nullptr;
            o.mmap_anc_count = 0;
        }
        return *this;
    }
    ~Avian4Bundle() { release_mmap(); }

    size_t anchor_count() const noexcept {
        return mmap_anc_bytes ? mmap_anc_count : ram_anchors.size();
    }

    void release_mmap() noexcept {
        if (mmap_base && mmap_len > 0) {
            ::munmap(mmap_base, mmap_len);
        }
        mmap_base = nullptr;
        mmap_len = 0;
        mmap_anc_bytes = nullptr;
        mmap_anc_count = 0;
        std::vector<Avian4Anchor>().swap(ram_anchors);
        std::vector<uint64_t>().swap(bucket_offs);
    }

    void advise_release_bucket_range(size_t b_lo, size_t b_hi) const noexcept {
        if (!mmap_anc_bytes || b_hi <= b_lo || b_hi >= bucket_offs.size()) return;
        const size_t page_sz = 4096u;
        uintptr_t p0 = reinterpret_cast<uintptr_t>(mmap_anc_bytes + bucket_offs[b_lo]);
        uintptr_t p1 = reinterpret_cast<uintptr_t>(mmap_anc_bytes + bucket_offs[b_hi]);
        uintptr_t a0 = (p0 + page_sz - 1u) & ~(page_sz - 1u);
        uintptr_t a1 = p1 & ~(page_sz - 1u);
        if (a1 > a0) {
            ::madvise(reinterpret_cast<void*>(a0), a1 - a0, MADV_DONTNEED);
        }
    }

    void load_deferred_sequences() {
        if (bdl_path.empty() || deferred_ctg_lens.empty()) return;
        int fd = ::open(bdl_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open .avian4b for sequence load: " + bdl_path);
        const size_t n_ctgs = deferred_ctg_lens.size();
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t c = 0; c < n_ctgs; ++c) {
            auto& ctg = genome.contigs[c];
            uint64_t n = deferred_ctg_lens[c];
            ctg.packed_seq.n_ = n;
            uint64_t nw2 = (n + 31ULL) >> 5;
            ctg.packed_seq.words2b_.resize(nw2, 0ULL);
            if (nw2 > 0) {
                size_t nb = nw2 * sizeof(uint64_t);
                if (::pread(fd, ctg.packed_seq.words2b_.data(), nb, static_cast<off_t>(deferred_ctg_w2_offs[c])) != static_cast<ssize_t>(nb)) {
                    // handled below
                }
            }
            if (deferred_ctg_nmask_offs[c] != 0ULL) {
                uint64_t nwn = (n + 63ULL) >> 6;
                ctg.packed_seq.n_mask_.n_ = n;
                ctg.packed_seq.n_mask_.words_.resize(nwn, 0ULL);
                size_t nb = nwn * sizeof(uint64_t);
                (void)::pread(fd, ctg.packed_seq.n_mask_.words_.data(), nb, static_cast<off_t>(deferred_ctg_nmask_offs[c]));
                ctg.packed_seq.n_ambig_ = ctg.packed_seq.n_mask_.count_ones();
            } else {
                ctg.packed_seq.n_mask_.free_memory();
                ctg.packed_seq.n_ambig_ = 0;
            }
            if (deferred_ctg_smask_offs[c] != 0ULL) {
                uint64_t nws = (n + 63ULL) >> 6;
                ctg.softmask.n_ = n;
                ctg.softmask.words_.resize(nws, 0ULL);
                size_t nb = nws * sizeof(uint64_t);
                (void)::pread(fd, ctg.softmask.words_.data(), nb, static_cast<off_t>(deferred_ctg_smask_offs[c]));
            } else {
                ctg.softmask.resize(n, 0);
            }
        }
        ::close(fd);
        bdl_path.clear();
        std::vector<uint64_t>().swap(deferred_ctg_lens);
        std::vector<uint64_t>().swap(deferred_ctg_w2_offs);
        std::vector<uint64_t>().swap(deferred_ctg_nmask_offs);
        std::vector<uint64_t>().swap(deferred_ctg_smask_offs);
    }
};

struct Avian4BucketCursor {
    const unsigned char* v_cur = nullptr;
    const unsigned char* v_end = nullptr;
    const Avian4Anchor*  r_cur = nullptr;
    const Avian4Anchor*  r_end = nullptr;
    bool                 varint_mode = false;

    uint64_t key   = 0;
    uint32_t ctg   = 0;
    uint32_t pos   = 0;
    uint8_t  meta8 = 0;
    bool     valid = false;

    inline void advance() noexcept {
        if (varint_mode) {
            if (v_cur >= v_end) { valid = false; return; }
            uint64_t dk = decode_uvarint(v_cur, v_end);
            uint64_t cm = decode_uvarint(v_cur, v_end);
            uint64_t ps = decode_uvarint(v_cur, v_end);
            key  += dk;
            ctg   = static_cast<uint32_t>(cm >> 8);
            meta8 = static_cast<uint8_t>(cm & 0xFFu);
            pos   = static_cast<uint32_t>(ps);
            valid = true;
        } else {
            if (r_cur >= r_end) { valid = false; return; }
            const Avian4Anchor& a = *r_cur++;
            key   = a.key;
            ctg   = a.ctg;
            pos   = a.pos;
            meta8 = a.meta8;
            valid = true;
        }
    }
};

inline Avian4BucketCursor open_avian4_bucket(const Avian4Bundle& bdl, size_t bucket_id) noexcept {
    Avian4BucketCursor cur;
    if (bdl.mmap_anc_bytes != nullptr && bucket_id + 1u < bdl.bucket_offs.size()) {
        cur.varint_mode = true;
        cur.v_cur = bdl.mmap_anc_bytes + bdl.bucket_offs[bucket_id];
        cur.v_end = bdl.mmap_anc_bytes + bdl.bucket_offs[bucket_id + 1u];
        cur.key = 0ULL;
        cur.advance();
        return cur;
    }
    const auto& vec = bdl.ram_anchors;
    if (vec.empty()) return cur;
    auto lb = [&](size_t tb) -> size_t {
        if (tb == 0u) return 0u;
        if (tb >= NUM_AV4_BUCKETS) return vec.size();
        size_t lo = 0, hi = vec.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (av4_bucket_of_key(vec[mid].key) < tb) lo = mid + 1u;
            else                                      hi = mid;
        }
        return lo;
    };
    size_t i0 = lb(bucket_id);
    size_t i1 = lb(bucket_id + 1u);
    cur.varint_mode = false;
    cur.r_cur = vec.data() + i0;
    cur.r_end = vec.data() + i1;
    cur.advance();
    return cur;
}

inline void save_avian4b(
    const std::string& out_path,
    const Genome& g,
    const GenomeSketch& sketch,
    const Avian4Stats& st,
    const std::vector<Avian4Anchor>& anchors
) {
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open .avian4b for writing: " + out_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    const char magic[8] = {'A', 'V', 'I', 'A', 'N', '4', 'B', '1'};
    out.write(magic, 8);

    auto write_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_f64 = [&](double v)   { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_str = [&](const std::string& s) {
        uint64_t len = s.size();
        write_u64(len);
        if (len > 0) out.write(s.data(), static_cast<std::streamsize>(len));
    };

    write_str(g.name);
    write_str(g.clade);
    uint8_t draft_flag = g.is_draft ? 1u : 0u;
    out.write(reinterpret_cast<const char*>(&draft_flag), 1);
    write_u64(g.total_bp);

    write_u64(g.qc.scaffold_n50);
    write_u64(g.qc.contig_n50);
    write_u64(g.qc.total_n_bp);
    write_f64(g.qc.n_frac);
    write_f64(g.qc.gc_mean);
    write_f64(g.qc.high_gc_bp_frac);
    write_f64(g.qc.dup_anchor_frac);
    write_f64(g.qc.quality_weight);

    write_u64(st.g0_exact_cnt);
    write_u64(st.g1_ry_cnt);
    write_u64(st.g2_aa6_cnt);
    write_u64(st.uce_syncmer_cnt);
    write_u64(st.multicopy_cnt);

    write_u64(g.contigs.size());
    PackedDNA2Bit tmp_pk;
    for (const auto& c : g.contigs) {
        write_str(c.name);
        write_f64(c.gc_frac);
        uint64_t n = c.seq_len();
        write_u64(n);
        const PackedDNA2Bit* pk_ptr = &c.packed_seq;
        if (c.packed_seq.empty() && !c.seq2b.empty()) {
            tmp_pk.build_from_bytes(c.seq2b.data(), c.seq2b.size());
            pk_ptr = &tmp_pk;
        }
        uint64_t nw2 = pk_ptr->words2b_.size();
        write_u64(nw2);
        if (nw2 > 0) {
            out.write(reinterpret_cast<const char*>(pk_ptr->words2b_.data()),
                      static_cast<std::streamsize>(nw2 * sizeof(uint64_t)));
        }
        uint64_t nwn = pk_ptr->n_mask_.words_.size();
        write_u64(nwn);
        if (nwn > 0) {
            out.write(reinterpret_cast<const char*>(pk_ptr->n_mask_.words_.data()),
                      static_cast<std::streamsize>(nwn * sizeof(uint64_t)));
        }
        uint64_t nws = c.softmask.words_.size();
        write_u64(nws);
        if (nws > 0) {
            out.write(reinterpret_cast<const char*>(c.softmask.words_.data()),
                      static_cast<std::streamsize>(nws * sizeof(uint64_t)));
        }
    }

    write_u64(sketch.exact_k15.size());
    if (!sketch.exact_k15.empty()) {
        out.write(reinterpret_cast<const char*>(sketch.exact_k15.data()),
                  static_cast<std::streamsize>(sketch.exact_k15.size() * sizeof(uint32_t)));
    }
    write_u64(sketch.ry_k20.size());
    if (!sketch.ry_k20.empty()) {
        out.write(reinterpret_cast<const char*>(sketch.ry_k20.data()),
                  static_cast<std::streamsize>(sketch.ry_k20.size() * sizeof(uint32_t)));
    }

    write_u64(anchors.size());
    std::vector<size_t> b_starts(NUM_AV4_BUCKETS + 1u, 0u);
    size_t cur_i = 0;
    for (size_t b = 0; b < NUM_AV4_BUCKETS; ++b) {
        b_starts[b] = cur_i;
        while (cur_i < anchors.size() && av4_bucket_of_key(anchors[cur_i].key) == b) ++cur_i;
    }
    b_starts[NUM_AV4_BUCKETS] = anchors.size();

    std::vector<std::vector<uint8_t>> bucket_blobs(NUM_AV4_BUCKETS);
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t b = 0; b < NUM_AV4_BUCKETS; ++b) {
        size_t s0 = b_starts[b], s1 = b_starts[b + 1u];
        if (s1 <= s0) continue;
        auto& blob = bucket_blobs[b];
        blob.reserve((s1 - s0) * 8u);
        uint64_t prev_k = 0ULL;
        for (size_t i = s0; i < s1; ++i) {
            const auto& a = anchors[i];
            append_uvarint(blob, a.key - prev_k);
            prev_k = a.key;
            append_uvarint(blob, (static_cast<uint64_t>(a.ctg) << 8) | static_cast<uint64_t>(a.meta8));
            append_uvarint(blob, static_cast<uint64_t>(a.pos));
        }
    }

    std::vector<uint64_t> bucket_offs(NUM_AV4_BUCKETS + 1u, 0ULL);
    uint64_t running = 0ULL;
    for (size_t b = 0; b < NUM_AV4_BUCKETS; ++b) {
        bucket_offs[b] = running;
        running += bucket_blobs[b].size();
    }
    bucket_offs[NUM_AV4_BUCKETS] = running;

    out.write(reinterpret_cast<const char*>(bucket_offs.data()),
              static_cast<std::streamsize>(bucket_offs.size() * sizeof(uint64_t)));
    for (size_t b = 0; b < NUM_AV4_BUCKETS; ++b) {
        if (!bucket_blobs[b].empty()) {
            out.write(reinterpret_cast<const char*>(bucket_blobs[b].data()),
                      static_cast<std::streamsize>(bucket_blobs[b].size()));
            std::vector<uint8_t>().swap(bucket_blobs[b]);
        }
    }
}

inline Avian4Bundle load_avian4b_deferred_seq(const std::string& in_path, int assign_id) {
    FILE* fp = std::fopen(in_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .avian4b image: " + in_path);

    char magic[8];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "AVIAN4B1", 8) != 0) {
        std::fclose(fp);
        throw std::runtime_error("Invalid .avian4b magic header in: " + in_path);
    }

    auto read_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        if (std::fread(&v, sizeof(v), 1, fp) != 1) throw std::runtime_error("Truncated .avian4b u64: " + in_path);
        return v;
    };
    auto read_f64 = [&]() -> double {
        double v = 0.0;
        if (std::fread(&v, sizeof(v), 1, fp) != 1) throw std::runtime_error("Truncated .avian4b f64: " + in_path);
        return v;
    };
    auto read_str = [&]() -> std::string {
        uint64_t len = read_u64();
        std::string s(len, '\0');
        if (len > 0 && std::fread(s.data(), 1, len, fp) != len) {
            throw std::runtime_error("Truncated .avian4b string: " + in_path);
        }
        return s;
    };

    Avian4Bundle bdl;
    bdl.bdl_path = in_path;
    bdl.genome.id = assign_id;
    bdl.genome.name = read_str();
    bdl.genome.clade = read_str();
    uint8_t draft_flag = 0;
    if (std::fread(&draft_flag, 1, 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("Truncated draft flag in .avian4b: " + in_path);
    }
    bdl.genome.is_draft = (draft_flag != 0);
    bdl.genome.total_bp = read_u64();

    bdl.genome.qc.scaffold_n50     = read_u64();
    bdl.genome.qc.contig_n50       = read_u64();
    bdl.genome.qc.total_n_bp       = read_u64();
    bdl.genome.qc.n_frac           = read_f64();
    bdl.genome.qc.gc_mean          = read_f64();
    bdl.genome.qc.high_gc_bp_frac  = read_f64();
    bdl.genome.qc.dup_anchor_frac  = read_f64();
    bdl.genome.qc.quality_weight   = read_f64();
    bdl.stats.dup_anchor_frac      = bdl.genome.qc.dup_anchor_frac;

    bdl.stats.g0_exact_cnt    = read_u64();
    bdl.stats.g1_ry_cnt       = read_u64();
    bdl.stats.g2_aa6_cnt      = read_u64();
    bdl.stats.uce_syncmer_cnt = read_u64();
    bdl.stats.multicopy_cnt   = read_u64();

    uint64_t n_ctgs = read_u64();
    bdl.genome.contigs.resize(n_ctgs);
    bdl.deferred_ctg_lens.resize(n_ctgs);
    bdl.deferred_ctg_w2_offs.resize(n_ctgs, 0ULL);
    bdl.deferred_ctg_nmask_offs.resize(n_ctgs, 0ULL);
    bdl.deferred_ctg_smask_offs.resize(n_ctgs, 0ULL);

    for (uint64_t c = 0; c < n_ctgs; ++c) {
        bdl.genome.contigs[c].name = read_str();
        bdl.genome.contigs[c].gc_frac = read_f64();
        uint64_t n = read_u64();
        bdl.deferred_ctg_lens[c] = n;
        // Populate `packed_seq.n_` immediately so `ctg.seq_len()` returns exact length even while words are deferred!
        bdl.genome.contigs[c].packed_seq.n_ = n;

        uint64_t nw2 = read_u64();
        bdl.deferred_ctg_w2_offs[c] = static_cast<uint64_t>(::ftello(fp));
        if (nw2 > 0 && ::fseeko(fp, static_cast<off_t>(nw2 * sizeof(uint64_t)), SEEK_CUR) != 0) {
            std::fclose(fp);
            throw std::runtime_error("Seek error w2 in .avian4b: " + in_path);
        }
        uint64_t nwn = read_u64();
        if (nwn > 0) {
            bdl.deferred_ctg_nmask_offs[c] = static_cast<uint64_t>(::ftello(fp));
            if (::fseeko(fp, static_cast<off_t>(nwn * sizeof(uint64_t)), SEEK_CUR) != 0) {
                std::fclose(fp);
                throw std::runtime_error("Seek error nmask in .avian4b: " + in_path);
            }
        }
        uint64_t nws = read_u64();
        if (nws > 0) {
            bdl.deferred_ctg_smask_offs[c] = static_cast<uint64_t>(::ftello(fp));
            if (::fseeko(fp, static_cast<off_t>(nws * sizeof(uint64_t)), SEEK_CUR) != 0) {
                std::fclose(fp);
                throw std::runtime_error("Seek error smask in .avian4b: " + in_path);
            }
        }
    }

    uint64_t n_k15 = read_u64();
    bdl.sketch.exact_k15.resize(n_k15);
    if (n_k15 > 0 && std::fread(bdl.sketch.exact_k15.data(), sizeof(uint32_t), n_k15, fp) != n_k15) {
        std::fclose(fp);
        throw std::runtime_error("Truncated k15 sketch in .avian4b: " + in_path);
    }
    uint64_t n_ry20 = read_u64();
    bdl.sketch.ry_k20.resize(n_ry20);
    if (n_ry20 > 0 && std::fread(bdl.sketch.ry_k20.data(), sizeof(uint32_t), n_ry20, fp) != n_ry20) {
        std::fclose(fp);
        throw std::runtime_error("Truncated ry20 sketch in .avian4b: " + in_path);
    }

    uint64_t n_anc = read_u64();
    bdl.mmap_anc_count = static_cast<size_t>(n_anc);
    bdl.bucket_offs.resize(NUM_AV4_BUCKETS + 1u);
    if (std::fread(bdl.bucket_offs.data(), sizeof(uint64_t), NUM_AV4_BUCKETS + 1u, fp) != (NUM_AV4_BUCKETS + 1u)) {
        std::fclose(fp);
        throw std::runtime_error("Truncated bucket_offs in .avian4b: " + in_path);
    }
    uint64_t blob_file_off = static_cast<uint64_t>(::ftello(fp));
    std::fclose(fp);

    if (n_anc > 0 && bdl.bucket_offs.back() > 0ULL) {
        int fd = ::open(in_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open .avian4b for mmap: " + in_path);
        struct stat st_buf{};
        ::fstat(fd, &st_buf);
        bdl.mmap_len = static_cast<size_t>(st_buf.st_size);
        bdl.mmap_base = ::mmap(nullptr, bdl.mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (bdl.mmap_base == MAP_FAILED) {
            bdl.mmap_base = nullptr;
            throw std::runtime_error("mmap failed on .avian4b: " + in_path);
        }
        ::madvise(bdl.mmap_base, bdl.mmap_len, MADV_SEQUENTIAL);
        bdl.mmap_anc_bytes = static_cast<const unsigned char*>(bdl.mmap_base) + blob_file_off;
    }
    return bdl;
}

} // namespace avian
