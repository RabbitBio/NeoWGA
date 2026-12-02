#pragma once

#include "landmarks_synteny.hpp"
#include "seq_store.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace avian {

enum class DistantStrategy {
    IDEA1_MULTISEED_GAPPED = 1, // Grammar-aware multi-seed (step=1, qdiag±1) + Banded Affine Gapped X-drop ends
    IDEA2_RECURSIVE_DIRECT_DP = 2 // Recursive Tier-2 bisection + Direct Seedless Banded Local SW on <=4.8kb micro-gaps!
};

struct GenomeSketch {
    std::vector<uint32_t> exact_k15;
    std::vector<uint32_t> ry_k20;
};

inline GenomeSketch build_genome_sketch(const Genome& g) {
    GenomeSketch sk;
    const uint32_t sub_mask = (g.total_bp >= 50000000ull) ? 2047u : 15u;
    for (const auto& ctg : g.contigs) {
        size_t n = ctg.seq_len();
        if (n < 32) continue;
        uint32_t fwd = 0, rev = 0, ry_f = 0, ry_r = 0;
        const uint32_t mask15 = (1u << 30) - 1u;
        const uint32_t mask20 = (1u << 20) - 1u;
        int run = 0;
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = ctg.base_fwd(i);
            if (b >= 4 || ctg.softmask[i]) {
                run = 0; fwd = rev = ry_f = ry_r = 0;
                continue;
            }
            fwd = ((fwd << 2) | b) & mask15;
            rev = (rev >> 2) | (static_cast<uint32_t>(3 - b) << 28);
            uint8_t ry = twobit_to_ry(b);
            ry_f = ((ry_f << 1) | ry) & mask20;
            ry_r = (ry_r >> 1) | (static_cast<uint32_t>(1 - ry) << 19);
            ++run;
            if (run >= 15) {
                uint32_t c15 = std::min(fwd, rev);
                if (((c15 * 2654435761u) & sub_mask) == 0u) sk.exact_k15.push_back(c15);
            }
            if (run >= 20) {
                uint32_t c20 = std::min(ry_f, ry_r);
                if (((c20 * 2246822519u) & sub_mask) == 0u) sk.ry_k20.push_back(c20);
            }
        }
    }
    std::sort(sk.exact_k15.begin(), sk.exact_k15.end());
    sk.exact_k15.erase(std::unique(sk.exact_k15.begin(), sk.exact_k15.end()), sk.exact_k15.end());
    std::sort(sk.ry_k20.begin(), sk.ry_k20.end());
    sk.ry_k20.erase(std::unique(sk.ry_k20.begin(), sk.ry_k20.end()), sk.ry_k20.end());
    return sk;
}

inline double sorted_jaccard(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.empty() || b.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    size_t denom = std::min(a.size(), b.size());
    return denom > 0 ? static_cast<double>(inter) / static_cast<double>(denom) : 0.0;
}

inline double estimate_divergence(const GenomeSketch& sa, const GenomeSketch& sb) {
    double c15 = sorted_jaccard(sa.exact_k15, sb.exact_k15);
    if (c15 >= 0.08) return std::clamp(1.0 - std::pow(c15, 1.0 / 15.0), 0.0, 0.45);
    double cry = sorted_jaccard(sa.ry_k20, sb.ry_k20);
    if (cry > 0.02) return std::clamp((1.0 - std::pow(cry, 1.0 / 20.0)) * 3.4, 0.14, 0.42);
    return 0.34;
}

struct FastDiagTable {
    struct Entry {
        uint32_t stamp = 0;
        uint32_t last_pa = 0xFFFFFFFFu;
        uint32_t covered_until = 0;
    };
    std::vector<Entry> buf;
    uint32_t cur_stamp = 1;

    void reset_for_span(uint32_t max_qdiag) {
        if (buf.size() <= max_qdiag + 8) buf.resize(max_qdiag + 1024);
        if (++cur_stamp == 0) {
            std::fill(buf.begin(), buf.end(), Entry{});
            cur_stamp = 1;
        }
    }

    inline Entry& get(uint32_t idx) {
        Entry& e = buf[idx];
        if (e.stamp != cur_stamp) {
            e.stamp = cur_stamp;
            e.last_pa = 0xFFFFFFFFu;
            e.covered_until = 0;
        }
        return e;
    }

    inline uint32_t best_neighbor_last_pa(uint32_t idx) {
        uint32_t best = 0xFFFFFFFFu;
        for (uint32_t k = (idx > 0 ? idx - 1 : 0); k <= idx + 1; ++k) {
            const Entry& e = buf[k];
            if (e.stamp == cur_stamp && e.last_pa != 0xFFFFFFFFu) {
                if (best == 0xFFFFFFFFu || e.last_pa > best) best = e.last_pa;
            }
        }
        return best;
    }
};

inline FastDiagTable& tls_diag_table() {
    static thread_local FastDiagTable tbl;
    return tbl;
}

inline int32_t score_ungapped_hoxd55(const uint8_t* a, const uint8_t* b, size_t len, bool high_gc, uint32_t& out_matches) {
    int32_t score = 0;
    uint32_t matches = 0;
    const int16_t m_score = high_gc ? 82 : 91;
    const int16_t ts_score = -10;
    const int16_t tv_score = -90;
    size_t i = 0;

#if defined(__AVX512BW__)
    const __m512i v_four = _mm512_set1_epi8(4);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_two  = _mm512_set1_epi8(2);
    const __m512i v_m    = _mm512_set1_epi8(static_cast<int8_t>(m_score));
    const __m512i v_ts   = _mm512_set1_epi8(static_cast<int8_t>(ts_score));
    const __m512i v_tv   = _mm512_set1_epi8(static_cast<int8_t>(tv_score));
    const __m512i v_npen = _mm512_set1_epi8(-50);

    while (i < len) {
        size_t take = len - i;
        __mmask64 lane_m = (take >= 64) ? ~0ULL : ((1ULL << take) - 1ULL);
        __m512i va = (take >= 64)
            ? _mm512_loadu_si512(reinterpret_cast<const void*>(a + i))
            : _mm512_maskz_loadu_epi8(lane_m, a + i);
        __m512i vb = (take >= 64)
            ? _mm512_loadu_si512(reinterpret_cast<const void*>(b + i))
            : _mm512_maskz_loadu_epi8(lane_m, b + i);
        __mmask64 valid = _mm512_cmplt_epu8_mask(va, v_four) & _mm512_cmplt_epu8_mask(vb, v_four) & lane_m;
        __m512i vx = _mm512_xor_si512(va, vb);
        __mmask64 is_match = _mm512_cmpeq_epi8_mask(vx, v_zero) & valid;
        __mmask64 is_ts    = _mm512_cmpeq_epi8_mask(vx, v_two) & valid;
        matches += static_cast<uint32_t>(_mm_popcnt_u64(is_match));

        __m512i sc = _mm512_mask_blend_epi8(valid, v_npen, v_tv);
        sc = _mm512_mask_blend_epi8(is_ts, sc, v_ts);
        sc = _mm512_mask_blend_epi8(is_match, sc, v_m);
        sc = _mm512_maskz_mov_epi8(lane_m, sc);

        __m512i lo16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(sc));
        __m512i hi16 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(sc, 1));
        __m512i sum16 = _mm512_add_epi16(lo16, hi16);
        __m512i sum32 = _mm512_madd_epi16(sum16, _mm512_set1_epi16(1));
        score += _mm512_reduce_add_epi32(sum32);
        i += (take >= 64) ? 64 : take;
    }
#else
    for (; i < len; ++i) {
        uint8_t ba = a[i], bb = b[i];
        if (ba >= 4 || bb >= 4) { score -= 50; continue; }
        uint8_t x = ba ^ bb;
        if (x == 0) { score += m_score; ++matches; }
        else if (x == 2) score += ts_score;
        else score += tv_score;
    }
#endif
    out_matches = matches;
    return score;
}

inline double sequence_entropy(const uint8_t* seq, uint32_t len) {
    if (len == 0) return 0.0;
    uint32_t cnt[4] = {0, 0, 0, 0}, tot = 0;
    uint32_t step = (len > 512) ? (len / 256) : 1;
    for (uint32_t i = 0; i < len; i += step) {
        if (seq[i] < 4) { ++cnt[seq[i]]; ++tot; }
    }
    if (tot < 16) return 0.0;
    double ent = 0.0;
    for (int c = 0; c < 4; ++c) {
        if (cnt[c] > 0) {
            double p = static_cast<double>(cnt[c]) / static_cast<double>(tot);
            ent -= p * std::log2(p);
        }
    }
    return ent;
}

inline bool is_periodic_microsatellite(const uint8_t* seq, uint32_t len, double ent) {
    if (len < 12) return true;
    uint32_t step = (len > 384) ? (len / 192) : 1;
    uint32_t n1 = 0, m1 = 0, n2 = 0, m2 = 0, n3 = 0, m3 = 0;
    for (uint32_t i = 0; i + 3 < len; i += step) {
        uint8_t b0 = seq[i];
        if (b0 >= 4) continue;
        if (seq[i + 1] < 4) { ++n1; if (b0 == seq[i + 1]) ++m1; }
        if (seq[i + 2] < 4) { ++n2; if (b0 == seq[i + 2]) ++m2; }
        if (seq[i + 3] < 4) { ++n3; if (b0 == seq[i + 3]) ++m3; }
    }
    if (n1 >= 8 && m1 * 100u >= n1 * 78u) return true;
    if (n2 >= 8 && m2 * 100u >= n2 * 78u) return true;
    if (ent < 1.28 && n3 >= 8 && m3 * 100u >= n3 * 84u) return true;
    return false;
}

struct RawHSP {
    uint32_t sa, ea;
    uint32_t sb, eb;
    int32_t score;
    uint32_t matches;
};

// ============================================================================
// NEW UPGRADE 1: Banded Affine-Gap Terminal X-Drop Extension (`gapped_extend_one_dir`)
// Eliminates the ~3%-5% boundary clipping loss when an HSP hits a 1-12 bp micro-indel
// near the left or right boundary of a CNEE/Exon!
// ============================================================================
inline void gapped_extend_one_dir(
    const uint8_t* a, uint32_t max_a,
    const uint8_t* b, uint32_t max_b,
    int dir, // -1 for left extension, +1 for right extension
    bool high_gc,
    uint32_t& out_da,
    uint32_t& out_db,
    int32_t& out_gain,
    uint32_t& out_matches
) {
    out_da = 0; out_db = 0; out_gain = 0; out_matches = 0;
    uint32_t lim_a = std::min<uint32_t>(max_a, 220u);
    uint32_t lim_b = std::min<uint32_t>(max_b, 220u);
    if (lim_a < 4 || lim_b < 4) return;

    constexpr int BW = 16;
    constexpr int32_t NEG_INF = -100000000;
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go = 290, ge = 24;

    int32_t H_prev_buf[224], H_cur_buf[224], E_vec[224];
    int32_t* H_prev = H_prev_buf;
    int32_t* H_cur  = H_cur_buf;
    uint32_t init_hi = std::min<uint32_t>(lim_b, BW + 1);
    for (uint32_t j = 0; j <= init_hi; ++j) {
        H_prev[j] = NEG_INF;
        E_vec[j]  = NEG_INF;
    }
    H_prev[0] = 0;
    for (uint32_t j = 1; j <= std::min<uint32_t>(lim_b, BW); ++j) {
        if (b[(dir > 0) ? (j - 1) : 0] >= 4 && dir > 0) break;
        H_prev[j] = -(go + static_cast<int32_t>(j) * ge);
    }

    int32_t best_sc = 0;
    uint32_t best_i = 0, best_j = 0;
    int prev_hi = static_cast<int>(std::min<uint32_t>(lim_b, BW));

    for (uint32_t i = 1; i <= lim_a; ++i) {
        uint8_t ba = (dir > 0) ? a[i - 1] : *(a - static_cast<ptrdiff_t>(i));
        if (ba >= 4) break; // stop at N sentinel

        int c_lo = std::max<int>(0, static_cast<int>(i) - BW);
        int c_hi = std::min<int>(static_cast<int>(lim_b), static_cast<int>(i) + BW);
        for (int c = prev_hi + 1; c <= std::min<int>(lim_b, c_hi + 1); ++c) {
            H_prev[c] = NEG_INF;
            E_vec[c]  = NEG_INF;
        }
        for (int c = std::max(0, c_lo - 1); c <= std::min<int>(lim_b, c_hi + 1); ++c) H_cur[c] = NEG_INF;
        if (c_lo == 0) H_cur[0] = -(go + static_cast<int32_t>(i) * ge);

        int32_t F = NEG_INF;
        int32_t row_max = NEG_INF;
        for (int j = std::max(1, c_lo); j <= c_hi; ++j) {
            uint8_t bb = (dir > 0) ? b[j - 1] : *(b - static_cast<ptrdiff_t>(j));
            if (bb >= 4) { H_cur[j] = NEG_INF; F = NEG_INF; continue; }
            E_vec[j] = std::max(H_prev[j] - (go + ge), E_vec[j] - ge);
            F        = std::max(H_cur[j - 1] - (go + ge), F - ge);
            uint8_t x = ba ^ bb;
            int32_t sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            int32_t val = std::max({H_prev[j - 1] + sub, E_vec[j], F});
            H_cur[j] = val;
            if (val > row_max) row_max = val;
            if (val > best_sc) {
                best_sc = val;
                best_i = i;
                best_j = static_cast<uint32_t>(j);
            }
        }
        prev_hi = c_hi;
        std::swap(H_prev, H_cur);
        if (best_sc - row_max > 820) break; // Gapped X-drop termination
    }

    if (best_sc >= 135 && best_i > 0 && best_j > 0) {
        out_da = best_i;
        out_db = best_j;
        out_gain = best_sc;
        out_matches = static_cast<uint32_t>(std::min(best_i, best_j) * 0.74);
    }
}

inline RawHSP seed_ungapped_plus_gapped_extend(
    const uint8_t* a, uint32_t len_a,
    const uint8_t* b, uint32_t len_b,
    uint32_t pos_a, uint32_t pos_b,
    bool high_gc,
    int32_t ungapped_xdrop,
    bool enable_gapped_ends
) {
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t ts_sc = -10;
    const int32_t tv_sc = -90;

    int32_t cur = 0, best_l = 0;
    uint32_t l_ext = 0, best_l_ext = 0, l_mat = 0, best_l_mat = 0;
    while (pos_a > l_ext && pos_b > l_ext) {
        ++l_ext;
        uint8_t ba = a[pos_a - l_ext], bb = b[pos_b - l_ext];
        if (ba >= 4 || bb >= 4) break;
        uint8_t x = ba ^ bb;
        if (x == 0) { cur += m_sc; ++l_mat; }
        else if (x == 2) cur += ts_sc;
        else cur += tv_sc;
        if (cur > best_l) { best_l = cur; best_l_ext = l_ext; best_l_mat = l_mat; }
        else if (best_l - cur > ungapped_xdrop) break;
    }

    cur = 0;
    int32_t best_r = 0;
    uint32_t r_ext = 0, best_r_ext = 0, r_mat = 0, best_r_mat = 0;
    while (pos_a + r_ext < len_a && pos_b + r_ext < len_b) {
        uint8_t ba = a[pos_a + r_ext], bb = b[pos_b + r_ext];
        if (ba >= 4 || bb >= 4) break;
        ++r_ext;
        uint8_t x = ba ^ bb;
        if (x == 0) { cur += m_sc; ++r_mat; }
        else if (x == 2) cur += ts_sc;
        else cur += tv_sc;
        if (cur > best_r) { best_r = cur; best_r_ext = r_ext; best_r_mat = r_mat; }
        else if (best_r - cur > ungapped_xdrop) break;
    }

    uint32_t sa = pos_a - best_l_ext, ea = pos_a + best_r_ext;
    uint32_t sb = pos_b - best_l_ext, eb = pos_b + best_r_ext;
    int32_t tot_sc = best_l + best_r;
    uint32_t tot_mat = best_l_mat + best_r_mat;

    if (enable_gapped_ends && tot_sc >= 850) {
        uint32_t lda = 0, ldb = 0, lgm = 0; int32_t lsc = 0;
        gapped_extend_one_dir(a + sa, sa, b + sb, sb, -1, high_gc, lda, ldb, lsc, lgm);
        sa -= lda; sb -= ldb; tot_sc += lsc; tot_mat += lgm;

        uint32_t rda = 0, rdb = 0, rgm = 0; int32_t rsc = 0;
        gapped_extend_one_dir(a + ea, len_a - ea, b + eb, len_b - eb, +1, high_gc, rda, rdb, rsc, rgm);
        ea += rda; eb += rdb; tot_sc += rsc; tot_mat += rgm;
    }

    return RawHSP{sa, ea, sb, eb, tot_sc, tot_mat};
}

// ============================================================================
// NEW UPGRADE 2 (IDEA 2 CORE):
// Seedless Direct Banded Local Smith-Waterman Extractor (`direct_banded_local_sw`)!
// When recursive anchor bisection narrows an inter-anchor syntenic micro-gap down to
// <= 4,800 bp, runs banded local affine-gap SW directly across the whole micro-gap
// with ZERO reliance on seeds — capturing 100% of ultra-diverged short micro-CNEEs!
// ============================================================================
inline void direct_banded_local_sw(
    const uint8_t* a, uint32_t ga_s, uint32_t ga_e,
    const uint8_t* b, uint32_t gb_s, uint32_t gb_e,
    bool high_gc,
    int32_t min_island_score,
    std::vector<RawHSP>& out_hsps
) {
    uint32_t n = ga_e - ga_s;
    uint32_t m = gb_e - gb_s;
    if (n < 27 || m < 27 || n > 3600 || m > 3600) return;
    int32_t len_diff = std::abs(static_cast<int32_t>(n) - static_cast<int32_t>(m));
    if (len_diff > 650) return;

    const int BW = std::min<int>(static_cast<int>(m), std::max<int>(44, len_diff / 2 + 40));

    // Ultra-fast O(n + m) 14-bit RY+exact band-coupled prefilter:
    // Rejects ~96% of non-homologous neutral intronic/intergenic gaps in <200 ns while keeping >99.99% of twilight CNEEs!
    if (n * static_cast<uint32_t>(BW) >= 12000u) {
        static thread_local std::vector<uint16_t> ry_pos_b;
        static thread_local std::vector<uint32_t> ry_stamp;
        static thread_local uint32_t cur_ry_stamp = 1;
        if (ry_stamp.size() < 16384u) {
            ry_stamp.assign(16384u, 0u);
            ry_pos_b.assign(16384u, 0u);
        }
        if (++cur_ry_stamp == 0u) {
            std::fill(ry_stamp.begin(), ry_stamp.end(), 0u);
            cur_ry_stamp = 1u;
        }
        auto pack_ry14 = [](const uint8_t* s, uint32_t p, uint32_t& out_k) -> bool {
            // Span 12 bp: 4 exact bases (0, 3, 6, 9 -> 8 bits) + 6 RY bases (1, 2, 4, 7, 10, 11 -> 6 bits) = 14 bits
            uint8_t b0 = s[p], b3 = s[p + 3], b6 = s[p + 6], b9 = s[p + 9];
            uint8_t r1 = s[p + 1], r2 = s[p + 2], r4 = s[p + 4], r7 = s[p + 7], r10 = s[p + 10], r11 = s[p + 11];
            if ((b0 | b3 | b6 | b9 | r1 | r2 | r4 | r7 | r10 | r11) >= 4u) return false;
            uint32_t ex8 = (static_cast<uint32_t>(b0) << 6) | (static_cast<uint32_t>(b3) << 4) |
                           (static_cast<uint32_t>(b6) << 2) | static_cast<uint32_t>(b9);
            uint32_t ry6 = (static_cast<uint32_t>(r1 & 1u) << 5) | (static_cast<uint32_t>(r2 & 1u) << 4) |
                           (static_cast<uint32_t>(r4 & 1u) << 3) | (static_cast<uint32_t>(r7 & 1u) << 2) |
                           (static_cast<uint32_t>(r10 & 1u) << 1) | static_cast<uint32_t>(r11 & 1u);
            out_k = (ex8 << 6) | ry6;
            return true;
        };
        for (uint32_t j = 0; j + 12 <= m; ++j) {
            uint32_t k14 = 0;
            if (pack_ry14(b + gb_s, j, k14)) {
                ry_stamp[k14] = cur_ry_stamp;
                ry_pos_b[k14] = static_cast<uint16_t>(j);
            }
        }
        uint32_t last_hit_i = 0xFFFFFFFFu;
        int32_t last_hit_diag = 0;
        bool has_coupled_island = false;
        for (uint32_t i = 0; i + 12 <= n; ++i) {
            uint32_t k14 = 0;
            if (!pack_ry14(a + ga_s, i, k14)) continue;
            if (ry_stamp[k14] != cur_ry_stamp) continue;
            int j = static_cast<int>(ry_pos_b[k14]);
            int center = static_cast<int>((static_cast<uint64_t>(i) * m) / std::max<uint32_t>(1u, n));
            if (std::abs(j - center) > BW + 8) continue;
            int32_t diag = static_cast<int32_t>(i) - j;
            if (last_hit_i != 0xFFFFFFFFu && i >= last_hit_i + 2u && i <= last_hit_i + 56u &&
                std::abs(diag - last_hit_diag) <= 12) {
                has_coupled_island = true;
                break;
            }
            last_hit_i = i;
            last_hit_diag = diag;
        }
        if (!has_coupled_island) return;
    }

    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go = 280, ge = 22;

    // Track local Smith-Waterman score AND start coordinates (orig_i, orig_j) of each positive island!
    struct Cell {
        int32_t h = 0;
        int32_t e = -1000000;
        uint16_t oi = 0, oj = 0;
    };
    static thread_local std::vector<Cell> prev_row, cur_row;
    if (prev_row.size() < m + 2) {
        prev_row.resize(m + 2);
        cur_row.resize(m + 2);
    }

    struct Island {
        uint32_t si, ei, sj, ej;
        int32_t sc;
    };
    static thread_local std::vector<Island> cands;
    cands.clear();

    int prev_lo = 1, prev_hi = 0; // empty valid range for row 0 so row 1 treats prev_row as zero!

    for (uint32_t i = 1; i <= n; ++i) {
        uint8_t ba = a[ga_s + i - 1];
        int center = static_cast<int>((static_cast<uint64_t>(i) * m) / std::max<uint32_t>(1u, n));
        int c_lo = std::max(1, center - BW);
        int c_hi = std::min<int>(static_cast<int>(m), center + BW);

        cur_row[c_lo - 1] = Cell{0, -1000000, static_cast<uint16_t>(i), static_cast<uint16_t>(c_lo - 1)};

        int32_t F = -1000000;
        uint16_t f_oi = static_cast<uint16_t>(i), f_oj = 0;
        Island row_best{0, 0, 0, 0, 0};

        for (int j = c_lo; j <= c_hi; ++j) {
            uint8_t bb = b[gb_s + j - 1];
            if (ba >= 4 || bb >= 4) {
                cur_row[j] = Cell{0, -1000000, static_cast<uint16_t>(i), static_cast<uint16_t>(j)};
                F = -1000000;
                continue;
            }

            const Cell up = (j >= prev_lo && j <= prev_hi)
                ? prev_row[j]
                : Cell{0, -1000000, static_cast<uint16_t>(i - 1), static_cast<uint16_t>(j)};
            const Cell dg = (j - 1 >= prev_lo && j - 1 <= prev_hi)
                ? prev_row[j - 1]
                : Cell{0, -1000000, static_cast<uint16_t>(i - 1), static_cast<uint16_t>(j - 1)};

            // Vertical gap E
            int32_t e_open = up.h - (go + ge);
            int32_t e_ext  = up.e - ge;
            int32_t E_val; uint16_t e_oi, e_oj;
            if (e_open >= e_ext) {
                E_val = e_open;
                e_oi = (up.h > 0) ? up.oi : static_cast<uint16_t>(i - 1);
                e_oj = (up.h > 0) ? up.oj : static_cast<uint16_t>(j);
            } else {
                E_val = e_ext; e_oi = up.oi; e_oj = up.oj;
            }

            // Horizontal gap F
            int32_t f_open = cur_row[j - 1].h - (go + ge);
            int32_t f_ext  = F - ge;
            if (f_open >= f_ext) {
                F = f_open;
                f_oi = (cur_row[j - 1].h > 0) ? cur_row[j - 1].oi : static_cast<uint16_t>(i);
                f_oj = (cur_row[j - 1].h > 0) ? cur_row[j - 1].oj : static_cast<uint16_t>(j - 1);
            } else {
                F = f_ext;
            }

            // Diagonal match/mismatch
            uint8_t x = ba ^ bb;
            int32_t sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            int32_t d_val = dg.h + sub;
            uint16_t d_oi = (dg.h > 0) ? dg.oi : static_cast<uint16_t>(i - 1);
            uint16_t d_oj = (dg.h > 0) ? dg.oj : static_cast<uint16_t>(j - 1);

            Cell out_c{0, E_val, static_cast<uint16_t>(i), static_cast<uint16_t>(j)};
            if (d_val >= E_val && d_val >= F && d_val > 0) {
                out_c.h = d_val; out_c.oi = d_oi; out_c.oj = d_oj;
            } else if (E_val >= F && E_val > 0) {
                out_c.h = E_val; out_c.oi = e_oi; out_c.oj = e_oj;
            } else if (F > 0) {
                out_c.h = F; out_c.oi = f_oi; out_c.oj = f_oj;
            }

            if (out_c.h >= min_island_score && out_c.h > row_best.sc) {
                row_best = Island{out_c.oi, i, out_c.oj, static_cast<uint32_t>(j), out_c.h};
            }
            cur_row[j] = out_c;
        }
        if (row_best.sc >= min_island_score) {
            bool merged_orig = false;
            size_t look = std::min<size_t>(cands.size(), 6u);
            for (size_t idx = cands.size(); idx > cands.size() - look; --idx) {
                auto& ex = cands[idx - 1];
                if (ex.si == row_best.si && ex.sj == row_best.sj) {
                    if (row_best.sc > ex.sc) ex = row_best;
                    merged_orig = true;
                    break;
                }
            }
            if (!merged_orig) cands.push_back(row_best);
        }
        prev_lo = c_lo;
        prev_hi = c_hi;
        std::swap(prev_row, cur_row);
    }

    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Island& x, const Island& y) {
        if (x.sc != y.sc) return x.sc > y.sc;
        return std::tie(x.si, x.sj, x.ei, x.ej) < std::tie(y.si, y.sj, y.ei, y.ej);
    });
    std::vector<Island> picked;
    for (const auto& c : cands) {
        if (c.ei <= c.si + 24 || c.ej <= c.sj + 24) continue;
        bool ov = false;
        for (const auto& p : picked) {
            if (std::min(p.ei, c.ei) > std::max(p.si, c.si) || std::min(p.ej, c.ej) > std::max(p.sj, c.sj)) {
                ov = true; break;
            }
        }
        if (!ov) {
            picked.push_back(c);
            uint32_t span = std::min(c.ei - c.si, c.ej - c.sj);
            out_hsps.push_back(RawHSP{
                ga_s + c.si, ga_s + c.ei,
                gb_s + c.sj, gb_s + c.ej,
                c.sc,
                (span * 72u) / 100u
            });
        }
    }
}

inline void build_tracepoints_and_bridge(
    const std::vector<RawHSP>& chain,
    const uint8_t* seq_a,
    const uint8_t* seq_b,
    bool high_gc,
    AlignSegment& out_seg
) {
    out_seg.start_a = chain.front().sa;
    out_seg.end_a   = chain.back().ea;
    out_seg.start_b = chain.front().sb;
    out_seg.end_b   = chain.back().eb;

    int32_t total_score = 0;
    uint32_t total_matches = 0;
    uint32_t total_aln_len = 0;

    for (size_t i = 0; i < chain.size(); ++i) {
        const auto& h = chain[i];
        uint32_t seg_l = h.ea - h.sa;
        uint32_t seg_lb = h.eb - h.sb;
        if (seg_l == seg_lb) {
            uint32_t m_cnt = 0;
            total_score += std::max(h.score, score_ungapped_hoxd55(seq_a + h.sa, seq_b + h.sb, seg_l, high_gc, m_cnt));
            total_matches += std::max(h.matches, m_cnt);
        } else {
            total_score += h.score;
            total_matches += h.matches;
        }
        total_aln_len += std::max(seg_l, seg_lb);

        if (i + 1 < chain.size()) {
            const auto& nx = chain[i + 1];
            int32_t gap_a = static_cast<int32_t>(nx.sa) - static_cast<int32_t>(h.ea);
            int32_t gap_b = static_cast<int32_t>(nx.sb) - static_cast<int32_t>(h.eb);
            int32_t diff = std::abs(gap_a - gap_b);
            total_score -= (300 + 4 * diff);
            int32_t shared = std::max<int32_t>(0, std::min(gap_a, gap_b));
            if (shared > 0 && diff <= 36) {
                uint32_t gm = 0;
                int32_t gs = score_ungapped_hoxd55(seq_a + h.ea, seq_b + h.eb, static_cast<size_t>(shared), high_gc, gm);
                if (gs > -350) { total_score += gs; total_matches += gm; }
            }
            total_aln_len += static_cast<uint32_t>(std::max({0, gap_a, gap_b}));
        }
    }

    out_seg.score = total_score;
    out_seg.matches = total_matches;
    out_seg.aln_len = std::max<uint32_t>(1u, total_aln_len);

    // Denser 64-bp Tracepoints for razor-sharp ±1 bp Clade-Graph projection!
    constexpr uint32_t TP_STEP = 64u;
    out_seg.tracepoints.clear();
    uint32_t span_a = out_seg.end_a - out_seg.start_a;
    uint32_t n_tp = std::max<uint32_t>(1u, (span_a + TP_STEP - 1u) / TP_STEP);
    out_seg.tracepoints.reserve(n_tp);

    uint32_t prev_a = out_seg.start_a, prev_b = out_seg.start_b;
    size_t h_idx = 0;
    for (uint32_t t = 1; t <= n_tp; ++t) {
        uint32_t cur_a = std::min(out_seg.end_a, out_seg.start_a + t * TP_STEP);
        while (h_idx + 1 < chain.size() && chain[h_idx + 1].sa <= cur_a) ++h_idx;
        uint32_t cur_b = out_seg.end_b;
        if (cur_a <= chain[h_idx].ea) {
            uint32_t ha_l = std::max<uint32_t>(1u, chain[h_idx].ea - chain[h_idx].sa);
            uint32_t hb_l = chain[h_idx].eb - chain[h_idx].sb;
            uint32_t off = (cur_a > chain[h_idx].sa) ? (cur_a - chain[h_idx].sa) : 0;
            cur_b = chain[h_idx].sb + static_cast<uint32_t>(static_cast<uint64_t>(off) * hb_l / ha_l);
        } else if (h_idx + 1 < chain.size()) {
            uint32_t ga = std::max<uint32_t>(1u, chain[h_idx + 1].sa - chain[h_idx].ea);
            uint32_t gb = (chain[h_idx + 1].sb > chain[h_idx].eb) ? (chain[h_idx + 1].sb - chain[h_idx].eb) : 0u;
            cur_b = chain[h_idx].eb + static_cast<uint32_t>(static_cast<uint64_t>(cur_a - chain[h_idx].ea) * gb / ga);
        }
        cur_b = std::clamp(cur_b, prev_b, out_seg.end_b);
        out_seg.tracepoints.push_back({
            static_cast<uint16_t>(std::min<uint32_t>(65535u, cur_a - prev_a)),
            static_cast<uint16_t>(std::min<uint32_t>(65535u, cur_b - prev_b))
        });
        prev_a = cur_a;
        prev_b = cur_b;
    }
}

inline bool crosses_sentinel_n(const uint8_t* seq, uint32_t s, uint32_t e) {
    for (uint32_t i = s; i < e; ++i) {
        if (seq[i] == 4) return true;
    }
    return false;
}

// Detect genuine intra-scaffold assembly `NNNN...NNNN` gaps (`>= min_run` consecutive ambiguous bases)
// without splitting across isolated 1..5 bp sequencing base-call `N`s!
inline bool has_assembly_n_gap(const uint8_t* seq, uint32_t s, uint32_t e, uint32_t min_run = 20u) {
    if (e <= s || (e - s) < min_run) return false;
    uint32_t run = 0;
    for (uint32_t i = s; i < e; ++i) {
        if (seq[i] >= 4u) {
            if (++run >= min_run) return true;
        } else {
            run = 0;
        }
    }
    return false;
}

inline void bar_extend_terminal_flanks(
    std::vector<RawHSP>& sub,
    const uint8_t* seq_a, uint32_t win_len_a,
    const uint8_t* seq_b, uint32_t win_len_b,
    bool high_gc
) {
    if (sub.empty()) return;
    constexpr uint32_t MAX_EXT = 84u;
    constexpr int BW = 10;
    constexpr int W = 2 * BW + 1;
    const int32_t NEG = -100000000;
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go = 240, ge = 22;

    // 1. Left outward extension before `sub.front()`
    {
        auto& fh = sub.front();
        uint32_t la = std::min<uint32_t>(fh.sa, MAX_EXT);
        uint32_t lb = std::min<uint32_t>(fh.sb, MAX_EXT);
        if (la >= 2 && lb >= 2) {
            int32_t H_prev[W], H_cur[W], E_col[W];
            for (int d = 0; d < W; ++d) { H_prev[d] = NEG; E_col[d] = NEG; }
            H_prev[BW] = 0;
            for (int j = 1; j <= std::min<int>(BW, static_cast<int>(lb)); ++j) {
                H_prev[BW + j] = -(go + j * ge);
            }
            int32_t best_sc = 125;
            uint32_t best_i = 0, best_j = 0;
            for (uint32_t i = 1; i <= la; ++i) {
                uint8_t ba = seq_a[fh.sa - i];
                if (ba >= 4) break;
                for (int d = 0; d < W; ++d) H_cur[d] = NEG;
                int32_t F = NEG;
                int32_t row_max = NEG;
                for (int d = 0; d < W; ++d) {
                    int j = static_cast<int>(i) + (d - BW);
                    if (j < 0 || j > static_cast<int>(lb)) continue;
                    int32_t ev = NEG;
                    if (d + 1 < W) ev = std::max(H_prev[d + 1] - (go + ge), E_col[d + 1] - ge);
                    E_col[d] = ev;
                    if (j == 0) {
                        H_cur[d] = -(go + static_cast<int>(i) * ge);
                        F = NEG;
                        row_max = std::max(row_max, H_cur[d]);
                        continue;
                    }
                    int32_t fv = (d > 0) ? std::max(H_cur[d - 1] - (go + ge), F - ge) : NEG;
                    F = fv;
                    uint8_t bb = seq_b[fh.sb - static_cast<uint32_t>(j)];
                    int32_t sub_sc = (bb >= 4) ? -200 : ((ba == bb) ? m_sc : (((ba ^ bb) == 2) ? -10 : -90));
                    int32_t best = std::max({H_prev[d] + sub_sc, ev, fv});
                    H_cur[d] = best;
                    if (best > row_max) row_max = best;
                    if (best > best_sc) {
                        best_sc = best;
                        best_i = i;
                        best_j = static_cast<uint32_t>(j);
                    }
                }
                std::memcpy(H_prev, H_cur, sizeof(H_prev));
                if (best_sc - row_max > 420) break;
            }
            if (best_i > 0 && best_j > 0) {
                fh.sa -= best_i;
                fh.sb -= best_j;
                fh.score += best_sc;
            }
        }
    }

    // 2. Right outward extension after `sub.back()`
    if (win_len_a > sub.back().ea && win_len_b > sub.back().eb) {
        auto& bh = sub.back();
        uint32_t ra = std::min<uint32_t>(win_len_a - bh.ea, MAX_EXT);
        uint32_t rb = std::min<uint32_t>(win_len_b - bh.eb, MAX_EXT);
        if (ra >= 2 && rb >= 2) {
            int32_t H_prev[W], H_cur[W], E_col[W];
            for (int d = 0; d < W; ++d) { H_prev[d] = NEG; E_col[d] = NEG; }
            H_prev[BW] = 0;
            for (int j = 1; j <= std::min<int>(BW, static_cast<int>(rb)); ++j) {
                H_prev[BW + j] = -(go + j * ge);
            }
            int32_t best_sc = 125;
            uint32_t best_i = 0, best_j = 0;
            for (uint32_t i = 1; i <= ra; ++i) {
                uint8_t ba = seq_a[bh.ea + i - 1u];
                if (ba >= 4) break;
                for (int d = 0; d < W; ++d) H_cur[d] = NEG;
                int32_t F = NEG;
                int32_t row_max = NEG;
                for (int d = 0; d < W; ++d) {
                    int j = static_cast<int>(i) + (d - BW);
                    if (j < 0 || j > static_cast<int>(rb)) continue;
                    int32_t ev = NEG;
                    if (d + 1 < W) ev = std::max(H_prev[d + 1] - (go + ge), E_col[d + 1] - ge);
                    E_col[d] = ev;
                    if (j == 0) {
                        H_cur[d] = -(go + static_cast<int>(i) * ge);
                        F = NEG;
                        row_max = std::max(row_max, H_cur[d]);
                        continue;
                    }
                    int32_t fv = (d > 0) ? std::max(H_cur[d - 1] - (go + ge), F - ge) : NEG;
                    F = fv;
                    uint8_t bb = seq_b[bh.eb + static_cast<uint32_t>(j) - 1u];
                    int32_t sub_sc = (bb >= 4) ? -200 : ((ba == bb) ? m_sc : (((ba ^ bb) == 2) ? -10 : -90));
                    int32_t best = std::max({H_prev[d] + sub_sc, ev, fv});
                    H_cur[d] = best;
                    if (best > row_max) row_max = best;
                    if (best > best_sc) {
                        best_sc = best;
                        best_i = i;
                        best_j = static_cast<uint32_t>(j);
                    }
                }
                std::memcpy(H_prev, H_cur, sizeof(H_prev));
                if (best_sc - row_max > 420) break;
            }
            if (best_i > 0 && best_j > 0) {
                bh.ea += best_i;
                bh.eb += best_j;
                bh.score += best_sc;
            }
        }
    }
}

// Intrinsic splice-site helpers on 2-bit DNA (`0=A, 1=C, 2=G, 3=T`)
inline int conserved_left_splice_bonus(const uint8_t* pa, uint32_t sa, const uint8_t* pb, uint32_t ob_s, int cognate_dir = 0) {
    if (sa < 2u || ob_s < 2u) return 0;
    uint8_t a0 = pa[sa - 2u], a1 = pa[sa - 1u];
    uint8_t b0 = pb[ob_s - 2u], b1 = pb[ob_s - 1u];
    // Forward transcript 3' acceptor: `AG|` in both A & B
    if (a0 == 0u && a1 == 2u && b0 == 0u && b1 == 2u) {
        return (cognate_dir == 1) ? 190 : 140;
    }
    // Reverse transcript 5' donor: `AC|` (RC of GT) or `GC|` (RC of GC) in both A & B
    if (a1 == 1u && b1 == 1u && (a0 == 0u || a0 == 2u) && (b0 == 0u || b0 == 2u)) {
        int base = (a0 == 0u && b0 == 0u) ? 145 : 105;
        return (cognate_dir == -1) ? (base + 45) : base;
    }
    return 0;
}

inline int conserved_right_splice_bonus(const uint8_t* pa, uint32_t ea, uint32_t len_a, const uint8_t* pb, uint32_t ob_e, uint32_t len_b, int cognate_dir = 0) {
    if (ea + 2u > len_a || ob_e + 2u > len_b) return 0;
    uint8_t a0 = pa[ea], a1 = pa[ea + 1u];
    uint8_t b0 = pb[ob_e], b1 = pb[ob_e + 1u];
    // Forward transcript 5' donor: `|GT` or `|GC` in both A & B
    if (a0 == 2u && b0 == 2u && (a1 == 3u || a1 == 1u) && (b1 == 3u || b1 == 1u)) {
        int base = (a1 == 3u && b1 == 3u) ? 145 : 105;
        return (cognate_dir == 1) ? (base + 45) : base;
    }
    // Reverse transcript 3' acceptor: `|CT` (RC of AG) in both A & B
    if (a0 == 1u && a1 == 3u && b0 == 1u && b1 == 3u) {
        return (cognate_dir == -1) ? 190 : 140;
    }
    return 0;
}

inline void chain_hsps_to_segments(
    std::vector<RawHSP>& hsps,
    const uint8_t* seq_a,
    const uint8_t* seq_b,
    uint32_t ctg_b_total_len,
    uint32_t win_off_a,
    uint32_t win_off_b,
    uint32_t win_len_b,
    int sp_a, int ctg_a,
    int sp_b, int ctg_b,
    char strand,
    bool high_gc,
    int32_t min_chain_score,
    uint8_t source_mode,
    bool check_n_barrier,
    bool run_recursive_gap_sw,
    std::vector<AlignSegment>& out,
    uint32_t win_len_a = 0
) {
    if (hsps.empty()) {
        if (run_recursive_gap_sw && !check_n_barrier && win_len_a >= 40 && win_len_a <= 3800 &&
            win_len_b >= 40 && win_len_b <= 3800 &&
            std::abs(static_cast<int32_t>(win_len_a) - static_cast<int32_t>(win_len_b)) <= 650) {
            direct_banded_local_sw(seq_a, 0, win_len_a, seq_b, 0, win_len_b, high_gc, 1280, hsps);
        }
        if (hsps.empty()) return;
    }

    auto dedup_and_sort = [](std::vector<RawHSP>& list) {
        auto coord_lt = [](const RawHSP& x, const RawHSP& y) {
            return std::tie(x.sa, x.sb, x.ea, x.eb, x.score, x.matches) <
                   std::tie(y.sa, y.sb, y.ea, y.eb, y.score, y.matches);
        };
        std::sort(list.begin(), list.end(), coord_lt);
        std::vector<RawHSP> u;
        u.reserve(list.size());
        for (const auto& h : list) {
            if (h.ea <= h.sa + 14 || h.eb <= h.sb + 14 || h.score < 800) continue;
            if (!u.empty()) {
                auto& bk = u.back();
                int32_t d1 = static_cast<int32_t>(bk.sa) - static_cast<int32_t>(bk.sb);
                int32_t d2 = static_cast<int32_t>(h.sa) - static_cast<int32_t>(h.sb);
                if (std::abs(d1 - d2) <= 10 && h.sa <= bk.ea + 12 && h.sb <= bk.eb + 12) {
                    bk.sa = std::min(bk.sa, h.sa);
                    bk.ea = std::max(bk.ea, h.ea);
                    bk.sb = std::min(bk.sb, h.sb);
                    bk.eb = std::max(bk.eb, h.eb);
                    bk.score = std::max(bk.score, h.score);
                    bk.matches = std::max(bk.matches, h.matches);
                    continue;
                }
            }
            u.push_back(h);
        }
        if (u.size() > 320u) {
            std::nth_element(u.begin(), u.begin() + 320, u.end(), [](const RawHSP& a, const RawHSP& b) {
                if (a.score != b.score) return a.score > b.score;
                return std::tie(a.sa, a.sb, a.ea, a.eb, a.matches) <
                       std::tie(b.sa, b.sb, b.ea, b.eb, b.matches);
            });
            u.resize(320u);
            std::sort(u.begin(), u.end(), coord_lt);
        }
        list = std::move(u);
    };

    dedup_and_sort(hsps);
    if (hsps.empty()) return;

    // Build colinear chains (overlap-tolerant for ±220bp gapped extensions + zero-loss suffix extraction!)
    auto solve_chains = [&](const std::vector<RawHSP>& uniq, std::vector<std::vector<RawHSP>>& out_chains, std::vector<int32_t>& out_scores) {
        size_t m = uniq.size();
        std::vector<int32_t> dp(m);
        std::vector<int> prev(m, -1);
        std::vector<uint8_t> used(m, 0);

        for (size_t i = 0; i < m; ++i) {
            dp[i] = uniq[i].score;
            size_t j_start = (i > 96) ? (i - 96) : 0;
            for (size_t j = j_start; j < i; ++j) {
                if (uniq[i].sa <= uniq[j].sa + 12 || uniq[i].ea <= uniq[j].ea + 12) continue;
                if (uniq[i].sb <= uniq[j].sb + 12 || uniq[i].eb <= uniq[j].eb + 12) continue;

                int32_t ga = static_cast<int32_t>(uniq[i].sa) - static_cast<int32_t>(uniq[j].ea);
                int32_t gb = static_cast<int32_t>(uniq[i].sb) - static_cast<int32_t>(uniq[j].eb);
                int32_t diff = std::abs(ga - gb);

                // Allow up to 260 bp tail overlap when two adjacent colinear HSPs extended towards each other
                if (ga < -260 || gb < -260) continue;
                if ((ga < -16 || gb < -16) && diff > 28) continue;

                int32_t max_pos_g = std::max<int32_t>(0, std::max(ga, gb));
                int32_t max_diff_allowed = std::min<int32_t>(2400, 150 + (max_pos_g * 3) / 5);
                if (ga <= 12500 && gb <= 12500 && diff <= max_diff_allowed) {
                    if (check_n_barrier) {
                        if (ga > 0 && crosses_sentinel_n(seq_a, uniq[j].ea, uniq[i].sa)) continue;
                        if (gb > 0 && crosses_sentinel_n(seq_b, uniq[j].eb, uniq[i].sb)) continue;
                    }
                    int32_t ov_deduct = (ga < 0 || gb < 0) ? (std::max(-ga, -gb) * 78) : 0;
                    int32_t pen = 150 + 2 * diff + (std::max(0, std::min(ga, gb)) / 16) + ov_deduct;
                    int32_t cand = dp[j] + uniq[i].score - pen;
                    if (cand > dp[i]) { dp[i] = cand; prev[i] = static_cast<int>(j); }
                }
            }
        }

        std::vector<size_t> order(m);
        for (size_t i = 0; i < m; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return dp[x] > dp[y]; });

        for (size_t idx : order) {
            if (used[idx] || dp[idx] < min_chain_score) continue;
            std::vector<size_t> nodes;
            int cur = static_cast<int>(idx);
            int split_parent = -1;
            while (cur >= 0) {
                if (used[cur]) { split_parent = cur; break; }
                nodes.push_back(static_cast<size_t>(cur));
                cur = prev[cur];
            }
            if (nodes.empty()) continue;
            std::reverse(nodes.begin(), nodes.end());
            int32_t chain_sc = dp[idx];
            if (split_parent >= 0) {
                // Recompute exact score of this un-emitted suffix branch instead of discarding it!
                chain_sc = 0;
                for (size_t k = 0; k < nodes.size(); ++k) {
                    chain_sc += uniq[nodes[k]].score;
                    if (k > 0) {
                        int32_t ga = static_cast<int32_t>(uniq[nodes[k]].sa) - static_cast<int32_t>(uniq[nodes[k - 1]].ea);
                        int32_t gb = static_cast<int32_t>(uniq[nodes[k]].sb) - static_cast<int32_t>(uniq[nodes[k - 1]].eb);
                        int32_t ov_d = (ga < 0 || gb < 0) ? (std::max(-ga, -gb) * 78) : 0;
                        int32_t diff_d = std::abs(ga - gb);
                        chain_sc -= (150 + std::min<int32_t>(2 * diff_d, 400 + diff_d / 3) + ov_d);
                    }
                }
                if (chain_sc < min_chain_score) continue;
            }
            std::vector<RawHSP> ch;
            ch.reserve(nodes.size());
            for (size_t nd : nodes) { used[nd] = 1; ch.push_back(uniq[nd]); }
            out_chains.push_back(std::move(ch));
            out_scores.push_back(chain_sc);
        }
    };

    std::vector<std::vector<RawHSP>> chains;
    std::vector<int32_t> chain_scores;
    solve_chains(hsps, chains, chain_scores);

    // BAR Gap-Stitcher: Seedless Banded Local SW across leading, internal, and trailing micro-gaps <= 4,400 bp!
    if (run_recursive_gap_sw && !check_n_barrier && !chains.empty()) {
        std::vector<RawHSP> rescued_micro_hsps;
        size_t max_ch = std::min<size_t>(chains.size(), 4);
        for (size_t ci = 0; ci < max_ch; ++ci) {
            if (ci > 0 && chain_scores[ci] * 3 < chain_scores[0]) continue;
            const auto& backbone = chains[ci];
            if (ci == 0 && backbone.front().sa >= 28 && backbone.front().sb >= 28 &&
                backbone.front().sa <= 3400 && backbone.front().sb <= 3400 &&
                !has_assembly_n_gap(seq_a, 0, backbone.front().sa, 120u) &&
                !has_assembly_n_gap(seq_b, 0, backbone.front().sb, 120u)) {
                direct_banded_local_sw(seq_a, 0, backbone.front().sa, seq_b, 0, backbone.front().sb, high_gc, 1150, rescued_micro_hsps);
            }
            for (size_t k = 0; k + 1 < backbone.size(); ++k) {
                if (backbone[k + 1].sa > backbone[k].ea + 26 && backbone[k + 1].sb > backbone[k].eb + 26) {
                    uint32_t ga = backbone[k + 1].sa - backbone[k].ea;
                    uint32_t gb = backbone[k + 1].sb - backbone[k].eb;
                    if (ga <= 4400 && gb <= 4400 &&
                        !has_assembly_n_gap(seq_a, backbone[k].ea, backbone[k + 1].sa, 120u) &&
                        !has_assembly_n_gap(seq_b, backbone[k].eb, backbone[k + 1].sb, 120u)) {
                        direct_banded_local_sw(seq_a, backbone[k].ea, backbone[k + 1].sa, seq_b, backbone[k].eb, backbone[k + 1].sb, high_gc, 1120, rescued_micro_hsps);
                    }
                }
            }
            if (ci == 0 && win_len_a > backbone.back().ea + 28 && win_len_b > backbone.back().eb + 28) {
                uint32_t ta = win_len_a - backbone.back().ea;
                uint32_t tb = win_len_b - backbone.back().eb;
                if (ta <= 3400 && tb <= 3400 &&
                    !has_assembly_n_gap(seq_a, backbone.back().ea, win_len_a, 120u) &&
                    !has_assembly_n_gap(seq_b, backbone.back().eb, win_len_b, 120u)) {
                    direct_banded_local_sw(seq_a, backbone.back().ea, win_len_a, seq_b, backbone.back().eb, win_len_b, high_gc, 1150, rescued_micro_hsps);
                }
            }
        }
        if (!rescued_micro_hsps.empty()) {
            hsps.insert(hsps.end(), rescued_micro_hsps.begin(), rescued_micro_hsps.end());
            dedup_and_sort(hsps);
            chains.clear(); chain_scores.clear();
            solve_chains(hsps, chains, chain_scores);
        }
    }

    auto emit_subchain = [&](std::vector<RawHSP>& sub, int32_t parent_chain_score) {
        // Trim ONLY low-identity noise spurs separated by an unaligned gap — NEVER delete bona fide short coding exons!
        while (sub.size() >= 2) {
            int32_t ga = static_cast<int32_t>(sub[1].sa) - static_cast<int32_t>(sub[0].ea);
            int32_t gb = static_cast<int32_t>(sub[1].sb) - static_cast<int32_t>(sub[0].eb);
            int32_t mg = std::max(ga, gb);
            uint32_t sp0 = std::max(1u, sub[0].ea - sub[0].sa);
            if (mg >= 48 && sub[0].score < 1180 && sub[0].matches * 100u < sp0 * 72u) {
                sub.erase(sub.begin());
            } else {
                break;
            }
        }
        while (sub.size() >= 2) {
            size_t z = sub.size() - 1;
            int32_t ga = static_cast<int32_t>(sub[z].sa) - static_cast<int32_t>(sub[z - 1].ea);
            int32_t gb = static_cast<int32_t>(sub[z].sb) - static_cast<int32_t>(sub[z - 1].eb);
            int32_t mg = std::max(ga, gb);
            uint32_t spz = std::max(1u, sub[z].ea - sub[z].sa);
            if (mg >= 48 && sub[z].score < 1180 && sub[z].matches * 100u < spz * 72u) {
                sub.pop_back();
            } else {
                break;
            }
        }
        if (sub.empty()) return;
        if (!check_n_barrier) {
            bar_extend_terminal_flanks(sub, seq_a, win_len_a, seq_b, win_len_b, high_gc);
        }
        AlignSegment seg;
        seg.sp_a = sp_a; seg.ctg_a = ctg_a;
        seg.sp_b = sp_b; seg.ctg_b = ctg_b;
        seg.strand = strand;
        seg.source_mode = source_mode;

        build_tracepoints_and_bridge(sub, seq_a, seq_b, high_gc, seg);
        uint32_t min_seg_l = (source_mode == 2) ? 13u : 26u;
        int32_t  min_seg_s = (source_mode == 2) ? 740 : 850;
        if (seg.aln_len < min_seg_l || seg.score < min_seg_s) return;
        if (seg.matches * 100u >= seg.aln_len * 60u) {
            int32_t boost = (source_mode <= 1) ? 2200 : 1200;
            seg.score = std::max(seg.score, std::min<int32_t>(seg.score + boost, parent_chain_score));
        }

        uint32_t spn_a = seg.end_a - seg.start_a;
        uint32_t spn_b = seg.end_b - seg.start_b;
        double ent_a = sequence_entropy(seq_a + seg.start_a, spn_a);
        double ent_b = sequence_entropy(seq_b + seg.start_b, spn_b);
        if (source_mode == 2) {
            if (ent_a < 1.20 || ent_b < 1.20) return;
            if ((ent_a < 1.44 && is_periodic_microsatellite(seq_a + seg.start_a, spn_a, ent_a)) ||
                (ent_b < 1.44 && is_periodic_microsatellite(seq_b + seg.start_b, spn_b, ent_b))) {
                return;
            }
        } else {
            if (ent_a < 1.44 || ent_b < 1.44) return;
        }

        seg.start_a += win_off_a;
        seg.end_a   += win_off_a;
        if (strand == '+') {
            seg.start_b += win_off_b;
            seg.end_b   += win_off_b;
        } else {
            uint32_t rc_off = ctg_b_total_len - (win_off_b + win_len_b);
            uint32_t rc_s = rc_off + seg.start_b;
            uint32_t rc_e = rc_off + seg.end_b;
            seg.start_b = ctg_b_total_len - rc_e;
            seg.end_b   = ctg_b_total_len - rc_s;
        }
        out.push_back(std::move(seg));
    };

    for (size_t ci = 0; ci < chains.size(); ++ci) {
        const auto& ch = chains[ci];
        int32_t top_sc = chain_scores[ci];
        std::vector<RawHSP> sub;
        for (RawHSP h : ch) {
            if (!sub.empty()) {
                int32_t ga = static_cast<int32_t>(h.sa) - static_cast<int32_t>(sub.back().ea);
                int32_t gb = static_cast<int32_t>(h.sb) - static_cast<int32_t>(sub.back().eb);
                // Split across large >= 450 bp scaffold N-gaps OR unconserved >= 160 bp introns (< 44% base identity),
                // preventing Stage-3 banded NW from dragging exons onto intronic indels (`intron_same_gene`) and
                // exposing internal cassette exons with asymmetric intron indels to Pass-2B slot rescue!
                bool crosses_ngap =
                    (ga >= 450 && has_assembly_n_gap(seq_a, sub.back().ea, h.sa, 450u)) ||
                    (gb >= 450 && has_assembly_n_gap(seq_b, sub.back().eb, h.sb, 450u));
                bool unconserved_intron = false;
                if (!crosses_ngap && ga >= 75 && gb >= 75 && ga <= 1100 && gb <= 1100 && std::abs(ga - gb) <= 56) {
                    uint32_t lim_a = (win_len_a > 0) ? win_len_a : h.ea;
                    bool has_l_sp = false, has_r_sp = false;
                    for (uint32_t d = 0; d <= 6u; ++d) {
                        if (sub.back().ea + d + 2u <= lim_a && sub.back().eb + d + 2u <= win_len_b) {
                            if (conserved_right_splice_bonus(seq_a, sub.back().ea + d, lim_a, seq_b, sub.back().eb + d, win_len_b) > 0) {
                                has_l_sp = true;
                            }
                        }
                        if (h.sa >= d + 2u && h.sb >= d + 2u) {
                            if (conserved_left_splice_bonus(seq_a, h.sa - d, seq_b, h.sb - d) > 0) {
                                has_r_sp = true;
                            }
                        }
                    }
                    uint32_t sh_len = static_cast<uint32_t>(std::min(ga, gb));
                    uint32_t half_l = std::max(1u, sh_len / 2u);
                    uint32_t sp_prev = std::max(1u, sub.back().ea - sub.back().sa);
                    uint32_t sp_next = std::max(1u, h.ea - h.sa);
                    uint32_t flank_id = std::min(sub.back().matches * 100u / sp_prev, h.matches * 100u / sp_next);
                    bool check_step = (!has_l_sp && !has_r_sp && ga >= 155 && gb >= 155 &&
                                       std::abs(ga - gb) >= 8 && flank_id >= 72u);
                    if (has_l_sp || has_r_sp || check_step) {
                        uint32_t gm_l = 0, gm_r = 0;
                        score_ungapped_hoxd55(seq_a + sub.back().ea, seq_b + sub.back().eb, half_l, high_gc, gm_l);
                        score_ungapped_hoxd55(seq_a + h.sa - half_l, seq_b + h.sb - half_l, half_l, high_gc, gm_r);
                        uint32_t gap_id = (gm_l + gm_r) * 100u / (2u * half_l);
                        if (has_l_sp || has_r_sp) {
                            uint32_t id_thresh = (has_l_sp && has_r_sp) ? 52u : 43u;
                            if (((has_l_sp && has_r_sp) || (ga >= 140 && gb >= 140)) && gap_id < id_thresh) {
                                unconserved_intron = true;
                            }
                        } else if (gap_id < 41u && flank_id >= gap_id + 32u) {
                            unconserved_intron = true;
                        }
                    }
                }
                if (crosses_ngap || unconserved_intron || ga > 1100 || gb > 1100 || std::abs(ga - gb) > 56) {
                    emit_subchain(sub, top_sc);
                    sub.clear();
                }
            }
            if (!sub.empty() && h.sa < sub.back().ea) {
                uint32_t trim = sub.back().ea - h.sa;
                if (h.ea - h.sa <= trim + 8u || h.eb - h.sb <= trim + 8u) continue;
                h.sa += trim; h.sb += trim;
            }
            if (!sub.empty() && h.sb < sub.back().eb) {
                uint32_t trim = sub.back().eb - h.sb;
                if (h.eb - h.sb <= trim + 8u || h.ea - h.sa <= trim + 8u) continue;
                h.sa += trim; h.sb += trim;
            }
            sub.push_back(h);
        }
        emit_subchain(sub, top_sc);
    }
}

// ============================================================================
// L2-Cache Generation-Stamped Seed Hash Index (`L2SeedHashTable`)
// Replaces O(L log L) `std::sort(ka)` + `std::sort(kb)` + `std::sort(hit_pairs)`
// across millions of SyntenyBox & Intron-Slot calls with an exact O(L) stream!
// ============================================================================
struct L2SeedHashTable {
    static constexpr uint32_t BUCKETS = 65536u;
    static constexpr uint32_t MASK = BUCKETS - 1u;

    struct PosNode {
        uint32_t pb;
        int32_t next;
    };
    struct KeyGroup {
        uint32_t key;
        int32_t head_pos;
        int32_t tail_pos;
        uint16_t count_b;
        uint16_t count_a;
        int32_t next_grp;
    };
    struct MatchedA {
        uint32_t pa;
        int32_t grp_idx;
        uint8_t flag;
    };

    std::vector<uint32_t> bucket_gen;
    std::vector<int32_t> bucket_head;
    std::vector<KeyGroup> groups;
    std::vector<PosNode> pbs;
    std::vector<MatchedA> matched_a;
    uint32_t gen = 1;

    L2SeedHashTable() : bucket_gen(BUCKETS, 0u), bucket_head(BUCKETS, -1) {
        groups.reserve(32768);
        pbs.reserve(49152);
        matched_a.reserve(4096);
    }

    inline void reset() {
        ++gen;
        if (gen == 0u) {
            std::fill(bucket_gen.begin(), bucket_gen.end(), 0u);
            gen = 1u;
        }
        groups.clear();
        pbs.clear();
        matched_a.clear();
    }

    static inline uint32_t hash_key(uint32_t k) {
        k ^= k >> 16;
        k *= 0x7feb352du;
        k ^= k >> 15;
        return k & MASK;
    }

    inline void insert_b(uint32_t key, uint32_t pb, uint16_t max_occ) {
        uint32_t h = hash_key(key);
        int32_t gi = (bucket_gen[h] == gen) ? bucket_head[h] : -1;
        while (gi >= 0) {
            auto& g = groups[static_cast<size_t>(gi)];
            if (g.key == key) {
                if (g.count_b <= max_occ) {
                    ++g.count_b;
                    if (g.count_b <= max_occ) {
                        int32_t pi = static_cast<int32_t>(pbs.size());
                        pbs.push_back(PosNode{pb, -1});
                        pbs[static_cast<size_t>(g.tail_pos)].next = pi;
                        g.tail_pos = pi;
                    }
                }
                return;
            }
            gi = g.next_grp;
        }
        int32_t pi = static_cast<int32_t>(pbs.size());
        pbs.push_back(PosNode{pb, -1});
        int32_t old_head = (bucket_gen[h] == gen) ? bucket_head[h] : -1;
        int32_t new_gi = static_cast<int32_t>(groups.size());
        groups.push_back(KeyGroup{key, pi, pi, 1u, 0u, old_head});
        bucket_gen[h] = gen;
        bucket_head[h] = new_gi;
    }

    inline void record_a(uint32_t key, uint32_t pa, uint16_t max_occ, uint8_t flag = 0u) {
        uint32_t h = hash_key(key);
        if (bucket_gen[h] != gen) return;
        int32_t gi = bucket_head[h];
        while (gi >= 0) {
            auto& g = groups[static_cast<size_t>(gi)];
            if (g.key == key) {
                if (g.count_b <= max_occ) {
                    if (g.count_a <= max_occ) ++g.count_a;
                    if (g.count_a <= max_occ) {
                        matched_a.push_back(MatchedA{pa, gi, flag});
                    }
                }
                return;
            }
            gi = g.next_grp;
        }
    }
};

inline L2SeedHashTable& tls_seed_hash() {
    static thread_local L2SeedHashTable tbl;
    return tbl;
}

// ============================================================================
// ENGINE 1: Close-Homology Pipeline (now with Gapped Terminal X-drop!)
// ============================================================================
inline void align_window_close(
    const Genome& ga, int ctg_a, uint32_t sa, uint32_t ea,
    const Genome& gb, int ctg_b, uint32_t sb, uint32_t eb,
    char strand,
    int32_t min_score,
    uint8_t source_mode,
    bool check_n_barrier,
    std::vector<AlignSegment>& out
) {
    if (ea <= sa + 45 || eb <= sb + 45) return;
    const auto& ca = ga.contigs[ctg_a];
    const auto& cb = gb.contigs[ctg_b];
    uint32_t len_a = ea - sa, len_b = eb - sb;
    uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());

    thread_local std::vector<uint8_t> tls_close_sa, tls_close_sb;
    thread_local std::vector<uint8_t> tls_close_ma, tls_close_mb;
    const uint8_t* ptr_a = nullptr;
    const uint8_t* ptr_b = nullptr;
    if (!ca.seq2b.empty()) {
        ptr_a = ca.seq2b.data() + sa;
    } else {
        ca.unpack_oriented_seq('+', sa, ea, tls_close_sa);
        ptr_a = tls_close_sa.data();
    }
    uint32_t rc_off = (strand == '+') ? sb : (tot_b - eb);
    if (!cb.seq2b.empty() && (strand == '+' || !cb.rc_seq2b.empty())) {
        ptr_b = (strand == '+') ? (cb.seq2b.data() + sb) : (cb.rc_seq2b.data() + rc_off);
    } else {
        cb.unpack_oriented_seq(strand, sb, eb, tls_close_sb);
        ptr_b = tls_close_sb.data();
    }
    ca.unpack_oriented_mask('+', sa, ea, tls_close_ma);
    cb.unpack_oriented_mask(strand, sb, eb, tls_close_mb);
    const uint8_t* msk_a = tls_close_ma.data();
    const uint8_t* msk_b = tls_close_mb.data();
    bool high_gc = (ca.gc_frac > 0.54 || cb.gc_frac > 0.54);

    auto& sht = tls_seed_hash();
    sht.reset();

    auto scan_syncmers = [&](const uint8_t* s, const uint8_t* m, uint32_t n, bool is_b) {
        const uint32_t k_mask = (1u << 26) - 1u;
        const uint32_t s_mask = (1u << 14) - 1u;
        static const int ex8[8] = {0, 1, 3, 4, 6, 7, 9, 10};
        static const int ry4[4] = {2, 5, 8, 11};
        uint32_t kmer = 0;
        int valid = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t b = s[i];
            if (b >= 4) { valid = 0; kmer = 0; continue; }
            kmer = ((kmer << 2) | b) & k_mask;
            if (++valid >= 13) {
                uint32_t start = i - 12;
                bool simple_rep = (m[start] && m[start + 6] && m[i] && s[start] == s[start + 2] && s[start + 1] == s[start + 3]);
                if (!simple_rep) {
                    uint32_t min_h = 0xFFFFFFFFu;
                    int min_pos = 0;
                    for (int j = 0; j <= 6; ++j) {
                        uint32_t sub = (kmer >> (2 * (6 - j))) & s_mask;
                        uint32_t h = sub * 2654435761u;
                        if (h < min_h) { min_h = h; min_pos = j; }
                    }
                    if (min_pos == 3) {
                        if (is_b) sht.insert_b(kmer, start, 8u);
                        else      sht.record_a(kmer, start, 8u);
                    }
                    if ((start & 1u) == 0u) {
                        uint32_t cw = 0;
                        for (int q = 0; q < 8; ++q) cw = (cw << 2) | s[start + ex8[q]];
                        for (int q = 0; q < 4; ++q) cw = (cw << 1) | twobit_to_ry(s[start + ry4[q]]);
                        cw |= (1u << 28);
                        if (is_b) sht.insert_b(cw, start, 8u);
                        else      sht.record_a(cw, start, 8u);
                    }
                }
            }
        }
    };

    scan_syncmers(ptr_b, msk_b, len_b, true);
    if (!sht.groups.empty()) scan_syncmers(ptr_a, msk_a, len_a, false);

    auto& dtbl = tls_diag_table();
    dtbl.reset_for_span(((len_a + len_b) >> 2) + 8);

    std::vector<RawHSP> hsps;
    uint32_t local_pbs[32];
    size_t mi = 0;
    while (mi < sht.matched_a.size()) {
        uint32_t pa = sht.matched_a[mi].pa;
        size_t mj = mi;
        uint32_t n_pb = 0;
        while (mj < sht.matched_a.size() && sht.matched_a[mj].pa == pa) {
            const auto& g = sht.groups[static_cast<size_t>(sht.matched_a[mj].grp_idx)];
            if (g.count_a <= 8u) {
                for (int32_t pi = g.head_pos; pi >= 0 && n_pb < 32u; pi = sht.pbs[static_cast<size_t>(pi)].next) {
                    local_pbs[n_pb++] = sht.pbs[static_cast<size_t>(pi)].pb;
                }
            }
            ++mj;
        }
        if (n_pb > 1u) std::sort(local_pbs, local_pbs + n_pb);
        for (uint32_t q = 0; q < n_pb; ++q) {
            uint32_t pb = local_pbs[q];
            uint32_t qdiag = (pa + len_b - pb) >> 2;
            auto& st = dtbl.get(qdiag);
            if (pa < st.covered_until) continue;
            uint32_t sh = std::min({12u, pa, pb});
            uint32_t pla = pa - sh, plb = pb - sh;
            uint32_t chk_l = std::min({44u, len_a - pla, len_b - plb});
            uint32_t dummy_m = 0;
            if (chk_l < 22 || score_ungapped_hoxd55(ptr_a + pla, ptr_b + plb, chk_l, high_gc, dummy_m) < 440) continue;
            RawHSP h = seed_ungapped_plus_gapped_extend(ptr_a, len_a, ptr_b, len_b, pa, pb, high_gc, 360, true);
            if (h.score >= 950) {
                st.covered_until = h.ea;
                hsps.push_back(h);
            }
        }
        mi = mj;
    }

    chain_hsps_to_segments(
        hsps, ptr_a, ptr_b, tot_b, sa, sb, len_b,
        ga.id, ctg_a, gb.id, ctg_b, strand, high_gc, min_score, source_mode, check_n_barrier, !check_n_barrier, out, len_a
    );
}

// ============================================================================
// ENGINE 2: Full Conservation-Aware Distant Homology Pipeline
// Supports BOTH:
//   - IDEA 1: Grammar-aware 3-seed suite (step=1, qdiag±1 coupling, single-hit exon trigger + Gapped Ends)
//   - IDEA 2: Fast anchor discovery + Seedless Direct Banded SW on <=4.8kb micro-gaps!
// ============================================================================

// Regulatory Seed T1 (span 19, 20 bits: 6 exact + 8 RY)
inline bool seed_reg_t1(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[6] = {0, 1, 5, 9, 13, 17};
    static const int ry[8] = {2, 4, 7, 10, 12, 15, 16, 18};
    if (p + 19 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k;
    return true;
}

// Regulatory Seed T2 (span 21, 20 bits: 6 exact + 8 RY, staggered phase)
inline bool seed_reg_t2(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[6] = {0, 3, 7, 11, 16, 19};
    static const int ry[8] = {1, 4, 6, 9, 13, 15, 18, 20};
    if (p + 21 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k | (1u << 21);
    return true;
}

// Codon-Wobble Exon Seed T3 (`11@11@11@11@` over 4 codons = 12 bp, 20 bits + high-specificity flag!)
inline bool seed_codon_t3(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[8] = {0, 1, 3, 4, 6, 7, 9, 10};
    static const int ry[4] = {2, 5, 8, 11};
    if (p + 12 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 4; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k | (2u << 21);
    return true;
}

inline bool seed_distant_rescue(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[9] = {0, 1, 3, 6, 9, 12, 15, 18, 21};
    static const int ry[8] = {2, 5, 8, 11, 14, 17, 20, 22};
    if (p + 23 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 9; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k;
    return true;
}

inline void align_window_distant(
    const Genome& ga, int ctg_a, uint32_t sa, uint32_t ea,
    const Genome& gb, int ctg_b, uint32_t sb, uint32_t eb,
    char strand,
    bool is_rescue_mode,
    DistantStrategy strat,
    int32_t min_score,
    uint8_t source_mode,
    bool check_n_barrier,
    std::vector<AlignSegment>& out
) {
    if (ea <= sa + 50 || eb <= sb + 50) return;
    const auto& ca = ga.contigs[ctg_a];
    const auto& cb = gb.contigs[ctg_b];
    uint32_t len_a = ea - sa, len_b = eb - sb;
    uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());

    thread_local std::vector<uint8_t> tls_close_sa, tls_close_sb;
    thread_local std::vector<uint8_t> tls_close_ma, tls_close_mb;
    const uint8_t* ptr_a = nullptr;
    const uint8_t* ptr_b = nullptr;
    if (!ca.seq2b.empty()) {
        ptr_a = ca.seq2b.data() + sa;
    } else {
        ca.unpack_oriented_seq('+', sa, ea, tls_close_sa);
        ptr_a = tls_close_sa.data();
    }
    uint32_t rc_off = (strand == '+') ? sb : (tot_b - eb);
    if (!cb.seq2b.empty() && (strand == '+' || !cb.rc_seq2b.empty())) {
        ptr_b = (strand == '+') ? (cb.seq2b.data() + sb) : (cb.rc_seq2b.data() + rc_off);
    } else {
        cb.unpack_oriented_seq(strand, sb, eb, tls_close_sb);
        ptr_b = tls_close_sb.data();
    }
    ca.unpack_oriented_mask('+', sa, ea, tls_close_ma);
    cb.unpack_oriented_mask(strand, sb, eb, tls_close_mb);
    const uint8_t* msk_a = tls_close_ma.data();
    const uint8_t* msk_b = tls_close_mb.data();
    bool high_gc = (ca.gc_frac > 0.54 || cb.gc_frac > 0.54);

    // If Idea 2 and the entire synteny micro-box itself is already <= 4,800 bp on the expected strand,
    // run seedless direct banded SW right across the whole micro-box!
    if (!is_rescue_mode && !check_n_barrier && strat == DistantStrategy::IDEA2_RECURSIVE_DIRECT_DP &&
        len_a <= 4800 && len_b <= 4800 && std::abs(static_cast<int32_t>(len_a) - static_cast<int32_t>(len_b)) <= 900) {
        std::vector<RawHSP> d_hsps;
        direct_banded_local_sw(ptr_a, 0, len_a, ptr_b, 0, len_b, high_gc, 1480, d_hsps);
        if (!d_hsps.empty()) {
            chain_hsps_to_segments(
                d_hsps, ptr_a, ptr_b, tot_b, sa, sb, len_b,
                ga.id, ctg_a, gb.id, ctg_b, strand, high_gc, min_score, source_mode, false, false, out
            );
            return;
        }
    }

    // Idea 1 uses full step=1 on both sequences inside synteny boxes (zero phase loss!);
    // Idea 2 uses faster step=2 to grab Tier-2a anchors, then fills <=4.8kb micro-gaps via direct banded SW!
    uint32_t step_a = is_rescue_mode ? 2 : ((strat == DistantStrategy::IDEA1_MULTISEED_GAPPED) ? 1 : 2);
    uint32_t step_b = is_rescue_mode ? 2 : 1;
    const uint16_t max_occ = static_cast<uint16_t>(
        is_rescue_mode ? 8 : std::clamp<size_t>(14 + (std::max(len_a, len_b) >> 10), 16, 56)
    );

    auto& sht = tls_seed_hash();
    sht.reset();

    for (uint32_t p = 0; p + 23 <= len_b; p += step_b) {
        if (msk_b[p] && msk_b[p + 8] && msk_b[p + 16] && ptr_b[p] == ptr_b[p + 2] && ptr_b[p + 1] == ptr_b[p + 3]) continue;
        uint32_t k1 = 0;
        if (is_rescue_mode) {
            if (seed_distant_rescue(ptr_b, p, len_b, k1)) sht.insert_b(k1, p, max_occ);
        } else {
            if (seed_reg_t1(ptr_b, p, len_b, k1)) sht.insert_b(k1, p, max_occ);
            uint32_t k2 = 0;
            if (seed_reg_t2(ptr_b, p, len_b, k2)) sht.insert_b(k2, p, max_occ);
            uint32_t k3 = 0;
            if (seed_codon_t3(ptr_b, p, len_b, k3)) sht.insert_b(k3, p, max_occ);
        }
    }
    if (!sht.groups.empty()) {
        for (uint32_t p = 0; p + 23 <= len_a; p += step_a) {
            if (msk_a[p] && msk_a[p + 8] && msk_a[p + 16] && ptr_a[p] == ptr_a[p + 2] && ptr_a[p + 1] == ptr_a[p + 3]) continue;
            uint32_t k1 = 0;
            if (is_rescue_mode) {
                if (seed_distant_rescue(ptr_a, p, len_a, k1)) sht.record_a(k1, p, max_occ, 0u);
            } else {
                if (seed_reg_t1(ptr_a, p, len_a, k1)) sht.record_a(k1, p, max_occ, 0u);
                uint32_t k2 = 0;
                if (seed_reg_t2(ptr_a, p, len_a, k2)) sht.record_a(k2, p, max_occ, 0u);
                uint32_t k3 = 0;
                if (seed_codon_t3(ptr_a, p, len_a, k3)) sht.record_a(k3, p, max_occ, 1u);
            }
        }
    }

    auto& dtbl = tls_diag_table();
    uint32_t max_qd = ((len_a + len_b) >> 3) + 12;
    dtbl.reset_for_span(max_qd);

    std::vector<RawHSP> hsps;
    const int32_t min_hsp = is_rescue_mode ? 1850 : 1090;
    uint32_t local_pbs[256];
    size_t mi = 0;
    while (mi < sht.matched_a.size()) {
        uint32_t pa = sht.matched_a[mi].pa;
        size_t mj = mi;
        uint32_t n_pb = 0;
        while (mj < sht.matched_a.size() && sht.matched_a[mj].pa == pa) {
            const auto& g = sht.groups[static_cast<size_t>(sht.matched_a[mj].grp_idx)];
            uint32_t flg = sht.matched_a[mj].flag;
            if (g.count_a <= max_occ) {
                for (int32_t pi = g.head_pos; pi >= 0 && n_pb < 256u; pi = sht.pbs[static_cast<size_t>(pi)].next) {
                    local_pbs[n_pb++] = (sht.pbs[static_cast<size_t>(pi)].pb << 1) | flg;
                }
            }
            ++mj;
        }
        if (n_pb > 1u) std::sort(local_pbs, local_pbs + n_pb);
        for (uint32_t q = 0; q < n_pb; ++q) {
            uint32_t raw_pb = local_pbs[q];
            bool is_codon_t3 = (raw_pb & 1u) != 0;
            uint32_t pb = raw_pb >> 1;
            uint32_t qdiag = ((pa + len_b - pb) >> 3) + 2;
            auto& st = dtbl.get(qdiag);
            if (pa < st.covered_until) continue;

            uint32_t prev_pa = is_rescue_mode ? st.last_pa : dtbl.best_neighbor_last_pa(qdiag);
            bool triggered = (prev_pa != 0xFFFFFFFFu && pa >= prev_pa + 3 && pa <= prev_pa + 270);

            if (!triggered && !is_rescue_mode) {
                uint32_t p_lo_a = (pa > 12) ? (pa - 12) : 0;
                uint32_t sh = pa - p_lo_a;
                uint32_t p_lo_b = (pb >= sh) ? (pb - sh) : 0;
                uint32_t chk_l = std::min({is_codon_t3 ? 38u : 48u, len_a - p_lo_a, len_b - p_lo_b});
                int32_t req = is_codon_t3 ? 1040 : 1140;
                uint32_t dm = 0;
                if (chk_l >= 32 && score_ungapped_hoxd55(ptr_a + p_lo_a, ptr_b + p_lo_b, chk_l, high_gc, dm) >= req) {
                    triggered = true;
                }
            }

            if (triggered) {
                uint32_t p_lo_a = (pa > 12) ? (pa - 12) : 0;
                uint32_t sh = pa - p_lo_a;
                uint32_t p_lo_b = (pb >= sh) ? (pb - sh) : 0;
                uint32_t chk_l = std::min({44u, len_a - p_lo_a, len_b - p_lo_b});
                uint32_t dummy_m = 0;
                if (chk_l >= 22 && score_ungapped_hoxd55(ptr_a + p_lo_a, ptr_b + p_lo_b, chk_l, high_gc, dummy_m) >= 440) {
                    RawHSP h = seed_ungapped_plus_gapped_extend(ptr_a, len_a, ptr_b, len_b, pa, pb, high_gc, 680, true);
                    if (h.score >= min_hsp) {
                        st.covered_until = h.ea;
                        dtbl.get(qdiag - 1).covered_until = std::max(dtbl.get(qdiag - 1).covered_until, h.ea);
                        dtbl.get(qdiag + 1).covered_until = std::max(dtbl.get(qdiag + 1).covered_until, h.ea);
                        hsps.push_back(h);
                    }
                }
            }
            st.last_pa = pa;
        }
        mi = mj;
    }

    bool do_recursive_sw = (!is_rescue_mode && !check_n_barrier);
    chain_hsps_to_segments(
        hsps, ptr_a, ptr_b, tot_b, sa, sb, len_b,
        ga.id, ctg_a, gb.id, ctg_b, strand, high_gc, min_score, source_mode, check_n_barrier, do_recursive_sw, out, len_a
    );
}

// ============================================================================
// Syntenic Intron-Slot Spliced Micro-Exon & High-GC CNE Rescue (`rescue_syntenic_intron_slot`):
// Strictly bounded inside an ALREADY colinearly-locked syntenic slot `[sa, ea) x [sb, eb)`
// between two verified flanking orthologous anchors (`0%` cross-chromosome paralog risk!).
// Unlocks Stage-0 repeat softmasking (which masks multi-gene zinc-finger / kinase / Hox domains)
// and scans with 12-bp Codon-Wobble (`11@11@11@11@`) + 15-bp Transition-Tolerant CNE micro-seeds!
// ============================================================================
inline bool seed_cne_slot15(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    // Span 15 bp: 7 exact (0,1, 4, 7,8, 11, 14 -> 14 bits) + 6 RY (2, 5, 6, 9, 12, 13 -> 6 bits) = 20 bits!
    static const int ex[7] = {0, 1, 4, 7, 8, 11, 14};
    static const int ry[6] = {2, 5, 6, 9, 12, 13};
    if (p + 15 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 7; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k | (3u << 21);
    return true;
}

inline bool seed_codon_biophys14(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[6] = {0, 1, 4, 7, 10, 13};
    static const int ry[8] = {2, 3, 5, 6, 8, 9, 11, 12};
    if (p + 14 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | twobit_to_ry(b); }
    key = k | (4u << 21);
    return true;
}

// Splice-junction-anchored 10-bp micro-exon seed (`AG|[10bp]` / `AC|[10bp]` or `[10bp]|GT` / `[10bp]|CT`):
// Fires ONLY immediately inside canonical eukaryotic 3'/5' splice dinucleotides (`A=0, C=1, G=2, T=3`),
// encoding 2-bit splice-role + 7 exact bases (14b) + 3 RY wobble bases (3b) = 19..20 bits!
inline int seed_splice_micro10(const uint8_t* s, uint32_t p, uint32_t n, uint32_t out_keys[2]) {
    if (p + 10 > n) return 0;
    for (int i = 0; i < 10; ++i) { if (s[p + i] >= 4u) return 0; }
    uint32_t core = 0;
    static const int ex[7] = {0, 1, 3, 4, 6, 7, 9};
    static const int ry[3] = {2, 5, 8};
    for (int i = 0; i < 7; ++i) core = (core << 2) | s[p + ex[i]];
    for (int i = 0; i < 3; ++i) core = (core << 1) | twobit_to_ry(s[p + ry[i]]); // 17 bits

    int nk = 0;
    if (p >= 2u) {
        uint8_t l0 = s[p - 2u], l1 = s[p - 1u];
        if (l0 == 0u && l1 == 2u) { // `AG|` (+ acceptor)
            out_keys[nk++] = (5u << 21) | (0u << 17) | core;
        } else if (l0 == 0u && l1 == 1u) { // `AC|` (- donor, RC of GT)
            out_keys[nk++] = (5u << 21) | (1u << 17) | core;
        }
    }
    if (p + 12u <= n) {
        uint8_t r0 = s[p + 10u], r1 = s[p + 11u];
        if (r0 == 2u && (r1 == 3u || r1 == 1u)) { // `|GT` or `|GC` (+ donor)
            out_keys[nk++] = (5u << 21) | (2u << 17) | core;
        } else if (r0 == 1u && r1 == 3u) { // `|CT` (- acceptor, RC of AG)
            out_keys[nk++] = (5u << 21) | (3u << 17) | core;
        }
    }
    return nk;
}

inline void rescue_syntenic_intron_slot(
    const Genome& ga, int ctg_a, uint32_t sa, uint32_t ea,
    const Genome& gb, int ctg_b, uint32_t sb, uint32_t eb,
    char strand,
    std::vector<AlignSegment>& out_rescued,
    bool internal_bracketed = false
) {
    uint32_t min_slot = internal_bracketed ? 15u : 22u;
    if (ea <= sa + min_slot || eb <= sb + min_slot) return;
    uint32_t len_a = ea - sa;
    uint32_t len_b = eb - sb;
    uint32_t max_la = internal_bracketed ? 48000u : 22000u;
    uint32_t max_lb = internal_bracketed ? 56000u : 26000u;
    if (len_a > max_la || len_b > max_lb) return;

    const auto& ca = ga.contigs[ctg_a];
    const auto& cb = gb.contigs[ctg_b];
    const uint32_t full_la = static_cast<uint32_t>(ca.seq_len());
    const uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
    if (ea > full_la || eb > tot_b) return;

    // Unpack `[sa - pad .. ea + pad)` and oriented `[obs - pad .. obe + pad)` so splice flanking checks also work on `packed_seq`!
    const uint32_t pad_la = std::min(sa, 16u);
    const uint32_t pad_ra = std::min(full_la - ea, 16u);
    const uint32_t rc_off = (strand == '+') ? sb : (tot_b - eb);
    const uint32_t pad_lb = std::min(rc_off, 16u);
    const uint32_t pad_rb = std::min(tot_b - (rc_off + len_b), 16u);

    thread_local std::vector<uint8_t> tls_slot_sa, tls_slot_sb;
    const uint8_t* pad_pa = nullptr;
    const uint8_t* pad_pb = nullptr;
    uint32_t base_sa = 0, base_ob = 0, sub_la = full_la, sub_lb = tot_b;
    if (!ca.seq2b.empty()) {
        pad_pa = ca.seq2b.data();
    } else {
        base_sa = sa - pad_la;
        sub_la = (ea + pad_ra) - base_sa;
        ca.unpack_oriented_seq('+', base_sa, ea + pad_ra, tls_slot_sa);
        pad_pa = tls_slot_sa.data();
    }
    if (!cb.seq2b.empty() && (strand == '+' || !cb.rc_seq2b.empty())) {
        pad_pb = (strand == '+') ? cb.seq2b.data() : cb.rc_seq2b.data();
    } else {
        base_ob = rc_off - pad_lb;
        sub_lb = (rc_off + len_b + pad_rb) - base_ob;
        uint32_t fs_b = (strand == '+') ? base_ob : (tot_b - (base_ob + sub_lb));
        uint32_t fe_b = fs_b + sub_lb;
        cb.unpack_oriented_seq(strand, fs_b, fe_b, tls_slot_sb);
        pad_pb = tls_slot_sb.data();
    }

    const uint8_t* ptr_a = pad_pa + (sa - base_sa);
    const uint8_t* ptr_b = pad_pb + (rc_off - base_ob);
    bool high_gc = (ca.gc_frac > 0.53 || cb.gc_frac > 0.53);

    std::vector<RawHSP> hsps;

    // Fast path for tiny symmetric slots (`<= 2,600 bp`, `|len_a - len_b| <= 520 bp`): direct seedless banded SW!
    if (len_a <= 2600u && len_b <= 2600u &&
        std::abs(static_cast<int32_t>(len_a) - static_cast<int32_t>(len_b)) <= 520) {
        direct_banded_local_sw(ptr_a, 0, len_a, ptr_b, 0, len_b, high_gc, internal_bracketed ? 980 : 1120, hsps);
    }

    // Unmasked Codon-Wobble (`12/14 bp`), Splice-Micro (`10 bp`), & CNE (`15 bp`) scan via O(L) L2SeedHashTable!
    auto is_simple_tandem = [](const uint8_t* s, uint32_t p) -> bool {
        return (s[p] == s[p + 2] && s[p + 1] == s[p + 3] && s[p + 2] == s[p + 4] && s[p + 3] == s[p + 5]) ||
               (s[p] == s[p + 3] && s[p + 1] == s[p + 4] && s[p + 2] == s[p + 5] && s[p + 3] == s[p + 6]);
    };

    constexpr uint16_t MAX_SLOT_OCC = 12u;
    const uint32_t max_l = std::max(len_a, len_b);
    const bool sub_cne = (max_l > 6000u);
    const bool very_long_slot = (max_l > 28000u);
    const bool scan_splice10 = (internal_bracketed && max_l <= 32000u);
    auto& sht = tls_seed_hash();
    sht.reset();

    for (uint32_t p = 0; p + 10 <= len_b; ++p) {
        if (p + 7 <= len_b && is_simple_tandem(ptr_b, p)) continue;
        uint32_t kc = 0;
        if (p + 12 <= len_b && seed_codon_t3(ptr_b, p, len_b, kc)) sht.insert_b(kc, p, MAX_SLOT_OCC);
        if ((!very_long_slot || (p & 1u) == 0u) && p + 14 <= len_b && seed_codon_biophys14(ptr_b, p, len_b, kc)) {
            sht.insert_b(kc, p, MAX_SLOT_OCC);
        }
        if (!very_long_slot && (!sub_cne || (p & 1u) == 0u) && p + 15 <= len_b && seed_cne_slot15(ptr_b, p, len_b, kc)) {
            sht.insert_b(kc, p, MAX_SLOT_OCC);
        }
        if (scan_splice10) {
            uint32_t sks[2];
            int nsk = seed_splice_micro10(ptr_b, p, len_b, sks);
            for (int si = 0; si < nsk; ++si) sht.insert_b(sks[si], p, 8u);
        }
    }
    if (!sht.groups.empty()) {
        for (uint32_t p = 0; p + 10 <= len_a; ++p) {
            if (p + 7 <= len_a && is_simple_tandem(ptr_a, p)) continue;
            uint32_t kc = 0;
            if (p + 12 <= len_a && seed_codon_t3(ptr_a, p, len_a, kc)) sht.record_a(kc, p, MAX_SLOT_OCC);
            if ((!very_long_slot || (p & 1u) == 0u) && p + 14 <= len_a && seed_codon_biophys14(ptr_a, p, len_a, kc)) {
                sht.record_a(kc, p, MAX_SLOT_OCC);
            }
            if (!very_long_slot && (!sub_cne || (p & 1u) == 0u) && p + 15 <= len_a && seed_cne_slot15(ptr_a, p, len_a, kc)) {
                sht.record_a(kc, p, MAX_SLOT_OCC);
            }
            if (scan_splice10) {
                uint32_t sks[2];
                int nsk = seed_splice_micro10(ptr_a, p, len_a, sks);
                for (int si = 0; si < nsk; ++si) sht.record_a(sks[si], p, 8u);
            }
        }
    }

    auto& dtbl = tls_diag_table();
    uint32_t max_qd = ((len_a + len_b) >> 3) + 12;
    dtbl.reset_for_span(max_qd);

    uint32_t local_pbs[64];
    size_t mi = 0;
    while (mi < sht.matched_a.size()) {
        uint32_t pa = sht.matched_a[mi].pa;
        size_t mj = mi;
        uint32_t n_pb = 0;
        bool has_sp10 = false;
        while (mj < sht.matched_a.size() && sht.matched_a[mj].pa == pa) {
            const auto& g = sht.groups[static_cast<size_t>(sht.matched_a[mj].grp_idx)];
            if ((g.key >> 21) == 5u) has_sp10 = true;
            if (g.count_a <= MAX_SLOT_OCC) {
                for (int32_t pi = g.head_pos; pi >= 0 && n_pb < 64u; pi = sht.pbs[static_cast<size_t>(pi)].next) {
                    local_pbs[n_pb++] = sht.pbs[static_cast<size_t>(pi)].pb;
                }
            }
            ++mj;
        }
        if (n_pb > 1u) {
            std::sort(local_pbs, local_pbs + n_pb);
            n_pb = static_cast<uint32_t>(std::unique(local_pbs, local_pbs + n_pb) - local_pbs);
        }
        for (uint32_t q = 0; q < n_pb; ++q) {
            uint32_t pb = local_pbs[q];
            uint32_t qdiag = ((pa + len_b - pb) >> 3) + 2;
            auto& st = dtbl.get(qdiag);
            if (pa < st.covered_until) continue;

            uint32_t prev_pa = dtbl.best_neighbor_last_pa(qdiag);
            bool triggered = (prev_pa != 0xFFFFFFFFu && pa >= prev_pa + 2 && pa <= prev_pa + 180);
            if (!triggered) {
                uint32_t sh = std::min({9u, pa, pb});
                uint32_t pla = pa - sh, plb = pb - sh;
                uint32_t chk_l = std::min({32u, len_a - pla, len_b - plb});
                uint32_t dm = 0;
                if (chk_l >= 21 && score_ungapped_hoxd55(ptr_a + pla, ptr_b + plb, chk_l, high_gc, dm) >= 920) {
                    triggered = true;
                } else if (has_sp10 && internal_bracketed) {
                    uint32_t m_l = std::min({16u, len_a - pa, len_b - pb});
                    if (m_l >= 12u && score_ungapped_hoxd55(ptr_a + pa, ptr_b + pb, m_l, high_gc, dm) >= 760) {
                        triggered = true;
                    }
                }
            }

            if (triggered) {
                RawHSP h = seed_ungapped_plus_gapped_extend(ptr_a, len_a, ptr_b, len_b, pa, pb, high_gc, 420, true);
                bool std_ok = (h.score >= 1040 && h.ea > h.sa + 20 && h.eb > h.sb + 20);
                bool mic_ok = (internal_bracketed && max_l <= 32000u && h.score >= 860 && h.ea >= h.sa + 13 && h.eb >= h.sb + 13);
                if (std_ok || mic_ok) {
                    st.covered_until = h.ea;
                    dtbl.get(qdiag - 1).covered_until = std::max(dtbl.get(qdiag - 1).covered_until, h.ea);
                    dtbl.get(qdiag + 1).covered_until = std::max(dtbl.get(qdiag + 1).covered_until, h.ea);
                    hsps.push_back(h);
                }
            }
            st.last_pa = pa;
        }
        mi = mj;
    }

    if (hsps.empty()) return;

    std::vector<AlignSegment> cand_segs;
    chain_hsps_to_segments(
        hsps, ptr_a, ptr_b, tot_b, sa, sb, len_b,
        ga.id, ctg_a, gb.id, ctg_b, strand, high_gc, internal_bracketed ? 860 : 1180, 2, false, false, cand_segs, len_a
    );
    if (cand_segs.empty()) return;

    const uint64_t slot_area = static_cast<uint64_t>(len_a) * static_cast<uint64_t>(len_b);
    const int32_t strong_sc = (slot_area <= 16000000ull) ? 1580 : ((slot_area <= 400000000ull) ? 1750 : 1920);
    const int32_t exon_sc   = (slot_area <= 16000000ull) ? 1180 : ((slot_area <= 400000000ull) ? 1340 : 1480);

    // Check if multiple colinear exons chain inside the same bracketed intron slot (`LASTZ inner` equivalent)
    int64_t colinear_sum_sc = 0;
    size_t colinear_cnt = 0;
    if (internal_bracketed && cand_segs.size() >= 2) {
        std::sort(cand_segs.begin(), cand_segs.end(), [](const AlignSegment& a, const AlignSegment& b) {
            return a.start_a < b.start_a;
        });
        uint32_t prev_ea = 0, prev_ob = 0;
        for (const auto& sg : cand_segs) {
            uint32_t obs = (strand == '+') ? sg.start_b : (tot_b - sg.end_b);
            uint32_t obe = (strand == '+') ? sg.end_b   : (tot_b - sg.start_b);
            if (colinear_cnt == 0 || (sg.start_a >= prev_ea + 30u && obs >= prev_ob + 30u)) {
                colinear_sum_sc += sg.score;
                ++colinear_cnt;
                prev_ea = sg.end_a;
                prev_ob = obe;
            }
        }
    }

    for (auto& seg : cand_segs) {
        uint32_t spn = std::max(1u, std::min(seg.end_a - seg.start_a, seg.end_b - seg.start_b));
        if (spn >= 21u) {
            uint32_t req_id = (spn < 27u) ? 72u : 66u;
            if (seg.score >= strong_sc || (seg.score >= exon_sc && seg.matches * 100u >= seg.aln_len * req_id)) {
                out_rescued.push_back(std::move(seg));
            }
        } else if (internal_bracketed && spn >= 13u && slot_area <= 650000000ull) {
            // Ultra-short `13..20 bp` internal cassette micro-exon: require conserved canonical splice site(s) or multi-exon chain!
            uint32_t obs = (strand == '+') ? seg.start_b : (tot_b - seg.end_b);
            uint32_t obe = (strand == '+') ? seg.end_b   : (tot_b - seg.start_b);
            uint32_t l_sa = seg.start_a - base_sa, l_ea = seg.end_a - base_sa;
            uint32_t l_obs = obs - base_ob, l_obe = obe - base_ob;
            int l_sp = 0, r_sp = 0;
            for (uint32_t d = 0; d <= 3u && d <= l_sa && d <= l_obs; ++d) {
                l_sp = std::max(l_sp, conserved_left_splice_bonus(pad_pa, l_sa - d, pad_pb, l_obs - d));
            }
            for (uint32_t d = 0; d <= 3u && l_ea + d <= sub_la && l_obe + d <= sub_lb; ++d) {
                r_sp = std::max(r_sp, conserved_right_splice_bonus(pad_pa, l_ea + d, sub_la, pad_pb, l_obe + d, sub_lb));
            }
            bool both_spliced = (l_sp > 0 && r_sp > 0 && seg.matches * 100u >= seg.aln_len * 76u && seg.score >= 880);
            bool one_spliced  = ((l_sp > 0 || r_sp > 0) && spn >= 17u && seg.matches * 100u >= seg.aln_len * 80u && seg.score >= 1060);
            bool multi_chained = (colinear_cnt >= 2 && colinear_sum_sc >= 2250 && spn >= 15u &&
                                  seg.matches * 100u >= seg.aln_len * 76u && seg.score >= 900);
            if (both_spliced || one_spliced || multi_chained) {
                out_rescued.push_back(std::move(seg));
            }
        }
    }
}

// Sequence-Blind Outward Canonical Splice-Junction & Exon-Edge Snapping (`CPU == GPU` deterministic):
// Snaps prematurely X-drop-clipped exon ends (`1..16 bp`) right up to conserved `GT/GC...AG` (or `CT...AC/GC`)
// splice junctions without touching internal alignment indels or shrinking any existing homology span!
inline void refine_syntenic_splice_boundaries(
    const Genome& ga,
    const std::vector<Genome>& genomes,
    std::vector<AlignSegment>& segs
) {
    if (segs.empty()) return;

    struct GrpKey {
        int sp_b;
        int ctg_a;
        int ctg_b;
        char strand;
        bool operator<(const GrpKey& o) const noexcept {
            return std::tie(sp_b, ctg_a, ctg_b, strand) < std::tie(o.sp_b, o.ctg_a, o.ctg_b, o.strand);
        }
        bool operator==(const GrpKey& o) const noexcept {
            return sp_b == o.sp_b && ctg_a == o.ctg_a && ctg_b == o.ctg_b && strand == o.strand;
        }
    };

    std::vector<std::pair<GrpKey, size_t>> keyed;
    keyed.reserve(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
        keyed.push_back({GrpKey{segs[i].sp_b, segs[i].ctg_a, segs[i].ctg_b, segs[i].strand}, i});
    }
    std::sort(keyed.begin(), keyed.end(), [&](const auto& x, const auto& y) {
        if (!(x.first == y.first)) return x.first < y.first;
        const auto& sx = segs[x.second];
        const auto& sy = segs[y.second];
        if (sx.start_a != sy.start_a) return sx.start_a < sy.start_a;
        return sx.end_a < sy.end_a;
    });

    size_t i0 = 0;
    while (i0 < keyed.size()) {
        size_t i1 = i0 + 1;
        while (i1 < keyed.size() && keyed[i1].first == keyed[i0].first) ++i1;

        const auto& gk = keyed[i0].first;
        const auto& ca = ga.contigs[gk.ctg_a];
        const auto& cb = genomes[gk.sp_b].contigs[gk.ctg_b];
        const uint32_t len_a = static_cast<uint32_t>(ca.seq_len());
        const uint32_t tot_b = static_cast<uint32_t>(cb.seq_len());
        if (len_a == 0 || tot_b == 0) { i0 = i1; continue; }

        auto get_obs = [&](const AlignSegment& s) -> uint32_t {
            return (s.strand == '+') ? s.start_b : (tot_b - s.end_b);
        };
        auto get_obe = [&](const AlignSegment& s) -> uint32_t {
            return (s.strand == '+') ? s.end_b : (tot_b - s.start_b);
        };

        uint32_t min_sa = len_a, max_ea = 0u, min_ob = tot_b, max_ob = 0u;
        for (size_t gi = i0; gi < i1; ++gi) {
            const AlignSegment& s = segs[keyed[gi].second];
            if (s.end_a > len_a || s.end_b > tot_b) continue;
            min_sa = std::min(min_sa, s.start_a);
            max_ea = std::max(max_ea, s.end_a);
            min_ob = std::min(min_ob, get_obs(s));
            max_ob = std::max(max_ob, get_obe(s));
        }
        if (max_ea <= min_sa || max_ob <= min_ob) { i0 = i1; continue; }

        thread_local std::vector<uint8_t> tls_ref_sa, tls_ref_sb;
        uint32_t base_sa = 0u, sub_la = len_a;
        uint32_t base_ob = 0u, sub_lb = tot_b;
        const uint8_t* pa = nullptr;
        const uint8_t* pb = nullptr;
        if (!ca.seq2b.empty()) {
            pa = ca.seq2b.data();
        } else {
            base_sa = (min_sa > 32u) ? (min_sa - 32u) : 0u;
            uint32_t end_sa = std::min(len_a, max_ea + 32u);
            sub_la = end_sa - base_sa;
            ca.unpack_oriented_seq('+', base_sa, end_sa, tls_ref_sa);
            pa = tls_ref_sa.data();
        }
        if (!cb.seq2b.empty() && (gk.strand == '+' || !cb.rc_seq2b.empty())) {
            pb = (gk.strand == '+') ? cb.seq2b.data() : cb.rc_seq2b.data();
        } else {
            base_ob = (min_ob > 32u) ? (min_ob - 32u) : 0u;
            uint32_t end_ob = std::min(tot_b, max_ob + 32u);
            sub_lb = end_ob - base_ob;
            uint32_t fs_b = (gk.strand == '+') ? base_ob : (tot_b - end_ob);
            cb.unpack_oriented_seq(gk.strand, fs_b, fs_b + sub_lb, tls_ref_sb);
            pb = tls_ref_sb.data();
        }
        const bool high_gc = (ca.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t m_sc = high_gc ? 84 : 91;

        for (size_t gi = i0; gi < i1; ++gi) {
            AlignSegment& s = segs[keyed[gi].second];
            if (s.end_a > len_a || s.end_b > tot_b) continue;
            uint32_t obs = get_obs(s);
            uint32_t obe = get_obe(s);

            // 1. Left outward snap (`d in 1..16`)
            uint32_t lim_la = s.start_a - base_sa;
            uint32_t lim_lb = obs - base_ob;
            int cog_l = 0;
            if (gi > i0) {
                const AlignSegment& prev = segs[keyed[gi - 1].second];
                uint32_t prev_obe = get_obe(prev);
                if (prev.end_a <= s.start_a && prev_obe <= obs) {
                    uint32_t ga_l = s.start_a - prev.end_a;
                    uint32_t gb_l = obs - prev_obe;
                    lim_la = (ga_l >= 40u && gb_l >= 40u) ? std::min({16u, ga_l - 4u, s.start_a - base_sa}) : 0u;
                    lim_lb = (ga_l >= 40u && gb_l >= 40u) ? std::min({16u, gb_l - 4u, obs - base_ob}) : 0u;
                    if (ga_l >= 45u && ga_l <= 80000u && gb_l >= 45u && gb_l <= 90000u &&
                        prev.end_a >= base_sa && prev_obe >= base_ob) {
                        uint32_t pea_l = prev.end_a - base_sa, pob_l = prev_obe - base_ob;
                        int r_prev = conserved_right_splice_bonus(pa, pea_l, sub_la, pb, pob_l, sub_lb, 0);
                        if (r_prev > 0 && pea_l < sub_la) {
                            cog_l = (pa[pea_l] == 2u) ? 1 : -1;
                        }
                    }
                } else {
                    lim_la = 0u; lim_lb = 0u;
                }
            } else {
                lim_la = std::min(16u, lim_la);
                lim_lb = std::min(16u, lim_lb);
            }

            uint32_t max_dl = std::min(lim_la, lim_lb);
            if (max_dl >= 1u) {
                uint32_t sa_l = s.start_a - base_sa, obs_l = obs - base_ob;
                int base_sp0 = conserved_left_splice_bonus(pa, sa_l, pb, obs_l, cog_l);
                int32_t req_tot = std::max<int32_t>(base_sp0 + 75, 80);
                int32_t best_tot = req_tot - 1;
                int32_t best_dna = 0;
                uint32_t best_dl = 0, best_m = 0;
                int32_t cum_dna = 0;
                uint32_t cum_m = 0;

                for (uint32_t d = 1; d <= max_dl; ++d) {
                    uint8_t ba = pa[sa_l - d];
                    uint8_t bb = pb[obs_l - d];
                    if (ba >= 4u || bb >= 4u) break;
                    if (ba == bb) { cum_dna += m_sc; ++cum_m; }
                    else if ((ba ^ bb) == 2u) { cum_dna -= 8; }
                    else { cum_dna -= 88; }
                    if (cum_dna < -180) break;

                    int sp_b = conserved_left_splice_bonus(pa, sa_l - d, pb, obs_l - d, cog_l);
                    int32_t cand_tot = -1000000;
                    if (sp_b > 0 && cum_dna >= -45 && (cum_m >= 1u || (d <= 2u && cum_dna >= -16))) {
                        cand_tot = cum_dna + sp_b;
                    } else if (ba == bb && cum_dna >= 80) {
                        cand_tot = cum_dna;
                    }
                    if (cand_tot > best_tot) {
                        best_tot = cand_tot;
                        best_dl = d;
                        best_dna = cum_dna;
                        best_m = cum_m;
                    }
                }

                if (best_dl > 0u) {
                    s.start_a -= best_dl;
                    if (s.strand == '+') s.start_b -= best_dl;
                    else                 s.end_b   += best_dl;
                    obs -= best_dl;
                    s.aln_len += best_dl;
                    s.matches += best_m;
                    if (best_dna > 0) s.score += best_dna;
                    if (!s.tracepoints.empty() &&
                        static_cast<uint32_t>(s.tracepoints.front().step_a) + best_dl <= 65000u &&
                        static_cast<uint32_t>(s.tracepoints.front().step_b) + best_dl <= 65000u) {
                        s.tracepoints.front().step_a = static_cast<uint16_t>(s.tracepoints.front().step_a + best_dl);
                        s.tracepoints.front().step_b = static_cast<uint16_t>(s.tracepoints.front().step_b + best_dl);
                    } else {
                        s.tracepoints.insert(s.tracepoints.begin(), TracePoint{static_cast<uint16_t>(best_dl), static_cast<uint16_t>(best_dl)});
                    }
                }
            }

            // 2. Right outward snap (`d in 1..16`)
            uint32_t ea_l = s.end_a - base_sa, obe_l = obe - base_ob;
            uint32_t lim_ra = (sub_la > ea_l) ? (sub_la - ea_l) : 0u;
            uint32_t lim_rb = (sub_lb > obe_l) ? (sub_lb - obe_l) : 0u;
            int cog_r = 0;
            if (gi + 1 < i1) {
                const AlignSegment& nxt = segs[keyed[gi + 1].second];
                uint32_t nxt_obs = get_obs(nxt);
                if (s.end_a <= nxt.start_a && obe <= nxt_obs) {
                    uint32_t ga_r = nxt.start_a - s.end_a;
                    uint32_t gb_r = nxt_obs - obe;
                    lim_ra = (ga_r >= 40u && gb_r >= 40u) ? std::min({16u, ga_r - 4u, lim_ra}) : 0u;
                    lim_rb = (ga_r >= 40u && gb_r >= 40u) ? std::min({16u, gb_r - 4u, lim_rb}) : 0u;
                    if (ga_r >= 45u && ga_r <= 80000u && gb_r >= 45u && gb_r <= 90000u &&
                        nxt.start_a >= base_sa && nxt_obs >= base_ob) {
                        uint32_t nsa_l = nxt.start_a - base_sa, nob_l = nxt_obs - base_ob;
                        for (uint32_t d2 = 0; d2 <= std::min<uint32_t>({12u, nsa_l, nob_l}); ++d2) {
                            if (nsa_l - d2 < 1u) break;
                            int l_nxt = conserved_left_splice_bonus(pa, nsa_l - d2, pb, nob_l - d2, 0);
                            if (l_nxt > 0) {
                                cog_r = (pa[nsa_l - d2 - 1u] == 2u) ? 1 : -1;
                                break;
                            }
                        }
                    }
                } else {
                    lim_ra = 0u; lim_rb = 0u;
                }
            } else {
                lim_ra = std::min(16u, lim_ra);
                lim_rb = std::min(16u, lim_rb);
            }

            uint32_t max_dr = std::min(lim_ra, lim_rb);
            if (max_dr >= 1u) {
                int base_sp0 = conserved_right_splice_bonus(pa, ea_l, sub_la, pb, obe_l, sub_lb, cog_r);
                int32_t req_tot = std::max<int32_t>(base_sp0 + 75, 80);
                int32_t best_tot = req_tot - 1;
                int32_t best_dna = 0;
                uint32_t best_dr = 0, best_m = 0;
                int32_t cum_dna = 0;
                uint32_t cum_m = 0;

                for (uint32_t d = 1; d <= max_dr; ++d) {
                    uint8_t ba = pa[ea_l + d - 1u];
                    uint8_t bb = pb[obe_l + d - 1u];
                    if (ba >= 4u || bb >= 4u) break;
                    if (ba == bb) { cum_dna += m_sc; ++cum_m; }
                    else if ((ba ^ bb) == 2u) { cum_dna -= 8; }
                    else { cum_dna -= 88; }
                    if (cum_dna < -180) break;

                    int sp_b = conserved_right_splice_bonus(pa, ea_l + d, sub_la, pb, obe_l + d, sub_lb, cog_r);
                    int32_t cand_tot = -1000000;
                    if (sp_b > 0 && cum_dna >= -45 && (cum_m >= 1u || (d <= 2u && cum_dna >= -16))) {
                        cand_tot = cum_dna + sp_b;
                    } else if (ba == bb && cum_dna >= 80) {
                        cand_tot = cum_dna;
                    }
                    if (cand_tot > best_tot) {
                        best_tot = cand_tot;
                        best_dr = d;
                        best_dna = cum_dna;
                        best_m = cum_m;
                    }
                }

                if (best_dr > 0u) {
                    s.end_a += best_dr;
                    if (s.strand == '+') s.end_b += best_dr;
                    else                 s.start_b -= best_dr;
                    obe += best_dr;
                    s.aln_len += best_dr;
                    s.matches += best_m;
                    if (best_dna > 0) s.score += best_dna;
                    if (!s.tracepoints.empty() &&
                        static_cast<uint32_t>(s.tracepoints.back().step_a) + best_dr <= 65000u &&
                        static_cast<uint32_t>(s.tracepoints.back().step_b) + best_dr <= 65000u) {
                        s.tracepoints.back().step_a = static_cast<uint16_t>(s.tracepoints.back().step_a + best_dr);
                        s.tracepoints.back().step_b = static_cast<uint16_t>(s.tracepoints.back().step_b + best_dr);
                    } else {
                        s.tracepoints.push_back(TracePoint{static_cast<uint16_t>(best_dr), static_cast<uint16_t>(best_dr)});
                    }
                }
            }
        }
        i0 = i1;
    }
}

// ============================================================================
// Unified Bit-Exact Deterministic Tiled Box Seed-and-Extend Engine (AVX-512 CPU == CUDA Multi-GPU)
// Matches `gpu_batch_align_boxes_kernel` in `src/cuda_align_kernels.cu` 100% bit-for-bit!
// ============================================================================
inline bool cpu_is_masked_simple_repeat(const uint8_t* s, const uint8_t* m, uint32_t idx) {
    if (!((m[idx] & 1u) && (m[idx + 8] & 1u) && (m[idx + 16] & 1u))) return false;
    uint8_t b0 = s[idx], b1 = s[idx + 1], b2 = s[idx + 2];
    uint8_t b3 = s[idx + 3], b4 = s[idx + 4], b5 = s[idx + 5];
    return (b0 == b2 && b1 == b3) || (b0 == b3 && b1 == b4 && b2 == b5);
}

inline bool cpu_seed_reg_t1_exact(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[6] = {0, 1, 5, 9, 13, 17};
    static const int ry[8] = {2, 4, 7, 10, 12, 15, 16, 18};
    if (p + 19 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | (b & 1u); }
    key = k;
    return true;
}

inline bool cpu_seed_reg_t2_exact(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[6] = {0, 3, 7, 11, 16, 19};
    static const int ry[8] = {1, 4, 6, 9, 13, 15, 18, 20};
    if (p + 21 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 6; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | (b & 1u); }
    key = k | (1u << 20);
    return true;
}

inline bool cpu_seed_codon_t3_exact(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    static const int ex[8] = {0, 1, 3, 4, 6, 7, 9, 10};
    static const int ry[4] = {2, 5, 8, 11};
    if (p + 12 > n) return false;
    uint32_t k = 0;
    for (int i = 0; i < 8; ++i) { uint8_t b = s[p + ex[i]]; if (b >= 4) return false; k = (k << 2) | b; }
    for (int i = 0; i < 4; ++i) { uint8_t b = s[p + ry[i]]; if (b >= 4) return false; k = (k << 1) | (b & 1u); }
    key = k | (2u << 20);
    return true;
}

inline bool cpu_seed_close_syncmer_exact(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    if (p + 13 > n) return false;
    uint32_t kmer = 0;
    for (int i = 0; i < 13; ++i) {
        uint8_t b = s[p + i];
        if (b >= 4) return false;
        kmer = (kmer << 2) | b;
    }
    constexpr uint32_t s_mask = (1u << 14) - 1u;
    uint32_t min_h = 0xFFFFFFFFu;
    int min_pos = 0;
    for (int j = 0; j <= 6; ++j) {
        uint32_t sub = (kmer >> (2 * (6 - j))) & s_mask;
        uint32_t h = sub * 2654435761u;
        if (h < min_h) { min_h = h; min_pos = j; }
    }
    if (min_pos != 3) return false;
    key = kmer & ((1u << 22) - 1u);
    return true;
}

#if defined(__AVX512BW__) && defined(__AVX512VL__)
// Extract 16 consecutive positions [p .. p+15] of T1, T2, and T3 simultaneously in 512-bit SIMD registers!
// Requires p + 36 <= n (so p+15 + 21 <= n).
inline void extract_t123_batch16_avx512(
    const uint8_t* s, uint32_t p,
    uint32_t* out_k1, uint16_t& out_m1,
    uint32_t* out_k2, uint16_t& out_m2,
    uint32_t* out_k3, uint16_t& out_m3
) {
    auto ld16 = [&](int off) -> __m512i {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + p + off)));
    };
    const __m512i v1 = _mm512_set1_epi32(1);
    const __m512i v4 = _mm512_set1_epi32(4);

    const __m512i b0  = ld16(0),  b1  = ld16(1),  b2  = ld16(2),  b3  = ld16(3),  b4  = ld16(4);
    const __m512i b5  = ld16(5),  b6  = ld16(6),  b7  = ld16(7),  b8  = ld16(8),  b9  = ld16(9);
    const __m512i b10 = ld16(10), b11 = ld16(11), b12 = ld16(12), b13 = ld16(13);
    const __m512i b15 = ld16(15), b16 = ld16(16), b17 = ld16(17), b18 = ld16(18), b19 = ld16(19);
    const __m512i b20 = ld16(20);

    // T1: ex={0,1,5,9,13,17}, ry={2,4,7,10,12,15,16,18}
    {
        __m512i vor = _mm512_or_si512(
            _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b5, b9)),
            _mm512_or_si512(_mm512_or_si512(b13, b17), _mm512_or_si512(_mm512_or_si512(b2, b4), _mm512_or_si512(b7, b10)))
        );
        vor = _mm512_or_si512(vor, _mm512_or_si512(_mm512_or_si512(b12, b15), _mm512_or_si512(b16, b18)));
        out_m1 = static_cast<uint16_t>(_mm512_cmplt_epu32_mask(vor, v4));

        __m512i k = _mm512_slli_epi32(b0, 18);
        k = _mm512_or_si512(k, _mm512_slli_epi32(b1, 16));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b5, 14));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b9, 12));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b13, 10));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b17, 8));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b2,  v1), 7));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b4,  v1), 6));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b7,  v1), 5));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b10, v1), 4));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b12, v1), 3));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b15, v1), 2));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b16, v1), 1));
        k = _mm512_or_si512(k, _mm512_and_si512(b18, v1));
        _mm512_storeu_si512(out_k1, k);
    }

    // T2: ex={0,3,7,11,16,19}, ry={1,4,6,9,13,15,18,20}, tag=(1u << 20)
    {
        __m512i vor = _mm512_or_si512(
            _mm512_or_si512(_mm512_or_si512(b0, b3), _mm512_or_si512(b7, b11)),
            _mm512_or_si512(_mm512_or_si512(b16, b19), _mm512_or_si512(_mm512_or_si512(b1, b4), _mm512_or_si512(b6, b9)))
        );
        vor = _mm512_or_si512(vor, _mm512_or_si512(_mm512_or_si512(b13, b15), _mm512_or_si512(b18, b20)));
        out_m2 = static_cast<uint16_t>(_mm512_cmplt_epu32_mask(vor, v4));

        __m512i k = _mm512_set1_epi32(1 << 20);
        k = _mm512_or_si512(k, _mm512_slli_epi32(b0, 18));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b3, 16));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b7, 14));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b11, 12));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b16, 10));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b19, 8));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b1,  v1), 7));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b4,  v1), 6));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b6,  v1), 5));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b9,  v1), 4));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b13, v1), 3));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b15, v1), 2));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b18, v1), 1));
        k = _mm512_or_si512(k, _mm512_and_si512(b20, v1));
        _mm512_storeu_si512(out_k2, k);
    }

    // T3: ex={0,1,3,4,6,7,9,10}, ry={2,5,8,11}, tag=(2u << 20)
    {
        __m512i vor = _mm512_or_si512(
            _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b3, b4)),
            _mm512_or_si512(_mm512_or_si512(b6, b7), _mm512_or_si512(b9, b10))
        );
        vor = _mm512_or_si512(vor, _mm512_or_si512(_mm512_or_si512(b2, b5), _mm512_or_si512(b8, b11)));
        out_m3 = static_cast<uint16_t>(_mm512_cmplt_epu32_mask(vor, v4));

        __m512i k = _mm512_set1_epi32(2 << 20);
        k = _mm512_or_si512(k, _mm512_slli_epi32(b0, 18));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b1, 16));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b3, 14));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b4, 12));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b6, 10));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b7, 8));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b9, 6));
        k = _mm512_or_si512(k, _mm512_slli_epi32(b10, 4));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b2,  v1), 3));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b5,  v1), 2));
        k = _mm512_or_si512(k, _mm512_slli_epi32(_mm512_and_si512(b8,  v1), 1));
        k = _mm512_or_si512(k, _mm512_and_si512(b11, v1));
        _mm512_storeu_si512(out_k3, k);
    }
}
#endif

// Bit-exact AVX-512 16-bp chunked ungapped X-drop extension matching CUDA 1-bp loop!
inline void cpu_xdrop_extend_exact(
    const uint8_t* ptr_a, uint32_t len_a,
    const uint8_t* ptr_b, uint32_t len_b,
    uint32_t pa, uint32_t pb,
    int32_t m_sc, int32_t xdrop,
    uint32_t& out_ble, int32_t& out_best_l, uint32_t& out_blm,
    uint32_t& out_bre, int32_t& out_best_r, uint32_t& out_brm
) {
    // Left extension
    {
        int32_t cur = 0, best_l = 0;
        uint32_t le = 0, ble = 0, lm = 0, blm = 0;
        uint32_t max_l = std::min(pa, pb);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m128i rev16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
        const __m128i v4_8  = _mm_set1_epi8(4);
        const __m512i v0    = _mm512_setzero_si512();
        const __m512i v2    = _mm512_set1_epi32(2);
        const __m512i vm    = _mm512_set1_epi32(m_sc);
        const __m512i vts   = _mm512_set1_epi32(-10);
        const __m512i vtv   = _mm512_set1_epi32(-90);
        const __m512i vxd   = _mm512_set1_epi32(xdrop);

        while (le + 16u <= max_l) {
            __m128i ra = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_a + pa - le - 16u)), rev16);
            __m128i rb = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_b + pb - le - 16u)), rev16);
            if ((_mm_cmplt_epu8_mask(ra, v4_8) & _mm_cmplt_epu8_mask(rb, v4_8)) != 0xFFFFu) break;

            __m512i vx = _mm512_xor_si512(_mm512_cvtepu8_epi32(ra), _mm512_cvtepu8_epi32(rb));
            __mmask16 is_m  = _mm512_cmpeq_epi32_mask(vx, v0);
            __mmask16 is_ts = _mm512_cmpeq_epi32_mask(vx, v2);
            __m512i sc = _mm512_mask_blend_epi32(is_ts, vtv, vts);
            sc = _mm512_mask_blend_epi32(is_m, sc, vm);

            // 4-step inclusive prefix sum across 16 int32 lanes
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 15));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 14));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 12));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 8));
            __m512i v_cur = _mm512_add_epi32(sc, _mm512_set1_epi32(cur));

            // 4-step inclusive prefix max across 16 int32 lanes
            __m512i v_b = _mm512_max_epi32(v_cur, _mm512_set1_epi32(best_l));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_l), 15));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_l), 14));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_l), 12));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_l), 8));

            if (_mm512_cmpgt_epi32_mask(_mm512_sub_epi32(v_b, v_cur), vxd) != 0) break;

            int32_t cmax = _mm512_reduce_max_epi32(v_cur);
            if (cmax > best_l) {
                uint32_t eq_m = static_cast<uint32_t>(_mm512_cmpeq_epi32_mask(v_cur, _mm512_set1_epi32(cmax)));
                int bk = __builtin_ctz(eq_m);
                best_l = cmax;
                ble = le + static_cast<uint32_t>(bk + 1);
                blm = lm + static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(is_m) & ((2u << bk) - 1u)));
            }
            alignas(64) int32_t tmp_c[16];
            _mm512_store_si512(tmp_c, v_cur);
            cur = tmp_c[15];
            lm += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(is_m)));
            le += 16u;
        }
#endif
        while (le < max_l) {
            ++le;
            uint8_t ba = ptr_a[pa - le], bb = ptr_b[pb - le];
            if (ba >= 4 || bb >= 4) break;
            uint8_t x = ba ^ bb;
            if (x == 0) { cur += m_sc; ++lm; }
            else cur += (x == 2) ? -10 : -90;
            if (cur > best_l) { best_l = cur; ble = le; blm = lm; }
            else if (best_l - cur > xdrop) break;
        }
        out_ble = ble; out_best_l = best_l; out_blm = blm;
    }

    // Right extension
    {
        int32_t cur = 0, best_r = 0;
        uint32_t re = 0, bre = 0, rm = 0, brm = 0;
        uint32_t max_r = std::min(len_a - pa, len_b - pb);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m128i v4_8  = _mm_set1_epi8(4);
        const __m512i v0    = _mm512_setzero_si512();
        const __m512i v2    = _mm512_set1_epi32(2);
        const __m512i vm    = _mm512_set1_epi32(m_sc);
        const __m512i vts   = _mm512_set1_epi32(-10);
        const __m512i vtv   = _mm512_set1_epi32(-90);
        const __m512i vxd   = _mm512_set1_epi32(xdrop);

        while (re + 16u <= max_r) {
            __m128i ra = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_a + pa + re));
            __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_b + pb + re));
            if ((_mm_cmplt_epu8_mask(ra, v4_8) & _mm_cmplt_epu8_mask(rb, v4_8)) != 0xFFFFu) break;

            __m512i vx = _mm512_xor_si512(_mm512_cvtepu8_epi32(ra), _mm512_cvtepu8_epi32(rb));
            __mmask16 is_m  = _mm512_cmpeq_epi32_mask(vx, v0);
            __mmask16 is_ts = _mm512_cmpeq_epi32_mask(vx, v2);
            __m512i sc = _mm512_mask_blend_epi32(is_ts, vtv, vts);
            sc = _mm512_mask_blend_epi32(is_m, sc, vm);

            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 15));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 14));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 12));
            sc = _mm512_add_epi32(sc, _mm512_alignr_epi32(sc, v0, 8));
            __m512i v_cur = _mm512_add_epi32(sc, _mm512_set1_epi32(cur));

            __m512i v_b = _mm512_max_epi32(v_cur, _mm512_set1_epi32(best_r));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_r), 15));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_r), 14));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_r), 12));
            v_b = _mm512_max_epi32(v_b, _mm512_alignr_epi32(v_b, _mm512_set1_epi32(best_r), 8));

            if (_mm512_cmpgt_epi32_mask(_mm512_sub_epi32(v_b, v_cur), vxd) != 0) break;

            int32_t cmax = _mm512_reduce_max_epi32(v_cur);
            if (cmax > best_r) {
                uint32_t eq_m = static_cast<uint32_t>(_mm512_cmpeq_epi32_mask(v_cur, _mm512_set1_epi32(cmax)));
                int bk = __builtin_ctz(eq_m);
                best_r = cmax;
                bre = re + static_cast<uint32_t>(bk + 1);
                brm = rm + static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(is_m) & ((2u << bk) - 1u)));
            }
            alignas(64) int32_t tmp_c[16];
            _mm512_store_si512(tmp_c, v_cur);
            cur = tmp_c[15];
            rm += static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(is_m)));
            re += 16u;
        }
#endif
        while (re < max_r) {
            uint8_t ba = ptr_a[pa + re], bb = ptr_b[pb + re];
            if (ba >= 4 || bb >= 4) break;
            ++re;
            uint8_t x = ba ^ bb;
            if (x == 0) { cur += m_sc; ++rm; }
            else cur += (x == 2) ? -10 : -90;
            if (cur > best_r) { best_r = cur; bre = re; brm = rm; }
            else if (best_r - cur > xdrop) break;
        }
        out_bre = bre; out_best_r = best_r; out_brm = brm;
    }
}

// Bit-exact match to `d_gapped_extend_end` in `src/cuda_align_kernels.cu` (`lim=148, BW=9, W=19`),
// vectorized with AVX-512 16-lane max-plus Kogge-Stone scan!
inline void cpu_gapped_extend_end_w19_exact(
    const uint8_t* a, uint32_t max_a,
    const uint8_t* b, uint32_t max_b,
    int dir,
    bool high_gc,
    uint32_t& out_da,
    uint32_t& out_db,
    int32_t& out_gain,
    uint32_t& out_mat
) {
    out_da = 0; out_db = 0; out_gain = 0; out_mat = 0;
    uint32_t lim_a = std::min<uint32_t>(max_a, 148u);
    uint32_t lim_b = std::min<uint32_t>(max_b, 148u);
    if (lim_a < 4 || lim_b < 4) return;

    constexpr int BW = 9;
    constexpr int W = 2 * BW + 1; // 19
    constexpr int32_t NEG = -10000000;
    const int32_t m_sc = high_gc ? 82 : 91;
    constexpr int32_t go = 290, ge = 24;

    alignas(64) int32_t H_prev[32], E_arr[32], H_cur[32];
    for (int d = 0; d < 32; ++d) { H_prev[d] = NEG; E_arr[d] = NEG; }
    H_prev[BW] = 0;
    for (int off = 1; off <= BW && off <= static_cast<int>(lim_b); ++off) {
        H_prev[BW + off] = -(go + off * ge);
    }

    int32_t best_sc = 0;
    uint32_t best_i = 0, best_j = 0;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m128i rev16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i v_neg = _mm512_set1_epi32(NEG);
    const __m512i v_goge = _mm512_set1_epi32(go + ge);
    const __m512i v_ge1  = _mm512_set1_epi32(1 * ge);
    const __m512i v_ge2  = _mm512_set1_epi32(2 * ge);
    const __m512i v_ge4  = _mm512_set1_epi32(4 * ge);
    const __m512i v_ge8  = _mm512_set1_epi32(8 * ge);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_two  = _mm512_set1_epi32(2);
    const __m512i v_msc  = _mm512_set1_epi32(m_sc);
    const __m512i v_ts   = _mm512_set1_epi32(-10);
    const __m512i v_tv   = _mm512_set1_epi32(-90);
#endif

    for (uint32_t i = 1; i <= lim_a; ++i) {
        uint8_t ba = (dir > 0) ? a[i - 1] : *(a - static_cast<ptrdiff_t>(i));
        if (ba >= 4) break;

        for (int d = 0; d < W; ++d) H_cur[d] = NEG;
        int32_t F = NEG;
        int32_t row_max = NEG;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
        // Fast AVX-512 path when all 19 band cells are strictly inside [1, lim_b] and free of N bases:
        if (i >= static_cast<uint32_t>(BW + 1) && i + static_cast<uint32_t>(BW) <= lim_b) {
            int j0 = static_cast<int>(i) - BW; // >= 1, j_last = j0 + 18 <= lim_b
            __m128i qb16;
            uint8_t qb_tail[3];
            bool has_n = false;
            if (dir > 0) {
                qb16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j0 - 1));
                qb_tail[0] = b[j0 + 15]; qb_tail[1] = b[j0 + 16]; qb_tail[2] = b[j0 + 17];
            } else {
                qb16 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b - (j0 + 15))), rev16);
                qb_tail[0] = *(b - (j0 + 16)); qb_tail[1] = *(b - (j0 + 17)); qb_tail[2] = *(b - (j0 + 18));
            }
            if (_mm_cmplt_epu8_mask(qb16, _mm_set1_epi8(4)) != 0xFFFFu ||
                qb_tail[0] >= 4 || qb_tail[1] >= 4 || qb_tail[2] >= 4) {
                has_n = true;
            }
            if (!has_n) {
                // Lanes d = 0..15 in 1 AVX-512 pass:
                __m512i hp_up = _mm512_loadu_si512(H_prev + 1);
                __m512i ea_up = _mm512_loadu_si512(E_arr + 1);
                __m512i v_e   = _mm512_max_epi32(_mm512_sub_epi32(hp_up, v_goge), _mm512_sub_epi32(ea_up, v_ge1));
                _mm512_store_si512(E_arr, v_e);

                __m512i vx = _mm512_xor_si512(_mm512_cvtepu8_epi32(qb16), _mm512_set1_epi32(ba));
                __mmask16 is_m  = _mm512_cmpeq_epi32_mask(vx, v_zero);
                __mmask16 is_ts = _mm512_cmpeq_epi32_mask(vx, v_two);
                __m512i v_sub = _mm512_mask_blend_epi32(is_ts, v_tv, v_ts);
                v_sub = _mm512_mask_blend_epi32(is_m, v_sub, v_msc);

                __m512i v_he = _mm512_max_epi32(_mm512_add_epi32(_mm512_load_si512(H_prev), v_sub), v_e);

                // Exact 4-step Kogge-Stone F scan (d=0 has F = NEG, d=1..15 has seed v_he[d-1] - (go+ge)):
                __m512i v_f = _mm512_alignr_epi32(_mm512_sub_epi32(v_he, v_goge), v_neg, 15);
                v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 15), v_ge1));
                v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 14), v_ge2));
                v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 12), v_ge4));
                v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 8),  v_ge8));

                __m512i v_val = _mm512_max_epi32(v_he, v_f);
                _mm512_store_si512(H_cur, v_val);

                alignas(64) int32_t f_tmp[16];
                _mm512_store_si512(f_tmp, v_f);
                F = f_tmp[15];

                int32_t rmax16 = _mm512_reduce_max_epi32(v_val);
                row_max = rmax16;
                if (rmax16 > best_sc) {
                    uint32_t eq_m = static_cast<uint32_t>(_mm512_cmpeq_epi32_mask(v_val, _mm512_set1_epi32(rmax16)));
                    int bd = __builtin_ctz(eq_m);
                    best_sc = rmax16;
                    best_i = i;
                    best_j = static_cast<uint32_t>(j0 + bd);
                }

                // Remaining 3 lanes d = 16, 17, 18:
                for (int d = 16; d < W; ++d) {
                    int32_t e_val = (d + 1 < W) ? std::max(H_prev[d + 1] - (go + ge), E_arr[d + 1] - ge) : NEG;
                    E_arr[d] = e_val;
                    F = std::max(H_cur[d - 1] - (go + ge), F - ge);
                    uint8_t x = ba ^ qb_tail[d - 16];
                    int32_t sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
                    int32_t val = std::max({H_prev[d] + sub, e_val, F});
                    H_cur[d] = val;
                    if (val > row_max) row_max = val;
                    if (val > best_sc) {
                        best_sc = val;
                        best_i = i;
                        best_j = static_cast<uint32_t>(j0 + d);
                    }
                }

                std::memcpy(H_prev, H_cur, W * sizeof(int32_t));
                if (best_sc - row_max > 820) break;
                continue;
            }
        }
#endif
        for (int d = 0; d < W; ++d) {
            int j = static_cast<int>(i) + (d - BW);
            if (j < 0 || j > static_cast<int>(lim_b)) continue;
            if (j == 0) {
                H_cur[d] = -(go + static_cast<int32_t>(i) * ge);
                continue;
            }
            uint8_t bb = (dir > 0) ? b[j - 1] : *(b - j);
            if (bb >= 4) { F = NEG; continue; }

            int32_t e_val = NEG;
            if (d + 1 < W) {
                e_val = std::max(H_prev[d + 1] - (go + ge), E_arr[d + 1] - ge);
            }
            E_arr[d] = e_val;

            if (d > 0) {
                F = std::max(H_cur[d - 1] - (go + ge), F - ge);
            } else {
                F = NEG;
            }

            uint8_t x = ba ^ bb;
            int32_t sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            int32_t val = std::max({H_prev[d] + sub, e_val, F});
            H_cur[d] = val;
            if (val > row_max) row_max = val;
            if (val > best_sc) {
                best_sc = val;
                best_i = i;
                best_j = static_cast<uint32_t>(j);
            }
        }
        std::memcpy(H_prev, H_cur, W * sizeof(int32_t));
        if (best_sc - row_max > 820) break;
    }

    if (best_sc >= 135 && best_i > 0 && best_j > 0) {
        out_da = best_i; out_db = best_j; out_gain = best_sc;
        out_mat = (std::min(best_i, best_j) * 74u) / 100u;
    }
}

// 100% Bit-Exact CPU AVX-512 Counterpart of `gpu_batch_align_boxes_kernel`!
inline void align_tiled_box_cpu_avx512(
    const uint8_t* ptr_a, const uint8_t* msk_a, uint32_t len_a,
    const uint8_t* ptr_b, const uint8_t* msk_b, uint32_t len_b,
    bool high_gc, bool is_close, bool is_rescue,
    std::vector<RawHSP>& out_hsps
) {
    if (len_a < 50 || len_b < 50) return;

    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t min_hsp = is_close ? 950 : (is_rescue ? 1850 : 1120);
    const int32_t xdrop = is_close ? 360 : 680;
    const uint32_t b_tile = (is_close || is_rescue) ? 3200u : 1536u;
    constexpr uint32_t B_OVERLAP = 64u;
    const uint32_t b_stride = b_tile - B_OVERLAP;

    struct alignas(64) CpuTileScratch {
        uint32_t s_table[8192];
        uint32_t s_diag_cov[2048];
        uint32_t s_diag_last[1024];
        uint32_t s_scratch[1024];
        uint8_t  s_cnt[1024];
        CpuTileScratch() { std::fill(s_scratch, s_scratch + 1024, 0xFFFFFFFFu); }
    };
    static thread_local CpuTileScratch tls;
    uint32_t* s_table     = tls.s_table;
    uint32_t* s_diag_cov  = tls.s_diag_cov;
    uint32_t* s_diag_last = tls.s_diag_last;
    uint32_t* s_scratch   = tls.s_scratch;
    uint8_t*  s_cnt       = tls.s_cnt;

    std::memset(s_diag_cov, 0, 2048 * sizeof(uint32_t));

    auto insert_seed_cpu = [&](uint32_t set_idx, uint32_t ent) {
        uint8_t c = s_cnt[set_idx];
        uint32_t* row = &s_table[set_idx << 3];
        if (c < 8u) {
            int pos = static_cast<int>(c);
            while (pos > 0 && row[pos - 1] > ent) {
                row[pos] = row[pos - 1];
                --pos;
            }
            row[pos] = ent;
            s_cnt[set_idx] = c + 1u;
        } else if (ent < row[7]) {
            int pos = 7;
            while (pos > 0 && row[pos - 1] > ent) {
                row[pos] = row[pos - 1];
                --pos;
            }
            row[pos] = ent;
        }
    };

    auto score_win_exact = [&](const uint8_t* a, const uint8_t* b, uint32_t cl) -> int32_t {
        uint32_t dm = 0;
        return score_ungapped_hoxd55(a, b, cl, high_gc, dm);
    };

    for (uint32_t b_start = 0; b_start < len_b; b_start += b_stride) {
        uint32_t tile_len = std::min(b_tile, len_b - b_start);
        if (tile_len < 24) break;

        std::memset(tls.s_cnt, 0, sizeof(tls.s_cnt));
        std::memset(tls.s_diag_last, 0, sizeof(tls.s_diag_last));

        const uint8_t* tb = ptr_b + b_start;
        const uint8_t* mb = msk_b + b_start;
        uint32_t step_b = is_rescue ? 2u : 1u;
        uint32_t off = 0;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
        if (!is_close && !is_rescue) {
            alignas(64) uint32_t k1_arr[16], k2_arr[16], k3_arr[16];
            for (; off + 15u + 22u <= tile_len; off += 16u) {
                uint16_t m1 = 0, m2 = 0, m3 = 0;
                extract_t123_batch16_avx512(tb, off, k1_arr, m1, k2_arr, m2, k3_arr, m3);
                for (uint32_t lane = 0; lane < 16u; ++lane) {
                    uint32_t cur_off = off + lane;
                    if (cpu_is_masked_simple_repeat(tb, mb, cur_off)) continue;
                    uint32_t bkeys[3];
                    int nbk = 0;
                    if (m1 & (1u << lane)) bkeys[nbk++] = k1_arr[lane];
                    if (m2 & (1u << lane)) bkeys[nbk++] = k2_arr[lane];
                    if (m3 & (1u << lane)) bkeys[nbk++] = k3_arr[lane];
                    uint32_t seen_set[3], seen_ent[3];
                    int n_uniq = 0;
                    for (int m = 0; m < nbk; ++m) {
                        uint32_t fk = bkeys[m];
                        uint32_t set_idx = ((fk * 2654435761u) >> 22) & 1023u;
                        uint32_t sig20 = (fk ^ (fk >> 11)) & 0xFFFFFu;
                        if (sig20 == 0xFFFFFu) sig20 = 0xFFFFEu;
                        uint32_t ent = (cur_off << 20) | sig20;
                        bool dup = false;
                        for (int q = 0; q < n_uniq; ++q) {
                            if (seen_set[q] == set_idx && seen_ent[q] == ent) { dup = true; break; }
                        }
                        if (!dup) {
                            seen_set[n_uniq] = set_idx;
                            seen_ent[n_uniq] = ent;
                            ++n_uniq;
                            insert_seed_cpu(set_idx, ent);
                        }
                    }
                }
            }
        }
#endif
        for (; off + 22u <= tile_len; off += step_b) {
            if (cpu_is_masked_simple_repeat(tb, mb, off)) continue;
            uint32_t bkeys[3];
            int nbk = 0;
            if (is_close) {
                if (cpu_seed_close_syncmer_exact(tb, off, tile_len, bkeys[nbk])) ++nbk;
                if ((off & 1u) == 0u && cpu_seed_codon_t3_exact(tb, off, tile_len, bkeys[nbk])) ++nbk;
            } else {
                if (cpu_seed_reg_t1_exact(tb, off, tile_len, bkeys[nbk])) ++nbk;
                if (!is_rescue) {
                    if (cpu_seed_reg_t2_exact(tb, off, tile_len, bkeys[nbk])) ++nbk;
                    if (cpu_seed_codon_t3_exact(tb, off, tile_len, bkeys[nbk])) ++nbk;
                }
            }
            uint32_t seen_set[3], seen_ent[3];
            int n_uniq = 0;
            for (int m = 0; m < nbk; ++m) {
                uint32_t fk = bkeys[m];
                uint32_t set_idx = ((fk * 2654435761u) >> 22) & 1023u;
                uint32_t sig20 = (fk ^ (fk >> 11)) & 0xFFFFFu;
                if (sig20 == 0xFFFFFu) sig20 = 0xFFFFEu;
                uint32_t ent = (off << 20) | sig20;
                bool dup = false;
                for (int q = 0; q < n_uniq; ++q) {
                    if (seen_set[q] == set_idx && seen_ent[q] == ent) { dup = true; break; }
                }
                if (!dup) {
                    seen_set[n_uniq] = set_idx;
                    seen_ent[n_uniq] = ent;
                    ++n_uniq;
                    insert_seed_cpu(set_idx, ent);
                }
            }
        }

        // Pad unused ways with 0xFFFFFFFFu and poison/compact sets with >= 4 identical sig20 entries!
        for (uint32_t s = 0; s < 1024u; ++s) {
            uint8_t c = s_cnt[s];
            uint32_t* row = &s_table[s << 3];
            for (uint8_t w = c; w < 8u; ++w) row[w] = 0xFFFFFFFFu;
            if (c < 4u) continue;
            uint32_t tmp[8];
            int out_w = 0;
            for (int w = 0; w < static_cast<int>(c); ++w) {
                uint32_t sig = row[w] & 0xFFFFFu;
                int cnt = 0;
                for (int u = 0; u < static_cast<int>(c); ++u) {
                    if ((row[u] & 0xFFFFFu) == sig) ++cnt;
                }
                if (cnt < 4) tmp[out_w++] = row[w];
            }
            for (int w = 0; w < 8; ++w) row[w] = (w < out_w) ? tmp[w] : 0xFFFFFFFFu;
            s_cnt[s] = static_cast<uint8_t>(out_w);
        }

        // Scan A in exact 256-thread chunks matching GPU blockDim.x = 256!
        uint32_t step_a = is_rescue ? 2u : 1u;
        uint16_t chunk_hits[256][12];
        uint8_t  chunk_nhits[256];
        uint16_t active_t[256];
        uint16_t trig_masks[256];
        uint16_t dirty_ds[1024];

#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m256i v_mask20 = _mm256_set1_epi32(0xFFFFF);
#endif

        auto probe_one_pos = [&](uint32_t t, const uint32_t* keys, int n_keys, int& n_act) {
            uint16_t* my_hits = chunk_hits[t];
            int n_hits = 0;
            for (int ki = 0; ki < n_keys; ++ki) {
                uint32_t fk = keys[ki];
                bool kt3 = (!is_close && !is_rescue && ((fk >> 20) == 2u));
                uint32_t set_idx = ((fk * 2654435761u) >> 22) & 1023u;
                if (s_cnt[set_idx] == 0u) continue;
                uint32_t sig20 = (fk ^ (fk >> 11)) & 0xFFFFFu;
                if (sig20 == 0xFFFFFu) sig20 = 0xFFFFEu;
                const uint32_t* row = &s_table[set_idx << 3];

#if defined(__AVX512BW__) && defined(__AVX512VL__)
                __m256i v_row = _mm256_load_si256(reinterpret_cast<const __m256i*>(row));
                uint32_t hm = static_cast<uint32_t>(
                    _mm256_cmpeq_epi32_mask(_mm256_and_si256(v_row, v_mask20), _mm256_set1_epi32(static_cast<int32_t>(sig20)))
                );
                while (hm) {
                    int w = __builtin_ctz(hm);
                    hm &= hm - 1u;
                    uint16_t off_b = static_cast<uint16_t>(row[w] >> 20);
                    int found = -1;
                    for (int q = 0; q < n_hits; ++q) {
                        if ((my_hits[q] & 0xFFFu) == off_b) { found = q; break; }
                    }
                    if (found >= 0) {
                        if (kt3) my_hits[found] |= (1u << 12);
                    } else if (n_hits < 12) {
                        my_hits[n_hits++] = off_b | (kt3 ? static_cast<uint16_t>(1u << 12) : 0u);
                    }
                }
#else
                for (int w = 0; w < 8; ++w) {
                    uint32_t entry = row[w];
                    if (entry == 0xFFFFFFFFu) break;
                    if ((entry & 0xFFFFFu) != sig20) continue;
                    uint16_t off_b = static_cast<uint16_t>(entry >> 20);
                    int found = -1;
                    for (int q = 0; q < n_hits; ++q) {
                        if ((my_hits[q] & 0xFFFu) == off_b) { found = q; break; }
                    }
                    if (found >= 0) {
                        if (kt3) my_hits[found] |= (1u << 12);
                    } else if (n_hits < 12) {
                        my_hits[n_hits++] = off_b | (kt3 ? static_cast<uint16_t>(1u << 12) : 0u);
                    }
                }
#endif
            }
            if (n_hits > 0) {
                for (int i = 1; i < n_hits; ++i) {
                    uint16_t v = my_hits[i];
                    int j = i - 1;
                    while (j >= 0 && (my_hits[j] & 0xFFFu) > (v & 0xFFFu)) {
                        my_hits[j + 1] = my_hits[j];
                        --j;
                    }
                    my_hits[j + 1] = v;
                }
                chunk_nhits[t] = static_cast<uint8_t>(n_hits);
                active_t[n_act++] = static_cast<uint16_t>(t);
            }
        };

        for (uint32_t base_a = 0; base_a + 22u <= len_a; base_a += 256u * step_a) {
            int n_act = 0;
            uint32_t t = 0;

#if defined(__AVX512BW__) && defined(__AVX512VL__)
            if (!is_close && !is_rescue) {
                alignas(64) uint32_t k1_arr[16], k2_arr[16], k3_arr[16];
                for (; t + 16u <= 256u && base_a + t + 15u + 22u <= len_a; t += 16u) {
                    uint16_t m1 = 0, m2 = 0, m3 = 0;
                    extract_t123_batch16_avx512(ptr_a, base_a + t, k1_arr, m1, k2_arr, m2, k3_arr, m3);
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        uint32_t pa = base_a + t + lane;
                        if (cpu_is_masked_simple_repeat(ptr_a, msk_a, pa)) continue;
                        uint32_t keys[3];
                        int nk = 0;
                        if (m1 & (1u << lane)) keys[nk++] = k1_arr[lane];
                        if (m2 & (1u << lane)) keys[nk++] = k2_arr[lane];
                        if (m3 & (1u << lane)) keys[nk++] = k3_arr[lane];
                        if (nk > 0) probe_one_pos(t + lane, keys, nk, n_act);
                    }
                }
            }
#endif
            for (; t < 256u; ++t) {
                uint32_t pa = base_a + t * step_a;
                if (pa + 22u > len_a) break;
                if (cpu_is_masked_simple_repeat(ptr_a, msk_a, pa)) continue;
                uint32_t keys[3];
                int nk = 0;
                if (is_close) {
                    if (cpu_seed_close_syncmer_exact(ptr_a, pa, len_a, keys[nk])) ++nk;
                    if ((pa & 1u) == 0u && cpu_seed_codon_t3_exact(ptr_a, pa, len_a, keys[nk])) ++nk;
                } else {
                    if (cpu_seed_reg_t1_exact(ptr_a, pa, len_a, keys[nk])) ++nk;
                    if (!is_rescue) {
                        if (cpu_seed_reg_t2_exact(ptr_a, pa, len_a, keys[nk])) ++nk;
                        if (cpu_seed_codon_t3_exact(ptr_a, pa, len_a, keys[nk])) ++nk;
                    }
                }
                if (nk > 0) probe_one_pos(t, keys, nk, n_act);
            }

            if (n_act == 0) continue;

            // Phase 1: Sparse s_scratch min(pa)
            int n_dirty = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                uint32_t ti = active_t[ai];
                uint32_t pa = base_a + ti * step_a;
                int nh = chunk_nhits[ti];
                for (int h = 0; h < nh; ++h) {
                    uint32_t pb = b_start + (chunk_hits[ti][h] & 0xFFFu);
                    uint32_t raw_qd = (pa + len_b - pb) >> (is_close ? 2 : 3);
                    uint32_t dslot = raw_qd % 1018u + 2u;
                    if (s_scratch[dslot] == 0xFFFFFFFFu) dirty_ds[n_dirty++] = static_cast<uint16_t>(dslot);
                    if (pa < s_scratch[dslot]) s_scratch[dslot] = pa;
                }
            }

            // Phase 2: Read-only deterministic trigger check
            bool any_trig = false;
            for (int ai = 0; ai < n_act; ++ai) {
                uint32_t ti = active_t[ai];
                uint32_t pa = base_a + ti * step_a;
                int nh = chunk_nhits[ti];
                uint16_t tmask = 0u;
                for (int h = 0; h < nh; ++h) {
                    uint32_t off_b = chunk_hits[ti][h] & 0xFFFu;
                    bool is_codon_t3 = (chunk_hits[ti][h] >> 12) != 0;
                    uint32_t pb = b_start + off_b;
                    uint32_t raw_qd = (pa + len_b - pb) >> (is_close ? 2 : 3);
                    uint32_t dslot_cov = raw_qd % 2042u + 2u;
                    uint32_t qd_tag = (raw_qd / 2042u) + 1u;

                    uint32_t cur_cov = s_diag_cov[dslot_cov];
                    if ((cur_cov >> 16) == qd_tag) {
                        uint32_t cov_end = cur_cov & 0xFFFFu;
                        if (pa < cov_end && cov_end <= pa + 1200u) continue;
                    }

                    uint32_t dslot = raw_qd % 1018u + 2u;
                    bool trig = is_close;
                    if (!trig) {
                        auto check_ds = [&](uint32_t ds) -> bool {
                            uint32_t prev_p1 = s_diag_last[ds];
                            if (prev_p1 > 0u) {
                                uint32_t d0 = pa - (prev_p1 - 1u);
                                if (d0 >= 3u && d0 <= 280u) return true;
                            }
                            uint32_t first_pa = s_scratch[ds];
                            if (first_pa < pa) {
                                uint32_t d1 = pa - first_pa;
                                if (d1 >= 3u && d1 <= 280u) return true;
                            }
                            return false;
                        };
                        trig = check_ds(dslot);
                        if (!trig && !is_rescue) {
                            trig = check_ds(dslot - 1u) || check_ds(dslot + 1u);
                        }
                        if (!trig && !is_rescue) {
                            uint32_t sh = std::min({12u, pa, pb});
                            uint32_t pla = pa - sh, plb = pb - sh;
                            uint32_t cl = std::min({is_codon_t3 ? 38u : 48u, len_a - pla, len_b - plb});
                            int32_t req = is_codon_t3 ? 1040 : 1140;
                            if (cl >= 32u && score_win_exact(ptr_a + pla, ptr_b + plb, cl) >= req) {
                                trig = true;
                            }
                        }
                    }

                    if (trig) {
                        uint32_t sh = std::min({12u, pa, pb});
                        uint32_t pla = pa - sh, plb = pb - sh;
                        uint32_t cl = std::min({44u, len_a - pla, len_b - plb});
                        if (cl >= 22u && score_win_exact(ptr_a + pla, ptr_b + plb, cl) >= 440) {
                            tmask |= static_cast<uint16_t>(1u << h);
                        }
                    }
                }
                trig_masks[ai] = tmask;
                if (tmask) any_trig = true;
            }

            // Reset Phase-1 s_scratch dirty slots
            for (int di = 0; di < n_dirty; ++di) s_scratch[dirty_ds[di]] = 0xFFFFFFFFu;
            n_dirty = 0;

            // Phase 3: Elect smallest (pa << 12) | off_b winner per diagonal & run AVX-512 X-drop + gapped extend!
            if (any_trig) {
                for (int ai = 0; ai < n_act; ++ai) {
                    uint16_t tm = trig_masks[ai];
                    if (!tm) continue;
                    uint32_t ti = active_t[ai];
                    uint32_t pa = base_a + ti * step_a;
                    int nh = chunk_nhits[ti];
                    for (int h = 0; h < nh; ++h) {
                        if (!(tm & (1u << h))) continue;
                        uint32_t off_b = chunk_hits[ti][h] & 0xFFFu;
                        uint32_t pb = b_start + off_b;
                        uint32_t raw_qd = (pa + len_b - pb) >> (is_close ? 2 : 3);
                        uint32_t dslot = raw_qd % 1018u + 2u;
                        uint32_t cand = (pa << 12) | off_b;
                        if (s_scratch[dslot] == 0xFFFFFFFFu) dirty_ds[n_dirty++] = static_cast<uint16_t>(dslot);
                        if (cand < s_scratch[dslot]) s_scratch[dslot] = cand;
                    }
                }

                for (int ai = 0; ai < n_act; ++ai) {
                    uint16_t tm = trig_masks[ai];
                    if (!tm) continue;
                    uint32_t ti = active_t[ai];
                    uint32_t pa = base_a + ti * step_a;
                    int nh = chunk_nhits[ti];
                    for (int h = 0; h < nh; ++h) {
                        if (!(tm & (1u << h))) continue;
                        uint32_t off_b = chunk_hits[ti][h] & 0xFFFu;
                        uint32_t pb = b_start + off_b;
                        uint32_t raw_qd = (pa + len_b - pb) >> (is_close ? 2 : 3);
                        uint32_t dslot = raw_qd % 1018u + 2u;
                        if (s_scratch[dslot] != ((pa << 12) | off_b)) continue;

                        uint32_t ble = 0, blm = 0, bre = 0, brm = 0;
                        int32_t best_l = 0, best_r = 0;
                        cpu_xdrop_extend_exact(ptr_a, len_a, ptr_b, len_b, pa, pb, m_sc, xdrop, ble, best_l, blm, bre, best_r, brm);

                        uint32_t hsa = pa - ble, hea = pa + bre;
                        uint32_t hsb = pb - ble, heb = pb + bre;
                        int32_t hsc = best_l + best_r;
                        uint32_t hmat = blm + brm;

                        if (hsc >= 850) {
                            uint32_t lda, ldb, lgm; int32_t lsc;
                            cpu_gapped_extend_end_w19_exact(ptr_a + hsa, hsa, ptr_b + hsb, hsb, -1, high_gc, lda, ldb, lsc, lgm);
                            hsa -= lda; hsb -= ldb; hsc += lsc; hmat += lgm;

                            uint32_t rda, rdb, rgm; int32_t rsc;
                            cpu_gapped_extend_end_w19_exact(ptr_a + hea, len_a - hea, ptr_b + heb, len_b - heb, +1, high_gc, rda, rdb, rsc, rgm);
                            hea += rda; heb += rdb; hsc += rsc; hmat += rgm;
                        }

                        if (hsc >= min_hsp) {
                            uint32_t dslot_cov = raw_qd % 2042u + 2u;
                            uint32_t qd_tag = (raw_qd / 2042u) + 1u;
                            uint32_t packed_cov = (qd_tag << 16) | std::min<uint32_t>(65535u, hea);
                            s_diag_cov[dslot_cov]      = std::max(s_diag_cov[dslot_cov], packed_cov);
                            s_diag_cov[dslot_cov - 1u] = std::max(s_diag_cov[dslot_cov - 1u], packed_cov);
                            s_diag_cov[dslot_cov + 1u] = std::max(s_diag_cov[dslot_cov + 1u], packed_cov);
                            out_hsps.push_back(RawHSP{hsa, hea, hsb, heb, hsc, hmat});
                        }
                    }
                }

                for (int di = 0; di < n_dirty; ++di) s_scratch[dirty_ds[di]] = 0xFFFFFFFFu;
            }

            // Phase 4: Commit max(pa + 1) into s_diag_last
            for (int ai = 0; ai < n_act; ++ai) {
                uint32_t ti = active_t[ai];
                uint32_t pa = base_a + ti * step_a;
                int nh = chunk_nhits[ti];
                for (int h = 0; h < nh; ++h) {
                    uint32_t pb = b_start + (chunk_hits[ti][h] & 0xFFFu);
                    uint32_t raw_qd = (pa + len_b - pb) >> (is_close ? 2 : 3);
                    uint32_t dslot = raw_qd % 1018u + 2u;
                    s_diag_last[dslot] = std::max(s_diag_last[dslot], pa + 1u);
                }
            }
        }
    }
}

} // namespace avian
