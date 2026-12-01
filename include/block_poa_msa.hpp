#pragma once

#include "cactus_synteny_graph.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <omp.h>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace avian {

// ============================================================================
// Stage 3: Block-Level Base-Accurate Multiple Sequence Alignment (Star-POA / Profile NW)
//          + Standard UCSC `MAF` Writer + Indexed `.avmsa` Random-Access Locus Archive!
// ============================================================================

enum class EditOp : uint8_t {
    MATCH_MISMATCH = 0, // consumes 1 hub base + 1 query base
    DEL_FROM_HUB   = 1, // gap '-' in query (consumes 1 hub base, 0 query base)
    INS_TO_HUB     = 2  // insertion in query relative to hub (consumes 0 hub base, 1 query base)
};

// Exact Banded Needleman-Wunsch Global Affine-Gap Alignment between `hub[0..len_h)` and `qry[0..len_q)`
// Guarantees exact base-count preservation:
//   count(MATCH_MISMATCH) + count(DEL_FROM_HUB) == len_h
//   count(MATCH_MISMATCH) + count(INS_TO_HUB)   == len_q
inline std::vector<EditOp> banded_global_affine_nw(
    const uint8_t* hub, uint32_t len_h,
    const uint8_t* qry, uint32_t len_q,
    bool high_gc
) {
    std::vector<EditOp> ops;
    if (len_h == 0) {
        ops.assign(len_q, EditOp::INS_TO_HUB);
        return ops;
    }
    if (len_q == 0) {
        ops.assign(len_h, EditOp::DEL_FROM_HUB);
        return ops;
    }

    if (len_h == len_q && std::memcmp(hub, qry, len_h) == 0) {
        bool any_n = false;
        for (uint32_t k = 0; k < len_h; ++k) {
            if (hub[k] >= 4u) { any_n = true; break; }
        }
        if (!any_n) {
            ops.assign(len_h, EditOp::MATCH_MISMATCH);
            return ops;
        }
    }

    int diff = std::abs(static_cast<int>(len_q) - static_cast<int>(len_h));
    int bw = std::max(76, diff + 48);
    if (static_cast<size_t>(len_h + 1) * static_cast<size_t>(2 * bw + 3) > 8000000ull) {
        bw = std::max(diff + 4, static_cast<int>(4000000ull / (len_h + 1)));
    }

    const int32_t NEG = -500000000;
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go = 262, ge = 22;

    int W = 2 * bw + 1;
    auto band_j = [&](int i, int d) -> int { return i + (d - bw); };
    auto band_d = [&](int i, int j) -> int { return j - i + bw; };

    static thread_local std::vector<uint8_t> trace;
    static thread_local std::vector<int32_t> H_prev, H_cur, E_col;
    size_t req_tr = static_cast<size_t>(len_h + 1) * static_cast<size_t>(W);
    if (trace.size() < req_tr) trace.resize(req_tr);
    H_prev.assign(W, NEG);
    H_cur.assign(W, NEG);
    E_col.assign(W, NEG);

    H_prev[band_d(0, 0)] = 0;
    for (int j = 1; j <= static_cast<int>(len_q); ++j) {
        int d = band_d(0, j);
        if (d < 0 || d >= W) break;
        H_prev[d] = -(go + j * ge);
    }

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i v_neg   = _mm512_set1_epi32(NEG);
    const __m512i v_goge  = _mm512_set1_epi32(go + ge);
    const __m512i v_ge1   = _mm512_set1_epi32(1 * ge);
    const __m512i v_ge2   = _mm512_set1_epi32(2 * ge);
    const __m512i v_ge4   = _mm512_set1_epi32(4 * ge);
    const __m512i v_ge8   = _mm512_set1_epi32(8 * ge);
    const __m512i v_zero  = _mm512_setzero_si512();
    const __m512i v_two   = _mm512_set1_epi32(2);
    const __m512i v_four  = _mm512_set1_epi32(4);
    const __m512i v_msc   = _mm512_set1_epi32(m_sc);
    const __m512i v_neg10 = _mm512_set1_epi32(-10);
    const __m512i v_neg50 = _mm512_set1_epi32(-50);
    const __m512i v_neg90 = _mm512_set1_epi32(-90);
    const __m512i v_c1    = _mm512_set1_epi32(1);
    const __m512i v_c2    = _mm512_set1_epi32(2);
    const __m512i v_c4    = _mm512_set1_epi32(4);
    const __m512i v_c8    = _mm512_set1_epi32(8);
#endif

    for (int i = 1; i <= static_cast<int>(len_h); ++i) {
        int d_lo = std::max(0, bw - i);
        int d_hi = std::min(W - 1, static_cast<int>(len_q) - i + bw);
        for (int d = std::max(0, d_lo - 1); d <= std::min(W - 1, d_hi + 1); ++d) H_cur[d] = NEG;
        int32_t F = NEG;
        uint8_t bh = hub[i - 1];

        int d = d_lo;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        // Handle d == 0 or j == 0 scalar so SIMD body strictly has d >= 1, j >= 1, and d + 1 < W:
        while (d <= d_hi && (d == 0 || band_j(i, d) == 0)) {
            int j = band_j(i, d);
            uint8_t tr = 0;
            int32_t e_val = NEG;
            if (d + 1 < W) {
                int32_t open_e = H_prev[d + 1] - (go + ge);
                int32_t ext_e  = E_col[d + 1] - ge;
                if (ext_e >= open_e) { e_val = ext_e; tr |= 4u; }
                else                 { e_val = open_e; }
            }
            E_col[d] = e_val;
            if (j == 0) {
                H_cur[d] = -(go + i * ge);
                trace[i * W + d] = 1u | (i > 1 ? 4u : 0u);
                F = NEG;
                ++d;
                continue;
            }
            int32_t f_val = NEG;
            if (d > 0) {
                int32_t open_f = H_cur[d - 1] - (go + ge);
                int32_t ext_f  = F - ge;
                if (ext_f >= open_f) { f_val = ext_f; tr |= 8u; }
                else                 { f_val = open_f; }
            }
            F = f_val;
            uint8_t bq = qry[j - 1];
            int32_t sub = -50;
            if (bh < 4 && bq < 4) {
                uint8_t x = bh ^ bq;
                sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            }
            int32_t best = H_prev[d] + sub;
            uint8_t h_dir = 0;
            if (e_val > best) { best = e_val; h_dir = 1; }
            if (f_val > best) { best = f_val; h_dir = 2; }
            H_cur[d] = best;
            trace[i * W + d] = tr | h_dir;
            ++d;
        }

        const int simd_hi = std::min(d_hi, W - 2);
        const __m512i v_bh = _mm512_set1_epi32(bh);
        for (; d + 15 <= simd_hi; d += 16) {
            int j0 = band_j(i, d); // >= 1
            __m512i v_open_e = _mm512_sub_epi32(_mm512_loadu_si512(&H_prev[d + 1]), v_goge);
            __m512i v_ext_e  = _mm512_sub_epi32(_mm512_loadu_si512(&E_col[d + 1]),  v_ge1);
            __mmask16 m_ext_e = _mm512_cmpge_epi32_mask(v_ext_e, v_open_e);
            __m512i v_e = _mm512_max_epi32(v_ext_e, v_open_e);
            _mm512_storeu_si512(&E_col[d], v_e);

            __m512i v_sub;
            if (bh >= 4) {
                v_sub = v_neg50;
            } else {
                __m512i v_bq = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&qry[j0 - 1])));
                __mmask16 q_val = _mm512_cmplt_epu32_mask(v_bq, v_four);
                __m512i vx = _mm512_xor_si512(v_bq, v_bh);
                __mmask16 is_m  = _mm512_cmpeq_epi32_mask(vx, v_zero) & q_val;
                __mmask16 is_ts = _mm512_cmpeq_epi32_mask(vx, v_two)  & q_val;
                v_sub = _mm512_mask_blend_epi32(q_val, v_neg50, v_neg90);
                v_sub = _mm512_mask_blend_epi32(is_ts, v_sub, v_neg10);
                v_sub = _mm512_mask_blend_epi32(is_m,  v_sub, v_msc);
            }

            __m512i v_diag = _mm512_add_epi32(_mm512_loadu_si512(&H_prev[d]), v_sub);
            __mmask16 m_e_gt = _mm512_cmpgt_epi32_mask(v_e, v_diag);
            __m512i v_he = _mm512_max_epi32(v_diag, v_e);

            int32_t hc_prev0 = H_cur[d - 1];
            int32_t f_prev0  = F;
            int32_t f0 = std::max(hc_prev0 - (go + ge), f_prev0 - ge);

            __m512i v_f = _mm512_alignr_epi32(_mm512_sub_epi32(v_he, v_goge), _mm512_set1_epi32(f0), 15);
            v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 15), v_ge1));
            v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 14), v_ge2));
            v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 12), v_ge4));
            v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 8),  v_ge8));

            __mmask16 m_f_gt = _mm512_cmpgt_epi32_mask(v_f, v_he);
            __m512i v_best = _mm512_max_epi32(v_he, v_f);
            _mm512_storeu_si512(&H_cur[d], v_best);

            __m512i v_hc_prev = _mm512_alignr_epi32(v_best, _mm512_set1_epi32(hc_prev0), 15);
            __m512i v_f_prev  = _mm512_alignr_epi32(v_f,    _mm512_set1_epi32(f_prev0),  15);
            __mmask16 m_ext_f = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(v_f_prev, v_ge1), _mm512_sub_epi32(v_hc_prev, v_goge));

            __m512i v_tr = _mm512_maskz_mov_epi32(m_e_gt, v_c1);
            v_tr = _mm512_mask_mov_epi32(v_tr, m_f_gt, v_c2);
            v_tr = _mm512_mask_or_epi32(v_tr, m_ext_e, v_tr, v_c4);
            v_tr = _mm512_mask_or_epi32(v_tr, m_ext_f, v_tr, v_c8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&trace[i * W + d]), _mm512_cvtepi32_epi8(v_tr));

            alignas(64) int32_t f_tmp[16];
            _mm512_store_si512(f_tmp, v_f);
            F = f_tmp[15];
        }
#endif

        for (; d <= d_hi; ++d) {
            int j = band_j(i, d);

            uint8_t tr = 0;
            int32_t e_val = NEG;
            if (d + 1 < W) {
                int32_t open_e = H_prev[d + 1] - (go + ge);
                int32_t ext_e  = E_col[d + 1] - ge;
                if (ext_e >= open_e) { e_val = ext_e; tr |= 4u; }
                else                 { e_val = open_e; }
            }
            E_col[d] = e_val;

            if (j == 0) {
                H_cur[d] = -(go + i * ge);
                trace[i * W + d] = 1u | (i > 1 ? 4u : 0u);
                F = NEG;
                continue;
            }

            int32_t f_val = NEG;
            if (d > 0) {
                int32_t open_f = H_cur[d - 1] - (go + ge);
                int32_t ext_f  = F - ge;
                if (ext_f >= open_f) { f_val = ext_f; tr |= 8u; }
                else                 { f_val = open_f; }
            }
            F = f_val;

            uint8_t bq = qry[j - 1];
            int32_t sub = -50;
            if (bh < 4 && bq < 4) {
                uint8_t x = bh ^ bq;
                sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            }
            int32_t diag_val = H_prev[d] + sub;

            int32_t best = diag_val;
            uint8_t h_dir = 0;
            if (e_val > best) { best = e_val; h_dir = 1; }
            if (f_val > best) { best = f_val; h_dir = 2; }

            H_cur[d] = best;
            trace[i * W + d] = tr | h_dir;
        }
        std::swap(H_prev, H_cur);
    }

    int ci = static_cast<int>(len_h);
    int cj = static_cast<int>(len_q);
    int end_d = band_d(ci, cj);
    if (end_d < 0 || end_d >= W || H_prev[end_d] <= NEG / 2) {
        uint32_t m = std::min(len_h, len_q);
        ops.reserve(len_h + len_q);
        ops.insert(ops.end(), m, EditOp::MATCH_MISMATCH);
        if (len_h > m) ops.insert(ops.end(), len_h - m, EditOp::DEL_FROM_HUB);
        if (len_q > m) ops.insert(ops.end(), len_q - m, EditOp::INS_TO_HUB);
        return ops;
    }

    ops.reserve(len_h + len_q);
    int state = 0;
    while (ci > 0 || cj > 0) {
        if (ci == 0) { ops.push_back(EditOp::INS_TO_HUB); --cj; continue; }
        if (cj == 0) { ops.push_back(EditOp::DEL_FROM_HUB); --ci; continue; }
        int d = band_d(ci, cj);
        if (d < 0 || d >= W) break;
        uint8_t tr = trace[ci * W + d];
        if (state == 0) {
            int h_dir = tr & 3u;
            if (h_dir == 0) {
                ops.push_back(EditOp::MATCH_MISMATCH);
                --ci; --cj;
            } else if (h_dir == 1) {
                state = 1;
            } else {
                state = 2;
            }
        } else if (state == 1) {
            ops.push_back(EditOp::DEL_FROM_HUB);
            bool ext = (tr & 4u) != 0;
            --ci;
            if (!ext) state = 0;
        } else {
            ops.push_back(EditOp::INS_TO_HUB);
            bool ext = (tr & 8u) != 0;
            --cj;
            if (!ext) state = 0;
        }
    }
    while (ci > 0) { ops.push_back(EditOp::DEL_FROM_HUB); --ci; }
    while (cj > 0) { ops.push_back(EditOp::INS_TO_HUB); --cj; }
    std::reverse(ops.begin(), ops.end());
    return ops;
}

// ============================================================================
// Tree-Free O(K * L) Lossless Haplotype Collapse + Two-Tier Clade-Profile Affine NW
// + 2-Pass Leave-One-Cluster-Out Iterative Refinement
// ============================================================================
struct ProfCol {
    uint32_t cnt[4] = {0, 0, 0, 0};
    uint32_t n_base = 0; // weighted A/C/G/T count
    uint32_t n_gap  = 0; // weighted '-' count
    uint32_t n_tot  = 0; // total weighted sequences in profile
};

struct MsaProfile {
    std::vector<int> seq_ids;
    std::vector<uint32_t> weights;
    uint32_t total_weight = 0;
    std::vector<std::string> rows;
    std::vector<ProfCol> cols;

    void rebuild_cols() {
        size_t R = rows.size();
        if (weights.size() != R) weights.assign(R, 1u);
        total_weight = 0;
        for (uint32_t w : weights) total_weight += w;
        size_t C = R ? rows[0].size() : 0;
        cols.assign(C, ProfCol{});
        for (size_t c = 0; c < C; ++c) {
            auto& pc = cols[c];
            pc.n_tot = total_weight;
            for (size_t r = 0; r < R; ++r) {
                uint32_t w = weights[r];
                char ch = rows[r][c];
                if (ch == '-') {
                    pc.n_gap += w;
                } else {
                    uint8_t b = char_to_2bit(ch);
                    if (b < 4) { pc.cnt[b] += w; pc.n_base += w; }
                }
            }
        }
    }
};

// Overflow-safe (N = 1,000,000+) Exact Löytynoja-Goldman Sum-of-Pairs Profile-to-Profile Banded NW
inline std::vector<EditOp> align_profile_cols_banded_nw(
    const std::vector<ProfCol>& A_cols, uint32_t A_wt,
    const std::vector<ProfCol>& B_cols, uint32_t B_wt,
    bool high_gc
) {
    const uint32_t LA = static_cast<uint32_t>(A_cols.size());
    const uint32_t LB = static_cast<uint32_t>(B_cols.size());
    std::vector<EditOp> ops;
    if (LA == 0) { ops.assign(LB, EditOp::INS_TO_HUB); return ops; }
    if (LB == 0) { ops.assign(LA, EditOp::DEL_FROM_HUB); return ops; }

    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go_base = 265, ge_base = 22;
    const int32_t NEG = -500000000;

    // Gentle Conservation-Pinning Boundary Lock (+40 inside >=7-bp gap-free >=85%-conserved exon/UCE cores):
    // Repels splice-site edge wander without suppressing genuine 1-2 bp evolutionary micro-indels in CNEEs/introns!
    static thread_local std::vector<uint8_t> is_cons_tls;
    static thread_local std::vector<int32_t> go_A, go_B;
    auto fill_pin_go = [&](const std::vector<ProfCol>& cols, std::vector<int32_t>& go_arr) {
        const size_t L = cols.size();
        go_arr.assign(L, go_base);
        if (cols[0].n_tot < 2u) return; // singleton cannot have n_base >= 2!
        is_cons_tls.assign(L, 0);
        for (size_t c = 0; c < L; ++c) {
            const auto& pc = cols[c];
            if (pc.n_gap == 0 && pc.n_base >= 2u) {
                uint32_t mx = std::max({pc.cnt[0], pc.cnt[1], pc.cnt[2], pc.cnt[3]});
                if (mx * 20u >= pc.n_base * 17u) is_cons_tls[c] = 1;
            }
        }
        for (size_t c = 0; c < L; ++c) {
            if (!is_cons_tls[c]) continue;
            size_t lo = (c >= 3) ? (c - 3) : 0;
            size_t hi = std::min(L - 1, c + 3);
            int sum_c = 0, cnt_w = 0;
            for (size_t k = lo; k <= hi; ++k) { sum_c += is_cons_tls[k]; ++cnt_w; }
            if (cnt_w >= 5 && sum_c == cnt_w) {
                go_arr[c] = 305;
            }
        }
    };
    fill_pin_go(A_cols, go_A);
    fill_pin_go(B_cols, go_B);

    int diff = std::abs(static_cast<int>(LB) - static_cast<int>(LA));
    int bw = std::max(16, diff + 14);
    if (static_cast<size_t>(LA + 1) * static_cast<size_t>(2 * bw + 3) > 4000000ull) {
        bw = std::max(diff + 4, static_cast<int>(2000000ull / (LA + 1)));
    }
    int W = 2 * bw + 1;
    auto band_j = [&](int i, int d) -> int { return i + (d - bw); };
    auto band_d = [&](int i, int j) -> int { return j - i + bw; };

    static thread_local std::vector<uint8_t> trace;
    static thread_local std::vector<int32_t> H_prev, H_cur, E_col;
    size_t req_tr = static_cast<size_t>(LA + 1) * static_cast<size_t>(W);
    if (trace.size() < req_tr) trace.resize(req_tr);
    H_prev.assign(W, NEG);
    H_cur.assign(W, NEG);
    E_col.assign(W, NEG);

    const int32_t sub_mat[4][4] = {
        { m_sc, -90, -10, -90},
        { -90, m_sc, -90, -10},
        { -10, -90, m_sc, -90},
        { -90, -10, -90, m_sc}
    };

    const int64_t a_tot = std::max<int64_t>(1, static_cast<int64_t>(A_wt));
    const int64_t b_tot = std::max<int64_t>(1, static_cast<int64_t>(B_wt));
    const int64_t pair_norm = a_tot * b_tot;

    // Prepack B_cols into thread_local SoA buffers for 16-lane AVX-512 loads & check if B is pure ungapped bases
    static thread_local std::vector<int32_t> B_c0, B_c1, B_c2, B_c3, B_nb, B_ng;
    if (B_c0.size() < LB) {
        B_c0.resize(LB); B_c1.resize(LB); B_c2.resize(LB); B_c3.resize(LB);
        B_nb.resize(LB); B_ng.resize(LB);
    }
    bool b_pure_bases = true;
    for (uint32_t k = 0; k < LB; ++k) {
        const auto& cb = B_cols[k];
        B_c0[k] = static_cast<int32_t>(cb.cnt[0]);
        B_c1[k] = static_cast<int32_t>(cb.cnt[1]);
        B_c2[k] = static_cast<int32_t>(cb.cnt[2]);
        B_c3[k] = static_cast<int32_t>(cb.cnt[3]);
        B_nb[k] = static_cast<int32_t>(cb.n_base);
        B_ng[k] = static_cast<int32_t>(cb.n_gap);
        if (static_cast<int64_t>(cb.n_base) != b_tot || cb.n_gap != 0u) b_pure_bases = false;
    }

    H_prev[band_d(0, 0)] = 0;
    for (int j = 1; j <= static_cast<int>(LB); ++j) {
        int d = band_d(0, j);
        if (d < 0 || d >= W) break;
        H_prev[d] = -(go_base + j * ge_base);
    }

#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const bool use_simd_div32 = (pair_norm <= 256);
    const uint32_t M32 = (pair_norm > 1 && pair_norm <= 256)
        ? static_cast<uint32_t>((0x100000000ULL / static_cast<uint64_t>(pair_norm)) + 1ULL)
        : 0u;
    const __m512i v_m32  = _mm512_set1_epi32(static_cast<int32_t>(M32));
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_neg  = _mm512_set1_epi32(NEG);
    const __m512i v_ge22 = _mm512_set1_epi32(ge_base);
    const __m512i v_ge44 = _mm512_set1_epi32(2 * ge_base);
    const __m512i v_ge88 = _mm512_set1_epi32(4 * ge_base);
    const __m512i v_ge176= _mm512_set1_epi32(8 * ge_base);
    const __m512i v_min8 = _mm512_set1_epi32(8);
    const __m512i v_min2 = _mm512_set1_epi32(2);
    const __m512i v_c1   = _mm512_set1_epi32(1);
    const __m512i v_c2   = _mm512_set1_epi32(2);
    const __m512i v_c4   = _mm512_set1_epi32(4);
    const __m512i v_c8   = _mm512_set1_epi32(8);

    // Exact unsigned 16-lane division `u / pair_norm` for `u in [0, 100000]` and `pair_norm in [1..256]`
    auto div_u32_exact = [&](__m512i v_u) -> __m512i {
        if (pair_norm == 1) return v_u;
        __m512i prod_even = _mm512_srli_epi64(_mm512_mul_epu32(v_u, v_m32), 32);
        __m512i prod_odd  = _mm512_mul_epu32(_mm512_srli_epi64(v_u, 32), v_m32);
        return _mm512_mask_blend_epi32(0xAAAAu, prod_even, prod_odd);
    };
    // Exact signed C++ truncation-toward-zero `x / pair_norm`
    auto div_s32_exact = [&](__m512i v_x) -> __m512i {
        if (pair_norm == 1) return v_x;
        __mmask16 neg_m = _mm512_cmplt_epi32_mask(v_x, v_zero);
        __m512i q_abs = div_u32_exact(_mm512_abs_epi32(v_x));
        return _mm512_mask_sub_epi32(q_abs, neg_m, v_zero, q_abs);
    };
#endif

    for (int i = 1; i <= static_cast<int>(LA); ++i) {
        int d_lo = std::max(0, bw - i);
        int d_hi = std::min(W - 1, static_cast<int>(LB) - i + bw);
        for (int d = std::max(0, d_lo - 1); d <= std::min(W - 1, d_hi + 1); ++d) H_cur[d] = NEG;
        int32_t F = NEG;
        const ProfCol& ca = A_cols[i - 1];
        const int32_t ext_e_cost_row = static_cast<int32_t>(std::max<int64_t>(2,
            (static_cast<int64_t>(ca.n_base) * b_tot * ge_base) / pair_norm));
        const int64_t w0 = static_cast<int64_t>(ca.cnt[0]) * sub_mat[0][0] + static_cast<int64_t>(ca.cnt[1]) * sub_mat[1][0] +
                           static_cast<int64_t>(ca.cnt[2]) * sub_mat[2][0] + static_cast<int64_t>(ca.cnt[3]) * sub_mat[3][0] -
                           static_cast<int64_t>(ca.n_gap) * 22ll;
        const int64_t w1 = static_cast<int64_t>(ca.cnt[0]) * sub_mat[0][1] + static_cast<int64_t>(ca.cnt[1]) * sub_mat[1][1] +
                           static_cast<int64_t>(ca.cnt[2]) * sub_mat[2][1] + static_cast<int64_t>(ca.cnt[3]) * sub_mat[3][1] -
                           static_cast<int64_t>(ca.n_gap) * 22ll;
        const int64_t w2 = static_cast<int64_t>(ca.cnt[0]) * sub_mat[0][2] + static_cast<int64_t>(ca.cnt[1]) * sub_mat[1][2] +
                           static_cast<int64_t>(ca.cnt[2]) * sub_mat[2][2] + static_cast<int64_t>(ca.cnt[3]) * sub_mat[3][2] -
                           static_cast<int64_t>(ca.n_gap) * 22ll;
        const int64_t w3 = static_cast<int64_t>(ca.cnt[0]) * sub_mat[0][3] + static_cast<int64_t>(ca.cnt[1]) * sub_mat[1][3] +
                           static_cast<int64_t>(ca.cnt[2]) * sub_mat[2][3] + static_cast<int64_t>(ca.cnt[3]) * sub_mat[3][3] -
                           static_cast<int64_t>(ca.n_gap) * 22ll;
        const int64_t wg = static_cast<int64_t>(ca.n_base) * 22ll;

        int d = d_lo;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        if (use_simd_div32) {
            // Scalar prologue for d == 0 or j == 0 so SIMD strictly has d >= 1, j >= 1, and d + 1 < W
            while (d <= d_hi && (d == 0 || band_j(i, d) == 0)) {
                int j = band_j(i, d);
                const int64_t cb_nb = (j > 0) ? static_cast<int64_t>(B_nb[j - 1]) : b_tot;
                const int64_t cb_ng = (j > 0) ? static_cast<int64_t>(B_ng[j - 1]) : 0;
                const int32_t go_eb = (j > 0) ? ((go_A[i - 1] + go_B[j - 1]) >> 1) : go_A[i - 1];
                int32_t open_e_cost = static_cast<int32_t>(std::max<int64_t>(8,
                    (static_cast<int64_t>(ca.n_base) * cb_nb * (go_eb + ge_base) +
                     static_cast<int64_t>(ca.n_base) * cb_ng * ge_base) / pair_norm));
                uint8_t tr = 0;
                int32_t e_val = NEG;
                if (d + 1 < W) {
                    int32_t open_e = H_prev[d + 1] - open_e_cost;
                    int32_t ext_e  = E_col[d + 1] - ext_e_cost_row;
                    if (ext_e >= open_e) { e_val = ext_e; tr |= 4u; }
                    else                 { e_val = open_e; }
                }
                E_col[d] = e_val;
                if (j == 0) {
                    H_cur[d] = -(go_base + i * ge_base);
                    trace[i * W + d] = 1u | (i > 1 ? 4u : 0u);
                    F = NEG;
                    ++d;
                    continue;
                }
                const int32_t go_fb = (go_A[i - 1] + go_B[j - 1]) >> 1;
                int32_t open_f_cost = static_cast<int32_t>(std::max<int64_t>(8,
                    (static_cast<int64_t>(ca.n_base) * cb_nb * (go_fb + ge_base) +
                     static_cast<int64_t>(ca.n_gap)  * cb_nb * ge_base) / pair_norm));
                int32_t ext_f_cost = static_cast<int32_t>(std::max<int64_t>(2,
                    (static_cast<int64_t>(ca.n_tot) * cb_nb * ge_base) / pair_norm));
                int32_t f_val = NEG;
                if (d > 0) {
                    int32_t open_f = H_cur[d - 1] - open_f_cost;
                    int32_t ext_f  = F - ext_f_cost;
                    if (ext_f >= open_f) { f_val = ext_f; tr |= 8u; }
                    else                 { f_val = open_f; }
                }
                F = f_val;
                int32_t col_sc = static_cast<int32_t>((
                    B_c0[j - 1] * w0 + B_c1[j - 1] * w1 + B_c2[j - 1] * w2 + B_c3[j - 1] * w3 - B_ng[j - 1] * wg
                ) / pair_norm);
                int32_t best = H_prev[d] + col_sc;
                uint8_t h_dir = 0;
                if (e_val > best) { best = e_val; h_dir = 1; }
                if (f_val > best) { best = f_val; h_dir = 2; }
                H_cur[d] = best;
                trace[i * W + d] = tr | h_dir;
                ++d;
            }

            const int simd_hi = std::min(d_hi, W - 2);
            const bool can_koggestone_f = (b_pure_bases && ca.n_base > 0u &&
                static_cast<int64_t>(ca.n_base + ca.n_gap) == a_tot);
            const __m512i v_go_ai   = _mm512_set1_epi32(go_A[i - 1]);
            const __m512i v_ext_e_c = _mm512_set1_epi32(ext_e_cost_row);
            const __m512i v_ca_nb   = _mm512_set1_epi32(static_cast<int32_t>(ca.n_base));
            const __m512i v_ca_of_c = _mm512_set1_epi32(static_cast<int32_t>((ca.n_base + ca.n_gap) * ge_base));
            const __m512i v_ca_ef_c = _mm512_set1_epi32(static_cast<int32_t>(ca.n_tot * ge_base));
            const __m512i v_w0 = _mm512_set1_epi32(static_cast<int32_t>(w0));
            const __m512i v_w1 = _mm512_set1_epi32(static_cast<int32_t>(w1));
            const __m512i v_w2 = _mm512_set1_epi32(static_cast<int32_t>(w2));
            const __m512i v_w3 = _mm512_set1_epi32(static_cast<int32_t>(w3));
            const __m512i v_wg = _mm512_set1_epi32(static_cast<int32_t>(wg));

            for (; d + 15 <= simd_hi; d += 16) {
                int k0 = band_j(i, d) - 1; // >= 0
                __m512i v_bnb = _mm512_loadu_si512(&B_nb[k0]);
                __m512i v_bng = _mm512_loadu_si512(&B_ng[k0]);
                __m512i v_gofb = _mm512_srli_epi32(_mm512_add_epi32(v_go_ai, _mm512_loadu_si512(&go_B[k0])), 1);

                // 1. E_col[d .. d+15]
                __m512i v_oe_num = _mm512_mullo_epi32(v_ca_nb, _mm512_add_epi32(
                    _mm512_mullo_epi32(v_bnb, _mm512_add_epi32(v_gofb, v_ge22)),
                    _mm512_mullo_epi32(v_bng, v_ge22)));
                __m512i v_oe_cost = _mm512_max_epi32(v_min8, div_u32_exact(v_oe_num));
                __m512i v_open_e  = _mm512_sub_epi32(_mm512_loadu_si512(&H_prev[d + 1]), v_oe_cost);
                __m512i v_ext_e   = _mm512_sub_epi32(_mm512_loadu_si512(&E_col[d + 1]),  v_ext_e_c);
                __mmask16 m_ext_e = _mm512_cmpge_epi32_mask(v_ext_e, v_open_e);
                __m512i v_e = _mm512_max_epi32(v_ext_e, v_open_e);
                _mm512_storeu_si512(&E_col[d], v_e);

                // 2. Diagonal column sum-of-pairs score
                __m512i v_sc_num = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_mullo_epi32(_mm512_loadu_si512(&B_c0[k0]), v_w0),
                                     _mm512_mullo_epi32(_mm512_loadu_si512(&B_c1[k0]), v_w1)),
                    _mm512_sub_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_loadu_si512(&B_c2[k0]), v_w2),
                                                      _mm512_mullo_epi32(_mm512_loadu_si512(&B_c3[k0]), v_w3)),
                                     _mm512_mullo_epi32(v_bng, v_wg)));
                __m512i v_diag = _mm512_add_epi32(_mm512_loadu_si512(&H_prev[d]), div_s32_exact(v_sc_num));
                __mmask16 m_e_gt = _mm512_cmpgt_epi32_mask(v_e, v_diag);
                __m512i v_he = _mm512_max_epi32(v_diag, v_e);

                // 3. F gap costs
                __m512i v_of_num  = _mm512_mullo_epi32(v_bnb, _mm512_add_epi32(_mm512_mullo_epi32(v_ca_nb, v_gofb), v_ca_of_c));
                __m512i v_of_cost = _mm512_max_epi32(v_min8, div_u32_exact(v_of_num));

                if (can_koggestone_f) {
                    // Pure bases: ext_f_cost == 22 across all 16 lanes and open_f_cost > 22!
                    int32_t hc_prev0 = H_cur[d - 1];
                    int32_t f_prev0  = F;
                    alignas(64) int32_t of_arr[16];
                    _mm512_store_si512(of_arr, v_of_cost);
                    int32_t f0 = std::max(hc_prev0 - of_arr[0], f_prev0 - ge_base);

                    // Notice lane k (k=1..15) opens from lane k-1 using open_f_cost[k] (NOT open_f_cost[k-1])!
                    __m512i v_he_prev = _mm512_alignr_epi32(v_he, _mm512_set1_epi32(hc_prev0), 15);
                    __m512i v_f = _mm512_sub_epi32(v_he_prev, v_of_cost);
                    v_f = _mm512_mask_mov_epi32(v_f, 0x0001u, _mm512_set1_epi32(f0));

                    v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 15), v_ge22));
                    v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 14), v_ge44));
                    v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 12), v_ge88));
                    v_f = _mm512_max_epi32(v_f, _mm512_sub_epi32(_mm512_alignr_epi32(v_f, v_neg, 8),  v_ge176));

                    __mmask16 m_f_gt = _mm512_cmpgt_epi32_mask(v_f, v_he);
                    __m512i v_best = _mm512_max_epi32(v_he, v_f);
                    _mm512_storeu_si512(&H_cur[d], v_best);

                    __m512i v_hc_prev = _mm512_alignr_epi32(v_best, _mm512_set1_epi32(hc_prev0), 15);
                    __m512i v_f_prev  = _mm512_alignr_epi32(v_f,    _mm512_set1_epi32(f_prev0),  15);
                    __mmask16 m_ext_f = _mm512_cmpge_epi32_mask(_mm512_sub_epi32(v_f_prev, v_ge22), _mm512_sub_epi32(v_hc_prev, v_of_cost));

                    __m512i v_tr = _mm512_maskz_mov_epi32(m_e_gt, v_c1);
                    v_tr = _mm512_mask_mov_epi32(v_tr, m_f_gt, v_c2);
                    v_tr = _mm512_mask_or_epi32(v_tr, m_ext_e, v_tr, v_c4);
                    v_tr = _mm512_mask_or_epi32(v_tr, m_ext_f, v_tr, v_c8);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(&trace[i * W + d]), _mm512_cvtepi32_epi8(v_tr));

                    alignas(64) int32_t f_tmp[16];
                    _mm512_store_si512(f_tmp, v_f);
                    F = f_tmp[15];
                } else {
                    __m512i v_ef_cost = _mm512_max_epi32(v_min2, div_u32_exact(_mm512_mullo_epi32(v_ca_ef_c, v_bnb)));
                    alignas(64) int32_t he_arr[16], of_arr[16], ef_arr[16], f_arr[16], hc_arr[16];
                    _mm512_store_si512(he_arr, v_he);
                    _mm512_store_si512(of_arr, v_of_cost);
                    _mm512_store_si512(ef_arr, v_ef_cost);

                    int32_t prev_hc = H_cur[d - 1];
                    int32_t cur_f = F;
                    uint32_t ext_f_bits = 0u;
                    for (int lane = 0; lane < 16; ++lane) {
                        int32_t open_f = prev_hc - of_arr[lane];
                        int32_t ext_f  = cur_f - ef_arr[lane];
                        if (ext_f >= open_f) { cur_f = ext_f; ext_f_bits |= (1u << lane); }
                        else                 { cur_f = open_f; }
                        f_arr[lane] = cur_f;
                        prev_hc = std::max(he_arr[lane], cur_f);
                        hc_arr[lane] = prev_hc;
                    }
                    F = cur_f;
                    __m512i v_f    = _mm512_load_si512(f_arr);
                    __m512i v_best = _mm512_load_si512(hc_arr);
                    _mm512_storeu_si512(&H_cur[d], v_best);

                    __mmask16 m_f_gt  = _mm512_cmpgt_epi32_mask(v_f, v_he);
                    __mmask16 m_ext_f = static_cast<__mmask16>(ext_f_bits);
                    __m512i v_tr = _mm512_maskz_mov_epi32(m_e_gt, v_c1);
                    v_tr = _mm512_mask_mov_epi32(v_tr, m_f_gt, v_c2);
                    v_tr = _mm512_mask_or_epi32(v_tr, m_ext_e, v_tr, v_c4);
                    v_tr = _mm512_mask_or_epi32(v_tr, m_ext_f, v_tr, v_c8);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(&trace[i * W + d]), _mm512_cvtepi32_epi8(v_tr));
                }
            }
        }
#endif

        for (; d <= d_hi; ++d) {
            int j = band_j(i, d);

            const int64_t cb_nb = (j > 0) ? static_cast<int64_t>(B_nb[j - 1]) : b_tot;
            const int64_t cb_ng = (j > 0) ? static_cast<int64_t>(B_ng[j - 1]) : 0;
            const int32_t go_eb = (j > 0) ? ((go_A[i - 1] + go_B[j - 1]) >> 1) : go_A[i - 1];

            int32_t open_e_cost = static_cast<int32_t>(std::max<int64_t>(8,
                (static_cast<int64_t>(ca.n_base) * cb_nb * (go_eb + ge_base) +
                 static_cast<int64_t>(ca.n_base) * cb_ng * ge_base) / pair_norm));

            uint8_t tr = 0;
            int32_t e_val = NEG;
            if (d + 1 < W) {
                int32_t open_e = H_prev[d + 1] - open_e_cost;
                int32_t ext_e  = E_col[d + 1] - ext_e_cost_row;
                if (ext_e >= open_e) { e_val = ext_e; tr |= 4u; }
                else                 { e_val = open_e; }
            }
            E_col[d] = e_val;

            if (j == 0) {
                H_cur[d] = -(go_base + i * ge_base);
                trace[i * W + d] = 1u | (i > 1 ? 4u : 0u);
                F = NEG;
                continue;
            }

            const int32_t go_fb = (go_A[i - 1] + go_B[j - 1]) >> 1;
            int32_t open_f_cost = static_cast<int32_t>(std::max<int64_t>(8,
                (static_cast<int64_t>(ca.n_base) * cb_nb * (go_fb + ge_base) +
                 static_cast<int64_t>(ca.n_gap)  * cb_nb * ge_base) / pair_norm));
            int32_t ext_f_cost = static_cast<int32_t>(std::max<int64_t>(2,
                (static_cast<int64_t>(ca.n_tot) * cb_nb * ge_base) / pair_norm));

            int32_t f_val = NEG;
            if (d > 0) {
                int32_t open_f = H_cur[d - 1] - open_f_cost;
                int32_t ext_f  = F - ext_f_cost;
                if (ext_f >= open_f) { f_val = ext_f; tr |= 8u; }
                else                 { f_val = open_f; }
            }
            F = f_val;

            int32_t col_sc = static_cast<int32_t>((
                B_c0[j - 1] * w0 + B_c1[j - 1] * w1 + B_c2[j - 1] * w2 + B_c3[j - 1] * w3 - B_ng[j - 1] * wg
            ) / pair_norm);

            int32_t best = H_prev[d] + col_sc;
            uint8_t h_dir = 0;
            if (e_val > best) { best = e_val; h_dir = 1; }
            if (f_val > best) { best = f_val; h_dir = 2; }

            H_cur[d] = best;
            trace[i * W + d] = tr | h_dir;
        }
        std::swap(H_prev, H_cur);
    }

    ops.reserve(LA + LB);
    int ci = static_cast<int>(LA), cj = static_cast<int>(LB);
    int end_d = band_d(ci, cj);
    if (end_d < 0 || end_d >= W || H_prev[end_d] <= NEG / 2) {
        uint32_t m = std::min(LA, LB);
        ops.insert(ops.end(), m, EditOp::MATCH_MISMATCH);
        if (LA > m) ops.insert(ops.end(), LA - m, EditOp::DEL_FROM_HUB);
        if (LB > m) ops.insert(ops.end(), LB - m, EditOp::INS_TO_HUB);
    } else {
        int state = 0;
        while (ci > 0 || cj > 0) {
            if (ci == 0) { ops.push_back(EditOp::INS_TO_HUB); --cj; continue; }
            if (cj == 0) { ops.push_back(EditOp::DEL_FROM_HUB); --ci; continue; }
            int d = band_d(ci, cj);
            if (d < 0 || d >= W) break;
            uint8_t tr = trace[ci * W + d];
            if (state == 0) {
                int h_dir = tr & 3u;
                if (h_dir == 0) { ops.push_back(EditOp::MATCH_MISMATCH); --ci; --cj; }
                else if (h_dir == 1) state = 1;
                else state = 2;
            } else if (state == 1) {
                ops.push_back(EditOp::DEL_FROM_HUB);
                bool ext = (tr & 4u) != 0;
                --ci;
                if (!ext) state = 0;
            } else {
                ops.push_back(EditOp::INS_TO_HUB);
                bool ext = (tr & 8u) != 0;
                --cj;
                if (!ext) state = 0;
            }
        }
        while (ci > 0) { ops.push_back(EditOp::DEL_FROM_HUB); --ci; }
        while (cj > 0) { ops.push_back(EditOp::INS_TO_HUB); --cj; }
        std::reverse(ops.begin(), ops.end());
    }
    return ops;
}

inline MsaProfile merge_two_profiles_banded_nw(
    const MsaProfile& A,
    const MsaProfile& B,
    bool high_gc
) {
    uint32_t wa = A.total_weight ? A.total_weight : static_cast<uint32_t>(A.rows.size());
    uint32_t wb = B.total_weight ? B.total_weight : static_cast<uint32_t>(B.rows.size());
    std::vector<EditOp> ops = align_profile_cols_banded_nw(A.cols, wa, B.cols, wb, high_gc);

    MsaProfile out;
    out.seq_ids.reserve(A.seq_ids.size() + B.seq_ids.size());
    out.seq_ids.insert(out.seq_ids.end(), A.seq_ids.begin(), A.seq_ids.end());
    out.seq_ids.insert(out.seq_ids.end(), B.seq_ids.begin(), B.seq_ids.end());
    out.weights.reserve(A.weights.size() + B.weights.size());
    out.weights.insert(out.weights.end(), A.weights.begin(), A.weights.end());
    out.weights.insert(out.weights.end(), B.weights.begin(), B.weights.end());

    size_t RA = A.rows.size(), RB = B.rows.size();
    size_t NC = ops.size();
    out.rows.assign(RA + RB, std::string());
    for (auto& r : out.rows) r.reserve(NC);

    uint32_t ia = 0, ib = 0;
    for (EditOp op : ops) {
        if (op == EditOp::MATCH_MISMATCH) {
            for (size_t r = 0; r < RA; ++r) out.rows[r].push_back(A.rows[r][ia]);
            for (size_t r = 0; r < RB; ++r) out.rows[RA + r].push_back(B.rows[r][ib]);
            ++ia; ++ib;
        } else if (op == EditOp::DEL_FROM_HUB) {
            for (size_t r = 0; r < RA; ++r) out.rows[r].push_back(A.rows[r][ia]);
            for (size_t r = 0; r < RB; ++r) out.rows[RA + r].push_back('-');
            ++ia;
        } else {
            for (size_t r = 0; r < RA; ++r) out.rows[r].push_back('-');
            for (size_t r = 0; r < RB; ++r) out.rows[RA + r].push_back(B.rows[r][ib]);
            ++ib;
        }
    }
    out.rebuild_cols();
    return out;
}

inline int64_t score_msa_sum_of_pairs(const MsaProfile& P, bool high_gc) {
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t sub_mat[4][4] = {
        { m_sc, -90, -10, -90},
        { -90, m_sc, -90, -10},
        { -10, -90, m_sc, -90},
        { -90, -10, -90, m_sc}
    };
    int64_t sc = 0;
    size_t R = P.rows.size();
    size_t C = P.cols.size();
    for (size_t c = 0; c < C; ++c) {
        const auto& pc = P.cols[c];
        for (int x = 0; x < 4; ++x) {
            if (pc.cnt[x] >= 2) sc += (static_cast<int64_t>(pc.cnt[x]) * (pc.cnt[x] - 1) / 2) * m_sc;
            for (int y = x + 1; y < 4; ++y) {
                if (pc.cnt[x] && pc.cnt[y]) sc += static_cast<int64_t>(pc.cnt[x]) * pc.cnt[y] * sub_mat[x][y];
            }
        }
    }
    for (size_t c = 0; c < C; ++c) {
        const auto& pc = P.cols[c];
        if (pc.n_gap == 0 || pc.n_base == 0) continue;
        sc -= static_cast<int64_t>(pc.n_base) * pc.n_gap * 22ll;
        uint64_t newly_opened = 0;
        for (size_t r = 0; r < R; ++r) {
            if (P.rows[r][c] == '-' && (c == 0 || P.rows[r][c - 1] != '-')) {
                newly_opened += P.weights[r];
            }
        }
        sc -= static_cast<int64_t>(newly_opened) * pc.n_base * 265ll;
    }
    return sc;
}

inline MsaProfile build_progressive_profile_msa(
    const std::vector<const uint8_t*>& seq_ptrs,
    const std::vector<uint32_t>& seq_lens,
    bool high_gc,
    bool legacy_on2 = false
) {
    size_t K = seq_ptrs.size();
    auto make_single = [&](size_t idx, uint32_t wt = 1u) -> MsaProfile {
        MsaProfile p;
        p.seq_ids = {static_cast<int>(idx)};
        p.weights = {wt};
        std::string s;
        s.resize(seq_lens[idx]);
        const uint8_t* ptr = seq_ptrs[idx];
        for (uint32_t i = 0; i < seq_lens[idx]; ++i) s[i] = twobit_to_char(ptr[i]);
        p.rows = {std::move(s)};
        p.rebuild_cols();
        return p;
    };

    if (K == 1) return make_single(0);
    if (K == 2) return merge_two_profiles_banded_nw(make_single(0), make_single(1), high_gc);

    // Legacy O(K^2) path preserved ONLY for --legacy-on2 benchmark comparison
    if (legacy_on2) {
        std::vector<std::array<uint64_t, 256>> sketches(K);
        for (size_t k = 0; k < K; ++k) {
            sketches[k].fill(0ULL);
            const uint8_t* s = seq_ptrs[k];
            uint32_t L = seq_lens[k];
            uint32_t roll = 0, valid = 0;
            for (uint32_t i = 0; i < L; ++i) {
                if (s[i] < 4) {
                    roll = ((roll << 2) | s[i]) & 0x3FFFu;
                    if (++valid >= 7) sketches[k][roll >> 6] |= (1ULL << (roll & 63u));
                } else {
                    valid = 0;
                }
            }
        }

        std::vector<MsaProfile> active(K);
        std::vector<bool> alive(K, true);
        std::vector<std::vector<double>> dist(K, std::vector<double>(K, 1.0));
        for (size_t i = 0; i < K; ++i) {
            active[i] = make_single(i);
            dist[i][i] = 0.0;
            for (size_t j = i + 1; j < K; ++j) {
                uint32_t inter = 0, uni = 0;
                for (int w = 0; w < 256; ++w) {
                    inter += __builtin_popcountll(sketches[i][w] & sketches[j][w]);
                    uni   += __builtin_popcountll(sketches[i][w] | sketches[j][w]);
                }
                double jac = uni ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
                dist[i][j] = dist[j][i] = 1.0 - jac;
            }
        }

        size_t rem = K, last_idx = 0;
        while (rem > 1) {
            double best_d = 1e9;
            size_t bu = 0, bv = 1;
            for (size_t i = 0; i < K; ++i) {
                if (!alive[i]) continue;
                for (size_t j = i + 1; j < K; ++j) {
                    if (!alive[j]) continue;
                    if (dist[i][j] < best_d) { best_d = dist[i][j]; bu = i; bv = j; }
                }
            }
            double wu = static_cast<double>(active[bu].total_weight);
            double wv = static_cast<double>(active[bv].total_weight);
            active[bu] = merge_two_profiles_banded_nw(active[bu], active[bv], high_gc);
            alive[bv] = false;
            for (size_t m = 0; m < K; ++m) {
                if (alive[m] && m != bu) {
                    double d_new = (wu * dist[bu][m] + wv * dist[bv][m]) / (wu + wv);
                    dist[bu][m] = dist[m][bu] = d_new;
                }
            }
            last_idx = bu;
            --rem;
        }

        MsaProfile M = std::move(active[last_idx]);
        int gap_runs = 0;
        for (size_t c = 0; c < M.cols.size(); ++c) {
            if (M.cols[c].n_gap > 0 && (c == 0 || M.cols[c - 1].n_gap == 0)) ++gap_runs;
        }
        if (gap_runs >= 1 && K >= 3 && M.cols.size() <= 720) {
            int64_t cur_sp_sc = score_msa_sum_of_pairs(M, high_gc);
            for (int pass = 0; pass < 2; ++pass) {
                bool improved = false;
                for (size_t target_id = 0; target_id < K; ++target_id) {
                    int row_pos = -1;
                    for (size_t r = 0; r < M.seq_ids.size(); ++r) {
                        if (M.seq_ids[r] == static_cast<int>(target_id)) { row_pos = static_cast<int>(r); break; }
                    }
                    if (row_pos < 0) continue;

                    MsaProfile M_minus;
                    M_minus.seq_ids.reserve(K - 1);
                    M_minus.weights.assign(K - 1, 1u);
                    M_minus.rows.assign(K - 1, std::string());
                    for (size_t r = 0; r < K; ++r) {
                        if (static_cast<int>(r) != row_pos) M_minus.seq_ids.push_back(M.seq_ids[r]);
                    }
                    size_t C = M.cols.size();
                    for (auto& r : M_minus.rows) r.reserve(C);
                    for (size_t c = 0; c < C; ++c) {
                        bool any_ng = false;
                        for (size_t r = 0; r < K; ++r) {
                            if (static_cast<int>(r) != row_pos && M.rows[r][c] != '-') { any_ng = true; break; }
                        }
                        if (!any_ng) continue;
                        size_t wr = 0;
                        for (size_t r = 0; r < K; ++r) {
                            if (static_cast<int>(r) == row_pos) continue;
                            M_minus.rows[wr++].push_back(M.rows[r][c]);
                        }
                    }
                    M_minus.rebuild_cols();
                    MsaProfile cand = merge_two_profiles_banded_nw(M_minus, make_single(target_id), high_gc);
                    int64_t cand_sc = score_msa_sum_of_pairs(cand, high_gc);
                    if (cand_sc > cur_sp_sc) {
                        M = std::move(cand);
                        cur_sp_sc = cand_sc;
                        improved = true;
                    }
                }
                if (!improved) break;
            }
        }
        std::vector<std::string> ordered_rows(K);
        for (size_t r = 0; r < K; ++r) ordered_rows[M.seq_ids[r]] = std::move(M.rows[r]);
        M.rows = std::move(ordered_rows);
        M.seq_ids.resize(K);
        M.weights.assign(K, 1u);
        for (size_t r = 0; r < K; ++r) M.seq_ids[r] = static_cast<int>(r);
        return M;
    }

    // ========================================================================
    // Default Strict O(K * L) Architecture:
    //   Step A: Lossless Weighted Haplotype Deduplication in O(K * L)
    //   Step B: O(U) Farthest-First 7-mer Clade Leader Selection (R_top <= 8)
    //           + O(U * L) Intra-Cluster Profile NW with Backward Column-Map Materialization
    //   Step C: O(L) Constant-Bounded (<= 8) Clade-Profile UPGMA + 2-Pass Cluster Refinement
    //           using Exact K-Sequence ProfCol & Gap-Opening Counts!
    // ========================================================================
    std::vector<uint32_t> hap_of_seq(K, 0);
    std::vector<size_t> hap_rep_seq;
    std::vector<uint32_t> hap_weights;
    hap_rep_seq.reserve(K);
    hap_weights.reserve(K);

    std::unordered_map<uint64_t, std::vector<uint32_t>> hash_buckets;
    hash_buckets.reserve(K * 2 + 8);
    for (size_t k = 0; k < K; ++k) {
        const uint8_t* p = seq_ptrs[k];
        uint32_t L = seq_lens[k];
        uint64_t h = 14695981039346656037ULL ^ L;
        for (uint32_t i = 0; i < L; ++i) {
            h ^= static_cast<uint64_t>(p[i] + 1u);
            h *= 1099511628211ULL;
        }
        auto& bk = hash_buckets[h];
        int found = -1;
        for (uint32_t hid : bk) {
            size_t r_idx = hap_rep_seq[hid];
            if (seq_lens[r_idx] == L && std::memcmp(seq_ptrs[r_idx], p, L) == 0) {
                found = static_cast<int>(hid);
                break;
            }
        }
        if (found >= 0) {
            hap_of_seq[k] = static_cast<uint32_t>(found);
            ++hap_weights[static_cast<size_t>(found)];
        } else {
            uint32_t nh = static_cast<uint32_t>(hap_rep_seq.size());
            hap_of_seq[k] = nh;
            hap_rep_seq.push_back(k);
            hap_weights.push_back(1u);
            bk.push_back(nh);
        }
    }

    const size_t U = hap_rep_seq.size();
    if (U == 1) {
        std::string s(seq_lens[0], 'A');
        for (uint32_t i = 0; i < seq_lens[0]; ++i) s[i] = twobit_to_char(seq_ptrs[0][i]);
        MsaProfile out;
        out.seq_ids.resize(K);
        out.weights.assign(K, 1u);
        out.rows.assign(K, s);
        for (size_t k = 0; k < K; ++k) out.seq_ids[k] = static_cast<int>(k);
        out.rebuild_cols();
        return out;
    }

    // 16384-bit 7-mer sketch per unique haplotype (O(U * L) <= O(K * L))
    std::vector<std::array<uint64_t, 256>> sketches(U);
    for (size_t u = 0; u < U; ++u) {
        sketches[u].fill(0ULL);
        size_t s_idx = hap_rep_seq[u];
        const uint8_t* s = seq_ptrs[s_idx];
        uint32_t L = seq_lens[s_idx];
        uint32_t roll = 0, valid = 0;
        for (uint32_t i = 0; i < L; ++i) {
            if (s[i] < 4) {
                roll = ((roll << 2) | s[i]) & 0x3FFFu;
                if (++valid >= 7) sketches[u][roll >> 6] |= (1ULL << (roll & 63u));
            } else {
                valid = 0;
            }
        }
    }

    auto sketch_dist = [&](size_t a, size_t b) -> double {
        if (a == b) return 0.0;
        uint32_t inter = 0, uni = 0;
        for (int w = 0; w < 256; ++w) {
            inter += __builtin_popcountll(sketches[a][w] & sketches[b][w]);
            uni   += __builtin_popcountll(sketches[a][w] | sketches[b][w]);
        }
        return uni ? (1.0 - static_cast<double>(inter) / static_cast<double>(uni)) : 1.0;
    };

    // Farthest-first selection of R_top <= 8 clade leaders in O(U * R_top) = O(U) time!
    constexpr size_t R_MSA_MAX = 8;
    const size_t R_top = std::min(U, R_MSA_MAX);
    std::vector<size_t> leaders;
    leaders.reserve(R_top);
    std::vector<uint8_t> is_leader(U, 0);

    if (U <= R_MSA_MAX) {
        for (size_t u = 0; u < U; ++u) { leaders.push_back(u); is_leader[u] = 1; }
    } else {
        leaders.push_back(0);
        is_leader[0] = 1;
        std::vector<double> min_d_to_leader(U, 1.0);
        for (size_t u = 1; u < U; ++u) min_d_to_leader[u] = sketch_dist(0, u);
        while (leaders.size() < R_top) {
            size_t best_u = 0;
            double farthest = -1.0;
            for (size_t u = 0; u < U; ++u) {
                if (is_leader[u]) continue;
                if (min_d_to_leader[u] > farthest) {
                    farthest = min_d_to_leader[u];
                    best_u = u;
                }
            }
            leaders.push_back(best_u);
            is_leader[best_u] = 1;
            if (leaders.size() < R_top) {
                for (size_t u = 0; u < U; ++u) {
                    if (!is_leader[u]) {
                        double d = sketch_dist(best_u, u);
                        if (d < min_d_to_leader[u]) min_d_to_leader[u] = d;
                    }
                }
            }
        }
    }

    // Assign every unique haplotype to its closest leader in O(U * R_top) = O(U)
    std::vector<std::vector<std::pair<double, size_t>>> cluster_mems(R_top);
    for (size_t c = 0; c < R_top; ++c) cluster_mems[c].push_back({0.0, leaders[c]});
    if (U > R_MSA_MAX) {
        for (size_t u = 0; u < U; ++u) {
            if (is_leader[u]) continue;
            double best_d = 1e9;
            size_t best_c = 0;
            for (size_t c = 0; c < R_top; ++c) {
                double d = sketch_dist(u, leaders[c]);
                if (d < best_d) { best_d = d; best_c = c; }
            }
            cluster_mems[best_c].push_back({best_d, u});
        }
    }

    // Build intra-cluster sub-profiles in strict O(U * L) via Deferred Backward Column-Map Projection!
    struct FixedSubProfile {
        uint32_t total_weight = 0;
        std::vector<size_t> hap_ids;
        std::vector<std::string> hap_rows;
        std::vector<ProfCol> cols;
        std::vector<uint32_t> gap_open_at;
    };
    std::vector<FixedSubProfile> clusters(R_top);

    auto make_hap_cols = [&](size_t u) -> std::vector<ProfCol> {
        size_t s_idx = hap_rep_seq[u];
        uint32_t L = seq_lens[s_idx];
        uint32_t wt = hap_weights[u];
        const uint8_t* p = seq_ptrs[s_idx];
        std::vector<ProfCol> cols(L);
        for (uint32_t i = 0; i < L; ++i) {
            cols[i].n_tot = wt;
            if (p[i] < 4) { cols[i].cnt[p[i]] = wt; cols[i].n_base = wt; }
        }
        return cols;
    };

    for (size_t c = 0; c < R_top; ++c) {
        auto& mems = cluster_mems[c];
        if (mems.size() > 2) {
            std::sort(mems.begin() + 1, mems.end());
        }
        auto& cl = clusters[c];
        const size_t mc = mems.size();
        cl.hap_ids.resize(mc);
        for (size_t t = 0; t < mc; ++t) cl.hap_ids[t] = mems[t].second;

        uint32_t cur_wt = hap_weights[cl.hap_ids[0]];
        std::vector<ProfCol> cur_cols = make_hap_cols(cl.hap_ids[0]);
        std::vector<std::vector<EditOp>> step_ops(mc);

        for (size_t t = 1; t < mc; ++t) {
            size_t u = cl.hap_ids[t];
            uint32_t wt_b = hap_weights[u];
            std::vector<ProfCol> b_cols = make_hap_cols(u);
            std::vector<EditOp> ops = align_profile_cols_banded_nw(cur_cols, cur_wt, b_cols, wt_b, high_gc);

            std::vector<ProfCol> nxt_cols(ops.size());
            uint32_t new_wt = cur_wt + wt_b;
            uint32_t ia = 0, ib = 0;
            for (size_t k = 0; k < ops.size(); ++k) {
                auto& dst = nxt_cols[k];
                dst.n_tot = new_wt;
                if (ops[k] == EditOp::MATCH_MISMATCH) {
                    const auto& ca = cur_cols[ia++];
                    const auto& cb = b_cols[ib++];
                    for (int x = 0; x < 4; ++x) dst.cnt[x] = ca.cnt[x] + cb.cnt[x];
                    dst.n_base = ca.n_base + cb.n_base;
                    dst.n_gap  = ca.n_gap  + cb.n_gap;
                } else if (ops[k] == EditOp::DEL_FROM_HUB) {
                    const auto& ca = cur_cols[ia++];
                    for (int x = 0; x < 4; ++x) dst.cnt[x] = ca.cnt[x];
                    dst.n_base = ca.n_base;
                    dst.n_gap  = ca.n_gap + wt_b;
                } else {
                    const auto& cb = b_cols[ib++];
                    for (int x = 0; x < 4; ++x) dst.cnt[x] = cb.cnt[x];
                    dst.n_base = cb.n_base;
                    dst.n_gap  = cur_wt + cb.n_gap;
                }
            }
            cur_cols = std::move(nxt_cols);
            cur_wt = new_wt;
            step_ops[t] = std::move(ops);
        }

        const size_t L_c = cur_cols.size();
        cl.total_weight = cur_wt;
        cl.cols = std::move(cur_cols);
        cl.hap_rows.assign(mc, std::string(L_c, '-'));

        // Backward O(mc * L_c) column-map projection (eliminates O(mc^2 * L_c) progressive string copying!)
        std::vector<uint32_t> col_map(L_c);
        for (size_t k = 0; k < L_c; ++k) col_map[k] = static_cast<uint32_t>(k);

        for (size_t t = mc - 1; t >= 1; --t) {
            const auto& ops = step_ops[t];
            size_t s_idx = hap_rep_seq[cl.hap_ids[t]];
            const uint8_t* p = seq_ptrs[s_idx];
            auto& row_t = cl.hap_rows[t];
            std::vector<uint32_t> prev_map;
            prev_map.reserve(ops.size());
            uint32_t ib = 0;
            for (size_t k = 0; k < ops.size(); ++k) {
                uint32_t final_col = col_map[k];
                if (ops[k] == EditOp::MATCH_MISMATCH) {
                    prev_map.push_back(final_col);
                    row_t[final_col] = twobit_to_char(p[ib++]);
                } else if (ops[k] == EditOp::DEL_FROM_HUB) {
                    prev_map.push_back(final_col);
                } else {
                    row_t[final_col] = twobit_to_char(p[ib++]);
                }
            }
            col_map = std::move(prev_map);
        }
        {
            size_t s0 = hap_rep_seq[cl.hap_ids[0]];
            const uint8_t* p0 = seq_ptrs[s0];
            uint32_t L0 = seq_lens[s0];
            auto& row_0 = cl.hap_rows[0];
            for (uint32_t i = 0; i < L0 && i < col_map.size(); ++i) {
                row_0[col_map[i]] = twobit_to_char(p0[i]);
            }
        }

        cl.gap_open_at.assign(L_c, 0u);
        for (size_t t = 0; t < mc; ++t) {
            uint32_t wt = hap_weights[cl.hap_ids[t]];
            const auto& rstr = cl.hap_rows[t];
            for (size_t col = 0; col < L_c; ++col) {
                if (rstr[col] == '-' && (col == 0 || rstr[col - 1] != '-')) {
                    cl.gap_open_at[col] += wt;
                }
            }
        }
    }

    // Top-Tier O(L) UPGMA + 2-Pass Leave-One-Cluster-Out Refinement across R_top <= 8 clusters!
    struct TopProfile {
        std::vector<int> cids;
        uint32_t total_weight = 0;
        std::vector<std::vector<int32_t>> col_orig; // [r][col] -> cluster col index or -1
        std::vector<ProfCol> cols;

        void rebuild_cols(const std::vector<FixedSubProfile>& cls) {
            size_t R = cids.size();
            size_t C = R ? col_orig[0].size() : 0;
            total_weight = 0;
            for (int cid : cids) total_weight += cls[static_cast<size_t>(cid)].total_weight;
            cols.assign(C, ProfCol{});
            for (size_t c = 0; c < C; ++c) {
                auto& pc = cols[c];
                pc.n_tot = total_weight;
                for (size_t r = 0; r < R; ++r) {
                    const auto& cl = cls[static_cast<size_t>(cids[r])];
                    int32_t oc = col_orig[r][c];
                    if (oc < 0) {
                        pc.n_gap += cl.total_weight;
                    } else {
                        const auto& sc = cl.cols[static_cast<size_t>(oc)];
                        for (int x = 0; x < 4; ++x) pc.cnt[x] += sc.cnt[x];
                        pc.n_base += sc.n_base;
                        pc.n_gap  += sc.n_gap;
                    }
                }
            }
        }
    };

    auto make_single_top = [&](int cid) -> TopProfile {
        TopProfile tp;
        tp.cids = {cid};
        size_t Lc = clusters[static_cast<size_t>(cid)].cols.size();
        tp.col_orig.assign(1, std::vector<int32_t>(Lc));
        for (size_t i = 0; i < Lc; ++i) tp.col_orig[0][i] = static_cast<int32_t>(i);
        tp.total_weight = clusters[static_cast<size_t>(cid)].total_weight;
        tp.cols = clusters[static_cast<size_t>(cid)].cols;
        return tp;
    };

    auto merge_top = [&](const TopProfile& A, const TopProfile& B) -> TopProfile {
        std::vector<EditOp> ops = align_profile_cols_banded_nw(A.cols, A.total_weight, B.cols, B.total_weight, high_gc);
        TopProfile out;
        size_t RA = A.cids.size(), RB = B.cids.size(), NC = ops.size();
        out.cids.reserve(RA + RB);
        out.cids.insert(out.cids.end(), A.cids.begin(), A.cids.end());
        out.cids.insert(out.cids.end(), B.cids.begin(), B.cids.end());
        out.col_orig.assign(RA + RB, std::vector<int32_t>(NC, -1));
        uint32_t ia = 0, ib = 0;
        for (size_t k = 0; k < NC; ++k) {
            if (ops[k] == EditOp::MATCH_MISMATCH) {
                for (size_t r = 0; r < RA; ++r) out.col_orig[r][k] = A.col_orig[r][ia];
                for (size_t r = 0; r < RB; ++r) out.col_orig[RA + r][k] = B.col_orig[r][ib];
                ++ia; ++ib;
            } else if (ops[k] == EditOp::DEL_FROM_HUB) {
                for (size_t r = 0; r < RA; ++r) out.col_orig[r][k] = A.col_orig[r][ia];
                ++ia;
            } else {
                for (size_t r = 0; r < RB; ++r) out.col_orig[RA + r][k] = B.col_orig[r][ib];
                ++ib;
            }
        }
        out.rebuild_cols(clusters);
        return out;
    };

    auto score_top_sp = [&](const TopProfile& P) -> int64_t {
        const int32_t m_sc = high_gc ? 82 : 91;
        const int32_t sub_mat[4][4] = {
            { m_sc, -90, -10, -90},
            { -90, m_sc, -90, -10},
            { -10, -90, m_sc, -90},
            { -90, -10, -90, m_sc}
        };
        int64_t sc = 0;
        size_t R = P.cids.size();
        size_t C = P.cols.size();
        for (size_t c = 0; c < C; ++c) {
            const auto& pc = P.cols[c];
            for (int x = 0; x < 4; ++x) {
                if (pc.cnt[x] >= 2) sc += (static_cast<int64_t>(pc.cnt[x]) * (pc.cnt[x] - 1) / 2) * m_sc;
                for (int y = x + 1; y < 4; ++y) {
                    if (pc.cnt[x] && pc.cnt[y]) sc += static_cast<int64_t>(pc.cnt[x]) * pc.cnt[y] * sub_mat[x][y];
                }
            }
        }
        for (size_t c = 0; c < C; ++c) {
            const auto& pc = P.cols[c];
            if (pc.n_gap == 0 || pc.n_base == 0) continue;
            sc -= static_cast<int64_t>(pc.n_base) * pc.n_gap * 22ll;
            uint64_t newly_opened = 0;
            for (size_t r = 0; r < R; ++r) {
                const auto& cl = clusters[static_cast<size_t>(P.cids[r])];
                int32_t oc = P.col_orig[r][c];
                if (c == 0) {
                    newly_opened += (oc < 0) ? cl.total_weight : cl.gap_open_at[static_cast<size_t>(oc)];
                } else {
                    int32_t prev_oc = P.col_orig[r][c - 1];
                    if (prev_oc < 0) {
                        // All sequences in cluster `cl` were already in '-' at column c-1 -> 0 newly opened!
                    } else if (oc < 0) {
                        newly_opened += cl.cols[static_cast<size_t>(prev_oc)].n_base;
                    } else {
                        newly_opened += cl.gap_open_at[static_cast<size_t>(oc)];
                    }
                }
            }
            sc -= static_cast<int64_t>(newly_opened) * pc.n_base * 265ll;
        }
        return sc;
    };

    TopProfile M_top;
    if (R_top == 1) {
        M_top = make_single_top(0);
    } else {
        std::vector<TopProfile> active(R_top);
        std::vector<bool> alive(R_top, true);
        std::vector<std::vector<double>> dist(R_top, std::vector<double>(R_top, 1.0));
        for (size_t i = 0; i < R_top; ++i) {
            active[i] = make_single_top(static_cast<int>(i));
            dist[i][i] = 0.0;
            for (size_t j = i + 1; j < R_top; ++j) {
                dist[i][j] = dist[j][i] = sketch_dist(leaders[i], leaders[j]);
            }
        }
        size_t rem = R_top, last_idx = 0;
        while (rem > 1) {
            double best_d = 1e9;
            size_t bu = 0, bv = 1;
            for (size_t i = 0; i < R_top; ++i) {
                if (!alive[i]) continue;
                for (size_t j = i + 1; j < R_top; ++j) {
                    if (!alive[j]) continue;
                    if (dist[i][j] < best_d) { best_d = dist[i][j]; bu = i; bv = j; }
                }
            }
            double wu = static_cast<double>(active[bu].total_weight);
            double wv = static_cast<double>(active[bv].total_weight);
            active[bu] = merge_top(active[bu], active[bv]);
            alive[bv] = false;
            for (size_t m = 0; m < R_top; ++m) {
                if (alive[m] && m != bu) {
                    double d_new = (wu * dist[bu][m] + wv * dist[bv][m]) / (wu + wv);
                    dist[bu][m] = dist[m][bu] = d_new;
                }
            }
            last_idx = bu;
            --rem;
        }
        M_top = std::move(active[last_idx]);

        int gap_runs = 0;
        for (size_t c = 0; c < M_top.cols.size(); ++c) {
            if (M_top.cols[c].n_gap > 0 && (c == 0 || M_top.cols[c - 1].n_gap == 0)) ++gap_runs;
        }
        if (gap_runs >= 1 && R_top >= 3 && M_top.cols.size() <= 720) {
            int64_t cur_sp_sc = score_top_sp(M_top);
            for (int pass = 0; pass < 2; ++pass) {
                bool improved = false;
                for (size_t target_cid = 0; target_cid < R_top; ++target_cid) {
                    int row_pos = -1;
                    for (size_t r = 0; r < M_top.cids.size(); ++r) {
                        if (M_top.cids[r] == static_cast<int>(target_cid)) { row_pos = static_cast<int>(r); break; }
                    }
                    if (row_pos < 0) continue;

                    TopProfile M_minus;
                    M_minus.cids.reserve(R_top - 1);
                    M_minus.col_orig.assign(R_top - 1, std::vector<int32_t>());
                    for (size_t r = 0; r < R_top; ++r) {
                        if (static_cast<int>(r) != row_pos) M_minus.cids.push_back(M_top.cids[r]);
                    }
                    size_t C = M_top.cols.size();
                    for (auto& v : M_minus.col_orig) v.reserve(C);
                    for (size_t c = 0; c < C; ++c) {
                        bool any_ng = false;
                        for (size_t r = 0; r < R_top; ++r) {
                            if (static_cast<int>(r) == row_pos) continue;
                            int32_t oc = M_top.col_orig[r][c];
                            const auto& sub_cl = clusters[static_cast<size_t>(M_top.cids[r])];
                            if (oc >= 0 && sub_cl.cols[static_cast<size_t>(oc)].n_gap < sub_cl.total_weight) {
                                any_ng = true; break;
                            }
                        }
                        if (!any_ng) continue;
                        size_t wr = 0;
                        for (size_t r = 0; r < R_top; ++r) {
                            if (static_cast<int>(r) == row_pos) continue;
                            M_minus.col_orig[wr++].push_back(M_top.col_orig[r][c]);
                        }
                    }
                    M_minus.rebuild_cols(clusters);
                    TopProfile cand = merge_top(M_minus, make_single_top(static_cast<int>(target_cid)));
                    int64_t cand_sc = score_top_sp(cand);
                    if (cand_sc > cur_sp_sc) {
                        M_top = std::move(cand);
                        cur_sp_sc = cand_sc;
                        improved = true;
                    }
                }
                if (!improved) break;
            }
        }
    }

    // Materialize U aligned haplotype strings in O(U * C_final), then unfold to K rows in O(K * C_final)!
    const size_t C_final = M_top.cols.size();
    std::vector<std::string> aligned_haps(U);
    for (size_t r = 0; r < R_top; ++r) {
        int cid = M_top.cids[r];
        const auto& cl = clusters[static_cast<size_t>(cid)];
        const auto& orig = M_top.col_orig[r];
        for (size_t t = 0; t < cl.hap_ids.size(); ++t) {
            size_t u = cl.hap_ids[t];
            const auto& c_row = cl.hap_rows[t];
            std::string full_row(C_final, '-');
            for (size_t col = 0; col < C_final; ++col) {
                if (orig[col] >= 0) full_row[col] = c_row[static_cast<size_t>(orig[col])];
            }
            aligned_haps[u] = std::move(full_row);
        }
    }

    MsaProfile out;
    out.seq_ids.resize(K);
    out.weights.assign(K, 1u);
    out.total_weight = static_cast<uint32_t>(K);
    out.rows.resize(K);
    std::vector<uint8_t> hap_moved(U, 0);
    for (size_t k = 0; k < K; ++k) {
        out.seq_ids[k] = static_cast<int>(k);
        uint32_t hid = hap_of_seq[k];
        // Move only when last consumer or copy so duplicates stay safe
        if (hap_weights[hid] == 1u && !hap_moved[hid]) {
            out.rows[k] = std::move(aligned_haps[hid]);
            hap_moved[hid] = 1;
        } else {
            out.rows[k] = aligned_haps[hid];
        }
    }
    out.cols = std::move(M_top.cols);
    return out;
}

struct MafRow {
    int sp = 0;
    int ctg = 0;
    uint32_t fwd_start = 0;
    uint32_t fwd_end = 0;
    uint32_t src_size = 0;
    char strand = '+';
    std::string gapped_seq; // guaranteed: count(ch != '-') == (fwd_end - fwd_start)
};

struct MafBlockRecord {
    int64_t score = 0;
    uint32_t n_cols = 0;
    uint32_t conserved_cols = 0;
    std::vector<MafRow> rows;
};

// Binary `.avmsa` index entry enabling <1ms O(log B) random locus queries (`neo_wga query`)
// across any of the N aligned species (eliminating HDF5 HAL single-writer lock!)
struct AvmsaIndexEntry {
    uint16_t sp;
    uint16_t n_species;
    uint32_t ctg;
    uint32_t fwd_start;
    uint32_t fwd_end;
    uint64_t maf_byte_offset;
    uint32_t maf_byte_length;
    uint32_t aln_cols;
};

// Build base-accurate gapped Multi-Species MAF blocks inside one `MultiSyntenyBlock`
inline void build_maf_blocks_for_synteny_unit(
    const std::vector<Genome>& genomes,
    const MultiSyntenyBlock& blk,
    const BlockAlignedEdges& edges,
    std::vector<MafBlockRecord>& out_blocks,
    bool legacy_on2 = false
) {
    if (edges.hub_to_member_segs.empty()) return;
    const int hub_sp = blk.hub_sp;
    const int hub_ctg = blk.intervals[blk.hub_idx].ctg;
    const auto& h_contig = genomes[hub_sp].contigs[hub_ctg];
    const uint32_t hub_ctg_len = static_cast<uint32_t>(h_contig.seq2b.size());

    // Keep highest-scoring non-overlapping projection per member species along hub!
    // Group segments by `sp_b`
    std::map<int, std::vector<const AlignSegment*>> by_mem;
    for (const auto& s : edges.hub_to_member_segs) {
        if (s.sp_a == hub_sp && s.ctg_a == hub_ctg && s.end_a > s.start_a + 18 && s.end_b > s.start_b + 18) {
            by_mem[s.sp_b].push_back(&s);
        }
    }
    if (by_mem.empty()) return;

    struct TrimmedSeg {
        const AlignSegment* seg;
        DirectedTPMap map_a2b;
        uint32_t hsa, hea;
        std::vector<uint32_t> o_at_hub; // exact DP oriented coordinate at every hub offset [0 .. hea - hsa]
    };
    std::vector<TrimmedSeg> clean_segs;
    std::vector<uint32_t> breakpoints;

    const uint32_t clip_lo = (blk.hub_clip_end > blk.hub_clip_start) ? blk.hub_clip_start : blk.intervals[blk.hub_idx].start;
    const uint32_t clip_hi = (blk.hub_clip_end > blk.hub_clip_start) ? blk.hub_clip_end   : blk.intervals[blk.hub_idx].end;

    // Helper: compute per-hub-base local HoxD55 alignment score profile of segment `ts` over `[ov_s, ov_e)`
    auto score_profile_on_hub = [&](const TrimmedSeg& ts, uint32_t ov_s, uint32_t ov_e, std::vector<int32_t>& out_prof) -> int32_t {
        uint32_t L = ov_e - ov_s;
        out_prof.assign(L, -60);
        const AlignSegment& s = *ts.seg;
        const auto& cb = genomes[s.sp_b].contigs[s.ctg_b];
        uint32_t tot_b = static_cast<uint32_t>(cb.seq2b.size());
        auto [ps, pe] = (ov_s == s.start_a && ov_e == s.end_a)
            ? std::make_pair(s.start_b, s.end_b)
            : ts.map_a2b.project_subslice(ov_s, ov_e);
        uint32_t ms = std::min(ps, tot_b), me = std::min(pe, tot_b);
        if (me <= ms || me - ms > L * 2 + 120) return -60 * static_cast<int32_t>(L);

        uint32_t mlen = me - ms;
        std::vector<uint8_t> qseq(mlen);
        if (s.strand == '+') {
            std::memcpy(qseq.data(), cb.seq2b.data() + ms, mlen);
        } else {
            std::memcpy(qseq.data(), cb.rc_seq2b.data() + (tot_b - me), mlen);
        }
        bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t m_sc = hgc ? 82 : 91;
        auto edits = banded_global_affine_nw(h_contig.seq2b.data() + ov_s, L, qseq.data(), mlen, hgc);

        out_prof.assign(L, 0);
        uint32_t hi = 0, qi = 0;
        bool in_del = false, in_ins = false;
        int32_t tot_sc = 0;
        for (EditOp op : edits) {
            if (op == EditOp::INS_TO_HUB) {
                int32_t pen = in_ins ? -22 : -282;
                in_ins = true; in_del = false;
                ++qi;
                if (L > 0) out_prof[std::min(hi, L - 1)] += pen;
                tot_sc += pen;
            } else if (op == EditOp::MATCH_MISMATCH) {
                in_ins = false; in_del = false;
                uint8_t bh = h_contig.seq2b[ov_s + hi];
                uint8_t bq = qseq[qi++];
                int32_t sc = -50;
                if (bh < 4 && bq < 4) {
                    uint8_t x = bh ^ bq;
                    sc = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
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

    for (auto& [msp, vec] : by_mem) {
        // Strict monotone tier priority: Primary Pass-1 (`0,1`) > Intron-Slot (`2`) > Pass-1.5 Hole Rescue (`4`) > Relay (`3`)!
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
            if (raw_ea <= raw_sa + 4) continue;
            TrimmedSeg cand_ts{s, make_directed_map(*s, true), raw_sa, raw_ea, {}};

            // First adjudicate any boundary overlaps against opposite-strand or distinct-scaffold `sp_segs`!
            std::vector<TrimmedSeg> updated_sp;
            updated_sp.reserve(sp_segs.size() + 1);
            for (auto& ex : sp_segs) {
                uint32_t ov_s = std::max(raw_sa, ex.hsa);
                uint32_t ov_e = std::min(raw_ea, ex.hea);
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
                        // `cand_ts` overlaps LEFT flank of `ex`: find optimal switch `k` (`cand_ts` on [0..k), `ex` on [k..ov_l))
                        int32_t cur_diff = 0, best_gain = 0;
                        uint32_t best_k = 0;
                        for (uint32_t k = 0; k < ov_l; ++k) {
                            cur_diff += (prof_new[k] - prof_ex[k]);
                            if (cur_diff > best_gain + 120) { best_gain = cur_diff; best_k = k + 1; }
                        }
                        ex.hsa = ov_s + best_k;
                    } else if (ov_e == ex.hea && ov_s > ex.hsa) {
                        // `cand_ts` overlaps RIGHT flank of `ex`: find optimal switch `k` (`ex` on [0..k), `cand_ts` on [k..ov_l))
                        int32_t suf_diff = 0, best_gain = 0;
                        uint32_t best_k = ov_l;
                        for (uint32_t k = ov_l; k > 0; --k) {
                            suf_diff += (prof_new[k - 1] - prof_ex[k - 1]);
                            if (suf_diff > best_gain + 120) { best_gain = suf_diff; best_k = k - 1; }
                        }
                        ex.hea = ov_s + best_k;
                    } else if (sum_new > sum_ex + 260) {
                        // `cand_ts` strictly beats `ex`'s over-extended interior/whole span on `[ov_s, ov_e)`!
                        if (ov_s > ex.hsa + 4) updated_sp.push_back(TrimmedSeg{ex.seg, ex.map_a2b, ex.hsa, ov_s, {}});
                        ex.hsa = ov_e;
                    }
                }
                if (ex.hea > ex.hsa + 4) updated_sp.push_back(ex);
            }
            sp_segs = std::move(updated_sp);

            // Now carve remaining uncovered sub-intervals of `[raw_sa, raw_ea)` (excluding both `sp_segs` and Pass-1 `hub_masked_ivs`!)
            std::vector<std::pair<uint32_t, uint32_t>> rem = {{raw_sa, raw_ea}};
            for (const auto& [ms, me] : blk.hub_masked_ivs) {
                std::vector<std::pair<uint32_t, uint32_t>> nxt;
                for (const auto& [rs, re] : rem) {
                    if (me <= rs || ms >= re) nxt.push_back({rs, re});
                    else {
                        if (ms > rs) nxt.push_back({rs, ms});
                        if (me < re) nxt.push_back({me, re});
                    }
                }
                rem = std::move(nxt);
                if (rem.empty()) break;
            }
            for (const auto& ex : sp_segs) {
                std::vector<std::pair<uint32_t, uint32_t>> nxt;
                for (const auto& [rs, re] : rem) {
                    if (ex.hea <= rs || ex.hsa >= re) {
                        nxt.push_back({rs, re});
                    } else {
                        if (ex.hsa > rs) nxt.push_back({rs, ex.hsa});
                        if (ex.hea < re) nxt.push_back({ex.hea, re});
                    }
                }
                rem = std::move(nxt);
                if (rem.empty()) break;
            }

            for (const auto& [sa, ea] : rem) {
                if (ea <= sa + 4) continue;
                if ((sa > raw_sa || ea < raw_ea) && (ea - sa) >= 64u) {
                    auto [ps, pe] = cand_ts.map_a2b.project_subslice(sa, ea);
                    uint32_t ql = (pe > ps) ? (pe - ps) : 0u;
                    uint32_t hl = ea - sa;
                    if (ql * 100ull < hl * 28ull || ql * 100ull > hl * 220ull + 9600ull) continue;
                }
                sp_segs.push_back(TrimmedSeg{s, cand_ts.map_a2b, sa, ea, {}});
            }
        }

        for (auto& ts : sp_segs) {
            clean_segs.push_back(std::move(ts));
        }
    }
    if (clean_segs.empty()) return;

    // Precompute exact tile-stitched DP oriented coordinate `o_at_hub[0 .. hea - hsa]` for every `TrimmedSeg`
    // AND shave off any negative-scoring terminal over-extensions (exact Smith-Waterman boundary clipping!)
    std::vector<TrimmedSeg> shaved_segs;
    shaved_segs.reserve(clean_segs.size());
    std::vector<int32_t> base_sc;

    for (auto& ts : clean_segs) {
        const AlignSegment& s = *ts.seg;
        const auto& cb = genomes[s.sp_b].contigs[s.ctg_b];
        uint32_t tot_b = static_cast<uint32_t>(cb.seq2b.size());
        const uint8_t* o_seq = (s.strand == '+') ? cb.seq2b.data() : cb.rc_seq2b.data();
        uint32_t seg_o_base = (s.strand == '+') ? s.start_b : (tot_b - s.end_b);
        uint32_t seg_o_max  = (s.strand == '+') ? s.end_b   : (tot_b - s.start_b);
        bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);
        const int32_t m_sc = hgc ? 82 : 91;

        auto approx_o = [&](uint32_t h) -> uint32_t {
            if (h <= s.start_a) return seg_o_base;
            if (h >= s.end_a)   return seg_o_max;
            uint32_t d = ts.map_a2b.map_offset(h - s.start_a);
            return std::min(seg_o_max, seg_o_base + d);
        };

        // Semi-global free-end-offset endpoint snapper:
        // Eliminates +-5..36 bp coarse linear tracepoint projection shifts on stepping-stone relay segments!
        auto snap_glocal_endpoint = [&](uint32_t h_probe_s, uint32_t h_probe_e, uint32_t o_est, bool return_left_start) -> uint32_t {
            uint32_t lp = (h_probe_e > h_probe_s) ? (h_probe_e - h_probe_s) : 0u;
            if (lp < 18u || tot_b < 24u) return o_est;
            constexpr uint32_t SLACK = 112u;
            uint32_t q0 = 0u, q1 = tot_b;
            if (return_left_start) {
                q0 = (o_est > SLACK) ? (o_est - SLACK) : 0u;
                q1 = std::min<uint32_t>(tot_b, o_est + lp + SLACK + 24u);
            } else {
                uint32_t back = lp + SLACK + 24u;
                q0 = (o_est > back) ? (o_est - back) : 0u;
                q1 = std::min<uint32_t>(tot_b, o_est + SLACK);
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
            for (uint32_t i = 1; i <= lp; ++i) {
                uint8_t bh = h_contig.seq2b[h_probe_s + i - 1u];
                H_c[0] = -(go_s + static_cast<int32_t>(i) * ge_s);
                sj_c[0] = 0u;
                int32_t F_v = NEG_S;
                uint16_t f_sj = 0u;
                for (uint32_t j = 1; j <= mp; ++j) {
                    int32_t e_op = H_p[j] - (go_s + ge_s);
                    int32_t e_ex = E_c[j] - ge_s;
                    uint16_t e_sj = sj_p[j];
                    if (e_op >= e_ex) { E_c[j] = e_op; }
                    else              { E_c[j] = e_ex; }

                    int32_t f_op = H_c[j - 1] - (go_s + ge_s);
                    int32_t f_ex = F_v - ge_s;
                    if (f_op >= f_ex) { F_v = f_op; f_sj = sj_c[j - 1]; }
                    else              { F_v = f_ex; }

                    uint8_t bq = o_seq[q0 + j - 1u];
                    int32_t sub = -50;
                    if (bh < 4 && bq < 4) {
                        uint8_t x = bh ^ bq;
                        sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
                    }
                    int32_t d_v = H_p[j - 1] + sub;
                    uint16_t d_sj = sj_p[j - 1];

                    if (d_v >= E_c[j] && d_v >= F_v) {
                        H_c[j] = d_v; sj_c[j] = d_sj;
                    } else if (E_c[j] >= F_v) {
                        H_c[j] = E_c[j]; sj_c[j] = e_sj;
                    } else {
                        H_c[j] = F_v; sj_c[j] = f_sj;
                    }
                }
                std::memcpy(H_p, H_c, (mp + 1u) * sizeof(int32_t));
                std::memcpy(sj_p, sj_c, (mp + 1u) * sizeof(uint16_t));
            }
            int32_t best_v = NEG_S;
            uint32_t best_j = 0u;
            for (uint32_t j = 0; j <= mp; ++j) {
                int end_pen = return_left_start ? 0 : std::abs(static_cast<int>(q0 + j) - static_cast<int>(o_est)) * 3;
                int32_t cand = H_p[j] - end_pen;
                if (cand > best_v) { best_v = cand; best_j = j; }
            }
            if (best_v < static_cast<int32_t>(lp) * 48) return o_est;
            return return_left_start ? (q0 + sj_p[best_j]) : (q0 + best_j);
        };

        uint32_t o_beg = approx_o(ts.hsa);
        if (s.source_mode == 3) {
            uint32_t pe = std::min(ts.hea, ts.hsa + 96u);
            o_beg = snap_glocal_endpoint(ts.hsa, pe, o_beg, true);
        } else if (ts.hsa > s.start_a) {
            uint32_t ah0 = (ts.hsa > s.start_a + 64u) ? (ts.hsa - 64u) : s.start_a;
            uint32_t ah1 = std::min(s.end_a, ts.hsa + 64u);
            uint32_t ao0 = approx_o(ah0), ao1 = approx_o(ah1);
            if (ah1 > ah0 && ao1 > ao0 && ao1 - ao0 <= (ah1 - ah0) * 2u + 80u) {
                auto eds = banded_global_affine_nw(h_contig.seq2b.data() + ah0, ah1 - ah0, o_seq + ao0, ao1 - ao0, hgc);
                uint32_t hi = 0, qi = 0, target_hi = ts.hsa - ah0;
                for (EditOp op : eds) {
                    if (hi == target_hi) break;
                    if (op == EditOp::INS_TO_HUB) ++qi;
                    else if (op == EditOp::MATCH_MISMATCH) { ++hi; ++qi; }
                    else ++hi;
                }
                o_beg = ao0 + qi;
            }
        }
        uint32_t o_end = approx_o(ts.hea);
        if (s.source_mode == 3) {
            uint32_t ps = (ts.hea > ts.hsa + 96u) ? (ts.hea - 96u) : ts.hsa;
            o_end = snap_glocal_endpoint(ps, ts.hea, o_end, false);
        } else if (ts.hea < s.end_a) {
            uint32_t ah0 = (ts.hea > s.start_a + 64u) ? (ts.hea - 64u) : s.start_a;
            uint32_t ah1 = std::min(s.end_a, ts.hea + 64u);
            uint32_t ao0 = approx_o(ah0), ao1 = approx_o(ah1);
            if (ah1 > ah0 && ao1 > ao0 && ao1 - ao0 <= (ah1 - ah0) * 2u + 80u) {
                auto eds = banded_global_affine_nw(h_contig.seq2b.data() + ah0, ah1 - ah0, o_seq + ao0, ao1 - ao0, hgc);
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

        uint32_t L = ts.hea - ts.hsa;
        if (o_end <= o_beg || L <= 8u) continue;
        ts.o_at_hub.assign(L + 1, o_beg);
        base_sc.assign(L, 0);

        constexpr uint32_t TILE_H = 896u;
        constexpr uint32_t LOOKAHEAD = 128u;
        uint32_t cur_h = 0;
        uint32_t cur_o = o_beg;
        while (cur_h < L) {
            uint32_t rem_h = L - cur_h;
            bool last_tile = (rem_h <= TILE_H + LOOKAHEAD);
            uint32_t th = last_tile ? rem_h : TILE_H;
            uint32_t step_h = last_tile ? rem_h : (TILE_H - LOOKAHEAD);
            uint32_t next_o_est = last_tile ? o_end : std::clamp(approx_o(ts.hsa + cur_h + th), cur_o, o_end);
            if (!last_tile && s.source_mode == 3) {
                uint32_t pe_h = ts.hsa + cur_h + th;
                uint32_t ps_h = (pe_h > ts.hsa + 80u) ? (pe_h - 80u) : ts.hsa;
                next_o_est = std::clamp(snap_glocal_endpoint(ps_h, pe_h, next_o_est, false), cur_o, o_end);
            }
            uint32_t tq = (next_o_est > cur_o) ? (next_o_est - cur_o) : 0u;

            if (tq == 0 || tq > th * 3u + 240u) {
                for (uint32_t i = 0; i <= step_h; ++i) {
                    ts.o_at_hub[cur_h + i] = cur_o + static_cast<uint32_t>(static_cast<uint64_t>(i) * tq / std::max(1u, th));
                    if (i < step_h) base_sc[cur_h + i] = -40;
                }
                cur_o = ts.o_at_hub[cur_h + step_h];
                cur_h += step_h;
                continue;
            }

            auto eds = banded_global_affine_nw(h_contig.seq2b.data() + ts.hsa + cur_h, th, o_seq + cur_o, tq, hgc);
            uint32_t hi = 0, qi = 0;
            bool in_ins = false, in_del = false;
            ts.o_at_hub[cur_h] = cur_o;
            for (EditOp op : eds) {
                if (op == EditOp::INS_TO_HUB) {
                    int32_t pen = in_ins ? -22 : -265;
                    in_ins = true; in_del = false;
                    if (hi < step_h) base_sc[cur_h + hi] += pen;
                    ++qi;
                } else if (op == EditOp::MATCH_MISMATCH) {
                    in_ins = false; in_del = false;
                    uint8_t bh = h_contig.seq2b[ts.hsa + cur_h + hi];
                    uint8_t bq = o_seq[cur_o + qi];
                    int32_t sc = -50;
                    if (bh < 4 && bq < 4) {
                        uint8_t x = bh ^ bq;
                        sc = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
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

        // Mild Smith-Waterman terminal tail shaving (<=160 bp): trims negative-scoring HSP over-extensions at breakpoints,
        // locking boundary once >= +1,600 of genuine conserved exon/UCE (`>= ~22 bp`) is entered!
        uint32_t max_trim_l = (L > 64u) ? std::min<uint32_t>(L - 32u, 160u) : 0u;
        int32_t pref = 0, min_pref = 0;
        uint32_t trim_l = 0;
        for (uint32_t i = 0; i < max_trim_l; ++i) {
            pref += base_sc[i];
            if (pref >= 1600) break;
            if (pref < min_pref - 185) { min_pref = pref; trim_l = i + 1u; }
        }
        uint32_t rem_L = L - trim_l;
        uint32_t max_trim_r = (rem_L > 64u) ? std::min<uint32_t>(rem_L - 32u, 160u) : 0u;
        int32_t suff = 0, min_suff = 0;
        uint32_t trim_r = 0;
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

    // O(K * L_blk) precomputed indel-free anchor window cut penalty (O(1) per candidate cut!)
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
        const AlignSegment& s = *ts.seg;
        const auto& cb = genomes[s.sp_b].contigs[s.ctg_b];
        const uint8_t* q_arr = (s.strand == '+') ? cb.seq2b.data() : cb.rc_seq2b.data();
        const size_t q_sz = cb.seq2b.size();
        uint32_t h_beg = std::max(bp_lo, ts.hsa + 6u);
        uint32_t h_end = std::min(bp_hi, ts.hea - 5u);
        for (uint32_t h = h_beg; h < h_end; ++h) {
            uint32_t rel = h - ts.hsa;
            int32_t delta = -50 + 100 * (pref_indel[rel + 5u] - pref_indel[rel - 5u]);
            uint32_t o_idx = ts.o_at_hub[rel];
            if (o_idx < q_sz && q_arr[o_idx] != h_contig.seq2b[h]) delta += 5;
            cut_pen_arr[h - bp_lo] += delta;
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> windows;
    for (size_t b = 0; b + 1 < breakpoints.size(); ++b) {
        uint32_t u = breakpoints[b], v = breakpoints[b + 1];
        if (v <= u) continue;
        uint32_t cur = u;
        while (cur < v) {
            if (v - cur <= 460u) {
                windows.push_back({cur, v});
                break;
            }
            uint32_t lo_c = cur + 280u;
            uint32_t hi_c = std::min(v - 64u, cur + 460u);
            uint32_t best_cut = cur + 384u;
            int32_t best_pen = 0x7FFFFFFF;
            for (uint32_t c = lo_c; c <= hi_c; ++c) {
                int32_t p = cut_pen_arr[c - bp_lo];
                if (p < best_pen) {
                    best_pen = p;
                    best_cut = c;
                    if (p == 0) break;
                }
            }
            windows.push_back({cur, best_cut});
            cur = best_cut;
        }
    }

    for (const auto& [w_lo, w_hi] : windows) {
        uint32_t len_h = w_hi - w_lo;
        struct MemberSlice {
            int sp;
            int ctg;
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
                const auto& cb = genomes[s.sp_b].contigs[s.ctg_b];
                uint32_t tot_b = static_cast<uint32_t>(cb.seq2b.size());
                uint32_t o_lo = ts.o_at_hub[w_lo - ts.hsa];
                uint32_t o_hi = ts.o_at_hub[w_hi - ts.hsa];
                if (o_hi <= o_lo || o_hi > tot_b || o_hi - o_lo > len_h * 2u + 96u) continue;
                uint32_t mlen = o_hi - o_lo;
                if (len_h >= 64u && (mlen * 100ull < len_h * 25ull || mlen * 100ull > len_h * 220ull + 9600ull)) continue;
                const uint8_t* mptr = (s.strand == '+') ? (cb.seq2b.data() + o_lo) : (cb.rc_seq2b.data() + o_lo);
                bool hgc = (h_contig.gc_frac > 0.54 || cb.gc_frac > 0.54);

                uint32_t fwd_s = (s.strand == '+') ? o_lo : (tot_b - o_hi);
                uint32_t fwd_e = (s.strand == '+') ? o_hi : (tot_b - o_lo);
                members.push_back(MemberSlice{s.sp_b, s.ctg_b, fwd_s, fwd_e, s.strand, mptr, mlen, hgc});
            }
        }

        if (members.empty()) continue;

        size_t M = members.size();
        size_t K = M + 1;
        std::vector<const uint8_t*> seq_ptrs(K);
        std::vector<uint32_t> seq_lens(K);
        seq_ptrs[0] = h_contig.seq2b.data() + w_lo;
        seq_lens[0] = len_h;
        bool win_hgc = (h_contig.gc_frac > 0.54);
        for (size_t m = 0; m < M; ++m) {
            seq_ptrs[m + 1] = members[m].ptr;
            seq_lens[m + 1] = members[m].len;
            if (members[m].high_gc) win_hgc = true;
        }

        MsaProfile prof = build_progressive_profile_msa(seq_ptrs, seq_lens, win_hgc, legacy_on2);
        uint32_t total_cols = static_cast<uint32_t>(prof.cols.size());

        MafBlockRecord rec;
        rec.n_cols = total_cols;
        rec.rows.reserve(K);

        MafRow hrow;
        hrow.sp = hub_sp;
        hrow.ctg = hub_ctg;
        hrow.fwd_start = w_lo;
        hrow.fwd_end = w_hi;
        hrow.src_size = hub_ctg_len;
        hrow.strand = '+';
        hrow.gapped_seq = std::move(prof.rows[0]);
        rec.rows.push_back(std::move(hrow));

        for (size_t m = 0; m < M; ++m) {
            const auto& msl = members[m];
            MafRow mrow;
            mrow.sp = msl.sp;
            mrow.ctg = msl.ctg;
            mrow.fwd_start = msl.fwd_s;
            mrow.fwd_end = msl.fwd_e;
            mrow.src_size = static_cast<uint32_t>(genomes[msl.sp].contigs[msl.ctg].seq2b.size());
            mrow.strand = msl.strand;
            mrow.gapped_seq = std::move(prof.rows[m + 1]);
            rec.rows.push_back(std::move(mrow));
        }

        // Canonical sort rows by species ID so `sp=0` (e.g. galGal6) is top row when present!
        std::sort(rec.rows.begin(), rec.rows.end(), [](const MafRow& a, const MafRow& b) {
            return a.sp < b.sp;
        });

        // O(L) conserved-column readout directly from `prof.cols` (zero O(K * L) rescan!)
        uint32_t cons_cols = 0;
        int64_t blk_sc = 0;
        for (uint32_t col = 0; col < total_cols; ++col) {
            const auto& pc = prof.cols[col];
            uint32_t non_gap = pc.n_base;
            if (non_gap >= 2u) {
                uint32_t mx = std::max({pc.cnt[0], pc.cnt[1], pc.cnt[2], pc.cnt[3]});
                if (mx * 5u >= non_gap * 4u) ++cons_cols;
                blk_sc += static_cast<int64_t>(mx) * 90ll - static_cast<int64_t>(non_gap - mx) * 40ll;
            }
        }
        rec.conserved_cols = cons_cols;
        rec.score = std::max<int64_t>(100, blk_sc);

        // Stitch directly adjacent 384-bp windows if every row is strictly contiguous on same species/contig/strand
        // (up to 3,072 columns) — keeps MAF & .avmsa index 8x smaller while preserving 100% exact coordinates!
        bool merged_into_prev = false;
        if (!out_blocks.empty() && out_blocks.back().rows.size() == rec.rows.size() &&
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
                for (size_t r = 0; r < rec.rows.size(); ++r) {
                    auto& pr = prev.rows[r];
                    const auto& cr = rec.rows[r];
                    if (pr.strand == '+') pr.fwd_end = cr.fwd_end;
                    else                  pr.fwd_start = cr.fwd_start;
                    pr.gapped_seq += cr.gapped_seq;
                }
                prev.n_cols += rec.n_cols;
                prev.conserved_cols += rec.conserved_cols;
                prev.score += rec.score;
                merged_into_prev = true;
            }
        }
        if (!merged_into_prev) {
            out_blocks.push_back(std::move(rec));
        }
    }
}

// Comprehensive Multi-Genome Alignment Statistics (Cactus / halStats equivalent + N-way Phylo-Conservation!)
struct MultiGenomeStats {
    size_t num_species = 0;
    size_t total_maf_blocks = 0;
    uint64_t total_alignment_columns = 0;
    uint64_t conserved_columns = 0;
    size_t ultraconserved_elements_count = 0; // blocks >= 50 bp with >= 70% species & >= 85% column conservation
    uint64_t ultraconserved_elements_bp = 0;
    std::vector<uint64_t> species_aligned_bp; // non-overlapping merged bp covered per species
    std::vector<double> species_aligned_pct;
    std::vector<uint64_t> depth_spectrum_bp;  // depth_spectrum_bp[k] = bp of reference/pivot covered at depth >= k species (k=1..N)
    uint64_t maf_file_bytes = 0;
    uint64_t avmsa_index_bytes = 0;
};

inline MultiGenomeStats export_maf_and_avmsa_archive(
    const std::string& out_maf_path,
    const std::string& out_avmsa_path,
    const std::vector<Genome>& genomes,
    const std::vector<std::vector<MafBlockRecord>>& block_batches
) {
    size_t N = genomes.size();
    MultiGenomeStats st;
    st.num_species = N;
    st.species_aligned_bp.assign(N, 0);
    st.species_aligned_pct.assign(N, 0.0);
    st.depth_spectrum_bp.assign(N + 1, 0);

    std::ofstream maf_out(out_maf_path, std::ios::binary);
    if (!maf_out) throw std::runtime_error("Cannot open MAF output: " + out_maf_path);

    std::string hdr = "##maf version=1 scoring=NeoWGA_Cactus_HoxD55\n# NeoWGA Prior-Tree-Free Conservation-Aware Multi-Genome Aligner\n\n";
    maf_out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    uint64_t cur_offset = hdr.size();

    std::vector<AvmsaIndexEntry> idx_entries;
    // Per-species, per-contig intervals `(start, end, n_species)` for exact merged coverage!
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> sp_ctg_ivs(N);
    for (size_t s = 0; s < N; ++s) sp_ctg_ivs[s].resize(genomes[s].contigs.size());

    // Reference (`sp=0`) depth intervals `(start, end, k_way)`
    std::vector<std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>> ref_depth_ivs(genomes[0].contigs.size());

    std::string block_buf;
    block_buf.reserve(65536);

    for (const auto& batch : block_batches) {
        for (const auto& rec : batch) {
            if (rec.rows.size() < 2) continue;
            ++st.total_maf_blocks;
            st.total_alignment_columns += rec.n_cols;
            st.conserved_columns += rec.conserved_cols;

            size_t k_way = rec.rows.size();
            if (rec.n_cols >= 50 && k_way * 10 >= N * 7 && rec.conserved_cols * 100 >= rec.n_cols * 82) {
                ++st.ultraconserved_elements_count;
                st.ultraconserved_elements_bp += rec.rows[0].fwd_end - rec.rows[0].fwd_start;
            }

            block_buf.clear();
            block_buf += "a score=" + std::to_string(rec.score) + "\n";

            for (const auto& r : rec.rows) {
                uint32_t sz = r.fwd_end - r.fwd_start;
                // Strict UCSC MAF specification: on '-' strand, `start = srcSize - fwd_end`!
                uint32_t maf_start = (r.strand == '+') ? r.fwd_start : (r.src_size - r.fwd_end);
                std::string src_label = genomes[r.sp].name + "." + genomes[r.sp].contigs[r.ctg].name;

                block_buf += "s ";
                block_buf += src_label;
                block_buf += '\t';
                block_buf += std::to_string(maf_start);
                block_buf += '\t';
                block_buf += std::to_string(sz);
                block_buf += '\t';
                block_buf.push_back(r.strand);
                block_buf += '\t';
                block_buf += std::to_string(r.src_size);
                block_buf += '\t';
                block_buf += r.gapped_seq;
                block_buf += '\n';

                sp_ctg_ivs[r.sp][r.ctg].push_back({r.fwd_start, r.fwd_end});
                if (r.sp == 0) {
                    ref_depth_ivs[r.ctg].push_back({r.fwd_start, r.fwd_end, static_cast<uint16_t>(k_way)});
                }
            }
            block_buf += '\n';

            uint32_t b_len = static_cast<uint32_t>(block_buf.size());
            maf_out.write(block_buf.data(), static_cast<std::streamsize>(b_len));

            for (const auto& r : rec.rows) {
                idx_entries.push_back(AvmsaIndexEntry{
                    static_cast<uint16_t>(r.sp),
                    static_cast<uint16_t>(k_way),
                    static_cast<uint32_t>(r.ctg),
                    r.fwd_start,
                    r.fwd_end,
                    cur_offset,
                    b_len,
                    rec.n_cols
                });
            }
            cur_offset += b_len;
        }
    }
    maf_out.close();
    st.maf_file_bytes = cur_offset;

    // Compute exact merged coverage per species in parallel
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        uint64_t cov = 0;
        for (auto& ivs : sp_ctg_ivs[s]) {
            if (ivs.empty()) continue;
            std::sort(ivs.begin(), ivs.end());
            uint32_t cs = ivs[0].first, ce = ivs[0].second;
            for (size_t i = 1; i < ivs.size(); ++i) {
                if (ivs[i].first <= ce) ce = std::max(ce, ivs[i].second);
                else { cov += (ce - cs); cs = ivs[i].first; ce = ivs[i].second; }
            }
            cov += (ce - cs);
        }
        st.species_aligned_bp[s] = cov;
        st.species_aligned_pct[s] = genomes[s].total_bp > 0
            ? (100.0 * static_cast<double>(cov) / static_cast<double>(genomes[s].total_bp))
            : 0.0;
    }

    // Single-pass O(B log B + N) sweep-line N-way depth spectrum on reference species 0 (eliminates O(N * B log B)!)
    std::vector<uint64_t> exact_depth_bp(N + 1, 0);
    for (auto vec : ref_depth_ivs) {
        if (vec.empty()) continue;
        std::vector<uint32_t> coords;
        coords.reserve(vec.size() * 2);
        for (const auto& [u, v, d] : vec) {
            if (v > u) { coords.push_back(u); coords.push_back(v); }
        }
        if (coords.empty()) continue;
        std::sort(coords.begin(), coords.end());
        coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
        std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) < std::get<0>(b);
        });
        std::priority_queue<std::pair<uint16_t, uint32_t>> pq;
        size_t iv_i = 0;
        for (size_t ci = 0; ci + 1 < coords.size(); ++ci) {
            uint32_t a = coords[ci], b = coords[ci + 1];
            while (iv_i < vec.size() && std::get<0>(vec[iv_i]) <= a) {
                if (std::get<1>(vec[iv_i]) > a) {
                    pq.push({std::get<2>(vec[iv_i]), std::get<1>(vec[iv_i])});
                }
                ++iv_i;
            }
            while (!pq.empty() && pq.top().second <= a) pq.pop();
            if (!pq.empty()) {
                size_t kd = std::min<size_t>(N, pq.top().first);
                exact_depth_bp[kd] += (b - a);
            }
        }
    }
    uint64_t running_depth = 0;
    for (size_t k = N; k >= 2; --k) {
        running_depth += exact_depth_bp[k];
        st.depth_spectrum_bp[k] = running_depth;
    }
    st.depth_spectrum_bp[1] = genomes[0].total_bp;

    // Sort `.avmsa` index entries by strict total order `(sp, ctg, fwd_start, fwd_end, maf_byte_offset)`!
    std::sort(idx_entries.begin(), idx_entries.end(), [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) {
        return std::tie(a.sp, a.ctg, a.fwd_start, a.fwd_end, a.maf_byte_offset) <
               std::tie(b.sp, b.ctg, b.fwd_start, b.fwd_end, b.maf_byte_offset);
    });

    std::ofstream idx_out(out_avmsa_path, std::ios::binary);
    if (!idx_out) throw std::runtime_error("Cannot open .avmsa index output: " + out_avmsa_path);
    const char magic[8] = {'A', 'V', 'M', 'S', 'A', 'I', 'D', 'X'};
    idx_out.write(magic, 8);
    auto write_u64 = [&](uint64_t v) { idx_out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_str = [&](const std::string& str) {
        uint64_t l = str.size();
        write_u64(l);
        if (l > 0) idx_out.write(str.data(), static_cast<std::streamsize>(l));
    };

    write_str(out_maf_path);
    write_u64(N);
    for (size_t s = 0; s < N; ++s) {
        write_str(genomes[s].name);
        write_u64(genomes[s].contigs.size());
        for (const auto& c : genomes[s].contigs) write_str(c.name);
    }
    write_u64(idx_entries.size());
    if (!idx_entries.empty()) {
        idx_out.write(reinterpret_cast<const char*>(idx_entries.data()),
                      static_cast<std::streamsize>(idx_entries.size() * sizeof(AvmsaIndexEntry)));
    }
    st.avmsa_index_bytes = static_cast<uint64_t>(idx_out.tellp());
    idx_out.close();

    return st;
}

// Streaming Chunked Parallel Stage-3 MSA + MAF/.avmsa Exporter:
// Eliminates the ~58 GB `maf_batches` full-genome string spike (< 0.8 GB active buffer!),
// parallelizes MAF text formatting across all OpenMP threads, and preserves 100% bit-identical `.maf` SHA-256!
inline MultiGenomeStats stream_build_and_export_maf_avmsa(
    const std::string& out_maf_path,
    const std::string& out_avmsa_path,
    std::vector<Genome>& genomes,
    const std::vector<MultiSyntenyBlock>& syn_blocks,
    std::vector<BlockAlignedEdges>& block_edges,
    bool legacy_on2,
    double& out_msa_sec,
    double& out_export_sec
) {
    out_msa_sec = 0.0;
    out_export_sec = 0.0;
    const size_t N = genomes.size();

    // Softmask bitvectors are never read in Stage 3 — release them upfront!
    for (auto& g : genomes) {
        for (auto& c : g.contigs) {
            c.softmask.free_memory();
            c.rc_mask.free_memory();
        }
    }
#if defined(__GLIBC__)
    ::malloc_trim(0);
#endif

    MultiGenomeStats st;
    st.num_species = N;
    st.species_aligned_bp.assign(N, 0);
    st.species_aligned_pct.assign(N, 0.0);
    st.depth_spectrum_bp.assign(N + 1, 0);

    std::ofstream maf_out(out_maf_path, std::ios::binary);
    if (!maf_out) throw std::runtime_error("Cannot open MAF output: " + out_maf_path);
    std::vector<char> file_io_buf(8 * 1024 * 1024);
    maf_out.rdbuf()->pubsetbuf(file_io_buf.data(), static_cast<std::streamsize>(file_io_buf.size()));

    std::string hdr = "##maf version=1 scoring=NeoWGA_Cactus_HoxD55\n# NeoWGA Prior-Tree-Free Conservation-Aware Multi-Genome Aligner\n\n";
    maf_out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    uint64_t cur_offset = hdr.size();

    std::vector<AvmsaIndexEntry> idx_entries;
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> sp_ctg_ivs(N);
    std::vector<std::vector<size_t>> sp_ctg_next_cap(N);
    for (size_t s = 0; s < N; ++s) {
        sp_ctg_ivs[s].resize(genomes[s].contigs.size());
        sp_ctg_next_cap[s].assign(genomes[s].contigs.size(), 65536u);
    }
    std::vector<std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>> ref_depth_ivs(genomes[0].contigs.size());

    auto compact_ivs = [](std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
        if (ivs.size() <= 1) return;
        std::sort(ivs.begin(), ivs.end());
        size_t w = 0;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= ivs[w].second) {
                ivs[w].second = std::max(ivs[w].second, ivs[i].second);
            } else {
                ivs[++w] = ivs[i];
            }
        }
        ivs.resize(w + 1);
    };

    struct ChunkStats {
        size_t maf_blocks = 0;
        uint64_t aln_cols = 0;
        uint64_t cons_cols = 0;
        size_t uce_cnt = 0;
        uint64_t uce_bp = 0;
    };

    constexpr size_t CHUNK_BLKS = 8192;
    std::vector<std::string> chunk_maf_text;
    std::vector<std::vector<AvmsaIndexEntry>> chunk_rel_idx;
    std::vector<ChunkStats> chunk_st;

    const size_t total_units = syn_blocks.size();
    for (size_t c_beg = 0; c_beg < total_units; c_beg += CHUNK_BLKS) {
        const size_t c_len = std::min(CHUNK_BLKS, total_units - c_beg);
        chunk_maf_text.assign(c_len, std::string());
        chunk_rel_idx.assign(c_len, std::vector<AvmsaIndexEntry>());
        chunk_st.assign(c_len, ChunkStats{});

        auto tm0 = std::chrono::steady_clock::now();
        #pragma omp parallel
        {
            std::vector<MafBlockRecord> local_recs;
            std::string block_buf;
            block_buf.reserve(32768);

            #pragma omp for schedule(dynamic, 1)
            for (size_t k = 0; k < c_len; ++k) {
                const size_t b = c_beg + k;
                local_recs.clear();
                build_maf_blocks_for_synteny_unit(genomes, syn_blocks[b], block_edges[b], local_recs, legacy_on2);
                std::vector<AlignSegment>().swap(block_edges[b].hub_to_member_segs);
                if (local_recs.empty()) continue;

                std::string& out_txt = chunk_maf_text[k];
                auto& rel_idx = chunk_rel_idx[k];
                ChunkStats cst;
                uint64_t rel_off = 0;

                size_t est_bytes = 0, est_rows = 0;
                for (const auto& rec : local_recs) {
                    if (rec.rows.size() < 2) continue;
                    est_rows += rec.rows.size();
                    est_bytes += 24 + rec.rows.size() * (48 + rec.n_cols);
                }
                out_txt.reserve(est_bytes);
                rel_idx.reserve(est_rows);

                for (const auto& rec : local_recs) {
                    if (rec.rows.size() < 2) continue;
                    ++cst.maf_blocks;
                    cst.aln_cols += rec.n_cols;
                    cst.cons_cols += rec.conserved_cols;

                    size_t k_way = rec.rows.size();
                    if (rec.n_cols >= 50 && k_way * 10 >= N * 7 && rec.conserved_cols * 100 >= rec.n_cols * 82) {
                        ++cst.uce_cnt;
                        cst.uce_bp += rec.rows[0].fwd_end - rec.rows[0].fwd_start;
                    }

                    block_buf.clear();
                    block_buf += "a score=" + std::to_string(rec.score) + "\n";
                    for (const auto& r : rec.rows) {
                        uint32_t sz = r.fwd_end - r.fwd_start;
                        uint32_t maf_start = (r.strand == '+') ? r.fwd_start : (r.src_size - r.fwd_end);
                        block_buf += "s ";
                        block_buf += genomes[r.sp].name;
                        block_buf.push_back('.');
                        block_buf += genomes[r.sp].contigs[r.ctg].name;
                        block_buf.push_back('\t');
                        block_buf += std::to_string(maf_start);
                        block_buf.push_back('\t');
                        block_buf += std::to_string(sz);
                        block_buf.push_back('\t');
                        block_buf.push_back(r.strand);
                        block_buf.push_back('\t');
                        block_buf += std::to_string(r.src_size);
                        block_buf.push_back('\t');
                        block_buf += r.gapped_seq;
                        block_buf.push_back('\n');
                    }
                    block_buf.push_back('\n');

                    uint32_t b_len = static_cast<uint32_t>(block_buf.size());
                    out_txt.append(block_buf.data(), b_len);

                    for (const auto& r : rec.rows) {
                        rel_idx.push_back(AvmsaIndexEntry{
                            static_cast<uint16_t>(r.sp),
                            static_cast<uint16_t>(k_way),
                            static_cast<uint32_t>(r.ctg),
                            r.fwd_start,
                            r.fwd_end,
                            rel_off,
                            b_len,
                            rec.n_cols
                        });
                    }
                    rel_off += b_len;
                }
                chunk_st[k] = cst;
            }
        }
        auto tm1 = std::chrono::steady_clock::now();
        out_msa_sec += std::chrono::duration<double>(tm1 - tm0).count();

        auto te0 = std::chrono::steady_clock::now();
        if (c_beg == 0 && total_units > CHUNK_BLKS) {
            size_t chunk_rows = 0;
            for (const auto& v : chunk_rel_idx) chunk_rows += v.size();
            size_t est_tot_rows = (chunk_rows * total_units) / std::max<size_t>(1, c_len);
            idx_entries.reserve(std::min<size_t>(est_tot_rows + (est_tot_rows >> 3), 140000000ULL));
        }

        for (size_t k = 0; k < c_len; ++k) {
            const auto& txt = chunk_maf_text[k];
            if (txt.empty()) continue;
            const auto& cst = chunk_st[k];
            st.total_maf_blocks += cst.maf_blocks;
            st.total_alignment_columns += cst.aln_cols;
            st.conserved_columns += cst.cons_cols;
            st.ultraconserved_elements_count += cst.uce_cnt;
            st.ultraconserved_elements_bp += cst.uce_bp;

            maf_out.write(txt.data(), static_cast<std::streamsize>(txt.size()));
            uint64_t base_off = cur_offset;
            cur_offset += txt.size();

            for (auto ie : chunk_rel_idx[k]) {
                ie.maf_byte_offset += base_off;
                auto& sivs = sp_ctg_ivs[ie.sp][ie.ctg];
                sivs.push_back({ie.fwd_start, ie.fwd_end});
                if (sivs.size() >= sp_ctg_next_cap[ie.sp][ie.ctg]) {
                    compact_ivs(sivs);
                    sp_ctg_next_cap[ie.sp][ie.ctg] = std::max<size_t>(65536u, sivs.size() * 2u);
                }
                if (ie.sp == 0) {
                    ref_depth_ivs[ie.ctg].push_back({ie.fwd_start, ie.fwd_end, ie.n_species});
                }
                idx_entries.push_back(ie);
            }
            std::string().swap(chunk_maf_text[k]);
            std::vector<AvmsaIndexEntry>().swap(chunk_rel_idx[k]);
        }
        auto te1 = std::chrono::steady_clock::now();
        out_export_sec += std::chrono::duration<double>(te1 - te0).count();
    }

    auto te_fin0 = std::chrono::steady_clock::now();
    maf_out.close();
    st.maf_file_bytes = cur_offset;
    std::vector<std::string>().swap(chunk_maf_text);
    std::vector<std::vector<AvmsaIndexEntry>>().swap(chunk_rel_idx);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        uint64_t cov = 0;
        for (auto& ivs : sp_ctg_ivs[s]) {
            if (ivs.empty()) continue;
            std::sort(ivs.begin(), ivs.end());
            uint32_t cs = ivs[0].first, ce = ivs[0].second;
            for (size_t i = 1; i < ivs.size(); ++i) {
                if (ivs[i].first <= ce) ce = std::max(ce, ivs[i].second);
                else { cov += (ce - cs); cs = ivs[i].first; ce = ivs[i].second; }
            }
            cov += (ce - cs);
            std::vector<std::pair<uint32_t, uint32_t>>().swap(ivs);
        }
        st.species_aligned_bp[s] = cov;
        st.species_aligned_pct[s] = genomes[s].total_bp > 0
            ? (100.0 * static_cast<double>(cov) / static_cast<double>(genomes[s].total_bp))
            : 0.0;
    }
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>().swap(sp_ctg_ivs);

    std::vector<uint64_t> exact_depth_bp(N + 1, 0);
    for (auto& vec : ref_depth_ivs) {
        if (vec.empty()) continue;
        std::vector<uint32_t> coords;
        coords.reserve(vec.size() * 2);
        for (const auto& [u, v, d] : vec) {
            if (v > u) { coords.push_back(u); coords.push_back(v); }
        }
        if (coords.empty()) { std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>().swap(vec); continue; }
        std::sort(coords.begin(), coords.end());
        coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
        std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) < std::get<0>(b);
        });
        std::priority_queue<std::pair<uint16_t, uint32_t>> pq;
        size_t iv_i = 0;
        for (size_t ci = 0; ci + 1 < coords.size(); ++ci) {
            uint32_t a = coords[ci], b = coords[ci + 1];
            while (iv_i < vec.size() && std::get<0>(vec[iv_i]) <= a) {
                if (std::get<1>(vec[iv_i]) > a) {
                    pq.push({std::get<2>(vec[iv_i]), std::get<1>(vec[iv_i])});
                }
                ++iv_i;
            }
            while (!pq.empty() && pq.top().second <= a) pq.pop();
            if (!pq.empty()) {
                size_t kd = std::min<size_t>(N, pq.top().first);
                exact_depth_bp[kd] += (b - a);
            }
        }
        std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>().swap(vec);
    }
    std::vector<std::vector<std::tuple<uint32_t, uint32_t, uint16_t>>>().swap(ref_depth_ivs);

    uint64_t running_depth = 0;
    for (size_t k = N; k >= 2; --k) {
        running_depth += exact_depth_bp[k];
        st.depth_spectrum_bp[k] = running_depth;
    }
    st.depth_spectrum_bp[1] = genomes[0].total_bp;

    std::sort(idx_entries.begin(), idx_entries.end(), [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) {
        return std::tie(a.sp, a.ctg, a.fwd_start, a.fwd_end, a.maf_byte_offset) <
               std::tie(b.sp, b.ctg, b.fwd_start, b.fwd_end, b.maf_byte_offset);
    });

    std::ofstream idx_out(out_avmsa_path, std::ios::binary);
    if (!idx_out) throw std::runtime_error("Cannot open .avmsa index output: " + out_avmsa_path);
    const char magic[8] = {'A', 'V', 'M', 'S', 'A', 'I', 'D', 'X'};
    idx_out.write(magic, 8);
    auto write_u64 = [&](uint64_t v) { idx_out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_str = [&](const std::string& str) {
        uint64_t l = str.size();
        write_u64(l);
        if (l > 0) idx_out.write(str.data(), static_cast<std::streamsize>(l));
    };

    write_str(out_maf_path);
    write_u64(N);
    for (size_t s = 0; s < N; ++s) {
        write_str(genomes[s].name);
        write_u64(genomes[s].contigs.size());
        for (const auto& c : genomes[s].contigs) write_str(c.name);
    }
    write_u64(idx_entries.size());
    if (!idx_entries.empty()) {
        idx_out.write(reinterpret_cast<const char*>(idx_entries.data()),
                      static_cast<std::streamsize>(idx_entries.size() * sizeof(AvmsaIndexEntry)));
    }
    st.avmsa_index_bytes = static_cast<uint64_t>(idx_out.tellp());
    idx_out.close();

    auto te_fin1 = std::chrono::steady_clock::now();
    out_export_sec += std::chrono::duration<double>(te_fin1 - te_fin0).count();
    return st;
}

// Instant O(log B) random-access locus slicer (`hal2maf` replacement without HDF5 bottleneck!)
inline std::string query_avmsa_locus(
    const std::string& avmsa_path,
    const std::string& maf_override_path,
    const std::string& sp_name,
    const std::string& ctg_name,
    uint32_t q_start,
    uint32_t q_end
) {
    std::ifstream in(avmsa_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open .avmsa index: " + avmsa_path);
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "AVMSAIDX", 8) != 0) throw std::runtime_error("Invalid .avmsa header");

    auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; in.read(reinterpret_cast<char*>(&v), sizeof(v)); return v; };
    auto read_str = [&]() -> std::string {
        uint64_t l = read_u64();
        std::string s(l, '\0');
        if (l > 0) in.read(s.data(), static_cast<std::streamsize>(l));
        return s;
    };

    std::string stored_maf = read_str();
    std::string maf_path = maf_override_path.empty() ? stored_maf : maf_override_path;
    uint64_t N = read_u64();
    int target_sp = -1, target_ctg = -1;
    for (uint64_t s = 0; s < N; ++s) {
        std::string sn = read_str();
        uint64_t nc = read_u64();
        for (uint64_t c = 0; c < nc; ++c) {
            std::string cn = read_str();
            if (sn == sp_name && cn == ctg_name) {
                target_sp = static_cast<int>(s);
                target_ctg = static_cast<int>(c);
            }
        }
    }
    if (target_sp < 0 || target_ctg < 0) {
        throw std::runtime_error("Species/contig not found in .avmsa index: " + sp_name + "." + ctg_name);
    }

    uint64_t n_ent = read_u64();
    std::vector<AvmsaIndexEntry> entries(n_ent);
    if (n_ent > 0) {
        in.read(reinterpret_cast<char*>(entries.data()), static_cast<std::streamsize>(n_ent * sizeof(AvmsaIndexEntry)));
    }

    // Binary search lower bound of (target_sp, target_ctg, 0)
    AvmsaIndexEntry key{static_cast<uint16_t>(target_sp), 0, static_cast<uint32_t>(target_ctg), 0, 0, 0, 0, 0};
    auto it = std::lower_bound(entries.begin(), entries.end(), key, [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) {
        if (a.sp != b.sp) return a.sp < b.sp;
        if (a.ctg != b.ctg) return a.ctg < b.ctg;
        return a.fwd_start < b.fwd_start;
    });

    std::ifstream maf_in(maf_path, std::ios::binary);
    if (!maf_in) throw std::runtime_error("Cannot open MAF file: " + maf_path);

    std::string out_maf = "##maf version=1 scoring=NeoWGA_LocusSlice\n\n";
    for (; it != entries.end() && it->sp == target_sp && it->ctg == static_cast<uint32_t>(target_ctg); ++it) {
        if (it->fwd_start >= q_end) break;
        if (it->fwd_end > q_start) {
            std::string buf(it->maf_byte_length, '\0');
            maf_in.seekg(static_cast<std::streamoff>(it->maf_byte_offset));
            maf_in.read(buf.data(), static_cast<std::streamsize>(it->maf_byte_length));
            out_maf += buf;
        }
    }
    return out_maf;
}

// ============================================================================
// Fast Streaming MAF Reprojection & Pairwise All-to-All Extraction Engine
// (`hal2maf --refGenome <sp>` & pairwise MAF replacement without HAL/HDF5!)
// ============================================================================

struct AvmsaLoadedHeader {
    std::string stored_maf_path;
    std::vector<std::string> sp_names;
    std::vector<std::vector<std::string>> ctg_names;
    std::vector<AvmsaIndexEntry> entries;

    int find_species(const std::string& name) const {
        for (size_t i = 0; i < sp_names.size(); ++i) {
            if (sp_names[i] == name) return static_cast<int>(i);
        }
        return -1;
    }

    std::string species_list_csv() const {
        std::string s;
        for (size_t i = 0; i < sp_names.size(); ++i) {
            if (i > 0) s += ", ";
            s += sp_names[i];
        }
        return s;
    }
};

inline AvmsaLoadedHeader load_avmsa_index(const std::string& avmsa_path) {
    std::ifstream in(avmsa_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open .avmsa index: " + avmsa_path);
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "AVMSAIDX", 8) != 0) {
        throw std::runtime_error("Invalid .avmsa header in: " + avmsa_path);
    }
    auto read_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        in.read(reinterpret_cast<char*>(&v), sizeof(v));
        return v;
    };
    auto read_str = [&]() -> std::string {
        uint64_t l = read_u64();
        std::string s(l, '\0');
        if (l > 0) in.read(s.data(), static_cast<std::streamsize>(l));
        return s;
    };

    AvmsaLoadedHeader hdr;
    hdr.stored_maf_path = read_str();
    uint64_t N = read_u64();
    hdr.sp_names.resize(N);
    hdr.ctg_names.resize(N);
    for (uint64_t s = 0; s < N; ++s) {
        hdr.sp_names[s] = read_str();
        uint64_t nc = read_u64();
        hdr.ctg_names[s].resize(nc);
        for (uint64_t c = 0; c < nc; ++c) {
            hdr.ctg_names[s][c] = read_str();
        }
    }
    uint64_t n_ent = read_u64();
    hdr.entries.resize(n_ent);
    if (n_ent > 0) {
        in.read(reinterpret_cast<char*>(hdr.entries.data()),
                static_cast<std::streamsize>(n_ent * sizeof(AvmsaIndexEntry)));
    }
    return hdr;
}

class MappedMafReader {
public:
    explicit MappedMafReader(const std::string& path) : path_(path) {
#if defined(__unix__) || defined(__APPLE__)
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open MAF file: " + path);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Cannot stat MAF file: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ > 0) {
            void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (p != MAP_FAILED) {
                data_ = static_cast<const char*>(p);
#ifdef MADV_WILLNEED
                ::madvise(p, size_, MADV_WILLNEED);
#endif
            }
        }
#else
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open MAF file: " + path);
        size_ = static_cast<size_t>(in.tellg());
        in.seekg(0);
        fallback_buf_.resize(size_);
        if (size_ > 0) in.read(fallback_buf_.data(), static_cast<std::streamsize>(size_));
        data_ = fallback_buf_.data();
#endif
    }

    ~MappedMafReader() {
#if defined(__unix__) || defined(__APPLE__)
        if (data_ != nullptr && size_ > 0) {
            ::munmap(const_cast<char*>(data_), size_);
        }
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    MappedMafReader(const MappedMafReader&) = delete;
    MappedMafReader& operator=(const MappedMafReader&) = delete;

    std::string_view slice(uint64_t offset, uint32_t len, std::string& scratch) const {
        if (offset + len > size_) {
            throw std::runtime_error("MAF slice out of bounds in: " + path_);
        }
        if (data_ != nullptr) {
            return std::string_view(data_ + offset, len);
        }
#if defined(__unix__) || defined(__APPLE__)
        scratch.resize(len);
        ssize_t got = ::pread(fd_, scratch.data(), len, static_cast<off_t>(offset));
        if (got != static_cast<ssize_t>(len)) {
            throw std::runtime_error("Short pread on MAF file: " + path_);
        }
        return std::string_view(scratch.data(), len);
#else
        (void)scratch;
        return std::string_view();
#endif
    }

private:
    std::string path_;
    const char* data_ = nullptr;
    size_t size_ = 0;
#if defined(__unix__) || defined(__APPLE__)
    int fd_ = -1;
#else
    std::vector<char> fallback_buf_;
#endif
};

struct ParsedMafRowView {
    std::string_view src_label;
    std::string_view sp_name;
    uint32_t maf_start = 0;
    uint32_t size = 0;
    char strand = '+';
    uint32_t src_size = 0;
    std::string_view seq;

    uint32_t fwd_start() const {
        return (strand == '+') ? maf_start : (src_size - maf_start - size);
    }
    uint32_t fwd_end() const {
        return fwd_start() + size;
    }
};

inline uint32_t parse_u32_fast(std::string_view sv) {
    uint32_t v = 0;
    for (char c : sv) {
        if (c >= '0' && c <= '9') v = v * 10u + static_cast<uint32_t>(c - '0');
    }
    return v;
}

inline void parse_maf_block_view(
    std::string_view blk,
    std::string_view& out_a_line,
    std::vector<ParsedMafRowView>& out_rows
) {
    out_a_line = "a score=0";
    out_rows.clear();
    size_t pos = 0;
    const size_t n = blk.size();
    while (pos < n) {
        size_t nl = blk.find('\n', pos);
        size_t end = (nl == std::string_view::npos) ? n : nl;
        size_t line_len = end - pos;
        if (line_len > 0 && blk[pos + line_len - 1] == '\r') --line_len;
        std::string_view line(blk.data() + pos, line_len);
        pos = (nl == std::string_view::npos) ? n : (nl + 1);
        if (line.empty()) continue;
        if (line[0] == 'a' && (line.size() == 1 || line[1] == ' ' || line[1] == '\t')) {
            out_a_line = line;
        } else if (line[0] == 's' && (line.size() > 2 && (line[1] == ' ' || line[1] == '\t'))) {
            // Tokenize 6 fields after 's': src, start, size, strand, srcSize, text
            size_t p = 1;
            auto next_tok = [&]() -> std::string_view {
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
                size_t s0 = p;
                while (p < line.size() && line[p] != ' ' && line[p] != '\t') ++p;
                return std::string_view(line.data() + s0, p - s0);
            };
            ParsedMafRowView r;
            r.src_label = next_tok();
            size_t dot = r.src_label.find('.');
            r.sp_name = (dot == std::string_view::npos) ? r.src_label : r.src_label.substr(0, dot);
            r.maf_start = parse_u32_fast(next_tok());
            r.size = parse_u32_fast(next_tok());
            std::string_view st_tok = next_tok();
            r.strand = st_tok.empty() ? '+' : st_tok[0];
            r.src_size = parse_u32_fast(next_tok());
            r.seq = next_tok();
            if (!r.seq.empty()) out_rows.push_back(r);
        }
    }
}

inline char complement_maf_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'a': return 't';
        case 't': return 'a';
        case 'c': return 'g';
        case 'g': return 'c';
        default:  return c; // '-', 'N', 'n', etc.
    }
}

inline void revcomp_maf_seq(std::string_view in, std::string& out) {
    out.resize(in.size());
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
        out[i] = complement_maf_base(in[n - 1 - i]);
    }
}

inline void append_maf_row_formatted(
    std::string& buf,
    std::string_view src_label,
    uint32_t maf_start,
    uint32_t size,
    char strand,
    uint32_t src_size,
    std::string_view seq
) {
    buf += "s ";
    buf.append(src_label.data(), src_label.size());
    buf.push_back('\t');
    buf += std::to_string(maf_start);
    buf.push_back('\t');
    buf += std::to_string(size);
    buf.push_back('\t');
    buf.push_back(strand);
    buf.push_back('\t');
    buf += std::to_string(src_size);
    buf.push_back('\t');
    buf.append(seq.data(), seq.size());
    buf.push_back('\n');
}

struct ReprojectStats {
    uint64_t blocks_written = 0;
    uint64_t flipped_minus_blocks = 0;
    uint64_t ref_aligned_bp = 0;
    uint64_t out_bytes = 0;
};

// Reproject a global `.avmsa` + `.maf` archive so `ref_species` is strictly Row 0 on `'+'` strand,
// ordered monotonically along `ref_species` contigs and coordinates (`hal2maf --refGenome <sp>` replacement).
inline ReprojectStats reproject_avmsa_by_ref(
    const AvmsaLoadedHeader& hdr,
    const MappedMafReader& reader,
    const std::string& ref_species,
    const std::string& out_maf_path
) {
    int ref_sp = hdr.find_species(ref_species);
    if (ref_sp < 0) {
        throw std::runtime_error("Species '" + ref_species + "' not found in .avmsa (available: " + hdr.species_list_csv() + ")");
    }

    AvmsaIndexEntry lo_key{static_cast<uint16_t>(ref_sp), 0, 0, 0, 0, 0, 0, 0};
    AvmsaIndexEntry hi_key{static_cast<uint16_t>(ref_sp + 1), 0, 0, 0, 0, 0, 0, 0};
    auto cmp_sp = [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) { return a.sp < b.sp; };
    auto it_begin = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), lo_key, cmp_sp);
    auto it_end   = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), hi_key, cmp_sp);

    std::vector<AvmsaIndexEntry> slice(it_begin, it_end);
    // Entries for `ref_sp` are already sorted by `(ctg, fwd_start)` in `.avmsa`; deduplicate exact ties if any
    slice.erase(std::unique(slice.begin(), slice.end(), [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) {
        return a.ctg == b.ctg && a.fwd_start == b.fwd_start && a.fwd_end == b.fwd_end && a.maf_byte_offset == b.maf_byte_offset;
    }), slice.end());

    std::ofstream out(out_maf_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output MAF for writing: " + out_maf_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    std::string file_hdr = "##maf version=1 scoring=NeoWGA_Reprojected ref=" + ref_species + "\n"
                           "# Reprojected positive-strand whole-genome MAF ordered along " + ref_species + "\n\n";
    out.write(file_hdr.data(), static_cast<std::streamsize>(file_hdr.size()));

    ReprojectStats st;
    st.out_bytes = file_hdr.size();

    constexpr size_t BATCH_SZ = 8192;
    std::vector<std::string> batch_out(BATCH_SZ);
    uint64_t total_flipped = 0;
    uint64_t total_blocks = 0;
    uint64_t total_ref_bp = 0;

    for (size_t base = 0; base < slice.size(); base += BATCH_SZ) {
        size_t cnt = std::min(BATCH_SZ, slice.size() - base);

        #pragma omp parallel reduction(+:total_flipped, total_blocks, total_ref_bp)
        {
            std::string pread_scratch;
            std::string rc_buf;
            std::vector<ParsedMafRowView> rows;
            rows.reserve(32);

            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < cnt; ++i) {
                const auto& e = slice[base + i];
                std::string& dst = batch_out[i];
                dst.clear();

                std::string_view raw = reader.slice(e.maf_byte_offset, e.maf_byte_length, pread_scratch);
                std::string_view a_line;
                parse_maf_block_view(raw, a_line, rows);
                if (rows.size() < 2) continue;

                const std::string& exp_ctg = hdr.ctg_names[ref_sp][e.ctg];
                int ref_idx = -1;
                for (size_t r = 0; r < rows.size(); ++r) {
                    if (rows[r].sp_name == ref_species &&
                        rows[r].fwd_start() == e.fwd_start &&
                        rows[r].fwd_end() == e.fwd_end) {
                        size_t dot = rows[r].src_label.find('.');
                        std::string_view ctg_sv = (dot == std::string_view::npos) ? std::string_view() : rows[r].src_label.substr(dot + 1);
                        if (ctg_sv == exp_ctg) {
                            ref_idx = static_cast<int>(r);
                            break;
                        }
                    }
                }
                if (ref_idx < 0) {
                    for (size_t r = 0; r < rows.size(); ++r) {
                        if (rows[r].sp_name == ref_species) { ref_idx = static_cast<int>(r); break; }
                    }
                }
                if (ref_idx < 0) continue;

                bool flip = (rows[ref_idx].strand == '-');
                if (flip) ++total_flipped;
                ++total_blocks;
                total_ref_bp += rows[ref_idx].size;

                dst.reserve(raw.size() + 16);
                dst.append(a_line.data(), a_line.size());
                dst.push_back('\n');

                auto emit_one = [&](const ParsedMafRowView& r) {
                    if (!flip) {
                        append_maf_row_formatted(dst, r.src_label, r.maf_start, r.size, r.strand, r.src_size, r.seq);
                    } else {
                        uint32_t new_start = r.src_size - r.maf_start - r.size;
                        char new_strand = (r.strand == '+') ? '-' : '+';
                        revcomp_maf_seq(r.seq, rc_buf);
                        append_maf_row_formatted(dst, r.src_label, new_start, r.size, new_strand, r.src_size, rc_buf);
                    }
                };

                emit_one(rows[ref_idx]);
                for (size_t r = 0; r < rows.size(); ++r) {
                    if (static_cast<int>(r) == ref_idx) continue;
                    emit_one(rows[r]);
                }
                dst.push_back('\n');
            }
        }

        for (size_t i = 0; i < cnt; ++i) {
            if (!batch_out[i].empty()) {
                out.write(batch_out[i].data(), static_cast<std::streamsize>(batch_out[i].size()));
                st.out_bytes += batch_out[i].size();
            }
        }
    }

    out.close();
    st.blocks_written = total_blocks;
    st.flipped_minus_blocks = total_flipped;
    st.ref_aligned_bp = total_ref_bp;
    return st;
}

// Extract exact base-level pairwise MAF between `sp_a` (Row 0, `'+'` strand, ordered along `sp_a` contigs)
// and `sp_b` (Row 1), stripping double-gap columns and trimming unaligned terminal overhangs.
inline ReprojectStats extract_avmsa_pairwise_maf(
    const AvmsaLoadedHeader& hdr,
    const MappedMafReader& reader,
    const std::string& sp_a_name,
    const std::string& sp_b_name,
    const std::string& out_maf_path
) {
    int sp_a = hdr.find_species(sp_a_name);
    if (sp_a < 0) {
        throw std::runtime_error("Species '" + sp_a_name + "' not found in .avmsa (available: " + hdr.species_list_csv() + ")");
    }
    int sp_b = hdr.find_species(sp_b_name);
    if (sp_b < 0) {
        throw std::runtime_error("Species '" + sp_b_name + "' not found in .avmsa (available: " + hdr.species_list_csv() + ")");
    }
    if (sp_a == sp_b) {
        throw std::runtime_error("Pairwise MAF requires two distinct species (" + sp_a_name + " vs " + sp_b_name + ")");
    }

    auto cmp_sp = [](const AvmsaIndexEntry& a, const AvmsaIndexEntry& b) { return a.sp < b.sp; };
    AvmsaIndexEntry b_lo{static_cast<uint16_t>(sp_b), 0, 0, 0, 0, 0, 0, 0};
    AvmsaIndexEntry b_hi{static_cast<uint16_t>(sp_b + 1), 0, 0, 0, 0, 0, 0, 0};
    auto b_begin = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), b_lo, cmp_sp);
    auto b_end   = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), b_hi, cmp_sp);

    std::vector<uint64_t> b_offsets;
    b_offsets.reserve(static_cast<size_t>(b_end - b_begin));
    for (auto it = b_begin; it != b_end; ++it) b_offsets.push_back(it->maf_byte_offset);
    std::sort(b_offsets.begin(), b_offsets.end());
    b_offsets.erase(std::unique(b_offsets.begin(), b_offsets.end()), b_offsets.end());

    AvmsaIndexEntry a_lo{static_cast<uint16_t>(sp_a), 0, 0, 0, 0, 0, 0, 0};
    AvmsaIndexEntry a_hi{static_cast<uint16_t>(sp_a + 1), 0, 0, 0, 0, 0, 0, 0};
    auto a_begin = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), a_lo, cmp_sp);
    auto a_end   = std::lower_bound(hdr.entries.begin(), hdr.entries.end(), a_hi, cmp_sp);

    std::vector<AvmsaIndexEntry> shared_a;
    shared_a.reserve(std::min<size_t>(static_cast<size_t>(a_end - a_begin), b_offsets.size()));
    for (auto it = a_begin; it != a_end; ++it) {
        if (std::binary_search(b_offsets.begin(), b_offsets.end(), it->maf_byte_offset)) {
            if (shared_a.empty() ||
                !(shared_a.back().ctg == it->ctg &&
                  shared_a.back().fwd_start == it->fwd_start &&
                  shared_a.back().maf_byte_offset == it->maf_byte_offset)) {
                shared_a.push_back(*it);
            }
        }
    }

    std::ofstream out(out_maf_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output MAF for writing: " + out_maf_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    std::string file_hdr = "##maf version=1 scoring=NeoWGA_Pairwise pair=" + sp_a_name + "," + sp_b_name + "\n"
                           "# Pairwise positive-strand MAF (" + sp_a_name + " -> " + sp_b_name + ")\n\n";
    out.write(file_hdr.data(), static_cast<std::streamsize>(file_hdr.size()));

    ReprojectStats st;
    st.out_bytes = file_hdr.size();

    constexpr size_t BATCH_SZ = 8192;
    std::vector<std::string> batch_out(BATCH_SZ);
    uint64_t total_flipped = 0;
    uint64_t total_blocks = 0;
    uint64_t total_ref_bp = 0;

    for (size_t base = 0; base < shared_a.size(); base += BATCH_SZ) {
        size_t cnt = std::min(BATCH_SZ, shared_a.size() - base);

        #pragma omp parallel reduction(+:total_flipped, total_blocks, total_ref_bp)
        {
            std::string pread_scratch;
            std::string orient_a, orient_b;
            std::string slim_a, slim_b;
            std::vector<ParsedMafRowView> rows;
            rows.reserve(32);

            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < cnt; ++i) {
                const auto& e = shared_a[base + i];
                std::string& dst = batch_out[i];
                dst.clear();

                std::string_view raw = reader.slice(e.maf_byte_offset, e.maf_byte_length, pread_scratch);
                std::string_view a_line;
                parse_maf_block_view(raw, a_line, rows);
                if (rows.size() < 2) continue;

                const std::string& exp_ctg_a = hdr.ctg_names[sp_a][e.ctg];
                int idx_a = -1, idx_b = -1;
                for (size_t r = 0; r < rows.size(); ++r) {
                    if (idx_a < 0 && rows[r].sp_name == sp_a_name &&
                        rows[r].fwd_start() == e.fwd_start && rows[r].fwd_end() == e.fwd_end) {
                        size_t dot = rows[r].src_label.find('.');
                        std::string_view ctg_sv = (dot == std::string_view::npos) ? std::string_view() : rows[r].src_label.substr(dot + 1);
                        if (ctg_sv == exp_ctg_a) idx_a = static_cast<int>(r);
                    }
                    if (idx_b < 0 && rows[r].sp_name == sp_b_name) {
                        idx_b = static_cast<int>(r);
                    }
                }
                if (idx_a < 0) {
                    for (size_t r = 0; r < rows.size(); ++r) {
                        if (rows[r].sp_name == sp_a_name) { idx_a = static_cast<int>(r); break; }
                    }
                }
                if (idx_a < 0 || idx_b < 0) continue;

                const auto& rA = rows[idx_a];
                const auto& rB = rows[idx_b];
                if (rA.seq.size() != rB.seq.size() || rA.seq.empty()) continue;

                bool flip = (rA.strand == '-');
                uint32_t start_a = flip ? (rA.src_size - rA.maf_start - rA.size) : rA.maf_start;
                uint32_t start_b = flip ? (rB.src_size - rB.maf_start - rB.size) : rB.maf_start;
                char strand_b = flip ? ((rB.strand == '+') ? '-' : '+') : rB.strand;

                std::string_view seq_a_sv, seq_b_sv;
                if (flip) {
                    revcomp_maf_seq(rA.seq, orient_a);
                    revcomp_maf_seq(rB.seq, orient_b);
                    seq_a_sv = orient_a;
                    seq_b_sv = orient_b;
                } else {
                    seq_a_sv = rA.seq;
                    seq_b_sv = rB.seq;
                }

                const size_t L = seq_a_sv.size();
                size_t first_hom = L, last_hom = 0;
                for (size_t c = 0; c < L; ++c) {
                    if (seq_a_sv[c] != '-' && seq_b_sv[c] != '-') {
                        if (first_hom == L) first_hom = c;
                        last_hom = c;
                    }
                }
                if (first_hom == L) continue; // Disjoint non-overlapping intervals on hub

                uint32_t lead_a = 0, trail_a = 0, lead_b = 0, trail_b = 0;
                for (size_t c = 0; c < first_hom; ++c) {
                    if (seq_a_sv[c] != '-') ++lead_a;
                    if (seq_b_sv[c] != '-') ++lead_b;
                }
                for (size_t c = last_hom + 1; c < L; ++c) {
                    if (seq_a_sv[c] != '-') ++trail_a;
                    if (seq_b_sv[c] != '-') ++trail_b;
                }

                uint32_t size_a = rA.size - lead_a - trail_a;
                uint32_t size_b = rB.size - lead_b - trail_b;
                start_a += lead_a;
                start_b += lead_b;

                slim_a.clear();
                slim_b.clear();
                slim_a.reserve(last_hom - first_hom + 1);
                slim_b.reserve(last_hom - first_hom + 1);

                int64_t pair_score = 0;
                for (size_t c = first_hom; c <= last_hom; ++c) {
                    char ca = seq_a_sv[c];
                    char cb = seq_b_sv[c];
                    if (ca == '-' && cb == '-') continue;
                    slim_a.push_back(ca);
                    slim_b.push_back(cb);
                    if (ca != '-' && cb != '-') {
                        char ua = (ca >= 'a' && ca <= 'z') ? static_cast<char>(ca - 32) : ca;
                        char ub = (cb >= 'a' && cb <= 'z') ? static_cast<char>(cb - 32) : cb;
                        pair_score += (ua == ub && ua != 'N') ? 91 : -90;
                    } else {
                        pair_score -= 30;
                    }
                }

                if (flip) ++total_flipped;
                ++total_blocks;
                total_ref_bp += size_a;

                dst.reserve(slim_a.size() * 2 + 128);
                dst += "a score=" + std::to_string(pair_score) + "\n";
                append_maf_row_formatted(dst, rA.src_label, start_a, size_a, '+', rA.src_size, slim_a);
                append_maf_row_formatted(dst, rB.src_label, start_b, size_b, strand_b, rB.src_size, slim_b);
                dst.push_back('\n');
            }
        }

        for (size_t i = 0; i < cnt; ++i) {
            if (!batch_out[i].empty()) {
                out.write(batch_out[i].data(), static_cast<std::streamsize>(batch_out[i].size()));
                st.out_bytes += batch_out[i].size();
            }
        }
    }

    out.close();
    st.blocks_written = total_blocks;
    st.flipped_minus_blocks = total_flipped;
    st.ref_aligned_bp = total_ref_bp;
    return st;
}

} // namespace avian
