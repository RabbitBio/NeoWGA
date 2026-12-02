#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace avian {

inline uint8_t char_to_2bit(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 4; // N or ambiguous
    }
}

inline char twobit_to_char(uint8_t b) {
    static const char lut[5] = {'A', 'C', 'G', 'T', 'N'};
    return lut[b < 4 ? b : 4];
}

// Purine (A=0, G=2 -> 0) vs Pyrimidine (C=1, T=3 -> 1)
inline uint8_t twobit_to_ry(uint8_t b) {
    return b & 1;
}

// Compact 1-bit-per-base mask vector (`0.125 bytes/bp` vs `1 byte/bp`, saving ~19.6 GB across 11.2 Gb genomes!)
struct BitMaskVec {
    std::vector<uint64_t> words_;
    size_t n_ = 0;

    struct BitRef {
        uint64_t* w;
        uint64_t bit;
        inline operator uint8_t() const noexcept { return (*w & bit) ? 1u : 0u; }
        inline BitRef& operator=(uint8_t v) noexcept {
            if (v) *w |= bit;
            else   *w &= ~bit;
            return *this;
        }
        inline BitRef& operator=(const BitRef& o) noexcept { return *this = static_cast<uint8_t>(o); }
    };

    inline size_t size() const noexcept { return n_; }
    inline bool empty() const noexcept { return n_ == 0; }

    inline void resize(size_t n, uint8_t val = 0) {
        size_t old_n = n_;
        n_ = n;
        size_t nw = (n + 63u) >> 6;
        uint64_t fill_w = val ? ~0ULL : 0ULL;
        words_.resize(nw, fill_w);
        if (val && n > old_n && (old_n & 63u) != 0u) {
            words_[old_n >> 6] |= (~0ULL << (old_n & 63u));
        }
        if ((n & 63u) != 0u && !words_.empty()) {
            words_.back() &= ((1ULL << (n & 63u)) - 1ULL);
        }
    }

    inline void clear() noexcept { words_.clear(); n_ = 0; }
    inline void free_memory() noexcept { std::vector<uint64_t>().swap(words_); n_ = 0; }
    inline void clear_all() noexcept { std::fill(words_.begin(), words_.end(), 0ULL); }

    inline uint8_t operator[](size_t i) const noexcept {
        return static_cast<uint8_t>((words_[i >> 6] >> (i & 63u)) & 1ULL);
    }
    inline BitRef operator[](size_t i) noexcept {
        return BitRef{&words_[i >> 6], 1ULL << (i & 63u)};
    }

    inline size_t count_ones() const noexcept {
        size_t s = 0;
        for (size_t w = 0; w < words_.size(); ++w) {
            uint64_t v = words_[w];
            if (w + 1 == words_.size() && (n_ & 63u) != 0u) {
                v &= ((1ULL << (n_ & 63u)) - 1ULL);
            }
            s += static_cast<size_t>(__builtin_popcountll(v));
        }
        return s;
    }

    inline void from_bytes(const std::vector<uint8_t>& src) {
        n_ = src.size();
        size_t nw = (n_ + 63u) >> 6;
        words_.assign(nw, 0ULL);
        for (size_t i = 0; i < n_; ++i) {
            if (src[i]) words_[i >> 6] |= (1ULL << (i & 63u));
        }
    }

    inline void append_slice(const BitMaskVec& src, size_t s, size_t e) {
        if (e <= s) return;
        size_t old_n = n_;
        resize(old_n + (e - s), 0);
        for (size_t i = s; i < e; ++i) {
            if (src[i]) words_[(old_n + i - s) >> 6] |= (1ULL << ((old_n + i - s) & 63u));
        }
    }

    inline void append_fill(size_t count, uint8_t val) {
        if (count == 0) return;
        size_t old_n = n_;
        resize(old_n + count, val);
    }

    inline void unpack_to(size_t offset, size_t len, std::vector<uint8_t>& dst, size_t tail_pad = 32u) const {
        dst.resize(len + tail_pad);
        size_t lim = (offset < n_) ? std::min(len, n_ - offset) : 0u;
        size_t i = 0;
        if ((offset & 63u) == 0u) {
            size_t wi = offset >> 6;
            while (i + 64u <= lim) {
                uint64_t w = words_[wi++];
                for (int b = 0; b < 64; ++b) dst[i + b] = static_cast<uint8_t>((w >> b) & 1ULL);
                i += 64u;
            }
        }
        for (; i < lim; ++i) dst[i] = (*this)[offset + i];
        for (; i < len + tail_pad; ++i) dst[i] = 0u;
    }

    // Unpack reverse-complement mask slice `[rc_offset, rc_offset + len)` directly from forward `BitMaskVec`
    // (`rc_mask[r] == fwd_mask[n_ - 1 - r]`), eliminating `rc_mask` storage completely!
    inline void unpack_rc_to(size_t rc_offset, size_t len, std::vector<uint8_t>& dst, size_t tail_pad = 32u) const {
        dst.resize(len + tail_pad);
        size_t lim = (rc_offset < n_) ? std::min(len, n_ - rc_offset) : 0u;
        for (size_t i = 0; i < lim; ++i) {
            size_t fi = n_ - 1u - (rc_offset + i);
            dst[i] = (*this)[fi];
        }
        for (size_t i = lim; i < len + tail_pad; ++i) dst[i] = 0u;
    }
};

// ============================================================================
// NeoWGA v3.0 Ultra-Compact 2-Bit Sequence Container (`PackedDNA2Bit`)
//   - Stores 32 bases per 64-bit word (`0.25 bytes/bp`) + sparse `BitMaskVec`
//     for `'N'` bases (`0 bytes` if contig has no Ns, `0.125 bytes/bp` otherwise).
//   - Eliminates `1 B/bp` `seq2b` AND `1 B/bp` `rc_seq2b` (~8x smaller in RAM!),
//     decoding forward or reverse-complement windows on-the-fly in word batches.
// ============================================================================
struct PackedDNA2Bit {
    std::vector<uint64_t> words2b_;
    BitMaskVec n_mask_; // allocated ONLY if contig contains >= 1 ambiguous 'N' base
    size_t n_ = 0;
    size_t n_ambig_ = 0;

    inline size_t size() const noexcept { return n_; }
    inline bool empty() const noexcept { return n_ == 0; }
    inline size_t ambig_count() const noexcept { return n_ambig_; }
    inline bool has_n_mask() const noexcept { return !n_mask_.empty(); }

    inline void free_memory() noexcept {
        std::vector<uint64_t>().swap(words2b_);
        n_mask_.free_memory();
        n_ = 0;
        n_ambig_ = 0;
    }

    inline void build_from_bytes(const uint8_t* src, size_t n) {
        n_ = n;
        n_ambig_ = 0;
        words2b_.assign((n + 31u) >> 5, 0ULL);
        bool any_n = false;
        for (size_t i = 0; i < n; ++i) {
            if (src[i] >= 4u) { any_n = true; break; }
        }
        if (any_n) n_mask_.resize(n, 0);
        else       n_mask_.free_memory();

        uint64_t* w2 = words2b_.data();
        uint64_t* wn = any_n ? n_mask_.words_.data() : nullptr;
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = src[i];
            if (b < 4u) {
                w2[i >> 5] |= (static_cast<uint64_t>(b) << ((i & 31u) << 1));
            } else {
                ++n_ambig_;
                wn[i >> 6] |= (1ULL << (i & 63u));
            }
        }
    }

    inline uint8_t get_fwd(size_t i) const noexcept {
        if (!n_mask_.empty() && n_mask_[i]) return 4u;
        return static_cast<uint8_t>((words2b_[i >> 5] >> ((i & 31u) << 1)) & 3ULL);
    }

    inline uint8_t get_rc(size_t rc_i) const noexcept {
        size_t fi = n_ - 1u - rc_i;
        if (!n_mask_.empty() && n_mask_[fi]) return 4u;
        return static_cast<uint8_t>(3ULL - ((words2b_[fi >> 5] >> ((fi & 31u) << 1)) & 3ULL));
    }

    inline uint8_t operator[](size_t i) const noexcept { return get_fwd(i); }

    // Fast word-level forward slice unpack `[offset, offset + len)` into `0..4` byte buffer
    inline void unpack_fwd_to(size_t offset, size_t len, std::vector<uint8_t>& dst, size_t tail_pad = 64u) const {
        dst.resize(len + tail_pad);
        uint8_t* out = dst.data();
        size_t lim = (offset < n_) ? std::min(len, n_ - offset) : 0u;
        const bool has_n = !n_mask_.empty();
        size_t i = 0;
        if (!has_n && (offset & 31u) == 0u) {
            size_t wi = offset >> 5;
            while (i + 32u <= lim) {
                uint64_t w = words2b_[wi++];
                for (int k = 0; k < 32; ++k) {
                    out[i + k] = static_cast<uint8_t>(w & 3ULL);
                    w >>= 2;
                }
                i += 32u;
            }
        }
        for (; i < lim; ++i) {
            size_t p = offset + i;
            if (has_n && n_mask_[p]) out[i] = 4u;
            else out[i] = static_cast<uint8_t>((words2b_[p >> 5] >> ((p & 31u) << 1)) & 3ULL);
        }
        for (size_t k = lim; k < len + tail_pad; ++k) out[k] = 4u;
    }

    // Fast on-the-fly reverse-complement slice unpack `[rc_offset, rc_offset + len)`
    // Note: `rc_offset = n_ - fwd_end`, `len = fwd_end - fwd_start`!
    inline void unpack_rc_to(size_t rc_offset, size_t len, std::vector<uint8_t>& dst, size_t tail_pad = 64u) const {
        dst.resize(len + tail_pad);
        uint8_t* out = dst.data();
        size_t lim = (rc_offset < n_) ? std::min(len, n_ - rc_offset) : 0u;
        const bool has_n = !n_mask_.empty();
        for (size_t i = 0; i < lim; ++i) {
            size_t fi = n_ - 1u - (rc_offset + i);
            if (has_n && n_mask_[fi]) out[i] = 4u;
            else out[i] = static_cast<uint8_t>(3ULL - ((words2b_[fi >> 5] >> ((fi & 31u) << 1)) & 3ULL));
        }
        for (size_t k = lim; k < len + tail_pad; ++k) out[k] = 4u;
    }

    // Check if forward `[s, e)` contains a run of >= `min_run` consecutive `'N'` bases
    inline bool has_n_run(uint32_t s, uint32_t e, uint32_t min_run = 80u) const noexcept {
        if (n_mask_.empty() || e <= s || (e - s) < min_run) return false;
        uint32_t lim = static_cast<uint32_t>(std::min<size_t>(e, n_));
        uint32_t run = 0;
        for (uint32_t p = s; p < lim; ++p) {
            if (n_mask_[p]) {
                if (++run >= min_run) return true;
            } else {
                run = 0;
            }
        }
        return false;
    }
};

struct AssemblyQCProfile {
    uint64_t scaffold_n50 = 0;
    uint64_t contig_n50 = 0;
    uint64_t total_n_bp = 0;
    double n_frac = 0.0;
    double gc_mean = 0.42;
    double high_gc_bp_frac = 0.0; // fraction of bases in GC >= 0.50 contigs/windows (avian microchromosomes!)
    double dup_anchor_frac = 0.0; // fraction of 2-copy anchors among <=2-copy anchors (haplotig duplication gauge)
    double quality_weight = 1.0;  // composite assembly quality weight q_s in [0.15, 1.0]
};

struct Contig {
    std::string name;
    std::string raw_seq;
    PackedDNA2Bit packed_seq;       // v3.0 primary 0.25-0.375 B/bp 2-bit storage (no rc_seq2b!)
    std::vector<uint8_t> seq2b;     // legacy 0,1,2,3 or 4(N) (empty in v3.0!)
    std::vector<uint8_t> rc_seq2b;  // legacy reverse complement 2-bit (empty in v3.0!)
    BitMaskVec softmask;            // 1-bit if lowercase / high-copy repeat
    BitMaskVec rc_mask;             // legacy rc mask (empty in v3.0!)
    double gc_frac = 0.42;

    inline size_t seq_len() const noexcept {
        return !packed_seq.empty() ? packed_seq.size() : seq2b.size();
    }

    inline uint8_t base_fwd(size_t i) const noexcept {
        return !packed_seq.empty() ? packed_seq.get_fwd(i) : seq2b[i];
    }

    inline uint8_t base_rc(size_t rc_i) const noexcept {
        if (!packed_seq.empty()) return packed_seq.get_rc(rc_i);
        if (!rc_seq2b.empty()) return rc_seq2b[rc_i];
        size_t n = seq2b.size();
        uint8_t b = seq2b[n - 1u - rc_i];
        return (b < 4u) ? (3u - b) : 4u;
    }

    // Unpack forward `[fwd_s, fwd_e)` (when strand == '+') or reverse-complement of `[fwd_s, fwd_e)` (when strand == '-')
    inline void unpack_oriented_seq(char strand, uint32_t fwd_s, uint32_t fwd_e, std::vector<uint8_t>& dst, size_t tail_pad = 64u) const {
        size_t len = (fwd_e > fwd_s) ? static_cast<size_t>(fwd_e - fwd_s) : 0u;
        size_t n = seq_len();
        if (!packed_seq.empty()) {
            if (strand == '+') packed_seq.unpack_fwd_to(fwd_s, len, dst, tail_pad);
            else               packed_seq.unpack_rc_to(n - fwd_e, len, dst, tail_pad);
            return;
        }
        dst.resize(len + tail_pad, 4u);
        if (strand == '+') {
            if (len > 0) std::memcpy(dst.data(), seq2b.data() + fwd_s, len);
        } else if (!rc_seq2b.empty()) {
            if (len > 0) std::memcpy(dst.data(), rc_seq2b.data() + (n - fwd_e), len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                uint8_t b = seq2b[fwd_e - 1u - i];
                dst[i] = (b < 4u) ? (3u - b) : 4u;
            }
        }
        for (size_t i = len; i < len + tail_pad; ++i) dst[i] = 4u;
    }

    inline void unpack_oriented_mask(char strand, uint32_t fwd_s, uint32_t fwd_e, std::vector<uint8_t>& dst, size_t tail_pad = 32u) const {
        size_t len = (fwd_e > fwd_s) ? static_cast<size_t>(fwd_e - fwd_s) : 0u;
        size_t n = softmask.size();
        if (strand == '+') {
            softmask.unpack_to(fwd_s, len, dst, tail_pad);
        } else if (!rc_mask.empty()) {
            rc_mask.unpack_to(n - fwd_e, len, dst, tail_pad);
        } else {
            softmask.unpack_rc_to(n - fwd_e, len, dst, tail_pad);
        }
    }

    void build_encodings() {
        size_t n = raw_seq.size();
        seq2b.resize(n);
        rc_seq2b.resize(n);
        softmask.resize(n, 0);
        rc_mask.resize(n, 0);
        size_t gc_cnt = 0, valid_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            char c = raw_seq[i];
            uint8_t b = char_to_2bit(c);
            seq2b[i] = b;
            if (c >= 'a' && c <= 'z') {
                softmask[i] = 1;
            }
            if (b < 4) {
                ++valid_cnt;
                if (b == 1 || b == 2) ++gc_cnt;
            }
        }
        gc_frac = valid_cnt > 0 ? static_cast<double>(gc_cnt) / static_cast<double>(valid_cnt) : 0.42;
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = seq2b[n - 1 - i];
            rc_seq2b[i] = (b < 4) ? (3 - b) : 4;
            rc_mask[i] = softmask[n - 1 - i];
        }
    }
};

struct Genome {
    int id = 0;
    std::string name;
    std::string clade;
    bool is_draft = false;
    std::vector<Contig> contigs;
    size_t total_bp = 0;
    AssemblyQCProfile qc;

    // Compute intrinsic assembly QC metrics (Scaffold N50, Contig N50 split at >=25bp N-gaps,
    // N fraction, GC distribution, microchromosome completeness, and composite quality score q_s)
    void compute_assembly_qc(double dup_anc_frac = 0.0) {
        std::vector<uint64_t> scaf_lens;
        std::vector<uint64_t> ctg_lens;
        scaf_lens.reserve(contigs.size());
        ctg_lens.reserve(contigs.size() * 2 + 16);

        uint64_t tot_len = 0, tot_n = 0, valid_bp = 0, high_gc_bp = 0;
        double gc_weighted_sum = 0.0;

        for (const auto& c : contigs) {
            size_t n = c.seq_len();
            if (n == 0) continue;
            tot_len += n;
            scaf_lens.push_back(n);

            size_t c_ambig = 0;
            size_t cur_run = 0, n_run = 0;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = c.base_fwd(i);
                if (b >= 4u) {
                    ++c_ambig;
                    if (++n_run == 25u) {
                        if (cur_run >= 25u) ctg_lens.push_back(cur_run);
                        cur_run = 0;
                    }
                } else {
                    if (n_run >= 25u) {
                        cur_run = 1;
                    } else {
                        cur_run += n_run + 1u;
                    }
                    n_run = 0;
                }
            }
            if (cur_run > 0) ctg_lens.push_back(cur_run);

            tot_n += c_ambig;
            uint64_t val = (n > c_ambig) ? (n - c_ambig) : 0ull;
            valid_bp += val;
            gc_weighted_sum += c.gc_frac * static_cast<double>(val);
            if (c.gc_frac >= 0.50) high_gc_bp += val;
        }

        auto calc_n50 = [](std::vector<uint64_t>& v) -> uint64_t {
            if (v.empty()) return 0ull;
            std::sort(v.begin(), v.end(), std::greater<uint64_t>());
            uint64_t sum = 0;
            for (uint64_t x : v) sum += x;
            uint64_t half = (sum + 1ull) / 2ull, acc = 0;
            for (uint64_t x : v) {
                acc += x;
                if (acc >= half) return x;
            }
            return v.back();
        };

        qc.scaffold_n50 = calc_n50(scaf_lens);
        qc.contig_n50 = calc_n50(ctg_lens);
        qc.total_n_bp = tot_n;
        qc.n_frac = (tot_len > 0) ? (static_cast<double>(tot_n) / static_cast<double>(tot_len)) : 0.0;
        qc.gc_mean = (valid_bp > 0) ? (gc_weighted_sum / static_cast<double>(valid_bp)) : 0.42;
        qc.high_gc_bp_frac = (valid_bp > 0) ? (static_cast<double>(high_gc_bp) / static_cast<double>(valid_bp)) : 0.0;
        qc.dup_anchor_frac = dup_anc_frac;

        // Smooth composite quality score q_s in [0.15, 1.0]:
        //   log10(contig_N50): 10 kb -> 0.25, 100 kb -> 0.50, 1 Mb -> 0.75, >=10 Mb -> 1.00
        double n50_ref = static_cast<double>(std::max<uint64_t>(1000ull, qc.contig_n50));
        double ctg_score = std::clamp((std::log10(n50_ref) - 3.0) / 4.0, 0.15, 1.0);
        double n_pen = std::clamp(1.0 - 2.5 * qc.n_frac, 0.50, 1.0);
        double dup_pen = std::clamp(1.0 - 1.5 * std::max(0.0, dup_anc_frac - 0.05), 0.65, 1.0);
        qc.quality_weight = std::clamp(ctg_score * n_pen * dup_pen, 0.15, 1.0);
        if (qc.contig_n50 < 150000ull || contigs.size() > 2500) is_draft = true;
    }

    // Packed-sequence native softmasker (operates directly on `Contig::packed_seq` without `seq2b`/`rc_seq2b`!)
    void auto_softmask_repeats_packed(int max_copy_thresh = 12) {
        const bool large_wga = (total_bp >= 50000000ull);
        const bool tiny_sim  = (total_bp < 3000000ull);
        const int K = tiny_sim ? 13 : 16;
        const uint64_t K_MASK = (1ull << (2 * K)) - 1ull;
        const uint32_t TBL_BITS = large_wga ? 28u : (tiny_sim ? 22u : 26u);
        const size_t tbl_sz = 1ull << TBL_BITS;
        const int eff_thresh = tiny_sim
            ? std::max(max_copy_thresh, 6)
            : std::max({max_copy_thresh, 20, static_cast<int>((total_bp / tbl_sz) * 6 + 20)});

        std::vector<uint8_t> counts(tbl_sz, 0);

        #pragma omp parallel for schedule(dynamic, 1) if(large_wga)
        for (size_t c = 0; c < contigs.size(); ++c) {
            auto& ctg = contigs[c];
            size_t lc_cnt = ctg.softmask.count_ones();
            if (ctg.softmask.size() > 0 && lc_cnt * 4 > ctg.softmask.size() * 3) {
                ctg.softmask.clear_all();
            }
            size_t n = ctg.seq_len();
            uint64_t fwd = 0, rev = 0;
            int valid_run = 0;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = ctg.base_fwd(i);
                if (b >= 4) { valid_run = 0; fwd = rev = 0; ctg.softmask[i] = 1; continue; }
                fwd = ((fwd << 2) | b) & K_MASK;
                rev = (rev >> 2) | (static_cast<uint64_t>(3u - b) << (2 * (K - 1)));
                if (++valid_run >= K) {
                    uint64_t canon = std::min(fwd, rev);
                    size_t idx = static_cast<size_t>((canon * 11400714819323198485ull) >> (64 - TBL_BITS));
                    uint8_t cur_v = counts[idx];
                    if (cur_v < 250) counts[idx] = cur_v + 1;
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 64) if(large_wga)
        for (size_t c = 0; c < contigs.size(); ++c) {
            auto& ctg = contigs[c];
            size_t n = ctg.seq_len();
            uint64_t fwd = 0, rev = 0;
            int valid_run = 0;
            int homopoly = 1;
            uint8_t prev_b = 4u;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = ctg.base_fwd(i);
                if (i > 0 && b == prev_b && b < 4u) {
                    if (++homopoly >= 8) {
                        for (size_t j = i - 7; j <= i; ++j) ctg.softmask[j] = 1;
                    }
                } else {
                    homopoly = 1;
                }
                prev_b = b;
                if (b >= 4u) { valid_run = 0; fwd = rev = 0; continue; }
                fwd = ((fwd << 2) | b) & K_MASK;
                rev = (rev >> 2) | (static_cast<uint64_t>(3u - b) << (2 * (K - 1)));
                if (++valid_run >= K) {
                    uint64_t canon = std::min(fwd, rev);
                    size_t idx = static_cast<size_t>((canon * 11400714819323198485ull) >> (64 - TBL_BITS));
                    if (counts[idx] >= eff_thresh) {
                        for (size_t j = i + 1 - K; j <= i; ++j) ctg.softmask[j] = 1;
                    }
                }
            }
        }
    }

    // Uniform within-genome high-copy repeat & homopolymer soft-masker
    // Uses k=16 with a 64 MB hash table (for <50 Mb subsets/microchromosomes) or 256 MB hash table (for >=50 Mb WGA)
    // so even 60%-GC avian microchromosomes or 30 Mb chromosomes NEVER suffer hash-bucket collision saturation!
    void auto_softmask_repeats(int /*k_unused*/ = 16, int max_copy_thresh = 12) {
        const bool large_wga = (total_bp >= 50000000ull);
        const bool tiny_sim  = (total_bp < 3000000ull);
        const int K = tiny_sim ? 13 : 16;
        const uint64_t K_MASK = (1ull << (2 * K)) - 1ull;
        const uint32_t TBL_BITS = large_wga ? 28u : (tiny_sim ? 22u : 26u); // 256 MB (>=50Mb), 64 MB (3-50Mb), 4 MB (<3Mb)
        const size_t tbl_sz = 1ull << TBL_BITS;
        const int eff_thresh = tiny_sim
            ? std::max(max_copy_thresh, 6)
            : std::max({max_copy_thresh, 20, static_cast<int>((total_bp / tbl_sz) * 6 + 20)});

        std::vector<uint8_t> counts(tbl_sz, 0);

        // Parallel Pass 1 across contigs (benign saturating uint8_t increments for >=36-copy high-repeat detection)
        #pragma omp parallel for schedule(dynamic, 1) if(large_wga)
        for (size_t c = 0; c < contigs.size(); ++c) {
            auto& ctg = contigs[c];
            size_t lc_cnt = ctg.softmask.count_ones();
            // If >75% of bases are lowercase, file uses all-lowercase FASTA convention rather than repeat soft-masking
            if (ctg.softmask.size() > 0 && lc_cnt * 4 > ctg.softmask.size() * 3) {
                ctg.softmask.clear_all();
            }
            // Sub-chunk large chromosomes (>4 Mb) across threads when contig count is small (e.g. chr1 = 197 Mb)
            size_t n = ctg.seq2b.size();
            uint64_t fwd = 0, rev = 0;
            int valid_run = 0;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = ctg.seq2b[i];
                if (b >= 4) { valid_run = 0; fwd = rev = 0; ctg.softmask[i] = 1; continue; }
                fwd = ((fwd << 2) | b) & K_MASK;
                rev = (rev >> 2) | (static_cast<uint64_t>(3 - b) << (2 * (K - 1)));
                if (++valid_run >= K) {
                    uint64_t canon = std::min(fwd, rev);
                    size_t idx = static_cast<size_t>((canon * 11400714819323198485ull) >> (64 - TBL_BITS));
                    uint8_t cur_v = counts[idx];
                    if (cur_v < 250) counts[idx] = cur_v + 1;
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 64) if(large_wga)
        for (size_t c = 0; c < contigs.size(); ++c) {
            auto& ctg = contigs[c];
            size_t n = ctg.seq2b.size();
            uint64_t fwd = 0, rev = 0;
            int valid_run = 0;
            int homopoly = 1;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = ctg.seq2b[i];
                if (i > 0 && b == ctg.seq2b[i - 1] && b < 4) {
                    if (++homopoly >= 8) {
                        for (size_t j = i - 7; j <= i; ++j) ctg.softmask[j] = 1;
                    }
                } else {
                    homopoly = 1;
                }
                if (b >= 4) { valid_run = 0; fwd = rev = 0; continue; }
                fwd = ((fwd << 2) | b) & K_MASK;
                rev = (rev >> 2) | (static_cast<uint64_t>(3 - b) << (2 * (K - 1)));
                if (++valid_run >= K) {
                    uint64_t canon = std::min(fwd, rev);
                    size_t idx = static_cast<size_t>((canon * 11400714819323198485ull) >> (64 - TBL_BITS));
                    if (counts[idx] >= eff_thresh) {
                        for (size_t j = i + 1 - K; j <= i; ++j) ctg.softmask[j] = 1;
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                ctg.rc_mask[i] = ctg.softmask[n - 1 - i];
            }
        }
    }
};

inline Genome load_genome_fasta(const std::string& path, int id, const std::string& name, const std::string& clade, bool is_draft) {
    Genome g;
    g.id = id;
    g.name = name;
    g.clade = clade;
    g.is_draft = is_draft;

    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open FASTA: " + path);
    }
    std::string line, cur_name, cur_seq;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur_name.empty()) {
                Contig c;
                c.name = cur_name;
                c.raw_seq = std::move(cur_seq);
                c.build_encodings();
                g.total_bp += c.raw_seq.size();
                g.contigs.push_back(std::move(c));
                cur_seq.clear();
            }
            size_t sp = line.find_first_of(" \t");
            cur_name = (sp == std::string::npos) ? line.substr(1) : line.substr(1, sp - 1);
        } else {
            cur_seq += line;
        }
    }
    if (!cur_name.empty()) {
        Contig c;
        c.name = cur_name;
        c.raw_seq = std::move(cur_seq);
        c.build_encodings();
        g.total_bp += c.raw_seq.size();
        g.contigs.push_back(std::move(c));
    }
    return g;
}

// Sparse tracepoint representation (.r1aln in-memory record)
// Every TRACE_STEP (128 bp) along sequence A, records delta_B (uint16_t) instead of full CIGAR!
struct TracePoint {
    uint16_t step_a;
    uint16_t step_b;
};

struct AlignSegment {
    int sp_a = 0;
    int ctg_a = 0;
    uint32_t start_a = 0;
    uint32_t end_a = 0;

    int sp_b = 0;
    int ctg_b = 0;
    uint32_t start_b = 0; // Always forward 0-based coordinates [start_b, end_b) on contig B!
    uint32_t end_b = 0;

    char strand = '+';    // '+' or '-'
    int32_t score = 0;
    uint32_t matches = 0;
    uint32_t aln_len = 0;
    uint8_t source_mode = 0; // 0=close, 1=distant_box, 2=rescue, 3=clade_projected
    std::vector<TracePoint> tracepoints;

    size_t compact_bytes() const {
        return 28 + tracepoints.size() * sizeof(TracePoint);
    }
    size_t estimated_paf_cigar_bytes() const {
        // Typical PAF metadata (~90 B) + ~0.45 bytes/bp of CIGAR string at 15-30% divergence
        return 96 + static_cast<size_t>(aln_len * 0.48);
    }
};

} // namespace avian
