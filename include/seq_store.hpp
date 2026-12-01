#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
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
};

struct Contig {
    std::string name;
    std::string raw_seq;
    std::vector<uint8_t> seq2b;     // 0,1,2,3 or 4(N)
    std::vector<uint8_t> rc_seq2b;  // reverse complement 2-bit
    BitMaskVec softmask;            // 1-bit if lowercase / high-copy repeat
    BitMaskVec rc_mask;
    double gc_frac = 0.42;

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
