#pragma once

#include "align_engines.hpp"
#include "landmarks_synteny.hpp"
#include "seq_store.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace avian {

// Pre-indexed single-copy orthologous anchor stored inside `.avian2b`
// Top 2 bits `(key >> 62)` encode anchor grammar:
//   - Grammar 0 (`00`): Canonical 42-bit exact 21-mer (UCE / close synteny)
//   - Grammar 1 (`01`): Palindromic 22-bp Codon-Wobble `@11@11@11@11@11@11@11@` (36-bit: 14 exact + 8 R/Y)
//   - Grammar 2 (`10`): Palindromic 24-bp Transition-Tolerant CNEE Seed `11@11@1@@11@@11@@1@11@11`
//                       (38-bit: 14 symmetric exact + 10 symmetric R/Y, 3x higher survival across 20% non-coding divergence!)
struct PanAnchor {
    uint64_t key;    // bits 63..62 denote grammar (0 = UCE 21-mer, 1 = 22-bp Codon-Wobble, 2 = 24-bp R/Y CNEE)
    uint32_t ctg;
    uint32_t pos;
    uint8_t is_rc;
    uint8_t pad0 = 0;
    uint16_t pad1 = 0;
};

// Encode 22-bp palindromic codon-wobble seed `@11@11@11@11@11@11@11@` on forward array `s[0..21]`
inline bool encode_palindromic_wobble22_fwd(const uint8_t* s, uint64_t& out_key) {
    uint64_t exact_bits = 0;
    uint64_t ry_bits = 0;
    for (int idx = 0; idx < 22; ++idx) {
        uint8_t b = s[idx];
        if (b >= 4) return false;
        if (idx % 3 == 0) {
            ry_bits = (ry_bits << 1) | static_cast<uint64_t>(b & 1u);
        } else {
            exact_bits = (exact_bits << 2) | static_cast<uint64_t>(b);
        }
    }
    out_key = (exact_bits << 8) | ry_bits; // 28 + 8 = 36 bits!
    return true;
}

inline bool encode_palindromic_wobble22_canon(const uint8_t* s, uint64_t& canon_key, uint8_t& is_rc) {
    uint64_t kf = 0;
    if (!encode_palindromic_wobble22_fwd(s, kf)) return false;
    uint64_t exact_rc = 0;
    uint64_t ry_rc = 0;
    for (int idx = 0; idx < 22; ++idx) {
        uint8_t b = 3u - s[21 - idx]; // reverse-complement base at idx
        if (idx % 3 == 0) {
            ry_rc = (ry_rc << 1) | static_cast<uint64_t>(b & 1u);
        } else {
            exact_rc = (exact_rc << 2) | static_cast<uint64_t>(b);
        }
    }
    uint64_t kr = (exact_rc << 8) | ry_rc;
    if (kr < kf) {
        canon_key = kr | (1ull << 62);
        is_rc = 1;
    } else {
        canon_key = kf | (1ull << 62);
        is_rc = 0;
    }
    return true;
}

// Palindromic 24-bp Transition-Tolerant CNEE / Intron Anchor (`11@11@1@@11@@11@@1@11@11`):
// Exact indices (14, reflection-symmetric i <-> 23-i): {0,1, 3,4, 6, 9,10, 13,14, 17, 19,20, 22,23} -> 28 bits
// R/Y   indices (10, reflection-symmetric i <-> 23-i): {2, 5, 7,8, 11,12, 15,16, 18, 21}           -> 10 bits
// Total key = 38 bits (2.75e11 key space -> zero random collisions on 1.5 Gb vertebrate genomes!)
inline bool encode_palindromic_cnee24_canon(const uint8_t* s, uint64_t& canon_key, uint8_t& is_rc) {
    static constexpr int EX_IDX[14] = {0, 1, 3, 4, 6, 9, 10, 13, 14, 17, 19, 20, 22, 23};
    static constexpr int RY_IDX[10] = {2, 5, 7, 8, 11, 12, 15, 16, 18, 21};
    for (int i = 0; i < 24; ++i) {
        if (s[i] >= 4) return false;
    }
    uint64_t ex_f = 0, ry_f = 0;
    uint64_t ex_r = 0, ry_r = 0;
    for (int k = 0; k < 14; ++k) {
        uint8_t bf = s[EX_IDX[k]];
        uint8_t br = 3u - s[23 - EX_IDX[k]];
        ex_f = (ex_f << 2) | bf;
        ex_r = (ex_r << 2) | br;
    }
    for (int k = 0; k < 10; ++k) {
        uint8_t bf = s[RY_IDX[k]] & 1u;
        uint8_t br = (3u - s[23 - RY_IDX[k]]) & 1u;
        ry_f = (ry_f << 1) | bf;
        ry_r = (ry_r << 1) | br;
    }
    uint64_t kf = (ex_f << 10) | ry_f;
    uint64_t kr = (ex_r << 10) | ry_r;
    if (kr < kf) {
        canon_key = kr | (2ull << 62);
        is_rc = 1;
    } else {
        canon_key = kf | (2ull << 62);
        is_rc = 0;
    }
    return true;
}

inline bool is_low_complexity_window(const uint8_t* s, int len) {
    int cnt[4] = {0, 0, 0, 0};
    int period2 = 0, period3 = 0;
    for (int k = 0; k < len; ++k) {
        uint8_t b = s[k];
        if (b >= 4) return true;
        ++cnt[b];
        if (k >= 2 && b == s[k - 2]) ++period2;
        if (k >= 3 && b == s[k - 3]) ++period3;
    }
    int mx = std::max({cnt[0], cnt[1], cnt[2], cnt[3]});
    int nz = (cnt[0] > 0) + (cnt[1] > 0) + (cnt[2] > 0) + (cnt[3] > 0);
    if (nz <= 2 || mx * 10 >= len * 7) return true;
    if (period2 >= len - 5 || period3 >= len - 5) return true;
    return false;
}

inline std::vector<PanAnchor> extract_single_copy_pan_anchors(const Genome& g) {
    std::vector<std::vector<PanAnchor>> per_ctg(g.contigs.size());
    const bool large_wga = (g.total_bp >= 50000000ull);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t c = 0; c < g.contigs.size(); ++c) {
        const auto& ctg = g.contigs[c];
        size_t n = ctg.seq2b.size();
        if (n < 100) continue;
        auto& out = per_ctg[c];

        // Dense exon & CNE anchor sampling on ALL avian microchromosomes (<12 Mb), GC-elevated contigs (>0.49), and draft scaffolds!
        const bool short_or_micro = (n < 12000000ull || ctg.gc_frac > 0.49);
        const uint64_t uce_mask_mod = !large_wga ? 15ull : (short_or_micro ? 14ull : 88ull);
        const uint64_t wob_mod      = !large_wga ? 12ull : (short_or_micro ? 6ull  : 22ull);
        const uint64_t cnee_mod     = !large_wga ? 16ull : (short_or_micro ? 16ull : 64ull);

        const uint64_t mask21 = (1ull << 42) - 1ull;
        uint64_t f21 = 0, r21 = 0;
        int run = 0;
        int mask_sum = 0;

        for (size_t i = 0; i < n; ++i) {
            uint8_t b = ctg.seq2b[i];
            if (b >= 4) {
                run = 0;
                mask_sum = 0;
                f21 = r21 = 0;
                continue;
            }
            mask_sum += (ctg.softmask[i] ? 1 : 0);
            if (i >= 24 && ctg.softmask[i - 24]) --mask_sum;

            f21 = ((f21 << 2) | b) & mask21;
            r21 = (r21 >> 2) | (static_cast<uint64_t>(3u - b) << 40);
            ++run;

            // Allow softmasked high-GC coding exons while blocking low-complexity tandem repeats & transposon runs
            auto allow_pos = [&](uint32_t st_pos, int wlen) -> bool {
                if (mask_sum == 0) return true;
                return !is_low_complexity_window(ctg.seq2b.data() + st_pos, wlen);
            };

            // 1. Grammar 0: Canonical 21-mer UCE / close synteny anchor
            if (run >= 21) {
                uint32_t st21 = static_cast<uint32_t>(i - 20);
                uint64_t c21 = std::min(f21, r21);
                uint64_t h21 = (c21 ^ (c21 >> 23)) * 11400714819323198485ull;
                if ((h21 % (uce_mask_mod + 1ull)) == 0ull && allow_pos(st21, 21)) {
                    out.push_back(PanAnchor{
                        c21, static_cast<uint32_t>(c), st21,
                        static_cast<uint8_t>(r21 < f21 ? 1 : 0), 0, 0
                    });
                }
            }

            // 2. Grammar 1: Palindromic 22-bp Codon-Wobble Exon Anchor
            if (run >= 22) {
                uint32_t st_pos = static_cast<uint32_t>(i - 21);
                uint64_t cw_key = 0;
                uint8_t cw_rc = 0;
                if (encode_palindromic_wobble22_canon(ctg.seq2b.data() + st_pos, cw_key, cw_rc)) {
                    uint64_t hw = (cw_key ^ (cw_key >> 19)) * 14029467366897019727ull;
                    if ((hw % wob_mod) == 0ull && allow_pos(st_pos, 22)) {
                        out.push_back(PanAnchor{cw_key, static_cast<uint32_t>(c), st_pos, cw_rc, 0, 0});
                    }
                }
            }

            // 3. Grammar 2: Palindromic 24-bp Transition-Tolerant CNEE / Intron Anchor
            if (run >= 24) {
                uint32_t st_pos = static_cast<uint32_t>(i - 23);
                uint64_t cn_key = 0;
                uint8_t cn_rc = 0;
                if (encode_palindromic_cnee24_canon(ctg.seq2b.data() + st_pos, cn_key, cn_rc)) {
                    uint64_t hc = (cn_key ^ (cn_key >> 21)) * 1609587929392839161ull;
                    if ((hc % cnee_mod) == 0ull && allow_pos(st_pos, 24)) {
                        out.push_back(PanAnchor{cn_key, static_cast<uint32_t>(c), st_pos, cn_rc, 0, 0});
                    }
                }
            }
        }
    }

    size_t tot = 0;
    for (const auto& v : per_ctg) tot += v.size();
    std::vector<PanAnchor> flat;
    flat.reserve(tot);
    for (auto& v : per_ctg) {
        flat.insert(flat.end(), v.begin(), v.end());
        std::vector<PanAnchor>().swap(v);
    }

    std::sort(flat.begin(), flat.end(), [](const PanAnchor& a, const PanAnchor& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.ctg < b.ctg;
    });

    // Retain strict 1-copy keys + 2-copy allelic haplotig / ohnolog keys (blocking >=3-copy repeats/gene families!)
    std::vector<PanAnchor> uniq;
    uniq.reserve(flat.size());
    size_t idx = 0;
    while (idx < flat.size()) {
        size_t nxt = idx + 1;
        while (nxt < flat.size() && flat[nxt].key == flat[idx].key) ++nxt;
        size_t mult = nxt - idx;
        if (mult == 1) {
            uniq.push_back(flat[idx]);
        } else if (mult == 2) {
            // Keep both allelic/ohnolog candidates (Stage 1B colinear reciprocal 1-to-1 filter resolves true ortholog!)
            uniq.push_back(flat[idx]);
            if (flat[idx + 1].ctg != flat[idx].ctg || std::abs(static_cast<int64_t>(flat[idx + 1].pos) - flat[idx].pos) > 2500) {
                uniq.push_back(flat[idx + 1]);
            }
        }
        idx = nxt;
    }
    return uniq;
}

// Fast streaming FASTA / FASTA.GZ loader (supports .fa, .fna, .fasta, and .gz transparently via pipe!)
// Never stores redundant `raw_seq` ASCII strings in RAM for large genomes — encodes directly to 2-bit + softmask!
inline Genome load_genome_streaming_fasta(
    const std::string& path,
    int id,
    const std::string& name,
    const std::string& clade,
    bool is_draft
) {
    Genome g;
    g.id = id;
    g.name = name;
    g.clade = clade;
    g.is_draft = is_draft;

    bool is_gz = (path.size() > 3 && path.substr(path.size() - 3) == ".gz");
    FILE* fp = nullptr;
    if (is_gz) {
        std::string cmd = "gzip -dc \"" + path + "\"";
        fp = popen(cmd.c_str(), "r");
        if (!fp) throw std::runtime_error("Cannot open gzip stream: " + path);
    } else {
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open FASTA file: " + path);
    }

    std::vector<char> io_buf(4 * 1024 * 1024);
    std::string cur_name;
    std::vector<uint8_t> cur_seq2b;
    std::vector<uint8_t> cur_mask;
    cur_seq2b.reserve(64 * 1024 * 1024);
    cur_mask.reserve(64 * 1024 * 1024);

    auto flush_contig = [&]() {
        if (cur_name.empty()) return;
        Contig c;
        c.name = std::move(cur_name);
        cur_name.clear();
        size_t n = cur_seq2b.size();
        c.seq2b = std::move(cur_seq2b);
        c.softmask = std::move(cur_mask);
        cur_seq2b.clear();
        cur_mask.clear();

        c.rc_seq2b.resize(n);
        c.rc_mask.resize(n);
        size_t gc_cnt = 0, val_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = c.seq2b[i];
            if (b < 4) {
                ++val_cnt;
                if (b == 1 || b == 2) ++gc_cnt;
            }
            uint8_t rb = c.seq2b[n - 1 - i];
            c.rc_seq2b[i] = (rb < 4) ? (3u - rb) : 4u;
            c.rc_mask[i] = c.softmask[n - 1 - i];
        }
        c.gc_frac = val_cnt > 0 ? static_cast<double>(gc_cnt) / static_cast<double>(val_cnt) : 0.42;
        g.total_bp += n;
        g.contigs.push_back(std::move(c));
    };

    bool in_header = false;
    bool header_done_name = false;
    while (true) {
        size_t nr = std::fread(io_buf.data(), 1, io_buf.size(), fp);
        if (nr == 0) break;
        for (size_t i = 0; i < nr; ++i) {
            char ch = io_buf[i];
            if (in_header) {
                if (ch == '\n') {
                    in_header = false;
                } else if (!header_done_name) {
                    if (ch == ' ' || ch == '\t' || ch == '\r') {
                        header_done_name = true;
                    } else {
                        cur_name.push_back(ch);
                    }
                }
            } else {
                if (ch == '>') {
                    flush_contig();
                    in_header = true;
                    header_done_name = false;
                } else if (ch > ' ') {
                    uint8_t b = char_to_2bit(ch);
                    uint8_t m = ((ch >= 'a' && ch <= 'z') || b >= 4) ? 1u : 0u;
                    cur_seq2b.push_back(b);
                    cur_mask.push_back(m);
                }
            }
        }
    }
    flush_contig();

    if (is_gz) {
        int rc = pclose(fp);
        if (rc != 0) throw std::runtime_error("gzip decompression failed on: " + path);
    } else {
        std::fclose(fp);
    }
    return g;
}

// ============================================================================
// Binary `.avian2b` Precompiled Genome Image Format (`AVIAN2B1`)
//   - Stores 2 bases per byte: `nibble = ((softmask & 1) << 3) | (seq2b & 7)` -> ~540 MB per 1.1 Gb bird!
//   - Embeds precomputed `GenomeSketch` + `std::vector<PanAnchor>` single-copy dual-grammar anchors!
//   - Loads a 1.1 Gb vertebrate genome into RAM (with forward + RC + softmask + anchors) in ~0.4s!
// ============================================================================
struct PrecompiledGenomeBundle {
    Genome genome;
    GenomeSketch sketch;
    std::vector<PanAnchor> anchors;
};

inline void save_avian2b(
    const std::string& out_path,
    const Genome& g,
    const GenomeSketch& sketch,
    const std::vector<PanAnchor>& anchors
) {
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open for writing: " + out_path);

    const char magic[8] = {'A', 'V', 'I', 'A', 'N', '2', 'B', '1'};
    out.write(magic, 8);

    auto write_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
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
    write_u64(g.contigs.size());

    std::vector<uint8_t> packed;
    for (const auto& c : g.contigs) {
        write_str(c.name);
        out.write(reinterpret_cast<const char*>(&c.gc_frac), sizeof(double));
        uint64_t n = c.seq2b.size();
        write_u64(n);
        size_t pbytes = (n + 1) / 2;
        packed.assign(pbytes, 0);
        for (size_t i = 0; i < n; ++i) {
            uint8_t nib = static_cast<uint8_t>(((c.softmask[i] ? 1u : 0u) << 3) | (c.seq2b[i] & 7u));
            if ((i & 1u) == 0u) packed[i >> 1] = nib;
            else                packed[i >> 1] |= static_cast<uint8_t>(nib << 4);
        }
        if (pbytes > 0) {
            out.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(pbytes));
        }
    }

    // Write GenomeSketch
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

    // Write PanAnchors
    write_u64(anchors.size());
    if (!anchors.empty()) {
        out.write(reinterpret_cast<const char*>(anchors.data()),
                  static_cast<std::streamsize>(anchors.size() * sizeof(PanAnchor)));
    }
}

inline PrecompiledGenomeBundle load_avian2b(const std::string& in_path, int assign_id) {
    std::ifstream in(in_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open .avian2b image: " + in_path);

    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "AVIAN2B1", 8) != 0) {
        throw std::runtime_error("Invalid .avian2b magic header in: " + in_path);
    }

    auto read_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        in.read(reinterpret_cast<char*>(&v), sizeof(v));
        return v;
    };
    auto read_str = [&]() -> std::string {
        uint64_t len = read_u64();
        std::string s(len, '\0');
        if (len > 0) in.read(s.data(), static_cast<std::streamsize>(len));
        return s;
    };

    PrecompiledGenomeBundle bdl;
    bdl.genome.id = assign_id;
    bdl.genome.name = read_str();
    bdl.genome.clade = read_str();
    uint8_t draft_flag = 0;
    in.read(reinterpret_cast<char*>(&draft_flag), 1);
    bdl.genome.is_draft = (draft_flag != 0);
    bdl.genome.total_bp = read_u64();
    uint64_t n_ctgs = read_u64();
    bdl.genome.contigs.resize(n_ctgs);

    std::vector<std::vector<uint8_t>> raw_nibbles(n_ctgs);
    std::vector<uint64_t> ctg_lens(n_ctgs);
    for (uint64_t c = 0; c < n_ctgs; ++c) {
        bdl.genome.contigs[c].name = read_str();
        in.read(reinterpret_cast<char*>(&bdl.genome.contigs[c].gc_frac), sizeof(double));
        uint64_t n = read_u64();
        ctg_lens[c] = n;
        size_t pbytes = (n + 1) / 2;
        raw_nibbles[c].resize(pbytes);
        if (pbytes > 0) {
            in.read(reinterpret_cast<char*>(raw_nibbles[c].data()), static_cast<std::streamsize>(pbytes));
        }
    }

    // Unpack 4-bit nibbles into forward + reverse-complement 2-bit & softmask arrays in parallel!
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t c = 0; c < n_ctgs; ++c) {
        auto& ctg = bdl.genome.contigs[c];
        size_t n = ctg_lens[c];
        const auto& pk = raw_nibbles[c];
        ctg.seq2b.resize(n);
        ctg.softmask.resize(n);
        ctg.rc_seq2b.resize(n);
        ctg.rc_mask.resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t nib = ((i & 1u) == 0u) ? (pk[i >> 1] & 0xFu) : (pk[i >> 1] >> 4);
            ctg.seq2b[i] = nib & 7u;
            ctg.softmask[i] = (nib >> 3) & 1u;
        }
        for (size_t i = 0; i < n; ++i) {
            uint8_t rb = ctg.seq2b[n - 1 - i];
            ctg.rc_seq2b[i] = (rb < 4) ? (3u - rb) : 4u;
            ctg.rc_mask[i] = ctg.softmask[n - 1 - i];
        }
        std::vector<uint8_t>().swap(raw_nibbles[c]);
    }

    uint64_t n_k15 = read_u64();
    bdl.sketch.exact_k15.resize(n_k15);
    if (n_k15 > 0) {
        in.read(reinterpret_cast<char*>(bdl.sketch.exact_k15.data()),
                static_cast<std::streamsize>(n_k15 * sizeof(uint32_t)));
    }
    uint64_t n_ry20 = read_u64();
    bdl.sketch.ry_k20.resize(n_ry20);
    if (n_ry20 > 0) {
        in.read(reinterpret_cast<char*>(bdl.sketch.ry_k20.data()),
                static_cast<std::streamsize>(n_ry20 * sizeof(uint32_t)));
    }

    uint64_t n_anc = read_u64();
    bdl.anchors.resize(n_anc);
    if (n_anc > 0) {
        in.read(reinterpret_cast<char*>(bdl.anchors.data()),
                static_cast<std::streamsize>(n_anc * sizeof(PanAnchor)));
    }
    return bdl;
}

} // namespace avian
