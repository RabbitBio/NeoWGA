#pragma once

#include "seq_store.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace avian {

struct LandmarkHit {
    int lm_id = 0;
    int ctg_id = 0;
    uint32_t start = 0;
    uint32_t end = 0;
    char strand = '+';
    int score = 0;
    bool is_exon = false;
};

struct SyntenyBox {
    int ctg_a = 0;
    uint32_t start_a = 0;
    uint32_t end_a = 0;

    int ctg_b = 0;
    uint32_t start_b = 0;
    uint32_t end_b = 0;

    char expected_strand = '+';
    bool is_boundary_or_inversion = false;
};

// Non-coding UCE seed (span 19: 10 exact = 20b + 8 RY = 8b -> 28 bits)
inline bool extract_uce_landmark_seed(const uint8_t* s, size_t pos, size_t len, uint32_t& out_key) {
    static const int offs_exact[10] = {0, 1, 3, 5, 7, 9, 11, 13, 16, 17};
    static const int offs_ry[8]     = {2, 4, 6, 8, 10, 12, 14, 18};
    if (pos + 19 > len) return false;
    uint32_t k = 0;
    for (int i = 0; i < 10; ++i) {
        uint8_t b = s[pos + offs_exact[i]];
        if (b >= 4) return false;
        k = (k << 2) | b;
    }
    for (int i = 0; i < 8; ++i) {
        uint8_t b = s[pos + offs_ry[i]];
        if (b >= 4) return false;
        k = (k << 1) | twobit_to_ry(b);
    }
    out_key = k;
    return true;
}

// Coding Exon Codon-Wobble Seed (`11@11@11@11@11@` over 5 codons = 15 bp):
// 10 exact 1st/2nd codon positions (20 bits) + 5 RY 3rd-codon synonymous wobble positions (5 bits) = 25 bits!
// Immune to 100% synonymous transition saturation at 3rd codon positions!
inline bool extract_exon_codon_seed(const uint8_t* s, size_t pos, size_t len, uint32_t& out_key) {
    static const int offs_12[10] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13};
    static const int offs_w3[5]  = {2, 5, 8, 11, 14};
    if (pos + 15 > len) return false;
    uint32_t k = 0;
    for (int i = 0; i < 10; ++i) {
        uint8_t b = s[pos + offs_12[i]];
        if (b >= 4) return false;
        k = (k << 2) | b;
    }
    for (int i = 0; i < 5; ++i) {
        uint8_t b = s[pos + offs_w3[i]];
        if (b >= 4) return false;
        k = (k << 1) | twobit_to_ry(b);
    }
    out_key = k | (1u << 29); // tag separating codon seed namespace from UCE seed namespace
    return true;
}

struct GenomeLandmarkMap {
    std::unordered_map<int, LandmarkHit> unique_hits;
    std::vector<std::vector<LandmarkHit>> contig_chains;
};

class PanAvianLandmarkIndex {
public:
    Genome lm_db;
    std::vector<bool> lm_is_exon;
    std::unordered_map<uint32_t, std::vector<std::pair<int, uint16_t>>> seed_table;
    bool has_exons = false;

    void build(const std::string& landmark_fasta) {
        lm_db = load_genome_fasta(landmark_fasta, -1, "landmarks", "pan", false);
        lm_is_exon.resize(lm_db.contigs.size(), false);
        seed_table.clear();
        seed_table.reserve(lm_db.total_bp * 2);

        for (size_t id = 0; id < lm_db.contigs.size(); ++id) {
            const auto& c = lm_db.contigs[id];
            bool is_ex = (c.name.find("EXON") != std::string::npos);
            lm_is_exon[id] = is_ex;
            if (is_ex) has_exons = true;

            if (is_ex) {
                // Index all positions (including in-frame codon starts!)
                for (size_t p = 0; p + 15 <= c.seq2b.size(); ++p) {
                    uint32_t key = 0;
                    if (extract_exon_codon_seed(c.seq2b.data(), p, c.seq2b.size(), key)) {
                        seed_table[key].push_back({static_cast<int>(id), static_cast<uint16_t>(p)});
                    }
                }
            } else {
                for (size_t p = 0; p + 19 <= c.seq2b.size(); ++p) {
                    uint32_t key = 0;
                    if (extract_uce_landmark_seed(c.seq2b.data(), p, c.seq2b.size(), key)) {
                        seed_table[key].push_back({static_cast<int>(id), static_cast<uint16_t>(p)});
                    }
                }
            }
        }
    }

    // O(N) grammar-aware single-pass mapping at step=1 (preserving all 3 reading frames!)
    GenomeLandmarkMap map_genome(const Genome& g) const {
        GenomeLandmarkMap res;
        res.contig_chains.resize(g.contigs.size());
        if (lm_db.contigs.empty()) return res;

        struct Cand {
            int ctg;
            int32_t diag;
            char strand;
            int votes;
        };
        std::unordered_map<int, std::vector<Cand>> lm_cands;

        for (size_t c_idx = 0; c_idx < g.contigs.size(); ++c_idx) {
            const auto& ctg = g.contigs[c_idx];
            size_t n = ctg.seq2b.size();
            if (n < 40) continue;

            for (int strand_idx = 0; strand_idx < 2; ++strand_idx) {
                const uint8_t* seq = (strand_idx == 0) ? ctg.seq2b.data() : ctg.rc_seq2b.data();
                char st = (strand_idx == 0) ? '+' : '-';
                std::unordered_map<uint64_t, std::pair<int, int32_t>> bin_votes;

                for (size_t p = 0; p + 15 <= n; ++p) {
                    uint32_t k_uce = 0;
                    if (p + 19 <= n && extract_uce_landmark_seed(seq, p, n, k_uce)) {
                        auto it = seed_table.find(k_uce);
                        if (it != seed_table.end()) {
                            for (const auto& [lm_id, lm_off] : it->second) {
                                int32_t diag = static_cast<int32_t>(p) - static_cast<int32_t>(lm_off);
                                uint64_t bkey = (static_cast<uint64_t>(lm_id) << 32) | static_cast<uint32_t>((diag + 16777216) >> 4);
                                auto& e = bin_votes[bkey];
                                e.first += 1; e.second = diag;
                            }
                        }
                    }
                    if (has_exons) {
                        uint32_t k_ex = 0;
                        if (extract_exon_codon_seed(seq, p, n, k_ex)) {
                            auto it = seed_table.find(k_ex);
                            if (it != seed_table.end()) {
                                for (const auto& [lm_id, lm_off] : it->second) {
                                    int32_t diag = static_cast<int32_t>(p) - static_cast<int32_t>(lm_off);
                                    uint64_t bkey = (static_cast<uint64_t>(lm_id) << 32) | static_cast<uint32_t>((diag + 16777216) >> 4);
                                    auto& e = bin_votes[bkey];
                                    e.first += 1; e.second = diag;
                                }
                            }
                        }
                    }
                }
                for (const auto& [bkey, vd] : bin_votes) {
                    if (vd.first >= 5) {
                        int lm_id = static_cast<int>(bkey >> 32);
                        lm_cands[lm_id].push_back({static_cast<int>(c_idx), vd.second, st, vd.first});
                    }
                }
            }
        }

        for (auto& [lm_id, cands] : lm_cands) {
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.votes > b.votes; });
            std::vector<Cand> merged;
            for (const auto& c : cands) {
                bool dup = false;
                for (const auto& m : merged) {
                    if (m.ctg == c.ctg && m.strand == c.strand && std::abs(m.diag - c.diag) < 220) { dup = true; break; }
                }
                if (!dup) merged.push_back(c);
            }
            if (merged.empty()) continue;
            if (merged.size() > 1 && merged[0].votes < merged[1].votes * 2) continue;

            const auto& best = merged[0];
            uint32_t lm_len = static_cast<uint32_t>(lm_db.contigs[lm_id].seq2b.size());
            uint32_t ctg_len = static_cast<uint32_t>(g.contigs[best.ctg].seq2b.size());
            int32_t s_pos = std::max<int32_t>(0, best.diag);
            int32_t e_pos = std::min<int32_t>(static_cast<int32_t>(ctg_len), best.diag + static_cast<int32_t>(lm_len));
            if (e_pos - s_pos < 70) continue;

            uint32_t fwd_s = static_cast<uint32_t>(s_pos);
            uint32_t fwd_e = static_cast<uint32_t>(e_pos);
            if (best.strand == '-') {
                fwd_s = ctg_len - static_cast<uint32_t>(e_pos);
                fwd_e = ctg_len - static_cast<uint32_t>(s_pos);
            }
            LandmarkHit hit{lm_id, best.ctg, fwd_s, fwd_e, best.strand, best.votes, lm_is_exon[lm_id]};
            res.unique_hits[lm_id] = hit;
            res.contig_chains[best.ctg].push_back(hit);
        }

        for (size_t c = 0; c < g.contigs.size(); ++c) {
            auto& ch = res.contig_chains[c];
            std::sort(ch.begin(), ch.end(), [](const LandmarkHit& a, const LandmarkHit& b) { return a.start < b.start; });
        }
        return res;
    }
};

inline std::vector<SyntenyBox> build_pairwise_synteny_boxes(
    const Genome& ga,
    const GenomeLandmarkMap& ma,
    const Genome& gb,
    const GenomeLandmarkMap& mb,
    uint32_t max_box_span = 110000
) {
    std::vector<SyntenyBox> boxes;
    for (size_t ca = 0; ca < ma.contig_chains.size(); ++ca) {
        const auto& chain_a = ma.contig_chains[ca];
        if (chain_a.empty()) continue;
        uint32_t len_a = static_cast<uint32_t>(ga.contigs[ca].seq2b.size());

        struct MatchedPair {
            LandmarkHit ha;
            LandmarkHit hb;
            char rel_strand;
        };
        std::vector<MatchedPair> matched;
        matched.reserve(chain_a.size());
        for (const auto& ha : chain_a) {
            auto it = mb.unique_hits.find(ha.lm_id);
            if (it != mb.unique_hits.end()) {
                char rel = (ha.strand == it->second.strand) ? '+' : '-';
                matched.push_back({ha, it->second, rel});
            }
        }
        if (matched.empty()) continue;

        for (size_t i = 0; i < matched.size(); ++i) {
            const auto& mp = matched[i];
            uint32_t len_b = static_cast<uint32_t>(gb.contigs[mp.hb.ctg_id].seq2b.size());

            // Also include leading scaffold flank before first matched landmark on contig!
            if (i == 0 && (mp.ha.start > 300 || mp.hb.start > 300 || mp.hb.end + 300 < len_b)) {
                uint32_t halo = 26000u;
                uint32_t sa = (mp.ha.start > halo) ? (mp.ha.start - halo) : 0;
                uint32_t ea = std::min(len_a, mp.ha.end + 600u);
                uint32_t sb = (mp.rel_strand == '+')
                              ? ((mp.hb.start > halo) ? (mp.hb.start - halo) : 0)
                              : ((mp.hb.start > 600u) ? (mp.hb.start - 600u) : 0);
                uint32_t eb = (mp.rel_strand == '+')
                              ? std::min(len_b, mp.hb.end + 600u)
                              : std::min(len_b, mp.hb.end + halo);
                boxes.push_back({static_cast<int>(ca), sa, ea, mp.hb.ctg_id, sb, eb, mp.rel_strand, true});
            }

            if (i + 1 < matched.size()) {
                const auto& nx = matched[i + 1];
                if (mp.hb.ctg_id == nx.hb.ctg_id && nx.ha.end > mp.ha.start && (nx.ha.end - mp.ha.start) <= max_box_span) {
                    uint32_t b_min = std::min(mp.hb.start, nx.hb.start);
                    uint32_t b_max = std::max(mp.hb.end, nx.hb.end);
                    if (b_max - b_min <= max_box_span) {
                        bool inv_boundary = (mp.rel_strand != nx.rel_strand);
                        uint32_t pad = inv_boundary ? 18000u : 600u;
                        uint32_t sa = (mp.ha.start > pad) ? (mp.ha.start - pad) : 0;
                        uint32_t ea = std::min(len_a, nx.ha.end + pad);
                        uint32_t sb = (b_min > pad) ? (b_min - pad) : 0;
                        uint32_t eb = std::min(len_b, b_max + pad);
                        boxes.push_back({static_cast<int>(ca), sa, ea, mp.hb.ctg_id, sb, eb, mp.rel_strand, inv_boundary});
                        if (i + 1 == matched.size() - 1) {
                            // Also add trailing flank after last matched landmark!
                            uint32_t halo = 26000u;
                            uint32_t t_sa = (nx.ha.start > 600u) ? (nx.ha.start - 600u) : 0;
                            uint32_t t_ea = std::min(len_a, nx.ha.end + halo);
                            uint32_t t_sb = (nx.rel_strand == '+')
                                            ? ((nx.hb.start > 600u) ? (nx.hb.start - 600u) : 0)
                                            : ((nx.hb.start > halo) ? (nx.hb.start - halo) : 0);
                            uint32_t t_eb = (nx.rel_strand == '+')
                                            ? std::min(len_b, nx.hb.end + halo)
                                            : std::min(len_b, nx.hb.end + 600u);
                            boxes.push_back({static_cast<int>(ca), t_sa, t_ea, nx.hb.ctg_id, t_sb, t_eb, nx.rel_strand, true});
                        }
                        continue;
                    }
                }
            }

            uint32_t halo = 28000u;
            uint32_t sa = (mp.ha.start > halo) ? (mp.ha.start - halo) : 0;
            uint32_t ea = std::min(len_a, mp.ha.end + halo);
            uint32_t sb = (mp.hb.start > halo) ? (mp.hb.start - halo) : 0;
            uint32_t eb = std::min(len_b, mp.hb.end + halo);
            boxes.push_back({static_cast<int>(ca), sa, ea, mp.hb.ctg_id, sb, eb, mp.rel_strand, true});
        }
    }
    return boxes;
}

} // namespace avian
