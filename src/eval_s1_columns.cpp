#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

struct AtomEntry {
    uint32_t atom_id;
    int8_t orient;
    uint8_t feat_cat;
    uint8_t orig_inv;
    uint8_t pad;
};
static_assert(sizeof(AtomEntry) == 8, "AtomEntry must be 8 bytes");

enum FeatCat : uint8_t {
    FEAT_NEUTRAL     = 0,
    FEAT_UCE         = 1,
    FEAT_EXON_POS12  = 2,
    FEAT_EXON_WOB3   = 3,
    FEAT_CNEE_MACRO  = 4,
    FEAT_CNEE_MICRO  = 5,
    FEAT_CLADE_NOVEL = 6,
    FEAT_DECOY       = 7
};

struct ContigAtoms {
    std::string name;
    std::vector<AtomEntry> bases;
};

struct SpeciesAtoms {
    std::string name;
    std::unordered_map<std::string, uint32_t> ctg_map;
    std::vector<ContigAtoms> contigs;
};

struct BucketCounts {
    uint64_t true_total = 0;
    uint64_t pred_total = 0;
    uint64_t exact_tp   = 0;
    uint64_t near3_tp   = 0;
};

enum BucketIdx : int {
    B_ALL_GENOME    = 0,
    B_ALL_CONSERVED = 1,
    B_UCE           = 2,
    B_EXON_ALL      = 3,
    B_EXON_POS12    = 4,
    B_EXON_WOB3     = 5,
    B_CNEE_MACRO    = 6,
    B_CNEE_MICRO    = 7,
    B_INVERSION     = 8,
    B_CLADE_NOVEL   = 9,
    B_COUNT         = 10
};

const char* BUCKET_NAMES[B_COUNT] = {
    "all_genome_columns",
    "all_conserved_columns",
    "uce_columns",
    "exon_all_columns",
    "exon_codon_pos12_columns",
    "exon_wobble_pos3_columns",
    "cnee_macro_columns",
    "cnee_micro_gc61_columns",
    "inversion_columns",
    "clade_novel_columns"
};

static inline void add_to_buckets(
    BucketCounts (&bk)[B_COUNT],
    uint8_t cat,
    bool is_inv_pair,
    bool add_true,
    bool add_pred,
    bool is_exact_tp,
    bool is_near3_tp
) {
    auto upd = [&](int idx) {
        if (add_true) ++bk[idx].true_total;
        if (add_pred) ++bk[idx].pred_total;
        if (is_exact_tp) ++bk[idx].exact_tp;
        if (is_near3_tp) ++bk[idx].near3_tp;
    };

    if (cat != FEAT_DECOY) {
        upd(B_ALL_GENOME);
    } else if (add_pred) {
        // Decoy false-positive column pair counts against all_genome precision!
        ++bk[B_ALL_GENOME].pred_total;
        return;
    }

    if (cat >= FEAT_UCE && cat <= FEAT_CLADE_NOVEL) {
        upd(B_ALL_CONSERVED);
    }
    if (cat == FEAT_UCE) upd(B_UCE);
    if (cat == FEAT_EXON_POS12 || cat == FEAT_EXON_WOB3) {
        upd(B_EXON_ALL);
        if (cat == FEAT_EXON_POS12) upd(B_EXON_POS12);
        else upd(B_EXON_WOB3);
    }
    if (cat == FEAT_CNEE_MACRO) upd(B_CNEE_MACRO);
    if (cat == FEAT_CNEE_MICRO) upd(B_CNEE_MICRO);
    if (is_inv_pair && cat >= FEAT_UCE && cat <= FEAT_CNEE_MICRO) upd(B_INVERSION);
    if (cat == FEAT_CLADE_NOVEL) upd(B_CLADE_NOVEL);
}

static inline uint32_t fast_u32(const char*& p) {
    while (*p == ' ' || *p == '\t') ++p;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        ++p;
    }
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <s1_10sp_atoms.bin> <alignment.maf> <out.json>\n", argv[0]);
        return 1;
    }
    FILE* fb = std::fopen(argv[1], "rb");
    if (!fb) { std::perror("fopen atoms"); return 1; }
    char magic[4];
    if (std::fread(magic, 1, 4, fb) != 4 || std::memcmp(magic, "S1AT", 4) != 0) {
        std::fprintf(stderr, "Invalid magic in %s\n", argv[1]);
        return 1;
    }
    uint32_t n_sp = 0, max_atom = 0;
    (void)std::fread(&n_sp, 4, 1, fb);
    (void)std::fread(&max_atom, 4, 1, fb);

    std::vector<SpeciesAtoms> species(n_sp);
    std::unordered_map<std::string, int> sp_map;

    struct SpAtomRef {
        uint8_t sp;
        int8_t orient;
        uint8_t cat;
        uint8_t orig_inv;
        uint16_t ctg;
        uint32_t pos;
    };
    // Flat CSR or compact vector per atom to compute exact ground-truth denominators
    std::vector<uint8_t> atom_deg(max_atom, 0);
    std::vector<uint8_t> atom_cat(max_atom, 0);

    for (uint32_t s = 0; s < n_sp; ++s) {
        uint16_t nl = 0;
        (void)std::fread(&nl, 2, 1, fb);
        species[s].name.resize(nl);
        (void)std::fread(species[s].name.data(), 1, nl, fb);
        sp_map[species[s].name] = static_cast<int>(s);

        uint32_t n_ctgs = 0;
        (void)std::fread(&n_ctgs, 4, 1, fb);
        species[s].contigs.resize(n_ctgs);
        for (uint32_t c = 0; c < n_ctgs; ++c) {
            uint16_t cl = 0;
            (void)std::fread(&cl, 2, 1, fb);
            species[s].contigs[c].name.resize(cl);
            (void)std::fread(species[s].contigs[c].name.data(), 1, cl, fb);
            species[s].ctg_map[species[s].contigs[c].name] = c;

            uint32_t slen = 0;
            (void)std::fread(&slen, 4, 1, fb);
            auto& vec = species[s].contigs[c].bases;
            vec.resize(slen);
            (void)std::fread(vec.data(), sizeof(AtomEntry), slen, fb);
            for (const auto& ae : vec) {
                if (ae.atom_id > 0 && ae.atom_id < max_atom) {
                    ++atom_deg[ae.atom_id];
                    atom_cat[ae.atom_id] = ae.feat_cat;
                }
            }
        }
    }
    std::fclose(fb);

    // Build CSR table of atom occurrences across the 10 species for exact ground-truth pair counting + near-3bp check
    std::vector<uint32_t> offsets(max_atom + 1, 0);
    for (uint32_t a = 1; a < max_atom; ++a) offsets[a + 1] = offsets[a] + atom_deg[a];
    std::vector<SpAtomRef> occs(offsets[max_atom]);
    std::vector<uint32_t> cur_off = offsets;

    for (uint32_t s = 0; s < n_sp; ++s) {
        for (uint32_t c = 0; c < species[s].contigs.size(); ++c) {
            const auto& vec = species[s].contigs[c].bases;
            for (uint32_t p = 0; p < vec.size(); ++p) {
                uint32_t aid = vec[p].atom_id;
                if (aid > 0 && aid < max_atom) {
                    occs[cur_off[aid]++] = SpAtomRef{
                        static_cast<uint8_t>(s), vec[p].orient, vec[p].feat_cat,
                        vec[p].orig_inv, static_cast<uint16_t>(c), p
                    };
                }
            }
        }
    }

    BucketCounts bk[B_COUNT];

    // 1. Count exact ground-truth unordered homologous nucleotide pairs across all 45 species pairs!
    for (uint32_t a = 1; a < max_atom; ++a) {
        uint32_t beg = offsets[a], end = offsets[a + 1];
        if (end - beg < 2) continue;
        uint8_t cat = atom_cat[a];
        for (uint32_t i = beg; i < end; ++i) {
            for (uint32_t j = i + 1; j < end; ++j) {
                if (occs[i].sp == occs[j].sp) continue;
                bool inv_pair = (occs[i].orig_inv != occs[j].orig_inv);
                add_to_buckets(bk, cat, inv_pair, true, false, false, false);
            }
        }
    }

    // 2. Scan MAF alignment columns and evaluate exact + near-3bp base-pair predictions (deduplicated)
    std::vector<uint64_t> pred_keys;
    pred_keys.reserve(36000000);

    struct MafRow {
        int sp;
        uint32_t ctg;
        uint32_t f_start;
        uint32_t f_end;
        bool minus;
        std::string text;
    };

    FILE* fm = std::fopen(argv[2], "rb");
    if (!fm) { std::perror("fopen maf"); return 1; }
    std::vector<char> rbuf(4 * 1024 * 1024);
    size_t rpos = 0, rend = 0;
    auto next_line = [&](std::string& ln) -> bool {
        ln.clear();
        bool any = false;
        while (true) {
            if (rpos >= rend) {
                rend = std::fread(rbuf.data(), 1, rbuf.size(), fm);
                rpos = 0;
                if (rend == 0) return any;
            }
            any = true;
            const char* p = rbuf.data() + rpos;
            size_t rem = rend - rpos;
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', rem));
            if (nl) {
                size_t ch = static_cast<size_t>(nl - p);
                ln.append(p, ch);
                rpos += ch + 1;
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                return true;
            } else {
                ln.append(p, rem);
                rpos = rend;
            }
        }
    };

    std::vector<MafRow> block;
    std::string line;
    auto flush_block = [&]() {
        if (block.size() < 2) { block.clear(); return; }
        size_t ncols = block[0].text.size();
        size_t R = block.size();
        std::vector<int32_t> cur_p(R);
        std::vector<int32_t> step_p(R);
        for (size_t r = 0; r < R; ++r) {
            cur_p[r] = block[r].minus ? (static_cast<int32_t>(block[r].f_end) - 1) : static_cast<int32_t>(block[r].f_start);
            step_p[r] = block[r].minus ? -1 : 1;
        }
        struct ActiveBase {
            uint8_t sp;
            uint8_t minus;
            uint16_t ctg;
            uint32_t pos;
        };
        std::vector<ActiveBase> col_bases;
        col_bases.reserve(R);

        for (size_t c = 0; c < ncols; ++c) {
            col_bases.clear();
            for (size_t r = 0; r < R; ++r) {
                if (c < block[r].text.size() && block[r].text[c] != '-') {
                    uint32_t p = static_cast<uint32_t>(cur_p[r]);
                    cur_p[r] += step_p[r];
                    if (p < species[block[r].sp].contigs[block[r].ctg].bases.size()) {
                        col_bases.push_back(ActiveBase{
                            static_cast<uint8_t>(block[r].sp),
                            static_cast<uint8_t>(block[r].minus ? 1 : 0),
                            static_cast<uint16_t>(block[r].ctg),
                            p
                        });
                    }
                }
            }
            for (size_t i = 0; i < col_bases.size(); ++i) {
                for (size_t j = i + 1; j < col_bases.size(); ++j) {
                    ActiveBase a = col_bases[i], b = col_bases[j];
                    if (a.sp == b.sp) continue;
                    if (a.sp > b.sp) std::swap(a, b);
                    uint64_t rel_m = (a.minus != b.minus) ? 1ULL : 0ULL;
                    // Pack unique pair key: spA(4) | spB(4) | ctgA(6) | ctgB(6) | rel_m(1) | posA(21) | posB(21) = 63 bits!
                    uint64_t key = (static_cast<uint64_t>(a.sp) << 59)
                                 | (static_cast<uint64_t>(b.sp) << 55)
                                 | (static_cast<uint64_t>(a.ctg & 0x3Fu) << 49)
                                 | (static_cast<uint64_t>(b.ctg & 0x3Fu) << 43)
                                 | (rel_m << 42)
                                 | (static_cast<uint64_t>(a.pos & 0x1FFFFFu) << 21)
                                 | static_cast<uint64_t>(b.pos & 0x1FFFFFu);
                    pred_keys.push_back(key);
                }
            }
        }
        block.clear();
    };

    while (next_line(line)) {
        if (line.empty() || (line[0] == 'a' && (line.size() == 1 || line[1] == ' ' || line[1] == '\t'))) {
            flush_block();
        } else if (line[0] == 's' && line.size() > 2 && (line[1] == ' ' || line[1] == '\t')) {
            const char* p = line.c_str() + 1;
            while (*p == ' ' || *p == '\t') ++p;
            const char* sb = p;
            while (*p && *p != ' ' && *p != '\t') ++p;
            std::string_view sv(sb, static_cast<size_t>(p - sb));
            size_t dot = sv.find('.');
            if (dot == std::string_view::npos) continue;
            std::string sp_nm(sv.substr(0, dot));
            auto it = sp_map.find(sp_nm);
            if (it == sp_map.end()) continue;
            std::string ctg_nm(sv.substr(dot + 1));
            auto cit = species[it->second].ctg_map.find(ctg_nm);
            if (cit == species[it->second].ctg_map.end()) continue;

            uint32_t st = fast_u32(p);
            uint32_t sz = fast_u32(p);
            while (*p == ' ' || *p == '\t') ++p;
            char strand = *p;
            if (*p) ++p;
            uint32_t src_sz = fast_u32(p);
            while (*p == ' ' || *p == '\t') ++p;
            if (sz == 0) continue;
            bool minus = (strand == '-');
            uint32_t fs = minus ? (src_sz - st - sz) : st;
            block.push_back(MafRow{it->second, cit->second, fs, fs + sz, minus, std::string(p)});
        }
    }
    flush_block();
    std::fclose(fm);

    std::sort(pred_keys.begin(), pred_keys.end());
    pred_keys.erase(std::unique(pred_keys.begin(), pred_keys.end()), pred_keys.end());

    for (uint64_t key : pred_keys) {
        uint32_t spA  = static_cast<uint32_t>((key >> 59) & 0xFu);
        uint32_t spB  = static_cast<uint32_t>((key >> 55) & 0xFu);
        uint32_t ctgA = static_cast<uint32_t>((key >> 49) & 0x3Fu);
        uint32_t ctgB = static_cast<uint32_t>((key >> 43) & 0x3Fu);
        bool rel_m    = ((key >> 42) & 1ULL) != 0;
        uint32_t posA = static_cast<uint32_t>((key >> 21) & 0x1FFFFFu);
        uint32_t posB = static_cast<uint32_t>(key & 0x1FFFFFu);

        const AtomEntry& aeA = species[spA].contigs[ctgA].bases[posA];
        const AtomEntry& aeB = species[spB].contigs[ctgB].bases[posB];

        bool exact_tp = (aeA.atom_id != 0)
                     && (aeA.atom_id == aeB.atom_id)
                     && ((aeA.orient == aeB.orient) == (!rel_m));

        bool near3_tp = exact_tp;
        if (!near3_tp && aeA.atom_id != 0) {
            uint32_t beg = offsets[aeA.atom_id], end = offsets[aeA.atom_id + 1];
            for (uint32_t k = beg; k < end; ++k) {
                if (occs[k].sp == spB && occs[k].ctg == ctgB && ((aeA.orient == occs[k].orient) == (!rel_m))) {
                    uint32_t d = (occs[k].pos > posB) ? (occs[k].pos - posB) : (posB - occs[k].pos);
                    if (d <= 3u) { near3_tp = true; break; }
                }
            }
        }

        uint8_t cat = (aeA.feat_cat == FEAT_DECOY || aeB.feat_cat == FEAT_DECOY) ? static_cast<uint8_t>(FEAT_DECOY) : aeA.feat_cat;
        if (!exact_tp && cat == FEAT_NEUTRAL && aeB.feat_cat != FEAT_NEUTRAL) {
            cat = aeB.feat_cat;
        }
        bool inv_pair = (aeA.orig_inv != aeB.orig_inv);
        add_to_buckets(bk, cat, inv_pair, false, true, exact_tp, near3_tp);
    }

    auto pct = [](uint64_t num, uint64_t den) -> double {
        return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };

    std::ofstream ofs(argv[3]);
    ofs.setf(std::ios::fixed);
    ofs.precision(4);
    ofs << "{\n";
    for (int b = 0; b < B_COUNT; ++b) {
        double p = pct(bk[b].exact_tp, bk[b].pred_total);
        double r = pct(bk[b].exact_tp, bk[b].true_total);
        double f1 = (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
        double p3 = pct(bk[b].near3_tp, bk[b].pred_total);
        ofs << "  \"" << BUCKET_NAMES[b] << "\": {\n"
            << "    \"true_homologous_pairs\": " << bk[b].true_total << ",\n"
            << "    \"predicted_pairs\": " << bk[b].pred_total << ",\n"
            << "    \"exact_tp_pairs\": " << bk[b].exact_tp << ",\n"
            << "    \"exact_precision_pct\": " << p << ",\n"
            << "    \"exact_recall_pct\": " << r << ",\n"
            << "    \"exact_f1_pct\": " << f1 << ",\n"
            << "    \"within_3bp_precision_pct\": " << p3 << "\n"
            << "  }" << (b + 1 < B_COUNT ? "," : "") << "\n";
    }
    ofs << "}\n";
    return 0;
}
