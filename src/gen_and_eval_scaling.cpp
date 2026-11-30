#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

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

struct ContigData {
    std::string name;
    std::string seq;
    std::vector<AtomEntry> atoms;
};

struct SpeciesData {
    std::string name;
    std::string clade;
    bool is_draft = false;
    std::unordered_map<std::string, uint32_t> ctg_map;
    std::vector<ContigData> contigs;
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    uint32_t randint(uint32_t lo, uint32_t hi_incl) {
        return lo + static_cast<uint32_t>(next() % (hi_incl - lo + 1u));
    }
};

static char transition_base(char b) {
    switch (b) {
        case 'A': return 'G';
        case 'G': return 'A';
        case 'C': return 'T';
        case 'T': return 'C';
        default:  return 'A';
    }
}

static char transversion_base(char b, uint64_t rbit) {
    if (b == 'A' || b == 'G') return (rbit & 1ULL) ? 'C' : 'T';
    return (rbit & 1ULL) ? 'A' : 'G';
}

static void load_fasta_into_species(const std::string& fa_path, SpeciesData& sp) {
    std::ifstream in(fa_path);
    if (!in) throw std::runtime_error("Cannot open FASTA: " + fa_path);
    std::string line, cur_nm, cur_seq;
    auto flush = [&]() {
        if (!cur_nm.empty()) {
            auto it = sp.ctg_map.find(cur_nm);
            if (it != sp.ctg_map.end()) {
                sp.contigs[it->second].seq = std::move(cur_seq);
            }
            cur_seq.clear();
        }
    };
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            size_t sp_pos = line.find_first_of(" \t", 1);
            cur_nm = (sp_pos == std::string::npos) ? line.substr(1) : line.substr(1, sp_pos - 1);
        } else {
            cur_seq += line;
        }
    }
    flush();
}

static void write_fasta(const std::string& fa_path, const SpeciesData& sp) {
    std::ofstream out(fa_path, std::ios::binary);
    std::string buf;
    buf.reserve(1 << 20);
    for (const auto& c : sp.contigs) {
        buf += '>';
        buf += c.name;
        buf += '\n';
        for (size_t i = 0; i < c.seq.size(); i += 80) {
            size_t chunk = std::min<size_t>(80, c.seq.size() - i);
            buf.append(c.seq.data() + i, chunk);
            buf += '\n';
        }
    }
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
}

static int run_generate(const std::string& s1_dir, const std::string& s1_atoms_bin, const std::string& out_dir) {
    FILE* fb = std::fopen(s1_atoms_bin.c_str(), "rb");
    if (!fb) { std::perror("fopen s1_atoms"); return 1; }
    char magic[4];
    if (std::fread(magic, 1, 4, fb) != 4 || std::memcmp(magic, "S1AT", 4) != 0) {
        std::fprintf(stderr, "Invalid S1AT magic\n");
        return 1;
    }
    uint32_t base_n_sp = 0, max_atom = 0;
    (void)std::fread(&base_n_sp, 4, 1, fb);
    (void)std::fread(&max_atom, 4, 1, fb);

    std::vector<SpeciesData> base_sp(base_n_sp);
    const char* BASE_CLADES[10] = {"G", "G", "P", "P", "N1", "N1", "N1", "N2", "N2", "N3"};
    const bool  BASE_DRAFT[10]  = {false, false, false, false, false, false, true, false, false, false};

    for (uint32_t s = 0; s < base_n_sp; ++s) {
        uint16_t nl = 0;
        (void)std::fread(&nl, 2, 1, fb);
        base_sp[s].name.resize(nl);
        (void)std::fread(base_sp[s].name.data(), 1, nl, fb);
        base_sp[s].clade = (s < 10) ? BASE_CLADES[s] : "N1";
        base_sp[s].is_draft = (s < 10) ? BASE_DRAFT[s] : false;

        uint32_t n_ctgs = 0;
        (void)std::fread(&n_ctgs, 4, 1, fb);
        base_sp[s].contigs.resize(n_ctgs);
        for (uint32_t c = 0; c < n_ctgs; ++c) {
            uint16_t cl = 0;
            (void)std::fread(&cl, 2, 1, fb);
            base_sp[s].contigs[c].name.resize(cl);
            (void)std::fread(base_sp[s].contigs[c].name.data(), 1, cl, fb);
            base_sp[s].ctg_map[base_sp[s].contigs[c].name] = c;

            uint32_t slen = 0;
            (void)std::fread(&slen, 4, 1, fb);
            base_sp[s].contigs[c].atoms.resize(slen);
            (void)std::fread(base_sp[s].contigs[c].atoms.data(), sizeof(AtomEntry), slen, fb);
        }
        load_fasta_into_species(s1_dir + "/genomes/" + base_sp[s].name + ".fa", base_sp[s]);
    }
    std::fclose(fb);

    constexpr size_t TOTAL_N = 160;
    std::vector<SpeciesData> all_sp(TOTAL_N);
    for (size_t s = 0; s < 10; ++s) all_sp[s] = base_sp[s];

    // Interleaved B10K-realistic order schedule (~50% Passeriformes, ~18% Falconiformes, ~12% Strisores, ~10% Paleognathae, ~10% Galloanserae)
    const int TPL_CYCLE[20] = {
        4, 5, 6, 7, 9,   // N1a, N1b, N1c_draft, N2a, N3a
        4, 8, 2, 1, 5,   // N1a, N2b, P1, G2_duck, N1b
        6, 4, 7, 9, 3,   // N1c_draft, N1a, N2a, N3a, P2
        5, 8, 0, 4, 6    // N1b, N2b, G1_congener, N1a, N1c_draft
    };

    fs::create_directories(out_dir + "/genomes");
    for (size_t s = 0; s < 10; ++s) {
        write_fasta(out_dir + "/genomes/" + all_sp[s].name + ".fa", all_sp[s]);
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 10; s < TOTAL_N; ++s) {
        SplitMix64 rng(20261130ULL + s * 104729ULL);
        int tpl_idx = TPL_CYCLE[(s - 10) % 20];
        const SpeciesData& tpl = base_sp[static_cast<size_t>(tpl_idx)];

        SpeciesData cur;
        bool make_draft = tpl.is_draft || ((s % 3) == 1);
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "%s_sp%03zu%s",
                      tpl.clade.c_str(), s, make_draft ? "_draft" : "");
        cur.name = name_buf;
        cur.clade = tpl.clade;
        cur.is_draft = make_draft;

        // Branch length in [0.014, 0.062] -> genuine sequence + indel diversity across all 160 species!
        double branch = 0.014 + 0.048 * rng.uniform();
        uint32_t local_ins_atom = max_atom + static_cast<uint32_t>(s) * 200000u;

        std::vector<ContigData> evolved_ctgs;
        for (const auto& tc : tpl.contigs) {
            ContigData ec;
            ec.name = tc.name;
            ec.seq.reserve(tc.seq.size() + 4096);
            ec.atoms.reserve(tc.atoms.size() + 4096);

            const size_t n = tc.seq.size();
            size_t i = 0;
            while (i < n) {
                const AtomEntry ae = tc.atoms[i];
                uint8_t cat = ae.feat_cat;
                double r_mult = 1.0;
                double indel_r = 0.052;
                double ts_prob = 0.74;

                if (cat == FEAT_UCE) {
                    r_mult = 0.035; indel_r = 0.0;
                } else if (cat == FEAT_EXON_POS12) {
                    r_mult = 0.055; indel_r = 0.0;
                } else if (cat == FEAT_EXON_WOB3) {
                    r_mult = 0.88; indel_r = 0.0; ts_prob = 0.84;
                } else if (cat == FEAT_CNEE_MACRO || cat == FEAT_CNEE_MICRO) {
                    r_mult = 0.15; indel_r = 0.006;
                }

                double base_p = 1.0 - std::exp(-branch * r_mult);

                // Neutral / CNEE deletion
                if (indel_r > 0.0 && i + 12 < n && rng.uniform() < base_p * indel_r) {
                    uint32_t dlen = (cat == FEAT_CNEE_MACRO || cat == FEAT_CNEE_MICRO) ? 1u : rng.randint(1u, 6u);
                    bool safe_del = true;
                    for (uint32_t k = 0; k < dlen && i + k < n; ++k) {
                        uint8_t ck = tc.atoms[i + k].feat_cat;
                        if (ck == FEAT_UCE || ck == FEAT_EXON_POS12 || ck == FEAT_EXON_WOB3) { safe_del = false; break; }
                    }
                    if (safe_del) {
                        i += dlen;
                        continue;
                    }
                }

                // Neutral / CNEE lineage-specific insertion
                if (indel_r > 0.0 && rng.uniform() < base_p * indel_r) {
                    uint32_t ilen = (cat == FEAT_CNEE_MACRO || cat == FEAT_CNEE_MICRO) ? 1u : rng.randint(1u, 6u);
                    uint8_t ins_cat = (cat == FEAT_DECOY) ? FEAT_DECOY : FEAT_NEUTRAL;
                    for (uint32_t k = 0; k < ilen; ++k) {
                        char ib = "ACGT"[rng.next() & 3ULL];
                        ec.seq.push_back(ib);
                        ec.atoms.push_back(AtomEntry{local_ins_atom++, ae.orient, ins_cat, ae.orig_inv, 0});
                    }
                }

                char b = static_cast<char>(std::toupper(static_cast<unsigned char>(tc.seq[i])));
                double loc_p = base_p;
                if (cat == FEAT_NEUTRAL && i + 1 < n && b == 'C' &&
                    std::toupper(static_cast<unsigned char>(tc.seq[i + 1])) == 'G') {
                    loc_p = std::min(0.80, loc_p * 1.7);
                }
                if ((b == 'A' || b == 'C' || b == 'G' || b == 'T') && rng.uniform() < loc_p) {
                    b = (rng.uniform() < ts_prob) ? transition_base(b) : transversion_base(b, rng.next());
                }
                ec.seq.push_back(b);
                ec.atoms.push_back(ae);
                ++i;
            }

            // Optional realistic draft fragmentation into 25-48 kb scaffolds at neutral sites
            if (make_draft && !tpl.is_draft && ec.seq.size() > 55000) {
                size_t pos = 0;
                int frag_id = 0;
                while (pos < ec.seq.size()) {
                    size_t target = pos + rng.randint(25000u, 46000u);
                    if (target + 8000 >= ec.seq.size()) target = ec.seq.size();
                    else {
                        while (target < ec.seq.size() && ec.atoms[target].feat_cat != FEAT_NEUTRAL) ++target;
                    }
                    ContigData sub;
                    sub.name = ec.name + "_scaf" + std::to_string(frag_id++);
                    sub.seq = ec.seq.substr(pos, target - pos);
                    sub.atoms.assign(ec.atoms.begin() + static_cast<std::ptrdiff_t>(pos),
                                     ec.atoms.begin() + static_cast<std::ptrdiff_t>(target));
                    evolved_ctgs.push_back(std::move(sub));
                    // Simulate 80-250 bp assembly scaffold gap drop in neutral sequence
                    size_t drop = (target < ec.seq.size()) ? std::min<size_t>(rng.randint(80u, 220u), ec.seq.size() - target) : 0;
                    bool can_drop = true;
                    for (size_t d = 0; d < drop; ++d) {
                        if (ec.atoms[target + d].feat_cat != FEAT_NEUTRAL) { can_drop = false; break; }
                    }
                    pos = target + (can_drop ? drop : 0);
                }
            } else {
                evolved_ctgs.push_back(std::move(ec));
            }
        }

        cur.contigs = std::move(evolved_ctgs);
        write_fasta(out_dir + "/genomes/" + cur.name + ".fa", cur);
        all_sp[s] = std::move(cur);
    }

    // Save species_list.tsv
    {
        std::ofstream mf(out_dir + "/species_list.tsv");
        for (size_t s = 0; s < TOTAL_N; ++s) {
            mf << all_sp[s].name << "\t"
               << out_dir << "/genomes/" << all_sp[s].name << ".fa\t"
               << all_sp[s].clade << "\t"
               << (all_sp[s].is_draft ? 1 : 0) << "\n";
        }
    }

    // Save compact reference-centric atom oracle `sim160_atoms.bin`
    FILE* fo = std::fopen((out_dir + "/sim160_atoms.bin").c_str(), "wb");
    if (!fo) { std::perror("fopen sim160_atoms"); return 1; }
    const char omagic[4] = {'S', '1', '6', '0'};
    std::fwrite(omagic, 1, 4, fo);
    uint32_t tot_n32 = static_cast<uint32_t>(TOTAL_N);
    std::fwrite(&tot_n32, 4, 1, fo);
    std::fwrite(&max_atom, 4, 1, fo);
    for (size_t s = 0; s < TOTAL_N; ++s) {
        uint16_t nl = static_cast<uint16_t>(all_sp[s].name.size());
        std::fwrite(&nl, 2, 1, fo);
        std::fwrite(all_sp[s].name.data(), 1, nl, fo);
        uint32_t nc = static_cast<uint32_t>(all_sp[s].contigs.size());
        std::fwrite(&nc, 4, 1, fo);
        for (uint32_t c = 0; c < nc; ++c) {
            const auto& ctg = all_sp[s].contigs[c];
            uint16_t cl = static_cast<uint16_t>(ctg.name.size());
            std::fwrite(&cl, 2, 1, fo);
            std::fwrite(ctg.name.data(), 1, cl, fo);
            uint32_t sl = static_cast<uint32_t>(ctg.atoms.size());
            std::fwrite(&sl, 4, 1, fo);
            std::fwrite(ctg.atoms.data(), sizeof(AtomEntry), sl, fo);
        }
    }
    std::fclose(fo);
    std::printf("[gen_and_eval_scaling] Generated %zu species + sim160_atoms.bin in %s\n", TOTAL_N, out_dir.c_str());
    return 0;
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

static int run_eval_ref(const std::string& atoms_bin, uint32_t n_active, const std::string& maf_path, const std::string& out_json) {
    FILE* fb = std::fopen(atoms_bin.c_str(), "rb");
    if (!fb) { std::perror("fopen sim160_atoms"); return 1; }
    char magic[4];
    if (std::fread(magic, 1, 4, fb) != 4 || std::memcmp(magic, "S160", 4) != 0) {
        std::fprintf(stderr, "Invalid S160 magic\n");
        return 1;
    }
    uint32_t tot_n = 0, max_atom = 0;
    (void)std::fread(&tot_n, 4, 1, fb);
    (void)std::fread(&max_atom, 4, 1, fb);
    n_active = std::min(n_active, tot_n);

    std::vector<SpeciesData> sp(n_active);
    std::unordered_map<std::string, uint32_t> sp_map;
    for (uint32_t s = 0; s < n_active; ++s) {
        uint16_t nl = 0;
        (void)std::fread(&nl, 2, 1, fb);
        sp[s].name.resize(nl);
        (void)std::fread(sp[s].name.data(), 1, nl, fb);
        sp_map[sp[s].name] = s;
        uint32_t nc = 0;
        (void)std::fread(&nc, 4, 1, fb);
        sp[s].contigs.resize(nc);
        for (uint32_t c = 0; c < nc; ++c) {
            uint16_t cl = 0;
            (void)std::fread(&cl, 2, 1, fb);
            sp[s].contigs[c].name.resize(cl);
            (void)std::fread(sp[s].contigs[c].name.data(), 1, cl, fb);
            sp[s].ctg_map[sp[s].contigs[c].name] = c;
            uint32_t sl = 0;
            (void)std::fread(&sl, 4, 1, fb);
            sp[s].contigs[c].atoms.resize(sl);
            (void)std::fread(sp[s].contigs[c].atoms.data(), sizeof(AtomEntry), sl, fb);
        }
    }
    std::fclose(fb);

    // Index single-copy reference (sp=0) atoms -> (ctg0, pos0, orient0, cat0, orig_inv0)
    struct RefLoc {
        int32_t pos = -1;
        uint16_t ctg = 0;
        int8_t orient = 0;
        uint8_t cat = 0;
        uint8_t orig_inv = 0;
    };
    std::vector<RefLoc> ref_of_atom(max_atom + 1);
    for (uint32_t c = 0; c < sp[0].contigs.size(); ++c) {
        const auto& vec = sp[0].contigs[c].atoms;
        for (uint32_t p = 0; p < vec.size(); ++p) {
            uint32_t aid = vec[p].atom_id;
            if (aid > 0 && aid <= max_atom) {
                ref_of_atom[aid] = RefLoc{static_cast<int32_t>(p), static_cast<uint16_t>(c),
                                          vec[p].orient, vec[p].feat_cat, vec[p].orig_inv};
            }
        }
    }

    struct Bk { uint64_t t = 0, p = 0, tp = 0, tp3 = 0; };
    Bk all_g, all_c, uce_b, exon_b, cnee_b, inv_b;
    uint64_t decoy_pred_pairs = 0;

    auto add_obs = [&](uint8_t cat, bool inv_p, bool is_t, bool is_p, bool tp, bool tp3) {
        auto u = [&](Bk& b) {
            if (is_t) ++b.t;
            if (is_p) ++b.p;
            if (tp)   ++b.tp;
            if (tp3)  ++b.tp3;
        };
        if (cat == FEAT_DECOY) {
            if (is_p) { ++all_g.p; ++decoy_pred_pairs; }
            return;
        }
        u(all_g);
        if (cat >= FEAT_UCE && cat <= FEAT_CNEE_MICRO) u(all_c);
        if (cat == FEAT_UCE) u(uce_b);
        if (cat == FEAT_EXON_POS12 || cat == FEAT_EXON_WOB3) u(exon_b);
        if (cat == FEAT_CNEE_MACRO || cat == FEAT_CNEE_MICRO) u(cnee_b);
        if (inv_p && cat >= FEAT_UCE && cat <= FEAT_CNEE_MICRO) u(inv_b);
    };

    // Ground-truth (sp=0, sp=s) homologous base pairs across s = 1 .. n_active - 1
    for (uint32_t s = 1; s < n_active; ++s) {
        for (const auto& ctg : sp[s].contigs) {
            for (const auto& ae : ctg.atoms) {
                if (ae.atom_id > 0 && ae.atom_id <= max_atom && ref_of_atom[ae.atom_id].pos >= 0) {
                    const auto& rl = ref_of_atom[ae.atom_id];
                    bool inv_p = (rl.orig_inv != ae.orig_inv);
                    add_obs(rl.cat, inv_p, true, false, false, false);
                }
            }
        }
    }

    // Stream MAF and collect deduplicated (sp=0, sp=s) predicted base pairs
    // Pack into 128-bit or two 64-bit keys: { (sp_s << 32) | (ctg0 << 24) | (ctgS << 8) | rel_m, (pos0 << 32) | posS }
    struct PairKey {
        uint64_t hi, lo;
        bool operator<(const PairKey& o) const { return (hi != o.hi) ? (hi < o.hi) : (lo < o.lo); }
        bool operator==(const PairKey& o) const { return hi == o.hi && lo == o.lo; }
    };
    std::vector<PairKey> preds;
    preds.reserve(static_cast<size_t>(n_active) * 950000ULL);

    struct MRow { uint32_t sp, ctg, fs, fe; bool minus; std::string txt; };
    std::vector<MRow> block;

    FILE* fm = std::fopen(maf_path.c_str(), "rb");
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

    auto flush_blk = [&]() {
        if (block.size() < 2) { block.clear(); return; }
        int ref_r = -1;
        for (size_t r = 0; r < block.size(); ++r) {
            if (block[r].sp == 0) { ref_r = static_cast<int>(r); break; }
        }
        if (ref_r < 0) { block.clear(); return; }
        size_t R = block.size();
        size_t ncols = block[static_cast<size_t>(ref_r)].txt.size();
        std::vector<int32_t> cur_p(R), step_p(R);
        for (size_t r = 0; r < R; ++r) {
            cur_p[r] = block[r].minus ? (static_cast<int32_t>(block[r].fe) - 1) : static_cast<int32_t>(block[r].fs);
            step_p[r] = block[r].minus ? -1 : 1;
        }
        for (size_t c = 0; c < ncols; ++c) {
            int32_t p0 = -1;
            if (block[ref_r].txt[c] != '-') {
                p0 = cur_p[ref_r];
                cur_p[ref_r] += step_p[ref_r];
            }
            for (size_t r = 0; r < R; ++r) {
                if (static_cast<int>(r) == ref_r) continue;
                if (c < block[r].txt.size() && block[r].txt[c] != '-') {
                    int32_t ps = cur_p[r];
                    cur_p[r] += step_p[r];
                    if (p0 >= 0 && block[r].sp > 0 &&
                        static_cast<uint32_t>(p0) < sp[0].contigs[block[ref_r].ctg].atoms.size() &&
                        static_cast<uint32_t>(ps) < sp[block[r].sp].contigs[block[r].ctg].atoms.size()) {
                        uint64_t rm = (block[ref_r].minus != block[r].minus) ? 1ULL : 0ULL;
                        uint64_t hi = (static_cast<uint64_t>(block[r].sp) << 32) |
                                      (static_cast<uint64_t>(block[ref_r].ctg) << 20) |
                                      (static_cast<uint64_t>(block[r].ctg) << 4) | rm;
                        uint64_t lo = (static_cast<uint64_t>(static_cast<uint32_t>(p0)) << 32) |
                                      static_cast<uint64_t>(static_cast<uint32_t>(ps));
                        preds.push_back(PairKey{hi, lo});
                    }
                }
            }
        }
        block.clear();
    };

    std::string line;
    while (next_line(line)) {
        if (line.empty() || (line[0] == 'a' && (line.size() == 1 || line[1] == ' ' || line[1] == '\t'))) {
            flush_blk();
        } else if (line[0] == 's' && line.size() > 2 && (line[1] == ' ' || line[1] == '\t')) {
            const char* p = line.c_str() + 1;
            while (*p == ' ' || *p == '\t') ++p;
            const char* sb = p;
            while (*p && *p != ' ' && *p != '\t') ++p;
            std::string_view sv(sb, static_cast<size_t>(p - sb));
            size_t dot = sv.find('.');
            if (dot == std::string_view::npos) continue;
            auto it = sp_map.find(std::string(sv.substr(0, dot)));
            if (it == sp_map.end()) continue;
            auto cit = sp[it->second].ctg_map.find(std::string(sv.substr(dot + 1)));
            if (cit == sp[it->second].ctg_map.end()) continue;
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
            block.push_back(MRow{it->second, cit->second, fs, fs + sz, minus, std::string(p)});
        }
    }
    flush_blk();
    std::fclose(fm);

    std::sort(preds.begin(), preds.end());
    preds.erase(std::unique(preds.begin(), preds.end()), preds.end());

    for (const auto& pk : preds) {
        uint32_t s_id = static_cast<uint32_t>(pk.hi >> 32);
        uint32_t c0   = static_cast<uint32_t>((pk.hi >> 20) & 0xFFFu);
        uint32_t cs   = static_cast<uint32_t>((pk.hi >> 4)  & 0xFFFFu);
        bool rel_m    = (pk.hi & 1ULL) != 0;
        uint32_t p0   = static_cast<uint32_t>(pk.lo >> 32);
        uint32_t ps   = static_cast<uint32_t>(pk.lo & 0xFFFFFFFFULL);

        const AtomEntry& a0 = sp[0].contigs[c0].atoms[p0];
        const AtomEntry& as = sp[s_id].contigs[cs].atoms[ps];

        bool tp = (a0.atom_id > 0 && a0.atom_id <= max_atom) &&
                  (a0.atom_id == as.atom_id) &&
                  ((a0.orient == as.orient) == (!rel_m));
        bool tp3 = tp;
        if (!tp3 && as.atom_id > 0 && as.atom_id <= max_atom && ref_of_atom[as.atom_id].pos >= 0) {
            const auto& rl = ref_of_atom[as.atom_id];
            if (rl.ctg == c0 && ((rl.orient == as.orient) == (!rel_m))) {
                uint32_t d = (static_cast<uint32_t>(rl.pos) > p0)
                    ? (static_cast<uint32_t>(rl.pos) - p0)
                    : (p0 - static_cast<uint32_t>(rl.pos));
                if (d <= 3u) tp3 = true;
            }
        }
        uint8_t cat = (a0.feat_cat == FEAT_DECOY || as.feat_cat == FEAT_DECOY) ? FEAT_DECOY : a0.feat_cat;
        if (!tp && cat == FEAT_NEUTRAL && as.feat_cat != FEAT_NEUTRAL && as.feat_cat <= FEAT_CNEE_MICRO) {
            cat = as.feat_cat;
        }
        bool inv_p = (a0.orig_inv != as.orig_inv);
        add_obs(cat, inv_p, false, true, tp, tp3);
    }

    auto emit = [](std::ofstream& o, const char* nm, const Bk& b, bool comma) {
        double p = b.p ? (100.0 * static_cast<double>(b.tp) / static_cast<double>(b.p)) : 0.0;
        double r = b.t ? (100.0 * static_cast<double>(b.tp) / static_cast<double>(b.t)) : 0.0;
        double f1 = (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
        double p3 = b.p ? (100.0 * static_cast<double>(b.tp3) / static_cast<double>(b.p)) : 0.0;
        o << "  \"" << nm << "\": {\"true_pairs\": " << b.t
          << ", \"pred_pairs\": " << b.p
          << ", \"exact_tp\": " << b.tp
          << ", \"precision_pct\": " << p
          << ", \"recall_pct\": " << r
          << ", \"f1_pct\": " << f1
          << ", \"within_3bp_prec_pct\": " << p3 << "}" << (comma ? "," : "") << "\n";
    };

    std::ofstream ofs(out_json);
    ofs.setf(std::ios::fixed);
    ofs.precision(4);
    double decoy_fdr = all_g.p ? (100.0 * static_cast<double>(decoy_pred_pairs) / static_cast<double>(all_g.p)) : 0.0;
    ofs << "{\n"
        << "  \"num_species_evaluated\": " << n_active << ",\n"
        << "  \"decoy_fdr_pct\": " << decoy_fdr << ",\n";
    emit(ofs, "ref_vs_all_genome_columns", all_g, true);
    emit(ofs, "ref_vs_all_conserved_columns", all_c, true);
    emit(ofs, "ref_vs_all_uce_columns", uce_b, true);
    emit(ofs, "ref_vs_all_exon_columns", exon_b, true);
    emit(ofs, "ref_vs_all_cnee_columns", cnee_b, true);
    emit(ofs, "ref_vs_all_inversion_columns", inv_b, false);
    ofs << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) return 1;
        std::string mode = argv[1];
        if (mode == "gen" && argc >= 5) {
            return run_generate(argv[2], argv[3], argv[4]);
        }
        if (mode == "eval_ref" && argc >= 6) {
            return run_eval_ref(argv[2], static_cast<uint32_t>(std::stoul(argv[3])), argv[4], argv[5]);
        }
        std::fprintf(stderr, "Usage:\n  %s gen <s1_dir> <s1_10sp_atoms.bin> <out_dir>\n  %s eval_ref <sim160_atoms.bin> <N> <maf> <out.json>\n", argv[0], argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 2;
    }
}
