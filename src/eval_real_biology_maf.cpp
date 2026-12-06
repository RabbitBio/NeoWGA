#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct ExonAnnot {
    uint32_t start;
    uint32_t end;
    uint32_t gene_id;
    uint8_t is_minus;
    uint8_t frame5;
    uint8_t is_single_copy;
    uint32_t locus_lo;
    uint32_t locus_hi;
};

struct CneInterval {
    uint32_t start;
    uint32_t end;
    uint32_t score;
};

struct RepeatInterval {
    uint32_t start;
    uint32_t end;
    uint8_t rtype; // 1 = interspersed TE (LINE/CR1/LTR/SINE/DNA), 2 = simple/low_complexity
};

struct SpeciesAnnot {
    std::string name;
    std::unordered_map<std::string, uint32_t> ctg_to_id;
    std::vector<std::string> id_to_ctg;
    std::vector<std::vector<ExonAnnot>> ctg_exons;
    // gene_id -> canonical single-copy locus `(ctg_id, locus_lo, locus_hi, is_minus, cds_bp)`
    struct GeneLocus {
        uint32_t gene_id = 0;
        uint32_t ctg_id = 0xFFFFFFFFu;
        uint32_t lo = 0;
        uint32_t hi = 0;
        uint8_t is_minus = 0;
        uint8_t is_sc = 0;
        uint32_t cds_bp = 0;
    };
    std::unordered_map<uint32_t, GeneLocus> sc_genes;
    // Multi-copy / co-ortholog gene copies keyed by `(gene_id, ctg_id, locus_lo)`
    std::vector<GeneLocus> multi_copy_loci;
    std::unordered_set<uint32_t> any_homolog_gids;

    uint32_t get_or_add_ctg(const std::string& cnm) {
        auto it = ctg_to_id.find(cnm);
        if (it != ctg_to_id.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(id_to_ctg.size());
        ctg_to_id.emplace(cnm, id);
        id_to_ctg.push_back(cnm);
        ctg_exons.emplace_back();
        return id;
    }
};

static inline const ExonAnnot* find_exon(const std::vector<ExonAnnot>& vec, uint32_t pos) {
    if (vec.empty()) return nullptr;
    auto it = std::upper_bound(
        vec.begin(), vec.end(), pos,
        [](uint32_t p, const ExonAnnot& e) { return p < e.start; }
    );
    if (it == vec.begin()) return nullptr;
    --it;
    if (pos >= it->start && pos < it->end) return &(*it);
    return nullptr;
}

static inline bool in_sorted_ivs(const std::vector<std::pair<uint32_t, uint32_t>>& vec, uint32_t pos) {
    if (vec.empty()) return false;
    auto it = std::upper_bound(vec.begin(), vec.end(), std::make_pair(pos, 0xFFFFFFFFu));
    if (it == vec.begin()) return false;
    --it;
    return (pos >= it->first && pos < it->second);
}

static inline uint8_t codon_phase_of(const ExonAnnot& ex, uint32_t fwd_pos) {
    uint32_t off = ex.is_minus ? (ex.end - 1u - fwd_pos) : (fwd_pos - ex.start);
    return static_cast<uint8_t>((ex.frame5 + off) % 3u);
}

static inline bool is_high_gc_microchrom(const std::string& ctg) {
    // Classic avian high-GC microchromosomes: chr16, chr22, chr25..chr38, chrLGE22
    if (ctg == "chr16" || ctg == "chr22" || ctg == "chrLGE22") return true;
    if (ctg.size() >= 5 && ctg.compare(0, 3, "chr") == 0) {
        int n = std::atoi(ctg.c_str() + 3);
        if (n >= 25 && n <= 38) return true;
    }
    return false;
}

class FastLineReader {
public:
    explicit FastLineReader(const std::string& path) {
        if (path.size() >= 3 && path.substr(path.size() - 3) == ".gz") {
            std::string cmd = "pigz -dc -p 8 \"" + path + "\" 2>/dev/null || gzip -dc \"" + path + "\"";
            fp_ = popen(cmd.c_str(), "r");
            pipe_ = true;
        } else {
            fp_ = std::fopen(path.c_str(), "rb");
            pipe_ = false;
        }
        if (!fp_) {
            std::fprintf(stderr, "Cannot open %s\n", path.c_str());
            std::exit(1);
        }
        buf_.resize(8 * 1024 * 1024);
    }
    ~FastLineReader() {
        if (fp_) {
            if (pipe_) pclose(fp_);
            else std::fclose(fp_);
        }
    }
    bool next_line(std::string& out) {
        out.clear();
        bool any = false;
        while (true) {
            if (pos_ >= end_) {
                end_ = std::fread(buf_.data(), 1, buf_.size(), fp_);
                pos_ = 0;
                if (end_ == 0) return any;
            }
            any = true;
            const char* p = buf_.data() + pos_;
            size_t rem = end_ - pos_;
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', rem));
            if (nl) {
                size_t ch = static_cast<size_t>(nl - p);
                out.append(p, ch);
                pos_ += ch + 1;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            } else {
                out.append(p, rem);
                pos_ = end_;
            }
        }
    }
private:
    FILE* fp_ = nullptr;
    bool pipe_ = false;
    std::vector<char> buf_;
    size_t pos_ = 0, end_ = 0;
};

static inline uint32_t fast_u32(const char*& p) {
    while (*p == ' ' || *p == '\t') ++p;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        ++p;
    }
    return v;
}

static void merge_ivs(std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
    if (ivs.empty()) return;
    std::sort(ivs.begin(), ivs.end());
    size_t w = 0;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].first <= ivs[w].second) {
            if (ivs[i].second > ivs[w].second) ivs[w].second = ivs[i].second;
        } else {
            ivs[++w] = ivs[i];
        }
    }
    ivs.resize(w + 1);
}

struct PerTargetBioStats {
    uint64_t gal_1to1_total_cds_bp = 0;
    uint64_t gal_1to1_micro_cds_bp = 0;
    uint64_t gal_cne500_total_bp   = 0;
    uint64_t gal_ucne700_total_bp  = 0;

    // Deduplicated per-galGal6-base recall sets (1 bit per galGal6 1-to-1 CDS / CNE base!)
    std::vector<uint8_t> cds_true_hit;
    std::vector<uint8_t> cne_any_hit;
    std::vector<uint8_t> cne_syntenic_hit;

    // Column-pair counts on 1-to-1 CDS bases
    uint64_t cds_to_cds_pairs          = 0;
    uint64_t cds_true_orth_pairs       = 0;
    uint64_t cds_paralog_wrong_pairs   = 0;
    uint64_t cds_in_frame_exact_pairs  = 0;

    // Distinct 1-to-1 orthologous genes recovered (>=50% CDS bases aligned to true ortholog)
    uint32_t total_1to1_genes          = 0;
    uint32_t recovered_1to1_genes      = 0;

    // 1-to-many / multi-copy co-ortholog & inclusive homolog evaluation (v4.0 anti-overfitting metric)
    uint32_t total_1tomany_loci        = 0;
    uint32_t recovered_1tomany_loci    = 0;
    uint64_t all_homolog_cds_pairs     = 0;
    uint64_t all_homolog_true_pairs    = 0;
    std::vector<uint32_t> multi_locus_hit_bp;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <p3_biological_truth.bin> <cactus.maf[.gz]> <avian_wga.maf[.gz]> <out.json> [--ref <species>]\n", argv[0]);
        return 1;
    }
    std::string req_ref = "galGal6";
    for (int i = 5; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--ref") {
            req_ref = argv[++i];
        }
    }

    FILE* fb = std::fopen(argv[1], "rb");
    if (!fb) { std::perror("fopen bio truth"); return 1; }
    char magic[4];
    if (std::fread(magic, 1, 4, fb) != 4 || std::memcmp(magic, "BIOT", 4) != 0) {
        std::fprintf(stderr, "Bad magic in %s\n", argv[1]);
        return 1;
    }
    uint32_t n_sp = 0, n_syms = 0;
    if (std::fread(&n_sp, 4, 1, fb) != 1 || std::fread(&n_syms, 4, 1, fb) != 1) return 1;

    std::vector<SpeciesAnnot> species(n_sp);
    std::unordered_map<std::string, int> sp_map;

    for (uint32_t s = 0; s < n_sp; ++s) {
        uint16_t nl = 0;
        if (std::fread(&nl, 2, 1, fb) != 1) return 1;
        species[s].name.resize(nl);
        if (std::fread(&species[s].name[0], 1, nl, fb) != nl) return 1;
        sp_map[species[s].name] = static_cast<int>(s);

        uint32_t n_ex = 0;
        if (std::fread(&n_ex, 4, 1, fb) != 1) return 1;
        for (uint32_t i = 0; i < n_ex; ++i) {
            uint16_t cl = 0;
            if (std::fread(&cl, 2, 1, fb) != 1) return 1;
            std::string cnm(cl, '\0');
            if (std::fread(&cnm[0], 1, cl, fb) != cl) return 1;
            uint32_t cid = species[s].get_or_add_ctg(cnm);

            uint32_t cs = 0, ce = 0, gid = 0, glo = 0, ghi = 0;
            int8_t is_m = 0, fr5 = 0, is_sc = 0, pad = 0;
            if (std::fread(&cs, 4, 1, fb) != 1) return 1;
            if (std::fread(&ce, 4, 1, fb) != 1) return 1;
            if (std::fread(&gid, 4, 1, fb) != 1) return 1;
            if (std::fread(&is_m, 1, 1, fb) != 1) return 1;
            if (std::fread(&fr5, 1, 1, fb) != 1) return 1;
            if (std::fread(&is_sc, 1, 1, fb) != 1) return 1;
            if (std::fread(&pad, 1, 1, fb) != 1) return 1;
            if (std::fread(&glo, 4, 1, fb) != 1) return 1;
            if (std::fread(&ghi, 4, 1, fb) != 1) return 1;

            species[s].ctg_exons[cid].push_back(ExonAnnot{
                cs, ce, gid, static_cast<uint8_t>(is_m), static_cast<uint8_t>(fr5),
                static_cast<uint8_t>(is_sc), glo, ghi
            });
            species[s].any_homolog_gids.insert(gid);
            if (is_sc) {
                auto& gl = species[s].sc_genes[gid];
                gl.gene_id = gid;
                gl.ctg_id = cid;
                gl.lo = glo;
                gl.hi = ghi;
                gl.is_minus = static_cast<uint8_t>(is_m);
                gl.is_sc = 1;
                gl.cds_bp += (ce - cs);
            }
        }
        // Group multi-copy (`is_sc == 0`) exons into distinct genomic copies `(gid, cid, glo)`
        {
            struct CopyKey {
                uint32_t gid, cid, lo;
                bool operator==(const CopyKey& o) const noexcept { return gid == o.gid && cid == o.cid && lo == o.lo; }
            };
            struct CopyKeyHash {
                size_t operator()(const CopyKey& k) const noexcept {
                    return (static_cast<size_t>(k.gid) * 2654435761ULL) ^ (static_cast<size_t>(k.cid) << 16) ^ k.lo;
                }
            };
            std::unordered_map<CopyKey, size_t, CopyKeyHash> copy_idx;
            for (uint32_t cid = 0; cid < species[s].ctg_exons.size(); ++cid) {
                for (const auto& ex : species[s].ctg_exons[cid]) {
                    if (ex.is_single_copy) continue;
                    CopyKey ck{ex.gene_id, cid, ex.locus_lo};
                    auto it = copy_idx.find(ck);
                    if (it == copy_idx.end()) {
                        size_t slot = species[s].multi_copy_loci.size();
                        copy_idx.emplace(ck, slot);
                        species[s].multi_copy_loci.push_back(SpeciesAnnot::GeneLocus{
                            ex.gene_id, cid, ex.locus_lo, ex.locus_hi, ex.is_minus, 0, ex.end - ex.start
                        });
                    } else {
                        species[s].multi_copy_loci[it->second].cds_bp += (ex.end - ex.start);
                        species[s].multi_copy_loci[it->second].hi = std::max(species[s].multi_copy_loci[it->second].hi, ex.locus_hi);
                    }
                }
            }
        }
        for (auto& vec : species[s].ctg_exons) {
            std::sort(vec.begin(), vec.end(), [](const ExonAnnot& a, const ExonAnnot& b) {
                if (a.start != b.start) return a.start < b.start;
                return a.end < b.end;
            });
            // Ensure strictly non-overlapping intervals for O(log N) binary search
            std::vector<ExonAnnot> clean;
            clean.reserve(vec.size());
            for (const auto& e : vec) {
                if (clean.empty() || e.start >= clean.back().end) {
                    clean.push_back(e);
                }
            }
            vec.swap(clean);
        }
    }

    // Load galGal6 77-way CNEs & RepeatMasker TEs
    uint32_t n_cne = 0;
    if (std::fread(&n_cne, 4, 1, fb) != 1) return 1;
    size_t n_gal_ctgs = species[0].id_to_ctg.size();
    struct IndexedCne {
        uint32_t ctg_id;
        uint32_t start;
        uint32_t end;
        uint32_t score;
        uint32_t flat_offset;
    };
    std::vector<IndexedCne> all_cnes;
    all_cnes.reserve(n_cne);
    uint32_t total_cne_bp = 0, total_ucne_bp = 0;
    for (uint32_t i = 0; i < n_cne; ++i) {
        uint16_t cl = 0;
        if (std::fread(&cl, 2, 1, fb) != 1) return 1;
        std::string cnm(cl, '\0');
        if (std::fread(&cnm[0], 1, cl, fb) != cl) return 1;
        uint32_t cid = species[0].get_or_add_ctg(cnm);
        uint32_t s = 0, e = 0, sc = 0;
        if (std::fread(&s, 4, 1, fb) != 1 || std::fread(&e, 4, 1, fb) != 1 || std::fread(&sc, 4, 1, fb) != 1) return 1;
        all_cnes.push_back(IndexedCne{cid, s, e, sc, total_cne_bp});
        total_cne_bp += (e - s);
        if (sc >= 700 && (e - s) >= 80) total_ucne_bp += (e - s);
    }

    uint32_t n_te = 0;
    if (std::fread(&n_te, 4, 1, fb) != 1) return 1;
    n_gal_ctgs = species[0].id_to_ctg.size() + 4096;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> gal_te_by_ctg(n_gal_ctgs);
    for (uint32_t i = 0; i < n_te; ++i) {
        uint16_t cl = 0;
        if (std::fread(&cl, 2, 1, fb) != 1) return 1;
        std::string cnm(cl, '\0');
        if (std::fread(&cnm[0], 1, cl, fb) != cl) return 1;
        uint32_t cid = species[0].get_or_add_ctg(cnm);
        if (cid >= gal_te_by_ctg.size()) gal_te_by_ctg.resize(cid + 1);
        uint32_t s = 0, e = 0;
        uint8_t rt = 0;
        if (std::fread(&s, 4, 1, fb) != 1 || std::fread(&e, 4, 1, fb) != 1 || std::fread(&rt, 1, 1, fb) != 1) return 1;
        if (rt == 1) gal_te_by_ctg[cid].emplace_back(s, e);
    }
    std::fclose(fb);
    for (auto& v : gal_te_by_ctg) merge_ivs(v);

    auto ref_it = sp_map.find(req_ref);
    if (ref_it == sp_map.end()) {
        std::fprintf(stderr, "Unknown --ref species '%s'\n", req_ref.c_str());
        return 1;
    }
    const int ref_sp = ref_it->second;
    if (ref_sp != 0) {
        all_cnes.clear();
        total_cne_bp = 0;
        total_ucne_bp = 0;
        gal_te_by_ctg.clear();
    }

    // Organize galGal6 CNEs per contig for O(log N) lookup
    std::vector<std::vector<IndexedCne>> gal_cnes_by_ctg(species[ref_sp].id_to_ctg.size() + 4096);
    if (ref_sp == 0) {
        for (const auto& c : all_cnes) {
            if (c.ctg_id >= gal_cnes_by_ctg.size()) gal_cnes_by_ctg.resize(c.ctg_id + 1);
            gal_cnes_by_ctg[c.ctg_id].push_back(c);
        }
        for (auto& v : gal_cnes_by_ctg) {
            std::sort(v.begin(), v.end(), [](const IndexedCne& a, const IndexedCne& b) { return a.start < b.start; });
        }
    }

    // Build flat base-offset index for all reference-species single-copy CDS exons AND build aligner-independent
    // NCBI-RefSeq-Gene-Bracketed True Syntenic Windows for every non-reference target species!
    struct GalExonFlat {
        uint32_t start;
        uint32_t end;
        uint32_t gene_id;
        uint8_t is_minus;
        uint8_t frame5;
        uint8_t is_micro;
        uint32_t flat_off;
    };
    std::vector<std::vector<GalExonFlat>> gal_sc_exons_by_ctg(species[ref_sp].id_to_ctg.size() + 4096);
    uint32_t total_gal_sc_cds_bp = 0;
    for (uint32_t cid = 0; cid < species[ref_sp].ctg_exons.size(); ++cid) {
        bool micro = is_high_gc_microchrom(species[ref_sp].id_to_ctg[cid]);
        for (const auto& ex : species[ref_sp].ctg_exons[cid]) {
            if (!ex.is_single_copy) continue;
            gal_sc_exons_by_ctg[cid].push_back(GalExonFlat{
                ex.start, ex.end, ex.gene_id, ex.is_minus, ex.frame5,
                static_cast<uint8_t>(micro ? 1 : 0), total_gal_sc_cds_bp
            });
            total_gal_sc_cds_bp += (ex.end - ex.start);
        }
    }

    struct GeneAnchor {
        uint32_t g_lo, g_hi;
        uint32_t t_ctg;
        uint32_t t_lo, t_hi;
    };
    std::vector<std::vector<std::vector<GeneAnchor>>> syn_anchors(
        n_sp, std::vector<std::vector<GeneAnchor>>(species[ref_sp].id_to_ctg.size() + 4096)
    );
    std::vector<std::unordered_set<uint32_t>> shared_1to1_genes(n_sp);

    for (uint32_t t = 0; t < n_sp; ++t) {
        if (static_cast<int>(t) == ref_sp) continue;
        for (const auto& [gid, gl_g] : species[ref_sp].sc_genes) {
            auto it = species[t].sc_genes.find(gid);
            if (it != species[t].sc_genes.end() && it->second.is_sc) {
                shared_1to1_genes[t].insert(gid);
                const auto& gl_t = it->second;
                syn_anchors[t][gl_g.ctg_id].push_back(GeneAnchor{gl_g.lo, gl_g.hi, gl_t.ctg_id, gl_t.lo, gl_t.hi});
            }
        }
        for (auto& vec : syn_anchors[t]) {
            std::sort(vec.begin(), vec.end(), [](const GeneAnchor& a, const GeneAnchor& b) { return a.g_lo < b.g_lo; });
        }
    }

    // Check if `(gal_cid, g_pos) <-> (t_sp, t_cid, t_pos)` is verified by flanking independent NCBI RefSeq 1-to-1 genes!
    auto is_refseq_syntenic_verified = [&](uint32_t gal_cid, uint32_t g_pos, int t_sp, uint32_t t_cid, uint32_t t_pos) -> bool {
        if (gal_cid >= syn_anchors[t_sp].size()) return false;
        const auto& vec = syn_anchors[t_sp][gal_cid];
        if (vec.empty()) return false;
        auto it = std::lower_bound(
            vec.begin(), vec.end(), g_pos,
            [](const GeneAnchor& a, uint32_t p) { return a.g_hi < p; }
        );
        int idx = static_cast<int>(it - vec.begin());
        for (int k = std::max(0, idx - 3); k <= std::min(static_cast<int>(vec.size()) - 1, idx + 3); ++k) {
            const auto& anc = vec[k];
            uint32_t g_dist = (g_pos < anc.g_lo) ? (anc.g_lo - g_pos) : ((g_pos > anc.g_hi) ? (g_pos - anc.g_hi) : 0u);
            if (g_dist <= 600000u && anc.t_ctg == t_cid) {
                uint32_t margin = std::max(250000u, g_dist * 2u + 100000u);
                uint32_t lo = (anc.t_lo > margin) ? (anc.t_lo - margin) : 0u;
                uint32_t hi = anc.t_hi + margin;
                if (t_pos >= lo && t_pos <= hi) return true;
            }
        }
        return false;
    };

    // Track 64-bp reference bin presence per target species in Cactus so Pass 2 can audit AvianWGA-exclusive loci!
    constexpr uint32_t BIN_BP = 64u;
    constexpr uint32_t MAX_REF_BINS = 24000000u;
    std::vector<uint32_t> gal_ctg_bin_base(species[ref_sp].id_to_ctg.size() + 4096, 0xFFFFFFFFu);
    uint32_t next_gal_bin = 0;
    auto get_gal_bin_base = [&](uint32_t cid, uint32_t src_sz) -> uint32_t {
        if (cid >= gal_ctg_bin_base.size()) gal_ctg_bin_base.resize(cid + 1024, 0xFFFFFFFFu);
        if (gal_ctg_bin_base[cid] == 0xFFFFFFFFu) {
            gal_ctg_bin_base[cid] = next_gal_bin;
            next_gal_bin += (src_sz + BIN_BP - 1u) / BIN_BP;
        }
        return gal_ctg_bin_base[cid];
    };
    std::vector<std::vector<uint8_t>> cac_bin_present(n_sp);
    for (uint32_t t = 0; t < n_sp; ++t) {
        if (static_cast<int>(t) != ref_sp) cac_bin_present[t].assign(MAX_REF_BINS, 0);
    }

    struct ExclusiveAudit {
        uint64_t total_exclusive_pairs = 0;
        uint64_t base_identical_pairs  = 0;
        uint64_t refseq_syntenic_pairs = 0;
        uint64_t te_repeat_pairs       = 0;
        uint64_t extra_true_1to1_cds_bp = 0;
        uint64_t extra_cne500_bp       = 0;
        uint64_t shared_pairs          = 0;
        uint64_t shared_te_pairs       = 0;
    };
    ExclusiveAudit excl_audit;

    // Index multi-copy target loci `(gid, ctg_id, lo)` whose `gid` also exists in `species[ref_sp]`
    struct MultiCopyLookupKey {
        uint32_t gid, cid, lo;
        bool operator==(const MultiCopyLookupKey& o) const noexcept { return gid == o.gid && cid == o.cid && lo == o.lo; }
    };
    struct MultiCopyLookupHash {
        size_t operator()(const MultiCopyLookupKey& k) const noexcept {
            return (static_cast<size_t>(k.gid) * 11400714819323198485ULL) ^ (static_cast<size_t>(k.cid) << 17) ^ k.lo;
        }
    };
    std::vector<std::vector<SpeciesAnnot::GeneLocus>> shared_multi_loci(n_sp);
    std::vector<std::unordered_map<MultiCopyLookupKey, uint32_t, MultiCopyLookupHash>> multi_locus_slot_of(n_sp);
    for (uint32_t t = 0; t < n_sp; ++t) {
        if (static_cast<int>(t) == ref_sp) continue;
        // Include target copies where either target has multi-copy (`!is_sc`) OR ref has multi-copy while target is 1-copy (`many-to-1`)
        for (const auto& ml : species[t].multi_copy_loci) {
            if (ml.cds_bp >= 60u && species[ref_sp].any_homolog_gids.count(ml.gene_id)) {
                uint32_t sl = static_cast<uint32_t>(shared_multi_loci[t].size());
                shared_multi_loci[t].push_back(ml);
                multi_locus_slot_of[t].emplace(MultiCopyLookupKey{ml.gene_id, ml.ctg_id, ml.lo}, sl);
            }
        }
        for (const auto& [gid, gl_t] : species[t].sc_genes) {
            if (gl_t.cds_bp >= 60u && !species[ref_sp].sc_genes.count(gid) && species[ref_sp].any_homolog_gids.count(gid)) {
                uint32_t sl = static_cast<uint32_t>(shared_multi_loci[t].size());
                shared_multi_loci[t].push_back(gl_t);
                multi_locus_slot_of[t].emplace(MultiCopyLookupKey{gid, gl_t.ctg_id, gl_t.lo}, sl);
            }
        }
    }

    auto evaluate_maf_file = [&](const std::string& maf_path, bool is_cactus, std::vector<PerTargetBioStats>& stats,
                                 const std::vector<PerTargetBioStats>* cac_ref_stats) {
        stats.assign(n_sp, PerTargetBioStats{});
        // Per-target deduplicated aligned base intervals per multi-copy locus so multi-row blocks don't double-count!
        std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> multi_hit_ivs(n_sp);
        for (uint32_t t = 0; t < n_sp; ++t) {
            if (static_cast<int>(t) == ref_sp) continue;
            stats[t].cds_true_hit.assign(total_gal_sc_cds_bp, 0);
            stats[t].cne_any_hit.assign(total_cne_bp, 0);
            stats[t].cne_syntenic_hit.assign(total_cne_bp, 0);
            stats[t].total_1to1_genes = static_cast<uint32_t>(shared_1to1_genes[t].size());
            stats[t].total_1tomany_loci = static_cast<uint32_t>(shared_multi_loci[t].size());
            stats[t].multi_locus_hit_bp.assign(shared_multi_loci[t].size(), 0u);
            multi_hit_ivs[t].resize(shared_multi_loci[t].size());
            stats[t].gal_cne500_total_bp = total_cne_bp;
            stats[t].gal_ucne700_total_bp = total_ucne_bp;
            for (uint32_t cid = 0; cid < gal_sc_exons_by_ctg.size(); ++cid) {
                for (const auto& ge : gal_sc_exons_by_ctg[cid]) {
                    if (shared_1to1_genes[t].count(ge.gene_id)) {
                        uint32_t len = ge.end - ge.start;
                        stats[t].gal_1to1_total_cds_bp += len;
                        if (ge.is_micro) stats[t].gal_1to1_micro_cds_bp += len;
                    }
                }
            }
        }

        struct MRow {
            int sp;
            uint32_t ctg;
            uint32_t fs, fe, src_sz;
            bool minus;
            std::string text;
        };

        FastLineReader reader(maf_path);
        std::string line;
        line.reserve(65536);
        std::vector<MRow> blk;
        blk.reserve(32);

        auto flush_blk = [&]() {
            if (blk.size() < 2) { blk.clear(); return; }
            bool first_ref_row = true;
            for (size_t ref_idx = 0; ref_idx < blk.size(); ++ref_idx) {
                if (blk[ref_idx].sp != ref_sp) continue;

                const auto& rr = blk[ref_idx];
                size_t ncols = rr.text.size();
                uint32_t g_bin_base = get_gal_bin_base(rr.ctg, rr.src_sz);

                const auto* g_sc_vec = (first_ref_row && rr.ctg < gal_sc_exons_by_ctg.size()) ? &gal_sc_exons_by_ctg[rr.ctg] : nullptr;
                const auto* g_any_ex_vec = (rr.ctg < species[ref_sp].ctg_exons.size()) ? &species[ref_sp].ctg_exons[rr.ctg] : nullptr;
                const auto* g_cne_vec = (first_ref_row && rr.ctg < gal_cnes_by_ctg.size()) ? &gal_cnes_by_ctg[rr.ctg] : nullptr;
                const auto* g_te_vec  = (first_ref_row && rr.ctg < gal_te_by_ctg.size()) ? &gal_te_by_ctg[rr.ctg] : nullptr;

                struct GalColInfo {
                    uint32_t pos = 0xFFFFFFFFu;
                    uint32_t gbin = 0xFFFFFFFFu;
                    const GalExonFlat* sc_ex = nullptr;
                    const ExonAnnot* any_ex = nullptr;
                    const IndexedCne* cne = nullptr;
                    bool is_te = false;
                    char base = '-';
                };
                std::vector<GalColInfo> gcols(ncols);
                int32_t gp = rr.minus ? (static_cast<int32_t>(rr.fe) - 1) : static_cast<int32_t>(rr.fs);
                int32_t gstep = rr.minus ? -1 : 1;

                for (size_t c = 0; c < ncols; ++c) {
                    char ch = rr.text[c];
                    if (ch != '-') {
                        uint32_t p = static_cast<uint32_t>(gp);
                        gp += gstep;
                        gcols[c].pos = p;
                        uint32_t gb = g_bin_base + (p / BIN_BP);
                        if (gb < MAX_REF_BINS) gcols[c].gbin = gb;
                        gcols[c].base = static_cast<char>(ch & ~32);

                        if (g_sc_vec && !g_sc_vec->empty()) {
                            auto it = std::upper_bound(
                                g_sc_vec->begin(), g_sc_vec->end(), p,
                                [](uint32_t pv, const GalExonFlat& e) { return pv < e.start; }
                            );
                            if (it != g_sc_vec->begin()) {
                                --it;
                                if (p >= it->start && p < it->end) gcols[c].sc_ex = &(*it);
                            }
                        }
                        if (g_any_ex_vec && !g_any_ex_vec->empty()) {
                            gcols[c].any_ex = find_exon(*g_any_ex_vec, p);
                        }
                        if (!gcols[c].sc_ex && g_cne_vec && !g_cne_vec->empty()) {
                            auto it = std::upper_bound(
                                g_cne_vec->begin(), g_cne_vec->end(), p,
                                [](uint32_t pv, const IndexedCne& e) { return pv < e.start; }
                            );
                            if (it != g_cne_vec->begin()) {
                                --it;
                                if (p >= it->start && p < it->end) gcols[c].cne = &(*it);
                            }
                        }
                        if (!is_cactus && first_ref_row && g_te_vec && !g_te_vec->empty()) {
                            gcols[c].is_te = in_sorted_ivs(*g_te_vec, p);
                        }
                    }
                }

                uint32_t seen_sp = 0;
                for (size_t ri = 0; ri < blk.size(); ++ri) {
                    const auto& tr = blk[ri];
                    if (tr.sp == ref_sp || tr.text.size() != ncols) continue;
                    bool first_sp_row = ((seen_sp & (1u << tr.sp)) == 0);
                    seen_sp |= (1u << tr.sp);

                    auto& st = stats[tr.sp];
                    const auto& shared_set = shared_1to1_genes[tr.sp];
                    const auto* t_ex_vec = (tr.ctg < species[tr.sp].ctg_exons.size()) ? &species[tr.sp].ctg_exons[tr.ctg] : nullptr;

                    bool rel_minus = (tr.minus != rr.minus);
                    int32_t tp = tr.minus ? (static_cast<int32_t>(tr.fe) - 1) : static_cast<int32_t>(tr.fs);
                    int32_t tstep = tr.minus ? -1 : 1;

                    // Cache synteny check once every 64 columns inside the same block!
                    bool cached_syn = false;
                    size_t next_syn_col = 0;

                    for (size_t c = 0; c < ncols; ++c) {
                        char tch = tr.text[c];
                        if (tch == '-') continue;
                        uint32_t tpos = static_cast<uint32_t>(tp);
                        tp += tstep;

                        const auto& gc = gcols[c];
                        if (gc.pos == 0xFFFFFFFFu) continue;

                        if (first_ref_row) {
                            if (is_cactus) {
                                if (gc.gbin != 0xFFFFFFFFu) cac_bin_present[tr.sp][gc.gbin] = 1;
                            } else if (first_sp_row && gc.gbin != 0xFFFFFFFFu) {
                                if (c >= next_syn_col) {
                                    cached_syn = is_refseq_syntenic_verified(rr.ctg, gc.pos, tr.sp, tr.ctg, tpos);
                                    next_syn_col = c + 64;
                                }
                                if (!cac_bin_present[tr.sp][gc.gbin]) {
                                    ++excl_audit.total_exclusive_pairs;
                                    char tu = static_cast<char>(tch & ~32);
                                    if (gc.base == tu && (tu == 'A' || tu == 'C' || tu == 'G' || tu == 'T')) {
                                        ++excl_audit.base_identical_pairs;
                                    }
                                    if (cached_syn) ++excl_audit.refseq_syntenic_pairs;
                                    if (gc.is_te) ++excl_audit.te_repeat_pairs;
                                } else {
                                    ++excl_audit.shared_pairs;
                                    if (gc.is_te) ++excl_audit.shared_te_pairs;
                                }
                            }
                        }

                        // 1. Check All-Homolog & Co-Ortholog (`1-to-many` / `many-to-1` / `many-to-many`) Exons!
                        const ExonAnnot* tex = (t_ex_vec && (gc.sc_ex || gc.any_ex)) ? find_exon(*t_ex_vec, tpos) : nullptr;
                        if (gc.any_ex && tex) {
                            ++st.all_homolog_cds_pairs;
                            bool exp_rm = (gc.any_ex->is_minus != tex->is_minus);
                            if (tex->gene_id == gc.any_ex->gene_id && rel_minus == exp_rm) {
                                ++st.all_homolog_true_pairs;
                                auto it_ml = multi_locus_slot_of[tr.sp].find(MultiCopyLookupKey{tex->gene_id, tr.ctg, tex->locus_lo});
                                if (it_ml != multi_locus_slot_of[tr.sp].end()) {
                                    auto& ivs = multi_hit_ivs[tr.sp][it_ml->second];
                                    if (!ivs.empty() && ivs.back().second == tpos) ivs.back().second = tpos + 1u;
                                    else if (!ivs.empty() && tpos + 1u == ivs.back().first) ivs.back().first = tpos;
                                    else ivs.emplace_back(tpos, tpos + 1u);
                                }
                            }
                        }
                        // 2. Check Strict 1-to-1 Orthologous CDS Exon Accuracy, Paralog FDR, and Single-Base Codon Phase!
                        if (first_ref_row && gc.sc_ex && shared_set.count(gc.sc_ex->gene_id)) {
                            if (tex) {
                                ++st.cds_to_cds_pairs;
                                bool expected_rel_minus = (gc.sc_ex->is_minus != tex->is_minus);
                                if (tex->gene_id == gc.sc_ex->gene_id && rel_minus == expected_rel_minus) {
                                    ++st.cds_true_orth_pairs;
                                    uint32_t flat_idx = gc.sc_ex->flat_off + (gc.pos - gc.sc_ex->start);
                                    st.cds_true_hit[flat_idx] = 1;

                                    uint8_t ph_g = static_cast<uint8_t>((gc.sc_ex->is_minus
                                        ? (gc.sc_ex->frame5 + (gc.sc_ex->end - 1u - gc.pos))
                                        : (gc.sc_ex->frame5 + (gc.pos - gc.sc_ex->start))) % 3u);
                                    uint8_t ph_t = codon_phase_of(*tex, tpos);
                                    if (ph_g == ph_t) {
                                        ++st.cds_in_frame_exact_pairs;
                                    }
                                } else {
                                    ++st.cds_paralog_wrong_pairs;
                                }
                            }
                        }

                        // 3. Check 77-Vertebrate Non-Coding Conserved Element (CNE / UCNE) Recall!
                        if (first_ref_row && gc.cne) {
                            uint32_t c_idx = gc.cne->flat_offset + (gc.pos - gc.cne->start);
                            st.cne_any_hit[c_idx] = 1;
                            if (c >= next_syn_col) {
                                cached_syn = is_refseq_syntenic_verified(rr.ctg, gc.pos, tr.sp, tr.ctg, tpos);
                                next_syn_col = c + 64;
                            }
                            if (cached_syn) {
                                st.cne_syntenic_hit[c_idx] = 1;
                            }
                        }
                    }
                }
                first_ref_row = false;
            }
            blk.clear();
        };

        while (reader.next_line(line)) {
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
                std::string sp_nm(sv.substr(0, dot));
                auto it = sp_map.find(sp_nm);
                if (it == sp_map.end()) continue;
                std::string ctg_nm(sv.substr(dot + 1));
                uint32_t cid = species[it->second].get_or_add_ctg(ctg_nm);

                uint32_t st_pos = fast_u32(p);
                uint32_t sz = fast_u32(p);
                while (*p == ' ' || *p == '\t') ++p;
                char strand = *p;
                if (*p) ++p;
                uint32_t src_sz = fast_u32(p);
                while (*p == ' ' || *p == '\t') ++p;
                if (sz == 0) continue;
                bool minus = (strand == '-');
                uint32_t fs = minus ? (src_sz - st_pos - sz) : st_pos;
                blk.push_back(MRow{it->second, cid, fs, fs + sz, src_sz, minus, std::string(p)});
            }
        }
        flush_blk();

        // Count recovered 1-to-1 genes (>=50% CDS bases aligned to true ortholog) and extra bases vs Cactus!
        for (uint32_t t = 0; t < n_sp; ++t) {
            if (static_cast<int>(t) == ref_sp) continue;
            std::unordered_map<uint32_t, uint32_t> gene_hit_bp;
            for (uint32_t cid = 0; cid < gal_sc_exons_by_ctg.size(); ++cid) {
                for (const auto& ge : gal_sc_exons_by_ctg[cid]) {
                    if (!shared_1to1_genes[t].count(ge.gene_id)) continue;
                    uint32_t len = ge.end - ge.start;
                    uint32_t h = 0;
                    for (uint32_t k = 0; k < len; ++k) {
                        uint8_t mine = stats[t].cds_true_hit[ge.flat_off + k];
                        if (mine) {
                            ++h;
                            if (cac_ref_stats && !(*cac_ref_stats)[t].cds_true_hit[ge.flat_off + k]) {
                                ++excl_audit.extra_true_1to1_cds_bp;
                            }
                        }
                    }
                    gene_hit_bp[ge.gene_id] += h;
                }
            }
            for (const auto& [gid, hbp] : gene_hit_bp) {
                uint32_t tot = species[ref_sp].sc_genes[gid].cds_bp;
                if (tot > 0 && hbp * 2 >= tot) ++stats[t].recovered_1to1_genes;
            }
            for (size_t sl = 0; sl < shared_multi_loci[t].size(); ++sl) {
                auto& ivs = multi_hit_ivs[t][sl];
                if (ivs.empty()) continue;
                merge_ivs(ivs);
                uint32_t hbp = 0;
                for (const auto& [a, b] : ivs) if (b > a) hbp += (b - a);
                stats[t].multi_locus_hit_bp[sl] = hbp;
                if (shared_multi_loci[t][sl].cds_bp > 0 && hbp * 2u >= shared_multi_loci[t][sl].cds_bp) {
                    ++stats[t].recovered_1tomany_loci;
                }
            }
            if (cac_ref_stats) {
                for (uint32_t k = 0; k < total_cne_bp; ++k) {
                    if (stats[t].cne_syntenic_hit[k] && !(*cac_ref_stats)[t].cne_syntenic_hit[k]) {
                        ++excl_audit.extra_cne500_bp;
                    }
                }
            }
        }
    };

    double t0 = omp_get_wtime();
    std::vector<PerTargetBioStats> cac_stats, avi_stats;
    std::fprintf(stderr, "[BioEval ref=%s] Scanning Progressive Cactus MAF: %s ...\n", species[ref_sp].name.c_str(), argv[2]);
    evaluate_maf_file(argv[2], true, cac_stats, nullptr);
    double t1 = omp_get_wtime();
    std::fprintf(stderr, "[BioEval ref=%s] Cactus scan done in %.2f s. Scanning NeoWGA MAF: %s ...\n", species[ref_sp].name.c_str(), t1 - t0, argv[3]);
    evaluate_maf_file(argv[3], false, avi_stats, &cac_stats);
    double t2 = omp_get_wtime();
    std::fprintf(stderr, "[BioEval ref=%s] NeoWGA scan done in %.2f s.\n", species[ref_sp].name.c_str(), t2 - t1);

    auto pct = [](uint64_t num, uint64_t den) -> double {
        return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };

    auto format_aligner_summary = [&](const std::vector<PerTargetBioStats>& st_vec, std::ostream& os) {
        uint64_t sum_cds_tot = 0, sum_cds_hit = 0;
        uint64_t sum_mic_tot = 0, sum_mic_hit = 0;
        uint64_t sum_cds2cds = 0, sum_orth_p = 0, sum_para_p = 0, sum_frame_p = 0;
        uint64_t sum_genes_tot = 0, sum_genes_rec = 0;
        uint64_t sum_1tomany_tot = 0, sum_1tomany_rec = 0;
        uint64_t sum_all_hom_pairs = 0, sum_all_hom_true = 0;
        uint64_t sum_cne_tot = 0, sum_cne_syn = 0, sum_ucne_tot = 0, sum_ucne_syn = 0;

        os << "    \"per_species\": [\n";
        bool first_sp_out = true;
        for (uint32_t t = 0; t < n_sp; ++t) {
            if (static_cast<int>(t) == ref_sp) continue;
            const auto& st = st_vec[t];
            uint64_t cds_hit = 0, mic_hit = 0;
            for (uint32_t cid = 0; cid < gal_sc_exons_by_ctg.size(); ++cid) {
                for (const auto& ge : gal_sc_exons_by_ctg[cid]) {
                    if (!shared_1to1_genes[t].count(ge.gene_id)) continue;
                    uint32_t len = ge.end - ge.start;
                    uint64_t h = 0;
                    for (uint32_t k = 0; k < len; ++k) h += st.cds_true_hit[ge.flat_off + k];
                    cds_hit += h;
                    if (ge.is_micro) mic_hit += h;
                }
            }
            uint64_t cne_syn = 0, ucne_syn = 0;
            for (const auto& c : all_cnes) {
                uint32_t len = c.end - c.start;
                uint64_t hs = 0;
                for (uint32_t k = 0; k < len; ++k) hs += st.cne_syntenic_hit[c.flat_offset + k];
                cne_syn += hs;
                if (c.score >= 700 && len >= 80) ucne_syn += hs;
            }

            sum_cds_tot += st.gal_1to1_total_cds_bp;
            sum_cds_hit += cds_hit;
            sum_mic_tot += st.gal_1to1_micro_cds_bp;
            sum_mic_hit += mic_hit;
            sum_cds2cds += st.cds_to_cds_pairs;
            sum_orth_p  += st.cds_true_orth_pairs;
            sum_para_p  += st.cds_paralog_wrong_pairs;
            sum_frame_p += st.cds_in_frame_exact_pairs;
            sum_genes_tot += st.total_1to1_genes;
            sum_genes_rec += st.recovered_1to1_genes;
            sum_1tomany_tot += st.total_1tomany_loci;
            sum_1tomany_rec += st.recovered_1tomany_loci;
            sum_all_hom_pairs += st.all_homolog_cds_pairs;
            sum_all_hom_true  += st.all_homolog_true_pairs;
            sum_cne_tot += st.gal_cne500_total_bp;
            sum_cne_syn += cne_syn;
            sum_ucne_tot += st.gal_ucne700_total_bp;
            sum_ucne_syn += ucne_syn;

            if (!first_sp_out) os << ",\n";
            first_sp_out = false;
            os << "      {\n"
               << "        \"target_species\": \"" << species[t].name << "\",\n"
               << "        \"strict_1to1_genes_total\": " << st.total_1to1_genes << ",\n"
               << "        \"strict_1to1_genes_recovered\": " << st.recovered_1to1_genes << ",\n"
               << "        \"strict_1to1_gene_recall_pct\": " << pct(st.recovered_1to1_genes, st.total_1to1_genes) << ",\n"
               << "        \"co_ortholog_1tomany_loci_total\": " << st.total_1tomany_loci << ",\n"
               << "        \"co_ortholog_1tomany_loci_recovered\": " << st.recovered_1tomany_loci << ",\n"
               << "        \"co_ortholog_1tomany_recall_pct\": " << pct(st.recovered_1tomany_loci, st.total_1tomany_loci) << ",\n"
               << "        \"inclusive_homolog_cds_precision_pct\": " << pct(st.all_homolog_true_pairs, st.all_homolog_cds_pairs) << ",\n"
               << "        \"strict_1to1_cds_recall_pct\": " << pct(cds_hit, st.gal_1to1_total_cds_bp) << ",\n"
               << "        \"high_gc_microchrom_cds_recall_pct\": " << pct(mic_hit, st.gal_1to1_micro_cds_bp) << ",\n"
               << "        \"cds_ortholog_precision_pct\": " << pct(st.cds_true_orth_pairs, st.cds_to_cds_pairs) << ",\n"
               << "        \"paralog_gene_fdr_pct\": " << pct(st.cds_paralog_wrong_pairs, st.cds_to_cds_pairs) << ",\n"
               << "        \"in_frame_codon_phase_accuracy_pct\": " << pct(st.cds_in_frame_exact_pairs, st.cds_true_orth_pairs) << ",\n"
               << "        \"vertebrate_77way_cne_syntenic_recall_pct\": " << pct(cne_syn, st.gal_cne500_total_bp) << ",\n"
               << "        \"ultraconserved_ucne700_syntenic_recall_pct\": " << pct(ucne_syn, st.gal_ucne700_total_bp) << "\n"
               << "      }";
        }
        os << "\n    ],\n"
           << "    \"overall_9species_aggregate\": {\n"
           << "      \"total_1to1_species_gene_pairs\": " << sum_genes_tot << ",\n"
           << "      \"recovered_1to1_species_gene_pairs\": " << sum_genes_rec << ",\n"
           << "      \"strict_1to1_gene_recall_pct\": " << pct(sum_genes_rec, sum_genes_tot) << ",\n"
           << "      \"total_1tomany_co_ortholog_loci\": " << sum_1tomany_tot << ",\n"
           << "      \"recovered_1tomany_co_ortholog_loci\": " << sum_1tomany_rec << ",\n"
           << "      \"co_ortholog_1tomany_recall_pct\": " << pct(sum_1tomany_rec, sum_1tomany_tot) << ",\n"
           << "      \"inclusive_homolog_cds_precision_pct\": " << pct(sum_all_hom_true, sum_all_hom_pairs) << ",\n"
           << "      \"total_1to1_cds_bp_evaluated\": " << sum_cds_tot << ",\n"
           << "      \"true_orthologous_cds_bp_recalled\": " << sum_cds_hit << ",\n"
           << "      \"strict_1to1_cds_recall_pct\": " << pct(sum_cds_hit, sum_cds_tot) << ",\n"
           << "      \"high_gc_microchrom_cds_recall_pct\": " << pct(sum_mic_hit, sum_mic_tot) << ",\n"
           << "      \"cds_ortholog_precision_pct\": " << pct(sum_orth_p, sum_cds2cds) << ",\n"
           << "      \"paralog_gene_fdr_pct\": " << pct(sum_para_p, sum_cds2cds) << ",\n"
           << "      \"in_frame_codon_phase_accuracy_pct\": " << pct(sum_frame_p, sum_orth_p) << ",\n"
           << "      \"vertebrate_77way_cne_syntenic_recall_pct\": " << pct(sum_cne_syn, sum_cne_tot) << ",\n"
           << "      \"ultraconserved_ucne700_syntenic_recall_pct\": " << pct(sum_ucne_syn, sum_ucne_tot) << "\n"
           << "    }\n";
    };

    std::ofstream ofs(argv[4]);
    ofs.setf(std::ios::fixed);
    ofs.precision(4);
    ofs << "{\n";
    ofs << "  \"reference_species\": \"" << species[ref_sp].name << "\",\n";
    ofs << "  \"Progressive_Cactus_v4_0_0_17h\": {\n";
    format_aligner_summary(cac_stats, ofs);
    ofs << "  },\n";
    ofs << "  \"AvianWGA\": {\n";
    format_aligner_summary(avi_stats, ofs);
    ofs << "  },\n";
    ofs << "  \"avian_wga_exclusive_regions_audit\": {\n"
        << "    \"exclusive_aligned_species_base_pairs\": " << excl_audit.total_exclusive_pairs << ",\n"
        << "    \"base_sequence_identity_pct\": " << pct(excl_audit.base_identical_pairs, excl_audit.total_exclusive_pairs) << ",\n"
        << "    \"ncbi_refseq_gene_bracketed_syntenic_pct\": " << pct(excl_audit.refseq_syntenic_pairs, excl_audit.total_exclusive_pairs) << ",\n"
        << "    \"interspersed_transposon_te_pct_in_exclusive\": " << pct(excl_audit.te_repeat_pairs, excl_audit.total_exclusive_pairs) << ",\n"
        << "    \"interspersed_transposon_te_pct_in_cactus_shared\": " << pct(excl_audit.shared_te_pairs, excl_audit.shared_pairs) << ",\n"
        << "    \"extra_true_1to1_orthologous_cds_bp_missed_by_cactus\": " << excl_audit.extra_true_1to1_cds_bp << ",\n"
        << "    \"extra_77way_vertebrate_cne_bp_missed_by_cactus\": " << excl_audit.extra_cne500_bp << "\n"
        << "  }\n";
    ofs << "}\n";
    return 0;
}
