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
#include <utility>
#include <vector>

namespace {

struct ContigRegistry {
    std::unordered_map<std::string, uint32_t> name_to_id;
    std::vector<std::string> id_to_name;
    std::vector<uint32_t> id_to_len;

    uint32_t get_or_add(const std::string& name, uint32_t src_len) {
        auto it = name_to_id.find(name);
        if (it != name_to_id.end()) {
            if (src_len > id_to_len[it->second]) id_to_len[it->second] = src_len;
            return it->second;
        }
        uint32_t id = static_cast<uint32_t>(id_to_name.size());
        name_to_id.emplace(name, id);
        id_to_name.push_back(name);
        id_to_len.push_back(src_len);
        return id;
    }
};

struct BlockRow {
    int sp_idx = -1;
    uint32_t ctg_id = 0;
    uint32_t f_start = 0;
    uint32_t f_end = 0;
    uint32_t src_size = 0;
    bool minus = false;
    std::string text;
};

struct TargetBinMap {
    uint32_t ctg_id = 0xFFFFFFFFu;
    uint32_t pos_and_strand = 0u; // bit 31: rel_minus, bits 0..30: exact f_pos
};

class FastFullLineReader {
public:
    explicit FastFullLineReader(const std::string& path) {
        if (path.size() >= 3 && path.substr(path.size() - 3) == ".gz") {
            std::string cmd = "pigz -dc -p 8 \"" + path + "\" 2>/dev/null || gzip -dc \"" + path + "\"";
            fp_ = popen(cmd.c_str(), "r");
            is_pipe_ = true;
        } else {
            fp_ = std::fopen(path.c_str(), "rb");
            is_pipe_ = false;
        }
        if (!fp_) {
            std::fprintf(stderr, "Failed to open %s\n", path.c_str());
            std::exit(1);
        }
        buf_.resize(8 * 1024 * 1024);
    }

    ~FastFullLineReader() {
        if (fp_) {
            if (is_pipe_) pclose(fp_);
            else std::fclose(fp_);
        }
    }

    bool next_line(std::string& line) {
        line.clear();
        bool got_any = false;
        while (true) {
            if (pos_ >= end_) {
                end_ = std::fread(buf_.data(), 1, buf_.size(), fp_);
                pos_ = 0;
                if (end_ == 0) return got_any;
            }
            got_any = true;
            const char* p = buf_.data() + pos_;
            size_t rem = end_ - pos_;
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', rem));
            if (nl) {
                size_t chunk = static_cast<size_t>(nl - p);
                line.append(p, chunk);
                pos_ += chunk + 1;
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return true;
            } else {
                line.append(p, rem);
                pos_ = end_;
            }
        }
    }

private:
    FILE* fp_ = nullptr;
    bool is_pipe_ = false;
    std::vector<char> buf_;
    size_t pos_ = 0;
    size_t end_ = 0;
};

static inline uint32_t fast_atou32(const char*& p) {
    while (*p == ' ' || *p == '\t') ++p;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        ++p;
    }
    return v;
}

struct MafDatasetStats {
    uint64_t total_blocks = 0;
    uint64_t multi_sp_blocks = 0;
    uint64_t non_ref_multi_sp_blocks = 0;
    std::vector<uint64_t> row_bases_with_dups;
    std::vector<uint64_t> row_bases_multi_sp;
    std::vector<uint64_t> unique_aligned_bp;
    std::vector<uint64_t> total_genome_bp;
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> intervals;
};

uint64_t merge_and_sum(std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
    if (ivs.empty()) return 0;
    std::sort(ivs.begin(), ivs.end());
    uint64_t sum = 0;
    uint32_t cs = ivs[0].first, ce = ivs[0].second;
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].first <= ce) {
            if (ivs[i].second > ce) ce = ivs[i].second;
        } else {
            sum += (ce - cs);
            cs = ivs[i].first;
            ce = ivs[i].second;
        }
    }
    sum += (ce - cs);
    std::vector<std::pair<uint32_t, uint32_t>>().swap(ivs);
    return sum;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <cactus.maf[.gz]> <avian_wga.maf[.gz]> <out_report.json>\n", argv[0]);
        return 1;
    }
    std::string cactus_path = argv[1];
    std::string avian_path  = argv[2];
    std::string out_json    = argv[3];

    const std::vector<std::string> sp_names = {
        "galGal6", "melGal5", "cotJap2", "aquChr2", "falChe1",
        "falPer1", "ficAlb2", "taeGut2", "geoFor1", "melUnd1"
    };
    const std::vector<uint64_t> known_genome_bp = {
        1065365425ULL, 1128339136ULL, 927656957ULL, 1192725744ULL, 1174811715ULL,
        1171973431ULL, 1118343587ULL, 1232135591ULL, 1065292181ULL, 1117373619ULL
    };
    const int N_SP = static_cast<int>(sp_names.size());
    std::unordered_map<std::string, int> sp_map;
    for (int i = 0; i < N_SP; ++i) sp_map[sp_names[i]] = i;

    std::vector<ContigRegistry> registries(N_SP);
    constexpr uint32_t BIN_BP = 64u;

    auto parse_s_line_full = [&](const std::string& line, BlockRow& row) -> bool {
        const char* p = line.c_str() + 1;
        while (*p == ' ' || *p == '\t') ++p;
        const char* src_beg = p;
        while (*p && *p != ' ' && *p != '\t') ++p;
        std::string_view src(src_beg, static_cast<size_t>(p - src_beg));
        size_t dot = src.find('.');
        if (dot == std::string_view::npos) return false;
        std::string sp(src.substr(0, dot));
        auto it = sp_map.find(sp);
        if (it == sp_map.end()) return false;
        std::string ctg(src.substr(dot + 1));

        uint32_t start = fast_atou32(p);
        uint32_t size  = fast_atou32(p);
        while (*p == ' ' || *p == '\t') ++p;
        char strand = *p;
        if (*p) ++p;
        uint32_t src_size = fast_atou32(p);
        while (*p == ' ' || *p == '\t') ++p;
        if (size == 0) return false;

        int sp_idx = it->second;
        uint32_t cid = registries[sp_idx].get_or_add(ctg, src_size);
        bool minus = (strand == '-');
        uint32_t fs = minus ? (src_size - start - size) : start;
        uint32_t fe = fs + size;

        row.sp_idx = sp_idx;
        row.ctg_id = cid;
        row.f_start = fs;
        row.f_end = fe;
        row.src_size = src_size;
        row.minus = minus;
        row.text.assign(p);
        return true;
    };

    // Pre-allocate dynamic 64-bp bin offsets for galGal6 as contigs appear (up to 20M bins = 1.28 Gb)
    constexpr uint32_t MAX_REF_BINS = 18000000u; // 18M * 64 = 1.152 Gb (> 1.065 Gb galGal6)
    std::vector<uint32_t> ref_ctg_bin_offset;
    uint32_t next_ref_bin = 0;
    auto get_ref_ctg_base_bin = [&](uint32_t ref_cid) -> uint32_t {
        while (ref_ctg_bin_offset.size() <= ref_cid) {
            uint32_t cid = static_cast<uint32_t>(ref_ctg_bin_offset.size());
            ref_ctg_bin_offset.push_back(next_ref_bin);
            uint32_t bins = (registries[0].id_to_len[cid] + BIN_BP - 1u) / BIN_BP;
            next_ref_bin += bins;
        }
        return ref_ctg_bin_offset[ref_cid];
    };

    std::vector<uint8_t> cac_bin_depth(MAX_REF_BINS, 0);
    std::vector<std::vector<TargetBinMap>> cac_map(N_SP);
    for (int s = 1; s < N_SP; ++s) {
        cac_map[s].assign(MAX_REF_BINS, TargetBinMap{});
    }

    double t0 = omp_get_wtime();
    MafDatasetStats cac_stats;
    cac_stats.row_bases_with_dups.assign(N_SP, 0);
    cac_stats.row_bases_multi_sp.assign(N_SP, 0);
    cac_stats.unique_aligned_bp.assign(N_SP, 0);
    cac_stats.total_genome_bp = known_genome_bp;
    cac_stats.intervals.resize(N_SP);

    std::vector<uint32_t> col_to_gbin;
    col_to_gbin.reserve(65536);

    // Pass 1: Exact column-by-column scan of Cactus MAF
    {
        FastFullLineReader reader(cactus_path);
        std::string line;
        line.reserve(65536);
        std::vector<BlockRow> cur_block;
        cur_block.reserve(32);

        auto flush_cac_block = [&]() {
            if (cur_block.empty()) return;
            ++cac_stats.total_blocks;
            uint32_t sp_mask = 0;
            int ref_i = -1;
            for (size_t i = 0; i < cur_block.size(); ++i) {
                const auto& r = cur_block[i];
                cac_stats.row_bases_with_dups[r.sp_idx] += (r.f_end - r.f_start);
                sp_mask |= (1u << r.sp_idx);
                if (r.sp_idx == 0 && ref_i < 0) ref_i = static_cast<int>(i);
            }
            int distinct_sp = __builtin_popcount(sp_mask);
            if (distinct_sp >= 2) {
                ++cac_stats.multi_sp_blocks;
                if (ref_i < 0) ++cac_stats.non_ref_multi_sp_blocks;
                for (const auto& r : cur_block) {
                    cac_stats.row_bases_multi_sp[r.sp_idx] += (r.f_end - r.f_start);
                    if (cac_stats.intervals[r.sp_idx].size() <= r.ctg_id) {
                        cac_stats.intervals[r.sp_idx].resize(r.ctg_id + 1);
                    }
                    cac_stats.intervals[r.sp_idx][r.ctg_id].emplace_back(r.f_start, r.f_end);
                }
                if (ref_i >= 0) {
                    const auto& rr = cur_block[ref_i];
                    uint32_t base_bin = get_ref_ctg_base_bin(rr.ctg_id);
                    size_t ncols = rr.text.size();
                    col_to_gbin.assign(ncols, 0xFFFFFFFFu);

                    // Compute exact per-column non-chicken presence + galGal6 bin
                    int32_t cur_r = rr.minus ? (static_cast<int32_t>(rr.f_end) - 1) : static_cast<int32_t>(rr.f_start);
                    int32_t step_r = rr.minus ? -1 : 1;
                    const char* rt = rr.text.data();
                    for (size_t c = 0; c < ncols; ++c) {
                        if (rt[c] != '-') {
                            uint32_t gb = base_bin + (static_cast<uint32_t>(cur_r) / BIN_BP);
                            if (gb < MAX_REF_BINS) col_to_gbin[c] = gb;
                            cur_r += step_r;
                        }
                    }

                    // Record exact column-level homologous target positions for each target species
                    std::vector<uint32_t> bin_sp_masks;
                    uint32_t seen_sp = 0;
                    for (const auto& r : cur_block) {
                        if (r.sp_idx == 0) continue;
                        if (r.text.size() != ncols) continue;
                        bool first_of_sp = ((seen_sp & (1u << r.sp_idx)) == 0);
                        seen_sp |= (1u << r.sp_idx);
                        bool rel_minus = (r.minus != rr.minus);
                        int32_t cur_t = r.minus ? (static_cast<int32_t>(r.f_end) - 1) : static_cast<int32_t>(r.f_start);
                        int32_t step_t = r.minus ? -1 : 1;
                        const char* tt = r.text.data();
                        uint32_t prev_gb = 0xFFFFFFFFu;
                        for (size_t c = 0; c < ncols; ++c) {
                            if (tt[c] != '-') {
                                uint32_t gb = col_to_gbin[c];
                                if (gb != 0xFFFFFFFFu && gb != prev_gb) {
                                    prev_gb = gb;
                                    if (first_of_sp || cac_map[r.sp_idx][gb].ctg_id == 0xFFFFFFFFu) {
                                        uint32_t packed = (rel_minus ? 0x80000000u : 0u) | (static_cast<uint32_t>(cur_t) & 0x7FFFFFFFu);
                                        cac_map[r.sp_idx][gb] = TargetBinMap{r.ctg_id, packed};
                                    }
                                }
                                cur_t += step_t;
                            }
                        }
                    }
                }
            }
            cur_block.clear();
        };

        while (reader.next_line(line)) {
            if (line.empty()) {
                flush_cac_block();
                continue;
            }
            if (line[0] == 'a' && (line.size() == 1 || line[1] == ' ' || line[1] == '\t')) {
                flush_cac_block();
            } else if (line[0] == 's' && line.size() > 2 && (line[1] == ' ' || line[1] == '\t')) {
                BlockRow r;
                if (parse_s_line_full(line, r)) cur_block.push_back(std::move(r));
            }
        }
        flush_cac_block();
    }

    uint32_t total_ref_bins = std::min(next_ref_bin, MAX_REF_BINS);
    for (uint32_t b = 0; b < total_ref_bins; ++b) {
        uint8_t d = 0;
        for (int s = 1; s < N_SP; ++s) {
            if (cac_map[s][b].ctg_id != 0xFFFFFFFFu) ++d;
        }
        cac_bin_depth[b] = (d > 0) ? static_cast<uint8_t>(d + 1) : 0;
    }

    double t1 = omp_get_wtime();
    std::fprintf(stderr, "[Compare] Exact column scan of Cactus MAF done in %.2f s (%llu blocks, %u galGal6 bins)\n",
                 t1 - t0, static_cast<unsigned long long>(cac_stats.total_blocks), total_ref_bins);

    // Pass 2: Exact column-by-column scan of AvianWGA MAF
    MafDatasetStats avi_stats;
    avi_stats.row_bases_with_dups.assign(N_SP, 0);
    avi_stats.row_bases_multi_sp.assign(N_SP, 0);
    avi_stats.unique_aligned_bp.assign(N_SP, 0);
    avi_stats.total_genome_bp = known_genome_bp;
    avi_stats.intervals.resize(N_SP);

    struct PairConcordance {
        std::vector<uint8_t> avi_seen;
        uint64_t cac_bins = 0;
        uint64_t avi_bins = 0;
        uint64_t both_bins = 0;
        uint64_t same_ctg_bins = 0;
        uint64_t same_strand_bins = 0;
        uint64_t match_100bp_bins = 0;
        uint64_t match_500bp_bins = 0;
        uint64_t match_2kb_bins = 0;
        uint64_t match_10kb_bins = 0;
        uint64_t cac_deep5_bins = 0;
        uint64_t cac_deep5_recalled_bins = 0;
        uint64_t cac_deep5_concordant_2kb_bins = 0;
    };
    std::vector<PairConcordance> conc(N_SP);
    for (int s = 1; s < N_SP; ++s) conc[s].avi_seen.assign(MAX_REF_BINS, 0);

    double t2 = omp_get_wtime();
    {
        FastFullLineReader reader(avian_path);
        std::string line;
        line.reserve(65536);
        std::vector<BlockRow> cur_block;
        cur_block.reserve(32);

        auto flush_avi_block = [&]() {
            if (cur_block.empty()) return;
            ++avi_stats.total_blocks;
            uint32_t sp_mask = 0;
            int ref_i = -1;
            for (size_t i = 0; i < cur_block.size(); ++i) {
                const auto& r = cur_block[i];
                avi_stats.row_bases_with_dups[r.sp_idx] += (r.f_end - r.f_start);
                sp_mask |= (1u << r.sp_idx);
                if (r.sp_idx == 0 && ref_i < 0) ref_i = static_cast<int>(i);
            }
            int distinct_sp = __builtin_popcount(sp_mask);
            if (distinct_sp >= 2) {
                ++avi_stats.multi_sp_blocks;
                if (ref_i < 0) ++avi_stats.non_ref_multi_sp_blocks;
                for (const auto& r : cur_block) {
                    avi_stats.row_bases_multi_sp[r.sp_idx] += (r.f_end - r.f_start);
                    if (avi_stats.intervals[r.sp_idx].size() <= r.ctg_id) {
                        avi_stats.intervals[r.sp_idx].resize(r.ctg_id + 1);
                    }
                    avi_stats.intervals[r.sp_idx][r.ctg_id].emplace_back(r.f_start, r.f_end);
                }
                if (ref_i >= 0) {
                    const auto& rr = cur_block[ref_i];
                    uint32_t base_bin = get_ref_ctg_base_bin(rr.ctg_id);
                    size_t ncols = rr.text.size();
                    col_to_gbin.assign(ncols, 0xFFFFFFFFu);

                    int32_t cur_r = rr.minus ? (static_cast<int32_t>(rr.f_end) - 1) : static_cast<int32_t>(rr.f_start);
                    int32_t step_r = rr.minus ? -1 : 1;
                    const char* rt = rr.text.data();
                    for (size_t c = 0; c < ncols; ++c) {
                        if (rt[c] != '-') {
                            uint32_t gb = base_bin + (static_cast<uint32_t>(cur_r) / BIN_BP);
                            if (gb < MAX_REF_BINS) col_to_gbin[c] = gb;
                            cur_r += step_r;
                        }
                    }

                    for (const auto& r : cur_block) {
                        if (r.sp_idx == 0) continue;
                        if (r.text.size() != ncols) continue;
                        auto& cc = conc[r.sp_idx];
                        bool avi_rel_minus = (r.minus != rr.minus);
                        int32_t cur_t = r.minus ? (static_cast<int32_t>(r.f_end) - 1) : static_cast<int32_t>(r.f_start);
                        int32_t step_t = r.minus ? -1 : 1;
                        const char* tt = r.text.data();
                        uint32_t prev_gb = 0xFFFFFFFFu;
                        for (size_t c = 0; c < ncols; ++c) {
                            if (tt[c] != '-') {
                                uint32_t gb = col_to_gbin[c];
                                if (gb != 0xFFFFFFFFu && gb != prev_gb) {
                                    prev_gb = gb;
                                    if (!cc.avi_seen[gb]) {
                                        cc.avi_seen[gb] = 1;
                                        const auto& cm = cac_map[r.sp_idx][gb];
                                        if (cm.ctg_id != 0xFFFFFFFFu) {
                                            uint32_t avi_tpos = static_cast<uint32_t>(cur_t);
                                            bool cac_rel_minus = ((cm.pos_and_strand & 0x80000000u) != 0);
                                            uint32_t cac_tpos = (cm.pos_and_strand & 0x7FFFFFFFu);

                                            ++cc.both_bins;
                                            if (cm.ctg_id == r.ctg_id) {
                                                ++cc.same_ctg_bins;
                                                if (cac_rel_minus == avi_rel_minus) {
                                                    ++cc.same_strand_bins;
                                                    uint32_t diff = (avi_tpos > cac_tpos) ? (avi_tpos - cac_tpos) : (cac_tpos - avi_tpos);
                                                    if (diff <= 100u) ++cc.match_100bp_bins;
                                                    if (diff <= 500u) ++cc.match_500bp_bins;
                                                    if (diff <= 2000u) ++cc.match_2kb_bins;
                                                    if (diff <= 10000u) ++cc.match_10kb_bins;
                                                    if (cac_bin_depth[gb] >= 5 && diff <= 2000u) {
                                                        ++cc.cac_deep5_concordant_2kb_bins;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                cur_t += step_t;
                            }
                        }
                    }
                }
            }
            cur_block.clear();
        };

        while (reader.next_line(line)) {
            if (line.empty()) {
                flush_avi_block();
                continue;
            }
            if (line[0] == 'a' && (line.size() == 1 || line[1] == ' ' || line[1] == '\t')) {
                flush_avi_block();
            } else if (line[0] == 's' && line.size() > 2 && (line[1] == ' ' || line[1] == '\t')) {
                BlockRow r;
                if (parse_s_line_full(line, r)) cur_block.push_back(std::move(r));
            }
        }
        flush_avi_block();
    }
    total_ref_bins = std::min(next_ref_bin, MAX_REF_BINS);
    std::vector<uint8_t> avi_bin_depth(total_ref_bins, 0);
    for (uint32_t b = 0; b < total_ref_bins; ++b) {
        uint8_t d = 0;
        for (int s = 1; s < N_SP; ++s) {
            if (conc[s].avi_seen[b]) ++d;
        }
        avi_bin_depth[b] = (d > 0) ? static_cast<uint8_t>(d + 1) : 0;
    }

    double t3 = omp_get_wtime();
    std::fprintf(stderr, "[Compare] Exact column scan of AvianWGA MAF done in %.2f s (%llu blocks)\n",
                 t3 - t2, static_cast<unsigned long long>(avi_stats.total_blocks));

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < N_SP; ++s) {
        uint64_t c_sum = 0;
        for (auto& iv : cac_stats.intervals[s]) c_sum += merge_and_sum(iv);
        cac_stats.unique_aligned_bp[s] = c_sum;

        uint64_t a_sum = 0;
        for (auto& iv : avi_stats.intervals[s]) a_sum += merge_and_sum(iv);
        avi_stats.unique_aligned_bp[s] = a_sum;

        if (s >= 1) {
            auto& cc = conc[s];
            for (uint32_t b = 0; b < total_ref_bins; ++b) {
                bool in_c = (cac_map[s][b].ctg_id != 0xFFFFFFFFu);
                bool in_a = (cc.avi_seen[b] != 0);
                if (in_c) {
                    ++cc.cac_bins;
                    if (cac_bin_depth[b] >= 5) {
                        ++cc.cac_deep5_bins;
                        if (in_a) ++cc.cac_deep5_recalled_bins;
                    }
                }
                if (in_a) ++cc.avi_bins;
            }
        }
    }

    uint64_t cac_ge2_bins = 0, avi_ge2_bins = 0, both_ge2_bins = 0;
    uint64_t cac_ge5_bins = 0, cac_ge5_in_avi = 0;
    uint64_t cac_ge8_bins = 0, cac_ge8_in_avi = 0;
    for (uint32_t b = 0; b < total_ref_bins; ++b) {
        if (cac_bin_depth[b] >= 2) ++cac_ge2_bins;
        if (avi_bin_depth[b] >= 2) ++avi_ge2_bins;
        if (cac_bin_depth[b] >= 2 && avi_bin_depth[b] >= 2) ++both_ge2_bins;
        if (cac_bin_depth[b] >= 5) {
            ++cac_ge5_bins;
            if (avi_bin_depth[b] >= 2) ++cac_ge5_in_avi;
        }
        if (cac_bin_depth[b] >= 8) {
            ++cac_ge8_bins;
            if (avi_bin_depth[b] >= 2) ++cac_ge8_in_avi;
        }
    }

    auto pct = [](uint64_t num, uint64_t den) -> double {
        return den ? (100.0 * static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };

    std::ofstream ofs(out_json);
    ofs.setf(std::ios::fixed);
    ofs.precision(4);
    ofs << "{\n";
    ofs << "  \"bin_size_bp\": " << BIN_BP << ",\n";
    ofs << "  \"cactus_summary\": {\n";
    ofs << "    \"total_blocks\": " << cac_stats.total_blocks << ",\n";
    ofs << "    \"multi_species_blocks\": " << cac_stats.multi_sp_blocks << ",\n";
    ofs << "    \"non_ref_multi_species_blocks\": " << cac_stats.non_ref_multi_sp_blocks << "\n";
    ofs << "  },\n";
    ofs << "  \"avian_wga_summary\": {\n";
    ofs << "    \"total_blocks\": " << avi_stats.total_blocks << ",\n";
    ofs << "    \"multi_species_blocks\": " << avi_stats.multi_sp_blocks << ",\n";
    ofs << "    \"non_ref_multi_species_blocks\": " << avi_stats.non_ref_multi_sp_blocks << "\n";
    ofs << "  },\n";
    ofs << "  \"galGal6_conserved_locus_recall\": {\n";
    ofs << "    \"cactus_ge2_mb\": " << (cac_ge2_bins * 64.0 / 1e6) << ",\n";
    ofs << "    \"avian_ge2_mb\": " << (avi_ge2_bins * 64.0 / 1e6) << ",\n";
    ofs << "    \"recall_of_cactus_ge2_pct\": " << pct(both_ge2_bins, cac_ge2_bins) << ",\n";
    ofs << "    \"recall_of_cactus_ge5_conserved_pct\": " << pct(cac_ge5_in_avi, cac_ge5_bins) << ",\n";
    ofs << "    \"recall_of_cactus_ge8_ultraconserved_pct\": " << pct(cac_ge8_in_avi, cac_ge8_bins) << "\n";
    ofs << "  },\n";
    ofs << "  \"per_species_coverage\": [\n";
    for (int s = 0; s < N_SP; ++s) {
        ofs << "    {\n";
        ofs << "      \"species\": \"" << sp_names[s] << "\",\n";
        ofs << "      \"genome_bp\": " << known_genome_bp[s] << ",\n";
        ofs << "      \"cactus_unique_aligned_mb\": " << (cac_stats.unique_aligned_bp[s] / 1e6) << ",\n";
        ofs << "      \"cactus_unique_coverage_pct\": " << pct(cac_stats.unique_aligned_bp[s], known_genome_bp[s]) << ",\n";
        ofs << "      \"cactus_row_bases_with_dups\": " << cac_stats.row_bases_with_dups[s] << ",\n";
        ofs << "      \"avian_unique_aligned_mb\": " << (avi_stats.unique_aligned_bp[s] / 1e6) << ",\n";
        ofs << "      \"avian_unique_coverage_pct\": " << pct(avi_stats.unique_aligned_bp[s], known_genome_bp[s]) << ",\n";
        ofs << "      \"avian_row_bases_with_dups\": " << avi_stats.row_bases_with_dups[s] << "\n";
        ofs << "    }" << (s + 1 < N_SP ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"pairwise_orthology_concordance_vs_cactus\": [\n";
    uint64_t sum_both = 0, sum_ctg = 0, sum_str = 0, sum_100 = 0, sum_500 = 0, sum_2k = 0, sum_10k = 0;
    uint64_t sum_d5 = 0, sum_d5_rec = 0, sum_d5_c2k = 0;
    for (int s = 1; s < N_SP; ++s) {
        const auto& cc = conc[s];
        sum_both += cc.both_bins;
        sum_ctg  += cc.same_ctg_bins;
        sum_str  += cc.same_strand_bins;
        sum_100  += cc.match_100bp_bins;
        sum_500  += cc.match_500bp_bins;
        sum_2k   += cc.match_2kb_bins;
        sum_10k  += cc.match_10kb_bins;
        sum_d5   += cc.cac_deep5_bins;
        sum_d5_rec += cc.cac_deep5_recalled_bins;
        sum_d5_c2k += cc.cac_deep5_concordant_2kb_bins;

        ofs << "    {\n";
        ofs << "      \"target_species\": \"" << sp_names[s] << "\",\n";
        ofs << "      \"cactus_ref_mapped_mb\": " << (cc.cac_bins * 64.0 / 1e6) << ",\n";
        ofs << "      \"avian_ref_mapped_mb\": " << (cc.avi_bins * 64.0 / 1e6) << ",\n";
        ofs << "      \"shared_ref_mapped_mb\": " << (cc.both_bins * 64.0 / 1e6) << ",\n";
        ofs << "      \"same_scaffold_concordance_pct\": " << pct(cc.same_ctg_bins, cc.both_bins) << ",\n";
        ofs << "      \"same_scaffold_and_strand_pct\": " << pct(cc.same_strand_bins, cc.both_bins) << ",\n";
        ofs << "      \"exact_base_100bp_concordance_pct\": " << pct(cc.match_100bp_bins, cc.both_bins) << ",\n";
        ofs << "      \"exact_locus_500bp_concordance_pct\": " << pct(cc.match_500bp_bins, cc.both_bins) << ",\n";
        ofs << "      \"syntenic_locus_2kb_concordance_pct\": " << pct(cc.match_2kb_bins, cc.both_bins) << ",\n";
        ofs << "      \"syntenic_locus_10kb_concordance_pct\": " << pct(cc.match_10kb_bins, cc.both_bins) << ",\n";
        ofs << "      \"deep5_conserved_recall_pct\": " << pct(cc.cac_deep5_recalled_bins, cc.cac_deep5_bins) << ",\n";
        ofs << "      \"deep5_conserved_2kb_precision_pct\": " << pct(cc.cac_deep5_concordant_2kb_bins, cc.cac_deep5_recalled_bins) << "\n";
        ofs << "    }" << (s + 1 < N_SP ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"overall_weighted_orthology_concordance\": {\n";
    ofs << "    \"total_shared_species_locus_mb\": " << (sum_both * 64.0 / 1e6) << ",\n";
    ofs << "    \"same_scaffold_pct\": " << pct(sum_ctg, sum_both) << ",\n";
    ofs << "    \"same_scaffold_and_strand_pct\": " << pct(sum_str, sum_both) << ",\n";
    ofs << "    \"exact_base_100bp_pct\": " << pct(sum_100, sum_both) << ",\n";
    ofs << "    \"exact_locus_500bp_pct\": " << pct(sum_500, sum_both) << ",\n";
    ofs << "    \"syntenic_locus_2kb_pct\": " << pct(sum_2k, sum_both) << ",\n";
    ofs << "    \"syntenic_locus_10kb_pct\": " << pct(sum_10k, sum_both) << ",\n";
    ofs << "    \"deep5_conserved_recall_pct\": " << pct(sum_d5_rec, sum_d5) << ",\n";
    ofs << "    \"deep5_conserved_2kb_precision_pct\": " << pct(sum_d5_c2k, sum_d5_rec) << "\n";
    ofs << "  }\n";
    ofs << "}\n";
    ofs.close();
    std::fprintf(stderr, "[Compare] Wrote report to %s (total %.2f s)\n", out_json.c_str(), omp_get_wtime() - t0);
    return 0;
}
