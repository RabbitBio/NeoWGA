// ============================================================================
// NeoWGA v3.0 — Reference-Free & Species-Tree-Free Multi-Genome Aligner
//   - Stage 0 (`prep`): Assembly QC Profiling + `.avian3b` 2-bit packed DNA &
//                       4,096-bucket delta-varint conservation anchor bundles
//   - Stage 1 (`corridors`): Symmetric O(N) Pan-Pillar Graph + Two-Level
//                            Co-Partitioning (Macro-Corridors -> Synteny Rooms)
//                            with ZERO input-order or single-species privilege!
//   - Stage 2 (`locus-mst`): Per-Room ILS-Aware `Locus-MST` + Clade Soft-Profile
//                            & Splice-Aware Micro-Exon Homology Engine
//   - Stage 3 (`poa-nwa`): Iterative Intrinsic-Medoid & Residual Sub-Graph Peeling
//                          + Bounded-Bubble POA -> Self-Contained `.nwa` Archive
//   - Instant `<1 ms` `query` & Multi-Viewpoint `export --ref <any_sp | all>`
// ============================================================================

#include "nwa_archive.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/resource.h>

namespace fs = std::filesystem;

struct SeqFileEntry {
    std::string name;
    std::string path;
    std::string clade;
    bool is_draft = false;
};

static std::vector<SeqFileEntry> parse_cactus_seqfile(const std::string& seqfile_path, std::string& out_tree) {
    std::ifstream in(seqfile_path);
    if (!in) throw std::runtime_error("Cannot open seqFile: " + seqfile_path);
    std::vector<SeqFileEntry> entries;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        size_t p0 = line.find_first_not_of(" \t");
        if (p0 == std::string::npos) continue;
        line = line.substr(p0);
        if (line[0] == '#') continue;
        if (line[0] == '(' && entries.empty()) {
            out_tree = line;
            continue;
        }
        std::istringstream iss(line);
        SeqFileEntry e;
        if (!(iss >> e.name >> e.path)) continue;
        if (!e.name.empty() && e.name[0] == '*') {
            e.name = e.name.substr(1);
            e.is_draft = false;
        }
        std::string extra1, extra2;
        if (iss >> extra1) {
            e.clade = extra1;
            if (iss >> extra2) {
                e.is_draft = (extra2 == "1" || extra2 == "true" || extra2 == "draft");
            }
        } else {
            e.clade = e.name;
        }
        if (!fs::exists(e.path)) {
            fs::path rel = fs::path(seqfile_path).parent_path() / e.path;
            if (fs::exists(rel)) e.path = rel.string();
        }
        entries.push_back(std::move(e));
    }
    return entries;
}

static void print_usage(const char* prog) {
    std::cerr
        << "NeoWGA v3.0 — Reference-Free & Tree-Free Pan-Pillar Locus-MST POA Aligner\n"
        << "Usage:\n"
        << "  1. Full Multi-Genome Alignment (accepts Cactus seqFile; species-order invariant!):\n"
        << "       " << prog << " run <seqFile.txt> <out_prefix> [--cpu] [-t <threads>] [--cache-dir <dir>] [--nwa-only] [--ref <sp>] [--v25]\n"
        << "  2. Precompile Single Genome (.fa / .fa.gz -> .avian3b):\n"
        << "       " << prog << " prep <genome.fa[.gz]> <out.avian3b> --name <sp> [--clade <cl>] [--draft] [-t <threads>]\n"
        << "  3. Instant Random-Access Locus Slice (<1 ms on .nwa or legacy .avmsa):\n"
        << "       " << prog << " query <in.nwa|in.avmsa> <species>:<contig>:<start>-<end> [--maf <in.maf>]\n"
        << "  4. Multi-Viewpoint MAF Projection & Pairwise Export from .nwa (or legacy .avmsa):\n"
        << "       " << prog << " export <in.nwa> <out.maf> [--ref <species|any>] [-t <threads>]\n"
        << "       " << prog << " export <in.nwa> <out.maf> --pair <spA> <spB> [-t <threads>]\n"
        << "       " << prog << " export <in.nwa> <out_dir> --all-pairs [-t <threads>]\n";
}

static int cmd_prep(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string in_fa = argv[2];
    std::string out_bdl = argv[3];
    std::string name = fs::path(in_fa).stem().string();
    if (name.size() > 3 && name.substr(name.size() - 3) == ".fa") name.resize(name.size() - 3);
    std::string clade = name;
    bool is_draft = false;
    int threads = omp_get_max_threads();

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--name" && i + 1 < argc) name = argv[++i];
        else if (a == "--clade" && i + 1 < argc) clade = argv[++i];
        else if (a == "--draft") is_draft = true;
        else if (a == "-t" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }
    omp_set_num_threads(threads);

    bool legacy_2b = (out_bdl.size() > 8 && out_bdl.substr(out_bdl.size() - 8) == ".avian2b");
    auto t0 = std::chrono::steady_clock::now();
    if (legacy_2b) {
        avian::Genome g = avian::load_genome_streaming_fasta(in_fa, 0, name, clade, is_draft);
        if (g.contigs.size() > 2500) g.is_draft = true;
        int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
        g.auto_softmask_repeats(16, base_thresh);
        avian::GenomeSketch sk = avian::build_genome_sketch(g);
        auto anchors = avian::extract_single_copy_pan_anchors(g);
        avian::save_avian2b(out_bdl, g, sk, anchors);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA prep .avian2b] " << name << " (" << (g.total_bp / 1e6) << " Mb, "
                  << g.contigs.size() << " contigs) -> " << out_bdl << " ("
                  << (fs::file_size(out_bdl) / 1e6) << " MB, " << anchors.size() << " anchors) in "
                  << std::fixed << std::setprecision(2) << sec << "s\n";
    } else {
        avian::Genome g = avian::load_genome_streaming_fasta_packed(in_fa, 0, name, clade, is_draft);
        int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
        g.auto_softmask_repeats_packed(base_thresh);
        avian::GenomeSketch sk = avian::build_genome_sketch(g);
        double dup_frac = 0.0;
        auto anchors = avian::extract_single_copy_pan_anchors_packed(g, &dup_frac);
        g.compute_assembly_qc(dup_frac);
        avian::save_avian3b(out_bdl, g, sk, anchors);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA v3.0 prep .avian3b] " << name << " (" << std::fixed << std::setprecision(2)
                  << (g.total_bp / 1e6) << " Mb, " << g.contigs.size() << " scafs, contig_N50="
                  << (g.qc.contig_n50 / 1000) << " kb, q=" << g.qc.quality_weight
                  << ") -> " << out_bdl << " (" << (fs::file_size(out_bdl) / 1e6) << " MB, "
                  << anchors.size() << " varint-anchors) in " << sec << "s\n";
    }
    return 0;
}

static std::string resolve_archive_path(const std::string& given_path) {
    if (fs::exists(given_path)) return given_path;
    fs::path p(given_path);
    if (p.extension() == ".avmsa") {
        fs::path alt = p;
        alt.replace_extension(".nwa");
        if (fs::exists(alt)) return alt.string();
    } else if (p.extension() == ".nwa") {
        fs::path alt = p;
        alt.replace_extension(".avmsa");
        if (fs::exists(alt)) return alt.string();
    }
    return given_path;
}

static int cmd_query(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string arch_path = resolve_archive_path(argv[2]);
    std::string region = argv[3];
    std::string maf_override;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--maf" && i + 1 < argc) maf_override = argv[++i];
    }

    size_t c1 = region.find(':');
    size_t c2 = region.rfind(':');
    if (c1 == std::string::npos || c2 == std::string::npos || c1 == c2) {
        throw std::runtime_error("Region format must be <species>:<contig>:<start>-<end>");
    }
    std::string sp = region.substr(0, c1);
    std::string ctg = region.substr(c1 + 1, c2 - c1 - 1);
    std::string coords = region.substr(c2 + 1);
    size_t dash = coords.find('-');
    if (dash == std::string::npos) throw std::runtime_error("Missing '-' in <start>-<end>");
    uint32_t qs = static_cast<uint32_t>(std::stoul(coords.substr(0, dash)));
    uint32_t qe = static_cast<uint32_t>(std::stoul(coords.substr(dash + 1)));

    auto t0 = std::chrono::steady_clock::now();
    std::string slice = avian::is_nwa_archive_file(arch_path)
        ? avian::query_nwa_locus(arch_path, sp, ctg, qs, qe)
        : avian::query_avmsa_locus(arch_path, maf_override, sp, ctg, qs, qe);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << slice;
    std::cerr << "[NeoWGA query] Retrieved locus " << region << " in " << std::fixed << std::setprecision(3) << ms << " ms\n";
    return 0;
}

static int cmd_export_or_reproject(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string arch_path = resolve_archive_path(argv[2]);
    std::string out_target = argv[3];
    std::string maf_override;
    std::string ref_sp;
    std::string pair_a, pair_b;
    bool all_pairs = false;
    int threads = omp_get_max_threads();

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref_sp = argv[++i];
        else if (a == "--pair" && i + 2 < argc) { pair_a = argv[++i]; pair_b = argv[++i]; }
        else if (a == "--all-pairs") all_pairs = true;
        else if (a == "--maf" && i + 1 < argc) maf_override = argv[++i];
        else if (a == "-t" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else throw std::runtime_error("Unknown or incomplete option in export/reproject: " + a);
    }
    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();

    if (avian::is_nwa_archive_file(arch_path)) {
        avian::MappedNwaArchive nwa(arch_path);
        if (!pair_a.empty()) {
            auto st = avian::export_nwa_pairwise(nwa, pair_a, pair_b, out_target);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA export --pair " << pair_a << " " << pair_b << "] Wrote " << st.blocks_written
                      << " pairwise blocks (" << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                      << " MB) -> " << out_target << " in " << sec << "s\n";
        } else if (all_pairs) {
            fs::create_directories(out_target);
            uint64_t total_files = 0, total_blocks = 0, total_bytes = 0;
            for (size_t i = 0; i < nwa.species.size(); ++i) {
                for (size_t j = i + 1; j < nwa.species.size(); ++j) {
                    std::string fn = (fs::path(out_target) / (nwa.species[i].name + "_vs_" + nwa.species[j].name + ".maf")).string();
                    auto st = avian::export_nwa_pairwise(nwa, nwa.species[i].name, nwa.species[j].name, fn);
                    ++total_files; total_blocks += st.blocks_written; total_bytes += st.out_bytes;
                }
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA export --all-pairs] Exported " << total_files << " pairwise MAF files ("
                      << total_blocks << " blocks, " << std::fixed << std::setprecision(2) << (total_bytes / 1e6)
                      << " MB) -> " << out_target << "/ in " << sec << "s\n";
        } else {
            std::string eff_ref = ref_sp.empty() ? "any" : ref_sp;
            auto st = avian::export_nwa_by_ref(nwa, eff_ref, out_target);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA export --ref " << eff_ref << "] Wrote " << st.blocks_written
                      << " blocks (" << st.flipped_minus_blocks << " '-' flipped, "
                      << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                      << " MB) -> " << out_target << " in " << sec << "s\n";
        }
        return 0;
    }

    int n_modes = (!ref_sp.empty() ? 1 : 0) + (!pair_a.empty() ? 1 : 0) + (all_pairs ? 1 : 0);
    if (n_modes != 1) {
        throw std::runtime_error("Legacy .avmsa requires --ref <species>, --pair <spA> <spB>, or --all-pairs");
    }
    avian::AvmsaLoadedHeader hdr = avian::load_avmsa_index(arch_path);
    std::string maf_path = maf_override.empty() ? hdr.stored_maf_path : maf_override;
    if (!fs::exists(maf_path)) {
        fs::path sibling = fs::path(arch_path).replace_extension(".maf");
        if (fs::exists(sibling)) maf_path = sibling.string();
    }
    avian::MappedMafReader reader(maf_path);
    if (!ref_sp.empty()) {
        auto st = avian::reproject_avmsa_by_ref(hdr, reader, ref_sp, out_target);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA reproject --ref " << ref_sp << "] Wrote " << st.blocks_written
                  << " blocks (" << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                  << " MB) -> " << out_target << " in " << sec << "s\n";
    } else if (!pair_a.empty()) {
        auto st = avian::extract_avmsa_pairwise_maf(hdr, reader, pair_a, pair_b, out_target);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA reproject --pair " << pair_a << " " << pair_b << "] Wrote " << st.blocks_written
                  << " blocks (" << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                  << " MB) -> " << out_target << " in " << sec << "s\n";
    } else if (all_pairs) {
        fs::create_directories(out_target);
        for (size_t i = 0; i < hdr.sp_names.size(); ++i) {
            for (size_t j = i + 1; j < hdr.sp_names.size(); ++j) {
                std::string fn = (fs::path(out_target) / (hdr.sp_names[i] + "_vs_" + hdr.sp_names[j] + ".maf")).string();
                avian::extract_avmsa_pairwise_maf(hdr, reader, hdr.sp_names[i], hdr.sp_names[j], fn);
            }
        }
    }
    return 0;
}

static int cmd_run_v25_legacy(
    const std::vector<SeqFileEntry>& entries,
    const std::string& out_prefix,
    bool use_gpu,
    int threads,
    const std::string& cache_dir,
    bool legacy_on2
) {
    size_t N = entries.size();
    std::vector<avian::PrecompiledGenomeBundle> bundles(N);
    auto t_start = std::chrono::steady_clock::now();
    double prep_new_sec = 0.0, load_2b_sec = 0.0;

    for (size_t i = 0; i < N; ++i) {
        const auto& e = entries[i];
        bool is_already_2b = (e.path.size() > 8 && e.path.substr(e.path.size() - 8) == ".avian2b");
        std::string cache_2b = cache_dir.empty() ? "" : (cache_dir + "/" + e.name + ".avian2b");
        if (is_already_2b) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian2b_deferred_seq(e.path, static_cast<int>(i));
            bundles[i].genome.name = e.name;
            load_2b_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        } else if (!cache_2b.empty() && fs::exists(cache_2b) && fs::file_size(cache_2b) > 1024) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian2b_deferred_seq(cache_2b, static_cast<int>(i));
            load_2b_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        } else {
            auto tp0 = std::chrono::steady_clock::now();
            avian::Genome g = avian::load_genome_streaming_fasta(e.path, static_cast<int>(i), e.name, e.clade, e.is_draft);
            if (g.contigs.size() > 2500) g.is_draft = true;
            int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
            g.auto_softmask_repeats(16, base_thresh);
            avian::GenomeSketch sk = avian::build_genome_sketch(g);
            auto anchors = avian::extract_single_copy_pan_anchors(g);
            if (!cache_2b.empty()) avian::save_avian2b(cache_2b, g, sk, anchors);
            bundles[i].genome = std::move(g);
            bundles[i].sketch = std::move(sk);
            bundles[i].anchors = std::move(anchors);
            prep_new_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        }
    }

    auto t_s1_0 = std::chrono::steady_clock::now();
    auto div_mat = avian::build_divergence_model(bundles, legacy_on2);
    size_t n_pillars = 0;
    double deferred_seq_sec = 0.0;
    auto maps = avian::build_sparse_synteny_graph(bundles, div_mat, n_pillars, &deferred_seq_sec);
    load_2b_sec += deferred_seq_sec;
    std::vector<avian::Genome> genomes(N);
    for (size_t i = 0; i < N; ++i) {
        genomes[i] = std::move(bundles[i].genome);
        bundles[i].release_anchors();
    }
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> exact_cov(N);
    for (size_t i = 0; i < N; ++i) exact_cov[i].resize(genomes[i].contigs.size());
    uint32_t next_blk_id = 0;
    auto syn_blocks = avian::decompose_synteny_blocks_for_range(genomes, maps, div_mat, 0, 1, exact_cov, next_blk_id);
    double synteny_sec = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s1_0).count() - deferred_seq_sec);

    size_t clades_formed = 0, consensus_refined = 0;
    avian::apply_clade_ancestral_consensus_boost(genomes, syn_blocks, div_mat, clades_formed, consensus_refined);
    double gpu_up_sec = 0.0, gpu_kern_sec = 0.0;
    auto t_s2b_0 = std::chrono::steady_clock::now();
    auto block_edges = avian::align_all_synteny_blocks(genomes, syn_blocks, div_mat, use_gpu, gpu_up_sec, gpu_kern_sec, nullptr);
    avian::rescue_unplaced_short_contigs_pass15(genomes, div_mat, syn_blocks, block_edges, next_blk_id);
    double block_align_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s2b_0).count();

    if (N > 2) {
        auto t_c0 = std::chrono::steady_clock::now();
        avian::accumulate_exact_aligned_coverage(genomes, syn_blocks, block_edges, exact_cov);
        auto casc_blocks = avian::decompose_synteny_blocks_for_range(genomes, maps, div_mat, 1, N, exact_cov, next_blk_id);
        if (!casc_blocks.empty()) {
            double gup2 = 0.0, gk2 = 0.0;
            auto casc_edges = avian::align_all_synteny_blocks(genomes, casc_blocks, div_mat, use_gpu, gup2, gk2, nullptr);
            for (auto& cb : casc_blocks) syn_blocks.push_back(std::move(cb));
            for (auto& ce : casc_edges)  block_edges.push_back(std::move(ce));
        }
        block_align_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
    }
    maps = avian::SparseSyntenyGraph{};
    std::string out_maf = out_prefix + ".maf", out_avmsa = out_prefix + ".avmsa";
    std::string out_json = out_prefix + ".stats.json";
    double msa_sec = 0.0, exp_sec = 0.0;
    size_t n_blocks = syn_blocks.size();
    avian::stream_build_and_export_maf_avmsa(out_maf, out_avmsa, genomes, syn_blocks, block_edges, legacy_on2, msa_sec, exp_sec);
    auto t_end = std::chrono::steady_clock::now();
    double total_wall_sec = std::chrono::duration<double>(t_end - t_start).count();
    double core_wga_sec = synteny_sec + block_align_sec + msa_sec;
    double warm_e2e_sec = load_2b_sec + core_wga_sec + exp_sec;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;
    uint64_t maf_bytes = fs::exists(out_maf) ? fs::file_size(out_maf) : 0ull;
    uint64_t avmsa_bytes = fs::exists(out_avmsa) ? fs::file_size(out_avmsa) : 0ull;
    std::ofstream js(out_json);
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"software\": \"NeoWGA_v2.5\",\n"
       << "  \"architecture\": \"StarCascaded_SingleRef_galGal6\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"num_species\": " << N << ",\n"
       << "  \"synteny_blocks\": " << n_blocks << ",\n"
       << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n"
       << "  \"maf_size_mb\": " << (maf_bytes / 1e6) << ",\n"
       << "  \"avmsa_size_mb\": " << (avmsa_bytes / 1e6) << ",\n"
       << "  \"timings_sec\": {\n"
       << "    \"prep_cold_fasta_sec\": " << prep_new_sec << ",\n"
       << "    \"load_avian2b_sec\": " << load_2b_sec << ",\n"
       << "    \"synteny_sec\": " << synteny_sec << ",\n"
       << "    \"block_align_sec\": " << block_align_sec << ",\n"
       << "    \"msa_sec\": " << msa_sec << ",\n"
       << "    \"export_sec\": " << exp_sec << ",\n"
       << "    \"core_wga_msa_sec\": " << core_wga_sec << ",\n"
       << "    \"warm_end_to_end_sec\": " << warm_e2e_sec << ",\n"
       << "    \"total_wall_sec\": " << total_wall_sec << "\n"
       << "  }\n"
       << "}\n";
    js.close();
    std::cout << "[NeoWGA v2.5] Done in " << total_wall_sec << "s (Core=" << core_wga_sec
              << "s) | Peak RSS=" << peak_rss_mb << " MB\n";
    return 0;
}

// ============================================================================
// NeoWGA v3.0 Main Runner:
//   - Canonically sorts species by name (100% permutation-invariant!)
//   - Uses `.avian3b` 2-bit packed sequences + 4,096-bucket varint anchors
//   - Streams Macro-Corridors -> `SyntenyRoomV3` -> `Locus-MST` + Residual Peeling
//     directly into `.nwa` Compressed Archive (+ streaming `.maf` unless `--nwa-only`)
// ============================================================================
static int cmd_run(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string seqfile = argv[2];
    std::string out_prefix = argv[3];
    bool use_gpu = false;
    bool run_v25 = false;
    bool nwa_only = false;
    std::string proj_ref_sp;
    int threads = omp_get_max_threads();
    std::string cache_dir;
    bool legacy_on2 = false;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu") use_gpu = true;
        else if (a == "--cpu") use_gpu = false;
        else if (a == "--v25") run_v25 = true;
        else if (a == "--nwa-only") nwa_only = true;
        else if (a == "--emit-maf") nwa_only = false;
        else if (a == "--ref" && i + 1 < argc) proj_ref_sp = argv[++i];
        else if (a == "-t" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--legacy-on2") legacy_on2 = true;
    }
    omp_set_num_threads(threads);

    std::string guide_tree;
    auto entries = parse_cactus_seqfile(seqfile, guide_tree);
    if (entries.size() < 2) {
        throw std::runtime_error("Need at least 2 genomes in seqFile: " + seqfile);
    }

    if (!cache_dir.empty()) fs::create_directories(cache_dir);
    if (fs::path(out_prefix).has_parent_path()) {
        fs::create_directories(fs::path(out_prefix).parent_path());
    }

    if (run_v25) {
        return cmd_run_v25_legacy(entries, out_prefix, use_gpu, threads, cache_dir, legacy_on2);
    }

    // 1. Canonical Species Ordering: guarantees 100% identical `.nwa` SHA-256 regardless of seqFile line order!
    std::sort(entries.begin(), entries.end(), [](const SeqFileEntry& a, const SeqFileEntry& b) {
        return a.name < b.name;
    });

    const size_t N = entries.size();
    std::vector<avian::PrecompiledGenomeBundle> bundles(N);
    auto t_start = std::chrono::steady_clock::now();
    double prep_new_sec = 0.0;
    double load_bdl_sec = 0.0;

    for (size_t i = 0; i < N; ++i) {
        const auto& e = entries[i];
        bool direct_bdl = (e.path.size() > 8 &&
            (e.path.substr(e.path.size() - 8) == ".avian3b" || e.path.substr(e.path.size() - 8) == ".avian2b"));
        std::string cache_3b = cache_dir.empty() ? "" : (cache_dir + "/" + e.name + ".avian3b");
        std::string cache_2b = cache_dir.empty() ? "" : (cache_dir + "/" + e.name + ".avian2b");

        if (direct_bdl) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_bundle_auto_deferred(e.path, static_cast<int>(i));
            bundles[i].genome.name = e.name;
            load_bdl_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        } else if (!cache_3b.empty() && fs::exists(cache_3b) && fs::file_size(cache_3b) > 1024) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian3b_deferred_seq(cache_3b, static_cast<int>(i));
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            load_bdl_sec += dt;
            std::cout << "[Stage 0 Load .avian3b] " << e.name << " (" << std::fixed << std::setprecision(2)
                      << (bundles[i].genome.total_bp / 1e6) << " Mb, " << bundles[i].genome.contigs.size()
                      << " scafs, q=" << bundles[i].genome.qc.quality_weight << ", "
                      << bundles[i].mmap_anc_count << " varint-anchors) in " << dt << "s\n";
        } else if (!cache_2b.empty() && fs::exists(cache_2b) && fs::file_size(cache_2b) > 1024) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian2b_deferred_seq(cache_2b, static_cast<int>(i));
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            load_bdl_sec += dt;
            std::cout << "[Stage 0 Load .avian2b->packed] " << e.name << " (" << std::fixed << std::setprecision(2)
                      << (bundles[i].genome.total_bp / 1e6) << " Mb, " << bundles[i].genome.contigs.size()
                      << " scafs) in " << dt << "s\n";
        } else {
            auto tp0 = std::chrono::steady_clock::now();
            avian::Genome g = avian::load_genome_streaming_fasta_packed(e.path, static_cast<int>(i), e.name, e.clade, e.is_draft);
            int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
            g.auto_softmask_repeats_packed(base_thresh);
            avian::GenomeSketch sk = avian::build_genome_sketch(g);
            double dup_frac = 0.0;
            auto anchors = avian::extract_single_copy_pan_anchors_packed(g, &dup_frac);
            g.compute_assembly_qc(dup_frac);
            if (!cache_3b.empty()) {
                avian::save_avian3b(cache_3b, g, sk, anchors);
                bundles[i] = avian::load_avian3b_deferred_seq(cache_3b, static_cast<int>(i));
                // Move already-packed sequences across so we don't even re-read sequences from disk!
                bundles[i].genome = std::move(g);
                bundles[i].deferred_2b_path.clear();
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_lens);
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_file_offs);
            } else {
                bundles[i].genome = std::move(g);
                bundles[i].sketch = std::move(sk);
                bundles[i].anchors = std::move(anchors);
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            prep_new_sec += dt;
            std::cout << "[Stage 0 Prep .avian3b] " << e.name << " (" << std::fixed << std::setprecision(2)
                      << (bundles[i].genome.total_bp / 1e6) << " Mb, " << bundles[i].genome.contigs.size()
                      << " scafs, contig_N50=" << (bundles[i].genome.qc.contig_n50 / 1000) << " kb, q="
                      << bundles[i].genome.qc.quality_weight << ", "
                      << (bundles[i].is_avian3b ? bundles[i].mmap_anc_count : bundles[i].anchors.size())
                      << " anchors) compiled in " << dt << "s\n";
        }
    }

    // 2. Stage 1: Symmetric Pan-Pillar Synteny Graph & Macro-Corridor Schedule
    auto t_s1_0 = std::chrono::steady_clock::now();
    auto div_mat = avian::build_divergence_model_v3(bundles);
    size_t n_pillars = 0;
    double deferred_seq_sec = 0.0;
    auto maps = avian::build_v3_pan_synteny_graph(bundles, div_mat, n_pillars, &deferred_seq_sec);
    load_bdl_sec += deferred_seq_sec;
    const size_t n_sparse_edges = maps.num_undirected_edges;
    const size_t n_medoids = div_mat.medoids.size();

    std::vector<avian::Genome> genomes(N);
    for (size_t i = 0; i < N; ++i) {
        genomes[i] = std::move(bundles[i].genome);
        bundles[i].release_anchors();
    }
    std::vector<avian::PrecompiledGenomeBundle>().swap(bundles);

    auto corridors = avian::build_pan_corridor_schedule_v3(genomes, maps, div_mat);
    auto t_s1_1 = std::chrono::steady_clock::now();
    double synteny_sec = std::max(0.0, std::chrono::duration<double>(t_s1_1 - t_s1_0).count() - deferred_seq_sec);

    std::cout << "[Stage 1 Pan-Pillar Graph] mode=ReferenceFree_v3, medoids=" << n_medoids
              << ", edges=" << n_sparse_edges << ", pillars=" << n_pillars
              << ", macro_corridors=" << corridors.size() << " in "
              << std::fixed << std::setprecision(2) << synteny_sec << "s" << std::endl;

    // 3. Stage 2 & 3: Macro-Corridor Streaming `Locus-MST` + Residual Peeling POA -> `.nwa`!
    std::string out_nwa     = out_prefix + ".nwa";
    std::string pre_nwa     = out_prefix + ".nwa.pre";
    std::string out_maf     = out_prefix + ".maf";
    std::string out_json    = out_prefix + ".stats.json";

    avian::NwaArchiveStreamingWriter nwa_writer(pre_nwa, genomes, false);

    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> exact_cov(N);
    std::vector<std::vector<size_t>> cov_next_cap(N);
    for (size_t s = 0; s < N; ++s) {
        exact_cov[s].resize(genomes[s].contigs.size());
        cov_next_cap[s].assign(genomes[s].contigs.size(), 4096u);
    }

    auto hole_hosts = avian::elect_ortholog_hole_hosts_v31(genomes, div_mat);
    std::vector<std::array<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>, 2>> pair_host_cov(N);
    for (size_t s = 0; s < N; ++s) {
        for (size_t sl = 0; sl < 2u; ++sl) {
            int h_sp = hole_hosts[s][sl];
            if (h_sp >= 0) pair_host_cov[s][sl].resize(genomes[static_cast<size_t>(h_sp)].contigs.size());
        }
    }

    auto compact_iv_vec = [](std::vector<std::pair<uint32_t, uint32_t>>& ivs) {
        if (ivs.size() <= 1u) return;
        std::sort(ivs.begin(), ivs.end());
        size_t w = 0;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= ivs[w].second) ivs[w].second = std::max(ivs[w].second, ivs[i].second);
            else ivs[++w] = ivs[i];
        }
        ivs.resize(w + 1u);
    };

    uint32_t next_room_id = 0;
    uint64_t total_rooms_run = 0;
    uint64_t total_maf_blocks = 0;
    uint64_t total_aln_cols = 0;
    uint64_t total_cons_cols = 0;
    uint64_t total_uce_cnt = 0;
    uint64_t total_uce_bp = 0;
    double room_poa_sec = 0.0;
    double export_sec = 0.0;

    using ExactCovVec3 = std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>;

    auto absorb_and_stream_rooms = [&](std::vector<avian::SyntenyRoomV3>& rooms, const ExactCovVec3& read_cov) {
        if (rooms.empty()) return;
        total_rooms_run += rooms.size();

        auto tr0 = std::chrono::steady_clock::now();
        std::vector<std::vector<avian::MafBlockRecord>> room_recs(rooms.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t ri = 0; ri < rooms.size(); ++ri) {
            avian::process_synteny_room_v3(genomes, div_mat, rooms[ri], read_cov, room_recs[ri]);
        }
        auto tr1 = std::chrono::steady_clock::now();
        room_poa_sec += std::chrono::duration<double>(tr1 - tr0).count();

        auto te0 = std::chrono::steady_clock::now();
        std::set<std::pair<int, int>> touched_ctgs;
        for (size_t ri = 0; ri < rooms.size(); ++ri) {
            auto& recs = room_recs[ri];
            if (recs.empty()) continue;
            for (const auto& rec : recs) {
                if (rec.rows.size() < 2u) continue;
                ++total_maf_blocks;
                total_aln_cols += rec.n_cols;
                total_cons_cols += rec.conserved_cols;
                size_t kw = rec.rows.size();
                if (rec.n_cols >= 50u && kw * 10u >= N * 7u && rec.conserved_cols * 100u >= rec.n_cols * 82u) {
                    ++total_uce_cnt;
                    total_uce_bp += (rec.rows[0].fwd_end - rec.rows[0].fwd_start);
                }
                for (const auto& r : rec.rows) {
                    auto& civ = exact_cov[static_cast<size_t>(r.sp)][static_cast<size_t>(r.ctg)];
                    civ.push_back({r.fwd_start, r.fwd_end});
                    touched_ctgs.insert({r.sp, r.ctg});
                    if (civ.size() >= cov_next_cap[static_cast<size_t>(r.sp)][static_cast<size_t>(r.ctg)]) {
                        compact_iv_vec(civ);
                        cov_next_cap[static_cast<size_t>(r.sp)][static_cast<size_t>(r.ctg)] = std::max<size_t>(4096u, civ.size() * 2u);
                    }
                }
                for (const auto& rs : rec.rows) {
                    const auto& hh = hole_hosts[static_cast<size_t>(rs.sp)];
                    for (size_t sl = 0; sl < 2u; ++sl) {
                        int h_sp = hh[sl];
                        if (h_sp < 0) continue;
                        for (const auto& rh : rec.rows) {
                            if (rh.sp == h_sp) {
                                pair_host_cov[static_cast<size_t>(rs.sp)][sl][static_cast<size_t>(rh.ctg)]
                                    .push_back({rh.fwd_start, rh.fwd_end});
                                break;
                            }
                        }
                    }
                }
            }
            nwa_writer.append_blocks(recs);
        }
        for (const auto& [sp, ctg] : touched_ctgs) {
            compact_iv_vec(exact_cov[static_cast<size_t>(sp)][static_cast<size_t>(ctg)]);
        }
        auto te1 = std::chrono::steady_clock::now();
        export_sec += std::chrono::duration<double>(te1 - te0).count();
    };

    auto run_corridor_tier_range = [&](size_t range_beg, size_t range_end, std::vector<uint8_t>& active_swept) {
        size_t c_idx = range_beg;
        while (c_idx < range_end) {
            int cur_sp = corridors[c_idx].anchor_sp;
            size_t sp_end = c_idx + 1u;
            while (sp_end < range_end && corridors[sp_end].anchor_sp == cur_sp) {
                ++sp_end;
            }
            // Snapshot `wave_cov` at the start of `cur_sp`'s wave so 2,048-room streaming chunks are 100%
            // chunk-size invariant and never cannibalize sibling rooms mid-wave while keeping Peak RSS bounded!
            const ExactCovVec3 wave_cov = exact_cov;
            std::vector<avian::SyntenyRoomV3> wave_rooms;
            wave_rooms.reserve(2560u);
            size_t sub_beg = c_idx;
            while (sub_beg < sp_end) {
                size_t sub_end = std::min(sp_end, sub_beg + 64u);
                auto t_m0 = std::chrono::steady_clock::now();
                auto batch = avian::materialize_corridor_rooms_v3(
                    genomes, maps, div_mat, corridors, sub_beg, sub_end, wave_cov, active_swept, next_room_id
                );
                synteny_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_m0).count();
                for (auto& r : batch) wave_rooms.push_back(std::move(r));
                while (wave_rooms.size() >= 2048u) {
                    std::vector<avian::SyntenyRoomV3> sub_chunk(
                        std::make_move_iterator(wave_rooms.begin()),
                        std::make_move_iterator(wave_rooms.begin() + 2048u)
                    );
                    wave_rooms.erase(wave_rooms.begin(), wave_rooms.begin() + 2048u);
                    absorb_and_stream_rooms(sub_chunk, wave_cov);
                }
                sub_beg = sub_end;
            }
            if (!wave_rooms.empty()) {
                absorb_and_stream_rooms(wave_rooms, wave_cov);
                std::vector<avian::SyntenyRoomV3>().swap(wave_rooms);
            }
            active_swept[static_cast<size_t>(cur_sp)] = 1u;
#if defined(__GLIBC__)
            ::malloc_trim(0);
#endif
            c_idx = sp_end;
        }
    };

    // Phase A: Reference-Free Pan-Pillar Macro-Corridor Waves!
    std::vector<uint8_t> swept_sp(N, 0u);
    run_corridor_tier_range(0u, corridors.size(), swept_sp);

    // Phase B: Clade-Sister + Top-Backbone Co-Clustered Short Draft Contig Placement!
    auto t_r0 = std::chrono::steady_clock::now();
    const ExactCovVec3 phase_b_cov = exact_cov;
    auto rescued_rooms = avian::build_clade_sister_short_contig_rooms_v3(
        genomes, maps, div_mat, phase_b_cov, next_room_id
    );
    size_t n_rescued_short = rescued_rooms.size();
    synteny_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
    for (size_t ro = 0; ro < rescued_rooms.size(); ro += 2048u) {
        size_t re = std::min(rescued_rooms.size(), ro + 2048u);
        std::vector<avian::SyntenyRoomV3> rchunk(
            std::make_move_iterator(rescued_rooms.begin() + static_cast<ptrdiff_t>(ro)),
            std::make_move_iterator(rescued_rooms.begin() + static_cast<ptrdiff_t>(re))
        );
        absorb_and_stream_rooms(rchunk, phase_b_cov);
    }
    std::vector<avian::SyntenyRoomV3>().swap(rescued_rooms);

    // Phase C: Paralog-Guarded Unaligned Ortholog Hole Rescue across >= 95 kb scaffolds!
    auto t_c0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < N; ++s) {
        for (auto& ivs : exact_cov[s]) compact_iv_vec(ivs);
        for (size_t sl = 0; sl < 2u; ++sl) {
            for (auto& ivs : pair_host_cov[s][sl]) compact_iv_vec(ivs);
        }
    }
    const ExactCovVec3 phase_c_cov = exact_cov;
    auto hole_rooms = avian::build_unaligned_ortholog_hole_rooms_v31(
        genomes, maps, hole_hosts, phase_c_cov, pair_host_cov, next_room_id
    );
    size_t n_rescued_holes = hole_rooms.size();
    synteny_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
    for (size_t ro = 0; ro < hole_rooms.size(); ro += 2048u) {
        size_t re = std::min(hole_rooms.size(), ro + 2048u);
        std::vector<avian::SyntenyRoomV3> hchunk(
            std::make_move_iterator(hole_rooms.begin() + static_cast<ptrdiff_t>(ro)),
            std::make_move_iterator(hole_rooms.begin() + static_cast<ptrdiff_t>(re))
        );
        absorb_and_stream_rooms(hchunk, phase_c_cov);
    }
    std::vector<avian::SyntenyRoomV3>().swap(hole_rooms);
    std::vector<std::array<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>, 2>>().swap(pair_host_cov);
    n_rescued_short += n_rescued_holes;

    maps = avian::SparseSyntenyGraph{};
    for (auto& g : genomes) {
        for (auto& c : g.contigs) c.softmask.free_memory();
    }
    // Compute exact per-species aligned bp from `exact_cov`, then free `exact_cov` before `.nwa` reconciliation!
    std::vector<uint64_t> sp_aligned_bp(N, 0ull);
    std::vector<double> sp_aligned_pct(N, 0.0);
    for (size_t s = 0; s < N; ++s) {
        uint64_t cov = 0;
        for (auto& ivs : exact_cov[s]) {
            compact_iv_vec(ivs);
            for (const auto& [u, v] : ivs) if (v > u) cov += (v - u);
        }
        sp_aligned_bp[s] = cov;
        sp_aligned_pct[s] = genomes[s].total_bp > 0
            ? (100.0 * static_cast<double>(cov) / static_cast<double>(genomes[s].total_bp))
            : 0.0;
    }
    ExactCovVec3().swap(exact_cov);
#if defined(__GLIBC__)
    ::malloc_trim(0);
#endif

    auto t_fin0 = std::chrono::steady_clock::now();
    (void)nwa_writer.finalize();
    auto stitch_st = avian::reconcile_and_stitch_nwa_archive(pre_nwa, out_nwa, &genomes);
    std::remove(pre_nwa.c_str());

    uint64_t nwa_bytes = stitch_st.nwa_bytes;
    total_maf_blocks = stitch_st.final_blocks;
    total_aln_cols   = stitch_st.final_aln_cols;
    total_cons_cols  = stitch_st.final_cons_cols;
    total_uce_cnt    = stitch_st.final_uce_cnt;
    total_uce_bp     = stitch_st.final_uce_bp;

    uint64_t maf_bytes = 0;
    if (!nwa_only) {
        avian::MappedNwaArchive nwa_rd(out_nwa);
        auto exp_st = avian::export_nwa_by_ref(nwa_rd, proj_ref_sp.empty() ? "any" : proj_ref_sp, out_maf);
        maf_bytes = exp_st.out_bytes;
    }
    export_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fin0).count();
    auto t_end = std::chrono::steady_clock::now();

    double core_wga_sec = synteny_sec + room_poa_sec;
    double warm_e2e_sec = load_bdl_sec + core_wga_sec + export_sec;
    double total_wall_sec = std::chrono::duration<double>(t_end - t_start).count();

    uint64_t total_input_bp = 0;
    for (const auto& g : genomes) total_input_bp += g.total_bp;

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;

    std::ofstream js(out_json);
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"software\": \"NeoWGA_v3.1\",\n"
       << "  \"architecture\": \"ReferenceFree_PanPillar_LocusMST_POA_TransitiveRowStitch\",\n"
       << "  \"backend\": \"CPU_AVX512\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"num_species\": " << N << ",\n"
       << "  \"clade_medoids\": " << n_medoids << ",\n"
       << "  \"sparse_synteny_edges\": " << n_sparse_edges << ",\n"
       << "  \"all_pairs_edges_would_be\": " << (N * (N - 1) / 2) << ",\n"
       << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n"
       << "  \"total_input_bp\": " << total_input_bp << ",\n"
       << "  \"macro_corridors\": " << corridors.size() << ",\n"
       << "  \"synteny_rooms\": " << total_rooms_run << ",\n"
       << "  \"rescued_short_contigs\": " << n_rescued_short << ",\n"
       << "  \"stitched_species_rows\": " << stitch_st.stitched_rows << ",\n"
       << "  \"absorbed_patch_blocks\": " << stitch_st.absorbed_blocks << ",\n"
       << "  \"timings_sec\": {\n"
       << "    \"prep_cold_fasta_sec\": " << prep_new_sec << ",\n"
       << "    \"load_avian3b_sec\": " << load_bdl_sec << ",\n"
       << "    \"stage1_pan_pillar_partition_sec\": " << synteny_sec << ",\n"
       << "    \"stage2_3_locus_mst_poa_sec\": " << room_poa_sec << ",\n"
       << "    \"export_nwa_maf_sec\": " << export_sec << ",\n"
       << "    \"core_wga_msa_sec\": " << core_wga_sec << ",\n"
       << "    \"warm_end_to_end_sec\": " << warm_e2e_sec << ",\n"
       << "    \"total_wall_sec\": " << total_wall_sec << "\n"
       << "  },\n"
       << "  \"msa_summary\": {\n"
       << "    \"maf_blocks\": " << total_maf_blocks << ",\n"
       << "    \"total_alignment_columns\": " << total_aln_cols << ",\n"
       << "    \"conserved_columns\": " << total_cons_cols << ",\n"
       << "    \"ultraconserved_elements_count\": " << total_uce_cnt << ",\n"
       << "    \"ultraconserved_elements_bp\": " << total_uce_bp << ",\n"
       << "    \"nwa_archive_mb\": " << (nwa_bytes / 1e6) << ",\n"
       << "    \"maf_size_mb\": " << (maf_bytes / 1e6) << "\n"
       << "  },\n"
       << "  \"per_species_coverage\": [\n";
    for (size_t s = 0; s < N; ++s) {
        js << "    {\"name\": \"" << genomes[s].name << "\", \"total_bp\": " << genomes[s].total_bp
           << ", \"contigs\": " << genomes[s].contigs.size()
           << ", \"contig_n50\": " << genomes[s].qc.contig_n50
           << ", \"quality_weight\": " << genomes[s].qc.quality_weight
           << ", \"is_draft\": " << (genomes[s].is_draft ? "true" : "false")
           << ", \"aligned_bp\": " << sp_aligned_bp[s]
           << ", \"aligned_mb\": " << (sp_aligned_bp[s] / 1e6)
           << ", \"aligned_pct\": " << sp_aligned_pct[s] << "}"
           << (s + 1 < N ? "," : "") << "\n";
    }
    js << "  ],\n  \"clade_medoid_names\": [";
    for (size_t m = 0; m < div_mat.medoids.size(); ++m) {
        js << "\"" << genomes[static_cast<size_t>(div_mat.medoids[m])].name << "\""
           << (m + 1 < div_mat.medoids.size() ? ", " : "");
    }
    js << "]\n}\n";
    js.close();

    std::cout << "\n================ NeoWGA v3.1 Reference-Free Summary (" << N << " Species, "
              << std::fixed << std::setprecision(2) << (total_input_bp / 1e6) << " Mb) ================\n"
              << "  Core WGA+POA Time : " << core_wga_sec << "s (Partition=" << synteny_sec
              << "s, LocusMST+POA=" << room_poa_sec << "s, Stitch+Export=" << export_sec
              << "s) | Peak RSS=" << peak_rss_mb << " MB\n"
              << "  Pan-Pillar Graph  : " << n_sparse_edges << " edges (" << n_medoids
              << " Backbone Medoids), " << corridors.size() << " Corridors -> " << total_rooms_run
              << " Rooms (+" << n_rescued_short << " short contigs, +" << stitch_st.stitched_rows
              << " stitched rows, -" << stitch_st.absorbed_blocks << " absorbed blocks)\n"
              << "  Archive Output    : " << total_maf_blocks << " blocks -> " << (nwa_bytes / 1e6)
              << " MB .nwa" << (nwa_only ? "" : (" + " + std::to_string(maf_bytes / 1e6) + " MB .maf")) << "\n"
              << "  Conserved Columns : " << total_cons_cols << " / " << total_aln_cols
              << ", Pan-Avian UCEs=" << total_uce_cnt << " (" << (total_uce_bp / 1e3) << " kb)\n";
    size_t print_sp = std::min<size_t>(N, 12u);
    for (size_t s = 0; s < print_sp; ++s) {
        std::cout << "  - " << std::setw(12) << std::left << genomes[s].name
                  << ": " << std::setw(8) << std::right << (sp_aligned_bp[s] / 1e6)
                  << " / " << std::setw(8) << (genomes[s].total_bp / 1e6) << " Mb ("
                  << std::setprecision(2) << sp_aligned_pct[s] << "%, q=" << genomes[s].qc.quality_weight << ")\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) { print_usage(argv[0]); return 1; }
        std::string sub = argv[1];
        if (sub == "prep") return cmd_prep(argc, argv);
        if (sub == "query") return cmd_query(argc, argv);
        if (sub == "export" || sub == "reproject" || sub == "project") return cmd_export_or_reproject(argc, argv);
        if (sub == "run") return cmd_run(argc, argv);
        print_usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[NeoWGA ERROR] " << ex.what() << "\n";
        return 2;
    }
}
