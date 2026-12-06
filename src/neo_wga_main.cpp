// ============================================================================
// NeoWGA v4.0 — First-Principles Probabilistic Pangenome Quotient Graph Aligner
//   - Stage 0 (`prep`): `.avian4b` 3-Alphabet Guaranteed-Density Open Syncmers
//                       (Exact 21-bp + R/Y 24-bp + Unannotated 6-Frame 15-Class AA)
//                       with `1 <= copy_mult <= 8` & endogenous UCE flags
//   - Stage 1 (`quotient`): Global Bidirected Quotient Graph Decomposer +
//                           Topological Intron-Collapsed Retro-Pseudogene Excision +
//                           Native `1-to-Many` Co-Ortholog Retention (`copy_rank = 0..2`)
//   - Stage 2 (`pog-2pass`): Dynamic Local NJ Gene Tree `T(x)` + Continuous
//                            Felsenstein Ancestral POG + Global `PanProfileIndexV4`
//                            Top-Down Rescue (single-exon contigs & twilight holes)
//   - Stage 3 (`wfa-mea-nwg`): Dual-Gear `BiAffineWFAV4` + Codon/Splice/GC/CpG
//                              Forward-Backward Posterior MEA (`P < 0.50` bubbles) ->
//                              Parallel-ZSTD `.nwg` Graph Archive (`MAF` & `GFA v1.1`)
//   - Legacy modes preserved for A/B benchmarking: `--v31` (`v3.1`) and `--v25` (`v2.5`)
// ============================================================================

#include "prob_ancestral_pog_v4.hpp"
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
        << "NeoWGA v4.0 — First-Principles Probabilistic Pangenome Quotient Graph Aligner\n"
        << "Usage:\n"
        << "  1. Full Multi-Genome Alignment (100% reference-free, prior-tree-free & SHA-256 permutation-invariant):\n"
        << "       " << prog << " run <seqFile.txt> <out_prefix> [--cpu] [-t <threads>] [--cache-dir <dir>] [--nwg-only] [--ref <sp>] [--max-copies <1|3>] [--include-ancestral] [--sparse-topology] [--phys-scale <s>] [--v31 | --v25]\n"
        << "  2. Precompile Single Genome (.fa / .fa.gz -> .avian4b [default] or .avian3b/.avian2b):\n"
        << "       " << prog << " prep <genome.fa[.gz]> <out.avian4b> --name <sp> [--clade <cl>] [--draft] [-t <threads>]\n"
        << "  3. Instant Random-Access Locus Slice (<5 ms on .nwg / .nwa / .avmsa; MAF or GFA v1.1):\n"
        << "       " << prog << " query <in.nwg|in.nwa> <species>:<contig>:<start>-<end> [--gfa]\n"
        << "  4. Multi-Viewpoint MAF Projection & Pairwise Export from .nwg (or .nwa / .avmsa):\n"
        << "       " << prog << " export <in.nwg> <out.maf> [--ref <species|any>] [--max-copies <1|3>] [--include-ancestral] [-t <threads>]\n"
        << "       " << prog << " export <in.nwg> <out.maf> --pair <spA> <spB> [--max-copies <1|3>] [-t <threads>]\n"
        << "       " << prog << " export <in.nwg> <out_dir> --all-pairs [-t <threads>]\n";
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
    bool legacy_3b = (out_bdl.size() > 8 && out_bdl.substr(out_bdl.size() - 8) == ".avian3b");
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
    } else if (legacy_3b) {
        avian::Genome g = avian::load_genome_streaming_fasta_packed(in_fa, 0, name, clade, is_draft);
        int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
        g.auto_softmask_repeats_packed(base_thresh);
        avian::GenomeSketch sk = avian::build_genome_sketch(g);
        double dup_frac = 0.0;
        auto anchors = avian::extract_single_copy_pan_anchors_packed(g, &dup_frac);
        g.compute_assembly_qc(dup_frac);
        avian::save_avian3b(out_bdl, g, sk, anchors);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA v3.1 prep .avian3b] " << name << " (" << std::fixed << std::setprecision(2)
                  << (g.total_bp / 1e6) << " Mb, " << g.contigs.size() << " scafs, contig_N50="
                  << (g.qc.contig_n50 / 1000) << " kb, q=" << g.qc.quality_weight
                  << ") -> " << out_bdl << " (" << (fs::file_size(out_bdl) / 1e6) << " MB, "
                  << anchors.size() << " varint-anchors) in " << sec << "s\n";
    } else {
        avian::Genome g = avian::load_genome_streaming_fasta_packed(in_fa, 0, name, clade, is_draft);
        int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
        g.auto_softmask_repeats_packed(base_thresh);
        avian::GenomeSketch sk = avian::build_genome_sketch(g);
        avian::Avian4Stats st{};
        auto anchors = avian::extract_avian4_open_syncmers(g, &st);
        g.compute_assembly_qc(st.dup_anchor_frac);
        avian::save_avian4b(out_bdl, g, sk, st, anchors);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA v4.0 prep .avian4b] " << name << " (" << std::fixed << std::setprecision(2)
                  << (g.total_bp / 1e6) << " Mb, " << g.contigs.size() << " scafs, contig_N50="
                  << (g.qc.contig_n50 / 1000) << " kb, q=" << g.qc.quality_weight
                  << ") -> " << out_bdl << " (" << (fs::file_size(out_bdl) / 1e6) << " MB, "
                  << anchors.size() << " OpenSyncmers [AA6=" << st.g2_aa6_cnt
                  << ", UCE=" << st.uce_syncmer_cnt << "]) in " << sec << "s\n";
    }
    return 0;
}

static std::string resolve_archive_path(const std::string& given_path) {
    if (fs::exists(given_path)) return given_path;
    fs::path p(given_path);
    for (const char* ext : {".nwg", ".nwa", ".avmsa"}) {
        fs::path alt = p;
        alt.replace_extension(ext);
        if (fs::exists(alt)) return alt.string();
    }
    return given_path;
}

static int cmd_query(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string arch_path = resolve_archive_path(argv[2]);
    std::string region = argv[3];
    std::string maf_override;
    bool as_gfa = false;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--maf" && i + 1 < argc) maf_override = argv[++i];
        else if (a == "--gfa") as_gfa = true;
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
    std::string slice = avian::is_nwg_archive_file(arch_path)
        ? avian::query_nwg_locus(arch_path, sp, ctg, qs, qe, as_gfa)
        : (avian::is_nwa_archive_file(arch_path)
            ? avian::query_nwa_locus(arch_path, sp, ctg, qs, qe)
            : avian::query_avmsa_locus(arch_path, maf_override, sp, ctg, qs, qe));
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << slice;
    std::cerr << "[NeoWGA query] Retrieved locus " << region << (as_gfa ? " (GFA v1.1)" : " (MAF)")
              << " in " << std::fixed << std::setprecision(3) << ms << " ms\n";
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
    uint8_t max_copies = avian::MAX_V4_COPIES_PER_SP;
    bool include_ancestral = false;
    int threads = omp_get_max_threads();

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref_sp = argv[++i];
        else if (a == "--pair" && i + 2 < argc) { pair_a = argv[++i]; pair_b = argv[++i]; }
        else if (a == "--all-pairs") all_pairs = true;
        else if (a == "--max-copies" && i + 1 < argc) max_copies = static_cast<uint8_t>(std::clamp(std::stoi(argv[++i]), 1, 8));
        else if (a == "--include-ancestral") include_ancestral = true;
        else if (a == "--maf" && i + 1 < argc) maf_override = argv[++i];
        else if (a == "-t" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else throw std::runtime_error("Unknown or incomplete option in export/reproject: " + a);
    }
    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();

    if (avian::is_nwg_archive_file(arch_path)) {
        avian::MappedNwgArchive nwg(arch_path);
        if (!pair_a.empty()) {
            auto st = avian::export_nwg_to_maf(nwg, pair_a, out_target, max_copies, include_ancestral, pair_b);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA v4.0 export --pair " << pair_a << " " << pair_b << "] Wrote " << st.blocks_written
                      << " pairwise blocks (" << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                      << " MB) -> " << out_target << " in " << sec << "s\n";
        } else if (all_pairs) {
            fs::create_directories(out_target);
            uint64_t total_files = 0, total_blocks = 0, total_bytes = 0;
            for (size_t i = 0; i < nwg.species.size(); ++i) {
                for (size_t j = i + 1; j < nwg.species.size(); ++j) {
                    std::string fn = (fs::path(out_target) / (nwg.species[i].name + "_vs_" + nwg.species[j].name + ".maf")).string();
                    auto st = avian::export_nwg_to_maf(nwg, nwg.species[i].name, fn, max_copies, false, nwg.species[j].name);
                    ++total_files; total_blocks += st.blocks_written; total_bytes += st.out_bytes;
                }
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA v4.0 export --all-pairs] Exported " << total_files << " pairwise MAF files ("
                      << total_blocks << " blocks, " << std::fixed << std::setprecision(2) << (total_bytes / 1e6)
                      << " MB) -> " << out_target << "/ in " << sec << "s\n";
        } else {
            std::string eff_ref = ref_sp.empty() ? "any" : ref_sp;
            auto st = avian::export_nwg_to_maf(nwg, eff_ref, out_target, max_copies, include_ancestral);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[NeoWGA v4.0 export --ref " << eff_ref << " --max-copies " << static_cast<int>(max_copies)
                      << "] Wrote " << st.blocks_written << " blocks (" << st.flipped_minus_blocks << " '-' flipped, "
                      << std::fixed << std::setprecision(2) << (st.out_bytes / 1e6)
                      << " MB) -> " << out_target << " in " << sec << "s\n";
        }
        return 0;
    }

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
// NeoWGA v4.0 First-Principles Runner (`cmd_run_v40`):
//   - Canonically sorts species (`100%` SHA-256 permutation-invariant!)
//   - Stage 0: `.avian4b` 3-Alphabet Guaranteed-Density Open Syncmers (Exact21, RY24, 6-Frame AA)
//   - Stage 1: Global Bidirected Quotient Graph + Intron-Collapsed Pseudogene Filter + 1-to-Many Co-Orthologs
//   - Stage 2: Pass-1 Local NJ `AncestralPOGV4` + Pass-2 Global `PanProfileIndexV4` Top-Down Rescue
//   - Stage 3: Dual-Gear `BiAffineWFAV4` + Posterior `BiophysMEAV4` (`P < 0.50` bubbles) -> Parallel-ZSTD `.nwg`
// ============================================================================
static int cmd_run_v40(
    std::vector<SeqFileEntry>& entries,
    const std::string& out_prefix,
    int threads,
    const std::string& cache_dir,
    bool archive_only,
    const std::string& proj_ref_sp,
    uint8_t max_copies,
    bool include_ancestral,
    bool force_sparse_topology,
    double phys_scale_override
) {
    std::sort(entries.begin(), entries.end(), [](const SeqFileEntry& a, const SeqFileEntry& b) {
        return a.name < b.name;
    });

    const size_t N = entries.size();
    std::vector<avian::Avian4Bundle> bundles(N);
    auto t_start = std::chrono::steady_clock::now();
    double prep_new_sec = 0.0;
    double load_bdl_sec = 0.0;

    for (size_t i = 0; i < N; ++i) {
        const auto& e = entries[i];
        bool direct_4b = (e.path.size() > 8 && e.path.substr(e.path.size() - 8) == ".avian4b");
        std::string cache_4b = cache_dir.empty() ? "" : (cache_dir + "/" + e.name + ".avian4b");

        if (direct_4b) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian4b_deferred_seq(e.path, static_cast<int>(i));
            bundles[i].genome.name = e.name;
            load_bdl_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        } else if (!cache_4b.empty() && fs::exists(cache_4b) && fs::file_size(cache_4b) > 1024) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian4b_deferred_seq(cache_4b, static_cast<int>(i));
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            load_bdl_sec += dt;
            std::cout << "[Stage 0 Load .avian4b] " << e.name << " (" << std::fixed << std::setprecision(2)
                      << (bundles[i].genome.total_bp / 1e6) << " Mb, " << bundles[i].genome.contigs.size()
                      << " scafs, q=" << bundles[i].genome.qc.quality_weight << ", "
                      << bundles[i].anchor_count() << " OpenSyncmers [AA6=" << bundles[i].stats.g2_aa6_cnt
                      << ", UCE=" << bundles[i].stats.uce_syncmer_cnt << "]) in " << dt << "s\n";
        } else {
            auto tp0 = std::chrono::steady_clock::now();
            avian::Genome g = avian::load_genome_streaming_fasta_packed(e.path, static_cast<int>(i), e.name, e.clade, e.is_draft);
            int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
            g.auto_softmask_repeats_packed(base_thresh);
            avian::GenomeSketch sk = avian::build_genome_sketch(g);
            avian::Avian4Stats st{};
            auto anchors = avian::extract_avian4_open_syncmers(g, &st);
            g.compute_assembly_qc(st.dup_anchor_frac);
            // Free `softmask` immediately after syncmer extraction (`saves ~1.4 GB` across 10 birds!)
            for (auto& c : g.contigs) c.softmask.free_memory();

            if (!cache_4b.empty()) {
                avian::save_avian4b(cache_4b, g, sk, st, anchors);
                bundles[i] = avian::load_avian4b_deferred_seq(cache_4b, static_cast<int>(i));
                bundles[i].genome = std::move(g);
                bundles[i].bdl_path.clear();
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_lens);
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_w2_offs);
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_nmask_offs);
                std::vector<uint64_t>().swap(bundles[i].deferred_ctg_smask_offs);
            } else {
                bundles[i].genome = std::move(g);
                bundles[i].sketch = std::move(sk);
                bundles[i].stats  = st;
                bundles[i].ram_anchors = std::move(anchors);
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            prep_new_sec += dt;
            std::cout << "[Stage 0 Prep .avian4b] " << e.name << " (" << std::fixed << std::setprecision(2)
                      << (bundles[i].genome.total_bp / 1e6) << " Mb, " << bundles[i].genome.contigs.size()
                      << " scafs, contig_N50=" << (bundles[i].genome.qc.contig_n50 / 1000) << " kb, q="
                      << bundles[i].genome.qc.quality_weight << ", " << bundles[i].anchor_count()
                      << " OpenSyncmers [AA6=" << st.g2_aa6_cnt << ", UCE=" << st.uce_syncmer_cnt
                      << "]) compiled in " << dt << "s\n";
        }
    }

    // Dimensionless physical-scale factor from the median input assembly size (birds -> exactly 1.0)
    {
        std::vector<uint64_t> gsz(N);
        for (size_t i = 0; i < N; ++i) gsz[i] = bundles[i].genome.total_bp;
        avian::configure_phys_scale_v4(gsz, phys_scale_override);
    }
    const auto& phys = avian::phys_scale_v4();
    std::cout << "[Stage 1 Config] topology=" << ((force_sparse_topology || N > 16u) ? "sparse_O(N)" : "dense_all_pairs(N<=16)")
              << ", G_med=" << std::fixed << std::setprecision(1) << (phys.g_med_bp / 1e6) << " Mb, phys_scale="
              << std::setprecision(3) << phys.s << (phys.overridden ? " (override)" : "") << std::endl;

    // Stage 1: Global Bidirected Quotient Graph Decomposition + Retro-Pseudogene Excision
    auto t_s1_0 = std::chrono::steady_clock::now();
    double def_seq_sec = 0.0;
    avian::QuotientGraphOptionsV4 qopts;
    qopts.force_sparse_topology = force_sparse_topology;
    avian::QuotientGraphResultV4 qres = avian::build_global_quotient_graph_v4(bundles, &def_seq_sec, qopts);
    const double tear_pct = qres.anchor_pairs_total
        ? (100.0 * static_cast<double>(qres.anchor_pairs_torn) / static_cast<double>(qres.anchor_pairs_total)) : 0.0;
    load_bdl_sec += def_seq_sec;
    double stage1_sec = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s1_0).count() - def_seq_sec);

    std::vector<avian::Genome> genomes(N);
    for (size_t s = 0; s < N; ++s) {
        genomes[s] = std::move(bundles[s].genome);
        for (auto& c : genomes[s].contigs) c.softmask.free_memory();
        bundles[s].release_mmap();
    }
    std::vector<avian::Avian4Bundle>().swap(bundles);

    const size_t n_rooms = qres.rooms.size();
    std::cout << "[Stage 1 Quotient Graph] mode=BidirectedQuotient_v4.0, medoids=" << qres.div_model.medoids.size()
              << ", edges=" << qres.sparse_edges_count << ", chains=" << qres.total_chains_kept
              << ", sync_barriers=" << qres.sync_barriers_placed
              << ", excised_retro_pseudogenes=" << qres.excised_retro_pseudogenes
              << ", coortholog_edges=" << qres.retained_coortholog_edges
              << ", anchor_tearing=" << std::setprecision(3) << tear_pct << "% (" << qres.anchor_pairs_torn
              << "/" << qres.anchor_pairs_total << ")"
              << " -> quotient_rooms=" << n_rooms << " in "
              << std::fixed << std::setprecision(2) << stage1_sec << "s" << std::endl;

    // Stage 2 Pass 1: Parallel Dynamic Local NJ Gene Tree `T(x)` + Continuous Felsenstein `AncestralPOGV4`
    auto t_p1_0 = std::chrono::steady_clock::now();
    std::vector<avian::LocusGraphV4> graphs(n_rooms);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t ri = 0; ri < n_rooms; ++ri) {
        graphs[ri] = avian::align_quotient_room_pass1_v4(genomes, qres.div_model, qres.rooms[ri]);
        qres.rooms[ri] = avian::QuotientRoomV4{}; // release room seed_hints immediately!
    }
    std::vector<avian::QuotientRoomV4>().swap(qres.rooms);
    double pass1_pog_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p1_0).count();

    // Stage 2 Pass 2: Global Top-Down `PanProfileIndexV4` Rescue (Single-Exon Contigs & Long-Branch Holes!)
    auto t_p2_0 = std::chrono::steady_clock::now();
    avian::Pass2RescueSummaryV4 rescue_st = avian::run_pass2_global_profile_rescue_v4(
        genomes, qres.retro_pseudogene_mask, graphs
    );
    double pass2_rescue_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2_0).count();

    std::cout << "[Stage 2 Two-Pass Ancestral POG] pass1_pog=" << std::fixed << std::setprecision(2) << pass1_pog_sec
              << "s, pass2_pan_profile_rescue=" << pass2_rescue_sec << "s (rescued_short_contigs="
              << rescue_st.rescued_short_contigs << ", rescued_ortholog_holes="
              << rescue_st.rescued_ortholog_holes << ", grafted_segments="
              << rescue_st.grafted_segments << ")" << std::endl;

    // Compute exact per-species homologous aligned coverage (`is_homologous_block == true`)
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> hom_cov(N);
    for (size_t s = 0; s < N; ++s) hom_cov[s].resize(genomes[s].contigs.size());
    for (const auto& gr : graphs) {
        for (const auto& nd : gr.nodes) {
            if (!nd.is_homologous_block || nd.rows.size() < 2u) continue;
            for (const auto& r : nd.rows) {
                hom_cov[r.sp][r.ctg].push_back({r.fwd_start, r.fwd_end});
            }
        }
    }
    std::vector<uint64_t> sp_aligned_bp(N, 0ULL);
    std::vector<double>   sp_aligned_pct(N, 0.0);
    for (size_t s = 0; s < N; ++s) {
        uint64_t cov = 0ULL;
        for (auto& ivs : hom_cov[s]) {
            avian::detail_v4::merge_intervals_inplace_v4(ivs, 0u);
            for (const auto& [u, v] : ivs) if (v > u) cov += (v - u);
        }
        sp_aligned_bp[s] = cov;
        sp_aligned_pct[s] = genomes[s].total_bp > 0
            ? (100.0 * static_cast<double>(cov) / static_cast<double>(genomes[s].total_bp))
            : 0.0;
    }
    decltype(hom_cov)().swap(hom_cov);

    // Stage 3B: Parallel ZSTD `.nwg` Graph Archive Serialization + Optional `.maf` Projection!
    auto t_exp0 = std::chrono::steady_clock::now();
    std::string out_nwg  = out_prefix + ".nwg";
    std::string out_maf  = out_prefix + ".maf";
    std::string out_json = out_prefix + ".stats.json";

    avian::NwgWriteSummary nwg_st = avian::write_nwg_archive_parallel(out_nwg, genomes, graphs);
    std::vector<avian::LocusGraphV4>().swap(graphs);
#if defined(__GLIBC__)
    ::malloc_trim(0);
#endif

    uint64_t maf_bytes = 0ULL;
    if (!archive_only) {
        avian::MappedNwgArchive nwg_rd(out_nwg);
        auto exp_st = avian::export_nwg_to_maf(
            nwg_rd, proj_ref_sp.empty() ? "any" : proj_ref_sp, out_maf, max_copies, include_ancestral
        );
        maf_bytes = exp_st.out_bytes;
    }
    double export_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
    auto t_end = std::chrono::steady_clock::now();

    double core_wga_sec   = stage1_sec + pass1_pog_sec + pass2_rescue_sec;
    double warm_e2e_sec   = load_bdl_sec + core_wga_sec + export_sec;
    double total_wall_sec = std::chrono::duration<double>(t_end - t_start).count();

    uint64_t total_input_bp = 0ULL;
    for (const auto& g : genomes) total_input_bp += g.total_bp;

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;

    std::ofstream js(out_json);
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"software\": \"NeoWGA_v4.0\",\n"
       << "  \"architecture\": \"BidirectedQuotientGraph_TwoPassProbAncestralPOG_DualGearWfaMea_NWG\",\n"
       << "  \"backend\": \"CPU_AVX512\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"num_species\": " << N << ",\n"
       << "  \"clade_medoids\": " << qres.div_model.medoids.size() << ",\n"
       << "  \"sparse_synteny_edges\": " << qres.sparse_edges_count << ",\n"
       << "  \"topology_mode\": \"" << (qres.sparse_topology ? "sparse_O(N)" : "dense_all_pairs") << "\",\n"
       << "  \"phys_scale\": " << phys.s << ",\n"
       << "  \"genome_median_bp\": " << phys.g_med_bp << ",\n"
       << "  \"stage1_anchor_pairs_total\": " << qres.anchor_pairs_total << ",\n"
       << "  \"stage1_anchor_pairs_torn\": " << qres.anchor_pairs_torn << ",\n"
       << "  \"stage1_anchor_tearing_pct\": " << tear_pct << ",\n"
       << "  \"quotient_rooms\": " << n_rooms << ",\n"
       << "  \"excised_retro_pseudogenes\": " << qres.excised_retro_pseudogenes << ",\n"
       << "  \"retained_coortholog_edges\": " << qres.retained_coortholog_edges << ",\n"
       << "  \"rescued_short_contigs\": " << rescue_st.rescued_short_contigs << ",\n"
       << "  \"rescued_ortholog_holes\": " << rescue_st.rescued_ortholog_holes << ",\n"
       << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n"
       << "  \"total_input_bp\": " << total_input_bp << ",\n"
       << "  \"timings_sec\": {\n"
       << "    \"prep_cold_fasta_sec\": " << prep_new_sec << ",\n"
       << "    \"load_avian4b_sec\": " << load_bdl_sec << ",\n"
       << "    \"stage1_quotient_graph_sec\": " << stage1_sec << ",\n"
       << "    \"stage2_pass1_ancestral_pog_sec\": " << pass1_pog_sec << ",\n"
       << "    \"stage2_pass2_profile_rescue_sec\": " << pass2_rescue_sec << ",\n"
       << "    \"export_nwg_maf_sec\": " << export_sec << ",\n"
       << "    \"core_wga_msa_sec\": " << core_wga_sec << ",\n"
       << "    \"warm_end_to_end_sec\": " << warm_e2e_sec << ",\n"
       << "    \"total_wall_sec\": " << total_wall_sec << "\n"
       << "  },\n"
       << "  \"msa_summary\": {\n"
       << "    \"locus_graphs\": " << nwg_st.num_graphs << ",\n"
       << "    \"homologous_blocks\": " << nwg_st.hom_blocks << ",\n"
       << "    \"non_homologous_bubble_nodes\": " << nwg_st.bubble_nodes << ",\n"
       << "    \"total_alignment_columns\": " << nwg_st.total_hom_cols << ",\n"
       << "    \"conserved_columns\": " << nwg_st.conserved_cols << ",\n"
       << "    \"ultraconserved_elements_count\": " << nwg_st.uce_elements << ",\n"
       << "    \"ultraconserved_elements_bp\": " << nwg_st.uce_bp << ",\n"
       << "    \"nwg_archive_mb\": " << (nwg_st.nwg_bytes / 1e6) << ",\n"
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
    js << "  ]\n}\n";
    js.close();

    std::cout << "\n================ NeoWGA v4.0 Quotient-POG Summary (" << N << " Species, "
              << std::fixed << std::setprecision(2) << (total_input_bp / 1e6) << " Mb) ================\n"
              << "  Core WGA+POG Time : " << core_wga_sec << "s (Quotient=" << stage1_sec
              << "s, Pass1-POG=" << pass1_pog_sec << "s, Pass2-Rescue=" << pass2_rescue_sec
              << "s, Archive+Export=" << export_sec << "s) | Peak RSS=" << peak_rss_mb << " MB\n"
              << "  Quotient Graph    : " << qres.sparse_edges_count << " edges -> " << n_rooms
              << " Rooms (-" << qres.excised_retro_pseudogenes << " retro-pseudogenes, +"
              << qres.retained_coortholog_edges << " co-orthologs, +" << rescue_st.rescued_short_contigs
              << " short contigs, +" << rescue_st.rescued_ortholog_holes << " twilight holes)\n"
              << "  Graph Archive     : " << nwg_st.hom_blocks << " hom-blocks + " << nwg_st.bubble_nodes
              << " P<0.50 bubbles -> " << (nwg_st.nwg_bytes / 1e6) << " MB .nwg"
              << (archive_only ? "" : (" + " + std::to_string(maf_bytes / 1e6) + " MB .maf")) << "\n"
              << "  Conserved Columns : " << nwg_st.conserved_cols << " / " << nwg_st.total_hom_cols
              << ", Pan-Avian UCEs=" << nwg_st.uce_elements << " (" << (nwg_st.uce_bp / 1e3) << " kb)\n";
    size_t print_sp = std::min<size_t>(N, 12u);
    for (size_t s = 0; s < print_sp; ++s) {
        std::cout << "  - " << std::setw(12) << std::left << genomes[s].name
                  << ": " << std::setw(8) << std::right << (sp_aligned_bp[s] / 1e6)
                  << " / " << std::setw(8) << (genomes[s].total_bp / 1e6) << " Mb ("
                  << std::setprecision(2) << sp_aligned_pct[s] << "%, q=" << genomes[s].qc.quality_weight << ")\n";
    }
    return 0;
}

static int cmd_run(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string seqfile = argv[2];
    std::string out_prefix = argv[3];
    bool use_gpu = false;
    bool run_v25 = false;
    bool run_v31 = false;
    bool nwa_only = false;
    std::string proj_ref_sp;
    uint8_t max_copies = avian::MAX_V4_COPIES_PER_SP;
    bool include_ancestral = false;
    int threads = omp_get_max_threads();
    std::string cache_dir;
    bool legacy_on2 = false;
    bool force_sparse_topology = false;
    double phys_scale_override = 0.0;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu") use_gpu = true;
        else if (a == "--cpu") use_gpu = false;
        else if (a == "--v25") run_v25 = true;
        else if (a == "--v31" || a == "--v30") run_v31 = true;
        else if (a == "--nwa-only" || a == "--nwg-only") nwa_only = true;
        else if (a == "--emit-maf") nwa_only = false;
        else if (a == "--ref" && i + 1 < argc) proj_ref_sp = argv[++i];
        else if (a == "--max-copies" && i + 1 < argc) max_copies = static_cast<uint8_t>(std::clamp(std::stoi(argv[++i]), 1, 8));
        else if (a == "--include-ancestral") include_ancestral = true;
        else if (a == "-t" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--legacy-on2") legacy_on2 = true;
        else if (a == "--sparse-topology") force_sparse_topology = true;
        else if (a == "--phys-scale" && i + 1 < argc) phys_scale_override = std::stod(argv[++i]);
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
    if (!run_v31) {
        return cmd_run_v40(entries, out_prefix, threads, cache_dir, nwa_only, proj_ref_sp, max_copies, include_ancestral,
                           force_sparse_topology, phys_scale_override);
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
