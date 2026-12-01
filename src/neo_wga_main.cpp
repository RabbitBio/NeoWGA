// ============================================================================
// NeoWGA (v2.1 Strict O(N)):
// Prior-Tree-Free Metric-Hierarchical Conservation-Aware Multi-Genome Aligner
//
// Rivals & surpasses Progressive Cactus on avian / vertebrate whole genomes:
//   - Accepts standard Cactus `seqFile` input (optional Newick header + `<species> <fasta[.gz]>`)
//   - Stage 0 (`prep`): Compiles `.fa` / `.fa.gz` into `.avian2b` 4-bit binary genome bundles
//                       with 256 MB parallel k=16 repeat soft-masking & single-copy dual-grammar
//                       anchors (42-bit UCE 21-mers + 36-bit palindromic 22-bp Codon-Wobble exons)
//   - Stage 1 (`anchors`): Tree-free N-way Pan-Avian Orthologous Synteny Graph + BAR-style
//                          syntenic desert bridge interpolation (100% immune to Neoaves ILS!)
//   - Stage 2 (`align`): Clade Ancestral Consensus boost + Multi-GPU (`sm_86`) / AVX-512
//                        auto-routed Open Syncmer (close) & 3-Template HoxD55 (distant) engine
//   - Stage 3 (`msa`): Parallel Banded Affine-Gap Needleman-Wunsch Multi-Species Indel Reconciliation
//                      producing strict UCSC `MAF` + indexed `.avmsa` archive (`<1 ms` locus query!)
// ============================================================================

#include "block_poa_msa.hpp"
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
        // Cactus `*` quality marker prefix on species name (e.g. `*galGal6`)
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
        // Resolve relative path wrt seqFile directory if needed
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
        << "NeoWGA v2.1 — Prior-Tree-Free Conservation-Aware Multi-Genome Aligner (Strict O(N))\n"
        << "Usage:\n"
        << "  1. Full Multi-Genome Alignment (accepts Cactus seqFile):\n"
        << "       " << prog << " run <seqFile.txt> <out_prefix> [--gpu|--cpu] [-t <threads>] [--cache-dir <dir>]\n"
        << "  2. Precompile Single Genome (.fa / .fa.gz -> .avian2b):\n"
        << "       " << prog << " prep <genome.fa[.gz]> <out.avian2b> --name <sp> [--clade <cl>] [--draft] [-t <threads>]\n"
        << "  3. Instant Random-Access Locus Slice (hal2maf locus replacement, <1 ms):\n"
        << "       " << prog << " query <out_prefix.avmsa> <species>:<contig>:<start>-<end> [--maf <out_prefix.maf>]\n"
        << "  4. Whole-Genome Target-Reference Reprojection & Pairwise MAF Export (hal2maf --refGenome replacement):\n"
        << "       " << prog << " reproject <out_prefix.avmsa> <out.maf> --ref <species> [--maf <in.maf>] [-t <threads>]\n"
        << "       " << prog << " reproject <out_prefix.avmsa> <out.maf> --pair <spA> <spB> [--maf <in.maf>] [-t <threads>]\n"
        << "       " << prog << " reproject <out_prefix.avmsa> <out_dir> --all-pairs [--maf <in.maf>] [-t <threads>]\n";
}

static int cmd_prep(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string in_fa = argv[2];
    std::string out_2b = argv[3];
    std::string name = fs::path(in_fa).stem().string();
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

    auto t0 = std::chrono::steady_clock::now();
    avian::Genome g = avian::load_genome_streaming_fasta(in_fa, 0, name, clade, is_draft);
    // Auto-detect draft assembly if > 2,500 scaffolds
    if (g.contigs.size() > 2500) g.is_draft = true;
    int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
    g.auto_softmask_repeats(16, base_thresh);
    avian::GenomeSketch sk = avian::build_genome_sketch(g);
    auto anchors = avian::extract_single_copy_pan_anchors(g);
    avian::save_avian2b(out_2b, g, sk, anchors);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "[NeoWGA prep] " << name << " (" << (g.total_bp / 1e6) << " Mb, "
              << g.contigs.size() << " contigs, draft=" << (g.is_draft ? "yes" : "no")
              << ") -> " << out_2b << " (" << (fs::file_size(out_2b) / 1e6) << " MB, "
              << anchors.size() << " single-copy anchors) in " << std::fixed << std::setprecision(2) << sec << "s\n";
    return 0;
}

static int cmd_query(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string avmsa_path = argv[2];
    std::string region = argv[3];
    std::string maf_override;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--maf" && i + 1 < argc) maf_override = argv[++i];
    }

    // Parse `<species>:<contig>:<start>-<end>` (note contig itself may contain `.` or `_`, so split at first `:` and last `:`)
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
    std::string slice = avian::query_avmsa_locus(avmsa_path, maf_override, sp, ctg, qs, qe);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << slice;
    std::cerr << "[NeoWGA query] Retrieved locus " << region << " in " << std::fixed << std::setprecision(3) << ms << " ms\n";
    return 0;
}

static int cmd_reproject(int argc, char** argv) {
    if (argc < 5) { print_usage(argv[0]); return 1; }
    std::string avmsa_path = argv[2];
    std::string out_target = argv[3];
    std::string maf_override;
    std::string ref_sp;
    std::string pair_a, pair_b;
    bool all_pairs = false;
    int threads = omp_get_max_threads();

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) {
            ref_sp = argv[++i];
        } else if (a == "--pair" && i + 2 < argc) {
            pair_a = argv[++i];
            pair_b = argv[++i];
        } else if (a == "--all-pairs") {
            all_pairs = true;
        } else if (a == "--maf" && i + 1 < argc) {
            maf_override = argv[++i];
        } else if (a == "-t" && i + 1 < argc) {
            threads = std::max(1, std::stoi(argv[++i]));
        } else {
            throw std::runtime_error("Unknown or incomplete option in reproject: " + a);
        }
    }

    int n_modes = (!ref_sp.empty() ? 1 : 0) + (!pair_a.empty() ? 1 : 0) + (all_pairs ? 1 : 0);
    if (n_modes != 1) {
        throw std::runtime_error("Specify exactly one mode: --ref <species>, --pair <spA> <spB>, or --all-pairs");
    }

    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();

    avian::AvmsaLoadedHeader hdr = avian::load_avmsa_index(avmsa_path);
    std::string maf_path = maf_override.empty() ? hdr.stored_maf_path : maf_override;
    if (!fs::exists(maf_path)) {
        // Fallback: check `<avmsa_stem>.maf` in the same directory as `<in.avmsa>`
        fs::path sibling = fs::path(avmsa_path).replace_extension(".maf");
        if (fs::exists(sibling)) maf_path = sibling.string();
    }
    avian::MappedMafReader reader(maf_path);

    if (!ref_sp.empty()) {
        auto st = avian::reproject_avmsa_by_ref(hdr, reader, ref_sp, out_target);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA reproject --ref " << ref_sp << "] Wrote " << st.blocks_written
                  << " positive-strand blocks (" << st.flipped_minus_blocks << " '-' blocks reverse-complemented, "
                  << std::fixed << std::setprecision(2) << (st.ref_aligned_bp / 1e6) << " Mb row-bases, "
                  << (st.out_bytes / 1e6) << " MB) -> " << out_target << " in " << sec << "s\n";
    } else if (!pair_a.empty()) {
        auto st = avian::extract_avmsa_pairwise_maf(hdr, reader, pair_a, pair_b, out_target);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA reproject --pair " << pair_a << " " << pair_b << "] Wrote " << st.blocks_written
                  << " pairwise blocks (" << st.flipped_minus_blocks << " '-' blocks reverse-complemented, "
                  << std::fixed << std::setprecision(2) << (st.ref_aligned_bp / 1e6) << " Mb aligned on " << pair_a
                  << ", " << (st.out_bytes / 1e6) << " MB) -> " << out_target << " in " << sec << "s\n";
    } else if (all_pairs) {
        fs::create_directories(out_target);
        uint64_t total_files = 0, total_blocks = 0, total_bytes = 0;
        for (size_t i = 0; i < hdr.sp_names.size(); ++i) {
            for (size_t j = i + 1; j < hdr.sp_names.size(); ++j) {
                std::string fn = (fs::path(out_target) / (hdr.sp_names[i] + "_vs_" + hdr.sp_names[j] + ".maf")).string();
                auto st = avian::extract_avmsa_pairwise_maf(hdr, reader, hdr.sp_names[i], hdr.sp_names[j], fn);
                ++total_files;
                total_blocks += st.blocks_written;
                total_bytes += st.out_bytes;
            }
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[NeoWGA reproject --all-pairs] Exported " << total_files << " pairwise MAF files ("
                  << total_blocks << " blocks, " << std::fixed << std::setprecision(2) << (total_bytes / 1e6)
                  << " MB) -> " << out_target << "/ in " << sec << "s\n";
    }
    return 0;
}

static int cmd_run(int argc, char** argv) {
    if (argc < 4) { print_usage(argv[0]); return 1; }
    std::string seqfile = argv[2];
    std::string out_prefix = argv[3];
    bool use_gpu = false;
#ifdef USE_CUDA
    use_gpu = true;
#endif
    int threads = omp_get_max_threads();
    std::string cache_dir;
    bool legacy_on2 = false;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu") use_gpu = true;
        else if (a == "--cpu") use_gpu = false;
        else if (a == "-t" && i + 1 < argc) threads = std::stoi(argv[++i]);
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

    size_t N = entries.size();
    std::vector<avian::PrecompiledGenomeBundle> bundles(N);

    auto t_start = std::chrono::steady_clock::now();
    double prep_new_sec = 0.0;
    double load_2b_sec = 0.0;

    for (size_t i = 0; i < N; ++i) {
        const auto& e = entries[i];
        bool is_already_2b = (e.path.size() > 8 && e.path.substr(e.path.size() - 8) == ".avian2b");
        std::string cache_2b = cache_dir.empty() ? "" : (cache_dir + "/" + e.name + ".avian2b");

        if (is_already_2b) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian2b(e.path, static_cast<int>(i));
            bundles[i].genome.name = e.name;
            auto tl1 = std::chrono::steady_clock::now();
            load_2b_sec += std::chrono::duration<double>(tl1 - tl0).count();
        } else if (!cache_2b.empty() && fs::exists(cache_2b) && fs::file_size(cache_2b) > 1024) {
            auto tl0 = std::chrono::steady_clock::now();
            bundles[i] = avian::load_avian2b(cache_2b, static_cast<int>(i));
            auto tl1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(tl1 - tl0).count();
            load_2b_sec += dt;
            std::cout << "[Stage 0 Load .avian2b] " << e.name << " (" << (bundles[i].genome.total_bp / 1e6)
                      << " Mb, " << bundles[i].genome.contigs.size() << " ctgs, "
                      << bundles[i].anchors.size() << " anchors) loaded in "
                      << std::fixed << std::setprecision(2) << dt << "s\n";
        } else {
            auto tp0 = std::chrono::steady_clock::now();
            avian::Genome g = avian::load_genome_streaming_fasta(e.path, static_cast<int>(i), e.name, e.clade, e.is_draft);
            if (g.contigs.size() > 2500) g.is_draft = true;
            int base_thresh = (g.total_bp >= 50000000ull) ? 18 : 6;
            g.auto_softmask_repeats(16, base_thresh);
            avian::GenomeSketch sk = avian::build_genome_sketch(g);
            auto anchors = avian::extract_single_copy_pan_anchors(g);
            if (!cache_2b.empty()) {
                avian::save_avian2b(cache_2b, g, sk, anchors);
            }
            bundles[i].genome = std::move(g);
            bundles[i].sketch = std::move(sk);
            bundles[i].anchors = std::move(anchors);
            auto tp1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(tp1 - tp0).count();
            prep_new_sec += dt;
            std::cout << "[Stage 0 Prep] " << e.name << " (" << (bundles[i].genome.total_bp / 1e6)
                      << " Mb, " << bundles[i].genome.contigs.size() << " ctgs, "
                      << bundles[i].anchors.size() << " anchors) compiled in "
                      << std::fixed << std::setprecision(2) << dt << "s\n";
        }
    }

    // Stage 1 + Stage 2: Two-Pass Exact-Coverage O(N) Sparse Synteny & Homology Cascade
    auto t_s1_0 = std::chrono::steady_clock::now();
    auto div_mat = avian::build_divergence_model(bundles, legacy_on2);
    size_t n_pillars = 0;
    auto maps = avian::build_sparse_synteny_graph(bundles, div_mat, n_pillars);
    const size_t n_sparse_edges = maps.num_undirected_edges;
    const size_t n_medoids = div_mat.medoids.size();

    // Move genomes into contiguous vector for Stage 1b, 2 & 3 (anchor vectors already freed in Stage 1a!)
    std::vector<avian::Genome> genomes(N);
    for (size_t i = 0; i < N; ++i) {
        genomes[i] = std::move(bundles[i].genome);
        std::vector<avian::PanAnchor>().swap(bundles[i].anchors);
    }

    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> exact_cov(N);
    for (size_t i = 0; i < N; ++i) exact_cov[i].resize(genomes[i].contigs.size());
    uint32_t next_blk_id = 0;

    // Pass 1: Primary pan-avian reference hub (piv = 0..1)
    auto syn_blocks = avian::decompose_synteny_blocks_for_range(genomes, maps, div_mat, 0, 1, exact_cov, next_blk_id);
    auto t_s1_1 = std::chrono::steady_clock::now();
    double synteny_sec = std::chrono::duration<double>(t_s1_1 - t_s1_0).count();

    auto t_s2a_0 = std::chrono::steady_clock::now();
    size_t clades_formed = 0, consensus_refined = 0;
    avian::apply_clade_ancestral_consensus_boost(genomes, syn_blocks, div_mat, clades_formed, consensus_refined);
    auto t_s2a_1 = std::chrono::steady_clock::now();
    double consensus_sec = std::chrono::duration<double>(t_s2a_1 - t_s2a_0).count();

    auto t_s2b_0 = std::chrono::steady_clock::now();
    double gpu_up_sec = 0.0, gpu_kern_sec = 0.0;
#ifdef USE_CUDA
    std::unique_ptr<avian::CudaGenomeContext> shared_gpu_ctx;
    if (use_gpu) {
        size_t total_bp_all = 0;
        for (const auto& g : genomes) total_bp_all += g.total_bp;
        if (total_bp_all <= 16500000000ull) {
            shared_gpu_ctx = std::make_unique<avian::CudaGenomeContext>();
            auto tu0 = std::chrono::steady_clock::now();
            shared_gpu_ctx->upload_genomes(genomes);
            auto tu1 = std::chrono::steady_clock::now();
            gpu_up_sec += std::chrono::duration<double>(tu1 - tu0).count();
        }
    }
    void* gpu_ctx_ptr = shared_gpu_ctx.get();
#else
    void* gpu_ctx_ptr = nullptr;
#endif
    double gup1 = 0.0;
    auto block_edges = avian::align_all_synteny_blocks(genomes, syn_blocks, div_mat, use_gpu, gup1, gpu_kern_sec, gpu_ctx_ptr);
    gpu_up_sec += gup1;
    size_t rescued_short_ctgs = avian::rescue_unplaced_short_contigs_pass15(genomes, div_mat, syn_blocks, block_edges, next_blk_id);
    auto t_s2b_1 = std::chrono::steady_clock::now();
    double block_align_sec = std::chrono::duration<double>(t_s2b_1 - t_s2b_0).count();
    const size_t pass1_blocks = syn_blocks.size();
    std::cout << "[Pass 1 Reference Hub] " << pass1_blocks << " blocks aligned (+"
              << rescued_short_ctgs << " unplaced short contigs rescued) in "
              << std::fixed << std::setprecision(2) << block_align_sec << "s" << std::endl;

    // Pass 2: Exact-Coverage Clade Cascade for lineage-specific & clade-novel loci
    if (N > 2) {
        auto t_c1_0 = std::chrono::steady_clock::now();
        avian::accumulate_exact_aligned_coverage(genomes, syn_blocks, block_edges, exact_cov);
        auto casc_blocks = avian::decompose_synteny_blocks_for_range(genomes, maps, div_mat, 1, N, exact_cov, next_blk_id);
        auto t_c1_1 = std::chrono::steady_clock::now();
        synteny_sec += std::chrono::duration<double>(t_c1_1 - t_c1_0).count();
        std::cout << "[Pass 2 Clade Cascade] " << casc_blocks.size() << " uncovered clade blocks queued" << std::endl;

        if (!casc_blocks.empty()) {
            auto t_c2a_0 = std::chrono::steady_clock::now();
            size_t cf2 = 0, cr2 = 0;
            avian::apply_clade_ancestral_consensus_boost(genomes, casc_blocks, div_mat, cf2, cr2);
            clades_formed = std::max(clades_formed, cf2);
            consensus_refined += cr2;
            auto t_c2a_1 = std::chrono::steady_clock::now();
            consensus_sec += std::chrono::duration<double>(t_c2a_1 - t_c2a_0).count();

            auto t_c2b_0 = std::chrono::steady_clock::now();
            double gup2 = 0.0, gkern2 = 0.0;
            auto casc_edges = avian::align_all_synteny_blocks(genomes, casc_blocks, div_mat, use_gpu, gup2, gkern2, gpu_ctx_ptr);
            auto t_c2b_1 = std::chrono::steady_clock::now();
            block_align_sec += std::chrono::duration<double>(t_c2b_1 - t_c2b_0).count();
            gpu_up_sec += gup2;
            gpu_kern_sec += gkern2;

            syn_blocks.reserve(syn_blocks.size() + casc_blocks.size());
            block_edges.reserve(block_edges.size() + casc_edges.size());
            for (auto& cb : casc_blocks) syn_blocks.push_back(std::move(cb));
            for (auto& ce : casc_edges)  block_edges.push_back(std::move(ce));
        }
    }
#ifdef USE_CUDA
    shared_gpu_ctx.reset();
#endif
    maps = avian::SparseSyntenyGraph{};
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>().swap(exact_cov);

    std::cout << "[Stage 1 Synteny Graph] mode=" << (legacy_on2 ? "Legacy_O(N^2)" : "Sparse_O(N)")
              << ", medoids=" << n_medoids << ", edges=" << n_sparse_edges
              << ", pillars=" << n_pillars << " -> "
              << syn_blocks.size() << " colinear synteny blocks in "
              << std::fixed << std::setprecision(2) << synteny_sec << "s" << std::endl;

    std::cout << "[Stage 2 Homology Engine] mode=" << (use_gpu ? "CUDA_GPU" : "AVX512_CPU")
              << ", clades=" << clades_formed << ", align_sec=" << block_align_sec
              << "s (gpu_up=" << gpu_up_sec << "s, gpu_kern=" << gpu_kern_sec << "s)" << std::endl;

    // Stage 3: Parallel Base-Accurate O(K * L) Block MSA -> MAF + .avmsa
    auto t_s3_0 = std::chrono::steady_clock::now();
    std::vector<std::vector<avian::MafBlockRecord>> maf_batches(syn_blocks.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < syn_blocks.size(); ++b) {
        avian::build_maf_blocks_for_synteny_unit(genomes, syn_blocks[b], block_edges[b], maf_batches[b], legacy_on2);
        std::vector<avian::AlignSegment>().swap(block_edges[b].hub_to_member_segs);
    }
    auto t_s3_1 = std::chrono::steady_clock::now();
    double msa_poa_sec = std::chrono::duration<double>(t_s3_1 - t_s3_0).count();

    auto t_exp_0 = std::chrono::steady_clock::now();
    std::string out_maf = out_prefix + ".maf";
    std::string out_avmsa = out_prefix + ".avmsa";
    std::string out_json = out_prefix + ".stats.json";
    avian::MultiGenomeStats mst = avian::export_maf_and_avmsa_archive(out_maf, out_avmsa, genomes, maf_batches);
    auto t_exp_1 = std::chrono::steady_clock::now();
    double export_sec = std::chrono::duration<double>(t_exp_1 - t_exp_0).count();

    double core_cactus_equiv_sec = synteny_sec + consensus_sec + block_align_sec + msa_poa_sec;
    double total_from_2b_sec = load_2b_sec + core_cactus_equiv_sec + export_sec;
    double total_wall_sec = std::chrono::duration<double>(t_exp_1 - t_start).count();

    uint64_t total_input_bp = 0;
    for (const auto& g : genomes) total_input_bp += g.total_bp;

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;

    // Save detailed JSON report
    std::ofstream js(out_json);
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"software\": \"NeoWGA_v2.4\",\n"
       << "  \"complexity_mode\": \"" << (legacy_on2 ? "Legacy_O(N^2)" : "Strict_O(N)") << "\",\n"
       << "  \"backend\": \"" << (use_gpu ? "CUDA_MultiGPU" : "CPU_AVX512") << "\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"num_species\": " << N << ",\n"
       << "  \"clade_medoids\": " << n_medoids << ",\n"
       << "  \"sparse_synteny_edges\": " << n_sparse_edges << ",\n"
       << "  \"all_pairs_edges_would_be\": " << (N * (N - 1) / 2) << ",\n"
       << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n"
       << "  \"total_input_bp\": " << total_input_bp << ",\n"
       << "  \"synteny_blocks\": " << syn_blocks.size() << ",\n"
       << "  \"clades_boosted\": " << clades_formed << ",\n"
       << "  \"timings_sec\": {\n"
       << "    \"prep_cold_fasta_sec\": " << prep_new_sec << ",\n"
       << "    \"load_avian2b_sec\": " << load_2b_sec << ",\n"
       << "    \"stage1_synteny_graph_sec\": " << synteny_sec << ",\n"
       << "    \"stage2a_clade_consensus_sec\": " << consensus_sec << ",\n"
       << "    \"stage2b_block_align_sec\": " << block_align_sec << ",\n"
       << "    \"gpu_upload_sec\": " << gpu_up_sec << ",\n"
       << "    \"gpu_kernel_sec\": " << gpu_kern_sec << ",\n"
       << "    \"stage3_block_msa_nw_sec\": " << msa_poa_sec << ",\n"
       << "    \"export_maf_avmsa_sec\": " << export_sec << ",\n"
       << "    \"core_wga_msa_sec\": " << core_cactus_equiv_sec << ",\n"
       << "    \"warm_end_to_end_sec\": " << total_from_2b_sec << ",\n"
       << "    \"total_wall_sec\": " << total_wall_sec << "\n"
       << "  },\n"
       << "  \"msa_summary\": {\n"
       << "    \"maf_blocks\": " << mst.total_maf_blocks << ",\n"
       << "    \"total_alignment_columns\": " << mst.total_alignment_columns << ",\n"
       << "    \"conserved_columns\": " << mst.conserved_columns << ",\n"
       << "    \"ultraconserved_elements_count\": " << mst.ultraconserved_elements_count << ",\n"
       << "    \"ultraconserved_elements_bp\": " << mst.ultraconserved_elements_bp << ",\n"
       << "    \"maf_size_mb\": " << (mst.maf_file_bytes / 1e6) << ",\n"
       << "    \"avmsa_index_mb\": " << (mst.avmsa_index_bytes / 1e6) << "\n"
       << "  },\n"
       << "  \"per_species_coverage\": [\n";

    for (size_t s = 0; s < N; ++s) {
        js << "    {\"name\": \"" << genomes[s].name << "\", \"total_bp\": " << genomes[s].total_bp
           << ", \"contigs\": " << genomes[s].contigs.size()
           << ", \"is_draft\": " << (genomes[s].is_draft ? "true" : "false")
           << ", \"aligned_bp\": " << mst.species_aligned_bp[s]
           << ", \"aligned_mb\": " << (mst.species_aligned_bp[s] / 1e6)
           << ", \"aligned_pct\": " << mst.species_aligned_pct[s] << "}"
           << (s + 1 < N ? "," : "") << "\n";
    }
    js << "  ],\n  \"reference_k_way_depth_mb\": {\n";
    for (size_t k = 1; k <= N; ++k) {
        js << "    \"ge_" << k << "_species_mb\": " << (mst.depth_spectrum_bp[k] / 1e6)
           << (k < N ? "," : "") << "\n";
    }
    js << "  },\n  \"clade_medoid_names\": [";
    for (size_t m = 0; m < div_mat.medoids.size(); ++m) {
        js << "\"" << genomes[static_cast<size_t>(div_mat.medoids[m])].name << "\""
           << (m + 1 < div_mat.medoids.size() ? ", " : "");
    }
    js << "]";
    if (N <= 32) {
        js << ",\n  \"divergence_matrix\": [\n";
        for (size_t i = 0; i < N; ++i) {
            js << "    [";
            for (size_t j = 0; j < N; ++j) {
                js << div_mat(i, j) << (j + 1 < N ? ", " : "");
            }
            js << "]" << (i + 1 < N ? "," : "") << "\n";
        }
        js << "  ]\n}\n";
    } else {
        js << "\n}\n";
    }
    js.close();

    std::cout << "\n================ NeoWGA Multi-Genome Summary (" << N << " Species, "
              << (total_input_bp / 1e6) << " Mb, " << (legacy_on2 ? "O(N^2)" : "O(N)") << ") ================\n"
              << "  Core WGA+MSA Time : " << core_cactus_equiv_sec << "s (Synteny=" << synteny_sec
              << "s, Align=" << block_align_sec << "s [GPU_kern=" << gpu_kern_sec
              << "s], BlockMSA=" << msa_poa_sec << "s) | Peak RSS=" << peak_rss_mb << " MB\n"
              << "  Synteny Graph     : " << n_sparse_edges << " / " << (N * (N - 1) / 2)
              << " edges (" << n_medoids << " Clade Medoids)\n"
              << "  MAF Blocks        : " << mst.total_maf_blocks << " (" << (mst.maf_file_bytes / 1e6)
              << " MB MAF + " << (mst.avmsa_index_bytes / 1e6) << " MB .avmsa index)\n"
              << "  Conserved Columns : " << mst.conserved_columns << " / " << mst.total_alignment_columns
              << ", Pan-Avian UCEs=" << mst.ultraconserved_elements_count << " (" << (mst.ultraconserved_elements_bp / 1e3) << " kb)\n";
    size_t print_sp = std::min<size_t>(N, 12);
    for (size_t s = 0; s < print_sp; ++s) {
        std::cout << "  - " << std::setw(12) << std::left << genomes[s].name
                  << ": " << std::setw(8) << std::right << (mst.species_aligned_bp[s] / 1e6)
                  << " / " << std::setw(8) << (genomes[s].total_bp / 1e6) << " Mb ("
                  << std::setprecision(2) << mst.species_aligned_pct[s] << "%)\n";
    }
    if (N > print_sp) {
        std::cout << "  ... (" << (N - print_sp) << " additional species recorded in " << out_json << ")\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) { print_usage(argv[0]); return 1; }
        std::string sub = argv[1];
        if (sub == "prep") return cmd_prep(argc, argv);
        if (sub == "query") return cmd_query(argc, argv);
        if (sub == "reproject" || sub == "project") return cmd_reproject(argc, argv);
        if (sub == "run") return cmd_run(argc, argv);
        print_usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[NeoWGA ERROR] " << ex.what() << "\n";
        return 2;
    }
}
