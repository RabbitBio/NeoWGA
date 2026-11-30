#include "wga_gpu_driver.hpp"
#include <fstream>
#include <iostream>

struct SpEntry {
    std::string name;
    std::string clade;
    bool is_draft = false;
};

std::vector<SpEntry> load_species_list(const std::string& meta_json_path) {
    std::ifstream in(meta_json_path);
    if (!in) throw std::runtime_error("Cannot open " + meta_json_path);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::vector<SpEntry> list;
    size_t pos = content.find("\"species\"");
    if (pos == std::string::npos) return list;
    size_t arr_end = content.find("]", pos);
    size_t cur = pos;
    while (true) {
        size_t nm_k = content.find("\"name\"", cur);
        if (nm_k == std::string::npos || nm_k > arr_end) break;
        auto extract_str = [&](size_t key_pos) -> std::string {
            size_t col = content.find(":", key_pos);
            size_t q1 = content.find("\"", col + 1);
            size_t q2 = content.find("\"", q1 + 1);
            return content.substr(q1 + 1, q2 - q1 - 1);
        };
        SpEntry e;
        e.name = extract_str(nm_k);
        size_t cl_k = content.find("\"clade\"", nm_k);
        e.clade = extract_str(cl_k);
        size_t dr_k = content.find("\"is_draft\"", cl_k);
        size_t col = content.find(":", dr_k);
        size_t comma = content.find_first_of(",}", col + 1);
        std::string bstr = content.substr(col + 1, comma - col - 1);
        e.is_draft = (bstr.find("true") != std::string::npos);
        list.push_back(e);
        cur = comma;
    }
    return list;
}

// Standalone Full Whole-Genome Pair Mode:
// avian_align wga_pair_cpu|wga_pair_gpu <genomeA.fa> <genomeB.fa> <out.paf> <out_stats.json> [threads]
int run_wga_pair_cli(const std::string& mode, const std::string& fa_a, const std::string& fa_b,
                     const std::string& out_paf, const std::string& out_stats, int threads) {
    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<avian::Genome> genomes(2);
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            genomes[0] = avian::load_genome_fasta(fa_a, 0, "GenomeA", "A", false);
        }
        #pragma omp section
        {
            genomes[1] = avian::load_genome_fasta(fa_b, 1, "GenomeB", "B", true);
        }
    }
    genomes[0].auto_softmask_repeats(16, 18);
    genomes[1].auto_softmask_repeats(16, 18);
    auto t1 = std::chrono::steady_clock::now();
    double load_sec = std::chrono::duration<double>(t1 - t0).count();

    auto boxes = avian::discover_whole_genome_synteny_boxes(genomes[0], genomes[1]);
    auto t2 = std::chrono::steady_clock::now();
    double anchor_sec = std::chrono::duration<double>(t2 - t1).count();

    double gpu_up_sec = 0.0, gpu_kern_sec = 0.0;
    std::vector<avian::AlignSegment> all_segs;

    if (mode == "wga_pair_cpu") {
        std::vector<std::vector<avian::AlignSegment>> box_segs(boxes.size());
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t bi = 0; bi < boxes.size(); ++bi) {
            const auto& bx = boxes[bi];
            avian::align_window_distant(
                genomes[0], bx.ctg_a, bx.start_a, bx.end_a,
                genomes[1], bx.ctg_b, bx.start_b, bx.end_b,
                bx.expected_strand, false, avian::DistantStrategy::IDEA1_MULTISEED_GAPPED,
                1950, 1, false, box_segs[bi]
            );
        }
        for (auto& v : box_segs) for (auto& s : v) all_segs.push_back(std::move(s));
    }
#ifdef USE_CUDA
    else if (mode == "wga_pair_gpu") {
        avian::CudaGenomeContext gpu_ctx;
        auto tu0 = std::chrono::steady_clock::now();
        gpu_ctx.upload_genomes(genomes);
        auto tu1 = std::chrono::steady_clock::now();
        gpu_up_sec = std::chrono::duration<double>(tu1 - tu0).count();

        std::vector<avian::GPUBatchBox> gboxes;
        gboxes.reserve(boxes.size());
        for (const auto& bx : boxes) {
            avian::append_tiled_gpu_box(
                gboxes, 0, genomes[0], bx.ctg_a, bx.start_a, bx.end_a,
                genomes[1], bx.ctg_b, bx.start_b, bx.end_b, bx.expected_strand, false, false, 1950, 1
            );
        }
        std::vector<std::vector<avian::RawHSP>> g_hsps;
        auto tk0 = std::chrono::steady_clock::now();
        gpu_ctx.run_boxes_on_gpus(genomes, gboxes, g_hsps);
        auto tk1 = std::chrono::steady_clock::now();
        gpu_kern_sec = std::chrono::duration<double>(tk1 - tk0).count();

        std::vector<std::vector<avian::AlignSegment>> box_segs(gboxes.size());
        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t bi = 0; bi < gboxes.size(); ++bi) {
            if (g_hsps[bi].empty()) continue;
            const auto& bx = gboxes[bi];
            const auto& ca = genomes[0].contigs[bx.ctg_a];
            const auto& cb = genomes[1].contigs[bx.ctg_b];
            uint32_t len_b = bx.eb - bx.sb;
            uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
            const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
            const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
            avian::chain_hsps_to_segments(
                g_hsps[bi], pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                0, bx.ctg_a, 1, bx.ctg_b, bx.strand, bx.high_gc != 0,
                bx.min_score, 1, false, false, box_segs[bi]
            );
        }
        for (auto& v : box_segs) for (auto& s : v) all_segs.push_back(std::move(s));
    }
#endif
    else {
        throw std::runtime_error("Unsupported WGA mode (compile with -DUSE_CUDA for GPU): " + mode);
    }

    avian::deduplicate_pair_segments(all_segs);
    auto t3 = std::chrono::steady_clock::now();
    double align_chain_sec = std::chrono::duration<double>(t3 - t2).count();

    size_t tp_bytes = 0, paf_bytes = 0, aligned_span_a = 0, total_matches = 0;
    for (const auto& s : all_segs) {
        tp_bytes += s.compact_bytes();
        paf_bytes += s.estimated_paf_cigar_bytes();
        aligned_span_a += (s.end_a - s.start_a);
        total_matches += s.matches;
    }

    avian::write_paf(out_paf, genomes, all_segs);

    std::ofstream js(out_stats);
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"mode\": \"" << mode << "\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"genome_a_bp\": " << genomes[0].total_bp << ",\n"
       << "  \"genome_b_bp\": " << genomes[1].total_bp << ",\n"
       << "  \"synteny_boxes\": " << boxes.size() << ",\n"
       << "  \"load_mask_sec\": " << load_sec << ",\n"
       << "  \"anchor_box_sec\": " << anchor_sec << ",\n"
       << "  \"gpu_upload_sec\": " << gpu_up_sec << ",\n"
       << "  \"gpu_kernel_sec\": " << gpu_kern_sec << ",\n"
       << "  \"align_and_chain_sec\": " << align_chain_sec << ",\n"
       << "  \"core_wga_sec\": " << (anchor_sec + align_chain_sec) << ",\n"
       << "  \"total_wall_sec\": " << (load_sec + anchor_sec + align_chain_sec) << ",\n"
       << "  \"segments\": " << all_segs.size() << ",\n"
       << "  \"aligned_span_a_bp\": " << aligned_span_a << ",\n"
       << "  \"total_matches_bp\": " << total_matches << ",\n"
       << "  \"tracepoint_mb\": " << (tp_bytes / 1e6) << ",\n"
       << "  \"est_paf_mb\": " << (paf_bytes / 1e6) << "\n"
       << "}\n";

    std::cout << "[" << mode << "] Full WGA (" << (genomes[0].total_bp / 1e6) << " Mb vs "
              << (genomes[1].total_bp / 1e6) << " Mb): boxes=" << boxes.size()
              << ", core=" << (anchor_sec + align_chain_sec) << "s (anchor=" << anchor_sec
              << "s, gpu_up=" << gpu_up_sec << "s, gpu_kern=" << gpu_kern_sec
              << "s, load=" << load_sec << "s), segs=" << all_segs.size()
              << ", aligned_A=" << (aligned_span_a / 1e6) << " Mb, TP_MB=" << (tp_bytes / 1e6)
              << " vs PAF_MB=" << (paf_bytes / 1e6) << "\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage:\n"
                  << "  Cohort: " << argv[0] << " <route_a_idea1|route_b_idea1|route_a_gpu|route_b_gpu> <dataset_dir> <out_paf> <out_stats_json> [threads]\n"
                  << "  FullWGA: " << argv[0] << " <wga_pair_cpu|wga_pair_gpu> <genomeA.fa> <genomeB.fa> <out_paf> <out_stats_json> [threads]\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "wga_pair_cpu" || mode == "wga_pair_gpu") {
        if (argc < 6) return 1;
        int th = (argc >= 7) ? std::stoi(argv[6]) : omp_get_max_threads();
        return run_wga_pair_cli(mode, argv[2], argv[3], argv[4], argv[5], th);
    }

    std::string data_dir = argv[2];
    std::string out_paf = argv[3];
    std::string out_stats = argv[4];
    int threads = (argc >= 6) ? std::stoi(argv[5]) : omp_get_max_threads();
    omp_set_num_threads(threads);

    auto entries = load_species_list(data_dir + "/species_meta.json");
    std::vector<avian::Genome> genomes(entries.size());

    auto t_load0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < entries.size(); ++i) {
        std::string fa = data_dir + "/genomes/" + entries[i].name + ".fa";
        genomes[i] = avian::load_genome_fasta(fa, static_cast<int>(i), entries[i].name, entries[i].clade, entries[i].is_draft);
        genomes[i].auto_softmask_repeats(13, 5);
    }
    avian::PanAvianLandmarkIndex lm_idx;
    lm_idx.build(data_dir + "/pan_avian_landmarks.fa");
    auto t_load1 = std::chrono::steady_clock::now();
    double load_mask_sec = std::chrono::duration<double>(t_load1 - t_load0).count();

    avian::PipelineStats stats;
    double gpu_up = 0.0, gpu_kern = 0.0;
    std::vector<avian::AlignSegment> segs;

    if (mode == "route_a_idea1" || mode == "route_a") {
        segs = avian::run_route_a(genomes, lm_idx, avian::DistantStrategy::IDEA1_MULTISEED_GAPPED, stats);
    } else if (mode == "route_a_idea2") {
        segs = avian::run_route_a(genomes, lm_idx, avian::DistantStrategy::IDEA2_RECURSIVE_DIRECT_DP, stats);
    } else if (mode == "route_b_idea1" || mode == "route_b") {
        segs = avian::run_route_b(genomes, lm_idx, avian::DistantStrategy::IDEA1_MULTISEED_GAPPED, stats);
    } else if (mode == "route_b_idea2") {
        segs = avian::run_route_b(genomes, lm_idx, avian::DistantStrategy::IDEA2_RECURSIVE_DIRECT_DP, stats);
    }
#ifdef USE_CUDA
    else if (mode == "route_a_gpu") {
        segs = avian::run_route_gpu(genomes, lm_idx, false, stats, gpu_up, gpu_kern);
    } else if (mode == "route_b_gpu") {
        segs = avian::run_route_gpu(genomes, lm_idx, true, stats, gpu_up, gpu_kern);
    }
#endif
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 2;
    }

    avian::write_paf(out_paf, genomes, segs);

    std::ofstream js(out_stats);
    js << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"mode\": \"" << stats.mode << "\",\n"
       << "  \"threads\": " << threads << ",\n"
       << "  \"load_and_softmask_sec\": " << load_mask_sec << ",\n"
       << "  \"landmark_sec\": " << stats.landmark_sec << ",\n"
       << "  \"gpu_upload_sec\": " << gpu_up << ",\n"
       << "  \"gpu_kernel_sec\": " << gpu_kern << ",\n"
       << "  \"align_sec\": " << stats.align_sec << ",\n"
       << "  \"graph_sec\": " << stats.graph_sec << ",\n"
       << "  \"core_wall_sec\": " << stats.wall_sec << ",\n"
       << "  \"total_wall_sec\": " << (load_mask_sec + stats.wall_sec) << ",\n"
       << "  \"direct_pairs_computed\": " << stats.direct_pairs_computed << ",\n"
       << "  \"close_pairs_computed\": " << stats.close_pairs_computed << ",\n"
       << "  \"distant_pairs_computed\": " << stats.distant_pairs_computed << ",\n"
       << "  \"total_segments\": " << stats.total_segments << ",\n"
       << "  \"tracepoint_bytes\": " << stats.tracepoint_bytes << ",\n"
       << "  \"est_paf_bytes\": " << stats.est_paf_bytes << "\n"
       << "}\n";

    std::cout << "[" << stats.mode << "] Done in " << stats.wall_sec << "s (gpu_up=" << gpu_up
              << "s, gpu_kern=" << gpu_kern << "s, load+mask=" << load_mask_sec
              << "s), direct_pairs=" << stats.direct_pairs_computed
              << ", segs=" << stats.total_segments
              << ", tracepoint_KB=" << (stats.tracepoint_bytes / 1024.0) << "\n";
    return 0;
}
