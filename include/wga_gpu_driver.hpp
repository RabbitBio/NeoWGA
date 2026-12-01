#pragma once

#include "gpu_aligner.hpp"
#include "pipelines.hpp"
#include <chrono>

namespace avian {

// Helper: Tile large SyntenyBox windows (> 32 kb on A) into parallel 32 kb GPU work-items (with 512 bp overlap)
// so all 84 SMs on each RTX A6000 stay 100% saturated!
inline void append_tiled_gpu_box(
    std::vector<GPUBatchBox>& gpu_boxes,
    int pair_idx,
    const Genome& ga, int ctg_a, uint32_t sa, uint32_t ea,
    const Genome& gb, int ctg_b, uint32_t sb, uint32_t eb,
    char strand, bool is_close, bool is_rescue, int32_t min_score, uint8_t source_mode
) {
    if (ea <= sa + 50 || eb <= sb + 50) return;
    uint32_t tot_b = static_cast<uint32_t>(gb.contigs[ctg_b].seq2b.size());
    uint8_t hgc = (ga.contigs[ctg_a].gc_frac > 0.54 || gb.contigs[ctg_b].gc_frac > 0.54) ? 1 : 0;

    constexpr uint32_t TILE_A = 32768u;
    constexpr uint32_t OV_A = 512u;
    uint32_t len_a = ea - sa;
    if (len_a <= TILE_A + 4096u) {
        gpu_boxes.push_back(GPUBatchBox{
            pair_idx, ga.id, ctg_a, sa, ea, gb.id, ctg_b, sb, eb, tot_b,
            strand, hgc, static_cast<uint8_t>(is_close ? 1 : 0), static_cast<uint8_t>(is_rescue ? 1 : 0),
            min_score, source_mode
        });
        return;
    }
    uint32_t len_b = eb - sb;
    for (uint32_t cur_a = sa; cur_a < ea; cur_a += (TILE_A - OV_A)) {
        uint32_t sub_ea = std::min(ea, cur_a + TILE_A);
        if (sub_ea <= cur_a + 50) break;
        // Proportionally narrow B window when box is colinear (+6 kb margin) unless rescue mode
        uint32_t sub_sb = sb, sub_eb = eb;
        if (!is_rescue && len_b > TILE_A + 8192u) {
            uint64_t num0 = (strand == '+') ? static_cast<uint64_t>(cur_a - sa) : static_cast<uint64_t>(ea - sub_ea);
            uint64_t num1 = (strand == '+') ? static_cast<uint64_t>(sub_ea - sa) : static_cast<uint64_t>(ea - cur_a);
            uint32_t est_s = sb + static_cast<uint32_t>((num0 * len_b) / len_a);
            uint32_t est_e = sb + static_cast<uint32_t>((num1 * len_b) / len_a);
            sub_sb = (est_s > 6000u && est_s - 6000u > sb) ? (est_s - 6000u) : sb;
            sub_eb = std::min(eb, est_e + 6000u);
        }
        gpu_boxes.push_back(GPUBatchBox{
            pair_idx, ga.id, ctg_a, cur_a, sub_ea, gb.id, ctg_b, sub_sb, sub_eb, tot_b,
            strand, hgc, static_cast<uint8_t>(is_close ? 1 : 0), static_cast<uint8_t>(is_rescue ? 1 : 0),
            min_score, source_mode
        });
        if (sub_ea == ea) break;
    }
}

#ifdef USE_CUDA
// Multi-species Route A & Route B accelerated by RTX A6000 GPU(s)!
inline std::vector<AlignSegment> run_route_gpu(
    const std::vector<Genome>& genomes,
    const PanAvianLandmarkIndex& lm_idx,
    bool use_route_b,
    PipelineStats& stats,
    double& out_gpu_upload_sec,
    double& out_gpu_kernel_sec
) {
    auto t0 = std::chrono::steady_clock::now();
    size_t N = genomes.size();
    std::vector<GenomeLandmarkMap> lmaps(N);
    std::vector<GenomeSketch> sketches(N);

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < N; ++i) {
        lmaps[i] = lm_idx.map_genome(genomes[i]);
        sketches[i] = build_genome_sketch(genomes[i]);
    }
    auto t1 = std::chrono::steady_clock::now();

    if (!use_route_b) {
        // Route A GPU: Batch all Synteny Boxes across all N*(N-1)/2 pairs onto A6000 GPUs!
        CudaGenomeContext gpu_ctx;
        auto tu0 = std::chrono::steady_clock::now();
        gpu_ctx.upload_genomes(genomes);
        auto tu1 = std::chrono::steady_clock::now();
        out_gpu_upload_sec = std::chrono::duration<double>(tu1 - tu0).count();

        std::vector<std::pair<int, int>> pairs;
        for (size_t i = 0; i < N; ++i)
            for (size_t j = i + 1; j < N; ++j)
                pairs.push_back({static_cast<int>(i), static_cast<int>(j)});

        std::vector<GPUBatchBox> all_boxes;
        std::vector<double> pair_divs(pairs.size());
        std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> covs_a(pairs.size()), covs_b(pairs.size());

        for (size_t p = 0; p < pairs.size(); ++p) {
            int i = pairs[p].first, j = pairs[p].second;
            double d = estimate_divergence(sketches[i], sketches[j]);
            pair_divs[p] = d;
            if (d < 0.135) ++stats.close_pairs_computed; else ++stats.distant_pairs_computed;
            bool is_close = (d < 0.135);
            int32_t bmin = is_close ? 1600 : 1950;

            covs_a[p].resize(genomes[i].contigs.size());
            covs_b[p].resize(genomes[j].contigs.size());
            auto boxes = build_pairwise_synteny_boxes(genomes[i], lmaps[i], genomes[j], lmaps[j]);
            for (const auto& bx : boxes) {
                if (!bx.is_boundary_or_inversion) {
                    if (bx.end_a > bx.start_a + 800) covs_a[p][bx.ctg_a].push_back({bx.start_a + 400, bx.end_a - 400});
                    if (bx.end_b > bx.start_b + 800) covs_b[p][bx.ctg_b].push_back({bx.start_b + 400, bx.end_b - 400});
                }
                char opp = (bx.expected_strand == '+') ? '-' : '+';
                append_tiled_gpu_box(all_boxes, static_cast<int>(p), genomes[i], bx.ctg_a, bx.start_a, bx.end_a,
                                     genomes[j], bx.ctg_b, bx.start_b, bx.end_b, bx.expected_strand, is_close, false, bmin, is_close ? 0 : 1);
                append_tiled_gpu_box(all_boxes, static_cast<int>(p), genomes[i], bx.ctg_a, bx.start_a, bx.end_a,
                                     genomes[j], bx.ctg_b, bx.start_b, bx.end_b, opp, is_close, false, bmin + 450, is_close ? 0 : 1);
            }
        }

        std::vector<std::vector<RawHSP>> box_hsps;
        auto tk0 = std::chrono::steady_clock::now();
        gpu_ctx.run_boxes_on_gpus(genomes, all_boxes, box_hsps);
        auto tk1 = std::chrono::steady_clock::now();
        out_gpu_kernel_sec = std::chrono::duration<double>(tk1 - tk0).count();

        // Group box indices by pair_idx for parallel CPU colinear chaining + rescue!
        std::vector<std::vector<size_t>> boxes_of_pair(pairs.size());
        for (size_t bi = 0; bi < all_boxes.size(); ++bi) {
            boxes_of_pair[all_boxes[bi].pair_idx].push_back(bi);
        }

        std::vector<std::vector<AlignSegment>> per_pair(pairs.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t p = 0; p < pairs.size(); ++p) {
            int i = pairs[p].first, j = pairs[p].second;
            std::vector<AlignSegment> segs;
            for (size_t bi : boxes_of_pair[p]) {
                const auto& bx = all_boxes[bi];
                auto& hsps = box_hsps[bi];
                if (hsps.empty()) continue;
                const auto& ca = genomes[bx.sp_a].contigs[bx.ctg_a];
                const auto& cb = genomes[bx.sp_b].contigs[bx.ctg_b];
                uint32_t len_b = bx.eb - bx.sb;
                uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
                const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
                const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
                chain_hsps_to_segments(
                    hsps, pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                    bx.sp_a, bx.ctg_a, bx.sp_b, bx.ctg_b, bx.strand, bx.high_gc != 0,
                    bx.min_score, bx.source_mode, false, false, segs
                );
            }
            // Fast CPU unmatched rescue on remaining unanchored slices
            std::vector<PackedSlice> sla, slb;
            Genome vga = build_unmatched_pack(genomes[i], covs_a[p], sla);
            Genome vgb = build_unmatched_pack(genomes[j], covs_b[p], slb);
            if (!sla.empty() && !slb.empty()) {
                uint32_t la = static_cast<uint32_t>(vga.contigs[0].seq2b.size());
                uint32_t lb = static_cast<uint32_t>(vgb.contigs[0].seq2b.size());
                std::vector<AlignSegment> r_segs;
                bool is_c = (pair_divs[p] < 0.135);
                int32_t rmin = is_c ? 2700 : 3800;
                if (is_c) {
                    align_window_close(vga, 0, 0, la, vgb, 0, 0, lb, '+', rmin, 2, true, r_segs);
                    align_window_close(vga, 0, 0, la, vgb, 0, 0, lb, '-', rmin, 2, true, r_segs);
                } else {
                    align_window_distant(vga, 0, 0, la, vgb, 0, 0, lb, '+', true, DistantStrategy::IDEA1_MULTISEED_GAPPED, rmin, 2, true, r_segs);
                    align_window_distant(vga, 0, 0, la, vgb, 0, 0, lb, '-', true, DistantStrategy::IDEA1_MULTISEED_GAPPED, rmin, 2, true, r_segs);
                }
                for (auto& rs : r_segs) {
                    int cao = 0, cbo = 0; uint32_t sao = 0, eao = 0, sbo = 0, ebo = 0;
                    if (unpack_coord(sla, rs.start_a, rs.end_a, cao, sao, eao) &&
                        unpack_coord(slb, rs.start_b, rs.end_b, cbo, sbo, ebo)) {
                        rs.sp_a = i; rs.ctg_a = cao; rs.start_a = sao; rs.end_a = eao;
                        rs.sp_b = j; rs.ctg_b = cbo; rs.start_b = sbo; rs.end_b = ebo;
                        segs.push_back(std::move(rs));
                    }
                }
            }
            deduplicate_pair_segments(segs);
            filter_paralog_noise_unbiased(segs);
            per_pair[p] = std::move(segs);
        }
        auto t2 = std::chrono::steady_clock::now();

        std::vector<AlignSegment> all_segs;
        for (auto& v : per_pair) {
            for (auto& s : v) {
                stats.tracepoint_bytes += s.compact_bytes();
                stats.est_paf_bytes += s.estimated_paf_cigar_bytes();
                all_segs.push_back(std::move(s));
            }
        }
        auto t3 = std::chrono::steady_clock::now();
        stats.mode = "Route_A_GPU_A6000";
        stats.landmark_sec = std::chrono::duration<double>(t1 - t0).count();
        stats.align_sec = std::chrono::duration<double>(t2 - t1).count();
        stats.graph_sec = std::chrono::duration<double>(t3 - t2).count();
        stats.wall_sec = std::chrono::duration<double>(t3 - t0).count();
        stats.direct_pairs_computed = pairs.size();
        stats.total_segments = all_segs.size();
        return all_segs;
    }

    // Route B GPU: Clade Consensus Pangenome + GPU-accelerated Intra- & Inter-Clade Alignment!
    // (Uses GPU context for the heavy inter-clade consensus genomes!)
    std::vector<std::vector<double>> dist_mat(N, std::vector<double>(N, 0.0));
    std::vector<int> parent(N);
    for (size_t i = 0; i < N; ++i) parent[i] = static_cast<int>(i);
    auto find_p = [&](auto& self, int x) -> int { return parent[x] == x ? x : (parent[x] = self(self, parent[x])); };
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            double d = estimate_divergence(sketches[i], sketches[j]);
            dist_mat[i][j] = dist_mat[j][i] = d;
            if (d < 0.125) {
                int pi = find_p(find_p, static_cast<int>(i)), pj = find_p(find_p, static_cast<int>(j));
                if (pi != pj) parent[pi] = pj;
            }
        }
    }
    std::map<int, std::vector<int>> comp_map;
    for (size_t i = 0; i < N; ++i) comp_map[find_p(find_p, static_cast<int>(i))].push_back(static_cast<int>(i));

    struct CladeRep {
        int rep_sp = 0;
        std::vector<int> members;
        Genome pan_genome;
        GenomeLandmarkMap pan_lmap;
        std::unordered_map<int, std::tuple<int, int, uint32_t>> aux_origin;
    };
    std::vector<CladeRep> clades;
    for (auto& [root_id, mems] : comp_map) {
        int best_sp = mems[0]; double best_avg = 0.0;
        for (int sp : mems) {
            double avg = static_cast<double>(genomes[sp].total_bp) / std::max<size_t>(1, genomes[sp].contigs.size());
            if (avg > best_avg) { best_avg = avg; best_sp = sp; }
        }
        CladeRep cr; cr.rep_sp = best_sp; cr.members = mems; cr.pan_genome = genomes[best_sp];
        clades.push_back(std::move(cr));
    }

    std::vector<std::pair<int, int>> intra_pairs;
    for (const auto& cr : clades) {
        for (size_t u = 0; u < cr.members.size(); ++u)
            for (size_t v = u + 1; v < cr.members.size(); ++v)
                intra_pairs.push_back({std::min(cr.members[u], cr.members[v]), std::max(cr.members[u], cr.members[v])});
    }

    std::vector<std::vector<AlignSegment>> intra_results(intra_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < intra_pairs.size(); ++p) {
        int i = intra_pairs[p].first, j = intra_pairs[p].second;
        auto segs = align_species_pair(genomes[i], lmaps[i], genomes[j], lmaps[j], dist_mat[i][j], DistantStrategy::IDEA1_MULTISEED_GAPPED);
        filter_paralog_noise_unbiased(segs);
        intra_results[p] = std::move(segs);
    }

    std::map<std::pair<int, int>, std::vector<DirectedTPMap>> intra_proj;
    for (const auto& vec : intra_results) {
        for (const auto& s : vec) {
            intra_proj[{s.sp_a, s.sp_b}].push_back(make_directed_map(s, true));
            intra_proj[{s.sp_b, s.sp_a}].push_back(make_directed_map(s, false));
        }
    }

    std::vector<Genome> pan_vec(clades.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t c_idx = 0; c_idx < clades.size(); ++c_idx) {
        auto& cr = clades[c_idx];
        synthesize_clade_consensus_inplace(cr.pan_genome, cr.rep_sp, cr.members, genomes, intra_proj);
        cr.pan_genome.id = static_cast<int>(c_idx);
        cr.pan_lmap = lm_idx.map_genome(cr.pan_genome);
        pan_vec[c_idx] = cr.pan_genome;
    }

    CudaGenomeContext gpu_ctx;
    auto tu0 = std::chrono::steady_clock::now();
    gpu_ctx.upload_genomes(pan_vec);
    auto tu1 = std::chrono::steady_clock::now();
    out_gpu_upload_sec = std::chrono::duration<double>(tu1 - tu0).count();

    std::vector<std::pair<int, int>> clade_pairs;
    for (size_t u = 0; u < clades.size(); ++u)
        for (size_t v = u + 1; v < clades.size(); ++v)
            clade_pairs.push_back({static_cast<int>(u), static_cast<int>(v)});

    std::vector<GPUBatchBox> inter_boxes;
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> icov_a(clade_pairs.size()), icov_b(clade_pairs.size());
    for (size_t p = 0; p < clade_pairs.size(); ++p) {
        int cu = clade_pairs[p].first, cv = clade_pairs[p].second;
        icov_a[p].resize(pan_vec[cu].contigs.size());
        icov_b[p].resize(pan_vec[cv].contigs.size());
        auto boxes = build_pairwise_synteny_boxes(pan_vec[cu], clades[cu].pan_lmap, pan_vec[cv], clades[cv].pan_lmap);
        for (const auto& bx : boxes) {
            if (!bx.is_boundary_or_inversion) {
                if (bx.end_a > bx.start_a + 800) icov_a[p][bx.ctg_a].push_back({bx.start_a + 400, bx.end_a - 400});
                if (bx.end_b > bx.start_b + 800) icov_b[p][bx.ctg_b].push_back({bx.start_b + 400, bx.end_b - 400});
            }
            char opp = (bx.expected_strand == '+') ? '-' : '+';
            append_tiled_gpu_box(inter_boxes, static_cast<int>(p), pan_vec[cu], bx.ctg_a, bx.start_a, bx.end_a,
                                 pan_vec[cv], bx.ctg_b, bx.start_b, bx.end_b, bx.expected_strand, false, false, 1950, 1);
            append_tiled_gpu_box(inter_boxes, static_cast<int>(p), pan_vec[cu], bx.ctg_a, bx.start_a, bx.end_a,
                                 pan_vec[cv], bx.ctg_b, bx.start_b, bx.end_b, opp, false, false, 2400, 1);
        }
    }

    std::vector<std::vector<RawHSP>> inter_hsps;
    auto tk0 = std::chrono::steady_clock::now();
    gpu_ctx.run_boxes_on_gpus(pan_vec, inter_boxes, inter_hsps);
    auto tk1 = std::chrono::steady_clock::now();
    out_gpu_kernel_sec = std::chrono::duration<double>(tk1 - tk0).count();

    std::vector<std::vector<size_t>> ibox_of(clade_pairs.size());
    for (size_t bi = 0; bi < inter_boxes.size(); ++bi) ibox_of[inter_boxes[bi].pair_idx].push_back(bi);

    std::vector<std::vector<AlignSegment>> inter_clade_results(clade_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < clade_pairs.size(); ++p) {
        int cu = clade_pairs[p].first, cv = clade_pairs[p].second;
        std::vector<AlignSegment> segs;
        for (size_t bi : ibox_of[p]) {
            const auto& bx = inter_boxes[bi];
            auto& hsps = inter_hsps[bi];
            if (hsps.empty()) continue;
            const auto& ca = pan_vec[cu].contigs[bx.ctg_a];
            const auto& cb = pan_vec[cv].contigs[bx.ctg_b];
            uint32_t len_b = bx.eb - bx.sb;
            uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
            const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
            const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
            chain_hsps_to_segments(
                hsps, pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                cu, bx.ctg_a, cv, bx.ctg_b, bx.strand, bx.high_gc != 0, bx.min_score, 1, false, false, segs
            );
        }
        deduplicate_pair_segments(segs);
        filter_paralog_noise_unbiased(segs);
        inter_clade_results[p] = std::move(segs);
    }
    auto t2 = std::chrono::steady_clock::now();

    // Project to members (identical to Route B)
    struct ProjectedSlice { int ctg; uint32_t s, e; char rel_strand; uint32_t pan_sub_s, pan_sub_e; };
    auto project_to_member = [&](int c_idx, int pan_ctg, uint32_t ps, uint32_t pe, int target_sp) -> std::vector<ProjectedSlice> {
        std::vector<ProjectedSlice> out_p;
        const auto& cr = clades[c_idx];
        if (pe <= ps + 32) return out_p;
        if (target_sp == cr.rep_sp) {
            out_p.push_back({pan_ctg, ps, pe, '+', ps, pe});
            return out_p;
        }
        auto m_it = intra_proj.find({cr.rep_sp, target_sp});
        if (m_it == intra_proj.end()) return out_p;
        for (const auto& dm : m_it->second) {
            if (dm.src_ctg != pan_ctg) continue;
            uint32_t ov_s = std::max(ps, dm.src_s), ov_e = std::min(pe, dm.src_e);
            if (ov_e > ov_s + 32) {
                auto [ts, te] = dm.project_subslice(ov_s, ov_e);
                uint32_t tot_len = static_cast<uint32_t>(genomes[target_sp].contigs[dm.dst_ctg].seq2b.size());
                ts = (ts > 6) ? (ts - 6) : 0;
                te = std::min(tot_len, te + 6);
                if (te > ts + 32) out_p.push_back({dm.dst_ctg, ts, te, dm.strand, ov_s, ov_e});
            }
        }
        return out_p;
    };

    std::vector<std::vector<AlignSegment>> projected_batches(clade_pairs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t p = 0; p < clade_pairs.size(); ++p) {
        int cu = clade_pairs[p].first, cv = clade_pairs[p].second;
        std::vector<AlignSegment> batch;
        for (const auto& cs : inter_clade_results[p]) {
            DirectedTPMap cs_a2b = make_directed_map(cs, true);
            for (int sp_u : clades[cu].members) {
                auto slices_u = project_to_member(cu, cs.ctg_a, cs.start_a, cs.end_a, sp_u);
                for (int sp_v : clades[cv].members) {
                    auto slices_v = project_to_member(cv, cs.ctg_b, cs.start_b, cs.end_b, sp_v);
                    for (const auto& su : slices_u) {
                        auto [req_vb_s, req_vb_e] = cs_a2b.project_subslice(su.pan_sub_s, su.pan_sub_e);
                        if (req_vb_e <= req_vb_s + 32) continue;
                        for (const auto& sv : slices_v) {
                            uint32_t ov_b_s = std::max(req_vb_s, sv.pan_sub_s), ov_b_e = std::min(req_vb_e, sv.pan_sub_e);
                            if (ov_b_e <= ov_b_s + 32) continue;
                            auto trim_slice = [](const ProjectedSlice& sl, uint32_t sub_lo, uint32_t sub_hi) -> std::pair<uint32_t, uint32_t> {
                                uint32_t p_span = std::max<uint32_t>(1u, sl.pan_sub_e - sl.pan_sub_s);
                                double f0 = std::clamp(static_cast<double>(sub_lo - sl.pan_sub_s) / p_span, 0.0, 1.0);
                                double f1 = std::clamp(static_cast<double>(sub_hi - sl.pan_sub_s) / p_span, 0.0, 1.0);
                                uint32_t L = sl.e - sl.s;
                                if (sl.rel_strand == '+') return {sl.s + static_cast<uint32_t>(f0 * L), sl.s + static_cast<uint32_t>(f1 * L)};
                                else                      return {sl.e - static_cast<uint32_t>(f1 * L), sl.e - static_cast<uint32_t>(f0 * L)};
                            };
                            double fb0 = static_cast<double>(ov_b_s - req_vb_s) / std::max<uint32_t>(1u, req_vb_e - req_vb_s);
                            double fb1 = static_cast<double>(ov_b_e - req_vb_s) / std::max<uint32_t>(1u, req_vb_e - req_vb_s);
                            if (cs.strand == '-') { double t = 1.0 - fb1; fb1 = 1.0 - fb0; fb0 = t; }
                            uint32_t u_span = su.pan_sub_e - su.pan_sub_s;
                            auto [ua_s, ua_e] = trim_slice(su, su.pan_sub_s + static_cast<uint32_t>(fb0 * u_span), su.pan_sub_s + static_cast<uint32_t>(fb1 * u_span));
                            auto [vb_s, vb_e] = trim_slice(sv, ov_b_s, ov_b_e);
                            if (ua_e <= ua_s + 32 || vb_e <= vb_s + 32) continue;
                            char net_st = '+';
                            if (su.rel_strand == '-') net_st = (net_st == '+') ? '-' : '+';
                            if (cs.strand == '-')     net_st = (net_st == '+') ? '-' : '+';
                            if (sv.rel_strand == '-') net_st = (net_st == '+') ? '-' : '+';
                            int oa = sp_u, oca = su.ctg; uint32_t osa = ua_s, oea = ua_e;
                            int ob = sp_v, ocb = sv.ctg; uint32_t osb = vb_s, oeb = vb_e;
                            if (oa > ob) { std::swap(oa, ob); std::swap(oca, ocb); std::swap(osa, osb); std::swap(oea, oeb); }
                            AlignSegment seg;
                            seg.sp_a = oa; seg.ctg_a = oca; seg.start_a = osa; seg.end_a = oea;
                            seg.sp_b = ob; seg.ctg_b = ocb; seg.start_b = osb; seg.end_b = oeb;
                            seg.strand = net_st; seg.score = cs.score; seg.aln_len = std::max(oea - osa, oeb - osb);
                            seg.matches = static_cast<uint32_t>(seg.aln_len * 0.78); seg.source_mode = 3;
                            seg.tracepoints.resize(std::max<uint32_t>(1u, ((oea - osa) + 63u) / 64u), {64, 64});
                            batch.push_back(std::move(seg));
                        }
                    }
                }
            }
        }
        projected_batches[p] = std::move(batch);
    }

    std::map<std::pair<int, int>, std::vector<AlignSegment>> final_pair_map;
    size_t graph_tp_bytes = 0;
    for (auto& v : intra_results) for (auto& s : v) { graph_tp_bytes += s.compact_bytes(); final_pair_map[{s.sp_a, s.sp_b}].push_back(std::move(s)); }
    for (const auto& v : inter_clade_results) for (const auto& s : v) graph_tp_bytes += s.compact_bytes();
    for (auto& b : projected_batches) for (auto& s : b) final_pair_map[{s.sp_a, s.sp_b}].push_back(std::move(s));

    std::vector<AlignSegment> all_segs;
    for (auto& [kv, vec] : final_pair_map) {
        deduplicate_pair_segments(vec);
        for (auto& s : vec) { stats.est_paf_bytes += s.estimated_paf_cigar_bytes(); all_segs.push_back(std::move(s)); }
    }
    auto t3 = std::chrono::steady_clock::now();
    stats.mode = "Route_B_GPU_A6000";
    stats.landmark_sec = std::chrono::duration<double>(t1 - t0).count();
    stats.align_sec = std::chrono::duration<double>(t2 - t1).count();
    stats.graph_sec = std::chrono::duration<double>(t3 - t2).count();
    stats.wall_sec = std::chrono::duration<double>(t3 - t0).count();
    stats.close_pairs_computed = intra_pairs.size();
    stats.distant_pairs_computed = clade_pairs.size();
    stats.direct_pairs_computed = intra_pairs.size() + clade_pairs.size();
    stats.total_segments = all_segs.size();
    stats.tracepoint_bytes = graph_tp_bytes;
    return all_segs;
}
#endif

// ============================================================================
// Standalone Full Vertebrate Whole-Genome Pair Aligner (`1.1 Gb x 1.1 Gb`)!
// Automatically discovers single-copy conserved Exon/UCE Synteny Boxes in O(L)
// across arbitrary multi-scaffold assemblies (e.g. galGal6 Chicken vs melGal5 Turkey)
// and executes all boxes on either Multi-Core AVX-512 CPU or RTX A6000 GPU(s)!
// ============================================================================
inline std::vector<SyntenyBox> discover_whole_genome_synteny_boxes(const Genome& ga, const Genome& gb) {
    struct AnchorSeed {
        uint64_t key;
        int ctg;
        uint32_t pos;
        uint8_t is_rc;
    };

    // Extract 1/16 subsampled Codon-Wobble + Exact k=19 anchors in parallel across contigs
    auto extract_anchors = [](const Genome& g) {
        std::vector<std::vector<AnchorSeed>> per_ctg(g.contigs.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t c = 0; c < g.contigs.size(); ++c) {
            const auto& ctg = g.contigs[c];
            size_t n = ctg.seq2b.size();
            if (n < 500) continue; // ignore ultra-tiny <500bp unplaced fragments during macro-synteny discovery
            auto& out = per_ctg[c];
            const uint64_t mask21 = (1ull << 42) - 1ull;
            uint64_t f21 = 0, r21 = 0;
            int run = 0;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = ctg.seq2b[i];
                if (b >= 4 || ctg.softmask[i]) { run = 0; f21 = r21 = 0; continue; }
                f21 = ((f21 << 2) | b) & mask21;
                r21 = (r21 >> 2) | (static_cast<uint64_t>(3 - b) << 40);
                if (++run >= 21) {
                    uint64_t canon = std::min(f21, r21);
                    uint64_t h = canon * 11400714819323198485ull;
                    // 1/128 subsample -> ~7M raw / single-copy conserved 21-mer anchors per 1.1 Gb bird genome (~1 per 1.8 kb)!
                    if ((h & 127ull) == 0ull) {
                        out.push_back({canon, static_cast<int>(c), static_cast<uint32_t>(i - 20), static_cast<uint8_t>(r21 < f21 ? 1 : 0)});
                    }
                }
            }
        }
        size_t tot = 0;
        for (const auto& v : per_ctg) tot += v.size();
        std::vector<AnchorSeed> flat;
        flat.reserve(tot);
        for (auto& v : per_ctg) {
            flat.insert(flat.end(), v.begin(), v.end());
            std::vector<AnchorSeed>().swap(v);
        }
        std::sort(flat.begin(), flat.end(), [](const AnchorSeed& x, const AnchorSeed& y) { return x.key < y.key; });

        // Retain ONLY strictly single-copy anchors within this genome!
        std::vector<AnchorSeed> uniq;
        uniq.reserve(flat.size());
        size_t idx = 0;
        while (idx < flat.size()) {
            size_t nxt = idx + 1;
            while (nxt < flat.size() && flat[nxt].key == flat[idx].key) ++nxt;
            if (nxt - idx == 1) uniq.push_back(flat[idx]);
            idx = nxt;
        }
        return uniq;
    };

    auto anc_a = extract_anchors(ga);
    auto anc_b = extract_anchors(gb);

    struct MatchedAnchor {
        int ctg_a, ctg_b;
        char strand;
        uint32_t pa, pb;
    };
    std::vector<MatchedAnchor> matches;
    matches.reserve(std::min(anc_a.size(), anc_b.size()));

    size_t ia = 0, ib = 0;
    while (ia < anc_a.size() && ib < anc_b.size()) {
        if (anc_a[ia].key < anc_b[ib].key) { ++ia; continue; }
        if (anc_b[ib].key < anc_a[ia].key) { ++ib; continue; }
        char st = (anc_a[ia].is_rc == anc_b[ib].is_rc) ? '+' : '-';
        matches.push_back({anc_a[ia].ctg, anc_b[ib].ctg, st, anc_a[ia].pos, anc_b[ib].pos});
        ++ia; ++ib;
    }

    // Sort by (ctg_a, ctg_b, strand, pa) and cluster colinear anchor runs into tight ~25-45 kb Synteny Boxes!
    std::sort(matches.begin(), matches.end(), [](const MatchedAnchor& x, const MatchedAnchor& y) {
        if (x.ctg_a != y.ctg_a) return x.ctg_a < y.ctg_a;
        if (x.ctg_b != y.ctg_b) return x.ctg_b < y.ctg_b;
        if (x.strand != y.strand) return x.strand < y.strand;
        return x.pa < y.pa;
    });

    std::vector<SyntenyBox> boxes;
    size_t i = 0;
    bool prev_was_span_split = false;
    while (i < matches.size()) {
        size_t j = i + 1;
        bool split_for_span = false;
        while (j < matches.size() &&
               matches[j].ctg_a == matches[i].ctg_a &&
               matches[j].ctg_b == matches[i].ctg_b &&
               matches[j].strand == matches[i].strand) {
            int64_t da = static_cast<int64_t>(matches[j].pa) - static_cast<int64_t>(matches[j - 1].pa);
            int64_t db = (matches[i].strand == '+')
                         ? (static_cast<int64_t>(matches[j].pb) - static_cast<int64_t>(matches[j - 1].pb))
                         : (static_cast<int64_t>(matches[j - 1].pb) - static_cast<int64_t>(matches[j].pb));
            if (da < 0 || db < -500 || da > 65000 || db > 65000 || std::abs(da - db) > 25000) {
                break;
            }
            // Cap box span around ~30 kb for optimal L2/GPU-SM granularity while sharing boundary anchor j-1!
            uint32_t span_so_far = matches[j].pa - matches[i].pa;
            if (j - i >= 2 && span_so_far > 30000) {
                split_for_span = true;
                break;
            }
            ++j;
        }
        // Require >= 2 colinear single-copy 21-mer anchors (or 1 anchor on small scaffolds 1-10 kb)
        uint32_t len_a = static_cast<uint32_t>(ga.contigs[matches[i].ctg_a].seq2b.size());
        uint32_t len_b = static_cast<uint32_t>(gb.contigs[matches[i].ctg_b].seq2b.size());
        if (j - i >= 2 || (len_b >= 1000 && len_b < 10000)) {
            uint32_t min_pa = matches[i].pa, max_pa = matches[j - 1].pa + 21;
            uint32_t min_pb = std::min(matches[i].pb, matches[j - 1].pb);
            uint32_t max_pb = std::max(matches[i].pb, matches[j - 1].pb) + 21;
            uint32_t pad_l = prev_was_span_split ? 512u : 8000u;
            uint32_t pad_r = split_for_span ? 512u : 8000u;
            uint32_t sa = (min_pa > pad_l) ? (min_pa - pad_l) : 0;
            uint32_t ea = std::min(len_a, max_pa + pad_r);
            uint32_t pad_bl = (matches[i].strand == '+') ? pad_l : pad_r;
            uint32_t pad_br = (matches[i].strand == '+') ? pad_r : pad_l;
            uint32_t sb = (min_pb > pad_bl) ? (min_pb - pad_bl) : 0;
            uint32_t eb = std::min(len_b, max_pb + pad_br);
            boxes.push_back({matches[i].ctg_a, sa, ea, matches[i].ctg_b, sb, eb, matches[i].strand, false});
        }
        prev_was_span_split = split_for_span;
        i = split_for_span ? (j - 1) : j;
    }
    return boxes;
}

} // namespace avian
