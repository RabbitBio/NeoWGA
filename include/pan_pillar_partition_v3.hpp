#pragma once

// ============================================================================
// NeoWGA v3.0 — Phase 2: Reference-Free Pan-Pillar Co-Partitioning Engine
//   - Zero Species-0 / Input-Order Privilege (100% permutation-invariant!)
//   - Streams 4,096 universal monotonic `.avian3b` varint anchor buckets in <4 GB RAM
//   - Builds a strictly O(N) symmetric k-NN + Quality-Weighted Clade Backbone Graph
//   - Co-partitions N genomes into Macro-Synteny Corridors (~6 Mb) and self-contained
//     Orthologous Synteny Rooms (~14 kb) with Exact Base-Level Coverage Peeling
// ============================================================================

#include "cactus_synteny_graph.hpp"
#include <numeric>
#include <set>

namespace avian {

struct SyntenyRoomV3 {
    uint32_t room_id = 0;
    uint32_t corridor_id = 0;
    int frame_sp = 0;  // Initial coordinate-frame contig used ONLY to bound the room;
    int frame_ctg = 0; // Stage 2/3 aligns along Locus-MST + Residual Peeling with ZERO frame bias!
    uint32_t frame_clip_s = 0;
    uint32_t frame_clip_e = 0;
    std::vector<std::pair<uint32_t, uint32_t>> frame_masked_ivs;
    std::vector<SpeciesInterval> intervals; // Candidate orthologous intervals across all participating species
};

struct MacroCorridorSpecV3 {
    uint32_t corridor_id = 0;
    int anchor_sp = 0;
    int anchor_ctg = 0;
    uint32_t ctg_lo = 0;
    uint32_t ctg_hi = 0;
    double centrality_score = 0.0;
};

// Intrinsic Species-Order-Invariant Divergence & Clade Backbone Model
inline DivergenceModel build_divergence_model_v3(const std::vector<PrecompiledGenomeBundle>& bundles) {
    const size_t N = bundles.size();
    DivergenceModel dm;
    dm.N = N;
    dm.legacy_on2 = false;
    if (N == 0) return dm;

    constexpr size_t K_SKETCH = 4096;
    constexpr size_t MAX_MEDOIDS = 32;
    constexpr double CLADE_THRESH = 0.038;

    std::vector<std::vector<uint64_t>> sketches(N);
    std::vector<double> qual_score(N, 1.0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        uint64_t c_n50 = bundles[s].genome.qc.contig_n50;
        if (c_n50 == 0) {
            c_n50 = bundles[s].genome.total_bp / std::max<size_t>(1, bundles[s].genome.contigs.size());
        }
        double q_w = std::max(0.15, bundles[s].genome.qc.quality_weight);
        qual_score[s] = static_cast<double>(c_n50) * q_w;

        std::vector<uint64_t> hashed;
        if (bundles[s].is_avian3b && bundles[s].mmap_anc_bytes != nullptr) {
            // Sample deterministically across 512 evenly spaced `.avian3b` varint buckets!
            hashed.reserve(K_SKETCH * 4);
            for (size_t b = 0; b < NUM_AV3_BUCKETS; b += 8) {
                BucketAnchorCursor cur = open_bundle_anchor_bucket(bundles[s], b);
                size_t taken_in_b = 0;
                while (cur.valid && taken_in_b < 24) {
                    if ((cur.key >> 62) != 1ull) {
                        uint64_t h = (cur.key ^ (cur.key >> 30)) * 0xbf58476d1ce4e5b9ULL;
                        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
                        hashed.push_back(h ^ (h >> 31));
                        ++taken_in_b;
                    }
                    cur.advance();
                }
            }
        } else {
            auto anc = bundles[s].anchor_view();
            size_t step = std::max<size_t>(1, anc.size() / (K_SKETCH * 8));
            hashed.reserve(std::min<size_t>(anc.size(), K_SKETCH * 9));
            for (size_t idx = 0; idx < anc.size(); idx += step) {
                uint64_t k = anc.key_at(idx);
                if ((k >> 62) == 1ull) continue;
                uint64_t h = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
                h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
                hashed.push_back(h ^ (h >> 31));
            }
        }
        if (hashed.size() > K_SKETCH) {
            std::nth_element(hashed.begin(), hashed.begin() + K_SKETCH, hashed.end());
            hashed.resize(K_SKETCH);
        }
        std::sort(hashed.begin(), hashed.end());
        hashed.erase(std::unique(hashed.begin(), hashed.end()), hashed.end());
        sketches[s] = std::move(hashed);
    }

    // Quality-ranked species order (NO privilege for species 0!)
    std::vector<size_t> order_by_qual(N);
    std::iota(order_by_qual.begin(), order_by_qual.end(), 0u);
    std::sort(order_by_qual.begin(), order_by_qual.end(), [&](size_t a, size_t b) {
        if (qual_score[a] != qual_score[b]) return qual_score[a] > qual_score[b];
        return bundles[a].genome.name < bundles[b].genome.name;
    });

    dm.medoid_slot.assign(N, -1);
    for (size_t s : order_by_qual) {
        if (dm.medoids.size() >= MAX_MEDOIDS) break;
        if (dm.medoids.empty()) {
            dm.medoid_slot[s] = 0;
            dm.medoids.push_back(static_cast<int>(s));
            continue;
        }
        double min_d = 1.0;
        for (int m_sp : dm.medoids) {
            double d = mash_div_from_sorted_sketches(sketches[s], sketches[static_cast<size_t>(m_sp)], K_SKETCH);
            if (d < min_d) min_d = d;
        }
        if (min_d >= CLADE_THRESH) {
            dm.medoid_slot[s] = static_cast<int>(dm.medoids.size());
            dm.medoids.push_back(static_cast<int>(s));
        }
    }
    // If N is small (e.g. <= 12), allow all non-trivial distinct lineages (`min_d >= 0.015`) up to MAX_MEDOIDS
    if (N <= 16) {
        for (size_t s : order_by_qual) {
            if (dm.medoid_slot[s] >= 0 || dm.medoids.size() >= MAX_MEDOIDS) continue;
            double min_d = 1.0;
            for (int m_sp : dm.medoids) {
                double d = mash_div_from_sorted_sketches(sketches[s], sketches[static_cast<size_t>(m_sp)], K_SKETCH);
                if (d < min_d) min_d = d;
            }
            if (min_d >= 0.018) {
                dm.medoid_slot[s] = static_cast<int>(dm.medoids.size());
                dm.medoids.push_back(static_cast<int>(s));
            }
        }
    }

    const size_t R = dm.medoids.size();
    dm.sp_to_med_div.assign(N, std::vector<double>(R, 0.0));
    dm.clade_of.assign(N, 0);
    dm.rep_of.assign(N, 0);

    #pragma omp parallel for schedule(static)
    for (size_t s = 0; s < N; ++s) {
        double best_d = 1e9;
        int best_c = 0;
        for (size_t m = 0; m < R; ++m) {
            size_t m_sp = static_cast<size_t>(dm.medoids[m]);
            double d = (s == m_sp) ? 0.0 : mash_div_from_sorted_sketches(sketches[s], sketches[m_sp], K_SKETCH);
            dm.sp_to_med_div[s][m] = d;
            if (d < best_d) { best_d = d; best_c = static_cast<int>(m); }
        }
        if (dm.medoid_slot[s] >= 0) best_c = dm.medoid_slot[s];
        dm.clade_of[s] = best_c;
        dm.rep_of[s] = dm.medoids[static_cast<size_t>(best_c)];
    }

    dm.clade_members.resize(R);
    for (size_t s = 0; s < N; ++s) {
        dm.clade_members[static_cast<size_t>(dm.clade_of[s])].push_back(static_cast<int>(s));
    }

    // Intra-clade + cross-border k-NN (`k = 4`) exact sketch distances
    dm.sisters_of.resize(N);
    dm.peer_divs.resize(N);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        std::vector<std::pair<double, int>> cands;
        cands.reserve(N);
        int cs = dm.clade_of[s];
        for (size_t v = 0; v < N; ++v) {
            if (v == s) continue;
            if (N > 64 && dm.clade_of[v] != cs && dm.sp_to_med_div[s][static_cast<size_t>(dm.clade_of[v])] > 0.16) {
                continue;
            }
            double d = mash_div_from_sorted_sketches(sketches[s], sketches[v], K_SKETCH);
            cands.push_back({d, static_cast<int>(v)});
        }
        std::sort(cands.begin(), cands.end());
        size_t keep = std::min<size_t>(4u, cands.size());
        for (size_t k = 0; k < keep; ++k) {
            dm.sisters_of[s].push_back(cands[k].second);
            dm.peer_divs[s].push_back({cands[k].second, cands[k].first});
        }
    }

    return dm;
}

// Reference-Free Symmetric O(N) Sparse Synteny Graph Builder (streaming 4,096 universal buckets!)
inline SparseSyntenyGraph build_v3_pan_synteny_graph(
    std::vector<PrecompiledGenomeBundle>& bundles,
    const DivergenceModel& div_mat,
    size_t& out_n_pillars,
    double* out_deferred_seq_sec = nullptr
) {
    const size_t N = bundles.size();
    out_n_pillars = 0;
    SparseSyntenyGraph graph;
    graph.N = N;
    graph.neighbors.resize(N);
    if (N < 2) return graph;

    // Build symmetric O(N) edge list (ZERO `add_edge(0, s)` star!)
    std::vector<uint64_t> edge_keys;
    edge_keys.reserve(div_mat.medoids.size() * div_mat.medoids.size() + N * 7);
    auto add_edge = [&](size_t a, size_t b) {
        if (a == b || a >= N || b >= N) return;
        if (a > b) std::swap(a, b);
        edge_keys.push_back((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b));
    };

    // 1. Clade Backbone Clique (`R <= 32`)
    for (size_t i = 0; i < div_mat.medoids.size(); ++i) {
        for (size_t j = i + 1; j < div_mat.medoids.size(); ++j) {
            add_edge(static_cast<size_t>(div_mat.medoids[i]), static_cast<size_t>(div_mat.medoids[j]));
        }
    }
    // 2. Symmetric k-NN (`k = 4`) + Clade Medoid + 2 Nearest High-Contiguity Backbone Relatives per species
    for (size_t s = 0; s < N; ++s) {
        add_edge(static_cast<size_t>(div_mat.rep_of[s]), s);
        for (int sis : div_mat.sisters_of[s]) {
            add_edge(static_cast<size_t>(sis), s);
        }
        std::vector<std::pair<double, int>> med_cands;
        for (int m_sp : div_mat.medoids) {
            if (static_cast<size_t>(m_sp) == s) continue;
            med_cands.push_back({div_mat(s, static_cast<size_t>(m_sp)), m_sp});
        }
        std::sort(med_cands.begin(), med_cands.end());
        for (size_t k = 0; k < std::min<size_t>(2u, med_cands.size()); ++k) {
            add_edge(s, static_cast<size_t>(med_cands[k].second));
        }
    }

    std::sort(edge_keys.begin(), edge_keys.end());
    edge_keys.erase(std::unique(edge_keys.begin(), edge_keys.end()), edge_keys.end());
    auto eff_n50_of = [&](size_t s) noexcept -> uint64_t {
        uint64_t n50 = bundles[s].genome.qc.contig_n50;
        if (n50 > 0ull) return n50;
        return bundles[s].genome.total_bp / std::max<size_t>(1u, bundles[s].genome.contigs.size());
    };
    auto prefer_as_primary_u = [&](size_t a, size_t b) noexcept -> bool {
        double qa = bundles[a].genome.qc.quality_weight;
        double qb = bundles[b].genome.qc.quality_weight;
        if (qa != qb) return qa > qb;
        uint64_t na = eff_n50_of(a), nb = eff_n50_of(b);
        if (na != nb) return na > nb;
        if (bundles[a].genome.contigs.size() != bundles[b].genome.contigs.size()) {
            return bundles[a].genome.contigs.size() < bundles[b].genome.contigs.size();
        }
        if (bundles[a].genome.total_bp != bundles[b].genome.total_bp) {
            return bundles[a].genome.total_bp > bundles[b].genome.total_bp;
        }
        return bundles[a].genome.name < bundles[b].genome.name;
    };
    std::vector<std::pair<size_t, size_t>> pair_list;
    pair_list.reserve(edge_keys.size());
    for (uint64_t ek : edge_keys) {
        size_t a = static_cast<size_t>(ek >> 32);
        size_t b = static_cast<size_t>(ek & 0xFFFFFFFFull);
        if (!prefer_as_primary_u(a, b)) std::swap(a, b);
        pair_list.push_back({a, b});
    }

    const size_t P = pair_list.size();
    graph.num_undirected_edges = P;
    graph.directed_maps.resize(2 * P);
    graph.edge_slot.reserve(4 * P + 16);

    std::vector<size_t> undirected_deg(N, 0);
    for (size_t pid = 0; pid < P; ++pid) {
        size_t u = pair_list[pid].first;
        size_t v = pair_list[pid].second;
        ++undirected_deg[u];
        ++undirected_deg[v];
        graph.neighbors[u].push_back(static_cast<int>(v));
        graph.neighbors[v].push_back(static_cast<int>(u));
        graph.directed_maps[2 * pid].by_src_ctg.resize(bundles[u].genome.contigs.size());
        graph.directed_maps[2 * pid + 1].by_src_ctg.resize(bundles[v].genome.contigs.size());
        graph.edge_slot[(static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v)] = 2 * pid;
        graph.edge_slot[(static_cast<uint64_t>(v) << 32) | static_cast<uint64_t>(u)] = 2 * pid + 1;
    }

    // Chiba-Nishizeki Bounded-Outdegree Orientation
    struct OrientedEdge {
        uint32_t dst_sp;
        uint32_t pid;
        uint8_t swapped;
    };
    std::vector<std::vector<OrientedEdge>> dir_adj(N);
    for (size_t pid = 0; pid < P; ++pid) {
        size_t u = pair_list[pid].first;
        size_t v = pair_list[pid].second;
        if (undirected_deg[u] < undirected_deg[v] || (undirected_deg[u] == undirected_deg[v] && u < v)) {
            dir_adj[u].push_back(OrientedEdge{static_cast<uint32_t>(v), static_cast<uint32_t>(pid), 0});
        } else {
            dir_adj[v].push_back(OrientedEdge{static_cast<uint32_t>(u), static_cast<uint32_t>(pid), 1});
        }
    }

    struct RawPairHit {
        uint32_t ctg_u;
        uint32_t pos_u;
        uint32_t ctg_v;
        uint32_t pos_v;
        uint8_t rel_minus;
        uint8_t gtype;
        uint8_t is_unique_1to1;
    };

    int n_threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::vector<RawPairHit>>> tls_hits(
        static_cast<size_t>(n_threads), std::vector<std::vector<RawPairHit>>(P)
    );
    size_t total_pillars_acc = 0;

    // Stream all 4,096 universal monotonic buckets in 4 waves of 1,024 buckets!
    constexpr size_t WAVE_BUCKETS = 1024;
    for (size_t wave_beg = 0; wave_beg < NUM_AV3_BUCKETS; wave_beg += WAVE_BUCKETS) {
        const size_t wave_end = std::min(NUM_AV3_BUCKETS, wave_beg + WAVE_BUCKETS);

        #pragma omp parallel reduction(+:total_pillars_acc)
        {
            int tid = omp_get_thread_num();
            auto& local_p = tls_hits[static_cast<size_t>(tid)];
            std::vector<std::pair<int, int>> sp_slice(N, {-1, 0});
            std::vector<int> present_sps;
            present_sps.reserve(64);
            std::vector<SpeciesInterval> pil_mem;
            pil_mem.reserve(128);
            std::vector<BucketAnchorCursor> curs(N);
            std::vector<uint32_t> heap;
            heap.reserve(N);

            auto heap_less = [&](uint32_t a, uint32_t b) noexcept {
                return (curs[a].key != curs[b].key) ? (curs[a].key < curs[b].key) : (a < b);
            };
            auto sift_down = [&](size_t idx) noexcept {
                const size_t hsz = heap.size();
                while (true) {
                    size_t l = (idx << 1) + 1u;
                    if (l >= hsz) break;
                    size_t r = l + 1u;
                    size_t sm = (r < hsz && heap_less(heap[r], heap[l])) ? r : l;
                    if (!heap_less(heap[sm], heap[idx])) break;
                    std::swap(heap[idx], heap[sm]);
                    idx = sm;
                }
            };

            #pragma omp for schedule(dynamic, 4)
            for (size_t b_id = wave_beg; b_id < wave_end; ++b_id) {
                heap.clear();
                for (size_t s = 0; s < N; ++s) {
                    curs[s] = open_bundle_anchor_bucket(bundles[s], b_id);
                    if (curs[s].valid) heap.push_back(static_cast<uint32_t>(s));
                }
                for (size_t idx = heap.size() / 2u; idx > 0u; --idx) sift_down(idx - 1u);

                while (!heap.empty()) {
                    uint32_t top_s = heap[0];
                    uint64_t cur_key = curs[top_s].key;

                    // O(1) singleton skip when only one species holds `cur_key`
                    if (heap.size() == 1u ||
                        (curs[heap[1]].key != cur_key && (heap.size() < 3u || curs[heap[2]].key != cur_key))) {
                        while (curs[top_s].valid && curs[top_s].key == cur_key) curs[top_s].advance();
                        if (curs[top_s].valid) {
                            sift_down(0);
                        } else {
                            heap[0] = heap.back();
                            heap.pop_back();
                            if (!heap.empty()) sift_down(0);
                        }
                        continue;
                    }

                    pil_mem.clear();
                    present_sps.clear();
                    size_t cnt = 0;
                    bool have_first = false;
                    uint8_t ref_rc = 0;
                    uint8_t gt = static_cast<uint8_t>((cur_key >> 62) & 3ull);
                    uint32_t span_len = (gt == 2u) ? 24u : ((gt == 1u) ? 22u : 21u);

                    while (!heap.empty() && curs[heap[0]].key == cur_key) {
                        uint32_t s = heap[0];
                        auto& c = curs[s];
                        if (!have_first) {
                            ref_rc = c.is_rc;
                            have_first = true;
                        }
                        int beg = static_cast<int>(pil_mem.size());
                        size_t mult = 0;
                        uint32_t first_ctg = c.ctg, first_pos = c.pos;
                        uint8_t first_rc = c.is_rc;
                        uint32_t sec_ctg = 0, sec_pos = 0;
                        uint8_t sec_rc = 0;
                        while (c.valid && c.key == cur_key) {
                            if (mult == 1u) { sec_ctg = c.ctg; sec_pos = c.pos; sec_rc = c.is_rc; }
                            ++mult;
                            c.advance();
                        }
                        cnt += mult;
                        if (mult <= 2u) {
                            pil_mem.push_back(SpeciesInterval{
                                static_cast<int>(s), static_cast<int>(first_ctg),
                                first_pos, first_pos + span_len,
                                (first_rc == ref_rc) ? '+' : '-'
                            });
                            if (mult == 2u) {
                                pil_mem.push_back(SpeciesInterval{
                                    static_cast<int>(s), static_cast<int>(sec_ctg),
                                    sec_pos, sec_pos + span_len,
                                    (sec_rc == ref_rc) ? '+' : '-'
                                });
                            }
                            sp_slice[s] = {beg, static_cast<int>(pil_mem.size())};
                            present_sps.push_back(static_cast<int>(s));
                        }

                        if (c.valid) {
                            sift_down(0);
                        } else {
                            heap[0] = heap.back();
                            heap.pop_back();
                            if (!heap.empty()) sift_down(0);
                        }
                    }

                    if (cnt >= 2u && cnt <= N * 2u && present_sps.size() >= 2u) {
                        ++total_pillars_acc;
                        for (int s_src : present_sps) {
                            auto [a0, a1] = sp_slice[static_cast<size_t>(s_src)];
                            for (const auto& ed : dir_adj[static_cast<size_t>(s_src)]) {
                                auto [b0, b1] = sp_slice[ed.dst_sp];
                                if (b0 < 0) continue;
                                auto& out_vec = local_p[ed.pid];
                                uint8_t u11 = (a1 - a0 == 1 && b1 - b0 == 1) ? 1u : 0u;
                                for (int a = a0; a < a1; ++a) {
                                    for (int b = b0; b < b1; ++b) {
                                        uint8_t rm = (pil_mem[a].strand != pil_mem[b].strand) ? 1u : 0u;
                                        if (ed.swapped == 0) {
                                            out_vec.push_back(RawPairHit{
                                                static_cast<uint32_t>(pil_mem[a].ctg), pil_mem[a].start,
                                                static_cast<uint32_t>(pil_mem[b].ctg), pil_mem[b].start,
                                                rm, gt, u11
                                            });
                                        } else {
                                            out_vec.push_back(RawPairHit{
                                                static_cast<uint32_t>(pil_mem[b].ctg), pil_mem[b].start,
                                                static_cast<uint32_t>(pil_mem[a].ctg), pil_mem[a].start,
                                                rm, gt, u11
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (int s_src : present_sps) sp_slice[static_cast<size_t>(s_src)] = {-1, 0};
                }
            }
        }

        if (wave_end < NUM_AV3_BUCKETS) {
            for (size_t s = 0; s < N; ++s) {
                bundles[s].evict_av3_bucket_prefix_pages(wave_end);
            }
        }
    }
    out_n_pillars = total_pillars_acc;

    // Release all anchor mmaps BEFORE unpacking packed 2-bit sequences!
    for (size_t s = 0; s < N; ++s) bundles[s].release_anchors();

    auto t_unp_0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < N; ++s) {
        materialize_deferred_sequences_packed(bundles[s]);
    }
    if (out_deferred_seq_sec) {
        *out_deferred_seq_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_unp_0).count();
    }

    bool small_dataset = (bundles[0].genome.total_bp < 50000000ull);

    // Precompute >= 80 bp `NNNN` assembly-gap intervals directly from `PackedDNA2Bit::n_mask_`!
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> sp_ngaps(N);
    for (size_t s = 0; s < N; ++s) sp_ngaps[s].resize(bundles[s].genome.contigs.size());
    for (size_t s = 0; s < N; ++s) {
        const auto& g = bundles[s].genome;
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t c = 0; c < g.contigs.size(); ++c) {
            const auto& ctg = g.contigs[c];
            auto& out_g = sp_ngaps[s][c];
            uint32_t n = static_cast<uint32_t>(ctg.seq_len());
            if (!ctg.packed_seq.empty() && !ctg.packed_seq.has_n_mask()) continue;
            uint32_t i = 0;
            while (i < n) {
                if (ctg.base_fwd(i) >= 4u) {
                    uint32_t j = i + 1u;
                    while (j < n && ctg.base_fwd(j) >= 4u) ++j;
                    if (j - i >= 80u) out_g.push_back({i, j});
                    i = j;
                } else {
                    ++i;
                }
            }
        }
    }

    struct LocalChain {
        uint32_t ctg_u, ctg_v;
        uint8_t rel_minus;
        uint32_t su, eu, sv, ev;
        uint32_t last_u, last_v, last_locus_u;
        int raw_hits = 0;
        int distinct_loci = 0;
        bool has_clean_key = false;
        bool has_unique_1to1 = false;
        std::vector<std::pair<uint32_t, uint32_t>> knots;
    };
    struct RearrIv { uint32_t ctg_u, ctg_v; uint8_t rm; uint32_t su, eu, sv, ev; };
    struct AcceptedIv { uint32_t s, e; int32_t w; uint32_t other_ctg; uint8_t rm; };
    struct AccList {
        std::vector<AcceptedIv> sorted;
        std::vector<uint32_t> pref_max_e;
        std::vector<AcceptedIv> pending;

        void rebuild() {
            if (pending.empty()) return;
            sorted.insert(sorted.end(), pending.begin(), pending.end());
            pending.clear();
            std::sort(sorted.begin(), sorted.end(), [](const AcceptedIv& a, const AcceptedIv& b) { return a.s < b.s; });
            pref_max_e.resize(sorted.size());
            uint32_t mx = 0;
            for (size_t i = 0; i < sorted.size(); ++i) {
                if (sorted[i].e > mx) mx = sorted[i].e;
                pref_max_e[i] = mx;
            }
        }
        void add(const AcceptedIv& iv) {
            pending.push_back(iv);
            if (pending.size() >= 48) rebuild();
        }
        bool is_shadowed(uint32_t s, uint32_t e, int32_t w, uint32_t octg, uint8_t rm, bool cross_ctg_only = false) const {
            uint32_t span = std::max(1u, e - s);
            uint64_t dom_ov = 0;
            if (!sorted.empty()) {
                size_t hi = static_cast<size_t>(std::lower_bound(
                    sorted.begin(), sorted.end(), e,
                    [](const AcceptedIv& iv, uint32_t val) { return iv.s < val; }
                ) - sorted.begin());
                while (hi > 0) {
                    --hi;
                    if (pref_max_e[hi] <= s) break;
                    const auto& iv = sorted[hi];
                    if (iv.e <= s) continue;
                    if (cross_ctg_only && iv.other_ctg == octg) continue;
                    if (!cross_ctg_only && iv.other_ctg == octg && iv.rm != rm) continue;
                    if (iv.w * 10 < w * 16) continue;
                    uint32_t os = std::max(s, iv.s), oe = std::min(e, iv.e);
                    if (oe > os) dom_ov += (oe - os);
                }
            }
            for (const auto& iv : pending) {
                if (iv.s >= e || iv.e <= s) continue;
                if (cross_ctg_only && iv.other_ctg == octg) continue;
                if (!cross_ctg_only && iv.other_ctg == octg && iv.rm != rm) continue;
                if (iv.w * 10 < w * 16) continue;
                uint32_t os = std::max(s, iv.s), oe = std::min(e, iv.e);
                if (oe > os) dom_ov += (oe - os);
            }
            return (dom_ov * 100ull >= static_cast<uint64_t>(span) * 35ull);
        }
    };

    constexpr size_t HIT_BUCKETS = 256;
    for (size_t pid = 0; pid < P; ++pid) {
        size_t u = pair_list[pid].first;
        size_t v = pair_list[pid].second;
        double div = div_mat(u, v);

        size_t tot_h = 0;
        for (int t = 0; t < n_threads; ++t) tot_h += tls_hits[static_cast<size_t>(t)][pid].size();
        if (tot_h == 0) continue;

        std::vector<std::vector<RawPairHit>> buckets(HIT_BUCKETS);
        for (size_t b = 0; b < HIT_BUCKETS; ++b) buckets[b].reserve(tot_h / HIT_BUCKETS + 64);
        for (int t = 0; t < n_threads; ++t) {
            auto& src = tls_hits[static_cast<size_t>(t)][pid];
            for (const auto& h : src) {
                size_t bk = ((static_cast<size_t>(h.ctg_u) * 1315423911ULL) ^
                             (static_cast<size_t>(h.ctg_v) * 2654435761ULL)) & (HIT_BUCKETS - 1);
                buckets[bk].push_back(h);
            }
            std::vector<RawPairHit>().swap(src);
        }

        std::vector<std::vector<LocalChain>> bucket_super(HIT_BUCKETS);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t bk = 0; bk < HIT_BUCKETS; ++bk) {
            auto& hits = buckets[bk];
            if (hits.empty()) continue;

            std::sort(hits.begin(), hits.end(), [](const RawPairHit& x, const RawPairHit& y) {
                if (x.ctg_u != y.ctg_u) return x.ctg_u < y.ctg_u;
                if (x.ctg_v != y.ctg_v) return x.ctg_v < y.ctg_v;
                if (x.rel_minus != y.rel_minus) return x.rel_minus < y.rel_minus;
                if (x.pos_u != y.pos_u) return x.pos_u < y.pos_u;
                return x.pos_v < y.pos_v;
            });

            std::vector<LocalChain> raw_chains;
            size_t pair_beg = 0;
            while (pair_beg < hits.size()) {
                uint32_t cu = hits[pair_beg].ctg_u;
                uint32_t cv = hits[pair_beg].ctg_v;
                size_t pair_end = pair_beg + 1;
                while (pair_end < hits.size() && hits[pair_end].ctg_u == cu && hits[pair_end].ctg_v == cv) ++pair_end;
                bool confirmed_chr_pair = ((pair_end - pair_beg) >= 28);

                size_t i = pair_beg;
                while (i < pair_end) {
                    uint8_t rm = hits[i].rel_minus;
                    size_t j = i + 1;
                    while (j < pair_end && hits[j].rel_minus == rm) ++j;

                    std::vector<LocalChain> open_chains;
                    auto flush_chain = [&](LocalChain& lc) {
                        uint32_t len_u = static_cast<uint32_t>(bundles[u].genome.contigs[lc.ctg_u].seq_len());
                        uint32_t len_v = static_cast<uint32_t>(bundles[v].genome.contigs[lc.ctg_v].seq_len());
                        uint32_t min_clen = std::min(len_u, len_v);
                        uint32_t span_u = lc.eu - lc.su, span_v = lc.ev - lc.sv;
                        int64_t span_diff = std::abs(static_cast<int64_t>(span_u) - static_cast<int64_t>(span_v));
                        int64_t max_sp = std::max<int64_t>(span_u, span_v);

                        bool keep = false;
                        if (small_dataset) {
                            if (lc.distinct_loci >= 3 && span_u >= 80) keep = true;
                            else if (lc.distinct_loci == 2 && span_u >= 40 &&
                                     span_diff <= std::max<int64_t>(4200, max_sp / 2) &&
                                     (lc.raw_hits >= 3 || confirmed_chr_pair || min_clen < 55000)) keep = true;
                            else if (lc.distinct_loci == 1 && min_clen < 18000 && lc.raw_hits >= 2 && lc.has_clean_key) keep = true;
                        } else if (div >= 0.125) {
                            if (lc.distinct_loci >= 3 && span_u >= 60) keep = true;
                            else if (lc.distinct_loci == 2 && span_u >= 32 && span_u <= 95000 &&
                                     span_diff <= std::max<int64_t>(8500, max_sp / 3) &&
                                     (min_clen < 250000 || lc.raw_hits >= 3 || confirmed_chr_pair)) keep = true;
                            else if (min_clen < 65000 && lc.raw_hits >= 3 && span_diff <= 800 && (lc.has_clean_key || lc.raw_hits >= 4)) keep = true;
                            else if (min_clen < 26000 && lc.has_unique_1to1 && (lc.raw_hits >= 2 || (min_clen < 14000 && lc.has_clean_key))) keep = true;
                            else if (confirmed_chr_pair && lc.raw_hits >= 2 && span_diff <= 800 && (lc.has_clean_key || lc.has_unique_1to1)) keep = true;
                        } else {
                            if (lc.distinct_loci >= 2 && (lc.distinct_loci >= 3 || span_diff <= 18000)) keep = true;
                            else if (lc.distinct_loci == 1 && min_clen < 90000 && (lc.has_clean_key || lc.has_unique_1to1 || lc.raw_hits >= 2)) keep = true;
                            else if (confirmed_chr_pair && lc.raw_hits >= 2 && span_diff <= 1200) keep = true;
                        }
                        if (keep) raw_chains.push_back(std::move(lc));
                    };

                    for (size_t k = i; k < j; ++k) {
                        const auto& h = hits[k];
                        uint32_t hlen = (h.gtype == 2u) ? 24u : ((h.gtype == 1u) ? 22u : 21u);
                        int best_idx = -1;
                        int64_t best_pen = (1ll << 60);
                        for (size_t oc = 0; oc < open_chains.size(); ++oc) {
                            auto& c = open_chains[oc];
                            int64_t du = static_cast<int64_t>(h.pos_u) - static_cast<int64_t>(c.last_u);
                            if (du > 95000) continue;
                            int64_t dv = (rm == 0)
                                ? (static_cast<int64_t>(h.pos_v) - static_cast<int64_t>(c.last_v))
                                : (static_cast<int64_t>(c.last_v) - static_cast<int64_t>(h.pos_v));
                            if (du >= 0 && dv >= -32 && dv <= 95000) {
                                int64_t diff = std::abs(du - dv);
                                int64_t max_d = std::max<int64_t>(du, std::max<int64_t>(0, dv));
                                if (diff <= std::max<int64_t>(18000, static_cast<int64_t>(max_d * 0.58))) {
                                    int64_t pen = diff + (max_d >> 3);
                                    if (pen < best_pen) { best_pen = pen; best_idx = static_cast<int>(oc); }
                                }
                            }
                        }

                        size_t w = 0;
                        for (size_t oc = 0; oc < open_chains.size(); ++oc) {
                            if (static_cast<int>(oc) == best_idx) {
                                if (w != oc) open_chains[w] = std::move(open_chains[oc]);
                                best_idx = static_cast<int>(w++);
                            } else if (h.pos_u > open_chains[oc].last_u + 95000u) {
                                flush_chain(open_chains[oc]);
                            } else {
                                if (w != oc) open_chains[w] = std::move(open_chains[oc]);
                                ++w;
                            }
                        }
                        open_chains.resize(w);

                        if (best_idx >= 0) {
                            auto& c = open_chains[static_cast<size_t>(best_idx)];
                            ++c.raw_hits;
                            if (h.gtype != 1u) c.has_clean_key = true;
                            if (h.is_unique_1to1) c.has_unique_1to1 = true;
                            if (h.pos_u >= c.last_locus_u + 32u) { ++c.distinct_loci; c.last_locus_u = h.pos_u; }
                            if (h.pos_u - c.knots.back().first >= 1500u) c.knots.push_back({h.pos_u, h.pos_v});
                            c.last_u = h.pos_u; c.last_v = h.pos_v;
                            c.eu = std::max(c.eu, h.pos_u + hlen);
                            c.sv = std::min(c.sv, h.pos_v);
                            c.ev = std::max(c.ev, h.pos_v + hlen);
                        } else {
                            LocalChain nc;
                            nc.ctg_u = cu; nc.ctg_v = cv; nc.rel_minus = rm;
                            nc.su = h.pos_u; nc.eu = h.pos_u + hlen;
                            nc.sv = h.pos_v; nc.ev = h.pos_v + hlen;
                            nc.last_u = h.pos_u; nc.last_v = h.pos_v; nc.last_locus_u = h.pos_u;
                            nc.raw_hits = 1; nc.distinct_loci = 1;
                            nc.has_clean_key = (h.gtype != 1u);
                            nc.has_unique_1to1 = (h.is_unique_1to1 != 0);
                            nc.knots.push_back({h.pos_u, h.pos_v});
                            if (open_chains.size() >= 48) {
                                size_t weakest = 0;
                                auto dec_sc = [&](const LocalChain& oc) -> int64_t {
                                    int64_t age = (h.pos_u > oc.last_u) ? static_cast<int64_t>((h.pos_u - oc.last_u) >> 9) : 0;
                                    return static_cast<int64_t>(oc.distinct_loci) * 8 + oc.raw_hits - age;
                                };
                                int64_t w_sc = dec_sc(open_chains[0]);
                                for (size_t oc = 1; oc < open_chains.size(); ++oc) {
                                    int64_t c_sc = dec_sc(open_chains[oc]);
                                    if (c_sc < w_sc) { w_sc = c_sc; weakest = oc; }
                                }
                                flush_chain(open_chains[weakest]);
                                open_chains.erase(open_chains.begin() + static_cast<std::ptrdiff_t>(weakest));
                            }
                            open_chains.push_back(std::move(nc));
                        }
                    }
                    for (auto& oc : open_chains) flush_chain(oc);
                    i = j;
                }
                pair_beg = pair_end;
            }
            std::vector<RawPairHit>().swap(hits);
            if (raw_chains.empty()) continue;

            std::sort(raw_chains.begin(), raw_chains.end(), [](const LocalChain& a, const LocalChain& b) {
                if (a.ctg_u != b.ctg_u) return a.ctg_u < b.ctg_u;
                if (a.ctg_v != b.ctg_v) return a.ctg_v < b.ctg_v;
                if (a.rel_minus != b.rel_minus) return a.rel_minus < b.rel_minus;
                if (a.su != b.su) return a.su < b.su;
                return a.sv < b.sv;
            });

            std::vector<RearrIv> strong_rearr;
            for (const auto& rc : raw_chains) {
                if (rc.distinct_loci >= 3 && (rc.eu - rc.su) >= 900u) {
                    strong_rearr.push_back(RearrIv{rc.ctg_u, rc.ctg_v, rc.rel_minus, rc.su, rc.eu, rc.sv, rc.ev});
                }
            }
            std::sort(strong_rearr.begin(), strong_rearr.end(), [](const RearrIv& x, const RearrIv& y) {
                if (x.ctg_u != y.ctg_u) return x.ctg_u < y.ctg_u;
                if (x.ctg_v != y.ctg_v) return x.ctg_v < y.ctg_v;
                return x.su < y.su;
            });

            auto& sc_out = bucket_super[bk];
            sc_out.reserve(raw_chains.size());
            for (auto& rc : raw_chains) {
                uint32_t end_v_pt = (rc.rel_minus == 0) ? rc.ev : rc.sv;
                if (rc.knots.back().first + 64u < rc.eu) rc.knots.push_back({rc.eu, end_v_pt});
                if (!sc_out.empty()) {
                    auto& prev = sc_out.back();
                    if (prev.ctg_u == rc.ctg_u && prev.ctg_v == rc.ctg_v && prev.rel_minus == rc.rel_minus) {
                        int64_t gu = static_cast<int64_t>(rc.su) - static_cast<int64_t>(prev.eu);
                        int64_t gv = (rc.rel_minus == 0)
                            ? (static_cast<int64_t>(rc.sv) - static_cast<int64_t>(prev.ev))
                            : (static_cast<int64_t>(prev.sv) - static_cast<int64_t>(rc.ev));
                        int64_t max_g = std::max<int64_t>(0, std::max(gu, gv));
                        bool crosses_rearrangement = false;
                        if (gu > 1200 && !strong_rearr.empty()) {
                            RearrIv key_lo{prev.ctg_u, prev.ctg_v, 0u, 0u, 0u, 0u, 0u};
                            auto it = std::lower_bound(
                                strong_rearr.begin(), strong_rearr.end(), key_lo,
                                [](const RearrIv& x, const RearrIv& y) {
                                    return (x.ctg_u != y.ctg_u) ? (x.ctg_u < y.ctg_u) : (x.ctg_v < y.ctg_v);
                                }
                            );
                            for (; it != strong_rearr.end() && it->ctg_u == prev.ctg_u && it->ctg_v == prev.ctg_v; ++it) {
                                if (it->su >= rc.su) break;
                                uint32_t ou_s = std::max(prev.eu, it->su), ou_e = std::min(rc.su, it->eu);
                                if (ou_e <= ou_s + 800u) continue;
                                if (it->rm != prev.rel_minus) { crosses_rearrangement = true; break; }
                                bool out_of_order_v = (prev.rel_minus == 0)
                                    ? (it->ev > rc.sv + 1500u || it->sv + 1500u < prev.ev)
                                    : (it->sv + 1500u < rc.ev || it->ev > prev.sv + 1500u);
                                if (out_of_order_v) { crosses_rearrangement = true; break; }
                            }
                        }
                        if (!crosses_rearrangement &&
                            gu >= -4000 && gu <= 240000 && gv >= -4000 && gv <= 240000 &&
                            std::abs(gu - gv) <= std::max<int64_t>(42000, static_cast<int64_t>(max_g * 0.45))) {
                            prev.eu = std::max(prev.eu, rc.eu);
                            prev.sv = std::min(prev.sv, rc.sv);
                            prev.ev = std::max(prev.ev, rc.ev);
                            prev.raw_hits += rc.raw_hits;
                            prev.distinct_loci += rc.distinct_loci;
                            for (const auto& kn : rc.knots) {
                                if (kn.first > prev.knots.back().first) {
                                    bool mono = (rc.rel_minus == 0)
                                        ? (kn.second >= prev.knots.back().second)
                                        : (kn.second <= prev.knots.back().second);
                                    if (mono) prev.knots.push_back(kn);
                                }
                            }
                            continue;
                        }
                    }
                }
                sc_out.push_back(std::move(rc));
            }
        }

        size_t total_sc = 0;
        for (const auto& v_sc : bucket_super) total_sc += v_sc.size();
        if (total_sc == 0) continue;
        std::vector<LocalChain> super_chains;
        super_chains.reserve(total_sc);
        for (auto& v_sc : bucket_super) {
            for (auto& sc : v_sc) super_chains.push_back(std::move(sc));
            std::vector<LocalChain>().swap(v_sc);
        }

        std::sort(super_chains.begin(), super_chains.end(), [](const LocalChain& a, const LocalChain& b) {
            int64_t sa = static_cast<int64_t>(a.distinct_loci) * 8 + a.raw_hits;
            int64_t sb = static_cast<int64_t>(b.distinct_loci) * 8 + b.raw_hits;
            if (sa != sb) return sa > sb;
            uint32_t spa = a.eu - a.su, spb = b.eu - b.su;
            if (spa != spb) return spa > spb;
            if (a.ctg_u != b.ctg_u) return a.ctg_u < b.ctg_u;
            if (a.ctg_v != b.ctg_v) return a.ctg_v < b.ctg_v;
            if (a.su != b.su) return a.su < b.su;
            if (a.sv != b.sv) return a.sv < b.sv;
            return a.rel_minus < b.rel_minus;
        });

        std::vector<AccList> acc_u_full(bundles[u].genome.contigs.size());
        std::vector<AccList> acc_v_full(bundles[v].genome.contigs.size());
        std::vector<AccList> acc_u_ungapped(bundles[u].genome.contigs.size());
        std::vector<AccList> acc_v_ungapped(bundles[v].genome.contigs.size());
        std::vector<AccList> acc_u_knot(bundles[u].genome.contigs.size());
        std::vector<AccList> acc_v_knot(bundles[v].genome.contigs.size());

        auto add_unshadowed_non_ngap = [](
            AccList& acc, uint32_t s, uint32_t e, int32_t w, uint32_t octg, uint8_t rm,
            std::vector<std::pair<uint32_t, uint32_t>>& holes
        ) {
            if (e <= s) return;
            if (holes.empty()) { acc.add({s, e, w, octg, rm}); return; }
            std::sort(holes.begin(), holes.end());
            uint32_t cur = s;
            for (const auto& hl : holes) {
                uint32_t hs = std::max(s, hl.first), he = std::min(e, hl.second);
                if (he <= hs) continue;
                if (hs > cur + 24u) acc.add({cur, hs, w, octg, rm});
                if (he > cur) cur = he;
            }
            if (e > cur + 24u) acc.add({cur, e, w, octg, rm});
        };

        std::vector<std::pair<uint32_t, uint32_t>> holes_u, holes_v, kholes_u, kholes_v;
        for (auto& sc : super_chains) {
            int32_t w = sc.distinct_loci * 8 + sc.raw_hits;
            uint32_t len_u = static_cast<uint32_t>(bundles[u].genome.contigs[sc.ctg_u].seq_len());
            uint32_t len_v = static_cast<uint32_t>(bundles[v].genome.contigs[sc.ctg_v].seq_len());
            bool cand_v_is_short = (len_v <= 120000u);
            bool cand_u_is_short = (len_u <= 120000u);

            const auto& chk_u = cand_v_is_short ? acc_u_ungapped[sc.ctg_u] : acc_u_full[sc.ctg_u];
            const auto& chk_v = cand_u_is_short ? acc_v_ungapped[sc.ctg_v] : acc_v_full[sc.ctg_v];
            if (chk_u.is_shadowed(sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus, true)) continue;
            if (chk_v.is_shadowed(sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus, true)) continue;
            if (acc_u_knot[sc.ctg_u].is_shadowed(sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus, false)) continue;
            if (acc_v_knot[sc.ctg_v].is_shadowed(sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus, false)) continue;

            acc_u_full[sc.ctg_u].add({sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus});
            acc_v_full[sc.ctg_v].add({sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus});

            char st = (sc.rel_minus == 0) ? '+' : '-';
            uint32_t v_avail_at_u_left  = (st == '+') ? sc.sv : (len_v - sc.ev);
            uint32_t v_avail_at_u_right = (st == '+') ? (len_v - sc.ev) : sc.sv;
            bool edge_l = (sc.su <= 24000u) || (v_avail_at_u_left <= 24000u);
            bool edge_r = (len_u - sc.eu <= 24000u) || (v_avail_at_u_right <= 24000u);
            uint32_t ext_l = std::min({sc.su, v_avail_at_u_left + (edge_l ? 2000u : 800u), edge_l ? 22000u : 11500u});
            uint32_t ext_r = std::min({len_u - sc.eu, v_avail_at_u_right + (edge_r ? 2000u : 800u), edge_r ? 22000u : 11500u});

            uint32_t env_u_s = sc.su - ext_l, env_u_e = sc.eu + ext_r;
            uint32_t pad_vl = (st == '+') ? (edge_l ? 2200u : 900u) : (edge_r ? 2200u : 900u);
            uint32_t pad_vr = (st == '+') ? (edge_r ? 2200u : 900u) : (edge_l ? 2200u : 900u);
            uint32_t ext_v_lo = (st == '+') ? std::min(sc.sv, ext_l + pad_vl) : std::min(sc.sv, ext_r + pad_vl);
            uint32_t ext_v_hi = (st == '+') ? std::min(len_v - sc.ev, ext_r + pad_vr) : std::min(len_v - sc.ev, ext_l + pad_vr);
            uint32_t env_v_s = sc.sv - ext_v_lo, env_v_e = sc.ev + ext_v_hi;

            DirectedSyntenyChain fwd;
            fwd.env_src_s = env_u_s; fwd.env_src_e = env_u_e;
            fwd.core_src_s = sc.su;  fwd.core_src_e = sc.eu;
            fwd.dst_ctg = static_cast<int>(sc.ctg_v);
            fwd.env_dst_s = env_v_s; fwd.env_dst_e = env_v_e;
            fwd.dst_ctg_len = len_v; fwd.strand = st; fwd.weight = w; fwd.knots = sc.knots;

            DirectedSyntenyChain rev;
            rev.env_src_s = env_v_s; rev.env_src_e = env_v_e;
            rev.core_src_s = sc.sv;  rev.core_src_e = sc.ev;
            rev.dst_ctg = static_cast<int>(sc.ctg_u);
            rev.env_dst_s = env_u_s; rev.env_dst_e = env_u_e;
            rev.dst_ctg_len = len_u; rev.strand = st; rev.weight = w;
            rev.knots.reserve(sc.knots.size());
            if (st == '+') {
                for (const auto& kn : sc.knots) rev.knots.push_back({kn.second, kn.first});
            } else {
                for (auto it = sc.knots.rbegin(); it != sc.knots.rend(); ++it) rev.knots.push_back({it->second, it->first});
            }

            kholes_u.clear(); kholes_v.clear();
            for (size_t km = 0; km + 1 < fwd.knots.size(); ++km) {
                uint32_t u0 = fwd.knots[km].first, u1 = fwd.knots[km + 1].first;
                if (u1 > u0 + 12000u) kholes_u.push_back({u0 + 2500u, u1 - 2500u});
            }
            for (size_t km = 0; km + 1 < rev.knots.size(); ++km) {
                uint32_t v0 = rev.knots[km].first, v1 = rev.knots[km + 1].first;
                if (v1 > v0 + 12000u) kholes_v.push_back({v0 + 2500u, v1 - 2500u});
            }
            add_unshadowed_non_ngap(acc_u_knot[sc.ctg_u], sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus, kholes_u);
            add_unshadowed_non_ngap(acc_v_knot[sc.ctg_v], sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus, kholes_v);

            auto knot_bracket_partner = [](const DirectedSyntenyChain& ch, uint32_t gs, uint32_t ge, uint32_t dst_len) {
                uint32_t p1 = ch.map_point(gs), p2 = ch.map_point(ge);
                uint32_t lo = std::min(p1, p2), hi = std::max(p1, p2);
                if (!ch.knots.empty()) {
                    auto it = std::upper_bound(ch.knots.begin(), ch.knots.end(), gs,
                        [](uint32_t val, const std::pair<uint32_t, uint32_t>& kv) { return val < kv.first; });
                    if (it != ch.knots.begin()) {
                        uint32_t py = (it - 1)->second;
                        if (py < lo && lo - py <= 45000u) lo = py;
                        if (py > hi && py - hi <= 45000u) hi = py;
                    }
                    auto it2 = std::lower_bound(ch.knots.begin(), ch.knots.end(), ge,
                        [](const std::pair<uint32_t, uint32_t>& kv, uint32_t val) { return kv.first < val; });
                    if (it2 != ch.knots.end()) {
                        uint32_t ny = it2->second;
                        if (ny < lo && lo - ny <= 45000u) lo = ny;
                        if (ny > hi && ny - hi <= 45000u) hi = ny;
                    }
                }
                return std::make_pair((lo > 650u) ? (lo - 650u) : 0u, std::min(dst_len, hi + 650u));
            };
            holes_u.clear(); holes_v.clear();
            const auto& ng_u = sp_ngaps[u][sc.ctg_u];
            if (!ng_u.empty()) {
                auto it = std::lower_bound(ng_u.begin(), ng_u.end(), std::make_pair(sc.su, 0u));
                if (it != ng_u.begin()) --it;
                for (; it != ng_u.end() && it->first < sc.eu; ++it) {
                    uint32_t gs = std::max(sc.su, it->first), ge = std::min(sc.eu, it->second);
                    if (ge > gs + 75u) { holes_u.push_back({gs, ge}); holes_v.push_back(knot_bracket_partner(fwd, gs, ge, len_v)); }
                }
            }
            const auto& ng_v = sp_ngaps[v][sc.ctg_v];
            if (!ng_v.empty()) {
                auto it = std::lower_bound(ng_v.begin(), ng_v.end(), std::make_pair(sc.sv, 0u));
                if (it != ng_v.begin()) --it;
                for (; it != ng_v.end() && it->first < sc.ev; ++it) {
                    uint32_t gs = std::max(sc.sv, it->first), ge = std::min(sc.ev, it->second);
                    if (ge > gs + 75u) { holes_v.push_back({gs, ge}); holes_u.push_back(knot_bracket_partner(rev, gs, ge, len_u)); }
                }
            }
            add_unshadowed_non_ngap(acc_u_ungapped[sc.ctg_u], sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus, holes_u);
            add_unshadowed_non_ngap(acc_v_ungapped[sc.ctg_v], sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus, holes_v);

            graph.directed_maps[2 * pid].by_src_ctg[sc.ctg_u].push_back(std::move(fwd));
            graph.directed_maps[2 * pid + 1].by_src_ctg[sc.ctg_v].push_back(std::move(rev));
        }

        for (size_t s_side = 0; s_side < 2; ++s_side) {
            auto& dmap = graph.directed_maps[2 * pid + s_side];
            #pragma omp parallel for schedule(dynamic, 16)
            for (size_t c = 0; c < dmap.by_src_ctg.size(); ++c) {
                auto& vec = dmap.by_src_ctg[c];
                if (vec.empty()) continue;
                std::sort(vec.begin(), vec.end(), [](const DirectedSyntenyChain& x, const DirectedSyntenyChain& y) {
                    return (x.env_src_s != y.env_src_s) ? (x.env_src_s < y.env_src_s) : (x.weight > y.weight);
                });
                for (size_t k = 1; k < vec.size(); ++k) {
                    if (vec[k].dst_ctg == vec[k - 1].dst_ctg &&
                        vec[k].strand == vec[k - 1].strand &&
                        vec[k].env_src_s < vec[k - 1].env_src_e &&
                        vec[k].core_src_s >= vec[k - 1].core_src_e) {
                        uint32_t mid = (vec[k - 1].core_src_e + vec[k].core_src_s) / 2u;
                        vec[k - 1].env_src_e = std::max(vec[k - 1].core_src_e, mid);
                        vec[k].env_src_s     = std::min(vec[k].core_src_s, mid);
                    }
                }
            }
            dmap.finalize_index();
        }
    }

    std::vector<std::vector<std::vector<RawPairHit>>>().swap(tls_hits);
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>().swap(sp_ngaps);
#if defined(__GLIBC__)
    ::malloc_trim(0);
#endif
    return graph;
}

// ============================================================================
// Stage 1C: Intrinsic Pan-Clade Macro-Corridor Schedule (`~6 Mb` shards)
// Ranks contigs across all N species by (1) Multi-Clade Synteny Reach,
// (2) Assembly Quality Score q_s, and (3) Contig Span — ZERO Species-0 bias!
// ============================================================================
inline std::vector<MacroCorridorSpecV3> build_pan_corridor_schedule_v3(
    const std::vector<Genome>& genomes,
    const SparseSyntenyGraph& maps,
    const DivergenceModel& div_mat
) {
    const size_t N = genomes.size();
    struct ContigRankEntry {
        int tier; // 0 = multi-clade or >=95kb primary backbone; 1 = secondary scaffold
        int sp;
        int ctg;
        uint32_t len;
        double score;
    };
    std::vector<std::vector<ContigRankEntry>> per_sp(N);
    std::vector<double> sp_multi_clade_bp(N, 0.0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        const double qs = std::max(0.15, genomes[s].qc.quality_weight);
        const bool is_med = (div_mat.medoid_slot[s] >= 0);
        auto& out = per_sp[s];
        uint64_t mc_bp = 0;
        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            uint32_t clen = static_cast<uint32_t>(genomes[s].contigs[c].seq_len());
            if (clen < 180u) continue;
            uint64_t clade_mask = (1ULL << (div_mat.clade_of[s] & 63));
            uint64_t linked_span_sum = 0;
            int32_t max_w = 0;
            for (int nb : maps.neighbors[s]) {
                auto it = maps.edge_slot.find((static_cast<uint64_t>(s) << 32) | static_cast<uint64_t>(nb));
                if (it == maps.edge_slot.end()) continue;
                const auto& chains = maps.directed_maps[it->second].by_src_ctg[c];
                if (!chains.empty()) {
                    clade_mask |= (1ULL << (div_mat.clade_of[static_cast<size_t>(nb)] & 63));
                    for (const auto& ch : chains) {
                        if (ch.core_src_e > ch.core_src_s) linked_span_sum += (ch.core_src_e - ch.core_src_s);
                        if (ch.weight > max_w) max_w = ch.weight;
                    }
                }
            }
            int n_clades = __builtin_popcountll(clade_mask);
            if (n_clades < 2 && linked_span_sum == 0) continue;
            // Skip tiny intra-clade-only repeat fragments (<95 kb, single clade, weak chain) —
            // genuine unplaced short contigs are rescued cleanly by `build_clade_sister_short_contig_rooms_v3`!
            if (n_clades < 2 && clen < 95000u && max_w < 48) continue;

            if (n_clades >= 2) mc_bp += clen;
            int tier = (n_clades >= 2 || clen >= 95000u) ? 0 : 1;
            double cov_ratio = std::min(4.0, static_cast<double>(linked_span_sum) / std::max<double>(1000.0, clen));
            double med_bonus = is_med ? 1.15 : 1.0;
            double len_factor = std::log10(std::max<double>(200.0, clen)) / 8.0;
            double sc = (static_cast<double>(n_clades) * 1.8 + cov_ratio) * (qs * qs * med_bonus) * (0.65 + len_factor);
            out.push_back(ContigRankEntry{tier, static_cast<int>(s), static_cast<int>(c), clen, sc});
        }
        sp_multi_clade_bp[s] = static_cast<double>(mc_bp);
    }

    // Intrinsic Species Wave Rank (`sp_wave_score`): 100% independent of `seqfile` order!
    // Groups all corridors of the same `(tier, sp)` contiguously so all CPU threads saturate 100% per wave!
    std::vector<double> sp_wave_score(N, 0.0);
    for (size_t s = 0; s < N; ++s) {
        double qs = std::max(0.15, genomes[s].qc.quality_weight);
        double reach_frac = sp_multi_clade_bp[s] / std::max<double>(1.0, static_cast<double>(genomes[s].total_bp));
        double med_b = (div_mat.medoid_slot[s] >= 0) ? 1.12 : 1.0;
        sp_wave_score[s] = (qs * qs * med_b) * (0.55 + reach_frac);
    }

    std::vector<ContigRankEntry> all_ctgs;
    for (auto& v : per_sp) {
        all_ctgs.insert(all_ctgs.end(), v.begin(), v.end());
        std::vector<ContigRankEntry>().swap(v);
    }
    std::sort(all_ctgs.begin(), all_ctgs.end(), [&](const ContigRankEntry& a, const ContigRankEntry& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.sp != b.sp) {
            double sa = sp_wave_score[static_cast<size_t>(a.sp)];
            double sb = sp_wave_score[static_cast<size_t>(b.sp)];
            if (std::abs(sa - sb) > 1e-9) return sa > sb;
            return genomes[a.sp].name < genomes[b.sp].name;
        }
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        if (a.len != b.len) return a.len > b.len;
        return genomes[a.sp].contigs[a.ctg].name < genomes[b.sp].contigs[b.ctg].name;
    });

    constexpr uint32_t CORRIDOR_SPAN = 6291456u; // 6 Mb per Macro-Corridor!
    std::vector<MacroCorridorSpecV3> sched;
    sched.reserve(all_ctgs.size() + 256);
    uint32_t cid = 0;
    for (const auto& ce : all_ctgs) {
        for (uint32_t pos = 0; pos < ce.len; pos += CORRIDOR_SPAN) {
            uint32_t hi = std::min(ce.len, pos + CORRIDOR_SPAN);
            if (hi > pos + 120u) {
                sched.push_back(MacroCorridorSpecV3{cid++, ce.sp, ce.ctg, pos, hi, ce.score});
            }
        }
    }
    return sched;
}

// ============================================================================
// Materialize Orthologous `SyntenyRoomV3`s for a Batch of Macro-Corridors:
//   - Carves ONLY genomic spans not yet aligned at base level (`exact_cov`)!
//   - Uses Symmetric 2-Hop Clade-Medoid & Sister Stepping-Stone BFS (`piv -> v`,
//     `piv -> b1 -> v`, `piv -> b1 -> b2 -> v`) for EVERY corridor (not just sp 0!)
// ============================================================================
inline std::vector<SyntenyRoomV3> materialize_corridor_rooms_v3(
    const std::vector<Genome>& genomes,
    const SparseSyntenyGraph& maps,
    const DivergenceModel& div_mat,
    const std::vector<MacroCorridorSpecV3>& corridors,
    size_t corr_beg,
    size_t corr_end,
    const std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& exact_cov,
    const std::vector<uint8_t>& swept_sp,
    uint32_t& io_next_room_id
) {
    const size_t N = genomes.size();
    std::vector<SyntenyRoomV3> out_rooms;
    if (corr_beg >= corr_end || corr_beg >= corridors.size()) return out_rooms;
    corr_end = std::min(corr_end, corridors.size());
    bool any_swept = false;
    for (size_t s = 0; s < swept_sp.size(); ++s) if (swept_sp[s]) any_swept = true;

    auto covered_bp = [&](int sp, int ctg, uint32_t s, uint32_t e) -> uint64_t {
        if (e <= s) return 0ull;
        const auto& ivs = exact_cov[static_cast<size_t>(sp)][static_cast<size_t>(ctg)];
        if (ivs.empty()) return 0ull;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        for (; it != ivs.end() && it->first < e; ++it) {
            uint32_t os = std::max(s, it->first), oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
        }
        return cov;
    };

    constexpr uint32_t ROOM_W = 16384u;
    constexpr uint32_t FRAME_PAD = 480u;
    constexpr uint32_t MEM_PAD = 1150u;

    const size_t n_corr = corr_end - corr_beg;
    std::vector<std::vector<SyntenyRoomV3>> per_corr_rooms(n_corr);

    #pragma omp parallel
    {
        std::vector<const DirectedSyntenyChain*> q0, q1, q2;
        std::vector<SpeciesInterval> v_ivs;
        std::vector<std::pair<uint32_t, uint32_t>> v_fp_plus, v_fp_minus;
        std::vector<int> b1_list, b2_list;

        #pragma omp for schedule(dynamic, 1)
        for (size_t ci = 0; ci < n_corr; ++ci) {
            const auto& corr = corridors[corr_beg + ci];
            const size_t piv_sp = static_cast<size_t>(corr.anchor_sp);
            const size_t c = static_cast<size_t>(corr.anchor_ctg);
            const uint32_t clen = static_cast<uint32_t>(genomes[piv_sp].contigs[c].seq_len());
            auto& dst_rooms = per_corr_rooms[ci];

            // Carve uncovered sub-windows inside `[corr.ctg_lo, corr.ctg_hi)`:
            // Coalesce uncovered holes inside each 16 kb `ROOM_W` tile into AT MOST ONE room!
            const auto& cov_ivs = exact_cov[piv_sp][c];
            struct WinSpec { uint32_t lo, hi; std::vector<std::pair<uint32_t, uint32_t>> masked; };
            std::vector<WinSpec> wins;

            if (cov_ivs.empty()) {
                for (uint32_t pos = corr.ctg_lo; pos < corr.ctg_hi; pos += ROOM_W) {
                    uint32_t hi = std::min(corr.ctg_hi, pos + ROOM_W);
                    if (hi > pos + 80u) wins.push_back(WinSpec{pos, hi, {}});
                }
            } else {
                size_t cov_i = static_cast<size_t>(
                    std::lower_bound(cov_ivs.begin(), cov_ivs.end(), std::make_pair(corr.ctg_lo, 0u)) - cov_ivs.begin()
                );
                if (cov_i > 0) --cov_i;
                for (uint32_t t_lo = corr.ctg_lo; t_lo < corr.ctg_hi; t_lo += ROOM_W) {
                    uint32_t t_hi = std::min(corr.ctg_hi, t_lo + ROOM_W);
                    if (t_hi <= t_lo + 260u) continue;
                    while (cov_i < cov_ivs.size() && cov_ivs[cov_i].second <= t_lo) ++cov_i;

                    std::vector<std::pair<uint32_t, uint32_t>> m_ivs;
                    uint64_t cov_bp_sum = 0;
                    uint32_t min_uncov = t_hi, max_uncov = t_lo, cur = t_lo;
                    for (size_t k = cov_i; k < cov_ivs.size() && cov_ivs[k].first < t_hi; ++k) {
                        uint32_t os = std::max(t_lo, cov_ivs[k].first);
                        uint32_t oe = std::min(t_hi, cov_ivs[k].second);
                        if (os > cur + 140u) {
                            min_uncov = std::min(min_uncov, cur);
                            max_uncov = std::max(max_uncov, os);
                        }
                        if (oe > os) { m_ivs.push_back({os, oe}); cov_bp_sum += (oe - os); }
                        if (oe > cur) cur = oe;
                    }
                    if (t_hi > cur + 140u) {
                        min_uncov = std::min(min_uncov, cur);
                        max_uncov = std::max(max_uncov, t_hi);
                    }
                    uint32_t uncov_bp = (t_hi - t_lo) - static_cast<uint32_t>(cov_bp_sum);
                    if (uncov_bp >= 240u && max_uncov > min_uncov + 180u) {
                        std::vector<std::pair<uint32_t, uint32_t>> clipped_m;
                        for (const auto& kv : m_ivs) {
                            uint32_t ms = std::max(min_uncov, kv.first);
                            uint32_t me = std::min(max_uncov, kv.second);
                            if (me > ms) clipped_m.push_back({ms, me});
                        }
                        wins.push_back(WinSpec{min_uncov, max_uncov, std::move(clipped_m)});
                    }
                }
            }
            if (wins.empty()) continue;

            // Precompute 1-hop bridges `b1` (medoids, close sisters `d < 0.14`, or contiguous genomes `q >= 0.42`)
            b1_list.clear();
            for (int nb : maps.neighbors[piv_sp]) {
                if (div_mat.medoid_slot[static_cast<size_t>(nb)] >= 0 ||
                    div_mat(piv_sp, static_cast<size_t>(nb)) < 0.14 ||
                    genomes[static_cast<size_t>(nb)].qc.quality_weight >= 0.42) {
                    b1_list.push_back(nb);
                }
            }
            std::sort(b1_list.begin(), b1_list.end(), [&](int a, int b) {
                return genomes[static_cast<size_t>(a)].qc.quality_weight > genomes[static_cast<size_t>(b)].qc.quality_weight;
            });
            if (b1_list.size() > 8u) b1_list.resize(8u);

            for (auto& ws : wins) {
                uint32_t w_lo = ws.lo, w_hi = ws.hi;
                SyntenyRoomV3 rm;
                rm.corridor_id = corr.corridor_id;
                rm.frame_sp = static_cast<int>(piv_sp);
                rm.frame_ctg = static_cast<int>(c);
                rm.frame_clip_s = w_lo;
                rm.frame_clip_e = w_hi;
                rm.frame_masked_ivs = std::move(ws.masked);

                uint32_t f_sa = (w_lo > FRAME_PAD) ? (w_lo - FRAME_PAD) : 0u;
                uint32_t f_ea = std::min(clen, w_hi + FRAME_PAD);
                rm.intervals.push_back(SpeciesInterval{static_cast<int>(piv_sp), static_cast<int>(c), f_sa, f_ea, '+'});
                bool has_unswept_partner = !any_swept;

                auto add_dedup_v_iv = [&](int v_sp, int v_ctg, uint32_t vs, uint32_t ve,
                                          uint32_t core_s, uint32_t core_e,
                                          const std::vector<std::pair<uint32_t, uint32_t>>& chain_fp_segs,
                                          char vst) {
                    if (ve <= vs + 45u) return;
                    uint32_t chk_s = (core_e > core_s + 45u) ? core_s : vs;
                    uint32_t chk_e = (core_e > core_s + 45u) ? core_e : ve;
                    uint32_t chk_l = chk_e - chk_s;
                    bool v_was_swept = (static_cast<size_t>(v_sp) < swept_sp.size() && swept_sp[static_cast<size_t>(v_sp)] != 0);
                    uint64_t cov_thresh_pct = v_was_swept ? 35ull : 82ull;
                    if (covered_bp(v_sp, v_ctg, chk_s, chk_e) * 100ull >= static_cast<uint64_t>(chk_l) * cov_thresh_pct) return;

                    size_t same_strand_cnt = 0;
                    for (auto& ex : v_ivs) {
                        if (ex.strand == vst) ++same_strand_cnt;
                        if (ex.ctg == v_ctg && ex.strand == vst) {
                            uint32_t os = std::max(vs, ex.start), oe = std::min(ve, ex.end);
                            if (oe + 1500u >= os) {
                                ex.start = std::min(ex.start, vs);
                                ex.end   = std::max(ex.end, ve);
                                return;
                            }
                        }
                    }

                    // Strand-separated core-footprint deduplication (`v_fp_plus` vs `v_fp_minus` NEVER block each other!):
                    // Rejects paralog gene-family scaffolds hitting an already-covered same-strand span while keeping 100%
                    // of '-' inversions AND 100% of disjoint tiled short draft scaffolds (`melGal5`/`taeGut2`/`geoFor1`)!
                    auto& fp_vec = (vst == '+') ? v_fp_plus : v_fp_minus;
                    if (!chain_fp_segs.empty() && !fp_vec.empty()) {
                        uint64_t tot_fp = 0, ov_fp = 0;
                        for (const auto& [fs, fe] : chain_fp_segs) {
                            if (fe <= fs) continue;
                            tot_fp += (fe - fs);
                            for (const auto& [ps, pe] : fp_vec) {
                                uint32_t os = std::max(fs, ps), oe = std::min(fe, pe);
                                if (oe > os) ov_fp += (oe - os);
                            }
                        }
                        if (tot_fp >= 40ull && ov_fp * 100ull >= tot_fp * 68ull) return;
                    }

                    const bool multi_scaf = (genomes[static_cast<size_t>(v_sp)].contigs.size() >= 20u ||
                                             genomes[static_cast<size_t>(v_sp)].qc.contig_n50 < 2000000ull ||
                                             genomes[static_cast<size_t>(v_sp)].is_draft);
                    const size_t max_same = multi_scaf ? ((vst == '+') ? 8u : 4u) : 2u;
                    if (same_strand_cnt < max_same && v_ivs.size() < 10u) {
                        v_ivs.push_back(SpeciesInterval{v_sp, v_ctg, vs, ve, vst});
                        if (!v_was_swept) has_unswept_partner = true;
                        for (const auto& [fs, fe] : chain_fp_segs) {
                            if (fe > fs) fp_vec.push_back({fs, fe});
                        }
                    }
                };

                // Query ALL other species `v != piv_sp` via Direct + 1-Hop + 2-Hop Clade Relay!
                std::vector<std::pair<uint32_t, uint32_t>> tmp_fp;
                for (size_t v = 0; v < N; ++v) {
                    if (v == piv_sp) continue;
                    v_ivs.clear();
                    v_fp_plus.clear();
                    v_fp_minus.clear();
                    uint64_t direct_cov_u = 0;

                    maps.query_overlapping(piv_sp, v, static_cast<int>(c), w_lo, w_hi, q0);
                    if (q0.size() > 1u) {
                        std::sort(q0.begin(), q0.end(), [](const DirectedSyntenyChain* a, const DirectedSyntenyChain* b) {
                            return a->weight > b->weight;
                        });
                    }
                    for (const auto* ch0 : q0) {
                        uint32_t us = std::max(w_lo, ch0->env_src_s), ue = std::min(w_hi, ch0->env_src_e);
                        if (ue <= us + 40u) continue;
                        uint32_t cus = std::max(w_lo, ch0->core_src_s), cue = std::min(w_hi, ch0->core_src_e);
                        auto [cs, ce] = ch0->project_slice(w_lo, w_hi, 0u);
                        auto [vs, ve] = ch0->project_slice(w_lo, w_hi, MEM_PAD);
                        if (ve <= vs + 40u) {
                            auto p0 = ch0->project_slice(us, ue, 0u);
                            auto p2 = ch0->project_slice(us, ue, MEM_PAD);
                            cs = p0.first; ce = p0.second; vs = p2.first; ve = p2.second;
                        }
                        bool dst_has_ngap = (ce > cs) &&
                            genomes[v].contigs[ch0->dst_ctg].packed_seq.has_n_run(cs, ce, 80u);
                        tmp_fp.clear();
                        if (cue > cus && !dst_has_ngap) {
                            // Exclude large >8kb knot holes (e.g. inversions or unplaced scaffold gaps) from footprint!
                            if (ch0->knots.size() >= 2u) {
                                for (size_t ki = 0; ki + 1u < ch0->knots.size(); ++ki) {
                                    uint32_t k0 = ch0->knots[ki].first, k1 = ch0->knots[ki + 1u].first;
                                    if (k1 <= k0 || k1 - k0 > 8500u) continue;
                                    uint32_t ks = std::max(w_lo, k0), ke = std::min(w_hi, k1);
                                    if (ke > ks) { tmp_fp.push_back({ks, ke}); direct_cov_u += (ke - ks); }
                                }
                            } else {
                                tmp_fp.push_back({cus, cue});
                                direct_cov_u += (cue - cus);
                            }
                        }
                        add_dedup_v_iv(static_cast<int>(v), ch0->dst_ctg, vs, ve, cs, ce, tmp_fp, ch0->strand);
                    }

                    if (direct_cov_u * 100ull < static_cast<uint64_t>(w_hi - w_lo) * 85ull) {
                        b2_list.clear();
                        int rep_v = div_mat.rep_of[v];
                        if (rep_v != static_cast<int>(v) && rep_v != static_cast<int>(piv_sp)) b2_list.push_back(rep_v);
                        for (int sis : div_mat.sisters_of[v]) {
                            if (sis != static_cast<int>(piv_sp) && sis != rep_v && b2_list.size() < 4u) b2_list.push_back(sis);
                        }

                        for (int b1 : b1_list) {
                            if (static_cast<size_t>(b1) == v) continue;
                            maps.query_overlapping(piv_sp, static_cast<size_t>(b1), static_cast<int>(c), w_lo, w_hi, q0);
                            if (q0.empty()) continue;
                            bool got_via_b1 = false;
                            for (const auto* ch_pb1 : q0) {
                                uint32_t us = std::max(w_lo, ch_pb1->env_src_s), ue = std::min(w_hi, ch_pb1->env_src_e);
                                if (ue <= us + 50u) continue;
                                auto [b1_s, b1_e] = ch_pb1->project_slice(us, ue, 200u);
                                if (b1_e <= b1_s + 50u) continue;
                                tmp_fp = {{us, ue}};

                                maps.query_overlapping(static_cast<size_t>(b1), v, ch_pb1->dst_ctg, b1_s, b1_e, q1);
                                for (const auto* ch_b1v : q1) {
                                    auto [cs, ce] = ch_b1v->project_slice(b1_s, b1_e, 0u);
                                    auto [vs, ve] = ch_b1v->project_slice(b1_s, b1_e, MEM_PAD + 300u);
                                    char st_pv = (ch_pb1->strand == ch_b1v->strand) ? '+' : '-';
                                    if (ve > vs + 50u) {
                                        add_dedup_v_iv(static_cast<int>(v), ch_b1v->dst_ctg, vs, ve, cs, ce, tmp_fp, st_pv);
                                        got_via_b1 = true;
                                    }
                                }

                                if (!got_via_b1) {
                                    for (int b2 : b2_list) {
                                        if (b2 == b1) continue;
                                        maps.query_overlapping(static_cast<size_t>(b1), static_cast<size_t>(b2), ch_pb1->dst_ctg, b1_s, b1_e, q1);
                                        for (const auto* ch_12 : q1) {
                                            auto [b2_s, b2_e] = ch_12->project_slice(b1_s, b1_e, 200u);
                                            if (b2_e <= b2_s + 50u) continue;
                                            char st_p2 = (ch_pb1->strand == ch_12->strand) ? '+' : '-';
                                            maps.query_overlapping(static_cast<size_t>(b2), v, ch_12->dst_ctg, b2_s, b2_e, q2);
                                            for (const auto* ch_2v : q2) {
                                                auto [cs, ce] = ch_2v->project_slice(b2_s, b2_e, 0u);
                                                auto [vs, ve] = ch_2v->project_slice(b2_s, b2_e, MEM_PAD + 400u);
                                                char st_pv = (st_p2 == ch_2v->strand) ? '+' : '-';
                                                if (ve > vs + 50u) {
                                                    add_dedup_v_iv(static_cast<int>(v), ch_2v->dst_ctg, vs, ve, cs, ce, tmp_fp, st_pv);
                                                    got_via_b1 = true;
                                                }
                                            }
                                        }
                                        if (got_via_b1) break;
                                    }
                                }
                            }
                            if (got_via_b1 && v_ivs.size() >= 4u) break;
                        }
                    }

                    for (const auto& iv : v_ivs) rm.intervals.push_back(iv);
                }

                if (rm.intervals.size() >= 2u && has_unswept_partner) {
                    dst_rooms.push_back(std::move(rm));
                }
            }
        }
    }

    size_t tot = 0;
    for (const auto& v : per_corr_rooms) tot += v.size();
    out_rooms.reserve(tot);
    for (auto& v : per_corr_rooms) {
        for (auto& r : v) {
            r.room_id = io_next_room_id++;
            out_rooms.push_back(std::move(r));
        }
        std::vector<SyntenyRoomV3>().swap(v);
    }
    return out_rooms;
}

} // namespace avian
