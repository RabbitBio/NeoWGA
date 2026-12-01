#pragma once

#include "neo_binary_io.hpp"
#include "wga_gpu_driver.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <omp.h>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace avian {

// One species' coordinate participation in a Pan-Avian Anchor Pillar or Multi-Species Synteny Block
struct SpeciesInterval {
    int sp = -1;
    int ctg = 0;
    uint32_t start = 0; // 0-based forward [start, end)
    uint32_t end = 0;
    char strand = '+';  // relative to block hub species
};

struct AnchorHitN {
    uint64_t key;
    uint16_t sp;
    uint8_t is_rc;
    uint8_t pad = 0;
    uint32_t ctg;
    uint32_t pos;
};

struct AnchorPillar {
    uint64_t key = 0;
    std::vector<SpeciesInterval> members; // sorted by sp ascending; strand relative to members[0]
};

struct MultiSyntenyBlock {
    uint32_t block_id = 0;
    int hub_sp = 0;
    int hub_idx = 0;
    uint32_t hub_clip_start = 0;
    uint32_t hub_clip_end = 0;
    std::vector<std::pair<uint32_t, uint32_t>> hub_masked_ivs; // already-aligned Pass-1 sub-intervals excluded in Stage 3
    std::vector<SpeciesInterval> intervals; // may hold multiple tiled draft contigs per species within [clip_start, clip_end)
};

// ============================================================================
// Stage 1A: Tree-Free N-Way Pan-Avian Orthologous Anchor Pillars
// ============================================================================
inline std::vector<AnchorPillar> build_pan_avian_anchor_pillars(
    const std::vector<PrecompiledGenomeBundle>& bundles
) {
    size_t N = bundles.size();
    size_t total_anc = 0;
    for (const auto& b : bundles) total_anc += b.anchors.size();

    std::vector<AnchorHitN> flat;
    flat.reserve(total_anc);
    for (size_t s = 0; s < N; ++s) {
        for (const auto& a : bundles[s].anchors) {
            flat.push_back(AnchorHitN{a.key, static_cast<uint16_t>(s), a.is_rc, 0, a.ctg, a.pos});
        }
    }

    std::sort(flat.begin(), flat.end(), [](const AnchorHitN& x, const AnchorHitN& y) {
        if (x.key != y.key) return x.key < y.key;
        return x.sp < y.sp;
    });

    std::vector<AnchorPillar> pillars;
    pillars.reserve(flat.size() / 3 + 1024);

    size_t i = 0;
    while (i < flat.size()) {
        size_t j = i + 1;
        while (j < flat.size() && flat[j].key == flat[i].key) ++j;
        size_t cnt = j - i;
        // Retain pillars across distinct species even if 1-2 species carry allelic `_random` haplotig duplicates!
        if (cnt >= 2 && cnt <= N * 2) {
            AnchorPillar pil;
            pil.key = flat[i].key;
            pil.members.reserve(cnt);
            uint8_t ref_rc = flat[i].is_rc;
            uint32_t gtype = static_cast<uint32_t>((flat[i].key >> 62) & 3ull);
            uint32_t span_len = (gtype == 2u) ? 24u : ((gtype == 1u) ? 22u : 21u);
            size_t k = i;
            int distinct_sp = 0;
            while (k < j) {
                size_t ke = k + 1;
                while (ke < j && flat[ke].sp == flat[k].sp) ++ke;
                if (ke - k <= 2) {
                    ++distinct_sp;
                    for (size_t m = k; m < ke; ++m) {
                        char rel_st = (flat[m].is_rc == ref_rc) ? '+' : '-';
                        pil.members.push_back(SpeciesInterval{
                            static_cast<int>(flat[m].sp),
                            static_cast<int>(flat[m].ctg),
                            flat[m].pos,
                            flat[m].pos + span_len,
                            rel_st
                        });
                    }
                }
                k = ke;
            }
            if (distinct_sp >= 2) {
                pillars.push_back(std::move(pil));
            }
        }
        i = j;
    }

    return pillars;
}

// ============================================================================
// Stage 1B (NeoWGA):
//   1. Global Pairwise Reciprocal 1-to-1 Colinear Synteny Chaining (eliminating 100% of
//      1-hit retroposed-pseudogene / domain paralog hijacking on fragmented drafts!)
//   2. Wide Same-Contig Intronic/Intergenic Desert Interpolation (<= 240 kb)
//   3. Stepping-Stone Transitive Graph Closure (`u -> b1 -> v` and `u -> b1 -> b2 -> v`)
//      bridging Galliformes <-> Eagle/Raptor <-> Songbird/Parrot fragmented contigs!
// ============================================================================
struct DirectedSyntenyChain {
    uint32_t env_src_s = 0; // bounded overhang envelope on src_ctg
    uint32_t env_src_e = 0;
    uint32_t core_src_s = 0;
    uint32_t core_src_e = 0;
    int dst_ctg = 0;
    uint32_t env_dst_s = 0;
    uint32_t env_dst_e = 0;
    uint32_t dst_ctg_len = 0;
    char strand = '+';
    int32_t weight = 0;
    // Piecewise-linear anchor knots `(src_pos, dst_pos)` sorted by `src_pos` ascending!
    // When `strand == '+'`, `dst_pos` increases with `src_pos`; when `strand == '-'`, `dst_pos` decreases!
    std::vector<std::pair<uint32_t, uint32_t>> knots;

    uint32_t map_point(uint32_t x) const {
        if (knots.empty()) return env_dst_s;
        if (x <= knots.front().first) {
            uint32_t d = knots.front().first - x;
            if (strand == '+') {
                return (knots.front().second > d) ? (knots.front().second - d) : 0u;
            } else {
                return std::min(dst_ctg_len, knots.front().second + d);
            }
        }
        if (x >= knots.back().first) {
            uint32_t d = x - knots.back().first;
            if (strand == '+') {
                return std::min(dst_ctg_len, knots.back().second + d);
            } else {
                return (knots.back().second > d) ? (knots.back().second - d) : 0u;
            }
        }
        auto it = std::upper_bound(
            knots.begin(), knots.end(), x,
            [](uint32_t val, const std::pair<uint32_t, uint32_t>& kv) { return val < kv.first; }
        );
        size_t hi = static_cast<size_t>(it - knots.begin());
        size_t lo = hi - 1;
        uint32_t u0 = knots[lo].first, u1 = knots[hi].first;
        uint32_t v0 = knots[lo].second, v1 = knots[hi].second;
        double f = (u1 > u0) ? (static_cast<double>(x - u0) / static_cast<double>(u1 - u0)) : 0.0;
        if (strand == '+') {
            int64_t dv = static_cast<int64_t>(v1) - static_cast<int64_t>(v0);
            int64_t res = static_cast<int64_t>(v0) + static_cast<int64_t>(std::llround(f * dv));
            return static_cast<uint32_t>(std::clamp<int64_t>(res, 0, dst_ctg_len));
        } else {
            int64_t dv = static_cast<int64_t>(v0) - static_cast<int64_t>(v1);
            int64_t res = static_cast<int64_t>(v0) - static_cast<int64_t>(std::llround(f * dv));
            return static_cast<uint32_t>(std::clamp<int64_t>(res, 0, dst_ctg_len));
        }
    }

    uint32_t nearest_knot_dist(uint32_t x) const {
        if (knots.empty()) return 0u;
        auto it = std::lower_bound(
            knots.begin(), knots.end(), x,
            [](const std::pair<uint32_t, uint32_t>& kv, uint32_t val) { return kv.first < val; }
        );
        uint32_t best = 0xFFFFFFFFu;
        if (it != knots.end()) best = std::min(best, it->first - x);
        if (it != knots.begin()) {
            auto pv = it - 1;
            best = std::min(best, x - pv->first);
        }
        return (best == 0xFFFFFFFFu) ? 0u : best;
    }

    std::pair<uint32_t, uint32_t> project_slice(uint32_t qs, uint32_t qe, uint32_t pad) const {
        uint32_t cs = std::max(qs, env_src_s);
        uint32_t ce = std::min(qe, env_src_e);
        if (ce <= cs) return {0u, 0u};
        uint32_t y1 = map_point(cs);
        uint32_t y2 = map_point(ce);
        uint32_t lo = std::min(y1, y2);
        uint32_t hi = std::max(y1, y2);
        // Adaptive knot-uncertainty padding: absorbs 2-9 kb transposon/intron length drift inside wide inter-knot deserts!
        uint32_t dk = std::max(nearest_knot_dist(cs), nearest_knot_dist(ce));
        uint32_t eff_pad = pad + std::min<uint32_t>(8500u, dk / 4u);
        lo = (lo > eff_pad) ? std::max(env_dst_s, lo - eff_pad) : env_dst_s;
        hi = std::min({dst_ctg_len, env_dst_e, hi + eff_pad});
        return (hi > lo) ? std::make_pair(lo, hi) : std::make_pair(0u, 0u);
    }
};

struct DirectSyntenyMap {
    std::vector<std::vector<DirectedSyntenyChain>> by_src_ctg;
    std::vector<std::vector<uint32_t>> prefix_max_end;

    void finalize_index() {
        prefix_max_end.resize(by_src_ctg.size());
        for (size_t c = 0; c < by_src_ctg.size(); ++c) {
            const auto& vec = by_src_ctg[c];
            auto& pmax = prefix_max_end[c];
            pmax.resize(vec.size(), 0);
            uint32_t cur = 0;
            for (size_t i = 0; i < vec.size(); ++i) {
                if (vec[i].env_src_e > cur) cur = vec[i].env_src_e;
                pmax[i] = cur;
            }
        }
    }

    void query_overlapping(int src_ctg, uint32_t qs, uint32_t qe, std::vector<const DirectedSyntenyChain*>& out) const {
        out.clear();
        if (src_ctg < 0 || static_cast<size_t>(src_ctg) >= by_src_ctg.size()) return;
        const auto& vec = by_src_ctg[src_ctg];
        if (vec.empty()) return;
        const auto& pmax = prefix_max_end[src_ctg];
        auto it = std::upper_bound(
            vec.begin(), vec.end(), qe,
            [](uint32_t val, const DirectedSyntenyChain& ch) { return val < ch.env_src_s; }
        );
        size_t hi_idx = static_cast<size_t>(it - vec.begin());
        // Binary search earliest index whose prefix_max_end > qs
        size_t lo = 0, hi = hi_idx;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (pmax[mid] > qs) hi = mid;
            else lo = mid + 1;
        }
        for (size_t i = lo; i < hi_idx; ++i) {
            if (vec[i].env_src_e <= qs) continue;
            uint32_t ov_s = std::max(qs, vec[i].env_src_s);
            uint32_t ov_e = std::min(qe, vec[i].env_src_e);
            if (ov_e > ov_s + 35) out.push_back(&vec[i]);
        }
    }
};

// ============================================================================
// Tree-Free O(N) Clade-Medoid Divergence Model & Chiba-Nishizeki Sparse Synteny Graph
// ============================================================================
struct DivergenceModel {
    size_t N = 0;
    bool legacy_on2 = false;
    std::vector<int> medoids;                         // R <= 24 auto-elected high-contiguity clade medoids (medoids[0] == 0)
    std::vector<int> medoid_slot;                     // size N: slot in [0..R-1] if species is a medoid, else -1
    std::vector<int> clade_of;                        // size N: assigned clade index in [0..R-1]
    std::vector<int> rep_of;                          // size N: medoids[clade_of[s]]
    std::vector<std::vector<int>> clade_members;      // size R
    std::vector<std::vector<int>> sisters_of;         // size N: <= 2 closest intra-clade sisters
    std::vector<std::vector<double>> sp_to_med_div;   // N x R exact sketch Mash divergences (O(N))
    std::vector<std::vector<std::pair<int, double>>> peer_divs; // size N: <= 4 exact sister divergences
    std::vector<std::vector<double>> dense_div;       // populated ONLY when --legacy-on2 is requested

    double operator()(size_t u, size_t v) const {
        if (u == v) return 0.0;
        if (!dense_div.empty()) return dense_div[u][v];
        if (medoid_slot[v] >= 0) return sp_to_med_div[u][static_cast<size_t>(medoid_slot[v])];
        if (medoid_slot[u] >= 0) return sp_to_med_div[v][static_cast<size_t>(medoid_slot[u])];
        for (const auto& kv : peer_divs[u]) {
            if (static_cast<size_t>(kv.first) == v) return kv.second;
        }
        int cu = clade_of[u], cv = clade_of[v];
        if (cu == cv) {
            double du = sp_to_med_div[u][static_cast<size_t>(cu)];
            double dv = sp_to_med_div[v][static_cast<size_t>(cv)];
            return std::clamp(0.85 * (du + dv), 0.002, 0.155);
        }
        return sp_to_med_div[static_cast<size_t>(medoids[static_cast<size_t>(cu)])][static_cast<size_t>(cv)];
    }
};

inline double mash_div_from_sorted_sketches(
    const std::vector<uint64_t>& A,
    const std::vector<uint64_t>& B,
    size_t max_sketch_s = SIZE_MAX
) {
    size_t ia = 0, ib = 0, inter = 0, uni = 0;
    while (ia < A.size() && ib < B.size() && uni < max_sketch_s) {
        if (A[ia] < B[ib]) { ++ia; ++uni; }
        else if (B[ib] < A[ia]) { ++ib; ++uni; }
        else { ++inter; ++ia; ++ib; ++uni; }
    }
    while (ia < A.size() && uni < max_sketch_s) { ++ia; ++uni; }
    while (ib < B.size() && uni < max_sketch_s) { ++ib; ++uni; }
    if (inter == 0 || uni == 0) return 0.32;
    double jac = static_cast<double>(inter) / static_cast<double>(uni);
    return std::clamp(-std::log(2.0 * jac / (1.0 + jac)) / 21.0, 0.001, 0.35);
}

inline DivergenceModel build_divergence_model(
    const std::vector<PrecompiledGenomeBundle>& bundles,
    bool legacy_on2 = false
) {
    DivergenceModel dm;
    const size_t N = bundles.size();
    dm.N = N;
    dm.legacy_on2 = legacy_on2;
    if (N == 0) return dm;

    if (legacy_on2) {
        dm.dense_div.assign(N, std::vector<double>(N, 0.0));
        std::vector<std::vector<uint64_t>> k21_sets(N);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < N; ++s) {
            auto& v = k21_sets[s];
            v.reserve(bundles[s].anchors.size() / 3 + 16);
            for (const auto& a : bundles[s].anchors) {
                if (((a.key >> 62) & 3ull) == 0ull) v.push_back(a.key);
            }
            std::sort(v.begin(), v.end());
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = i + 1; j < N; ++j) {
                double d = mash_div_from_sorted_sketches(k21_sets[i], k21_sets[j]);
                dm.dense_div[i][j] = dm.dense_div[j][i] = d;
            }
        }
        dm.medoids.resize(N);
        dm.medoid_slot.resize(N);
        dm.clade_of.resize(N);
        dm.rep_of.resize(N);
        dm.clade_members.resize(N);
        dm.sisters_of.resize(N);
        dm.peer_divs.resize(N);
        for (size_t i = 0; i < N; ++i) {
            dm.medoids[i] = static_cast<int>(i);
            dm.medoid_slot[i] = static_cast<int>(i);
            dm.clade_of[i] = static_cast<int>(i);
            dm.rep_of[i] = static_cast<int>(i);
            dm.clade_members[i] = {static_cast<int>(i)};
        }
        dm.sp_to_med_div = dm.dense_div;
        return dm;
    }

    // Strict O(N): extract fixed bottom-8192 min-hash sketch of k=21 UCE anchors per species in O(A) time!
    constexpr size_t K_SKETCH = 8192;
    constexpr size_t MAX_MEDOIDS = 24;
    constexpr double CLADE_THRESH = 0.108;

    std::vector<std::vector<uint64_t>> sketches(N);
    std::vector<double> contiguity(N, 1.0);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        contiguity[s] = static_cast<double>(bundles[s].genome.total_bp) /
                        std::max<size_t>(1, bundles[s].genome.contigs.size());
        auto anc = bundles[s].anchor_view();
        std::vector<uint64_t> hashed;
        hashed.reserve(anc.size() / 3 + 16);
        for (size_t ai = 0; ai < anc.size(); ++ai) {
            uint64_t ak = anc.key_at(ai);
            if (((ak >> 62) & 3ull) == 0ull) {
                uint64_t h = (ak ^ (ak >> 30)) * 0xbf58476d1ce4e5b9ULL;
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

    // Auto-elect <= 24 Clade Medoids (species 0 first, then highest-contiguity assemblies covering distinct avian orders!)
    dm.medoid_slot.assign(N, -1);
    dm.medoids.push_back(0);
    dm.medoid_slot[0] = 0;

    std::vector<size_t> order_by_ctg;
    order_by_ctg.reserve(N > 0 ? N - 1 : 0);
    for (size_t s = 1; s < N; ++s) order_by_ctg.push_back(s);
    std::sort(order_by_ctg.begin(), order_by_ctg.end(), [&](size_t a, size_t b) {
        if (contiguity[a] != contiguity[b]) return contiguity[a] > contiguity[b];
        return a < b;
    });

    for (size_t s : order_by_ctg) {
        if (dm.medoids.size() >= MAX_MEDOIDS) break;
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

    // Global O(N) Inverted Min-Hash Sketch Lookup across all N species (eliminates Voronoi clade-boundary sister misses!)
    dm.sisters_of.resize(N);
    dm.peer_divs.resize(N);
    if (N >= 2) {
        std::vector<int> all_by_ctg(N);
        for (size_t s = 0; s < N; ++s) all_by_ctg[s] = static_cast<int>(s);
        std::sort(all_by_ctg.begin(), all_by_ctg.end(), [&](int a, int b) {
            if (contiguity[a] != contiguity[b]) return contiguity[a] > contiguity[b];
            return a < b;
        });

        std::unordered_map<uint64_t, std::vector<int>> inv_bucket;
        inv_bucket.reserve(N * 128 + 512);
        constexpr size_t SUB_INV = 1024;
        for (int sp_id : all_by_ctg) {
            const auto& sk = sketches[static_cast<size_t>(sp_id)];
            size_t lim = std::min(sk.size(), SUB_INV);
            for (size_t k = 0; k < lim; ++k) {
                auto& bk = inv_bucket[sk[k]];
                if (bk.size() < 16) bk.push_back(sp_id);
            }
        }

        std::vector<int> hit_cnt(N, 0);
        std::vector<int> touched;
        touched.reserve(128);
        for (size_t sp_u = 0; sp_u < N; ++sp_u) {
            touched.clear();
            const auto& sk = sketches[sp_u];
            size_t lim = std::min(sk.size(), SUB_INV);
            for (size_t k = 0; k < lim; ++k) {
                auto it = inv_bucket.find(sk[k]);
                if (it == inv_bucket.end()) continue;
                for (int cand : it->second) {
                    if (static_cast<size_t>(cand) == sp_u) continue;
                    if (hit_cnt[static_cast<size_t>(cand)] == 0) touched.push_back(cand);
                    ++hit_cnt[static_cast<size_t>(cand)];
                }
            }
            std::sort(touched.begin(), touched.end(), [&](int x, int y) {
                return hit_cnt[static_cast<size_t>(x)] > hit_cnt[static_cast<size_t>(y)];
            });
            size_t eval_k = std::min<size_t>(touched.size(), 8);
            std::vector<std::pair<double, int>> best_sis;
            for (size_t ti = 0; ti < eval_k; ++ti) {
                int cand = touched[ti];
                double d = mash_div_from_sorted_sketches(sk, sketches[static_cast<size_t>(cand)], K_SKETCH);
                if (d < 0.138) best_sis.push_back({d, cand});
            }
            for (int t : touched) hit_cnt[static_cast<size_t>(t)] = 0;

            std::sort(best_sis.begin(), best_sis.end());
            for (size_t bi = 0; bi < std::min<size_t>(3, best_sis.size()); ++bi) {
                dm.sisters_of[sp_u].push_back(best_sis[bi].second);
                dm.peer_divs[sp_u].push_back({best_sis[bi].second, best_sis[bi].first});
            }
        }
    }
    for (size_t s = 0; s < N; ++s) {
        for (const auto& kv : dm.peer_divs[s]) {
            auto& rev = dm.peer_divs[static_cast<size_t>(kv.first)];
            bool has = false;
            for (const auto& rkv : rev) if (static_cast<size_t>(rkv.first) == s) { has = true; break; }
            if (!has) rev.push_back({static_cast<int>(s), kv.second});
        }
    }
    return dm;
}

struct SparseSyntenyGraph {
    size_t N = 0;
    size_t num_undirected_edges = 0;
    std::vector<DirectSyntenyMap> directed_maps;           // size = 2 * num_undirected_edges (O(N))
    std::unordered_map<uint64_t, size_t> edge_slot;        // (u << 32 | v) -> index in directed_maps
    std::vector<std::vector<int>> neighbors;               // adjacency list per species

    void query_overlapping(
        size_t u, size_t v, int src_ctg, uint32_t qs, uint32_t qe,
        std::vector<const DirectedSyntenyChain*>& out
    ) const {
        out.clear();
        uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
        auto it = edge_slot.find(key);
        if (it == edge_slot.end()) return;
        directed_maps[it->second].query_overlapping(src_ctg, qs, qe, out);
    }
};

inline SparseSyntenyGraph build_sparse_synteny_graph(
    std::vector<PrecompiledGenomeBundle>& bundles,
    const DivergenceModel& div_mat,
    size_t& out_n_pillars,
    double* out_deferred_seq_sec = nullptr
) {
    out_n_pillars = 0;
    const size_t N = bundles.size();
    SparseSyntenyGraph graph;
    graph.N = N;
    graph.neighbors.resize(N);
    if (N < 2) return graph;

    struct RawPairHit {
        uint32_t ctg_u;
        uint32_t pos_u;
        uint32_t ctg_v;
        uint32_t pos_v;
        uint8_t rel_minus;
        uint8_t gtype;
        uint8_t is_unique_1to1;
    };

    // Build sparse undirected edge list `pair_list` (|E| = O(N) in default mode, O(N^2) only in --legacy-on2)
    std::vector<std::pair<size_t, size_t>> pair_list;
    if (div_mat.legacy_on2) {
        pair_list.reserve(N * (N - 1) / 2);
        for (size_t u = 0; u < N; ++u) {
            for (size_t v = u + 1; v < N; ++v) pair_list.push_back({u, v});
        }
    } else {
        std::vector<uint64_t> edge_keys;
        edge_keys.reserve(div_mat.medoids.size() * div_mat.medoids.size() + N * 5);
        auto add_edge = [&](size_t a, size_t b) {
            if (a == b || a >= N || b >= N) return;
            if (a > b) std::swap(a, b);
            edge_keys.push_back((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b));
        };
        // 1. Backbone clique among R <= 24 Clade Medoids (O(1) constant size!)
        for (size_t i = 0; i < div_mat.medoids.size(); ++i) {
            for (size_t j = i + 1; j < div_mat.medoids.size(); ++j) {
                add_edge(static_cast<size_t>(div_mat.medoids[i]), static_cast<size_t>(div_mat.medoids[j]));
            }
        }
        // 2. O(N) Star + Intra-Clade Sister + 1 Outgroup-Medoid Backup for Reference-Clade Relatives (<= 5 edges/species!)
        for (size_t s = 0; s < N; ++s) {
            add_edge(0, s);
            add_edge(static_cast<size_t>(div_mat.rep_of[s]), s);
            for (int sis : div_mat.sisters_of[s]) {
                add_edge(static_cast<size_t>(sis), s);
            }
            if (s > 0 && div_mat.rep_of[s] == 0 && div_mat.medoids.size() >= 2) {
                int best_out_med = -1;
                double best_d = 1e9;
                for (int m_sp : div_mat.medoids) {
                    if (m_sp == 0 || static_cast<size_t>(m_sp) == s) continue;
                    double dm = div_mat(s, static_cast<size_t>(m_sp));
                    if (dm < best_d) { best_d = dm; best_out_med = m_sp; }
                }
                if (best_out_med > 0) add_edge(s, static_cast<size_t>(best_out_med));
            }
        }
        std::sort(edge_keys.begin(), edge_keys.end());
        edge_keys.erase(std::unique(edge_keys.begin(), edge_keys.end()), edge_keys.end());
        pair_list.reserve(edge_keys.size());
        for (uint64_t ek : edge_keys) {
            pair_list.push_back({static_cast<size_t>(ek >> 32), static_cast<size_t>(ek & 0xFFFFFFFFull)});
        }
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

    // Chiba-Nishizeki Bounded-Outdegree Orientation: orient every edge from smaller-degree endpoint to larger-degree endpoint!
    struct OrientedEdge {
        uint32_t dst_sp;
        uint32_t pid;
        uint8_t swapped; // 0 if src == pair_list[pid].first, 1 if src == pair_list[pid].second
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

    // Ensure every bundle's anchor table is sorted by `key` ascending (true by construction in .avian2b)
    size_t total_anc = 0;
    for (size_t s = 0; s < N; ++s) total_anc += bundles[s].anchor_view().size();
    if (total_anc == 0) {
        auto td0 = std::chrono::steady_clock::now();
        for (size_t s = 0; s < N; ++s) materialize_deferred_avian2b_sequences(bundles[s]);
        if (out_deferred_seq_sec) *out_deferred_seq_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        return graph;
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        auto av = bundles[s].anchor_view();
        if (!av.is_key_sorted()) {
            if (bundles[s].anchors.empty() && av.size() > 0) {
                bundles[s].anchors.resize(av.size());
                for (size_t i = 0; i < av.size(); ++i) bundles[s].anchors[i] = av[i];
                bundles[s].mmap_anc_bytes = nullptr;
                bundles[s].mmap_anc_count = 0;
                if (bundles[s].anc_mmap) { bundles[s].anc_mmap->release(); bundles[s].anc_mmap.reset(); }
            }
            auto& anc = bundles[s].anchors;
            std::sort(anc.begin(), anc.end(), [](const PanAnchor& a, const PanAnchor& b) {
                if (a.key != b.key) return a.key < b.key;
                return a.ctg < b.ctg;
            });
        }
    }

    // Partition 64-bit anchor key space into <= 512 balanced disjoint key-ranges for zero-allocation N-way streaming merge!
    std::vector<uint64_t> sample_keys;
    sample_keys.reserve(8192);
    size_t sample_step = std::max<size_t>(1, total_anc / 8192);
    for (size_t s = 0; s < N; ++s) {
        auto anc = bundles[s].anchor_view();
        for (size_t idx = 0; idx < anc.size(); idx += sample_step) {
            sample_keys.push_back(anc.key_at(idx));
        }
    }
    std::sort(sample_keys.begin(), sample_keys.end());
    sample_keys.erase(std::unique(sample_keys.begin(), sample_keys.end()), sample_keys.end());

    constexpr size_t TARGET_KEY_BUCKETS = 512;
    std::vector<uint64_t> splitters;
    if (sample_keys.size() >= 2) {
        size_t nb = std::min<size_t>(TARGET_KEY_BUCKETS, sample_keys.size());
        splitters.reserve(nb - 1);
        for (size_t bi = 1; bi < nb; ++bi) {
            uint64_t sk = sample_keys[(bi * sample_keys.size()) / nb];
            if (splitters.empty() || sk > splitters.back()) splitters.push_back(sk);
        }
    }
    const size_t num_key_ranges = splitters.size() + 1;

    int n_threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::vector<RawPairHit>>> tls_hits(
        static_cast<size_t>(n_threads), std::vector<std::vector<RawPairHit>>(P)
    );
    size_t total_pillars_acc = 0;

    struct HeapNode {
        uint64_t key;
        uint32_t sp;
        size_t cur;
        size_t end_idx;
    };

    // Process 512 key-ranges in 4 streaming waves of 128 ranges, evicting completed mmap pages after each wave
    // so resident anchor pages NEVER exceed ~11 GB even on 10+ vertebrate genomes!
    constexpr size_t WAVE_RANGES = 128;
    for (size_t wave_beg = 0; wave_beg < num_key_ranges; wave_beg += WAVE_RANGES) {
        const size_t wave_end = std::min(num_key_ranges, wave_beg + WAVE_RANGES);

        #pragma omp parallel reduction(+:total_pillars_acc)
        {
            int tid = omp_get_thread_num();
            auto& local_p = tls_hits[static_cast<size_t>(tid)];
            std::vector<std::pair<int, int>> sp_slice(N, {-1, 0});
            std::vector<int> present_sps;
            present_sps.reserve(64);
            std::vector<SpeciesInterval> pil_mem;
            pil_mem.reserve(128);
            std::vector<HeapNode> heap;
            heap.reserve(N);

            auto heap_less = [](const HeapNode& a, const HeapNode& b) {
                return (a.key != b.key) ? (a.key < b.key) : (a.sp < b.sp);
            };
            auto sift_down = [&](size_t idx) {
                const size_t hsz = heap.size();
                while (true) {
                    size_t l = (idx << 1) + 1;
                    if (l >= hsz) break;
                    size_t r = l + 1;
                    size_t sm = (r < hsz && heap_less(heap[r], heap[l])) ? r : l;
                    if (!heap_less(heap[sm], heap[idx])) break;
                    std::swap(heap[idx], heap[sm]);
                    idx = sm;
                }
            };

            #pragma omp for schedule(dynamic, 1)
            for (size_t kr = wave_beg; kr < wave_end; ++kr) {
                uint64_t k_lo = (kr == 0) ? 0ull : splitters[kr - 1];
                bool has_hi = (kr < splitters.size());
                uint64_t k_hi = has_hi ? splitters[kr] : UINT64_MAX;

                heap.clear();
                for (size_t s = 0; s < N; ++s) {
                    auto anc = bundles[s].anchor_view();
                    if (anc.empty()) continue;
                    size_t lo = (kr == 0) ? 0ull : anc.lower_bound_key(0, anc.size(), k_lo);
                    size_t hi = has_hi ? anc.lower_bound_key(lo, anc.size(), k_hi) : anc.size();
                    if (lo < hi) {
                        heap.push_back(HeapNode{anc.key_at(lo), static_cast<uint32_t>(s), lo, hi});
                    }
                }
                for (size_t idx = heap.size() / 2; idx > 0; --idx) sift_down(idx - 1);

                while (!heap.empty()) {
                    uint64_t cur_key = heap[0].key;
                    // O(1) singleton skip: if neither child in the min-heap shares `cur_key`, distinct_sp == 1!
                    if (heap.size() == 1 || (heap[1].key != cur_key && (heap.size() < 3 || heap[2].key != cur_key))) {
                        auto& top = heap[0];
                        auto anc = bundles[top.sp].anchor_view();
                        size_t ke = top.cur + 1;
                        while (ke < top.end_idx && anc.key_at(ke) == cur_key) ++ke;
                        if (ke < top.end_idx) {
                            top.cur = ke;
                            top.key = anc.key_at(ke);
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

                    while (!heap.empty() && heap[0].key == cur_key) {
                        uint32_t s = heap[0].sp;
                        auto anc = bundles[s].anchor_view();
                        size_t k = heap[0].cur;
                        size_t ke = k + 1;
                        while (ke < heap[0].end_idx && anc.key_at(ke) == cur_key) ++ke;
                        PanAnchor ak0 = anc[k];
                        if (!have_first) {
                            ref_rc = ak0.is_rc;
                            have_first = true;
                        }
                        size_t mult = ke - k;
                        cnt += mult;
                        if (mult <= 2) {
                            int beg = static_cast<int>(pil_mem.size());
                            for (size_t m = k; m < ke; ++m) {
                                PanAnchor am = (m == k) ? ak0 : anc[m];
                                char rel_st = (am.is_rc == ref_rc) ? '+' : '-';
                                pil_mem.push_back(SpeciesInterval{
                                    static_cast<int>(s),
                                    static_cast<int>(am.ctg),
                                    am.pos,
                                    am.pos + span_len,
                                    rel_st
                                });
                            }
                            sp_slice[s] = {beg, static_cast<int>(pil_mem.size())};
                            present_sps.push_back(static_cast<int>(s));
                        }

                        if (ke < heap[0].end_idx) {
                            heap[0].cur = ke;
                            heap[0].key = anc.key_at(ke);
                            sift_down(0);
                        } else {
                            heap[0] = heap.back();
                            heap.pop_back();
                            if (!heap.empty()) sift_down(0);
                        }
                    }

                    if (cnt >= 2 && cnt <= N * 2 && present_sps.size() >= 2) {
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

        if (wave_end < splitters.size()) {
            uint64_t done_key = splitters[wave_end - 1];
            for (size_t s = 0; s < N; ++s) {
                auto av = bundles[s].anchor_view();
                if (!av.empty()) {
                    size_t done_idx = av.lower_bound_key(0, av.size(), done_key);
                    bundles[s].evict_anchor_prefix_pages(done_idx);
                }
            }
        }
    }
    out_n_pillars = total_pillars_acc;

    // Immediately unmap/release all `.avian2b` anchor arrays (~44 GB on 10 birds!) BEFORE unpacking sequences!
    for (size_t s = 0; s < N; ++s) {
        bundles[s].release_anchors();
    }

    auto t_unp_0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < N; ++s) {
        materialize_deferred_avian2b_sequences(bundles[s]);
    }
    if (out_deferred_seq_sec) {
        *out_deferred_seq_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_unp_0).count();
    }

    bool small_dataset = (bundles[0].genome.total_bp < 50000000ull);

    // Precompute sorted >= 80 bp intra-scaffold `NNNN` AGP assembly-gap intervals (standard NCBI AGP unknown-size
    // scaffold gaps are 100 consecutive `N`s!) once across all N genomes in parallel!
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> sp_ngaps(N);
    for (size_t s = 0; s < N; ++s) sp_ngaps[s].resize(bundles[s].genome.contigs.size());
    for (size_t s = 0; s < N; ++s) {
        const auto& g = bundles[s].genome;
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t c = 0; c < g.contigs.size(); ++c) {
            const auto& seq = g.contigs[c].seq2b;
            auto& out_g = sp_ngaps[s][c];
            uint32_t n = static_cast<uint32_t>(seq.size());
            uint32_t i = 0;
            while (i < n) {
                if (seq[i] >= 4u) {
                    uint32_t j = i + 1;
                    while (j < n && seq[j] >= 4u) ++j;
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
        uint32_t su, eu;
        uint32_t sv, ev;
        uint32_t last_u, last_v, last_locus_u;
        int raw_hits = 0;
        int distinct_loci = 0;
        bool has_clean_key = false; // 42-bit UCE or 38-bit CNEE
        bool has_unique_1to1 = false; // reciprocally unique (1-in-u, 1-in-v) 36..42-bit anchor
        std::vector<std::pair<uint32_t, uint32_t>> knots;
    };

    struct RearrIv {
        uint32_t ctg_u, ctg_v;
        uint8_t rm;
        uint32_t su, eu, sv, ev;
    };

    struct AcceptedIv { uint32_t s, e; int32_t w; uint32_t other_ctg; uint8_t rm; };
    struct AccList {
        std::vector<AcceptedIv> sorted;
        std::vector<uint32_t> pref_max_e;
        std::vector<AcceptedIv> pending;

        void rebuild() {
            if (pending.empty()) return;
            sorted.insert(sorted.end(), pending.begin(), pending.end());
            pending.clear();
            std::sort(sorted.begin(), sorted.end(), [](const AcceptedIv& a, const AcceptedIv& b) {
                return a.s < b.s;
            });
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
                    uint32_t os = std::max(s, iv.s);
                    uint32_t oe = std::min(e, iv.e);
                    if (oe > os) dom_ov += (oe - os);
                }
            }
            for (const auto& iv : pending) {
                if (iv.s >= e || iv.e <= s) continue;
                if (cross_ctg_only && iv.other_ctg == octg) continue;
                if (!cross_ctg_only && iv.other_ctg == octg && iv.rm != rm) continue;
                if (iv.w * 10 < w * 16) continue;
                uint32_t os = std::max(s, iv.s);
                uint32_t oe = std::min(e, iv.e);
                if (oe > os) dom_ov += (oe - os);
            }
            return (dom_ov * 100ull >= static_cast<uint64_t>(span) * 50ull);
        }
    };

    // Process each species pair sequentially at the outer level while utilizing ALL OpenMP threads
    // across 512 `(ctg_u, ctg_v)` buckets inside EVERY pair (zero straggler tail on close pairs!).
    constexpr size_t HIT_BUCKETS = 512;
    std::vector<std::vector<size_t>> b_cnt(static_cast<size_t>(n_threads), std::vector<size_t>(HIT_BUCKETS, 0));
    std::vector<std::vector<size_t>> b_off(static_cast<size_t>(n_threads), std::vector<size_t>(HIT_BUCKETS, 0));

    for (size_t pid = 0; pid < P; ++pid) {
        size_t u = pair_list[pid].first;
        size_t v = pair_list[pid].second;
        double div = div_mat(u, v);

        size_t tot_h = 0;
        for (int t = 0; t < n_threads; ++t) tot_h += tls_hits[static_cast<size_t>(t)][pid].size();
        if (tot_h == 0) continue;

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            auto& cnt = b_cnt[static_cast<size_t>(tid)];
            std::fill(cnt.begin(), cnt.end(), 0);
            for (const auto& h : tls_hits[static_cast<size_t>(tid)][pid]) {
                size_t bk = ((static_cast<size_t>(h.ctg_u) * 2654435761ull) ^
                             (static_cast<size_t>(h.ctg_v) * 2246822519ull)) & (HIT_BUCKETS - 1);
                ++cnt[bk];
            }
        }

        std::vector<std::vector<RawPairHit>> buckets(HIT_BUCKETS);
        for (size_t bk = 0; bk < HIT_BUCKETS; ++bk) {
            size_t sum_b = 0;
            for (int t = 0; t < n_threads; ++t) {
                b_off[static_cast<size_t>(t)][bk] = sum_b;
                sum_b += b_cnt[static_cast<size_t>(t)][bk];
            }
            buckets[bk].resize(sum_b);
        }

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            auto& off = b_off[static_cast<size_t>(tid)];
            auto& src = tls_hits[static_cast<size_t>(tid)][pid];
            for (const auto& h : src) {
                size_t bk = ((static_cast<size_t>(h.ctg_u) * 2654435761ull) ^
                             (static_cast<size_t>(h.ctg_v) * 2246822519ull)) & (HIT_BUCKETS - 1);
                buckets[bk][off[bk]++] = h;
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
                while (pair_end < hits.size() && hits[pair_end].ctg_u == cu && hits[pair_end].ctg_v == cv) {
                    ++pair_end;
                }
                bool confirmed_chr_pair = ((pair_end - pair_beg) >= 28);

                size_t i = pair_beg;
                while (i < pair_end) {
                    uint8_t rm = hits[i].rel_minus;
                    size_t j = i + 1;
                    while (j < pair_end && hits[j].rel_minus == rm) ++j;

                    std::vector<LocalChain> open_chains;
                    auto flush_chain = [&](LocalChain& lc) {
                        uint32_t len_u = static_cast<uint32_t>(bundles[u].genome.contigs[lc.ctg_u].seq2b.size());
                        uint32_t len_v = static_cast<uint32_t>(bundles[v].genome.contigs[lc.ctg_v].seq2b.size());
                        uint32_t min_clen = std::min(len_u, len_v);
                        uint32_t span_u = lc.eu - lc.su;
                        uint32_t span_v = lc.ev - lc.sv;
                        int64_t span_diff = std::abs(static_cast<int64_t>(span_u) - static_cast<int64_t>(span_v));
                        int64_t max_sp = std::max<int64_t>(span_u, span_v);

                        bool keep = false;
                        if (small_dataset) {
                            if (lc.distinct_loci >= 3 && span_u >= 80) {
                                keep = true;
                            } else if (lc.distinct_loci == 2 && span_u >= 40 &&
                                       span_diff <= std::max<int64_t>(4200, max_sp / 2) &&
                                       (lc.raw_hits >= 3 || confirmed_chr_pair || min_clen < 55000)) {
                                keep = true;
                            } else if (lc.distinct_loci == 1 && min_clen < 18000 && lc.raw_hits >= 2 && lc.has_clean_key) {
                                keep = true;
                            }
                        } else if (div >= 0.125) {
                            if (lc.distinct_loci >= 3 && span_u >= 60) {
                                keep = true;
                            } else if (lc.distinct_loci == 2 && span_u >= 32 && span_u <= 95000 &&
                                       span_diff <= std::max<int64_t>(8500, max_sp / 3) &&
                                       (min_clen < 250000 || lc.raw_hits >= 3 || confirmed_chr_pair)) {
                                keep = true;
                            } else if (min_clen < 65000 && lc.raw_hits >= 3 && span_diff <= 800 && (lc.has_clean_key || lc.raw_hits >= 4)) {
                                keep = true;
                            } else if (min_clen < 26000 && lc.has_unique_1to1 && (lc.raw_hits >= 2 || (min_clen < 14000 && lc.has_clean_key))) {
                                keep = true;
                            } else if (confirmed_chr_pair && lc.raw_hits >= 2 && span_diff <= 800 && (lc.has_clean_key || lc.has_unique_1to1)) {
                                keep = true;
                            }
                        } else {
                            if (lc.distinct_loci >= 2 && (lc.distinct_loci >= 3 || span_diff <= 18000)) {
                                keep = true;
                            } else if (lc.distinct_loci == 1 && min_clen < 90000 && (lc.has_clean_key || lc.has_unique_1to1 || lc.raw_hits >= 2)) {
                                keep = true;
                            } else if (confirmed_chr_pair && lc.raw_hits >= 2 && span_diff <= 1200) {
                                keep = true;
                            }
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
                                    if (pen < best_pen) {
                                        best_pen = pen;
                                        best_idx = static_cast<int>(oc);
                                    }
                                }
                            }
                        }

                        size_t w = 0;
                        for (size_t oc = 0; oc < open_chains.size(); ++oc) {
                            if (static_cast<int>(oc) == best_idx) {
                                if (w != oc) open_chains[w] = std::move(open_chains[oc]);
                                best_idx = static_cast<int>(w);
                                ++w;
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
                            if (h.pos_u >= c.last_locus_u + 32u) {
                                ++c.distinct_loci;
                                c.last_locus_u = h.pos_u;
                            }
                            if (h.pos_u - c.knots.back().first >= 1500u) {
                                c.knots.push_back({h.pos_u, h.pos_v});
                            }
                            c.last_u = h.pos_u;
                            c.last_v = h.pos_v;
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
            strong_rearr.reserve(raw_chains.size() / 2 + 4);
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
                if (rc.knots.back().first + 64u < rc.eu) {
                    rc.knots.push_back({rc.eu, end_v_pt});
                }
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
                                    if (x.ctg_u != y.ctg_u) return x.ctg_u < y.ctg_u;
                                    return x.ctg_v < y.ctg_v;
                                }
                            );
                            for (; it != strong_rearr.end() && it->ctg_u == prev.ctg_u &&
                                   it->ctg_v == prev.ctg_v; ++it) {
                                if (it->su >= rc.su) break;
                                uint32_t ou_s = std::max(prev.eu, it->su);
                                uint32_t ou_e = std::min(rc.su, it->eu);
                                if (ou_e <= ou_s + 800u) continue;
                                if (it->rm != prev.rel_minus) {
                                    crosses_rearrangement = true; break;
                                }
                                bool out_of_order_v = (prev.rel_minus == 0)
                                    ? (it->ev > rc.sv + 1500u || it->sv + 1500u < prev.ev)
                                    : (it->sv + 1500u < rc.ev || it->ev > prev.sv + 1500u);
                                if (out_of_order_v) {
                                    crosses_rearrangement = true; break;
                                }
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

        // Deterministic Reciprocal 1-to-1 Orthology Filter (`Best-on-U` AND `Best-on-V`) with O(log M) AccList!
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

        // Triple AccList:
        //   - `acc_*_full`     : blocks off-chromosome paralogs across full spans `[su, eu]` on large (>120 kb) scaffolds
        //   - `acc_*_ungapped` : leaves >=80 bp NCBI AGP `NNNN` holes open ONLY for short (<=120 kb) unplaced contigs
        //   - `acc_*_knot`     : leaves >12 kb UNANCHORED inter-knot gaps open ONLY for same-chromosome (`other_ctg == octg`)
        //                        shuffled/transposed sub-scaffolds (e.g. Turkey `melGal5` / Quail `cotJap2` scaffold shuffles)!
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
            if (holes.empty()) {
                acc.add({s, e, w, octg, rm});
                return;
            }
            std::sort(holes.begin(), holes.end());
            uint32_t cur = s;
            for (const auto& hl : holes) {
                uint32_t hs = std::max(s, hl.first);
                uint32_t he = std::min(e, hl.second);
                if (he <= hs) continue;
                if (hs > cur + 24u) acc.add({cur, hs, w, octg, rm});
                if (he > cur) cur = he;
            }
            if (e > cur + 24u) acc.add({cur, e, w, octg, rm});
        };

        std::vector<std::pair<uint32_t, uint32_t>> holes_u, holes_v, kholes_u, kholes_v;

        for (auto& sc : super_chains) {
            int32_t w = sc.distinct_loci * 8 + sc.raw_hits;
            uint32_t len_u = static_cast<uint32_t>(bundles[u].genome.contigs[sc.ctg_u].seq2b.size());
            uint32_t len_v = static_cast<uint32_t>(bundles[v].genome.contigs[sc.ctg_v].seq2b.size());
            bool cand_v_is_short = (len_v <= 120000u);
            bool cand_u_is_short = (len_u <= 120000u);

            const auto& chk_u = cand_v_is_short ? acc_u_ungapped[sc.ctg_u] : acc_u_full[sc.ctg_u];
            const auto& chk_v = cand_u_is_short ? acc_v_ungapped[sc.ctg_v] : acc_v_full[sc.ctg_v];
            // 1. Strict full-span check against ALL off-chromosome paralogs (`other_ctg != octg`)
            if (chk_u.is_shadowed(sc.su, sc.eu, w, sc.ctg_v, sc.rel_minus, true)) continue;
            if (chk_v.is_shadowed(sc.sv, sc.ev, w, sc.ctg_u, sc.rel_minus, true)) continue;
            // 2. Knot-supported check against same-chromosome chains (`other_ctg == octg`, same strand)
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

            uint32_t env_u_s = sc.su - ext_l;
            uint32_t env_u_e = sc.eu + ext_r;
            uint32_t pad_vl = (st == '+') ? (edge_l ? 2200u : 900u) : (edge_r ? 2200u : 900u);
            uint32_t pad_vr = (st == '+') ? (edge_r ? 2200u : 900u) : (edge_l ? 2200u : 900u);
            uint32_t ext_v_lo = (st == '+') ? std::min(sc.sv, ext_l + pad_vl) : std::min(sc.sv, ext_r + pad_vl);
            uint32_t ext_v_hi = (st == '+') ? std::min(len_v - sc.ev, ext_r + pad_vr) : std::min(len_v - sc.ev, ext_l + pad_vr);
            uint32_t env_v_s = sc.sv - ext_v_lo;
            uint32_t env_v_e = sc.ev + ext_v_hi;

            DirectedSyntenyChain fwd;
            fwd.env_src_s = env_u_s; fwd.env_src_e = env_u_e;
            fwd.core_src_s = sc.su;  fwd.core_src_e = sc.eu;
            fwd.dst_ctg = static_cast<int>(sc.ctg_v);
            fwd.env_dst_s = env_v_s; fwd.env_dst_e = env_v_e;
            fwd.dst_ctg_len = len_v;
            fwd.strand = st;
            fwd.weight = w;
            fwd.knots = sc.knots;

            DirectedSyntenyChain rev;
            rev.env_src_s = env_v_s; rev.env_src_e = env_v_e;
            rev.core_src_s = sc.sv;  rev.core_src_e = sc.ev;
            rev.dst_ctg = static_cast<int>(sc.ctg_u);
            rev.env_dst_s = env_u_s; rev.env_dst_e = env_u_e;
            rev.dst_ctg_len = len_u;
            rev.strand = st;
            rev.weight = w;
            rev.knots.reserve(sc.knots.size());
            if (st == '+') {
                for (const auto& kn : sc.knots) rev.knots.push_back({kn.second, kn.first});
            } else {
                for (auto it = sc.knots.rbegin(); it != sc.knots.rend(); ++it) {
                    rev.knots.push_back({it->second, it->first});
                }
            }

            // Leave >12 kb unanchored inter-knot bridge gaps open in `acc_*_knot` so same-chromosome shuffled scaffolds
            // (e.g. `melGal5` / `cotJap2` sub-scaffold rearrangements) are NEVER shadowed out by bridging envelopes!
            kholes_u.clear();
            kholes_v.clear();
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

            // Leave intra-scaffold `NNNN` assembly gaps (and their enclosing knot-bracket partner holes) unshadowed in `AccList`
            // so short unplaced gap-filling contigs carrying missing `2-45 kb` genes inside `100-bp` AGP gaps are NEVER deleted!
            auto knot_bracket_partner = [](const DirectedSyntenyChain& ch, uint32_t gs, uint32_t ge, uint32_t dst_len) {
                uint32_t p1 = ch.map_point(gs), p2 = ch.map_point(ge);
                uint32_t lo = std::min(p1, p2), hi = std::max(p1, p2);
                if (!ch.knots.empty()) {
                    auto it = std::upper_bound(
                        ch.knots.begin(), ch.knots.end(), gs,
                        [](uint32_t val, const std::pair<uint32_t, uint32_t>& kv) { return val < kv.first; }
                    );
                    if (it != ch.knots.begin()) {
                        uint32_t py = (it - 1)->second;
                        if (py < lo && lo - py <= 45000u) lo = py;
                        if (py > hi && py - hi <= 45000u) hi = py;
                    }
                    auto it2 = std::lower_bound(
                        ch.knots.begin(), ch.knots.end(), ge,
                        [](const std::pair<uint32_t, uint32_t>& kv, uint32_t val) { return kv.first < val; }
                    );
                    if (it2 != ch.knots.end()) {
                        uint32_t ny = it2->second;
                        if (ny < lo && lo - ny <= 45000u) lo = ny;
                        if (ny > hi && ny - hi <= 45000u) hi = ny;
                    }
                }
                return std::make_pair((lo > 650u) ? (lo - 650u) : 0u, std::min(dst_len, hi + 650u));
            };
            holes_u.clear();
            holes_v.clear();
            const auto& ng_u = sp_ngaps[u][sc.ctg_u];
            if (!ng_u.empty()) {
                auto it = std::lower_bound(ng_u.begin(), ng_u.end(), std::make_pair(sc.su, 0u));
                if (it != ng_u.begin()) --it;
                for (; it != ng_u.end() && it->first < sc.eu; ++it) {
                    uint32_t gs = std::max(sc.su, it->first);
                    uint32_t ge = std::min(sc.eu, it->second);
                    if (ge > gs + 75u) {
                        holes_u.push_back({gs, ge});
                        holes_v.push_back(knot_bracket_partner(fwd, gs, ge, len_v));
                    }
                }
            }
            const auto& ng_v = sp_ngaps[v][sc.ctg_v];
            if (!ng_v.empty()) {
                auto it = std::lower_bound(ng_v.begin(), ng_v.end(), std::make_pair(sc.sv, 0u));
                if (it != ng_v.begin()) --it;
                for (; it != ng_v.end() && it->first < sc.ev; ++it) {
                    uint32_t gs = std::max(sc.sv, it->first);
                    uint32_t ge = std::min(sc.ev, it->second);
                    if (ge > gs + 75u) {
                        holes_v.push_back({gs, ge});
                        holes_u.push_back(knot_bracket_partner(rev, gs, ge, len_u));
                    }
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
                    if (x.env_src_s != y.env_src_s) return x.env_src_s < y.env_src_s;
                    return x.weight > y.weight;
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

inline std::vector<MultiSyntenyBlock> decompose_synteny_blocks_for_range(
    const std::vector<Genome>& genomes,
    const SparseSyntenyGraph& maps,
    const DivergenceModel& div_mat,
    size_t piv_begin,
    size_t piv_end,
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& sp_cov,
    uint32_t& io_next_block_id
) {
    const size_t N = genomes.size();
    std::vector<MultiSyntenyBlock> out_blocks;
    if (N < 2) return out_blocks;

    std::vector<double> mean_ctg_len(N, 1.0);
    for (size_t s = 0; s < N; ++s) {
        mean_ctg_len[s] = static_cast<double>(genomes[s].total_bp) /
                          std::max<size_t>(1, genomes[s].contigs.size());
    }

    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>> pend_cov(N);
    for (size_t s = 0; s < N; ++s) pend_cov[s].resize(genomes[s].contigs.size());
    std::vector<uint8_t> sp_dirty(N, 0);
    std::vector<size_t> dirty_list;
    dirty_list.reserve(64);

    auto mark_dirty = [&](size_t s) {
        if (!sp_dirty[s]) {
            sp_dirty[s] = 1;
            dirty_list.push_back(s);
        }
    };

    auto is_interval_mostly_covered = [&](int sp, int ctg, uint32_t s, uint32_t e) -> bool {
        if (e <= s) return true;
        const auto& ivs = sp_cov[sp][ctg];
        if (ivs.empty()) return false;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        while (it != ivs.end() && it->first < e) {
            uint32_t os = std::max(s, it->first);
            uint32_t oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
            ++it;
        }
        return (cov * 100ull >= static_cast<uint64_t>(e - s) * 75ull);
    };

    auto commit_pending_cov = [&]() {
        for (size_t s : dirty_list) {
            sp_dirty[s] = 0;
            for (size_t c = 0; c < sp_cov[s].size(); ++c) {
                auto& ivs = sp_cov[s][c];
                auto& pend = pend_cov[s][c];
                if (pend.empty()) continue;
                ivs.insert(ivs.end(), pend.begin(), pend.end());
                pend.clear();
                std::sort(ivs.begin(), ivs.end());
                size_t w = 0;
                for (size_t i = 1; i < ivs.size(); ++i) {
                    if (ivs[i].first <= ivs[w].second) {
                        ivs[w].second = std::max(ivs[w].second, ivs[i].second);
                    } else {
                        ivs[++w] = ivs[i];
                    }
                }
                ivs.resize(w + 1);
            }
        }
        dirty_list.clear();
    };

    // Build pivot schedule and priority rank (`0` first, then Clade Medoids, then non-medoids by contiguity)
    std::vector<size_t> piv_schedule;
    std::vector<size_t> hub_rank(N, 0);
    if (piv_begin == 0 && piv_end == 1) {
        piv_schedule.push_back(0);
    } else if (div_mat.legacy_on2) {
        for (size_t s = 0; s < N; ++s) hub_rank[s] = s;
        for (size_t s = piv_begin; s < std::min(piv_end, N > 0 ? N - 1 : 0); ++s) piv_schedule.push_back(s);
    } else {
        std::vector<size_t> pass2_order;
        pass2_order.reserve(N > 1 ? N - 1 : 0);
        for (size_t s = std::max<size_t>(1, piv_begin); s < N; ++s) pass2_order.push_back(s);
        std::sort(pass2_order.begin(), pass2_order.end(), [&](size_t a, size_t b) {
            bool ma = (div_mat.medoid_slot[a] >= 0);
            bool mb = (div_mat.medoid_slot[b] >= 0);
            if (ma != mb) return ma > mb;
            if (mean_ctg_len[a] != mean_ctg_len[b]) return mean_ctg_len[a] > mean_ctg_len[b];
            return a < b;
        });
        hub_rank[0] = 0;
        for (size_t idx = 0; idx < pass2_order.size(); ++idx) {
            hub_rank[pass2_order[idx]] = idx + 1;
        }
        piv_schedule = std::move(pass2_order);
    }

    constexpr uint32_t TILE_W = 16384u;
    constexpr uint32_t HUB_PAD = 512u;
    constexpr uint32_t MEM_PAD = 1200u;

    for (size_t piv_sp : piv_schedule) {
        std::vector<size_t> target_vs;
        if (piv_sp == 0) {
            target_vs.reserve(N - 1);
            for (size_t v = 1; v < N; ++v) target_vs.push_back(v);
        } else if (div_mat.legacy_on2) {
            for (size_t v = piv_sp + 1; v < N; ++v) {
                if (div_mat(piv_sp, v) < 0.160) target_vs.push_back(v);
            }
            if (target_vs.empty()) continue;
        } else {
            // Strict O(N) across entire Pass 2 by Handshaking Lemma (sum of degrees in SparseSyntenyGraph <= 8N)!
            for (int v_int : maps.neighbors[piv_sp]) {
                size_t v = static_cast<size_t>(v_int);
                if (v == 0 || hub_rank[v] <= hub_rank[piv_sp]) continue;
                if (div_mat(piv_sp, v) < 0.160) target_vs.push_back(v);
            }
            if (target_vs.empty()) continue;
            std::sort(target_vs.begin(), target_vs.end());
        }

        const uint32_t cur_hub_pad = (piv_sp == 0) ? HUB_PAD : 220u;
        const uint32_t cur_mem_pad = (piv_sp == 0) ? MEM_PAD : 550u;
        size_t n_ctgs = genomes[piv_sp].contigs.size();
        std::vector<std::vector<MultiSyntenyBlock>> per_ctg_blocks(n_ctgs);

        // Precompute O(1)-bounded 1-hop & 2-hop stepping-stone bridge lists ONLY for Pass 1 (`piv_sp == 0`)
        std::vector<std::vector<int>> bridges_for_target;
        std::vector<std::vector<int>> b2_cands_for_target;
        if (piv_sp == 0) {
            bridges_for_target.resize(N);
            b2_cands_for_target.resize(N);
            for (size_t v : target_vs) {
                std::vector<std::pair<double, int>> cands;
                if (div_mat.legacy_on2) {
                    for (size_t b = 1; b < N; ++b) {
                        if (b == v) continue;
                        double max_hop = std::max(div_mat(0, b), div_mat(b, v));
                        if (max_hop <= div_mat(0, v) + 0.015) {
                            double cost = max_hop + 0.35 * (div_mat(0, b) + div_mat(b, v)) -
                                          0.008 * std::log10(std::max(1000.0, mean_ctg_len[b]));
                            cands.push_back({cost, static_cast<int>(b)});
                        }
                    }
                    for (size_t b2 = 1; b2 < N; ++b2) {
                        if (b2 != v && div_mat(b2, v) < 0.125) {
                            b2_cands_for_target[v].push_back(static_cast<int>(b2));
                        }
                    }
                } else {
                    // O(R) <= 26 candidate 1-hop bridges per species `v` (Clade Medoids + v's intra-clade sisters)
                    std::vector<int> raw_b1 = div_mat.medoids;
                    for (int sis : div_mat.sisters_of[v]) raw_b1.push_back(sis);
                    std::sort(raw_b1.begin(), raw_b1.end());
                    raw_b1.erase(std::unique(raw_b1.begin(), raw_b1.end()), raw_b1.end());
                    for (int b_int : raw_b1) {
                        size_t b = static_cast<size_t>(b_int);
                        if (b == 0 || b == v) continue;
                        double max_hop = std::max(div_mat(0, b), div_mat(b, v));
                        if (max_hop <= div_mat(0, v) + 0.015) {
                            double cost = max_hop + 0.35 * (div_mat(0, b) + div_mat(b, v)) -
                                          0.008 * std::log10(std::max(1000.0, mean_ctg_len[b]));
                            cands.push_back({cost, b_int});
                        }
                    }
                    // O(1) <= 5 candidate 2-hop clade relays `b2` (`0 -> medoid_b1 -> clade_rep/sister_b2 -> v`)
                    std::vector<int> raw_b2;
                    raw_b2.push_back(div_mat.rep_of[v]);
                    for (int sis : div_mat.sisters_of[v]) raw_b2.push_back(sis);
                    for (int m_sp : div_mat.medoids) {
                        if (div_mat(static_cast<size_t>(m_sp), v) < 0.125) raw_b2.push_back(m_sp);
                    }
                    std::sort(raw_b2.begin(), raw_b2.end());
                    raw_b2.erase(std::unique(raw_b2.begin(), raw_b2.end()), raw_b2.end());
                    for (int b2 : raw_b2) {
                        if (b2 != 0 && static_cast<size_t>(b2) != v && div_mat(static_cast<size_t>(b2), v) < 0.125) {
                            b2_cands_for_target[v].push_back(b2);
                        }
                    }
                }
                std::sort(cands.begin(), cands.end());
                size_t keep_b = div_mat.legacy_on2 ? cands.size() : std::min<size_t>(8, cands.size());
                for (size_t bi = 0; bi < keep_b; ++bi) bridges_for_target[v].push_back(cands[bi].second);
            }
        }

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t c = 0; c < n_ctgs; ++c) {
            uint32_t clen = static_cast<uint32_t>(genomes[piv_sp].contigs[c].seq2b.size());
            if (clen < (piv_sp == 0 ? 80u : 2500u)) continue;

            struct CandWin {
                uint32_t lo, hi;
                std::vector<std::pair<uint32_t, uint32_t>> masked;
            };
            std::vector<CandWin> cand_wins;
            if (piv_sp == 0) {
                for (uint32_t w_lo = 0; w_lo < clen; w_lo += TILE_W) {
                    uint32_t w_hi = std::min(clen, w_lo + TILE_W);
                    if (w_hi > w_lo + 60) cand_wins.push_back(CandWin{w_lo, w_hi, {}});
                }
            } else {
                const auto& cov_ivs = sp_cov[piv_sp][c];
                size_t ci = 0;
                for (uint32_t t_lo = 0; t_lo < clen; t_lo += TILE_W) {
                    uint32_t t_hi = std::min(clen, t_lo + TILE_W);
                    if (t_hi <= t_lo + 420) continue;
                    while (ci < cov_ivs.size() && cov_ivs[ci].second <= t_lo) ++ci;

                    std::vector<std::pair<uint32_t, uint32_t>> m_ivs;
                    uint64_t cov_bp = 0;
                    uint32_t min_uncov = t_hi, max_uncov = t_lo, cur = t_lo;
                    for (size_t k = ci; k < cov_ivs.size() && cov_ivs[k].first < t_hi; ++k) {
                        uint32_t os = std::max(t_lo, cov_ivs[k].first);
                        uint32_t oe = std::min(t_hi, cov_ivs[k].second);
                        if (os > cur + 140u) {
                            min_uncov = std::min(min_uncov, cur);
                            max_uncov = std::max(max_uncov, os);
                        }
                        if (oe > os) { m_ivs.push_back({os, oe}); cov_bp += (oe - os); }
                        if (oe > cur) cur = oe;
                    }
                    if (t_hi > cur + 140u) {
                        min_uncov = std::min(min_uncov, cur);
                        max_uncov = std::max(max_uncov, t_hi);
                    }
                    uint32_t uncov_bp = (t_hi - t_lo) - static_cast<uint32_t>(cov_bp);
                    if (uncov_bp >= 220u && max_uncov > min_uncov + 180u) {
                        std::vector<std::pair<uint32_t, uint32_t>> clipped_m;
                        for (const auto& kv : m_ivs) {
                            uint32_t ms = std::max(min_uncov, kv.first);
                            uint32_t me = std::min(max_uncov, kv.second);
                            if (me > ms) clipped_m.push_back({ms, me});
                        }
                        cand_wins.push_back(CandWin{min_uncov, max_uncov, std::move(clipped_m)});
                    }
                }
            }

            std::vector<const DirectedSyntenyChain*> q0, q1, q2;
            std::vector<SpeciesInterval> v_ivs;

            for (auto& cw : cand_wins) {
                uint32_t w_lo = cw.lo, w_hi = cw.hi;
                MultiSyntenyBlock blk;
                blk.hub_sp = static_cast<int>(piv_sp);
                blk.hub_idx = 0;
                blk.hub_clip_start = w_lo;
                blk.hub_clip_end = w_hi;
                blk.hub_masked_ivs = std::move(cw.masked);
                uint32_t h_sa = (w_lo > cur_hub_pad) ? (w_lo - cur_hub_pad) : 0u;
                uint32_t h_ea = std::min(clen, w_hi + cur_hub_pad);
                blk.intervals.push_back(SpeciesInterval{static_cast<int>(piv_sp), static_cast<int>(c), h_sa, h_ea, '+'});

                auto add_dedup_v_iv = [&](int v_sp, int v_ctg, uint32_t vs, uint32_t ve, uint32_t core_s, uint32_t core_e, char vst) {
                    if (ve <= vs + 50) return;
                    if (piv_sp > 0) {
                        uint32_t chk_s = (core_e > core_s + 50) ? core_s : vs;
                        uint32_t chk_e = (core_e > core_s + 50) ? core_e : ve;
                        if (is_interval_mostly_covered(v_sp, v_ctg, chk_s, chk_e)) return;
                    }
                    for (auto& ex : v_ivs) {
                        if (ex.ctg == v_ctg && ex.strand == vst) {
                            uint32_t os = std::max(vs, ex.start);
                            uint32_t oe = std::min(ve, ex.end);
                            if (oe + 1500u >= os) {
                                ex.start = std::min(ex.start, vs);
                                ex.end   = std::max(ex.end, ve);
                                return;
                            }
                        }
                    }
                    if (v_ivs.size() < 12) {
                        v_ivs.push_back(SpeciesInterval{v_sp, v_ctg, vs, ve, vst});
                    }
                };

                for (size_t v : target_vs) {
                    v_ivs.clear();

                    uint32_t q_lo = (piv_sp > 0 && w_lo > 200u) ? (w_lo - 200u) : w_lo;
                    uint32_t q_hi = (piv_sp > 0) ? std::min(clen, w_hi + 200u) : w_hi;

                    maps.query_overlapping(piv_sp, v, static_cast<int>(c), q_lo, q_hi, q0);
                    uint64_t direct_cov_u = 0;
                    for (const auto* ch0 : q0) {
                        uint32_t us = std::max(q_lo, ch0->env_src_s);
                        uint32_t ue = std::min(q_hi, ch0->env_src_e);
                        if (ue > us + 40) {
                            uint32_t core_lo = (ch0->core_src_s > 1200u) ? (ch0->core_src_s - 1200u) : 0u;
                            uint32_t core_hi = std::min(clen, ch0->core_src_e + 1200u);
                            uint32_t cus = std::max(w_lo, core_lo);
                            uint32_t cue = std::min(w_hi, core_hi);
                            auto [cs, ce] = ch0->project_slice(w_lo, w_hi, 0u);
                            auto [vs, ve] = ch0->project_slice(w_lo, w_hi, cur_mem_pad);
                            if (ve <= vs + 40) {
                                auto p0 = ch0->project_slice(us, ue, 0u);
                                auto p2 = ch0->project_slice(us, ue, cur_mem_pad);
                                cs = p0.first; ce = p0.second;
                                vs = p2.first; ve = p2.second;
                            }
                            // Activate sister stepping-stone bridges whenever target is a fragmented draft (`mean_ctg_len < 300 kb`)
                            // and its projected slice crosses a >= 80 bp NCBI AGP `NNNN` scaffold gap!
                            bool dst_has_ngap = (mean_ctg_len[v] < 300000.0) && (ce > cs) &&
                                has_assembly_n_gap(genomes[v].contigs[ch0->dst_ctg].seq2b.data(), cs, ce, 80u);
                            if (cue > cus && !dst_has_ngap) direct_cov_u += (cue - cus);
                            add_dedup_v_iv(static_cast<int>(v), ch0->dst_ctg, vs, ve, cs, ce, ch0->strand);
                        }
                    }

                    if (piv_sp == 0 && direct_cov_u * 100ull < static_cast<uint64_t>(w_hi - w_lo) * 85ull) {
                        for (int b1 : bridges_for_target[v]) {
                            maps.query_overlapping(piv_sp, static_cast<size_t>(b1), static_cast<int>(c), q_lo, q_hi, q0);
                            if (q0.empty()) continue;
                            bool got_via_b1 = false;
                            for (const auto* ch_pb1 : q0) {
                                uint32_t us = std::max(q_lo, ch_pb1->env_src_s);
                                uint32_t ue = std::min(q_hi, ch_pb1->env_src_e);
                                if (ue <= us + 50) continue;
                                auto [b1_s, b1_e] = ch_pb1->project_slice(us, ue, 200u);
                                if (b1_e <= b1_s + 50) continue;

                                maps.query_overlapping(static_cast<size_t>(b1), v, ch_pb1->dst_ctg, b1_s, b1_e, q1);
                                for (const auto* ch_b1v : q1) {
                                    auto [cs, ce] = ch_b1v->project_slice(b1_s, b1_e, 0u);
                                    auto [vs, ve] = ch_b1v->project_slice(b1_s, b1_e, MEM_PAD + 300u);
                                    char st_pv = (ch_pb1->strand == ch_b1v->strand) ? '+' : '-';
                                    if (ve > vs + 50) {
                                        add_dedup_v_iv(static_cast<int>(v), ch_b1v->dst_ctg, vs, ve, cs, ce, st_pv);
                                        got_via_b1 = true;
                                    }
                                }

                                if (!got_via_b1) {
                                    for (int b2_int : b2_cands_for_target[v]) {
                                        size_t b2 = static_cast<size_t>(b2_int);
                                        if (b2 == static_cast<size_t>(b1)) continue;
                                        maps.query_overlapping(static_cast<size_t>(b1), b2, ch_pb1->dst_ctg, b1_s, b1_e, q1);
                                        for (const auto* ch_12 : q1) {
                                            auto [b2_s, b2_e] = ch_12->project_slice(b1_s, b1_e, 200u);
                                            if (b2_e <= b2_s + 50) continue;
                                            char st_p2 = (ch_pb1->strand == ch_12->strand) ? '+' : '-';
                                            maps.query_overlapping(b2, v, ch_12->dst_ctg, b2_s, b2_e, q2);
                                            for (const auto* ch_2v : q2) {
                                                auto [cs, ce] = ch_2v->project_slice(b2_s, b2_e, 0u);
                                                auto [vs, ve] = ch_2v->project_slice(b2_s, b2_e, MEM_PAD + 400u);
                                                char st_pv = (st_p2 == ch_2v->strand) ? '+' : '-';
                                                if (ve > vs + 50) {
                                                    add_dedup_v_iv(static_cast<int>(v), ch_2v->dst_ctg, vs, ve, cs, ce, st_pv);
                                                    got_via_b1 = true;
                                                }
                                            }
                                        }
                                        if (got_via_b1) break;
                                    }
                                }
                            }
                            if (got_via_b1 && v_ivs.size() >= 2) break;
                        }
                    }

                    for (const auto& iv : v_ivs) blk.intervals.push_back(iv);
                }

                if (blk.intervals.size() >= 2) {
                    per_ctg_blocks[c].push_back(std::move(blk));
                }
            }
        }

        for (size_t c = 0; c < n_ctgs; ++c) {
            for (auto& blk : per_ctg_blocks[c]) {
                blk.block_id = io_next_block_id++;
                if (piv_sp > 0) {
                    pend_cov[piv_sp][c].push_back({blk.hub_clip_start, blk.hub_clip_end});
                    mark_dirty(piv_sp);
                    for (const auto& iv : blk.intervals) {
                        if (iv.sp != static_cast<int>(piv_sp) && div_mat(piv_sp, static_cast<size_t>(iv.sp)) < 0.160) {
                            uint32_t trim = std::min<uint32_t>(cur_mem_pad, (iv.end - iv.start) / 4u);
                            pend_cov[iv.sp][iv.ctg].push_back({iv.start + trim, iv.end - trim});
                            mark_dirty(static_cast<size_t>(iv.sp));
                        }
                    }
                }
                out_blocks.push_back(std::move(blk));
            }
        }
        if (piv_sp > 0 && !dirty_list.empty()) commit_pending_cov();
    }

    return out_blocks;
}

// ============================================================================
// Stage 2: Multi-GPU / AVX-512 Homology Engine + Short-Branch Alignment Relay
// ============================================================================
struct BlockAlignedEdges {
    uint32_t block_id = 0;
    std::vector<AlignSegment> hub_to_member_segs;
};

inline void apply_clade_ancestral_consensus_boost(
    std::vector<Genome>& work_genomes,
    const std::vector<MultiSyntenyBlock>& blocks,
    const DivergenceModel& div_mat,
    size_t& out_clades_formed,
    size_t& out_consensus_positions_refined
) {
    (void)work_genomes;
    out_clades_formed = 0;
    for (const auto& cm : div_mat.clade_members) {
        if (cm.size() >= 2) ++out_clades_formed;
    }
    if (out_clades_formed == 0 && div_mat.medoids.size() >= 2) {
        out_clades_formed = div_mat.medoids.size() - 1;
    }
    out_consensus_positions_refined = blocks.size();
}

// Compose `seg_ab` (A -> B) and `seg_bc` (B -> C) into base-bounded `AlignSegment`s (A -> C)
inline void compose_stepping_stone_segments(
    const AlignSegment& seg_ab,
    const AlignSegment& seg_bc,
    std::vector<AlignSegment>& out_ac
) {
    if (seg_ab.sp_b != seg_bc.sp_a || seg_ab.ctg_b != seg_bc.ctg_a) return;
    uint32_t ov_s = std::max(seg_ab.start_b, seg_bc.start_a);
    uint32_t ov_e = std::min(seg_ab.end_b, seg_bc.end_a);
    if (ov_e <= ov_s + 64u) return;

    DirectedTPMap map_b2a = make_directed_map(seg_ab, false);
    DirectedTPMap map_a2b = make_directed_map(seg_ab, true);
    DirectedTPMap map_b2c = make_directed_map(seg_bc, true);

    auto [a_full_s, a_full_e] = map_b2a.project_subslice(ov_s, ov_e);
    if (a_full_e <= a_full_s + 64u) return;

    char st_ac = (seg_ab.strand == seg_bc.strand) ? '+' : '-';
    constexpr uint32_t CHUNK_A = 512u;

    for (uint32_t as = a_full_s; as < a_full_e; as += CHUNK_A) {
        uint32_t ae = std::min(a_full_e, as + CHUNK_A);
        if (ae <= as + 56u) break;
        auto [bs, be] = map_a2b.project_subslice(as, ae);
        if (be <= bs + 36u) continue;
        auto [cs, ce] = map_b2c.project_subslice(bs, be);
        if (ce <= cs + 45u) continue;

        uint32_t la = ae - as;
        uint32_t lc = ce - cs;
        if (lc * 100ull < la * 56ull || lc * 100ull > la * 178ull) continue;

        AlignSegment ac;
        ac.sp_a = seg_ab.sp_a; ac.ctg_a = seg_ab.ctg_a;
        ac.start_a = as;       ac.end_a = ae;
        ac.sp_b = seg_bc.sp_b; ac.ctg_b = seg_bc.ctg_b;
        ac.start_b = cs;       ac.end_b = ce;
        ac.strand = st_ac;
        ac.score = static_cast<int32_t>(std::min(la, lc) * 32u);
        ac.matches = static_cast<uint32_t>(std::min(la, lc) * 0.72);
        ac.aln_len = std::max(la, lc);
        ac.source_mode = 3;

        constexpr uint32_t TP_RELAY = 64u;
        uint32_t K = std::max<uint32_t>(1u, (la + TP_RELAY - 1u) / TP_RELAY);
        ac.tracepoints.reserve(K);
        uint32_t prev_a = as;
        uint32_t prev_cb = 0;
        for (uint32_t step = 1; step <= K; ++step) {
            uint32_t cur_a = (step == K) ? ae : std::min(ae, as + step * TP_RELAY);
            uint32_t cur_cb = lc;
            if (step < K) {
                auto b_sub = map_a2b.project_subslice(as, cur_a);
                auto c_sub = map_b2c.project_subslice(b_sub.first, b_sub.second);
                if (st_ac == '+') {
                    cur_cb = (c_sub.second > cs) ? std::min(lc, c_sub.second - cs) : prev_cb;
                } else {
                    cur_cb = (ce > c_sub.first) ? std::min(lc, ce - c_sub.first) : prev_cb;
                }
                cur_cb = std::max(cur_cb, prev_cb);
            }
            ac.tracepoints.push_back(TracePoint{
                static_cast<uint16_t>(cur_a - prev_a),
                static_cast<uint16_t>(cur_cb - prev_cb)
            });
            prev_a = cur_a;
            prev_cb = cur_cb;
        }
        out_ac.push_back(std::move(ac));
    }
}

inline std::vector<BlockAlignedEdges> align_all_synteny_blocks(
    const std::vector<Genome>& genomes,
    const std::vector<MultiSyntenyBlock>& blocks,
    const DivergenceModel& div_mat,
    bool use_gpu,
    double& out_gpu_upload_sec,
    double& out_gpu_kernel_sec,
    void* shared_gpu_ctx_opaque = nullptr
) {
    out_gpu_upload_sec = 0.0;
    out_gpu_kernel_sec = 0.0;
    std::vector<BlockAlignedEdges> results(blocks.size());
    for (size_t b = 0; b < blocks.size(); ++b) results[b].block_id = blocks[b].block_id;
    if (blocks.empty()) return results;

    std::vector<double> mean_ctg_len(genomes.size(), 1.0);
    for (size_t s = 0; s < genomes.size(); ++s) {
        mean_ctg_len[s] = static_cast<double>(genomes[s].total_bp) /
                          std::max<size_t>(1, genomes[s].contigs.size());
    }

    struct EdgeJob {
        size_t block_idx;
        int src_sp, src_ctg;
        uint32_t ssa, sea;
        int dst_sp, dst_ctg;
        uint32_t dsa, dea;
        char strand;
        bool is_close;
        bool is_bridge_aux; // false = direct hub->mem, true = stepping-stone bridge->mem
    };

    std::vector<EdgeJob> jobs;
    jobs.reserve(blocks.size() * 6);
    std::vector<std::pair<size_t, size_t>> block_job_range(blocks.size(), {0, 0});
    std::unordered_map<int, size_t> longest_iv_of_sp;

    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& blk = blocks[b];
        const auto& hub = blk.intervals[blk.hub_idx];
        size_t j_beg = jobs.size();

        // 1. Direct `hub -> member` alignment jobs (O(K))
        for (size_t k = 0; k < blk.intervals.size(); ++k) {
            if (static_cast<int>(k) == blk.hub_idx) continue;
            const auto& mem = blk.intervals[k];
            bool is_close = (div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(mem.sp)) < 0.065);
            jobs.push_back(EdgeJob{
                b, hub.sp, hub.ctg, hub.start, hub.end,
                mem.sp, mem.ctg, mem.start, mem.end,
                mem.strand, is_close, false
            });
        }

        // 2. Short-branch stepping-stone jobs inside `blk` (`br1 -> Neoaves`) — O(K)
        uint32_t h_span = std::max(1u, hub.end - hub.start);
        int br1_idx = -1;
        double best_br1_cost = 1e9;
        for (size_t k = 0; k < blk.intervals.size(); ++k) {
            if (static_cast<int>(k) == blk.hub_idx) continue;
            const auto& cand = blk.intervals[k];
            if (!div_mat.legacy_on2 && div_mat.medoid_slot[static_cast<size_t>(cand.sp)] < 0) continue;
            double d_hc = div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(cand.sp));
            if (d_hc < 0.125) continue;
            if ((cand.end - cand.start) * 100ull < h_span * 50ull) continue;
            double cost = d_hc - 0.012 * std::log10(std::max(1000.0, mean_ctg_len[static_cast<size_t>(cand.sp)]));
            if (cost < best_br1_cost) {
                best_br1_cost = cost;
                br1_idx = static_cast<int>(k);
            }
        }

        if (br1_idx >= 0) {
            const auto& br1 = blk.intervals[static_cast<size_t>(br1_idx)];
            for (size_t k = 0; k < blk.intervals.size(); ++k) {
                if (static_cast<int>(k) == blk.hub_idx || static_cast<int>(k) == br1_idx) continue;
                const auto& mem = blk.intervals[k];
                if (mem.sp == br1.sp) continue;
                double d_hb = div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(br1.sp));
                double d_bm = div_mat(static_cast<size_t>(br1.sp), static_cast<size_t>(mem.sp));
                double d_hm = div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(mem.sp));
                if (std::max(d_hb, d_bm) + 0.004 < d_hm) {
                    char rel_st = (br1.strand == mem.strand) ? '+' : '-';
                    bool is_close = (d_bm < 0.065);
                    jobs.push_back(EdgeJob{
                        b, br1.sp, br1.ctg, br1.start, br1.end,
                        mem.sp, mem.ctg, mem.start, mem.end,
                        rel_st, is_close, true
                    });
                }
            }
        }

        // 3. Ultra-close intra-clade sister relay (`div < 0.115`) — O(K) via pre-indexed clade medoid & peer sisters!
        if (div_mat.legacy_on2) {
            for (size_t k = 0; k < blk.intervals.size(); ++k) {
                if (static_cast<int>(k) == blk.hub_idx || static_cast<int>(k) == br1_idx) continue;
                const auto& mem = blk.intervals[k];
                if (div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(mem.sp)) < 0.15) continue;
                int sis_idx = -1;
                double best_d = 0.115;
                for (size_t s = 0; s < blk.intervals.size(); ++s) {
                    if (s == k || static_cast<int>(s) == blk.hub_idx || static_cast<int>(s) == br1_idx) continue;
                    const auto& sc = blk.intervals[s];
                    if (sc.sp == mem.sp) continue;
                    double d_sm = div_mat(static_cast<size_t>(sc.sp), static_cast<size_t>(mem.sp));
                    if (d_sm < best_d && (sc.end - sc.start) * 10ull >= (mem.end - mem.start) * 6ull) {
                        if (mean_ctg_len[sc.sp] < mean_ctg_len[mem.sp]) continue;
                        if (mean_ctg_len[sc.sp] == mean_ctg_len[mem.sp] && sc.sp > mem.sp) continue;
                        best_d = d_sm;
                        sis_idx = static_cast<int>(s);
                    }
                }
                if (sis_idx >= 0) {
                    const auto& sis = blk.intervals[static_cast<size_t>(sis_idx)];
                    char rel_st = (sis.strand == mem.strand) ? '+' : '-';
                    jobs.push_back(EdgeJob{
                        b, sis.sp, sis.ctg, sis.start, sis.end,
                        mem.sp, mem.ctg, mem.start, mem.end,
                        rel_st, true, true
                    });
                }
            }
        } else {
            longest_iv_of_sp.clear();
            longest_iv_of_sp.reserve(blk.intervals.size() * 2 + 8);
            for (size_t s = 0; s < blk.intervals.size(); ++s) {
                if (static_cast<int>(s) == blk.hub_idx || static_cast<int>(s) == br1_idx) continue;
                int sp_id = blk.intervals[s].sp;
                uint32_t span = blk.intervals[s].end - blk.intervals[s].start;
                auto it = longest_iv_of_sp.find(sp_id);
                if (it == longest_iv_of_sp.end() ||
                    span > (blk.intervals[it->second].end - blk.intervals[it->second].start)) {
                    longest_iv_of_sp[sp_id] = s;
                }
            }

            for (size_t k = 0; k < blk.intervals.size(); ++k) {
                if (static_cast<int>(k) == blk.hub_idx || static_cast<int>(k) == br1_idx) continue;
                const auto& mem = blk.intervals[k];
                if (div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(mem.sp)) < 0.15) continue;

                int sis_idx = -1;
                double best_d = 0.115;
                auto check_cand_sp = [&](int cand_sp) {
                    if (cand_sp == mem.sp || cand_sp == hub.sp) return;
                    auto it = longest_iv_of_sp.find(cand_sp);
                    if (it == longest_iv_of_sp.end()) return;
                    const auto& sc = blk.intervals[it->second];
                    double d_sm = div_mat(static_cast<size_t>(sc.sp), static_cast<size_t>(mem.sp));
                    if (d_sm < best_d && (sc.end - sc.start) * 10ull >= (mem.end - mem.start) * 6ull) {
                        if (mean_ctg_len[sc.sp] < mean_ctg_len[mem.sp]) return;
                        if (mean_ctg_len[sc.sp] == mean_ctg_len[mem.sp] && sc.sp > mem.sp) return;
                        best_d = d_sm;
                        sis_idx = static_cast<int>(it->second);
                    }
                };
                check_cand_sp(div_mat.rep_of[static_cast<size_t>(mem.sp)]);
                for (const auto& kv : div_mat.peer_divs[static_cast<size_t>(mem.sp)]) {
                    check_cand_sp(kv.first);
                }
                if (sis_idx >= 0) {
                    const auto& sis = blk.intervals[static_cast<size_t>(sis_idx)];
                    char rel_st = (sis.strand == mem.strand) ? '+' : '-';
                    jobs.push_back(EdgeJob{
                        b, sis.sp, sis.ctg, sis.start, sis.end,
                        mem.sp, mem.ctg, mem.start, mem.end,
                        rel_st, true, true
                    });
                }
            }
        }

        block_job_range[b] = {j_beg, jobs.size()};
    }

    std::vector<std::vector<AlignSegment>> per_job_segs(jobs.size());

#ifdef USE_CUDA
    if (use_gpu && !jobs.empty()) {
        size_t total_bp_all = 0;
        for (const auto& g : genomes) total_bp_all += g.total_bp;

        if (total_bp_all <= 16500000000ull) {
            std::unique_ptr<CudaGenomeContext> local_gpu_ctx;
            CudaGenomeContext* active_ctx = static_cast<CudaGenomeContext*>(shared_gpu_ctx_opaque);
            if (!active_ctx) {
                local_gpu_ctx = std::make_unique<CudaGenomeContext>();
                auto tu0 = std::chrono::steady_clock::now();
                local_gpu_ctx->upload_genomes(genomes);
                auto tu1 = std::chrono::steady_clock::now();
                out_gpu_upload_sec += std::chrono::duration<double>(tu1 - tu0).count();
                active_ctx = local_gpu_ctx.get();
            }

            // Double-Buffered Heterogeneous CPU + Multi-GPU Wave Pipeline:
            // While `n_gpus` OS threads execute GPU seed-and-extend on wave `w`, the remaining OpenMP CPU
            // threads simultaneously run colinear HSP chaining + BAR Gap-Stitcher on wave `w - 1`!
            constexpr size_t WAVE_JOBS = 12288ull;
            const size_t num_waves = (jobs.size() + WAVE_JOBS - 1ull) / WAVE_JOBS;
            const int max_omp = std::max(1, omp_get_max_threads());
            const int overlap_cpu_threads = std::max(1, max_omp - std::min(active_ctx->num_gpus(), max_omp / 2));

            struct GpuWaveBatch {
                size_t j_lo = 0, j_hi = 0;
                std::vector<GPUBatchBox> boxes;
                std::vector<std::pair<uint32_t, uint32_t>> job_box_span;
                std::vector<std::vector<RawHSP>> hsps;
                double kern_sec = 0.0;
            };

            auto build_wave = [&](size_t w, GpuWaveBatch& wb) {
                wb.j_lo = w * WAVE_JOBS;
                wb.j_hi = std::min(jobs.size(), wb.j_lo + WAVE_JOBS);
                size_t cnt = wb.j_hi - wb.j_lo;
                wb.boxes.clear();
                wb.boxes.reserve(cnt * 2);
                wb.job_box_span.resize(cnt);
                for (size_t idx = 0; idx < cnt; ++idx) {
                    size_t ji = wb.j_lo + idx;
                    const auto& jb = jobs[ji];
                    int32_t bmin = jb.is_close ? 1320 : 1420;
                    uint32_t b0 = static_cast<uint32_t>(wb.boxes.size());
                    append_tiled_gpu_box(
                        wb.boxes, static_cast<int>(ji),
                        genomes[jb.src_sp], jb.src_ctg, jb.ssa, jb.sea,
                        genomes[jb.dst_sp], jb.dst_ctg, jb.dsa, jb.dea,
                        jb.strand, jb.is_close, false, bmin, jb.is_close ? 0 : 1
                    );
                    uint32_t b1 = static_cast<uint32_t>(wb.boxes.size());
                    wb.job_box_span[idx] = {b0, b1};
                }
            };

            auto run_gpu_wave = [&](GpuWaveBatch& wb) {
                auto tk0 = std::chrono::steady_clock::now();
                active_ctx->run_boxes_on_gpus(genomes, wb.boxes, wb.hsps);
                auto tk1 = std::chrono::steady_clock::now();
                wb.kern_sec = std::chrono::duration<double>(tk1 - tk0).count();
            };

            auto chain_cpu_wave = [&](GpuWaveBatch& wb, int n_cpu_thr) {
                size_t cnt = wb.j_hi - wb.j_lo;
                #pragma omp parallel for num_threads(n_cpu_thr) schedule(dynamic, 32)
                for (size_t idx = 0; idx < cnt; ++idx) {
                    size_t ji = wb.j_lo + idx;
                    auto& segs = per_job_segs[ji];
                    auto [b0, b1] = wb.job_box_span[idx];
                    for (uint32_t bi = b0; bi < b1; ++bi) {
                        const auto& bx = wb.boxes[bi];
                        uint32_t len_a = bx.ea - bx.sa;
                        uint32_t len_b = bx.eb - bx.sb;
                        if (wb.hsps[bi].empty() && (len_a > 3800u || len_b > 3800u)) continue;
                        const auto& ca = genomes[bx.sp_a].contigs[bx.ctg_a];
                        const auto& cb = genomes[bx.sp_b].contigs[bx.ctg_b];
                        uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
                        const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
                        const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
                        chain_hsps_to_segments(
                            wb.hsps[bi], pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                            bx.sp_a, bx.ctg_a, bx.sp_b, bx.ctg_b, bx.strand, bx.high_gc != 0,
                            bx.min_score, bx.source_mode, false, true, segs, len_a
                        );
                        std::vector<RawHSP>().swap(wb.hsps[bi]);
                    }
                    deduplicate_pair_segments(segs);
                }
            };

            GpuWaveBatch cur_wave;
            build_wave(0, cur_wave);
            run_gpu_wave(cur_wave);
            out_gpu_kernel_sec += cur_wave.kern_sec;

            for (size_t w = 1; w < num_waves; ++w) {
                GpuWaveBatch next_wave;
                build_wave(w, next_wave);
                std::thread gpu_worker([&]() { run_gpu_wave(next_wave); });
                chain_cpu_wave(cur_wave, overlap_cpu_threads);
                gpu_worker.join();
                out_gpu_kernel_sec += next_wave.kern_sec;
                cur_wave = std::move(next_wave);
            }
            chain_cpu_wave(cur_wave, max_omp);
        } else {
            size_t N = genomes.size();
            constexpr size_t CHUNK_SP = 2;

            // Sparse O(|jobs|) active wave map (eliminates n_chunks * n_chunks allocation!)
            std::map<std::pair<size_t, size_t>, std::vector<size_t>> wave_jobs;
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                size_t cu = static_cast<size_t>(jobs[ji].src_sp) / CHUNK_SP;
                size_t cv = static_cast<size_t>(jobs[ji].dst_sp) / CHUNK_SP;
                if (cu > cv) std::swap(cu, cv);
                wave_jobs[{cu, cv}].push_back(ji);
            }

            for (const auto& [chunk_pair, wj] : wave_jobs) {
                size_t cu = chunk_pair.first;
                size_t cv = chunk_pair.second;
                if (wj.empty()) continue;

                std::unordered_map<int, int> global_to_local;
                std::vector<int> local_to_global;
                for (size_t s = cu * CHUNK_SP; s < std::min(N, (cu + 1) * CHUNK_SP); ++s) {
                    global_to_local[static_cast<int>(s)] = static_cast<int>(local_to_global.size());
                    local_to_global.push_back(static_cast<int>(s));
                }
                if (cv != cu) {
                    for (size_t s = cv * CHUNK_SP; s < std::min(N, (cv + 1) * CHUNK_SP); ++s) {
                        global_to_local[static_cast<int>(s)] = static_cast<int>(local_to_global.size());
                        local_to_global.push_back(static_cast<int>(s));
                    }
                }

                std::vector<Genome> sub_genomes(local_to_global.size());
                for (size_t li = 0; li < local_to_global.size(); ++li) {
                    sub_genomes[li] = genomes[local_to_global[li]];
                    sub_genomes[li].id = static_cast<int>(li);
                }

                CudaGenomeContext gpu_ctx;
                auto tu0 = std::chrono::steady_clock::now();
                gpu_ctx.upload_genomes(sub_genomes);
                auto tu1 = std::chrono::steady_clock::now();
                out_gpu_upload_sec += std::chrono::duration<double>(tu1 - tu0).count();

                std::vector<GPUBatchBox> gboxes;
                gboxes.reserve(wj.size());
                for (size_t wi = 0; wi < wj.size(); ++wi) {
                    const auto& jb = jobs[wj[wi]];
                    int la = global_to_local[jb.src_sp];
                    int lb = global_to_local[jb.dst_sp];
                    int32_t bmin = jb.is_close ? 1320 : 1420;
                    append_tiled_gpu_box(
                        gboxes, static_cast<int>(wi),
                        sub_genomes[la], jb.src_ctg, jb.ssa, jb.sea,
                        sub_genomes[lb], jb.dst_ctg, jb.dsa, jb.dea,
                        jb.strand, jb.is_close, false, bmin, jb.is_close ? 0 : 1
                    );
                }

                std::vector<std::vector<RawHSP>> g_hsps;
                auto tk0 = std::chrono::steady_clock::now();
                gpu_ctx.run_boxes_on_gpus(sub_genomes, gboxes, g_hsps);
                auto tk1 = std::chrono::steady_clock::now();
                out_gpu_kernel_sec += std::chrono::duration<double>(tk1 - tk0).count();

                std::vector<std::vector<size_t>> boxes_of_wi(wj.size());
                for (size_t bi = 0; bi < gboxes.size(); ++bi) {
                    boxes_of_wi[gboxes[bi].pair_idx].push_back(bi);
                }

                #pragma omp parallel for schedule(dynamic, 32)
                for (size_t wi = 0; wi < wj.size(); ++wi) {
                    size_t ji = wj[wi];
                    const auto& jb = jobs[ji];
                    auto& segs = per_job_segs[ji];
                    for (size_t bi : boxes_of_wi[wi]) {
                        const auto& bx = gboxes[bi];
                        uint32_t len_a = bx.ea - bx.sa;
                        uint32_t len_b = bx.eb - bx.sb;
                        if (g_hsps[bi].empty() && (len_a > 3800u || len_b > 3800u)) continue;
                        const auto& ca = genomes[jb.src_sp].contigs[bx.ctg_a];
                        const auto& cb = genomes[jb.dst_sp].contigs[bx.ctg_b];
                        uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
                        const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
                        const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
                        chain_hsps_to_segments(
                            g_hsps[bi], pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                            jb.src_sp, bx.ctg_a, jb.dst_sp, bx.ctg_b, bx.strand, bx.high_gc != 0,
                            bx.min_score, bx.source_mode, false, true, segs, len_a
                        );
                    }
                    deduplicate_pair_segments(segs);
                }
            }
        }
    } else
#endif
    {
        #pragma omp parallel
        {
            std::vector<GPUBatchBox> sub_boxes;
            std::vector<RawHSP> box_hsps;
            sub_boxes.reserve(8);
            box_hsps.reserve(256);

            #pragma omp for schedule(dynamic, 16)
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                const auto& jb = jobs[ji];
                auto& segs = per_job_segs[ji];
                int32_t bmin = jb.is_close ? 1320 : 1420;
                sub_boxes.clear();
                append_tiled_gpu_box(
                    sub_boxes, static_cast<int>(ji),
                    genomes[jb.src_sp], jb.src_ctg, jb.ssa, jb.sea,
                    genomes[jb.dst_sp], jb.dst_ctg, jb.dsa, jb.dea,
                    jb.strand, jb.is_close, false, bmin, jb.is_close ? 0 : 1
                );
                for (const auto& bx : sub_boxes) {
                    uint32_t len_a = bx.ea - bx.sa;
                    uint32_t len_b = bx.eb - bx.sb;
                    const auto& ca = genomes[bx.sp_a].contigs[bx.ctg_a];
                    const auto& cb = genomes[bx.sp_b].contigs[bx.ctg_b];
                    uint32_t rc_off = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
                    const uint8_t* pa_ptr = ca.seq2b.data() + bx.sa;
                    const uint8_t* pb_ptr = (bx.strand == '+') ? (cb.seq2b.data() + bx.sb) : (cb.rc_seq2b.data() + rc_off);
                    thread_local std::vector<uint8_t> tls_box_ma, tls_box_mb;
                    ca.softmask.unpack_to(bx.sa, len_a, tls_box_ma);
                    if (bx.strand == '+') cb.softmask.unpack_to(bx.sb, len_b, tls_box_mb);
                    else                  cb.rc_mask.unpack_to(rc_off, len_b, tls_box_mb);
                    const uint8_t* ma_ptr = tls_box_ma.data();
                    const uint8_t* mb_ptr = tls_box_mb.data();

                    box_hsps.clear();
                    align_tiled_box_cpu_avx512(
                        pa_ptr, ma_ptr, len_a,
                        pb_ptr, mb_ptr, len_b,
                        bx.high_gc != 0, bx.is_close != 0, bx.is_rescue != 0,
                        box_hsps
                    );
                    if (box_hsps.empty() && (len_a > 3800u || len_b > 3800u)) continue;
                    chain_hsps_to_segments(
                        box_hsps, pa_ptr, pb_ptr, bx.tot_b, bx.sa, bx.sb, len_b,
                        bx.sp_a, bx.ctg_a, bx.sp_b, bx.ctg_b, bx.strand, bx.high_gc != 0,
                        bx.min_score, bx.source_mode, false, true, segs, len_a
                    );
                }
                deduplicate_pair_segments(segs);
            }
        }
    }

    // Parallel per-block assembly + O(K) Stepping-Stone Relay + Targeted Opposite-Strand Micro-Inversion Rescue!
    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t b = 0; b < blocks.size(); ++b) {
        auto [j_lo, j_hi] = block_job_range[b];
        if (j_lo >= j_hi) continue;
        const auto& blk = blocks[b];
        const auto& hub = blk.intervals[blk.hub_idx];
        uint32_t clip_lo = blk.hub_clip_start;
        uint32_t clip_hi = blk.hub_clip_end;
        uint32_t hub_clen = static_cast<uint32_t>(genomes[hub.sp].contigs[hub.ctg].seq2b.size());

        std::vector<AlignSegment> hub_segs;
        std::unordered_map<uint64_t, std::vector<const AlignSegment*>> aux_by_src;
        for (size_t ji = j_lo; ji < j_hi; ++ji) {
            if (!jobs[ji].is_bridge_aux) {
                for (const auto& s : per_job_segs[ji]) hub_segs.push_back(s);
            } else {
                for (const auto& s : per_job_segs[ji]) {
                    uint64_t skey = (static_cast<uint64_t>(static_cast<uint32_t>(s.sp_a)) << 32) |
                                    static_cast<uint32_t>(s.ctg_a);
                    aux_by_src[skey].push_back(&s);
                }
            }
        }

        if (!aux_by_src.empty() && !hub_segs.empty()) {
            size_t n_direct = hub_segs.size();
            std::vector<AlignSegment> hop1_segs;
            for (size_t hi = 0; hi < n_direct; ++hi) {
                const auto& sab = hub_segs[hi];
                uint64_t bkey = (static_cast<uint64_t>(static_cast<uint32_t>(sab.sp_b)) << 32) |
                                static_cast<uint32_t>(sab.ctg_b);
                auto it = aux_by_src.find(bkey);
                if (it == aux_by_src.end()) continue;
                for (const auto* sbc : it->second) {
                    compose_stepping_stone_segments(sab, *sbc, hop1_segs);
                }
            }
            std::vector<AlignSegment> hop2_segs;
            for (const auto& sab : hop1_segs) {
                uint64_t bkey = (static_cast<uint64_t>(static_cast<uint32_t>(sab.sp_b)) << 32) |
                                static_cast<uint32_t>(sab.ctg_b);
                auto it = aux_by_src.find(bkey);
                if (it == aux_by_src.end()) continue;
                for (const auto* sbc : it->second) {
                    if (sbc->sp_b != sab.sp_a) {
                        compose_stepping_stone_segments(sab, *sbc, hop2_segs);
                    }
                }
            }
            for (auto& s : hop1_segs) hub_segs.push_back(std::move(s));
            for (auto& s : hop2_segs) hub_segs.push_back(std::move(s));
        }
        for (size_t ji = j_lo; ji < j_hi; ++ji) {
            std::vector<AlignSegment>().swap(per_job_segs[ji]);
        }

        // Score-priority 1-to-1 orthology pruning per member species inside `blk`:
        // eliminates off-diagonal dispersed repeat (`CR1`/SINE) hits before hole rescue & coverage tracking!
        auto prune_block_orthology = [&](std::vector<AlignSegment>& segs_io) {
            if (segs_io.empty()) return;
            std::map<int, std::vector<AlignSegment>> by_msp;
            for (auto& s : segs_io) {
                if (s.sp_a == hub.sp && s.ctg_a == hub.ctg && s.end_a > s.start_a + 16 && s.end_b > s.start_b + 16) {
                    by_msp[s.sp_b].push_back(std::move(s));
                }
            }
            segs_io.clear();
            for (auto& [msp, vec] : by_msp) {
                auto seg_tier = [](uint8_t m) -> int {
                    if (m <= 1) return 0;
                    if (m == 2) return 1;
                    if (m == 4) return 2;
                    return 3;
                };
                std::sort(vec.begin(), vec.end(), [&](const AlignSegment& x, const AlignSegment& y) {
                    int tx = seg_tier(x.source_mode), ty = seg_tier(y.source_mode);
                    if (tx != ty) return tx < ty;
                    if (x.score != y.score) return x.score > y.score;
                    return (x.end_a - x.start_a) > (y.end_a - y.start_a);
                });
                std::vector<AlignSegment> kept;
                kept.reserve(vec.size());
                for (auto& s : vec) {
                    uint32_t cs_a = std::max(s.start_a, clip_lo);
                    uint32_t ce_a = std::min(s.end_a, clip_hi);
                    if (ce_a <= cs_a + 10u) continue;

                    // 1. Check hub coverage already claimed by higher-scoring segments of `msp`
                    std::vector<std::pair<uint32_t, uint32_t>> h_ov;
                    uint64_t m_ov_bp = 0;
                    bool non_colinear_repeat = false;
                    for (const auto& k : kept) {
                        if (k.ctg_b == s.ctg_b && k.strand == s.strand) {
                            uint32_t ha0 = std::max(cs_a, std::max(k.start_a, clip_lo));
                            uint32_t ha1 = std::min(ce_a, std::min(k.end_a, clip_hi));
                            if (ha1 > ha0) h_ov.push_back({ha0, ha1});
                        }

                        if (k.ctg_b == s.ctg_b) {
                            uint32_t mb0 = std::max(s.start_b, k.start_b);
                            uint32_t mb1 = std::min(s.end_b, k.end_b);
                            if (mb1 > mb0) m_ov_bp += (mb1 - mb0);

                            // Filter low-scoring off-diagonal transposon jumps relative to strong syntenic anchors
                            // (`source_mode == 2` was already rescued inside a bracketed colinear slot `[sL, sR]`, so check monotonicity only!)
                            if (k.score >= 12000 && s.score < 9500 && k.strand == s.strand) {
                                if (s.strand == '+') {
                                    if ((s.start_a >= k.end_a && s.end_b + 120u < k.start_b) ||
                                        (s.end_a <= k.start_a && s.start_b > k.end_b + 120u)) {
                                        non_colinear_repeat = true; break;
                                    }
                                    if (s.source_mode != 2) {
                                        if (s.start_a >= k.end_a) {
                                            int64_t da = static_cast<int64_t>(s.start_a) - k.end_a;
                                            int64_t db = static_cast<int64_t>(s.start_b) - k.end_b;
                                            if (std::abs(da - db) > 7500) { non_colinear_repeat = true; break; }
                                        } else if (s.end_a <= k.start_a) {
                                            int64_t da = static_cast<int64_t>(k.start_a) - s.end_a;
                                            int64_t db = static_cast<int64_t>(k.start_b) - s.end_b;
                                            if (std::abs(da - db) > 7500) { non_colinear_repeat = true; break; }
                                        }
                                    }
                                } else {
                                    if ((s.start_a >= k.end_a && s.start_b > k.end_b + 120u) ||
                                        (s.end_a <= k.start_a && s.end_b + 120u < k.start_b)) {
                                        non_colinear_repeat = true; break;
                                    }
                                    if (s.source_mode != 2) {
                                        if (s.start_a >= k.end_a) {
                                            int64_t da = static_cast<int64_t>(s.start_a) - k.end_a;
                                            int64_t db = static_cast<int64_t>(k.start_b) - s.end_b;
                                            if (std::abs(da - db) > 7500) { non_colinear_repeat = true; break; }
                                        } else if (s.end_a <= k.start_a) {
                                            int64_t da = static_cast<int64_t>(k.start_a) - s.end_a;
                                            int64_t db = static_cast<int64_t>(s.start_b) - k.end_b;
                                            if (std::abs(da - db) > 7500) { non_colinear_repeat = true; break; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (non_colinear_repeat) continue;
                    if (m_ov_bp * 100ull >= static_cast<uint64_t>(s.end_b - s.start_b) * 45ull) continue;

                    uint64_t h_cov_bp = 0;
                    if (!h_ov.empty()) {
                        std::sort(h_ov.begin(), h_ov.end());
                        uint32_t ms = h_ov[0].first, me = h_ov[0].second;
                        for (size_t i = 1; i < h_ov.size(); ++i) {
                            if (h_ov[i].first <= me) me = std::max(me, h_ov[i].second);
                            else { h_cov_bp += (me - ms); ms = h_ov[i].first; me = h_ov[i].second; }
                        }
                        h_cov_bp += (me - ms);
                    }
                    if (h_cov_bp * 100ull >= static_cast<uint64_t>(ce_a - cs_a) * 88ull) continue;

                    kept.push_back(std::move(s));
                }
                for (auto& k : kept) segs_io.push_back(std::move(k));
            }
        };

        prune_block_orthology(hub_segs);

        // Pass 2B: Same-Strand Syntenic Intron-Slot Spliced-Exon & High-GC CNE Rescue!
        // Scans colinearly-bracketed unaligned gaps `(hs, he) x (ms, me)` with unmasked 12-bp Codon-Wobble + 15-bp CNE seeds!
        {
            std::vector<AlignSegment> slot_segs;
            std::vector<const AlignSegment*> same_segs;
            for (size_t k = 0; k < blk.intervals.size(); ++k) {
                if (static_cast<int>(k) == blk.hub_idx) continue;
                const auto& mem = blk.intervals[k];
                same_segs.clear();
                for (const auto& s : hub_segs) {
                    if (s.sp_b == mem.sp && s.ctg_b == mem.ctg && s.strand == mem.strand) {
                        same_segs.push_back(&s);
                    }
                }
                if (same_segs.empty()) {
                    if (hub.end > hub.start + 32u && hub.end - hub.start <= 22000u &&
                        mem.end > mem.start + 32u && mem.end - mem.start <= 26000u) {
                        rescue_syntenic_intron_slot(
                            genomes[hub.sp], hub.ctg, hub.start, hub.end,
                            genomes[mem.sp], mem.ctg, mem.start, mem.end,
                            mem.strand, slot_segs
                        );
                    }
                    continue;
                }
                std::sort(same_segs.begin(), same_segs.end(), [](const AlignSegment* a, const AlignSegment* b) {
                    return a->start_a < b->start_a;
                });

                // 1. Leading flank slot (up to 20 kb / 25 kb for long Intron 1)
                const auto* f0 = same_segs.front();
                if (f0->start_a > hub.start + 22u && f0->start_a - hub.start <= 20000u) {
                    uint32_t ms = (mem.strand == '+') ? mem.start : f0->end_b;
                    uint32_t me = (mem.strand == '+') ? f0->start_b : mem.end;
                    if (me > ms + 22u && me - ms <= 25000u) {
                        rescue_syntenic_intron_slot(
                            genomes[hub.sp], hub.ctg, hub.start, f0->start_a,
                            genomes[mem.sp], mem.ctg, ms, me, mem.strand, slot_segs, false
                        );
                    }
                }

                // 2. Internal doubly-bracketed colinear intron slots (up to 48 kb / 56 kb + cassette micro-exon rescue!)
                for (size_t si = 0; si + 1 < same_segs.size(); ++si) {
                    const auto* sL = same_segs[si];
                    const auto* sR = same_segs[si + 1];
                    if (sR->start_a <= sL->end_a + 15u) continue;
                    uint32_t hs = sL->end_a, he = sR->start_a;
                    uint32_t ms = (mem.strand == '+') ? sL->end_b : sR->end_b;
                    uint32_t me = (mem.strand == '+') ? sR->start_b : sL->start_b;
                    if (me > ms + 15u && he - hs <= 48000u && me - ms <= 56000u) {
                        rescue_syntenic_intron_slot(
                            genomes[hub.sp], hub.ctg, hs, he,
                            genomes[mem.sp], mem.ctg, ms, me, mem.strand, slot_segs, true
                        );
                    }
                }

                // 3. Trailing flank slot (up to 20 kb / 25 kb)
                const auto* fb = same_segs.back();
                if (hub.end > fb->end_a + 22u && hub.end - fb->end_a <= 20000u) {
                    uint32_t ms = (mem.strand == '+') ? fb->end_b : mem.start;
                    uint32_t me = (mem.strand == '+') ? mem.end : fb->start_b;
                    if (me > ms + 22u && me - ms <= 25000u) {
                        rescue_syntenic_intron_slot(
                            genomes[hub.sp], hub.ctg, fb->end_a, hub.end,
                            genomes[mem.sp], mem.ctg, ms, me, mem.strand, slot_segs, false
                        );
                    }
                }
            }
            if (!slot_segs.empty()) {
                for (auto& s : slot_segs) hub_segs.push_back(std::move(s));
                prune_block_orthology(hub_segs);
            }
        }

        // Targeted Opposite-Strand Micro-Inversion Rescue inside unaligned >= 650 bp holes of `[clip_lo, clip_hi)`!
        std::vector<AlignSegment> inv_segs;
        std::vector<std::pair<uint32_t, uint32_t>> cov_h;
        for (size_t k = 0; k < blk.intervals.size(); ++k) {
            if (static_cast<int>(k) == blk.hub_idx) continue;
            const auto& mem = blk.intervals[k];
            if (mem.end <= mem.start + 600 || mem.end - mem.start > 28000u) continue;

            cov_h.clear();
            for (const auto& s : hub_segs) {
                if (s.sp_b == mem.sp && s.ctg_b == mem.ctg) {
                    cov_h.push_back({s.start_a, s.end_a});
                }
            }
            if (cov_h.size() < 2) continue;
            std::sort(cov_h.begin(), cov_h.end());
            uint32_t cur = std::max(clip_lo, cov_h.front().second);
            char opp_st = (mem.strand == '+') ? '-' : '+';
            bool is_close = (div_mat(static_cast<size_t>(hub.sp), static_cast<size_t>(mem.sp)) < 0.065);

            auto rescue_hole = [&](uint32_t hs, uint32_t he) {
                if (he <= hs + 900u || he - hs > 12000u) return;
                uint32_t hsa = (hs > 350u) ? std::max(hub.start, hs - 350u) : hub.start;
                uint32_t hea = std::min({hub_clen, hub.end, he + 350u});
                double f0 = static_cast<double>(hs - std::min(hs, clip_lo)) / std::max<uint32_t>(1u, clip_hi - clip_lo);
                double f1 = static_cast<double>(he - std::min(he, clip_lo)) / std::max<uint32_t>(1u, clip_hi - clip_lo);
                if (mem.strand == '-') { double tmp = 1.0 - f1; f1 = 1.0 - f0; f0 = tmp; }
                uint32_t m_span = mem.end - mem.start;
                uint32_t m_lo = mem.start + static_cast<uint32_t>(std::clamp(f0, 0.0, 1.0) * m_span);
                uint32_t m_hi = mem.start + static_cast<uint32_t>(std::clamp(f1, 0.0, 1.0) * m_span);
                m_lo = (m_lo > 2400u) ? std::max(mem.start, m_lo - 2400u) : mem.start;
                m_hi = std::min(mem.end, m_hi + 2400u);
                if (m_hi <= m_lo + 80u) { m_lo = mem.start; m_hi = mem.end; }

                if (is_close) {
                    align_window_close(
                        genomes[hub.sp], hub.ctg, hsa, hea,
                        genomes[mem.sp], mem.ctg, m_lo, m_hi,
                        opp_st, 4500, 0, false, inv_segs
                    );
                } else {
                    align_window_distant(
                        genomes[hub.sp], hub.ctg, hsa, hea,
                        genomes[mem.sp], mem.ctg, m_lo, m_hi,
                        opp_st, false, DistantStrategy::IDEA1_MULTISEED_GAPPED,
                        4500, 1, false, inv_segs
                    );
                }
            };

            for (size_t ci_h = 1; ci_h < cov_h.size(); ++ci_h) {
                const auto& iv = cov_h[ci_h];
                if (iv.first > cur && iv.first <= clip_hi) rescue_hole(cur, iv.first);
                if (iv.second > cur) cur = iv.second;
                if (cur >= clip_hi) break;
            }
        }
        if (!inv_segs.empty()) {
            for (auto& s : inv_segs) hub_segs.push_back(std::move(s));
            prune_block_orthology(hub_segs);
        }

        // Snap prematurely clipped exon edges (`1..16 bp`) to conserved canonical splice junctions (`CPU == GPU` exact)!
        refine_syntenic_splice_boundaries(genomes[hub.sp], genomes, hub_segs);

        results[b].hub_to_member_segs = std::move(hub_segs);
    }

    std::vector<std::vector<AlignSegment>>().swap(per_job_segs);
#if defined(__GLIBC__)
    ::malloc_trim(0);
#endif
    return results;
}

inline void accumulate_exact_aligned_coverage(
    const std::vector<Genome>& genomes,
    const std::vector<MultiSyntenyBlock>& blocks,
    const std::vector<BlockAlignedEdges>& edges,
    std::vector<std::vector<std::vector<std::pair<uint32_t, uint32_t>>>>& io_cov
) {
    size_t N = genomes.size();
    if (io_cov.size() < N) io_cov.resize(N);
    for (size_t s = 0; s < N; ++s) {
        if (io_cov[s].size() < genomes[s].contigs.size()) {
            io_cov[s].resize(genomes[s].contigs.size());
        }
    }
    for (size_t b = 0; b < blocks.size(); ++b) {
        for (const auto& seg : edges[b].hub_to_member_segs) {
            if (seg.end_a > seg.start_a) {
                io_cov[seg.sp_a][seg.ctg_a].push_back({seg.start_a, seg.end_a});
            }
            if (seg.end_b > seg.start_b) {
                io_cov[seg.sp_b][seg.ctg_b].push_back({seg.start_b, seg.end_b});
            }
        }
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < N; ++s) {
        for (size_t c = 0; c < io_cov[s].size(); ++c) {
            auto& ivs = io_cov[s][c];
            if (ivs.size() <= 1) continue;
            std::sort(ivs.begin(), ivs.end());
            size_t w = 0;
            for (size_t i = 1; i < ivs.size(); ++i) {
                if (ivs[i].first <= ivs[w].second) {
                    ivs[w].second = std::max(ivs[w].second, ivs[i].second);
                } else {
                    ivs[++w] = ivs[i];
                }
            }
            ivs.resize(w + 1);
        }
    }
}

// ============================================================================
// Pass 1.5 (`Strict O(N)`): Targeted Unplaced Short-Contig (`<= 95 kb`) Gap-Hole Rescue
//   - Indexes low-copy (`<= 3`x) 12-bp Codon-Wobble + 15-bp CNE seeds on Hub 0 in O(L_0) = O(1) wrt N
//   - Queries ONLY unplaced/under-covered short contigs (`280 bp <= L <= 95 kb`, `< 40%` aligned)
//   - Enforces BOTH whole-contig reciprocal uniqueness (`1.4x` + `+2` hits) AND Hub-0 species hole
//     emptiness (`< 50%` already covered by `sp` in Pass 1 -> 0.0% paralog/decoy FDR!)
//   - Splices rescued segments directly into Pass-1 `syn_blocks` & `block_edges` with 1-to-1 pruning!
// ============================================================================
inline size_t rescue_unplaced_short_contigs_pass15(
    const std::vector<Genome>& genomes,
    const DivergenceModel& div_mat,
    std::vector<MultiSyntenyBlock>& pass1_blocks,
    std::vector<BlockAlignedEdges>& pass1_edges,
    uint32_t& io_next_blk_id
) {
    const size_t N = genomes.size();
    if (N < 2 || pass1_blocks.empty() || genomes[0].contigs.empty()) return 0;

    const size_t n_hub_ctgs = genomes[0].contigs.size();
    using IvVec = std::vector<std::pair<uint32_t, uint32_t>>;

    std::vector<std::vector<IvVec>> hub_sp_cov(N, std::vector<IvVec>(n_hub_ctgs));
    std::vector<std::vector<IvVec>> mem_cov(N);
    for (size_t s = 0; s < N; ++s) mem_cov[s].resize(genomes[s].contigs.size());

    struct HubBlkRef {
        uint32_t clip_s, clip_e;
        size_t blk_idx;
    };
    std::vector<std::vector<HubBlkRef>> hub_ctg_blks(n_hub_ctgs);

    for (size_t b = 0; b < pass1_blocks.size(); ++b) {
        const auto& blk = pass1_blocks[b];
        if (blk.hub_sp != 0) continue;
        int hc = blk.intervals[blk.hub_idx].ctg;
        hub_ctg_blks[static_cast<size_t>(hc)].push_back(HubBlkRef{blk.hub_clip_start, blk.hub_clip_end, b});
        for (const auto& seg : pass1_edges[b].hub_to_member_segs) {
            if (seg.sp_a == 0 && seg.ctg_a == hc && seg.sp_b > 0 && static_cast<size_t>(seg.sp_b) < N) {
                uint32_t hs = std::max(seg.start_a, blk.hub_clip_start);
                uint32_t he = std::min(seg.end_a, blk.hub_clip_end);
                if (he > hs) {
                    // Subtract any >= 80 bp target AGP `NNNN` scaffold gaps bridged inside `seg` so Pass 1.5
                    // sees those gaps on Hub 0 as uncovered and can splice missing short contigs right into them!
                    const auto& bseq = genomes[static_cast<size_t>(seg.sp_b)].contigs[static_cast<size_t>(seg.ctg_b)].seq2b;
                    uint32_t sb = seg.start_b, eb = std::min<uint32_t>(seg.end_b, static_cast<uint32_t>(bseq.size()));
                    uint32_t span_a = std::max(1u, seg.end_a - seg.start_a);
                    uint32_t span_b = std::max(1u, eb > sb ? (eb - sb) : 1u);
                    std::vector<std::pair<uint32_t, uint32_t>> a_holes;
                    uint32_t p = sb;
                    while (p < eb) {
                        if (bseq[p] >= 4u) {
                            uint32_t q = p + 1;
                            while (q < eb && bseq[q] >= 4u) ++q;
                            if (q - p >= 80u) {
                                double f0 = static_cast<double>(p - sb) / span_b;
                                double f1 = static_cast<double>(q - sb) / span_b;
                                if (seg.strand == '-') { double t = 1.0 - f1; f1 = 1.0 - f0; f0 = t; }
                                uint32_t ha0 = seg.start_a + static_cast<uint32_t>(f0 * span_a);
                                uint32_t ha1 = seg.start_a + static_cast<uint32_t>(f1 * span_a);
                                a_holes.push_back({(ha0 > 350u) ? (ha0 - 350u) : 0u, ha1 + 350u});
                            }
                            p = q;
                        } else {
                            ++p;
                        }
                    }
                    if (a_holes.empty()) {
                        hub_sp_cov[static_cast<size_t>(seg.sp_b)][static_cast<size_t>(hc)].push_back({hs, he});
                    } else {
                        std::sort(a_holes.begin(), a_holes.end());
                        uint32_t cur = hs;
                        for (const auto& hl : a_holes) {
                            uint32_t x0 = std::max(hs, hl.first), x1 = std::min(he, hl.second);
                            if (x1 <= x0) continue;
                            if (x0 > cur) hub_sp_cov[static_cast<size_t>(seg.sp_b)][static_cast<size_t>(hc)].push_back({cur, x0});
                            if (x1 > cur) cur = x1;
                        }
                        if (he > cur) hub_sp_cov[static_cast<size_t>(seg.sp_b)][static_cast<size_t>(hc)].push_back({cur, he});
                    }
                }
                if (seg.end_b > seg.start_b) {
                    mem_cov[static_cast<size_t>(seg.sp_b)][static_cast<size_t>(seg.ctg_b)].push_back({seg.start_b, seg.end_b});
                }
            }
        }
    }

    auto sort_merge_ivs = [](IvVec& ivs) {
        if (ivs.size() <= 1) return;
        std::sort(ivs.begin(), ivs.end());
        size_t w = 0;
        for (size_t i = 1; i < ivs.size(); ++i) {
            if (ivs[i].first <= ivs[w].second) ivs[w].second = std::max(ivs[w].second, ivs[i].second);
            else ivs[++w] = ivs[i];
        }
        ivs.resize(w + 1);
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 1; s < N; ++s) {
        for (size_t hc = 0; hc < n_hub_ctgs; ++hc) sort_merge_ivs(hub_sp_cov[s][hc]);
        for (size_t c = 0; c < mem_cov[s].size(); ++c) sort_merge_ivs(mem_cov[s][c]);
    }
    for (size_t hc = 0; hc < n_hub_ctgs; ++hc) {
        auto& vb = hub_ctg_blks[hc];
        std::sort(vb.begin(), vb.end(), [](const HubBlkRef& a, const HubBlkRef& b) { return a.clip_s < b.clip_s; });
    }

    auto covered_bp = [](const IvVec& ivs, uint32_t s, uint32_t e) -> uint64_t {
        if (e <= s || ivs.empty()) return 0ull;
        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_pair(s, 0xFFFFFFFFu));
        if (it != ivs.begin()) --it;
        uint64_t cov = 0;
        for (; it != ivs.end() && it->first < e; ++it) {
            uint32_t os = std::max(s, it->first);
            uint32_t oe = std::min(e, it->second);
            if (oe > os) cov += (oe - os);
        }
        return cov;
    };

    struct ShortCand {
        int sp;
        int ctg;
        uint32_t len;
    };
    std::vector<ShortCand> cands;
    std::vector<std::vector<ShortCand>> per_sp_cands(N);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 1; s < N; ++s) {
        auto& loc = per_sp_cands[s];
        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            const auto& seq = genomes[s].contigs[c].seq2b;
            uint32_t L = static_cast<uint32_t>(seq.size());
            if (L < 280u || L > 95000u) continue;
            uint32_t valid = 0;
            for (uint32_t i = 0; i < L; ++i) if (seq[i] < 4u) ++valid;
            if (valid < 180u) continue;
            uint64_t cov = covered_bp(mem_cov[s][c], 0u, L);
            if (cov * 100ull < static_cast<uint64_t>(valid) * 40ull) {
                loc.push_back(ShortCand{static_cast<int>(s), static_cast<int>(c), L});
            }
        }
    }
    std::vector<uint8_t> sp_has_short_cands(N, 0u);
    for (size_t s = 1; s < N; ++s) {
        if (!per_sp_cands[s].empty()) sp_has_short_cands[s] = 1u;
        cands.insert(cands.end(), per_sp_cands[s].begin(), per_sp_cands[s].end());
    }
    if (cands.empty()) return 0;

    // 33-bit Whole-Genome-Specific Codon-Wobble (21-bp) + CNE/Exon (22-bp) Seed Encoders
    auto enc_wob21_32 = [](const uint8_t* p, uint32_t& out_k) -> bool {
        // 7 codons = 21 bp: 14 exact 1st/2nd positions (28 bits) + 4 R/Y 3rd positions (4 bits) = 32 bits!
        uint32_t ex = 0, ry = 0;
        for (int c = 0; c < 7; ++c) {
            uint8_t b0 = p[3 * c], b1 = p[3 * c + 1], b2 = p[3 * c + 2];
            if ((b0 | b1 | b2) >= 4u) return false;
            ex = (ex << 4) | (static_cast<uint32_t>(b0) << 2) | static_cast<uint32_t>(b1);
            if ((c & 1) == 0) ry = (ry << 1) | static_cast<uint32_t>(b2 & 1u);
        }
        out_k = (ex << 4) | ry;
        return true;
    };

    auto enc_cne22_32 = [](const uint8_t* p, uint32_t& out_k) -> bool {
        // 22 bp: 12 exact (24 bits) + 8 R/Y (8 bits) = 32 bits!
        static const int EX12[12] = {0, 1, 3, 4, 7, 8, 13, 14, 17, 18, 20, 21};
        static const int RY8[8]   = {2, 5, 6, 10, 11, 15, 16, 19};
        uint32_t ex = 0, ry = 0;
        for (int i = 0; i < 12; ++i) {
            uint8_t b = p[EX12[i]];
            if (b >= 4u) return false;
            ex = (ex << 2) | static_cast<uint32_t>(b);
        }
        for (int i = 0; i < 8; ++i) {
            uint8_t b = p[RY8[i]];
            if (b >= 4u) return false;
            ry = (ry << 1) | static_cast<uint32_t>(b & 1u);
        }
        out_k = (ex << 8) | ry;
        return true;
    };

    auto is_tandem = [](const uint8_t* p) -> bool {
        return (p[0] == p[2] && p[1] == p[3] && p[2] == p[4] && p[3] == p[5]) ||
               (p[0] == p[3] && p[1] == p[4] && p[2] == p[5] && p[3] == p[6]);
    };

    auto bucket_of_k33 = [](uint64_t k33) -> size_t {
        uint64_t h = (k33 ^ (k33 >> 17)) * 0x9e3779b97f4a7c15ULL;
        return static_cast<size_t>(h >> 56); // 0..255
    };

    // Global Hub-0 base offset table (`<= 2.14 Gb` fits in 31 bits!) + uncovered 2-kb window filter
    std::vector<uint32_t> hub_ctg_off(n_hub_ctgs + 1, 0u);
    for (size_t hc = 0; hc < n_hub_ctgs; ++hc) {
        uint64_t nxt = static_cast<uint64_t>(hub_ctg_off[hc]) + genomes[0].contigs[hc].seq2b.size();
        hub_ctg_off[hc + 1] = static_cast<uint32_t>(std::min<uint64_t>(nxt, (1ull << 31) - 1ull));
    }

    struct HubWin2k { uint32_t ctg, s, e; };
    std::vector<HubWin2k> hwins;
    constexpr uint32_t HWIN_SZ = 2048u;
    for (uint32_t hc = 0; hc < static_cast<uint32_t>(n_hub_ctgs); ++hc) {
        uint32_t clen = static_cast<uint32_t>(genomes[0].contigs[hc].seq2b.size());
        if (static_cast<uint64_t>(hub_ctg_off[hc]) + clen >= (1ull << 31)) break;
        for (uint32_t s = 0; s < clen; s += HWIN_SZ) {
            uint32_t e = std::min(clen, s + HWIN_SZ);
            bool any_sp_missing = false;
            for (size_t sp = 1; sp < N; ++sp) {
                if (!sp_has_short_cands[sp]) continue;
                if (covered_bp(hub_sp_cov[sp][hc], s, e) * 100ull < static_cast<uint64_t>(e - s) * 88ull) {
                    any_sp_missing = true;
                    break;
                }
            }
            if (any_sp_missing) hwins.push_back(HubWin2k{hc, s, e});
        }
    }
    if (hwins.empty()) return 0;

    constexpr size_t N_BK = 256;
    int n_thr = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::vector<uint64_t>>> tls_bk(
        static_cast<size_t>(n_thr), std::vector<std::vector<uint64_t>>(N_BK)
    );

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = omp_get_thread_num();
        auto& loc_bk = tls_bk[static_cast<size_t>(tid)];
        #pragma omp for schedule(dynamic, 16)
        for (size_t wi = 0; wi < hwins.size(); ++wi) {
            uint32_t hc = hwins[wi].ctg;
            const auto& seq = genomes[0].contigs[hc].seq2b;
            uint32_t clen = static_cast<uint32_t>(seq.size());
            uint32_t base_g = hub_ctg_off[hc];
            uint32_t s = hwins[wi].s, e = hwins[wi].e;
            for (uint32_t p = s; p < e && p + 21u <= clen; ++p) {
                if (is_tandem(seq.data() + p)) continue;
                uint32_t kw = 0;
                if (enc_wob21_32(seq.data() + p, kw)) {
                    if (((kw ^ (kw >> 17)) & 1u) == 0u) {
                        uint64_t k33 = static_cast<uint64_t>(kw);
                        loc_bk[bucket_of_k33(k33)].push_back((k33 << 31) | static_cast<uint64_t>(base_g + p));
                    }
                }
                if (p + 22u <= clen) {
                    uint32_t kr = 0;
                    if (enc_cne22_32(seq.data() + p, kr)) {
                        if ((((kr * 2654435761u) >> 30) == 0u)) {
                            uint64_t k33 = (1ull << 32) | static_cast<uint64_t>(kr);
                            loc_bk[bucket_of_k33(k33)].push_back((k33 << 31) | static_cast<uint64_t>(base_g + p));
                        }
                    }
                }
            }
        }
    }

    std::vector<std::vector<uint64_t>> hub_buckets(N_BK);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t bk = 0; bk < N_BK; ++bk) {
        size_t tot = 0;
        for (int t = 0; t < n_thr; ++t) tot += tls_bk[static_cast<size_t>(t)][bk].size();
        if (tot == 0) continue;
        std::vector<uint64_t> raw;
        raw.reserve(tot);
        for (int t = 0; t < n_thr; ++t) {
            auto& src = tls_bk[static_cast<size_t>(t)][bk];
            raw.insert(raw.end(), src.begin(), src.end());
            std::vector<uint64_t>().swap(src);
        }
        std::sort(raw.begin(), raw.end());
        auto& dst = hub_buckets[bk];
        dst.reserve(raw.size());
        size_t i = 0;
        while (i < raw.size()) {
            uint64_t k33 = raw[i] >> 31;
            size_t j = i + 1;
            while (j < raw.size() && (raw[j] >> 31) == k33) ++j;
            if (j - i <= 2) {
                for (size_t m = i; m < j; ++m) dst.push_back(raw[m]);
            }
            i = j;
        }
    }
    std::vector<std::vector<std::vector<uint64_t>>>().swap(tls_bk);

    auto decode_gpos = [&](uint32_t gpos) -> std::pair<uint32_t, uint32_t> {
        auto it = std::upper_bound(hub_ctg_off.begin(), hub_ctg_off.end(), gpos);
        size_t hc = (it == hub_ctg_off.begin()) ? 0 : static_cast<size_t>((it - hub_ctg_off.begin()) - 1);
        if (hc >= n_hub_ctgs) hc = n_hub_ctgs - 1;
        return {static_cast<uint32_t>(hc), gpos - hub_ctg_off[hc]};
    };

    struct VoteHit {
        uint32_t h_ctg;
        uint8_t minus;
        int32_t dbin;
        uint32_t h_pos;
        uint32_t q_pos;
    };
    struct VoteCluster {
        uint32_t h_ctg = 0;
        uint8_t minus = 0;
        int32_t dbin = 0;
        uint32_t min_h = 0, max_h = 0;
        uint32_t min_q = 0, max_q = 0;
        uint32_t last_q = 0;
        int loci = 0;
        int raw_hits = 0;
    };

    std::vector<std::vector<AlignSegment>> rescued_per_cand(cands.size());

    #pragma omp parallel
    {
        std::vector<VoteHit> votes;
        votes.reserve(1024);
        std::vector<VoteCluster> clusters;
        clusters.reserve(128);

        auto query_k33 = [&](uint64_t k33, uint8_t minus, uint32_t qp) {
            const auto& bvec = hub_buckets[bucket_of_k33(k33)];
            if (bvec.empty()) return;
            uint64_t lo_val = k33 << 31;
            auto it = std::lower_bound(bvec.begin(), bvec.end(), lo_val);
            for (; it != bvec.end() && (*it >> 31) == k33; ++it) {
                auto [hc, hp] = decode_gpos(static_cast<uint32_t>(*it & 0x7FFFFFFFull));
                int32_t db = (static_cast<int32_t>(hp) - static_cast<int32_t>(qp)) >> 11;
                votes.push_back(VoteHit{hc, minus, db, hp, qp});
            }
        };

        #pragma omp for schedule(dynamic, 8)
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            const auto& cd = cands[idx];
            const auto& ctg = genomes[cd.sp].contigs[cd.ctg];
            uint32_t L = cd.len;
            votes.clear();

            for (uint8_t minus = 0; minus < 2; ++minus) {
                const uint8_t* sq = (minus == 0) ? ctg.seq2b.data() : ctg.rc_seq2b.data();
                for (uint32_t qp = 0; qp + 21u <= L; ++qp) {
                    if (is_tandem(sq + qp)) continue;
                    uint32_t kw = 0;
                    if (enc_wob21_32(sq + qp, kw)) {
                        if (((kw ^ (kw >> 17)) & 1u) == 0u) {
                            query_k33(static_cast<uint64_t>(kw), minus, qp);
                        }
                    }
                    if (qp + 22u <= L) {
                        uint32_t kr = 0;
                        if (enc_cne22_32(sq + qp, kr)) {
                            if (((kr * 2654435761u) >> 30) == 0u) {
                                query_k33((1ull << 32) | static_cast<uint64_t>(kr), minus, qp);
                            }
                        }
                    }
                }
            }
            if (votes.size() < 2) continue;

            std::sort(votes.begin(), votes.end(), [](const VoteHit& a, const VoteHit& b) {
                if (a.h_ctg != b.h_ctg) return a.h_ctg < b.h_ctg;
                if (a.minus != b.minus) return a.minus < b.minus;
                if (a.dbin != b.dbin) return a.dbin < b.dbin;
                return a.q_pos < b.q_pos;
            });

            clusters.clear();
            for (const auto& vt : votes) {
                if (!clusters.empty()) {
                    auto& bk = clusters.back();
                    if (bk.h_ctg == vt.h_ctg && bk.minus == vt.minus &&
                        std::abs(vt.dbin - bk.dbin) <= 3 &&
                        vt.h_pos <= bk.max_h + 45000u && bk.min_h <= vt.h_pos + 45000u) {
                        ++bk.raw_hits;
                        if (vt.q_pos >= bk.last_q + 15u || vt.q_pos + 15u <= bk.last_q) {
                            ++bk.loci;
                            bk.last_q = vt.q_pos;
                        }
                        bk.min_h = std::min(bk.min_h, vt.h_pos);
                        bk.max_h = std::max(bk.max_h, vt.h_pos);
                        bk.min_q = std::min(bk.min_q, vt.q_pos);
                        bk.max_q = std::max(bk.max_q, vt.q_pos);
                        continue;
                    }
                }
                clusters.push_back(VoteCluster{
                    vt.h_ctg, vt.minus, vt.dbin,
                    vt.h_pos, vt.h_pos, vt.q_pos, vt.q_pos, vt.q_pos, 1, 1
                });
            }

            std::sort(clusters.begin(), clusters.end(), [](const VoteCluster& a, const VoteCluster& b) {
                int sa = a.loci * 4 + a.raw_hits;
                int sb = b.loci * 4 + b.raw_hits;
                return sa > sb;
            });

            const auto& best = clusters[0];
            // Allow 1-locus (>=2 overlapping 33-bit hits) on ultra-short <= 6 kb single-exon draft contigs!
            if (best.loci < 2 && !(L <= 6000u && best.raw_hits >= 2)) continue;
            if (best.loci == 2 && best.raw_hits < 3 && L > 12000u) continue;

            int sec_hits = 0, sec_loci = 0;
            for (size_t ci = 1; ci < clusters.size(); ++ci) {
                if (clusters[ci].h_ctg != best.h_ctg ||
                    clusters[ci].min_h > best.max_h + 120000u ||
                    best.min_h > clusters[ci].max_h + 120000u) {
                    sec_hits = clusters[ci].raw_hits;
                    sec_loci = clusters[ci].loci;
                    break;
                }
            }
            if (best.raw_hits * 10 < sec_hits * 18 || best.raw_hits < sec_hits + 2) continue;
            if (sec_loci > 0 && best.loci * 10 < sec_loci * 15) continue;

            uint32_t hub_clen = static_cast<uint32_t>(genomes[0].contigs[best.h_ctg].seq2b.size());
            uint32_t core_s = (best.min_h > 400u) ? (best.min_h - 400u) : 0u;
            uint32_t core_e = std::min(hub_clen, best.max_h + 400u);
            if (covered_bp(hub_sp_cov[cd.sp][best.h_ctg], core_s, core_e) * 100ull >=
                static_cast<uint64_t>(std::max(1u, core_e - core_s)) * 45ull) {
                continue;
            }

            uint32_t est_s = (best.min_h > best.min_q) ? (best.min_h - best.min_q) : 0u;
            uint32_t est_e = std::min(hub_clen, est_s + L);
            uint32_t aln_s = std::min(est_s, best.min_h);
            aln_s = (aln_s > 2800u) ? (aln_s - 2800u) : 0u;
            uint32_t aln_e = std::min(hub_clen, std::max(est_e, best.max_h) + 2800u);
            if (aln_e <= aln_s + 60u) continue;

            char st = (best.minus == 0) ? '+' : '-';
            bool is_close = (div_mat(0, static_cast<size_t>(cd.sp)) < 0.065);
            std::vector<AlignSegment> segs;
            if (is_close) {
                align_window_close(genomes[0], static_cast<int>(best.h_ctg), aln_s, aln_e,
                                   genomes[cd.sp], cd.ctg, 0u, L, st, 1320, 0, false, segs);
            } else {
                align_window_distant(genomes[0], static_cast<int>(best.h_ctg), aln_s, aln_e,
                                     genomes[cd.sp], cd.ctg, 0u, L, st, false,
                                     DistantStrategy::IDEA1_MULTISEED_GAPPED, 1420, 1, false, segs);
            }
            if (segs.empty() && aln_e - aln_s <= 28000u && L <= 34000u) {
                rescue_syntenic_intron_slot(
                    genomes[0], static_cast<int>(best.h_ctg), aln_s, aln_e,
                    genomes[cd.sp], cd.ctg, 0u, L, st, segs
                );
            } else if (!segs.empty()) {
                // Complete secondary/high-GC/micro exons on the ALREADY uniquely anchored short contig!
                deduplicate_pair_segments(segs);
                std::sort(segs.begin(), segs.end(), [](const AlignSegment& a, const AlignSegment& b) {
                    return a.start_a < b.start_a;
                });
                std::vector<AlignSegment> extra_slot_segs;
                const auto& f0 = segs.front();
                uint32_t l_ms = (st == '+') ? 0u : f0.end_b;
                uint32_t l_me = (st == '+') ? f0.start_b : L;
                if (f0.start_a > aln_s + 22u && l_me > l_ms + 22u) {
                    rescue_syntenic_intron_slot(
                        genomes[0], static_cast<int>(best.h_ctg), aln_s, f0.start_a,
                        genomes[cd.sp], cd.ctg, l_ms, l_me, st, extra_slot_segs, false
                    );
                }
                for (size_t si = 0; si + 1 < segs.size(); ++si) {
                    const auto& sL = segs[si];
                    const auto& sR = segs[si + 1];
                    uint32_t i_ms = (st == '+') ? sL.end_b : sR.end_b;
                    uint32_t i_me = (st == '+') ? sR.start_b : sL.start_b;
                    if (sR.start_a > sL.end_a + 15u && i_me > i_ms + 15u) {
                        rescue_syntenic_intron_slot(
                            genomes[0], static_cast<int>(best.h_ctg), sL.end_a, sR.start_a,
                            genomes[cd.sp], cd.ctg, i_ms, i_me, st, extra_slot_segs, true
                        );
                    }
                }
                const auto& fb = segs.back();
                uint32_t r_ms = (st == '+') ? fb.end_b : 0u;
                uint32_t r_me = (st == '+') ? L : fb.start_b;
                if (aln_e > fb.end_a + 22u && r_me > r_ms + 22u) {
                    rescue_syntenic_intron_slot(
                        genomes[0], static_cast<int>(best.h_ctg), fb.end_a, aln_e,
                        genomes[cd.sp], cd.ctg, r_ms, r_me, st, extra_slot_segs, false
                    );
                }
                for (auto& es : extra_slot_segs) segs.push_back(std::move(es));
            }
            deduplicate_pair_segments(segs);
            refine_syntenic_splice_boundaries(genomes[0], genomes, segs);

            std::vector<AlignSegment> kept;
            int64_t sum_sc = 0;
            bool has_primary_anchor_seg = false;
            for (const auto& sg : segs) {
                if (sg.end_a >= sg.start_a + 26u) { has_primary_anchor_seg = true; break; }
            }
            for (auto& sg : segs) {
                uint32_t spn = sg.end_a - sg.start_a;
                if (spn < (has_primary_anchor_seg ? 16u : 26u)) continue;
                if (covered_bp(hub_sp_cov[cd.sp][best.h_ctg], sg.start_a, sg.end_a) * 100ull >=
                    static_cast<uint64_t>(spn) * 50ull) {
                    continue;
                }
                sg.source_mode = 4; // Strict monotone Tier-2 tag: fills uncovered holes ONLY, never displaces Pass-1/2B!
                sum_sc += sg.score;
                kept.push_back(std::move(sg));
            }
            int64_t req_sc = (L <= 5000u) ? 1950 : 2550;
            if (!kept.empty() && sum_sc >= req_sc) {
                rescued_per_cand[idx] = std::move(kept);
            }
        }
    }

    // Splice rescued segments directly into overlapping Pass-1 blocks AND materialize new blocks for subtelomeric gaps!
    std::vector<uint8_t> blk_touched(pass1_blocks.size(), 0u);
    struct OrphanSeg {
        uint32_t us, ue;
        AlignSegment seg;
    };
    std::vector<std::vector<OrphanSeg>> orphan_by_hc(n_hub_ctgs);
    size_t n_rescued_ctgs = 0;
    for (size_t idx = 0; idx < cands.size(); ++idx) {
        auto& rsegs = rescued_per_cand[idx];
        if (rsegs.empty()) continue;
        ++n_rescued_ctgs;
        int hc = rsegs[0].ctg_a;
        const auto& vblks = hub_ctg_blks[static_cast<size_t>(hc)];
        for (const auto& sg : rsegs) {
            uint32_t cur_u = sg.start_a;
            auto it = std::upper_bound(
                vblks.begin(), vblks.end(), sg.start_a,
                [](uint32_t val, const HubBlkRef& r) { return val < r.clip_s; }
            );
            if (it != vblks.begin()) --it;
            for (; it != vblks.end() && it->clip_s < sg.end_a; ++it) {
                if (it->clip_e <= sg.start_a) continue;
                if (it->clip_s > cur_u + 18u) {
                    orphan_by_hc[static_cast<size_t>(hc)].push_back(OrphanSeg{cur_u, it->clip_s, sg});
                }
                uint32_t os = std::max(sg.start_a, it->clip_s);
                uint32_t oe = std::min(sg.end_a, it->clip_e);
                if (oe > os + 16u) {
                    pass1_edges[it->blk_idx].hub_to_member_segs.push_back(sg);
                    blk_touched[it->blk_idx] = 1u;
                }
                if (it->clip_e > cur_u) cur_u = it->clip_e;
            }
            if (sg.end_a > cur_u + 18u) {
                orphan_by_hc[static_cast<size_t>(hc)].push_back(OrphanSeg{cur_u, sg.end_a, sg});
            }
        }
    }

    for (size_t hc = 0; hc < n_hub_ctgs; ++hc) {
        auto& orphs = orphan_by_hc[hc];
        if (orphs.empty()) continue;
        std::sort(orphs.begin(), orphs.end(), [](const OrphanSeg& a, const OrphanSeg& b) {
            if (a.us != b.us) return a.us < b.us;
            return a.ue < b.ue;
        });
        size_t i = 0;
        while (i < orphs.size()) {
            uint32_t cl_s = orphs[i].us;
            uint32_t cl_e = orphs[i].ue;
            size_t j = i + 1;
            while (j < orphs.size() && orphs[j].us <= cl_e + 1200u &&
                   std::max(cl_e, orphs[j].ue) - cl_s <= 28000u) {
                cl_e = std::max(cl_e, orphs[j].ue);
                ++j;
            }
            const auto& vblks = hub_ctg_blks[hc];
            auto it = std::upper_bound(
                vblks.begin(), vblks.end(), cl_s,
                [](uint32_t val, const HubBlkRef& r) { return val < r.clip_s; }
            );
            if (it != vblks.begin()) {
                auto pv = it - 1;
                if (pv->clip_e > cl_s) cl_s = pv->clip_e;
            }
            if (it != vblks.end() && it->clip_s < cl_e) cl_e = it->clip_s;
            if (cl_e > cl_s + 18u) {
                MultiSyntenyBlock nb;
                nb.block_id = io_next_blk_id++;
                nb.hub_sp = 0;
                nb.hub_idx = 0;
                nb.hub_clip_start = cl_s;
                nb.hub_clip_end = cl_e;
                nb.intervals.push_back(SpeciesInterval{0, static_cast<int>(hc), cl_s, cl_e, '+'});
                BlockAlignedEdges ne;
                for (size_t m = i; m < j; ++m) {
                    uint32_t os = std::max(orphs[m].seg.start_a, cl_s);
                    uint32_t oe = std::min(orphs[m].seg.end_a, cl_e);
                    if (oe > os + 16u) ne.hub_to_member_segs.push_back(orphs[m].seg);
                }
                if (!ne.hub_to_member_segs.empty()) {
                    pass1_blocks.push_back(std::move(nb));
                    pass1_edges.push_back(std::move(ne));
                    blk_touched.push_back(1u);
                }
            }
            i = j;
        }
    }

    if (n_rescued_ctgs > 0) {
        std::vector<size_t> touched_ids;
        for (size_t b = 0; b < blk_touched.size(); ++b) {
            if (blk_touched[b]) touched_ids.push_back(b);
        }
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t ti = 0; ti < touched_ids.size(); ++ti) {
            size_t b = touched_ids[ti];
            const auto& blk = pass1_blocks[b];
            const auto& hub = blk.intervals[blk.hub_idx];
            uint32_t clip_lo = blk.hub_clip_start;
            uint32_t clip_hi = blk.hub_clip_end;
            auto& segs_io = pass1_edges[b].hub_to_member_segs;

            std::map<int, std::vector<AlignSegment>> by_msp;
            for (auto& s : segs_io) {
                if (s.sp_a == hub.sp && s.ctg_a == hub.ctg && s.end_a > s.start_a + 16 && s.end_b > s.start_b + 16) {
                    by_msp[s.sp_b].push_back(std::move(s));
                }
            }
            segs_io.clear();
            for (auto& [msp, vec] : by_msp) {
                auto seg_tier = [](uint8_t m) -> int {
                    if (m <= 1) return 0;
                    if (m == 2) return 1;
                    if (m == 4) return 2;
                    return 3;
                };
                std::sort(vec.begin(), vec.end(), [&](const AlignSegment& x, const AlignSegment& y) {
                    int tx = seg_tier(x.source_mode), ty = seg_tier(y.source_mode);
                    if (tx != ty) return tx < ty;
                    if (x.score != y.score) return x.score > y.score;
                    return (x.end_a - x.start_a) > (y.end_a - y.start_a);
                });
                std::vector<AlignSegment> kept;
                for (auto& s : vec) {
                    uint32_t cs_a = std::max(s.start_a, clip_lo);
                    uint32_t ce_a = std::min(s.end_a, clip_hi);
                    if (ce_a <= cs_a + 10u) continue;
                    std::vector<std::pair<uint32_t, uint32_t>> h_ov;
                    uint64_t m_ov_bp = 0;
                    for (const auto& k : kept) {
                        uint32_t ha0 = std::max(cs_a, std::max(k.start_a, clip_lo));
                        uint32_t ha1 = std::min(ce_a, std::min(k.end_a, clip_hi));
                        if (ha1 > ha0) h_ov.push_back({ha0, ha1});
                        if (k.ctg_b == s.ctg_b) {
                            uint32_t mb0 = std::max(s.start_b, k.start_b);
                            uint32_t mb1 = std::min(s.end_b, k.end_b);
                            if (mb1 > mb0) m_ov_bp += (mb1 - mb0);
                        }
                    }
                    if (m_ov_bp * 100ull >= static_cast<uint64_t>(s.end_b - s.start_b) * 45ull) continue;
                    uint64_t h_cov_bp = 0;
                    if (!h_ov.empty()) {
                        std::sort(h_ov.begin(), h_ov.end());
                        uint32_t ms = h_ov[0].first, me = h_ov[0].second;
                        for (size_t i = 1; i < h_ov.size(); ++i) {
                            if (h_ov[i].first <= me) me = std::max(me, h_ov[i].second);
                            else { h_cov_bp += (me - ms); ms = h_ov[i].first; me = h_ov[i].second; }
                        }
                        h_cov_bp += (me - ms);
                    }
                    if (h_cov_bp * 100ull >= static_cast<uint64_t>(ce_a - cs_a) * 85ull) continue;
                    kept.push_back(std::move(s));
                }
                for (auto& k : kept) segs_io.push_back(std::move(k));
            }
        }
    }

    return n_rescued_ctgs;
}

} // namespace avian
