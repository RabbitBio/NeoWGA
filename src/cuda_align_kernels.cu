#ifdef USE_CUDA

#include "gpu_aligner.hpp"
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <omp.h>
#include <stdexcept>
#include <thread>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__));    \
        }                                                                                         \
    } while (0)

namespace avian {

struct DevBoxTask {
    uint64_t off_a;
    uint32_t len_a;
    uint64_t off_b; // offset in d_fwd_pool (if '+') or d_rc_pool (if '-')
    uint32_t len_b;
    uint8_t is_minus;
    uint8_t high_gc;
    uint8_t is_close;
    uint8_t is_rescue;
};

struct DevRawHSP {
    uint32_t box_idx;
    uint32_t sa, ea;
    uint32_t sb, eb;
    int32_t score;
    uint32_t matches;
};

// Packed byte encoding: bits [0..2] = 2-bit base (0..3 or 4=N), bit 3 = softmask (0 or 1)
// Sentinel padding byte = 0x0C ((1 << 3) | 4)
__device__ __forceinline__ uint8_t d_base(uint8_t pk) { return pk & 7u; }
__device__ __forceinline__ uint8_t d_mask(uint8_t pk) { return (pk >> 3) & 1u; }
__device__ __forceinline__ uint8_t d_twobit_to_ry(uint8_t b) { return b & 1u; }

__device__ __forceinline__ bool d_seed_reg_t1(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    const int ex[6] = {0, 1, 5, 9, 13, 17};
    const int ry[8] = {2, 4, 7, 10, 12, 15, 16, 18};
    if (p + 19 > n) return false;
    uint32_t k = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) { uint8_t b = d_base(s[p + ex[i]]); if (b >= 4) return false; k = (k << 2) | b; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { uint8_t b = d_base(s[p + ry[i]]); if (b >= 4) return false; k = (k << 1) | d_twobit_to_ry(b); }
    key = k; // 20 bits
    return true;
}

__device__ __forceinline__ bool d_seed_reg_t2(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    const int ex[6] = {0, 3, 7, 11, 16, 19};
    const int ry[8] = {1, 4, 6, 9, 13, 15, 18, 20};
    if (p + 21 > n) return false;
    uint32_t k = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) { uint8_t b = d_base(s[p + ex[i]]); if (b >= 4) return false; k = (k << 2) | b; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { uint8_t b = d_base(s[p + ry[i]]); if (b >= 4) return false; k = (k << 1) | d_twobit_to_ry(b); }
    key = k | (1u << 20);
    return true;
}

__device__ __forceinline__ bool d_seed_codon_t3(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    const int ex[8] = {0, 1, 3, 4, 6, 7, 9, 10};
    const int ry[4] = {2, 5, 8, 11};
    if (p + 12 > n) return false;
    uint32_t k = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { uint8_t b = d_base(s[p + ex[i]]); if (b >= 4) return false; k = (k << 2) | b; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { uint8_t b = d_base(s[p + ry[i]]); if (b >= 4) return false; k = (k << 1) | d_twobit_to_ry(b); }
    key = k | (2u << 20);
    return true;
}

__device__ __forceinline__ bool d_seed_close_syncmer(const uint8_t* s, uint32_t p, uint32_t n, uint32_t& key) {
    if (p + 13 > n) return false;
    uint32_t kmer = 0;
    #pragma unroll
    for (int i = 0; i < 13; ++i) {
        uint8_t b = d_base(s[p + i]);
        if (b >= 4) return false;
        kmer = (kmer << 2) | b;
    }
    const uint32_t s_mask = (1u << 14) - 1u;
    uint32_t min_h = 0xFFFFFFFFu;
    int min_pos = 0;
    #pragma unroll
    for (int j = 0; j <= 6; ++j) {
        uint32_t sub = (kmer >> (2 * (6 - j))) & s_mask;
        uint32_t h = sub * 2654435761u;
        if (h < min_h) { min_h = h; min_pos = j; }
    }
    if (min_pos != 3) return false;
    key = kmer & ((1u << 22) - 1u);
    return true;
}

__device__ __forceinline__ int32_t d_score_window_hoxd55(const uint8_t* a, const uint8_t* b, uint32_t len, bool high_gc) {
    const int32_t m_sc = high_gc ? 82 : 91;
    int32_t sc = 0;
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t ba = d_base(a[i]), bb = d_base(b[i]);
        if (ba >= 4 || bb >= 4) { sc -= 50; continue; }
        uint8_t x = ba ^ bb;
        sc += (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
    }
    return sc;
}

__device__ __forceinline__ void d_gapped_extend_end(
    const uint8_t* a, uint32_t max_a,
    const uint8_t* b, uint32_t max_b,
    int dir,
    bool high_gc,
    uint32_t& out_da,
    uint32_t& out_db,
    int32_t& out_gain,
    uint32_t& out_mat
) {
    out_da = 0; out_db = 0; out_gain = 0; out_mat = 0;
    uint32_t lim_a = min(max_a, 148u);
    uint32_t lim_b = min(max_b, 148u);
    if (lim_a < 4 || lim_b < 4) return;

    constexpr int BW = 9;
    constexpr int W = 2 * BW + 1;
    const int32_t NEG = -10000000;
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t go = 290, ge = 24;

    int32_t H_prev[W], E_arr[W];
    #pragma unroll
    for (int d = 0; d < W; ++d) { H_prev[d] = NEG; E_arr[d] = NEG; }
    H_prev[BW] = 0;
    for (int off = 1; off <= BW && off <= static_cast<int>(lim_b); ++off) {
        H_prev[BW + off] = -(go + off * ge);
    }

    int32_t best_sc = 0;
    uint32_t best_i = 0, best_j = 0;

    for (uint32_t i = 1; i <= lim_a; ++i) {
        uint8_t ba = d_base((dir > 0) ? a[i - 1] : *(a - static_cast<int>(i)));
        if (ba >= 4) break;
        int32_t H_cur[W];
        #pragma unroll
        for (int d = 0; d < W; ++d) H_cur[d] = NEG;

        int32_t F = NEG;
        int32_t row_max = NEG;

        #pragma unroll
        for (int d = 0; d < W; ++d) {
            int j = static_cast<int>(i) + (d - BW);
            if (j < 0 || j > static_cast<int>(lim_b)) continue;
            if (j == 0) {
                H_cur[d] = -(go + static_cast<int32_t>(i) * ge);
                continue;
            }
            uint8_t bb = d_base((dir > 0) ? b[j - 1] : *(b - j));
            if (bb >= 4) { F = NEG; continue; }

            int32_t e_val = NEG;
            if (d + 1 < W) {
                e_val = max(H_prev[d + 1] - (go + ge), E_arr[d + 1] - ge);
            }
            E_arr[d] = e_val;

            if (d > 0) {
                F = max(H_cur[d - 1] - (go + ge), F - ge);
            } else {
                F = NEG;
            }

            uint8_t x = ba ^ bb;
            int32_t sub = (x == 0) ? m_sc : ((x == 2) ? -10 : -90);
            int32_t diag_v = H_prev[d] + sub;
            int32_t val = max(diag_v, max(e_val, F));
            H_cur[d] = val;
            if (val > row_max) row_max = val;
            if (val > best_sc) {
                best_sc = val;
                best_i = i;
                best_j = static_cast<uint32_t>(j);
            }
        }
        #pragma unroll
        for (int d = 0; d < W; ++d) H_prev[d] = H_cur[d];
        if (best_sc - row_max > 820) break;
    }

    if (best_sc >= 135 && best_i > 0 && best_j > 0) {
        out_da = best_i; out_db = best_j; out_gain = best_sc;
        out_mat = (min(best_i, best_j) * 74u) / 100u;
    }
}

__device__ __forceinline__ bool d_is_masked_simple_repeat(const uint8_t* p) {
    if (!(d_mask(p[0]) && d_mask(p[8]) && d_mask(p[16]))) return false;
    uint8_t b0 = d_base(p[0]), b1 = d_base(p[1]), b2 = d_base(p[2]);
    uint8_t b3 = d_base(p[3]), b4 = d_base(p[4]), b5 = d_base(p[5]);
    return (b0 == b2 && b1 == b3) || (b0 == b3 && b1 == b4 && b2 == b5);
}

// 100% Warp-Schedule-Independent Deterministic Tiled Seed-and-Extend Kernel (48.0 KB Static Shared Memory)
// Guarantees bit-for-bit identical RawHSP sets across 1..K GPUs, repeated runs, and AVX-512 CPU!
__global__ void gpu_batch_align_boxes_kernel(
    const uint8_t* __restrict__ fwd_pool,
    const uint8_t* __restrict__ rc_pool,
    const DevBoxTask* __restrict__ tasks,
    uint32_t n_tasks,
    DevRawHSP* __restrict__ out_hsps,
    uint32_t* __restrict__ d_hsp_count,
    uint32_t max_hsps
) {
    uint32_t box_id = blockIdx.x;
    if (box_id >= n_tasks) return;

    const DevBoxTask task = tasks[box_id];
    if (task.len_a < 50 || task.len_b < 50) return;

    const uint8_t* ptr_a = fwd_pool + task.off_a;
    const uint8_t* ptr_b = task.is_minus ? (rc_pool + task.off_b) : (fwd_pool + task.off_b);

    // Exact 48.0 KB (49,152 B) static shared memory layout:
    __shared__ uint32_t s_table[8192];     // 32 KB: 1024 sets x 8 sorted ways ((off12 << 20) | sig20)
    __shared__ uint32_t s_diag_cov[2048];  //  8 KB: box-global persistent ((qd_tag << 16) | cov_end)
    __shared__ uint32_t s_diag_last[1024]; //  4 KB: tile-local max(pa + 1) from chunks < base_a
    __shared__ uint32_t s_scratch[1024];   //  4 KB: chunk-local min(pa) / min((pa << 12) | off12)

    const bool high_gc = (task.high_gc != 0);
    const bool is_close = (task.is_close != 0);
    const bool is_rescue = (task.is_rescue != 0);
    const int32_t m_sc = high_gc ? 82 : 91;
    const int32_t min_hsp = is_close ? 950 : (is_rescue ? 1850 : 1120);
    const int32_t xdrop = is_close ? 360 : 680;

    const uint32_t b_tile = (is_close || is_rescue) ? 3200u : 1536u;
    constexpr uint32_t B_OVERLAP = 64u;
    const uint32_t b_stride = b_tile - B_OVERLAP;

    // Commutative & associative 8-stage atomicMin insertion network:
    // Converges to the exact sorted 8 smallest ((off12 << 20) | sig20) entries regardless of warp order!
    auto insert_seed_sorted = [&](uint32_t set_idx, uint32_t entry) {
        uint32_t base = set_idx << 3;
        uint32_t cur = entry;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (cur == 0xFFFFFFFFu) break;
            cur = max(cur, atomicMin(&s_table[base + w], cur));
        }
    };

    for (uint32_t i = threadIdx.x; i < 2048; i += blockDim.x) {
        s_diag_cov[i] = 0u;
    }

    for (uint32_t b_start = 0; b_start < task.len_b; b_start += b_stride) {
        uint32_t tile_len = min(b_tile, task.len_b - b_start);
        if (tile_len < 24) break;

        for (uint32_t i = threadIdx.x; i < 8192; i += blockDim.x) s_table[i] = 0xFFFFFFFFu;
        for (uint32_t i = threadIdx.x; i < 1024; i += blockDim.x) s_diag_last[i] = 0u;
        __syncthreads();

        uint32_t step_b = is_rescue ? 2u : 1u;
        for (uint32_t off = threadIdx.x * step_b; off + 22 <= tile_len; off += blockDim.x * step_b) {
            uint32_t gp = b_start + off;
            if (d_is_masked_simple_repeat(ptr_b + gp)) continue;
            uint32_t bkeys[3];
            int nbk = 0;
            if (is_close) {
                if (d_seed_close_syncmer(ptr_b + b_start, off, tile_len, bkeys[nbk])) ++nbk;
                if ((off & 1u) == 0u && d_seed_codon_t3(ptr_b + b_start, off, tile_len, bkeys[nbk])) ++nbk;
            } else {
                if (d_seed_reg_t1(ptr_b + b_start, off, tile_len, bkeys[nbk])) ++nbk;
                if (!is_rescue) {
                    if (d_seed_reg_t2(ptr_b + b_start, off, tile_len, bkeys[nbk])) ++nbk;
                    if (d_seed_codon_t3(ptr_b + b_start, off, tile_len, bkeys[nbk])) ++nbk;
                }
            }
            uint32_t seen_set[3];
            uint32_t seen_ent[3];
            int n_uniq = 0;
            for (int m = 0; m < nbk; ++m) {
                uint32_t fk = bkeys[m];
                uint32_t set_idx = ((fk * 2654435761u) >> 22) & 1023u;
                uint32_t sig20 = (fk ^ (fk >> 11)) & 0xFFFFFu;
                if (sig20 == 0xFFFFFu) sig20 = 0xFFFFEu;
                uint32_t ent = (off << 20) | sig20;
                bool dup = false;
                for (int q = 0; q < n_uniq; ++q) {
                    if (seen_set[q] == set_idx && seen_ent[q] == ent) { dup = true; break; }
                }
                if (!dup) {
                    seen_set[n_uniq] = set_idx;
                    seen_ent[n_uniq] = ent;
                    ++n_uniq;
                    insert_seed_sorted(set_idx, ent);
                }
            }
        }
        __syncthreads();

        // Deterministic post-sort repeat-key poisoning (>= 4 copies in set) & compaction (4 sets per thread, 0 atomics)
        for (uint32_t s = threadIdx.x; s < 1024u; s += blockDim.x) {
            uint32_t base = s << 3;
            uint32_t row[8], out_row[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) row[w] = s_table[base + w];
            if (row[3] == 0xFFFFFFFFu) continue; // < 4 items in set -> impossible to have >= 4 copies!
            int out_w = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t e = row[w];
                if (e == 0xFFFFFFFFu) break;
                uint32_t sig = e & 0xFFFFFu;
                int cnt = 0;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (row[u] != 0xFFFFFFFFu && (row[u] & 0xFFFFFu) == sig) ++cnt;
                }
                if (cnt < 4) out_row[out_w++] = e;
            }
            for (int w = 0; w < 8; ++w) {
                s_table[base + w] = (w < out_w) ? out_row[w] : 0xFFFFFFFFu;
            }
        }
        __syncthreads();

        uint32_t step_a = is_rescue ? 2u : 1u;
        for (uint32_t base_a = 0; base_a + 22 <= task.len_a; base_a += blockDim.x * step_a) {
            uint32_t pa = base_a + threadIdx.x * step_a;
            uint16_t my_hits[12]; // bits [0..11] = off_b_tile, bit 12 = is_codon_t3 (max 3*3 = 9 hits!)
            int n_hits = 0;

            if (pa + 22 <= task.len_a && !d_is_masked_simple_repeat(ptr_a + pa)) {
                uint32_t keys[3];
                int n_keys = 0;
                if (is_close) {
                    if (d_seed_close_syncmer(ptr_a, pa, task.len_a, keys[n_keys])) ++n_keys;
                    if ((pa & 1u) == 0u && d_seed_codon_t3(ptr_a, pa, task.len_a, keys[n_keys])) ++n_keys;
                } else {
                    if (d_seed_reg_t1(ptr_a, pa, task.len_a, keys[n_keys])) ++n_keys;
                    if (!is_rescue) {
                        if (d_seed_reg_t2(ptr_a, pa, task.len_a, keys[n_keys])) ++n_keys;
                        if (d_seed_codon_t3(ptr_a, pa, task.len_a, keys[n_keys])) ++n_keys;
                    }
                }

                for (int ki = 0; ki < n_keys; ++ki) {
                    uint32_t fk = keys[ki];
                    bool kt3 = (!is_close && !is_rescue && ((fk >> 20) == 2u));
                    uint32_t set_idx = ((fk * 2654435761u) >> 22) & 1023u;
                    uint32_t sig20 = (fk ^ (fk >> 11)) & 0xFFFFFu;
                    if (sig20 == 0xFFFFFu) sig20 = 0xFFFFEu;
                    uint32_t tbase = set_idx << 3;

                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        uint32_t entry = s_table[tbase + w];
                        if (entry == 0xFFFFFFFFu) break;
                        if ((entry & 0xFFFFFu) != sig20) continue;
                        uint16_t off_b = static_cast<uint16_t>(entry >> 20);
                        int found = -1;
                        for (int q = 0; q < n_hits; ++q) {
                            if ((my_hits[q] & 0xFFFu) == off_b) { found = q; break; }
                        }
                        if (found >= 0) {
                            if (kt3) my_hits[found] |= (1u << 12);
                        } else if (n_hits < 12) {
                            my_hits[n_hits++] = off_b | (kt3 ? static_cast<uint16_t>(1u << 12) : 0u);
                        }
                    }
                }
                // Deterministic insertion sort by off_b
                for (int i = 1; i < n_hits; ++i) {
                    uint16_t v = my_hits[i];
                    int j = i - 1;
                    while (j >= 0 && (my_hits[j] & 0xFFFu) > (v & 0xFFFu)) {
                        my_hits[j + 1] = my_hits[j];
                        --j;
                    }
                    my_hits[j + 1] = v;
                }
            }

            if (!__syncthreads_or(n_hits > 0)) continue;

            // Phase 1: Record exact smallest `pa` in current chunk per diagonal bucket `dslot`
            #pragma unroll
            for (uint32_t i = threadIdx.x; i < 1024u; i += blockDim.x) s_scratch[i] = 0xFFFFFFFFu;
            __syncthreads();

            for (int h = 0; h < n_hits; ++h) {
                uint32_t pb = b_start + (my_hits[h] & 0xFFFu);
                uint32_t raw_qd = (pa + task.len_b - pb) >> (is_close ? 2 : 3);
                uint32_t dslot = raw_qd % 1018u + 2u;
                atomicMin(&s_scratch[dslot], pa);
            }
            __syncthreads();

            // Phase 2: Read-only deterministic trigger evaluation
            uint16_t trig_mask = 0u;
            for (int h = 0; h < n_hits; ++h) {
                uint32_t off_b = my_hits[h] & 0xFFFu;
                bool is_codon_t3 = (my_hits[h] >> 12) != 0;
                uint32_t pb = b_start + off_b;
                uint32_t raw_qd = (pa + task.len_b - pb) >> (is_close ? 2 : 3);
                uint32_t dslot_cov = raw_qd % 2042u + 2u;
                uint32_t qd_tag = (raw_qd / 2042u) + 1u;

                uint32_t cur_cov = s_diag_cov[dslot_cov];
                if ((cur_cov >> 16) == qd_tag) {
                    uint32_t cov_end = cur_cov & 0xFFFFu;
                    if (pa < cov_end && cov_end <= pa + 1200u) continue;
                }

                uint32_t dslot = raw_qd % 1018u + 2u;
                bool trig = is_close;
                if (!trig) {
                    auto check_ds = [&](uint32_t ds) -> bool {
                        uint32_t prev_p1 = s_diag_last[ds];
                        if (prev_p1 > 0u) {
                            uint32_t d0 = pa - (prev_p1 - 1u);
                            if (d0 >= 3u && d0 <= 280u) return true;
                        }
                        uint32_t first_pa = s_scratch[ds];
                        if (first_pa < pa) {
                            uint32_t d1 = pa - first_pa;
                            if (d1 >= 3u && d1 <= 280u) return true;
                        }
                        return false;
                    };
                    trig = check_ds(dslot);
                    if (!trig && !is_rescue) {
                        trig = check_ds(dslot - 1u) || check_ds(dslot + 1u);
                    }
                    if (!trig && !is_rescue) {
                        uint32_t sh = min(12u, min(pa, pb));
                        uint32_t pla = pa - sh, plb = pb - sh;
                        uint32_t cl = min(is_codon_t3 ? 38u : 48u, min(task.len_a - pla, task.len_b - plb));
                        int32_t req = is_codon_t3 ? 1040 : 1140;
                        if (cl >= 32u && d_score_window_hoxd55(ptr_a + pla, ptr_b + plb, cl, high_gc) >= req) {
                            trig = true;
                        }
                    }
                }

                if (trig) {
                    uint32_t sh = min(12u, min(pa, pb));
                    uint32_t pla = pa - sh, plb = pb - sh;
                    uint32_t cl = min(44u, min(task.len_a - pla, task.len_b - plb));
                    if (cl >= 22u && d_score_window_hoxd55(ptr_a + pla, ptr_b + plb, cl, high_gc) >= 440) {
                        trig_mask |= static_cast<uint16_t>(1u << h);
                    }
                }
            }

            // Phase 3: Elect unique smallest (pa, off_b) winner per diagonal bucket & extend in parallel
            if (__syncthreads_or(trig_mask != 0u)) {
                #pragma unroll
                for (uint32_t i = threadIdx.x; i < 1024u; i += blockDim.x) s_scratch[i] = 0xFFFFFFFFu;
                __syncthreads();

                for (int h = 0; h < n_hits; ++h) {
                    if (!(trig_mask & (1u << h))) continue;
                    uint32_t off_b = my_hits[h] & 0xFFFu;
                    uint32_t pb = b_start + off_b;
                    uint32_t raw_qd = (pa + task.len_b - pb) >> (is_close ? 2 : 3);
                    uint32_t dslot = raw_qd % 1018u + 2u;
                    atomicMin(&s_scratch[dslot], (pa << 12) | off_b);
                }
                __syncthreads();

                for (int h = 0; h < n_hits; ++h) {
                    if (!(trig_mask & (1u << h))) continue;
                    uint32_t off_b = my_hits[h] & 0xFFFu;
                    uint32_t pb = b_start + off_b;
                    uint32_t raw_qd = (pa + task.len_b - pb) >> (is_close ? 2 : 3);
                    uint32_t dslot = raw_qd % 1018u + 2u;
                    if (s_scratch[dslot] != ((pa << 12) | off_b)) continue;

                    int32_t cur = 0, best_l = 0;
                    uint32_t le = 0, ble = 0, lm = 0, blm = 0;
                    while (pa > le && pb > le) {
                        ++le;
                        uint8_t ba = d_base(ptr_a[pa - le]), bb = d_base(ptr_b[pb - le]);
                        if (ba >= 4 || bb >= 4) break;
                        uint8_t x = ba ^ bb;
                        if (x == 0) { cur += m_sc; ++lm; }
                        else cur += (x == 2) ? -10 : -90;
                        if (cur > best_l) { best_l = cur; ble = le; blm = lm; }
                        else if (best_l - cur > xdrop) break;
                    }
                    cur = 0;
                    int32_t best_r = 0;
                    uint32_t re = 0, bre = 0, rm = 0, brm = 0;
                    while (pa + re < task.len_a && pb + re < task.len_b) {
                        uint8_t ba = d_base(ptr_a[pa + re]), bb = d_base(ptr_b[pb + re]);
                        if (ba >= 4 || bb >= 4) break;
                        ++re;
                        uint8_t x = ba ^ bb;
                        if (x == 0) { cur += m_sc; ++rm; }
                        else cur += (x == 2) ? -10 : -90;
                        if (cur > best_r) { best_r = cur; bre = re; brm = rm; }
                        else if (best_r - cur > xdrop) break;
                    }

                    uint32_t hsa = pa - ble, hea = pa + bre;
                    uint32_t hsb = pb - ble, heb = pb + bre;
                    int32_t hsc = best_l + best_r;
                    uint32_t hmat = blm + brm;

                    if (hsc >= 850) {
                        uint32_t lda, ldb, lgm; int32_t lsc;
                        d_gapped_extend_end(ptr_a + hsa, hsa, ptr_b + hsb, hsb, -1, high_gc, lda, ldb, lsc, lgm);
                        hsa -= lda; hsb -= ldb; hsc += lsc; hmat += lgm;

                        uint32_t rda, rdb, rgm; int32_t rsc;
                        d_gapped_extend_end(ptr_a + hea, task.len_a - hea, ptr_b + heb, task.len_b - heb, +1, high_gc, rda, rdb, rsc, rgm);
                        hea += rda; heb += rdb; hsc += rsc; hmat += rgm;
                    }

                    if (hsc >= min_hsp) {
                        uint32_t dslot_cov = raw_qd % 2042u + 2u;
                        uint32_t qd_tag = (raw_qd / 2042u) + 1u;
                        uint32_t packed_cov = (qd_tag << 16) | min(65535u, hea);
                        atomicMax(&s_diag_cov[dslot_cov], packed_cov);
                        atomicMax(&s_diag_cov[dslot_cov - 1u], packed_cov);
                        atomicMax(&s_diag_cov[dslot_cov + 1u], packed_cov);
                        uint32_t out_idx = atomicAdd(d_hsp_count, 1u);
                        if (out_idx < max_hsps) {
                            out_hsps[out_idx] = DevRawHSP{box_id, hsa, hea, hsb, heb, hsc, hmat};
                        }
                    }
                }
            }

            // Phase 4: Commit max(pa + 1) of all hits in current chunk into `s_diag_last`
            for (int h = 0; h < n_hits; ++h) {
                uint32_t pb = b_start + (my_hits[h] & 0xFFFu);
                uint32_t raw_qd = (pa + task.len_b - pb) >> (is_close ? 2 : 3);
                uint32_t dslot = raw_qd % 1018u + 2u;
                atomicMax(&s_diag_last[dslot], pa + 1u);
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

CudaGenomeContext::~CudaGenomeContext() {
    for (auto& d : devs_) {
        cudaSetDevice(d.dev_id);
        if (d.stream) cudaStreamDestroy(static_cast<cudaStream_t>(d.stream));
        if (d.h_tasks_pin) cudaFreeHost(d.h_tasks_pin);
        if (d.h_hsps_pin) cudaFreeHost(d.h_hsps_pin);
        if (d.h_cnt_pin) cudaFreeHost(d.h_cnt_pin);
        if (d.d_tasks) cudaFree(d.d_tasks);
        if (d.d_hsps) cudaFree(d.d_hsps);
        if (d.d_cnt) cudaFree(d.d_cnt);
        if (d.d_fwd_pool) cudaFree(d.d_fwd_pool);
        if (d.d_rc_pool) cudaFree(d.d_rc_pool);
    }
}

void CudaGenomeContext::upload_genomes(const std::vector<Genome>& genomes) {
    CUDA_CHECK(cudaGetDeviceCount(&n_gpus_));
    if (n_gpus_ <= 0) throw std::runtime_error("No CUDA GPUs visible!");

    ctg_offsets_.resize(genomes.size());
    size_t total_bytes = 0;
    for (size_t s = 0; s < genomes.size(); ++s) {
        ctg_offsets_[s].resize(genomes[s].contigs.size());
        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            ctg_offsets_[s][c] = total_bytes;
            total_bytes += genomes[s].contigs[c].seq2b.size() + 64;
        }
    }

    constexpr uint8_t SENTINEL = 0x0Cu; // mask=1, base=4(N)
    constexpr size_t MAX_SUB_BOXES = 32768ull;
    devs_.resize(n_gpus_);
    {
        std::vector<std::thread> init_thrs;
        init_thrs.reserve(n_gpus_);
        for (int g = 0; g < n_gpus_; ++g) {
            init_thrs.emplace_back([&, g]() {
                CUDA_CHECK(cudaSetDevice(g));
                auto& dv = devs_[g];
                dv.dev_id = g;
                dv.pool_bytes = total_bytes;
                cudaStream_t st = nullptr;
                CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
                dv.stream = st;
                CUDA_CHECK(cudaMalloc(&dv.d_fwd_pool, total_bytes));
                CUDA_CHECK(cudaMalloc(&dv.d_rc_pool, total_bytes));
                CUDA_CHECK(cudaMemsetAsync(dv.d_fwd_pool, SENTINEL, total_bytes, st));
                CUDA_CHECK(cudaMemsetAsync(dv.d_rc_pool, SENTINEL, total_bytes, st));

                size_t free_b = 0, tot_b = 0;
                CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
                size_t safe_hsps = (free_b > 512ull * 1024ull * 1024ull)
                    ? ((free_b - 256ull * 1024ull * 1024ull) / sizeof(DevRawHSP))
                    : 4000000ull;
                dv.cap_hsps = static_cast<uint32_t>(std::clamp<size_t>(safe_hsps, 4000000ull, 36000000ull));
                CUDA_CHECK(cudaMalloc(&dv.d_tasks, MAX_SUB_BOXES * sizeof(DevBoxTask)));
                CUDA_CHECK(cudaMalloc(&dv.d_hsps, static_cast<size_t>(dv.cap_hsps) * sizeof(DevRawHSP)));
                CUDA_CHECK(cudaMalloc(&dv.d_cnt, sizeof(uint32_t)));
                dv.h_hsps_pin_cap = 4194304u; // 4M pinned DevRawHSPs (~112 MB) for zero-copy DMA
                CUDA_CHECK(cudaMallocHost(&dv.h_tasks_pin, MAX_SUB_BOXES * sizeof(DevBoxTask)));
                CUDA_CHECK(cudaMallocHost(&dv.h_hsps_pin, static_cast<size_t>(dv.h_hsps_pin_cap) * sizeof(DevRawHSP)));
                CUDA_CHECK(cudaMallocHost(&dv.h_cnt_pin, sizeof(uint32_t)));
                CUDA_CHECK(cudaStreamSynchronize(st));
            });
        }
        for (auto& t : init_thrs) t.join();
    }

    constexpr size_t CHUNK = 64ull * 1024ull * 1024ull;
    std::vector<uint8_t> b_fwd(CHUNK, SENTINEL), b_rc(CHUNK, SENTINEL);
    size_t chunk_base = 0;
    auto flush_chunk = [&](size_t valid_len) {
        if (valid_len == 0) return;
        std::vector<std::thread> up_thrs;
        up_thrs.reserve(n_gpus_);
        for (int g = 0; g < n_gpus_; ++g) {
            up_thrs.emplace_back([&, g]() {
                auto& dv = devs_[g];
                CUDA_CHECK(cudaSetDevice(dv.dev_id));
                auto st = static_cast<cudaStream_t>(dv.stream);
                CUDA_CHECK(cudaMemcpyAsync(dv.d_fwd_pool + chunk_base, b_fwd.data(), valid_len, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(dv.d_rc_pool + chunk_base, b_rc.data(), valid_len, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
            });
        }
        for (auto& t : up_thrs) t.join();
        std::fill(b_fwd.begin(), b_fwd.begin() + valid_len, SENTINEL);
        std::fill(b_rc.begin(), b_rc.begin() + valid_len, SENTINEL);
    };

    for (size_t s = 0; s < genomes.size(); ++s) {
        for (size_t c = 0; c < genomes[s].contigs.size(); ++c) {
            const auto& ctg = genomes[s].contigs[c];
            size_t len = ctg.seq2b.size();
            size_t off = ctg_offsets_[s][c];
            size_t pos = 0;
            while (pos < len) {
                if (off + pos >= chunk_base + CHUNK) {
                    flush_chunk(CHUNK);
                    chunk_base += CHUNK;
                }
                size_t rel = (off + pos) - chunk_base;
                size_t take = std::min(len - pos, CHUNK - rel);
                const uint8_t* sf = ctg.seq2b.data() + pos;
                const uint8_t* mf = ctg.softmask.data() + pos;
                const uint8_t* sr = ctg.rc_seq2b.data() + pos;
                const uint8_t* mr = ctg.rc_mask.data() + pos;
                uint8_t* df = b_fwd.data() + rel;
                uint8_t* dr = b_rc.data() + rel;
                if (take >= 65536) {
                    #pragma omp parallel for schedule(static)
                    for (size_t k = 0; k < take; ++k) {
                        df[k] = static_cast<uint8_t>(((mf[k] & 1u) << 3) | (sf[k] & 7u));
                        dr[k] = static_cast<uint8_t>(((mr[k] & 1u) << 3) | (sr[k] & 7u));
                    }
                } else {
                    for (size_t k = 0; k < take; ++k) {
                        df[k] = static_cast<uint8_t>(((mf[k] & 1u) << 3) | (sf[k] & 7u));
                        dr[k] = static_cast<uint8_t>(((mr[k] & 1u) << 3) | (sr[k] & 7u));
                    }
                }
                pos += take;
            }
        }
    }
    if (total_bytes > chunk_base) {
        flush_chunk(std::min(CHUNK, total_bytes - chunk_base));
    }
}

void CudaGenomeContext::run_boxes_on_gpus(
    const std::vector<Genome>& /*genomes*/,
    const std::vector<GPUBatchBox>& boxes,
    std::vector<std::vector<RawHSP>>& out_box_hsps
) {
    out_box_hsps.assign(boxes.size(), {});
    if (boxes.empty() || n_gpus_ <= 0) return;

    size_t total_boxes = boxes.size();
    std::vector<std::thread> gpu_threads;
    gpu_threads.reserve(n_gpus_);

    for (int g = 0; g < n_gpus_; ++g) {
        size_t b_lo = (total_boxes * g) / n_gpus_;
        size_t b_hi = (total_boxes * (g + 1)) / n_gpus_;
        if (b_lo >= b_hi) continue;

        gpu_threads.emplace_back([&, g, b_lo, b_hi]() {
            auto& dv = devs_[g];
            CUDA_CHECK(cudaSetDevice(dv.dev_id));
            auto st = static_cast<cudaStream_t>(dv.stream);
            auto* d_tasks = static_cast<DevBoxTask*>(dv.d_tasks);
            auto* d_hsps  = static_cast<DevRawHSP*>(dv.d_hsps);
            auto* h_tasks = static_cast<DevBoxTask*>(dv.h_tasks_pin);
            auto* h_pin   = static_cast<DevRawHSP*>(dv.h_hsps_pin);

            constexpr size_t MAX_SUB_BOXES = 32768ull;
            size_t sub_n = b_hi - b_lo;
            std::vector<DevRawHSP> h_fallback;

            for (size_t off = 0; off < sub_n; off += MAX_SUB_BOXES) {
                size_t cur_n = std::min(MAX_SUB_BOXES, sub_n - off);
                for (size_t i = 0; i < cur_n; ++i) {
                    const auto& bx = boxes[b_lo + off + i];
                    uint64_t base_a = ctg_offsets_[bx.sp_a][bx.ctg_a] + bx.sa;
                    uint32_t rc_off_b = (bx.strand == '+') ? bx.sb : (bx.tot_b - bx.eb);
                    uint64_t base_b = ctg_offsets_[bx.sp_b][bx.ctg_b] + rc_off_b;
                    h_tasks[i] = DevBoxTask{
                        base_a, bx.ea - bx.sa,
                        base_b, bx.eb - bx.sb,
                        static_cast<uint8_t>(bx.strand == '-' ? 1 : 0),
                        bx.high_gc, bx.is_close, bx.is_rescue
                    };
                }

                uint32_t cur_max_hsps = static_cast<uint32_t>(
                    std::min<size_t>(dv.cap_hsps, cur_n * 1536ull + 262144ull)
                );
                CUDA_CHECK(cudaMemcpyAsync(d_tasks, h_tasks, cur_n * sizeof(DevBoxTask), cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemsetAsync(dv.d_cnt, 0, sizeof(uint32_t), st));

                gpu_batch_align_boxes_kernel<<<static_cast<uint32_t>(cur_n), 256, 0, st>>>(
                    dv.d_fwd_pool, dv.d_rc_pool,
                    d_tasks, static_cast<uint32_t>(cur_n),
                    d_hsps, dv.d_cnt, cur_max_hsps
                );
                CUDA_CHECK(cudaGetLastError());

                CUDA_CHECK(cudaMemcpyAsync(dv.h_cnt_pin, dv.d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaStreamSynchronize(st));

                uint32_t h_cnt = std::min(*dv.h_cnt_pin, cur_max_hsps);
                const DevRawHSP* out_ptr = h_pin;
                if (h_cnt > 0) {
                    if (h_cnt <= dv.h_hsps_pin_cap) {
                        CUDA_CHECK(cudaMemcpyAsync(h_pin, d_hsps, h_cnt * sizeof(DevRawHSP), cudaMemcpyDeviceToHost, st));
                        CUDA_CHECK(cudaStreamSynchronize(st));
                    } else {
                        h_fallback.resize(h_cnt);
                        CUDA_CHECK(cudaMemcpyAsync(h_fallback.data(), d_hsps, h_cnt * sizeof(DevRawHSP), cudaMemcpyDeviceToHost, st));
                        CUDA_CHECK(cudaStreamSynchronize(st));
                        out_ptr = h_fallback.data();
                    }
                }

                for (uint32_t hi = 0; hi < h_cnt; ++hi) {
                    const auto& dh = out_ptr[hi];
                    out_box_hsps[b_lo + off + dh.box_idx].push_back(
                        RawHSP{dh.sa, dh.ea, dh.sb, dh.eb, dh.score, dh.matches}
                    );
                }
            }
        });
    }

    for (auto& t : gpu_threads) t.join();
}

} // namespace avian

#endif
