#pragma once

// ============================================================================
// NeoWGA v4.0 — Arbitrary-N Species / Row Bitsets
//
// Flat word-array bitsets sized to ceil(N / 64) words per entry, so species-set
// algebra (disjointness, subset, popcount of set differences) is exact for any
// number of genomes (N = 10, 48, 363, 10,000+). Replaces every `uint64_t`
// `1ULL << sp` mask that previously capped cross-clade logic at N <= 64.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace avian {

// Contiguous arena of `n` fixed-width bitsets (`W` 64-bit words each).
struct SpeciesBitsetArena {
    size_t W = 1;
    size_t n = 0;
    std::vector<uint64_t> words;

    void init(size_t n_entries, size_t n_bits) {
        W = std::max<size_t>(1u, (n_bits + 63u) >> 6);
        n = n_entries;
        words.assign(n * W, 0ULL);
    }
    inline uint64_t*       row(size_t i) noexcept       { return words.data() + i * W; }
    inline const uint64_t* row(size_t i) const noexcept { return words.data() + i * W; }

    inline void set(size_t i, size_t bit) noexcept { row(i)[bit >> 6] |= (1ULL << (bit & 63u)); }
    inline bool test(size_t i, size_t bit) const noexcept { return (row(i)[bit >> 6] >> (bit & 63u)) & 1ULL; }

    inline bool any(size_t i) const noexcept {
        const uint64_t* a = row(i);
        for (size_t k = 0; k < W; ++k) if (a[k]) return true;
        return false;
    }
    inline uint32_t popcount(size_t i) const noexcept {
        const uint64_t* a = row(i);
        uint32_t c = 0u;
        for (size_t k = 0; k < W; ++k) c += static_cast<uint32_t>(__builtin_popcountll(a[k]));
        return c;
    }
    inline void copy_row(size_t dst, const SpeciesBitsetArena& src, size_t j) noexcept {
        std::copy(src.row(j), src.row(j) + W, row(dst));
    }
    // (this[i] & o[j]) != 0
    inline bool intersects(size_t i, const SpeciesBitsetArena& o, size_t j) const noexcept {
        const uint64_t* a = row(i); const uint64_t* b = o.row(j);
        for (size_t k = 0; k < W; ++k) if (a[k] & b[k]) return true;
        return false;
    }
    // (this[i] & ~o[j]) == 0
    inline bool subset_of(size_t i, const SpeciesBitsetArena& o, size_t j) const noexcept {
        const uint64_t* a = row(i); const uint64_t* b = o.row(j);
        for (size_t k = 0; k < W; ++k) if (a[k] & ~b[k]) return false;
        return true;
    }
    // popcount(this[i] & ~o[j])
    inline uint32_t popcount_andnot(size_t i, const SpeciesBitsetArena& o, size_t j) const noexcept {
        const uint64_t* a = row(i); const uint64_t* b = o.row(j);
        uint32_t c = 0u;
        for (size_t k = 0; k < W; ++k) c += static_cast<uint32_t>(__builtin_popcountll(a[k] & ~b[k]));
        return c;
    }
};

// Single dynamic bitset (used for per-column row-membership masks inside a POG).
struct DynBitset {
    std::vector<uint64_t> w;
    void reset(size_t n_bits) { w.assign(std::max<size_t>(1u, (n_bits + 63u) >> 6), 0ULL); }
    inline void set(size_t b) noexcept { w[b >> 6] |= (1ULL << (b & 63u)); }
    inline uint32_t popcount_xor(const DynBitset& o) const noexcept {
        uint32_t c = 0u;
        const size_t K = std::min(w.size(), o.w.size());
        for (size_t k = 0; k < K; ++k) c += static_cast<uint32_t>(__builtin_popcountll(w[k] ^ o.w[k]));
        return c;
    }
};

} // namespace avian
