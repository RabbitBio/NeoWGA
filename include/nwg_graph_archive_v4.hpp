#pragma once

// ============================================================================
// NeoWGA v4.0 — Stage 3B: Bidirected Variation/Homology Graph Archive (`.nwg`)
//
// Binary Layout (`NWGA4G01` ... `NWGA4FTR`):
//   1. Header: magic `"NWGA4G01"`, canonical species metadata (`name`, `clade`,
//      `is_draft`, `total_bp`, `AssemblyQCProfile`), contig names & lengths.
//   2. OpenMP Parallel `ZSTD`-Compressed Graph Chunks (`<= 512 LocusGraphV4`s/chunk):
//      - `HomologyNodeV4`s: homologous merged columns (`P_ij >= 0.50`, carrying
//        calibrated confidence digits `'5'..'9'` and ancestral root base `anc_cons2b`)
//        AND parallel unaligned non-homologous bubble walks (`is_homologous_block = false`,
//        `P_ij < 0.50`, preserved losslessly for `GFA v1.1` graph walks while NEVER
//        emitted as false substitution columns in MAF!).
//      - Multi-copy `AlleleWalkRowV4`s (`copy_rank = 0..2`) for native `1-to-many`
//        co-ortholog homology!
//      - Explicit `GraphEdgeV4` topology linking homologous stems & parallel bubbles.
//   3. 2D Coordinate Jump Directory + Sorted `NwgIndexEntry` Table (`< 5 ms` random
//      locus query in either MAF or `GFA v1.1`!).
//   4. 48-Byte Footer `"NWGA4FTR"`.
// ============================================================================

#include "nwa_archive.hpp"
#include "quotient_graph_v4.hpp"

namespace avian {

struct AlleleWalkRowV4 {
    uint16_t    sp        = 0;
    uint32_t    ctg       = 0;
    uint32_t    fwd_start = 0;
    uint32_t    fwd_end   = 0;
    char        strand    = '+';
    uint8_t     copy_rank = 0; // `0` = primary ortholog, `1..2` = co-ortholog copy
    std::string gapped_seq;    // length == `node.n_cols`
};

struct HomologyNodeV4 {
    uint32_t    node_id             = 0;
    bool        is_homologous_block = true; // `false` = P < 0.50 non-homologous bubble branch
    int32_t     score               = 0;
    uint32_t    n_cols              = 0;
    uint32_t    conserved_cols      = 0;
    std::string conf_digits;                // `'0'..'9'` per column (`length == n_cols`)
    std::vector<uint8_t> anc_cons2b;        // `0..4` ancestral root consensus per column
    std::vector<AlleleWalkRowV4> rows;
};

struct GraphEdgeV4 {
    uint32_t src_node    = 0;
    uint32_t dst_node    = 0;
    uint16_t walk_weight = 1;
    uint8_t  is_bubble   = 0;
};

struct LocusGraphV4 {
    uint32_t                    locus_id = 0;
    std::vector<HomologyNodeV4> nodes;
    std::vector<GraphEdgeV4>    edges;
};

#pragma pack(push, 1)
struct NwgIndexEntry {
    uint16_t sp;
    uint16_t graph_in_chunk;
    uint16_t node_in_graph;
    uint16_t flags; // bit 0: is_homologous_block, bits 3..1: copy_rank
    uint32_t ctg;
    uint32_t fwd_start;
    uint32_t fwd_end;
    uint32_t chunk_id;
};

struct NwgChunkMeta {
    uint64_t byte_offset;
    uint32_t comp_size;
    uint32_t raw_size;
    uint16_t n_graphs;
    uint8_t  codec; // 0 = raw 2bit+RLE, 1 = ZSTD
    uint8_t  pad = 0;
};

struct NwgFooter {
    uint64_t chunk_dir_offset;
    uint64_t num_chunks;
    uint64_t ctg_range_dir_offset;
    uint64_t index_offset;
    uint64_t num_index_entries;
    char     magic[8]; // "NWGA4FTR"
};
#pragma pack(pop)

inline bool nwg_idx_less(const NwgIndexEntry& a, const NwgIndexEntry& b) noexcept {
    if (a.sp != b.sp) return a.sp < b.sp;
    if (a.ctg != b.ctg) return a.ctg < b.ctg;
    if (a.fwd_start != b.fwd_start) return a.fwd_start < b.fwd_start;
    if (a.fwd_end != b.fwd_end) return a.fwd_end < b.fwd_end;
    if (a.chunk_id != b.chunk_id) return a.chunk_id < b.chunk_id;
    if (a.graph_in_chunk != b.graph_in_chunk) return a.graph_in_chunk < b.graph_in_chunk;
    return a.node_in_graph < b.node_in_graph;
}

inline bool is_nwg_archive_file(const std::string& path) noexcept {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8]{};
    size_t nr = std::fread(magic, 1, 8, fp);
    std::fclose(fp);
    return (nr == 8 && std::memcmp(magic, "NWGA4G01", 8) == 0);
}

// Lossless binary encoder for a chunk of `LocusGraphV4`s
inline void encode_nwg_raw_chunk(const std::vector<LocusGraphV4>& graphs, std::vector<uint8_t>& out_raw) {
    out_raw.clear();
    out_raw.reserve(graphs.size() * 512u + 64u);
    append_uvarint(out_raw, graphs.size());

    std::vector<uint32_t> n_locs;
    for (const auto& g : graphs) {
        append_uvarint(out_raw, g.locus_id);
        append_uvarint(out_raw, g.nodes.size());
        append_uvarint(out_raw, g.edges.size());

        for (const auto& nd : g.nodes) {
            uint64_t zz_sc = (nd.score >= 0)
                ? (static_cast<uint64_t>(nd.score) << 1)
                : ((static_cast<uint64_t>(-nd.score) << 1) | 1ULL);
            append_uvarint(out_raw, zz_sc);
            append_uvarint(out_raw, nd.is_homologous_block ? 1ULL : 0ULL);
            append_uvarint(out_raw, nd.n_cols);
            append_uvarint(out_raw, nd.conserved_cols);

            // RLE encode `conf_digits` (`length == n_cols` or 0)
            if (nd.conf_digits.size() == nd.n_cols && nd.n_cols > 0u) {
                append_uvarint(out_raw, 1ULL);
                size_t c = 0;
                while (c < nd.n_cols) {
                    char ch = nd.conf_digits[c];
                    size_t c1 = c + 1u;
                    while (c1 < nd.n_cols && nd.conf_digits[c1] == ch) ++c1;
                    uint8_t d = (ch >= '0' && ch <= '9') ? static_cast<uint8_t>(ch - '0') : 8u;
                    append_uvarint(out_raw, ((c1 - c) << 4) | d);
                    c = c1;
                }
            } else {
                append_uvarint(out_raw, 0ULL);
            }

            // Pack `anc_cons2b` (`3` bits/col -> 2 cols/byte) if present
            if (nd.anc_cons2b.size() == nd.n_cols && nd.n_cols > 0u) {
                append_uvarint(out_raw, 1ULL);
                size_t nb = (nd.n_cols + 1u) >> 1;
                size_t p0 = out_raw.size();
                out_raw.resize(p0 + nb, 0u);
                for (size_t c = 0; c < nd.n_cols; ++c) {
                    uint8_t v = std::min<uint8_t>(4u, nd.anc_cons2b[c]);
                    out_raw[p0 + (c >> 1)] |= static_cast<uint8_t>(v << ((c & 1u) << 2));
                }
            } else {
                append_uvarint(out_raw, 0ULL);
            }

            append_uvarint(out_raw, nd.rows.size());
            for (const auto& r : nd.rows) {
                uint32_t sz = r.fwd_end - r.fwd_start;
                uint64_t sp_pack = (static_cast<uint64_t>(r.sp) << 4) |
                                   (static_cast<uint64_t>(r.copy_rank & 7u) << 1) |
                                   (r.strand == '-' ? 1ULL : 0ULL);
                append_uvarint(out_raw, sp_pack);
                append_uvarint(out_raw, r.ctg);
                append_uvarint(out_raw, r.fwd_start);
                append_uvarint(out_raw, sz);

                const std::string& gs = r.gapped_seq;
                const size_t nc = gs.size();
                size_t col = 0;
                while (true) {
                    size_t b0 = col;
                    while (col < nc && gs[col] != '-') ++col;
                    append_uvarint(out_raw, col - b0);
                    if (col >= nc) break;
                    size_t g0 = col;
                    while (col < nc && gs[col] == '-') ++col;
                    append_uvarint(out_raw, col - g0);
                    if (col >= nc) break;
                }

                size_t pbytes = (sz + 3u) >> 2;
                size_t bpos = out_raw.size();
                out_raw.resize(bpos + pbytes, 0u);
                uint8_t* dst = out_raw.data() + bpos;
                n_locs.clear();
                uint32_t u_idx = 0u;
                for (size_t c = 0; c < nc; ++c) {
                    char ch = gs[c];
                    if (ch == '-') continue;
                    uint8_t b2 = char_to_2bit(ch);
                    if (b2 >= 4u) {
                        n_locs.push_back(u_idx);
                        b2 = 0u;
                    }
                    dst[u_idx >> 2] |= static_cast<uint8_t>(b2 << ((u_idx & 3u) << 1));
                    ++u_idx;
                }
                append_uvarint(out_raw, n_locs.size());
                uint32_t prev_n = 0u;
                for (uint32_t nl : n_locs) {
                    append_uvarint(out_raw, nl - prev_n);
                    prev_n = nl;
                }
            }
        }

        for (const auto& ed : g.edges) {
            append_uvarint(out_raw, ed.src_node);
            append_uvarint(out_raw, ed.dst_node);
            append_uvarint(out_raw, (static_cast<uint64_t>(ed.walk_weight) << 1) | (ed.is_bubble & 1u));
        }
    }
}

inline void decode_nwg_raw_chunk(
    const unsigned char* raw_data,
    size_t raw_len,
    std::vector<LocusGraphV4>& out_graphs
) {
    out_graphs.clear();
    const unsigned char* p = raw_data;
    const unsigned char* end = raw_data + raw_len;
    if (p >= end) return;

    uint64_t n_graphs = decode_uvarint(p, end);
    out_graphs.resize(static_cast<size_t>(n_graphs));
    std::vector<uint8_t> n_mask;

    for (size_t gi = 0; gi < n_graphs && p < end; ++gi) {
        auto& g = out_graphs[gi];
        g.locus_id = static_cast<uint32_t>(decode_uvarint(p, end));
        uint64_t n_nodes = decode_uvarint(p, end);
        uint64_t n_edges = decode_uvarint(p, end);
        g.nodes.resize(static_cast<size_t>(n_nodes));
        g.edges.resize(static_cast<size_t>(n_edges));

        for (size_t ni = 0; ni < n_nodes && p < end; ++ni) {
            auto& nd = g.nodes[ni];
            nd.node_id = static_cast<uint32_t>(ni);
            uint64_t zz_sc = decode_uvarint(p, end);
            nd.score = (zz_sc & 1ULL) ? -static_cast<int32_t>(zz_sc >> 1) : static_cast<int32_t>(zz_sc >> 1);
            nd.is_homologous_block = (decode_uvarint(p, end) != 0ULL);
            nd.n_cols = static_cast<uint32_t>(decode_uvarint(p, end));
            nd.conserved_cols = static_cast<uint32_t>(decode_uvarint(p, end));

            uint64_t has_conf = decode_uvarint(p, end);
            if (has_conf) {
                nd.conf_digits.clear();
                nd.conf_digits.reserve(nd.n_cols);
                while (nd.conf_digits.size() < nd.n_cols && p < end) {
                    uint64_t v = decode_uvarint(p, end);
                    size_t rl = static_cast<size_t>(v >> 4);
                    char ch = static_cast<char>('0' + (v & 0xFu));
                    nd.conf_digits.append(std::min<size_t>(rl, nd.n_cols - nd.conf_digits.size()), ch);
                }
            }
            uint64_t has_anc = decode_uvarint(p, end);
            if (has_anc) {
                size_t nb = (nd.n_cols + 1u) >> 1;
                nd.anc_cons2b.resize(nd.n_cols, 4u);
                if (static_cast<size_t>(end - p) >= nb) {
                    for (size_t c = 0; c < nd.n_cols; ++c) {
                        nd.anc_cons2b[c] = (p[c >> 1] >> ((c & 1u) << 2)) & 0xFu;
                    }
                    p += nb;
                }
            }

            uint64_t n_rows = decode_uvarint(p, end);
            nd.rows.resize(static_cast<size_t>(n_rows));
            for (size_t ri = 0; ri < n_rows && p < end; ++ri) {
                auto& r = nd.rows[ri];
                uint64_t sp_pack = decode_uvarint(p, end);
                r.sp        = static_cast<uint16_t>(sp_pack >> 4);
                r.copy_rank = static_cast<uint8_t>((sp_pack >> 1) & 7u);
                r.strand    = (sp_pack & 1ULL) ? '-' : '+';
                r.ctg       = static_cast<uint32_t>(decode_uvarint(p, end));
                r.fwd_start = static_cast<uint32_t>(decode_uvarint(p, end));
                uint32_t sz = static_cast<uint32_t>(decode_uvarint(p, end));
                r.fwd_end   = r.fwd_start + sz;

                r.gapped_seq.assign(nd.n_cols, '-');
                size_t col = 0;
                while (col < nd.n_cols && p < end) {
                    size_t b_run = static_cast<size_t>(decode_uvarint(p, end));
                    for (size_t k = 0; k < b_run && col < nd.n_cols; ++k) r.gapped_seq[col++] = 'A';
                    if (col >= nd.n_cols) break;
                    size_t g_run = static_cast<size_t>(decode_uvarint(p, end));
                    col = std::min<size_t>(nd.n_cols, col + g_run);
                }

                size_t pbytes = (sz + 3u) >> 2;
                const unsigned char* pk = p;
                p = std::min(end, p + pbytes);

                uint64_t n_cnt = decode_uvarint(p, end);
                n_mask.assign(sz, 0u);
                uint32_t prev_n = 0u;
                for (uint64_t k = 0; k < n_cnt && p < end; ++k) {
                    prev_n += static_cast<uint32_t>(decode_uvarint(p, end));
                    if (prev_n < sz) n_mask[prev_n] = 1u;
                }
                uint32_t u_idx = 0u;
                for (size_t c = 0; c < nd.n_cols; ++c) {
                    if (r.gapped_seq[c] == '-') continue;
                    if (u_idx < sz) {
                        if (n_mask[u_idx]) r.gapped_seq[c] = 'N';
                        else {
                            uint8_t b2 = (pk[u_idx >> 2] >> ((u_idx & 3u) << 1)) & 3u;
                            r.gapped_seq[c] = twobit_to_char(b2);
                        }
                        ++u_idx;
                    }
                }
            }
        }

        for (size_t ei = 0; ei < n_edges && p < end; ++ei) {
            auto& ed = g.edges[ei];
            ed.src_node = static_cast<uint32_t>(decode_uvarint(p, end));
            ed.dst_node = static_cast<uint32_t>(decode_uvarint(p, end));
            uint64_t wp = decode_uvarint(p, end);
            ed.walk_weight = static_cast<uint16_t>(wp >> 1);
            ed.is_bubble   = static_cast<uint8_t>(wp & 1ULL);
        }
    }
}

struct NwgWriteSummary {
    uint64_t nwg_bytes       = 0;
    uint64_t num_graphs      = 0;
    uint64_t hom_blocks      = 0;
    uint64_t bubble_nodes    = 0;
    uint64_t total_hom_cols  = 0;
    uint64_t conserved_cols  = 0;
    uint64_t uce_elements    = 0;
    uint64_t uce_bp          = 0;
};

// Write complete `std::vector<LocusGraphV4>` into `.nwg` using parallel OpenMP `ZSTD` chunk compression!
inline NwgWriteSummary write_nwg_archive_parallel(
    const std::string& out_path,
    const std::vector<Genome>& genomes,
    const std::vector<LocusGraphV4>& graphs
) {
    NwgWriteSummary sum{};
    sum.num_graphs = graphs.size();
    const size_t N = genomes.size();

    constexpr size_t GRAPHS_PER_CHUNK = 16u;
    const size_t n_chunks = (graphs.size() + GRAPHS_PER_CHUNK - 1u) / GRAPHS_PER_CHUNK;

    struct CompChunk {
        std::vector<uint8_t> payload;
        uint32_t raw_sz  = 0;
        uint16_t n_gr    = 0;
        uint8_t  codec   = 0;
        std::vector<NwgIndexEntry> idx_entries;
        uint64_t hom_blks = 0, bub_nds = 0, hom_cols = 0, cons_cols = 0, uce_cnt = 0, uce_bp = 0;
    };
    std::vector<CompChunk> chunks(n_chunks);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        size_t g0 = ci * GRAPHS_PER_CHUNK;
        size_t g1 = std::min(graphs.size(), g0 + GRAPHS_PER_CHUNK);
        std::vector<LocusGraphV4> sub(graphs.begin() + static_cast<ptrdiff_t>(g0),
                                      graphs.begin() + static_cast<ptrdiff_t>(g1));

        std::vector<uint8_t> raw;
        encode_nwg_raw_chunk(sub, raw);
        auto& dst = chunks[ci];
        dst.raw_sz = static_cast<uint32_t>(raw.size());
        dst.n_gr   = static_cast<uint16_t>(sub.size());

#ifdef HAVE_ZSTD
        size_t bound = ZSTD_compressBound(raw.size());
        dst.payload.resize(bound);
        size_t csz = ZSTD_compress(dst.payload.data(), bound, raw.data(), raw.size(), 3);
        if (!ZSTD_isError(csz) && csz < raw.size()) {
            dst.payload.resize(csz);
            dst.codec = 1u;
        } else {
            dst.payload = std::move(raw);
            dst.codec = 0u;
        }
#else
        dst.payload = std::move(raw);
        dst.codec = 0u;
#endif

        for (size_t gi = 0; gi < sub.size(); ++gi) {
            const auto& gr = sub[gi];
            for (size_t ni = 0; ni < gr.nodes.size(); ++ni) {
                const auto& nd = gr.nodes[ni];
                if (nd.is_homologous_block && nd.rows.size() >= 2u) {
                    ++dst.hom_blks;
                    dst.hom_cols += nd.n_cols;
                    dst.cons_cols += nd.conserved_cols;
                    if (nd.n_cols >= 50u && nd.rows.size() * 10u >= N * 7u &&
                        nd.conserved_cols * 100u >= nd.n_cols * 82u) {
                        ++dst.uce_cnt;
                        dst.uce_bp += (nd.rows[0].fwd_end - nd.rows[0].fwd_start);
                    }
                } else {
                    ++dst.bub_nds;
                }
                for (const auto& r : nd.rows) {
                    uint16_t fl = static_cast<uint16_t>((nd.is_homologous_block ? 1u : 0u) | ((r.copy_rank & 7u) << 1));
                    dst.idx_entries.push_back(NwgIndexEntry{
                        r.sp, static_cast<uint16_t>(gi), static_cast<uint16_t>(ni), fl,
                        r.ctg, r.fwd_start, r.fwd_end, static_cast<uint32_t>(ci)
                    });
                }
            }
        }
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open .nwg for writing: " + out_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    const char magic[8] = {'N', 'W', 'G', 'A', '4', 'G', '0', '1'};
    out.write(magic, 8);

    auto write_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_f64 = [&](double v)   { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_str = [&](const std::string& s) {
        uint32_t len = static_cast<uint32_t>(s.size());
        write_u32(len);
        if (len > 0) out.write(s.data(), len);
    };

    write_u32(static_cast<uint32_t>(N));
    size_t total_ctg_slots = 0u;
    for (const auto& g : genomes) {
        write_str(g.name);
        write_str(g.clade);
        uint8_t dr = g.is_draft ? 1u : 0u;
        out.write(reinterpret_cast<const char*>(&dr), 1);
        write_u64(g.total_bp);
        write_u64(g.qc.scaffold_n50);
        write_u64(g.qc.contig_n50);
        write_f64(g.qc.quality_weight);
        write_u32(static_cast<uint32_t>(g.contigs.size()));
        total_ctg_slots += g.contigs.size();
        for (const auto& c : g.contigs) {
            write_str(c.name);
            write_u32(static_cast<uint32_t>(c.seq_len()));
        }
    }

    std::vector<NwgChunkMeta> chunk_dir(n_chunks);
    size_t tot_idx = 0u;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        auto& ch = chunks[ci];
        uint64_t off = static_cast<uint64_t>(out.tellp());
        if (!ch.payload.empty()) {
            out.write(reinterpret_cast<const char*>(ch.payload.data()),
                      static_cast<std::streamsize>(ch.payload.size()));
        }
        chunk_dir[ci] = NwgChunkMeta{
            off, static_cast<uint32_t>(ch.payload.size()), ch.raw_sz, ch.n_gr, ch.codec, 0u
        };
        std::vector<uint8_t>().swap(ch.payload);

        tot_idx        += ch.idx_entries.size();
        sum.hom_blocks += ch.hom_blks;
        sum.bubble_nodes += ch.bub_nds;
        sum.total_hom_cols += ch.hom_cols;
        sum.conserved_cols += ch.cons_cols;
        sum.uce_elements   += ch.uce_cnt;
        sum.uce_bp         += ch.uce_bp;
    }

    std::vector<NwgIndexEntry> all_idx;
    all_idx.reserve(tot_idx);
    for (auto& ch : chunks) {
        all_idx.insert(all_idx.end(), ch.idx_entries.begin(), ch.idx_entries.end());
        std::vector<NwgIndexEntry>().swap(ch.idx_entries);
    }
    std::sort(all_idx.begin(), all_idx.end(), nwg_idx_less);

    // Build `(sp, ctg)` flat jump directory (`pair<uint64_t, uint64_t>` `[idx_begin, idx_end)`)
    std::vector<uint64_t> sp_ctg_base(N + 1u, 0ULL);
    for (size_t s = 0; s < N; ++s) sp_ctg_base[s + 1u] = sp_ctg_base[s] + genomes[s].contigs.size();
    std::vector<std::pair<uint64_t, uint64_t>> ctg_ranges(total_ctg_slots, {0ULL, 0ULL});

    size_t pos = 0u;
    while (pos < all_idx.size()) {
        size_t nxt = pos + 1u;
        while (nxt < all_idx.size() && all_idx[nxt].sp == all_idx[pos].sp && all_idx[nxt].ctg == all_idx[pos].ctg) {
            ++nxt;
        }
        size_t flat_slot = static_cast<size_t>(sp_ctg_base[all_idx[pos].sp]) + all_idx[pos].ctg;
        if (flat_slot < ctg_ranges.size()) {
            ctg_ranges[flat_slot] = {static_cast<uint64_t>(pos), static_cast<uint64_t>(nxt)};
        }
        pos = nxt;
    }

    uint64_t chunk_dir_off = static_cast<uint64_t>(out.tellp());
    if (!chunk_dir.empty()) {
        out.write(reinterpret_cast<const char*>(chunk_dir.data()),
                  static_cast<std::streamsize>(chunk_dir.size() * sizeof(NwgChunkMeta)));
    }
    uint64_t ctg_dir_off = static_cast<uint64_t>(out.tellp());
    if (!ctg_ranges.empty()) {
        out.write(reinterpret_cast<const char*>(ctg_ranges.data()),
                  static_cast<std::streamsize>(ctg_ranges.size() * sizeof(std::pair<uint64_t, uint64_t>)));
    }
    uint64_t idx_off = static_cast<uint64_t>(out.tellp());
    if (!all_idx.empty()) {
        out.write(reinterpret_cast<const char*>(all_idx.data()),
                  static_cast<std::streamsize>(all_idx.size() * sizeof(NwgIndexEntry)));
    }

    NwgFooter ftr{};
    ftr.chunk_dir_offset     = chunk_dir_off;
    ftr.num_chunks           = n_chunks;
    ftr.ctg_range_dir_offset = ctg_dir_off;
    ftr.index_offset         = idx_off;
    ftr.num_index_entries    = all_idx.size();
    std::memcpy(ftr.magic, "NWGA4FTR", 8);
    out.write(reinterpret_cast<const char*>(&ftr), sizeof(NwgFooter));
    out.flush();
    sum.nwg_bytes = static_cast<uint64_t>(out.tellp());
    return sum;
}

struct MappedNwgArchive {
    struct SpInfo {
        std::string name;
        std::string clade;
        bool        is_draft = false;
        uint64_t    total_bp = 0;
        uint64_t    scaffold_n50 = 0;
        uint64_t    contig_n50 = 0;
        double      quality_weight = 1.0;
        std::vector<std::string> ctg_names;
        std::vector<uint32_t>    ctg_lens;
        std::unordered_map<std::string, uint32_t> ctg_map;
    };

    int                          fd = -1;
    void*                        base = nullptr;
    size_t                       file_sz = 0;
    std::vector<SpInfo>          species;
    std::unordered_map<std::string, uint16_t> sp_map;
    std::vector<uint64_t>        sp_ctg_base;
    const NwgChunkMeta*          chunks = nullptr;
    size_t                       num_chunks = 0;
    const std::pair<uint64_t, uint64_t>* ctg_ranges = nullptr;
    const NwgIndexEntry*         idx_entries = nullptr;
    size_t                       num_idx = 0;

    explicit MappedNwgArchive(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open .nwg archive: " + path);
        struct stat st{};
        ::fstat(fd, &st);
        file_sz = static_cast<size_t>(st.st_size);
        if (file_sz < 64u) { ::close(fd); throw std::runtime_error("Truncated .nwg archive: " + path); }
        base = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { ::close(fd); base = nullptr; throw std::runtime_error("mmap failed on .nwg: " + path); }

        const unsigned char* p = static_cast<const unsigned char*>(base);
        if (std::memcmp(p, "NWGA4G01", 8) != 0) throw std::runtime_error("Bad .nwg magic: " + path);
        const NwgFooter* ftr = reinterpret_cast<const NwgFooter*>(p + file_sz - sizeof(NwgFooter));
        if (std::memcmp(ftr->magic, "NWGA4FTR", 8) != 0) throw std::runtime_error("Bad .nwg footer: " + path);

        size_t off = 8u;
        auto rd_u32 = [&]() -> uint32_t { uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; };
        auto rd_u64 = [&]() -> uint64_t { uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; };
        auto rd_f64 = [&]() -> double   { double v;   std::memcpy(&v, p + off, 8); off += 8; return v; };
        auto rd_str = [&]() -> std::string {
            uint32_t l = rd_u32();
            std::string s(reinterpret_cast<const char*>(p + off), l);
            off += l;
            return s;
        };

        uint32_t n_sp = rd_u32();
        species.resize(n_sp);
        sp_ctg_base.assign(n_sp + 1u, 0ULL);
        for (uint32_t s = 0; s < n_sp; ++s) {
            auto& sp = species[s];
            sp.name = rd_str();
            sp.clade = rd_str();
            sp.is_draft = (p[off++] != 0u);
            sp.total_bp = rd_u64();
            sp.scaffold_n50 = rd_u64();
            sp.contig_n50 = rd_u64();
            sp.quality_weight = rd_f64();
            uint32_t nc = rd_u32();
            sp.ctg_names.resize(nc);
            sp.ctg_lens.resize(nc);
            for (uint32_t c = 0; c < nc; ++c) {
                sp.ctg_names[c] = rd_str();
                sp.ctg_lens[c] = rd_u32();
                sp.ctg_map.emplace(sp.ctg_names[c], c);
            }
            sp_map.emplace(sp.name, static_cast<uint16_t>(s));
            sp_ctg_base[s + 1u] = sp_ctg_base[s] + nc;
        }

        chunks      = reinterpret_cast<const NwgChunkMeta*>(p + ftr->chunk_dir_offset);
        num_chunks  = static_cast<size_t>(ftr->num_chunks);
        ctg_ranges  = reinterpret_cast<const std::pair<uint64_t, uint64_t>*>(p + ftr->ctg_range_dir_offset);
        idx_entries = reinterpret_cast<const NwgIndexEntry*>(p + ftr->index_offset);
        num_idx     = static_cast<size_t>(ftr->num_index_entries);
    }

    ~MappedNwgArchive() {
        if (base && file_sz > 0) ::munmap(base, file_sz);
        if (fd >= 0) ::close(fd);
    }
    MappedNwgArchive(const MappedNwgArchive&) = delete;
    MappedNwgArchive& operator=(const MappedNwgArchive&) = delete;

    void decode_chunk(size_t chunk_id, std::vector<LocusGraphV4>& out_graphs) const {
        if (chunk_id >= num_chunks) { out_graphs.clear(); return; }
        const auto& cm = chunks[chunk_id];
        const unsigned char* src = static_cast<const unsigned char*>(base) + cm.byte_offset;
        if (cm.codec == 1u) {
#ifdef HAVE_ZSTD
            std::vector<uint8_t> raw(cm.raw_size);
            size_t dsz = ZSTD_decompress(raw.data(), raw.size(), src, cm.comp_size);
            if (ZSTD_isError(dsz)) throw std::runtime_error("ZSTD decompress error in .nwg chunk");
            decode_nwg_raw_chunk(raw.data(), dsz, out_graphs);
#else
            throw std::runtime_error(".nwg chunk compressed with ZSTD, but compiled without -DHAVE_ZSTD");
#endif
        } else {
            decode_nwg_raw_chunk(src, cm.comp_size, out_graphs);
        }
    }
};

// Format a single `HomologyNodeV4` into a valid MAF block string (filtering by `ref_sp`, `max_copies`,
// optionally flipping `-` to `+` on `ref_sp`, removing all-gap columns, and optionally emitting `_ANC_ROOT`!)
inline uint32_t format_homology_node_as_maf_v4(
    const MappedNwgArchive& nwg,
    const HomologyNodeV4& nd,
    uint32_t locus_id,
    int req_ref_sp,        // `-1` for `any`
    int pair_sp_b,         // `-1` unless `--pair`
    uint8_t max_copies,    // `1` for strict 1-to-1, `3` (default) for co-orthologs
    bool include_ancestral,
    std::string& out_maf,
    uint32_t& out_flipped_cnt
) {
    out_flipped_cnt = 0u;
    if (!nd.is_homologous_block || nd.rows.size() < 2u || nd.n_cols == 0u) return 0u;

    auto comp_char = [](char ch) noexcept -> char {
        switch (ch) {
            case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A';
            case 'a': return 't'; case 'c': return 'g'; case 'g': return 'c'; case 't': return 'a';
            case '-': return '-'; default: return 'N';
        }
    };

    // When `req_ref_sp >= 0` and `req_ref_sp` itself has `>= 2` cis-tandem copies in `nd`, project cleanly
    // onto EACH kept reference copy (`just like hal2maf --refGenome`) so no reference copy is buried below row 0!
    std::vector<size_t> ref_cands;
    if (req_ref_sp >= 0) {
        for (size_t i = 0; i < nd.rows.size(); ++i) {
            if (nd.rows[i].sp == req_ref_sp && nd.rows[i].copy_rank < max_copies) ref_cands.push_back(i);
        }
        if (ref_cands.empty()) return 0u;
    } else {
        ref_cands.push_back(SIZE_MAX); // single pangenome block (`--ref any`)
    }

    uint32_t written_blks = 0u;
    std::vector<size_t> keep_r;
    std::vector<uint32_t> active_cols;
    std::string row_seq;

    for (size_t chosen_ref_i : ref_cands) {
        keep_r.clear();
        keep_r.reserve(nd.rows.size());
        bool seen_b = false;

        if (chosen_ref_i != SIZE_MAX) keep_r.push_back(chosen_ref_i);
        for (size_t i = 0; i < nd.rows.size(); ++i) {
            const auto& r = nd.rows[i];
            if (r.copy_rank >= max_copies) continue;
            if (chosen_ref_i != SIZE_MAX && r.sp == req_ref_sp) continue; // other ref copies emitted in their own view!
            if (pair_sp_b >= 0 && r.sp != req_ref_sp && r.sp != pair_sp_b) continue;
            if (pair_sp_b >= 0 && r.sp == pair_sp_b) seen_b = true;
            keep_r.push_back(i);
        }
        if (keep_r.size() < 2u) continue;
        if (pair_sp_b >= 0 && !seen_b) continue;

        uint16_t sp0 = nd.rows[keep_r[0]].sp;
        bool two_sp = false;
        for (size_t idx : keep_r) if (nd.rows[idx].sp != sp0) { two_sp = true; break; }
        if (!two_sp) continue;

        // If `chosen_ref_i != SIZE_MAX`, verify `chosen_ref_i` shares >= 1 aligned column with a partner species
        if (chosen_ref_i != SIZE_MAX) {
            bool shares_col = false;
            for (uint32_t c = 0; c < nd.n_cols && !shares_col; ++c) {
                if (nd.rows[chosen_ref_i].gapped_seq[c] == '-') continue;
                for (size_t k = 1u; k < keep_r.size(); ++k) {
                    if (nd.rows[keep_r[k]].gapped_seq[c] != '-') { shares_col = true; break; }
                }
            }
            if (!shares_col) continue;
        }

        const bool flip_rc = (nd.rows[keep_r[0]].strand == '-');
        if (flip_rc) ++out_flipped_cnt;

        active_cols.clear();
        active_cols.reserve(nd.n_cols);
        for (uint32_t c = 0; c < nd.n_cols; ++c) {
            uint32_t pc = flip_rc ? (nd.n_cols - 1u - c) : c;
            bool any_b = false;
            for (size_t ri : keep_r) {
                if (nd.rows[ri].gapped_seq[pc] != '-') { any_b = true; break; }
            }
            if (any_b) active_cols.push_back(pc);
        }
        if (active_cols.empty()) continue;

        char hdr_buf[128];
        int hl = std::snprintf(hdr_buf, sizeof(hdr_buf), "a score=%d\n", nd.score);
        out_maf.append(hdr_buf, static_cast<size_t>(hl));

        row_seq.resize(active_cols.size());
        for (size_t ri : keep_r) {
            const auto& r = nd.rows[ri];
            const auto& sp_meta = nwg.species[r.sp];
            const std::string& ctg_nm = sp_meta.ctg_names[r.ctg];
            uint32_t src_sz = sp_meta.ctg_lens[r.ctg];
            uint32_t sz = r.fwd_end - r.fwd_start;
            char eff_st = flip_rc ? (r.strand == '-' ? '+' : '-') : r.strand;
            uint32_t maf_start = (eff_st == '+') ? r.fwd_start : (src_sz - r.fwd_end);

            for (size_t k = 0; k < active_cols.size(); ++k) {
                char ch = r.gapped_seq[active_cols[k]];
                row_seq[k] = flip_rc ? comp_char(ch) : ch;
            }

            char s_pre[256];
            int sl = std::snprintf(
                s_pre, sizeof(s_pre), "s %s.%s %u %u %c %u ",
                sp_meta.name.c_str(), ctg_nm.c_str(), maf_start, sz, eff_st, src_sz
            );
            out_maf.append(s_pre, static_cast<size_t>(sl));
            out_maf.append(row_seq);
            out_maf.push_back('\n');
        }

        if (include_ancestral && nd.anc_cons2b.size() == nd.n_cols) {
            uint32_t anc_sz = 0u;
            for (size_t k = 0; k < active_cols.size(); ++k) {
                uint8_t b2 = nd.anc_cons2b[active_cols[k]];
                if (b2 < 4u) {
                    if (flip_rc) b2 = 3u - b2;
                    row_seq[k] = twobit_to_char(b2);
                    ++anc_sz;
                } else {
                    row_seq[k] = '-';
                }
            }
            if (anc_sz > 0u) {
                char a_pre[160];
                int al = std::snprintf(a_pre, sizeof(a_pre), "s _ANC_ROOT.Locus%u 0 %u + %u ", locus_id, anc_sz, anc_sz);
                out_maf.append(a_pre, static_cast<size_t>(al));
                out_maf.append(row_seq);
                out_maf.push_back('\n');
            }
        }
        out_maf.push_back('\n');
        ++written_blks;
    }
    return written_blks;
}

struct NwgExportStats {
    uint64_t blocks_written       = 0;
    uint64_t flipped_minus_blocks = 0;
    uint64_t out_bytes            = 0;
};

inline NwgExportStats export_nwg_to_maf(
    const MappedNwgArchive& nwg,
    const std::string& ref_sp_name, // `"any"` or species name
    const std::string& out_maf_path,
    uint8_t max_copies = MAX_V4_COPIES_PER_SP,
    bool include_ancestral = false,
    const std::string& pair_partner = ""
) {
    int req_ref = -1;
    if (!ref_sp_name.empty() && ref_sp_name != "any" && ref_sp_name != "all") {
        auto it = nwg.sp_map.find(ref_sp_name);
        if (it == nwg.sp_map.end()) throw std::runtime_error("Unknown --ref species in .nwg: " + ref_sp_name);
        req_ref = it->second;
    }
    int pair_b = -1;
    if (!pair_partner.empty()) {
        auto it = nwg.sp_map.find(pair_partner);
        if (it == nwg.sp_map.end()) throw std::runtime_error("Unknown --pair species in .nwg: " + pair_partner);
        pair_b = it->second;
    }

    std::ofstream out(out_maf_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output MAF: " + out_maf_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    std::string hdr = "##maf version=1 scoring=NeoWGA_v4.0_QuotientPOG\n\n";
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));

    NwgExportStats st{};
    st.out_bytes = hdr.size();

    // Decompress & format chunks in parallel 32-chunk batches for multi-GB/s throughput!
    constexpr size_t BATCH_CHUNKS = 32u;
    for (size_t c0 = 0; c0 < nwg.num_chunks; c0 += BATCH_CHUNKS) {
        size_t c1 = std::min(nwg.num_chunks, c0 + BATCH_CHUNKS);
        size_t nb = c1 - c0;
        std::vector<std::string> chunk_txt(nb);
        std::vector<uint64_t> chunk_blks(nb, 0ULL), chunk_flips(nb, 0ULL);

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t bi = 0; bi < nb; ++bi) {
            std::vector<LocusGraphV4> graphs;
            nwg.decode_chunk(c0 + bi, graphs);
            std::string& txt = chunk_txt[bi];
            txt.reserve(512 * 1024);

            // When `req_ref >= 0`, sort blocks inside each graph by `(ref_ctg, ref_fwd_start)` for clean coordinate order
            for (const auto& gr : graphs) {
                std::vector<size_t> n_ord(gr.nodes.size());
                std::iota(n_ord.begin(), n_ord.end(), 0u);
                if (req_ref >= 0) {
                    auto ref_key = [&](size_t ni) -> std::pair<uint32_t, uint32_t> {
                        for (const auto& r : gr.nodes[ni].rows) {
                            if (r.sp == req_ref && r.copy_rank < max_copies) return {r.ctg, r.fwd_start};
                        }
                        return {UINT32_MAX, UINT32_MAX};
                    };
                    std::sort(n_ord.begin(), n_ord.end(), [&](size_t a, size_t b) {
                        auto ka = ref_key(a), kb = ref_key(b);
                        if (ka != kb) return ka < kb;
                        return a < b;
                    });
                }
                for (size_t ni : n_ord) {
                    uint32_t fl_cnt = 0u;
                    uint32_t n_wr = format_homology_node_as_maf_v4(
                        nwg, gr.nodes[ni], gr.locus_id, req_ref, pair_b, max_copies, include_ancestral, txt, fl_cnt);
                    chunk_blks[bi]  += n_wr;
                    chunk_flips[bi] += fl_cnt;
                }
            }
        }

        for (size_t bi = 0; bi < nb; ++bi) {
            if (!chunk_txt[bi].empty()) {
                out.write(chunk_txt[bi].data(), static_cast<std::streamsize>(chunk_txt[bi].size()));
                st.out_bytes += chunk_txt[bi].size();
                st.blocks_written += chunk_blks[bi];
                st.flipped_minus_blocks += chunk_flips[bi];
            }
        }
    }
    out.flush();
    return st;
}

// Instant `< 5 ms` Random Locus Query (`MAF` or `GFA v1.1` bidirected pangenome subgraph!)
inline std::string query_nwg_locus(
    const std::string& path,
    const std::string& sp_name,
    const std::string& ctg_name,
    uint32_t q_start,
    uint32_t q_end,
    bool as_gfa = false
) {
    MappedNwgArchive nwg(path);
    auto it_s = nwg.sp_map.find(sp_name);
    if (it_s == nwg.sp_map.end()) throw std::runtime_error("Species not in .nwg: " + sp_name);
    uint16_t sp_id = it_s->second;
    const auto& sp_info = nwg.species[sp_id];
    auto it_c = sp_info.ctg_map.find(ctg_name);
    if (it_c == sp_info.ctg_map.end()) throw std::runtime_error("Contig not in .nwg: " + ctg_name);
    uint32_t ctg_id = it_c->second;

    size_t flat_slot = static_cast<size_t>(nwg.sp_ctg_base[sp_id]) + ctg_id;
    auto [i_beg, i_end] = nwg.ctg_ranges[flat_slot];
    if (i_end <= i_beg) return as_gfa ? "H\tVN:Z:1.1\n" : "##maf version=1 scoring=NeoWGA_v4.0_query\n\n";

    // Binary search first `NwgIndexEntry` with `fwd_start < q_end`
    const NwgIndexEntry* beg_p = nwg.idx_entries + i_beg;
    const NwgIndexEntry* end_p = nwg.idx_entries + i_end;
    const NwgIndexEntry* hi_p = std::lower_bound(
        beg_p, end_p, q_end,
        [](const NwgIndexEntry& e, uint32_t qe) { return e.fwd_start < qe; }
    );

    // Collect matching `(chunk_id, graph_in_chunk)` pairs
    std::set<std::pair<uint32_t, uint16_t>> hit_graphs;
    for (const NwgIndexEntry* p = beg_p; p < hi_p; ++p) {
        if (p->fwd_end > q_start && p->fwd_start < q_end) {
            hit_graphs.insert({p->chunk_id, p->graph_in_chunk});
        }
    }

    std::string out;
    out.reserve(32768u);
    if (as_gfa) out.append("H\tVN:Z:1.1\n");
    else        out.append("##maf version=1 scoring=NeoWGA_v4.0_query\n\n");

    uint32_t cached_cid = UINT32_MAX;
    std::vector<LocusGraphV4> decoded;

    for (const auto& [cid, gid] : hit_graphs) {
        if (cid != cached_cid) {
            nwg.decode_chunk(cid, decoded);
            cached_cid = cid;
        }
        if (gid >= decoded.size()) continue;
        const auto& gr = decoded[gid];

        if (!as_gfa) {
            for (const auto& nd : gr.nodes) {
                bool overlaps = false;
                for (const auto& r : nd.rows) {
                    if (r.sp == sp_id && r.ctg == ctg_id && r.fwd_end > q_start && r.fwd_start < q_end) {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps) continue;
                uint32_t fl_cnt = 0u;
                format_homology_node_as_maf_v4(nwg, nd, gr.locus_id, static_cast<int>(sp_id), -1, MAX_V4_COPIES_PER_SP, false, out, fl_cnt);
            }
        } else {
            // Export standard `GFA v1.1` (`S`, `L`, `W`) for this `LocusGraphV4`!
            for (const auto& nd : gr.nodes) {
                std::string seg_seq;
                seg_seq.reserve(nd.n_cols);
                if (nd.anc_cons2b.size() == nd.n_cols) {
                    for (uint8_t b : nd.anc_cons2b) seg_seq.push_back(twobit_to_char(b));
                } else if (!nd.rows.empty()) {
                    for (char ch : nd.rows[0].gapped_seq) if (ch != '-') seg_seq.push_back(ch);
                }
                if (seg_seq.empty()) seg_seq = "N";
                char s_ln[256];
                int sl = std::snprintf(
                    s_ln, sizeof(s_ln), "S\tL%u_N%u\t", gr.locus_id, nd.node_id
                );
                out.append(s_ln, static_cast<size_t>(sl));
                out.append(seg_seq);
                char tag_buf[128];
                int tl = std::snprintf(
                    tag_buf, sizeof(tag_buf), "\tHM:i:%d\tRC:i:%zu\n",
                    nd.is_homologous_block ? 1 : 0, nd.rows.size()
                );
                out.append(tag_buf, static_cast<size_t>(tl));
            }
            for (const auto& ed : gr.edges) {
                char l_ln[160];
                int ll = std::snprintf(
                    l_ln, sizeof(l_ln), "L\tL%u_N%u\t+\tL%u_N%u\t+\t0M\tWT:i:%u\tBB:i:%u\n",
                    gr.locus_id, ed.src_node, gr.locus_id, ed.dst_node, ed.walk_weight, ed.is_bubble
                );
                out.append(l_ln, static_cast<size_t>(ll));
            }
            // Emit `W` walk lines per `(sp, ctg, copy_rank)` across `gr.nodes`!
            struct WalkKey {
                uint16_t sp; uint32_t ctg; uint8_t rank;
                bool operator<(const WalkKey& o) const noexcept {
                    if (sp != o.sp) return sp < o.sp;
                    if (ctg != o.ctg) return ctg < o.ctg;
                    return rank < o.rank;
                }
            };
            std::map<WalkKey, std::pair<std::pair<uint32_t, uint32_t>, std::string>> walks;
            for (const auto& nd : gr.nodes) {
                for (const auto& r : nd.rows) {
                    WalkKey wk{r.sp, r.ctg, r.copy_rank};
                    auto it = walks.find(wk);
                    char step_s[64];
                    std::snprintf(step_s, sizeof(step_s), "%cL%u_N%u", (r.strand == '-' ? '<' : '>'), gr.locus_id, nd.node_id);
                    if (it == walks.end()) {
                        walks.emplace(wk, std::make_pair(std::make_pair(r.fwd_start, r.fwd_end), std::string(step_s)));
                    } else {
                        it->second.first.first  = std::min(it->second.first.first, r.fwd_start);
                        it->second.first.second = std::max(it->second.first.second, r.fwd_end);
                        it->second.second.append(step_s);
                    }
                }
            }
            for (const auto& [wk, pr] : walks) {
                const auto& sp_m = nwg.species[wk.sp];
                char w_ln[256];
                int wl = std::snprintf(
                    w_ln, sizeof(w_ln), "W\t%s\t%u\t%s\t%u\t%u\t",
                    sp_m.name.c_str(), wk.rank, sp_m.ctg_names[wk.ctg].c_str(),
                    pr.first.first, pr.first.second
                );
                if (wl > 0) {
                    out.append(w_ln, static_cast<size_t>(std::min<int>(wl, static_cast<int>(sizeof(w_ln)) - 1)));
                }
                out.append(pr.second);
                out.push_back('\n');
            }
        }
    }
    return out;
}

} // namespace avian
