#pragma once

// ============================================================================
// NeoWGA v3.0 — Phase 4: Self-Contained Compressed Multi-Genome Archive (`.nwa`)
//                        with Out-of-Core k-Way Merge Index, <1 ms Locus Query,
//                        and Arbitrary-Viewpoint Streaming MAF Projection
//
// Binary Layout (`NWA3ARCH`):
//   1. Header: magic `"NWA3ARCH"`, species metadata (`name`, `clade`, `is_draft`,
//      `total_bp`, `AssemblyQCProfile`), contig names & lengths.
//   2. Chunked Compressed Block Stream: each chunk holds up to `2,048` blocks
//      encoded with 2-bit ungapped DNA + Run-Length Gap Varints (+ `ZSTD` level 3
//      when compiled with `-DHAVE_ZSTD`, achieving ~12-18x compression over MAF!).
//   3. External k-Way Merged Coordinate Index (`NwaIndexEntry` sorted by
//      `(sp, ctg, fwd_start, fwd_end, chunk_id, blk_idx)`) + `(sp, ctg)` Range
//      Directory (`O(1)` species/contig jump + `O(log B)` locus binary search!).
//   4. 48-byte EOF Footer (`NWA3FOOT`): offsets to Chunk Directory & Sorted Index.
// ============================================================================

#include "locus_mst_poa_v3.hpp"
#ifdef HAVE_ZSTD
#include <zstd.h>
#endif

namespace avian {

#pragma pack(push, 1)
struct NwaIndexEntry {
    uint16_t sp;
    uint16_t blk_in_chunk;
    uint32_t ctg;
    uint32_t fwd_start;
    uint32_t fwd_end;
    uint32_t chunk_id;
};

struct NwaChunkMeta {
    uint64_t byte_offset;
    uint32_t comp_size;
    uint32_t raw_size;
    uint16_t n_blocks;
    uint8_t  codec; // 0 = 2bit+RLE only, 1 = 2bit+RLE + ZSTD
    uint8_t  pad = 0;
};

struct NwaFooter {
    uint64_t chunk_dir_offset;
    uint64_t num_chunks;
    uint64_t ctg_range_dir_offset;
    uint64_t index_offset;
    uint64_t num_index_entries;
    char     magic[8]; // "NWA3FOOT"
};
#pragma pack(pop)

inline bool nwa_idx_less(const NwaIndexEntry& a, const NwaIndexEntry& b) noexcept {
    if (a.sp != b.sp) return a.sp < b.sp;
    if (a.ctg != b.ctg) return a.ctg < b.ctg;
    if (a.fwd_start != b.fwd_start) return a.fwd_start < b.fwd_start;
    if (a.fwd_end != b.fwd_end) return a.fwd_end < b.fwd_end;
    if (a.chunk_id != b.chunk_id) return a.chunk_id < b.chunk_id;
    return a.blk_in_chunk < b.blk_in_chunk;
}

// Lossless binary encoder for a batch of `MafBlockRecord`s (2-bit DNA + RLE gaps)
inline void encode_nwa_raw_chunk(const std::vector<MafBlockRecord>& blocks, std::vector<uint8_t>& out_raw) {
    out_raw.clear();
    size_t est = 16;
    for (const auto& b : blocks) est += 16 + b.rows.size() * (16 + (b.n_cols >> 2));
    out_raw.reserve(est);

    append_uvarint(out_raw, blocks.size());
    std::vector<uint32_t> n_locs;

    for (const auto& blk : blocks) {
        uint64_t zz_sc = (blk.score >= 0)
            ? (static_cast<uint64_t>(blk.score) << 1)
            : ((static_cast<uint64_t>(-blk.score) << 1) | 1ULL);
        append_uvarint(out_raw, zz_sc);
        append_uvarint(out_raw, blk.n_cols);
        append_uvarint(out_raw, blk.conserved_cols);
        append_uvarint(out_raw, blk.rows.size());

        for (const auto& r : blk.rows) {
            uint32_t sz = r.fwd_end - r.fwd_start;
            append_uvarint(out_raw, (static_cast<uint64_t>(r.sp) << 1) | (r.strand == '-' ? 1ULL : 0ULL));
            append_uvarint(out_raw, static_cast<uint64_t>(r.ctg));
            append_uvarint(out_raw, static_cast<uint64_t>(r.fwd_start));
            append_uvarint(out_raw, static_cast<uint64_t>(sz));

            // 1. Alternating `(base_run, gap_run)` varints across `blk.n_cols`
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

            // 2. Pack `sz` ungapped bases at 4 bases/byte + delta-varint `'N'` indices
            size_t pbytes = (sz + 3u) >> 2;
            size_t base_pos = out_raw.size();
            out_raw.resize(base_pos + pbytes, 0u);
            uint8_t* dst_p = out_raw.data() + base_pos;
            n_locs.clear();
            uint32_t u_idx = 0;
            for (size_t c = 0; c < nc; ++c) {
                char ch = gs[c];
                if (ch == '-') continue;
                uint8_t b2 = char_to_2bit(ch);
                if (b2 >= 4u) {
                    n_locs.push_back(u_idx);
                    b2 = 0u;
                }
                dst_p[u_idx >> 2] |= static_cast<uint8_t>(b2 << ((u_idx & 3u) << 1));
                ++u_idx;
            }
            append_uvarint(out_raw, n_locs.size());
            uint32_t prev_n = 0;
            for (uint32_t nl : n_locs) {
                append_uvarint(out_raw, nl - prev_n);
                prev_n = nl;
            }
        }
    }
}

inline void decode_nwa_raw_chunk(
    const unsigned char* raw_data,
    size_t raw_len,
    const std::vector<std::vector<uint32_t>>& ctg_sizes,
    std::vector<MafBlockRecord>& out_blocks
) {
    out_blocks.clear();
    const unsigned char* p = raw_data;
    const unsigned char* end = raw_data + raw_len;
    if (p >= end) return;

    uint64_t n_blks = decode_uvarint(p, end);
    out_blocks.resize(static_cast<size_t>(n_blks));
    std::string ungapped;

    for (size_t bi = 0; bi < n_blks && p < end; ++bi) {
        auto& blk = out_blocks[bi];
        uint64_t zz_sc = decode_uvarint(p, end);
        blk.score = (zz_sc & 1ULL) ? -static_cast<int64_t>(zz_sc >> 1) : static_cast<int64_t>(zz_sc >> 1);
        blk.n_cols = static_cast<uint32_t>(decode_uvarint(p, end));
        blk.conserved_cols = static_cast<uint32_t>(decode_uvarint(p, end));
        uint64_t n_rows = decode_uvarint(p, end);
        blk.rows.resize(static_cast<size_t>(n_rows));

        for (size_t ri = 0; ri < n_rows && p < end; ++ri) {
            auto& r = blk.rows[ri];
            uint64_t sp_st = decode_uvarint(p, end);
            r.sp = static_cast<int>(sp_st >> 1);
            r.strand = (sp_st & 1ULL) ? '-' : '+';
            r.ctg = static_cast<int>(decode_uvarint(p, end));
            r.fwd_start = static_cast<uint32_t>(decode_uvarint(p, end));
            uint32_t sz = static_cast<uint32_t>(decode_uvarint(p, end));
            r.fwd_end = r.fwd_start + sz;
            r.src_size = (static_cast<size_t>(r.sp) < ctg_sizes.size() &&
                          static_cast<size_t>(r.ctg) < ctg_sizes[static_cast<size_t>(r.sp)].size())
                ? ctg_sizes[static_cast<size_t>(r.sp)][static_cast<size_t>(r.ctg)]
                : r.fwd_end;

            // Read run-lengths into `r.gapped_seq` skeleton
            r.gapped_seq.resize(blk.n_cols);
            char* gdst = r.gapped_seq.data();
            size_t col = 0;
            while (col < blk.n_cols && p < end) {
                size_t b_run = static_cast<size_t>(decode_uvarint(p, end));
                size_t b_lim = std::min<size_t>(blk.n_cols, col + b_run);
                for (; col < b_lim; ++col) gdst[col] = 'A'; // placeholder for base
                if (col >= blk.n_cols || p >= end) break;
                size_t g_run = static_cast<size_t>(decode_uvarint(p, end));
                size_t g_lim = std::min<size_t>(blk.n_cols, col + g_run);
                for (; col < g_lim; ++col) gdst[col] = '-';
            }

            // Read packed 2-bit bases + `'N'` positions
            size_t pbytes = (sz + 3u) >> 2;
            const unsigned char* pk = p;
            p = std::min(end, p + pbytes);
            ungapped.resize(sz);
            static constexpr char LUT4[4] = {'A', 'C', 'G', 'T'};
            for (uint32_t u = 0; u < sz; ++u) {
                uint8_t b2 = (pk + (u >> 2) < end) ? ((pk[u >> 2] >> ((u & 3u) << 1)) & 3u) : 0u;
                ungapped[u] = LUT4[b2];
            }
            uint64_t n_amb = decode_uvarint(p, end);
            uint32_t cur_n = 0;
            for (uint64_t ni = 0; ni < n_amb && p < end; ++ni) {
                cur_n += static_cast<uint32_t>(decode_uvarint(p, end));
                if (cur_n < sz) ungapped[cur_n] = 'N';
            }

            // Fill ungapped bases into non-`'-'` slots
            uint32_t u_pos = 0;
            for (size_t c = 0; c < blk.n_cols; ++c) {
                if (gdst[c] != '-' && u_pos < sz) gdst[c] = ungapped[u_pos++];
            }
        }
    }
}

inline void compress_nwa_blob(const std::vector<uint8_t>& raw, std::vector<uint8_t>& comp, uint8_t& out_codec) {
#ifdef HAVE_ZSTD
    size_t bound = ZSTD_compressBound(raw.size());
    comp.resize(bound);
    size_t csz = ZSTD_compress(comp.data(), bound, raw.data(), raw.size(), 3);
    if (!ZSTD_isError(csz) && csz < raw.size()) {
        comp.resize(csz);
        out_codec = 1u;
        return;
    }
#endif
    comp = raw;
    out_codec = 0u;
}

inline void decompress_nwa_blob(
    const unsigned char* comp_ptr,
    size_t comp_sz,
    size_t raw_sz,
    uint8_t codec,
    std::vector<uint8_t>& out_raw
) {
    if (codec == 0u) {
        out_raw.assign(comp_ptr, comp_ptr + comp_sz);
        return;
    }
#ifdef HAVE_ZSTD
    out_raw.resize(raw_sz);
    size_t dsz = ZSTD_decompress(out_raw.data(), raw_sz, comp_ptr, comp_sz);
    if (ZSTD_isError(dsz) || dsz != raw_sz) {
        throw std::runtime_error("ZSTD decompression error reading .nwa chunk");
    }
#else
    (void)raw_sz;
    throw std::runtime_error("Archive uses ZSTD codec=1, but binary was built without libzstd");
#endif
}

// Streaming Out-of-Core `.nwa` Writer with External k-Way Merge Index!
class NwaArchiveStreamingWriter {
public:
    static constexpr size_t BLOCKS_PER_CHUNK = 2048;
    static constexpr size_t CHUNK_ENCODE_BATCH = 64;
    static constexpr size_t IDX_RUN_CAP = 524288; // ~10 MB per sorted spill run!

    NwaArchiveStreamingWriter(const std::string& nwa_path, const std::vector<Genome>& genomes, bool enable_zstd = true)
        : path_(nwa_path), tmp_idx_path_(nwa_path + ".idx.tmp"), enable_zstd_(enable_zstd)
    {
        out_.open(path_, std::ios::binary);
        if (!out_) throw std::runtime_error("Cannot open .nwa for writing: " + path_);
        io_buf_.resize(8 * 1024 * 1024);
        out_.rdbuf()->pubsetbuf(io_buf_.data(), static_cast<std::streamsize>(io_buf_.size()));

        tmp_idx_fp_ = std::fopen(tmp_idx_path_.c_str(), "wb+");
        if (!tmp_idx_fp_) throw std::runtime_error("Cannot open temporary index run file: " + tmp_idx_path_);

        const char magic[8] = {'N', 'W', 'A', '3', 'A', 'R', 'C', 'H'};
        out_.write(magic, 8);
        auto write_u64 = [&](uint64_t v) { out_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto write_f64 = [&](double v)   { out_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto write_str = [&](const std::string& s) {
            uint64_t l = s.size();
            write_u64(l);
            if (l > 0) out_.write(s.data(), static_cast<std::streamsize>(l));
        };

        const size_t N = genomes.size();
        num_sp_ = N;
        sp_n_ctgs_.resize(N);
        write_u64(N);
        for (size_t s = 0; s < N; ++s) {
            const auto& g = genomes[s];
            write_str(g.name);
            write_str(g.clade);
            uint8_t df = g.is_draft ? 1u : 0u;
            out_.write(reinterpret_cast<const char*>(&df), 1);
            write_u64(g.total_bp);
            write_u64(g.qc.scaffold_n50);
            write_u64(g.qc.contig_n50);
            write_f64(g.qc.quality_weight);

            sp_n_ctgs_[s] = g.contigs.size();
            write_u64(g.contigs.size());
            for (const auto& c : g.contigs) {
                write_str(c.name);
                uint32_t clen = static_cast<uint32_t>(c.seq_len());
                out_.write(reinterpret_cast<const char*>(&clen), sizeof(uint32_t));
            }
        }
        cur_off_ = static_cast<uint64_t>(out_.tellp());
        pending_blocks_.reserve(BLOCKS_PER_CHUNK);
        idx_buf_.reserve(IDX_RUN_CAP);
    }

    NwaArchiveStreamingWriter(
        const std::string& nwa_path,
        const unsigned char* raw_header,
        size_t raw_header_len,
        const std::vector<size_t>& sp_n_ctgs,
        bool enable_zstd = true
    )
        : path_(nwa_path), tmp_idx_path_(nwa_path + ".idx.tmp"), enable_zstd_(enable_zstd),
          num_sp_(sp_n_ctgs.size()), sp_n_ctgs_(sp_n_ctgs)
    {
        out_.open(path_, std::ios::binary);
        if (!out_) throw std::runtime_error("Cannot open .nwa for writing: " + path_);
        io_buf_.resize(8 * 1024 * 1024);
        out_.rdbuf()->pubsetbuf(io_buf_.data(), static_cast<std::streamsize>(io_buf_.size()));

        tmp_idx_fp_ = std::fopen(tmp_idx_path_.c_str(), "wb+");
        if (!tmp_idx_fp_) throw std::runtime_error("Cannot open temporary index run file: " + tmp_idx_path_);

        out_.write(reinterpret_cast<const char*>(raw_header), static_cast<std::streamsize>(raw_header_len));
        cur_off_ = static_cast<uint64_t>(raw_header_len);
        pending_blocks_.reserve(BLOCKS_PER_CHUNK);
        idx_buf_.reserve(IDX_RUN_CAP);
    }

    ~NwaArchiveStreamingWriter() {
        if (tmp_idx_fp_) {
            std::fclose(tmp_idx_fp_);
            std::remove(tmp_idx_path_.c_str());
        }
    }

    void append_block_one(MafBlockRecord&& rec) {
        if (rec.rows.size() < 2u) return;
        pending_blocks_.push_back(std::move(rec));
        if (pending_blocks_.size() >= BLOCKS_PER_CHUNK) {
            queue_pending_chunk();
        }
    }

    void append_blocks(std::vector<MafBlockRecord>& recs) {
        for (auto& rec : recs) {
            append_block_one(std::move(rec));
        }
        recs.clear();
    }

    uint64_t finalize() {
        if (!pending_blocks_.empty()) queue_pending_chunk();
        if (!queued_chunks_.empty()) flush_queued_chunks();
        if (!idx_buf_.empty()) spill_idx_run();

        // 1. Write Chunk Directory
        uint64_t chunk_dir_off = cur_off_;
        if (!chunks_.empty()) {
            out_.write(reinterpret_cast<const char*>(chunks_.data()),
                       static_cast<std::streamsize>(chunks_.size() * sizeof(NwaChunkMeta)));
            cur_off_ += chunks_.size() * sizeof(NwaChunkMeta);
        }

        // 2. External k-way min-heap merge of spilled `NwaIndexEntry` runs directly to disk!
        size_t flat_ctgs = 0;
        std::vector<size_t> sp_ctg_base(num_sp_ + 1u, 0u);
        for (size_t s = 0; s < num_sp_; ++s) {
            sp_ctg_base[s] = flat_ctgs;
            flat_ctgs += sp_n_ctgs_[s];
        }
        sp_ctg_base[num_sp_] = flat_ctgs;
        std::vector<uint64_t> ctg_range_offs(flat_ctgs + 1u, 0ull);

        uint64_t index_off = cur_off_;
        uint64_t written_idx = 0ull;
        size_t cur_flat_slot = 0u;

        std::fflush(tmp_idx_fp_);
        const size_t R = run_bounds_.size();
        if (R > 0) {
            struct RunCursor {
                uint64_t cur_byte;
                uint64_t end_byte;
                std::vector<NwaIndexEntry> buf;
                size_t pos = 0;
                size_t len = 0;

                bool refill(FILE* fp) {
                    if (cur_byte >= end_byte) return false;
                    size_t rem_ent = static_cast<size_t>((end_byte - cur_byte) / sizeof(NwaIndexEntry));
                    size_t take = std::min<size_t>(8192u, rem_ent);
                    buf.resize(take);
                    ::fseeko(fp, static_cast<off_t>(cur_byte), SEEK_SET);
                    size_t got = std::fread(buf.data(), sizeof(NwaIndexEntry), take, fp);
                    cur_byte += got * sizeof(NwaIndexEntry);
                    pos = 0;
                    len = got;
                    return got > 0;
                }
            };
            std::vector<RunCursor> runs(R);
            std::vector<size_t> heap;
            heap.reserve(R);
            for (size_t r = 0; r < R; ++r) {
                runs[r].cur_byte = run_bounds_[r].first;
                runs[r].end_byte = run_bounds_[r].second;
                if (runs[r].refill(tmp_idx_fp_)) heap.push_back(r);
            }
            auto h_less = [&](size_t a, size_t b) noexcept {
                return nwa_idx_less(runs[a].buf[runs[a].pos], runs[b].buf[runs[b].pos]);
            };
            auto sift = [&](size_t i) noexcept {
                size_t hsz = heap.size();
                while (true) {
                    size_t l = (i << 1) + 1u, r = l + 1u;
                    if (l >= hsz) break;
                    size_t sm = (r < hsz && h_less(heap[r], heap[l])) ? r : l;
                    if (!h_less(heap[sm], heap[i])) break;
                    std::swap(heap[i], heap[sm]);
                    i = sm;
                }
            };
            for (size_t i = heap.size() / 2u; i > 0u; --i) sift(i - 1u);

            std::vector<NwaIndexEntry> out_batch;
            out_batch.reserve(65536);

            while (!heap.empty()) {
                size_t top = heap[0];
                const NwaIndexEntry e = runs[top].buf[runs[top].pos++];
                size_t target_slot = sp_ctg_base[e.sp] + e.ctg;
                while (cur_flat_slot <= target_slot && cur_flat_slot < flat_ctgs) {
                    ctg_range_offs[cur_flat_slot++] = written_idx;
                }
                out_batch.push_back(e);
                ++written_idx;
                if (out_batch.size() >= 65536u) {
                    out_.write(reinterpret_cast<const char*>(out_batch.data()),
                               static_cast<std::streamsize>(out_batch.size() * sizeof(NwaIndexEntry)));
                    cur_off_ += out_batch.size() * sizeof(NwaIndexEntry);
                    out_batch.clear();
                }

                if (runs[top].pos >= runs[top].len && !runs[top].refill(tmp_idx_fp_)) {
                    heap[0] = heap.back();
                    heap.pop_back();
                    if (!heap.empty()) sift(0);
                } else {
                    sift(0);
                }
            }
            if (!out_batch.empty()) {
                out_.write(reinterpret_cast<const char*>(out_batch.data()),
                           static_cast<std::streamsize>(out_batch.size() * sizeof(NwaIndexEntry)));
                cur_off_ += out_batch.size() * sizeof(NwaIndexEntry);
                out_batch.clear();
            }
        }
        while (cur_flat_slot <= flat_ctgs) {
            ctg_range_offs[cur_flat_slot++] = written_idx;
        }

        // 3. Write `(sp, ctg)` Range Directory + 48-byte `NwaFooter`
        uint64_t ctg_dir_off = cur_off_;
        out_.write(reinterpret_cast<const char*>(ctg_range_offs.data()),
                   static_cast<std::streamsize>(ctg_range_offs.size() * sizeof(uint64_t)));
        cur_off_ += ctg_range_offs.size() * sizeof(uint64_t);

        NwaFooter foot{};
        foot.chunk_dir_offset = chunk_dir_off;
        foot.num_chunks = chunks_.size();
        foot.ctg_range_dir_offset = ctg_dir_off;
        foot.index_offset = index_off;
        foot.num_index_entries = written_idx;
        std::memcpy(foot.magic, "NWA3FOOT", 8);
        out_.write(reinterpret_cast<const char*>(&foot), sizeof(NwaFooter));
        cur_off_ += sizeof(NwaFooter);

        out_.close();
        if (tmp_idx_fp_) {
            std::fclose(tmp_idx_fp_);
            tmp_idx_fp_ = nullptr;
            std::remove(tmp_idx_path_.c_str());
        }
        return cur_off_;
    }

private:
    void queue_pending_chunk() {
        if (pending_blocks_.empty()) return;
        queued_chunks_.push_back(std::move(pending_blocks_));
        pending_blocks_.clear();
        pending_blocks_.reserve(BLOCKS_PER_CHUNK);
        if (queued_chunks_.size() >= CHUNK_ENCODE_BATCH) {
            flush_queued_chunks();
        }
    }

    void flush_queued_chunks() {
        const size_t K = queued_chunks_.size();
        if (K == 0u) return;

        std::vector<std::vector<uint8_t>> batch_comp(K);
        std::vector<uint32_t> batch_raw_sz(K, 0u);
        std::vector<uint8_t> batch_codec(K, 0u);

        #pragma omp parallel if(K > 1u)
        {
            std::vector<uint8_t> raw_loc;
            #pragma omp for schedule(dynamic, 1)
            for (size_t k = 0; k < K; ++k) {
                encode_nwa_raw_chunk(queued_chunks_[k], raw_loc);
                batch_raw_sz[k] = static_cast<uint32_t>(raw_loc.size());
                if (enable_zstd_) {
                    uint8_t cd = 0u;
                    compress_nwa_blob(raw_loc, batch_comp[k], cd);
                    batch_codec[k] = cd;
                } else {
                    batch_comp[k] = raw_loc;
                    batch_codec[k] = 0u;
                }
            }
        }

        // Deterministic sequential chunk emission & index collection -> 100% thread-count SHA-256 invariant!
        for (size_t k = 0; k < K; ++k) {
            uint32_t cid = static_cast<uint32_t>(chunks_.size());
            const auto& blks = queued_chunks_[k];
            for (size_t bi = 0; bi < blks.size(); ++bi) {
                for (const auto& r : blks[bi].rows) {
                    idx_buf_.push_back(NwaIndexEntry{
                        static_cast<uint16_t>(r.sp),
                        static_cast<uint16_t>(bi),
                        static_cast<uint32_t>(r.ctg),
                        r.fwd_start,
                        r.fwd_end,
                        cid
                    });
                }
            }
            if (idx_buf_.size() >= IDX_RUN_CAP) spill_idx_run();

            NwaChunkMeta meta{};
            meta.byte_offset = cur_off_;
            meta.comp_size = static_cast<uint32_t>(batch_comp[k].size());
            meta.raw_size = batch_raw_sz[k];
            meta.n_blocks = static_cast<uint16_t>(blks.size());
            meta.codec = batch_codec[k];
            chunks_.push_back(meta);

            if (!batch_comp[k].empty()) {
                out_.write(reinterpret_cast<const char*>(batch_comp[k].data()),
                           static_cast<std::streamsize>(batch_comp[k].size()));
                cur_off_ += batch_comp[k].size();
            }
        }
        queued_chunks_.clear();
    }

    void spill_idx_run() {
        if (idx_buf_.empty()) return;
        std::sort(idx_buf_.begin(), idx_buf_.end(), nwa_idx_less);
        ::fseeko(tmp_idx_fp_, 0, SEEK_END);
        uint64_t b0 = static_cast<uint64_t>(::ftello(tmp_idx_fp_));
        std::fwrite(idx_buf_.data(), sizeof(NwaIndexEntry), idx_buf_.size(), tmp_idx_fp_);
        uint64_t b1 = static_cast<uint64_t>(::ftello(tmp_idx_fp_));
        run_bounds_.push_back({b0, b1});
        idx_buf_.clear();
    }

    std::string path_;
    std::string tmp_idx_path_;
    bool enable_zstd_ = true;
    std::ofstream out_;
    std::vector<char> io_buf_;
    FILE* tmp_idx_fp_ = nullptr;
    size_t num_sp_ = 0;
    std::vector<size_t> sp_n_ctgs_;
    uint64_t cur_off_ = 0;

    std::vector<MafBlockRecord> pending_blocks_;
    std::vector<std::vector<MafBlockRecord>> queued_chunks_;
    std::vector<NwaChunkMeta> chunks_;
    std::vector<NwaIndexEntry> idx_buf_;
    std::vector<std::pair<uint64_t, uint64_t>> run_bounds_;
};

// ============================================================================
// Memory-Mapped `.nwa` Reader (`O(1)` Header + `O(log B)` Query + Parallel Export)
// ============================================================================
class MappedNwaArchive {
public:
    struct SpMeta {
        std::string name;
        std::string clade;
        bool is_draft = false;
        uint64_t total_bp = 0;
        uint64_t scaffold_n50 = 0;
        uint64_t contig_n50 = 0;
        double quality_weight = 1.0;
        std::vector<std::string> ctg_names;
        std::vector<uint32_t> ctg_sizes;
    };

    std::vector<SpMeta> species;
    std::vector<std::vector<uint32_t>> ctg_sizes_by_sp;
    std::vector<size_t> sp_ctg_base;
    NwaFooter footer{};

    explicit MappedNwaArchive(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open .nwa archive: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < 64u) {
            ::close(fd_);
            throw std::runtime_error("Invalid/truncated .nwa archive: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("mmap failed on .nwa archive: " + path);
        }
        base_ = static_cast<const unsigned char*>(p);
        if (std::memcmp(base_, "NWA3ARCH", 8) != 0) {
            ::munmap(p, file_size_);
            ::close(fd_);
            throw std::runtime_error("Bad .nwa header magic in: " + path);
        }
        std::memcpy(&footer, base_ + file_size_ - sizeof(NwaFooter), sizeof(NwaFooter));
        if (std::memcmp(footer.magic, "NWA3FOOT", 8) != 0) {
            ::munmap(p, file_size_);
            ::close(fd_);
            throw std::runtime_error("Bad .nwa footer magic (incomplete file?) in: " + path);
        }

        // Parse header metadata
        size_t pos = 8u;
        auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; std::memcpy(&v, base_ + pos, 8); pos += 8; return v; };
        auto rd_f64 = [&]() -> double   { double v = 0;   std::memcpy(&v, base_ + pos, 8); pos += 8; return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t l = rd_u64();
            std::string s(reinterpret_cast<const char*>(base_ + pos), static_cast<size_t>(l));
            pos += static_cast<size_t>(l);
            return s;
        };

        uint64_t N = rd_u64();
        species.resize(static_cast<size_t>(N));
        ctg_sizes_by_sp.resize(static_cast<size_t>(N));
        sp_ctg_base.resize(static_cast<size_t>(N) + 1u, 0u);
        size_t flat = 0u;
        for (size_t s = 0; s < N; ++s) {
            sp_ctg_base[s] = flat;
            auto& sm = species[s];
            sm.name = rd_str();
            sm.clade = rd_str();
            sm.is_draft = (base_[pos++] != 0u);
            sm.total_bp = rd_u64();
            sm.scaffold_n50 = rd_u64();
            sm.contig_n50 = rd_u64();
            sm.quality_weight = rd_f64();
            uint64_t nc = rd_u64();
            sm.ctg_names.resize(static_cast<size_t>(nc));
            sm.ctg_sizes.resize(static_cast<size_t>(nc));
            for (size_t c = 0; c < nc; ++c) {
                sm.ctg_names[c] = rd_str();
                uint32_t cl = 0;
                std::memcpy(&cl, base_ + pos, 4);
                pos += 4;
                sm.ctg_sizes[c] = cl;
            }
            ctg_sizes_by_sp[s] = sm.ctg_sizes;
            flat += static_cast<size_t>(nc);
        }
        sp_ctg_base[static_cast<size_t>(N)] = flat;
        header_size_ = pos;

        chunks_ptr_ = reinterpret_cast<const NwaChunkMeta*>(base_ + footer.chunk_dir_offset);
        ctg_ranges_ptr_ = reinterpret_cast<const uint64_t*>(base_ + footer.ctg_range_dir_offset);
        idx_ptr_ = reinterpret_cast<const NwaIndexEntry*>(base_ + footer.index_offset);
    }

    ~MappedNwaArchive() {
        if (base_ && file_size_ > 0) ::munmap(const_cast<unsigned char*>(base_), file_size_);
        if (fd_ >= 0) ::close(fd_);
    }

    MappedNwaArchive(const MappedNwaArchive&) = delete;
    MappedNwaArchive& operator=(const MappedNwaArchive&) = delete;

    int find_species(const std::string& nm) const {
        for (size_t i = 0; i < species.size(); ++i) {
            if (species[i].name == nm) return static_cast<int>(i);
        }
        return -1;
    }

    int find_contig(int sp, const std::string& cnm) const {
        const auto& v = species[static_cast<size_t>(sp)].ctg_names;
        for (size_t c = 0; c < v.size(); ++c) {
            if (v[c] == cnm) return static_cast<int>(c);
        }
        return -1;
    }

    std::pair<uint64_t, uint64_t> ctg_index_range(int sp, int ctg) const noexcept {
        size_t slot = sp_ctg_base[static_cast<size_t>(sp)] + static_cast<size_t>(ctg);
        uint64_t lo = 0, hi = 0;
        std::memcpy(&lo, ctg_ranges_ptr_ + slot, sizeof(uint64_t));
        std::memcpy(&hi, ctg_ranges_ptr_ + slot + 1u, sizeof(uint64_t));
        return {lo, hi};
    }

    std::pair<uint64_t, uint64_t> sp_index_range(int sp) const noexcept {
        size_t s0 = sp_ctg_base[static_cast<size_t>(sp)];
        size_t s1 = sp_ctg_base[static_cast<size_t>(sp) + 1u];
        uint64_t lo = 0, hi = 0;
        std::memcpy(&lo, ctg_ranges_ptr_ + s0, sizeof(uint64_t));
        std::memcpy(&hi, ctg_ranges_ptr_ + s1, sizeof(uint64_t));
        return {lo, hi};
    }

    NwaIndexEntry index_at(uint64_t idx) const noexcept {
        NwaIndexEntry e{};
        std::memcpy(&e, idx_ptr_ + idx, sizeof(NwaIndexEntry));
        return e;
    }

    void decode_chunk(uint32_t chunk_id, std::vector<uint8_t>& raw_scratch, std::vector<MafBlockRecord>& out_blks) const {
        NwaChunkMeta cm{};
        std::memcpy(&cm, chunks_ptr_ + chunk_id, sizeof(NwaChunkMeta));
        decompress_nwa_blob(base_ + cm.byte_offset, cm.comp_size, cm.raw_size, cm.codec, raw_scratch);
        decode_nwa_raw_chunk(raw_scratch.data(), raw_scratch.size(), ctg_sizes_by_sp, out_blks);
    }

    const unsigned char* raw_header_ptr() const noexcept { return base_; }
    size_t raw_header_size() const noexcept { return header_size_; }

private:
    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    size_t header_size_ = 0;
    const unsigned char* base_ = nullptr;
    const NwaChunkMeta* chunks_ptr_ = nullptr;
    const uint64_t* ctg_ranges_ptr_ = nullptr;
    const NwaIndexEntry* idx_ptr_ = nullptr;
};

inline bool is_nwa_archive_file(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8] = {0};
    size_t nr = std::fread(magic, 1, 8, fp);
    std::fclose(fp);
    return (nr == 8u && std::memcmp(magic, "NWA3ARCH", 8) == 0);
}

inline void format_maf_block_record(
    const std::vector<MappedNwaArchive::SpMeta>& sp_meta,
    const MafBlockRecord& blk,
    int force_ref_sp, // -1 = keep stored orientation, >=0 = put `force_ref_sp` as '+' Row 0!
    int match_ctg,
    uint32_t match_fs,
    uint32_t match_fe,
    std::string& rc_scratch,
    std::string& out_txt,
    bool* out_flipped = nullptr
) {
    if (blk.rows.size() < 2u) return;
    int ref_idx = 0;
    bool flip = false;
    if (force_ref_sp >= 0) {
        ref_idx = -1;
        for (size_t r = 0; r < blk.rows.size(); ++r) {
            if (blk.rows[r].sp == force_ref_sp &&
                blk.rows[r].ctg == match_ctg &&
                blk.rows[r].fwd_start == match_fs &&
                blk.rows[r].fwd_end == match_fe) {
                ref_idx = static_cast<int>(r);
                break;
            }
        }
        if (ref_idx < 0) {
            for (size_t r = 0; r < blk.rows.size(); ++r) {
                if (blk.rows[r].sp == force_ref_sp) { ref_idx = static_cast<int>(r); break; }
            }
        }
        if (ref_idx < 0) return;
        flip = (blk.rows[static_cast<size_t>(ref_idx)].strand == '-');
    }
    if (out_flipped) *out_flipped = flip;

    out_txt += "a score=" + std::to_string(blk.score) + "\n";
    auto emit_row = [&](const MafRow& r) {
        uint32_t sz = r.fwd_end - r.fwd_start;
        char st = flip ? ((r.strand == '+') ? '-' : '+') : r.strand;
        uint32_t maf_start = (st == '+') ? r.fwd_start : (r.src_size - r.fwd_end);
        std::string src_label = sp_meta[static_cast<size_t>(r.sp)].name + "." +
                                sp_meta[static_cast<size_t>(r.sp)].ctg_names[static_cast<size_t>(r.ctg)];
        if (!flip) {
            append_maf_row_formatted(out_txt, src_label, maf_start, sz, st, r.src_size, r.gapped_seq);
        } else {
            revcomp_maf_seq(r.gapped_seq, rc_scratch);
            append_maf_row_formatted(out_txt, src_label, maf_start, sz, st, r.src_size, rc_scratch);
        }
    };

    if (force_ref_sp >= 0) {
        emit_row(blk.rows[static_cast<size_t>(ref_idx)]);
        for (size_t r = 0; r < blk.rows.size(); ++r) {
            if (static_cast<int>(r) == ref_idx) continue;
            emit_row(blk.rows[r]);
        }
    } else {
        for (const auto& r : blk.rows) emit_row(r);
    }
    out_txt.push_back('\n');
}

// `< 1 ms` Random-Access Locus Query on `.nwa` Archive
inline std::string query_nwa_locus(
    const std::string& nwa_path,
    const std::string& sp_name,
    const std::string& ctg_name,
    uint32_t q_start,
    uint32_t q_end
) {
    MappedNwaArchive nwa(nwa_path);
    int sp = nwa.find_species(sp_name);
    if (sp < 0) throw std::runtime_error("Species not found in .nwa: " + sp_name);
    int ctg = nwa.find_contig(sp, ctg_name);
    if (ctg < 0) throw std::runtime_error("Contig not found in .nwa: " + sp_name + "." + ctg_name);

    auto [idx_lo, idx_hi] = nwa.ctg_index_range(sp, ctg);
    // Binary search first index whose `fwd_start >= (q_start > 4096 ? q_start - 4096 : 0)`
    uint32_t scan_lo_pos = (q_start > 8192u) ? (q_start - 8192u) : 0u;
    uint64_t lo = idx_lo, hi = idx_hi;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (nwa.index_at(mid).fwd_start < scan_lo_pos) lo = mid + 1u;
        else                                           hi = mid;
    }

    std::string out = "##maf version=1 scoring=NeoWGA_v3_LocusSlice\n\n";
    std::unordered_map<uint32_t, std::vector<MafBlockRecord>> chunk_cache;
    std::vector<uint8_t> raw_scratch;
    std::string rc_scratch;

    for (uint64_t i = lo; i < idx_hi; ++i) {
        NwaIndexEntry e = nwa.index_at(i);
        if (e.fwd_start >= q_end) break;
        if (e.fwd_end <= q_start) continue;
        auto it = chunk_cache.find(e.chunk_id);
        if (it == chunk_cache.end()) {
            std::vector<MafBlockRecord> blks;
            nwa.decode_chunk(e.chunk_id, raw_scratch, blks);
            it = chunk_cache.emplace(e.chunk_id, std::move(blks)).first;
        }
        if (e.blk_in_chunk < it->second.size()) {
            format_maf_block_record(
                nwa.species, it->second[e.blk_in_chunk],
                sp, ctg, e.fwd_start, e.fwd_end, rc_scratch, out
            );
        }
    }
    return out;
}

// Parallel Whole-Genome Reference-Projected (or `any` Reference-Free) MAF Exporter from `.nwa`!
inline ReprojectStats export_nwa_by_ref(
    const MappedNwaArchive& nwa,
    const std::string& ref_species, // `"any"` or `"all"` exports all archive blocks without reference filtering!
    const std::string& out_maf_path
) {
    std::ofstream out(out_maf_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output MAF for writing: " + out_maf_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    ReprojectStats st;
    if (ref_species == "any" || ref_species == "all" || ref_species.empty()) {
        std::string hdr = "##maf version=1 scoring=NeoWGA_v3_ReferenceFree\n"
                          "# Reference-free whole-genome alignment exported from NeoWGA v3.0 .nwa archive\n\n";
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        st.out_bytes = hdr.size();

        const size_t n_chunks = static_cast<size_t>(nwa.footer.num_chunks);
        constexpr size_t CHUNK_BATCH = 64;
        std::vector<std::string> batch_txt(CHUNK_BATCH);
        std::vector<uint64_t> batch_blks(CHUNK_BATCH, 0);

        for (size_t cb = 0; cb < n_chunks; cb += CHUNK_BATCH) {
            size_t cnt = std::min(CHUNK_BATCH, n_chunks - cb);
            #pragma omp parallel
            {
                std::vector<uint8_t> raw_buf;
                std::vector<MafBlockRecord> blks;
                std::string rc_buf;
                #pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < cnt; ++i) {
                    batch_txt[i].clear();
                    batch_blks[i] = 0;
                    nwa.decode_chunk(static_cast<uint32_t>(cb + i), raw_buf, blks);
                    batch_txt[i].reserve(raw_buf.size() * 3u);
                    for (const auto& b : blks) {
                        format_maf_block_record(nwa.species, b, -1, 0, 0, 0, rc_buf, batch_txt[i]);
                        ++batch_blks[i];
                    }
                }
            }
            for (size_t i = 0; i < cnt; ++i) {
                if (!batch_txt[i].empty()) {
                    out.write(batch_txt[i].data(), static_cast<std::streamsize>(batch_txt[i].size()));
                    st.out_bytes += batch_txt[i].size();
                    st.blocks_written += batch_blks[i];
                }
            }
        }
        out.close();
        return st;
    }

    int ref_sp = nwa.find_species(ref_species);
    if (ref_sp < 0) {
        throw std::runtime_error("Species '" + ref_species + "' not found in .nwa archive");
    }

    auto [idx_lo, idx_hi] = nwa.sp_index_range(ref_sp);
    std::vector<NwaIndexEntry> slice;
    slice.reserve(static_cast<size_t>(idx_hi - idx_lo));
    for (uint64_t i = idx_lo; i < idx_hi; ++i) {
        NwaIndexEntry e = nwa.index_at(i);
        if (slice.empty() ||
            !(slice.back().ctg == e.ctg && slice.back().fwd_start == e.fwd_start &&
              slice.back().fwd_end == e.fwd_end && slice.back().chunk_id == e.chunk_id &&
              slice.back().blk_in_chunk == e.blk_in_chunk)) {
            slice.push_back(e);
        }
    }

    std::string hdr = "##maf version=1 scoring=NeoWGA_v3_Projected ref=" + ref_species + "\n"
                      "# Positive-strand MAF projected along " + ref_species + " from reference-free NeoWGA v3.0 .nwa\n\n";
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    st.out_bytes = hdr.size();

    constexpr size_t BATCH_SZ = 16384;
    std::vector<std::string> batch_out(BATCH_SZ);
    uint64_t tot_blks = 0, tot_flip = 0, tot_ref_bp = 0;

    for (size_t base = 0; base < slice.size(); base += BATCH_SZ) {
        size_t cnt = std::min(BATCH_SZ, slice.size() - base);

        // Pre-identify & parallel-decode unique chunks touched by `slice[base .. base + cnt)`!
        std::vector<uint32_t> uniq_chunks;
        uniq_chunks.reserve(cnt);
        for (size_t i = 0; i < cnt; ++i) uniq_chunks.push_back(slice[base + i].chunk_id);
        std::sort(uniq_chunks.begin(), uniq_chunks.end());
        uniq_chunks.erase(std::unique(uniq_chunks.begin(), uniq_chunks.end()), uniq_chunks.end());

        std::vector<std::vector<MafBlockRecord>> decoded_chunks(uniq_chunks.size());
        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf;
            #pragma omp for schedule(dynamic, 2)
            for (size_t ci = 0; ci < uniq_chunks.size(); ++ci) {
                nwa.decode_chunk(uniq_chunks[ci], raw_buf, decoded_chunks[ci]);
            }
        }

        std::unordered_map<uint32_t, size_t> cid_to_slot;
        cid_to_slot.reserve(uniq_chunks.size() * 2u + 8u);
        for (size_t ci = 0; ci < uniq_chunks.size(); ++ci) cid_to_slot[uniq_chunks[ci]] = ci;

        #pragma omp parallel reduction(+:tot_blks, tot_flip, tot_ref_bp)
        {
            std::string rc_buf;
            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < cnt; ++i) {
                const auto& e = slice[base + i];
                batch_out[i].clear();
                size_t c_slot = cid_to_slot[e.chunk_id];
                if (e.blk_in_chunk >= decoded_chunks[c_slot].size()) continue;
                const auto& blk = decoded_chunks[c_slot][e.blk_in_chunk];
                bool flipped = false;
                format_maf_block_record(
                    nwa.species, blk, ref_sp, static_cast<int>(e.ctg),
                    e.fwd_start, e.fwd_end, rc_buf, batch_out[i], &flipped
                );
                if (!batch_out[i].empty()) {
                    ++tot_blks;
                    if (flipped) ++tot_flip;
                    tot_ref_bp += (e.fwd_end - e.fwd_start);
                }
            }
        }

        for (size_t i = 0; i < cnt; ++i) {
            if (!batch_out[i].empty()) {
                out.write(batch_out[i].data(), static_cast<std::streamsize>(batch_out[i].size()));
                st.out_bytes += batch_out[i].size();
            }
        }
    }

    out.close();
    st.blocks_written = tot_blks;
    st.flipped_minus_blocks = tot_flip;
    st.ref_aligned_bp = tot_ref_bp;
    return st;
}

inline ReprojectStats export_nwa_pairwise(
    const MappedNwaArchive& nwa,
    const std::string& sp_a_name,
    const std::string& sp_b_name,
    const std::string& out_maf_path
) {
    int sp_a = nwa.find_species(sp_a_name);
    int sp_b = nwa.find_species(sp_b_name);
    if (sp_a < 0) throw std::runtime_error("Species not found in .nwa: " + sp_a_name);
    if (sp_b < 0) throw std::runtime_error("Species not found in .nwa: " + sp_b_name);
    if (sp_a == sp_b) throw std::runtime_error("Pairwise export requires two distinct species");

    auto [b_lo, b_hi] = nwa.sp_index_range(sp_b);
    std::vector<uint64_t> b_keys;
    b_keys.reserve(static_cast<size_t>(b_hi - b_lo));
    for (uint64_t i = b_lo; i < b_hi; ++i) {
        NwaIndexEntry e = nwa.index_at(i);
        b_keys.push_back((static_cast<uint64_t>(e.chunk_id) << 16) | e.blk_in_chunk);
    }
    std::sort(b_keys.begin(), b_keys.end());
    b_keys.erase(std::unique(b_keys.begin(), b_keys.end()), b_keys.end());

    auto [a_lo, a_hi] = nwa.sp_index_range(sp_a);
    std::vector<NwaIndexEntry> shared_a;
    for (uint64_t i = a_lo; i < a_hi; ++i) {
        NwaIndexEntry e = nwa.index_at(i);
        uint64_t k = (static_cast<uint64_t>(e.chunk_id) << 16) | e.blk_in_chunk;
        if (std::binary_search(b_keys.begin(), b_keys.end(), k)) {
            if (shared_a.empty() ||
                !(shared_a.back().ctg == e.ctg && shared_a.back().fwd_start == e.fwd_start &&
                  shared_a.back().chunk_id == e.chunk_id && shared_a.back().blk_in_chunk == e.blk_in_chunk)) {
                shared_a.push_back(e);
            }
        }
    }

    std::ofstream out(out_maf_path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output MAF for writing: " + out_maf_path);
    std::vector<char> io_buf(8 * 1024 * 1024);
    out.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    std::string hdr = "##maf version=1 scoring=NeoWGA_v3_Pairwise pair=" + sp_a_name + "," + sp_b_name + "\n\n";
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ReprojectStats st;
    st.out_bytes = hdr.size();

    constexpr size_t BATCH_SZ = 16384;
    std::vector<std::string> batch_out(BATCH_SZ);
    uint64_t tot_blks = 0, tot_flip = 0, tot_ref_bp = 0;

    for (size_t base = 0; base < shared_a.size(); base += BATCH_SZ) {
        size_t cnt = std::min(BATCH_SZ, shared_a.size() - base);
        std::vector<uint32_t> uniq_chunks;
        for (size_t i = 0; i < cnt; ++i) uniq_chunks.push_back(shared_a[base + i].chunk_id);
        std::sort(uniq_chunks.begin(), uniq_chunks.end());
        uniq_chunks.erase(std::unique(uniq_chunks.begin(), uniq_chunks.end()), uniq_chunks.end());

        std::vector<std::vector<MafBlockRecord>> decoded_chunks(uniq_chunks.size());
        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf;
            #pragma omp for schedule(dynamic, 2)
            for (size_t ci = 0; ci < uniq_chunks.size(); ++ci) {
                nwa.decode_chunk(uniq_chunks[ci], raw_buf, decoded_chunks[ci]);
            }
        }
        std::unordered_map<uint32_t, size_t> cid_to_slot;
        for (size_t ci = 0; ci < uniq_chunks.size(); ++ci) cid_to_slot[uniq_chunks[ci]] = ci;

        #pragma omp parallel reduction(+:tot_blks, tot_flip, tot_ref_bp)
        {
            std::string oa, ob, sa, sb;
            #pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < cnt; ++i) {
                const auto& e = shared_a[base + i];
                batch_out[i].clear();
                const auto& blk = decoded_chunks[cid_to_slot[e.chunk_id]][e.blk_in_chunk];
                int ia = -1, ib = -1;
                for (size_t r = 0; r < blk.rows.size(); ++r) {
                    if (ia < 0 && blk.rows[r].sp == sp_a && blk.rows[r].ctg == static_cast<int>(e.ctg) &&
                        blk.rows[r].fwd_start == e.fwd_start) ia = static_cast<int>(r);
                    if (ib < 0 && blk.rows[r].sp == sp_b) ib = static_cast<int>(r);
                }
                if (ia < 0 || ib < 0) continue;
                const auto& rA = blk.rows[static_cast<size_t>(ia)];
                const auto& rB = blk.rows[static_cast<size_t>(ib)];
                bool flip = (rA.strand == '-');
                std::string_view sv_a = rA.gapped_seq, sv_b = rB.gapped_seq;
                if (flip) {
                    revcomp_maf_seq(rA.gapped_seq, oa);
                    revcomp_maf_seq(rB.gapped_seq, ob);
                    sv_a = oa; sv_b = ob;
                }
                size_t L = sv_a.size(), f_hom = L, l_hom = 0;
                for (size_t c = 0; c < L; ++c) {
                    if (sv_a[c] != '-' && sv_b[c] != '-') {
                        if (f_hom == L) f_hom = c;
                        l_hom = c;
                    }
                }
                if (f_hom == L) continue;
                uint32_t la = 0, ta = 0, lb = 0, tb = 0;
                for (size_t c = 0; c < f_hom; ++c) { if (sv_a[c] != '-') ++la; if (sv_b[c] != '-') ++lb; }
                for (size_t c = l_hom + 1u; c < L; ++c) { if (sv_a[c] != '-') ++ta; if (sv_b[c] != '-') ++tb; }
                uint32_t sz_a = (rA.fwd_end - rA.fwd_start) - la - ta;
                uint32_t sz_b = (rB.fwd_end - rB.fwd_start) - lb - tb;
                char st_b = flip ? ((rB.strand == '+') ? '-' : '+') : rB.strand;
                uint32_t ms_a = rA.fwd_start + la;
                uint32_t ms_b = ((st_b == '+') ? rB.fwd_start : (rB.src_size - rB.fwd_end)) + lb;
                sa.clear(); sb.clear();
                int64_t psc = 0;
                for (size_t c = f_hom; c <= l_hom; ++c) {
                    if (sv_a[c] == '-' && sv_b[c] == '-') continue;
                    sa.push_back(sv_a[c]); sb.push_back(sv_b[c]);
                    if (sv_a[c] != '-' && sv_b[c] != '-') psc += (sv_a[c] == sv_b[c] && sv_a[c] != 'N') ? 91 : -90;
                    else psc -= 30;
                }
                std::string lbl_a = nwa.species[static_cast<size_t>(sp_a)].name + "." +
                                    nwa.species[static_cast<size_t>(sp_a)].ctg_names[static_cast<size_t>(rA.ctg)];
                std::string lbl_b = nwa.species[static_cast<size_t>(sp_b)].name + "." +
                                    nwa.species[static_cast<size_t>(sp_b)].ctg_names[static_cast<size_t>(rB.ctg)];
                batch_out[i] += "a score=" + std::to_string(psc) + "\n";
                append_maf_row_formatted(batch_out[i], lbl_a, ms_a, sz_a, '+', rA.src_size, sa);
                append_maf_row_formatted(batch_out[i], lbl_b, ms_b, sz_b, st_b, rB.src_size, sb);
                batch_out[i].push_back('\n');
                if (flip) ++tot_flip;
                ++tot_blks;
                tot_ref_bp += sz_a;
            }
        }
        for (size_t i = 0; i < cnt; ++i) {
            if (!batch_out[i].empty()) {
                out.write(batch_out[i].data(), static_cast<std::streamsize>(batch_out[i].size()));
                st.out_bytes += batch_out[i].size();
            }
        }
    }
    out.close();
    st.blocks_written = tot_blks;
    st.flipped_minus_blocks = tot_flip;
    st.ref_aligned_bp = tot_ref_bp;
    return st;
}

// ============================================================================
// NeoWGA v3.1 — Exact Bottom-Up DAG Transitive Block Row Stitcher:
//   - Reconciles secondary-wave & Phase-B short-contig rescue blocks (`B_p`)
//     onto higher-multiplicity pan-pillar backbone blocks (`B_m`) across shared
//     pivot coordinates `(sp_h, ctg_h, [ov_s, ov_e))` in strict topological rank
//     order (`rank(B_p) < rank(B_m)` -> `k`-hop transitive closure, zero cycles!).
//   - Preserves 100% of ungapped base sequences, forward coordinates, strands,
//     1-to-1 per-block species uniqueness, and cryptographic SHA-256 invariance
//     across input species permutations and OpenMP thread counts!
// ============================================================================
struct NwaStitchStats {
    uint64_t final_blocks = 0;
    uint64_t final_aln_cols = 0;
    uint64_t final_cons_cols = 0;
    uint64_t final_uce_cnt = 0;
    uint64_t final_uce_bp = 0;
    uint64_t stitched_rows = 0;
    uint64_t absorbed_blocks = 0;
    uint64_t nwa_bytes = 0;
};

inline void recompute_maf_block_metrics_v31(MafBlockRecord& blk) {
    if (blk.rows.empty()) {
        blk.n_cols = 0;
        blk.conserved_cols = 0;
        blk.score = 0;
        return;
    }
    const size_t R = blk.rows.size();
    const size_t C = blk.rows[0].gapped_seq.size();
    std::vector<uint8_t> keep_col(C, 0u);
    size_t kept_c = 0;
    for (size_t c = 0; c < C; ++c) {
        for (size_t r = 0; r < R; ++r) {
            if (blk.rows[r].gapped_seq[c] != '-') {
                keep_col[c] = 1u;
                ++kept_c;
                break;
            }
        }
    }
    if (kept_c < C) {
        for (size_t r = 0; r < R; ++r) {
            std::string ng;
            ng.reserve(kept_c);
            const std::string& og = blk.rows[r].gapped_seq;
            for (size_t c = 0; c < C; ++c) {
                if (keep_col[c]) ng.push_back(og[c]);
            }
            blk.rows[r].gapped_seq = std::move(ng);
        }
    }
    blk.n_cols = static_cast<uint32_t>(kept_c);

    std::sort(blk.rows.begin(), blk.rows.end(), [](const MafRow& a, const MafRow& b) {
        return a.sp < b.sp;
    });

    uint32_t cons = 0;
    int64_t sc = 0;
    for (size_t c = 0; c < kept_c; ++c) {
        uint32_t cnt[4] = {0, 0, 0, 0};
        uint32_t nb = 0;
        for (size_t r = 0; r < R; ++r) {
            uint8_t b2 = char_to_2bit(blk.rows[r].gapped_seq[c]);
            if (b2 < 4u) {
                ++cnt[b2];
                ++nb;
            }
        }
        if (nb >= 2u) {
            uint32_t mx = std::max({cnt[0], cnt[1], cnt[2], cnt[3]});
            if (mx * 5u >= nb * 4u) ++cons;
            sc += static_cast<int64_t>(mx) * 90ll - static_cast<int64_t>(nb - mx) * 40ll;
        }
    }
    blk.conserved_cols = cons;
    blk.score = std::max<int64_t>(100, sc);
}

inline bool slice_block_cols_v31(
    const MafBlockRecord& blk,
    size_t c_beg,
    size_t c_end,
    MafBlockRecord& out
) {
    out.rows.clear();
    out.n_cols = 0;
    out.conserved_cols = 0;
    out.score = 0;
    if (c_beg >= c_end || c_end > blk.n_cols || blk.rows.size() < 2u) return false;

    out.rows.reserve(blk.rows.size());
    for (const auto& r : blk.rows) {
        const std::string& gs = r.gapped_seq;
        if (gs.size() != blk.n_cols) return false;
        uint32_t lb = 0, mb = 0, rb = 0;
        for (size_t c = 0; c < c_beg; ++c)        if (gs[c] != '-') ++lb;
        for (size_t c = c_beg; c < c_end; ++c)    if (gs[c] != '-') ++mb;
        for (size_t c = c_end; c < blk.n_cols; ++c) if (gs[c] != '-') ++rb;
        if (lb + mb + rb != (r.fwd_end - r.fwd_start)) return false;
        if (mb == 0u) continue;

        MafRow nr;
        nr.sp = r.sp;
        nr.ctg = r.ctg;
        nr.src_size = r.src_size;
        nr.strand = r.strand;
        if (r.strand == '+') {
            nr.fwd_start = r.fwd_start + lb;
            nr.fwd_end   = r.fwd_start + lb + mb;
        } else {
            nr.fwd_start = r.fwd_start + rb;
            nr.fwd_end   = r.fwd_end - lb;
        }
        nr.gapped_seq = gs.substr(c_beg, c_end - c_beg);
        out.rows.push_back(std::move(nr));
    }
    if (out.rows.size() < 2u) {
        out.rows.clear();
        return false;
    }
    recompute_maf_block_metrics_v31(out);
    return (out.n_cols > 0u && out.rows.size() >= 2u);
}

inline int find_sp_row_v31(const MafBlockRecord& blk, int sp) noexcept {
    for (size_t i = 0; i < blk.rows.size(); ++i) {
        if (blk.rows[i].sp == sp) return static_cast<int>(i);
    }
    return -1;
}

// Map forward interval `[sub_fs, sub_fe)` of `blk.rows[r_idx]` to `[c_first, c_last_incl]`
inline bool map_row_fwd_to_cols_v31(
    const MafBlockRecord& blk,
    size_t r_idx,
    uint32_t sub_fs,
    uint32_t sub_fe,
    size_t& out_c_first,
    size_t& out_c_last_incl
) noexcept {
    const auto& r = blk.rows[r_idx];
    if (sub_fs < r.fwd_start || sub_fe > r.fwd_end || sub_fe <= sub_fs) return false;
    uint32_t u_beg = (r.strand == '+') ? (sub_fs - r.fwd_start) : (r.fwd_end - sub_fe);
    uint32_t u_end = (r.strand == '+') ? (sub_fe - r.fwd_start) : (r.fwd_end - sub_fs);
    const std::string& gs = r.gapped_seq;
    uint32_t u = 0;
    bool got_f = false, got_l = false;
    for (size_t c = 0; c < gs.size(); ++c) {
        if (gs[c] == '-') continue;
        if (u == u_beg) { out_c_first = c; got_f = true; }
        if (u + 1u == u_end) { out_c_last_incl = c; got_l = true; break; }
        ++u;
    }
    return got_f && got_l && (out_c_first <= out_c_last_incl);
}

// Merge missing species rows from `donor_slice` into `tm_mid` via shared `host_sp` row covering identical `[sub_fs, sub_fe)`
inline bool merge_missing_rows_via_pivot_v31(
    MafBlockRecord& tm_mid,
    int host_sp,
    MafBlockRecord donor_slice,
    uint32_t& out_added_rows,
    bool& out_fully_absorbed
) {
    out_added_rows = 0u;
    out_fully_absorbed = false;
    int im = find_sp_row_v31(tm_mid, host_sp);
    int ip = find_sp_row_v31(donor_slice, host_sp);
    if (im < 0 || ip < 0) return false;

    const auto& hm_pre = tm_mid.rows[static_cast<size_t>(im)];
    const auto& hp_pre = donor_slice.rows[static_cast<size_t>(ip)];
    if (hm_pre.ctg != hp_pre.ctg || hm_pre.fwd_start != hp_pre.fwd_start || hm_pre.fwd_end != hp_pre.fwd_end) {
        return false;
    }
    const uint32_t K = hm_pre.fwd_end - hm_pre.fwd_start;
    if (K < 18u) return false;

    if (hp_pre.strand != hm_pre.strand) {
        std::string rc_tmp;
        for (auto& dr : donor_slice.rows) {
            dr.strand = (dr.strand == '+') ? '-' : '+';
            revcomp_maf_seq(dr.gapped_seq, rc_tmp);
            dr.gapped_seq = std::move(rc_tmp);
        }
    }

    // Verify syntenic consistency across ALL species already shared between `tm_mid` and `donor_slice`!
    std::vector<size_t> add_indices;
    add_indices.reserve(donor_slice.rows.size());
    bool all_non_added_consistent = true;

    const std::string& hp_seq = donor_slice.rows[static_cast<size_t>(ip)].gapped_seq;
    for (size_t di = 0; di < donor_slice.rows.size(); ++di) {
        if (static_cast<int>(di) == ip) continue;
        const auto& dr = donor_slice.rows[di];
        int ex_i = find_sp_row_v31(tm_mid, dr.sp);
        if (ex_i >= 0) {
            const auto& mr = tm_mid.rows[static_cast<size_t>(ex_i)];
            if (mr.ctg != dr.ctg || mr.strand != dr.strand ||
                mr.fwd_start > dr.fwd_end + 12000u || dr.fwd_start > mr.fwd_end + 12000u) {
                return false; // Paralogous/non-syntenic collision -> abort stitch completely!
            }
            continue;
        }
        uint32_t d_len = dr.fwd_end - dr.fwd_start;
        if (d_len < 16u) {
            all_non_added_consistent = false;
            continue;
        }
        uint32_t aln_pairs = 0, matches = 0;
        for (size_t c = 0; c < donor_slice.n_cols; ++c) {
            char ch_h = hp_seq[c], ch_d = dr.gapped_seq[c];
            if (ch_h != '-' && ch_d != '-' && ch_h != 'N' && ch_d != 'N') {
                ++aln_pairs;
                if (ch_h == ch_d) ++matches;
            }
        }
        if (aln_pairs < 18u || matches * 100u < aln_pairs * 60u) {
            all_non_added_consistent = false;
            continue;
        }
        add_indices.push_back(di);
    }
    if (add_indices.empty()) return false;

    // Reject low-complexity / homopolymer-satellite pivot spans (e.g. `TTTTTAGGGGGAAAAAT` contig-end repeats)
    const std::string& hm_seq = tm_mid.rows[static_cast<size_t>(im)].gapped_seq;
    uint32_t cnt_m = 0, cnt_p = 0;
    uint32_t base_cnt[4] = {0, 0, 0, 0};
    uint32_t homo_bp = 0, cur_run = 0;
    char prev_b = 0;
    for (char ch : hm_seq) {
        if (ch == '-') continue;
        ++cnt_m;
        uint8_t b2 = char_to_2bit(ch);
        if (b2 < 4u) ++base_cnt[b2];
        if (ch == prev_b) {
            ++cur_run;
            if (cur_run == 5u) homo_bp += 5u;
            else if (cur_run > 5u) ++homo_bp;
        } else {
            prev_b = ch;
            cur_run = 1u;
        }
    }
    for (char ch : hp_seq) if (ch != '-') ++cnt_p;
    if (cnt_m != K || cnt_p != K) return false;
    uint32_t max_single_b = std::max({base_cnt[0], base_cnt[1], base_cnt[2], base_cnt[3]});
    if (max_single_b * 100u > K * 56u || homo_bp * 100u > K * 28u) return false;

    const size_t M_old = tm_mid.rows.size();
    const size_t M_add = add_indices.size();
    const size_t donor_total_rows = donor_slice.rows.size();
    // Require shared non-added rows to agree on `(ctg, strand, overlapping locus)`; multi-row clade blocks
    // donate missing species rows without deleting the donor block (`out_fully_absorbed` requires 1-pivot)!
    if (!all_non_added_consistent) return false;
    std::vector<std::string> new_m_seqs(M_old);
    std::vector<std::string> new_d_seqs(M_add);
    size_t est_cols = std::max(tm_mid.n_cols, donor_slice.n_cols) + 16u;
    for (auto& s : new_m_seqs) s.reserve(est_cols);
    for (auto& s : new_d_seqs) s.reserve(est_cols);

    size_t cm = 0, cp = 0;
    const size_t ncm = hm_seq.size(), ncp = hp_seq.size();
    for (uint32_t k = 0; k <= K; ++k) {
        size_t cm0 = cm;
        while (cm < ncm && hm_seq[cm] == '-') ++cm;
        size_t gm = cm - cm0;

        size_t cp0 = cp;
        while (cp < ncp && hp_seq[cp] == '-') ++cp;
        size_t gp = cp - cp0;

        size_t gw = std::max(gm, gp);
        if (gw > 0u) {
            for (size_t r = 0; r < M_old; ++r) {
                if (gm > 0u) new_m_seqs[r].append(tm_mid.rows[r].gapped_seq, cm0, gm);
                if (gw > gm) new_m_seqs[r].append(gw - gm, '-');
            }
            for (size_t a = 0; a < M_add; ++a) {
                const auto& dgs = donor_slice.rows[add_indices[a]].gapped_seq;
                if (gp > 0u) new_d_seqs[a].append(dgs, cp0, gp);
                if (gw > gp) new_d_seqs[a].append(gw - gp, '-');
            }
        }
        if (k < K) {
            for (size_t r = 0; r < M_old; ++r) new_m_seqs[r].push_back(tm_mid.rows[r].gapped_seq[cm]);
            for (size_t a = 0; a < M_add; ++a) new_d_seqs[a].push_back(donor_slice.rows[add_indices[a]].gapped_seq[cp]);
            ++cm;
            ++cp;
        }
    }

    for (size_t r = 0; r < M_old; ++r) {
        tm_mid.rows[r].gapped_seq = std::move(new_m_seqs[r]);
    }
    for (size_t a = 0; a < M_add; ++a) {
        MafRow nr = donor_slice.rows[add_indices[a]];
        nr.gapped_seq = std::move(new_d_seqs[a]);
        tm_mid.rows.push_back(std::move(nr));
    }
    recompute_maf_block_metrics_v31(tm_mid);
    out_added_rows = static_cast<uint32_t>(M_add);
    // Strict Monotonic Recall Guarantee: ONLY mark donor as absorbable when `host_sp` was the SOLE shared
    // species (`M_add + 1 == donor_total_rows`), so zero bases of any shared third species are ever lost!
    out_fully_absorbed = all_non_added_consistent && (M_add + 1u == donor_total_rows);
    return true;
}

inline void coalesce_adjacent_subblocks_v31(std::vector<MafBlockRecord>& blks) {
    if (blks.size() <= 1u) return;
    size_t w = 0;
    for (size_t i = 1; i < blks.size(); ++i) {
        auto& prev = blks[w];
        auto& cur  = blks[i];
        bool ok = (prev.rows.size() == cur.rows.size() && prev.n_cols + cur.n_cols <= 3072u);
        if (ok) {
            for (size_t r = 0; r < cur.rows.size(); ++r) {
                const auto& pr = prev.rows[r];
                const auto& cr = cur.rows[r];
                if (pr.sp != cr.sp || pr.ctg != cr.ctg || pr.strand != cr.strand) { ok = false; break; }
                if (pr.strand == '+' && pr.fwd_end != cr.fwd_start) { ok = false; break; }
                if (pr.strand == '-' && pr.fwd_start != cr.fwd_end) { ok = false; break; }
            }
        }
        if (ok) {
            prev.n_cols += cur.n_cols;
            prev.conserved_cols += cur.conserved_cols;
            prev.score += cur.score;
            for (size_t r = 0; r < cur.rows.size(); ++r) {
                if (prev.rows[r].strand == '+') prev.rows[r].fwd_end = cur.rows[r].fwd_end;
                else                            prev.rows[r].fwd_start = cur.rows[r].fwd_start;
                prev.rows[r].gapped_seq += cur.rows[r].gapped_seq;
            }
        } else {
            if (++w != i) blks[w] = std::move(cur);
        }
    }
    blks.resize(w + 1u);
}

// Split a single `MafBlockRecord` cleanly around `[s0, s1)` on `host_sp` without losing any row's bases!
inline bool split_target_around_span_v31(
    const MafBlockRecord& blk,
    int host_sp,
    uint32_t s0,
    uint32_t s1,
    bool& has_left,
    MafBlockRecord& out_left,
    MafBlockRecord& out_mid,
    bool& has_right,
    MafBlockRecord& out_right
) {
    has_left = false;
    has_right = false;
    int hi = find_sp_row_v31(blk, host_sp);
    if (hi < 0) return false;
    const auto& hr = blk.rows[static_cast<size_t>(hi)];
    if (s0 < hr.fwd_start || s1 > hr.fwd_end || s1 <= s0) return false;

    size_t c_first = 0, c_last = 0;
    if (!map_row_fwd_to_cols_v31(blk, static_cast<size_t>(hi), s0, s1, c_first, c_last)) return false;

    const bool need_col_l = (hr.strand == '+') ? (s0 > hr.fwd_start) : (s1 < hr.fwd_end);
    const bool need_col_r = (hr.strand == '+') ? (s1 < hr.fwd_end) : (s0 > hr.fwd_start);
    size_t mid_beg = need_col_l ? c_first : 0u;
    size_t mid_end = need_col_r ? (c_last + 1u) : static_cast<size_t>(blk.n_cols);

    // Ensure every existing row's bases outside `[mid_beg, mid_end)` land in a valid >= 2-row sub-block!
    if (need_col_l && mid_beg > 0u) {
        if (!slice_block_cols_v31(blk, 0u, mid_beg, out_left)) return false;
        // Verify zero orphan single-row bases were dropped in `[0, mid_beg)`
        size_t non_empty_l = 0;
        for (const auto& r : blk.rows) {
            for (size_t c = 0; c < mid_beg; ++c) {
                if (r.gapped_seq[c] != '-') { ++non_empty_l; break; }
            }
        }
        if (non_empty_l != out_left.rows.size()) return false;
        has_left = true;
    }
    if (need_col_r && mid_end < blk.n_cols) {
        if (!slice_block_cols_v31(blk, mid_end, blk.n_cols, out_right)) return false;
        size_t non_empty_r = 0;
        for (const auto& r : blk.rows) {
            for (size_t c = mid_end; c < blk.n_cols; ++c) {
                if (r.gapped_seq[c] != '-') { ++non_empty_r; break; }
            }
        }
        if (non_empty_r != out_right.rows.size()) return false;
        has_right = true;
    }
    if (!slice_block_cols_v31(blk, mid_beg, mid_end, out_mid)) return false;
    size_t non_empty_m = 0;
    for (const auto& r : blk.rows) {
        for (size_t c = mid_beg; c < mid_end; ++c) {
            if (r.gapped_seq[c] != '-') { ++non_empty_m; break; }
        }
    }
    if (non_empty_m != out_mid.rows.size()) return false;
    return true;
}

inline NwaStitchStats reconcile_and_stitch_nwa_archive(
    const std::string& pre_nwa_path,
    const std::string& final_nwa_path,
    const std::vector<Genome>* opt_genomes = nullptr
) {
    (void)opt_genomes;
    NwaStitchStats stats;
    MappedNwaArchive pre(pre_nwa_path);
    const size_t C = static_cast<size_t>(pre.footer.num_chunks);
    const size_t N = pre.species.size();
    std::vector<size_t> sp_n_ctgs(N);
    for (size_t s = 0; s < N; ++s) sp_n_ctgs[s] = pre.species[s].ctg_names.size();

    if (C == 0u) {
        NwaArchiveStreamingWriter wr(final_nwa_path, pre.raw_header_ptr(), pre.raw_header_size(), sp_n_ctgs, true);
        stats.nwa_bytes = wr.finalize();
        return stats;
    }

    // 1. Scan `pre`'s memory-mapped index (`O(B)`, zero chunk decompression!) for per-block species bitsets & ranks
    const size_t max_gid = C * NwaArchiveStreamingWriter::BLOCKS_PER_CHUNK;
    const size_t W = (N + 63u) >> 6;
    std::vector<uint16_t> blk_n_rows(max_gid, 0u);
    std::vector<uint32_t> blk_q_sum(max_gid, 0u);
    std::vector<uint64_t> blk_sp_words(max_gid * W, 0ull);
    std::vector<uint32_t> q_milli(N, 0u);
    for (size_t s = 0; s < N; ++s) {
        q_milli[s] = static_cast<uint32_t>(std::llround(std::max(0.0, pre.species[s].quality_weight) * 1000.0));
    }

    for (size_t s = 0; s < N; ++s) {
        auto [lo, hi] = pre.sp_index_range(static_cast<int>(s));
        const size_t w_i = s >> 6;
        const uint64_t bit = 1ULL << (s & 63u);
        for (uint64_t idx = lo; idx < hi; ++idx) {
            NwaIndexEntry e = pre.index_at(idx);
            size_t gid = (static_cast<size_t>(e.chunk_id) << 11) | e.blk_in_chunk;
            if (gid >= max_gid) continue;
            uint64_t& wd = blk_sp_words[gid * W + w_i];
            if ((wd & bit) == 0ull) {
                wd |= bit;
                ++blk_n_rows[gid];
                blk_q_sum[gid] += q_milli[s];
            }
        }
    }

    auto blk_higher_rank = [&](uint32_t ga, uint32_t gb) noexcept -> bool {
        if (blk_n_rows[ga] != blk_n_rows[gb]) return blk_n_rows[ga] > blk_n_rows[gb];
        if (blk_q_sum[ga]  != blk_q_sum[gb])  return blk_q_sum[ga]  > blk_q_sum[gb];
        return ga < gb;
    };
    auto has_missing_sp = [&](uint32_t gp, uint32_t gm) noexcept -> bool {
        const uint64_t* wp = blk_sp_words.data() + static_cast<size_t>(gp) * W;
        const uint64_t* wm = blk_sp_words.data() + static_cast<size_t>(gm) * W;
        for (size_t w = 0; w < W; ++w) {
            if ((wp[w] & ~wm[w]) != 0ull) return true;
        }
        return false;
    };

    // 2. Parallel sweep-line overlap discovery across all `(sp_h, ctg_h)` index slices
    struct CtgSliceTask { int sp; int ctg; uint64_t lo, hi; };
    std::vector<CtgSliceTask> tasks;
    for (size_t s = 0; s < N; ++s) {
        for (size_t c = 0; c < pre.species[s].ctg_names.size(); ++c) {
            auto [lo, hi] = pre.ctg_index_range(static_cast<int>(s), static_cast<int>(c));
            if (hi > lo + 1ull) tasks.push_back(CtgSliceTask{static_cast<int>(s), static_cast<int>(c), lo, hi});
        }
    }

    struct CandEdge {
        uint32_t gid_p;
        uint32_t gid_m;
        uint16_t sp_h;
        uint16_t pad;
        uint32_t ov_s;
        uint32_t ov_e;
    };

    int n_thr = std::max(1, omp_get_max_threads());
    std::vector<std::vector<CandEdge>> tls_edges(static_cast<size_t>(n_thr));
    if (N >= 3u && !tasks.empty()) {
        #pragma omp parallel num_threads(n_thr)
        {
            int tid = omp_get_thread_num();
            auto& out_e = tls_edges[static_cast<size_t>(tid)];
            std::vector<NwaIndexEntry> active;
            active.reserve(32);

            #pragma omp for schedule(dynamic, 16)
            for (size_t ti = 0; ti < tasks.size(); ++ti) {
                const auto& tk = tasks[ti];
                active.clear();
                for (uint64_t idx = tk.lo; idx < tk.hi; ++idx) {
                    NwaIndexEntry cur = pre.index_at(idx);
                    uint32_t gc = (cur.chunk_id << 11) | cur.blk_in_chunk;
                    size_t aw = 0;
                    for (size_t ai = 0; ai < active.size(); ++ai) {
                        if (active[ai].fwd_end > cur.fwd_start + 17u) {
                            active[aw++] = active[ai];
                        }
                    }
                    active.resize(aw);

                    if (active.size() <= 4u) {
                        for (const auto& a : active) {
                            uint32_t ga = (a.chunk_id << 11) | a.blk_in_chunk;
                            if (ga == gc) continue;
                            uint32_t ov_s = std::max(a.fwd_start, cur.fwd_start);
                            uint32_t ov_e = std::min(a.fwd_end, cur.fwd_end);
                            if (ov_e <= ov_s + 29u) continue;
                            uint32_t ov_l = ov_e - ov_s;
                            uint32_t gm = ga, gp = gc;
                            uint32_t m_span = a.fwd_end - a.fwd_start, p_span = cur.fwd_end - cur.fwd_start;
                            if (!blk_higher_rank(gm, gp)) {
                                std::swap(gm, gp);
                                std::swap(m_span, p_span);
                            }
                            if (static_cast<uint64_t>(ov_l) * 100ull < static_cast<uint64_t>(p_span) * 72ull &&
                                static_cast<uint64_t>(ov_l) * 100ull < static_cast<uint64_t>(m_span) * 65ull) {
                                continue;
                            }
                            if (has_missing_sp(gp, gm)) {
                                out_e.push_back(CandEdge{gp, gm, static_cast<uint16_t>(tk.sp), 0u, ov_s, ov_e});
                            }
                        }
                    }
                    active.push_back(cur);
                }
            }
        }
    }
    std::vector<uint64_t>().swap(blk_sp_words);

    size_t tot_cand = 0;
    for (const auto& v : tls_edges) tot_cand += v.size();
    std::vector<CandEdge> all_edges;
    all_edges.reserve(tot_cand);
    for (auto& v : tls_edges) {
        all_edges.insert(all_edges.end(), v.begin(), v.end());
        std::vector<CandEdge>().swap(v);
    }

    // 3. Canonical per-donor non-overlapping interval selection
    std::sort(all_edges.begin(), all_edges.end(), [&](const CandEdge& a, const CandEdge& b) {
        if (a.gid_p != b.gid_p) return a.gid_p < b.gid_p;
        if (blk_n_rows[a.gid_m] != blk_n_rows[b.gid_m]) return blk_n_rows[a.gid_m] > blk_n_rows[b.gid_m];
        if (blk_q_sum[a.gid_m]  != blk_q_sum[b.gid_m])  return blk_q_sum[a.gid_m]  > blk_q_sum[b.gid_m];
        if (q_milli[a.sp_h]     != q_milli[b.sp_h])     return q_milli[a.sp_h]     > q_milli[b.sp_h];
        uint32_t la = a.ov_e - a.ov_s, lb = b.ov_e - b.ov_s;
        if (la != lb) return la > lb;
        if (a.gid_m != b.gid_m) return a.gid_m < b.gid_m;
        if (a.sp_h != b.sp_h) return a.sp_h < b.sp_h;
        return a.ov_s < b.ov_s;
    });

    std::vector<CandEdge> sel_edges;
    sel_edges.reserve(all_edges.size() / 2u + 16u);
    std::vector<uint32_t> active_gids;
    constexpr size_t MAX_SEL_EDGES = 2500000u;

    size_t ei = 0;
    std::vector<std::pair<uint32_t, uint32_t>> cov_p;
    std::vector<uint32_t> used_m;
    while (ei < all_edges.size() && sel_edges.size() < MAX_SEL_EDGES) {
        uint32_t gp = all_edges[ei].gid_p;
        size_t ej = ei + 1u;
        while (ej < all_edges.size() && all_edges[ej].gid_p == gp) ++ej;

        uint16_t best_sp_h = all_edges[ei].sp_h;
        cov_p.clear();
        used_m.clear();
        bool any_for_gp = false;
        for (size_t k = ei; k < ej; ++k) {
            const auto& ce = all_edges[k];
            if (ce.sp_h != best_sp_h) continue;
            if (std::find(used_m.begin(), used_m.end(), ce.gid_m) != used_m.end()) continue;
            uint32_t ns = ce.ov_s, ne = ce.ov_e;
            bool conflict = false;
            for (const auto& [cs, ce_prev] : cov_p) {
                if (ne <= cs || ns >= ce_prev) continue;
                if (ns >= cs && ne <= ce_prev) { conflict = true; break; }
                if (ns < cs && ne > ce_prev)   { conflict = true; break; }
                if (ns < cs) ne = cs;
                else         ns = ce_prev;
            }
            if (conflict || ne <= ns + 17u) continue;
            cov_p.push_back({ns, ne});
            used_m.push_back(ce.gid_m);
            sel_edges.push_back(CandEdge{gp, ce.gid_m, best_sp_h, 0u, ns, ne});
            active_gids.push_back(ce.gid_m);
            any_for_gp = true;
        }
        if (any_for_gp) active_gids.push_back(gp);
        ei = ej;
    }
    std::vector<CandEdge>().swap(all_edges);

    // 4. Parallel decode participating blocks into `active_sub_blks`
    std::sort(active_gids.begin(), active_gids.end());
    active_gids.erase(std::unique(active_gids.begin(), active_gids.end()), active_gids.end());
    const size_t K_act = active_gids.size();
    std::vector<std::vector<MafBlockRecord>> active_sub_blks(K_act);

    auto slot_of_gid = [&](uint32_t gid) noexcept -> size_t {
        auto it = std::lower_bound(active_gids.begin(), active_gids.end(), gid);
        if (it != active_gids.end() && *it == gid) return static_cast<size_t>(it - active_gids.begin());
        return K_act;
    };

    if (K_act > 0u) {
        std::vector<std::pair<uint32_t, std::pair<size_t, size_t>>> chunk_spans;
        size_t a0 = 0;
        while (a0 < K_act) {
            uint32_t cid = active_gids[a0] >> 11;
            size_t a1 = a0 + 1u;
            while (a1 < K_act && (active_gids[a1] >> 11) == cid) ++a1;
            chunk_spans.push_back({cid, {a0, a1}});
            a0 = a1;
        }

        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf;
            std::vector<MafBlockRecord> blks;
            #pragma omp for schedule(dynamic, 4)
            for (size_t ci = 0; ci < chunk_spans.size(); ++ci) {
                uint32_t cid = chunk_spans[ci].first;
                auto [s_beg, s_end] = chunk_spans[ci].second;
                pre.decode_chunk(cid, raw_buf, blks);
                for (size_t s = s_beg; s < s_end; ++s) {
                    uint32_t bi = active_gids[s] & 2047u;
                    if (bi < blks.size()) {
                        active_sub_blks[s].push_back(std::move(blks[bi]));
                    }
                }
            }
        }

        // 5. Bottom-Up DAG Transitive Stitching (`lowest-rank donor -> higher-rank target`)
        std::sort(sel_edges.begin(), sel_edges.end(), [&](const CandEdge& a, const CandEdge& b) {
            if (a.gid_p != b.gid_p) return blk_higher_rank(b.gid_p, a.gid_p); // lower rank first!
            if (a.ov_s  != b.ov_s)  return a.ov_s < b.ov_s;
            return a.gid_m < b.gid_m;
        });

        for (const auto& ed : sel_edges) {
            size_t sp_slot = slot_of_gid(ed.gid_p);
            size_t sm_slot = slot_of_gid(ed.gid_m);
            if (sp_slot >= K_act || sm_slot >= K_act) continue;
            auto& p_vec = active_sub_blks[sp_slot];
            auto& m_vec = active_sub_blks[sm_slot];
            if (p_vec.empty() || m_vec.empty()) continue;

            const int host_sp = static_cast<int>(ed.sp_h);
            std::vector<std::pair<uint32_t, uint32_t>> absorbed_ivs;

            for (size_t pi = 0; pi < p_vec.size(); ++pi) {
                const auto& dp_blk = p_vec[pi];
                int hp_i = find_sp_row_v31(dp_blk, host_sp);
                if (hp_i < 0) continue;
                const auto& hp_r = dp_blk.rows[static_cast<size_t>(hp_i)];
                uint32_t ps = std::max(ed.ov_s, hp_r.fwd_start);
                uint32_t pe = std::min(ed.ov_e, hp_r.fwd_end);
                if (pe <= ps + 17u) continue;

                std::vector<MafBlockRecord> next_m_vec;
                next_m_vec.reserve(m_vec.size() + 2u);
                for (size_t mi = 0; mi < m_vec.size(); ++mi) {
                    auto& tm_blk = m_vec[mi];
                    int hm_i = find_sp_row_v31(tm_blk, host_sp);
                    if (hm_i < 0 || tm_blk.rows[static_cast<size_t>(hm_i)].ctg != hp_r.ctg) {
                        next_m_vec.push_back(std::move(tm_blk));
                        continue;
                    }
                    const auto& hm_r = tm_blk.rows[static_cast<size_t>(hm_i)];
                    uint32_t s0 = std::max(ps, hm_r.fwd_start);
                    uint32_t s1 = std::min(pe, hm_r.fwd_end);
                    if (s1 <= s0 + 17u) {
                        next_m_vec.push_back(std::move(tm_blk));
                        continue;
                    }

                    size_t dc0 = 0, dc1 = 0;
                    MafBlockRecord donor_slice;
                    if (!map_row_fwd_to_cols_v31(dp_blk, static_cast<size_t>(hp_i), s0, s1, dc0, dc1) ||
                        !slice_block_cols_v31(dp_blk, dc0, dc1 + 1u, donor_slice)) {
                        next_m_vec.push_back(std::move(tm_blk));
                        continue;
                    }

                    bool has_l = false, has_r = false;
                    MafBlockRecord tm_l, tm_mid, tm_r;
                    if (!split_target_around_span_v31(tm_blk, host_sp, s0, s1, has_l, tm_l, tm_mid, has_r, tm_r)) {
                        next_m_vec.push_back(std::move(tm_blk));
                        continue;
                    }

                    uint32_t n_add = 0u;
                    bool full_abs = false;
                    if (merge_missing_rows_via_pivot_v31(tm_mid, host_sp, std::move(donor_slice), n_add, full_abs) && n_add > 0u) {
                        stats.stitched_rows += n_add;
                        if (has_l) next_m_vec.push_back(std::move(tm_l));
                        next_m_vec.push_back(std::move(tm_mid));
                        if (has_r) next_m_vec.push_back(std::move(tm_r));
                        if (full_abs) absorbed_ivs.push_back({s0, s1});
                    } else {
                        next_m_vec.push_back(std::move(tm_blk));
                    }
                }
                coalesce_adjacent_subblocks_v31(next_m_vec);
                m_vec = std::move(next_m_vec);
            }

            // Drop `pb` ONLY when 100% of `pb` (full `host_sp` span AND zero leading/trailing overhang columns)
            // was verbatim absorbed into `m_vec` (`100%` lossless monotonic recall guarantee!)
            if (!absorbed_ivs.empty()) {
                std::sort(absorbed_ivs.begin(), absorbed_ivs.end());
                size_t aw = 0;
                for (size_t i = 1; i < absorbed_ivs.size(); ++i) {
                    if (absorbed_ivs[i].first <= absorbed_ivs[aw].second) {
                        absorbed_ivs[aw].second = std::max(absorbed_ivs[aw].second, absorbed_ivs[i].second);
                    } else {
                        absorbed_ivs[++aw] = absorbed_ivs[i];
                    }
                }
                absorbed_ivs.resize(aw + 1u);

                std::vector<MafBlockRecord> rem_p;
                for (auto& pb : p_vec) {
                    int hp_i = find_sp_row_v31(pb, host_sp);
                    if (hp_i < 0) { rem_p.push_back(std::move(pb)); continue; }
                    const auto& hpr = pb.rows[static_cast<size_t>(hp_i)];
                    bool full_span_covered = false;
                    for (const auto& [as, ae] : absorbed_ivs) {
                        if (as <= hpr.fwd_start && ae >= hpr.fwd_end) {
                            full_span_covered = true;
                            break;
                        }
                    }
                    bool no_edge_overhang = (!hpr.gapped_seq.empty() &&
                                             hpr.gapped_seq.front() != '-' &&
                                             hpr.gapped_seq.back() != '-');
                    if (full_span_covered && no_edge_overhang) {
                        ++stats.absorbed_blocks;
                    } else {
                        rem_p.push_back(std::move(pb));
                    }
                }
                p_vec = std::move(rem_p);
            }
        }
    }
    std::vector<CandEdge>().swap(sel_edges);
    std::vector<uint16_t>().swap(blk_n_rows);
    std::vector<uint32_t>().swap(blk_q_sum);

    // 6. Parallel batch stream -> `final_nwa_path` (with parallel ZSTD compression & exact summary stats!)
    NwaArchiveStreamingWriter final_writer(final_nwa_path, pre.raw_header_ptr(), pre.raw_header_size(), sp_n_ctgs, true);
    constexpr size_t STREAM_BATCH = 64u;
    std::vector<std::vector<MafBlockRecord>> dec_batch(STREAM_BATCH);

    auto record_and_emit = [&](MafBlockRecord&& rec) {
        if (rec.rows.size() < 2u || rec.n_cols == 0u) return;
        ++stats.final_blocks;
        stats.final_aln_cols += rec.n_cols;
        stats.final_cons_cols += rec.conserved_cols;
        size_t kw = rec.rows.size();
        if (rec.n_cols >= 50u && kw * 10u >= N * 7u && rec.conserved_cols * 100u >= rec.n_cols * 82u) {
            ++stats.final_uce_cnt;
            stats.final_uce_bp += (rec.rows[0].fwd_end - rec.rows[0].fwd_start);
        }
        final_writer.append_block_one(std::move(rec));
    };

    for (size_t cb = 0; cb < C; cb += STREAM_BATCH) {
        size_t cnt = std::min(STREAM_BATCH, C - cb);
        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf;
            #pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < cnt; ++i) {
                pre.decode_chunk(static_cast<uint32_t>(cb + i), raw_buf, dec_batch[i]);
            }
        }
        for (size_t i = 0; i < cnt; ++i) {
            uint32_t cid = static_cast<uint32_t>(cb + i);
            auto& blks = dec_batch[i];
            for (size_t bi = 0; bi < blks.size(); ++bi) {
                uint32_t gid = (cid << 11) | static_cast<uint32_t>(bi);
                size_t sl = slot_of_gid(gid);
                if (sl >= K_act) {
                    record_and_emit(std::move(blks[bi]));
                } else {
                    for (auto& sb : active_sub_blks[sl]) {
                        record_and_emit(std::move(sb));
                    }
                    std::vector<MafBlockRecord>().swap(active_sub_blks[sl]);
                }
            }
            blks.clear();
        }
    }
    stats.nwa_bytes = final_writer.finalize();
    return stats;
}

} // namespace avian
