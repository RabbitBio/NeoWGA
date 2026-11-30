#pragma once

#include "align_engines.hpp"
#include "seq_store.hpp"
#include <cstdint>
#include <vector>

namespace avian {

struct GPUBatchBox {
    int pair_idx;
    int sp_a, ctg_a;
    uint32_t sa, ea;
    int sp_b, ctg_b;
    uint32_t sb, eb;
    uint32_t tot_b;
    char strand;
    uint8_t high_gc;
    uint8_t is_close;
    uint8_t is_rescue;
    int32_t min_score;
    uint8_t source_mode;
};

#ifdef USE_CUDA
class CudaGenomeContext {
public:
    CudaGenomeContext() = default;
    ~CudaGenomeContext();

    // Upload all N genomes (2-bit forward, reverse-complement, and softmask) once to all active GPUs!
    void upload_genomes(const std::vector<Genome>& genomes);

    // Execute a massive batch of Synteny Boxes across all active RTX A6000 GPUs in parallel,
    // returning per-box RawHSP vectors ready for CPU colinear chaining!
    void run_boxes_on_gpus(
        const std::vector<Genome>& genomes,
        const std::vector<GPUBatchBox>& boxes,
        std::vector<std::vector<RawHSP>>& out_box_hsps
    );

    int num_gpus() const { return n_gpus_; }

private:
    struct DeviceData {
        int dev_id = 0;
        uint8_t* d_fwd_pool = nullptr; // 1 byte/bp packed: `((softmask & 1) << 3) | (seq2b & 7)` -> halves VRAM to 24 GB for 12 Gb!
        uint8_t* d_rc_pool = nullptr;  // 1 byte/bp packed reverse-complement + rc_mask
        size_t pool_bytes = 0;
        void* d_tasks = nullptr;       // persistent DevBoxTask buffer (eliminates per-wave cudaMalloc global sync!)
        void* d_hsps = nullptr;        // persistent DevRawHSP buffer
        uint32_t* d_cnt = nullptr;     // persistent atomic HSP counter
        uint32_t cap_hsps = 0;
        void* h_tasks_pin = nullptr;   // pinned host DevBoxTask buffer for true async PCIe DMA
        void* h_hsps_pin = nullptr;    // pinned host DevRawHSP buffer (4M entries = 112 MB)
        uint32_t h_hsps_pin_cap = 0;
        uint32_t* h_cnt_pin = nullptr; // pinned host counter
        void* stream = nullptr;        // persistent non-blocking cudaStream_t
    };
    int n_gpus_ = 0;
    std::vector<DeviceData> devs_;
    // Host offset lookup: contig_global_offset[sp][ctg] -> byte offset in pool
    std::vector<std::vector<size_t>> ctg_offsets_;
};
#endif

} // namespace avian
