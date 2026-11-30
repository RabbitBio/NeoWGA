#!/usr/bin/env python3
"""
AvianWGA v2.0 Accuracy SOTA Evaluation on a6000 (64T Xeon 8373C + RTX A6000):
  1. Part 1A: 10-Species Avian Ground-Truth Suite (S1-10sp) - CPU & Multi-GPU vs Progressive Cactus v2.9.3
  2. Part 1B: Real 10-Bird High-GC Microchromosome (chr28, 100.12 Mb) - CPU & Multi-GPU vs Progressive Cactus v2.9.3
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_10birds_vs_cactus as b10


def main():
    idle_gpus = b10.detect_idle_gpus()
    prev_path = os.path.join(ROOT, "results", "birds10_cactus_benchmark.json")
    prev = json.load(open(prev_path)) if os.path.exists(prev_path) else {}

    res_1a = b10.benchmark_part1a_s1_10sp_vs_cactus(idle_gpus, cactus_ok=False)
    if "part1a_s1_10sp_ground_truth_vs_cactus" in prev and "Progressive_Cactus_64T" in prev["part1a_s1_10sp_ground_truth_vs_cactus"]:
        res_1a["Progressive_Cactus_64T"] = prev["part1a_s1_10sp_ground_truth_vs_cactus"]["Progressive_Cactus_64T"]

    manifest = json.load(open(os.path.join(ROOT, "data", "birds10", "birds10_manifest.json")))
    res_1b = b10.benchmark_part1b_real10_chr28_vs_cactus(manifest, idle_gpus, cactus_ok=False)
    if "part1b_real_10birds_chr28_vs_cactus" in prev and "Progressive_Cactus_64T" in prev["part1b_real_10birds_chr28_vs_cactus"]:
        res_1b["Progressive_Cactus_64T"] = prev["part1b_real_10birds_chr28_vs_cactus"]["Progressive_Cactus_64T"]

    out_path = os.path.join(ROOT, "results", "v20_sota_s1_and_chr28.json")
    out_obj = {
        "software": "AvianWGA_v2.0",
        "hardware": "2x Intel Xeon Platinum 8373C (144T AVX-512) + NVIDIA RTX A6000 (48GB GDDR6)",
        "idle_gpus_used": idle_gpus,
        "part1a_s1_10sp_ground_truth_vs_cactus": res_1a,
        "part1b_real_10birds_chr28_vs_cactus": res_1b,
    }
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[DONE] Saved v2.0 S1-10sp + chr28 SOTA benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
