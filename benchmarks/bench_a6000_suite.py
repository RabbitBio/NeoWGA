#!/usr/bin/env python3
"""
Comprehensive RTX A6000 Server Benchmark Suite:
  1. S1 (16 Species, 120 Pairs): Exact Ground-Truth Accuracy & Speed verification of CUDA sm_86 GPU kernel
     (comparing Xeon 8373C AVX-512 CPU vs 1x RTX A6000 vs 2x RTX A6000 on idle GPUs 1 & 3).
  2. S48 (48 Species, 1,128 Pairs): Multi-GPU Strong Scaling on Route A (Flat) & Route B (Clade Consensus Graph).
  3. Full Vertebrate Whole-Genome Alignment (`galGal6.fa` 1.07 GB Chicken vs `melGal5.fa` 1.05 GB 250k-scaffold Turkey):
     Head-to-head comparison against Gene Myers' `FastGA` (-T64) vs `wga_pair_cpu` (64T AVX-512) vs
     `wga_pair_gpu` (1x A6000 & 2x A6000 GPUs)!
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "bin")
RES_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import eval_accuracy_speed as ev


def run_cmd_env(cmd, gpu_devs=None, cwd=None):
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR}:{env.get('PATH', '')}"
    if gpu_devs is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_devs
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout, time.perf_counter() - t0


def run_cohort(mode: str, data_dir: str, tag: str, threads: int, gpu_devs=None, eval_gt=False, meta=None, reuse_cached=False):
    exe = os.path.join(BIN_DIR, "avian_align")
    out_paf = os.path.join(RES_DIR, f"a6000_{tag}.paf")
    out_js = os.path.join(RES_DIR, f"a6000_{tag}.json")
    if not (reuse_cached and not eval_gt and os.path.exists(out_js)):
        stdout, _ = run_cmd_env([exe, mode, data_dir, out_paf, out_js, str(threads)], gpu_devs=gpu_devs)
        print(stdout.strip())
    else:
        print(f"[Cached] Reusing {out_js}")
    st = json.load(open(out_js))
    res = {
        "total_wall_sec": round(st["total_wall_sec"], 4),
        "core_wall_sec": round(st["core_wall_sec"], 4),
        "landmark_sec": round(st["landmark_sec"], 4),
        "gpu_upload_sec": round(st.get("gpu_upload_sec", 0.0), 4),
        "gpu_kernel_sec": round(st.get("gpu_kernel_sec", 0.0), 4),
        "align_sec": round(st["align_sec"], 4),
        "direct_pairs": st["direct_pairs_computed"],
        "tracepoint_mb": round(st["tracepoint_bytes"] / 1e6, 2),
        "est_paf_mb": round(st["est_paf_bytes"] / 1e6, 2),
    }
    if eval_gt and meta is not None:
        recs = []
        with open(out_paf) as f:
            for ln in f:
                p = ln.strip().split("\t")
                if len(p) < 12:
                    continue
                sa, c1 = p[0].split("|", 1)
                sb, c2 = p[5].split("|", 1)
                recs.append((sa, c1, int(p[2]), int(p[3]), sb, c2, int(p[7]), int(p[8]), p[4], int(p[9]), int(p[10])))
        res["accuracy"] = ev.evaluate_s1_ground_truth(data_dir, recs, meta)
    if os.path.exists(out_paf):
        os.remove(out_paf)
    return res


def benchmark_full_chicken_turkey(threads: int = 64):
    gal_fa = "/home/user_home/yzk/workspace/fastga-gpu-birds/data/galGal6.fa"
    mel_fa = "/home/user_home/yzk/workspace/fastga-gpu-birds/data/melGal5.fa"
    if not (os.path.exists(gal_fa) and os.path.exists(mel_fa)):
        print("[Full WGA] galGal6.fa / melGal5.fa not found, skipping.")
        return {}

    print("\n=== Part 3: Full Vertebrate Whole-Genome Alignment (galGal6 1.07 GB vs melGal5 1.05 GB) ===")
    exe = os.path.join(BIN_DIR, "avian_align")
    wga_res = {}

    def calc_cov_on_gal(paf_path: str, has_prefix: bool) -> Tuple[float, int]:
        by_chr = defaultdict(list)
        n_segs = 0
        with open(paf_path) as f:
            for ln in f:
                p = ln.split("\t")
                if len(p) < 11:
                    continue
                c_nm = p[0].split("|", 1)[1] if has_prefix and "|" in p[0] else p[0].split()[0]
                by_chr[c_nm].append((int(p[2]), int(p[3])))
                n_segs += 1
        cov_bp = sum(ev.total_bp(ev.merge_intervals(ivs)) for ivs in by_chr.values())
        return round(cov_bp / 1e6, 2), n_segs

    # 1. FastGA (-T16, max supported stable thread count) baseline on Dual Xeon 8373C
    prev_sum_path = os.path.join(RES_DIR, "a6000_benchmark_summary.json")
    prev_sum = json.load(open(prev_sum_path)) if os.path.exists(prev_sum_path) else {}
    cached_fg = prev_sum.get("full_wga_chicken_vs_turkey_2_1gb", {}).get("FastGA_16T_CPU")
    fastga_bin = os.path.join(BIN_DIR, "FastGA")
    if cached_fg:
        wga_res["FastGA_16T_CPU"] = cached_fg
        print(f"[Cached FastGA 16T] {cached_fg}")
    elif os.path.exists(fastga_bin):
        tmp_fg = tempfile.mkdtemp(prefix="fastga_wga_", dir=RES_DIR)
        try:
            env = os.environ.copy()
            env["PATH"] = f"{BIN_DIR}:{env.get('PATH', '')}"
            fg_threads = 16
            g_gdb = os.path.join(tmp_fg, "galGal6.1gdb")
            m_gdb = os.path.join(tmp_fg, "melGal5.1gdb")
            g_gix = os.path.join(tmp_fg, "galGal6.gix")
            m_gix = os.path.join(tmp_fg, "melGal5.gix")

            t_idx0 = time.perf_counter()
            subprocess.run([os.path.join(BIN_DIR, "FAtoGDB"), gal_fa, g_gdb], cwd=tmp_fg, env=env, check=True, capture_output=True)
            subprocess.run([os.path.join(BIN_DIR, "FAtoGDB"), mel_fa, m_gdb], cwd=tmp_fg, env=env, check=True, capture_output=True)
            subprocess.run([os.path.join(BIN_DIR, "GIXmake"), f"-T{fg_threads}", f"-P{tmp_fg}", g_gdb], cwd=tmp_fg, env=env, check=True, capture_output=True)
            subprocess.run([os.path.join(BIN_DIR, "GIXmake"), f"-T{fg_threads}", f"-P{tmp_fg}", m_gdb], cwd=tmp_fg, env=env, check=True, capture_output=True)
            idx_sec = time.perf_counter() - t_idx0

            fg_paf = os.path.join(tmp_fg, "fg.paf")
            t_aln0 = time.perf_counter()
            with open(fg_paf, "w") as fo:
                subprocess.run(
                    [fastga_bin, "-paf", f"-T{fg_threads}", f"-P{tmp_fg}", g_gix, m_gix],
                    cwd=tmp_fg, env=env, stdout=fo, stderr=subprocess.PIPE, check=True,
                )
            aln_sec = time.perf_counter() - t_aln0
            cov_mb, n_s = calc_cov_on_gal(fg_paf, False)
            paf_mb = round(os.path.getsize(fg_paf) / 1e6, 2)
            wga_res["FastGA_16T_CPU"] = {
                "threads": fg_threads,
                "index_gix_sec": round(idx_sec, 3),
                "core_align_sec": round(aln_sec, 3),
                "total_wall_sec": round(idx_sec + aln_sec, 3),
                "galGal6_covered_mb": cov_mb,
                "segments": n_s,
                "paf_size_mb": paf_mb,
            }
            print(f"[FastGA {fg_threads}T] total={idx_sec+aln_sec:.2f}s (idx={idx_sec:.2f}s, align={aln_sec:.2f}s), galGal6_cov={cov_mb} Mb, segs={n_s}")
        finally:
            shutil.rmtree(tmp_fg, ignore_errors=True)

    # 2. AvianAlign Full WGA: CPU 64T vs 1x A6000 (GPU 1) vs 2x A6000 (GPU 1,3)
    for label, mode, gdevs in [
        ("AvianAlign_CPU_64T", "wga_pair_cpu", None),
        ("AvianAlign_1x_A6000", "wga_pair_gpu", "1"),
        ("AvianAlign_2x_A6000", "wga_pair_gpu", "1,3"),
    ]:
        out_p = os.path.join(RES_DIR, f"{label}.paf")
        out_j = os.path.join(RES_DIR, f"{label}.json")
        stdout, _ = run_cmd_env([exe, mode, gal_fa, mel_fa, out_p, out_j, str(threads)], gpu_devs=gdevs)
        print(stdout.strip())
        st = json.load(open(out_j))
        cov_mb, n_s = calc_cov_on_gal(out_p, True)
        st["galGal6_merged_covered_mb"] = cov_mb
        wga_res[label] = st
        if os.path.exists(out_p):
            os.remove(out_p)

    return wga_res


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    threads = 64
    prev_sum_path = os.path.join(RES_DIR, "a6000_benchmark_summary.json")
    prev_sum = json.load(open(prev_sum_path)) if os.path.exists(prev_sum_path) else {}

    # 1. S1 (16 Species, 120 Pairs) Accuracy & Speed
    s1_dir = os.path.join(ROOT, "data", "sim_s1")
    s1_meta = json.load(open(os.path.join(s1_dir, "species_meta.json")))
    print("\n=== Part 1: S1 (16 Species, 120 Pairs) Xeon AVX-512 vs 1x/2x RTX A6000 ===")
    if prev_sum.get("s1_16sp_accuracy_and_speed"):
        s1_res = prev_sum["s1_16sp_accuracy_and_speed"]
        print("[Cached] Reusing S1 accuracy & speed results.")
    else:
        s1_res = {
            "RouteA_CPU_64T": run_cohort("route_a_idea1", s1_dir, "s1_ra_cpu", threads, None, True, s1_meta),
            "RouteA_1x_A6000": run_cohort("route_a_gpu", s1_dir, "s1_ra_gpu1", threads, "1", True, s1_meta),
            "RouteA_2x_A6000": run_cohort("route_a_gpu", s1_dir, "s1_ra_gpu2", threads, "1,3", True, s1_meta),
            "RouteB_CPU_64T": run_cohort("route_b_idea1", s1_dir, "s1_rb_cpu", threads, None, True, s1_meta),
            "RouteB_1x_A6000": run_cohort("route_b_gpu", s1_dir, "s1_rb_gpu1", threads, "1", True, s1_meta),
            "RouteB_2x_A6000": run_cohort("route_b_gpu", s1_dir, "s1_rb_gpu2", threads, "1,3", True, s1_meta),
        }

    # 2. S48 (48 Species, 1,128 Pairs) Multi-GPU Strong Scaling (reuses cached JSON if already computed)
    print("\n=== Part 2: S48 (48 Species, 1,128 Pairs) Multi-GPU Strong Scaling ===")
    s48_tags = ["s48_ra_cpu", "s48_ra_gpu1", "s48_ra_gpu2", "s48_rb_cpu", "s48_rb_gpu1", "s48_rb_gpu2"]
    all_s48_cached = all(os.path.exists(os.path.join(RES_DIR, f"a6000_{t}.json")) for t in s48_tags)
    s48_dir = os.path.join(ROOT, "data", "sim_s48")
    if not all_s48_cached:
        import bench_scale_48sp as b48
        import random
        rng = random.Random(482026)
        gen48 = os.path.join(s48_dir, "genomes")
        os.makedirs(gen48, exist_ok=True)
        shutil.copyfile(os.path.join(s1_dir, "pan_avian_landmarks.fa"), os.path.join(s48_dir, "pan_avian_landmarks.fa"))
        sp48 = []
        for entry in s1_meta["species"]:
            base_nm = entry["name"]
            src_fa = os.path.join(s1_dir, "genomes", f"{base_nm}.fa")
            for rep_idx, rate in [(0, 0.0), (1, 0.015), (2, 0.024)]:
                nm = f"{base_nm}_r{rep_idx}"
                dst_fa = os.path.join(gen48, f"{nm}.fa")
                if rate == 0.0:
                    shutil.copyfile(src_fa, dst_fa)
                else:
                    b48.mutate_congener(src_fa, dst_fa, rate, rng)
                sp48.append({"name": nm, "clade": entry["clade"], "is_draft": entry["is_draft"]})
        with open(os.path.join(s48_dir, "species_meta.json"), "w") as f:
            json.dump({"species": sp48}, f, indent=2)

    s48_res = {
        "RouteA_CPU_64T": run_cohort("route_a_idea1", s48_dir, "s48_ra_cpu", threads, None, False, reuse_cached=True),
        "RouteA_1x_A6000": run_cohort("route_a_gpu", s48_dir, "s48_ra_gpu1", threads, "1", False, reuse_cached=True),
        "RouteA_2x_A6000": run_cohort("route_a_gpu", s48_dir, "s48_ra_gpu2", threads, "1,3", False, reuse_cached=True),
        "RouteB_CPU_64T": run_cohort("route_b_idea1", s48_dir, "s48_rb_cpu", threads, None, False, reuse_cached=True),
        "RouteB_1x_A6000": run_cohort("route_b_gpu", s48_dir, "s48_rb_gpu1", threads, "1", False, reuse_cached=True),
        "RouteB_2x_A6000": run_cohort("route_b_gpu", s48_dir, "s48_rb_gpu2", threads, "1,3", False, reuse_cached=True),
    }
    shutil.rmtree(s48_dir, ignore_errors=True)

    # 3. Real Full 1.1 GB Chicken vs 1.1 GB Turkey Whole-Genome Alignment!
    wga_res = benchmark_full_chicken_turkey(threads)

    summary = {
        "hardware": "2x Intel Xeon Platinum 8373C (144T AVX-512) + NVIDIA RTX A6000 (48GB GDDR6, GPUs 1 & 3)",
        "s1_16sp_accuracy_and_speed": s1_res,
        "s48_1128pairs_gpu_scaling": s48_res,
        "full_wga_chicken_vs_turkey_2_1gb": wga_res,
    }
    out_summary = os.path.join(RES_DIR, "a6000_benchmark_summary.json")
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n================ A6000 FULL SUMMARY ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
