#!/usr/bin/env python3
"""
Multi-Species Empirical Complexity & Single-Base Accuracy Scaling Benchmark
(N = 10 -> 20 -> 40 -> 80 -> 160 Avian Species across 6 Orders):
  - Compares AvianWGA Default `Strict_O(N)` (64T CPU & 2x RTX A6000) vs `Legacy_O(N^2)` (`--legacy-on2`, 64T CPU)
  - Measures Stage 1, Stage 2, Stage 3, Total Core WGA+MSA runtime, Peak RSS MB, and Sparse Synteny Edge count
  - Evaluates BOTH:
      (A) Embedded 10-Species All-Pairs 46.13M Exact Single-Base Column-Pair F1 (`bin/eval_s1_columns`)
      (B) All-N-Species Reference-vs-(N-1) Exact Single-Base Column-Pair F1 & Decoy FDR (`bin/gen_and_eval_scaling`)
  - Fits empirical power-law exponent `alpha` (`T(N) ~ N^alpha`) via log-log linear regression
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_10birds_vs_cactus as b10


def fit_power_law_exponent(xs, ys):
    lx = [math.log(float(x)) for x in xs]
    ly = [math.log(max(1e-6, float(y))) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    slope = num / max(1e-12, den)
    ss_tot = sum((b - my) ** 2 for b in ly)
    ss_res = sum((b - (my + slope * (a - mx))) ** 2 for a, b in zip(lx, ly))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return {"exponent_alpha": round(slope, 4), "r2": round(r2, 4)}


def main():
    idle_gpus = b10.detect_idle_gpus()
    gpu_pair = ",".join(idle_gpus[:2]) if len(idle_gpus) >= 2 else idle_gpus[0]

    s1_dir = os.path.join(ROOT, "data", "sim_s1")
    s1_atoms = os.path.join(s1_dir, "s1_10sp_atoms.bin")
    wga_bin = os.path.join(ROOT, "bin", "neo_wga")
    eval10_bin = os.path.join(ROOT, "bin", "eval_s1_columns")
    scale_bin = os.path.join(ROOT, "bin", "gen_and_eval_scaling")

    n_grid = [10, 20, 40, 80, 160]
    work_d = tempfile.mkdtemp(prefix="on_scale_160_", dir=os.path.join(ROOT, "results"))

    try:
        sim160_dir = os.path.join(work_d, "sim160")
        cache_dir = os.path.join(work_d, "cache2b")
        os.makedirs(cache_dir, exist_ok=True)

        print("[1/3] Generating 160-species multi-order radiation + exact HomologyAtomID oracle...", flush=True)
        subprocess.run([scale_bin, "gen", s1_dir, s1_atoms, sim160_dir], check=True)
        sim160_atoms = os.path.join(sim160_dir, "sim160_atoms.bin")

        sp_rows = []
        with open(os.path.join(sim160_dir, "species_list.tsv")) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    sp_rows.append(ln.split("\t"))

        # Precompile all 160 `.avian2b` bundles once so all scaling runs measure pure warm WGA+MSA!
        print("[2/3] Precompiling .avian2b cache for all 160 genomes...", flush=True)
        for nm, fa_p, cl, dr in sp_rows:
            out_2b = os.path.join(cache_dir, f"{nm}.avian2b")
            cmd = [wga_bin, "prep", fa_p, out_2b, "--name", nm, "--clade", cl, "-t", "64"]
            if dr == "1":
                cmd.append("--draft")
            subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)

        configs = [
            ("Strict_ON_CPU_64T", ["--cpu", "-t", "64"], None),
            ("Strict_ON_2x_A6000", ["--gpu", "-t", "64"], gpu_pair),
            ("Legacy_ON2_CPU_64T", ["--cpu", "-t", "64", "--legacy-on2"], None),
        ]

        results_by_mode = {m: [] for m, _, _ in configs}

        print("[3/3] Running N = 10, 20, 40, 80, 160 head-to-head scaling & accuracy suite...", flush=True)
        for n_sp in n_grid:
            seqf = os.path.join(work_d, f"seqfile_{n_sp}.txt")
            with open(seqf, "w") as f:
                for nm, fa_p, cl, dr in sp_rows[:n_sp]:
                    f.write(f"{nm}\t{fa_p}\t{cl}\t{dr}\n")

            for mode_name, flags, gdev in configs:
                print(f"\n>>> Running {mode_name} @ N = {n_sp} species <<<", flush=True)
                env = os.environ.copy()
                if gdev:
                    env["CUDA_VISIBLE_DEVICES"] = gdev
                out_p = os.path.join(work_d, f"{mode_name}_N{n_sp}")
                subprocess.run([wga_bin, "run", seqf, out_p, "--cache-dir", cache_dir] + flags, env=env, check=True)

                st = json.load(open(out_p + ".stats.json"))
                col10_json = out_p + ".col10.json"
                colN_json = out_p + ".colN.json"
                subprocess.run([eval10_bin, s1_atoms, out_p + ".maf", col10_json], check=True)
                subprocess.run([scale_bin, "eval_ref", sim160_atoms, str(n_sp), out_p + ".maf", colN_json], check=True)

                c10 = json.load(open(col10_json))
                cN = json.load(open(colN_json))
                mean_cov = sum(x["aligned_pct"] for x in st["per_species_coverage"]) / len(st["per_species_coverage"])

                rec = {
                    "num_species": n_sp,
                    "complexity_mode": st["complexity_mode"],
                    "clade_medoids": st["clade_medoids"],
                    "sparse_synteny_edges": st["sparse_synteny_edges"],
                    "all_pairs_edges_would_be": st["all_pairs_edges_would_be"],
                    "peak_rss_mb": round(st["peak_rss_mb"], 2),
                    "mean_aligned_pct": round(mean_cov, 3),
                    "maf_blocks": st["msa_summary"]["maf_blocks"],
                    "timings_sec": st["timings_sec"],
                    "embedded_10sp_exact_columns": {
                        "all_genome_f1_pct": c10["all_genome_columns"]["exact_f1_pct"],
                        "all_genome_prec_pct": c10["all_genome_columns"]["exact_precision_pct"],
                        "all_genome_rec_pct": c10["all_genome_columns"]["exact_recall_pct"],
                        "all_conserved_f1_pct": c10["all_conserved_columns"]["exact_f1_pct"],
                        "uce_f1_pct": c10["uce_columns"]["exact_f1_pct"],
                        "exon_all_f1_pct": c10["exon_all_columns"]["exact_f1_pct"],
                        "cnee_macro_f1_pct": c10["cnee_macro_columns"]["exact_f1_pct"],
                        "inversion_f1_pct": c10["inversion_columns"]["exact_f1_pct"],
                    },
                    "all_n_species_vs_ref_columns": {
                        "decoy_fdr_pct": cN["decoy_fdr_pct"],
                        "all_genome_f1_pct": cN["ref_vs_all_genome_columns"]["f1_pct"],
                        "all_genome_prec_pct": cN["ref_vs_all_genome_columns"]["precision_pct"],
                        "all_genome_rec_pct": cN["ref_vs_all_genome_columns"]["recall_pct"],
                        "all_conserved_f1_pct": cN["ref_vs_all_conserved_columns"]["f1_pct"],
                        "uce_f1_pct": cN["ref_vs_all_uce_columns"]["f1_pct"],
                        "exon_f1_pct": cN["ref_vs_all_exon_columns"]["f1_pct"],
                        "cnee_f1_pct": cN["ref_vs_all_cnee_columns"]["f1_pct"],
                        "inversion_f1_pct": cN["ref_vs_all_inversion_columns"]["f1_pct"],
                    },
                }
                results_by_mode[mode_name].append(rec)

                for ext in [".maf", ".avmsa", ".stats.json", ".col10.json", ".colN.json"]:
                    p = out_p + ext
                    if os.path.exists(p):
                        os.remove(p)

        scaling_fits = {}
        for mode_name, rows in results_by_mode.items():
            ns = [r["num_species"] for r in rows]
            s1_t = [r["timings_sec"]["stage1_synteny_graph_sec"] for r in rows]
            s2_t = [r["timings_sec"]["stage2b_block_align_sec"] for r in rows]
            s3_t = [r["timings_sec"]["stage3_block_msa_nw_sec"] for r in rows]
            core_t = [r["timings_sec"]["core_wga_msa_sec"] for r in rows]
            edges = [r["sparse_synteny_edges"] for r in rows]
            scaling_fits[mode_name] = {
                "edges_scaling_10_to_160": fit_power_law_exponent(ns, edges),
                "stage1_synteny_scaling_20_to_160": fit_power_law_exponent(ns[1:], s1_t[1:]),
                "stage2_align_scaling_20_to_160": fit_power_law_exponent(ns[1:], s2_t[1:]),
                "stage3_msa_scaling_20_to_160": fit_power_law_exponent(ns[1:], s3_t[1:]),
                "core_total_scaling_20_to_160": fit_power_law_exponent(ns[1:], core_t[1:]),
                "speedup_N160_vs_N10_ratio": round(core_t[-1] / max(1e-6, core_t[0]), 2),
            }

        summary = {
            "n_grid": n_grid,
            "scaling_power_law_fits": scaling_fits,
            "runs": results_by_mode,
        }
        out_json = os.path.join(ROOT, "results", "on_scaling_10_to_160.json")
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[DONE] Saved N=10..160 O(N) vs O(N^2) scaling benchmark to {out_json}", flush=True)
    finally:
        shutil.rmtree(work_d, ignore_errors=True)


if __name__ == "__main__":
    main()
