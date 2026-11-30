#!/usr/bin/env python3
"""
Head-to-head Alignathon Exact Single-Base Column-Pair Precision / Recall / F1
(`eval_s1_columns`) + Interval Ground-Truth Evaluation on `S1-10sp`:
  - Runs Genuine Progressive Cactus v4.0.0 (latest 2026-11-09 official release, Docker, 64T)
  - Also includes Progressive Cactus v2.9.3 baseline for cross-version tracking
  - Runs AvianWGA (`64T CPU` and `2x RTX A6000`)
  - Evaluates all with `bin/eval_s1_columns` against the 1,397,721-atom exact nucleotide oracle!
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_10birds_vs_cactus as b10
import eval_accuracy_speed as ev


def main():
    idle_gpus = b10.detect_idle_gpus()
    s1_dir = os.path.join(ROOT, "data", "sim_s1")
    atoms_bin = os.path.join(s1_dir, "s1_10sp_atoms.bin")
    eval_col_bin = os.path.join(ROOT, "bin", "eval_s1_columns")
    wga_bin = os.path.join(ROOT, "bin", "neo_wga")

    full_meta = json.load(open(os.path.join(s1_dir, "species_meta.json")))
    selected_names = [
        "G1_chicken", "G2_duck",
        "P1_ostrich", "P2_emu",
        "N1a_finch", "N1b_tit", "N1c_warbler_draft",
        "N2a_peregrine", "N2b_saker",
        "N3a_hummingbird",
    ]
    sp_map = {s["name"]: s for s in full_meta["species"]}
    sub_meta = {"species": [sp_map[nm] for nm in selected_names]}
    newick_10 = "((P1_ostrich:0.04,P2_emu:0.04):0.14,((G1_chicken:0.08,G2_duck:0.08):0.09,(((N1a_finch:0.03,N1b_tit:0.03):0.02,N1c_warbler_draft:0.05):0.09,((N2a_peregrine:0.03,N2b_saker:0.03):0.08,N3a_hummingbird:0.11):0.03):0.03):0.02);"

    cac_cache_dir = os.path.join(ROOT, "results", "s1_cactus_cache")
    os.makedirs(cac_cache_dir, exist_ok=True)

    work_d = tempfile.mkdtemp(prefix="s1_col_eval_", dir=os.path.join(ROOT, "results"))
    report = {}
    try:
        gdir = os.path.join(work_d, "genomes")
        os.makedirs(gdir, exist_ok=True)
        cactus_seqf = os.path.join(work_d, "cactus_seqfile.txt")
        avian_seqf = os.path.join(work_d, "avian_seqfile.txt")
        with open(cactus_seqf, "w") as fc, open(avian_seqf, "w") as fa:
            fc.write(newick_10 + "\n")
            fa.write(newick_10 + "\n")
            for sp in sub_meta["species"]:
                nm = sp["name"]
                src = os.path.join(s1_dir, "genomes", f"{nm}.fa")
                dst = os.path.join(gdir, f"{nm}.fa")
                shutil.copyfile(src, dst)
                fc.write(f"{nm}\tgenomes/{nm}.fa\n")
                fa.write(f"{nm}\t{dst}\t{sp['clade']}\t{1 if sp['is_draft'] else 0}\n")

        # 1. Genuine Progressive Cactus v4.0.0 (latest official release) + v2.9.3 comparison
        for ver_key, ver_tag, img_name in [
            ("Progressive_Cactus_v4_0_0_64T", "v400", "quay.io/comparative-genomics-toolkit/cactus:v4.0.0"),
            ("Progressive_Cactus_v2_9_3_64T", "v293", "quay.io/comparative-genomics-toolkit/cactus:v2.9.3"),
        ]:
            cac_cached_maf = os.path.join(cac_cache_dir, f"s1_10sp_cactus_{ver_tag}.maf")
            cac_cached_meta = os.path.join(cac_cache_dir, f"s1_10sp_cactus_{ver_tag}_meta.json")
            if not os.path.exists(cac_cached_maf) or "alignathon_exact_column_pairs" not in (json.load(open(cac_cached_meta)) if os.path.exists(cac_cached_meta) else {}):
                if not os.path.exists(cac_cached_maf):
                    print(f"[Cactus] Running genuine {ver_key} ({img_name}) on S1-10sp to obtain exact MAF...", flush=True)
                    cac_res = b10.run_progressive_cactus_docker(work_d, "cactus_seqfile.txt", "G1_chicken", "ChrMacro", 64, image=img_name)
                    cac_res["cactus_docker_image"] = img_name
                    shutil.copyfile(cac_res["maf_path"], cac_cached_maf)
                    del cac_res["maf_path"]
                else:
                    cac_res = json.load(open(cac_cached_meta))
                cac_col_json = os.path.join(work_d, f"cac_{ver_tag}_cols.json")
                subprocess.run([eval_col_bin, atoms_bin, cac_cached_maf, cac_col_json], check=True)
                cac_res["interval_ground_truth"] = ev.evaluate_s1_ground_truth(s1_dir, b10.maf_to_pairwise_records(cac_cached_maf), sub_meta)
                cac_res["alignathon_exact_column_pairs"] = json.load(open(cac_col_json))
                with open(cac_cached_meta, "w") as f:
                    json.dump(cac_res, f, indent=2)
            else:
                print(f"[Cactus] Using cached {ver_key} exact evaluation: {cac_cached_meta}", flush=True)
                cac_res = json.load(open(cac_cached_meta))

            report[ver_key] = cac_res

        # 2. NeoWGA Strict O(N) (CPU 64T + 2x RTX A6000) vs Legacy O(N^2) Baseline
        cache_d = os.path.join(work_d, "cache2b")
        gpu_pair = ",".join(idle_gpus[:2]) if len(idle_gpus) >= 2 else idle_gpus[0]
        for label, flags, gdev in [
            ("NeoWGA_CPU_64T", ["--cpu", "-t", "64"], None),
            ("NeoWGA_2x_A6000", ["--gpu", "-t", "64"], gpu_pair),
            ("NeoWGA_Legacy_ON2_CPU_64T", ["--cpu", "-t", "64", "--legacy-on2"], None),
        ]:
            env = os.environ.copy()
            if gdev:
                env["CUDA_VISIBLE_DEVICES"] = gdev
            out_p = os.path.join(work_d, label)
            subprocess.run([wga_bin, "run", avian_seqf, out_p, "--cache-dir", cache_d] + flags, env=env, check=True)
            st = json.load(open(out_p + ".stats.json"))
            col_j = os.path.join(work_d, f"{label}_cols.json")
            subprocess.run([eval_col_bin, atoms_bin, out_p + ".maf", col_j], check=True)
            report[label] = {
                "complexity_mode": st.get("complexity_mode", "Strict_O(N)"),
                "clade_medoids": st.get("clade_medoids", 0),
                "sparse_synteny_edges": st.get("sparse_synteny_edges", 0),
                "all_pairs_edges_would_be": st.get("all_pairs_edges_would_be", 45),
                "peak_rss_mb": st.get("peak_rss_mb", 0.0),
                "timings_sec": st["timings_sec"],
                "interval_ground_truth": ev.evaluate_s1_ground_truth(s1_dir, b10.maf_to_pairwise_records(out_p + ".maf"), sub_meta),
                "alignathon_exact_column_pairs": json.load(open(col_j)),
            }

        out_path = os.path.join(ROOT, "results", "s1_exact_columns_vs_cactus.json")
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[DONE] Saved exact column-pair comparison to {out_path}", flush=True)
    finally:
        shutil.rmtree(work_d, ignore_errors=True)


if __name__ == "__main__":
    main()
