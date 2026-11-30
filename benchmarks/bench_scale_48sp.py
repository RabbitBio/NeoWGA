#!/usr/bin/env python3
"""
Scaling Benchmark (N = 48 Avian Species -> 1,128 All-to-All Pairs across 5 Clades):
Demonstrates how Route A (Flat Landmark-Pruned) vs Route B / Route AB (Clade-Pangenome Graph)
scale as species density within clades grows toward B10K's 10,000 species (~20-25 species/clade avg).
"""

import json
import os
import random
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "bin")
S1_DIR = os.path.join(ROOT, "data", "sim_s1")
S48_DIR = os.path.join(ROOT, "data", "sim_s48")

TRANSITION = {"A": "G", "G": "A", "C": "T", "T": "C"}


def mutate_congener(fa_in: str, fa_out: str, sub_rate: float, rng: random.Random) -> None:
    with open(fa_in) as fin, open(fa_out, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                fout.write(line)
            else:
                s = list(line.strip())
                for i, ch in enumerate(s):
                    u = ch.upper()
                    if u in TRANSITION and rng.random() < sub_rate:
                        s[i] = TRANSITION[u] if rng.random() < 0.75 else "ACGT"[rng.randint(0, 3)]
                fout.write("".join(s) + "\n")


def main() -> None:
    rng = random.Random(482026)
    gen48 = os.path.join(S48_DIR, "genomes")
    os.makedirs(gen48, exist_ok=True)

    with open(os.path.join(S1_DIR, "species_meta.json")) as f:
        s1_meta = json.load(f)

    # Copy pan_avian_landmarks.fa
    with open(os.path.join(S1_DIR, "pan_avian_landmarks.fa")) as fin, open(os.path.join(S48_DIR, "pan_avian_landmarks.fa"), "w") as fout:
        fout.write(fin.read())

    sp48 = []
    for entry in s1_meta["species"]:
        base_nm = entry["name"]
        src_fa = os.path.join(S1_DIR, "genomes", f"{base_nm}.fa")
        for rep_idx, rate in [(0, 0.0), (1, 0.015), (2, 0.024)]:
            nm = f"{base_nm}_r{rep_idx}"
            dst_fa = os.path.join(gen48, f"{nm}.fa")
            if rate == 0.0:
                with open(src_fa) as fi, open(dst_fa, "w") as fo:
                    fo.write(fi.read())
            else:
                mutate_congener(src_fa, dst_fa, rate, rng)
            sp48.append({"name": nm, "clade": entry["clade"], "is_draft": entry["is_draft"]})

    with open(os.path.join(S48_DIR, "species_meta.json"), "w") as f:
        json.dump({"species": sp48}, f, indent=2)

    # Sample 40 random pairs with LASTZ on 32 threads to measure exact per-pair rate -> extrapolate 1,128 pairs
    import concurrent.futures
    pairs_all = [(sp48[i]["name"], sp48[j]["name"]) for i in range(48) for j in range(i + 1, 48)]
    sample_pairs = rng.sample(pairs_all, 60)
    lastz_bin = os.path.join(BIN_DIR, "lastz")

    def run_lz(pr):
        a, b = pr
        subprocess.run(
            [
                lastz_bin,
                os.path.join(gen48, f"{a}.fa") + "[multiple]",
                os.path.join(gen48, f"{b}.fa") + "[multiple]",
                "--seed=12of19", "--transition", "--step=2", "--ydrop=3000",
                "--hspthresh=2400", "--gappedthresh=3000", "--format=general-:name1,zstart1,end1",
            ],
            capture_output=True,
            check=True,
        )

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        list(ex.map(run_lz, sample_pairs))
    lz_sample_sec = time.perf_counter() - t0
    lz_1128_est_sec = lz_sample_sec * (len(pairs_all) / len(sample_pairs))

    exe = os.path.join(BIN_DIR, "avian_align")
    res = {"n_species": 48, "total_pairs": len(pairs_all), "lastz_est_wall_sec": round(lz_1128_est_sec, 2)}
    for m in ("route_a_idea1", "route_a_idea2", "route_b_idea1", "route_b_idea2"):
        paf_p = os.path.join(ROOT, "results", f"s48_{m}.paf")
        st_p = os.path.join(ROOT, "results", f"s48_{m}_stats.json")
        subprocess.run([exe, m, S48_DIR, paf_p, st_p, "32"], check=True)
        st = json.load(open(st_p))
        res[m] = {
            "total_wall_sec": round(st["total_wall_sec"], 3),
            "core_wall_sec": round(st["core_wall_sec"], 3),
            "speedup_vs_lastz": round(lz_1128_est_sec / max(1e-6, st["total_wall_sec"]), 1),
            "direct_pairs": st["direct_pairs_computed"],
            "close_pairs": st["close_pairs_computed"],
            "distant_pairs": st["distant_pairs_computed"],
            "tracepoint_mb": round(st["tracepoint_bytes"] / 1e6, 2),
            "est_paf_mb": round(st["est_paf_bytes"] / 1e6, 2),
        }
        # Remove huge s48 paf after collecting stats to keep workspace tidy
        if os.path.exists(paf_p):
            os.remove(paf_p)

    out_path = os.path.join(ROOT, "results", "scaling_48sp.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== 48-Species (1,128 Pairs) Scaling Summary ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
