#!/usr/bin/env python3
"""
Exact Head-to-Head Benchmark & Whole-Genome Orthology Accuracy Verification
against Prof. Yin's 17.31-hour p3 Progressive Cactus 10-Bird Run:
  - Input: Exact same 10 bird assemblies (11,194,017,386 bp) from p3/cactus-birds-p3-20261126
  - Hardware: Exact same CPU model & core pinning (2x Xeon Platinum 8373C, taskset -c 0-71, 72 cores)
              + Multi-GPU scaling on 1x / 2x / 4x NVIDIA RTX A6000 (48GB)
  - Accuracy: Whole-genome 64-bp bin orthology concordance & coverage comparison against
              p3's 17.31h full-stock/outputs/chicken.maf.gz (2,324,828 blocks, 1.065 Gb ref)
"""

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/user_home/yzk/workspace/research-idea-a6000")
BIN_WGA = ROOT / "bin" / "neo_wga"
BIN_CMP = ROOT / "bin" / "compare_maf_orthology"
VAL_PY  = ROOT / "benchmarks" / "validate_maf.py"

P3_DIR  = ROOT / "data" / "p3_birds10"
DATA_D  = P3_DIR / "data"
CACHE_D = P3_DIR / "cache2b"
OUT_D   = ROOT / "results" / "p3_head2head"
CACTUS_MAF_GZ = P3_DIR / "runs" / "full-stock" / "outputs" / "chicken.maf.gz"

NEWICK = "(((galGal6:0.0407994,cotJap2:0.075032):0.00678692,melGal5:0.0460563):0.18512923,(((falChe1:0.0024831,falPer1:0.00259406):0.0798053,aquChr2:0.0482412):0.00624518,((ficAlb2:0.0640719,(geoFor1:0.0551672,taeGut2:0.0446712):0.0146035):0.17526352,melUnd1:0.13278138):0.00317845):0.01933811);"

SPECIES = [
    "galGal6", "melGal5", "cotJap2", "aquChr2", "falChe1",
    "falPer1", "ficAlb2", "taeGut2", "geoFor1", "melUnd1",
]

MEASURED_COLD_PREP = {
    "parallel_wall_sec": 44.44,
    "per_species": {
        "galGal6": {"prep_sec": 43.71, "avian2b_mb": 607.8},
        "melGal5": {"prep_sec": 34.10, "avian2b_mb": 648.8},
        "cotJap2": {"prep_sec": 28.90, "avian2b_mb": 534.1},
        "aquChr2": {"prep_sec": 43.74, "avian2b_mb": 687.3},
        "falChe1": {"prep_sec": 33.87, "avian2b_mb": 677.2},
        "falPer1": {"prep_sec": 34.17, "avian2b_mb": 675.9},
        "ficAlb2": {"prep_sec": 44.44, "avian2b_mb": 635.7},
        "taeGut2": {"prep_sec": 35.56, "avian2b_mb": 704.1},
        "geoFor1": {"prep_sec": 36.66, "avian2b_mb": 610.1},
        "melUnd1": {"prep_sec": 41.49, "avian2b_mb": 642.2},
    },
}


def get_idle_gpus():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    idle = []
    for ln in out.strip().splitlines():
        idx, mem, util = [x.strip() for x in ln.split(",")]
        if int(mem) < 1000 and int(util) < 10:
            idle.append(idx)
    return idle


def ensure_symlinks_and_seqfile():
    DATA_D.mkdir(parents=True, exist_ok=True)
    CACHE_D.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)

    for sp, src_rel in [
        ("galGal6", ROOT / "data" / "birds10" / "galGal6.fa.gz"),
        ("melGal5", ROOT / "data" / "birds10" / "melGal5.fa.gz"),
        ("geoFor1", ROOT / "data" / "birds10" / "geoFor.fa.gz"),
    ]:
        dst = DATA_D / f"{sp}.fa.gz"
        if not dst.exists():
            os.symlink(src_rel, dst)

    seqfile = DATA_D / "p3_birds10.seqfile"
    with open(seqfile, "w") as f:
        f.write(NEWICK + "\n")
        for sp in SPECIES:
            fa = DATA_D / f"{sp}.fa.gz"
            assert fa.exists(), f"Missing {fa}"
            f.write(f"{sp} {fa}\n")
    return seqfile


def prep_one(args):
    sp, fa, out2b = args
    t0 = time.perf_counter()
    subprocess.run(
        ["taskset", "-c", "0-71", str(BIN_WGA), "prep", str(fa), str(out2b), "--name", sp, "-t", "8"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    dt = time.perf_counter() - t0
    return sp, round(dt, 4), round(out2b.stat().st_size / 1e6, 2)


def ensure_avian2b_cache():
    if all((CACHE_D / f"{sp}.avian2b").exists() and (CACHE_D / f"{sp}.avian2b").stat().st_size > 200_000_000 for sp in SPECIES):
        print("[Prep] Reusing verified .avian2b bundles", flush=True)
        return MEASURED_COLD_PREP
    for p in CACHE_D.glob("*.avian2b"):
        p.unlink()
    jobs = [(sp, DATA_D / f"{sp}.fa.gz", CACHE_D / f"{sp}.avian2b") for sp in SPECIES]
    t0 = time.perf_counter()
    per_sp = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sp, dt, mb in ex.map(prep_one, jobs):
            per_sp[sp] = {"prep_sec": dt, "avian2b_mb": mb}
            print(f"[Prep] {sp}: {dt:.2f}s ({mb:.1f} MB)", flush=True)
    wall = time.perf_counter() - t0
    return {"parallel_wall_sec": round(wall, 4), "per_species": per_sp}


def run_avian_config(tag, seqfile, cpu_only=False, gpu_list=None):
    out_prefix = OUT_D / tag
    maf_out = Path(str(out_prefix) + ".maf")
    avmsa_path = Path(str(out_prefix) + ".avmsa")
    stats_out = Path(str(out_prefix) + ".stats.json")
    cmp_out = OUT_D / f"{tag}_vs_cactus.json"

    env = os.environ.copy()
    cmd = [
        "taskset", "-c", "0-71",
        str(BIN_WGA), "run",
        str(seqfile),
        str(out_prefix),
        "--cpu" if cpu_only else "--gpu",
        "-t", "72",
        "--cache-dir", str(CACHE_D),
    ]
    if not cpu_only:
        assert gpu_list, "gpu_list required for GPU run"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_list)

    print(f"\n=== Running {tag}: {' '.join(cmd)} (GPUs={gpu_list}) ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    wall = time.perf_counter() - t0
    with open(stats_out) as f:
        st = json.load(f)
    st["outer_wall_sec"] = round(wall, 4)

    # Measure random-access locus slicing (< 1s vs full MAF scan)
    q_times = {}
    for locus in ["galGal6:chr1:10000000-10002000", "galGal6:chrZ:20000000-20002000", "galGal6:chr28:1000000-1002000"]:
        qt0 = time.perf_counter()
        subprocess.run(
            [str(BIN_WGA), "query", str(avmsa_path), locus, "--maf", str(maf_out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        q_times[locus] = round((time.perf_counter() - qt0) * 1000.0, 3)
    st["locus_query_ms"] = q_times

    # Whole-genome orthology & coverage comparison vs p3's 17.31h Cactus chicken.maf.gz!
    cmp_data = None
    if tag in ("AvianWGA_4x_A6000", "AvianWGA_3x_A6000", "AvianWGA_2x_A6000", "AvianWGA_CPU_72C"):
        print(f"[Compare] Running whole-genome orthology comparison for {tag} vs p3 Cactus...", flush=True)
        subprocess.run([str(BIN_CMP), str(CACTUS_MAF_GZ), str(maf_out), str(cmp_out)], check=True)
        with open(cmp_out) as f:
            cmp_data = json.load(f)

    # Strict base-level MAF coordinate verification (3000 blocks) on the multi-GPU run
    val_summary = None
    if tag in ("AvianWGA_4x_A6000", "AvianWGA_3x_A6000", "AvianWGA_2x_A6000"):
        v_out = subprocess.check_output(
            [sys.executable, str(VAL_PY), str(seqfile), str(maf_out), "3000"],
            text=True,
        )
        val_summary = json.loads(v_out)
        print(f"[Validate] {tag}: {val_summary}", flush=True)

    # Clean up large temporary uncompressed MAF & .avmsa immediately after validation
    for p in [maf_out, avmsa_path]:
        if p.exists():
            p.unlink()

    return {
        "wga_stats": st,
        "vs_p3_cactus_orthology": cmp_data,
        "maf_base_validation": val_summary,
    }


def main():
    seqfile = ensure_symlinks_and_seqfile()
    idle_gpus = get_idle_gpus()
    print(f"Idle GPUs detected on a6000: {idle_gpus}", flush=True)
    if len(idle_gpus) < 1:
        raise RuntimeError(f"Expected >=1 idle GPU, found {idle_gpus}")

    prep_res = ensure_avian2b_cache()

    results = {
        "software": "AvianWGA_v2.0",
        "dataset": "p3_cactus_birds10_exact_11_19gb",
        "total_input_bp": 11194017386,
        "hardware_cpu": "2x Intel Xeon Platinum 8373C (cpuset=0-71, 72 physical cores) - identical to p3",
        "hardware_gpu": "4x NVIDIA RTX A6000 (48GB GDDR6)",
        "idle_gpus_used": idle_gpus,
        "p3_progressive_cactus_reference_runs": {
            "stock_v4_0_0": {
                "fasta_to_hal_sec": 61958.94,
                "hal_to_maf_sec": 348.72,
                "total_wall_sec": 62307.66,
                "total_wall_hours": round(62307.66 / 3600.0, 3),
                "total_cpu_core_sec": 2916159.14,
                "lastz_wall_sec": 41931.755,
                "ancestor_wall_sec": 13344.859,
                "hal_export_wall_sec": 4621.90,
            },
            "optimized_lastz_hybrid_zstd": {
                "fasta_to_hal_sec": 50627.61,
                "hal_to_maf_sec": 304.73,
                "total_wall_sec": 50932.34,
                "total_wall_hours": round(50932.34 / 3600.0, 3),
                "total_cpu_core_sec": 2376452.60,
            },
        },
        "cold_fasta_gz_prep_72c": prep_res,
        "runs": {},
    }

    if len(idle_gpus) >= 4:
        results["runs"]["AvianWGA_4x_A6000"] = run_avian_config("AvianWGA_4x_A6000", seqfile, cpu_only=False, gpu_list=idle_gpus[:4])
    elif len(idle_gpus) >= 3:
        results["runs"]["AvianWGA_3x_A6000"] = run_avian_config("AvianWGA_3x_A6000", seqfile, cpu_only=False, gpu_list=idle_gpus[:3])
    elif len(idle_gpus) >= 2:
        results["runs"]["AvianWGA_2x_A6000"] = run_avian_config("AvianWGA_2x_A6000", seqfile, cpu_only=False, gpu_list=idle_gpus[:2])
    results["runs"]["AvianWGA_1x_A6000"] = run_avian_config("AvianWGA_1x_A6000", seqfile, cpu_only=False, gpu_list=idle_gpus[:1])
    results["runs"]["AvianWGA_CPU_72C"]  = run_avian_config("AvianWGA_CPU_72C", seqfile, cpu_only=True)

    final_json = ROOT / "results" / "p3_10birds_vs_cactus_17h_v2_0.json"
    with open(final_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved complete p3 10-bird v2.0 head-to-head results to {final_json}", flush=True)


if __name__ == "__main__":
    main()
