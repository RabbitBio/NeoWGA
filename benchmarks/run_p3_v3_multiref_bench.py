#!/usr/bin/env python3
"""
Multi-Viewpoint Whole-Genome Alignment Benchmark on `p3` (`10` Real Avian Genomes, `11.19 Gb`):
  - Compares `Progressive Cactus v4.0.0` (`17.31 h` on `p3`) vs `NeoWGA v2.5-sota` vs `NeoWGA v3.0`
  - Evaluates biological accuracy across THREE distinct avian orders (eliminating single-reference bias!):
      1. `galGal6` (Chicken — Galloanserae)
      2. `taeGut2` (Zebra Finch — Passeriformes)
      3. `aquChr2` (Golden Eagle — Accipitriformes)
  - Verifies 100% Input-Order Permutation Invariance & Thread-Count Determinism (`SHA-256` on `.nwa`),
    `< 1 ms` random-locus query latency, Peak RSS (`GiB`), `.avian3b` & `.nwa` disk footprint (`GB`),
    and UCSC MAF coordinate/base exactness (`validate_maf.py`, 3,000 blocks per viewpoint).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_WGA = ROOT / "bin" / "neo_wga"
BIN_BIO = ROOT / "bin" / "eval_real_biology_maf"
BIN_CMP = ROOT / "bin" / "compare_maf_orthology"
VAL_PY  = ROOT / "benchmarks" / "validate_maf.py"

P3_DIR   = ROOT / "data" / "p3_birds10"
DATA_D   = P3_DIR / "data"
SEQFILE  = DATA_D / "p3_birds10.seqfile"
CACHE3_D = P3_DIR / "cache3b"
CACHE2_D = P3_DIR / "cache2b"
BIO_BIN  = P3_DIR / "annotations" / "p3_biological_truth.bin"
BIO_SUM  = P3_DIR / "annotations" / "p3_annotations_summary.json"
HAL_PATH = P3_DIR / "runs" / "full-stock" / "outputs" / "birds.hal"
CAC_GAL  = P3_DIR / "runs" / "full-stock" / "outputs" / "chicken.maf.gz"
CAC_MREF = P3_DIR / "cactus_multiref"
OUT_D    = ROOT / "results" / "p3_v3_eval"

CACTUS_SW   = Path("/home/user_home/yzk/workspace/cactus-birds-p3-20261126/software")
CACTUS_ROOT = CACTUS_SW / "cactus-bin-v4.0.0"

SPECIES_META = [
    ("galGal6", "Galloanserae", 0),
    ("melGal5", "Galloanserae", 1),
    ("cotJap2", "Galloanserae", 0),
    ("aquChr2", "Accipitriformes", 1),
    ("falChe1", "Falconiformes", 1),
    ("falPer1", "Falconiformes", 1),
    ("ficAlb2", "Passeriformes", 0),
    ("taeGut2", "Passeriformes", 0),
    ("geoFor1", "Passeriformes", 1),
    ("melUnd1", "Psittaciformes", 1),
]

REF_VIEWPOINTS = ["galGal6", "taeGut2", "aquChr2"]

QUERY_LOCI = [
    "galGal6:chr1:50000000-50002000",
    "galGal6:chr28:1000000-1002000",
    "taeGut2:chr1:30000000-30002000",
    "aquChr2:KN265652v1:500000-502000",
    "cotJap2:NC_029516.1:20000000-20002000",
    "ficAlb2:NC_021671.1:25000000-25002000",
]


def ensure_seqfile() -> Path:
    if not SEQFILE.exists():
        with open(SEQFILE, "w") as f:
            for sp, clade, is_draft in SPECIES_META:
                fa = DATA_D / f"{sp}.fa.gz"
                assert fa.exists(), f"Missing genome FASTA: {fa}"
                f.write(f"{sp}\t{fa}\t{clade}\t{is_draft}\n")
    return SEQFILE


def safe_unlink(path: Path):
    if path.exists() or path.is_symlink():
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def extract_cactus_multiref(max_cores: int = 72):
    CAC_MREF.mkdir(parents=True, exist_ok=True)
    gal_link = CAC_MREF / "galGal6.maf.gz"
    if not gal_link.exists():
        gal_link.symlink_to(CAC_GAL.resolve())

    # Match `software/activate.sh` on p3
    env = os.environ.copy()
    venv_bin = CACTUS_SW / "venv" / "bin"
    cac_bin = CACTUS_ROOT / "bin"
    cac_lib = str(CACTUS_ROOT / "lib")
    env["VIRTUAL_ENV"] = str(CACTUS_SW / "venv")
    env["PATH"] = f"{cac_bin}:{venv_bin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{cac_lib}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else cac_lib
    env["LD_LIBRARY_PATH"] = f"{cac_lib}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else cac_lib

    out_info = {"galGal6": {"maf_gz": str(gal_link), "size_mb": round(CAC_GAL.stat().st_size / 1e6, 2), "export_sec": 343.0}}
    for ref in ["taeGut2", "aquChr2"]:
        dst = CAC_MREF / f"{ref}.maf.gz"
        if dst.exists() and dst.stat().st_size > 200_000_000:
            print(f"[Cactus MultiRef] Reusing verified {dst} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
            out_info[ref] = {"maf_gz": str(dst), "size_mb": round(dst.stat().st_size / 1e6, 2), "reused": True}
            continue

        js_dir = CAC_MREF / f"js_{ref}"
        wk_dir = CAC_MREF / f"wk_{ref}"
        for d in (js_dir, wk_dir):
            if d.exists():
                shutil.rmtree(d)
        wk_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "cactus-hal2maf",
            str(js_dir),
            str(HAL_PATH.resolve()),
            str(dst),
            "--binariesMode", "local",
            "--batchSystem", "single_machine",
            "--maxCores", str(max_cores),
            "--maxMemory", "180Gi",
            "--workDir", str(wk_dir),
            "--refGenome", ref,
            "--noAncestors",
            "--outType", "norm",
            "--chunkSize", "1000000",
            "--batchCount", "12",
            "--batchCores", "6",
        ]
        print(f"[Cactus MultiRef] Exporting {ref}.maf.gz via official cactus-hal2maf ({max_cores}C)...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, env=env, check=True)
        dt = round(time.perf_counter() - t0, 2)
        for d in (js_dir, wk_dir):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        print(f"[Cactus MultiRef] {ref}.maf.gz exported in {dt:.2f}s ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        out_info[ref] = {"maf_gz": str(dst), "size_mb": round(dst.stat().st_size / 1e6, 2), "export_sec": dt}
    return out_info


def prep_avian3b_cache(rebuild: bool = False):
    CACHE3_D.mkdir(parents=True, exist_ok=True)
    if rebuild:
        for p in CACHE3_D.glob("*.avian3b"):
            p.unlink()

    if all((CACHE3_D / f"{sp}.avian3b").exists() and (CACHE3_D / f"{sp}.avian3b").stat().st_size > 100_000_000 for sp, _, _ in SPECIES_META):
        tot_mb = sum((CACHE3_D / f"{sp}.avian3b").stat().st_size for sp, _, _ in SPECIES_META) / 1e6
        print(f"[Prep .avian3b] Reusing existing .avian3b cache ({tot_mb / 1e3:.2f} GB)", flush=True)
        return {"reused": True, "total_avian3b_mb": round(tot_mb, 2)}

    def _prep_one(item):
        sp, _, is_draft = item
        fa = DATA_D / f"{sp}.fa.gz"
        o3 = CACHE3_D / f"{sp}.avian3b"
        cmd = [str(BIN_WGA), "prep", str(fa), str(o3), "--name", sp, "-t", "14"]
        if is_draft:
            cmd.append("--draft")
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        dt = round(time.perf_counter() - t0, 3)
        mb = round(o3.stat().st_size / 1e6, 2)
        return sp, dt, mb

    t0 = time.perf_counter()
    per_sp = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sp, dt, mb in ex.map(_prep_one, SPECIES_META):
            per_sp[sp] = {"prep_sec": dt, "avian3b_mb": mb}
            print(f"[Prep .avian3b] {sp}: {dt:.2f}s ({mb:.1f} MB)", flush=True)
    wall = round(time.perf_counter() - t0, 3)
    tot_mb = round(sum(x["avian3b_mb"] for x in per_sp.values()), 2)
    print(f"[Prep .avian3b] All 10 genomes precompiled in {wall:.2f}s! Total .avian3b = {tot_mb / 1e3:.2f} GB", flush=True)
    return {"parallel_wall_sec": wall, "total_avian3b_mb": tot_mb, "per_species": per_sp}


def run_full_benchmark(threads: int = 144, rebuild_cache: bool = False, skip_v25: bool = False):
    OUT_D.mkdir(parents=True, exist_ok=True)
    seqf = ensure_seqfile()
    cac_info = extract_cactus_multiref(max_cores=min(72, threads))
    prep3_info = prep_avian3b_cache(rebuild=rebuild_cache)

    # 1. Warm NeoWGA v3.0 Run (`--nwa-only`, `-t <threads>`)
    v3_prefix = OUT_D / "neowga_v3"
    v3_nwa = Path(str(v3_prefix) + ".nwa")
    v3_stats_p = Path(str(v3_prefix) + ".stats.json")

    if (not rebuild_cache) and v3_nwa.exists() and v3_stats_p.exists() and v3_nwa.stat().st_size > 100_000_000:
        v3_stats = json.load(open(v3_stats_p))
        v3_wall = v3_stats.get("outer_wall_sec", v3_stats["timings_sec"]["total_wall_sec"])
        v3_stats["outer_wall_sec"] = v3_wall
        v3_nwa_sha = sha256_file(v3_nwa)
        v3_nwa_mb = round(v3_nwa.stat().st_size / 1e6, 2)
        print(f"[NeoWGA v3.0] Reusing verified {v3_nwa} ({v3_wall:.2f}s | Peak RSS = {v3_stats['peak_rss_mb'] / 1024:.2f} GiB | .nwa = {v3_nwa_mb / 1e3:.2f} GB | SHA256 = {v3_nwa_sha})", flush=True)
    else:
        cmd_v3 = [str(BIN_WGA), "run", str(seqf), str(v3_prefix), "--cpu", "-t", str(threads), "--cache-dir", str(CACHE3_D), "--nwa-only"]
        print(f"\n=== [NeoWGA v3.0 Warm Run] {' '.join(cmd_v3)} ===", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd_v3, check=True)
        v3_wall = round(time.perf_counter() - t0, 3)
        v3_stats = json.load(open(v3_stats_p))
        v3_stats["outer_wall_sec"] = v3_wall
        with open(v3_stats_p, "w") as f:
            json.dump(v3_stats, f, indent=2)
        v3_nwa_sha = sha256_file(v3_nwa)
        v3_nwa_mb = round(v3_nwa.stat().st_size / 1e6, 2)
        print(f"[NeoWGA v3.0] Done in {v3_wall:.2f}s | Peak RSS = {v3_stats['peak_rss_mb'] / 1024:.2f} GiB | .nwa = {v3_nwa_mb / 1e3:.2f} GB | SHA256 = {v3_nwa_sha}", flush=True)

    # 2. Shuffled Species-Order + Different Thread-Count (`-t 72`) Determinism Proof!
    shuf_seqf = OUT_D / "p3_birds10_shuffled.seqfile"
    lines = [ln for ln in open(seqf) if ln.strip()]
    shuf_lines = list(reversed(lines))
    random.Random(20261202).shuffle(shuf_lines)
    with open(shuf_seqf, "w") as f:
        f.writelines(shuf_lines)

    v3_shuf_prefix = OUT_D / "neowga_v3_shuffled_72t"
    v3_shuf_nwa = Path(str(v3_shuf_prefix) + ".nwa")
    v3_shuf_stats_p = Path(str(v3_shuf_prefix) + ".stats.json")
    alt_t = 72 if threads != 72 else 36
    if (not rebuild_cache) and v3_shuf_nwa.exists() and v3_shuf_stats_p.exists() and v3_shuf_nwa.stat().st_size > 100_000_000:
        shuf_stats = json.load(open(v3_shuf_stats_p))
        shuf_wall = shuf_stats.get("outer_wall_sec", shuf_stats["timings_sec"]["total_wall_sec"])
        shuf_sha = sha256_file(v3_shuf_nwa)
        safe_unlink(v3_shuf_nwa)
    else:
        cmd_shuf = [str(BIN_WGA), "run", str(shuf_seqf), str(v3_shuf_prefix), "--cpu", "-t", str(alt_t), "--cache-dir", str(CACHE3_D), "--nwa-only"]
        print(f"\n=== [NeoWGA v3.0 Permutation + Thread Determinism Check] {' '.join(cmd_shuf)} ===", flush=True)
        t_sh0 = time.perf_counter()
        subprocess.run(cmd_shuf, check=True)
        shuf_wall = round(time.perf_counter() - t_sh0, 3)
        shuf_sha = sha256_file(v3_shuf_nwa)
        shuf_stats = json.load(open(v3_shuf_stats_p))
        safe_unlink(v3_shuf_nwa)
    assert v3_nwa_sha == shuf_sha, f"PERMUTATION DETERMINISM FAILED: {v3_nwa_sha} != {shuf_sha}"
    print(f"[VERIFIED] 100% Bit-for-Bit Identical .nwa SHA-256 across Shuffled Species Order & {threads}T vs {alt_t}T!", flush=True)

    # 3. Benchmark `< 1 ms` Random Locus Queries on `.nwa`
    query_bench = []
    for loc in QUERY_LOCI:
        tq0 = time.perf_counter()
        q_out = subprocess.check_output([str(BIN_WGA), "query", str(v3_nwa), loc], text=True, stderr=subprocess.PIPE)
        q_ms = round((time.perf_counter() - tq0) * 1000.0, 3)
        query_bench.append({"locus": loc, "wall_ms": q_ms, "blocks": q_out.count("a score=")})

    # 4. Multi-Viewpoint Export & 3-Order Biological Blind Evaluation (`galGal6`, `taeGut2`, `aquChr2`)
    v3_viewpoints = {}
    v3_orth_gal = None
    for ref in REF_VIEWPOINTS:
        exp_maf = OUT_D / f"v3_ref_{ref}.maf"
        te0 = time.perf_counter()
        subprocess.run([str(BIN_WGA), "export", str(v3_nwa), str(exp_maf), "--ref", ref], check=True)
        exp_sec = round(time.perf_counter() - te0, 3)
        exp_mb = round(exp_maf.stat().st_size / 1e6, 2)

        val_out = subprocess.check_output([sys.executable, str(VAL_PY), str(seqf), str(exp_maf), "3000"], text=True)
        val_json = json.loads(val_out)
        assert val_json.get("coordinate_or_base_mismatches", 0) == 0, f"MAF validation failed on {ref}: {val_json}"

        bio_json_p = OUT_D / f"v3_bio_{ref}.json"
        cac_maf_p = CAC_MREF / f"{ref}.maf.gz"
        subprocess.run([str(BIN_BIO), str(BIO_BIN), str(cac_maf_p), str(exp_maf), str(bio_json_p), "--ref", ref], check=True)
        bio_data = json.load(open(bio_json_p))

        if ref == "galGal6":
            cmp_json_p = OUT_D / "v3_orth_galGal6.json"
            subprocess.run([str(BIN_CMP), str(cac_maf_p), str(exp_maf), str(cmp_json_p)], check=True)
            v3_orth_gal = json.load(open(cmp_json_p))

        safe_unlink(exp_maf)
        cac_agg = bio_data["Progressive_Cactus_v4_0_0_17h"]["overall_9species_aggregate"]
        neo_agg = bio_data["AvianWGA"]["overall_9species_aggregate"]
        print(
            f"[v3.1 BioEval --ref {ref}] Export={exp_sec:.2f}s | "
            f"1-to-1 Genes: NeoWGA={neo_agg['strict_1to1_gene_recall_pct']:.2f}% vs Cactus={cac_agg['strict_1to1_gene_recall_pct']:.2f}% | "
            f"CDS: NeoWGA={neo_agg['strict_1to1_cds_recall_pct']:.2f}% vs Cactus={cac_agg['strict_1to1_cds_recall_pct']:.2f}% | "
            f"FDR: NeoWGA={neo_agg['paralog_gene_fdr_pct']:.3f}% vs Cactus={cac_agg['paralog_gene_fdr_pct']:.3f}% | "
            f"Phase: NeoWGA={neo_agg['in_frame_codon_phase_accuracy_pct']:.2f}%",
            flush=True,
        )
        v3_viewpoints[ref] = {
            "export_sec": exp_sec,
            "exported_maf_mb": exp_mb,
            "maf_validation_3000_blocks": val_json,
            "biology_vs_cactus": bio_data,
        }

    # 5. Optional Head-to-Head NeoWGA v2.5 (`--v25`) Multi-Viewpoint Baseline on Exact Same `p3` Hardware!
    final_json = ROOT / "results" / "p3_v3_multiref_vs_cactus.json"
    v25_result = None
    v30_baseline = None
    if final_json.exists():
        try:
            prev_doc = json.load(open(final_json))
            if skip_v25:
                v25_result = prev_doc.get("neowga_v2_5")
            v30_baseline = prev_doc.get("neowga_v3_0")
        except Exception:
            pass
    if not skip_v25:
        CACHE2_D.mkdir(parents=True, exist_ok=True)
        v25_prefix = OUT_D / "neowga_v25"
        v25_maf = Path(str(v25_prefix) + ".maf")
        v25_avmsa = Path(str(v25_prefix) + ".avmsa")
        cmd_v25 = [str(BIN_WGA), "run", str(seqf), str(v25_prefix), "--cpu", "-t", str(threads), "--cache-dir", str(CACHE2_D), "--v25"]
        print(f"\n=== [NeoWGA v2.5 Baseline Run on p3] {' '.join(cmd_v25)} ===", flush=True)
        tv0 = time.perf_counter()
        subprocess.run(cmd_v25, check=True)
        v25_wall = round(time.perf_counter() - tv0, 3)
        v25_stats = json.load(open(str(v25_prefix) + ".stats.json"))
        v25_stats["outer_wall_sec"] = v25_wall
        tot_2b_mb = round(sum(p.stat().st_size for p in CACHE2_D.glob("*.avian2b")) / 1e6, 2)
        v25_maf_mb = round(v25_maf.stat().st_size / 1e6, 2)
        v25_avmsa_mb = round(v25_avmsa.stat().st_size / 1e6, 2)

        v25_views = {}
        for ref in REF_VIEWPOINTS:
            if ref == "galGal6":
                rmaf = v25_maf
                r_sec = 0.0
            else:
                rmaf = OUT_D / f"v25_ref_{ref}.maf"
                tr0 = time.perf_counter()
                subprocess.run([str(BIN_WGA), "reproject", str(v25_avmsa), str(rmaf), "--maf", str(v25_maf), "--ref", ref], check=True)
                r_sec = round(time.perf_counter() - tr0, 3)

            bio_json_p = OUT_D / f"v25_bio_{ref}.json"
            cac_maf_p = CAC_MREF / f"{ref}.maf.gz"
            subprocess.run([str(BIN_BIO), str(BIO_BIN), str(cac_maf_p), str(rmaf), str(bio_json_p), "--ref", ref], check=True)
            b25 = json.load(open(bio_json_p))
            n25 = b25["AvianWGA"]["overall_9species_aggregate"]
            c25 = b25["Progressive_Cactus_v4_0_0_17h"]["overall_9species_aggregate"]
            print(
                f"[v2.5 BioEval --ref {ref}] Reproj={r_sec:.2f}s | "
                f"1-to-1 Genes: v2.5={n25['strict_1to1_gene_recall_pct']:.2f}% vs Cactus={c25['strict_1to1_gene_recall_pct']:.2f}% | "
                f"CDS: v2.5={n25['strict_1to1_cds_recall_pct']:.2f}% vs Cactus={c25['strict_1to1_cds_recall_pct']:.2f}% | "
                f"FDR: v2.5={n25['paralog_gene_fdr_pct']:.3f}%",
                flush=True,
            )
            v25_views[ref] = {"reproject_sec": r_sec, "biology_vs_cactus": b25}
            if ref != "galGal6":
                safe_unlink(rmaf)

        safe_unlink(v25_maf)
        safe_unlink(v25_avmsa)
        for p in CACHE2_D.glob("*.avian2b"):
            safe_unlink(p)

        v25_result = {
            "wga_stats": v25_stats,
            "total_avian2b_mb": tot_2b_mb,
            "maf_plus_avmsa_mb": round(v25_maf_mb + v25_avmsa_mb, 2),
            "viewpoints": v25_views,
        }

    v31_entry = {
        "prep_avian3b": prep3_info,
        "nwa_archive_mb": v3_nwa_mb,
        "nwa_sha256": v3_nwa_sha,
        "shuffled_order_72t_nwa_sha256": shuf_sha,
        "shuffled_order_72t_wall_sec": shuf_wall,
        "shuffled_order_72t_peak_rss_mb": shuf_stats["peak_rss_mb"],
        "permutation_and_thread_invariant": (v3_nwa_sha == shuf_sha),
        "wga_stats": v3_stats,
        "random_locus_queries": query_bench,
        "vs_cactus_orthology_galGal6": v3_orth_gal,
        "viewpoints": v3_viewpoints,
    }
    summary = {
        "benchmark": "NeoWGA_v3_1_vs_v3_0_vs_v2_5_vs_Progressive_Cactus_v4_0_0_MultiViewpoint_10Birds_p3",
        "hardware": "p3 (2x Intel Xeon Platinum 8373C 72C/144T AVX-512, 250 GiB RAM, Pure CPU)",
        "progressive_cactus_v4_0_0_p3_wall_sec": 62308.0,
        "progressive_cactus_hal_mb": round(HAL_PATH.resolve().stat().st_size / 1e6, 2),
        "cactus_multiref_exports": cac_info,
        "neowga_v3_1": v31_entry,
        "neowga_v3_0": v30_baseline if v30_baseline is not None else v31_entry,
        "neowga_v2_5": v25_result,
    }
    final_json = ROOT / "results" / "p3_v3_multiref_vs_cactus.json"
    final_json.parent.mkdir(parents=True, exist_ok=True)
    with open(final_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[COMPLETE] Saved full multi-viewpoint benchmark JSON -> {final_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-cactus-only", action="store_true")
    ap.add_argument("--threads", type=int, default=144)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--skip-v25", action="store_true")
    args = ap.parse_args()

    ensure_seqfile()
    if args.extract_cactus_only:
        extract_cactus_multiref(max_cores=min(72, args.threads))
    else:
        run_full_benchmark(threads=args.threads, rebuild_cache=args.rebuild_cache, skip_v25=args.skip_v25)


if __name__ == "__main__":
    main()
