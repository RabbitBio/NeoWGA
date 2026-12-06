#!/usr/bin/env python3
"""
Multi-Viewpoint Whole-Genome Alignment Benchmark on `p3` (`10` Real Avian Genomes, `11.19 Gb`) for `NeoWGA v4.0`:
  - Compares `Progressive Cactus v4.0.0` (`17.31 h` on `p3`) vs `NeoWGA v2.5` vs `v3.0` vs `v3.1` vs **`NeoWGA v4.0`**
  - Evaluates biological accuracy (both strict `1-to-1` orthologs AND `1-to-many` co-orthologs!) across THREE avian orders:
      1. `galGal6` (Chicken — Galloanserae)
      2. `taeGut2` (Zebra Finch — Passeriformes)
      3. `aquChr2` (Golden Eagle — Accipitriformes)
  - Verifies 100% Input-Order Permutation Invariance & Thread-Count Determinism (`SHA-256` on `.nwg`, `144T` vs Shuffled `72T`),
    random-locus query latency (`MAF` & `GFA v1.1`), Peak RSS (`GiB`), `.avian4b` & `.nwg` disk footprint (`GB`),
    and UCSC MAF coordinate/base exactness (`validate_maf.py`, 3,000 blocks per viewpoint).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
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
CACHE4_D = P3_DIR / "cache4b"
BIO_BIN  = P3_DIR / "annotations" / "p3_biological_truth.bin"
HAL_PATH = P3_DIR / "runs" / "full-stock" / "outputs" / "birds.hal"
CAC_MREF = P3_DIR / "cactus_multiref"
OUT_D    = ROOT / "results" / "p3_v4_eval"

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


def ensure_seqfile() -> Path:
    if not SEQFILE.exists():
        with open(SEQFILE, "w") as f:
            for sp, clade, is_draft in SPECIES_META:
                fa = DATA_D / f"{sp}.fa.gz"
                assert fa.exists(), f"Missing genome FASTA: {fa}"
                f.write(f"{sp}\t{fa}\t{clade}\t{is_draft}\n")
    return SEQFILE


def prep_avian4b_cache(rebuild: bool = False):
    CACHE4_D.mkdir(parents=True, exist_ok=True)
    if rebuild:
        for p in CACHE4_D.glob("*.avian4b"):
            safe_unlink(p)

    if all((CACHE4_D / f"{sp}.avian4b").exists() and (CACHE4_D / f"{sp}.avian4b").stat().st_size > 100_000_000 for sp, _, _ in SPECIES_META):
        tot_mb = sum((CACHE4_D / f"{sp}.avian4b").stat().st_size for sp, _, _ in SPECIES_META) / 1e6
        print(f"[Prep .avian4b] Reusing existing .avian4b cache ({tot_mb / 1e3:.2f} GB)", flush=True)
        return {"reused": True, "total_avian4b_mb": round(tot_mb, 2)}

    def _prep_one(item):
        sp, _, is_draft = item
        fa = DATA_D / f"{sp}.fa.gz"
        o4 = CACHE4_D / f"{sp}.avian4b"
        cmd = [str(BIN_WGA), "prep", str(fa), str(o4), "--name", sp, "-t", "14"]
        if is_draft:
            cmd.append("--draft")
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        dt = round(time.perf_counter() - t0, 3)
        mb = round(o4.stat().st_size / 1e6, 2)
        return sp, dt, mb

    t0 = time.perf_counter()
    per_sp = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sp, dt, mb in ex.map(_prep_one, SPECIES_META):
            per_sp[sp] = {"prep_sec": dt, "avian4b_mb": mb}
            print(f"[Prep .avian4b] {sp}: {dt:.2f}s ({mb:.1f} MB)", flush=True)
    wall = round(time.perf_counter() - t0, 3)
    tot_mb = round(sum(x["avian4b_mb"] for x in per_sp.values()), 2)
    print(f"[Prep .avian4b] All 10 genomes precompiled in {wall:.2f}s! Total .avian4b = {tot_mb / 1e3:.2f} GB", flush=True)
    return {"parallel_wall_sec": wall, "total_avian4b_mb": tot_mb, "per_species": per_sp}


def run_v4_benchmark(threads: int = 144, rebuild_cache: bool = False, keep_nwg: bool = False):
    OUT_D.mkdir(parents=True, exist_ok=True)
    seqf = ensure_seqfile()
    prep4_info = prep_avian4b_cache(rebuild=rebuild_cache)

    v4_prefix = OUT_D / "neowga_v4"
    v4_nwg = Path(str(v4_prefix) + ".nwg")
    v4_stats_p = Path(str(v4_prefix) + ".stats.json")

    cmd_v4 = [str(BIN_WGA), "run", str(seqf), str(v4_prefix), "--cpu", "-t", str(threads), "--cache-dir", str(CACHE4_D), "--nwg-only"]
    print(f"\n=== [NeoWGA v4.0 Warm Run] {' '.join(cmd_v4)} ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd_v4, check=True)
    v4_wall = round(time.perf_counter() - t0, 3)
    v4_stats = json.load(open(v4_stats_p))
    v4_stats["outer_wall_sec"] = v4_wall
    with open(v4_stats_p, "w") as f:
        json.dump(v4_stats, f, indent=2)
    v4_nwg_sha = sha256_file(v4_nwg)
    v4_nwg_mb = round(v4_nwg.stat().st_size / 1e6, 2)
    print(
        f"[NeoWGA v4.0] Done in {v4_wall:.2f}s | Peak RSS = {v4_stats['peak_rss_mb'] / 1024:.2f} GiB | "
        f".nwg = {v4_nwg_mb / 1e3:.2f} GB | SHA256 = {v4_nwg_sha}",
        flush=True,
    )

    # 2. Shuffled Species-Order + Different Thread-Count (`-t 72`) Determinism Proof!
    shuf_seqf = OUT_D / "p3_birds10_shuffled_v4.seqfile"
    lines = [ln for ln in open(seqf) if ln.strip() and not ln.strip().startswith("(")]
    shuf_lines = list(reversed(lines))
    random.Random(20261203).shuffle(shuf_lines)
    with open(shuf_seqf, "w") as f:
        f.writelines(shuf_lines)

    v4_shuf_prefix = OUT_D / "neowga_v4_shuffled_72t"
    v4_shuf_nwg = Path(str(v4_shuf_prefix) + ".nwg")
    v4_shuf_stats_p = Path(str(v4_shuf_prefix) + ".stats.json")
    alt_t = 72 if threads != 72 else 36
    cmd_shuf = [str(BIN_WGA), "run", str(shuf_seqf), str(v4_shuf_prefix), "--cpu", "-t", str(alt_t), "--cache-dir", str(CACHE4_D), "--nwg-only"]
    print(f"\n=== [NeoWGA v4.0 Permutation + Thread Determinism Check] {' '.join(cmd_shuf)} ===", flush=True)
    t_sh0 = time.perf_counter()
    subprocess.run(cmd_shuf, check=True)
    shuf_wall = round(time.perf_counter() - t_sh0, 3)
    shuf_sha = sha256_file(v4_shuf_nwg)
    shuf_stats = json.load(open(v4_shuf_stats_p))
    safe_unlink(v4_shuf_nwg)
    assert v4_nwg_sha == shuf_sha, f"PERMUTATION DETERMINISM FAILED: {v4_nwg_sha} != {shuf_sha}"
    print(f"[VERIFIED] 100% Bit-for-Bit Identical .nwg SHA-256 across Shuffled Species Order & {threads}T vs {alt_t}T!", flush=True)

    # 3. Benchmark Random Locus Queries (`MAF` & `GFA v1.1`) on `.nwg`
    query_bench = []
    for loc in QUERY_LOCI:
        tq0 = time.perf_counter()
        q_maf = subprocess.check_output([str(BIN_WGA), "query", str(v4_nwg), loc], text=True, stderr=subprocess.PIPE)
        maf_ms = round((time.perf_counter() - tq0) * 1000.0, 3)
        tg0 = time.perf_counter()
        q_gfa = subprocess.check_output([str(BIN_WGA), "query", str(v4_nwg), loc, "--gfa"], text=True, stderr=subprocess.PIPE)
        gfa_ms = round((time.perf_counter() - tg0) * 1000.0, 3)
        query_bench.append({
            "locus": loc,
            "maf_wall_ms": maf_ms,
            "gfa_wall_ms": gfa_ms,
            "maf_blocks": q_maf.count("a score="),
            "gfa_segments": q_gfa.count("\nS\t"),
        })

    # 4. Multi-Viewpoint Export & 3-Order Biological Blind Evaluation (`galGal6`, `taeGut2`, `aquChr2`)
    v4_viewpoints = {}
    v4_orth_gal = None
    for ref in REF_VIEWPOINTS:
        exp_maf = OUT_D / f"v4_ref_{ref}.maf"
        te0 = time.perf_counter()
        subprocess.run([str(BIN_WGA), "export", str(v4_nwg), str(exp_maf), "--ref", ref, "-t", str(threads)], check=True)
        exp_sec = round(time.perf_counter() - te0, 3)
        exp_mb = round(exp_maf.stat().st_size / 1e6, 2)

        val_out = subprocess.check_output([sys.executable, str(VAL_PY), str(seqf), str(exp_maf), "3000"], text=True)
        val_json = json.loads(val_out)
        assert val_json.get("coordinate_or_base_mismatches", 0) == 0, f"MAF validation failed on {ref}: {val_json}"

        bio_json_p = OUT_D / f"v4_bio_{ref}.json"
        cac_maf_p = CAC_MREF / f"{ref}.maf.gz"
        subprocess.run([str(BIN_BIO), str(BIO_BIN), str(cac_maf_p), str(exp_maf), str(bio_json_p), "--ref", ref], check=True)
        bio_data = json.load(open(bio_json_p))

        if ref == "galGal6":
            cmp_json_p = OUT_D / "v4_orth_galGal6.json"
            subprocess.run([str(BIN_CMP), str(cac_maf_p), str(exp_maf), str(cmp_json_p)], check=True)
            v4_orth_gal = json.load(open(cmp_json_p))

        safe_unlink(exp_maf)
        cac_agg = bio_data["Progressive_Cactus_v4_0_0_17h"]["overall_9species_aggregate"]
        neo_agg = bio_data["AvianWGA"]["overall_9species_aggregate"]
        print(
            f"[v4.0 BioEval --ref {ref}] Export={exp_sec:.2f}s | "
            f"1-to-1 Genes: v4.0={neo_agg['strict_1to1_gene_recall_pct']:.2f}% vs Cactus={cac_agg['strict_1to1_gene_recall_pct']:.2f}% | "
            f"CoOrth 1-to-Many: v4.0={neo_agg.get('co_ortholog_1tomany_recall_pct', 0.0):.2f}% vs Cactus={cac_agg.get('co_ortholog_1tomany_recall_pct', 0.0):.2f}% | "
            f"CDS: v4.0={neo_agg['strict_1to1_cds_recall_pct']:.2f}% vs Cactus={cac_agg['strict_1to1_cds_recall_pct']:.2f}% | "
            f"FDR: v4.0={neo_agg['paralog_gene_fdr_pct']:.3f}% vs Cactus={cac_agg['paralog_gene_fdr_pct']:.3f}% | "
            f"Phase: v4.0={neo_agg['in_frame_codon_phase_accuracy_pct']:.2f}%",
            flush=True,
        )
        v4_viewpoints[ref] = {
            "export_sec": exp_sec,
            "exported_maf_mb": exp_mb,
            "maf_validation_3000_blocks": val_json,
            "biology_vs_cactus": bio_data,
        }

    if not keep_nwg:
        safe_unlink(v4_nwg)

    v40_entry = {
        "prep_avian4b": prep4_info,
        "nwg_archive_mb": v4_nwg_mb,
        "nwg_sha256": v4_nwg_sha,
        "shuffled_order_72t_nwg_sha256": shuf_sha,
        "shuffled_order_72t_wall_sec": shuf_wall,
        "shuffled_order_72t_peak_rss_mb": shuf_stats["peak_rss_mb"],
        "permutation_and_thread_invariant": (v4_nwg_sha == shuf_sha),
        "wga_stats": v4_stats,
        "random_locus_queries": query_bench,
        "vs_cactus_orthology_galGal6": v4_orth_gal,
        "viewpoints": v4_viewpoints,
    }

    prev_v3_json = ROOT / "results" / "p3_v3_multiref_vs_cactus.json"
    prev_doc = json.load(open(prev_v3_json)) if prev_v3_json.exists() else {}

    summary = {
        "benchmark": "NeoWGA_v4_0_vs_v3_1_vs_v3_0_vs_v2_5_vs_Progressive_Cactus_v4_0_0_MultiViewpoint_10Birds_p3",
        "hardware": "p3 (2x Intel Xeon Platinum 8373C 72C/144T AVX-512, 250 GiB RAM, Pure CPU)",
        "progressive_cactus_v4_0_0_p3_wall_sec": 62308.0,
        "progressive_cactus_hal_mb": round(HAL_PATH.resolve().stat().st_size / 1e6, 2) if HAL_PATH.exists() else prev_doc.get("progressive_cactus_hal_mb", 0.0),
        "cactus_multiref_exports": prev_doc.get("cactus_multiref_exports", {}),
        "neowga_v4_0": v40_entry,
        "neowga_v3_1": prev_doc.get("neowga_v3_1"),
        "neowga_v3_0": prev_doc.get("neowga_v3_0"),
        "neowga_v2_5": prev_doc.get("neowga_v2_5"),
    }
    final_json = ROOT / "results" / "p3_v4_multiref_vs_cactus.json"
    final_json.parent.mkdir(parents=True, exist_ok=True)
    with open(final_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[COMPLETE] Saved full NeoWGA v4.0 multi-viewpoint benchmark JSON -> {final_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=144)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--keep-nwg", action="store_true")
    args = ap.parse_args()
    run_v4_benchmark(threads=args.threads, rebuild_cache=args.rebuild_cache, keep_nwg=args.keep_nwg)


if __name__ == "__main__":
    main()
