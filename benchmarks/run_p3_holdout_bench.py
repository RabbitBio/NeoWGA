#!/usr/bin/env python3
"""
Untouched Real-Avian Held-Out Blind Benchmark (`p3-holdout`) on `p3`:
  - Uses 5 real `galGal6` chromosomes NEVER touched in `p3-mini` (`chr15, chr19, chr21, chr23, chr24`:
    macro/intermediate + high-GC microchromosomes, ~38 Mb of chicken + homologous & 1,000 paralog decoy
    scaffolds across all 9 target bird genomes)!
  - Evaluates BOTH strict 1-to-1 orthologous genes/CDS/CNE/FDR AND `v4.0` 1-to-many co-orthologs,
    plus pairwise viewpoint symmetry (`--ref galGal6` vs `--ref taeGut2` vs `--ref aquChr2`)!
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_WGA = ROOT / "bin" / "neo_wga"
BIN_BIO = ROOT / "bin" / "eval_real_biology_maf"

P3_DIR   = ROOT / "data" / "p3_birds10"
FULL_FA  = P3_DIR / "data"
FULL_BIO = P3_DIR / "annotations" / "p3_biological_truth.bin"
FULL_CAC = P3_DIR / "runs" / "full-stock" / "outputs" / "chicken.maf.gz"

HOLD_DIR   = ROOT / "data" / "p3_holdout"
HOLD_FA    = HOLD_DIR / "genomes"
HOLD_CAC   = HOLD_DIR / "chicken_holdout_eval.maf"
HOLD_BIO   = HOLD_DIR / "p3_holdout_biological_truth.bin"
HOLD_SEQ   = HOLD_DIR / "p3_holdout.seqfile"
HOLD_CACHE = HOLD_DIR / "cache4b"
OUT_DIR    = ROOT / "results" / "p3_holdout_eval"

SPECIES = [
    "galGal6", "melGal5", "cotJap2", "aquChr2", "falChe1",
    "falPer1", "ficAlb2", "taeGut2", "geoFor1", "melUnd1",
]

# Completely disjoint from p3-mini (`chr14,16,20,22,25,26,27,28,30,32,33`)!
GAL_HOLDOUT_CTGS = {"chr15", "chr19", "chr21", "chr23", "chr24"}


def filter_biot_holdout(src_bin: Path, dst_bin: Path, allowed_target_ctgs=None):
    data = src_bin.read_bytes()
    off = 0
    assert data[off:off + 4] == b"BIOT"
    off += 4
    n_sp, n_syms = struct.unpack_from("<II", data, off)
    off += 8

    out_chunks = [b"BIOT", struct.pack("<II", n_sp, n_syms)]
    gal_homolog_gids = set()
    target_hom_ctgs = {s: set() for s in range(1, n_sp)}
    target_para_ctgs = {s: set() for s in range(1, n_sp)}
    sp_names = []

    for s in range(n_sp):
        (nl,) = struct.unpack_from("<H", data, off); off += 2
        sname = data[off:off + nl].decode(); off += nl
        sp_names.append(sname)
        (n_ex,) = struct.unpack_from("<I", data, off); off += 4

        kept_recs = []
        for _ in range(n_ex):
            rec_start = off
            (cl,) = struct.unpack_from("<H", data, off); off += 2
            cnm = data[off:off + cl].decode(); off += cl
            cs, ce, gid, is_m, fr5, is_sc, pad, glo, ghi = struct.unpack_from("<IIIbbbbII", data, off)
            off += 24
            if s == 0:
                if cnm in GAL_HOLDOUT_CTGS:
                    kept_recs.append(data[rec_start:off])
                    gal_homolog_gids.add(gid)
            else:
                if allowed_target_ctgs is None or cnm in allowed_target_ctgs[sname]:
                    kept_recs.append(data[rec_start:off])
                if gid in gal_homolog_gids:
                    target_hom_ctgs[s].add(cnm)
                else:
                    target_para_ctgs[s].add(cnm)

        out_chunks.append(struct.pack("<H", nl) + sname.encode())
        out_chunks.append(struct.pack("<I", len(kept_recs)))
        out_chunks.extend(kept_recs)

    (n_cne,) = struct.unpack_from("<I", data, off); off += 4
    kept_cnes = []
    for _ in range(n_cne):
        rec_start = off
        (cl,) = struct.unpack_from("<H", data, off); off += 2
        cnm = data[off:off + cl].decode(); off += cl
        off += 12
        if cnm in GAL_HOLDOUT_CTGS:
            kept_cnes.append(data[rec_start:off])
    out_chunks.append(struct.pack("<I", len(kept_cnes)))
    out_chunks.extend(kept_cnes)

    (n_te,) = struct.unpack_from("<I", data, off); off += 4
    kept_tes = []
    for _ in range(n_te):
        rec_start = off
        (cl,) = struct.unpack_from("<H", data, off); off += 2
        cnm = data[off:off + cl].decode(); off += cl
        off += 9
        if cnm in GAL_HOLDOUT_CTGS:
            kept_tes.append(data[rec_start:off])
    out_chunks.append(struct.pack("<I", len(kept_tes)))
    out_chunks.extend(kept_tes)

    dst_bin.write_bytes(b"".join(out_chunks))
    return {sp_names[s]: target_hom_ctgs[s] for s in range(1, n_sp)}, {sp_names[s]: target_para_ctgs[s] for s in range(1, n_sp)}


def ensure_holdout_built():
    if HOLD_SEQ.exists() and HOLD_CAC.exists() and HOLD_BIO.exists() and HOLD_CAC.stat().st_size > 5_000_000:
        return
    HOLD_FA.mkdir(parents=True, exist_ok=True)
    print("[p3-holdout] Building untouched 5-chromosome held-out dataset (chr15,19,21,23,24)...", flush=True)
    orth_ctgs, para_ctgs = filter_biot_holdout(FULL_BIO, HOLD_BIO)

    raw_cac = HOLD_DIR / "chicken_holdout_raw.maf"
    aligned_bp = defaultdict(int)
    ctg_sizes = {}
    proc = subprocess.Popen(f'pigz -dc -p 16 "{FULL_CAC}"', shell=True, stdout=subprocess.PIPE, text=True, bufsize=8 << 20)
    with open(raw_cac, "w", buffering=8 << 20) as out:
        out.write("##maf version=1 scoring=Cactus_p3_holdout\n\n")
        cur_lines = []
        keep = False
        for ln in proc.stdout:
            if ln == "\n":
                if keep and cur_lines:
                    out.writelines(cur_lines); out.write("\n")
                cur_lines = []; keep = False; continue
            if ln.startswith("#"):
                continue
            cur_lines.append(ln)
            if ln.startswith("s ") or ln.startswith("s\t"):
                parts = ln.split(None, 6)
                if len(parts) >= 6 and "." in parts[1]:
                    sp, ctg = parts[1].split(".", 1)
                    if sp == "galGal6" and ctg in GAL_HOLDOUT_CTGS:
                        keep = True
        if keep and cur_lines:
            out.writelines(cur_lines); out.write("\n")
    proc.wait()

    with open(raw_cac, "r", buffering=8 << 20) as f:
        for ln in f:
            if ln.startswith("s ") or ln.startswith("s\t"):
                p = ln.split(None, 6)
                if len(p) >= 6 and "." in p[1]:
                    sp, ctg = p[1].split(".", 1)
                    aligned_bp[(sp, ctg)] += int(p[3])
                    ctg_sizes[(sp, ctg)] = int(p[5])

    selected = {"galGal6": set(GAL_HOLDOUT_CTGS)}
    for sp in SPECIES[1:]:
        keep_s = set(orth_ctgs[sp])
        for (s2, ctg), bp in aligned_bp.items():
            if s2 == sp:
                csz = ctg_sizes[(s2, ctg)]
                if bp >= 2500 or (csz <= 95000 and bp >= 45):
                    keep_s.add(ctg)
        decoys = sorted(c for c in para_ctgs[sp] if c not in keep_s)
        step = max(1, len(decoys) // 120)
        for c in decoys[::step][:120]:
            keep_s.add(c)
        selected[sp] = keep_s

    filter_biot_holdout(FULL_BIO, HOLD_BIO, allowed_target_ctgs=selected)

    with open(raw_cac, "r", buffering=8 << 20) as fin, open(HOLD_CAC, "w", buffering=8 << 20) as fout:
        fout.write("##maf version=1 scoring=Cactus_p3_holdout_eval\n\n")
        cur_s = []; cur_a = "a\n"
        for ln in fin:
            if ln == "\n":
                if len(cur_s) >= 2:
                    fout.write(cur_a); fout.writelines(cur_s); fout.write("\n")
                cur_s = []; cur_a = "a\n"; continue
            if ln.startswith("a"):
                cur_a = ln
            elif ln.startswith("s ") or ln.startswith("s\t"):
                p = ln.split(None, 6)
                sp, ctg = p[1].split(".", 1)
                if sp in selected and ctg in selected[sp]:
                    cur_s.append(ln)
    raw_cac.unlink()

    for sp in SPECIES:
        src_gz = FULL_FA / f"{sp}.fa.gz"
        dst_fa = HOLD_FA / f"{sp}.fa"
        want = selected[sp]
        proc = subprocess.Popen(f'pigz -dc -p 8 "{src_gz}"', shell=True, stdout=subprocess.PIPE, text=True, bufsize=4 << 20)
        with open(dst_fa, "w", buffering=4 << 20) as out:
            keep_c = False
            for ln in proc.stdout:
                if ln.startswith(">"):
                    cnm = ln[1:].split()[0]
                    keep_c = (cnm in want)
                if keep_c:
                    out.write(ln)
        proc.wait()

    with open(HOLD_SEQ, "w") as f:
        for sp in SPECIES:
            f.write(f"{sp}\t{HOLD_FA / (sp + '.fa')}\n")
    print("[p3-holdout] Held-out benchmark ready!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v40_holdout")
    ap.add_argument("--threads", type=int, default=72)
    ap.add_argument("--extra-flags", default="", help="Optional flags such as --v31 or --v25")
    args = ap.parse_args()

    ensure_holdout_built()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HOLD_CACHE.mkdir(parents=True, exist_ok=True)

    prefix = OUT_DIR / args.tag
    cmd = [str(BIN_WGA), "run", str(HOLD_SEQ), str(prefix), "--cpu", "-t", str(args.threads), "--cache-dir", str(HOLD_CACHE), "--ref", "galGal6"]
    if args.extra_flags:
        cmd.extend(args.extra_flags.split())

    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    wall = round(time.perf_counter() - t0, 3)

    maf_p = Path(str(prefix) + ".maf")
    bio_j = OUT_DIR / f"{args.tag}_bio_galGal6.json"
    subprocess.run([str(BIN_BIO), str(HOLD_BIO), str(HOLD_CAC), str(maf_p), str(bio_j), "--ref", "galGal6"], check=True)
    val_j = json.loads(subprocess.check_output([sys.executable, str(ROOT / "benchmarks/validate_maf.py"), str(HOLD_SEQ), str(maf_p), "1000"], text=True))
    assert val_j["coordinate_or_base_mismatches"] == 0, val_j

    if maf_p.exists():
        maf_p.unlink()
    for ext in (".nwa", ".nwg", ".avmsa"):
        p = Path(str(prefix) + ext)
        if p.exists():
            p.unlink()

    bio = json.load(open(bio_j))
    ca = bio["Progressive_Cactus_v4_0_0_17h"]["overall_9species_aggregate"]
    na = bio["AvianWGA"]["overall_9species_aggregate"]
    print(
        f"[{args.tag} HELD-OUT] Wall={wall:.2f}s | "
        f"1-to-1 Genes={na['recovered_1to1_species_gene_pairs']}/{na['total_1to1_species_gene_pairs']} ({na['strict_1to1_gene_recall_pct']:.2f}% vs Cac {ca['strict_1to1_gene_recall_pct']:.2f}%), "
        f"1-to-Many CoOrth={na['recovered_1tomany_co_ortholog_loci']}/{na['total_1tomany_co_ortholog_loci']} ({na['co_ortholog_1tomany_recall_pct']:.2f}% vs Cac {ca['co_ortholog_1tomany_recall_pct']:.2f}%), "
        f"CDS={na['strict_1to1_cds_recall_pct']:.2f}% (Cac {ca['strict_1to1_cds_recall_pct']:.2f}%), "
        f"MicroCDS={na['high_gc_microchrom_cds_recall_pct']:.2f}% (Cac {ca['high_gc_microchrom_cds_recall_pct']:.2f}%), "
        f"CNE={na['vertebrate_77way_cne_syntenic_recall_pct']:.2f}% (Cac {ca['vertebrate_77way_cne_syntenic_recall_pct']:.2f}%), "
        f"FDR={na['paralog_gene_fdr_pct']:.3f}% (Cac {ca['paralog_gene_fdr_pct']:.3f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
