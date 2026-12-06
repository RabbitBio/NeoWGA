#!/usr/bin/env python3
"""
Fast Real-Genome Biological Blind Mini-Benchmark (`p3-mini`) on `a6000`:
  - Extracts 11 real `galGal6` chromosomes (`chr14`, `chr20` + 9 high-GC microchromosomes
    `chr16, chr22, chr25, chr26, chr27, chr28, chr30, chr32, chr33`, ~58 Mb / ~22,000 1-to-1 gene pairs!)
  - Includes ALL homologous scaffolds + unplaced gap-filling contigs + 1,500 off-target paralog/draft
    decoy contigs across all 9 target bird assemblies (`melGal5`, `cotJap2`, `aquChr2`, `falChe1`,
    `falPer1`, `ficAlb2`, `taeGut2`, `geoFor1`, `melUnd1`) with 100% original coordinates & NNNN gaps!
  - Evaluates `NeoWGA` (`3x RTX A6000` and `72C CPU`) head-to-head against `Progressive Cactus v4.0.0`
    using the exact same `bin/eval_real_biology_maf` engine in ~90 seconds per iteration!
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_WGA = ROOT / "bin" / "neo_wga"
BIN_BIO = ROOT / "bin" / "eval_real_biology_maf"

P3_DIR  = ROOT / "data" / "p3_birds10"
FULL_FA = P3_DIR / "data"
FULL_BIO = P3_DIR / "annotations" / "p3_biological_truth.bin"
FULL_CAC = P3_DIR / "runs" / "full-stock" / "outputs" / "chicken.maf.gz"

MINI_DIR = ROOT / "data" / "p3_mini"
MINI_FA  = MINI_DIR / "genomes"
MINI_CAC_RAW = MINI_DIR / "chicken_mini.maf"
MINI_CAC = MINI_DIR / "chicken_mini_eval.maf"
MINI_BIO = MINI_DIR / "p3_mini_biological_truth.bin"
MINI_SEQ = MINI_DIR / "p3_mini.seqfile"
MINI_CACHE = MINI_DIR / "cache2b"
OUT_DIR  = ROOT / "results" / "p3_mini_eval"

SPECIES = [
    "galGal6", "melGal5", "cotJap2", "aquChr2", "falChe1",
    "falPer1", "ficAlb2", "taeGut2", "geoFor1", "melUnd1",
]

GAL_MINI_CTGS = {
    "chr14", "chr16", "chr20", "chr22", "chr25",
    "chr26", "chr27", "chr28", "chr30", "chr32", "chr33",
}


def get_idle_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    idle = []
    for ln in out.strip().splitlines():
        idx, mem, util = [x.strip() for x in ln.split(",")]
        if idx == "0":
            continue
        if int(mem) < 1000 and int(util) < 10:
            idle.append(idx)
    return idle


def parse_and_filter_biot(src_bin: Path, dst_bin: Path, allowed_target_ctgs=None):
    """Filter species[0] (galGal6) truth to GAL_MINI_CTGS and (optionally) target species to allowed_target_ctgs."""
    data = src_bin.read_bytes()
    off = 0
    magic = data[off:off + 4]; off += 4
    assert magic == b"BIOT"
    n_sp, n_syms = struct.unpack_from("<II", data, off); off += 8

    out_chunks = [b"BIOT", struct.pack("<II", n_sp, n_syms)]
    gal_gene_ids = set()
    target_orth_ctgs = {s: set() for s in range(1, n_sp)}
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
                if cnm in GAL_MINI_CTGS:
                    kept_recs.append(data[rec_start:off])
                    if is_sc:
                        gal_gene_ids.add(gid)
            else:
                if allowed_target_ctgs is None or cnm in allowed_target_ctgs[sname]:
                    kept_recs.append(data[rec_start:off])
                if gid in gal_gene_ids and is_sc:
                    target_orth_ctgs[s].add(cnm)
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
        if cnm in GAL_MINI_CTGS:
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
        if cnm in GAL_MINI_CTGS:
            kept_tes.append(data[rec_start:off])
    out_chunks.append(struct.pack("<I", len(kept_tes)))
    out_chunks.extend(kept_tes)

    dst_bin.write_bytes(b"".join(out_chunks))
    orth_by_name = {sp_names[s]: target_orth_ctgs[s] for s in range(1, n_sp)}
    para_by_name = {sp_names[s]: target_para_ctgs[s] for s in range(1, n_sp)}
    return orth_by_name, para_by_name, len(gal_gene_ids), len(kept_cnes)


def extract_cactus_mini_and_ctgs(src_maf_gz: Path, dst_maf: Path):
    """Build or scan chicken_mini.maf, keeping target contigs with >=2500bp aligned (or <=95kb short contigs with >=45bp)."""
    from collections import defaultdict
    aligned_bp = defaultdict(int)
    ctg_sizes = {}
    if not dst_maf.exists() or dst_maf.stat().st_size < 10_000_000:
        cmd = f'pigz -dc -p 16 "{src_maf_gz}"'
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, text=True, bufsize=8 * 1024 * 1024)
        n_kept = 0
        with open(dst_maf, "w", buffering=8 * 1024 * 1024) as out:
            out.write("##maf version=1 scoring=Cactus_p3_mini\n\n")
            cur_lines = []
            keep_blk = False
            for ln in proc.stdout:
                if ln == "\n":
                    if keep_blk and cur_lines:
                        out.writelines(cur_lines)
                        out.write("\n")
                        n_kept += 1
                    cur_lines = []
                    keep_blk = False
                    continue
                if ln.startswith("#"):
                    continue
                cur_lines.append(ln)
                if ln.startswith("s ") or ln.startswith("s\t"):
                    parts = ln.split(None, 6)
                    if len(parts) >= 6 and "." in parts[1]:
                        sp, ctg = parts[1].split(".", 1)
                        if sp == "galGal6" and ctg in GAL_MINI_CTGS:
                            keep_blk = True
            if keep_blk and cur_lines:
                out.writelines(cur_lines)
                out.write("\n")
                n_kept += 1
        proc.wait()
    else:
        n_kept = -1

    with open(dst_maf, "r", buffering=8 * 1024 * 1024) as f:
        for ln in f:
            if ln.startswith("s ") or ln.startswith("s\t"):
                parts = ln.split(None, 6)
                if len(parts) >= 6 and "." in parts[1]:
                    sp, ctg = parts[1].split(".", 1)
                    if sp != "galGal6" and sp in SPECIES:
                        sz = int(parts[3])
                        s_tot = int(parts[5])
                        aligned_bp[(sp, ctg)] += sz
                        ctg_sizes[(sp, ctg)] = s_tot

    aligned_ctgs = {sp: set() for sp in SPECIES[1:]}
    sp_abp = {sp: {} for sp in SPECIES[1:]}
    for (sp, ctg), abp in aligned_bp.items():
        s_tot = ctg_sizes[(sp, ctg)]
        sp_abp[sp][ctg] = abp
        # Keep homologous scaffolds (<=48Mb with >=2% or >=50kb aligned; >48Mb macro fusions require >=2Mb synteny)
        # AND all homologous unplaced/short contigs (<=250kb with >=45bp aligned), rejecting 200Mb chr1..4 repeat/retrogene pull-ins!
        if s_tot > 48_000_000:
            if abp >= 2_000_000:
                aligned_ctgs[sp].add(ctg)
        elif (s_tot <= 250_000 and abp >= 45) or abp >= max(50_000, int(0.02 * s_tot)):
            aligned_ctgs[sp].add(ctg)
    return aligned_ctgs, sp_abp, n_kept


def filter_cactus_maf_to_kept_ctgs(raw_maf: Path, eval_maf: Path, kept_ctgs_by_sp: dict):
    """Filter raw mini MAF s-lines to the exact contig set in MINI_FA for 100% apples-to-apples evaluation."""
    with open(raw_maf, "r", buffering=8 * 1024 * 1024) as inp, open(eval_maf, "w", buffering=8 * 1024 * 1024) as out:
        out.write("##maf version=1 scoring=Cactus_p3_mini_exact\n\n")
        cur_a = "a\n"
        s_lines = []
        for ln in inp:
            if ln == "\n":
                if len(s_lines) >= 2:
                    out.write(cur_a)
                    out.writelines(s_lines)
                    out.write("\n")
                cur_a = "a\n"
                s_lines = []
            elif ln.startswith("a"):
                cur_a = ln
            elif ln.startswith("s ") or ln.startswith("s\t"):
                parts = ln.split(None, 6)
                if len(parts) >= 6 and "." in parts[1]:
                    sp, ctg = parts[1].split(".", 1)
                    if sp in kept_ctgs_by_sp and ctg in kept_ctgs_by_sp[sp]:
                        s_lines.append(ln)
        if len(s_lines) >= 2:
            out.write(cur_a)
            out.writelines(s_lines)
            out.write("\n")


def extract_species_mini_fasta(sp: str, must_keep: set, para_pool: set, abp_map: dict):
    """Extract subset FASTA for `sp` keeping 100% intact contig sequences & coordinates."""
    src_gz = FULL_FA / f"{sp}.fa.gz"
    dst_fa = MINI_FA / f"{sp}.fa"
    if sp == "galGal6":
        keep_set = set(GAL_MINI_CTGS)
        want_extra_para = 0
        want_extra_short = 0
    else:
        keep_set = set(must_keep)
        want_extra_para = 220
        want_extra_short = 1200

    cmd = f'pigz -dc -p 4 "{src_gz}"'
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, text=True, bufsize=4 * 1024 * 1024)
    n_ctgs = 0
    tot_bp = 0
    added_para = 0
    added_short = 0
    actual_kept = set()

    with open(dst_fa, "w", buffering=4 * 1024 * 1024) as out:
        cur_h = None
        cur_nm = None
        cur_seq = []

        def flush():
            nonlocal n_ctgs, tot_bp, added_para, added_short
            if cur_nm is None:
                return
            seq_len = sum(len(s.rstrip("\r\n")) for s in cur_seq)
            take = False
            if cur_nm in keep_set:
                # Reject >48Mb off-target macrochromosomes (chr1..chr4) pulled in by a single retroposed gene unless >=2Mb syntenic fusion
                if sp == "galGal6" or seq_len <= 48_000_000 or abp_map.get(cur_nm, 0) >= 2_000_000:
                    take = True
            elif sp != "galGal6":
                hval = int(hashlib.md5(cur_nm.encode()).hexdigest()[:8], 16)
                if cur_nm in para_pool and seq_len <= 1_200_000 and added_para < want_extra_para and (hval % 7 == 0):
                    take = True
                    added_para += 1
                elif seq_len <= 95_000 and added_short < want_extra_short and (hval % 5 == 0):
                    take = True
                    added_short += 1
            if take:
                out.write(cur_h)
                out.writelines(cur_seq)
                n_ctgs += 1
                tot_bp += seq_len
                actual_kept.add(cur_nm)

        for ln in proc.stdout:
            if ln.startswith(">"):
                flush()
                cur_h = ln
                cur_nm = ln[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(ln)
        flush()
    proc.wait()
    return sp, n_ctgs, round(tot_bp / 1e6, 2), actual_kept


def ensure_p3_mini_built():
    if MINI_SEQ.exists() and MINI_BIO.exists() and MINI_CAC.exists() and (MINI_FA / "melUnd1.fa").exists():
        print("[p3-mini] Reusing existing p3-mini real biological benchmark dataset!", flush=True)
        return
    t0 = time.perf_counter()
    MINI_FA.mkdir(parents=True, exist_ok=True)
    print("[p3-mini 1/4] Scanning p3_biological_truth.bin for 11 galGal6 macro/micro chromosomes...", flush=True)
    orth_ctgs, para_ctgs, n_genes, n_cnes = parse_and_filter_biot(FULL_BIO, MINI_BIO)
    print(f"  -> {n_genes} galGal6 single-copy genes, {n_cnes} 77-way CNEs scanned", flush=True)

    print("[p3-mini 2/4] Scanning Progressive Cactus v4.0.0 mini MAF & orthologous scaffold sets...", flush=True)
    cac_ctgs, sp_abp, n_blks = extract_cactus_mini_and_ctgs(FULL_CAC, MINI_CAC_RAW)
    print(f"  -> raw Cactus mini MAF ready ({MINI_CAC_RAW.stat().st_size / 1e6:.1f} MB)", flush=True)

    print("[p3-mini 3/4] Extracting 10 species FASTAs in parallel (intact scaffolds + unplaced/paralog decoys)...", flush=True)
    tasks = []
    kept_ctgs_by_sp = {}
    tot_all_mb = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sp in SPECIES:
            mk = set() if sp == "galGal6" else (orth_ctgs[sp] | cac_ctgs[sp])
            pp = set() if sp == "galGal6" else para_ctgs[sp]
            am = {} if sp == "galGal6" else sp_abp[sp]
            tasks.append(ex.submit(extract_species_mini_fasta, sp, mk, pp, am))
        for fut in tasks:
            sp, nc, mb, kset = fut.result()
            kept_ctgs_by_sp[sp] = kset
            tot_all_mb += mb
            print(f"  - {sp:8s}: {nc:6d} contigs, {mb:7.2f} Mb", flush=True)
    print(f"  -> Total 10-species p3-mini size: {tot_all_mb:.2f} Mb ({tot_all_mb / 1000.0:.3f} Gb)", flush=True)

    print("[p3-mini 4/4] Finalizing exact-contig truth bin & Cactus eval MAF...", flush=True)
    parse_and_filter_biot(FULL_BIO, MINI_BIO, allowed_target_ctgs=kept_ctgs_by_sp)
    filter_cactus_maf_to_kept_ctgs(MINI_CAC_RAW, MINI_CAC, kept_ctgs_by_sp)

    # Copy exact Newick header from original p3 seqfile and write p3_mini.seqfile
    orig_lines = (FULL_FA / "p3_birds10.seqfile").read_text().splitlines()
    with open(MINI_SEQ, "w") as f:
        for ln in orig_lines:
            if ln.strip().startswith("("):
                f.write(ln.strip() + "\n")
                break
        for sp in SPECIES:
            f.write(f"{sp}\t{MINI_FA / (sp + '.fa')}\n")
    print(f"[p3-mini] Dataset built in {time.perf_counter() - t0:.1f}s!", flush=True)


def run_eval(tag: str, rebuild_cache: bool = False, cpu_only: bool = False, prev_identical_run=None, keep_nwa: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MINI_CACHE.mkdir(parents=True, exist_ok=True)
    if rebuild_cache:
        for p in list(MINI_CACHE.glob("*.avian2b")) + list(MINI_CACHE.glob("*.avian3b")) + list(MINI_CACHE.glob("*.avian4b")):
            p.unlink()

    idle_gpus = get_idle_gpus()
    out_prefix = OUT_DIR / tag
    maf_out = Path(str(out_prefix) + ".maf")
    avmsa_out = Path(str(out_prefix) + ".avmsa")
    nwa_out = Path(str(out_prefix) + ".nwa")
    nwg_out = Path(str(out_prefix) + ".nwg")
    stats_out = Path(str(out_prefix) + ".stats.json")
    bio_json = OUT_DIR / f"{tag}_bio.json"

    env = os.environ.copy()
    cmd = [
        "taskset", "-c", "0-71",
        str(BIN_WGA), "run",
        str(MINI_SEQ), str(out_prefix),
        "--cpu" if cpu_only else "--gpu",
        "-t", "72",
        "--cache-dir", str(MINI_CACHE),
    ]
    if not cpu_only:
        assert idle_gpus, "No idle GPUs 1..3!"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(idle_gpus)

    print(f"\n=== [p3-mini Run] {tag} ({'CPU 72C' if cpu_only else 'GPUs ' + ','.join(idle_gpus)}) ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    wga_wall = round(time.perf_counter() - t0, 3)

    st = json.load(open(stats_out))
    h_maf = hashlib.sha256()
    with open(maf_out, "rb") as f_m:
        while True:
            blk = f_m.read(4 << 20)
            if not blk:
                break
            h_maf.update(blk)
    maf_sha256 = h_maf.hexdigest()

    if prev_identical_run is not None and prev_identical_run.get("maf_sha256") == maf_sha256:
        print(f"[SHA256 VERIFIED] {tag} MAF matches prior run ({maf_sha256}); reusing bio + MAF validation!", flush=True)
        bio = prev_identical_run["bio"]
        val_json = prev_identical_run["maf_val"]
    else:
        subprocess.run([str(BIN_BIO), str(MINI_BIO), str(MINI_CAC), str(maf_out), str(bio_json)], check=True)
        val_out = subprocess.check_output(
            [sys.executable, str(ROOT / "benchmarks" / "validate_maf.py"), str(MINI_SEQ), str(maf_out), "500"],
            text=True,
        )
        val_json = json.loads(val_out)
        assert val_json.get("coordinate_or_base_mismatches", 0) == 0, f"MAF coordinate validation failed: {val_json}"
        bio = json.load(open(bio_json))

    for p in ((maf_out, avmsa_out) if keep_nwa else (maf_out, avmsa_out, nwa_out, nwg_out)):
        if p.exists():
            p.unlink()

    cac_agg = bio["Progressive_Cactus_v4_0_0_17h"]["overall_9species_aggregate"]
    neo_agg = bio["AvianWGA"]["overall_9species_aggregate"]
    neo_sp = {x["target_species"]: x for x in bio["AvianWGA"]["per_species"]}
    cac_sp = {x["target_species"]: x for x in bio["Progressive_Cactus_v4_0_0_17h"]["per_species"]}
    tm = st["timings_sec"]
    s1_t = tm.get("stage1_quotient_graph_sec", tm.get("stage1_pan_pillar_sec", tm.get("stage1_synteny_graph_sec", 0.0)))
    s23_t = tm.get(
        "stage2_pass1_ancestral_pog_sec",
        tm.get("stage2_3_locus_mst_poa_sec", tm.get("stage2b_block_align_sec", 0.0) + tm.get("stage3_block_msa_nw_sec", 0.0)),
    ) + tm.get("stage2_pass2_profile_rescue_sec", 0.0)
    print(
        f"[{tag} Summary] Core={tm['core_wga_msa_sec']:.2f}s (S1={s1_t:.2f}s, S2+3={s23_t:.2f}s, RSS={st.get('peak_rss_mb', 0.0):.1f}MB) | "
        f"Genes={neo_agg['recovered_1to1_species_gene_pairs']}/{neo_agg['total_1to1_species_gene_pairs']} "
        f"({neo_agg['strict_1to1_gene_recall_pct']:.2f}% vs Cac {cac_agg['strict_1to1_gene_recall_pct']:.2f}%), "
        f"CDS={neo_agg['strict_1to1_cds_recall_pct']:.2f}% (Cac {cac_agg['strict_1to1_cds_recall_pct']:.2f}%), "
        f"MicroCDS={neo_agg['high_gc_microchrom_cds_recall_pct']:.2f}% (Cac {cac_agg['high_gc_microchrom_cds_recall_pct']:.2f}%), "
        f"FDR={neo_agg['paralog_gene_fdr_pct']:.3f}%, "
        f"Phase={neo_agg['in_frame_codon_phase_accuracy_pct']:.2f}%, "
        f"CNE={neo_agg['vertebrate_77way_cne_syntenic_recall_pct']:.2f}% (Cac {cac_agg['vertebrate_77way_cne_syntenic_recall_pct']:.2f}%)\n"
        f"  -> Key Draft Targets: melGal5 CDS={neo_sp['melGal5']['strict_1to1_cds_recall_pct']:.2f}% "
        f"(Genes {neo_sp['melGal5']['strict_1to1_genes_recovered']} vs Cac {cac_sp['melGal5']['strict_1to1_genes_recovered']}), "
        f"taeGut2 CDS={neo_sp['taeGut2']['strict_1to1_cds_recall_pct']:.2f}% "
        f"(Genes {neo_sp['taeGut2']['strict_1to1_genes_recovered']} vs Cac {cac_sp['taeGut2']['strict_1to1_genes_recovered']})",
        flush=True,
    )
    return {"wga_wall_sec": wga_wall, "maf_sha256": maf_sha256, "wga_stats": st, "bio": bio, "maf_val": val_json}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline_v21_sota")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--both", action="store_true", help="Run both GPU and CPU")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--keep-nwa", action="store_true")
    args = ap.parse_args()

    ensure_p3_mini_built()
    out = {}
    if args.both:
        out["gpu"] = run_eval(f"{args.tag}_gpu", rebuild_cache=args.rebuild_cache, cpu_only=False)
        out["cpu"] = run_eval(f"{args.tag}_cpu", rebuild_cache=False, cpu_only=True, prev_identical_run=out["gpu"])
        print(f"\n[SHA256 Check] GPU MAF={out['gpu']['maf_sha256']}\n[SHA256 Check] CPU MAF={out['cpu']['maf_sha256']}", flush=True)
        assert out["gpu"]["maf_sha256"] == out["cpu"]["maf_sha256"], "GPU vs CPU MAF SHA256 MISMATCH!"
        print("[VERIFIED] 100% Bit-for-Bit Identical MAF between Multi-GPU and 72C AVX-512 CPU!", flush=True)
    else:
        out["run"] = run_eval(args.tag, rebuild_cache=args.rebuild_cache, cpu_only=args.cpu_only, keep_nwa=args.keep_nwa)

    summary_path = OUT_DIR / f"{args.tag}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
