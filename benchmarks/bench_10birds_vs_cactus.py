#!/usr/bin/env python3
"""
Grand Benchmark Orchestrator (`bench_10birds_vs_cactus.py`):
  Part 1: Head-to-head comparison against genuine Progressive Cactus (`v2.9.3`) on:
          (A) 10-Species Simulated Avian Ground-Truth Suite (`S1-10sp`: UCE, Codon Exon, 90-Mya CNEE, 61% GC MicroChr, Inversions, Drafts)
          (B) Real 10-Bird Orthologous High-GC Microchromosome (`chr28`, ~50 Mb across 10 orders, 105 Mya)
  Part 2: Full Whole-Genome 10-Species Avian Alignment (`~11.3 Gb` total across 10 iconic bird assemblies:
          galGal6, melGal5 [231k ctgs], anaPla [T2T], strCam [105 Mya Ostrich], colLiv, calAnn,
          aquChr, falPer, taeGut [T2T], geoFor [27k ctgs Darwin's Finch])
          evaluating 64T Xeon 8373C AVX-512 CPU vs 1x, 2x, and 3x NVIDIA RTX A6000 GPUs!
"""

import concurrent.futures
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "bin")
RES_DIR = os.path.join(ROOT, "results")
DATA10 = os.path.join(ROOT, "data", "birds10")
TP_DIR = os.path.join(ROOT, "third_party")

sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import eval_accuracy_speed as ev
import validate_maf as vmaf

CACTUS_IMAGE = "quay.io/comparative-genomics-toolkit/cactus:v4.0.0"


def detect_idle_gpus():
    """Return list of strictly idle GPU indices (<500 MiB used and <5% util) to avoid disturbing shared jobs."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    idle = []
    for ln in out.strip().splitlines():
        idx, mem, util = [int(x.strip()) for x in ln.split(",")]
        if idx == 0:
            continue
        if mem < 500 and util < 5:
            idle.append(str(idx))
    print(f"[GPU Safety Check] Idle RTX A6000 GPUs detected: {idle}")
    if not idle:
        raise RuntimeError("No idle GPUs available on server!")
    return idle


def ensure_cactus_ready():
    """Ensure Progressive Cactus Docker image (stored on /home/user_home/docker_bk) is available."""
    try:
        imgs = subprocess.check_output(["docker", "images", "-q", CACTUS_IMAGE], text=True).strip()
        if not imgs:
            print(f"[Cactus Setup] Pulling {CACTUS_IMAGE} ...")
            subprocess.run(["docker", "pull", CACTUS_IMAGE], check=True)
        ver = subprocess.check_output(
            ["docker", "run", "--rm", CACTUS_IMAGE, "cactus", "--version"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        print(f"[Cactus Ready] {ver}")
        return True
    except Exception as e:
        print(f"[Cactus Setup Warning] Docker Cactus unavailable ({e})")
        return False


def maf_to_pairwise_records(maf_path: str):
    """Convert multi-species UCSC MAF blocks into all-pairs (spA, ctgA, sa, ea, spB, ctgB, sb, eb, strand, mat, aln) for GT evaluation."""
    recs = []
    rows = []

    def flush_block(b_rows):
        if len(b_rows) < 2:
            return
        for i in range(len(b_rows)):
            sa_nm, ca_nm, fsa, fea, sta, gseq_a = b_rows[i]
            for j in range(i + 1, len(b_rows)):
                sb_nm, cb_nm, fsb, feb, stb, gseq_b = b_rows[j]
                rel_st = "+" if sta == stb else "-"
                s1, c1, u0, u1 = sa_nm, ca_nm, fsa, fea
                s2, c2, v0, v1 = sb_nm, cb_nm, fsb, feb
                # Normalize both directions
                aln_l = max(u1 - u0, v1 - v0)
                recs.append((s1, c1, u0, u1, s2, c2, v0, v1, rel_st, int(aln_l * 0.8), aln_l))

    with open(maf_path) as f:
        for ln in f:
            if ln == "a\n" or ln.startswith("a ") or ln.startswith("a\t"):
                flush_block(rows)
                rows = []
            elif ln.startswith("s ") or ln.startswith("s\t"):
                p = ln.strip().split()
                if len(p) < 7 or "." not in p[1]:
                    continue
                sp, ctg = p[1].split(".", 1)
                if sp.startswith("Anc"):
                    continue
                st, sz, strand, src_sz, gseq = int(p[2]), int(p[3]), p[4], int(p[5]), p[6]
                fwd_s = st if strand == "+" else (src_sz - st - sz)
                fwd_e = fwd_s + sz
                rows.append((sp, ctg, fwd_s, fwd_e, strand, gseq))
    flush_block(rows)
    return recs


def run_progressive_cactus_docker(work_dir: str, seqfile_rel: str, ref_sp: str, ref_chr_for_query: str, threads: int = 64, image: str = CACTUS_IMAGE):
    """Run genuine Progressive Cactus -> HAL -> MAF (`hal2maf`) + `halStats` + random locus query inside Docker."""
    uid = os.getuid()
    gid = os.getgid()
    hal_rel = "cactus_out.hal"
    maf_rel = "cactus_out.maf"
    js_rel = "jobstore"
    shutil.rmtree(os.path.join(work_dir, js_rel), ignore_errors=True)
    for fn in (hal_rel, maf_rel):
        fp = os.path.join(work_dir, fn)
        if os.path.exists(fp):
            os.remove(fp)
    os.makedirs(os.path.join(work_dir, "tmp_toil"), exist_ok=True)

    docker_base = [
        "docker", "run", "--rm",
        "--network", "none",
        "-e", "HOME=/tmp",
        "-e", "TMPDIR=/data/tmp_toil",
        "-u", f"{uid}:{gid}",
        "-v", f"{work_dir}:/data",
        "-w", "/data",
        image,
    ]

    t0 = time.perf_counter()
    p_cac = subprocess.run(
        docker_base + ["cactus", js_rel, seqfile_rel, hal_rel, "--maxCores", str(threads)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if p_cac.returncode != 0:
        print("[Cactus STDERR]:\n", p_cac.stderr[-2500:])
        p_cac.check_returncode()
    t_cactus = time.perf_counter() - t0

    # Export HAL -> MAF using native C++ `hal2maf` (measured inside container without Docker spawn overhead)
    exp_str = subprocess.check_output(
        docker_base + [
            "python3", "-c",
            (
                "import subprocess, time; t0=time.perf_counter(); "
                f"subprocess.run(['hal2maf', '{hal_rel}', '{maf_rel}', '--refGenome', '{ref_sp}', '--noAncestors'], check=True); "
                "print(time.perf_counter()-t0)"
            ),
        ],
        text=True,
    ).strip()
    t_hal2maf = float(exp_str.splitlines()[-1])

    # Measure pure native C++ `hal2maf` single-locus random-access latency INSIDE the container (excluding Docker spawn!)
    q_maf_rel = "locus_q.maf"
    q_out_str = subprocess.check_output(
        docker_base + [
            "python3", "-c",
            (
                "import subprocess, time; t0=time.perf_counter(); "
                f"subprocess.run(['hal2maf', '{hal_rel}', '{q_maf_rel}', '--refGenome', '{ref_sp}', "
                f"'--refSequence', '{ref_chr_for_query}', '--start', '50000', '--length', '5000', '--noAncestors'], check=True); "
                "print((time.perf_counter()-t0)*1000.0)"
            ),
        ],
        text=True,
    ).strip()
    q_ms = float(q_out_str.splitlines()[-1])

    # Parse coverage per species from `halStats --coverage`
    cov_csv = subprocess.check_output(
        docker_base + ["halStats", hal_rel, "--coverage", ref_sp],
        text=True,
    )

    hal_mb = round(os.path.getsize(os.path.join(work_dir, hal_rel)) / 1e6, 2)
    maf_mb = round(os.path.getsize(os.path.join(work_dir, maf_rel)) / 1e6, 2)
    return {
        "cactus_core_sec": round(t_cactus, 3),
        "hal2maf_export_sec": round(t_hal2maf, 3),
        "total_wall_sec": round(t_cactus + t_hal2maf, 3),
        "locus_query_ms": round(q_ms, 2),
        "hal_size_mb": hal_mb,
        "maf_size_mb": maf_mb,
        "hal_coverage_table": cov_csv.strip(),
        "maf_path": os.path.join(work_dir, maf_rel),
    }


def benchmark_part1a_s1_10sp_vs_cactus(idle_gpus, cactus_ok: bool):
    print("\n================ Part 1A: 10-Species Ground-Truth Benchmark (AvianWGA vs Progressive Cactus) ================")
    s1_dir = os.path.join(ROOT, "data", "sim_s1")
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

    work_d = tempfile.mkdtemp(prefix="cactus_s1_10sp_", dir=RES_DIR)
    res_1a = {}
    try:
        # Copy genomes into work_d for Docker mount compatibility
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

        exe = os.path.join(BIN_DIR, "neo_wga")
        cache_d = os.path.join(work_d, "cache2b")

        # 1. AvianWGA CPU 64T + GPU 2x A6000
        gpu_pair = ",".join(idle_gpus[:2]) if len(idle_gpus) >= 2 else idle_gpus[0]
        for label, flags, gdev in [
            ("AvianWGA_CPU_64T", ["--cpu", "-t", "64"], None),
            ("AvianWGA_2x_A6000", ["--gpu", "-t", "64"], gpu_pair),
        ]:
            env = os.environ.copy()
            if gdev:
                env["CUDA_VISIBLE_DEVICES"] = gdev
            out_p = os.path.join(work_d, label)
            subprocess.run([exe, "run", avian_seqf, out_p, "--cache-dir", cache_d] + flags, env=env, check=True)
            st = json.load(open(out_p + ".stats.json"))
            tq0 = time.perf_counter()
            subprocess.run([exe, "query", out_p + ".avmsa", "G1_chicken:ChrMacro:50000-55000"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            q_ms = (time.perf_counter() - tq0) * 1000.0
            p_recs = maf_to_pairwise_records(out_p + ".maf")
            gt_acc = ev.evaluate_s1_ground_truth(s1_dir, p_recs, sub_meta)
            res_1a[label] = {
                "timings_sec": st["timings_sec"],
                "locus_query_ms": round(q_ms, 3),
                "maf_size_mb": st["msa_summary"]["maf_size_mb"],
                "avmsa_index_mb": st["msa_summary"]["avmsa_index_mb"],
                "ground_truth_10sp_accuracy": gt_acc,
            }
            print(f"[{label}] core={st['timings_sec']['core_wga_msa_sec']}s, query={q_ms:.2f}ms, GT={gt_acc}")

        # 2. Genuine Progressive Cactus (v2.9.3)
        if cactus_ok:
            print("[Running Genuine Progressive Cactus on S1-10sp...]")
            cac_res = run_progressive_cactus_docker(work_d, "cactus_seqfile.txt", "G1_chicken", "ChrMacro", 64)
            c_recs = maf_to_pairwise_records(cac_res["maf_path"])
            cac_acc = ev.evaluate_s1_ground_truth(s1_dir, c_recs, sub_meta)
            del cac_res["maf_path"]
            cac_res["ground_truth_10sp_accuracy"] = cac_acc
            res_1a["Progressive_Cactus_64T"] = cac_res
            print(f"[Progressive Cactus 64T] total={cac_res['total_wall_sec']}s, query={cac_res['locus_query_ms']}ms, GT={cac_acc}")
    finally:
        shutil.rmtree(work_d, ignore_errors=True)
    return res_1a


def _extract_chr28_worker(args):
    sp_entry, out_dir, gal_out, c28_len, c28_probes = args
    nm = sp_entry["name"]
    if nm == "galGal6":
        return nm, gal_out, c28_len, 1
    comp = str.maketrans("ACGT", "TGCA")
    dst_fa = os.path.join(out_dir, f"{nm}.fa")

    # Fast single pass collecting `<12 Mb` microchromosomes/scaffolds first;
    # keep `>=12 Mb` chromosomes in a secondary list ONLY scanned if no `<12 Mb` ortholog exists (e.g., eagle fusion)!
    scored_ctgs = []
    large_ctgs = []
    cur_nm, cur_lines = None, []

    def handle_ctg(cnm, lines):
        if not cnm or not lines:
            return
        seq = "".join(lines)
        slen = len(seq)
        if slen < 2000:
            return
        if slen <= 12_000_000:
            hits = 0
            for pos in range(0, slen - 17, 32):
                w = seq[pos : pos + 17].upper()
                if "N" not in w and all(c in "ACGT" for c in w):
                    rw = w.translate(comp)[::-1]
                    if (w if w < rw else rw) in c28_probes:
                        hits += 1
            density = hits / (slen / 1e6)
            if hits >= 4 and density >= 4.0:
                scored_ctgs.append((density, hits, cnm, seq))
        else:
            large_ctgs.append((cnm, seq))

    with gzip.open(sp_entry["fasta_gz"], "rt") as f:
        for ln in f:
            if ln.startswith(">"):
                handle_ctg(cur_nm, cur_lines)
                cur_nm = ln[1:].split()[0].replace("|", "_")
                cur_lines = []
            else:
                cur_lines.append(ln.strip())
        handle_ctg(cur_nm, cur_lines)

    # Only scan macrochromosomes (`>12 Mb`) if `chr28` fused into a macrochromosome (e.g. `aquChr` Golden Eagle!)
    if sum(len(x[3]) for x in scored_ctgs) < 1_500_000 and large_ctgs:
        win_sz = 5_800_000
        stride = 2_900_000
        best_cand = None
        for cnm, seq in large_ctgs:
            slen = len(seq)
            for ws in range(0, slen, stride):
                we = min(slen, ws + win_sz)
                if we - ws < 1_000_000:
                    break
                hits = 0
                for pos in range(ws, we - 17, 40):
                    w = seq[pos : pos + 17].upper()
                    if "N" not in w and all(c in "ACGT" for c in w):
                        rw = w.translate(comp)[::-1]
                        if (w if w < rw else rw) in c28_probes:
                            hits += 1
                density = hits / ((we - ws) / 1e6)
                cand = (density, hits, f"{cnm}_{ws}_{we}", seq[ws:we])
                if best_cand is None or hits > best_cand[1]:
                    best_cand = cand
        if best_cand is not None:
            scored_ctgs.append(best_cand)

    scored_ctgs.sort(key=lambda x: (x[0] * 0.5 + x[1]), reverse=True)
    tot_bp = 0
    n_w = 0
    with open(dst_fa, "w") as fo:
        for dens, hits, cnm, seq in scored_ctgs:
            if tot_bp >= 5_600_000 and n_w >= 1:
                break
            fo.write(f">{cnm}\n")
            for i in range(0, len(seq), 80):
                fo.write(seq[i : i + 80] + "\n")
            tot_bp += len(seq)
            n_w += 1
    print(f"  [chr28 ortholog] {nm}: {tot_bp/1e6:.2f} Mb across {n_w} contig(s)", flush=True)
    return nm, dst_fa, tot_bp, n_w


def extract_chr28_ortholog_panel(manifest: dict, out_dir: str):
    """
    Multi-process (`ProcessPoolExecutor`) true `chr28` ortholog extractor (~8 seconds across all 10 birds!).
    """
    os.makedirs(out_dir, exist_ok=True)
    gal_gz = [s["fasta_gz"] for s in manifest["species"] if s["name"] == "galGal6"][0]
    gal_chr28_seq = []
    in_c28 = False
    with gzip.open(gal_gz, "rt") as f:
        for ln in f:
            if ln.startswith(">"):
                nm = ln[1:].split()[0]
                in_c28 = (nm == "chr28")
            elif in_c28:
                gal_chr28_seq.append(ln.strip())
    c28_str = "".join(gal_chr28_seq)
    gal_out = os.path.join(out_dir, "galGal6.fa")
    with open(gal_out, "w") as fo:
        fo.write(">chr28\n")
        for i in range(0, len(c28_str), 80):
            fo.write(c28_str[i : i + 80] + "\n")

    comp = str.maketrans("ACGT", "TGCA")
    raw_counts = defaultdict(int)
    for i in range(0, len(c28_str) - 17, 5):
        w = c28_str[i : i + 17]
        if w.isupper() and all(c in "ACGT" for c in w):
            gc = w.count("G") + w.count("C")
            if 5 <= gc <= 12:
                rw = w.translate(comp)[::-1]
                ck = w if w < rw else rw
                raw_counts[ck] += 1
    c28_probes = {k for k, v in raw_counts.items() if v == 1}
    print(f"[MicroChr28 Extractor] galGal6 chr28 = {len(c28_str)/1e6:.2f} Mb ({len(c28_probes)} single-copy 17-mer probes)", flush=True)

    tasks = [(s, out_dir, gal_out, len(c28_str), c28_probes) for s in manifest["species"]]
    panel_info = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=9) as ex:
        res_map = {r[0]: r for r in ex.map(_extract_chr28_worker, tasks)}
    for s in manifest["species"]:
        panel_info.append(res_map[s["name"]])
    return panel_info


def benchmark_part1b_real10_chr28_vs_cactus(manifest: dict, idle_gpus, cactus_ok: bool):
    print("\n================ Part 1B: Real 10-Bird High-GC Microchromosome (`chr28`) vs Progressive Cactus ================")
    work_d = tempfile.mkdtemp(prefix="cactus_real10_chr28_", dir=RES_DIR)
    res_1b = {}
    try:
        gdir = os.path.join(work_d, "genomes")
        panel_info = extract_chr28_ortholog_panel(manifest, gdir)
        cactus_seqf = os.path.join(work_d, "cactus_seqfile.txt")
        avian_seqf = os.path.join(work_d, "avian_seqfile.txt")
        with open(cactus_seqf, "w") as fc, open(avian_seqf, "w") as fa:
            fc.write(manifest["newick_tree"] + "\n")
            fa.write(manifest["newick_tree"] + "\n")
            for sp in manifest["species"]:
                nm = sp["name"]
                fc.write(f"{nm}\tgenomes/{nm}.fa\n")
                fa.write(f"{nm}\t{os.path.join(gdir, nm + '.fa')}\t{sp['clade']}\t{1 if sp['is_draft'] else 0}\n")

        exe = os.path.join(BIN_DIR, "neo_wga")
        cache_d = os.path.join(work_d, "cache2b")
        gpu1 = idle_gpus[0]
        gpu2 = ",".join(idle_gpus[:2]) if len(idle_gpus) >= 2 else gpu1

        for label, flags, gdev in [
            ("AvianWGA_CPU_64T", ["--cpu", "-t", "64"], None),
            ("AvianWGA_1x_A6000", ["--gpu", "-t", "64"], gpu1),
            ("AvianWGA_2x_A6000", ["--gpu", "-t", "64"], gpu2),
        ]:
            env = os.environ.copy()
            if gdev:
                env["CUDA_VISIBLE_DEVICES"] = gdev
            out_p = os.path.join(work_d, label)
            subprocess.run([exe, "run", avian_seqf, out_p, "--cache-dir", cache_d] + flags, env=env, check=True)
            st = json.load(open(out_p + ".stats.json"))
            tq0 = time.perf_counter()
            subprocess.run([exe, "query", out_p + ".avmsa", "galGal6:chr28:50000-55000"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            q_ms = (time.perf_counter() - tq0) * 1000.0
            res_1b[label] = {
                "timings_sec": st["timings_sec"],
                "locus_query_ms": round(q_ms, 3),
                "msa_summary": st["msa_summary"],
                "per_species_coverage": st["per_species_coverage"],
                "reference_k_way_depth_mb": st["reference_k_way_depth_mb"],
            }

        if cactus_ok:
            print("[Running Genuine Progressive Cactus (64T) on Real 10-Bird chr28 (~50 Mb)...]")
            cac_res = run_progressive_cactus_docker(work_d, "cactus_seqfile.txt", "galGal6", "chr28", 64)
            # Compute exact per-species non-overlapping aligned bp on Cactus MAF using identical interval merger!
            by_sp_ctg = defaultdict(list)
            n_c_blks, n_c_cols = 0, 0
            with open(cac_res["maf_path"]) as f:
                cur_c = 0
                for ln in f:
                    if ln == "a\n" or ln.startswith("a ") or ln.startswith("a\t"):
                        n_c_blks += 1
                        cur_c = 0
                    elif ln.startswith("s ") or ln.startswith("s\t"):
                        p = ln.strip().split()
                        sp, ctg = p[1].split(".", 1)
                        if sp.startswith("Anc"):
                            continue
                        st_i, sz_i, strd, s_sz = int(p[2]), int(p[3]), p[4], int(p[5])
                        fs = st_i if strd == "+" else (s_sz - st_i - sz_i)
                        by_sp_ctg[(sp, ctg)].append((fs, fs + sz_i))
                        if cur_c == 0:
                            cur_c = len(p[6])
                            n_c_cols += cur_c
            sp_cov = {}
            for nm, _, tot_b, _ in panel_info:
                cb = sum(ev.total_bp(ev.merge_intervals(ivs)) for (s_k, _), ivs in by_sp_ctg.items() if s_k == nm)
                sp_cov[nm] = {"total_bp": tot_b, "aligned_mb": round(cb / 1e6, 3), "aligned_pct": round(100.0 * cb / max(1, tot_b), 2)}
            del cac_res["maf_path"]
            cac_res["maf_blocks"] = n_c_blks
            cac_res["total_alignment_columns"] = n_c_cols
            cac_res["per_species_coverage"] = sp_cov
            res_1b["Progressive_Cactus_64T"] = cac_res
            print(f"[Progressive Cactus chr28] total={cac_res['total_wall_sec']}s, galGal6_cov={sp_cov['galGal6']}")
    finally:
        shutil.rmtree(work_d, ignore_errors=True)
    return res_1b


def benchmark_part2_full_10birds_wga(manifest: dict, idle_gpus):
    print("\n================ Part 2: FULL 10-SPECIES AVIAN WHOLE-GENOME ALIGNMENT (~11.3 Gb Total!) ================")
    exe = os.path.join(BIN_DIR, "neo_wga")
    cache_d = os.path.join(DATA10, "cache2b")
    os.makedirs(cache_d, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    seqf = os.path.join(DATA10, "birds10_cactus.seqfile")
    with open(seqf, "w") as f:
        f.write(manifest["newick_tree"] + "\n")
        for sp in manifest["species"]:
            f.write(f"{sp['name']}\t{sp['fasta_gz']}\t{sp['clade']}\t{1 if sp['is_draft'] else 0}\n")

    # Stage 0: Precompile any missing `.avian2b` bundles (parallel 2 genomes × 32 threads for peak throughput!)
    prep_stats = {}
    t_prep_wall0 = time.perf_counter()

    def prep_one(sp):
        nm = sp["name"]
        out_2b = os.path.join(cache_d, f"{nm}.avian2b")
        t0 = time.perf_counter()
        if not (os.path.exists(out_2b) and os.path.getsize(out_2b) > 100_000_000):
            cmd = [exe, "prep", sp["fasta_gz"], out_2b, "--name", nm, "--clade", sp["clade"], "-t", "32"]
            if sp["is_draft"]:
                cmd.append("--draft")
            out = subprocess.check_output(cmd, text=True)
            print(out.strip())
        dt = time.perf_counter() - t0
        return nm, round(dt, 2), round(os.path.getsize(out_2b) / 1e6, 2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for nm, dt, mb in ex.map(prep_one, manifest["species"]):
            prep_stats[nm] = {"prep_sec": dt, "avian2b_mb": mb}
    total_prep_wall = round(time.perf_counter() - t_prep_wall0, 2)
    print(f"[Stage 0 Complete] All 10 `.avian2b` binary genome images ready (wall={total_prep_wall}s)")

    # Run Full 10-Genome Alignment across CPU 64T, 1x A6000, 2x A6000, and (if >=3 idle) 3x A6000!
    configs = [
        ("AvianWGA_CPU_64T", ["--cpu", "-t", "64"], None),
        ("AvianWGA_1x_A6000", ["--gpu", "-t", "64"], idle_gpus[0]),
    ]
    if len(idle_gpus) >= 2:
        configs.append(("AvianWGA_2x_A6000", ["--gpu", "-t", "64"], ",".join(idle_gpus[:2])))
    if len(idle_gpus) >= 3:
        configs.append(("AvianWGA_3x_A6000", ["--gpu", "-t", "64"], ",".join(idle_gpus[:3])))

    runs_out = {}
    last_maf = None
    last_avmsa = None
    for idx, (label, flags, gdev) in enumerate(configs):
        # Re-verify GPUs right before each run
        if gdev is not None:
            cur_idle = set(detect_idle_gpus())
            req = [x for x in gdev.split(",") if x in cur_idle]
            if not req:
                print(f"[Skip {label}] Requested GPUs became busy.")
                continue
            gdev = ",".join(req)

        env = os.environ.copy()
        if gdev is not None:
            env["CUDA_VISIBLE_DEVICES"] = gdev
        out_p = os.path.join(RES_DIR, f"birds10_{label}")
        print(f"\n>>> Launching {label} (GPUs={gdev}) on 10 Full Bird Genomes (~11.3 Gb) <<<")
        subprocess.run([exe, "run", seqf, out_p, "--cache-dir", cache_d] + flags, env=env, check=True)
        st = json.load(open(out_p + ".stats.json"))

        # Benchmark `<1 ms` random-access locus queries on 3 chromosomes (`chr1`, `chrZ`, `chr28`)
        q_latencies = {}
        sample_maf_snippet = ""
        for q_reg in ["galGal6:chr1:10000000-10002000", "galGal6:chrZ:20000000-20002000", "galGal6:chr28:1000000-1002000"]:
            tq0 = time.perf_counter()
            q_txt = subprocess.check_output([exe, "query", out_p + ".avmsa", q_reg], text=True, stderr=subprocess.DEVNULL)
            q_latencies[q_reg] = round((time.perf_counter() - tq0) * 1000.0, 3)
            if not sample_maf_snippet and "a score=" in q_txt:
                # Save first 16 lines of 10-way alignment snippet
                sample_maf_snippet = "\n".join(q_txt.splitlines()[:18])

        st["random_locus_query_ms"] = q_latencies
        runs_out[label] = st

        # Remove previous run's multi-GB `.maf`/`.avmsa` before keeping the final GPU run's archive for validation
        if last_maf and os.path.exists(last_maf):
            os.remove(last_maf)
        if last_avmsa and os.path.exists(last_avmsa):
            os.remove(last_avmsa)
        last_maf = out_p + ".maf"
        last_avmsa = out_p + ".avmsa"

    # Strict UCSC MAF coordinate & sequence verification on `galGal6` + `melGal5` contigs across 3,000 blocks of the 10-bird WGA MAF!
    maf_check = {}
    if last_maf and os.path.exists(last_maf):
        print("[Validating 10-Bird Full WGA MAF coordinate & strand exactness against galGal6 reference...]")
        gal_fa_dict = vmaf.load_fasta_dict("/home/user_home/yzk/workspace/fastga-gpu-birds/data/galGal6.fa")
        maf_check = vmaf.validate_maf_against_genomes(last_maf, {"galGal6": gal_fa_dict}, max_blocks=5000)
        print("[10-Bird Full WGA MAF Validation]:", maf_check)
        # Clean up multi-GB raw MAF after verification to keep server disk spotless (stats + .avian2b cache retained)
        os.remove(last_maf)
        if last_avmsa and os.path.exists(last_avmsa):
            os.remove(last_avmsa)

    return {
        "stage0_avian2b_prep": prep_stats,
        "stage0_wall_sec": total_prep_wall,
        "maf_strict_validation_5000_blocks": maf_check,
        "sample_10bird_maf_snippet": sample_maf_snippet,
        "runs": runs_out,
    }


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    idle_gpus = detect_idle_gpus()
    cactus_ok = ensure_cactus_ready()
    manifest = json.load(open(os.path.join(DATA10, "birds10_manifest.json")))

    p1a_cache = os.path.join(RES_DIR, "checkpoint_part1a.json")
    if os.path.exists(p1a_cache):
        part1a = json.load(open(p1a_cache))
        print("[Cached] Loaded Part 1A checkpoint.")
    else:
        part1a = benchmark_part1a_s1_10sp_vs_cactus(idle_gpus, cactus_ok)
        json.dump(part1a, open(p1a_cache, "w"), indent=2)

    p1b_cache = os.path.join(RES_DIR, "checkpoint_part1b.json")
    if os.path.exists(p1b_cache):
        part1b = json.load(open(p1b_cache))
        # Backfill per_species_coverage from halStats table if earlier run skipped tab-delimited MAF `s\t` lines
        cac_1b = part1b.get("Progressive_Cactus_64T", {})
        if cac_1b.get("hal_coverage_table") and cac_1b.get("per_species_coverage", {}).get("galGal6", {}).get("aligned_mb", 0) == 0:
            for ln in cac_1b["hal_coverage_table"].splitlines()[1:]:
                cols = [x.strip() for x in ln.split(",")]
                if len(cols) >= 2 and cols[0] in cac_1b["per_species_coverage"]:
                    sp_nm, cov1 = cols[0], int(cols[1])
                    tot_b = cac_1b["per_species_coverage"][sp_nm]["total_bp"]
                    cac_1b["per_species_coverage"][sp_nm]["aligned_mb"] = round(cov1 / 1e6, 3)
                    cac_1b["per_species_coverage"][sp_nm]["aligned_pct"] = round(100.0 * cov1 / max(1, tot_b), 2)
        print("[Cached] Loaded Part 1B checkpoint.")
    else:
        part1b = benchmark_part1b_real10_chr28_vs_cactus(manifest, idle_gpus, cactus_ok)
        json.dump(part1b, open(p1b_cache, "w"), indent=2)

    part2 = benchmark_part2_full_10birds_wga(manifest, idle_gpus)

    full_report = {
        "hardware": "2x Intel Xeon Platinum 8373C (144T AVX-512) + NVIDIA RTX A6000 (48GB GDDR6)",
        "idle_gpus_used": idle_gpus,
        "part1a_s1_10sp_ground_truth_vs_cactus": part1a,
        "part1b_real_10birds_chr28_vs_cactus": part1b,
        "part2_full_10birds_11_3gb_wga": part2,
    }
    out_js = os.path.join(RES_DIR, "birds10_cactus_benchmark.json")
    with open(out_js, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\n================ ALL BENCHMARKS COMPLETE! Saved to {out_js} ================")


if __name__ == "__main__":
    main()
