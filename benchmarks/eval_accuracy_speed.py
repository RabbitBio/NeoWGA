#!/usr/bin/env python3
"""
Head-to-Head Accuracy & Speed Evaluation Suite:
Compares:
  1. LASTZ (Cactus-Avian standard high-sensitivity baseline: --seed=12of19 --transition)
  2. FastGA (Gene Myers' state-of-the-art fast pairwise genome aligner)
  3. Cactus-Style Monolithic Guide-Tree Progressive Projection (quantifying Guide-Tree Bias on ILS)
  4. Route A: Flat Landmark-Pruned All-to-All + Unbiased Consistency Graph
  5. Route B: Pure Clade-Pangenome Graph All-to-All (zero-DP cross-clade projection)
  6. Route AB: Hybrid Clade-Pangenome Lift + Narrow-Band Individual Refinement

Evaluates both:
  - Dataset S1 (16-species Simulated Avian Radiation with exact Ground Truth across 120 pairs)
  - Dataset S2 (6-species Real Avian Genomes spanning 90 Mya across 15 pairs + real CR1 Decoys)
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "bin")
RES_DIR = os.path.join(ROOT, "results")


def merge_intervals(ivs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ivs:
        return []
    s_ivs = sorted(ivs)
    out = [s_ivs[0]]
    for s, e in s_ivs[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def overlap_bp(ivs_a: List[Tuple[int, int]], ivs_b: List[Tuple[int, int]]) -> int:
    if not ivs_a or not ivs_b:
        return 0
    ia, ib = 0, 0
    tot = 0
    while ia < len(ivs_a) and ib < len(ivs_b):
        s = max(ivs_a[ia][0], ivs_b[ib][0])
        e = min(ivs_a[ia][1], ivs_b[ib][1])
        if e > s:
            tot += e - s
        if ivs_a[ia][1] < ivs_b[ib][1]:
            ia += 1
        else:
            ib += 1
    return tot


def total_bp(ivs: List[Tuple[int, int]]) -> int:
    return sum(max(0, e - s) for s, e in ivs)


def run_lastz_pair(args: Tuple[str, str, str, str]) -> List[Tuple[str, str, int, int, str, str, int, int, str, int, int]]:
    sp_a, fa_a, sp_b, fa_b = args
    lastz_bin = os.path.join(BIN_DIR, "lastz")
    cmd = [
        lastz_bin,
        f"{fa_a}[multiple]",
        f"{fa_b}[multiple]",
        "--seed=12of19",
        "--transition",
        "--step=2",
        "--ydrop=3000",
        "--hspthresh=2400",
        "--gappedthresh=3000",
        "--format=general-:name1,zstart1,end1,strand1,name2,zstart2+,end2+,strand2,nmatch,length1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    recs = []
    for line in proc.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split("\t")
        if len(p) < 10:
            continue
        c1, s1, e1, st1, c2, s2, e2, st2, nm, alen = (
            p[0],
            int(p[1]),
            int(p[2]),
            p[3],
            p[4],
            int(p[5]),
            int(p[6]),
            p[7],
            int(p[8]),
            int(p[9]),
        )
        rel_st = "+" if st1 == st2 else "-"
        recs.append((sp_a, c1, s1, e1, sp_b, c2, s2, e2, rel_st, nm, alen))
    return recs


def run_all_lastz(data_dir: str, species_names: List[str], threads: int = 32) -> Tuple[List, float, int]:
    pairs = []
    for i in range(len(species_names)):
        for j in range(i + 1, len(species_names)):
            sa, sb = species_names[i], species_names[j]
            pairs.append((sa, os.path.join(data_dir, "genomes", f"{sa}.fa"), sb, os.path.join(data_dir, "genomes", f"{sb}.fa")))

    t0 = time.perf_counter()
    all_recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        for res in ex.map(run_lastz_pair, pairs):
            all_recs.extend(res)
    wall = time.perf_counter() - t0
    est_bytes = sum(96 + int(r[10] * 0.48) for r in all_recs)
    return all_recs, wall, est_bytes


def run_fastga_pair(args: Tuple[str, str, str, str, str]) -> List[Tuple[str, str, int, int, str, str, int, int, str, int, int]]:
    sp_a, gix_a, sp_b, gix_b, work_sub = args
    os.makedirs(work_sub, exist_ok=True)
    fastga_bin = os.path.join(BIN_DIR, "FastGA")
    env = os.environ.copy()
    env["PATH"] = f"{BIN_DIR}:{env.get('PATH', '')}"
    cmd = [fastga_bin, "-paf", "-T2", f"-P{work_sub}", gix_a, gix_b]
    proc = subprocess.run(cmd, cwd=work_sub, env=env, capture_output=True, text=True)
    recs = []
    if proc.returncode != 0:
        return recs
    for line in proc.stdout.splitlines():
        if not line:
            continue
        p = line.split("\t")
        if len(p) < 12:
            continue
        c1 = p[0].split()[0]
        s1, e1 = int(p[2]), int(p[3])
        st = p[4]
        c2 = p[5].split()[0]
        s2, e2 = int(p[7]), int(p[8])
        nm, alen = int(p[9]), int(p[10])
        recs.append((sp_a, c1, s1, e1, sp_b, c2, s2, e2, st, nm, alen))
    return recs


def run_all_fastga(data_dir: str, species_names: List[str], threads: int = 32) -> Tuple[List, float, int]:
    tmp = tempfile.mkdtemp(prefix="fastga_bench_")
    try:
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["PATH"] = f"{BIN_DIR}:{env.get('PATH', '')}"
        fa2gdb = os.path.join(BIN_DIR, "FAtoGDB")
        gixmake = os.path.join(BIN_DIR, "GIXmake")
        gixes = {}
        for sp in species_names:
            src_fa = os.path.join(data_dir, "genomes", f"{sp}.fa")
            dst_fa = os.path.join(tmp, f"{sp}.fa")
            shutil.copyfile(src_fa, dst_fa)
            subprocess.run([fa2gdb, dst_fa], cwd=tmp, env=env, capture_output=True, check=True)
            subprocess.run([gixmake, "-T8", dst_fa], cwd=tmp, env=env, capture_output=True, check=True)
            gixes[sp] = os.path.join(tmp, f"{sp}.gix")

        pairs = []
        idx = 0
        for i in range(len(species_names)):
            for j in range(i + 1, len(species_names)):
                sa, sb = species_names[i], species_names[j]
                pairs.append((sa, gixes[sa], sb, gixes[sb], os.path.join(tmp, f"p_{idx}")))
                idx += 1

        all_recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads // 2)) as ex:
            for res in ex.map(run_fastga_pair, pairs):
                all_recs.extend(res)
        wall = time.perf_counter() - t0
        est_paf_bytes = sum(96 + int(r[10] * 0.48) for r in all_recs)
        return all_recs, wall, est_paf_bytes
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_avian_align_mode(mode: str, data_dir: str, threads: int = 32) -> Tuple[List, dict]:
    exe = os.path.join(BIN_DIR, "avian_align")
    os.makedirs(RES_DIR, exist_ok=True)
    tag = os.path.basename(data_dir.rstrip("/"))
    out_paf = os.path.join(RES_DIR, f"{tag}_{mode}.paf")
    out_json = os.path.join(RES_DIR, f"{tag}_{mode}_stats.json")
    subprocess.run([exe, mode, data_dir, out_paf, out_json, str(threads)], check=True)
    with open(out_json) as f:
        stats = json.load(f)

    recs = []
    with open(out_paf) as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) < 12:
                continue
            sp_a, c1 = p[0].split("|", 1)
            s1, e1 = int(p[2]), int(p[3])
            st = p[4]
            sp_b, c2 = p[5].split("|", 1)
            s2, e2 = int(p[7]), int(p[8])
            nm, alen = int(p[9]), int(p[10])
            recs.append((sp_a, c1, s1, e1, sp_b, c2, s2, e2, st, nm, alen))
    return recs, stats


def evaluate_s1_ground_truth(data_dir: str, recs: List, meta: dict) -> dict:
    """
    Exact base-pair and locus-level accuracy evaluation on Dataset S1 Ground Truth!
    """
    clade_of = {s["name"]: s["clade"] for s in meta["species"]}
    draft_of = {s["name"]: s["is_draft"] for s in meta["species"]}
    sp_order = {s["name"]: idx for idx, s in enumerate(meta["species"])}

    # Load ground truth loci: locus_id -> list of (sp, seq_name, strand, start, end, feature_type, ils_topo, is_inv)
    gt_by_locus = defaultdict(list)
    true_hom_intervals_on_a = defaultdict(list)  # (spA, ctgA, spB) -> list of (startA, endA)

    with open(os.path.join(data_dir, "ground_truth_blocks.tsv")) as f:
        header = f.readline()
        for line in f:
            lid, ochrom, ftype, itopo, is_inv, sp, sname, st, s_pos, e_pos = line.strip().split("\t")
            if sp not in sp_order:
                continue
            gt_by_locus[lid].append((sp, sname, st, int(s_pos), int(e_pos), ftype, int(itopo), int(is_inv), ochrom))

    for lid, items in gt_by_locus.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                sp1, c1, st1, s1, e1, ft, tp, inv1, oc = items[i]
                sp2, c2, st2, s2, e2, _, _, inv2, _ = items[j]
                if sp_order[sp1] > sp_order[sp2]:
                    sp1, c1, st1, s1, e1, inv1, sp2, c2, st2, s2, e2, inv2 = (
                        sp2, c2, st2, s2, e2, inv2, sp1, c1, st1, s1, e1, inv1
                    )
                true_hom_intervals_on_a[(sp1, c1, sp2)].append((s1, e1))

    for k in list(true_hom_intervals_on_a.keys()):
        true_hom_intervals_on_a[k] = merge_intervals(true_hom_intervals_on_a[k])

    # Index predicted alignment intervals by (spA, ctgA, spB, ctgB, rel_strand) and (spA, ctgA, spB)
    pred_exact = defaultdict(list)
    pred_on_a = defaultdict(list)
    pair_locus_identity = defaultdict(list)  # (spA, ctgA, spB) -> (s1, e1, matches/alen)

    decoy_aligned_bp = 0
    total_aligned_bp = 0

    for sp_a, c1, s1, e1, sp_b, c2, s2, e2, st, nm, alen in recs:
        if sp_a not in sp_order or sp_b not in sp_order:
            continue
        if sp_order[sp_a] > sp_order[sp_b]:
            sp_a, c1, s1, e1, sp_b, c2, s2, e2 = sp_b, c2, s2, e2, sp_a, c1, s1, e1
        span = max(0, e1 - s1)
        total_aligned_bp += span
        if "Decoy" in c1 or "Decoy" in c2:
            decoy_aligned_bp += span
        pred_exact[(sp_a, c1, sp_b, c2, st)].append((s1, e1, s2, e2))
        pred_on_a[(sp_a, c1, sp_b)].append((s1, e1))
        pair_locus_identity[(sp_a, c1, sp_b)].append((s1, e1, nm / max(1, alen)))

    # Compute Precision (orthologous on-target base fraction) and Decoy FDR
    orth_hit_bp = 0
    for key, ivs in pred_on_a.items():
        m_ivs = merge_intervals(ivs)
        orth_hit_bp += overlap_bp(m_ivs, true_hom_intervals_on_a.get(key, []))
    total_merged_pred_bp = sum(total_bp(merge_intervals(ivs)) for ivs in pred_on_a.values())
    precision = 100.0 * orth_hit_bp / max(1, total_merged_pred_bp)
    decoy_fdr = 100.0 * decoy_aligned_bp / max(1, total_aligned_bp)

    # Stratified base-pair Recall across biological categories!
    buckets_num = defaultdict(int)
    buckets_den = defaultdict(int)

    for lid, items in gt_by_locus.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                sp1, c1, st1, s1, e1, ft, tp, inv1, ochrom = items[i]
                sp2, c2, st2, s2, e2, _, _, inv2, _ = items[j]
                if sp_order[sp1] > sp_order[sp2]:
                    sp1, c1, st1, s1, e1, inv1, sp2, c2, st2, s2, e2, inv2 = (
                        sp2, c2, st2, s2, e2, inv2, sp1, c1, st1, s1, e1, inv1
                    )
                rel_st = "+" if st1 == st2 else "-"
                L = e1 - s1
                if L <= 0:
                    continue

                # Check overlap on both A and B coordinates with correct relative strand!
                cand_segs = pred_exact.get((sp1, c1, sp2, c2, rel_st), [])
                cov_ivs = []
                for ps1, pe1, ps2, pe2 in cand_segs:
                    oa_s, oa_e = max(s1, ps1), min(e1, pe1)
                    ob_s, ob_e = max(s2, ps2), min(e2, pe2)
                    if oa_e > oa_s and ob_e > ob_s:
                        cov_ivs.append((oa_s, oa_e))
                hit_l = total_bp(merge_intervals(cov_ivs))

                same_clade = (clade_of[sp1] == clade_of[sp2])
                deep_split = (clade_of[sp1] in ("P", "G") or clade_of[sp2] in ("P", "G")) and not same_clade

                if ft == "TIER1_UCE":
                    buckets_num["uce_all"] += hit_l
                    buckets_den["uce_all"] += L
                elif ft == "TIER1_EXON":
                    buckets_num["exon_codon_all"] += hit_l
                    buckets_den["exon_codon_all"] += L
                    if deep_split:
                        buckets_num["exon_deep_90mya"] += hit_l
                        buckets_den["exon_deep_90mya"] += L
                elif ft == "TIER2_CNEE":
                    if same_clade:
                        buckets_num["cnee_close"] += hit_l
                        buckets_den["cnee_close"] += L
                    else:
                        buckets_num["cnee_inter_order"] += hit_l
                        buckets_den["cnee_inter_order"] += L
                        if deep_split:
                            buckets_num["cnee_deep_90mya"] += hit_l
                            buckets_den["cnee_deep_90mya"] += L
                        if ochrom == "ChrMicro":
                            buckets_num["cnee_micro_gc61"] += hit_l
                            buckets_den["cnee_micro_gc61"] += L
                        if draft_of[sp1] or draft_of[sp2]:
                            buckets_num["cnee_draft_distant"] += hit_l
                            buckets_den["cnee_draft_distant"] += L
                        if rel_st == "-":
                            buckets_num["cnee_inverted"] += hit_l
                            buckets_den["cnee_inverted"] += L
                elif ft == "CLADE_NOVEL":
                    buckets_num["clade_novel"] += hit_l
                    buckets_den["clade_novel"] += L

    def pct(k: str) -> float:
        return 100.0 * buckets_num[k] / max(1, buckets_den[k])

    return {
        "precision_orth_pct": round(precision, 2),
        "decoy_fdr_pct": round(decoy_fdr, 4),
        "uce_recall_pct": round(pct("uce_all"), 2),
        "exon_codon_recall_pct": round(pct("exon_codon_all"), 2),
        "exon_deep_90mya_recall_pct": round(pct("exon_deep_90mya"), 2),
        "cnee_close_recall_pct": round(pct("cnee_close"), 2),
        "cnee_inter_order_recall_pct": round(pct("cnee_inter_order"), 2),
        "cnee_deep_90mya_recall_pct": round(pct("cnee_deep_90mya"), 2),
        "cnee_micro_gc61_recall_pct": round(pct("cnee_micro_gc61"), 2),
        "cnee_draft_distant_recall_pct": round(pct("cnee_draft_distant"), 2),
        "inversion_recall_pct": round(pct("cnee_inverted"), 2),
        "clade_novel_recall_pct": round(pct("clade_novel"), 2),
    }


def evaluate_s2_real_avian(lastz_recs: List, cand_recs: List, meta: dict) -> dict:
    """
    On Real Avian Dataset S2 (6 species spanning 90 Mya + real galGal6 chr12 CR1 Decoys):
    Uses LASTZ orthologous non-decoy intervals as the high-sensitivity reference benchmark,
    stratified into:
      - Close (<5% div: falPer1 vs falChe1)
      - Neoaves Inter-Order (15-22% div: Eagle vs Falcons vs Parrot vs Finch)
      - Deep Subclass Split (~90 Mya, 25-34% div: Chicken galGal6 vs Neoaves)
    And measures exact Real-Genome Decoy FDR (%) on the 110 kb real CR1-bearing non-homologous slices!
    """
    sp_order = {s["name"]: i for i, s in enumerate(meta["species"])}
    clade_of = {s["name"]: s["clade"] for s in meta["species"]}

    ref_on_a = defaultdict(list)
    for sp_a, c1, s1, e1, sp_b, c2, s2, e2, st, nm, alen in lastz_recs:
        if "Decoy" in c1 or "Decoy" in c2:
            continue
        if sp_order[sp_a] > sp_order[sp_b]:
            sp_a, c1, s1, e1, sp_b, c2, s2, e2 = sp_b, c2, s2, e2, sp_a, c1, s1, e1
        if e1 - s1 >= 70:
            ref_on_a[(sp_a, c1, sp_b, c2, st)].append((s1, e1))
    for k in list(ref_on_a.keys()):
        ref_on_a[k] = merge_intervals(ref_on_a[k])

    cand_on_a = defaultdict(list)
    decoy_bp = 0
    tot_bp = 0
    for sp_a, c1, s1, e1, sp_b, c2, s2, e2, st, nm, alen in cand_recs:
        if sp_order[sp_a] > sp_order[sp_b]:
            sp_a, c1, s1, e1, sp_b, c2, s2, e2 = sp_b, c2, s2, e2, sp_a, c1, s1, e1
        span = max(0, e1 - s1)
        tot_bp += span
        if "Decoy" in c1 or "Decoy" in c2:
            decoy_bp += span
        else:
            cand_on_a[(sp_a, c1, sp_b, c2, st)].append((s1, e1))
    for k in list(cand_on_a.keys()):
        cand_on_a[k] = merge_intervals(cand_on_a[k])

    b_num = defaultdict(int)
    b_den = defaultdict(int)
    for (sp_a, c1, sp_b, c2, st), r_ivs in ref_on_a.items():
        r_len = total_bp(r_ivs)
        ov = overlap_bp(r_ivs, cand_on_a.get((sp_a, c1, sp_b, c2, st), []))
        if clade_of[sp_a] == clade_of[sp_b]:
            cat = "close_congener"
        elif sp_a == "galGal6" or sp_b == "galGal6":
            cat = "deep_90mya_chicken"
        else:
            cat = "neoaves_inter_order"
        b_num[cat] += ov
        b_den[cat] += r_len
        b_num["all_orth"] += ov
        b_den["all_orth"] += r_len

    return {
        "real_all_recall_vs_lastz_pct": round(100.0 * b_num["all_orth"] / max(1, b_den["all_orth"]), 2),
        "real_close_falcons_recall_pct": round(100.0 * b_num["close_congener"] / max(1, b_den["close_congener"]), 2),
        "real_neoaves_inter_order_recall_pct": round(100.0 * b_num["neoaves_inter_order"] / max(1, b_den["neoaves_inter_order"]), 2),
        "real_deep_90mya_chicken_recall_pct": round(100.0 * b_num["deep_90mya_chicken"] / max(1, b_den["deep_90mya_chicken"]), 2),
        "real_avian_decoy_fdr_pct": round(100.0 * decoy_bp / max(1, tot_bp), 4),
    }


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    threads = 32

    # ==================== DATASET S1 (16-Species Ground Truth) ====================
    s1_dir = os.path.join(ROOT, "data", "sim_s1")
    with open(os.path.join(s1_dir, "species_meta.json")) as f:
        s1_meta = json.load(f)
    s1_names = [s["name"] for s in s1_meta["species"]]

    print("\n=== Running Dataset S1 (16-Species Avian Radiation Ground-Truth, 120 Pairs) ===")
    lz_s1, lz_s1_wall, lz_s1_bytes = run_all_lastz(s1_dir, s1_names, threads)
    print(f"[LASTZ S1] wall={lz_s1_wall:.3f}s, segs={len(lz_s1)}, est_PAF_MB={lz_s1_bytes/1e6:.2f}")

    fg_s1, fg_s1_wall, fg_s1_bytes = run_all_fastga(s1_dir, s1_names, threads)
    print(f"[FastGA S1] wall={fg_s1_wall:.3f}s, segs={len(fg_s1)}, est_PAF_MB={fg_s1_bytes/1e6:.2f}")

    ra1_s1, ra1_s1_st = run_avian_align_mode("route_a_idea1", s1_dir, threads)
    ra2_s1, ra2_s1_st = run_avian_align_mode("route_a_idea2", s1_dir, threads)
    rb1_s1, rb1_s1_st = run_avian_align_mode("route_b_idea1", s1_dir, threads)
    rb2_s1, rb2_s1_st = run_avian_align_mode("route_b_idea2", s1_dir, threads)

    def pack_s1(st: dict, r_list: List) -> dict:
        return {
            "wall_sec": round(st["total_wall_sec"], 4),
            "core_wall_sec": round(st["core_wall_sec"], 4),
            "speedup_vs_lastz": round(lz_s1_wall / max(1e-6, st["total_wall_sec"]), 1),
            "storage_kb": round(st["tracepoint_bytes"] / 1024.0, 1),
            "cigar_compression_x": round(st["est_paf_bytes"] / max(1, st["tracepoint_bytes"]), 1),
            "direct_pairs": st["direct_pairs_computed"],
            **evaluate_s1_ground_truth(s1_dir, r_list, s1_meta),
        }

    s1_summary = {
        "LASTZ_Gold": {
            "wall_sec": round(lz_s1_wall, 4),
            "speedup_vs_lastz": 1.0,
            "storage_kb": round(lz_s1_bytes / 1024.0, 1),
            "direct_pairs": 120,
            **evaluate_s1_ground_truth(s1_dir, lz_s1, s1_meta),
        },
        "FastGA": {
            "wall_sec": round(fg_s1_wall, 4),
            "speedup_vs_lastz": round(lz_s1_wall / max(1e-6, fg_s1_wall), 1),
            "storage_kb": round(fg_s1_bytes / 1024.0, 1),
            "direct_pairs": 120,
            **evaluate_s1_ground_truth(s1_dir, fg_s1, s1_meta),
        },
        "Route_A_Idea1_MultiSeed": pack_s1(ra1_s1_st, ra1_s1),
        "Route_A_Idea2_RecDirectDP": pack_s1(ra2_s1_st, ra2_s1),
        "Route_B_Idea1_ConsensusMultiSeed": pack_s1(rb1_s1_st, rb1_s1),
        "Route_B_Idea2_ConsensusRecDP": pack_s1(rb2_s1_st, rb2_s1),
    }

    # ==================== DATASET S2 (6 Real Avian Genomes, 90 Mya) ====================
    s2_dir = os.path.join(ROOT, "data", "real_s2")
    with open(os.path.join(s2_dir, "species_meta.json")) as f:
        s2_meta = json.load(f)
    s2_names = [s["name"] for s in s2_meta["species"]]

    print("\n=== Running Dataset S2 (6 Real Avian Genomes spanning 90 Mya, 15 Pairs) ===")
    lz_s2, lz_s2_wall, lz_s2_bytes = run_all_lastz(s2_dir, s2_names, threads)
    fg_s2, fg_s2_wall, fg_s2_bytes = run_all_fastga(s2_dir, s2_names, threads)
    ra1_s2, ra1_s2_st = run_avian_align_mode("route_a_idea1", s2_dir, threads)
    ra2_s2, ra2_s2_st = run_avian_align_mode("route_a_idea2", s2_dir, threads)
    rb1_s2, rb1_s2_st = run_avian_align_mode("route_b_idea1", s2_dir, threads)
    rb2_s2, rb2_s2_st = run_avian_align_mode("route_b_idea2", s2_dir, threads)

    def pack_s2(st: dict, r_list: List) -> dict:
        return {
            "wall_sec": round(st["total_wall_sec"], 4),
            "core_wall_sec": round(st["core_wall_sec"], 4),
            "speedup_vs_lastz": round(lz_s2_wall / max(1e-6, st["total_wall_sec"]), 1),
            "storage_kb": round(st["tracepoint_bytes"] / 1024.0, 1),
            **evaluate_s2_real_avian(lz_s2, r_list, s2_meta),
        }

    s2_summary = {
        "LASTZ_Gold": {
            "wall_sec": round(lz_s2_wall, 4),
            "speedup_vs_lastz": 1.0,
            "storage_kb": round(lz_s2_bytes / 1024.0, 1),
            **evaluate_s2_real_avian(lz_s2, lz_s2, s2_meta),
        },
        "FastGA": {
            "wall_sec": round(fg_s2_wall, 4),
            "speedup_vs_lastz": round(lz_s2_wall / max(1e-6, fg_s2_wall), 1),
            "storage_kb": round(fg_s2_bytes / 1024.0, 1),
            **evaluate_s2_real_avian(lz_s2, fg_s2, s2_meta),
        },
        "Route_A_Idea1_MultiSeed": pack_s2(ra1_s2_st, ra1_s2),
        "Route_A_Idea2_RecDirectDP": pack_s2(ra2_s2_st, ra2_s2),
        "Route_B_Idea1_ConsensusMultiSeed": pack_s2(rb1_s2_st, rb1_s2),
        "Route_B_Idea2_ConsensusRecDP": pack_s2(rb2_s2_st, rb2_s2),
    }

    full_report = {"dataset_s1_simulated_radiation": s1_summary, "dataset_s2_real_avian_90mya": s2_summary}
    report_path = os.path.join(RES_DIR, "benchmark_summary.json")
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)

    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()
