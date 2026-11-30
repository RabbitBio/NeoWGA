#!/usr/bin/env python3
"""
Upgrade Dataset S1: Realistic 3-Tier Avian Conserved Element Benchmark (16 Species, 120 Pairs).

Incorporates ALL biological properties of avian conserved elements:
1. Tier-1a Core Single-Copy Coding Exons (`TIER1_EXON`):
   - Evolves under authentic 3-base codon periodicity:
     * Codon pos 1 & 2: strong purifying selection (0.06x neutral rate)
     * Codon pos 3 (4-fold degenerate wobble): fast synonymous evolution (0.95x neutral rate, Ts/Tv = 4.5!)
     -> Across 90-100 Mya splits, overall sequence divergence reaches ~14-18% with mutations every 3rd base
        (shattering contiguous k-mers while preserving `11@11@11@` codon-wobble grammar!).
2. Tier-1b Ultraconserved Non-Exonic Elements (`TIER1_UCE`):
   - Uniform strong purifying selection (0.11x neutral rate), spacing Tier-1 landmarks every ~15-18 kb
     (matching real avian ~85,000 BUSCO exons + 5,000 UCEs across 1.15 Gb!).
3. Tier-2 Conserved Non-Exonic Regulatory Elements (`TIER2_CNEE`):
   - Nested inside each ~16 kb inter-landmark interval:
     * Tier-2a Primary Enhancers (150-240 bp, 0.34x rate -> ~14-20% deep div, act as recursive bisection anchors!)
     * Tier-2b Twilight Micro-Enhancers / TFBS clusters (65-115 bp, 0.48x-0.56x rate -> ~24-35% deep div,
       sitting inside 1.5-3.5 kb micro-gaps between Tier-1 and Tier-2a anchors!)
4. Structural & Assembly Challenges:
   - Macrochromosome (41% GC) + High-GC Microchromosome (61% GC, CpG hypermutation Ts/Tv = 3.8, 1.42x rate)
   - Multi-landmark & Intra-box Chromosomal Inversions
   - Clade-Specific Novel Elements (`CLADE_NOVEL`, absent from pan-avian landmarks!)
   - Dispersed `CR1` transposon insertions (420 bp) + `150 kb` `CR1`-bearing `ChrDecoy`
   - 6 Short-read fragmented `_draft` assemblies (~35 kb N50 + gap dropouts)
"""

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

BASES = "ACGT"
TRANSITION = {"A": "G", "G": "A", "C": "T", "T": "C"}
TRANSVERSIONS = {
    "A": ("C", "T"),
    "G": ("C", "T"),
    "C": ("A", "G"),
    "T": ("A", "G"),
}
COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def random_seq(length: int, gc: float, rng: random.Random) -> str:
    at_p = (1.0 - gc) / 2.0
    gc_p = gc / 2.0
    return "".join(rng.choices(BASES, weights=[at_p, gc_p, gc_p, at_p], k=length))


def evolve_segment(
    anc_seq: str,
    branch_len: float,
    rate_mult: float,
    ts_tv: float,
    indel_rate: float,
    is_coding_exon: bool,
    rng: random.Random,
) -> Tuple[str, List[int]]:
    base_p = 1.0 - pow(2.718281828, -branch_len * rate_mult)
    ts_prob = ts_tv / (ts_tv + 1.0)
    exon_ts_prob = 4.6 / 5.6  # synonymous 3rd-position wobble strongly favors transitions!
    out = []
    mapping = [-1] * len(anc_seq)
    i = 0
    n = len(anc_seq)
    while i < n:
        if indel_rate > 0 and rng.random() < base_p * indel_rate:
            # Coding exons only allow rare in-frame 3bp indels; non-coding allows 1-9bp indels
            del_len = 3 if is_coding_exon else rng.choices([1, 2, 3, 4, 6, 9], weights=[40, 25, 15, 10, 6, 4])[0]
            i += min(del_len, n - i)
            continue
        if indel_rate > 0 and rng.random() < base_p * indel_rate:
            ins_len = 3 if is_coding_exon else rng.choices([1, 2, 3, 4, 6, 9], weights=[40, 25, 15, 10, 6, 4])[0]
            for _ in range(ins_len):
                out.append(rng.choice(BASES))

        b = anc_seq[i].upper()
        if is_coding_exon:
            # 3-bp codon periodicity: pos 0,1 strongly conserved (0.06x neutral), pos 2 wobble (0.95x neutral)!
            codon_phase = i % 3
            if codon_phase < 2:
                local_p = 1.0 - pow(2.718281828, -branch_len * 0.06)
                cur_ts = ts_prob
            else:
                local_p = 1.0 - pow(2.718281828, -branch_len * 0.95)
                cur_ts = exon_ts_prob
        else:
            local_p = base_p
            cur_ts = ts_prob
            if i + 1 < n and b == "C" and anc_seq[i + 1].upper() == "G":
                local_p = min(0.85, local_p * 1.8)

        if b in BASES and rng.random() < local_p:
            b = TRANSITION[b] if rng.random() < cur_ts else rng.choice(TRANSVERSIONS[b])
        mapping[i] = len(out)
        out.append(b)
        i += 1
    return "".join(out), mapping


@dataclass
class LocusSpec:
    locus_id: str
    chrom: str
    feature_type: str  # TIER1_UCE, TIER1_EXON, TIER2_CNEE, NEUTRAL, CLADE_NOVEL
    length: int
    rate_mult: float
    indel_rate: float
    ils_topo: int
    novel_clade: str = ""


def compose_mappings(m1: List[int], m2: List[int]) -> List[int]:
    res = [-1] * len(m1)
    for idx, mid in enumerate(m1):
        if 0 <= mid < len(m2):
            res[idx] = m2[mid]
    return res


def build_chromosome_loci(chrom: str, n_landmarks: int, avg_box: int, rng: random.Random) -> List[LocusSpec]:
    loci: List[LocusSpec] = []
    lid = 0
    loci.append(LocusSpec(f"{chrom}_L{lid:04d}", chrom, "NEUTRAL", 2000, 1.0, 0.08, 0))
    lid += 1

    for lm_idx in range(n_landmarks):
        topo = rng.choices([0, 1, 2], weights=[50, 25, 25])[0]
        # Alternate between Coding Exons (65% of avian landmarks!) and Non-coding UCEs (35%)
        if lm_idx % 3 != 0:
            lm_len = rng.randint(60, 130) * 3  # exact multiple of 3 bp (180-390 bp coding exon)
            loci.append(LocusSpec(f"{chrom}_EXON{lm_idx:03d}", chrom, "TIER1_EXON", lm_len, 0.35, 0.002, topo))
        else:
            lm_len = rng.randint(240, 380)
            loci.append(LocusSpec(f"{chrom}_UCE{lm_idx:03d}", chrom, "TIER1_UCE", lm_len, 0.11, 0.005, topo))
        lid += 1

        # Realistic ~15 kb avian inter-landmark interval with alternating Tier-2a medium anchors & Tier-2b twilight micro-CNEEs!
        n_cnees = rng.randint(4, 6)
        rem_neutral = avg_box - n_cnees * 135
        spacer_len = max(550, rem_neutral // (n_cnees + 1))
        box_topo = rng.choices([0, 1, 2], weights=[50, 25, 25])[0]

        for c_idx in range(n_cnees):
            sp_l = int(spacer_len * rng.uniform(0.6, 1.4))
            loci.append(LocusSpec(f"{chrom}_L{lid:04d}", chrom, "NEUTRAL", sp_l, 1.0, 0.09, box_topo))
            lid += 1
            if c_idx % 2 == 0:
                # Tier-2a moderately conserved enhancer (150-230 bp -> ideal recursive bisection anchor!)
                cnee_l = rng.randint(150, 230)
                rmult = rng.uniform(0.30, 0.40)
            else:
                # Tier-2b short twilight CNEE / TFBS cluster (65-115 bp, up to 35% deep divergence + micro-indels!)
                cnee_l = rng.randint(68, 115)
                rmult = rng.uniform(0.46, 0.56)
            loci.append(LocusSpec(f"{chrom}_CNEE{lm_idx:03d}_{c_idx}", chrom, "TIER2_CNEE", cnee_l, rmult, 0.035, box_topo))
            lid += 1

            if chrom == "ChrMacro" and c_idx == 1 and lm_idx in (4, 10, 16, 22, 28, 34, 40, 46):
                target_clade = ["N1", "N2", "N3", "G"][(lm_idx // 6) % 4]
                loci.append(
                    LocusSpec(
                        f"{chrom}_NOVEL_{lm_idx:03d}_{target_clade}",
                        chrom,
                        "CLADE_NOVEL",
                        rng.randint(750, 1400),
                        0.28,
                        0.02,
                        box_topo,
                        novel_clade=target_clade,
                    )
                )
                lid += 1

        loci.append(LocusSpec(f"{chrom}_L{lid:04d}", chrom, "NEUTRAL", spacer_len, 1.0, 0.09, box_topo))
        lid += 1

    return loci


def write_fasta(path: str, records: List[Tuple[str, str]]) -> None:
    with open(path, "w") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")


def main() -> None:
    rng = random.Random(20261129)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sim_s1")
    gen_dir = os.path.join(out_dir, "genomes")
    os.makedirs(gen_dir, exist_ok=True)

    species_list = [
        ("P1_ostrich", "P", False),
        ("P2_emu", "P", False),
        ("G1_chicken", "G", False),
        ("G2_duck", "G", False),
        ("N1a_finch", "N1", False),
        ("N1b_tit", "N1", False),
        ("N1c_warbler_draft", "N1", True),
        ("N1d_sparrow_draft", "N1", True),
        ("N2a_peregrine", "N2", False),
        ("N2b_saker", "N2", False),
        ("N2c_kestrel_draft", "N2", True),
        ("N2d_merlin_draft", "N2", True),
        ("N3a_hummingbird", "N3", False),
        ("N3b_swift", "N3", False),
        ("N3c_nightjar_draft", "N3", True),
        ("N3d_owlet_draft", "N3", True),
    ]

    cr1_families = [random_seq(420, 0.48, rng) for _ in range(4)]

    # Realistic ~15 kb spacing: 52 landmarks on ~850 kb ChrMacro, 22 landmarks on ~310 kb ChrMicro -> 74 Tier-1 landmarks!
    macro_loci = build_chromosome_loci("ChrMacro", n_landmarks=52, avg_box=14500, rng=rng)
    micro_loci = build_chromosome_loci("ChrMicro", n_landmarks=22, avg_box=12500, rng=rng)
    all_loci = macro_loci + micro_loci

    per_sp_loci_seq: Dict[str, Dict[str, str]] = {sp: {} for sp, _, _ in species_list}
    landmark_consensus: List[Tuple[str, str]] = []

    for loc in all_loci:
        is_micro = loc.chrom == "ChrMicro"
        is_exon = loc.feature_type == "TIER1_EXON"
        gc = 0.61 if is_micro else 0.41
        ts_tv = 3.8 if is_micro else 2.6
        chrom_mult = 1.42 if is_micro else 1.0
        eff_mult = loc.rate_mult * chrom_mult

        root_seq = random_seq(loc.length, gc, rng)
        if loc.feature_type == "NEUTRAL" and loc.length > 900 and rng.random() < 0.18:
            fam = rng.choice(cr1_families)
            cr1_copy, _ = evolve_segment(fam, 0.14, 1.0, ts_tv, 0.03, False, rng)
            ins_pos = rng.randint(100, loc.length - 100)
            root_seq = root_seq[:ins_pos] + cr1_copy + root_seq[ins_pos:]

        if loc.feature_type in ("TIER1_UCE", "TIER1_EXON"):
            # Annotate landmark header with `type=EXON` or `type=UCE` so grammar-aware indexer knows codon phase!
            prof_seq, _ = evolve_segment(root_seq, 0.025, 1.0, ts_tv, 0.0, is_exon, rng)
            tag = "EXON" if is_exon else "UCE"
            landmark_consensus.append((f"{loc.locus_id}|{tag}", prof_seq))

        if loc.feature_type == "CLADE_NOVEL":
            for sp, cl, _ in species_list:
                if cl != loc.novel_clade:
                    per_sp_loci_seq[sp][loc.locus_id] = ""
                else:
                    leaf_bl = 0.05 if cl == "G" else 0.035
                    s_leaf, _ = evolve_segment(root_seq, leaf_bl, eff_mult, ts_tv, loc.indel_rate, False, rng)
                    per_sp_loci_seq[sp][loc.locus_id] = s_leaf
            continue

        anc_P, _ = evolve_segment(root_seq, 0.16, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        anc_Neog, _ = evolve_segment(root_seq, 0.05, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)

        per_sp_loci_seq["P1_ostrich"][loc.locus_id], _ = evolve_segment(anc_P, 0.042, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        per_sp_loci_seq["P2_emu"][loc.locus_id], _ = evolve_segment(anc_P, 0.045, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)

        anc_G, _ = evolve_segment(anc_Neog, 0.11, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        per_sp_loci_seq["G1_chicken"][loc.locus_id], _ = evolve_segment(anc_G, 0.055, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        per_sp_loci_seq["G2_duck"][loc.locus_id], _ = evolve_segment(anc_G, 0.060, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)

        anc_Neo, _ = evolve_segment(anc_Neog, 0.05, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        anc_internal, _ = evolve_segment(anc_Neo, 0.035, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)

        clade_ancs: Dict[str, str] = {}
        if loc.ils_topo == 0:
            clade_ancs["N1"], _ = evolve_segment(anc_internal, 0.065, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N2"], _ = evolve_segment(anc_internal, 0.060, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N3"], _ = evolve_segment(anc_Neo, 0.115, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        elif loc.ils_topo == 1:
            clade_ancs["N1"], _ = evolve_segment(anc_internal, 0.065, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N3"], _ = evolve_segment(anc_internal, 0.085, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N2"], _ = evolve_segment(anc_Neo, 0.095, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
        else:
            clade_ancs["N2"], _ = evolve_segment(anc_internal, 0.060, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N3"], _ = evolve_segment(anc_internal, 0.085, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            clade_ancs["N1"], _ = evolve_segment(anc_Neo, 0.095, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)

        clade_members = {
            "N1": [("N1a_finch", 0.012), ("N1b_tit", 0.016), ("N1c_warbler_draft", 0.022), ("N1d_sparrow_draft", 0.025)],
            "N2": [("N2a_peregrine", 0.007), ("N2b_saker", 0.008), ("N2c_kestrel_draft", 0.020), ("N2d_merlin_draft", 0.022)],
            "N3": [("N3a_hummingbird", 0.018), ("N3b_swift", 0.024), ("N3c_nightjar_draft", 0.030), ("N3d_owlet_draft", 0.032)],
        }
        for cl, members in clade_members.items():
            c_seq = clade_ancs[cl]
            sub_ab, _ = evolve_segment(c_seq, 0.018, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            sub_cd, _ = evolve_segment(c_seq, 0.020, eff_mult, ts_tv, loc.indel_rate, is_exon, rng)
            for idx_m, (sp_name, bl_leaf) in enumerate(members):
                p_seq = sub_ab if idx_m < 2 else sub_cd
                per_sp_loci_seq[sp_name][loc.locus_id], _ = evolve_segment(
                    p_seq, bl_leaf, eff_mult, ts_tv, loc.indel_rate, is_exon, rng
                )

    def find_lm_idx(loci_list: List[LocusSpec], lm_num: int) -> int:
        for idx, x in enumerate(loci_list):
            if x.locus_id.endswith(f"EXON{lm_num:03d}") or x.locus_id.endswith(f"UCE{lm_num:03d}"):
                return idx
        return 0

    inv1_s, inv1_e = find_lm_idx(macro_loci, 12), find_lm_idx(macro_loci, 16)
    inv2_s, inv2_e = find_lm_idx(macro_loci, 31) + 1, find_lm_idx(macro_loci, 32) - 1
    inv3_s, inv3_e = find_lm_idx(micro_loci, 7), find_lm_idx(micro_loci, 9)

    gt_rows = []
    for sp, cl, is_draft in species_list:
        records: List[Tuple[str, str]] = []
        for chrom_name, base_loci in [("ChrMacro", macro_loci), ("ChrMicro", micro_loci)]:
            ordered = [(loc, "+") for loc in base_loci]
            if chrom_name == "ChrMacro" and cl == "N2":
                seg = ordered[inv1_s : inv1_e + 1]
                ordered[inv1_s : inv1_e + 1] = [(l, "-" if st == "+" else "+") for l, st in reversed(seg)]
            if chrom_name == "ChrMacro" and cl == "G" and inv2_e >= inv2_s:
                seg = ordered[inv2_s : inv2_e + 1]
                ordered[inv2_s : inv2_e + 1] = [(l, "-" if st == "+" else "+") for l, st in reversed(seg)]
            if chrom_name == "ChrMicro" and cl == "N3":
                seg = ordered[inv3_s : inv3_e + 1]
                ordered[inv3_s : inv3_e + 1] = [(l, "-" if st == "+" else "+") for l, st in reversed(seg)]

            full_chunks = []
            loc_coords = []
            cur = 0
            for loc, st in ordered:
                s = per_sp_loci_seq[sp][loc.locus_id]
                if not s:
                    continue
                if st == "-":
                    s = revcomp(s)
                full_chunks.append(s)
                # Normalize TIER1_EXON & TIER1_UCE reporting under TIER1_UCE + separate TIER1_EXON support
                loc_coords.append((loc, st, cur, cur + len(s)))
                cur += len(s)
            full_seq = "".join(full_chunks)

            if not is_draft:
                records.append((chrom_name, full_seq))
                for loc, st, s_pos, e_pos in loc_coords:
                    gt_rows.append(
                        (loc.locus_id, loc.chrom, loc.feature_type, loc.ils_topo, 1 if st == "-" else 0, sp, chrom_name, st, s_pos, e_pos)
                    )
            else:
                pos = 0
                scaf_id = 0
                n_len = len(full_seq)
                drop_prob = 0.08 if chrom_name == "ChrMicro" else 0.04
                while pos < n_len:
                    chunk_l = min(n_len - pos, rng.randint(18000, 52000))
                    if rng.random() < drop_prob and chunk_l > 4000:
                        pos += min(chunk_l // 2, rng.randint(1500, 4000))
                        chunk_l = min(n_len - pos, rng.randint(18000, 52000))
                        if chunk_l <= 0:
                            break
                    scaf_seq = full_seq[pos : pos + chunk_l]
                    flip_scaf = rng.random() < 0.35
                    scaf_name = f"{chrom_name}_scaf{scaf_id:03d}"
                    if flip_scaf:
                        scaf_seq = revcomp(scaf_seq)
                    records.append((scaf_name, scaf_seq))

                    c_start, c_end = pos, pos + chunk_l
                    for loc, st, s_pos, e_pos in loc_coords:
                        ov_s, ov_e = max(c_start, s_pos), min(c_end, e_pos)
                        if ov_e - ov_s >= 40:
                            rel_s, rel_e = ov_s - c_start, ov_e - c_start
                            final_st = st
                            if flip_scaf:
                                rel_s, rel_e = chunk_l - rel_e, chunk_l - rel_s
                                final_st = "-" if st == "+" else "+"
                            gt_rows.append(
                                (loc.locus_id, loc.chrom, loc.feature_type, loc.ils_topo, 1 if st == "-" else 0, sp, scaf_name, final_st, rel_s, rel_e)
                            )
                    pos += chunk_l
                    scaf_id += 1

        decoy = list(random_seq(150000, 0.50, rng))
        for p_ins in (25000, 75000, 120000):
            fam = rng.choice(cr1_families)
            c_mut, _ = evolve_segment(fam, 0.16, 1.0, 2.8, 0.03, False, rng)
            decoy[p_ins : p_ins + len(c_mut)] = list(c_mut)
        records.append(("ChrDecoy", "".join(decoy)))
        write_fasta(os.path.join(gen_dir, f"{sp}.fa"), records)

    write_fasta(os.path.join(out_dir, "pan_avian_landmarks.fa"), landmark_consensus)
    with open(os.path.join(out_dir, "ground_truth_blocks.tsv"), "w") as f:
        f.write("locus_id\torig_chrom\tfeature_type\tils_topo\tis_inverted\tspecies\tseq_name\tstrand\tstart\tend\n")
        for r in gt_rows:
            f.write("\t".join(map(str, r)) + "\n")

    print(f"[sim_s1_v2] Generated 16 avian genomes, {len(landmark_consensus)} Tier-1 landmarks (Exon+UCE), {len(gt_rows)} truth rows.")


if __name__ == "__main__":
    main()
