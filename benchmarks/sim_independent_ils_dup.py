#!/usr/bin/env python3
"""
Independent Anti-Overfitting Coalescent + ILS + Gene-Duplication + Retro-Pseudogene +
Non-Homologous Bubble Simulator & Exact Single-Base Evaluator (`sim_v4_ils`):
  - Completely independent evolutionary generative process from `sim_avian_radiation.py`:
    1. Multi-Species Coalescent (MSC) per locus (~40% discordant ILS gene trees across Neoaves radiation!)
    2. Continuous-time HKY85 + Gamma(4) + CpG Methylation Deamination + Local GC Regimes (38%..78% GC)
    3. Spliced multi-exon protein-coding genes (including 12..36 bp micro-exons, GT-AG / GC-AG splice junctions,
       and empirical codon dN/dS purifying selection + 3k-bp in-frame vs frameshift barrier)
    4. Endogenous pan-species UCEs with +-1.0 kb volcano conservation decay inside giant introns
    5. Lineage-specific Tandem Gene Duplications (1-to-2 & 1-to-3 true co-orthologs) vs
       Intron-Collapsed Retrotransposed Pseudogenes inserted on off-synteny decoy scaffolds
    6. Independent Non-Homologous Transposon Insertions inside shared introns (exact Over-Alignment oracle!)
    7. Multi-scale inversions (250 bp .. 18 kb) + fragmented single-exon draft contigs (180..750 bp)
"""

import argparse
import collections
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

BASES = "ACGT"
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Standard genetic code (non-stop sense codons grouped by amino acid for realistic dN/dS simulation)
GENETIC_CODE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
SENSE_CODONS = [c for c, aa in GENETIC_CODE.items() if aa != "*"]


def revcomp_str(s: str) -> str:
    return s.translate(COMP)[::-1]


def revcomp_atoms(atoms):
    return [(b.translate(COMP), hid, -st, cat) for (b, hid, st, cat) in reversed(atoms)]


# Category codes per nucleotide atom:
#   0 = Neutral syntenic background
#   1 = UCE core & volcano flank
#   2 = Coding exon (1-to-1)
#   3 = Micro-exon (12..36 bp)
#   4 = High-GC (76%) microchromosome coding/CNE
#   5 = Tandem duplicated co-ortholog exon (1-to-many)
#   6 = Inversion locus
#   7 = Isolated long-branch / single-exon draft contig exon
#   8 = Non-homologous lineage-specific transposon insertion (unique hid -> MUST NOT align across lineages!)
#   9 = Retrotransposed intron-collapsed pseudogene decoy (hid = -gene_id -> aligning to parent = Paralog FDR!)

SPECIES = [
    ("SpA_ref",       "CladeG", False),
    ("SpB_sister",    "CladeG", False),
    ("SpC_passer1",   "CladeP", False),
    ("SpD_passer_dr", "CladeP", True),   # Fragmented draft including single-exon contigs!
    ("SpE_raptor",    "CladeR", False),
    ("SpF_parrot_lb", "CladeL", False),  # Isolated long branch (`t = 0.22`)!
    ("SpG_palaeo",    "CladeO", False),  # Deep outgroup (`t = 0.24`)
    ("SpH_turkey_dr", "CladeG", True),   # Draft with single-exon contigs + allelic / tandem copies
]

# Alternative coalescent tree topologies across the Neoaves radiation `{CladeP, CladeR, CladeL}`:
# Topology 0 (canonical species tree, 55%): (((G), ((P, R), L)), O)
# Topology 1 (ILS tree A, 25%):            (((G), ((P, L), R)), O)
# Topology 2 (ILS tree B, 20%):            (((G), ((R, L), P)), O)
ILS_TREES = [
    # Each tree is a list of directed edges `(parent, child, branch_len)`
    [
        ("ROOT", "ANC_N", 0.09), ("ROOT", "SpG_palaeo", 0.16),
        ("ANC_N", "ANC_G", 0.06), ("ANC_G", "SpA_ref", 0.045), ("ANC_G", "ANC_GH", 0.015),
        ("ANC_GH", "SpH_turkey_dr", 0.038), ("ANC_GH", "SpB_sister", 0.042),
        ("ANC_N", "ANC_NEO", 0.035),
        ("ANC_NEO", "SpF_parrot_lb", 0.195),
        ("ANC_NEO", "ANC_PR", 0.018),
        ("ANC_PR", "SpE_raptor", 0.095),
        ("ANC_PR", "ANC_P", 0.065), ("ANC_P", "SpC_passer1", 0.042), ("ANC_P", "SpD_passer_dr", 0.055),
    ],
    [
        ("ROOT", "ANC_N", 0.09), ("ROOT", "SpG_palaeo", 0.16),
        ("ANC_N", "ANC_G", 0.06), ("ANC_G", "SpA_ref", 0.045), ("ANC_G", "ANC_GH", 0.015),
        ("ANC_GH", "SpH_turkey_dr", 0.038), ("ANC_GH", "SpB_sister", 0.042),
        ("ANC_N", "ANC_NEO", 0.030),
        ("ANC_NEO", "SpE_raptor", 0.105),
        ("ANC_NEO", "ANC_PL", 0.032),
        ("ANC_PL", "SpF_parrot_lb", 0.175),
        ("ANC_PL", "ANC_P", 0.060), ("ANC_P", "SpC_passer1", 0.042), ("ANC_P", "SpD_passer_dr", 0.055),
    ],
    [
        ("ROOT", "ANC_N", 0.09), ("ROOT", "SpG_palaeo", 0.16),
        ("ANC_N", "ANC_G", 0.06), ("ANC_G", "SpA_ref", 0.045), ("ANC_G", "ANC_GH", 0.015),
        ("ANC_GH", "SpH_turkey_dr", 0.038), ("ANC_GH", "SpB_sister", 0.042),
        ("ANC_N", "ANC_NEO", 0.030),
        ("ANC_NEO", "ANC_P", 0.078), ("ANC_P", "SpC_passer1", 0.042), ("ANC_P", "SpD_passer_dr", 0.055),
        ("ANC_NEO", "ANC_RL", 0.034),
        ("ANC_RL", "SpE_raptor", 0.088), ("ANC_RL", "SpF_parrot_lb", 0.175),
    ],
]


def rand_dna(rng: random.Random, length: int, gc: float) -> str:
    p_gc = gc / 2.0
    p_at = (1.0 - gc) / 2.0
    weights = [p_at, p_gc, p_gc, p_at]
    return "".join(rng.choices(BASES, weights=weights, k=length))


def rand_orf_codons(rng: random.Random, n_codons: int, gc: float) -> str:
    weights = []
    for c in SENSE_CODONS:
        g = sum(1 for ch in c if ch in "GC")
        w = ((gc / 2.0) ** g) * (((1.0 - gc) / 2.0) ** (3 - g))
        weights.append(w)
    return "".join(rng.choices(SENSE_CODONS, weights=weights, k=n_codons))


def mutate_hky_cpg(rng: random.Random, atoms, branch_len: float, rate_mult: float, gc: float,
                   indel_rate: float, next_ins_hid_fn, ins_cat: int = 0):
    """Continuous-time HKY85 (kappa=3.8 transition bias) + 6x CpG deamination + affine indels."""
    eff_t = branch_len * rate_mult
    p_sub = 1.0 - math.exp(-eff_t)
    kappa = 3.8
    out = []
    n = len(atoms)
    i = 0
    while i < n:
        b, hid, st, cat = atoms[i]
        # Small indel only when indel_rate > 0
        if indel_rate > 0.0 and i > 4 and i + 4 < n:
            r_id = rng.random()
            if r_id < eff_t * indel_rate * 0.5:
                del_len = min(n - i - 2, rng.choice([1, 2, 3, 4, 6, 9, 15]))
                i += del_len
                continue
            elif r_id < eff_t * indel_rate:
                ins_len = rng.choice([1, 2, 3, 5, 8, 14])
                ins_seq = rand_dna(rng, ins_len, gc)
                for ch in ins_seq:
                    out.append((ch, next_ins_hid_fn(), 1, ins_cat))

        is_cpg = (b == "C" and i + 1 < n and atoms[i + 1][0] == "G") or (b == "G" and i > 0 and atoms[i - 1][0] == "C")
        loc_p = min(0.85, p_sub * (5.2 if is_cpg else 1.0))
        nb = b
        if rng.random() < loc_p and b in BASES:
            # Transition vs transversion under HKY85 equilibrium gc
            if is_cpg and rng.random() < 0.78:
                nb = "T" if b == "C" else "A"
            elif rng.random() < (kappa / (kappa + 1.0)):
                nb = {"A": "G", "G": "A", "C": "T", "T": "C"}[b]
            else:
                tvs = {"A": ("C", "T"), "G": ("C", "T"), "C": ("A", "G"), "T": ("A", "G")}[b]
                nb = tvs[0] if rng.random() < 0.5 else tvs[1]
        out.append((nb, hid, st, cat))
        i += 1
    return out


def mutate_coding_exon(rng: random.Random, atoms, branch_len: float, omega_dnds: float, gc: float, next_ins_hid_fn):
    """3-bp codon evolution with synonymous transition saturation, dN/dS purifying selection, and rare 3k-bp indels."""
    out = []
    n_cod = len(atoms) // 3
    for ci in range(n_cod):
        tri = atoms[3 * ci: 3 * ci + 3]
        cod = "".join(x[0] for x in tri)
        aa0 = GENETIC_CODE.get(cod, "X")
        # Rare in-frame 1-codon (3 bp) indel in fast-evolving linkers
        if 2 < ci < n_cod - 3 and rng.random() < branch_len * 0.004:
            if rng.random() < 0.5:
                continue
            else:
                ins_c = rand_orf_codons(rng, 1, gc)
                for ch in ins_c:
                    out.append((ch, next_ins_hid_fn(), 1, tri[0][3]))
        new_cod = list(cod)
        for pos in range(3):
            # Attempt nucleotide proposal under HKY85; accept nonsynonymous with prob omega_dnds!
            p_prop = 1.0 - math.exp(-branch_len * 1.45)
            if rng.random() < p_prop:
                b = new_cod[pos]
                cand_b = {"A": "G", "G": "A", "C": "T", "T": "C"}[b] if rng.random() < 0.78 else rng.choice([x for x in BASES if x != b])
                test_c = list(new_cod)
                test_c[pos] = cand_b
                ts = "".join(test_c)
                aa1 = GENETIC_CODE.get(ts, "*")
                if aa1 == "*":
                    continue
                if aa1 == aa0 or rng.random() < omega_dnds:
                    new_cod[pos] = cand_b
        for pos in range(3):
            out.append((new_cod[pos], tri[pos][1], tri[pos][2], tri[pos][3]))
    for rem in atoms[3 * n_cod:]:
        out.append(rem)
    return out


# Physical/compositional profiles. "avian" is the original generator (unchanged). "mammal" is an independent
# non-avian, large-genome-architecture profile: no 75%-GC microchromosome isochore (max 52% GC), 5-12x longer
# introns/intergenic flanks, giant (>80 kb) UCE-bearing introns, and LINE-length (0.3-6 kb) lineage TEs.
PROFILES = {
    "avian":  dict(n_macro=28, n_micro=14, macro_gc=0.43, micro_gc=0.75, flank=(900, 1800),  intron=(450, 1900),
                   giant_side=(1200, 2400), te=(180, 420)),
    "mammal": dict(n_macro=14, n_micro=6,  macro_gc=0.41, micro_gc=0.52, flank=(6000, 15000), intron=(2500, 22000),
                   giant_side=(40000, 90000), te=(300, 6000)),
}


def generate_dataset(out_dir: Path, seed: int = 20260401, profile: str = "avian"):
    PF = PROFILES[profile]
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    fa_dir = out_dir / "genomes"
    fa_dir.mkdir(parents=True, exist_ok=True)

    next_hid = [1]
    next_priv = [100_000_000]

    def alloc_hids(seq: str, cat: int):
        res = []
        for ch in seq:
            res.append((ch, next_hid[0], 1, cat))
            next_hid[0] += 1
        return res

    def alloc_priv_hid():
        v = next_priv[0]
        next_priv[0] += 1
        return v

    # Per-species chromosome buffers: ChrMacro (~520 kb), ChrMicroGC (~240 kb, 76% GC), ChrDecoy (~90 kb retro-pseudogenes)
    sp_chrs = {sp: {"ChrMacro": [], "ChrMicroGC": [], "ChrDecoy": []} for sp, _, _ in SPECIES}
    single_exon_frags = {sp: [] for sp, _, _ in SPECIES}
    retro_sources = []  # store spliced mRNAs to retrotranspose into ChrDecoy!

    def evolve_block_on_tree(root_blocks, tree_idx: int, gc: float):
        """root_blocks is a list of `(kind, params, atoms)` evolved jointly along `ILS_TREES[tree_idx]`."""
        node_state = {"ROOT": root_blocks}
        for par, ch, bl in ILS_TREES[tree_idx]:
            src = node_state[par]
            dst = []
            for kind, prm, atms in src:
                if kind == "NEUTRAL":
                    ev = mutate_hky_cpg(rng, atms, bl, 1.35, gc, 0.14, alloc_priv_hid, 0)
                    # Inject independent non-homologous transposon insertions (180..420 bp) on internal/terminal branches!
                    if len(ev) > 400 and rng.random() < min(0.45, bl * 2.8):
                        ins_pos = rng.randint(120, len(ev) - 120)
                        te_len = rng.randint(*PF["te"])
                        te_seq = rand_dna(rng, te_len, gc)
                        te_atoms = [(c, alloc_priv_hid(), 1, 8) for c in te_seq]
                        ev = ev[:ins_pos] + te_atoms + ev[ins_pos:]
                    dst.append((kind, prm, ev))
                elif kind == "SPLICE":
                    # Preserve canonical GT..AG / GC..AG splice dinucleotides with 98% conservation
                    ev = list(atms)
                    if rng.random() < bl * 0.08:
                        ev = mutate_hky_cpg(rng, atms, bl, 0.2, gc, 0.0, alloc_priv_hid, prm)
                    dst.append((kind, prm, ev))
                elif kind == "UCE_CORE":
                    ev = mutate_hky_cpg(rng, atms, bl, 0.04, gc, 0.002, alloc_priv_hid, prm)
                    dst.append((kind, prm, ev))
                elif kind == "UCE_FLANK":
                    ev = mutate_hky_cpg(rng, atms, bl, prm["rate"], gc, 0.04, alloc_priv_hid, prm["cat"])
                    dst.append((kind, prm, ev))
                elif kind == "EXON":
                    ev = mutate_coding_exon(rng, atms, bl, prm["omega"], gc, alloc_priv_hid)
                    dst.append((kind, prm, ev))
            node_state[ch] = dst
        return {sp: node_state[sp] for sp, _, _ in SPECIES}

    # 1. Build 28 rich multi-exon gene + intronic-UCE + tandem-duplication + inversion loci on ChrMacro (43% GC)
    #    and 14 high-GC (76% GC) micro-exon/UCE loci on ChrMicroGC!
    for chr_name, n_loci, base_gc in [("ChrMacro", PF["n_macro"], PF["macro_gc"]), ("ChrMicroGC", PF["n_micro"], PF["micro_gc"])]:
        is_micro_chr = (chr_name == "ChrMicroGC")
        for lid in range(n_loci):
            # Sample MSC gene tree (45% ILS discordance!)
            t_idx = rng.choices([0, 1, 2], weights=[0.55, 0.25, 0.20])[0]
            cat_ex = 4 if is_micro_chr else 2
            cat_uce = 4 if is_micro_chr else 1

            blocks = []
            blocks.append(("NEUTRAL", 0, alloc_hids(rand_dna(rng, rng.randint(*PF["flank"]), base_gc), 0)))

            n_exons = rng.randint(4, 7)
            gene_exon_blocks_idx = []
            for ex_i in range(n_exons):
                # Include genuine micro-exons (15..36 bp = 5..12 codons)!
                if ex_i in (1, 2) and rng.random() < 0.42:
                    n_cod = rng.randint(5, 12)
                    this_cat = 3
                    omega = 0.08
                else:
                    n_cod = rng.randint(24, 62)
                    this_cat = cat_ex
                    omega = rng.uniform(0.08, 0.28)
                ex_seq = rand_orf_codons(rng, n_cod, base_gc)
                gene_exon_blocks_idx.append(len(blocks))
                blocks.append(("EXON", {"omega": omega, "is_micro_ex": (this_cat == 3)}, alloc_hids(ex_seq, this_cat)))

                if ex_i + 1 < n_exons:
                    donor = "GT" if rng.random() < 0.92 else "GC"
                    blocks.append(("SPLICE", this_cat, alloc_hids(donor, this_cat)))
                    # Every 3rd gene has a giant intron containing an endogenous volcano UCE!
                    if ex_i == 1 and (lid % 3 == 0):
                        blocks.append(("NEUTRAL", 0, alloc_hids(rand_dna(rng, rng.randint(*PF["giant_side"]), base_gc), 0)))
                        blocks.append(("UCE_FLANK", {"rate": 0.42, "cat": cat_uce}, alloc_hids(rand_dna(rng, 380, base_gc), cat_uce)))
                        blocks.append(("UCE_CORE", cat_uce, alloc_hids(rand_dna(rng, rng.randint(140, 240), base_gc), cat_uce)))
                        blocks.append(("UCE_FLANK", {"rate": 0.42, "cat": cat_uce}, alloc_hids(rand_dna(rng, 380, base_gc), cat_uce)))
                        blocks.append(("NEUTRAL", 0, alloc_hids(rand_dna(rng, rng.randint(*PF["giant_side"]), base_gc), 0)))
                    else:
                        blocks.append(("NEUTRAL", 0, alloc_hids(rand_dna(rng, rng.randint(*PF["intron"]), base_gc), 0)))
                    blocks.append(("SPLICE", this_cat, alloc_hids("AG", this_cat)))

            blocks.append(("NEUTRAL", 0, alloc_hids(rand_dna(rng, rng.randint(*PF["flank"]), base_gc), 0)))

            sp_evolved = evolve_block_on_tree(blocks, t_idx, base_gc)

            # Save spliced mRNA of 8 distinct genes to synthesize lineage-specific retrotransposed pseudogenes!
            if not is_micro_chr and lid in (1, 5, 9, 12, 16, 20, 23, 26):
                donor_sp = SPECIES[len(retro_sources) % len(SPECIES)][0]
                mrna_atoms = []
                for bi in gene_exon_blocks_idx:
                    for b, hid, st, _ in sp_evolved[donor_sp][bi][2]:
                        # Negative hid marks retro-pseudogene decoy copy derived from ancestral hid!
                        mrna_atoms.append((b, -hid, st, 9))
                retro_sources.append((donor_sp, mrna_atoms))

            # Tandem 1-to-2 gene duplication on loci (4, 13, 22) in Passeriformes (`SpC_passer1`, `SpD_passer_dr`) or `SpE_raptor`!
            is_tandem_dup = (not is_micro_chr and lid in (4, 13, 22))
            # Multi-scale inversion on loci (7, 18) on ChrMacro and locus 5 on ChrMicroGC!
            is_inv_locus = ((not is_micro_chr and lid in (7, 18)) or (is_micro_chr and lid == 5))

            for sp, _, is_dr in SPECIES:
                flat = []
                for _, _, atms in sp_evolved[sp]:
                    flat.extend(atms)

                if is_tandem_dup and sp in ("SpC_passer1", "SpD_passer_dr", "SpE_raptor"):
                    # Evolve a second tandem paralog/co-ortholog copy (`d ~ 0.05`) right next to copy 1 (preserving TRUE hid with cat=5!)
                    dup_copy = []
                    for kind, prm, atms in sp_evolved[sp]:
                        if kind == "EXON":
                            ev2 = mutate_coding_exon(rng, [(b, hid, st, 5) for (b, hid, st, _) in atms], 0.045, 0.22, base_gc, alloc_priv_hid)
                            dup_copy.extend(ev2)
                        else:
                            ev2 = mutate_hky_cpg(rng, atms, 0.055, 1.2, base_gc, 0.10, alloc_priv_hid, 0)
                            dup_copy.extend(ev2)
                    spacer = [(c, alloc_priv_hid(), 1, 0) for c in rand_dna(rng, 650, base_gc)]
                    flat = flat + spacer + dup_copy

                if is_inv_locus and sp in ("SpC_passer1", "SpD_passer_dr", "SpE_raptor"):
                    flat = [(b, hid, st, 6 if cat in (1, 2, 3, 4) else cat) for (b, hid, st, cat) in revcomp_atoms(flat)]

                # Carve out single-exon short draft contigs (`240..620 bp`) in draft assemblies `SpD_passer_dr` & `SpH_turkey_dr`!
                if is_dr and (lid % 4 == 1) and len(gene_exon_blocks_idx) >= 4:
                    # Extract middle exon + short intronic flanks as an unplaced short contig, leaving `100-N` scaffold gap!
                    target_bi = gene_exon_blocks_idx[2]
                    off = sum(len(sp_evolved[sp][b_i][2]) for b_i in range(target_bi))
                    elen = len(sp_evolved[sp][target_bi][2])
                    c_lo = max(0, off - 140)
                    c_hi = min(len(flat), off + elen + 140)
                    if c_hi - c_lo >= 200 and not is_inv_locus and not is_tandem_dup:
                        frag = [(b, hid, st, 7 if cat in (2, 3, 4) else cat) for (b, hid, st, cat) in flat[c_lo:c_hi]]
                        if rng.random() < 0.5:
                            frag = revcomp_atoms(frag)
                        single_exon_frags[sp].append(frag)
                        n_gap = [("N", 0, 1, 0) for _ in range(120)]
                        flat = flat[:c_lo] + n_gap + flat[c_hi:]

                sp_chrs[sp][chr_name].extend(flat)

    # 2. Populate `ChrDecoy` (`~55 kb`) in each species with random non-homologous background +
    #    DISTINCT lineage-specific intron-collapsed retrotransposed pseudogenes (each mRNA retrotransposed
    #    independently into 1 specific species + 1 non-colinear distant decoy so its temptation is aligning
    #    intronless cDNA to the spliced parent gene on `ChrMacro`, NOT fake 8-way colinear `ChrDecoy` synteny!)
    for sp_idx, (sp, _, _) in enumerate(SPECIES):
        dec = [(c, alloc_priv_hid(), 1, 0) for c in rand_dna(rng, rng.randint(9000, 14000), 0.44)]
        # Each species receives its own lineage-specific retro-pseudogene (`sp_idx`) plus a second shuffled one in reverse order
        assigned = [sp_idx % len(retro_sources), (len(retro_sources) - 1 - (sp_idx * 3) % len(retro_sources))]
        if assigned[1] == assigned[0]:
            assigned = [assigned[0]]
        for r_i in assigned:
            _, mrna = retro_sources[r_i]
            mut_ps = mutate_hky_cpg(rng, mrna, 0.035, 1.0, 0.44, 0.015, alloc_priv_hid, 9)
            poly_a = [("A", alloc_priv_hid(), 1, 9) for _ in range(22)]
            flank = [(c, alloc_priv_hid(), 1, 0) for c in rand_dna(rng, rng.randint(11000, 18000), 0.44)]
            chunk = mut_ps + poly_a
            if rng.random() < 0.5:
                chunk = revcomp_atoms(chunk)
            dec.extend(chunk)
            dec.extend(flank)
        sp_chrs[sp]["ChrDecoy"] = dec

    # 3. Write FASTA files (also splitting draft `ChrMacro` into ~18–45 kb scaffolds) and serialize exact ground-truth oracle!
    oracle = {"species": [], "contigs": {}}
    seqfile_lines = []
    for sp, clade, is_dr in SPECIES:
        oracle["species"].append({"name": sp, "clade": clade, "is_draft": is_dr})
        fa_path = fa_dir / f"{sp}.fa"
        seqfile_lines.append(f"{sp}\t{fa_path}\n")
        ctg_dict = {}

        with open(fa_path, "w") as out_fa:
            for cname in ["ChrMacro", "ChrMicroGC", "ChrDecoy"]:
                atms = sp_chrs[sp][cname]
                if is_dr and cname == "ChrMacro":
                    pos = 0
                    scaf_i = 0
                    while pos < len(atms):
                        slen = rng.randint(16000, 42000)
                        sub = atms[pos: min(len(atms), pos + slen)]
                        pos += slen + rng.randint(40, 180)  # realistic unsequenced inter-scaffold dropout
                        if len(sub) < 400:
                            continue
                        if rng.random() < 0.45:
                            sub = revcomp_atoms(sub)
                        snm = f"{cname}_scaf{scaf_i}"
                        scaf_i += 1
                        seq_s = "".join(x[0] for x in sub)
                        out_fa.write(f">{snm}\n{seq_s}\n")
                        ctg_dict[snm] = ([x[1] for x in sub], [x[2] for x in sub], [x[3] for x in sub])
                else:
                    seq_s = "".join(x[0] for x in atms)
                    out_fa.write(f">{cname}\n{seq_s}\n")
                    ctg_dict[cname] = ([x[1] for x in atms], [x[2] for x in atms], [x[3] for x in atms])

            for fi, frag in enumerate(single_exon_frags[sp]):
                fnm = f"UnplacedExonFrag_{fi}"
                seq_s = "".join(x[0] for x in frag)
                out_fa.write(f">{fnm}\n{seq_s}\n")
                ctg_dict[fnm] = ([x[1] for x in frag], [x[2] for x in frag], [x[3] for x in frag])

        oracle["contigs"][sp] = ctg_dict

    (out_dir / "sim_v4_ils.seqfile").write_writelines(seqfile_lines) if hasattr(Path, "write_writelines") else (out_dir / "sim_v4_ils.seqfile").write_text("".join(seqfile_lines))
    with open(out_dir / "oracle.json", "w") as f:
        json.dump(oracle, f)
    print(f"[sim_v4_ils] Generated 8-species MSC+ILS+Duplication+RetroPseudogene+Bubble benchmark -> {out_dir}")


def evaluate_maf(out_dir: Path, maf_path: Path):
    oracle = json.loads((out_dir / "oracle.json").read_text())
    ctgs = oracle["contigs"]

    # Build true homologous pair counts by category across all unordered species pairs `(sp1 < sp2)`!
    # An atom `(sp, ctg, pos)` with `hid > 0` and `hid < 100_000_000` is ancestrally homologous to every atom in
    # another species sharing the same `hid` with matching relative orientation!
    hid_occurrences = collections.defaultdict(list)
    for sp, mp in ctgs.items():
        for cnm, (hids, sts, cats) in mp.items():
            for pos, (h, st, cat) in enumerate(zip(hids, sts, cats)):
                if 0 < h < 100_000_000:
                    hid_occurrences[h].append((sp, cnm, pos, st, cat))

    true_tot = collections.Counter()
    for h, occs in hid_occurrences.items():
        m = len(occs)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                if occs[i][0] == occs[j][0]:
                    continue
                c_max = max(occs[i][4], occs[j][4])
                true_tot["all"] += 1
                true_tot[f"cat_{c_max}"] += 1
                if occs[i][0] == "SpF_parrot_lb" or occs[j][0] == "SpF_parrot_lb":
                    true_tot["long_branch_parrot"] += 1

    pred_tot = collections.Counter()
    tp_tot = collections.Counter()
    nonhom_bubble_fp = 0
    nonhom_bubble_exposed = 0
    retro_pseudogene_fp = 0
    cds_pairs_total = 0

    # Deduplicate predicted base pairs `((spA, ctgA, posA), (spB, ctgB, posB))` so multi-block overlap can't inflate recall!
    seen_pairs = set()

    def flush_block(rows):
        nonlocal nonhom_bubble_fp, retro_pseudogene_fp, cds_pairs_total, nonhom_bubble_exposed
        if len(rows) < 2:
            return
        ncols = len(rows[0][4])
        col_coords = [[] for _ in range(ncols)]
        for sp, cnm, fs, minus, text in rows:
            if sp not in ctgs or cnm not in ctgs[sp] or len(text) != ncols:
                continue
            hids, sts, cats = ctgs[sp][cnm]
            clen = len(hids)
            p = (fs + sum(1 for ch in text if ch != '-') - 1) if minus else fs
            step = -1 if minus else 1
            for c_i, ch in enumerate(text):
                if ch == '-':
                    continue
                if 0 <= p < clen:
                    col_coords[c_i].append((sp, cnm, p, -1 if minus else 1, hids[p], sts[p], cats[p]))
                p += step

        for entries in col_coords:
            k = len(entries)
            if k < 2:
                continue
            for i in range(k):
                sp1, c1, p1, m1, h1, s1, cat1 = entries[i]
                for j in range(i + 1, k):
                    sp2, c2, p2, m2, h2, s2, cat2 = entries[j]
                    if sp1 == sp2:
                        continue
                    a = (sp1, c1, p1, m1, h1, s1, cat1)
                    b = (sp2, c2, p2, m2, h2, s2, cat2)
                    if a[0] > b[0]:
                        a, b = b, a
                    pkey = (a[0], a[1], a[2], b[0], b[1], b[2])
                    if pkey in seen_pairs:
                        continue
                    seen_pairs.add(pkey)

                    pred_tot["all"] += 1
                    c_max = max(a[6], b[6])
                    pred_tot[f"cat_{c_max}"] += 1
                    if a[0] == "SpF_parrot_lb" or b[0] == "SpF_parrot_lb":
                        pred_tot["long_branch_parrot"] += 1

                    # Check non-homologous transposon bubble over-alignment (`cat == 8`)!
                    if a[6] == 8 or b[6] == 8:
                        nonhom_bubble_fp += 1

                    # Check retrotransposed pseudogene decoy (`cat == 9` or negative hid)!
                    if a[4] < 0 or b[4] < 0 or a[6] == 9 or b[6] == 9:
                        retro_pseudogene_fp += 1
                    if a[6] in (2, 3, 4, 5, 7, 9) or b[6] in (2, 3, 4, 5, 7, 9):
                        cds_pairs_total += 1

                    # Exact homology + relative strand check!
                    if 0 < a[4] < 100_000_000 and a[4] == b[4]:
                        rel_aln = a[3] * b[3]
                        rel_tru = a[5] * b[5]
                        if rel_aln == rel_tru:
                            tp_tot["all"] += 1
                            tp_tot[f"cat_{c_max}"] += 1
                            if a[0] == "SpF_parrot_lb" or b[0] == "SpF_parrot_lb":
                                tp_tot["long_branch_parrot"] += 1

    rows = []
    with open(maf_path) as f:
        for ln in f:
            if not ln.strip() or ln.startswith("a"):
                flush_block(rows)
                rows = []
            elif ln.startswith("s ") or ln.startswith("s\t"):
                parts = ln.split(None, 6)
                if len(parts) < 7 or "." not in parts[1]:
                    continue
                sp, cnm = parts[1].split(".", 1)
                if sp.startswith("_ANC"):
                    continue
                st_pos, sz, strand, src_sz = int(parts[2]), int(parts[3]), parts[4], int(parts[5])
                minus = (strand == "-")
                fs = (src_sz - st_pos - sz) if minus else st_pos
                rows.append((sp, cnm, fs, minus, parts[6].strip()))
    flush_block(rows)

    def calc_prf(key):
        tp = tp_tot[key]
        pr = pred_tot[key]
        tr = true_tot[key]
        p = 100.0 * tp / pr if pr else 100.0
        r = 100.0 * tp / tr if tr else 100.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        return {"true": tr, "pred": pr, "tp": tp, "precision_pct": round(p, 3), "recall_pct": round(r, 3), "f1_pct": round(f1, 3)}

    res = {
        "all_columns": calc_prf("all"),
        "uce_volcano": calc_prf("cat_1"),
        "coding_exon_1to1": calc_prf("cat_2"),
        "micro_exon_15_36bp": calc_prf("cat_3"),
        "high_gc75_microchrom": calc_prf("cat_4"),
        "tandem_1tomany_co_ortholog": calc_prf("cat_5"),
        "inversion_loci": calc_prf("cat_6"),
        "single_exon_draft_contigs": calc_prf("cat_7"),
        "long_branch_parrot": calc_prf("long_branch_parrot"),
        "non_homologous_bubble_overaligned_pairs": nonhom_bubble_fp,
        "non_homologous_overalign_rate_pct": round(100.0 * nonhom_bubble_fp / max(1, pred_tot["all"]), 4),
        "retro_pseudogene_fdr_pairs": retro_pseudogene_fp,
        "retro_pseudogene_fdr_pct": round(100.0 * retro_pseudogene_fp / max(1, cds_pairs_total), 4),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", help="Output directory to generate sim_v4_ils")
    ap.add_argument("--profile", default="avian", choices=sorted(PROFILES.keys()))
    ap.add_argument("--seed", type=int, default=20260401)
    ap.add_argument("--eval", nargs=2, metavar=("SIM_DIR", "MAF_PATH"), help="Evaluate MAF against sim_v4_ils oracle")
    args = ap.parse_args()
    if args.generate:
        generate_dataset(Path(args.generate), seed=args.seed, profile=args.profile)
    if args.eval:
        rep = evaluate_maf(Path(args.eval[0]), Path(args.eval[1]))
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
