#!/usr/bin/env python3
"""
Exports the 100% exact single-nucleotide ancestral homology table (`HomologyAtomID`)
for Dataset S1 (`S1-10sp`) by replaying the exact deterministic evolutionary RNG
(`random.Random(20261129)`) from `sim_avian_radiation.py` and verifying byte-for-byte
identity against `data/sim_s1/genomes/*.fa`.

Binary output (`s1_10sp_atoms.bin`):
  Magic: "S1AT" (4 bytes), uint32 n_species (10), uint32 max_atom_id
  Per species:
    uint16 name_len, char[name_len], uint32 n_contigs
    Per contig:
      uint16 ctg_len_str, char[ctg_len_str], uint32 seq_len
      Per base [0 .. seq_len):
        uint32 atom_id    (0 = non-orthologous / Decoy)
        int8   orient     (+1 or -1 relative to ancestral creation strand)
        uint8  feat_cat   (0=NEUTRAL, 1=UCE, 2=EXON_POS12, 3=EXON_WOBBLE3,
                           4=CNEE_MACRO, 5=CNEE_MICRO_GC61, 6=CLADE_NOVEL, 7=DECOY)
        uint8  orig_inv   (1 if locus inverted in G/N2/N3, else 0)
        uint8  pad
"""

import os
import random
import struct
import sys
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import sim_avian_radiation as sim

SELECTED_10 = [
    "G1_chicken", "G2_duck",
    "P1_ostrich", "P2_emu",
    "N1a_finch", "N1b_tit", "N1c_warbler_draft",
    "N2a_peregrine", "N2b_saker",
    "N3a_hummingbird",
]

FEAT_NEUTRAL     = 0
FEAT_UCE         = 1
FEAT_EXON_POS12  = 2
FEAT_EXON_WOB3   = 3
FEAT_CNEE_MACRO  = 4
FEAT_CNEE_MICRO  = 5
FEAT_CLADE_NOVEL = 6
FEAT_DECOY       = 7


class AtomAllocator:
    def __init__(self) -> None:
        self.next_id = 1

    def alloc_range(self, n: int) -> List[int]:
        s = self.next_id
        self.next_id += n
        return list(range(s, s + n))

    def alloc_one(self) -> int:
        v = self.next_id
        self.next_id += 1
        return v


def evolve_with_atoms(
    anc_seq: str,
    anc_atoms: List[int],
    anc_cats: List[int],
    default_ins_cat: int,
    branch_len: float,
    rate_mult: float,
    ts_tv: float,
    indel_rate: float,
    is_coding_exon: bool,
    rng: random.Random,
    alloc: AtomAllocator,
) -> Tuple[str, List[int], List[int]]:
    """Bit-identical RNG consumption to `sim.evolve_segment`, propagating exact HomologyAtomIDs."""
    base_p = 1.0 - pow(2.718281828, -branch_len * rate_mult)
    ts_prob = ts_tv / (ts_tv + 1.0)
    exon_ts_prob = 4.6 / 5.6
    out_chars: List[str] = []
    out_atoms: List[int] = []
    out_cats: List[int] = []
    i = 0
    n = len(anc_seq)
    while i < n:
        if indel_rate > 0 and rng.random() < base_p * indel_rate:
            del_len = 3 if is_coding_exon else rng.choices([1, 2, 3, 4, 6, 9], weights=[40, 25, 15, 10, 6, 4])[0]
            i += min(del_len, n - i)
            continue
        if indel_rate > 0 and rng.random() < base_p * indel_rate:
            ins_len = 3 if is_coding_exon else rng.choices([1, 2, 3, 4, 6, 9], weights=[40, 25, 15, 10, 6, 4])[0]
            for k in range(ins_len):
                out_chars.append(rng.choice(sim.BASES))
                out_atoms.append(alloc.alloc_one())
                if is_coding_exon:
                    out_cats.append(FEAT_EXON_POS12 if (k % 3) < 2 else FEAT_EXON_WOB3)
                else:
                    out_cats.append(default_ins_cat)

        b = anc_seq[i].upper()
        if is_coding_exon:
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

        if b in sim.BASES and rng.random() < local_p:
            b = sim.TRANSITION[b] if rng.random() < cur_ts else rng.choice(sim.TRANSVERSIONS[b])
        out_chars.append(b)
        out_atoms.append(anc_atoms[i])
        out_cats.append(anc_cats[i])
        i += 1
    return "".join(out_chars), out_atoms, out_cats


def read_fasta_records(path: str) -> List[Tuple[str, str]]:
    recs = []
    nm, buf = None, []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if nm is not None:
                    recs.append((nm, "".join(buf)))
                nm = ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln)
    if nm is not None:
        recs.append((nm, "".join(buf)))
    return recs


def generate_and_export(out_bin_path: str) -> None:
    rng = random.Random(20261129)
    alloc = AtomAllocator()
    s1_dir = os.path.join(ROOT, "data", "sim_s1")
    gen_dir = os.path.join(s1_dir, "genomes")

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

    cr1_families = [sim.random_seq(420, 0.48, rng) for _ in range(4)]
    macro_loci = sim.build_chromosome_loci("ChrMacro", n_landmarks=52, avg_box=14500, rng=rng)
    micro_loci = sim.build_chromosome_loci("ChrMicro", n_landmarks=22, avg_box=12500, rng=rng)
    all_loci = macro_loci + micro_loci

    per_sp_seq: Dict[str, Dict[str, str]] = {sp: {} for sp, _, _ in species_list}
    per_sp_atoms: Dict[str, Dict[str, List[int]]] = {sp: {} for sp, _, _ in species_list}
    per_sp_cats: Dict[str, Dict[str, List[int]]] = {sp: {} for sp, _, _ in species_list}

    for loc in all_loci:
        is_micro = loc.chrom == "ChrMicro"
        is_exon = loc.feature_type == "TIER1_EXON"
        gc = 0.61 if is_micro else 0.41
        ts_tv = 3.8 if is_micro else 2.6
        chrom_mult = 1.42 if is_micro else 1.0
        eff_mult = loc.rate_mult * chrom_mult

        root_seq = sim.random_seq(loc.length, gc, rng)
        if loc.feature_type == "NEUTRAL" and loc.length > 900 and rng.random() < 0.18:
            fam = rng.choice(cr1_families)
            cr1_copy, _ = sim.evolve_segment(fam, 0.14, 1.0, ts_tv, 0.03, False, rng)
            ins_pos = rng.randint(100, loc.length - 100)
            root_seq = root_seq[:ins_pos] + cr1_copy + root_seq[ins_pos:]

        if loc.feature_type in ("TIER1_UCE", "TIER1_EXON"):
            sim.evolve_segment(root_seq, 0.025, 1.0, ts_tv, 0.0, is_exon, rng)

        if loc.feature_type == "TIER1_UCE":
            default_cat = FEAT_UCE
            root_cats = [FEAT_UCE] * len(root_seq)
        elif loc.feature_type == "TIER1_EXON":
            default_cat = FEAT_EXON_POS12
            root_cats = [FEAT_EXON_POS12 if (k % 3) < 2 else FEAT_EXON_WOB3 for k in range(len(root_seq))]
        elif loc.feature_type == "TIER2_CNEE":
            default_cat = FEAT_CNEE_MICRO if is_micro else FEAT_CNEE_MACRO
            root_cats = [default_cat] * len(root_seq)
        elif loc.feature_type == "CLADE_NOVEL":
            default_cat = FEAT_CLADE_NOVEL
            root_cats = [FEAT_CLADE_NOVEL] * len(root_seq)
        else:
            default_cat = FEAT_NEUTRAL
            root_cats = [FEAT_NEUTRAL] * len(root_seq)

        root_atoms = alloc.alloc_range(len(root_seq))

        if loc.feature_type == "CLADE_NOVEL":
            for sp, cl, _ in species_list:
                if cl != loc.novel_clade:
                    per_sp_seq[sp][loc.locus_id] = ""
                    per_sp_atoms[sp][loc.locus_id] = []
                    per_sp_cats[sp][loc.locus_id] = []
                else:
                    leaf_bl = 0.05 if cl == "G" else 0.035
                    s_l, a_l, c_l = evolve_with_atoms(
                        root_seq, root_atoms, root_cats, default_cat, leaf_bl, eff_mult, ts_tv, loc.indel_rate, False, rng, alloc
                    )
                    per_sp_seq[sp][loc.locus_id] = s_l
                    per_sp_atoms[sp][loc.locus_id] = a_l
                    per_sp_cats[sp][loc.locus_id] = c_l
            continue

        anc_P_s, anc_P_a, anc_P_c = evolve_with_atoms(root_seq, root_atoms, root_cats, default_cat, 0.16, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
        anc_Ng_s, anc_Ng_a, anc_Ng_c = evolve_with_atoms(root_seq, root_atoms, root_cats, default_cat, 0.05, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)

        for sp_nm, bl in [("P1_ostrich", 0.042), ("P2_emu", 0.045)]:
            s_l, a_l, c_l = evolve_with_atoms(anc_P_s, anc_P_a, anc_P_c, default_cat, bl, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            per_sp_seq[sp_nm][loc.locus_id] = s_l
            per_sp_atoms[sp_nm][loc.locus_id] = a_l
            per_sp_cats[sp_nm][loc.locus_id] = c_l

        anc_G_s, anc_G_a, anc_G_c = evolve_with_atoms(anc_Ng_s, anc_Ng_a, anc_Ng_c, default_cat, 0.11, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
        for sp_nm, bl in [("G1_chicken", 0.055), ("G2_duck", 0.060)]:
            s_l, a_l, c_l = evolve_with_atoms(anc_G_s, anc_G_a, anc_G_c, default_cat, bl, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            per_sp_seq[sp_nm][loc.locus_id] = s_l
            per_sp_atoms[sp_nm][loc.locus_id] = a_l
            per_sp_cats[sp_nm][loc.locus_id] = c_l

        anc_Neo_s, anc_Neo_a, anc_Neo_c = evolve_with_atoms(anc_Ng_s, anc_Ng_a, anc_Ng_c, default_cat, 0.05, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
        anc_int_s, anc_int_a, anc_int_c = evolve_with_atoms(anc_Neo_s, anc_Neo_a, anc_Neo_c, default_cat, 0.035, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)

        clade_ancs = {}
        if loc.ils_topo == 0:
            clade_ancs["N1"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.065, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N2"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.060, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N3"] = evolve_with_atoms(anc_Neo_s, anc_Neo_a, anc_Neo_c, default_cat, 0.115, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
        elif loc.ils_topo == 1:
            clade_ancs["N1"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.065, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N3"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.085, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N2"] = evolve_with_atoms(anc_Neo_s, anc_Neo_a, anc_Neo_c, default_cat, 0.095, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
        else:
            clade_ancs["N2"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.060, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N3"] = evolve_with_atoms(anc_int_s, anc_int_a, anc_int_c, default_cat, 0.085, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            clade_ancs["N1"] = evolve_with_atoms(anc_Neo_s, anc_Neo_a, anc_Neo_c, default_cat, 0.095, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)

        clade_members = {
            "N1": [("N1a_finch", 0.012), ("N1b_tit", 0.016), ("N1c_warbler_draft", 0.022), ("N1d_sparrow_draft", 0.025)],
            "N2": [("N2a_peregrine", 0.007), ("N2b_saker", 0.008), ("N2c_kestrel_draft", 0.020), ("N2d_merlin_draft", 0.022)],
            "N3": [("N3a_hummingbird", 0.018), ("N3b_swift", 0.024), ("N3c_nightjar_draft", 0.030), ("N3d_owlet_draft", 0.032)],
        }
        for cl, members in clade_members.items():
            cs, ca, cc = clade_ancs[cl]
            sab_s, sab_a, sab_c = evolve_with_atoms(cs, ca, cc, default_cat, 0.018, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            scd_s, scd_a, scd_c = evolve_with_atoms(cs, ca, cc, default_cat, 0.020, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
            for idx_m, (sp_name, bl_leaf) in enumerate(members):
                ps, pa, pc = (sab_s, sab_a, sab_c) if idx_m < 2 else (scd_s, scd_a, scd_c)
                sl, al, cl_cat = evolve_with_atoms(ps, pa, pc, default_cat, bl_leaf, eff_mult, ts_tv, loc.indel_rate, is_exon, rng, alloc)
                per_sp_seq[sp_name][loc.locus_id] = sl
                per_sp_atoms[sp_name][loc.locus_id] = al
                per_sp_cats[sp_name][loc.locus_id] = cl_cat

    def find_lm_idx(loci_list, lm_num: int) -> int:
        for idx, x in enumerate(loci_list):
            if x.locus_id.endswith(f"EXON{lm_num:03d}") or x.locus_id.endswith(f"UCE{lm_num:03d}"):
                return idx
        return 0

    inv1_s, inv1_e = find_lm_idx(macro_loci, 12), find_lm_idx(macro_loci, 16)
    inv2_s, inv2_e = find_lm_idx(macro_loci, 31) + 1, find_lm_idx(macro_loci, 32) - 1
    inv3_s, inv3_e = find_lm_idx(micro_loci, 7), find_lm_idx(micro_loci, 9)

    exported_species = {}
    for sp, cl, is_draft in species_list:
        ctg_entries = []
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

            full_seq_parts = []
            full_atoms: List[int] = []
            full_orients: List[int] = []
            full_cats: List[int] = []
            full_invs: List[int] = []

            for loc, st in ordered:
                s = per_sp_seq[sp][loc.locus_id]
                if not s:
                    continue
                a = per_sp_atoms[sp][loc.locus_id]
                c = per_sp_cats[sp][loc.locus_id]
                inv_flag = 1 if st == "-" else 0
                if st == "-":
                    s = sim.revcomp(s)
                    a = list(reversed(a))
                    c = list(reversed(c))
                    ori = [-1] * len(s)
                else:
                    ori = [1] * len(s)
                full_seq_parts.append(s)
                full_atoms.extend(a)
                full_orients.extend(ori)
                full_cats.extend(c)
                full_invs.extend([inv_flag] * len(s))

            full_seq = "".join(full_seq_parts)
            if not is_draft:
                ctg_entries.append((chrom_name, full_seq, full_atoms, full_orients, full_cats, full_invs))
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
                    scaf_a = full_atoms[pos : pos + chunk_l]
                    scaf_o = full_orients[pos : pos + chunk_l]
                    scaf_c = full_cats[pos : pos + chunk_l]
                    scaf_i = full_invs[pos : pos + chunk_l]
                    flip_scaf = rng.random() < 0.35
                    scaf_name = f"{chrom_name}_scaf{scaf_id:03d}"
                    if flip_scaf:
                        scaf_seq = sim.revcomp(scaf_seq)
                        scaf_a = list(reversed(scaf_a))
                        scaf_o = [-x for x in reversed(scaf_o)]
                        scaf_c = list(reversed(scaf_c))
                        scaf_i = list(reversed(scaf_i))
                    ctg_entries.append((scaf_name, scaf_seq, scaf_a, scaf_o, scaf_c, scaf_i))
                    pos += chunk_l
                    scaf_id += 1

        decoy = list(sim.random_seq(150000, 0.50, rng))
        for p_ins in (25000, 75000, 120000):
            fam = rng.choice(cr1_families)
            c_mut, _ = sim.evolve_segment(fam, 0.16, 1.0, 2.8, 0.03, False, rng)
            decoy[p_ins : p_ins + len(c_mut)] = list(c_mut)
        decoy_s = "".join(decoy)
        dlen = len(decoy_s)
        ctg_entries.append(("ChrDecoy", decoy_s, [0] * dlen, [1] * dlen, [FEAT_DECOY] * dlen, [0] * dlen))

        if sp in SELECTED_10:
            # Verify 100% byte-for-byte identity against on-disk FASTA!
            disk_recs = read_fasta_records(os.path.join(gen_dir, f"{sp}.fa"))
            assert len(disk_recs) == len(ctg_entries), f"Contig count mismatch on {sp}"
            for (d_nm, d_seq), (g_nm, g_seq, _, _, _, _) in zip(disk_recs, ctg_entries):
                assert d_nm == g_nm and d_seq == g_seq, f"FASTA mismatch on {sp}:{d_nm}!"
            exported_species[sp] = ctg_entries

    os.makedirs(os.path.dirname(out_bin_path), exist_ok=True)
    with open(out_bin_path, "wb") as fo:
        fo.write(b"S1AT")
        fo.write(struct.pack("<II", len(SELECTED_10), alloc.next_id))
        for sp in SELECTED_10:
            ctgs = exported_species[sp]
            sp_b = sp.encode()
            fo.write(struct.pack("<H", len(sp_b)) + sp_b)
            fo.write(struct.pack("<I", len(ctgs)))
            for c_nm, c_seq, c_a, c_o, c_c, c_i in ctgs:
                cb = c_nm.encode()
                slen = len(c_seq)
                fo.write(struct.pack("<H", len(cb)) + cb)
                fo.write(struct.pack("<I", slen))
                buf = bytearray(slen * 8)
                for idx in range(slen):
                    struct.pack_into("<IbBBB", buf, idx * 8, c_a[idx], c_o[idx], c_c[idx], c_i[idx], 0)
                fo.write(buf)
    print(f"[S1 Exact Atom Oracle] Verified 10/10 FASTAs byte-for-byte! Exported {alloc.next_id - 1} homology atoms -> {out_bin_path}")


if __name__ == "__main__":
    out_p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "sim_s1", "s1_10sp_atoms.bin")
    generate_and_export(out_p)
