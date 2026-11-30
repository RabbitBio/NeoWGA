#!/usr/bin/env python3
"""
Downloads and normalizes 100% aligner-independent external biological ground-truth
annotations for all 10 avian whole genomes in `p3_birds10` (`11.19 Gb`):

1. Official NCBI RefSeq protein-coding CDS annotations across all 10 assemblies:
   - UCSC `ncbiRefSeq.txt.gz`: `galGal6`, `melGal5`, `taeGut2`, `geoFor1`, `melUnd1`
   - NCBI RefSeq `GCF_*_genomic.gff.gz` (+ `assembly_report.txt` for `aquChr2`):
     `cotJap2`, `aquChr2`, `falChe1`, `falPer1`, `ficAlb2`
   Extracts canonical longest complete protein-coding transcript per gene, verifies
   exact contig names & bounds against `data/p3_birds10/data/{sp}.fa.gz`, computes
   exact per-nucleotide biological codon position (0, 1, 2), and identifies strict
   Single-Copy 1-to-1 Orthologous Gene pairs between `galGal6` and each of the 9 birds.

2. UCSC `galGal6` `phastConsElements77way.txt.gz`:
   Independent 77-vertebrate (450 Mya) evolutionary conserved elements, separating
   non-coding Vertebrate CNEs (`score >= 500`) and Ultraconserved Elements (`score >= 700`)
   strictly outside RefSeq exons.

3. UCSC `galGal6` `rmsk.txt.gz`:
   Official RepeatMasker transposon & repeat intervals (CR1 LINE, LTR, DNA, Simple/Low-complexity)
   to audit repeat/transposon over-alignment on novel aligned regions.
"""

import concurrent.futures
import gzip
import json
import os
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

SPECIES = [
    "galGal6", "melGal5", "cotJap2", "aquChr2", "falChe1",
    "falPer1", "ficAlb2", "taeGut2", "geoFor1", "melUnd1",
]

UCSC_REFSEQ_URLS = {
    "galGal6": "https://hgdownload.soe.ucsc.edu/goldenPath/galGal6/database/ncbiRefSeq.txt.gz",
    "melGal5": "https://hgdownload.soe.ucsc.edu/goldenPath/melGal5/database/ncbiRefSeq.txt.gz",
    "taeGut2": "https://hgdownload.soe.ucsc.edu/goldenPath/taeGut2/database/ncbiRefSeq.txt.gz",
    "geoFor1": "https://hgdownload.soe.ucsc.edu/goldenPath/geoFor1/database/ncbiRefSeq.txt.gz",
    "melUnd1": "https://hgdownload.soe.ucsc.edu/goldenPath/melUnd1/database/ncbiRefSeq.txt.gz",
}

NCBI_GFF_URLS = {
    "cotJap2": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/001/577/835/GCF_001577835.2_Coturnix_japonica_2.1/GCF_001577835.2_Coturnix_japonica_2.1_genomic.gff.gz",
    "aquChr2": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/766/835/GCF_000766835.1_Aquila_chrysaetos-1.0.2/GCF_000766835.1_Aquila_chrysaetos-1.0.2_genomic.gff.gz",
    "falChe1": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/337/975/GCF_000337975.1_F_cherrug_v1.0/GCF_000337975.1_F_cherrug_v1.0_genomic.gff.gz",
    "falPer1": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/337/955/GCF_000337955.1_F_peregrinus_v1.0/GCF_000337955.1_F_peregrinus_v1.0_genomic.gff.gz",
    "ficAlb2": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/247/815/GCF_000247815.1_FicAlb1.5/GCF_000247815.1_FicAlb1.5_genomic.gff.gz",
}

EXTRA_URLS = {
    "aquChr2_report.txt": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/766/835/GCF_000766835.1_Aquila_chrysaetos-1.0.2/GCF_000766835.1_Aquila_chrysaetos-1.0.2_assembly_report.txt",
    "galGal6_phastCons77way.txt.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/galGal6/database/phastConsElements77way.txt.gz",
    "galGal6_rmsk.txt.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/galGal6/database/rmsk.txt.gz",
    "galGal6_ncbiRefSeqLink.txt.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/galGal6/database/ncbiRefSeqLink.txt.gz",
    "melUnd1_ncbiRefSeqLink.txt.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/melUnd1/database/ncbiRefSeqLink.txt.gz",
}


def download_file(args: Tuple[str, Path]) -> str:
    url, dst = args
    if dst.exists() and dst.stat().st_size > 10_000:
        return f"[Cached] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)"
    tmp = dst.with_suffix(dst.suffix + ".part")
    subprocess.run(
        ["curl", "-sS", "-fL", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), url],
        check=True,
    )
    if str(dst).endswith(".gz"):
        subprocess.run(["gzip", "-t", str(tmp)], check=True)
    tmp.rename(dst)
    return f"[Fetched] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)"


def scan_fasta_contig_lengths(fa_gz: Path) -> Dict[str, int]:
    lens: Dict[str, int] = {}
    cur = None
    clen = 0
    proc = subprocess.Popen(["gzip", "-dc", str(fa_gz)], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None
    for ln in proc.stdout:
        if ln.startswith(">"):
            if cur is not None:
                lens[cur] = clen
            cur = ln[1:].split()[0]
            clen = 0
        else:
            clen += len(ln.strip())
    if cur is not None:
        lens[cur] = clen
    proc.wait()
    return lens


def is_clean_ortholog_symbol(sym: str) -> bool:
    if not sym:
        return False
    u = sym.upper()
    if u.startswith("LOC1") or u.startswith("LOC7") or u.startswith("LOC4") or u.startswith("ENSGAL"):
        return False
    if "RRNA" in u or u.startswith("TRNA") or u.startswith("MIR") or u.startswith("SNOR"):
        return False
    return True


def clean_refseq_desc(desc: str) -> str:
    d = desc.strip().lower()
    if ", transcript variant" in d:
        d = d.split(", transcript variant", 1)[0].strip()
    if not d or "uncharacterized" in d or d.endswith("-like") or "low quality" in d or "probable " in d:
        return ""
    return d


def build_melund1_tx_symbol_map(gal_link_gz: Path, mel_link_gz: Path) -> Dict[str, str]:
    desc_to_syms = defaultdict(set)
    with gzip.open(gal_link_gz, "rt", errors="ignore") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            sym = p[2].strip().upper()
            desc = clean_refseq_desc(p[3])
            if desc and is_clean_ortholog_symbol(sym):
                desc_to_syms[desc].add(sym)
    unique_desc = {d: next(iter(s)) for d, s in desc_to_syms.items() if len(s) == 1}
    tx_map: Dict[str, str] = {}
    with gzip.open(mel_link_gz, "rt", errors="ignore") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            tx = p[0].strip()
            sym = p[2].strip().upper()
            if is_clean_ortholog_symbol(sym):
                tx_map[tx] = sym
            else:
                desc = clean_refseq_desc(p[3])
                if desc in unique_desc:
                    tx_map[tx] = unique_desc[desc]
    return tx_map


def parse_ucsc_refseq(gz_path: Path, valid_ctgs: Dict[str, int], tx_sym_override: Dict[str, str] = None):
    """
    Returns dict: gene_sym -> list of candidate transcripts `(tot_cds_bp, ctg, strand, [(s, e, frame5), ...])`
    where `frame5` in {0,1,2} is `(5'-cumulative CDS offset of exon start) % 3`.
    """
    by_gene = defaultdict(list)
    with gzip.open(gz_path, "rt", errors="ignore") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 15:
                continue
            # Detect optional `bin` column 0
            off = 1 if (p[0].isdigit() and p[3] in ("+", "-")) else 0
            if len(p) < off + 15:
                continue
            tx_id = p[off + 0]
            ctg = p[off + 1]
            strand = p[off + 2]
            if ctg not in valid_ctgs or strand not in ("+", "-"):
                continue
            cds_s, cds_e = int(p[off + 5]), int(p[off + 6])
            if cds_e <= cds_s:
                continue
            gene_sym = p[off + 11].strip().upper()
            if tx_sym_override and not is_clean_ortholog_symbol(gene_sym):
                gene_sym = tx_sym_override.get(tx_id, gene_sym)
            if not is_clean_ortholog_symbol(gene_sym):
                continue
            if not (tx_id.startswith("NM_") or tx_id.startswith("XM_")):
                continue
            ex_starts = [int(x) for x in p[off + 8].rstrip(",").split(",") if x]
            ex_ends   = [int(x) for x in p[off + 9].rstrip(",").split(",") if x]
            cds_exons = []
            for es, ee in zip(ex_starts, ex_ends):
                cs, ce = max(es, cds_s), min(ee, cds_e)
                if ce > cs and ce <= valid_ctgs[ctg]:
                    cds_exons.append((cs, ce))
            if not cds_exons:
                continue
            # Compute exact deterministic 5'->3' cumulative codon frame (0, 1, 2)
            ordered = cds_exons if strand == "+" else list(reversed(cds_exons))
            tot_cds = sum(ce - cs for cs, ce in ordered)
            if tot_cds < 90 or (tot_cds % 3) != 0:
                continue
            ex_with_frame = []
            cum = 0
            for cs, ce in ordered:
                ex_with_frame.append((cs, ce, cum % 3))
                cum += (ce - cs)
            ex_with_frame.sort(key=lambda x: x[0])
            curated_bonus = 1_000_000 if tx_id.startswith("NM_") else 0
            by_gene[gene_sym].append((curated_bonus + tot_cds, tot_cds, ctg, strand, ex_with_frame))
    return select_canonical_genes(by_gene)


def load_aquchr2_name_map(report_path: Path, valid_ctgs: Dict[str, int]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    with open(report_path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            gb = p[4].strip()
            rs = p[6].strip()
            ucsc = p[9].strip() if len(p) > 9 else ""
            cand_v = gb.replace(".", "v")
            target = None
            for c in (ucsc, cand_v, gb, rs):
                if c in valid_ctgs:
                    target = c
                    break
            if target:
                m[rs] = target
                m[gb] = target
    return m


def parse_ncbi_gff(gz_path: Path, valid_ctgs: Dict[str, int], ctg_alias: Dict[str, str]):
    tx_to_gene: Dict[str, str] = {}
    tx_cds: Dict[str, List[Tuple[str, str, int, int, int]]] = defaultdict(list)

    with gzip.open(gz_path, "rt", errors="ignore") as f:
        for ln in f:
            if not ln or ln.startswith("#"):
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            ftype = p[2]
            if ftype not in ("CDS", "mRNA"):
                continue
            raw_ctg = p[0]
            ctg = raw_ctg if raw_ctg in valid_ctgs else ctg_alias.get(raw_ctg, "")
            if not ctg:
                continue
            s = int(p[3]) - 1  # GFF3 is 1-based inclusive -> 0-based half-open
            e = int(p[4])
            strand = p[6]
            if strand not in ("+", "-") or e <= s or e > valid_ctgs[ctg]:
                continue
            attrs = {}
            for item in p[8].split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    attrs[k] = v
            if ftype == "mRNA":
                tid = attrs.get("ID", "")
                gsym = attrs.get("gene", "").strip().upper()
                if tid and is_clean_ortholog_symbol(gsym):
                    tx_to_gene[tid] = gsym
            elif ftype == "CDS":
                parent = attrs.get("Parent", "")
                gsym = attrs.get("gene", "").strip().upper()
                if not gsym and parent in tx_to_gene:
                    gsym = tx_to_gene[parent]
                if not is_clean_ortholog_symbol(gsym):
                    continue
                if attrs.get("pseudo") == "true":
                    continue
                key = parent if parent else f"{gsym}_{ctg}_{strand}"
                tx_to_gene[key] = gsym
                ph = int(p[7]) if p[7] in ("0", "1", "2") else 0
                tx_cds[key].append((ctg, strand, s, e, ph))

    by_gene = defaultdict(list)
    for key, exons in tx_cds.items():
        gsym = tx_to_gene.get(key, "")
        if not gsym:
            continue
        ctg = exons[0][0]
        strand = exons[0][1]
        if any(x[0] != ctg or x[1] != strand for x in exons):
            continue
        # Deduplicate identical exon intervals
        uniq_ex = sorted({(x[2], x[3]) for x in exons})
        # Check non-overlapping
        clean = []
        for cs, ce in uniq_ex:
            if clean and cs < clean[-1][1]:
                clean = []
                break
            clean.append((cs, ce))
        if not clean:
            continue
        ordered = clean if strand == "+" else list(reversed(clean))
        tot_cds = sum(ce - cs for cs, ce in ordered)
        if tot_cds < 90 or (tot_cds % 3) != 0:
            continue
        ex_with_frame = []
        cum = 0
        for cs, ce in ordered:
            ex_with_frame.append((cs, ce, cum % 3))
            cum += (ce - cs)
        ex_with_frame.sort(key=lambda x: x[0])
        nm_bonus = 1_000_000 if ("NM_" in key or "NP_" in key) else 0
        by_gene[gsym].append((nm_bonus + tot_cds, tot_cds, ctg, strand, ex_with_frame))
    return select_canonical_genes(by_gene)


def select_canonical_genes(by_gene):
    """
    Cluster transcripts of the same symbol by genomic locus (non-overlapping >100kb or different contig = separate copy!).
    If a symbol maps to >=2 distinct genomic loci in the same species, `copy_count >= 2` (excluded from strict 1-to-1 single-copy orthologs,
    kept in `all_genes` so paralogous hits are still detected!).
    """
    out = {}
    for gsym, cands in by_gene.items():
        cands.sort(key=lambda x: x[0], reverse=True)
        loci = []
        for prio, tot_cds, ctg, strand, exs in cands:
            g_lo, g_hi = exs[0][0], exs[-1][1]
            same_locus = False
            for lc in loci:
                if lc[1] == ctg and not (g_hi + 50000 < lc[3] or g_lo > lc[4] + 50000):
                    same_locus = True
                    break
            if not same_locus:
                loci.append((tot_cds, ctg, strand, g_lo, g_hi, exs))
        out[gsym] = {
            "copy_count": len(loci),
            "canonical": loci[0],  # (tot_cds, ctg, strand, g_lo, g_hi, exs)
            "all_loci": loci,
        }
    return out


def main():
    p3_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/user_home/yzk/workspace/research-idea-a6000/data/p3_birds10")
    data_d = p3_root / "data"
    ann_d  = p3_root / "annotations"
    ann_d.mkdir(parents=True, exist_ok=True)

    dl_jobs = []
    for sp, url in UCSC_REFSEQ_URLS.items():
        dl_jobs.append((url, ann_d / f"{sp}_ncbiRefSeq.txt.gz"))
    for sp, url in NCBI_GFF_URLS.items():
        dl_jobs.append((url, ann_d / f"{sp}_genomic.gff.gz"))
    for fn, url in EXTRA_URLS.items():
        dl_jobs.append((url, ann_d / fn))

    print(f"[Annotations] Downloading {len(dl_jobs)} official UCSC/NCBI RefSeq files in parallel...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for msg in ex.map(download_file, dl_jobs):
            print(" ", msg, flush=True)

    print("[Annotations] Scanning exact FASTA contig names & lengths across all 10 p3 genomes...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        ctg_maps_list = list(ex.map(scan_fasta_contig_lengths, [data_d / f"{sp}.fa.gz" for sp in SPECIES]))
    sp_ctg_lens = dict(zip(SPECIES, ctg_maps_list))

    aqu_alias = load_aquchr2_name_map(ann_d / "aquChr2_report.txt", sp_ctg_lens["aquChr2"])
    print(f"  [aquChr2] Mapped {len(aqu_alias)} RefSeq/GenBank scaffold accessions -> KN*v1 contigs", flush=True)
    mel_tx_map = build_melund1_tx_symbol_map(ann_d / "galGal6_ncbiRefSeqLink.txt.gz", ann_d / "melUnd1_ncbiRefSeqLink.txt.gz")
    print(f"  [melUnd1] Resolved {len(mel_tx_map)} transcripts via standardized NCBI RefSeq protein nomenclature", flush=True)

    sp_genes = {}
    for sp in SPECIES:
        if sp in UCSC_REFSEQ_URLS:
            ov = mel_tx_map if sp == "melUnd1" else None
            sp_genes[sp] = parse_ucsc_refseq(ann_d / f"{sp}_ncbiRefSeq.txt.gz", sp_ctg_lens[sp], ov)
        else:
            alias = aqu_alias if sp == "aquChr2" else {}
            sp_genes[sp] = parse_ncbi_gff(ann_d / f"{sp}_genomic.gff.gz", sp_ctg_lens[sp], alias)
        sc = sum(1 for v in sp_genes[sp].values() if v["copy_count"] == 1)
        print(f"  [{sp}] Total named coding genes={len(sp_genes[sp])}, Strict single-copy genes={sc}", flush=True)

    # Assign integer IDs to all gene symbols across the 10 species
    all_syms = sorted(set().union(*(g.keys() for g in sp_genes.values())))
    sym_to_id = {s: idx + 1 for idx, s in enumerate(all_syms)}

    # Parse galGal6 77-vertebrate phastCons non-coding conserved elements (excluding RefSeq CDS +/- 20bp splice flanks!)
    gal_cds_by_ctg = defaultdict(list)
    for ginfo in sp_genes["galGal6"].values():
        for _, ctg, _, _, _, exs in ginfo["all_loci"]:
            for cs, ce, _ in exs:
                gal_cds_by_ctg[ctg].append((max(0, cs - 20), ce + 20))
    for ctg in list(gal_cds_by_ctg.keys()):
        ivs = sorted(gal_cds_by_ctg[ctg])
        m = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= m[-1][1]:
                m[-1] = (m[-1][0], max(m[-1][1], e))
            else:
                m.append((s, e))
        gal_cds_by_ctg[ctg] = m

    import bisect
    def overlaps_gal_cds(ctg: str, s: int, e: int) -> bool:
        ivs = gal_cds_by_ctg.get(ctg)
        if not ivs:
            return False
        idx = bisect.bisect_right(ivs, (s, 1 << 30)) - 1
        for k in (idx, idx + 1):
            if 0 <= k < len(ivs):
                if max(s, ivs[k][0]) < min(e, ivs[k][1]):
                    return True
        return False

    cne_500 = []
    ucne_700 = []
    with gzip.open(ann_d / "galGal6_phastCons77way.txt.gz", "rt", errors="ignore") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            off = 1 if p[0].isdigit() and p[1].startswith("chr") else 0
            ctg, s, e, sc = p[off], int(p[off + 1]), int(p[off + 2]), int(p[off + 4])
            if ctg not in sp_ctg_lens["galGal6"] or e - s < 50 or sc < 500:
                continue
            if overlaps_gal_cds(ctg, s, e):
                continue
            cne_500.append((ctg, s, e, sc))
            if sc >= 700 and e - s >= 80:
                ucne_700.append((ctg, s, e, sc))
    print(f"  [galGal6 phastCons77way Non-Coding] CNE(>=500)={len(cne_500)}, Ultraconserved UCNE(>=700, >=80bp)={len(ucne_700)}", flush=True)

    # Parse galGal6 RepeatMasker intervals (transposons: LINE/CR1, LTR, SINE, DNA vs simple/low_complexity)
    gal_te_ivs = []
    with gzip.open(ann_d / "galGal6_rmsk.txt.gz", "rt", errors="ignore") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 13:
                continue
            ctg, s, e, rclass = p[5], int(p[6]), int(p[7]), p[11]
            if ctg not in sp_ctg_lens["galGal6"] or e <= s:
                continue
            # rtype: 1 = interspersed TE (LINE/CR1, LTR, SINE, DNA), 2 = simple/satellite/low_complexity
            rtype = 1 if any(k in rclass for k in ("LINE", "LTR", "SINE", "DNA", "RC")) else 2
            gal_te_ivs.append((ctg, s, e, rtype))
    print(f"  [galGal6 RepeatMasker] Loaded {len(gal_te_ivs)} repeat intervals", flush=True)

    # Write binary bundle `p3_biological_truth.bin` + summary JSON
    bin_out = ann_d / "p3_biological_truth.bin"
    summary = {"species_stats": {}, "one_to_one_pairs_vs_galGal6": {}}

    gal_sc_genes = {g for g, v in sp_genes["galGal6"].items() if v["copy_count"] == 1}
    for sp in SPECIES:
        sc = sum(1 for v in sp_genes[sp].values() if v["copy_count"] == 1)
        summary["species_stats"][sp] = {
            "named_coding_genes": len(sp_genes[sp]),
            "strict_single_copy_genes": sc,
        }
        if sp != "galGal6":
            sp_sc = {g for g, v in sp_genes[sp].items() if v["copy_count"] == 1}
            shared_1to1 = gal_sc_genes & sp_sc
            tot_ex = sum(len(sp_genes["galGal6"][g]["canonical"][5]) for g in shared_1to1)
            tot_bp = sum(sp_genes["galGal6"][g]["canonical"][0] for g in shared_1to1)
            summary["one_to_one_pairs_vs_galGal6"][sp] = {
                "strict_1to1_orthologous_genes": len(shared_1to1),
                "galGal6_1to1_cds_exons": tot_ex,
                "galGal6_1to1_cds_bp": tot_bp,
            }
            print(f"  [1-to-1 Orthologs galGal6 <-> {sp}] {len(shared_1to1)} single-copy genes ({tot_ex} exons, {tot_bp/1e6:.2f} Mb CDS)", flush=True)

    with open(ann_d / "p3_annotations_summary.json", "w") as jf:
        json.dump(summary, jf, indent=2)

    with open(bin_out, "wb") as fo:
        fo.write(b"BIOT")
        fo.write(struct.pack("<II", len(SPECIES), len(all_syms)))
        for sp in SPECIES:
            sb = sp.encode()
            fo.write(struct.pack("<H", len(sb)) + sb)
            # Collect all CDS exon records for this species:
            # `(ctg_name, start, end, gene_id, strand_char, frame5, is_single_copy, locus_lo, locus_hi)`
            exon_rows = []
            for gsym, ginfo in sp_genes[sp].items():
                gid = sym_to_id[gsym]
                is_sc = 1 if ginfo["copy_count"] == 1 else 0
                for _, ctg, strand, glo, ghi, exs in ginfo["all_loci"]:
                    for cs, ce, fr5 in exs:
                        exon_rows.append((ctg, cs, ce, gid, 1 if strand == "-" else 0, fr5, is_sc, glo, ghi))
            fo.write(struct.pack("<I", len(exon_rows)))
            for ctg, cs, ce, gid, is_m, fr5, is_sc, glo, ghi in exon_rows:
                cb = ctg.encode()
                fo.write(struct.pack("<H", len(cb)) + cb)
                fo.write(struct.pack("<IIIbbbbII", cs, ce, gid, is_m, fr5, is_sc, 0, glo, ghi))

        # Write galGal6 CNE500 + UCNE700
        fo.write(struct.pack("<I", len(cne_500)))
        for ctg, s, e, sc in cne_500:
            cb = ctg.encode()
            fo.write(struct.pack("<H", len(cb)) + cb + struct.pack("<III", s, e, sc))

        # Write galGal6 RepeatMasker
        fo.write(struct.pack("<I", len(gal_te_ivs)))
        for ctg, s, e, rt in gal_te_ivs:
            cb = ctg.encode()
            fo.write(struct.pack("<H", len(cb)) + cb + struct.pack("<IIB", s, e, rt))

    print(f"[DONE] Wrote {bin_out} ({bin_out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
