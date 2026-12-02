#!/usr/bin/env python3
"""
Strict UCSC MAF Format & Coordinate Validator (`validate_maf.py`):
Verifies on both '+' and '-' strands that:
  1. Every row in each `a` block has identical gapped alignment column count.
  2. `len(gapped.replace('-', '')) == size`.
  3. `srcSize` equals exact length of the original FASTA contig.
  4. For '+', `orig[start : start + size]` matches ungapped sequence 100%.
  5. For '-', `revcomp(orig[srcSize - start - size : srcSize - start])` (`== revcomp(orig)[start : start + size]`) matches ungapped sequence 100%.
"""

import concurrent.futures
import gzip
import json
import os
import subprocess
import sys
import tempfile

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_fasta_dict(path: str):
    op = gzip.open if path.endswith(".gz") else open
    seqs = {}
    nm, buf = None, []
    with op(path, "rt") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if nm is not None:
                    seqs[nm] = "".join(buf).upper()
                nm = ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln)
    if nm is not None:
        seqs[nm] = "".join(buf).upper()
    return seqs


def validate_maf_against_genomes(maf_path: str, raw_genomes: dict, max_blocks: int = 0):
    n_blocks = 0
    n_rows = 0
    n_minus = 0
    mismatches = 0
    cur_len = None
    sample_locus = None

    with open(maf_path) as f:
        for ln in f:
            if ln.startswith("a "):
                n_blocks += 1
                if max_blocks > 0 and n_blocks > max_blocks:
                    n_blocks -= 1
                    break
                cur_len = None
            elif ln.startswith("s "):
                parts = ln.strip().split()
                src, st, sz, strand, src_sz, gseq = (
                    parts[1],
                    int(parts[2]),
                    int(parts[3]),
                    parts[4],
                    int(parts[5]),
                    parts[6],
                )
                sp, ctg = src.split(".", 1)
                if cur_len is None:
                    cur_len = len(gseq)
                if len(gseq) != cur_len:
                    raise AssertionError(f"Column length mismatch: {len(gseq)} vs {cur_len}")
                ungapped = gseq.replace("-", "")
                if len(ungapped) != sz:
                    raise AssertionError(f"Ungapped size mismatch: {len(ungapped)} vs {sz}")
                if sp in raw_genomes and ctg in raw_genomes[sp]:
                    orig = raw_genomes[sp][ctg]
                    if len(orig) != src_sz:
                        raise AssertionError(f"srcSize mismatch on {src}: {len(orig)} vs {src_sz}")
                    sub = orig[st : st + sz] if strand == "+" else revcomp(orig[src_sz - st - sz : src_sz - st])
                    sub_norm = "".join(c if c in "ACGT" else "N" for c in sub)
                    if ungapped != sub_norm:
                        mismatches += 1
                        if mismatches <= 3:
                            print(f"[MISMATCH] {src} {st} {sz} {strand}: got {ungapped[:50]} vs exp {sub_norm[:50]}")
                if strand == "-":
                    n_minus += 1
                elif sample_locus is None:
                    sample_locus = f"{sp}:{ctg}:{st}-{st + sz}"
                n_rows += 1

    return {
        "checked_blocks": n_blocks,
        "checked_rows": n_rows,
        "minus_strand_rows": n_minus,
        "coordinate_or_base_mismatches": mismatches,
        "sample_locus": sample_locus,
    }


def self_test_local():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = os.path.join(root, "bin", "neo_wga")
    for ds_name, max_sp in [("real_s2", 6), ("sim_s1", 10)]:
        ds_dir = os.path.join(root, "data", ds_name)
        meta = json.load(open(os.path.join(ds_dir, "species_meta.json")))
        sp_list = meta["species"][:max_sp]
        with tempfile.TemporaryDirectory() as td:
            seqf = os.path.join(td, "seqfile.txt")
            raw_db = {}
            with open(seqf, "w") as f:
                for sp in sp_list:
                    fa = os.path.join(ds_dir, "genomes", sp["name"] + ".fa")
                    raw_db[sp["name"]] = load_fasta_dict(fa)
                    f.write(f"{sp['name']}\t{fa}\t{sp['clade']}\t{1 if sp['is_draft'] else 0}\n")

            out_p = os.path.join(td, "out")
            cache_d = os.path.join(td, "cache2b")
            subprocess.run([exe, "run", seqf, out_p, "--cpu", "-t", "16", "--cache-dir", cache_d], check=True)
            subprocess.run([exe, "run", seqf, out_p + "_warm", "--cpu", "-t", "16", "--cache-dir", cache_d], check=True)
            res = validate_maf_against_genomes(out_p + ".maf", raw_db)
            print(f"[{ds_name}] Validation:", res)
            assert res["checked_blocks"] > 0 and res["coordinate_or_base_mismatches"] == 0
            arch_path = out_p + ".nwa" if os.path.exists(out_p + ".nwa") else out_p + ".avmsa"
            q_out = subprocess.check_output([exe, "query", arch_path, res["sample_locus"]], text=True)
            assert "a score=" in q_out
            print(f"[{ds_name}] Query OK on {arch_path} ({res['sample_locus']}) -> {q_out.count('a score=')} block(s)")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        seqf_path = sys.argv[1]
        maf_path = sys.argv[2]
        max_b = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
        raw_db = {}
        seq_entries = []
        with open(seqf_path) as sf:
            for ln in sf:
                ln = ln.strip()
                if not ln or ln.startswith("#") or ln.startswith("("):
                    continue
                parts = ln.split()
                if len(parts) >= 2:
                    seq_entries.append((parts[0], parts[1]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, max(1, len(seq_entries)))) as ex:
            for sp_name, fa_dict in zip((e[0] for e in seq_entries), ex.map(lambda e: load_fasta_dict(e[1]), seq_entries)):
                raw_db[sp_name] = fa_dict
        print(json.dumps(validate_maf_against_genomes(maf_path, raw_db, max_b)))
    else:
        self_test_local()
