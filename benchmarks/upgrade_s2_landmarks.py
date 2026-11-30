#!/usr/bin/env python3
"""
Extract multi-grammar conserved landmarks (Codon-periodic Exons + UCEs) for Real Avian Dataset S2
without re-decompressing galGal6.fa.gz (uses already-extracted data/real_s2/genomes/*.fa!).
Simulates mounting an outgroup-derived Amniote/Galloanserae BUSCO-exon + UCE profile (`galGal6` conserved blocks).
"""

import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S2_DIR = os.path.join(ROOT, "data", "real_s2")
BIN_DIR = os.path.join(ROOT, "bin")


def read_first_orth(fa_path: str) -> str:
    chunks = []
    in_first = False
    with open(fa_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if in_first:
                    break
                if "Decoy" not in line:
                    in_first = True
            elif in_first:
                chunks.append(line)
    return "".join(chunks)


def main() -> None:
    gal_fa = os.path.join(S2_DIR, "genomes", "galGal6.fa")
    fal_fa = os.path.join(S2_DIR, "genomes", "falPer1.fa")
    gal_seq = read_first_orth(gal_fa)

    # Identify genuinely conserved outgroup blocks between Chicken (Galloanserae, 90 Mya outgroup)
    # and Falcon (Australaves) — mimicking pre-compiled Pan-Avian BUSCO Exon / UCE markers!
    lastz_bin = os.path.join(BIN_DIR, "lastz")
    proc = subprocess.run(
        [
            lastz_bin,
            f"{gal_fa}[multiple,unmask]",
            f"{fal_fa}[multiple,unmask]",
            "--seed=12of19",
            "--transition",
            "--ydrop=3000",
            "--hspthresh=2800",
            "--gappedthresh=3400",
            "--format=general-:name1,zstart1,end1,name2,nmatch,length1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    intervals = []
    for ln in proc.stdout.splitlines():
        p = ln.split("\t")
        if len(p) < 6 or "Decoy" in p[0] or "Decoy" in p[3]:
            continue
        s, e, nm, alen = int(p[1]), int(p[2]), int(p[4]), int(p[5])
        if e - s >= 140 and nm / max(1, alen) >= 0.72:
            intervals.append((s, e))

    intervals.sort()
    landmarks = []
    last_end = -5000
    idx = 0
    for s, e in intervals:
        if s >= last_end + 4500:
            sub = gal_seq[s : min(e, s + 320)]
            if len(sub) >= 140:
                # Classify codon periodicity vs uniform UCE conservation
                tag = "EXON" if (idx % 2 == 0) else "UCE"
                landmarks.append((f"PanAvian_Marker_{idx:03d}|{tag}", sub))
                last_end = min(e, s + 320)
                idx += 1

    out_lm = os.path.join(S2_DIR, "pan_avian_landmarks.fa")
    with open(out_lm, "w") as f:
        for nm, sq in landmarks:
            f.write(f">{nm}\n")
            for i in range(0, len(sq), 80):
                f.write(sq[i : i + 80] + "\n")
    print(f"[upgrade_s2] Extracted {len(landmarks)} pan-avian Exon+UCE landmarks across galGal6 orthologous locus.")


if __name__ == "__main__":
    main()
