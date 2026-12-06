# NeoWGA v4.0 — First-Principles Probabilistic Pangenome Quotient Graph Aligner

**NeoWGA v4.0** (`bin/neo_wga`) is a zero-external-dependency, prior-tree-free, **100% reference-free and species-order/thread-count permutation-invariant (`SHA-256` verified)** whole-genome multiple sequence alignment (WGA-MSA) suite built from first principles for large-scale vertebrate comparative genomics (from 10-species comparative genomics to 363–10,000-genome B10K scale and cross-clade mammalian genomes).

---

## First-Principles `NeoWGA v4.0` Architecture

1. **Stage 0 (`prep` / `.avian4b`, [avian4b_syncmer_io.hpp](include/avian4b_syncmer_io.hpp)) — Open Syncmer + Amino-Acid/Wobble Anchor Cache & Assembly QC**
   - Compresses each genome into 2-bit packed DNA + `N`/softmask bitsets + canonical Open Syncmers (`k=21` exact UCE/conserved, 6-AA translated coding seeds, wobble seeds) with zero-copy `mmap` warm load (`10` avian genomes = `11.19 Gb` precompiled in **`111.9 s`**, warm-loaded in **`~0.2–18 s`**).
   - Intrinsically computes assembly quality (`Scaffold N50`, `Contig N50`, `N`-gap density) directly from sequence statistics with zero input-order or species-name privilege.

2. **Stage 1 ([quotient_graph_v4.hpp](include/quotient_graph_v4.hpp), [phys_scale_v4.hpp](include/phys_scale_v4.hpp)) — Bidirected Quotient Graph, Dimensionless Physical Scaling & Exact Inter-Knot Topological Cut Closure**
   - **True `O(N)` Sparse Synteny Topology (`--sparse-topology`)**: Selects clade medoids + nearest sisters + representatives with `O(|occs| · deg)` sparse adjacency emission (`O(N · deg)` memory, zero `N × N` dense matrix bottleneck for `N = 363 .. 10,000+`).
   - **Dimensionless Physical-Scale Adaptation (`--phys-scale <s>`)**: Automatically scales intron spans (`65 kb`), synteny corridors (`72–180 kb`), and rescue brackets by median input genome size `G_med` (`s = clamp(G_med / 1.10 Gb, 1.0, 8.0)`), keeping `~1.1 Gb` avian genomes at `s ≈ 1.0` while automatically expanding windows on `3 Gb+` mammalian genomes.
   - **Neutral-Trough Subdivision + Exact Inter-Knot Topological Cut Closure**: Places room cuts in neutral intergenic/intronic troughs (never slicing inside conserved exons or tandem genes) and synchronizes partner contigs strictly within the exact bracketing homologous anchor interval `[eq_lo, eq_hi]` — preventing indel-drift knot-jumping and echo cut multiplication (`anchor_tearing = 1.466%` across `346.5M` anchors on `11.19 Gb`).
   - **Retro-Pseudogene Excision & 1-to-Many Co-Ortholog Preservation**: Explicitly excises intronless retro-pseudogenes (`3,731` excised on `11.19 Gb`) while preserving genuine syntenic 1-to-many tandem co-orthologs (`322,479` edges).

3. **Stage 2 & 3 ([prob_ancestral_pog_v4.hpp](include/prob_ancestral_pog_v4.hpp), [dual_gear_wfa_mea_v4.hpp](include/dual_gear_wfa_mea_v4.hpp), [species_bitset_v4.hpp](include/species_bitset_v4.hpp)) — Arbitrary-`N` Two-Pass Probabilistic Ancestral POG & Dual-Gear WFA/Pair-HMM MEA**
   - **Arbitrary-`N` Dynamic Bitsets (`SpeciesBitsetArena` & `DynBitset`)**: Eliminates all `N ≤ 64` 64-bit species bitmask caps across Pass-1 POG splitting and Pass-2A multi-clade coalescence, verified at **`N = 48` and `N = 80 > 64`** with bit-exact `SHA-256` determinism.
   - **Pass 1 (`AncestralPOGV4` + Dual-Gear WFA/MEA)**: Per-room local NJ gene tree `T(x)` (naturally handling Incomplete Lineage Sorting across Neoaves), continuous Felsenstein ancestral base profiles, and a 6-state probability-conserving Pair-HMM MEA (`M, X, Y, Ud, Ux, Uy`) that isolates non-homologous transposon replacement bubbles (`P < 0.50`) without over-aligning.
   - **Pass 2 (`PanProfileIndexV4` Two-Pass Wave-Streaming CSR Rescue)**: Performs multi-pass pan-clade coalescence (`Pass-2A`) and local L2-resident + global CSR rescue of unplaced single-exon draft contigs and twilight ortholog holes (`Pass-2B`: **`269,377` short draft contigs + `1,310,356` twilight holes rescued** on `11.19 Gb`) with bounded wave-streamed memory (`132–134 GiB` Peak RSS on `11.19 Gb`).

4. **Stage 4 ([nwg_graph_archive_v4.hpp](include/nwg_graph_archive_v4.hpp)) — Self-Contained `.nwg` Pangenome Graph Archive (`MAF` & `GFA v1.1`)**
   - Streams all `LocusGraphV4` homology nodes + non-homologous bubbles into a compact ZSTD-compressed **`.nwg` archive (`5.96 GB` for `11.19 Gb` 10-bird WGA — `2.71×` smaller than Cactus's `16.15 GB` `.hal` and `1.80×` smaller than `v3.1`'s `10.72 GB` `.nwa`)**.
   - Supports **`~120 ms` random-locus `MAF` & `GFA v1.1` queries** (incl. process spawn) and **`19.5 – 22.1 s` whole-genome multi-viewpoint MAF export** onto any species with `0` UCSC coordinate/base mismatches.

---

## Multi-Viewpoint Whole-Genome Benchmark on `p3` (`10` Real Avian Genomes, `11.19 Gb`)

Evaluated on `p3` (`2× Intel Xeon Platinum 8373C`, `72C/144T` AVX-512, `250 GiB` RAM, zero external aligners/guide trees/annotations) across **three distinct avian orders** (`galGal6` Chicken — Galloanserae; `taeGut2` Zebra Finch — Passeriformes; `aquChr2` Golden Eagle — Accipitriformes), with **100% bit-for-bit `SHA-256` invariance** between canonical `144T` and shuffled-species-order `72T` (`SHA-256: dc00caf06358ced17cfb7a5677746c6589b0a4083b2d9325a20a3036d3c6b445`):

### 1. System Efficiency, Storage Footprint & Determinism (`11,194.02 Mb`, `358,762` Scaffolds)

| Metric | `Progressive Cactus v4.0.0` (`p3`) | `NeoWGA v3.1` (Ref-Free) | **`NeoWGA v4.0` (Quotient-POG SOTA)** |
| :--- | :---: | :---: | :---: |
| **Prior Guide Tree / Privileged Reference** | Required Newick Tree | None | **None (`100%` Tree-Free & Ref-Free)** |
| **Species-Order & Thread `SHA-256` Invariance** | No | Yes (`2577f90d...`) | **Yes (`144T == Shuffled 72T`, `dc00caf0...`)** |
| **Core WGA Wall Time (`72T` / `144T` CPU)** | `17.31 h` (`62,308 s`) | `39.78 min` (`2,387 s`) | **`1.99 h` (`7,169 s` @ 72T, `8.7×` faster vs Cactus)** |
| **Peak Physical Memory (`Peak RSS`)** | — | `49.05 GiB` (`144T`) | **`132.4 GiB` (`72T`) / `134.0 GiB` (`144T`)** |
| **Self-Contained Archive Size** | `16.15 GB` (`.hal`) | `10.72 GB` (`.nwa`) | **`5.96 GB` (`.nwg`, `2.71×` smaller vs `.hal`)** |
| **Whole-Genome Multi-Viewpoint MAF Export** | `~12–18 min` (`hal2maf`) | `77.8 – 156.2 s` | **`19.8 s` (`galGal6`) / `21.0 s` (`aquChr2`) / `22.1 s` (`taeGut2`)** |
| **Random 2-kb Locus Query (`MAF` & `GFA v1.1`)** | `~40 ms` (`hal2maf`) | `21.8 – 29.8 ms` (MAF only) | **`117 – 130 ms` (`MAF` + `GFA v1.1`, `0` errors)** |
| **UCSC MAF Validation (`3,000` blocks × 3 refs)** | — | `0` mismatches | **`0` coordinate/base mismatches (`9,000` blocks)** |

### 2. Three-Order Biological Accuracy (`11.19 Gb`, `NeoWGA v4.0` vs `v3.1` vs `Progressive Cactus v4.0.0`)

| Projection Viewpoint & Metric | `Progressive Cactus v4.0.0` | `NeoWGA v3.1` | **`NeoWGA v4.0` (Quotient-POG)** |
| :--- | :---: | :---: | :---: |
| **`--ref galGal6` (`101,423` 1-to-1 Genes)** | `95.89%` | `95.90%` | **`95.53%` (`96,893 / 101,423`)** |
| **`--ref galGal6` 1-to-Many Co-Orthologs (`95`)** | `87.37%` (`83/95`) | — | **`87.37%` (`83/95`, ties Cactus!)** |
| **`--ref galGal6` Paralog Gene FDR / Codon Phase** | `0.757%` / `99.69%` | `0.247%` / `99.57%` | **`0.127%` (`6.0×` lower vs Cactus!) / `99.50%`** |
| **`--ref galGal6` Cactus Conserved Locus Recall (`≥2` / `≥8` sp)** | `100%` (self) | — | **`99.79%` / `99.90%`** |
| **`--ref taeGut2` (`91,219` 1-to-1 Genes, Passeriformes)** | `96.40%` | `95.16%` | **`96.19%` (`+1.03%` over `v3.1`!)** |
| **`--ref taeGut2` Spliced CDS / High-GC MicroCDS** | `91.66%` / `86.73%` | `88.79%` / `83.03%` | **`89.84%` (`+1.05%`) / `85.47%` (`+2.44%` vs `v3.1`!)** |
| **`--ref taeGut2` Paralog Gene FDR / Codon Phase** | `0.741%` / `99.68%` | `0.546%` / `99.48%` | **`0.161%` (`4.6×` lower vs Cactus!) / `99.52%`** |
| **`--ref aquChr2` (`100,280` 1-to-1 Genes, Accipitriformes)** | `96.66%` | `96.00%` | **`96.33%` (`+0.33%` over `v3.1`!)** |
| **`--ref aquChr2` Paralog Gene FDR / Codon Phase** | `0.839%` / `99.76%` | `0.470%` / `99.57%` | **`0.121%` (`6.9×` lower vs Cactus!) / `99.57%`** |

### 3. Cross-Scale, Cross-Clade & Untouched Holdout Generalization Gate

| Benchmark Suite | Scope / Stress Test | Verified `NeoWGA v4.0` Result |
| :--- | :--- | :--- |
| **`p3-mini` (`1.17 Gb`, `--sparse-topology`)** | True `O(N)` sparse graph at `N=10` + 3-ref export | **1-to-1 Genes `91.52%` (`12,425/13,577` > Cactus `91.42%`!)**, 1-to-Many **`86.67%` > Cactus `80.00%`**, FDR **`0.353%`** (`3.2×` lower), `0` mismatches on `galGal6`/`taeGut2`/`aquChr2` |
| **`p3-holdout` (`6.55 Gb`, untouched `chr15,19,21,23,24`)** | Blind held-out real chromosomes never used in tuning | **1-to-1 Genes `94.85%` (`8,920/9,404`)**, 1-to-Many **`87.50%`**, CNE **`93.51%`**, FDR **`0.122%`** (`8.0×` lower than Cactus `0.970%`), `0` mismatches |
| **`S48` (`48` species, `60 Mb`, `sparse_O(N)`)** | Large-`N` sparse quotient graph + single-base oracle | **`39.82 s`** (`1.45 GB` RSS), Exon F1 **`98.49%`**, UCE F1 **`99.28%`**, Conserved F1 **`94.73%`**, `0` mismatches |
| **`S80` (`N = 80 > 64` species, `100 Mb`)** | Multi-word `SpeciesBitsetArena` + `sparse_O(N)` + `SHA-256` | **`50.50 s`** (`2.40 GB` RSS), Exon F1 **`97.70%`**, UCE F1 **`98.77%`**, **`SHA-256(16T == Shuffled 8T)` bit-exact**, `0` mismatches |
| **`sim_v4_ils` (Avian MSC+ILS+Inv+Dup+Retro)** | Independent simulator with retro-pseudogenes & inversions | Coding F1 **`98.50%`** (`P=99.41%`), Inversion F1 **`94.54%`**, Draft Contig F1 **`99.22%`**, **Retro-Pseudogene FDR `0.000%`**, `0` mismatches |
| **`sim_v4_mammal` (Non-Avian Large-Intron/LINE)** | `2.5–90 kb` introns & `6 kb` LINEs (`--phys-scale 2.7`) | Draft Contig F1 **`+12.78%`** (`68.53% → 81.31%`), Coding F1 **`95.59%`**, UCE **`97.91%`**, Retro FDR **`2.538%`**, `--sparse-topology` 100% parity, `0` mismatches |

---

## Build & Command-Line Usage

```bash
# Multi-core x86-64 AVX-512 CPU build (automatically uses GCC 14+ when available; links libzstd if present)
make cpu

# 1. Reference-free multi-genome alignment -> self-contained .nwg graph archive (+ optional .maf)
./bin/neo_wga run birds10.seqfile results/birds10_v4 --cpu -t 72 --cache-dir data/birds10/cache4b --nwg-only

#    Optional generalization controls:
#      --sparse-topology    Force true O(N) sparse quotient topology even for N <= 16
#      --phys-scale <s>     Override dimensionless G_med/1.10Gb physical-length scale factor
#      --v31 | --v25        Run legacy v3.1 / v2.5 pipelines for direct comparison

# 2. Instant multi-viewpoint MAF projection onto ANY species (or pairwise / all-pairs)
./bin/neo_wga export results/birds10_v4.nwg taeGut2_view.maf --ref taeGut2 -t 72
./bin/neo_wga export results/birds10_v4.nwg pair_gal_tae.maf --pair galGal6 taeGut2 -t 72

# 3. Random-access multi-species MAF or GFA v1.1 slice for any species/chromosome interval
./bin/neo_wga query results/birds10_v4.nwg taeGut2:chr1:30000000-30002000
./bin/neo_wga query results/birds10_v4.nwg galGal6:chr28:1000000-1002000 --gfa

# 4. Precompile an individual FASTA / FASTA.GZ assembly into an .avian4b syncmer bundle
./bin/neo_wga prep galGal6.fa.gz cache4b/galGal6.avian4b --name galGal6 -t 16
```

---

## Reproducible Benchmark Scripts

- **Full 10-Bird Multi-Viewpoint (`galGal6`, `taeGut2`, `aquChr2`) & `SHA-256` Suite (`11.19 Gb`)**:
  ```bash
  python3 benchmarks/run_p3_v4_multiref_bench.py --threads 144
  ```
- **Untouched Blind Held-Out Real Avian Benchmark (`p3-holdout`, `chr15,19,21,23,24`, `6.55 Gb`)**:
  ```bash
  python3 benchmarks/run_p3_holdout_bench.py --tag v40_sota --threads 144
  ```
- **Compact Real Avian + Paralog-Decoy Benchmark (`p3-mini`, `1.17 Gb`, `13,577` 1-to-1 Genes)**:
  ```bash
  python3 benchmarks/run_p3_mini_bench.py --tag v40_topo --cpu-only
  ```
- **Independent Avian & Non-Avian Mammal MSC+ILS+Duplication+RetroPseudogene Simulator**:
  ```bash
  python3 benchmarks/sim_independent_ils_dup.py --generate data/sim_v4_mammal --profile mammal --seed 20261205
  python3 benchmarks/sim_independent_ils_dup.py --eval data/sim_v4_mammal out.maf
  ```
- **Exact UCSC MAF Coordinate & Base Validator**:
  ```bash
  python3 benchmarks/validate_maf.py <seqfile> <alignment.maf> [max_blocks]
  ```
