# NeoWGA v3.1 — Reference-Free, Prior-Tree-Free Conservation-Aware Multi-Genome Aligner

**NeoWGA** (`bin/neo_wga`) is a zero-external-dependency, prior-tree-free, **100% reference-free and species-order/thread-count permutation-invariant** whole-genome multiple sequence alignment (WGA-MSA) suite designed to rival and scale far beyond **Progressive Cactus** on vertebrate pan-genomics (from 10-species comparative genomics to 363–10,000-genome B10K scale).

---

## Key Algorithmic Innovations in `NeoWGA v3.1`

1. **Stage 0 (`prep` / `.avian3b`) — 2-Bit `PackedDNA2Bit`, Assembly QC Profiling & 4,096-Bucket Delta-Varint Anchors**
   - Compresses each genome into a compact 2-bit `PackedDNA2Bit` + 1-bit `BitMaskVec` + `NRanges` exact `N`-run index + 4,096-bucket sorted delta-varint conservation anchor image (**`18.78 GB` total across 10 avian genomes = `1.68 B/bp`**, **`2.65×` smaller** than `v2.5`'s `49.70 GB` `.avian2b`), loading all 10 genomes via zero-copy `mmap` in **`1.11 s`**.
   - Intrinsically computes assembly contiguity/quality weights (`Scaffold N50`, `Contig N50`, `N`-gap density) directly from sequence statistics with **zero input-order or species-name privilege**.
   - Extracts three complementary evolutionary anchor grammars: canonical 42-bit `21`-mers (UCEs), reflection-symmetric **22-bp Palindromic Codon-Wobble Seeds** (`@11@11@11@11@11@11@11@`), and reflection-symmetric **24-bp Transition-Tolerant CNE Seeds** (`11@11@1@@11@@11@@1@11@11`).

2. **Stage 1 (`Pan-Pillar Co-Partitioning`) — Intrinsic Contiguity-Oriented Chains, `N`-Gap Penetration & 3-Phase Ortholog Placement**
   - Eliminates both Progressive Cactus's rigid binary guide tree (which suffers Incomplete Lineage Sorting loss across Neoaves) **and** `NeoWGA v2.5`'s Chicken-anchored (`sp = 0`) star bias.
   - Canonically orients every sparse pan-pillar edge from higher-contiguity `AssemblyQCProfile` to more-fragmented scaffolds (`100%` species-name and input-order invariant), penetrates intra-scaffold `≥ 80 bp` `NNNN` assembly gaps via O(1) `n_mask_` bitchecks, places `< 95 kb` fragmented draft contigs via 32-bit Codon-Wobble + CNE hashing with distinct-clade secondary backbone fallback (`Phase B`), and rescues paralog-guarded unaligned ortholog holes across `≥ 95 kb` chromosomes (`Phase C`, **`91,686` rescued short contigs & ortholog holes** on 10 birds).
   - Snapshots start-of-wave `wave_cov` across `2,048`-room streaming chunks so room execution is **100% chunk-size, thread-count, and species-order invariant** while keeping `144T` Peak RSS at **`49.05 GiB`** (`37.52 GiB` at `72T`).

3. **Stage 2 & 3 (`Locus-MST` + CR1-Tolerant Spliced Exon Rescue + Bottom-Up DAG `.nwa` Transitive Row Stitcher)**
   - Constructs a per-room **ILS-aware `Locus-MST` + distinct-clade anchor bridge** oriented by intrinsic assembly quality, runs AVX-512 tiled seed-and-extend + CR1-indel-tolerant bracketed intron micro-exon rescue + canonical `GT-AG` splice snapping, and composes 2-bridge + 2-hop missing-species stepping-stone relays.
   - Iteratively peels Round-0 frame backbones and Rounds 1–3 bracketed non-frame residual orthologs into a **canonical permutation-invariant Bounded-Bubble POA**, then executes **Bottom-Up DAG Transitive `.nwa` Block Row Stitching** (`+565,316` stitched rows, `-63,896` absorbed blocks) and 64-chunk parallel ZSTD streaming into a self-contained **`.nwa` archive (`10.72 GB` for 10 birds, `1.51×` smaller than Cactus's `16.15 GB` `.hal`)** supporting **`21.8 – 29.8 ms` random locus queries** and **77–156 s whole-genome MAF projection onto any species**.

---

## Multi-Viewpoint Benchmark on `p3` (`10` Real Avian Genomes, `11.19 Gb`, `144T` Xeon 8373C AVX-512)

Evaluated on `p3` (`2× Intel Xeon Platinum 8373C`, `72C/144T` AVX-512, `250 GiB` RAM, zero external aligner/HDF5 dependencies) across **three distinct avian orders** (`galGal6` Chicken — Galloanserae; `taeGut2` Zebra Finch — Passeriformes; `aquChr2` Golden Eagle — Accipitriformes), verifying **100% `SHA-256` invariance** between canonical `144T` and shuffled-species-order `72T` (`SHA-256: 2577f90d2814ed0a4a344f0bbfe010ee7a56af5aa858fc6fd73a01facf4f46b8`):

### 1. System Efficiency, Storage Footprint & Determinism (`11,194,017,386 bp`, `358,762` Scaffolds)

| Metric | `Progressive Cactus v4.0.0` (`p3`) | `NeoWGA v2.5` (Chicken-Star) | `NeoWGA v3.0` (Ref-Free) | **`NeoWGA v3.1` (Ref-Free SOTA)** |
| :--- | :---: | :---: | :---: | :---: |
| **Prior Guide Tree / Privileged Reference** | Required Newick Tree | Single-Ref (`sp = 0`) | None | **None (`100%` Tree-Free & Ref-Free)** |
| **Species-Order & Thread `SHA-256` Invariance** | No | No | Yes (`f228f661...`) | **Yes (`144T == Shuffled 72T`, `2577f90d...`)** |
| **Core WGA+POA Wall Time (`144T` CPU)** | `17.31 h` (`62,308 s`) | `11.35 min` (`681 s`) | `39.01 min` (`2,340 s`) | **`39.78 min` (`2,387 s`, `26.1×` faster vs Cactus)** |
| **Warm End-to-End Wall Time (incl. Archive)** | `17.31 h` (`62,308 s`) | `24.11 min` (`1,447 s`) | `43.25 min` (`2,595 s`) | **`43.64 min` (`2,618 s`, `+0.9%` vs `v3.0`, `23.8×` faster)** |
| **Peak Physical Memory (`Peak RSS`)** | — | `83.59 GiB` | `47.05 GiB` / `35.74 GiB` | **`49.05 GiB` (`144T`) / `37.52 GiB` (`72T`)** |
| **Precompiled Genome Cache Disk Size** | — | `49.70 GB` (`.avian2b`) | `18.78 GB` (`.avian3b`) | **`18.78 GB` (`.avian3b`, `2.65×` smaller vs `v2.5`)** |
| **Self-Contained WGA Archive Size** | `16.15 GB` (`.hal`) | `21.96 GB` (`.maf + .avmsa`) | `10.31 GB` (`.nwa`) | **`10.72 GB` (`.nwa`, `1.51×` smaller vs `.hal`)** |
| **Whole-Genome Multi-Viewpoint MAF Export** | `~12–18 min` (`hal2maf`) | `21–22 s` (reproject) | `73.5 – 145.7 s` | **`77.8 s` (`galGal6`) / `107.7 s` (`aquChr2`) / `156.2 s` (`taeGut2`)** |
| **Random 2-kb Locus Query Latency** | `~40 ms` (`hal2maf`) | `< 5 ms` | `21.5 – 28.1 ms` | **`21.8 – 29.8 ms` (`0` MAF coordinate/base errors)** |

### 2. Three-Order Biological Accuracy (Surpassing `Progressive Cactus v4.0.0` on `--ref galGal6` 1-to-1 Genes!)

| Projection Viewpoint & Metric | `Progressive Cactus v4.0.0` | `NeoWGA v2.5` (Chicken-Star) | `NeoWGA v3.0` (Ref-Free) | **`NeoWGA v3.1` (Ref-Free SOTA)** |
| :--- | :---: | :---: | :---: | :---: |
| **`--ref galGal6` (`101,423` 1-to-1 Genes)** | `97,256` (`95.891%`) | `97,067` (`95.705%`) | `97,071` (`95.709%`) | **`97,268` (`95.903%`, beats Cactus `+12` & `v3.0` `+197`!)** |
| **`--ref galGal6` Spliced CDS / High-GC MicroCDS** | `90.62%` / `82.28%` | `89.76%` / `81.82%` | `89.38%` / `81.48%` | **`89.83%` (`> v2.5`) / `82.27%` (`+0.79%` vs `v3.0`, matches Cactus!)** |
| **`--ref galGal6` 77-way CNE / `UCNE700` Recall** | `93.20%` / `96.39%` | `93.59%` / `96.69%` | `93.51%` / `96.68%` | **`93.58%` / `96.69%` (`9 / 9` species beat Cactus!)** |
| **`--ref galGal6` Paralog Gene FDR / Codon Phase** | `0.757%` / `99.69%` | `0.218%` / `99.59%` | `0.256%` / `99.58%` | **`0.247%` (`3.06×` lower FDR vs Cactus) / `99.57%`** |
| **`--ref taeGut2` (Passeriformes, `91,219` Genes)** | `87,939` (`96.40%`) | `86,224` (`94.52%`) | `86,715` (`95.06%`) | **`86,804` (`95.16%`, `+580` vs `v2.5`, CDS `88.79%`, MicroCDS `83.04%`)** |
| **`--ref taeGut2` Paralog Gene FDR / Codon Phase** | `0.741%` / `99.68%` | `0.409%` / `99.50%` | `0.539%` / `99.48%` | **`0.546%` (`1.36×` lower FDR vs Cactus) / `99.48%`** |
| **`--ref aquChr2` (Accipitriformes, `100,280` Genes)** | `96,930` (`96.66%`) | `95,618` (`95.35%`) | `95,969` (`95.70%`) | **`96,266` (`96.00%`, `+648` vs `v2.5`, `+297` vs `v3.0`, CDS `90.14%`)** |
| **`--ref aquChr2` Paralog Gene FDR / Codon Phase** | `0.839%` / `99.76%` | `0.255%` / `99.60%` | `0.483%` / `99.58%` | **`0.470%` (`1.79×` lower FDR vs Cactus) / `99.57%`** |

### 3. `p3-mini` (`1.17 Gb`, 10 Birds + 1,500 Paralog Decoys) & `S1-10sp` Exact Column Benchmarks

- **`p3-mini` (`13,577` 1-to-1 Genes + Paralog Decoys, `72T`)**: `NeoWGA v3.1` runs in **`480.9 s` core** (faster than `v3.0`'s `486.6 s`) and recovers **`12,484 / 13,577` (`91.95%`)** 1-to-1 genes on `--ref galGal6` (**beating `Progressive Cactus v4.0.0`'s `12,412` / `91.42%` by `+72` genes**, `v2.5`'s `12,439` by `+45` genes, and `v3.0`'s `12,420` by `+64` genes; `85.12%` CDS, `82.24%` MicroCDS, **`84.69%` CNE > Cactus `83.39%`**, and **`0.860%` FDR < Cactus `1.141%`**), while gaining **`+45` genes (`+0.74%` CDS)** on `--ref taeGut2` (`9,397 / 10,512`) and **`+131` genes (`+1.03%` CDS)** on `--ref aquChr2` (`12,608 / 14,129`).
- **`S1-10sp` Exact Single-Base Column Oracle (`46.13M` True Homologous Base Pairs)**: `NeoWGA v3.1` (`16T CPU`, **`2.79 s`**, **`74.5×` faster** than `Cactus v4.0.0` `207.7 s`) achieves **`89.50%` All-Genome Exact Column F1** (**beating `Cactus v4.0.0`'s `89.39%`**), **`99.97%` Exon Exact Column Recall** (`99.74%` F1), **`55.43%` Clade-Novel Column F1** (`92.00%` interval recall vs Cactus `19.86%`), **`100.00%` Ortholog Precision**, **`0.0000%` Decoy FDR**, and **100% `SHA-256` equivalence** (`16T == Shuffled 4T`).

---

## Build & Command-Line Usage

```bash
# Multi-core x86-64 AVX-512 CPU build (automatically uses GCC 14+ when available; links libzstd if present)
make cpu

# 1. Reference-free multi-genome alignment -> self-contained .nwa archive (+ optional projected .maf)
./bin/neo_wga run birds10.seqfile results/birds10_v31 --cpu -t 144 --cache-dir data/birds10/cache3b --nwa-only

# 2. Project the reference-free .nwa archive onto ANY species viewpoint (or pairwise / all-references)
./bin/neo_wga export results/birds10_v31.nwa taeGut2_view.maf --ref taeGut2 -t 72
./bin/neo_wga export results/birds10_v31.nwa pair_gal_tae.maf --pair galGal6 taeGut2 -t 72

# 3. Random-access multi-species MAF slice for any species/chromosome interval in ~22 ms
./bin/neo_wga query results/birds10_v31.nwa taeGut2:chr1:30000000-30002000

# 4. Precompile an individual FASTA / FASTA.GZ assembly into a 2-bit varint .avian3b bundle
./bin/neo_wga prep galGal6.fa.gz cache3b/galGal6.avian3b --name galGal6 -t 32
```

---

## Reproducible Benchmark Scripts

- **Full 10-Bird Multi-Viewpoint (`galGal6`, `taeGut2`, `aquChr2`) & Permutation-Invariance Suite (`11.19 Gb`)**:
  ```bash
  python3 benchmarks/run_p3_v3_multiref_bench.py --threads 144
  ```
- **Compact Real Avian + Paralog-Decoy Benchmark (`p3-mini`, `1.17 Gb`, `13,577` 1-to-1 Genes)**:
  ```bash
  python3 benchmarks/run_p3_mini_bench.py --tag v31_sota_verified --cpu-only
  ```
- **Alignathon Exact Single-Base Column-Pair & Determinism Verification (`S1-10sp`)**:
  ```bash
  python3 benchmarks/validate_maf.py
  ```
