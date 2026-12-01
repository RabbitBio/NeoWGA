# NeoWGA — Prior-Tree-Free Strict O(N) Conservation-Aware Multi-Genome Aligner

**NeoWGA** (`bin/neo_wga`) is a prior-tree-free, metric-hierarchical, conservation-aware whole-genome multiple sequence alignment (WGA-MSA) suite with **strict $O(N)$ time and memory complexity**, designed to rival and scale far beyond **Progressive Cactus** on vertebrate pan-genomics (from 10-species comparative genomics to 10,000-genome B10K scale across x86-64 AVX-512, NVIDIA Multi-GPU CUDA, and heterogeneous supercomputers).

---

## Key Algorithmic Innovations

1. **Stage 0 (`prep` / `.avian2b`) — Streaming 4-Bit Binary Genome Bundle & Multi-Grammar Single-Copy Anchors**
   - Streams plain or gzipped assemblies (`.fa`, `.fna`, `.fa.gz`, `.fna.gz`) directly into a compact 4-bit nibble-packed binary image (`~540 MB` per `1.1 Gb` genome, loading in **< 0.4 s**).
   - Performs parallel global `k=16` (`256 MB` table) high-copy repeat soft-masking while protecting high-GC coding exons from false masking.
   - Extracts three complementary evolutionary anchor grammars:
     - **Grammar 0 (UCE / Close Synteny)**: Canonical 42-bit `21`-mers.
     - **Grammar 1 (105-Mya Exon Codon-Wobble)**: Reflection-symmetric **22-bp Palindromic Codon-Wobble Seed** (`@11@11@11@11@11@11@11@`, 36 bits = 14 exact 1st/2nd codon bases + 8 `R/Y` wobble bases), invariant under both strand inversion and synonymous transitions.
     - **Grammar 2 (Deep CNEE / Intronic Anchor)**: Reflection-symmetric **24-bp Palindromic Transition-Tolerant Seed** (`11@11@1@@11@@11@@1@11@11`, 38 bits).

2. **Stage 1 (`Sparse Synteny Graph`) — Prior-Tree-Free Clade-Medoid + Chiba-Nishizeki Strict $O(N)$ Synteny Graph (`v2.2` Streaming Zero-Alloc)**
   - Eliminates Progressive Cactus's rigid binary guide tree (which suffers severe Incomplete Lineage Sorting loss across Neoaves) without falling into $O(N^2)$ all-pairs scaling.
   - Automatically elects $R \le 24$ high-contiguity clade medoids from bottom-8192 min-hash sketches and builds $|E_{\text{sparse}}| = O(N)$ directed synteny chains using Chiba-Nishizeki bounded-arborescence orientation (out-degree $\le 27$), 512-bucket intra-pair parallel chaining, zero-allocation streaming pillar merge (`17.7×` faster Stage 1, `-38%` Peak RSS), NCBI AGP scaffold-gap unshadowing, and `33-bit` Pass 1.5 short-contig (`<= 95 kb`) rescue.

3. **Stage 2 (`Homology Engine`) — Bit-Exact Deterministic Multi-GPU (`sm_86`) & AVX-512 SIMD Hybrid Engine**
   - Routes `< 13.5%` intra-order pairs to fast Open Syncmers (`k=13`) and `>= 13.5%` inter-order twilight pairs to the **3-Template Conservation Suite** (`T1/T2` regulatory `R/Y` spaced seeds + `T3` 12-bp codon-wobble seed + `qdiag±1` micro-indel coupling + banded affine-gap X-drop extension + syntenic intron-slot micro-exon rescue).
   - **100% Bit-for-Bit Deterministic Equivalence (`SHA-256` Verified)**: Multi-GPU (`48 KB` static Shared-Memory kernel using an 8-stage commutative `atomicMin` sorting network + `__syncthreads_or` early-skip) and x86-64 CPU (`16`-lane AVX-512 batch seed extraction + single-instruction `__m256i` 8-way CAM probe + AVX-512 prefix-scan X-drop/DP) produce **cryptographically byte-identical `.maf` outputs** regardless of CPU vs. GPU backend or GPU count (`1..K` GPUs).

4. **Stage 3 (`Block-MSA & HAL-Free .avmsa`) — AVX-512 Vectorized Two-Tier Haplotype-Collapsed Löytynoja-Goldman MSA & Instant Reprojection**
   - Collapses identical haplotypes losslessly and aligns intra-clade haplotypes in $O(U \cdot L)$ via backward column-map projection, followed by top-level weighted `ProfCol` anti-ILS UPGMA and two-pass leave-one-cluster-out iterative refinement ($O(1)$ wrt $N$), accelerated `4×` via 16-lane AVX-512 Kogge-Stone max-plus scans and exact `M32` division-free Sum-of-Pairs scoring.
   - Emits standard UCSC `MAF` + a binary `.avmsa` coordinate index supporting **`< 1 ms` random-access locus slicing** (`neo_wga query`), **arbitrary target-reference whole-genome reprojection** (`neo_wga reproject --ref`), and **instant pairwise / all-to-all MAF export** (`neo_wga reproject --pair / --all-pairs`) with **zero HDF5 HAL dependency**.

---

## Headline Benchmark vs. Progressive Cactus v4.0.0 (`10` Real Avian Genomes, `11.19 Gb`)

Both `NeoWGA v2.3` backends (`72C AVX-512 CPU` and `3× RTX A6000`) produce **100% byte-for-byte identical `.maf` outputs** (`SHA-256: 81650124d6a8e9e013e94e4970672d0950426134d960f4eb8aec8caf481bb2da` across `17.36 GB` / `15,587,016` blocks):

| Metric (`11,194,017,386 bp`, `297,850` scaffolds) | `Progressive Cactus v4.0.0` (`72C`) | **`NeoWGA v2.3` (`72C AVX-512 CPU`)** | **`NeoWGA v2.3` (`3× RTX A6000`)** |
| :--- | :---: | :---: | :---: |
| **Core WGA+MSA Wall Time** | `17.31 h` (`62,308 s`) | **`13.15 min` (`789 s`, `79.0×` faster)** | **`12.32 min` (`739 s`, `84.3×` faster)** |
| **Warm End-to-End (incl. Load + Export)** | `17.31 h` (`62,308 s`) | **`14.95 min` (`897 s`)** | **`14.05 min` (`843 s`)** |
| **Peak RSS Memory** | — | **`101.30 GB`** | **`101.32 GB`** |
| **Output `.maf` `SHA-256` Equivalence** | — | **`81650124...` (100% Bit-Identical)** | **`81650124...` (100% Bit-Identical)** |
| **Total Unique Aligned Genome** | `8,469.05 Mb` (`75.66%`) | **`9,377.29 Mb` (`83.77%`)** | **`9,377.29 Mb` (`83.77%`)** |
| **NCBI RefSeq `1-to-1` CDS Ortholog Precision** | `99.24%` | **`99.77%`** | **`99.77%`** |
| **Paralog Gene FDR (Lower = Better)** | `0.757%` | **`0.226%` (`3.35×` lower)** | **`0.226%` (`3.35×` lower)** |
| **Strict `1-to-1` Orthologous Genes (`101,423`)** | `95.89%` (`97,256`) | **`95.36%` (`96,721`)** | **`95.36%` (`96,721`)** |
| **UCSC 77-Vertebrate CNE / `UCNE700` Recall** | `93.20%` / `96.39%` | **`93.42%` / `96.54%`** | **`93.42%` / `96.54%`** |
| **In-Frame Codon Phase Accuracy** | `99.69%` | **`99.54%`** | **`99.54%`** |

---

## Build Instructions

```bash
# Multi-core x86-64 AVX-512 CPU build
make cpu

# NVIDIA CUDA Multi-GPU build (Ampere sm_86 / Ada / Hopper)
make cuda
```

---

## Command-Line Usage

`neo_wga` natively accepts standard **Progressive Cactus `seqFile`** inputs (optional Newick header line — ignored by default in prior-tree-free mode — followed by `<speciesName> <fasta_or_gz_path>` lines):

```bash
# 1. End-to-end Multi-Genome Alignment (Strict O(N) default; add --legacy-on2 for O(N^2) ablation)
./bin/neo_wga run birds10.seqfile results/birds10_out --gpu -t 64 --cache-dir data/birds10/cache2b

# 2. Precompile an individual FASTA / FASTA.GZ assembly into a binary bundle
./bin/neo_wga prep galGal6.fa.gz cache2b/galGal6.avian2b --name galGal6 --clade Galliformes -t 32

# 3. Extract a multi-species MAF alignment slice for any genomic interval in < 1 ms
./bin/neo_wga query results/birds10_out.avmsa galGal6:chr28:1000000-1005000

# 4. HAL-free Whole-Genome Reference Reprojection & Pairwise / All-to-All MAF Export
./bin/neo_wga reproject results/birds10_out.avmsa taeGut2_ref.maf --ref taeGut2 -t 64
./bin/neo_wga reproject results/birds10_out.avmsa pair.maf --pair galGal6 taeGut2 -t 64
./bin/neo_wga reproject results/birds10_out.avmsa pairs_maf/ --all-pairs -t 64
```

---

## Reproducible Benchmark Suite

- **Alignathon Exact Single-Base Column-Pair & Interval Ground-Truth vs Progressive Cactus v4.0.0 (`S1-10sp`)**:
  ```bash
  python3 benchmarks/run_s1_exact_columns_vs_cactus.py
  ```
- **Empirical Complexity & Accuracy Scaling (`N = 10 -> 20 -> 40 -> 80 -> 160` Genomes)**:
  ```bash
  python3 benchmarks/run_on_scaling_bench.py
  ```
- **Compact 3-Minute Real Avian Biological Ablation Suite (`p3-mini`, `1.17 Gb` across 10 Birds, `13,577` 1-to-1 Genes)**:
  ```bash
  python3 benchmarks/run_p3_mini_bench.py --tag ablation_test
  ```
- **Independent External Biological Blind Validation on 10 Real Avian Genomes (`11.19 Gb`, NCBI RefSeq 1-to-1 CDS + UCSC 77-Vertebrate CNEs + RepeatMasker)**:
  ```bash
  python3 benchmarks/run_p3_real_biology_bench.py
  ```
