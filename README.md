# VERNIER (`vernier-sc`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/vernier/blob/main/paper/VERNIER.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**v0.5.2** · Universal zero-tuning-knob single-cell read mapper and quantifier: raw FASTQs in, a splice-aware count matrix out, ready for [Meniscus](https://github.com/openevidence/meniscus).

https://github.com/user-attachments/assets/6743d3ae-928d-4ccf-8abc-e73a460cca18

*Explainer film (4:30, 1080p60) — recorded on v0.4.0 (prior to the 2.9–3.8× CPU speedup and unique 1-edit whitelist matching in v0.4.1–v0.4.2). Full 1080p60 master MP4 is attached to the [v0.4.2 release](https://github.com/openevidence/vernier/releases/tag/v0.4.2).*

## Known limitations (0.5.2)

- **Breaking change — index format bump (`VER5`):** Indexes built with v0.5.1 (`VER4`) or earlier are rejected on load with an actionable error. Rebuild existing indexes once with `vernier index`.
- **Cell caller false positives on structureless nulls:** The v0.5.x cell caller is unchanged from v0.5.0–v0.5.1. It still over-calls smooth depth gradients (4,846 of 4,996 vs. STARsolo 2,959 of 4,991) and constant-density Poisson nulls (488/500, 2,000/2,000, 6,000/6,000). Use the unfiltered count matrix directly until v0.6.0's compositional caller ships.
- **Wrong-species cross-mapping:** Between human and mouse (100k reads), v0.5.2 maps 21,581 human-on-mouse and 45,747 mouse-on-human EM UMIs (slightly below v0.5.1's 21,807 and 46,479, which were 2.07×–3.21× above STARsolo EM; `est_err_rate` is 0.089–0.105 vs. 0.008 same-species).
- **Residual full-genome mirror differences:** Full GRCh38 contig reversal (0/1,088,884) and chr22 mirror (0/5,836) are exact. Full-GRCh38 mirroring leaves small tie-break residuals on 2M PBMC 3' (258/1,088,929 > 1e-4), 2M PBMC 5' (39/874,603 > 1e-4), and 15k ONT (0 unmapped, 7 chrom, 8 gene diffs).
- **Remaining archive chemistries:** Blind PacBio MAS-Seq (`SRR33666354`) and ONT 10x cDNA (`SRR14739216`) now exit cleanly with code 3 instead of writing a 1-cell pseudobulk matrix or crashing (use `--allow-unbarcoded` for bulk long reads). Staggered sci-RNA-seq3 (1-bp stagger at bases 23–24) and multi-part PIP-seq (`SRR24482193`) are queued for v0.5.3.
- **Intergenic Alu repeat tradeoff:** Pooled drop-all repeat filtering (cap 256) cuts chr1 repeat bias 6.9× and halves intergenic L1 false gene capture (2.34% to 1.33%), while raising strict intergenic Alu false gene capture from 16.43% to 21.19% (total intergenic 5.05% to 5.52% across 125,703 reads) via flanking seeds hitting intronic Alus.

## Why VERNIER?

- **No chemistry flags.** VERNIER infers barcode and UMI positions, read orientation, stagger, split-pool linkers, and long-read adapters straight from raw FASTQs. It recovers 15/15 internal layouts and 7/7 frozen open-pack real layouts exactly (see Benchmarks).
- **One splice-aware engine for short and long reads (50 bp to 15 kb).** Pseudoaligners drop splice junctions and long reads; `STARsolo` needs 27.6–57.5 GB RAM; `minimap2` needs 16–19 GB and misses short spliced overhangs.
- **Small, fast index.** Full human GRCh38 + GENCODE v46 builds in 74.2 s (32 cores) into 3.15 GB (SI) on disk, with 4.5×–8.2× lower peak RAM than `STARsolo` and 2.8× lower than `minimap2`.
- **Whitelist-free quantification.** Barcode errors are corrected without a whitelist, UMIs are deduplicated, and per-cell EM keeps spliced + unspliced + ambiguous equal to the total.
- **Direct handoff.** Output is an unfiltered, ambient-preserving `AnnData` that goes straight into `Meniscus().fit_transform(adata)`.

## What's new in v0.5.2

- **Exact reference-order invariance & canonical alignment (`VER5`):** Contigs sort by name, syncmers and repeat/junction/L2 postings use strand-pooled drop-all filtering (cap 256, including long reads), and chaining uses bidirectional mirrored DP. Full GRCh38 contig reversal has 0 diffs; chr22 mirror drops from 119 to 0; chr1 repeat bias drops 6.9×.
- **7 of 7 exact blind layouts (up from 3 of 7):** 2-strided conditioning and 4-fold cross-fit fix Multiome GEX (`SRR16976508`, UMI r = 0.9991) and untrimmed 10x 5'. Dead-N clipping rescues Drop-seq, CEL-Seq2, and SORT-seq; unbarcoded PacBio/ONT and non-RNA ADT/HTO/ATAC exit cleanly with code 3.
- **Exonic strand voting & deduplicated pilot:** Pilot sampling deduplicates by `(cb, umi, canonical_seq)` and votes on spliced/exonic alignments first (`>= 0.80` majority and two-sided Binomial `alpha = 0.001` over `>= 20` votes). Multiome 3k GEX and PBMC 10k v3.1 call forward strand 1 while partly-stranded (60–80% sense) and unstranded libraries stay unstranded (0).
- **Uniform-quality safeguard & faster mapping:** Zero-variance quality streams (files, FIFOs, `.sra`) emit a `UserWarning` and keep all UMIs (`Q30 == Q10 == Q3`). An 8-bp RC table, 0-mm end extension, and 2-thread R1/R2 gzip pre-pass cut 2M PBMC map time 10.4% (6.43 to 5.76 s; e2e 10.62 to 12.73 s).
- **Open constant inventory:** Removed the 6.0 linear-collapse cutoff; 6 open non-derived constants remain documented in the table below (Stage-6b EM contrast, 8-bp 5'-prefix window, pooled repeat cap 256, UMI Phred cutoff 0.35, `unused_self < 0.5`, and `strand >= 0.80`).

## What's new in v0.5.1

- **Coordinate-sorted `.sra` strided probing:** `vernier probe` and `detect_chemistry` sample 32 evenly spaced blocks across multi-block `.sra` archives, resolving coordinate-sorted 10x Flex libraries (`SRR35596074`, 93.8% 16-bp barcode match to Cell Ranger).
- **Untrimmed 150×150 oligo-dT guard, stagger-IQR fix & disjoint-cluster cross-fit:** Fixes untrimmed 10x 5'/3' (`ERR13866560`, `SRR27956873`, `SRR31352731`) and STRT-seq (`DRR811656`) layouts with zero regressions vs v0.5.0 on Parse Evercode split-pool reads.
- **Native TSO concatemer status & structured CLI exit 3:** `vernier probe` emits `tso_diagnostics` and classifies unresolved >= 50% tandem TSO concatemer libraries (`MSK0779`) as `tso_concatemer_artifact` (exit 3); `vernier map` and `detect-chemistry` return JSON + exit 3 instead of tracebacks.
- **Bit-exact alignment & SAM-on/off parity (`max |diff| = 0.0` vs v0.5.0):** Zero-backtrack scoring when SAM is disabled (with explicit soft-clip extents for MDL null gating), exact prefix-max chaining early-break, dynamic chaining tightening, and paired C-API deduplication.
- **Known limitation (cell caller unchanged from v0.5.0):** `p_cell` over-calls synthetic no-knee noise nulls (17,477 / 20,000 rising-depth 1-10 UMI dust; 46,842 / 50,000 flat Poisson lambda=6; 22,135 / 50,000 lambda=1.5). Trust the unfiltered barcode-by-gene matrix until v0.6.0's compositional caller ships.

## What's new in v0.5.0

- **Native `.sra` reading (`libncbi-vdb`):** `vernier probe` and `vernier map` read local `.sra` archives in-process via optional `dlopen`, eliminating `fasterq-dump` temp disk (0 GB vs 22 GB, 115.3 s vs 197.4 s on 34.76M spots, 0.0 max diff). FASTQ inputs keep zero external dependencies.
- **Sharded cluster mapping:** Split `.sra` runs across `--spot-range START:END` workers with `--layout-from probe.json` and `--emit-shards`, then run global UMI dedup, EM, and cell calling once in `vernier merge` (0.0 max diff on 4-way and 16-way shuffled merges of a 3.95 GB, 91.14M-spot `.sra`).
- **Bug fix — automatic barcode detection (`v0.2.0`–`v0.4.5`):** Fixed a bug where contiguous 8-base cross-fitting could start the cell barcode at base 8 (dropping the first 7 bases) on some 28–29-base R1 10x 3' v3 runs, or invert the two barcode blocks on some 34-base R1 runs. Check past runs via `vernier probe --json` (`inferred_layout.cb_spans` / `cb_len`; standard 10x 3' v3 is `[[0, 16]]` / 16) and re-map any affected run with `v0.5.0` (note: this 9-bp truncation still persists in v0.5.0 and v0.5.1 on some 28×90 10x Multiome GEX runs such as `SRR16976508`; resolved in v0.5.2).

## What's new in v0.4.3

- **Ambient-aware snRNA cell-caller refinement:** Adds a continuous, zero-RNG, dual-reference Bhattacharyya check against both the candidate lower quartile and empirical empty droplets after the 1D knee. Across six deep high-ambient snRNA libraries, called droplets drop from 489,498 to 85,998 (97.8% author recall; 2.25% inside the soup band pruned), with zero call flips on 89 clean SRA libraries and PBMC 2M (1,228 cells).

## What's new in v0.4.2

- **Unique 1-edit whitelist match (#1):** Whitelist barcode rescue now requires a unique 1-substitution neighbor across native and Python paths (no arbitrary first-match tie-breaking; whitelist-free mode unchanged).
- **Smart-seq3 / Smart-seq3xpress auto-detection:** Automatically detects 5'-anchored UMI-tag reads, deduplicates them into `adata.X`, and stores untagged internal Tn5 reads in `adata.layers['internal_reads']`.
- **Dead-cycle-N chemistry detection:** Uses conditional non-N agreement and squared Cohen's kappa window ranking (76/76 real dataset detections exact).

## What's new in v0.4.1

- **v0.4.1 CPU speedup & FIFO streaming:** 2.9x–3.8x faster mapping (PBMC 2M plain 4.76 s / 420,602 pairs/s on 32 cores, 1.68x faster than STARsolo at 6.60 GB peak RAM; PBMC 20M gz 48.95 s, 55.99 s wall via FIFO) with runtime-dispatched AVX2/FMA/BMI2 and portable scalar fallback. Single-pass paired `.fastq.gz` streaming works on POSIX FIFOs/pipes with zero rewind.

## What's new in v0.4.0

- **Better splicing:** per-base Bayesian splice density lifts short-read annotated splice F1 from 83.54% to 88.33% and novel splice F1 from 58.82% to 75.10%, with 0.00% unspliced false junctions.
- **Zero decoy hits:** a new MDL null gate cuts decoy false positives from 35/1,100 to 0/1,100.
- **Clean pseudogenes:** per-gene splice masks cut false spliced-layer UMIs on intronless retro-pseudogenes by about 99.8%.
- **Accurate UMI saturation:** cavity inversion cuts inDrop saturation error from −59.12% to −1.72%.
- **Index-compatible:** existing VER4 indexes from v0.3 load unchanged.

Full release history: [CHANGELOG.md](CHANGELOG.md).

## Install

```bash
pip install vernier-sc
pip install "vernier-sc[meniscus]"   # optional: Meniscus handoff
pip install "vernier-sc[gpu]"        # optional: CUDA lookup accelerator
```

Prebuilt wheels for Python 3.10+ cover Linux (x86_64, aarch64, multi-core OpenMP) and macOS (arm64, x86_64, single-threaded), so no compiler is needed. Source builds need a C++20 compiler and `zlib` headers.

## Quick start

```python
from vernier import Vernier
import meniscus

# Build (or load with Vernier.load_index) a whole-genome index
v = Vernier.from_reference("genome.fa", "genes.gtf", n_threads=32, save_index_path="grch38.vidx")

# Blind chemistry detection + splice-aware mapping + quantification
# (multi-lane: pass ([lane1_R1, lane2_R1], [lane1_R2, lane2_R2]))
adata_raw = v.map_and_quantify(["sample_R1.fastq.gz", "sample_R2.fastq.gz"])

# Ambient-preserving handoff
adata_clean = meniscus.Meniscus().fit_transform(adata_raw)
```

Output layers satisfy `X == spliced + unspliced + ambiguous` exactly:

- `adata.X`: total gene UMIs, exonic + intronic (like `STARsolo` GeneFull).
- `layers["spliced"] + layers["ambiguous"]`: exonic UMIs (like `STARsolo` Gene).
- `layers["unspliced"]`: intronic, nascent pre-mRNA UMIs.

```bash
vernier index --fasta genome.fa --gtf genes.gtf -o grch38.vidx --threads 32
# Fast zero-index streaming preflight triage (~0.3-2.3 s on 10+ GB .fastq.gz; exit 0=ok, 2=corrupt/empty, 3=non-droplet)
vernier probe R1.fastq.gz R2.fastq.gz --json

vernier detect-chemistry --index grch38.vidx sample_R1.fastq.gz sample_R2.fastq.gz
vernier map --index grch38.vidx -o counts.h5ad --threads 32 sample_R1.fastq.gz sample_R2.fastq.gz
# Multi-lane paired-end run
vernier map --index grch38.vidx -o counts.h5ad --threads 32 --r1 L1_R1.fastq.gz L2_R1.fastq.gz --r2 L1_R2.fastq.gz L2_R2.fastq.gz

# Direct local .sra mapping (zero fasterq-dump temp disk; requires optional libncbi-vdb)
vernier probe run.sra --json > probe.json
vernier map --index grch38.vidx -o counts.h5ad --threads 32 run.sra

# Distributed spot-range sharding + exact order-invariant global merge
vernier map --index grch38.vidx --spot-range 0:25000000 --layout-from probe.json --emit-shards s0.vsh run.sra
vernier map --index grch38.vidx --spot-range 25000000:50000000 --layout-from probe.json --emit-shards s1.vsh run.sra
vernier merge --index grch38.vidx -o counts.h5ad --threads 32 s0.vsh s1.vsh
```

## Benchmarks

### v0.5.2 vs. v0.5.1 Verification Summary

Measured on 32-core Linux hosts (16 threads on the 7-dataset open evaluation pack; same-host 3× interleaved at 32 threads for GRCh38 build and 2M PBMC, SI GB):

| Benchmark | v0.5.1 | v0.5.2 |
|---|---:|---:|
| Frozen open pack blind layouts exact | 3 / 7 | 7 / 7 |
| Frozen open pack mean barcode Jaccard | 0.3928 | 0.6825 |
| CellBench 10x v2 wall time (16t) | 164.9 s | 173.7 s |
| Soneson pancreas E15.5 wall time (16t) | 184.4 s | 219.5 s |
| Multiome GEX `SRR16976508` wall time / UMI r | 145.2 s / — | 176.0 s / 0.9991 |
| FASTA contig-order shuffle pseudobulk r / max diff | 0.8553 / 6.000 | 1.0000 / 0.000 |
| RC cDNA barcode Jaccard | 0.9972 | 1.0000 |
| GRCh38 chr22 mirror differing entries (7,387 reads) | 119 | 0 |
| Full GRCh38 reversed-contig perm diffs (2M PBMC) | 191,787 | 0 |
| GRCh38 build median wall / disk (32t) | 63.18 s / 2.958 GB | 74.17 s / 3.148 GB |
| 2M PBMC map median wall / gene-assigned (32t) | 6.43 s / 1,680,744 | 5.76 s / 1,699,826 |
| Short-read annotated / novel / microexon splice F1 | 97.81% / 93.61% / 98.18% | 98.57% / 95.83% / 99.50% |
| Long-read HiFi 1% / ONT 5% / ONT 10% splice F1 | 97.29% / 96.86% / 93.04% | 99.30% / 96.52% / 92.50% |
| Real ONT direct RNA mapped / spliced (656,225 reads) | 93.17% / 455,724 | 93.19% / 461,773 |
| Decoys / poly-A false positives | 0 / 0 | 0 / 0 |

### Independent Open Benchmark (v0.5.1, 13 Unseen Real Datasets)

On 13 unseen real-data open benchmarks (containing 2 Multiome GEX libraries and no 5' library; measured on `vernier-sc==0.5.1`), blind chemistry detection succeeded on **7 of 13** datasets (all standard 10x 3' v2/v3/v3.1, barnyard, and 1 of 2 Multiome GEX) and failed on **6 of 13** (4 of 6 blind-chemistry failures resolved in v0.5.2; see Known limitations and the v0.5.2 table above):

- **Memory & accuracy on the 7 succeeding datasets:** Peak RAM is **4.5× to 8.2× lower** than STARsolo 2.7.11b (3.66 to 9.10 GB vs. 27.57 to 57.51 GB; **7 of 7 wins**). Barcode Jaccard is 89.9% to 98.5% (96.8% to 100.0% recall), per-cell UMI Pearson is 0.988 to 0.999, float64 layer conservation holds within float32 storage ULP (1.34e-5 to 9.77e-4), and barnyard singlet purity is 99.59% vs. 99.45% (collision rate 0.099% [1 of 1,013] vs. 0.482% [5 of 1,038]). All-gene pseudobulk log1p Pearson vs. STARsolo GeneFull is 0.833 to 0.885 (0.897 to 0.960 on STAR-expressed genes).
- **Speed vs. STARsolo (6 cleanly measured succeeding runs, 16 threads):** **3 wins, 1 tie, 2 losses** — faster on barnyard (316 s vs. 404 s) and Soneson pancreas (186–187 s vs. 197–208 s); tied on PBMC 10k v3.1 (2,263 s vs. 2,318 s); slower on CellBench 10x v2 (164 s vs. 152 s) and Multiome 3k GEX (1,010 s vs. 729 s). PBMC 5k v3 took 2,418 s while STARsolo finished GeneFull+Gene in 1,193 s before Velocyto interruption (excluded from W/T/L). Note `simpleaf`/`piscem` is roughly 4× to 5× faster (35–537 s) when splicing and long reads are not needed.
- **Determinism:** Paired read-order shuffle, R1/R2 swap, 5-repeat determinism, and disk-spill parity are bit-exact (max abs diff 0.0).

Historical v0.4.2–v0.5.1 numbers below are in [`benchmarks/numbers.json`](benchmarks/numbers.json); v0.5.2 deltas are in the verification table above. Peak memory is measured in clean subprocesses on the same 32-thread machine. VERNIER's PBMC time covers index load, chemistry detection, alignment, and quantification through `AnnData`; other tools are timed end-to-end on the command line.

### Indexing and real-data scale (full GRCh38 + GENCODE v46)

![Full GRCh38 index scaling, short/long splice fidelity, and real ONT direct-RNA performance](figures/fig1_unified_splice_and_ram.png)

| Tool | Scope | Index build | Build peak RAM | Index on disk | 2M PBMC end-to-end | PBMC peak RAM | Flags / whitelist |
|---|---|---:|---:|---:|---:|---:|---|
| **VERNIER v0.4.2** | **Whole genome + splice (short and long)** | **39.9 s** | **5.98 GB** | **2.96 GB** | **16.94 s** | **6.54 GB** | **0 / none** |
| `STARsolo` (EM) 2.7.10b | Whole genome + splice (short) | 1,247.9 s | 34.97 GB | 27.79 GB | 13.87 s | 33.64 GB | 8 / required |
| `minimap2` 2.31 (splice) | Whole genome + splice (long) | 82.5 s | 19.10 GB | 11.01 GB | — | — | Long reads only |
| `kallisto\|bustools` 0.52 | Transcriptome only | 153.2 s | 4.12 GB | 0.40 GB | 22.05 s | 4.01 GB | 4 / required |
| `piscem\|alevin-fry` 0.19 | Transcriptome only | 9.2 s | 3.62 GB | 0.21 GB | 3.32 s | 1.40 GB | 5 / required |

- **PBMC breakdown:** 14.02 s mapping + 0.87 s quantification; 20M pairs peak at 6.96 GB (v0.3.0).
- **Real ONT direct RNA (ERR12185721):** 15,000 reads align in 3.11 s (99.09% mapped); v0.2.0 was 4.2× faster than `minimap2` (5.92 s vs 24.81 s) at 2.8× lower RAM (5.78 GB vs 16.28 GB).
- **Full 656,225-read ONT run (v0.3.0):** 93.28 s at 9.63 GB peak RAM, 93.09% mapped, 0 CIGAR inconsistencies.

### Chemistry detection, splicing, and null calibration

![Blind chemistry detection, coupled EM ablations, variants, and decoy calibration](figures/fig2_blind_chemistry_and_quantification.png)

- **Blind chemistry:** 15/15 exact layouts across 10x 3' v2/v3, 10x 5', R1/R2-swapped 10x, shallow 10x, Drop-seq, Parse, inDrop, Smart-seq2, PacBio Kinnex, noisy ONT 10x, and 4 real public datasets.
- **Short-read splicing (20% of junctions held out as novel):**

| Metric | VERNIER v0.4.2 | `STAR` |
|---|---:|---:|
| Annotated splice precision / F1 | 99.85% / 88.33% | — / 84.09% |
| Novel splice precision / F1 | 99.30% / 75.10% | — / 58.67% |
| Novel / annotated microexon F1 | 96.73% / 95.95% | 75.2% / — |
| Overhang recall at 4 / 6 / 8 / 12 / 16 bp | 39.3% / 64.5% / 81.7% / 94.3% / 95.9% | 8 bp: 57.0% |
| Unspliced intronic false junctions | 0.00% | 0.0% |

- **Long-read splice F1:** HiFi 0.3% error 96.33% (98.53% precision), ONT 4% 98.39%, ONT 10% 96.30%. `STARlong` gets 94.1% / 1.3% / 0.0%; `minimap2` gets 99.0% / 98.8% / 97.5%.
- **Variants:** het SNV alt balance 50.17%; exact 3D deletion CIGAR 98.31%; 0 CIGAR inconsistencies across all reads.
- **Decoys:** 0/1,100 total decoy false positives (including 0/200 telomere and microsatellite repeats) and 0/5,000 poly-A, while coding *HTT* CAG repeats still map.

### Real 10x PBMC 1k v3 (2M pairs) → Meniscus

![Real PBMC 1k v3 concordance against STARsolo EM, runtime/RAM frontier, Meniscus UMAP, and splice layers](figures/fig3_real_pbmc_and_meniscus_handoff.png)

- **Concordance with `STARsolo` (Gene EM, 1,200 shared cells, no flags or whitelist):** per-cell UMI r = 0.99984; pseudobulk log1p r = 0.9610 on all expressed genes (0.9752 on STAR-expressed genes); Spearman 0.9513.
- **Layer conservation:** max error of S + U + A against X is 1.65e-9.
- **Meniscus handoff:** all 1,230 called cells plus 91,505 ambient droplets go straight into Meniscus (1.23 s), resolving T, NK, B, plasma, monocyte, dendritic, and platelet populations.
- **Determinism:** bit-exact across 5 vs 12 threads, in-memory vs 32-shard disk spill, and read-order shuffles on 400,000 real PBMC pairs.

<details><summary>Fixed internal constants</summary>

VERNIER exposes zero dataset-specific tuning knobs. Substitution scores, base composition, splice PWMs, intron-length densities, strandness, and the shuffle-null location are calibrated from the GTF and the reads. Principal fixed constants in `src/`:

| Subsystem | Fixed constants | Rationale |
|---|---|---|
| Index layout (VER5; rebuild required from v0.5.1) | k = clamp(⌈log₄ G⌉, 12, 20), s = ⌈k/2⌉, t = ⌊(k − s)/2⌋; `B_CACHE` 16; strand-pooled drop-all postings cap 256 (junction cap 32, L2 cap 48); L2 pair span 8–48 bp (heavy range 17–256); junction syncmers with ≥ 3 distinct bases; 64 kb gene bins; 16 build shards; base-composition clamp [0.02, 0.48] | Derived from genome length G and the 64-byte cache line |
| Chaining and alignment | Chaining penalties (0.12, 0.65, 0.04, 2.0, 0.06, 2.5, 0.8); abs(dd) ≤ 35; `gap_q > 4000`; `max_intron = max(500 kb, 3*p99)`; lookback 128; `ch_window = 0.20 * max_ch_sc`; `max_try` 24; `unused_self < 0.5` sub-chain suppression; annotated splice score `log2_rho_annot_odds - log2(deg) + clamp(0.5*(PWM - mu_PWM), -4.0, 0.5)` (odds −1.0 in overhang rescue, 0.0 in final scoring); de novo score `log2_rho_novel (-2.0) + 0.5*PWM + (intron_logp[lb] - lb) - log2(n_shifts)` (17 overhang / 13 microexon shifts; PWM prefilter 14.0; symmetric equivalence-class de-novo cap <= 4 chains; O(1) annotated rescue on all chains); junction-anchor budget `max(256, 4L)`; L2 budget 128; weight floor 2⁻³⁰; soft-clip 0.35/bp; `mm_window = 0.8 * (match - mismatch)`; band 14–160; 4096 bp DP chunks; X-drop 25; 8-mer bridge (180/70 kb, scores 22/14); overhang ≤ 45 bp; homopolymer 0.75; 80 kb scan (anchored exon ≥ k + 2 or ≥ 3 blocks); microexons 6–26 bp; gene overlap `in_ov <= 10`, `ex_ov >= 15`, ±3 bp | One alignment equation for all read lengths |
| Null and pilot calibration | Min-hash pilot of 1,000 paired / 400 long reads (1,000 for the CIGAR error model, 250 for shuffles); exonic/spliced strand majority ≥ 0.80 with two-sided Binomial α = 10⁻³ (≥ 20 votes; molecule-deduplicated pilot); single α = 10⁻³ (9.966 bits); exponential-tail scale 1/ln 2, bounded by Karlin–Altschul `log2(G * L)`; MDL mixture `Q_mix = (1/5)(Q_0 + Q_KT1 + Q_KT2 + Q_KT3 + Q_per)` (periods 1..12, Beta(0.5, 0.5)-Binomial error, KT α = 0.5); one Eulerian shuffle per read when `mdl_adj < -0.25 * n_acgt` or `eff_score < thr + 2*ALPHA_BITS` | One dinucleotide-shuffle null |
| Chemistry and quantification | Chemistry entropy 1.2/1.35, coverage 0.92, agreement 0.35–0.60; adaptive pilot 10k → 64k → 160k (< 120 pairs); long-read cassette yield ≥ 0.35, IQR ≤ 6 bp; standard 5' TSO terminators; UMI mean Phred error < 0.35 (bypassed on zero-variance uniform quality with warning); ≤ 1 N per barcode; 2-strided 8-bp / 4-fold cross-fit; UMI span 4–24 bp; single-block CB ≤ 36 bp; 32 spill shards (`VERNIER_SPILL_RECORDS` = 4M); `m_space >= 1000`; `n_genes >= 100`; barcode parent ≥ 10 reads, 20× prior, LBF (−4, −15, 1.5, 500); EM tol 1e-3 (max 200 iterations); cavity inversion: 256-point geometric λ table from ≤ 0.5 / M_eff, golden-section search on [−10, 2.5] for 40 iterations, `MAX_C` 128, `C_max` ≤ 512, unsaturated PCR PMF at u < 0.002 M_eff (≥ 50 molecules, else all), ≥ 20 counts per position; Zipf cell caller G = 200, σ = 4, slope > 1.0, score `slope * rel_mid^2` | Standard information-theoretic and convergence tolerances |

</details>

## Limitations

- **Stream & SIMD determinism scope:** Full-file read-order permutation invariance holds for regular seekable files (non-seekable paired streams calibrate from the first 262,144 valid records). Equal-score gapped CIGAR placement and exact-score chain ties are not bit-exact between AVX2/FMA float DP and scalar double DP (0.00 pp benchmark change).
- **Speed:** 2M PBMC pairs take 16.94 s, faster than `kallisto|bustools` (22.05 s) and within 1.22× of `STARsolo` (13.87 s) at 5.1× lower RAM; `piscem|alevin-fry` is 5.1× faster when splicing and long reads are not needed.
- **Retro-pseudogenes:** strict per-cell EM leaves exonic counts split between parent genes and exact-copy pseudogenes (e.g. RPL21 / RPL21P16: 1,875 / 1,414 vs `STARsolo` 3,566 / 104).
- **Cell calling:** the one-dimensional knee caller may split two real populations that differ about 10× in depth; all droplets are kept for downstream callers.
- **GPU:** the CUDA accelerator covers only batch seed lookup and runs at 0.87× of a 32-core CPU.
- **Platforms and scale:** macOS wheels are single-threaded; total stored postings cap at 2³² (about 30 Gbp of genome).

Every measured edge case is listed in [CHANGELOG.md](CHANGELOG.md#known-limitations-in-detail).

## Citation

```bibtex
@software{tarashansky2026vernier,
  author  = {Tarashansky, Alexander},
  title   = {VERNIER: Universal Zero-Tuning-Knob Single-Cell Read Mapper and Quantifier},
  version = {0.5.2},
  year    = {2026},
  url     = {https://github.com/openevidence/vernier}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
