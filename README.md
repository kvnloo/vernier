# VERNIER (`vernier-sc`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/vernier/blob/main/paper/VERNIER.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**v0.9.7** · Universal zero-tuning-knob single-cell read mapper and quantifier: raw FASTQs in, a splice-aware count matrix out, ready for [Meniscus](https://github.com/openevidence/meniscus).

https://github.com/user-attachments/assets/6743d3ae-928d-4ccf-8abc-e73a460cca18

*Explainer film (4:30, 1080p60) — recorded on v0.4.0 (prior to the 2.9–3.8× CPU speedup and unique 1-edit whitelist matching in v0.4.1–v0.4.2). Full 1080p60 master MP4 is attached to the [v0.4.2 release](https://github.com/openevidence/vernier/releases/tag/v0.4.2).*

## Known limitations (0.8.0)

- **Compositional calling vs. depth filtering:** Without a depth knee, 0.6.0 drops 174 of 1,228 real small lymphocytes on 2M PBMC (1,054 kept + 1 new = 1,055; cosine 0.966 to soup) and reduces thinned-PBMC recall (787/476/326/8 at 60/40/20/5%; 10% varies 9–228 across draws, 91 on our seed). All barcodes stay in the unfiltered matrix with `p_cell` (`alpha / (alpha + q)`) and UMIs.
- **Pre-filtered matrices and single-line plates:** On pre-filtered PBMC cells alone, 0.6.0 calls 781 of 1,228; on a homogeneous one-cell-line 384-well plate with zero empties (identical to constant-density Poisson), it calls 0 of 384. Use the unfiltered matrix directly on pre-filtered or single-line plates.
- **10x Flex and non-10x protocols:** On Flex (`SRR35596074`), 0.6.0 calls 8,479 vs. 4,096 in 0.5.2 but drops 512 of 4,096 (median 675 UMI) and adds 2,203 calls under 100 UMIs (39 at <=10 UMI; 40–99 across 5 seeds, median 68; guard has no effect there). Drop-seq (100% recall + 16,835 lower-UMI beads, Jaccard 0.0719) and 8-bp plates lower mean open Jaccard from 0.6825 to 0.5997.
- **Residual low-UMI calls and seed flips:** The split-conformal guard cuts <=10-UMI calls to 13 on multi-lane PBMC v2 (5 <=5 UMI) and 10 on PBMC v3 (8 <=5 UMI); remaining <=10-UMI calls (and 6–10-UMI single-gene bursts) come from Component A's gamma tail. Five-seed union flip share is 2.24% (2M PBMC), 2.34% (Flex), 0.41% (500k 5'), and 29.6% (8/27) on 400k PBMC.
- **No-UMI paired-end and prefix bias:** Paired-end mapping exits 3 when `umi_len == 0` to block scATAC-seq (pass `--allow-unbarcoded` for no-UMI Smart-seq2 like `SRR15905905`). Prefixes leaving <400 diverse reads in 160k reads exit 3; rescued 100%-duplicate prefixes emit `droplet_ok` with confidence 0.0 (0.996–0.998 at 80%–98%).
- **Backward-compatible index loading and splice-layer meaning:** v0.9.1 writes VER6 indexes (+5.5% on disk) and loads legacy v0.7.x VER5 indexes directly with zero-sidecar bit-exact recovery (no rebuild required). Its spliced layer holds strictly exon-consistent molecules, unspliced holds intronic reads, and ambiguous holds reads consistent with both.
- **Close relatives, mutated V genes, and exact ties:** Foreign UMIs drop 6.4x (cow) to 48.3x (SRA Lite mouse; rat/chicken to 0), baboon drops 33.0% (53709), and heavily mutated V genes keep ~32% of reads at 15% divergence (72% at 10%, vs 73% / 91% in v0.7.0). Full-GRCh38 genome mirroring can leave minor exact-tie residuals.
- **Audited internal constants:** All fixed internal constants (13 carried from v0.7.0 plus `ORDINARY = 0.001`, `cleavage_window = 24`, query-time 256-hit cap, split-pool layout constants, and 6 swept sensitive + 2 mild detector constants; v0.8.0 scATAC constants retired) are listed in the Fixed internal constants table below and in `CHANGELOG.md`.
- **Empty gel-bead shoulders in high-ambient libraries:** When 1-UMI ghosts outnumber physical droplets and empty gel beads form a 100–499 UMI plateau, 0.6.x can over-call them (e.g. `SRR24710742` / GEO `GSM7417410`: 74,186 vs 12,672 author cells, Jaccard 0.171). All droplets stay in the unfiltered matrix for the upcoming cell-caller rebuild.
- **File-wide dead interior UMI recovery scope:** Masking a file-wide zero-ACGT interior UMI cycle (at least 4 live cycles) applies to seekable FASTQ and `.sra` files; `umi_dead_mask` is saved in shard layout metadata so `merge` refuses mixed clean/dead shards while matching dead-cycle shards merge cleanly. Pipes/FIFOs and stray-ACGT cycles stay unmasked.

## Why VERNIER?

- **No chemistry flags.** VERNIER infers barcode and UMI positions, read orientation, stagger, split-pool linkers, and long-read adapters straight from raw FASTQs. It recovers 15/15 internal layouts and 7/7 frozen open-pack real layouts exactly (see Benchmarks).
- **One splice-aware engine for short and long reads (50 bp to 15 kb).** Pseudoaligners drop splice junctions and long reads; `STARsolo` needs 27.6–57.5 GB RAM; `minimap2` needs 16–19 GB and misses short spliced overhangs.
- **Small, fast index.** Full human GRCh38 + GENCODE v46 builds in 83.6 s (16 threads) into 3.34 GB (SI) (3,181.0 MiB) on disk, with 4.5×–8.2× lower peak RAM than `STARsolo` and 2.8× lower than `minimap2`.
- **Whitelist-free quantification.** Barcode errors are corrected without a whitelist, UMIs are deduplicated, and per-cell EM keeps spliced + unspliced + ambiguous equal to the total.
- **Direct handoff.** Output is an unfiltered, ambient-preserving `AnnData` that goes straight into `Meniscus().fit_transform(adata)`.

## What's new in v0.9.7

- **Unified MDL profile-HMM linked barcode decoder (`src/vernier/_native/vernier_linked.hpp`):** Replaces multi-branch split-pool decoding heuristics with one simplex profile-HMM and unified `K = 1..4` MDL version-discovery loop, solving 14/14 synthetic split-pool kit configurations (including 2-version linkers, short linkers, and 35% off-target mixtures) with 0/4 false partner merges and full strict Clang `-Wall -Wextra -Werror` cleanliness.
- **Full-library twin-primer partner merging & striped-mutex shard safety (`src/vernier/_native/vernier_quant.hpp`):** Merges split-pool oligo-dT / random-hexamer twin wells using variance-stabilized excess-corrected Bhattacharyya distance across the full library (including across `merge` with transitive `cb_remap` collapse and striped-mutex synchronization during parallel shard scans). Under fixed alignment calibration `Direct` and `merge` are bit-exact (`max |dX| = 0.0`, `0/12` split twins); on live Illumina human Parse WT v2/v3 SRA runs with shared `--layout-from` where each shard calibrates its 1,000-read null pilot independently, barcode Jaccard is 0.9995–0.9999 (`bc_umi r` = 0.99997–0.99999).
- **Open-7 exact parity preserved (16 threads, same VM vs. v0.9.6):** Bit-for-bit identical (`max |dX| = 0.0`, `max |dp| = 0.0`) across all 7 Open-7 droplet/plate libraries (588.0 s -> 584.8 s, peak RSS 2060.8 MB -> 2062.8 MB, 6/7 below 2.0 GiB).

| Metric (paired same-VM benchmark) | v0.9.6 | v0.9.7 |
|---|---:|---:|
| Open-7 blind layout recovery (of 7) | 7 | 7 |
| Open-7 mean barcode Jaccard | 0.608085 | 0.608085 |
| Open-7 total wall time (s) | 588.0 | 584.8 |
| Open-7 peak RSS (MB) | 2060.8 | 2062.8 |
| Split-pool oracle kits solved (of 14) | 11 | 14 |
| Split-pool partner-merge nulls FP (of 4) | 0 | 0 |
| Parse WT v2 SRR31111778 obs barcodes | 178530 | 174323 |
| Parse WT v2 SRR31111778 called cells | 357 | 353 |
| Parse WT v2 SRR31111778 total UMIs | 632940.50 | 632986.50 |
| Parse WT v2 SRR31111778 twin splits >=5 | 7822 | 7924 |
| Parse WT v3 SRR40072493 obs barcodes | 106169 | 117121 |
| Parse WT v3 SRR40072493 called cells | 518 | 503 |
| Parse WT v3 SRR40072493 total UMIs | 219967.61 | 218594.33 |
| Parse WT v3 SRR40072493 twin splits >=5 | 2603 | 2003 |

## What's new in v0.9.6

- **Zero-extra-leakage paralog tie-breaking EM (`src/vernier/_native/vernier_quant.hpp`):** Any equivalence component with cell-intrinsic unique evidence keeps uniform initialization (so pure EM converges asymptotically to 0.000% leakage onto unexpressed paralogs regardless of library prevalence). Only unidentifiable pure-tie components (zero unique reads for every member in that cell) spanning distinct genomic loci initialize proportionally to whole-library unique-cell prevalence (`1 + lib_uniq_cells[g]`), normalized per component to each component's read mass.
- **Immediate per-shard unique-pair cleanup & Smart-seq3 diagnostic dedup:** Deduplicates and frees each raw shard's unique `(cell, gene)` vector immediately upon shard completion, bounding transient memory on disk-spilled runs, and deduplicates `unlike_genome_cells` across Smart-seq3 UMI and internal passes.
- **Paired real-library impact (16 threads, same VM vs. v0.9.5):** Recovers +48.6% more `mt-Atp6` UMIs on mouse pancreas E14.5 and +41.7% on E15.5 while cutting exact 50/50 pure-tie cells by 90.7%–91.1% and lowering `Rpl19-ps11` pseudogene counts, raising Open-7 mean barcode Jaccard from 0.596678 to 0.608085 with matching wall time (582.5 s -> 581.7 s) and peak RSS (2064.4 MB -> 2064.0 MB; 6/7 below 2.0 GiB).

| Metric (16 threads, same VM) | v0.9.5 | v0.9.6 |
|---|---:|---:|
| Open-7 blind layout recovery (of 7) | 7 | 7 |
| Open-7 mean barcode Jaccard | 0.596678 | 0.608085 |
| Open-7 total wall time (s) | 582.5 | 581.7 |
| Open-7 peak RSS (MB) | 2064.4 | 2064.0 |
| Mouse pancreas E14.5 mt-Atp6 UMIs | 73237.5 | 108837.5 |
| Mouse pancreas E14.5 mt-Atp6 share | 0.4118 | 0.6558 |
| Mouse pancreas E14.5 exact 50/50 ties | 11436 | 1067 |
| Mouse pancreas E14.5 Rpl19-ps11 UMIs | 1663.0 | 1614.4 |
| Mouse pancreas E15.5 mt-Atp6 UMIs | 70871.6 | 100417.1 |
| Mouse pancreas E15.5 mt-Atp6 share | 0.4304 | 0.6401 |
| Mouse pancreas E15.5 exact 50/50 ties | 11812 | 1047 |
| Mouse pancreas E15.5 Rpl19-ps11 UMIs | 2247.0 | 2175.1 |

## What's new in v0.9.5

- **Non-spinning persistent packet executor (`PacketTeam`):** Replaces OpenMP busy-spinning inside projection and mapping packet loops with a portable C++20 `std::thread` + `std::condition_variable` worker pool (`src/vernier/_native/vernier_team.hpp`, zero OS-specific syscalls, zero numeric constants). Cuts aggregate 16-thread Open-7 wall time from 808.0 s to 580.8 s (1.39× faster; faster on 7/7 libraries) with bit-for-bit identical count matrices and `p_cell` posteriors (`max |dX| = 0.0`, `max |dp| = 0.0` across all 7 libraries).
- **Sub-2 GiB peak memory via glibc `M_MMAP_THRESHOLD` pinning:** Pins glibc's `M_MMAP_THRESHOLD` to 128 KiB on Linux at probe and index-load entry so large transient probe and worker buffers return immediately to the OS via `munmap()` instead of ratcheting to 32 MiB on worker arenas. Cuts Open-7 peak RSS from 2496.7 MB to 2062.3 MB (-434.4 MB, lower by 317–539 MB on all 7 libraries; 6/7 below 2.0 GiB).
- **Relative `.sra` path canonicalization & alignment-sorted cSRA diagnostics:** Canonicalizes local `.sra` paths with POSIX `realpath()` before calling `libncbi-vdb` and surfaces numeric `rc_db`/`rc_tbl` codes alongside a `/etc/ncbi/default.kfg` / `VDB_CONFIG` configuration hint when opening reference-compressed cSRA archives.

| Open-7 dataset (16 threads, same VM) | v0.9.1 wall (s) | v0.9.5 wall (s) | Speedup | v0.9.1 RSS (MB) | v0.9.5 RSS (MB) | Max diff |
|---|---:|---:|---:|---:|---:|---:|
| cb-10xv2-5cl | 126.8 | 85.1 | 1.49× | 2261.8 | 1843.7 | 0.0 |
| cb-celseq2-5cl | 168.0 | 115.6 | 1.45× | 2496.7 | 2020.4 | 0.0 |
| cb-dropseq-mix | 81.9 | 65.5 | 1.25× | 2248.5 | 1912.1 | 0.0 |
| cb-sortseq-mix | 72.0 | 51.0 | 1.41× | 2280.4 | 1741.2 | 0.0 |
| tenx-5p-v2-pbmc | 103.4 | 72.6 | 1.43× | 2379.0 | 2062.3 | 0.0 |
| soneson-pancreas-e145 | 128.2 | 95.3 | 1.35× | 2153.2 | 1793.6 | 0.0 |
| soneson-pancreas-e155 | 127.7 | 95.7 | 1.33× | 2150.4 | 1734.6 | 0.0 |
| Open-7 total / max | 808.0 | 580.8 | 1.39× | 2496.7 | 2062.3 | 0.0 |

## What's new in v0.9.1

VERNIER v0.9.1 cuts peak memory by 37.9% through streaming seed projection, restores zero-sidecar backward compatibility with v0.7.x VER5 indexes, and upgrades chemistry probing, SRA split-segment joining, UMI arithmetic, and per-cell somatic hypermutation rescue in one unified release.

- **Low-memory seed projection and read replay:** On-demand seed projection lowers peak local-disk RSS from 4202.43 MB to 2611.64 MB (-37.9%) across the 7-dataset open suite (2192-2503 MB across the 10x and Drop-seq libraries) while preserving 0.0 entrywise thread-count and read-order invariance.
- **Zero-sidecar VER5 backward compatibility:** Legacy v0.7.x VER5 indexes load directly on demand with bit-exact VER6 parity (0.0 maximum count and cell-probability difference across human GRCh38 and mouse GRCm39, removing the index rebuild requirement).
- **Exact order-independent UMI weighting:** Integer-product UMI weighting removes floating-point rounding drift across read permutations (0 of 96 permutations differ).
- **Symmetric blind chemistry probing and SRA split-segment joining:** Symmetrical two-mate evaluation, sequence-agnostic constant-linker scATAC rejection, and position-agnostic SRA segment joining recover 28 of 28 previously missed real libraries and 8 of 8 NCBI inDrops v3 archives while maintaining 0 of 21 real scATAC and 0 of 32 inline scATAC false accepts.
- **Per-cell somatic hypermutation rescue:** Continuous leave-top-loci-out source scoring recovers +59% to +61% B-cell immunoglobulin variable-region UMIs while preserving wrong-species rejection (0 false calls) and reporting unlike-genome telemetry.

| Benchmark (16 CPU threads, local VER6 index) | v0.8.0 | v0.9.1 |
| --- | ---: | ---: |
| Open-7 blind layout exact (of 7) | 7 | 7 |
| Open-7 mean barcode Jaccard | 0.5973 | 0.5967 |
| Open-7 peak RSS (MB, local VER6) | 4202.43 | 2611.64 |
| Open-7 full suite runtime (s) | 754.46 | 954.90 |
| 10x v2 5-cell-line barcode Jaccard | 0.9324 | 0.9306 |
| 10x v2 5-cell-line per-cell Pearson r | 0.9995 | 0.9995 |
| Drop-seq 5-cell-line barcode Jaccard | 0.0884 | 0.0881 |
| CEL-Seq2 5-cell-line barcode Jaccard | 0.3322 | 0.3316 |
| SORT-seq 5-cell-line barcode Jaccard | 0.2672 | 0.2668 |
| Mouse pancreas E14.5 barcode Jaccard | 0.9279 | 0.9263 |
| Mouse pancreas E15.5 barcode Jaccard | 0.9228 | 0.9229 |
| 10x 5' v2 PBMC barcode Jaccard | 0.7101 | 0.7104 |
| Live SRA blind probe recovery (of 28) | 14 | 28 |
| Real 10x scATAC false accepts (of 21) | 0 | 0 |
| Inline scATAC false accepts (of 32) | 0 | 0 |
| Real NCBI inDrops v3 exact layouts (of 8) | 0 | 8 |
| B-cell IgV UMIs (SRR24319001) | 95311.6 | 152965.7 |
| B-cell IgV UMIs (SRR24301818) | 117230.6 | 186770.3 |
| VER5 vs VER6 max count diff (H/M) | 0.0 | 0.0 |
| 96-permutation UMI weighting failures | 32 | 0 |

## What's new in v0.8.0

VERNIER v0.8.0 upgrades repeat placement, splice-aware quantification, cross-species filtering, Nanopore long-read alignment, and blind split-pool / poly(T) chemistry detection while keeping the v0.7.0 cell caller unchanged. High-copy repeat postings are now suffix-sorted, bumping the index format to `VER6` (rebuild existing `VER5` indexes) and shard files to version 2.

- **Repeat seeds (`VER6`):** Suffix-sorts >256-copy seeds at build (retaining up to 256 equal query hits). On 66.6M PBMC, `PNLIPRP1` drops 352x (18654.3 to 53.0) and `MED11` 142x (45904.1 to 322.5). Mapped/gene reads rise (+459k / +298k) while total UMIs drop -5.84% (-6.29% called) as repeat sinks fall.
- **Splicing and retrocopy EM:** Exonic non-junction reads now go to `spliced` (`splici`; intronless genes 100% `spliced`). PBMC pseudogenes drop 65.6% (64786.0), `EEF1G` rises to 13428.5 (STAR 4152.2), `IGLC1` to 621.8 (STAR 136.3); E15.5 `Rpl19` rises 24.2x (81305.9), `Rpl19-ps11` drops 34.7x (2247.0), spliced r 0.8343 to 0.9457.
- **Foreign-read source filter:** Learns alleles, quality calibration, and constant-Q recurrence from an order- and strand-invariant 1,000-read pilot. Foreign UMIs drop 6.4x (cow 6980) to 48.3x (SRA Lite mouse 905), rat/chicken hit 0, baboon drops 33.0% (53709), and human controls stay intact (89800–92843).
- **Transcript-aware Nanopore:** Aligns ambiguous gapped long reads along annotated transcripts with separate poly(A) scoring. On Nanopore (`ERR12185721`), pseudogenes drop 82.4% (16700.4 to 2932.2) while keeping 99.1% of UMIs (599230) at 80.57 to 191.78 s wall time.
- **Blind split-pool and PE150:** Resolves all parts on Parse (6742 cells, -11.8% time), SPLiT (1797, -15.8%), Scale (1810, -6.7%), and Mix (3 parts, median UMIs 10.6x: 1029 to 10868, -7.7% time), plus 24/24 10x PE150 runs (up from 22/24; 25th cohort run `CRR1001256` is bulk).
- **Null and scATAC verification:** Deterministic nulls and single-end/paired `.sra` vs FASTQ hold at 0.0 max diff (1.0000 RC Jaccard); 21/21 real 10x scATAC (126/126 12k windows) and 16/16 16-bp PE100/150 inline scATAC refuse exit 3 (PE50 carries from v0.7.0); 5-seed flips stay 1.61% / 1.03%.

| Paired Benchmark (16 CPU threads, same container) | v0.7.0 | v0.8.0 |
|---|---:|---:|
| Open pack total runtime (7 datasets + 13 nulls) | 763.21 s | 841.73 s |
| Open pack mean barcode Jaccard | 0.6000 | 0.5967 |
| Open pack peak RSS | 3929.80 MiB | 4198.54 MiB |
| Open pack RC cDNA Jaccard (1M real reads) | 1.0000 | 1.0000 |
| PBMC 66.6M PNLIPRP1 false repeat sink (UMIs) | 18654.3 | 53.0 |
| PBMC 66.6M MED11 repeat sink (UMIs) | 45904.1 | 322.5 |
| PBMC 66.6M processed pseudogenes (UMIs) | 188061.9 | 64786.0 |
| PBMC 66.6M total UMIs (gene-assigned reads +298k) | 18361352.0 | 17289856.0 |
| PBMC 66.6M EEF1G / IGLC1 UMIs (STARsolo 4152.2 / 136.3) | 6474.8 / 202.8 | 13428.5 / 621.8 |
| Mouse E15.5 Rpl19 rescued UMIs | 3354.9 | 81305.9 |
| Mouse E15.5 Rpl19-ps11 pseudogene theft (UMIs) | 78013.2 | 2247.0 |
| Mouse E15.5 spliced velocity Pearson r vs STARsolo | 0.8343 | 0.9457 |
| SRA Lite constant-Q mouse on human (100k reads, UMIs) | 43684 | 905 |
| Mouse (castaneus) on human (100k reads, UMIs) | 43684 | 1007 |
| Cow / baboon on human (100k reads, UMIs) | 45019 / 80222 | 6980 / 53709 |
| Rat / chicken on human (100k reads, UMIs) | 44668 / 23543 | 0 / 0 |
| Real ONT ERR12185721 processed pseudogenes / wall time | 16700.4 / 80.57 s | 2932.2 / 191.78 s |
| Blind Parse split-pool called cells / wall time | 937 / 39.89 s | 6742 / 35.19 s |
| Blind 24M mix split-pool cells / median cell UMIs | 689 / 1029.1 | 389 / 10867.6 |
| Blind PE150 10x GSA exact 16-bp CB runs (of 24) | 22 | 24 |
| GRCh38 index size on disk (VER5 to VER6) | 3002.3 MiB | 3181.0 MiB |

Note on tradeoffs: suffix-sorted repeat postings add 5.95% to GRCh38 on disk (3002.3 to 3181.0 MiB; 3.15 to 3.34 GB SI) and 6.84% to peak RSS (3929.80 to 4198.54 MiB). Open-pack runtime is 763.21 to 841.73 s (+10.3%), PBMC median is 177.61 to 210.51 s (+18.5%), and ONT is 80.57 to 191.78 s (-82.4% pseudogenes).

## What's new in v0.7.0

VERNIER v0.7.0 accelerates mapping, gzip input, barcode quantification, and chemistry start-up while keeping the cell caller, index format, and zero-flag interface unchanged. It also fixes a tie-truncation bug on high-copy reads with more than 64 equally scoring genomic loci.

![VERNIER v0.7.0 speed and memory benchmarks](figures/fig4_v070_fast_exact_speed_and_ram.png)

- **1.44x–1.66x faster than STARsolo 2.7.11b at 8x less RAM:** On 10M gzipped pairs (16 threads, full CLI writing to disk), v0.7.0 runs 10x v3 PBMC in 30.75 s (3.79 GiB) vs STARsolo 44.23 s (31.36 GiB) and 10x v2 cell lines in 36.38 s (3.79 GiB) vs 60.22 s (29.90 GiB).
- **2.38x–2.86x faster across all 7 open datasets:** On the same 16-core host, total mapping time across all 7 datasets drops from 1338.6 s to 517.8 s (1699.0 s to 735.5 s with nulls), suite peak RSS drops from 4.57 GiB to 3.84 GiB, and mean barcode Jaccard rises from 0.5996 to 0.6000.
- **Exact fast-path kernels, parallel gzip, and 32-shard quantification:** Provable short-circuits (`vernier_fast.hpp`), 16-read batched seeding, a 64 MB read cache, multi-threaded single-member gzip (`vernier_gz.hpp`), 32-shard parallel quantification, vectorized chemistry grouping, and overlapped Python imports accelerate every stage.
- **Complete tied-locus retention:** The chainer now orders all candidates past slot 64 and breaks exact ties by genome position. Flex (187,472 barcodes), 4 vs 16 threads, and v0.6.2 VER5 indexes stay identical (max diff 0.0); PBMC shifts 1 UMI on 2M pairs (1,061 to 1,059 cells) and 4 UMIs on 10M pairs (1,216 to 1,213).
- **Zero new open constants:** All 13 open constants from v0.6.2 remain unchanged, with 0 of 17,851 simulated empty droplets called (2.3% 5-seed flip rate and 195 / 91,047 low-count ambient calls unchanged from v0.6.2).

| Benchmark (16 threads, same host) | v0.6.2 | STARsolo 2.7.11b | v0.7.0 |
|---|---:|---:|---:|
| 10M 10x v3 PBMC CLI wall time / RAM | 76.37 s / 3.72 GiB | 44.23 s / 31.36 GiB | 30.75 s / 3.79 GiB |
| 10M 10x v2 5-cell-line CLI wall time / RAM | 90.21 s / 3.76 GiB | 60.22 s / 29.90 GiB | 36.38 s / 3.79 GiB |
| 7-dataset open pack total wall time (datasets / with nulls) | 1338.6 s / 1699.0 s | — | 517.8 s / 735.5 s |
| 7-dataset open pack mean barcode Jaccard / peak RSS | 0.5996 / 4.57 GiB | — | 0.6000 / 3.84 GiB |
| PBMC 2M in-Python wall time (3-run median) | 20.34 s | — | 9.56 s |
| 10x Flex 5.4M-spot .sra wall time (3-run median) | 69.11 s | — | 39.92 s |
| Feature-barcode refusal probe / detect (3-run median) | 4.90 s / 4.46 s | — | 2.76 s / 2.62 s |
| VER5 v0.6.2 index compat (max dX / max dp) | — | — | 0.0 / 0.0 |
| 10x Flex parity & 16t vs 4t parity (max dX / max dp) | — | — | 0.0 / 0.0 |

Note on peak memory: the 64 MB read cache adds 0.03 to 0.12 GiB on individual runs (3.72 to 3.79 GiB on 10M PBMC, 4.79 to 4.86 GiB on Flex, 3.67 to 3.79 GiB on SORT-seq), while releasing mapping memory before quantification lowers the 7-dataset suite peak from 4.57 to 3.84 GiB.

Note on accuracy: across the 7-dataset open pack, mean barcode Jaccard rises from 0.5996 to 0.6000 (Pancreas E15.5 shifts 0.9245 to 0.9236 from retaining tied loci).

## What's new in v0.6.2

- **13.1x–13.8x faster non-RNA refusal (`vernier_min_window_const_run`):** A native C++20 windowed scanner (skipping `>20%`-N reads with equal per-lane quotas across multi-lane inputs) cuts 10x 5' Feature Barcode refusal from 67.34 s / 59.46 s to 4.87 s / 4.52 s while preserving v0.6.1 prefix-biased RNA rescues in `probe` and `map`.
- **Single-mate `.sra` guard (`rc = 3`) and `--layout-from` enforcement:** Single-mate `.sra` archives (`ERR13381697`) and saved exit-3 `--layout-from` probe JSONs exit 3 (`single_mate_only`, vs. exit 1 in v0.6.1) unless `--allow-unbarcoded` is explicitly passed (recovering 357,618 counts in `1 x 63,140`).
- **File-wide dead interior UMI cycle recovery:** On seekable FASTQ and `.sra` files, interior UMI cycles with zero ACGT bases file-wide (`>= 4` live cycles) are masked before `umi_is_valid` and saved in shard layout metadata, so `merge` refuses mixed clean/dead shards while matching dead-cycle shards (including `--spot-range` splits) merge cleanly.
- **Zero-row, column-shuffle, and CSR invariance:** Fixed-point `int64_t` row totals and positive-count (`u > 0`) median/BH indexing eliminate 2x-zero-row collapse (0.9901 to 0.0) and sorted-index column-shuffle drift (0.0051–0.0209 to 0.0), building on PR #10 (`@kvnloo`) for non-canonical CSR, `+Inf`, and `n_genes == 0` hardening (`VER5` compatible; 13 open constants).

| Verification Check (16 CPU threads) | v0.6.1 | v0.6.2 |
|---|---:|---:|
| Feature-barcode `probe` / `detect` refusal (3-run median) | 67.34 s / 59.46 s | 4.87 s / 4.52 s |
| Prefix-biased RNA rescue (12k–150k @ 90% dup; 170k @ 100% dup refusal) | 4 / 4 & rc 3 | 4 / 4 & rc 3 |
| Single-mate `.sra` (`ERR13381697`) exit without / with flag | 1 / 1 | 3 / 0 (357,618 counts) |
| Flex sorted-index 5-col-shuffle / 2x-zero-row max diff | 0.0051 / 0.9901 | 0.0000 / 0.0000 |
| 2M PBMC sorted-index 5-col-shuffle / 2x-zero-row max diff | 0.0209 / 0.9901 | 0.0000 / 0.0000 |
| 20%-thinned 2M PBMC with all-zero rows kept (called) | 0 | 370 |
| Open pack `eval/vernier` live paired blind exact layouts (7 datasets) | 7 / 7 | 7 / 7 |
| Open pack `eval/vernier` live paired mean barcode Jaccard (7 datasets) | 0.6000 | 0.5996 |
| Open pack `eval/vernier` peak RSS across 7 datasets | 4.58 GiB | 4.58 GiB |
| 2M PBMC end-to-end wall time / peak RSS (3-run median) | 19.98 s / 3.48 GiB | 20.00 s / 3.48 GiB |
| 10x Flex end-to-end wall time / peak RSS (3-run median) | 70.60 s / 4.79 GiB | 70.17 s / 4.79 GiB |
| 2M PBMC / 10x Flex 5-seed union flip share | 2.43% / 2.94% | 2.24% / 2.34% |
| `VER5` v0.6.1 index loaded in v0.6.2 (`max dX` / `max dp`) | — | 0.0 / 0.0 (0 warnings) |

## What's new in v0.6.1

- **Multi-tier combinatorial cross-fitting (4-tier split-pool / PIP-seq):** Leave-one-block-out agreement across variable blocks separated by constant linkers blindly resolves multi-tier architectures (verified live on 4-tier PIP-seq SRR24482193: 8+6+6+8 cell barcode + 12-bp UMI with a 30-bp 5'-TSO on R2) in both `probe` and `map` with zero hardcoded linkers.
- **Windowed non-RNA guard & unified `probe`/`map` pilot:** Checking constant handles across contiguous 2,000-read windows while escalating the pilot up to 160,000 reads monotonically rescues coordinate-sorted prefix-biased RNA (up to 158,000-read prefixes; rescued files report `droplet_ok` with confidence 0.0) while continuing to reject fixed-handle ADT, TotalSeq-B/C, CMO, and CRISPR sgRNA libraries (exit 3).
- **Non-conserved 1-bp interior barcode gap bridge:** Bridges single noisy high-entropy interior barcode cycles cleanly back into contiguous cell barcodes while leaving conserved constant-base linkers split.
- **100% binary-compatible with v0.5.2 / v0.6.0 `VER5` indexes & bit-identical cell calling:** Zero C++ changes (`vernier_core.hpp` and `vernier_quant.hpp` unchanged vs. v0.6.0); GRCh38 `VER5` loads with 0 warnings and exact 0.0 count and `p_cell` diff on 2M PBMC, preserving community YAML-fallback improvements for tagged entries and quoted comments.

| Verification Check (GRCh38 `VER5`, zero flags) | v0.6.0 | v0.6.1 |
|---|---:|---:|
| Live 4-tier PIP-seq SRR24482193 blind `probe` / `map` CB tiers (bp, conf) | 1 tier (8 bp, conf 0.027) | 4 tiers (28 bp, conf 0.8681) |
| Open `null_coordsorted_prefix_bias` `probe` / `map` exit code | 3 / 3 | 0 / 0 |
| Open `null_coordsorted_prefix_bias` barcodes recovered | 0 | 32380 |
| Non-conserved 1-bp noisy barcode gap (16-bp CB recovered) | 15 bp split | 16 bp contiguous |
| `VER5` cross-version parity (v0.6.0 `.vidx` in v0.6.1, 2M PBMC) | — | 0.0 max diff / 0 flips |
| Open pack `eval/vernier` blind exact layouts & null suite | 7/7 & 13/13 | 7/7 & 13/13 |
| Open pack `eval/vernier` mean barcode Jaccard (7 datasets) | 0.5997 | 0.5997 |
| 2M PBMC count & `p_cell` max abs diff vs. v0.6.0 | 0.0 | 0.0 |
| 10x Flex SRR35596074 count & `p_cell` max abs diff vs. v0.6.0 | 0.0 | 0.0 |

## What's new in v0.6.0

- **Zero-knee compositional cell caller (VER5-compatible, no rebuild):** Replaces the 0.5.x depth-knee caller with a two-component compositional test (NPMLE 2-sample G-test plus 31×5-fold saddlepoint LRT with depth-matched split-conformal guard, BH FDR 0.01) on continuous EM counts.
- **Zero false calls on structureless and depth-gradient nulls:** Drops depth-gradient false calls from 4,846 to 0 (of 4,996), shuffled real-depth Poisson from 211 to 0, constant-density Poisson (500–20,000 barcodes) to 0, and 13 dominant/crossed families from 260/260 failing draws to 0/260.
- **Higher 10x Jaccard and rare low-UMI recall:** Improves STARsolo Jaccard on mouse pancreas E14.5 (0.8979 to 0.9278), E15.5 (0.9079 to 0.9234), and Multiome GEX `SRR16976508` (0.6963 to 0.7107), recalls 100% of STARsolo cells on Drop-seq/plates, and lifts rare 100-UMI recall beside 5,000-UMI cells from 0% to 100%.
- **VER5 binary compatibility and exact ONT uracil support:** Existing 0.5.2 VER5 `.vidx` files load with zero warnings and give 0.0 count and `p_cell` diff on 2M PBMC. Native `U`/`u` matches `T`/`t` with 0 diffs across 15,000 real ONT reads (`ERR12185721`), and Smart-seq3 prefix uses `ceil(log4(N))`.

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
- **Clean pseudogenes (v0.4.0–v0.7.0 convention):** per-gene splice masks cut false spliced-layer UMIs on intronless retro-pseudogenes by about 99.8% (note: v0.8.0 switches exonic non-junction reads to the transcript-exact `splici` convention where intronless genes are 100% `spliced`, while cutting total processed-pseudogene UMIs by 65.6% via repeat/retrocopy EM).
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
# Paired FASTQ mapping requires matching IDs in order (before the first space/tab).
# Ignores terminal /1 or /2, or .1/.2 on numeric SRR/ERR/DRR accession.spot IDs.
# Other differences (e.g. x/1_TAG vs x/2_TAG, or /1 vs /3) now stop mapping.
# Use matching IDs across mates and distinct IDs across lanes; roles aren't checked.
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

### v0.6.0 vs. v0.5.2 Verification Summary

Measured on 32-core Linux hosts (16 threads on the 7-dataset open evaluation pack; same-host 3× interleaved at 32 threads for 2M PBMC and Flex, GiB; full 0.5.2 vs. 0.5.1 table preserved in `CHANGELOG.md`):

| Benchmark | v0.5.2 | v0.6.0 |
|---|---:|---:|
| Frozen open pack blind layouts exact | 7 / 7 | 7 / 7 |
| Frozen open pack mean barcode Jaccard | 0.6825 | 0.5997 |
| Mouse pancreas E14.5 barcode Jaccard (16t) | 0.8979 | 0.9278 |
| Mouse pancreas E15.5 barcode Jaccard (16t) | 0.9079 | 0.9234 |
| Multiome GEX (`SRR16976508`) Jaccard / wall (16t) | 0.6963 / 176.0 s | 0.7107 / 194.0 s |
| CellBench 10x v2 Jaccard / wall (16t) | 0.9417 / 173.7 s | 0.9332 / 198.4 s |
| Drop-seq (`cb_dropseq_mix`) STARsolo recall / Jaccard | 19.9% / 0.1992 | 100.0% / 0.0719 |
| Depth-gradient ambient null false calls (of 4,996) | 4,846 | 0 |
| Shuffled real-depth Poisson null false calls (of 4,355) | 211 | 0 |
| Constant-density Poisson nulls (500 / 2,000 / 6,000 / 20,000) | 488 / 2,000 / 6,000 / 20,000 | 0 / 0 / 0 / 0 |
| Dominant-plus-flat & crossed depth×dominant (13 families × 20) | 260 / 260 draws | 0 / 260 draws |
| Multi-lane PBMC v2 / v3 called (<=10 UMI) | 1,021 (0) / 1,218 (0) | 1,260 (13) / 1,337 (10) |
| Rare 100-UMI cells beside 5,000-UMI cells recall | 0.0% | 100.0% |
| ONT direct-RNA 15k reads (`ERR12185721`) U vs. T diffs | — | 0 align / 0.0 max diff |
| `VER5` cross-version parity (`v0.5.2` `.vidx` in `v0.6.0`, 2M PBMC) | — | 0.0 max diff / 0 flips |
| FASTA contig-order shuffle / RC cDNA Jaccard | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 2M PBMC quant / map / e2e median (32t) | 1.018 s / 5.25 s / 11.81 s | 1.958 s / 5.25 s / 12.98 s |
| 2M PBMC peak RSS (32t, GiB) | 3.485 GiB | 3.586 GiB |
| 10x Flex (`SRR35596074`) quant / map / peak RSS (32t) | 2.211 s / 24.60 s / 6.265 GiB | 3.221 s / 24.61 s / 6.257 GiB |
| 5-seed called-cell union flip share (2M PBMC / Flex / 500k 5' / 400k) | 0.0% / 0.0% / 0.0% / 0.0% | 1.96% / 2.68% / 0.41% / 29.6% |

### Independent Open Benchmark (v0.5.1, 13 Unseen Real Datasets)

On 13 unseen real-data open benchmarks (containing 2 Multiome GEX libraries and no 5' library; measured on `vernier-sc==0.5.1`), blind chemistry detection succeeded on **7 of 13** datasets (all standard 10x 3' v2/v3/v3.1, barnyard, and 1 of 2 Multiome GEX) and failed on **6 of 13** (4 of 6 blind-chemistry failures resolved in v0.5.2; see Known limitations and the v0.5.2 table in CHANGELOG.md):

- **Memory & accuracy on the 7 succeeding datasets:** Peak RAM is **4.5× to 8.2× lower** than STARsolo 2.7.11b (3.66 to 9.10 GB vs. 27.57 to 57.51 GB; **7 of 7 wins**). Barcode Jaccard is 89.9% to 98.5% (96.8% to 100.0% recall), per-cell UMI Pearson is 0.988 to 0.999, float64 layer conservation holds within float32 storage ULP (1.34e-5 to 9.77e-4), and barnyard singlet purity is 99.59% vs. 99.45% (collision rate 0.099% [1 of 1,013] vs. 0.482% [5 of 1,038]). All-gene pseudobulk log1p Pearson vs. STARsolo GeneFull is 0.833 to 0.885 (0.897 to 0.960 on STAR-expressed genes).
- **Speed vs. STARsolo (6 cleanly measured succeeding runs, 16 threads):** **3 wins, 1 tie, 2 losses** — faster on barnyard (316 s vs. 404 s) and Soneson pancreas (186–187 s vs. 197–208 s); tied on PBMC 10k v3.1 (2,263 s vs. 2,318 s); slower on CellBench 10x v2 (164 s vs. 152 s) and Multiome 3k GEX (1,010 s vs. 729 s). PBMC 5k v3 took 2,418 s while STARsolo finished GeneFull+Gene in 1,193 s before Velocyto interruption (excluded from W/T/L). Note `simpleaf`/`piscem` is roughly 4× to 5× faster (35–537 s) when splicing and long reads are not needed.
- **Determinism:** Paired read-order shuffle, R1/R2 swap, 5-repeat determinism, and disk-spill parity are bit-exact (max abs diff 0.0).

Historical v0.4.2–v0.5.1 numbers below are in [`benchmarks/numbers.json`](benchmarks/numbers.json); v0.6.0 vs. v0.5.2 deltas are in the verification table above. Peak memory is measured in clean subprocesses on the same 32-thread machine. VERNIER's PBMC time covers index load, chemistry detection, alignment, and quantification through `AnnData`; other tools are timed end-to-end on the command line.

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
- **Meniscus handoff (v0.4.2 baseline, Figure 3):** all 1,230 called cells plus 91,505 ambient droplets went straight into Meniscus (1.23 s), resolving T, NK, B, plasma, monocyte, dendritic, and platelet populations.
- **Determinism:** bit-exact across 5 vs 12 threads, in-memory vs 32-shard disk spill, and read-order shuffles on 400,000 real PBMC pairs.

<details><summary>Fixed internal constants (v0.9.1 complete inventory)</summary>

VERNIER exposes zero dataset-specific tuning knobs. Substitution scores, base composition, splice PWMs, intron-length densities, transcript position profiles, per-gene allele frequencies, base-quality calibration, strandness, and the shuffle-null location are calibrated from the GTF and the reads. Principal fixed constants in `src/`:

| Subsystem | Fixed constants | Rationale / audit status |
|---|---|---|
| Index layout & streaming projection (`vernier_core.hpp`, `vernier_projection.hpp`, `vernier_replay.hpp`) | k = clamp(⌈log₄ G⌉, 12, 20), s = ⌈k/2⌉, t = ⌊(k − s)/2⌋; `B_CACHE` 16; suffix-sorted high-copy repeat postings above 256 (writes VER6; loads VER5 seamlessly with zero-sidecar reconstruction; query retains up to 256 equally good hits; junction cap 32, L2 cap 48); L2 pair span 8–48 bp (heavy range 17–256); junction syncmers with ≥ 3 distinct bases; 64 kb gene bins; 16 build shards; base-composition clamp [0.02, 0.48]; `ReadSchedule` batch-disjoint `defer_gap = 2 * BATCH` and `< 20 bp` tag-0 exclusion; 64-byte `ReadCache` line | Derived from genome length G and 64-byte cache line; streaming projection cuts peak RSS ~38% without index rebuild |
| Chaining, splicing, and transcript alignment (`vernier_core.hpp`, `vernier_transcript.hpp`) | Chaining penalties (0.12, 0.65, 0.04, 2.0, 0.06, 2.5, 0.8); abs(dd) ≤ 35; `gap_q > 4000`; `max_intron = max(500 kb, 3*p99)`; lookback 128; `ch_window = 0.20 * max_ch_sc`; `max_try` 24; `unused_self < 0.5`; known annotated splice junctions carry zero penalty; de novo splice score `log2_rho_novel (-2.0) + 0.5*PWM + (intron_logp[lb] - lb) - log2(n_shifts)` (17 overhang / 13 microexon shifts; PWM prefilter 14.0; symmetric de-novo cap <= 4 chains); `cleavage_window = 24` bp; transcript-aware aligner with separate 3' poly(A) tail scoring; junction-anchor budget `max(256, 4L)`; L2 budget 128; weight floor 2⁻³⁰; soft-clip 0.35/bp; `mm_window = 0.8 * (match - mismatch)`; band 14–160; 4096 bp DP chunks; X-drop 25; 8-mer bridge (180/70 kb, scores 22/14); overhang ≤ 45 bp; homopolymer 0.75; 80 kb scan (anchored exon ≥ k + 2 or ≥ 3 blocks); microexons 6–26 bp; gene overlap `in_ov <= 10`, `ex_ov >= 15`, ±3 bp | One alignment equation across short and long reads; `cleavage_window = 24` and `mm_window` tracked as audited constants |
| Source filtering, strand & null calibration (`vernier_source.hpp`, `vernier_capi.cpp`) | `ORDINARY = 0.001` baseline divergence scale (`vernier_source.hpp`, kept open as monotonic sensitivity prior); per-cell `cell_private_loci` leave-top-2 single-gene test (`u1 >= 2`, `n_own_genes >= 4`, `rest_own >= 8`, smooth posterior weight `w = (1 - r)/(1 - r + 4r)` excluding `UINT32_MAX` multi-gene sentinel); order- and strand-invariant min-hash pilot of 1,000 reads (unified across paired, single-end FASTQ, and `.sra`, 250 shuffles); protocol-agnostic gene-level exon-vs-intron strand calibration (`n_exon_genes > 0`, two-sided `|z| >= 3.2905` at α = 10⁻³, `|share_exon - (0.5 or share_intron)| > 0.25`); single α = 10⁻³ (9.966 bits); Karlin–Altschul bound `log2(G * L)`; MDL mixture `Q_mix = (1/5)(Q_0 + Q_KT1 + Q_KT2 + Q_KT3 + Q_per)` (periods 1..12, KT α = 0.5) | Replaces the v0.8.0 0.80 read-vote strand threshold with gene-level exon-vs-intron calibration; `ORDINARY = 0.001` tracked openly |
| Chemistry detection, SRA joining & split-pool (`chemistry.py`, `vernier_sra.hpp`, `vernier_linked.hpp`) | Position-level excess agreement detector (`z = 2*sqrt(log L)`, `longest = 36`, `fewest = 2`, `edge = 0.5`, `halfway = 0.5`, `copies = 0.8125`, `per_cell = 6`, `linked_half = 0.5`, `top8 = 8`, `near = 4`, `piece = 6`, `few_pairs = 20`, `pairs = 4000`, `maps = 0.40`, `umi = 4`); sequence-agnostic `_behind_constant_linker` (`width = 12`, `H < 0.80`; no hardcoded transposon sequence; replaces v0.8.0 scATAC `0.005/3.29` constants); symmetric two-pass mate evaluation (`>= 45 bp` or equal-length); entropy 1.2/1.35, coverage 0.92, agreement 0.35–0.60, `n_const_gaps >= 2`; adaptive pilot 10k → 64k → 160k (< 120 pairs); SRA split-plate diversity (`values >= 32`, `agree_mol >= 0.75` over `>= 10` far-tile pairs or `agree_tech * values >= 2.0` over `>= 20` pairs); long-read cassette yield ≥ 0.35, IQR ≤ 6 bp; UMI mean Phred error < 0.35, UMI span 4–24 bp, ≥ 4 live interior UMI cycles; oligo-dT `min_run = 12`; linked split-pool aligner (`PILOT = 40,000`, `OLIGO_DT = 12`, `Z = 3.0`, shift band `J <= 60`, `piece < 4`) with whole-file `MinHashPilot` refit | Swept across 28 G11/stratified SRA runs, 21 real scATAC libraries (126 windows), 32 inline scATAC controls, and 8 real NCBI inDrops v3 libraries |
| Quantification & cell caller (`vernier_quant.hpp`) | 32 spill shards (`VERNIER_SPILL_RECORDS` = 4M, shard format v2); exact big-integer `WeightProduct` multi-gene UMI weighting; `m_space >= 1000`; `n_genes >= 100`; barcode parent ≥ 10 reads, 20× prior, LBF (−4, −15, 1.5, 500); library-wide spliced/unspliced `gene_forms` retrocopy prior (applied across paired, long-read, Smart-seq3, and `merge_shards`) + transcript position profile in per-cell EM (tol 1e-3, max 200 iters); cavity inversion (256-point geometric λ table from ≤ 0.5 / M_eff, golden-section 40 iters, `MAX_C` 128, `C_max` ≤ 512); compositional cell caller (Kiefer-Wolfowitz NPMLE 2-sample G-test `n_mc = 2048` + 31-split 5-fold cross-fitted saddlepoint LRT, BH FDR 0.01, `u_med 0.5`, `hi_start 0.95`, `it < 2`, `pseudo 1.0`, shrinkage `t2/(t2+1)` / `0.5`, depth-matched split-conformal guard `n_ref * alpha >= 1`) | Exact v0.8.0 compositional cell caller preserved unchanged; exact UMI weighting eliminates 100% of permutation drift |

</details>

## Limitations

- **Stream & SIMD determinism scope:** Full-file read-order permutation invariance holds for regular seekable files (non-seekable paired streams calibrate from the first 262,144 valid records). Equal-score gapped CIGAR placement and exact-score chain ties are not bit-exact between AVX2/FMA float DP and scalar double DP (0.00 pp benchmark change).
- **Speed:** 2M PBMC pairs take 16.94 s, faster than `kallisto|bustools` (22.05 s) and within 1.22× of `STARsolo` (13.87 s) at 5.1× lower RAM; `piscem|alevin-fry` is 5.1× faster when splicing and long reads are not needed.
- **Retro-pseudogenes:** strict per-cell EM leaves exonic counts split between parent genes and exact-copy pseudogenes (e.g. RPL21 / RPL21P16: 1,875 / 1,414 vs `STARsolo` 3,566 / 104).
- **Cell calling:** the zero-knee compositional caller resolves low-UMI cells beside 50× deeper cells (100/100 recall at 100 vs. 5,000 UMIs) with 0 false calls on depth-gradient nulls; all droplets remain in the unfiltered matrix with `p_cell` and UMI totals for optional filtering.
- **GPU:** the CUDA accelerator covers only batch seed lookup and runs at 0.87× of a 32-core CPU.
- **Platforms and scale:** macOS wheels are single-threaded; total stored postings cap at 2³² (about 30 Gbp of genome).

Every measured edge case is listed in [CHANGELOG.md](CHANGELOG.md#known-limitations-in-detail).

## Citation

```bibtex
@software{tarashansky2026vernier,
  author  = {Tarashansky, Alexander},
  title   = {VERNIER: Universal Zero-Tuning-Knob Single-Cell Read Mapper and Quantifier},
  version = {0.8.0},
  year    = {2026},
  url     = {https://github.com/openevidence/vernier}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
