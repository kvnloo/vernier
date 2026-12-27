# Changelog

All notable changes to VERNIER. Historical v0.4.x–v0.5.1 numbers come from [`benchmarks/numbers.json`](benchmarks/numbers.json); v0.5.2+ deltas come from the release verification tables and release notes.

## v0.9.7 (2026-12-27)

### Split-Pool Linked Barcode Decoding & Partner Merging
- **Unified MDL profile-HMM linked decoder (`src/vernier/_native/vernier_linked.hpp`):** Rebuilt split-pool linked barcode discovery and alignment around a simplex profile-HMM with a unified `K = 1..4` MDL version loop, exact backward-suffix early-break fast-path bounds, fixed/variable structure alignment for multi-version linkers, path-compressed acyclic `same_as` parsing, and full strict Clang `-Wall -Wextra -Werror` cleanliness.
- **Full-library twin-primer partner merging (`src/vernier/_native/vernier_quant.hpp`, `vernier_capi.cpp`, `vernier_shard.hpp`, `chemistry.py`):** Added variance-stabilized excess-corrected Bhattacharyya partner-well merging across full libraries and `merge`, transitive `cb_remap` collapse across whitelist and LBF correction, and striped-mutex synchronization (`std::array<std::mutex, 64>`) during parallel partner-mapped LBF shard scans.
- **Direct vs. `merge` parity:** Bit-exact (`max |dX| = 0.0`, `0/12` split twins) under fixed alignment calibration; `obs_jac = 0.9995`–`0.9999` (`bc_umi r = 0.99997`–`0.99999`) on live Illumina human Parse WT v2/v3 SRA runs (`--layout-from`) where each shard calibrates its 1,000-read null pilot independently.
- **Verification:** Added `tests/native/check_linked_asan.cpp`, `tests/native/check_partner_lbf_race.cpp`, `tests/test_v094_linked_hmm_oracle.py`, `tests/test_v094_r2_audit_fixes.py`, and `tests/test_v094_r3_audit_fixes.py`.

## v0.9.6 (2026-12-27)

### Quantification & Paralog Resolution
- **Zero-extra-leakage pure-tie paralog EM (`src/vernier/_native/vernier_quant.hpp`):** In `solve_cell_em_squarem`, connected equivalence components that contain any cell-intrinsic unique read retain uniform initialization so pure EM converges without adding leakage onto unexpressed paralogs. Unidentifiable pure-tie components spanning distinct genomic loci initialize proportionally to whole-library unique-cell prevalence (`1 + lib_uniq_cells[g]`), normalized per connected component to its own read mass.
- **Bounded per-shard transient memory:** Added `on_end` shard callback to `MolAccumulator::for_each_raw_shard` to deduplicate, accumulate into `lib_uniq_cells`, and immediately free each shard's unique `(cell, gene)` vector upon shard completion.
- **Smart-seq3 diagnostic dedup (`src/vernier/_native/vernier_capi.cpp`):** Deduplicated `unlike_genome_cells` in `merge_ss3_quant_results` using `std::max` instead of double-counting across UMI and internal passes.
- **Verification:** Added `tests/test_v096_zero_leak_paralog_em.py` and `tests/test_v096_audit_fixes.py` covering pure-tie paralog tie-breaking, spill/shuffle/`merge_shards` parity, multi-component SQUAREM independence, Smart-seq3 `unlike_genome_cells` deduplication, same-locus neutrality, and opposing-prior invariance.

## v0.9.5 (2026-12-27)

### Performance & Memory
- **Persistent non-spinning `PacketTeam` executor (`src/vernier/_native/vernier_team.hpp`):** Replaced OpenMP busy-spinning inside mapping and projection loops with a portable C++20 worker team (`std::thread`, `std::mutex`, `std::condition_variable`, zero OS-specific syscalls, zero numeric literals). Speeds up aggregate 16-thread Open-7 mapping from 808.0 s to 580.8 s (1.39x faster; faster on 7/7 libraries) with exact bit-for-bit parity (`max |dX| = 0.0`, `max |dp| = 0.0` across all 7 Open-7 datasets).
- **Glibc `M_MMAP_THRESHOLD` pinning (`src/vernier/_native/vernier_capi.cpp`):** Pinned glibc `M_MMAP_THRESHOLD` to 128 KiB on Linux at probe and index-load entry so large transient probe and worker buffers return immediately to the OS via `munmap()`. Reduces Open-7 peak RSS from 2496.7 MB to 2062.3 MB (-434.4 MB; lower by 317-539 MB on all 7 libraries, 6/7 below 2.0 GiB).

### Reliability & Diagnostics
- **Relative `.sra` path canonicalization (`src/vernier/_native/vernier_sra.hpp`):** Canonicalizes local `.sra` paths with POSIX `realpath()` before calling `libncbi-vdb` and reports numeric `rc_db`/`rc_tbl` codes with a `/etc/ncbi/default.kfg` / `VDB_CONFIG` hint for reference-compressed alignment-sorted cSRA archives.
- **Build & verification:** Added `vernier_team.hpp` to `setup.py` extension dependencies, added native ASan+UBSan+TSan test `tests/native/check_packet_team.cpp`, added `tests/test_v095_packet_team_parity.py`, and added `test_sra_relative_path_canonicalized_and_diagnostic_hint` in `tests/test_sra_and_shards.py`.

## v0.9.1 (2026-12-25)

### Memory, Portability & Backward Compatibility
- **Streaming seed projection (-37.9% peak RAM):** Projects only the seed buckets observed in the current library into a compact resident hash table (`vernier_projection.hpp`), dropping Open-7 peak RSS from 4,202.4 MB to 2,611.6 MB on full human GRCh38 / mouse GRCm39 without rebuilding indexes.
- **Zero-sidecar `VER5` backward compatibility:** Existing `v0.7.x` `VER5` (`5REV`) indexes load directly and reconstruct high-copy repeat postings on load with bit-exact parity (`0.0` max count and `p_cell` difference vs native `VER6` on GRCh38 and GRCm39).
- **Portable SIMD & exact arithmetic:** Runtime-dispatched AVX2/VBMI kernels (`vernier_fast.hpp`, portable `-march=x86-64` builds cleanly with zero unguarded vector instructions), bounds-guarded `Word6::scan`, batch-disjoint `ReadSchedule` (`2*BATCH` defer gap, `<20 bp` tag-0 exclusion), and exact big-integer `WeightProduct` multi-gene UMI weighting (`0/96` permutation failures).

### Chemistry Probing, SRA Split-Segments & Source Filtering
- **Symmetric two-pass chemistry probe:** Fixes 9-bp half-barcode truncations across long/equal-length mates (`28/28` G11 + stratified SRA libraries, `28/28` exact R1/R2 swap symmetry including `<45 bp` equal-length mates), replaces hardcoded Tn5 sequences with sequence-agnostic constant-linker detection (`0/21` real 10x scATAC libraries, `0/126` 12k windows, `0/32` canonical/mutated inline scATAC), and skips homopolymer-only reads during `.sra` pilot sampling.
- **Position-agnostic SRA split-segment joining:** Cleanly joins split-barcode segments across `8/8` real NCBI `inDrops v3` libraries and Nextera readthrough runs without joining pooled sample indexes (`SI-TT` hopping) and selects the cDNA mate cleanly on equal-length PE150 3-segment archives.
- **Continuous per-cell somatic hypermutation rescue (`vernier_source.hpp`):** Smooth leave-top-2-single-gene-loci-out posterior weight recovers +59% to +61% B-cell immunoglobulin variable-region UMIs (`SRR24319001`: `95,311.6 -> 152,965.7`, `SRR24301818`: `117,230.6 -> 186,770.3`) while excluding multi-gene sentinels (`UINT32_MAX`), keeping wrong-species rejection at 0 false cells, and reporting `unlike_genome_frac` and `unlike_genome_cells` telemetry (preserved across Smart-seq3 merges).
- **Protocol-agnostic gene-level strand calibration & quantification parity:** Replaces the fixed 0.80 read-vote strand threshold with gene-level exon-vs-intron strand calibration, restores `gene_forms` spliced/unspliced priors across long-read, Smart-seq3, and `merge_shards` paths, and restores whole-file `MinHashPilot` linked-layout refitting (`__LINKED__`) for exact read-order shuffle invariance.

## v0.8.0 (2026-12-24)

### Breaking / Format Changes
- **Index format upgraded to `VER6`:** High-copy seeds (`> 256` occurrences) are retained in suffix-sorted order at index build (query retains up to 256 equally good hits at `vernier_core.hpp:3486`). Rebuild existing `VER5` indexes (GRCh38 index builds in 83.6 s on 16 threads into 3.34 GB SI / 3,181.0 MiB, +5.95% vs VER5 3,002.3 MiB; GRCm39 +5.48%, 2,650.0 to 2,795.3 MiB).
- **Shard format upgraded to version 2:** Shards and `merge` must come from the same version.
- **Spliced / ambiguous layer convention change:** Exonic reads without an intron overlap are now assigned to the `spliced` layer (matching transcript-exact `splici` convention; intronless genes and retrocopies are 100% `spliced`, while `ambiguous` covers only reads compatible with both spliced and unspliced isoforms). Previously (v0.4.0–v0.7.0), exonic non-junction reads were placed in `ambiguous`.

### Added & Improved
- **Suffix-sorted high-copy repeat placement (`vernier_core.hpp`, `VER6`):** On 66.6M-read 10x v3 PBMC, `PNLIPRP1` drops 352x (18654.3 to 53.0 UMIs; STARsolo EM 0.0) and `MED11` drops 142x (45904.1 to 322.5 UMIs; STARsolo EM 141.5). Mapped reads rise +458,589 and gene-assigned reads rise +297,946 while total UMIs shift -5.84% (18361352 to 17289856; called-cell UMIs -6.29%), accounted for by lncRNA (-707.5k), protein-coding (-240.9k net), and processed-pseudogene (-123.0k) reductions.
- **Transcript-exact splicing, read-through disambiguation, and retrocopy EM (`vernier_core.hpp`, `vernier_position.hpp`, `vernier_quant.hpp`, `vernier_capi.cpp`):** Zero-cost known splice junctions, library-learned transcript position profiles, 24-bp transcript-end merging (`cleavage_window = 24` in `vernier_core.hpp:1251`), and shared-locus one-exon handling cut PBMC processed-pseudogene UMIs by 65.6% (188061.9 to 64786.0) while lifting `EEF1G` (6474.8 to 13428.5; STARsolo EM 4152.2) and `IGLC1` (202.8 to 621.8; STARsolo EM 136.3). On mouse Pancreas E15.5, `Rpl19` recovers 24.2x (3354.9 to 81305.9), `Rpl19-ps11` drops 34.7x (78013.2 to 2247.0), and spliced velocity Pearson r vs STARsolo rises 0.8343 to 0.9457 (unspliced TVD 0.1433 to 0.1261).
- **Empirical quality-calibrated & constant-Q site-recurrence foreign-read filtering (`vernier_source.hpp`, `vernier_capi.cpp`):** Learns per-gene allele frequencies, library-wide base-quality calibration, and per-site recurrence for constant-quality (SRA Lite) files from an order- and strand-invariant calibration sample (`QualityContrast`, canonical RC-invariant quality storage in `MinHashPilot` and `.sra` row reload). On human GRCh38 (100k reads each), foreign UMIs drop 6.4x (cow: 45019 to 6980) to 48.3x (SRA Lite mouse: 43684 to 905), rat and chicken drop to 0, mouse drops 43.4x (1007), and baboon drops 33.0% (80222 to 53709), three human positive controls stay intact (89800, 91646, 92843), and heavily somatically mutated V genes retain ~32% of reads at 15% divergence (72% at 10%, vs 73% / 91% in v0.7.0).
- **Transcript-aware Nanopore long-read alignment (`vernier_transcript.hpp`, `vernier_core.hpp`):** Aligns ambiguous gapped long reads directly along annotated transcripts with separate poly(A) tail scoring. On real Nanopore (`ERR12185721`), processed-pseudogene UMIs drop 82.4% (16700.4 to 2932.2) while retaining 99.1% of total UMIs (604726 to 599230), with wall time moving from 80.57 s to 191.78 s.
- **Blind multi-part split-pool detection and poly(T)-safe chemistry detection (`vernier_linked.hpp`, `chemistry.py`):** Excess-agreement barcode detection eliminates poly(T)/poly(A) mis-slicing (lifting blind PE150 10x GSA exact 16-bp detection from 22/24 to 24/24; the 25th cohort run `CRR1001256` is unbarcoded bulk in both versions) and refuses failed all-T/all-A Read 1 libraries with exit 3. Blind split-pool mapping resolves full multi-part layouts on Parse (937 to 6742 cells, 39.89 to 35.19 s, -11.8%), SPLiT-seq (614 to 1797 cells, 40.27 to 33.91 s, -15.8%), ScaleBio (916 to 1810 cells, 39.60 to 36.95 s, -6.7%), and 24M human+mouse split-pool mix (adding missing 3rd barcode part `[86, 94]`, lifting median cell UMIs 10.6x from 1029.1 to 10867.6 while consolidating 689 to 389 cells and 286900 to 61390 obs, 92.02 to 84.96 s, -7.7%). Restores 21/21 real 10x scATAC refusal (126/126 12k windows, exit 3) via same-molecule cDNA k-mer overlap verification, and gates the ambiguous `paired_no_cb` fallback behind `allow_unbarcoded=True` (refusing 16/16 16-bp PE100/PE150 inline-barcode scATAC libraries by default; PE50 inline scATAC carries over from v0.7.0 and is queued for v0.9.0; 2 of 5 yeast Smart-seq libraries now require `--allow-unbarcoded`).
- **Invariance & sanitizer hardening:** Fixed `__LINKED_AS_GIVEN__` tag matching for merged split-pool shards; moved quality-variance detection to the order-free calibration sample for exact 0.0 mixed-quality lane-order invariance; stored canonical-orientation qualities inside `MinHashPilot` (and oriented `.sra` row-reloaded qualities) for exact 0.0 read-order, thread-count, and reverse-complement invariance on both droplet and full-length no-UMI libraries (1.0000 RC Jaccard and 0.0 max count diff on 1M real human reads; full-GRCh38 genome mirroring can still leave minor exact-tie residuals); canonicalized constant-quality representative sorting across both strands (`min(s, rc(s))`); ensured exact 0.0 `.sra`-vs-FASTQ parity across droplet, paired full-length, AND single-end reads (`need_meta=true`, all-copy canonical min quality, unified `1,000`-read `>=20`-bp single-end pilot, and matching `cal.threshold_for_len` floor — verified 0.0 max diff on 3 real single-end yeast runs totaling 1.02M reads); added exhaustive rate/probability/bounds/ACGT/rollback validation to `LinkedLayout::parse` (0 crashes across 22-field ASan+UBSan fuzzing); and guarded empty-read `memcpy` and `sc[c]` indexing under GCC `-O3 -Wall -Wextra -Werror` and ASan/UBSan.

### Open Audited Constants Inventory (v0.8.0)
- **New in v0.8.0:** `ORDINARY = 0.001` (`vernier_source.hpp`); `cleavage_window = 24` (`vernier_core.hpp:1251`); query-time cap of `256` equally good places (`vernier_core.hpp:3486`); linked split-pool tolerances in `vernier_linked.hpp` (`PILOT = 40,000`, `OLIGO_DT = 12`, `Z = 3.0`, shift band `J <= 60`, `piece < 4`); 6 swept sensitive detector constants (`sigma = 4`, `longest = 36`, `fewest = 5`, `edge = 0.5`, `halfway = 0.5`, `copies = 0.8125`) and 2 mild detector constants (`per_cell = 6`, `linked_half = 0.5`) in `chemistry.py` (sensitivity-swept across 215 real SRA libraries + 8 null classes), plus 2 unswept UMI-free scATAC overlap constants (`overlap = 0.005`, `z = 3.29`; queued for v0.9.0 C3 sweep).
- **Carried unchanged from v0.7.0 (13 constants):** strand majority `0.80` (`vernier_capi.cpp`), `u_med 0.5`, `hi_start 0.95`, `it < 2`, `pseudo 1.0`, shrinkage constant, conformal gate `n_ref * alpha >= 1` (`vernier_quant.hpp`), `n_const_gaps >= 2`, `4` live UMI cycles, chemistry entropy `1.2/1.35`, coverage `0.92` (`chemistry.py`), `mm_window = 0.8 * (match - mismatch)` (`vernier_core.hpp`), and unchanged v0.7.0 cell-caller / EM tolerances.

## v0.7.0 (2026-12-23)

### Fixed
- **Complete tied-locus retention for high-copy reads (`vernier_core.hpp`):** Ordered the candidate locus list before checking for ties extending past slot 64 and added deterministic genome-position tie-breaking so equally scoring loci on late-sorting chromosomes are never dropped.
- **Complete RNA `U`/`u` -> `T` canonicalization (`vernier_gz.hpp`, `vernier_capi.cpp`, building on PR #12 by `@kvnloo`):** Extended `U`/`u` -> `T` canonicalization to the parallel gzip block reader and `load_whitelist_file` (covering `<= 28 bp` 1-N rescue and `> 28 bp` string whitelists).
- **Hardened v0.6.2 regression tests:** Added a tied-fractional sorted-index column-shuffle test and an empty-stream (`raw_n == 0 -> -1`) scanner guard test; moved `_make_native_const_run_cb` docstring to function start.

### Faster
- **Provable fast-path mapping (`vernier_fast.hpp`, `vernier_core.hpp`):** Added exact fast-path proofs for dynamic programming, local exon search, and null-gate code lengths (falling back to the reference kernels whenever a proof does not apply), skipped loci that provably cannot affect a read's result, batched seeding in groups of 16, and added a 64 MB repeated-read cache.
- **Parallel single-member gzip decompression (`vernier_gz.hpp`):** Decompresses regular gzip files (including single-member archives) across multiple threads with block-based FASTQ parsing, while preserving exact error handling on truncated streams.
- **32-shard parallel quantification and start-up (`vernier_quant.hpp`, `chemistry.py`, `_native_bridge.py`, `pipeline.py`):** Parallelized barcode correction, regrouping, and matrix assembly across 32 shards; precomputed Monte Carlo draw constants once (identical draws verified by `check_draws.cpp`); vectorized chemistry cross-locus grouping; and overlapped pandas/anndata imports with native mapping.
- **Verified same-host 16-core speedups:**
  - Full CLI (output written to disk): 10M 10x v3 PBMC 76.37 s to 30.75 s (2.48x vs v0.6.2, 1.44x faster than STARsolo 2.7.11b at 44.23 s; 3.79 vs 31.36 GiB RAM); 10M 10x v2 5-cell-line 90.21 s to 36.38 s (2.48x vs v0.6.2, 1.66x faster than STARsolo at 60.22 s; 3.79 vs 29.90 GiB RAM).
  - Open 7-dataset pack: 2.38x–2.86x faster on every dataset (1338.6 s to 517.8 s; 1699.0 s to 735.5 s with nulls), suite peak RSS 4.57 to 3.84 GiB, mean barcode Jaccard 0.5996 to 0.6000.
  - Everyday runs (in-Python, 3-run median): PBMC 2M 20.34 s to 9.56 s (2.13x), 10x Flex .sra 69.11 s to 39.92 s (1.73x, identical counts and calls), feature-barcode refusal 4.90 / 4.46 s to 2.76 / 2.62 s (1.70x–1.78x).
  - Native verification: added `tests/native/fuzz_kernels.cpp`, `tests/native/fuzz_gzip.cpp`, `tests/native/check_draws.cpp`, `tests/test_fast_kernels.py`, and `tests/test_tied_loci.py`; 13 open constants unchanged from v0.6.2.

## v0.6.2 (2026-12-22)

### Summary
- **13.1x–13.8x faster native non-RNA refusal (`src/vernier/_native/vernier_capi.cpp`, `src/vernier/_probe.py`, `src/vernier/chemistry.py`, `src/vernier/_native_bridge.py`):** Adds C++20 `vernier_min_window_const_run` (matching Python `_bio_min_block_constant_run` across file sizes, mixed-case bases, `+0.25` `'N'`-base scoring, `>20%`-N read filtering, and equal per-lane read quotas on multi-lane inputs) wired into both `probe` and `detect_chemistry`/`map`, dropping 10x 5' Feature Barcode refusal from 67.34 s / 59.46 s to 4.87 s / 4.52 s while preserving all v0.6.1 prefix-biased RNA rescues (open `null_coordsorted_prefix_bias` + 90%-duplicate `12k`/`40k`/`100k`/`150k` prefixes all return exit 0 in both `probe` and `detect_chemistry`, while `170k` returns exit 3).
- **Single-mate `.sra` exit-3 guard and `--layout-from` enforcement (`src/vernier/pipeline.py`):** Single-mate `.sra` archives (`ERR13381697`) and saved exit-3 `--layout-from` probe JSONs raise `UnresolvedChemistryError` (exit code 3, `single_mate_only`, vs. exit 1 in v0.6.1) unless `--allow-unbarcoded` is explicitly passed (recovering 357,618 counts in `1 x 63,140`). Handles `"exit_code": null` safely (note: passing a saved exit-3 probe JSON for paired unbarcoded files also requires `--allow-unbarcoded`).
- **File-wide dead interior UMI cycle recovery (`src/vernier/_native/vernier_capi.cpp`):** During the full-file pilot pass on seekable FASTQ and `.sra` inputs, tracks observed ACGT bases per UMI cycle (`uint64_t umi_acgt_seen`); if an interior cycle has zero ACGT bases across the entire file and at least 4 live cycles remain, masks only that dead cycle before `umi_is_valid` (sporadic `'N'` bases on live cycles and tile-local dead cycles remain strictly rejected; non-seekable pipes/FIFOs stay unmasked; for both FASTQ and `.sra` `--emit-shards`, any non-zero `umi_dead_mask` is recorded in the shard layout JSON so `merge` refuses mixed clean/dead-cycle shards while matching dead-cycle shards including `--spot-range` splits merge cleanly).
- **Exact majority-zero-row, sorted-index column-shuffle, and non-canonical CSR invariance (`src/vernier/_native/vernier_quant.hpp`, incl. PR #10 by `@kvnloo`):** Accumulates row totals in `int64_t` fixed-point (`scale = 2^20`, with double fallback above `1e10`) and computes `u_med`, small-sample `n_pos < 20` handling, fold stratification, and BH denominators strictly over positive-count (`u > 0`) rows, eliminating 2x-zero-row collapse (Flex & 2M PBMC max diff 0.9901 to 0.0; 20%-thinned 2M PBMC with zeros kept 0 to 370) and sorted-index 5-column-shuffle drift (Flex 0.0051 / 2 flips to 0.0 / 0 flips; 2M PBMC 0.0209 to 0.0), while preserving PR #10's canonicalization of unsorted/duplicate CSR, `+Inf` filtering, and `n_genes == 0` zero-fill.
- **100% `VER5` binary index compatibility & open constant inventory (`13 open`):** `src/vernier/_native/vernier_core.hpp` has 0 bytes diff vs. `3b7f02d9`; loading a v0.6.1 `VER5` index in v0.6.2 emits 0 warnings and produces 0.0 max `dX` / 0.0 max `dp` (0 flips). Open non-derived constants stand at 13 (12 carried from v0.6.1 + `>= 4` live UMI cycles guard for dead-cycle masking).

### Verified Benchmarks (live paired `3b7f02d9` vs `v0.6.2`, 16 CPU threads)
- Open pack `eval/vernier --mode full`: 7/7 blind exact layouts, 12/12 nulls pass, mean Jaccard 0.6000 to 0.5996, UMI Pearson 7/7 identical, peak RSS 4.58 to 4.58 GiB.
- 2M PBMC end-to-end (3-run median): 19.98 to 20.00 s, peak RSS 3.48 to 3.48 GiB, 5-seed flips 2.43% to 2.24%.
- 10x Flex end-to-end (3-run median): 70.60 to 70.17 s, peak RSS 4.79 to 4.79 GiB, 5-seed flips 2.94% to 2.34%, 10-seed flips 3.44% to 3.42%.
- Ambient-only empty droplets (`91,047` rows `<50` UMI from 2M PBMC): 196 to 195 calls.

## v0.6.1 (2026-12-21)

### Fixed & Improved
- **Multi-tier combinatorial leave-one-block-out cross-fitting (`chemistry.py`, `_probe.py`):** When `>= 2` genuine constant linkers (`H < 0.80`) separate `>= 3` variable barcode blocks, leave-one-block-out cross-locus agreement across all other variable blocks blindly recovers full multi-tier split-pool layouts (verified live with staged receipt on 4-tier PIP-seq `SRR24482193`: `cb_spans=[[0,8],[11,17],[20,26],[31,39]]` `28 bp`, `umi=[39,51]` `12 bp`, `probe` `droplet_ok` `exit 0` `conf=0.8681` vs. 1-tier `[[31,39]]` `8 bp` `conf=0.027` in `v0.6.0`), paired with `alt_cb` combinatorial fallback when the primary stream returns `None`.
- **Windowed non-RNA guard & unified `probe()`/`map()` pilot (`chemistry.py`, `_probe.py`, `pipeline.py`):** Computes the constant-handle run across contiguous `2,000`-read windows and escalates the pilot (`10k -> 64k -> 160k`) whenever `const_run >= 10`. Monotonically rescues coordinate-sorted prefix-biased RNA up to `158,000`-read prefixes (`9.6k`, `19k`, `62k`, `150k`, `158k` all exit `0`, `170k` exits `3`; real `null_coordsorted_prefix_bias` exits `0` in both `probe` and `map` with `32,380` barcodes recovered and `confidence = 0.0`) while continuing to reject fixed-handle ADT, TotalSeq-B/C, CMO, and CRISPR sgRNA libraries (`exit 3`). Note: `grow_paired_cb` escalation in standalone `probe()` currently applies to paired FASTQ files (`not is_sra`).
- **Non-conserved 1-bp interior barcode gap bridge (`chemistry.py`):** Bridges single noisy high-entropy interior barcode cycles (`H >= 1.0` bits) cleanly back into contiguous cell barcodes while leaving conserved constant-base linkers split.
- **100% `VER5` binary compatibility & bit-exact cell-calling parity (`0` bytes C++ diff vs. `v0.6.0`):** Both `vernier_core.hpp` and `vernier_quant.hpp` are unchanged vs. `v0.6.0` (`22a81ef1`). Existing `v0.5.2`/`v0.6.0` `VER5` indexes load with `0` warnings and `0.0` `max |dX|` / `0.0` `max |dp_cell|` / `0` called-cell flips on 2M PBMC and 10x Flex. Preserves community YAML-fallback enhancements from PR #7.
- **Open constant inventory:** 12 open non-derived constants (`11` carried from `v0.6.0` plus `n_const_gaps >= 2` constant linkers for multi-tier combinatorial LOBO in `chemistry.py`).

## v0.6.0 (2026-12-20)

### Added
- **Zero-knee compositional cell caller (`call_cells_dm_gtest_csr`):** Replaces the 0.5.x depth-threshold caller with a two-component compositional test (Kiefer-Wolfowitz NPMLE 2-sample G-test with `n_mc = 2048` plus a 31-split 5-fold cross-fitted saddlepoint LRT with a depth-matched split-conformal guard at `n_ref * fdr_alpha >= 1.0`, BH FDR 0.01) running directly on continuous EM molecule counts.
- **Exact ONT direct-RNA uracil (`U`/`u`) support:** Native `U`/`u` encoding identical to `T`/`t` across alignment, `MinHashPilot::canon_seq_hash`, poly-T/U scanning, quantification, and chemistry inference (0 alignment diffs and 0.0 max count diff across 15,000 real `ERR12185721` reads).
- **Derived Smart-seq3 5'-prefix length:** Replaces the hardcoded 8-bp 5'-prefix window with `k_p5 = ceil(log4(N))` (open non-derived constant inventory is now 11: 4 from 0.5.2 plus 7 caller constants (`u_med` 0.5, `hi_start` 0.95, `it < 2`, `pseudo` 1.0, shrinkage `z2/(z2+1.0)`, conformal gate `n_ref*alpha>=1`, and `K_FOLDS=5`); `w_amb` and the 8-bp prefix window removed).
- **Direct Python caller warning & clean-venv test hygiene:** `call_cells_dm_gtest_native(..., obs_names=None)` emits a `UserWarning` when barcode names are omitted (the pipeline always supplies barcode hashes); fixed `PYTHONPATH` shadowing in `tests/test_probe.py` and `tests/test_sra_and_shards.py`.

### Verified Benchmarks (0.5.2 -> 0.6.0)
- **VER5 binary compatibility (zero rebuild required):** `v0.6.0` loads `v0.5.2`-built GRCh38 `VER5` `.vidx` files (3,148,102,132 bytes) with zero warnings and yields 0.0 `max_abs_diff_X`, 0.0 `max_abs_diff_p_cell`, and 0 called-cell symmetric difference on 2M PBMC (1,055 vs. 1,055).
- **Frozen open + null suite (`eval/vernier --mode full`, 13 of 13 nulls clean):**
  - Depth-gradient null: 4,846 -> 0 (of 4,996); shuffled real-depth Poisson: 211 -> 0 (of 4,355); constant-density Poisson disk-spill (500 / 2,000 / 6,000): 488 / 2,000 / 6,000 -> 0 / 0 / 0 (`max_diff = 0.0`).
  - 10x open barcode Jaccard vs. STARsolo: mouse pancreas E14.5 0.8979 -> 0.9278, E15.5 0.9079 -> 0.9234, Multiome GEX `SRR16976508` 0.6963 -> 0.7107, `cb_10xv2_5cl` 0.9417 -> 0.9332.
  - Non-10x recall vs. Jaccard trade (mean 7-dataset Jaccard 0.6825 -> 0.5997): 100.0% STARsolo recall on `cb_dropseq_mix` (1,305 of 1,305, plus 16,835 lower-UMI cellular-profile beads with median 184 UMI, median per-UMI cellular log-likelihood +0.1635 vs. +0.0314 ambient, median spliced fraction 0.4054 vs. 0.4280 STARsolo, Jaccard 0.1992 -> 0.0719), `cb_celseq2_5cl` (196 of 196, Jaccard 0.5833 -> 0.3475), and `cb_sortseq_mix` (179 of 179, Jaccard 0.5508 -> 0.2832).
- **Full multi-lane 10x, thinning, plates, and adversarial nulls (all measured on both 0.5.2 and 0.6.0):**
  - Multi-lane `pbmc_1k_v2`: 1,021 -> 1,260 (100% kept; 13 at <=10 UMI, 5 at <=5 UMI); multi-lane `pbmc_1k_v3`: 1,218 -> 1,337 (100% kept; 10 at <=10 UMI, 8 at <=5 UMI); single-lane `pbmcv2_full`: 2 at <=5 UMI; `pbmc5p_full` & `pbmc5p_500k`: 0 at <=10 UMI; `flex_full`: 4,096 -> 8,479 (3,584 of 4,096 kept, 512 dropped with median 675 UMI, 2,203 calls <100 UMI, 39 at <=10 UMI / 31 at <=5 UMI on single-seed pipeline run, 40–99 (median 68) / 35–94 (median 62) across 5 seeds; split-conformal guard has no effect on Flex).
  - Pure compositional trade on low-depth PBMC & pre-filtered matrices: 2M PBMC drops 174 of 1,228 real small lymphocytes (1,054 kept + 1 new = 1,055); binomial thinning at 60/40/20/10/5% recalls 787 / 476 / 326 / 91 (range 9–228 across thinning draws) / 8 of 1,228 (0.5.2: 1,224 / 1,205 / 1,206 / 1,188 / 1,182); cells-only calls 781 of 1,228 (0.5.2: 1,157); homogeneous 1-cell-line 384-well plate calls 0 of 384 (0.5.2: 384).
  - Adversarial nulls: 13 dominant-plus-flat & crossed depth-by-dominant families (260 draws) drop from 260 of 260 failing in 0.5.2 (54,907 FPs) to 0 of 260 in 0.6.0; constant-density Poisson (n = 20,000) drops from 20,000 to 0; rare 100-UMI cells beside 5,000-UMI cells jump from 0.0% to 100.0% recall; 5-seed union flip share is 1.96% (2M PBMC), 2.68% (Flex), 0.41% (500k 5'), 3.40% (800k), 5.42% (1.2M), and 29.6% (400k).
- **Timing & memory (3x interleaved, 32 threads):** 2M PBMC quant 1.018 -> 1.958 s, map 5.25 -> 5.25 s, e2e 11.81 -> 12.98 s, peak RSS 3.485 -> 3.586 GiB; Flex `SRR35596074` quant 2.211 -> 3.221 s, map 24.60 -> 24.61 s, e2e 48.67 -> 51.85 s, peak RSS 6.265 -> 6.257 GiB (`max |dX| == 0.0` across all 18 real libraries).

## 0.5.2 (2026-12-20)

- **Breaking change — index format bump (`VER5`, rebuild required from v0.5.1) & exact reference-order invariance (`vernier_core.hpp`, `vernier_capi.cpp`):** Bumps binary index magic from `VER4` to `VER5` (loudly rejecting pre-v0.5.2 `VER3`/`VER4` files with an actionable rebuild message). Sorts FASTA contigs canonically by name, sorts splice edges deterministically by `(donor, acceptor, strand)`, switches syncmers and repeat/junction/L2 postings to strand-pooled order-independent drop-all (pooled posting cap 256, junction 32, L2 48, including O(N) two-pointer pooling on long reads), applies single-path bidirectional mirrored chaining DP, canonicalizes exon/splice tie-breaks, guards all 2-bit `'N' == 'A'` sites, removes the 6.0 linear-collapse cutoff, and fixes the Kraft-mixture sign in `mdl_null_adjustment_bits`. Full 194-contig GRCh38 reversed-contig permutation drops from 191,787 diffs (max 10.00) in v0.5.1 to 0 of 1,088,884 diffs (max 0.0); `chr21+22` shuffle pseudobulk r rises from 0.8553 to 1.0000 (max diff 6.000 to 0.0); `chr22` 7,387-read mirror drops from 119 to 0 (on a 101,348-read whole-genome off-target chr22 stress set, 931 of 77,500 entries still differ); known-origin majority-repeat `chr1 < 20 Mb` bias drops 6.9× (3,734 to 539; overall survey wrong placements 14,833 to 13,759).
- **Blind chemistry & probe fixes (`chemistry.py`, `pipeline.py`, `cli.py`):** Adds 2-strided 8-bp conditioning windows, 4-fold out-of-sample cross-fit, median `cb_top`, dead-N UMI edge clipping, bounded single-block CB (<= 36 bp) and UMI (<= 24 bp) droplet validation, and clean exit code 3 (`UnresolvedChemistryError`, opt-in `--allow-unbarcoded`) when long reads lack detectable barcodes or when blind `vernier map` receives non-RNA fixed-oligo/short-tag (ADT/HTO/CMO/ATAC) libraries (`status=atac_or_short_tag_only`, preventing phantom cell calls). Frozen open pack rises from 3 of 7 to 7 of 7 exact blind layouts (`SRR16976508` UMI r = 0.9991, Drop-seq `SRR7706277` UMI r = 0.9993, CEL-Seq2 `SRR8606533` UMI r = 0.9796, SORT-seq `SRR7588671` UMI r = 0.9950; mean barcode Jaccard 0.3928 to 0.6825); PacBio MAS-Seq (`SRR33666354`) and ONT 10x cDNA (`SRR14739216`) exit cleanly with code 3; paired 500-run archive pilot A/B (454 paired runs; verified `SRR28026427` is a 10x V(D)J BCR library, not GEX) shows 0 exceptions and 100% negative-control quarantine. Two edge-case behavioral shifts on non-standard runs are noted honestly: plate Smart-seq2 `SRR15905905` (which v0.5.1 mapped as an unbarcoded paired-end library: 1 cell, 16,006 molecules on 10k pairs) now infers a 21-bp pseudo-CB with no UMI and exits 3 as non-RNA (`--allow-unbarcoded` writes that 21-bp pseudo-layout; four other plate Smart-seq2 runs map as unbarcoded in both versions), and `MSK0779` (TSO-heavy) infers `droplet_ok` (conf 0.36) in v0.5.2 where v0.5.1 quarantined it as `tso_concatemer_artifact`.
- **Exonic strand voting & deduplicated pilot (`vernier_capi.cpp`):** Deduplicates pilot sampling by `(cb, umi, canonical_seq)` and votes on spliced/exonic alignments first (`>= 0.80` majority and two-sided Binomial `alpha = 1e-3` over `>= 20` votes), eliminating unstranded fallback on high-intronic 10x libraries (`tenx_multiome_pbmc_3k_gex` and `tenx_pbmc_10k_v31` both call strand 1) while preserving unstranded calling (`0`) on 60–80% partly-stranded and unstranded libraries.
- **Uniform-quality safeguard, TSan-clean `.sra` & FIFO streaming, and speed recovery (`vernier_capi.cpp`, `vernier_core.hpp`):** Detects zero-variance technical-read quality streams single-threaded before parallel mapping on regular files, POSIX FIFOs (0 initial read drop), and `.sra` archives (zero OpenMP data race), emitting a `UserWarning` and `umi_qual_uniform: true` (`Q30 == Q10 == Q3`). Adds an 8-bp RC table, incremental syncmer RC tracking, 0-mismatch `banded_end_extend`, `n_present < 2` bridge early exit, symmetric equivalence-class de-novo cap (`<= 4` tied chains), and exception-safe 2-thread parallel R1/R2 gzip pilot pre-pass — cutting 2M PBMC same-host 3× median mapping time 10.4% (6.43 s to 5.76 s; end-to-end 10.62 s to 12.73 s; single-run gzipped open-pack wall times 173.7–219.6 s vs. 164.9–184.4 s across cloud hosts).
- **Disclosed tradeoffs & open constant count (6 open):** GRCh38 build median wall time 63.18 s to 74.17 s (+10.99 s), index disk 2.958 to 3.148 GB SI (+190 MB; 2.755 to 2.932 GiB), PBMC 2M peak RSS 3.31 to 3.49 GB (+180 MB), Multiome GEX `SRR16976508` peak RSS 3,655.9 to 4,241.0 MB (+585 MB); across 15 alternate Eulerian decoy-shuffle seed pairs on 2M PBMC, v0.5.1 has 0/1,088,884 flips and v0.5.2 has 0 on 14 pairs and 1/1,088,857 (9.18e-7, +1.0) on pair (17175, 309449); simulated ONT 5%/10% splice F1 96.86%/93.04% to 96.52%/92.50% (HiFi 1% rose 97.29% to 99.30%, real ONT spliced reads rose +6,049 to 461,773, real ONT wall 42.66 s to 53.40 s, novel short-read splice F1 rose +2.22 pp to 95.83%); simulated 15-bp overhang recall 100.0% to 99.0% (-1/100 read); strict intergenic Alu false gene capture 16.43% to 21.19% (total intergenic 5.05% to 5.52%, L1 halved 2.34% to 1.33%). Cell caller remains unchanged from v0.5.0–v0.5.1 (scheduled for v0.6.0). Open non-derived constants remaining: 6 (Stage-6b EM contrast, 8-bp 5'-prefix window, pooled repeat cap 256, UMI Phred cutoff 0.35, `unused_self < 0.5`, and `strand >= 0.80`).


- Remaining archive chemistries: blind PacBio MAS-Seq (`SRR33666354`) and ONT 10x cDNA (`SRR14739216`) exit cleanly with code 3; staggered sci-RNA-seq3 (1-bp stagger at bases 23–24) and multi-part PIP-seq (`SRR24482193`) remain unsupported in v0.5.2/v0.6.0.

### v0.5.2 vs. v0.5.1 Verification Summary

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

## 0.5.1 (2026-12-20)

- **Strided 32-block `.sra` probing (`vernier_capi.cpp`):** Samples 32 evenly spaced contiguous blocks across `[0, num_spots)` when `num_spots > max_reads`, resolving coordinate-sorted BAM-derived `.sra` archives (such as 10x Chromium Flex `SRR35596074`) cleanly (`droplet_ok`, `93.8%` exact 16-bp barcode match to Cell Ranger 8.0.0) instead of quarantining on single-locus file prefixes.
- **Untrimmed 150x150 oligo-dT guard, stagger-IQR fix & disjoint-cluster cross-fit (`chemistry.py`):** Detects `>= 12 bp` (`>= 85%` T or A, case-insensitive) oligo-dT tails in untrimmed technical reads (`L >= 60`), requires `IQR >= 1.0` plus bounded right-flank slicing (`[:Lr]`) in `anchor_relative_stagger`, and evaluates disjoint coupled clusters after unbiased cross-fitting by top-`2*anchor_win` `kappa^2` — fixing untrimmed 10x 5' (`ERR13866560` across 50-151 bp, `SRR27956873`), untrimmed 10x 3' (`SRR31352731`), and STRT-seq (`DRR811656`) with zero regressions vs v0.5.0 on Parse Evercode split-pool layouts (44/74 vs 31/74 exact 3-block layouts across 86-150 cycles).
- **Native TSO concatemer status & structured CLI exit code 3 (`chemistry.py`, `_probe.py`, `cli.py`, `__init__.py`):** Exposes `tso_diagnostics` in `vernier probe --json`, classifies unresolved `>= 50%` tandem TSO concatemer libraries (`MSK0779`) as `tso_concatemer_artifact` (exit 3), raises `UnresolvedChemistryError` (subclass of `ValueError`), and exits cleanly with structured JSON and exit code 3 in `vernier map` and `vernier detect-chemistry`.
- **Bit-exact alignment & SAM-on/off parity (`vernier_core.hpp`, `vernier_capi.cpp`):** Adds explicit `lead_soft_clip`/`trail_soft_clip` on `AlignmentResult`, zero-backtrack scoring when SAM output is disabled (`need_cigar = write_sam`, keeping `need_cigar = true` in pilot error-rate calibration), exact prefix-max early-break in `chain_dp_comp_avx2`, dynamic `eff_min_keep` tightening, secondary `annotate_alignment` skipping, and paired C-API deduplication (`max |diff| = 0.0` vs v0.5.0 on full 2M PBMC and between SAM-on and SAM-off).
- **Cell caller unchanged from v0.5.0 (known limitation):** `src/vernier/_native/vernier_quant.hpp` is byte-identical to v0.5.0. On synthetic no-knee noise nulls, the v0.5.x caller still over-calls (`17,477 / 20,000` on 1-10 UMI rising-depth dust; `46,842 / 50,000` on flat Poisson `lambda=6`; `22,135 / 50,000` on flat Poisson `lambda=1.5`); treat the unfiltered barcode-by-gene matrix as authoritative until the rebuilt compositional ambient-profile caller ships in v0.6.0. Open `KEPT_CLIFFS.md` rows remaining: 2.
- **CLI conflict checks & permanent tests (`cli.py`, `tests/test_v051_cases_and_nulls.py`):** Rejects conflicting flag combinations (`--max-reads` with `--spot-range`, `-o` with `--emit-shards`, `--seqspec` with `--layout-from`) and adds permanent regression tests for all 6 real-archive layout/probe/TSO cases, Parse 126-bp hex75, 60-151 bp 10x 5' trims, SAM-on/off parity, empirical pilot error-rate calibration, 6%-error long-read splice fidelity, read-order shuffle invariance, and random decoy null.

## 0.5.0

- **Native in-process `.sra` reading (`libncbi-vdb` via `dlopen`):** `vernier probe input.sra --json`, `vernier map input.sra`, and Python `vernier.probe()` / `vernier.map()` read local `.sra` archives (standard `.sra` and SRA-lite; `vernier probe` supports 1/2/3/4-read layouts, `vernier map` supports 2/3/4-read paired layouts) directly in-process with zero temp FASTQs and zero compile-time or FASTQ-runtime dependency on `libncbi-vdb` (NCBI Public Domain; searches `VERNIER_VDB_LIB`, bundled library directory, `$CONDA_PREFIX/lib`, and system paths). Verified `100%` bit-identical (`max |diff| = 0.0`) to `fasterq-dump --split-files --include-technical` on a 34.76M-spot 1.4 GB 10x library (`115.3 s` / `0 GB` temp disk vs `197.4 s` / `22 GB` temp disk).
- **Spot-range sharding & order-invariant global merge:** Added `--spot-range START:END` (0-based half-open on `.sra`), `num_spots` / `sra_segments` in `vernier probe --json`, `--layout-from <probe.json>`, `--emit-shards <path>` (versioned `.vsh` binary shards carrying index SHA-256, layout JSON, source ID, spot range, and trailer guard), and `vernier merge` / `vernier.merge()`. Verified `max |diff| = 0.0` across 4-way reversed and 16-way shuffled merges on a full 3.95 GB (91.14M-spot) `.sra` archive.
- **Bug fix — automatic barcode detection (`v0.2.0`–`v0.4.5`):** In `v0.2.0` through `v0.4.5`, automatic chemistry detection used a contiguous 8-base cross-fit window (`src/vernier/chemistry.py`, with symmetric contiguous cross-fit added in `v0.4.2`–`v0.4.5`). On some 10x 3' v3 libraries with 28- to 29-base R1 reads (especially high-cell-count runs), this bug started the cell barcode at base 8 and dropped the first 7 bases; on some 34-base R1 dual-block combinatorial runs, the two barcode blocks were inverted. To check whether a past run was affected, inspect `inferred_layout.cb_spans` and `inferred_layout.cb_len` from `vernier probe <input> --json` (0-based half-open; standard 10x 3' v3 is `[[0, 16]]` with `cb_len` 16, whereas an affected run shows a start such as `[7, 16]` or `cb_len` under 16) or check the barcode lengths in `adata.obs_names`, and compare against `v0.5.0`. Any affected run should be re-mapped with `v0.5.0`. Fixed by replacing the contiguous window with disjoint interleaved even/odd cross-fit over binomial-significant (`z > 4.0`) positions.

## 0.4.5

- Added native `vernier probe` CLI subcommand and `vernier.probe()` Python API for fast (~0.3-2.3 s on 10+ GB .fastq.gz), zero-index, single-pass streaming FASTQ preflight triage (supports `.fastq.gz`, `.fastq`, FIFOs, and `stdin` `-`, strict gzip CRC32/ISIZE and 4-line FASTQ validation, swapped-mate detection, dead-cycle-N reporting, fixed-oligo ADT/CRISPR/ATAC routing, optional `--species-index` integration, and deterministic `1t == Nt` JSON output).

## v0.4.4 — 2026-12-18

- Normalized FASTQ sequence bases to uppercase in native `GzFastqReader` (leaving quality strings untouched; #2, @birnayt).
- Stripped only sequence/compression suffixes in `file_stem()` (case-insensitive `.gz`/`.bgz` + `.fastq`/`.fq`/`.fasta`/`.fa`, preserving dotfiles and dotted parent directories). **Compatibility note:** `obs_names` for dotted plate/sample filenames now preserve the full dotted stem (e.g., `plate1.A01_R1` instead of silently collapsing to `plate1`; #3, @birnayt).
- Added edit-1 deduplication and order-invariant tie-breaking for fallback UMIs (`>28 bp` or non-ACGT) via lazy hash lookups, leaving standard `<=28 bp` ACGT chemistries unchanged (#4, @birnayt).
- Skipped unobserved `tot[k] == 0` interior dead-cycle positions in `_trim_umi_span_pcr_dup()` while trimming leading/trailing `'N'` runs unconditionally (#5, @birnayt).

## v0.4.3 (2026-12-17)

- Dual-reference EM-unbiased Bhattacharyya ambient cell-caller refinement (Stage 6b, identical C++20/Python, zero UMI cutoff, zero RNG): eliminates 1D Zipf over-calling on deep high-ambient snRNA nuclear-soup plateaus (`489,498 -> 85,998` droplets across 6 SRA snRNA libraries at `97.8%` author recall, `93.0%–99.9%` per library; `2.25%` of author cells inside the soup UMI band pruned).
- Zero call flips across all `89/89` clean SRA-95 libraries (`96/96` extended), exact `1,228 == 1,228` on `PBMC 2M`, and `300,750 / 300,750` kept across `591` real thinned cell-type stress pairs.

## Release comparison

| Metric | v0.2.0–v0.2.3 | v0.3.0 / v0.3.1 | v0.4.0 | Notes |
|---|---:|---:|---:|---|
| 2M PBMC end-to-end (32 threads) | 20.15 s | 16.48 s | 16.94 s (14.02 s map, 0.87 s quant) | Mapping 14.19 → 14.02 s vs v0.3.1 |
| PBMC peak RAM: 2M / 20M / 500M records | 4.99 GB / OOM | 6.69 / 6.96 / 6.85 GB | **6.54 GB** (2M) | Same 2.96 GB index and 32-shard spill |
| PBMC all-expressed / STAR-expressed r | 0.9579 / 0.9760 | 0.9547 / 0.9715 | **0.9610 / 0.9752** | |
| Cell UMI r / pseudobulk Spearman | 0.9998 / 0.9426 | 0.99984 / 0.9428 | **0.99984 / 0.9513** | +0.85 pp Spearman over v0.3.0 |
| Unspliced intronic false junctions | 4.37% | 2.76% | **0.00%** | `STAR`: 0.0% |
| Short-read splice precision (annotated / novel) | 97.8% / 97.2% | 99.67% / 99.49% | **99.85% / 99.30%** | |
| Short-read splice F1 (annotated / novel / 8 bp overhang) | 85.5% / 68.2% / 88.7% | 83.54% / 58.82% / 59.6% | **88.33% / 75.10% / 81.68%** | `STAR`: 84.09% / 58.67% / 57.0% |
| ONT 4% / 10% junction F1 | 97.7% / 95.54% | 97.95% / 96.07% | **98.39% / 96.30%** | HiFi 0.3%: 96.33% |
| Decoys: poly-A / non-repeat / total | 0 / 0 / 12 | 0 / 0 / 35 | **0 / 0 / 0** (of 5k / 900 / 1,100) | |
| RPL21P16 / RPL9P7 exonic (spliced layer) | 125 / 271 | 1,593 / 889 (482.5 / 189.3, v0.3.1) | **1,414 / 895 (1.4 / 0.0)** | `STARsolo`: 104 / 72 |
| UMI error: inDrop L = 6, N = 1500 / Drop-seq L = 8, N = 8000 | −59.1% / −40.4% | −59.1% / −40.4% | **−1.72% / −0.65%** | 5-seed mean |
| Max splice-layer error | — | 1.53e-5 (v0.3.1) | **1.65e-9** | |

## v0.4.2 (2026-12-17)

- Whitelist 1-edit barcode rescue now requires a unique neighbor (`matches == 1`) instead of taking the first match across native packed, native string, and Python paths (#1, @Ruheng-W).
- Added conditional non-N agreement and squared Cohen's kappa with symmetric cross-fit for blind chemistry detection (fixing dead-cycle-1 N and 28-bp 10x 5' v1 layouts; 76/76 real detections exact).
- Added zero-flag Smart-seq3 / Smart-seq3xpress dual-read-class auto-detection and native C++20 quantification (5'-UMI reads deduplicated in `adata.X`; untagged internal reads in `adata.layers['internal_reads']` and combined in isoform matrix).

## v0.4.1 (2026-12-17)

- 2.9x–3.8x CPU inner-loop speedup (PBMC 2M plain 13.77 s -> 4.76 s / 420,602 pairs/s on 32T, 1.68x faster than STARsolo; PBMC 20M gz 150.52 s -> 48.95 s; real ONT 15k 3.11 s -> 0.82 s) via runtime-dispatched AVX2/FMA/BMI2 kernels with scalar fallback, SWAR overhang/microexon scans, flat `ChainArena`, and 32-shard parallel accumulation. 100% VER4/VER3 index-compatible, 6.60 GB peak RAM.
- Added single-pass paired `.fastq.gz` streaming over POSIX FIFOs/pipes/`-` with zero rewind (262,144-record buffered pilot; explicit error for non-seekable long-read inputs or omitted chemistry on streams).
- 0.00 pp accuracy change across all 30+ ground-truth metrics (equal-score gapped CIGAR ties and exact-score chain ties are not bit-exact vs. v0.4.0 or between AVX2/FMA float DP and scalar double DP).

## v0.4.0 — 2026-12-17

- **Starvation-free seeding:** annotated junction syncmers get their own anchor budget ahead of high-copy (17–128) genomic postings; word-packed k-mer extraction; deterministic tie-breaking by contig name (2,495/2,506 exact locus and 2,504/2,506 exact gene-set matches under a reversed-contig FASTA). No index change.
- **Per-gene splice masks and likelihood weights** inside multi-gene equivalence classes (`PackedRec` stays 32 bytes), keeping strict per-cell EM. False spliced-layer UMIs on PBMC 2M pseudogenes drop from 482.5 / 189.3 / 14.7 / 338.1 (RPL21P16 / RPL9P7 / RPS2P5 / RPS27P4) to 1.4 / 0.0 / 1.0 / 0.0.
- **Per-base Bayesian splice density, strand-aware PWMs, and a linear-extension check:** unspliced false junctions 2.76% → 0.00%; annotated splice F1 83.54% → 88.33% (`STAR` 84.09%); novel splice F1 58.82% → 75.10% (`STAR` 58.67%); 6/8 bp overhang recall 39.76% / 59.60% → 64.47% / 81.68%; ONT 4% F1 97.95% → 98.39%; ONT 10% F1 96.07% → 96.30%; microexon F1 96.73% (novel) and 95.95% (annotated).
- **Kraft-valid MDL null gate:** a sequential mixture of order 1–3 Krichevsky–Trofimov predictors and a period 1–12 tandem-repeat prior. Total decoy false positives 35/1,100 (3.18%) → 0/1,100, including 0/5,000 poly-A on mini and full GRCh38; PBMC 2M gains 5,250 mapped reads (1,918,551 → 1,923,801).
- **Cavity inversion for directional UMI saturation:** 5-seed mean saturation error on inDrop (L = 6) −18.89% → +0.37% (N = 200), −35.57% → −1.41% (N = 500), −59.12% → −1.72% (N = 1,500), −46.67% → +3.56% (N = 500, AT skew); on Drop-seq (L = 8) −16.40% → +0.02% (N = 2,000), −40.38% → −0.65% (N = 8,000), −40.21% → +0.64% (N = 4,000, AT skew).
- PBMC 2M: all-expressed r 0.9610, Spearman 0.9513, 6.54 GB peak RAM, 16.94 s. 27/27 tests pass.

## v0.3.1 — 2026-12-17

- Handles Illumina edge-tile N bursts at the head of untrimmed 151×151 10x 3' v2 FASTQs.
- Trims UMI boundaries by same-molecule PCR-duplicate agreement, so poly-T read-through no longer inflates UMI length and RAM on untrimmed 150×150 NovaSeq 10x 3' v3 libraries.

## v0.3.0 — 2026-12-17

- **Bounded-RAM external spill:** 32 barcode-hash spill shards (default threshold 4M mapped reads; automatic on 50M–2B-read runs). 500M records (300k barcodes, 104M nonzeros) quantify in 128 s at 6.85 GB peak RAM; 20M real PBMC pairs on GRCh38 peak at 6.96 GB. PBMC 2M quantification 3.95 s → 1.15 s. Bit-exact across thread counts and read shuffles.
- **Opt-in isoform matrix** (`vernier map --isoforms <out.h5ad>`) and incremental C++ buffer release.
- **Alignment core:** annotated exon-exon junction syncmers (VER4 memory-mapped index, VER3-compatible); GTF-calibrated bit-scale splice log-odds replacing an overhang mismatch step and a post-hoc junction bonus; CIGAR-counted error model and genome base composition; a single-α (1e-3) exponential-tail null calibration.
- **Splice results:** annotated precision 99.67%, novel precision 99.49%, annotated microexon F1 94.19% → 95.95%, unspliced false junctions 4.37% → 2.76%, ONT 10% junction F1 95.54% → 96.07%. Trade-offs at the time: annotated F1 85.5% → 83.54%, novel F1 68.2% → 58.82%, 8 bp overhang recall 88.7% → 59.6% (annotated and novel F1 recovered in v0.4.0).
- **Cell calling:** a scale-invariant Zipf log-rank knee caller (SRX18945634: 96,553 → 2,709 called with 1,797/1,797 author cells recovered; SRX15182493: 3,535 vs 3,484 author cells; PBMC 2M: 1,228).
- **Assays:** leave-half-out barcode detection for short barcodes (Drop-seq 12+8 bp), barcoded long-read strand calibration, 5' TSO cassettes, and two-way `seqspec` YAML (`--seqspec`, `--export-seqspec`; passes `seqspec check` 0.4.0).

## v0.2.3 — 2026-12-16

- Stricter macOS libc++ source builds, clearer docs on `adata.X` vs exonic layers, and native multi-lane paired-end input (`--r1` / `--r2`).

## v0.2.2 — 2026-12-16

- Compiler-free `py3-none` wheels for Linux x86_64/aarch64 (OpenMP) and macOS arm64/x86_64 (single-threaded), Python 3.10 to 3.14+.
- Noisy or unmappable reads short-circuit early: 6.98M-read mouse Drop-seq (SRR10480062, 16.4% mapped) went from 530.8 s to ~81 s.
- Unbarcoded long reads are protected: cassette inference requires ≥ 35% adapter-to-poly-T yield and IQR ≤ 6 bp, so ONT Smart-seq2 (SRR37405342) gives 0 fake barcodes.
- Ambiguous N bases are treated as a uniform prior; UMIs containing N or with mean Phred error ≥ 0.35 are rejected.

## v0.2.1 — 2026-12-16

- Restored the exact dinucleotide shuffle for bit-exact replay of the archived 2M PBMC matrix.

## v0.2.0 — 2026-12-16

- First release: blind zero-flag chemistry detection, a 39 s / 6.0 GB GRCh38 index build, 20.2 s / 5.0 GB 2M PBMC mapping and quantification, and 4.2× faster real Nanopore alignment than `minimap2`.

## Known limitations in detail

Measured on v0.4.0.

- **Throughput:** 16.94 s on 2M PBMC pairs (14.02 s map + 0.87 s quant, 32 threads): faster than `kallisto|bustools` (22.05 s), within 1.22× of `STARsolo` (13.87 s) at 5.1× lower RAM (6.54 GB vs 33.64 GB). Transcriptome-only `piscem|alevin-fry` is 5.1× faster (3.32 s) when splice junctions, novel exons, and long reads are not needed.
- **Retro-pseudogenes:** strict per-cell EM is kept because pooled-library EM priors lowered PBMC 2M all-expressed-gene r by 2.10–2.53 pp (collapsing read-through loci such as EEF1G). Exonic totals on exact-sequence retro-pseudogenes stay split: RPL21 / RPL21P16 1,875 / 1,414; RPL9 / RPL9P7 414 / 895; RPS2 / RPS2P5 3,799 / 935; RPS27 / RPS27P4 4,324 / 612 (`STARsolo` EM: 3,566 / 104, 2,924 / 72, 4,848 / 50, 5,128 / 41).
- **High-error short UMIs:** under extreme saturation with high per-base error (inDrop L = 6, N = 1,500, eps = 0.01), cavity inversion error rises to +7.32% (vs −58.43% with exact-collision inversion), because uncollapsed error singletons sit near the flat peak of the saturation curve.
- **Unanchored long reads** are counted in `adata.uns["vernier_mapping_stats"]["unanchored_reads"]` rather than given a fake barcode. R1 reads truncated before the UMI, and UMIs with N or mean Phred error ≥ 0.35, are rejected.
- **`seqspec` export:** variable-length stagger chemistries raise `NotImplementedError` in `export_seqspec` (pass `ChemistrySpec` directly).
- **Cell calling:** the Zipf knee caller uses total UMI counts only, so two real populations about 10× apart in depth can be split by the single knee; all unfiltered droplets stay in `adata` for expression-based callers such as Meniscus.
- **GPU:** `VernierGPUAccelerator` accelerates batch open-syncmer lookup on 32-bit (≤ 4.29 Gbp) indexes with bit-exact parity, but is not wired into chaining or alignment. On the 156 Mbp test genome an H100 runs at 0.87× of a 32-core CPU (30.1M vs 34.6M lookups/s).
- **macOS and huge genomes:** macOS wheels are single-threaded (no external `libomp`); Linux wheels and OpenMP source builds are multi-core. 64-bit coordinates support genomes above 4.29 Gbp, while 32-bit posting offsets cap stored postings at 2³² (~30 Gbp).
