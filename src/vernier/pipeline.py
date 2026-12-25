"""High-level VERNIER v0.3.0 API: Reference Indexing, Blind Chemistry Detection, Splice Alignment & Native C++20 Quantification."""
from __future__ import annotations

import stat
from pathlib import Path
from typing import Sequence

import json
from ._native_bridge import NativeIndex, import_output_libraries_early, is_sra_path, probe_fastqs_native
from .chemistry import LINKED_TAG, ChemistrySpec, UnresolvedChemistryError, _make_native_const_run_cb, infer_chemistry, infer_chemistry_from_streams
from .seqspec_io import export_seqspec, load_seqspec


class Vernier:
    """Universal zero-flag single-cell read mapper and quantifier.

    Unifies blind chemistry/geometry auto-detection, zero-copy mmap compact whole-genome
    splice-aware short- and long-read alignment, native C++20/OpenMP whitelist-free barcode
    deconvolution and coupled per-cell EM quantification, and direct ambient-preserving
    AnnData handoff into Meniscus.
    """

    def __init__(self, index: NativeIndex, n_threads: int = 0) -> None:
        self.index = index
        self.n_threads = int(n_threads)

    @classmethod
    def from_reference(
        cls,
        fasta_path: str | Path,
        gtf_path: str | Path,
        n_threads: int = 0,
        save_index_path: str | Path | None = None,
    ) -> "Vernier":
        idx = NativeIndex()
        idx.build(fasta_path, gtf_path, n_threads=n_threads)
        if save_index_path is not None:
            idx.save(save_index_path)
        return cls(idx, n_threads=n_threads)

    @classmethod
    def load_index(cls, index_path: str | Path, n_threads: int = 0) -> "Vernier":
        idx = NativeIndex()
        idx.load(index_path)
        return cls(idx, n_threads=n_threads)

    def stats(self) -> dict:
        return self.index.stats()

    def detect_chemistry(self, fastq_paths: str | Path | Sequence[str | Path], max_pilot_reads: int = 10000) -> ChemistrySpec:
        if isinstance(fastq_paths, (str, Path)):
            p_single = Path(fastq_paths)
            if is_sra_path(p_single):
                stats, streams = probe_fastqs_native([str(p_single)], None, max_reads=max(200000, 5 * max_pilot_reads), pilot_cap=max_pilot_reads)
                if not stats.get("ok", False):
                    raise RuntimeError(stats.get("error") or f"Failed reading .sra file: {p_single}")
                def _grow_sra(gn: int):
                    _, gs = probe_fastqs_native([str(p_single)], None, max_reads=max(200000, 5 * gn), pilot_cap=gn)
                    return (gs[0], gs[1]) if len(gs) == 2 else (gs[0], [])
                return infer_chemistry_from_streams(
                    streams, native_index=self.index, max_pilot_reads=max_pilot_reads,
                    grow_paired_cb=(_grow_sra if len(streams) == 2 else None),
                    cdna_const_run_cb=_make_native_const_run_cb([p_single]),
                    skipped_n_head=bool(stats.get("skipped_n_head", False)),
                )
            return infer_chemistry([p_single], native_index=self.index, max_pilot_reads=max_pilot_reads)
        if len(fastq_paths) == 1 and not isinstance(fastq_paths[0], (list, tuple)) and is_sra_path(fastq_paths[0]):
            return self.detect_chemistry(fastq_paths[0], max_pilot_reads=max_pilot_reads)
        return infer_chemistry(fastq_paths, native_index=self.index, max_pilot_reads=max_pilot_reads)

    def map_and_quantify(
        self,
        fastq_paths: str | Path | Sequence[str | Path] | tuple[Sequence[str | Path], Sequence[str | Path]],
        chemistry: ChemistrySpec | None = None,
        protocol_strand: str = "auto",
        whitelist: set[str] | None = None,
        max_reads: int = 0,
        out_sam: str | Path = "",
        seqspec: str | Path | None = None,
        export_seqspec_path: str | Path | None = None,
        compute_isoforms: bool = False,
        spot_range: tuple[int, int] | None = None,
        emit_shards: str | Path | None = None,
        layout_from: str | Path | dict | None = None,
        allow_unbarcoded: bool = False,
    ):
        """End-to-end zero-flag native C++20/OpenMP mapping and quantification returning an ambient-preserving AnnData."""
        strand_map = {"auto": 99, "forward": 1, "reverse": -1, "unstranded": 0}
        if protocol_strand not in strand_map:
            raise ValueError(f"Unknown protocol_strand={protocol_strand!r}")
        p_strand = strand_map[protocol_strand]

        is_sra = False
        sra_path: Path | None = None
        if isinstance(fastq_paths, (str, Path)) and is_sra_path(fastq_paths):
            is_sra = True
            sra_path = Path(fastq_paths)
            r1_list = [sra_path]
            r2_list = []
            detect_pair = [sra_path]
            is_paired = True
        elif (
            isinstance(fastq_paths, (list, tuple))
            and len(fastq_paths) == 1
            and not isinstance(fastq_paths[0], (list, tuple))
            and is_sra_path(fastq_paths[0])
        ):
            is_sra = True
            sra_path = Path(fastq_paths[0])
            r1_list = [sra_path]
            r2_list = []
            detect_pair = [sra_path]
            is_paired = True
        elif (isinstance(fastq_paths, (list, tuple)) and len(fastq_paths) == 2 and
                isinstance(fastq_paths[0], (list, tuple))):
            r1_list = [Path(p) for p in fastq_paths[0]]
            r2_list = [Path(p) for p in fastq_paths[1]]
            detect_pair = [r1_list, r2_list]
            is_paired = True
        elif isinstance(fastq_paths, (list, tuple)) and len(fastq_paths) == 2:
            r1_list = [Path(fastq_paths[0])]
            r2_list = [Path(fastq_paths[1])]
            detect_pair = [r1_list[0], r2_list[0]]
            is_paired = True
        else:
            fq_list = [Path(p) for p in (fastq_paths if isinstance(fastq_paths, (list, tuple)) else [fastq_paths])]
            detect_pair = [fq_list]
            is_paired = False

        if spot_range is not None:
            if not is_sra:
                raise ValueError("spot_range=(START, END) is only supported on local .sra inputs")
            if len(spot_range) != 2 or int(spot_range[0]) < 0 or int(spot_range[1]) <= int(spot_range[0]):
                raise ValueError(f"Invalid spot_range={spot_range!r}; require 0 <= START < END")

        if chemistry is not None:
            chem = chemistry
        elif layout_from is not None:
            raw_probe = layout_from if isinstance(layout_from, dict) else json.loads(Path(layout_from).read_text())
            raw_rc = raw_probe.get("exit_code")
            if raw_rc is not None and int(raw_rc) == 3 and not allow_unbarcoded:
                raise UnresolvedChemistryError(
                    f"Saved probe layout recorded exit_code=3 (status={raw_probe.get('status', 'unresolved')!r}). "
                    "Pass allow_unbarcoded=True (--allow-unbarcoded) to override a non-droplet/single-mate probe rejection.",
                    status=str(raw_probe.get("status", "unresolved")),
                    exit_code=3,
                    diagnostics={"probe": raw_probe},
                )
            chem = ChemistrySpec.from_probe_json(raw_probe)
        elif seqspec is not None:
            chem = load_seqspec(seqspec)
        else:
            if not is_sra:
                for dp in [p for item in detect_pair for p in (item if isinstance(item, list) else [item])]:
                    try:
                        if str(dp) == "-" or (dp.exists() and not stat.S_ISREG(dp.stat().st_mode)):
                            raise ValueError(
                                f"Cannot auto-detect chemistry from non-seekable stream {dp!r}; "
                                "pass chemistry=ChemistrySpec(...) or seqspec=... explicitly."
                            )
                    except OSError:
                        pass
            chem = self.detect_chemistry(sra_path if is_sra else detect_pair)
            if is_sra and chem.mode == "single_end_no_cb" and not allow_unbarcoded:
                raise UnresolvedChemistryError(
                    "VERNIER detected only one biological read segment with no cell barcode in this .sra archive. "
                    "Pass allow_unbarcoded=True (--allow-unbarcoded) to quantify single-mate plate/Smart-seq2 .sra runs.",
                    status="single_mate_only",
                    exit_code=3,
                    diagnostics={"inferred_layout": chem.to_dict()},
                )
            if chem.mode == "long_read_no_cb" and not allow_unbarcoded:
                raise UnresolvedChemistryError(
                    "VERNIER could not resolve a cell barcode in long-read input (mode=long_read_no_cb, cb_len=0). "
                    "Refusing to write a 1-cell pseudobulk matrix; pass an explicit ChemistrySpec, --seqspec, "
                    "or allow_unbarcoded=True (--allow-unbarcoded) if this run is intentionally bulk/unbarcoded.",
                    status="no_barcode_long_read",
                    exit_code=3,
                    diagnostics={"inferred_layout": chem.to_dict()},
                )
            if chem.mode == "paired_no_cb" and getattr(chem, "ambiguous_no_cb", False) and not allow_unbarcoded:
                raise UnresolvedChemistryError(
                    "VERNIER found no cell barcode in paired-end input (mode=paired_no_cb, cb_len=0). "
                    "Refusing to collapse reads into a 1-cell pseudobulk row; pass an explicit ChemistrySpec, --seqspec, "
                    "or allow_unbarcoded=True (--allow-unbarcoded) if this run is intentionally bulk/Smart-seq.",
                    status="no_barcode_bulk_or_ss2",
                    exit_code=3,
                    diagnostics={"inferred_layout": chem.to_dict()},
                )
            if (
                is_paired
                and not allow_unbarcoded
                and chem.mode in ("standard_droplet", "combinatorial", "anchor_relative_stagger")
                and chem.cb_len > 0
            ):
                from .chemistry import _bio_min_block_constant_run, _read_fq_sample
                cdna_med = int(getattr(chem, "cdna_median_len", 0) or 0)
                const_run = int(getattr(chem, "cdna_min_block_const_run", 0) or 0)
                if cdna_med <= 0:
                    cdna_idx = 1 - int(chem.cb_stream or 0)
                    if is_sra:
                        _, bio_streams = probe_fastqs_native([str(sra_path)], None, max_reads=20000, pilot_cap=2000)
                        bio_seqs = bio_streams[cdna_idx] if cdna_idx < len(bio_streams) else []
                    else:
                        cdna_p = r2_list[0] if cdna_idx == 1 else r1_list[0]
                        bio_seqs = _read_fq_sample(cdna_p, max_reads=max(2000, int(chem.pilot_reads or 2000)))
                    if bio_seqs:
                        lens_b = sorted(len(s) for s in bio_seqs)
                        cdna_med = int(lens_b[len(lens_b) // 2])
                        const_run = _bio_min_block_constant_run(bio_seqs, cdna_med)
                if cdna_med > 0:
                    if chem.umi_len == 0 or cdna_med < 30 or const_run >= 10:
                        raise UnresolvedChemistryError(
                            f"VERNIER detected a non-RNA short-tag/fixed-oligo or no-UMI library "
                            f"(umi_len={chem.umi_len}, cdna_median_len={cdna_med}, cdna_max_constant_run={const_run}). "
                            f"Refusing to map phantom cells; pass an explicit ChemistrySpec, --seqspec, "
                            f"or allow_unbarcoded=True (--allow-unbarcoded) to override.",
                            status="atac_or_short_tag_only",
                            exit_code=3,
                            diagnostics={
                                "inferred_layout": chem.to_dict(),
                                "cdna_median_len": cdna_med,
                                "cdna_max_constant_run": const_run,
                            },
                        )

        if export_seqspec_path is not None:
            exp_fqs = [sra_path] if is_sra else ([r1_list[0], r2_list[0]] if is_paired else [fq_list[0]])
            export_seqspec(chem, exp_fqs, export_seqspec_path)
        import_output_libraries_early()
        genes_meta, txs_meta = None, None  # read from the index once mapping is done

        canonical_layout = json.dumps({
            "mode": chem.mode,
            "cb_stream": chem.cb_stream,
            "cdna_stream": chem.cdna_stream,
            "cb_spans": [[int(a), int(b)] for a, b in chem.cb_spans],
            "umi_span": ([int(chem.umi_span[0]), int(chem.umi_span[1])] if chem.umi_span else None),
            "anchor_seq": chem.anchor_seq,
            "anchor_spec": chem.anchor_spec,
            "protocol_strand": p_strand,
        }, sort_keys=True, separators=(",", ":"))

        if is_paired:
            anchor_spec = ""
            if chem.mode in ("paired_no_cb", "single_end_no_cb", "long_read_no_cb"):
                anchor_spec = "__PAIRED_NO_CB__"
            elif chem.mode == "smartseq3_umi":
                tag_s, _, sp_s = chem.anchor_seq.partition("|")
                anchor_spec = f"__SS3__:{tag_s}:{chem.umi_len}:{sp_s}:{int(chem.cdna_stream or 0)}"
            elif chem.mode == "anchor_relative_stagger":
                anchor_spec = chem.anchor_spec
            elif chem.anchor_spec.startswith(LINKED_TAG):
                # Shards of one library must share one layout; otherwise it is learned again from the whole file.
                shared = layout_from is not None or (emit_shards is not None and not is_sra)
                anchor_spec = chem.anchor_spec if not shared else "__LINKED_AS_GIVEN__ " + chem.anchor_spec[len(LINKED_TAG):]

            if is_sra or emit_shards is not None or spot_range is not None:
                src_id = (sra_path.name if is_sra and sra_path else r1_list[0].name)
                adata, map_stats = self.index.map_paired_or_sra_native(
                    r1_list,
                    None if is_sra else r2_list,
                    cb_stream=int(chem.cb_stream or 0),
                    cb_spans=chem.cb_spans,
                    umi_span=chem.umi_span,
                    genes_meta=genes_meta,
                    txs_meta=txs_meta,
                    anchor_spec=anchor_spec,
                    whitelist=whitelist,
                    protocol_strand=p_strand,
                    max_reads=max_reads,
                    n_threads=self.n_threads,
                    out_sam=out_sam,
                    compute_isoforms=compute_isoforms,
                    spot_range=spot_range,
                    emit_shard_path=emit_shards,
                    layout_json=canonical_layout,
                    source_id=src_id,
                )
                if emit_shards is not None:
                    map_stats["vernier_chemistry"] = chem.to_dict()
                    return map_stats
            else:
                adata, map_stats = self.index.map_and_quantify_paired_native(
                    r1_list, r2_list,
                    cb_stream=int(chem.cb_stream or 0),
                    cb_spans=chem.cb_spans,
                    umi_span=chem.umi_span,
                    genes_meta=genes_meta,
                    txs_meta=txs_meta,
                    anchor_spec=anchor_spec,
                    whitelist=whitelist,
                    protocol_strand=p_strand,
                    max_reads=max_reads,
                    n_threads=self.n_threads,
                    out_sam=out_sam,
                    compute_isoforms=compute_isoforms,
                )
        else:
            if emit_shards is not None:
                raise ValueError("--emit-shards is currently supported on paired FASTQ and .sra inputs")
            lr_anchor = chem.anchor_seq
            if chem.mode == "smartseq3_umi":
                tag_s, _, sp_s = chem.anchor_seq.partition("|")
                lr_anchor = f"__SS3_SE__:{tag_s}:{chem.umi_len}:{sp_s}"
            adata, map_stats = self.index.map_and_quantify_long_native(
                fq_list,
                anchor_seq=lr_anchor,
                cb_len=chem.cb_len,
                umi_len=chem.umi_len,
                genes_meta=genes_meta,
                txs_meta=txs_meta,
                whitelist=whitelist,
                protocol_strand=p_strand,
                max_reads=max_reads,
                n_threads=self.n_threads,
                compute_isoforms=compute_isoforms,
            )

        adata.uns["vernier_chemistry"] = chem.to_dict()
        if map_stats.get("umi_qual_uniform"):
            import warnings
            warnings.warn(
                "Uniform read quality scores detected (zero variance); skipping Phred UMI quality filter "
                "and filtering UMIs on non-ACGT bases only.",
                UserWarning,
                stacklevel=2,
            )
        adata.uns["vernier_mapping_stats"] = map_stats
        return adata

    def merge_shards(
        self,
        shard_paths: Sequence[str | Path],
        *,
        whitelist: set[str] | None = None,
        compute_isoforms: bool = False,
    ):
        """Merge raw unfiltered .vsh shards and run UMI dedup, EM quantification, and cell calling once globally."""
        genes_meta, txs_meta = self.index.load_gene_and_tx_metadata()
        adata, stats = self.index.merge_shards_native(
            shard_paths,
            genes_meta=genes_meta,
            txs_meta=txs_meta,
            whitelist=whitelist,
            n_threads=self.n_threads,
            compute_isoforms=compute_isoforms,
        )
        layout = stats.pop("layout_json", {})
        if isinstance(layout, dict) and layout:
            adata.uns["vernier_chemistry"] = layout
        adata.uns["vernier_mapping_stats"] = stats
        return adata


def map(
    fastqs: str | Path | Sequence[str | Path] | tuple[Sequence[str | Path], Sequence[str | Path]],
    *,
    index: str | Path | Vernier,
    threads: int = 0,
    chemistry: ChemistrySpec | None = None,
    protocol_strand: str = "auto",
    whitelist: set[str] | None = None,
    max_reads: int = 0,
    out_sam: str | Path = "",
    seqspec: str | Path | None = None,
    export_seqspec_path: str | Path | None = None,
    compute_isoforms: bool = False,
    spot_range: tuple[int, int] | None = None,
    emit_shards: str | Path | None = None,
    layout_from: str | Path | dict | None = None,
    allow_unbarcoded: bool = False,
):
    """Top-level convenience wrapper: map FASTQ(s) or local .sra directly with a loaded or path index."""
    v = index if isinstance(index, Vernier) else Vernier.load_index(index, n_threads=threads)
    return v.map_and_quantify(
        fastqs,
        chemistry=chemistry,
        protocol_strand=protocol_strand,
        whitelist=whitelist,
        max_reads=max_reads,
        out_sam=out_sam,
        seqspec=seqspec,
        export_seqspec_path=export_seqspec_path,
        compute_isoforms=compute_isoforms,
        spot_range=spot_range,
        emit_shards=emit_shards,
        layout_from=layout_from,
        allow_unbarcoded=allow_unbarcoded,
    )


def merge(
    shard_paths: Sequence[str | Path],
    *,
    index: str | Path | Vernier,
    output: str | Path | None = None,
    threads: int = 0,
    whitelist: set[str] | None = None,
    compute_isoforms: bool = False,
):
    """Merge raw unfiltered .vsh shards into a globally quantified AnnData (optionally saving to `output`)."""
    v = index if isinstance(index, Vernier) else Vernier.load_index(index, n_threads=threads)
    adata = v.merge_shards(shard_paths, whitelist=whitelist, compute_isoforms=compute_isoforms)
    if output is not None:
        iso_mat = adata.uns.pop("vernier_isoform_matrix", None)
        tx_ids = adata.uns.pop("vernier_tx_ids", None)
        adata.write_h5ad(output)
        if iso_mat is not None:
            adata.uns["vernier_isoform_matrix"] = iso_mat
            adata.uns["vernier_tx_ids"] = tx_ids
    return adata

