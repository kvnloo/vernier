"""Fast, zero-tuning, streaming FASTQ preflight probe for VERNIER."""
from __future__ import annotations

import stat

from collections import Counter
import csv
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from ._native_bridge import probe_fastqs_native
from .chemistry import (
    detect_tso_concatemer,
    ChemistrySpec,
    _cross_locus_agreement,
    _oligo_run,
    _cross_locus_agreement_combinatorial_lobo,
    _pos_entropy_and_cov,
    _read_fq_paired_sample,
    _make_native_const_run_cb,
    infer_chemistry_from_streams,
)

EXIT_OK = 0
EXIT_CORRUPT = 2
EXIT_UNSUPPORTED = 3


def _normalize_probe_inputs(
    fastqs: str | Path | Sequence[str | Path] | tuple[Sequence[str | Path], Sequence[str | Path]],
) -> tuple[list[str], list[str] | None]:
    if isinstance(fastqs, (str, Path)):
        return [str(fastqs)], None
    if (
        isinstance(fastqs, (list, tuple))
        and len(fastqs) == 2
        and isinstance(fastqs[0], (list, tuple))
        and isinstance(fastqs[1], (list, tuple))
    ):
        return [str(p) for p in fastqs[0]], [str(p) for p in fastqs[1]]
    if (
        isinstance(fastqs, (list, tuple))
        and len(fastqs) == 1
        and isinstance(fastqs[0], (list, tuple))
    ):
        return [str(p) for p in fastqs[0]], None
    items = [str(p) for p in fastqs]
    if len(items) == 1:
        return [items[0]], None
    if len(items) == 2:
        return [items[0]], [items[1]]
    raise ValueError(f"Expected 1 or 2 FASTQ streams (or (r1_lanes, r2_lanes)), got {len(items)}")


def _extract_split_pool_linkers(seqs: Sequence[str], cb_spans: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Extract constant inter-barcode linker spans and consensus sequences for combinatorial layouts."""
    if len(cb_spans) <= 1 or not seqs:
        return []
    linkers: list[dict[str, Any]] = []
    sample = seqs[:2000]
    for idx in range(len(cb_spans) - 1):
        l0 = cb_spans[idx][1]
        l1 = cb_spans[idx + 1][0]
        if l1 <= l0:
            continue
        cons_chars: list[str] = []
        for pos in range(l0, l1):
            c = Counter(s[pos] for s in sample if len(s) > pos and s[pos] in "ACGT")
            cons_chars.append(c.most_common(1)[0][0] if c else "N")
        linkers.append({"span": [int(l0), int(l1)], "consensus": "".join(cons_chars)})
    return linkers


def _droplet_confidence(spec: ChemistrySpec, streams: list[list[str]]) -> float:
    """Dimensionless confidence in [0, 1] from cross-locus barcode reproducibility above random (0.25)."""
    if spec.cb_stream is None or spec.cb_stream >= len(streams):
        return 0.0
    if spec.mode in ("anchor_relative_stagger", "long_read_single", "long_read_concatemer"):
        return round(min(0.99, max(0.50, 1.0 - 1.0 / max(2.0, float(spec.pilot_reads) / 25.0))), 4)
    if len(streams) < 2 or not spec.cb_spans:
        return 0.0
    st_cb = streams[spec.cb_stream][:3000]
    st_cdna = streams[1 - spec.cb_stream][:3000]
    L = max(b for _, b in spec.cb_spans)
    if L < 6 or not st_cb:
        return 0.0
    H, _ = _pos_entropy_and_cov(st_cb, L)
    ag = _cross_locus_agreement(st_cb, st_cdna, L, H, anchor_win=8)
    if spec.mode == "combinatorial" and len(spec.cb_spans) >= 2:
        ag_l = _cross_locus_agreement_combinatorial_lobo(st_cb, st_cdna, L, H, spec.cb_spans)
        if ag_l is not None:
            ag = np.maximum(ag, ag_l)
    cb_pos = [p for a, b in spec.cb_spans for p in range(a, min(b, L))]
    if not cb_pos:
        return 0.0
    mean_ag = float(np.mean(ag[cb_pos]))
    return round(float(np.clip((mean_ag - 0.25) / 0.75, 0.0, 1.0)), 4)


def _run_optional_littoral_species(
    species_index: str | Path,
    bio_seqs: Sequence[str],
    threads: int = 1,
) -> dict[str, Any]:
    """Optional zero-flag species verification via LITTORAL on the already-sampled biological pilot reads."""
    try:
        import littoral  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional --species-index requires the optional `littoral` package to be installed."
        ) from exc

    idx_path = Path(species_index)
    if not idx_path.exists():
        raise FileNotFoundError(f"Species index not found: {idx_path}")

    sample = [s for s in bio_seqs[:10000] if len(s) >= 31]
    if not sample:
        return {
            "top_species": None,
            "top_taxid": None,
            "fraction": 0.0,
            "second_species": None,
            "second_fraction": 0.0,
            "mixed_xenograft_flag": False,
            "reads_classified": 0,
        }

    with tempfile.TemporaryDirectory(prefix="vernier_probe_species_") as td:
        td_p = Path(td)
        fq_p = td_p / "probe_bio.fastq"
        out_dir = td_p / "littoral_out"
        with fq_p.open("w", encoding="utf-8") as f:
            for i, s in enumerate(sample):
                f.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
        summary = littoral.profile(
            index=idx_path,
            r1=fq_p,
            out_dir=out_dir,
            threads=max(1, int(threads)),
        )
        sp_tsv = out_dir / "species.tsv"
        called_rows: list[tuple[float, str, int, float]] = []
        if sp_tsv.exists():
            with sp_tsv.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    if str(row.get("called", "0")).strip() in ("1", "true", "True"):
                        est = float(row.get("estimated_reads", 0.0) or 0.0)
                        abund = float(row.get("sequence_abundance", 0.0) or 0.0)
                        name = str(row.get("organism_name", "")).strip()
                        taxid = int(float(row.get("species_taxid", 0) or 0))
                        called_rows.append((abund, name, taxid, est))
        called_rows.sort(reverse=True)
        tot_class = int(
            (summary.get("n_reads_microbial", 0) or 0) + (summary.get("n_reads_host", 0) or 0)
        )
        if not called_rows:
            return {
                "top_species": None,
                "top_taxid": None,
                "fraction": 0.0,
                "second_species": None,
                "second_fraction": 0.0,
                "mixed_xenograft_flag": False,
                "reads_classified": tot_class,
            }
        top_frac, top_name, top_taxid, _ = called_rows[0]
        sec_name = called_rows[1][1] if len(called_rows) >= 2 else None
        sec_frac = called_rows[1][0] if len(called_rows) >= 2 else 0.0
        mixed = bool(len(called_rows) >= 2 and sec_frac >= 0.05 and (sec_frac / max(1e-9, top_frac)) >= 0.05)
        return {
            "top_species": top_name,
            "top_taxid": top_taxid,
            "fraction": round(top_frac, 4),
            "second_species": sec_name,
            "second_fraction": round(sec_frac, 4),
            "mixed_xenograft_flag": mixed,
            "reads_classified": tot_class,
        }


def probe(
    fastqs: str | Path | Sequence[str | Path] | tuple[Sequence[str | Path], Sequence[str | Path]],
    *,
    max_reads: int = 100000,
    threads: int = 1,
    species_index: str | Path | None = None,
) -> dict[str, Any]:
    """Fast, zero-tuning, single-pass streaming FASTQ preflight triage with zero genome index required."""
    if not isinstance(max_reads, int) or isinstance(max_reads, bool) or max_reads <= 0 or max_reads >= (1 << 63):
        raise ValueError("max_reads must be a positive 64-bit signed integer")
    r1_paths, r2_paths = _normalize_probe_inputs(fastqs)
    pilot_cap = min(15000, max(10000, int(max_reads)))
    stats, streams = probe_fastqs_native(r1_paths, r2_paths, max_reads=int(max_reads), pilot_cap=pilot_cap)

    is_paired = bool(stats.get("is_paired", False))
    reads_inspected = int(stats.get("reads_inspected", 0))
    header_ok = bool(stats.get("header_ok", False))
    gzip_eof_clean = stats.get("gzip_eof_clean", None)
    term_reason = str(stats.get("termination_reason", "truncated_or_corrupt"))
    err_msg = stats.get("error", None)
    st_list = stats.get("streams", [])

    def _fmt_len_summary(sd: dict[str, Any]) -> dict[str, Any]:
        return {
            "min": int(sd.get("min", 0)),
            "p10": int(sd.get("p10", 0)),
            "median": int(sd.get("median", 0)),
            "p90": int(sd.get("p90", 0)),
            "max": int(sd.get("max", 0)),
            "n_fraction": round(float(sd.get("n_fraction", 0.0)), 6),
        }

    read_length_summary: dict[str, Any] = {}
    dead_cycles: dict[str, list[int]] = {}
    if len(st_list) >= 1:
        read_length_summary["R1"] = _fmt_len_summary(st_list[0])
        dead_cycles["R1"] = [int(x) for x in st_list[0].get("dead_cycles", [])]
    if len(st_list) >= 2:
        read_length_summary["R2"] = _fmt_len_summary(st_list[1])
        dead_cycles["R2"] = [int(x) for x in st_list[1].get("dead_cycles", [])]

    base_out: dict[str, Any] = {
        "status": "truncated_or_corrupt",
        "exit_code": EXIT_CORRUPT,
        "barcode_mate": "none",
        "inferred_layout": None,
        "is_sra": bool(stats.get("is_sra", False)),
        "num_spots": stats.get("num_spots", None),
        "sra_has_quality": stats.get("sra_has_quality", None),
        "sra_segments": stats.get("sra_segments", None),
        "reads_inspected": reads_inspected,
        "max_reads_limit": int(max_reads),
        "gzip_eof_clean": gzip_eof_clean,
        "header_ok": header_ok,
        "read_length_summary": read_length_summary,
        "confidence": 1.0,
        "termination_reason": term_reason,
        "recommended_action": "quarantine_truncated",
        "species": None,
        "error": err_msg,
    }

    if not stats.get("ok", False):
        return base_out

    if reads_inspected == 0 or term_reason == "empty_input":
        base_out["status"] = "empty_input"
        base_out["exit_code"] = EXIT_CORRUPT
        base_out["recommended_action"] = "quarantine_empty"
        return base_out

    pilot_limit = min(10000, max(1, len(streams[0])))
    infer_streams = [st[:pilot_limit] for st in streams]
    grow_cb = None
    const_run_cb = None
    if is_paired and bool(stats.get("is_sra", False)):
        _sra_path = str(r1_paths[0])
        def _grow_sra(gn: int):
            _, st_g = probe_fastqs_native([_sra_path], None, max_reads=max(100000, 5 * int(gn)), pilot_cap=int(gn))
            return st_g[0], st_g[1]
        grow_cb = _grow_sra
        const_run_cb = _make_native_const_run_cb([Path(r1_paths[0])])
    elif is_paired and (not bool(stats.get("is_sra", False))) and r2_paths is not None:
        r1_p0 = [Path(p) for p in r1_paths]
        r2_p0 = [Path(p) for p in r2_paths]
        all_reg = True
        for p in r1_p0 + r2_p0:
            try:
                if str(p) == "-" or not (p.exists() and stat.S_ISREG(p.stat().st_mode)):
                    all_reg = False
                    break
            except OSError:
                all_reg = False
                break
        if all_reg:
            grow_cb = lambda gn: _read_fq_paired_sample(r1_p0, r2_p0, gn)[:2]
            const_run_cb = _make_native_const_run_cb([r1_p0, r2_p0])
    spec: ChemistrySpec | None = None
    infer_err: str | None = None
    try:
        spec = infer_chemistry_from_streams(
            infer_streams,
            native_index=None,
            max_pilot_reads=pilot_limit,
            skipped_n_head=bool(stats.get("skipped_n_head", False)),
            is_multi_file=(len(r1_paths) > 1),
            grow_paired_cb=grow_cb,
            cdna_const_run_cb=const_run_cb,
        )
    except ValueError as exc:
        infer_err = str(exc)

    def _layout_dict(sp: ChemistrySpec | None) -> dict[str, Any]:
        if sp is None:
            return {
                "mode": "unresolved",
                "cb_stream": None,
                "cdna_stream": None,
                "cb_spans": [],
                "umi_span": None,
                "cb_len": 0,
                "umi_len": 0,
                "orientation": "unoriented",
                "anchor_seq": "",
                "anchor_spec": "",
                "anchor_relative": False,
                "concatemer": 1,
                "umi_tag_mate": None,
                "split_pool_linkers": [],
                "dead_cycles": dead_cycles,
            }
        ori = "unoriented"
        if sp.cb_stream == 0:
            ori = "forward"
        elif sp.cb_stream == 1:
            ori = "swapped"
        umi_tag_mate = None
        if sp.mode == "smartseq3_umi":
            umi_tag_mate = "R2" if sp.cdna_stream == 1 else "R1"
            ori = "swapped" if sp.cdna_stream == 1 else "forward"
        linkers = (
            _extract_split_pool_linkers(streams[sp.cb_stream], sp.cb_spans)
            if (sp.cb_stream is not None and sp.cb_stream < len(streams) and len(sp.cb_spans) > 1)
            else []
        )
        return {
            "mode": sp.mode,
            "cb_stream": sp.cb_stream,
            "cdna_stream": sp.cdna_stream,
            "cb_spans": [[int(a), int(b)] for a, b in sp.cb_spans],
            "umi_span": ([int(sp.umi_span[0]), int(sp.umi_span[1])] if sp.umi_span else None),
            "cb_len": int(sp.cb_len),
            "umi_len": int(sp.umi_len),
            "orientation": ori,
            "anchor_seq": sp.anchor_seq,
            "anchor_spec": sp.anchor_spec,
            "anchor_relative": bool(sp.anchor_relative),
            "concatemer": int(sp.concatemer),
            "umi_tag_mate": umi_tag_mate,
            "split_pool_linkers": linkers,
            "dead_cycles": dead_cycles,
        }

    layout = _layout_dict(spec)
    base_out["inferred_layout"] = layout
    bio_seqs: Sequence[str] = streams[0]

    if spec is not None and spec.mode == "smartseq3_umi":
        base_out["status"] = "smartseq3_ok"
        base_out["exit_code"] = EXIT_OK
        base_out["barcode_mate"] = "none"
        base_out["confidence"] = round(min(0.99, max(0.70, 1.0 - 1.0 / max(4.0, float(spec.pilot_reads) / 50.0))), 4)
        base_out["recommended_action"] = "map_with_vernier"
        bio_seqs = streams[1] if (is_paired and spec.cdna_stream == 1) else streams[0]

    elif spec is not None and spec.mode in (
        "standard_droplet", "combinatorial", "anchor_relative_stagger",
        "long_read_single", "long_read_concatemer",
    ) and spec.cb_len > 0:
        bc_mate = "R2" if spec.cb_stream == 1 else "R1"
        base_out["barcode_mate"] = bc_mate
        cdna_idx = 0 if not is_paired else (1 - int(spec.cb_stream or 0))
        bio_seqs = streams[cdna_idx]
        cdna_med = (
            int(spec.cdna_median_len)
            if spec.cdna_median_len > 0
            else (int(st_list[cdna_idx].get("median", 0)) if cdna_idx < len(st_list) else 0)
        )
        const_run = (
            int(spec.cdna_min_block_const_run)
            if (is_paired and spec.cdna_median_len > 0)
            else (_oligo_run(bio_seqs, cdna_med) if is_paired else 0)
        )
        is_no_umi_atac = (spec.umi_len == 0)
        is_short_tag = is_paired and (cdna_med < 30 or const_run >= 10)
        if is_no_umi_atac or is_short_tag:
            base_out["status"] = "atac_or_short_tag_only"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["confidence"] = max(0.80, _droplet_confidence(spec, streams))
            base_out["recommended_action"] = "route_to_intaglio_or_adt"
        else:
            base_out["status"] = "droplet_ok"
            base_out["exit_code"] = EXIT_OK
            base_out["confidence"] = _droplet_confidence(spec, streams)
            base_out["recommended_action"] = "swap_r1_r2" if spec.cb_stream == 1 else "map_with_vernier"

    elif not is_paired:
        med0 = int(st_list[0].get("median", 0)) if st_list else 0
        if med0 < 200:
            base_out["status"] = "single_mate_only"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "ambiguous" if med0 <= 40 else "none"
            base_out["confidence"] = 0.95
            base_out["recommended_action"] = "fetch_missing_mate_or_check_single_end"
        else:
            base_out["status"] = "no_barcode_bulk_or_ss2"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "none"
            base_out["confidence"] = 0.90
            base_out["recommended_action"] = "check_smartseq2_per_cell"
        bio_seqs = streams[0]

    else:
        med0 = int(st_list[0].get("median", 0)) if len(st_list) >= 1 else 0
        med1 = int(st_list[1].get("median", 0)) if len(st_list) >= 2 else 0
        bio_idx = 1 if med1 >= med0 else 0
        bio_const_run = _oligo_run(streams[bio_idx], max(med0, med1))
        if (med0 < 30 and med1 < 30) or (infer_err is not None and bio_const_run >= 10):
            base_out["status"] = "atac_or_short_tag_only"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "R1" if (med0 < med1 and med0 >= 12) else ("R2" if (med1 < med0 and med1 >= 12) else "ambiguous")
            base_out["confidence"] = 0.90
            base_out["recommended_action"] = "route_to_intaglio_or_adt"
        elif min(med0, med1) < 35 and max(med0, med1) >= 35 and infer_err is not None:
            base_out["status"] = "atac_or_short_tag_only"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "ambiguous"
            base_out["confidence"] = 0.75
            base_out["recommended_action"] = "route_to_intaglio_or_adt"
        else:
            base_out["status"] = "no_barcode_bulk_or_ss2"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "none"
            base_out["confidence"] = 0.90 if infer_err is None else 0.75
            base_out["recommended_action"] = "check_smartseq2_per_cell"
        bio_seqs = streams[1] if med1 >= med0 else streams[0]
        tso_diag_u = detect_tso_concatemer(bio_seqs)
        if float(tso_diag_u["concatemer_2plus_fraction"]) >= 0.50:
            base_out["status"] = "tso_concatemer_artifact"
            base_out["exit_code"] = EXIT_UNSUPPORTED
            base_out["barcode_mate"] = "ambiguous"
            base_out["confidence"] = float(tso_diag_u["concatemer_2plus_fraction"])
            base_out["recommended_action"] = "quarantine_tso_concatemer"

    base_out["tso_diagnostics"] = detect_tso_concatemer(bio_seqs)
    if species_index is not None:
        base_out["species"] = _run_optional_littoral_species(species_index, bio_seqs, threads=threads)

    return base_out
