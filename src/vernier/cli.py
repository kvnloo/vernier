"""Command-line interface for VERNIER."""
from __future__ import annotations
import argparse
import json


def _parse_cli_fastqs(fastqs: list[str], r1: list[str] | None = None, r2: list[str] | None = None):
    """Support single-lane paired (`R1 R2`), multi-lane (`--r1 ... --r2 ...` or `L1_R1,L2_R1 L1_R2,L2_R2`), and single/long-read FASTQs."""
    if r1 or r2:
        if not r1 or not r2 or len(r1) != len(r2):
            raise SystemExit("error: --r1 and --r2 must both be provided with equal numbers of lane files")
        if fastqs:
            raise SystemExit("error: specify either positional FASTQs or --r1/--r2, not both")
        return (list(r1), list(r2))
    if not fastqs:
        raise SystemExit("error: provide input FASTQ path(s) or --r1/--r2")
    if len(fastqs) == 2 and ("," in fastqs[0] or "," in fastqs[1]):
        r1_list = [p for p in fastqs[0].split(",") if p]
        r2_list = [p for p in fastqs[1].split(",") if p]
        if len(r1_list) != len(r2_list):
            raise SystemExit("error: comma-separated R1 and R2 lane lists must have equal length")
        return (r1_list, r2_list)
    return list(fastqs)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vernier", description="VERNIER: Universal zero-tuning-knob single-cell read mapper & quantifier")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build compact low-RAM splice-aware VERNIER index")
    p_idx.add_argument("--fasta", required=True)
    p_idx.add_argument("--gtf", required=True)
    p_idx.add_argument("-o", "--output", required=True)
    p_idx.add_argument("-t", "--threads", type=int, default=0)

    p_det = sub.add_parser("detect-chemistry", help="Auto-detect chemistry & barcode/UMI geometry from raw FASTQs")
    p_det.add_argument("--index", default=None)
    p_det.add_argument("--export-seqspec", default=None, help="Write detected chemistry to a seqspec YAML file")
    p_det.add_argument("fastqs", nargs="+")

    p_prb = sub.add_parser("probe", help="Fast zero-index streaming FASTQ preflight triage (exit 0=ok, 2=corrupt/empty, 3=non-droplet)")
    p_prb.add_argument("--max-reads", type=int, default=100000, help="Maximum reads/pairs to inspect before early stop (default: 100000)")
    p_prb.add_argument("--species-index", default=None, help="Optional LITTORAL species index for fast sampled species verification")
    p_prb.add_argument("-t", "--threads", type=int, default=1, help="Threads for optional species verification (output is 1t==Nt deterministic)")
    p_prb.add_argument("--json", action="store_true", help="Emit structured JSON output (always enabled for machine triage)")
    p_prb.add_argument("--r1", nargs="+", default=None, help="Multi-lane Read 1 FASTQ files (paired with --r2)")
    p_prb.add_argument("--r2", nargs="+", default=None, help="Multi-lane Read 2 FASTQ files (paired with --r1)")
    p_prb.add_argument("fastqs", nargs="*", help="Input FASTQ file(s), gzipped/plain, or `-` for stdin")

    p_map = sub.add_parser("map", help="Zero-flag splice-aware alignment and coupled per-cell quantification to AnnData (.h5ad) or raw shards (.vsh)")
    p_map.add_argument("--index", required=True)
    p_map.add_argument("-o", "--output", default=None, help="Output .h5ad path (required unless --emit-shards is set)")
    p_map.add_argument("-t", "--threads", type=int, default=0)
    p_map.add_argument("--strand", default="auto", choices=["auto", "forward", "reverse", "unstranded"])
    p_map.add_argument("--max-reads", type=int, default=0)
    p_map.add_argument("--spot-range", default=None, help="0-based half-open START:END spot range on local .sra inputs (e.g. 0:10000000)")
    p_map.add_argument("--layout-from", default=None, help="Lock chemistry layout from a `vernier probe --json` file (ensures identical layout across shards)")
    p_map.add_argument("--emit-shards", default=None, help="Write raw unfiltered barcode-UMI-gene shard (.vsh) without running cell calling (combine later with `vernier merge`)")
    p_map.add_argument("--sam", default="")
    p_map.add_argument("--seqspec", default=None, help="Declarative seqspec YAML file overriding blind chemistry detection")
    p_map.add_argument("--export-seqspec", default=None, help="Write active/inferred chemistry to a seqspec YAML file")
    p_map.add_argument("--isoforms", default=None, help="Optional output .h5ad path for transcript-level isoform quantification (or pass `--isoforms 1` with --emit-shards)")
    p_map.add_argument("--allow-unbarcoded", action="store_true", help="Explicitly allow unbarcoded bulk long-read quantification (otherwise unresolved long reads exit 3)")
    p_map.add_argument("--r1", nargs="+", default=None, help="Multi-lane Read 1 FASTQ files (paired with --r2)")
    p_map.add_argument("--r2", nargs="+", default=None, help="Multi-lane Read 2 FASTQ files (paired with --r1)")
    p_map.add_argument("fastqs", nargs="*", help="Input FASTQ file(s) or local .sra archive")

    p_mrg = sub.add_parser("merge", help="Merge raw unfiltered .vsh shards and run global UMI dedup, EM quantification, and cell calling once")
    p_mrg.add_argument("--index", required=True, help="VERNIER .vidx index used to generate the shards")
    p_mrg.add_argument("-o", "--output", required=True, help="Output .h5ad path")
    p_mrg.add_argument("-t", "--threads", type=int, default=0)
    p_mrg.add_argument("--isoforms", default=None, help="Optional output .h5ad path for transcript-level isoform quantification")
    p_mrg.add_argument("shards", nargs="+", help="Input .vsh shard file paths (order-invariant)")

    args = p.parse_args(argv)
    if args.cmd == "index":
        from .pipeline import Vernier
        v = Vernier.from_reference(args.fasta, args.gtf, n_threads=args.threads, save_index_path=args.output)
        print(json.dumps(v.stats(), indent=2))
    elif args.cmd == "probe":
        from ._probe import EXIT_CORRUPT, probe
        try:
            fq_arg = _parse_cli_fastqs(args.fastqs, args.r1, args.r2)
            res = probe(
                fq_arg,
                max_reads=args.max_reads,
                threads=args.threads,
                species_index=args.species_index,
            )
        except (ValueError, ImportError, FileNotFoundError) as exc:
            err_res = {
                "status": "truncated_or_corrupt",
                "exit_code": EXIT_CORRUPT,
                "error": str(exc),
                "termination_reason": "invalid_arguments",
                "recommended_action": "quarantine_truncated",
            }
            print(json.dumps(err_res, indent=2))
            return EXIT_CORRUPT
        print(json.dumps(res, indent=2))
        return int(res["exit_code"])
    elif args.cmd == "detect-chemistry":
        from .chemistry import UnresolvedChemistryError, infer_chemistry
        from .pipeline import Vernier
        from .seqspec_io import export_seqspec
        v_inst = Vernier.load_index(args.index) if args.index else None
        try:
            spec = v_inst.detect_chemistry(args.fastqs[0] if len(args.fastqs) == 1 else args.fastqs) if v_inst is not None else infer_chemistry(args.fastqs, native_index=None)
        except UnresolvedChemistryError as exc:
            print(json.dumps({"status": exc.status, "exit_code": exc.exit_code, "error": str(exc), **exc.diagnostics}, indent=2))
            return int(exc.exit_code)
        if args.export_seqspec:
            export_seqspec(spec, args.fastqs, args.export_seqspec)
        print(json.dumps(spec.to_dict(), indent=2))
    elif args.cmd == "map":
        from .chemistry import UnresolvedChemistryError
        from .pipeline import Vernier
        if not args.emit_shards and not args.output:
            raise SystemExit("error: -o/--output is required unless --emit-shards is set")
        if args.emit_shards and args.output:
            raise SystemExit("error: -o/--output cannot be combined with --emit-shards (use `vernier merge -o ...` on emitted shards)")
        if args.spot_range is not None and args.max_reads > 0:
            raise SystemExit("error: --max-reads cannot be combined with --spot-range")
        if args.seqspec and args.layout_from:
            raise SystemExit("error: --seqspec cannot be combined with --layout-from")
        spot_rng = None
        if args.spot_range is not None:
            parts = str(args.spot_range).split(":")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise SystemExit("error: --spot-range must be 0-based half-open START:END integers (e.g. 0:10000000)")
            s0, s1 = int(parts[0]), int(parts[1])
            if s1 <= s0:
                raise SystemExit("error: --spot-range END must be strictly greater than START")
            spot_rng = (s0, s1)
        fq_arg = _parse_cli_fastqs(args.fastqs, args.r1, args.r2)
        v = Vernier.load_index(args.index, n_threads=args.threads)
        try:
            res = v.map_and_quantify(
                fq_arg, protocol_strand=args.strand, max_reads=args.max_reads, out_sam=args.sam,
                seqspec=args.seqspec, export_seqspec_path=args.export_seqspec, compute_isoforms=bool(args.isoforms),
                spot_range=spot_rng, emit_shards=args.emit_shards, layout_from=args.layout_from,
                allow_unbarcoded=bool(args.allow_unbarcoded),
            )
        except UnresolvedChemistryError as exc:
            print(json.dumps({"status": exc.status, "exit_code": exc.exit_code, "error": str(exc), **exc.diagnostics}, indent=2))
            return int(exc.exit_code)
        if args.emit_shards:
            print(json.dumps(res, indent=2))
            return 0
        adata = res
        iso_mat = adata.uns.pop("vernier_isoform_matrix", None)
        tx_ids = adata.uns.pop("vernier_tx_ids", None)
        adata.write_h5ad(args.output)
        if args.isoforms and iso_mat is not None:
            import anndata as ad, pandas as pd
            ad_iso = ad.AnnData(X=iso_mat, obs=adata.obs.copy(), var=pd.DataFrame(index=tx_ids))
            ad_iso.write_h5ad(args.isoforms)
        print(json.dumps({"shape": list(adata.shape), "chemistry": adata.uns["vernier_chemistry"],
                          "mapping": adata.uns["vernier_mapping_stats"]}, indent=2))
    elif args.cmd == "merge":
        from .pipeline import Vernier
        v = Vernier.load_index(args.index, n_threads=args.threads)
        adata = v.merge_shards(args.shards, compute_isoforms=bool(args.isoforms))
        iso_mat = adata.uns.pop("vernier_isoform_matrix", None)
        tx_ids = adata.uns.pop("vernier_tx_ids", None)
        adata.write_h5ad(args.output)
        if args.isoforms and iso_mat is not None:
            import anndata as ad, pandas as pd
            ad_iso = ad.AnnData(X=iso_mat, obs=adata.obs.copy(), var=pd.DataFrame(index=tx_ids))
            ad_iso.write_h5ad(args.isoforms)
        print(json.dumps({"shape": list(adata.shape), "chemistry": adata.uns.get("vernier_chemistry", {}),
                          "mapping": adata.uns["vernier_mapping_stats"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
