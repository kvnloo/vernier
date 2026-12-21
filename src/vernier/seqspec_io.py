"""Two-way seqspec (0.2/0.3/0.4) YAML support for declarative chemistry specification and export."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
from .chemistry import ChemistrySpec


def _load_yaml_fallback(text: str, path: str | Path) -> dict[str, Any]:
    """Zero-dependency YAML loader supporting seqspec tags (!Assay/!Read/!Region) and indentless block sequences."""
    def _parse_scalar(val: str) -> Any:
        s = val.strip()
        if not s or s in ("null", "Null", "NULL", "~"):
            return None
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        if s in ("true", "True", "TRUE"):
            return True
        if s in ("false", "False", "FALSE"):
            return False
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            return [_parse_scalar(x) for x in inner.split(",") if x.strip()] if inner else []
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s

    def _strip_comment(s: str) -> str:
        if "#" not in s:
            return s.rstrip()
        quote = ""
        for idx_c, ch in enumerate(s):
            if quote:
                if ch == quote:
                    quote = ""
            elif ch in ('"', "'"):
                quote = ch
            elif ch == "#" and (idx_c == 0 or s[idx_c - 1].isspace()):
                return s[:idx_c].rstrip()
        return s.rstrip()

    raw_lines: list[tuple[int, str]] = []
    for ln in text.splitlines():
        stripped = ln.lstrip(" ")
        indent = len(ln) - len(stripped)
        if not stripped or stripped[0] in ("#", "!"):
            continue
        if "#" in stripped:
            stripped = _strip_comment(stripped)
        else:
            stripped = stripped.rstrip()
        if stripped.startswith("- !"):
            after_tag = stripped[2:].split(None, 1)
            stripped = f"- {after_tag[1]}" if len(after_tag) > 1 else "-"
        if stripped:
            raw_lines.append((indent, stripped))

    def _is_seq_line(s: str) -> bool:
        return s.startswith("- ") or s == "-"

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(raw_lines):
            return None, idx
        ind0, line0 = raw_lines[idx]
        if _is_seq_line(line0):
            arr: list[Any] = []
            while idx < len(raw_lines):
                ind, ln = raw_lines[idx]
                if ind != ind0 or not _is_seq_line(ln):
                    break
                rest = ln[2:].strip() if ln.startswith("- ") else ""
                if not rest:
                    val, idx = _parse_block(idx + 1, ind + 1)
                    arr.append(val)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                    k, _, v = rest.partition(":")
                    item: dict[str, Any] = {}
                    v_s = v.strip()
                    if v_s and not (v_s[0] == "!" and " " not in v_s):
                        item[k.strip()] = _parse_scalar(v_s)
                        idx += 1
                    else:
                        if idx + 1 < len(raw_lines) and (
                            raw_lines[idx + 1][0] > ind
                            or (raw_lines[idx + 1][0] == ind and _is_seq_line(raw_lines[idx + 1][1]))
                        ):
                            child, idx = _parse_block(idx + 1, raw_lines[idx + 1][0])
                            item[k.strip()] = child
                        else:
                            item[k.strip()] = None
                            idx += 1
                    while idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        sub_ind, sub_ln = raw_lines[idx]
                        if _is_seq_line(sub_ln):
                            break
                        sk, _, sv = sub_ln.partition(":")
                        sv_s = sv.strip()
                        if sv_s and not (sv_s[0] == "!" and " " not in sv_s):
                            item[sk.strip()] = _parse_scalar(sv_s)
                            idx += 1
                        else:
                            if idx + 1 < len(raw_lines) and (
                                raw_lines[idx + 1][0] > sub_ind
                                or (raw_lines[idx + 1][0] == sub_ind and _is_seq_line(raw_lines[idx + 1][1]))
                            ):
                                child, idx = _parse_block(idx + 1, raw_lines[idx + 1][0])
                                item[sk.strip()] = child
                            else:
                                item[sk.strip()] = None
                                idx += 1
                    arr.append(item)
                else:
                    arr.append(_parse_scalar(rest))
                    idx += 1
            return arr, idx
        obj: dict[str, Any] = {}
        while idx < len(raw_lines):
            ind, ln = raw_lines[idx]
            if ind < min_indent or _is_seq_line(ln):
                break
            k, _, v = ln.partition(":")
            v_s = v.strip()
            if v_s and not (v_s[0] == "!" and " " not in v_s):
                obj[k.strip()] = _parse_scalar(v_s)
                idx += 1
            else:
                if idx + 1 < len(raw_lines) and (
                    raw_lines[idx + 1][0] > ind
                    or (raw_lines[idx + 1][0] == ind and _is_seq_line(raw_lines[idx + 1][1]))
                ):
                    child, idx = _parse_block(idx + 1, raw_lines[idx + 1][0])
                    obj[k.strip()] = child
                else:
                    obj[k.strip()] = None
                    idx += 1
        return obj, idx

    parsed, _ = _parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping in seqspec file: {path}")
    return parsed


def _load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        class _SeqSpecLoader(yaml.SafeLoader):
            pass

        def _construct_tag(loader, tag_suffix, node):
            if isinstance(node, yaml.MappingNode):
                return loader.construct_mapping(node, deep=True)
            if isinstance(node, yaml.SequenceNode):
                return loader.construct_sequence(node, deep=True)
            return loader.construct_scalar(node)

        _SeqSpecLoader.add_multi_constructor("!", _construct_tag)
        data = yaml.load(text, Loader=_SeqSpecLoader)
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in seqspec file: {path}")
        return data
    except ImportError:
        return _load_yaml_fallback(text, path)


def _collect_leaf_regions(region: dict[str, Any]) -> list[dict[str, Any]]:
    subs = region.get("regions")
    if isinstance(subs, list) and subs:
        out: list[dict[str, Any]] = []
        for r in subs:
            if isinstance(r, dict):
                out.extend(_collect_leaf_regions(r))
        return out
    return [region]


def _slice_after_primer(leaves: list[dict[str, Any]], primer_id: str) -> list[dict[str, Any]] | None:
    if not primer_id:
        return None
    for idx, lf in enumerate(leaves):
        rid = str(lf.get("region_id", "") or "")
        rname = str(lf.get("name", "") or "")
        if rid == primer_id or rname == primer_id:
            return leaves[idx + 1 :]
    return None


def load_seqspec(path: str | Path, modality: str = "rna") -> ChemistrySpec:
    """Parse a seqspec YAML file into a VERNIER ChemistrySpec (paired, multi-span, or long-read)."""
    doc = _load_yaml(path)
    lib_spec = doc.get("library_spec")
    if not isinstance(lib_spec, list) or not lib_spec:
        raise ValueError(f"seqspec file {path} is missing a non-empty library_spec list")

    mod_region = None
    for entry in lib_spec:
        if isinstance(entry, dict) and str(entry.get("region_id", "")).lower() == modality.lower():
            mod_region = entry
            break
    if mod_region is None:
        mod_region = lib_spec[0]

    seq_spec = doc.get("sequence_spec") or []
    rna_reads = [
        r for r in seq_spec
        if isinstance(r, dict) and str(r.get("modality", modality)).lower() == modality.lower()
    ]
    leaves = _collect_leaf_regions(mod_region)
    r_types = [str(r.get("region_type", "")).lower() for r in leaves]
    has_cb = any(t == "barcode" for t in r_types)
    has_cdna = any(t == "cdna" for t in r_types)

    if len(rna_reads) == 1 and has_cb and has_cdna:
        anchor_seq = ""
        term_seq = ""
        cb_len = 0
        umi_len = 0
        seen_cb = False
        for lf in leaves:
            rt = str(lf.get("region_type", "")).lower()
            seq = str(lf.get("sequence", "") or "")
            mlen = int(lf.get("min_len") or lf.get("max_len") or len(seq) or 0)
            if rt in ("fixed", "linker", "primer", "custom_primer") and not seen_cb and seq and set(seq.upper()) != {"N"}:
                anchor_seq = seq
            elif rt == "barcode":
                cb_len += mlen
                seen_cb = True
            elif rt == "umi":
                umi_len += mlen
            elif rt in ("poly_t", "fixed", "linker", "tso") and seen_cb and seq and not term_seq:
                if set(seq.upper()) not in ({"T"}, {"N"}):
                    term_seq = seq
        full_anchor = f"{anchor_seq}|{term_seq}" if (anchor_seq and term_seq) else anchor_seq
        return ChemistrySpec(
            mode="long_read_single",
            cb_stream=0,
            cdna_stream=0,
            cb_len=cb_len,
            umi_len=umi_len,
            anchor_seq=full_anchor,
            anchor_relative=bool(full_anchor),
        )

    if not has_cb:
        mode = "paired_no_cb" if len(rna_reads) >= 2 else "long_read_no_cb"
        return ChemistrySpec(mode=mode, cb_stream=None, cdna_stream=0, cb_len=0, umi_len=0)

    cb_stream = 0
    cdna_stream = 1
    cb_primer_id = ""
    if len(rna_reads) >= 2:
        best_cb_idx = None
        for ri, rd in enumerate(rna_reads[:2]):
            pid = str(rd.get("primer_id", "") or "")
            rname = str(rd.get("name", "") or "").lower()
            after = _slice_after_primer(leaves, pid) if pid else None
            if after and str(after[0].get("region_type", "")).lower() in ("barcode", "umi"):
                best_cb_idx = ri
                cb_primer_id = pid
                break
            if best_cb_idx is None and ("barcode" in rname or "cb" in pid.lower()):
                best_cb_idx = ri
                cb_primer_id = pid
        if best_cb_idx is None:
            r0_prim = str(rna_reads[0].get("primer_id", "")).lower()
            r0_name = str(rna_reads[0].get("name", "")).lower()
            if "cdna" in r0_prim or "cdna" in r0_name or "truseq_read2" in r0_prim:
                best_cb_idx = 1
                cb_primer_id = str(rna_reads[1].get("primer_id", "") or "")
            else:
                best_cb_idx = 0
                cb_primer_id = str(rna_reads[0].get("primer_id", "") or "")
        cb_stream = best_cb_idx
        cdna_stream = 1 - cb_stream

    sliced = _slice_after_primer(leaves, cb_primer_id) if cb_primer_id else None
    cb_leaves = sliced if sliced is not None else leaves
    if sliced is None:
        start_i = 0
        while start_i < len(cb_leaves):
            rt0 = str(cb_leaves[start_i].get("region_type", "")).lower()
            if rt0 in ("barcode", "umi"):
                break
            if rt0 in ("illumina_p5", "illumina_p7", "truseq_read1", "truseq_read2", "nextera_read1", "nextera_read2", "primer", "custom_primer", "s5", "s7"):
                start_i += 1
            else:
                break
        cb_leaves = cb_leaves[start_i:]

    cb_spans: list[tuple[int, int]] = []
    umi_span: tuple[int, int] | None = None
    pos = 0
    for lf in cb_leaves:
        rt = str(lf.get("region_type", "")).lower()
        if rt in ("cdna", "poly_t", "poly_a", "illumina_p7", "truseq_read2", "nextera_read2", "custom_primer", "primer"):
            break
        seq = str(lf.get("sequence", "") or "")
        mlen = int(lf.get("min_len") or lf.get("max_len") or len(seq) or 0)
        if mlen <= 0:
            continue
        if rt == "barcode":
            cb_spans.append((pos, pos + mlen))
        elif rt == "umi" and umi_span is None:
            umi_span = (pos, pos + mlen)
        pos += mlen

    cb_len = sum(b - a for a, b in cb_spans)
    umi_len = (umi_span[1] - umi_span[0]) if umi_span else 0
    if cb_len <= 0:
        raise ValueError(f"seqspec {path} declared barcode regions with total length 0")
    return ChemistrySpec(
        mode="combinatorial" if len(cb_spans) > 1 else "standard_droplet",
        cb_stream=cb_stream,
        cdna_stream=cdna_stream,
        cb_spans=cb_spans,
        umi_span=umi_span,
        cb_len=cb_len,
        umi_len=umi_len,
    )


def _fmt_region(
    region_id: str,
    region_type: str,
    name: str,
    sequence_type: str,
    sequence: str,
    min_len: int,
    max_len: int,
) -> list[str]:
    return [
        "      - !Region",
        f'        region_id: "{region_id}"',
        f'        region_type: "{region_type}"',
        f'        name: "{name}"',
        f'        sequence_type: "{sequence_type}"',
        f'        sequence: "{sequence}"',
        f"        min_len: {min_len}",
        f"        max_len: {max_len}",
        "        onlist: null",
        "        regions: []",
    ]


def export_seqspec(
    spec: ChemistrySpec,
    fastq_paths: Sequence[str | Path],
    out_path: str | Path,
    assay_name: str = "vernier-inferred",
) -> Path:
    """Export a VERNIER ChemistrySpec to a schema-valid seqspec 0.3/0.4 YAML file (passes `seqspec check`)."""
    if spec.mode == "smartseq3_umi":
        raise NotImplementedError(
            "export_seqspec does not yet support dual-read-class smartseq3_umi chemistries "
            "(per-read conditional 5' UMI-tag vs internal read splitting cannot be represented as fixed-offset seqspec spans)."
        )
    if spec.mode == "anchor_relative_stagger":
        raise NotImplementedError(
            "Variable-length phasing-stagger chemistries (anchor_relative_stagger) cannot be represented "
            "losslessly as fixed-offset seqspec spans; pass ChemistrySpec directly."
        )
    fq_names = [Path(p).name for p in fastq_paths]
    cdna_strand = "neg" if spec.strand == "reverse" else "pos"
    zero_md5 = "0" * 32

    lines: list[str] = [
        "!Assay",
        'seqspec_version: "0.3.0"',
        f'assay_id: "{assay_name}"',
        f'name: "{assay_name}"',
        'doi: ""',
        'date: "01 January 2026"',
        f'description: "Auto-inferred by VERNIER ({spec.mode})"',
        "modalities:",
        "  - rna",
        'lib_struct: ""',
        'library_protocol: "single-cell RNA sequencing assay (OBI:0002631)"',
        'library_kit: "Custom"',
        'sequence_protocol: "Custom"',
        'sequence_kit: "Custom"',
        "sequence_spec:",
    ]

    sub_regions: list[tuple[str, str, str, str, str, int, int]] = []
    if spec.mode in ("long_read_single", "long_read_concatemer", "long_read_no_cb"):
        r0 = fq_names[0] if fq_names else "reads.fastq.gz"
        anc = spec.anchor_seq.split("|", 1)[0] if spec.cb_len > 0 else ""
        term = spec.anchor_seq.split("|", 1)[1] if (spec.cb_len > 0 and "|" in spec.anchor_seq) else ""
        prim_seq = anc if anc else "A"
        sub_regions.append(("anchor", "custom_primer", "Anchor", "fixed", prim_seq, len(prim_seq), len(prim_seq)))
        if spec.cb_len > 0:
            sub_regions.append(("cell_bc", "barcode", "Cell Barcode", "random", "X" * spec.cb_len, spec.cb_len, spec.cb_len))
            if spec.umi_len > 0:
                sub_regions.append(("umi", "umi", "UMI", "random", "X" * spec.umi_len, spec.umi_len, spec.umi_len))
            if term:
                sub_regions.append(("terminator", "linker", "Terminator", "fixed", term, len(term), len(term)))
        sub_regions.append(("cdna", "cdna", "cDNA", "random", "X" * 30, 30, 1900))
        lines.extend([
            "  - !Read",
            '    read_id: "R1"',
            '    name: "Long Read"',
            '    modality: "rna"',
            '    primer_id: "anchor"',
            "    min_len: 60",
            "    max_len: 1900",
            f'    strand: "{cdna_strand}"',
            "    files:",
            f'      - file_id: "{r0}"',
            f'        filename: "{r0}"',
            '        filetype: "fastq"',
            "        filesize: 0",
            f'        url: "{r0}"',
            '        urltype: "local"',
            f'        md5: "{zero_md5}"',
        ])
    else:
        cb_idx = int(spec.cb_stream if spec.cb_stream is not None else 0)
        f0 = fq_names[0] if len(fq_names) > 0 else "R1.fastq.gz"
        f1 = fq_names[1] if len(fq_names) > 1 else "R2.fastq.gz"
        spans: list[tuple[int, int, str]] = []
        for idx_s, (a, b) in enumerate(spec.cb_spans):
            spans.append((a, b, f"barcode_{idx_s + 1}"))
        if spec.umi_span is not None:
            spans.append((spec.umi_span[0], spec.umi_span[1], "umi"))
        spans.sort()
        cb_read_span = max([b for _, b, _ in spans], default=max(1, spec.cb_len + spec.umi_len))
        if spec.cb_len > 0:
            sub_regions.append(("cb_primer", "custom_primer", "Barcode Primer", "fixed", "A", 1, 1))
            cursor = 0
            for a, b, label in spans:
                if a > cursor:
                    ln_k = a - cursor
                    sub_regions.append((f"linker_{cursor}_{a}", "linker", "Linker", "fixed", "N" * ln_k, ln_k, ln_k))
                rtype = "umi" if label == "umi" else "barcode"
                ln_s = b - a
                sub_regions.append((label, rtype, label, "random", "X" * ln_s, ln_s, ln_s))
                cursor = b
            sub_regions.append(("cdna", "cdna", "cDNA", "random", "X" * 20, 20, 300))
            sub_regions.append(("cdna_primer", "custom_primer", "cDNA Primer", "fixed", "A", 1, 1))
            for s_i, fname in ((0, f0), (1, f1)):
                is_cb_read = (s_i == cb_idx)
                pid = "cb_primer" if is_cb_read else "cdna_primer"
                lines.extend([
                    "  - !Read",
                    f'    read_id: "R{s_i + 1}"',
                    f'    name: "{"Barcode/UMI Read" if is_cb_read else "cDNA Read"}"',
                    '    modality: "rna"',
                    f'    primer_id: "{pid}"',
                    f"    min_len: {cb_read_span if is_cb_read else 20}",
                    f"    max_len: {cb_read_span if is_cb_read else 300}",
                    f'    strand: "{"pos" if is_cb_read else "neg"}"',
                    "    files:",
                    f'      - file_id: "{fname}"',
                    f'        filename: "{fname}"',
                    '        filetype: "fastq"',
                    "        filesize: 0",
                    f'        url: "{fname}"',
                    '        urltype: "local"',
                    f'        md5: "{zero_md5}"',
                ])
        else:
            sub_regions.append(("r1_primer", "custom_primer", "Read 1 Primer", "fixed", "A", 1, 1))
            sub_regions.append(("cdna", "cdna", "cDNA", "random", "X" * 20, 20, 300))
            sub_regions.append(("r2_primer", "custom_primer", "Read 2 Primer", "fixed", "A", 1, 1))
            for s_i, fname in ((0, f0), (1, f1)):
                pid = "r1_primer" if s_i == 0 else "r2_primer"
                st_r = "pos" if s_i == 0 else "neg"
                lines.extend([
                    "  - !Read",
                    f'    read_id: "R{s_i + 1}"',
                    f'    name: "cDNA Read {s_i + 1}"',
                    '    modality: "rna"',
                    f'    primer_id: "{pid}"',
                    "    min_len: 20",
                    "    max_len: 300",
                    f'    strand: "{st_r}"',
                    "    files:",
                    f'      - file_id: "{fname}"',
                    f'        filename: "{fname}"',
                    '        filetype: "fastq"',
                    "        filesize: 0",
                    f'        url: "{fname}"',
                    '        urltype: "local"',
                    f'        md5: "{zero_md5}"',
                ])

    tot_min = sum(r[5] for r in sub_regions)
    tot_max = sum(r[6] for r in sub_regions)
    joined_seq = "".join(r[4] for r in sub_regions)
    lines.extend([
        "library_spec:",
        "  - !Region",
        '    region_id: "rna"',
        '    region_type: "rna"',
        '    name: "rna"',
        '    sequence_type: "joined"',
        f'    sequence: "{joined_seq}"',
        f"    min_len: {tot_min}",
        f"    max_len: {tot_max}",
        "    onlist: null",
        "    regions:",
    ])
    for reg in sub_regions:
        lines.extend(_fmt_region(*reg))

    out = Path(out_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
