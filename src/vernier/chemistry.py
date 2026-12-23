"""Blind Zero-Flag Single-Cell Chemistry & Geometry Auto-Detection.

Infers barcode spans, UMI spans, stream roles (handling R1/R2 swaps), phasing stagger,
combinatorial split-pool linkers (Parse/SPLiT-seq), Smart-seq/bulk paired-end mode,
and PacBio Kinnex / ONT long-read concatemer layouts directly from raw FASTQ reads
using PCR-error-proof Cross-Locus Pairwise Agreement A^neq_W(t) and positional entropy.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
from pathlib import Path
from typing import Sequence
import numpy as np



TSO_CORE_SEQ = "AGTGGTATCAACGCAGAGTAC"


class UnresolvedChemistryError(ValueError):
    """Structured error raised when blind chemistry detection cannot resolve a valid barcode layout."""

    def __init__(self, message: str, *, status: str = "unresolved_chemistry", exit_code: int = 3, diagnostics: dict | None = None):
        super().__init__(message)
        self.status = status
        self.exit_code = int(exit_code)
        self.diagnostics = diagnostics or {}


def detect_tso_concatemer(seqs: Sequence[str], max_check: int = 2000) -> dict[str, float | int | str]:
    """Detect template-switching oligo (TSO) concatemer artifacts (>=2 copies of TSO core in a read)."""
    n_chk = min(len(seqs), max_check)
    if n_chk == 0:
        return {"core_seq": TSO_CORE_SEQ, "reads_checked": 0, "core_fraction": 0.0, "concatemer_2plus_fraction": 0.0}
    n_core = 0
    n_conc = 0
    rc_core = "GTACTCTGCGTTGATACCACT"
    for s in seqs[:n_chk]:
        su = s.upper()
        c = su.count(TSO_CORE_SEQ) + su.count(rc_core)
        if c >= 1:
            n_core += 1
        if c >= 2:
            n_conc += 1
    return {
        "core_seq": TSO_CORE_SEQ,
        "reads_checked": int(n_chk),
        "core_fraction": round(n_core / n_chk, 4),
        "concatemer_2plus_fraction": round(n_conc / n_chk, 4),
    }


def _find_oligo_dt_tail(seqs: Sequence[str], L: int, min_run: int = 12) -> int | None:
    """Return 5' start position of a >=min_run bp oligo-dT (poly-T or poly-A) primer tail in untrimmed reads."""
    if L < max(60, min_run + 4) or not seqs:
        return None
    sample = seqs[: min(len(seqs), 2000)]
    run_t = 0
    run_a = 0
    start_t = 0
    start_a = 0
    for pos in range(L):
        nt = na = nv = 0
        for s in sample:
            if len(s) > pos:
                b = s[pos].upper()
                if b == "T":
                    nt += 1; nv += 1
                elif b == "A":
                    na += 1; nv += 1
                elif b in ("C", "G"):
                    nv += 1
        if nv == 0:
            run_t = run_a = 0
            continue
        if nt / nv >= 0.85:
            if run_t == 0:
                start_t = pos
            run_t += 1
            if run_t >= min_run:
                return start_t
        else:
            run_t = 0
        if na / nv >= 0.85:
            if run_a == 0:
                start_a = pos
            run_a += 1
            if run_a >= min_run:
                return start_a
        else:
            run_a = 0
    return None


@dataclass
class ChemistrySpec:
    mode: str
    cb_stream: int | None = None
    cdna_stream: int | str | None = None
    cb_spans: list[tuple[int, int]] = field(default_factory=list)
    umi_span: tuple[int, int] | None = None
    cb_len: int = 0
    umi_len: int = 0
    anchor_seq: str = ""
    anchor_spec: str = ""
    anchor_relative: bool = False
    concatemer: int = 1
    strand: str = "auto"
    pilot_reads: int = 0
    map_rates: list[float] = field(default_factory=list)
    cdna_median_len: int = 0
    cdna_min_block_const_run: int = 0

    def __post_init__(self) -> None:
        # Reads are matched in the T alphabet, so anchors from a seqspec or saved layout must be too.
        self.anchor_seq = _canon_seq(self.anchor_seq)
        self.anchor_spec = _canon_seq(self.anchor_spec)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "cb_stream": self.cb_stream,
            "cdna_stream": self.cdna_stream,
            "cb_spans": [list(x) for x in self.cb_spans],
            "umi_span": list(self.umi_span) if self.umi_span else None,
            "cb_len": self.cb_len,
            "umi_len": self.umi_len,
            "anchor_seq": self.anchor_seq,
            "anchor_spec": self.anchor_spec,
            "anchor_relative": self.anchor_relative,
            "concatemer": self.concatemer,
            "strand": self.strand,
            "pilot_reads": self.pilot_reads,
            "map_rates": [round(x, 4) for x in self.map_rates],
        }

    @classmethod
    def from_probe_json(cls, source: str | Path | dict) -> "ChemistrySpec":
        """Build a locked ChemistrySpec directly from `vernier probe --json` output (for --layout-from)."""
        import json as _json
        if isinstance(source, (str, Path)):
            data = _json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            data = dict(source)
        lay = data.get("inferred_layout") if isinstance(data.get("inferred_layout"), dict) else data
        if not isinstance(lay, dict) or not lay.get("mode") or lay.get("mode") == "unresolved":
            raise ValueError(f"Probe JSON does not contain a resolved chemistry layout (status={data.get('status')!r})")
        cb_spans = [(int(a), int(b)) for a, b in (lay.get("cb_spans") or [])]
        u_raw = lay.get("umi_span")
        umi_span = (int(u_raw[0]), int(u_raw[1])) if u_raw is not None else None
        return cls(
            mode=str(lay["mode"]),
            cb_stream=(int(lay["cb_stream"]) if lay.get("cb_stream") is not None else None),
            cdna_stream=(lay.get("cdna_stream") if isinstance(lay.get("cdna_stream"), str) else (int(lay["cdna_stream"]) if lay.get("cdna_stream") is not None else 0)),
            cb_spans=cb_spans,
            umi_span=umi_span,
            cb_len=int(lay.get("cb_len", sum(b - a for a, b in cb_spans))),
            umi_len=int(lay.get("umi_len", (umi_span[1] - umi_span[0]) if umi_span else 0)),
            anchor_seq=str(lay.get("anchor_seq", "")),
            anchor_spec=str(lay.get("anchor_spec", "")),
            anchor_relative=bool(lay.get("anchor_relative", False)),
            concatemer=int(lay.get("concatemer", 1)),
            pilot_reads=int(data.get("reads_inspected", 0) or 0),
        )


def _canon_seq(line: str) -> str:
    """Canonical read alphabet shared with the native FASTQ reader: uppercase, RNA 'U' spelled 'T'."""
    return line.strip().upper().replace("U", "T")


def _open_fq(path: str | Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "r")


def _read_fq_sample(path: str | Path | Sequence[str | Path], max_reads: int = 15000) -> list[str]:
    paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
    if len(paths) > 8:
        step = len(paths) / 8.0
        paths = [paths[int(i * step)] for i in range(8)]
    per_file = max(250, (max_reads + len(paths) - 1) // max(1, len(paths)))
    seqs: list[str] = []
    for p in paths:
        got = 0
        with _open_fq(p) as f:
            while got < per_file and len(seqs) < max_reads:
                h = f.readline()
                if not h:
                    break
                s = _canon_seq(f.readline())
                f.readline()
                f.readline()
                if s:
                    seqs.append(s)
                    got += 1
    return seqs


def _is_clean_read(s: str) -> bool:
    return bool(s) and (s.count("N") * 5 <= len(s))


def _read_fq_paired_sample(
    p0: str | Path | Sequence[str | Path],
    p1: str | Path | Sequence[str | Path],
    max_reads: int = 15000,
) -> tuple[list[str], list[str], bool]:
    """Read up to max_reads clean paired pilot sequences across 1 or more paired FASTQ files,
    skipping Illumina edge-tile >20% N bursts."""
    list0 = [Path(p) for p in p0] if isinstance(p0, (list, tuple)) else [Path(p0)]
    list1 = [Path(p) for p in p1] if isinstance(p1, (list, tuple)) else [Path(p1)]
    n_pairs_files = min(len(list0), len(list1))
    idxs = list(range(n_pairs_files))
    if len(idxs) > 8:
        step = len(idxs) / 8.0
        idxs = [idxs[int(i * step)] for i in range(8)]
    per_file = max(250, (max_reads + len(idxs) - 1) // max(1, len(idxs)))

    clean0: list[str] = []
    clean1: list[str] = []
    raw0: list[str] = []
    raw1: list[str] = []
    scanned = 0
    for fi in idxs:
        f_clean = 0
        f_scanned = 0
        f_cap = max(200000 // max(1, len(idxs)), per_file * 5)
        with _open_fq(list0[fi]) as f0, _open_fq(list1[fi]) as f1:
            while f_clean < per_file and len(clean0) < max_reads and f_scanned < f_cap:
                h0 = f0.readline()
                h1 = f1.readline()
                if not h0 or not h1:
                    break
                s0 = _canon_seq(f0.readline())
                s1 = _canon_seq(f1.readline())
                f0.readline(); f0.readline()
                f1.readline(); f1.readline()
                if not s0 or not s1:
                    continue
                scanned += 1
                f_scanned += 1
                if len(raw0) < max_reads:
                    raw0.append(s0)
                    raw1.append(s1)
                if _is_clean_read(s0) and _is_clean_read(s1):
                    clean0.append(s0)
                    clean1.append(s1)
                    f_clean += 1
    if len(clean0) >= min(500, len(raw0)):
        return clean0, clean1, (len(clean0) < scanned)
    return raw0, raw1, False

def _pos_entropy_and_cov(seqs: Sequence[str], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((max_len, 4), dtype=np.float64)
    seq_tot = np.zeros(max_len, dtype=np.float64)
    if seqs and all(len(s) >= max_len for s in seqs):
        mat = np.frombuffer("".join(s[:max_len].upper() for s in seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), max_len)
        counts[:, 0] = np.sum(mat == 65, axis=0)
        counts[:, 1] = np.sum(mat == 67, axis=0)
        counts[:, 2] = np.sum(mat == 71, axis=0)
        counts[:, 3] = np.sum((mat == 84) | (mat == 85), axis=0)
        seq_tot[:] = float(len(seqs))
        # Ambiguous IUPAC bases ('N') carry maximum-entropy uniform prior (0.25 over A/C/G/T)
        n_ambig = np.maximum(0.0, seq_tot - counts.sum(axis=1))
        counts += 0.25 * n_ambig[:, None]
    else:
        bmap = {"A": 0, "a": 0, "C": 1, "c": 1, "G": 2, "g": 2, "T": 3, "t": 3, "U": 3, "u": 3}
        for s in seqs:
            L = min(len(s), max_len)
            for i in range(L):
                seq_tot[i] += 1.0
                v = bmap.get(s[i], -1)
                if v >= 0:
                    counts[i, v] += 1.0
                else:
                    counts[i, :] += 0.25
    cov = seq_tot / max(1.0, float(len(seqs)))
    p = np.divide(counts, np.maximum(seq_tot[:, None], 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.sum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    return H, cov


def _bio_max_constant_run_slice(seqs: Sequence[str], max_len: int, sample_n: int = 4000) -> int:
    """Longest contiguous run of position-locked low-entropy cycles (H < 0.8 bits) in one read slice."""
    L = min(max_len, 150)
    if L < 10 or len(seqs) < 20:
        return 0
    step = max(1, len(seqs) // sample_n)
    sample = seqs[::step][:sample_n]
    H, cov = _pos_entropy_and_cov(sample, L)
    best = cur = 0
    for i in range(L):
        if cov[i] >= 0.50 and H[i] < 0.80:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _bio_min_block_constant_run(seqs: Sequence[str], max_len: int, block_reads: int = 2000) -> int:
    """Minimum constant-base run across contiguous block_reads-sized windows of the biological pilot.
    A true fixed-architecture non-RNA oligo (ADT/HTO/CMO/CRISPR) carries its constant handle in EVERY window,
    whereas coordinate-sorted prefix-biased RNA has diverse high-entropy cDNA in windows past the prefix."""
    n = len(seqs)
    if n < 20 or max_len < 10:
        return 0
    if n < 2 * block_reads:
        return _bio_max_constant_run_slice(seqs, max_len)
    n_win = n // block_reads
    best = _bio_max_constant_run_slice(seqs[:block_reads], max_len, sample_n=block_reads)
    if best < 10:
        return best
    for k in range(1, n_win):
        cr = _bio_max_constant_run_slice(seqs[k * block_reads : (k + 1) * block_reads], max_len, sample_n=block_reads)
        if cr < best:
            best = cr
            if best < 10:
                return best
    rem = n - n_win * block_reads
    if rem >= 400:
        cr = _bio_max_constant_run_slice(seqs[-rem:], max_len, sample_n=rem)
        if cr < best:
            best = cr
    return best


def _cross_locus_agreement_combinatorial_lobo(
    st_cb: Sequence[str],
    st_cdna: Sequence[str],
    L: int,
    H: np.ndarray,
    vblocks: Sequence[tuple[int, int]],
) -> np.ndarray | None:
    """Leave-one-block-out cross-locus agreement across >= 2 variable blocks separated by constant linkers.
    Conditioning on all OTHER variable blocks resolves full multi-tier combinatorial cell barcodes
    (e.g., 4-tier PIP-seq 8+6+6+8 + 12-bp UMI, Parse, SPLiT-seq) without sub-barcode pool collisions."""
    if len(vblocks) < 2:
        return None
    ag_lobo = np.full(L, 0.25, dtype=np.float64)
    any_ok = False
    for bi, (a, b) in enumerate(vblocks):
        other_pos: list[int] = []
        for bj, (oa, ob) in enumerate(vblocks):
            if bj == bi:
                continue
            if ob - oa <= 10:
                other_pos.extend(range(oa, ob))
            elif oa > 0:
                other_pos.extend(range(oa, oa + 8))
            else:
                other_pos.extend(range(ob - 8, ob))
        if len(other_pos) < 8:
            continue
        bkt: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for x, y in zip(st_cb, st_cdna):
            if len(x) < L or len(y) < 28:
                continue
            key = "".join(x[p] for p in other_pos)
            if "N" in key:
                continue
            loc_s = y[-24:-4] if len(y) >= 28 else y[-20:]
            bkt[key].append((x, loc_s))
        same = np.zeros(b - a, dtype=np.float64)
        tot = np.zeros(b - a, dtype=np.float64)
        npairs = 0
        for items in bkt.values():
            if len(items) < 2:
                continue
            seen_loc: dict[str, str] = {}
            for x, loc in items:
                if loc not in seen_loc:
                    seen_loc[loc] = x
                    if len(seen_loc) >= 8:
                        break
            xs = list(seen_loc.values())
            for ii in range(len(xs)):
                for jj in range(ii + 1, len(xs)):
                    npairs += 1
                    xa, xb = xs[ii], xs[jj]
                    for k in range(b - a):
                        ca, cb_c = xa[a + k], xb[a + k]
                        if ca in "ACGT" and cb_c in "ACGT":
                            tot[k] += 1.0
                            if ca == cb_c:
                                same[k] += 1.0
                    if npairs >= 4000:
                        break
                if npairs >= 4000:
                    break
            if npairs >= 4000:
                break
        if npairs >= 20:
            any_ok = True
            for k in range(b - a):
                if tot[k] >= 20:
                    ag_lobo[a + k] = same[k] / tot[k]
    return ag_lobo if any_ok else None


def _trim_umi_span_pcr_dup(
    st_cb: Sequence[str],
    st_cdna: Sequence[str],
    cb_spans: Sequence[tuple[int, int]],
    u0: int,
    u1: int,
) -> tuple[int, int]:
    """Trim a candidate UMI span [u0, u1) from first principles using same-molecule PCR-duplicate
    agreement A_dup(t) (conditioned on same CB + same cDNA locus + same 4-bp UMI anchor adjacent to CB).

    A true UMI base is reproducible across PCR duplicates of the same molecule (A_dup ~ 0.95-1.00)
    yet independent across different molecules of the same cell (A_cell ~ 0.25). On untrimmed
    101-151 bp R1 reads sequenced on 2-color SBS platforms (e.g. NovaSeq), poly-T homopolymer
    de-phasing keeps positional entropy H(t) near 1.9 bits past the UMI end while collapsing
    PCR-duplicate reproducibility A_dup(t) to ~0.35-0.55 at the exact base where the UMI ends.
    """
    span_len = u1 - u0
    if span_len <= 6 or not cb_spans:
        return u0, u1
    cb_min, cb_max = cb_spans[0][0], cb_spans[-1][1]
    grow_right = (u0 >= cb_max) or (abs(u0 - cb_max) <= abs(u1 - cb_min))

    bkt: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for x, y in zip(st_cb, st_cdna):
        if len(x) < u1 or len(y) < 30:
            continue
        cb_s = "".join(x[a:b] for a, b in cb_spans)
        if "N" in cb_s:
            continue
        loc_s = y[8:28]
        if "N" in loc_s:
            continue
        u_seed = x[u0 : u0 + 4] if grow_right else x[u1 - 4 : u1]
        if "N" in u_seed:
            continue
        bkt[(cb_s, loc_s, u_seed)].append(x)

    same = np.zeros(span_len, dtype=np.float64)
    tot = np.zeros(span_len, dtype=np.float64)
    n_pairs = 0
    for xs in bkt.values():
        if len(xs) < 2:
            continue
        m = min(len(xs), 10)
        for i in range(m):
            for j in range(i + 1, m):
                a, b = xs[i], xs[j]
                n_pairs += 1
                for k in range(span_len):
                    ca, cb_c = a[u0 + k], b[u0 + k]
                    if ca in "ACGT" and cb_c in "ACGT":
                        tot[k] += 1.0
                        if ca == cb_c:
                            same[k] += 1.0
                if n_pairs >= 4000:
                    break
            if n_pairs >= 4000:
                break
        if n_pairs >= 4000:
            break

    if n_pairs < 20:
        return u0, u1
    a_dup = np.where(tot > 0, same / np.maximum(1.0, tot), np.nan)
    if grow_right:
        w0, w1 = 4, min(span_len, 8)
        obs_win = a_dup[w0:w1][tot[w0:w1] > 0]
        if obs_win.size == 0:
            return u0, u1
        hi = float(np.median(obs_win))
        if hi < 0.70:
            return u0, u1
        thr = max(0.55, 0.5 * (0.25 + hi))
        last_good = 4
        for k in range(4, span_len):
            if tot[k] <= 0:
                continue
            if a_dup[k] >= thr:
                last_good = k + 1
            else:
                break
        return u0, u0 + last_good
    w0, w1 = max(0, span_len - 8), span_len - 4
    obs_win = a_dup[w0:w1][tot[w0:w1] > 0]
    if obs_win.size == 0:
        return u0, u1
    hi = float(np.median(obs_win))
    if hi < 0.70:
        return u0, u1
    thr = max(0.55, 0.5 * (0.25 + hi))
    last_good = span_len - 4
    for k in range(span_len - 5, -1, -1):
        if tot[k] <= 0:
            continue
        if a_dup[k] >= thr:
            last_good = k
        else:
            break
    return u0 + last_good, u1


def _detect_conserved_motifs(seqs: Sequence[str], k: int = 10, min_frac: float = 0.20):
    n = min(len(seqs), 1500)
    if n == 0:
        return []
    kmer_reads: Counter[str] = Counter()
    kmer_positions: dict[str, list[int]] = defaultdict(list)
    for s in seqs[:n]:
        seen = set()
        for i in range(0, len(s) - k + 1):
            km = s[i : i + k]
            if "N" in km:
                continue
            if km not in seen:
                kmer_reads[km] += 1
                seen.add(km)
            kmer_positions[km].append(i)
    return [
        (km, c / n, float(np.median(kmer_positions[km])), float(np.std(kmer_positions[km])),
         len(kmer_positions[km]) / max(1, c))
        for km, c in kmer_reads.most_common(40)
        if c / n >= min_frac
    ]


def _is_diff_locus(c1: str, c2: str) -> bool:
    """True when c1 and c2 are genuinely different transcripts (immune to 1-3 bp PCR/sequencing errors)."""
    L = min(len(c1), len(c2), 60)
    if L < 20:
        return c1 != c2
    s2 = c2[:L]
    for off in (0, 15, 30):
        if off + 10 <= L and c1[off : off + 10] in s2:
            return False
    return True


def _cross_locus_agreement(
    cb_seqs: Sequence[str],
    cdna_seqs: Sequence[str],
    L: int,
    H: np.ndarray,
    anchor_win: int = 8,
    return_stats: bool = False,
):
    """Exact Cross-Locus Pairwise Agreement A^neq_W(t) = P(r_t == r'_t | r_W == r'_W, cDNA(r) != cDNA(r'), r_t,r'_t in ACGT).

    Missing bases ('N') are excluded from the conditional denominator rather than imputed as mismatches.
    Candidate conditioning windows W are ranked by exact squared Cohen's kappa (chance-corrected R^2)
    sum_{p not in W} (max(0, A_W(p) - p2(p)) / (1 - p2(p)))^2 against each position's marginal collision rate
    p2(p) = sum_b p_b(p)^2, followed by symmetric cross-fit unbiasing of W.
    """
    var_pos = [i for i in range(L) if H[i] >= 1.2]
    if len(var_pos) < anchor_win:
        res0 = np.full(L, 0.25)
        return (res0, 0) if return_stats else res0

    p2 = np.full(L, 0.25, dtype=np.float64)
    valid_rows = [s[:L] for s in cb_seqs if len(s) >= L]
    full_mat = None
    if len(valid_rows) == len(cb_seqs) and cb_seqs:
        full_mat = np.frombuffer("".join(valid_rows).encode("ascii"), dtype=np.uint8).reshape(len(cb_seqs), L)
        c_a = (full_mat == 65).sum(axis=0).astype(np.float64)
        c_c = (full_mat == 67).sum(axis=0).astype(np.float64)
        c_g = (full_mat == 71).sum(axis=0).astype(np.float64)
        c_t = (full_mat == 84).sum(axis=0).astype(np.float64)
        tot_b = c_a + c_c + c_g + c_t
        mask_b = tot_b > 0
        p2[mask_b] = (c_a[mask_b] ** 2 + c_c[mask_b] ** 2 + c_g[mask_b] ** 2 + c_t[mask_b] ** 2) / (tot_b[mask_b] ** 2)
    else:
        for t in range(L):
            cnt = [0, 0, 0, 0]
            for s in cb_seqs:
                if len(s) > t:
                    b = s[t]
                    if b == "A": cnt[0] += 1
                    elif b == "C": cnt[1] += 1
                    elif b == "G": cnt[2] += 1
                    elif b == "T": cnt[3] += 1
            tot_t = sum(cnt)
            if tot_t > 0:
                p2[t] = sum((c / tot_t) ** 2 for c in cnt)

    def _pair_agree_and_counts(pairs_list: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        if full_mat is not None:
            idx1 = np.fromiter((a for a, _ in pairs_list), dtype=np.int64, count=len(pairs_list))
            idx2 = np.fromiter((b for _, b in pairs_list), dtype=np.int64, count=len(pairs_list))
            a1, a2 = full_mat[idx1], full_mat[idx2]
            valid = ((a1 == 65) | (a1 == 67) | (a1 == 71) | (a1 == 84)) & ((a2 == 65) | (a2 == 67) | (a2 == 71) | (a2 == 84))
            vc = valid.sum(axis=0).astype(np.float64)
            ag = np.where(vc > 0.0, (valid & (a1 == a2)).sum(axis=0).astype(np.float64) / np.maximum(1.0, vc), p2)
            return ag, vc
        same_c = np.zeros(L, dtype=np.float64)
        vc = np.zeros(L, dtype=np.float64)
        for i1, i2 in pairs_list:
            s1, s2 = cb_seqs[i1], cb_seqs[i2]
            for p in range(L):
                c1, c2 = s1[p], s2[p]
                if c1 in "ACGT" and c2 in "ACGT":
                    vc[p] += 1.0
                    if c1 == c2:
                        same_c[p] += 1.0
        ag = np.where(vc > 0.0, same_c / np.maximum(1.0, vc), p2)
        return ag, vc

    n_rows = min(len(cb_seqs), len(cdna_seqs))
    row_has_n = (full_mat[:n_rows] == 78).any(axis=1) if full_mat is not None else None

    def _groups_sharing(cond_pos: list[int]):
        """Reads with the same bases at cond_pos (none of them N), two or more at a time, by first appearance."""
        if full_mat is None:
            bk: dict[str, list[int]] = defaultdict(list)
            for idx in range(n_rows):
                s = cb_seqs[idx]
                if len(s) >= L:
                    wk = "".join(s[p] for p in cond_pos)
                    if "N" not in wk:
                        bk[wk].append(idx)
            yield from (items for items in bk.values() if len(items) >= 2)
            return
        sub = full_mat[:n_rows, cond_pos]
        rows = np.flatnonzero(~(sub == 78).any(axis=1))
        if rows.size < 2:
            return
        width = (len(cond_pos) + 7) // 8
        padded = np.zeros((rows.size, 8 * width), dtype=np.uint8)
        padded[:, : len(cond_pos)] = sub[rows]
        keys = padded.view(np.uint64)
        order = np.lexsort(keys.T)  # stable: rows stay in read order within a group
        ks = keys[order]
        starts = np.flatnonzero(np.r_[True, (ks[1:] != ks[:-1]).any(axis=1)])
        ends = np.r_[starts[1:], rows.size]
        shared = ends - starts >= 2
        starts, ends = starts[shared], ends[shared]
        for g in np.argsort(order[starts], kind="stable"):
            yield rows[order[starts[g] : ends[g]]].tolist()

    def _agree_given(cond_pos: list[int]) -> tuple[np.ndarray, np.ndarray, int] | None:
        prs = []
        for items in _groups_sharing(cond_pos):
            if row_has_n is not None:
                pool = [i for i in items if not row_has_n[i]]
            else:
                pool = [i for i in items if "N" not in cb_seqs[i][:L]]
            if len(pool) < 2:
                pool = items
            chosen = [pool[0]]
            for idx in pool[1:]:
                c = cdna_seqs[idx]
                if all(_is_diff_locus(c, cdna_seqs[c0]) for c0 in chosen):
                    chosen.append(idx)
                    if len(chosen) >= 6:
                        break
            for a in range(len(chosen)):
                for b in range(a + 1, len(chosen)):
                    prs.append((chosen[a], chosen[b]))
                    if len(prs) >= 4000:
                        break
                if len(prs) >= 4000:
                    break
            if len(prs) >= 4000:
                break
        if len(prs) < 20:
            return None
        ag2, vc2 = _pair_agree_and_counts(prs)
        return ag2, vc2, len(prs)

    cand_windows: set[tuple[int, ...]] = set()
    for i in range(0, L - anchor_win + 1, 2):
        if np.all(H[i : i + anchor_win] >= 1.2):
            cand_windows.add(tuple(range(i, i + anchor_win)))
    # Include 2-strided windows spanning 2*anchor_win bases so split-synthesized half-barcodes
    # (e.g. 8+8 bp with constrained dinucleotide junctions) constrain both halves simultaneously.
    for i in range(0, L - 2 * anchor_win + 2, 2):
        w_str = tuple(range(i, i + 2 * anchor_win, 2))
        if all(H[p] >= 1.2 for p in w_str):
            cand_windows.add(w_str)
    i = 0
    while i < L:
        if H[i] >= 1.2:
            j = i
            while j < L and H[j] >= 1.2:
                j += 1
            if j - i >= anchor_win:
                cand_windows.add(tuple(range(i, i + anchor_win)))
                cand_windows.add(tuple(range(j - anchor_win, j)))
            if j - i >= 2 * anchor_win:
                cand_windows.add(tuple(range(i, i + 2 * anchor_win, 2)))
                cand_windows.add(tuple(range(j - 2 * anchor_win + 1, j, 2)))
            i = j
        else:
            i += 1

    best_profiles = []
    for win_t in sorted(cand_windows):
        w1_list = list(win_t)
        res_s = _agree_given(w1_list)
        if res_s is None or res_s[2] < 25:
            continue
        agree, vc, np_s = res_s
        w1_s = set(w1_list)
        outside = [p for p in var_pos if p not in w1_s]
        kappa2 = float(sum(
            (max(0.0, agree[p] - p2[p]) / max(0.05, 1.0 - p2[p])) ** 2
            for p in outside
            if vc[p] > 0.0
        ))
        best_profiles.append((kappa2, np_s, w1_list, agree, vc))

    if not best_profiles:
        res0 = np.full(L, 0.25)
        return (res0, 0) if return_stats else res0
    def _cross_fit_profile(
        w1_pos: list[int], seed_agree: np.ndarray, seed_vc: np.ndarray, seed_npairs: int
    ) -> tuple[np.ndarray, int]:
        # Cross-fit seed W1 via disjoint W2 and interleaved even/odd halves so every position is
        # evaluated strictly out-of-sample (zero self-conditioned 1.000 leakage and zero 8-mer sub-block bias).
        w1_set = set(w1_pos)
        out_sig = []
        for p in var_pos:
            if p not in w1_set and seed_vc[p] >= 20.0:
                se = float(np.sqrt(max(1e-6, p2[p] * (1.0 - p2[p])) / seed_vc[p]))
                if (seed_agree[p] - p2[p]) / se > 4.0:
                    out_sig.append(p)

        out_agree = seed_agree.copy()
        out_npairs = seed_npairs
        if len(out_sig) >= anchor_win:
            w2_pos = sorted(sorted(out_sig, key=lambda p: (seed_agree[p], -p), reverse=True)[:anchor_win])
            res2 = _agree_given(w2_pos)
            if res2 is not None:
                ag2, vc2, np2 = res2
                w2_set = set(w2_pos)
                sig2 = []
                for p in var_pos:
                    if p in w2_set:
                        sig2.append(p)
                    elif vc2[p] >= 20.0:
                        se2 = float(np.sqrt(max(1e-6, p2[p] * (1.0 - p2[p])) / vc2[p]))
                        if (ag2[p] - p2[p]) / se2 > 4.0:
                            sig2.append(p)
                top_sig = (
                    sorted(sorted(sig2, key=lambda p: (ag2[p], -p), reverse=True)[: 2 * anchor_win])
                    if len(sig2) >= 2 * anchor_win
                    else sorted(w1_pos + w2_pos)
                )
                # Prefer 4-fold out-of-sample cross-fit (conditioning on 3/4 of top_sig, e.g. 12 of 16 bp)
                # to eliminate cross-cell 8-mer collisions in high-cell-count libraries; fall back to 2-fold.
                if len(top_sig) >= 2 * anchor_win:
                    fold_res = []
                    for fi in range(4):
                        cond_f = [p for idx_p, p in enumerate(top_sig) if idx_p % 4 != fi]
                        rf = _agree_given(cond_f)
                        if rf is None:
                            fold_res = []
                            break
                        fold_res.append(rf)
                    if len(fold_res) == 4:
                        out_ag = sum(rf[0] for rf in fold_res) / len(fold_res)
                        for fi in range(4):
                            for p in top_sig[fi::4]:
                                out_ag[p] = fold_res[fi][0][p]
                        return out_ag, int(max(rf[2] for rf in fold_res))
                s_even = top_sig[0::2]
                s_odd = top_sig[1::2]
                res_e = _agree_given(s_even)
                res_o = _agree_given(s_odd)
                if res_e is not None and res_o is not None:
                    ag_e, _, npe = res_e
                    ag_o, _, npo = res_o
                    out_ag = 0.5 * (ag_e + ag_o)
                    for p in s_even:
                        out_ag[p] = ag_o[p]
                    for p in s_odd:
                        out_ag[p] = ag_e[p]
                    return out_ag, int(max(npe, npo))
                out_agree = ag2.copy()
                for p in w2_pos:
                    out_agree[p] = p2[p]
                out_npairs = np2
            else:
                for p in w1_pos:
                    out_agree[p] = p2[p]
        elif len(out_sig) >= 4:
            mid = len(w1_pos) // 2
            left_h, right_h = w1_pos[:mid], w1_pos[mid:]
            res_l = _agree_given(out_sig + right_h) if (len(out_sig) + len(right_h)) >= 6 else None
            res_r = _agree_given(out_sig + left_h) if (len(out_sig) + len(left_h)) >= 6 else None
            if res_l is not None:
                for p in left_h:
                    out_agree[p] = res_l[0][p]
            else:
                for p in left_h:
                    out_agree[p] = p2[p]
            if res_r is not None:
                for p in right_h:
                    out_agree[p] = res_r[0][p]
            else:
                for p in right_h:
                    out_agree[p] = p2[p]
        else:
            for p in w1_pos:
                out_agree[p] = p2[p]
        return out_agree, int(out_npairs)

    best_profiles.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # Evaluate each disjoint coupled cluster after unbiased cross-fitting (e.g., an untrimmed 10x 5' read
    # contains two disjoint coupled clusters: the true 16-bp cell barcode AND 5'-TSS cDNA read-through;
    # comparing unbiased top-(2*anchor_win) kappa^2 selects the sharper true cell-barcode cluster at every
    # read length without any length cutoff or primer heuristic).
    covered: set[int] = set()
    win_key: tuple[int, int, float, int] | None = None
    win_agree = None
    win_npairs = 0
    for _, np_s, w1_list, ag_s, vc_s in best_profiles:
        if all(p in covered for p in w1_list):
            continue
        cf_ag, cf_np = _cross_fit_profile(w1_list, ag_s, vc_s, np_s)
        var_ag = cf_ag[var_pos]
        hi_vals = var_ag[var_ag > 0.42]
        top_c = float(np.median(hi_vals)) if hi_vals.size > 0 else 0.25
        thr_c = max(0.42, 0.5 * (0.25 + top_c)) if (var_ag.size > 0 and float(np.max(var_ag)) > 0.50) else 0.50
        hi_mask = np.zeros(L, dtype=bool)
        hi_pos_c = []
        for p in var_pos:
            if cf_ag[p] > thr_c:
                hi_mask[p] = True
                hi_pos_c.append(p)
        cb_runs: list[tuple[int, int]] = []
        p_idx = 0
        while p_idx < L:
            if hi_mask[p_idx]:
                q_idx = p_idx
                while q_idx < L and hi_mask[q_idx]:
                    q_idx += 1
                if q_idx - p_idx >= 6:
                    cb_runs.append((p_idx, q_idx))
                p_idx = q_idx
            else:
                p_idx += 1
        cb_tot = sum(b - a for a, b in cb_runs)
        is_bounded = 0 < cb_tot <= 36
        if is_bounded:
            covered.update(hi_pos_c)
        else:
            covered.update(w1_list)
            for a_r, b_r in cb_runs:
                if (b_r - a_r) > 36:
                    covered.update(range(a_r, b_r))
        has_adj_umi = False
        if cb_runs:
            c_min, c_max = cb_runs[0][0], cb_runs[-1][1]
            if c_max + 4 <= L and all(H[k] >= 1.2 and not hi_mask[k] for k in range(c_max, c_max + 4)):
                has_adj_umi = True
            if c_min >= 4 and all(H[k] >= 1.2 and not hi_mask[k] for k in range(c_min - 4, c_min)):
                has_adj_umi = True
        k2_cf = sorted(
            ((max(0.0, cf_ag[p] - p2[p]) / (1.0 - p2[p])) ** 2 for p in var_pos if p2[p] < 1.0),
            reverse=True,
        )
        sc_cf = float(sum(k2_cf[: 2 * anchor_win]))
        cand_key = (int(is_bounded and has_adj_umi), int(is_bounded), sc_cf, cf_np)
        if win_agree is None or win_key is None or cand_key > win_key:
            win_key = cand_key
            win_agree = cf_ag
            win_npairs = cf_np
    assert win_agree is not None
    return (win_agree, int(win_npairs)) if return_stats else win_agree

def _detect_5p_umi_tag(seqs: Sequence[str]) -> tuple[str, int, str] | None:
    """Blindly detect a dual-read-class 5' UMI-tag architecture (e.g. Smart-seq3 / Smart-seq3xpress):
    a conserved >=8-bp 5'-anchored tag at pos 0 present on >=2% of reads (no upper cap),
    immediately followed by a high-entropy UMI (4-16 bp, H >= 1.4), a conserved spacer (2-8 bp, H < 0.8),
    and variable cDNA (mean H >= 1.3 across the next 10 bp). Returns (tag, umi_len, spacer) or None.
    """
    n_s = min(4000, len(seqs))
    sample = [s for s in (seqs[(i * len(seqs)) // n_s] for i in range(n_s)) if len(s) >= 40] if n_s > 0 else []
    if len(sample) < 100:
        return None
    k8_cnt = Counter(s[:8] for s in sample if "N" not in s[:8] and len(set(s[:8])) >= 3)
    if not k8_cnt:
        return None
    top_k8, n_hits = k8_cnt.most_common(1)[0]
    frac = n_hits / len(sample)
    if frac < 0.02 or n_hits < 20:
        return None
    tagged = [s for s in sample if s.startswith(top_k8)]
    L_chk = min(48, int(np.median([len(s) for s in tagged])))
    if L_chk < 26:
        return None
    H_t, _ = _pos_entropy_and_cov(tagged, L_chk)
    # 1. Extend conserved 5' tag rightward from pos 8 while H < 0.6
    tag_len = 8
    while tag_len < L_chk - 16 and H_t[tag_len] < 0.6:
        tag_len += 1
    tag = "".join(Counter(s[p] for s in tagged if len(s) > p and s[p] in "ACGT").most_common(1)[0][0] for p in range(tag_len))
    if len(set(tag)) < 3:
        return None
    # 2. High-entropy UMI span immediately following tag
    u0 = tag_len
    u1 = u0
    while u1 < L_chk - 12 and H_t[u1] >= 1.4:
        u1 += 1
    umi_len = u1 - u0
    if not (4 <= umi_len <= 16):
        return None
    # 3. Conserved spacer immediately following UMI (e.g. GGG on Smart-seq3 / Smart-seq3xpress)
    sp0 = u1
    sp1 = sp0
    while sp1 < L_chk - 10 and H_t[sp1] < 0.8:
        sp1 += 1
    sp_len = sp1 - sp0
    if not (2 <= sp_len <= 8):
        return None
    spacer = "".join(Counter(s[p] for s in tagged if len(s) > p and s[p] in "ACGT").most_common(1)[0][0] for p in range(sp0, sp1))
    # 4. Variable cDNA immediately following spacer
    if sp1 + 10 > L_chk or float(np.mean(H_t[sp1 : sp1 + 10])) < 1.3:
        return None
    return tag, umi_len, spacer



def _make_native_const_run_cb(paths: Sequence[Path | list[Path]]):
    """Build a fast C++20 160k-read 2,000-read-windowed constant-run callback for FASTQ or .sra inputs."""
    import stat as _stat
    for item in paths:
        for p in (item if isinstance(item, list) else [item]):
            try:
                if str(p) == "-" or not (Path(p).exists() and _stat.S_ISREG(Path(p).stat().st_mode)):
                    return None
            except OSError:
                return None
    from ._native_bridge import is_sra_path, min_window_const_run_native

    _cache: dict[int, int] = {}

    def _cb(stream_idx: int) -> int:
        if stream_idx in _cache:
            return _cache[stream_idx]
        if len(paths) == 1:
            p0 = paths[0]
            plist = p0 if isinstance(p0, list) else [p0]
            if len(plist) == 1 and is_sra_path(plist[0]):
                res = min_window_const_run_native([plist[0]], sra_stream_idx=stream_idx, max_reads=160000, block_reads=2000)
                val = res if res >= 0 else 999
                _cache[stream_idx] = val
                return val
            res = min_window_const_run_native(plist, sra_stream_idx=0, max_reads=160000, block_reads=2000)
            val = res if res >= 0 else 999
            _cache[stream_idx] = val
            return val
        if 0 <= stream_idx < len(paths):
            ps = paths[stream_idx]
            plist = ps if isinstance(ps, list) else [ps]
            res = min_window_const_run_native(plist, sra_stream_idx=0, max_reads=160000, block_reads=2000)
            val = res if res >= 0 else 999
            _cache[stream_idx] = val
            return val
        return 999

    return _cb

def infer_chemistry(
    fastq_paths: Sequence[str | Path],
    native_index=None,
    max_pilot_reads: int = 10000,
) -> ChemistrySpec:
    """Auto-detect single-cell sequencing chemistry directly from raw FASTQ reads with zero flags.

    Parameters
    ----------
    fastq_paths : list of 1 or 2 FASTQ paths (single-end/long-read or paired R1/R2; gzip supported).
    native_index : optional NativeIndex for fast open-syncmer genomic mappability scoring.
    """
    if (
        isinstance(fastq_paths, (list, tuple))
        and len(fastq_paths) == 2
        and isinstance(fastq_paths[0], (list, tuple))
    ):
        paths: list[Path | list[Path]] = [[Path(p) for p in fastq_paths[0]], [Path(p) for p in fastq_paths[1]]]
        is_multi_file = len(paths[0]) > 1
    elif (
        isinstance(fastq_paths, (list, tuple))
        and len(fastq_paths) == 1
        and isinstance(fastq_paths[0], (list, tuple))
    ):
        paths = [[Path(p) for p in fastq_paths[0]]]
        is_multi_file = len(paths[0]) > 1
    else:
        paths = [Path(p) for p in fastq_paths]
        is_multi_file = False
    if not (1 <= len(paths) <= 2):
        raise ValueError(f"Expected 1 or 2 FASTQ streams, got {len(paths)}")

    skipped_n_head = False
    if len(paths) == 2:
        s0_p, s1_p, skipped_n_head = _read_fq_paired_sample(paths[0], paths[1], max_pilot_reads)
        streams = [s0_p, s1_p]
        grow_cb = lambda gn: _read_fq_paired_sample(paths[0], paths[1], gn)[:2]
    else:
        streams = [_read_fq_sample(paths[0], max_pilot_reads)]
        grow_cb = None
    first_paths = [p[0] if isinstance(p, list) else p for p in paths]
    return infer_chemistry_from_streams(
        streams,
        native_index=native_index,
        max_pilot_reads=max_pilot_reads,
        first_paths=first_paths,
        skipped_n_head=skipped_n_head,
        is_multi_file=is_multi_file,
        grow_paired_cb=grow_cb,
        cdna_const_run_cb=_make_native_const_run_cb(paths),
    )


def infer_chemistry_from_streams(
    streams: list[list[str]],
    native_index=None,
    max_pilot_reads: int = 10000,
    *,
    first_paths: Sequence[Path] | None = None,
    skipped_n_head: bool = False,
    is_multi_file: bool = False,
    grow_paired_cb=None,
    cdna_const_run_cb=None,
) -> ChemistrySpec:
    """Auto-detect single-cell chemistry directly from pre-loaded pilot read streams (zero file re-open)."""
    if not (1 <= len(streams) <= 2):
        raise ValueError(f"Expected 1 or 2 FASTQ streams, got {len(streams)}")
    med_lens = [int(np.median([len(s) for s in st])) if st else 0 for st in streams]

    # Measure genomic mappability via NativeIndex if supplied, else length+sequence diversity heuristic
    if native_index is not None:
        if (skipped_n_head or is_multi_file) and streams:
            import tempfile
            map_rates = []
            with tempfile.TemporaryDirectory() as _td:
                for si, st in enumerate(streams):
                    tp = Path(_td) / f"probe_{si}.fq"
                    tp.write_text("".join(f"@p{k}\n{seq}\n+\n{'I'*len(seq)}\n" for k, seq in enumerate(st[:400])))
                    map_rates.append(native_index.probe_mappability(tp, 400))
        elif first_paths is not None:
            map_rates = [native_index.probe_mappability(p, 400) for p in first_paths]
        else:
            import tempfile
            map_rates = []
            with tempfile.TemporaryDirectory() as _td:
                for si, st in enumerate(streams):
                    tp = Path(_td) / f"probe_{si}.fq"
                    tp.write_text("".join(f"@p{k}\n{seq}\n+\n{'I'*len(seq)}\n" for k, seq in enumerate(st[:400])))
                    map_rates.append(native_index.probe_mappability(tp, 400))
        stream_scores = list(map_rates)
    else:
        map_rates = []
        stream_scores = []
        for st, ml in zip(streams, med_lens):
            if ml >= 45:
                uniq_16 = len({s[5:21] for s in st[:1000] if len(s) >= 21}) / max(1, min(len(st), 1000))
                stream_scores.append(uniq_16)
            else:
                stream_scores.append(0.0)

    # -------------------------------------------------------------------------
    # CASE 1: Single-file long-read scRNA-seq (ONT / PacBio Kinnex concatemers)
    # -------------------------------------------------------------------------
    if len(streams) == 1:
        st = streams[0]
        if med_lens[0] < 200:
            ss3 = _detect_5p_umi_tag(st)
            if ss3 is not None:
                tag_s, u_len, sp_s = ss3
                return ChemistrySpec(
                    mode="smartseq3_umi", cb_stream=None, cdna_stream=0,
                    cb_spans=[], umi_span=(len(tag_s), len(tag_s) + u_len),
                    cb_len=0, umi_len=u_len, anchor_seq=f"{tag_s}|{sp_s}",
                    pilot_reads=len(st), map_rates=map_rates,
                )
            return ChemistrySpec(mode="single_end_no_cb", cdna_stream=0, pilot_reads=len(st), map_rates=map_rates)
        rc_tbl = str.maketrans("ACGTUNacgtun", "TGCAANtgcaan")
        # Scan both orientations so 50/50 mixed-orientation ONT/PacBio adapters always clear min_frac!
        st_both = list(st[:1000]) + [s.translate(rc_tbl)[::-1] for s in st[:1000]]
        motifs = _detect_conserved_motifs(st_both, k=10, min_frac=0.18)
        non_poly = [m for m in motifs if len(set(m[0])) >= 3]
        if not non_poly:
            return ChemistrySpec(
                mode="long_read_no_cb", cdna_stream=0, concatemer=1,
                pilot_reads=len(st), map_rates=map_rates,
            )

        # Pick the conserved motif with the highest yield of poly-T-bracketed technical segments (12..55 bp before poly-T)!
        def _extract_for_anchor(cand_anc: str, sample_reads):
            segs, cdnas = [], []
            n_anc_hits = 0
            term_found = [""]
            for s_orig in sample_reads:
                for s in (s_orig, s_orig.translate(rc_tbl)[::-1]):
                    pos = 0
                    found_in_ori = False
                    anc_in_ori = False
                    while True:
                        idx = s.find(cand_anc, pos)
                        if idx < 0 and len(cand_anc) >= 10:
                            idx = s.find(cand_anc[1:9], pos)
                            if idx >= 0:
                                idx -= 1
                        if idx < 0:
                            break
                        anc_in_ori = True
                        start = idx + len(cand_anc)
                        if start + 80 <= len(s):
                            n_anc_hits += 1
                            sub = s[start : start + 70]
                            pt = sub.find("TTTTTT")
                            t_skip = 12
                            t_kind = ""
                            if pt < 0:
                                for tso_cand in ("TTTCTTATATGGG", "AAGCAGTGGTATCAACGCAGAGT", "GTATCAACGCAGAGT"):
                                    tp = sub.find(tso_cand[:10])
                                    if tp >= 12:
                                        pt = tp
                                        t_skip = len(tso_cand)
                                        t_kind = tso_cand
                                        break
                            if pt < 0:
                                for j in range(10, len(sub) - 6):
                                    if sub[j : j + 6].count("T") >= 5:
                                        pt = j
                                        break
                            if pt >= 12:
                                eff_skip = t_skip
                                if not t_kind:
                                    j_t = start + pt
                                    while j_t < len(s) and s[j_t] == "T":
                                        j_t += 1
                                    eff_skip = max(6, j_t - (start + pt))
                                segs.append(sub[:pt])
                                cdnas.append(s[start + pt + eff_skip : start + pt + eff_skip + 64])
                                if t_kind and not term_found[0]:
                                    term_found[0] = t_kind
                                found_in_ori = True
                        pos = idx + len(cand_anc) + 120
                    if found_in_ori or anc_in_ori:
                        break
            return segs, cdnas, n_anc_hits, term_found[0]

        best_anc = non_poly[0][0]
        best_mult = max(1, round(non_poly[0][4])) if non_poly[0][4] >= 1.8 else 1
        best_yield = -1
        for m in non_poly:
            s_try, _, _, _ = _extract_for_anchor(m[0], st[:300])
            if len(s_try) > best_yield:
                best_yield = len(s_try)
                best_anc = m[0]
                best_mult = max(1, round(m[4])) if m[4] >= 1.8 else 1
        anchor = best_anc
        concat_mult = best_mult
        raw_segs, cdna_segs, n_anc_hits, lr_term = _extract_for_anchor(anchor, st)

        # Genuine barcoded long-read cassettes (10x ONT / Kinnex) pair the adapter with a poly-T spacer
        # in a large fraction of anchor-bearing reads AND show tightly concentrated cassette lengths (low IQR),
        # whereas unbarcoded Smart-seq2 TSO reads only hit random poly-T runs scattered across AT-rich cDNA.
        seg_lens = [len(x) for x in raw_segs]
        polyt_frac = len(raw_segs) / max(1, n_anc_hits)
        seg_iqr = float(np.percentile(seg_lens, 75) - np.percentile(seg_lens, 25)) if len(seg_lens) >= 40 else 999.0
        if len(raw_segs) < 40 or polyt_frac < 0.35 or seg_iqr > 6.0:
            return ChemistrySpec(
                mode="long_read_no_cb", cdna_stream=0, anchor_seq="",
                concatemer=1, pilot_reads=len(st), map_rates=map_rates,
            )
        L_raw = int(np.median(seg_lens))
        clean = [(x, c) for x, c in zip(raw_segs, cdna_segs) if len(x) == L_raw]
        if len(clean) < 60:
            clean = [(x[:L_raw], c) for x, c in zip(raw_segs, cdna_segs) if len(x) >= L_raw]
        c_seqs = [x for x, _ in clean]
        c_cdnas = [c for _, c in clean]
        H, _ = _pos_entropy_and_cov(c_seqs, L_raw)
        var_idx = [i for i in range(L_raw) if H[i] >= 1.35]
        if not var_idx:
            return ChemistrySpec(mode="long_read_no_cb", cdna_stream=0, anchor_seq="", concatemer=1, pilot_reads=len(st), map_rates=map_rates)
        v0, v1 = var_idx[0], var_idx[-1] + 1
        trimmed = [x[v0:v1] for x in c_seqs]
        Lt = v1 - v0
        Ht = H[v0:v1]
        agree = _cross_locus_agreement(trimmed, c_cdnas, Lt, Ht, anchor_win=8)
        thr_cb = 0.5 * (0.25 + float(np.percentile(agree[Ht >= 1.35], 90)))
        is_cb = (Ht >= 1.35) & (agree > max(0.45, thr_cb))
        cb_len = int(np.sum(is_cb))
        umi_len = int(np.sum((Ht >= 1.35) & (~is_cb)))
        # Extend anchor across any constant prefix [0:v0] so extraction starts right at CB!
        full_anchor = anchor
        if v0 > 0:
            pref_cons = "".join(Counter(x[p] for x in c_seqs).most_common(1)[0][0] for p in range(v0))
            full_anchor = anchor + pref_cons
        if cb_len <= 0:
            raise UnresolvedChemistryError(
                "VERNIER detected a barcoded long-read cassette but could not resolve a cell barcode span "
                "(cb_len=0). Provide a declarative --seqspec YAML file or an explicit ChemistrySpec.",
                status="unresolved_chemistry",
                exit_code=3,
            )
        return ChemistrySpec(
            mode="long_read_concatemer" if concat_mult >= 2 else "long_read_single",
            cb_stream=0, cdna_stream=0, cb_len=cb_len, umi_len=umi_len,
            anchor_seq=(f"{full_anchor}|{lr_term}" if lr_term else full_anchor), anchor_relative=True, concatemer=concat_mult,
            pilot_reads=len(st), map_rates=map_rates,
        )

    # -------------------------------------------------------------------------
    # CASE 2: Paired-end reads (10x v2/v3/5', untrimmed 150x150 R1, Drop-seq, Parse, inDrop, Smart-seq2, swapped SRA!)
    # -------------------------------------------------------------------------
    def _has_5p_droplet_boundary(cand_s: int) -> bool:
        Lc = min(med_lens[cand_s], 48)
        st_a = streams[cand_s]
        st_b = streams[1 - cand_s]
        if Lc < 16 or not st_a:
            return False
        # Leave-top-1-prefix-out structural invariance (zero new thresholds):
        # a single conserved 5' Smart-seq3 tag disappears when the single most common 8-bp 5' prefix
        # is removed, whereas a genuine multi-cell droplet barcode retains its 5' CB + separator/UMI drop.
        k_p5 = max(1, min(Lc, int(math.ceil(math.log(max(4, len(st_a)), 4)))))
        p5_counts = Counter(s[:k_p5] for s in st_a if len(s) >= k_p5 and "N" not in s[:k_p5])
        if p5_counts:
            top_p5 = p5_counts.most_common(1)[0][0]
            rem_a, rem_b = [], []
            for a, b in zip(st_a, st_b):
                if len(a) < k_p5 or sum(x != y for x, y in zip(a[:k_p5], top_p5)) > 1:
                    rem_a.append(a)
                    rem_b.append(b)
            if len(rem_a) < 40:
                return False
        else:
            rem_a, rem_b = st_a, st_b
        Hc, _ = _pos_entropy_and_cov(rem_a, Lc)
        ag_c, np_c = _cross_locus_agreement(rem_a, rem_b, Lc, Hc, anchor_win=8, return_stats=True)
        n_cb_pos = int(np.sum((Hc >= 1.2) & (ag_c > 0.55)))
        if np_c < 25 or not (10 <= n_cb_pos <= 26):
            return False
        cb_prefix = max(8, min(Lc - 1, n_cb_pos))
        cb_ag_5p = float(np.mean(ag_c[:min(cb_prefix, 12)]))
        if cb_ag_5p <= 0.60:
            return False
        has_const_sep = bool(np.any(Hc[cb_prefix:Lc] < 1.1))
        umi_hi = min(Lc, cb_prefix + 8)
        has_umi_drop = (
            (umi_hi > cb_prefix)
            and float(np.mean(Hc[:min(cb_prefix, 12)])) >= 1.2
            and float(np.mean(ag_c[cb_prefix:umi_hi])) < 0.5 * (0.25 + cb_ag_5p)
        )
        return has_const_sep or has_umi_drop

    comb_cands: list[int] = []
    if stream_scores[0] > 0.40 and stream_scores[1] > 0.40:
        # Both mates map / have high diversity — check for an untrimmed 5'-anchored multi-cell droplet R1
        # (verified via leave-top-1-prefix-out invariance), then Smart-seq3 5'-UMI tag, then internal
        # split-pool linkers flanked by variable barcode blocks, else paired_no_cb.
        found_cb_stream = None
        for cand_s in (0, 1):
            if _has_5p_droplet_boundary(cand_s):
                found_cb_stream = cand_s
                break
        if found_cb_stream is None:
            for tag_s_idx in (0, 1):
                ss3 = _detect_5p_umi_tag(streams[tag_s_idx])
                if ss3 is not None:
                    tag_s, u_len, sp_s = ss3
                    return ChemistrySpec(
                        mode="smartseq3_umi", cb_stream=None, cdna_stream=tag_s_idx,
                        cb_spans=[], umi_span=(len(tag_s), len(tag_s) + u_len),
                        cb_len=0, umi_len=u_len, anchor_seq=f"{tag_s}|{sp_s}",
                        pilot_reads=len(streams[0]), map_rates=map_rates,
                    )
            for cand_s in (0, 1):
                Lf = min(med_lens[cand_s], 90)
                dt_cut = _find_oligo_dt_tail(streams[cand_s], Lf)
                if dt_cut is not None:
                    Lf = dt_cut
                if Lf >= 36 and streams[cand_s]:
                    Hf, _ = _pos_entropy_and_cov(streams[cand_s], Lf)
                    low_pos = [p for p in range(8, Lf) if Hf[p] < 0.80]
                    var_pos = [p for p in range(Lf) if Hf[p] >= 1.2]
                    if len(low_pos) >= 12 and len(var_pos) >= 16 and var_pos[0] < low_pos[0] and var_pos[-1] > low_pos[-1]:
                        comb_cands.append(cand_s)
            if not comb_cands:
                return ChemistrySpec(
                    mode="paired_no_cb", cb_stream=None, cdna_stream="paired",
                    cb_spans=[], umi_span=None, cb_len=0, umi_len=0,
                    pilot_reads=len(streams[0]), map_rates=map_rates,
                )
        cb_stream = found_cb_stream if found_cb_stream is not None else comb_cands[0]
        cdna_stream = 1 - cb_stream
    else:
        if stream_scores[0] != stream_scores[1]:
            cb_stream = 0 if stream_scores[0] < stream_scores[1] else 1
        else:
            cb_stream = 0 if med_lens[0] <= med_lens[1] else 1
        cdna_stream = 1 - cb_stream

    def _non_acgt_frac(seqs_in: Sequence[str], length: int) -> np.ndarray:
        n_s = len(seqs_in)
        if n_s == 0 or length <= 0:
            return np.zeros(max(0, length), dtype=np.float64)
        return np.array(
            [sum(1 for s in seqs_in if len(s) > p and s[p] not in "ACGT") / n_s for p in range(length)],
            dtype=np.float64,
        )

    def _infer_paired_for_orientation(cb_idx: int, max_len: int = 90) -> ChemistrySpec | None:
        cdna_idx = 1 - cb_idx
        st_cb = streams[cb_idx]
        st_cdna = streams[cdna_idx]
        L_check = min(med_lens[cb_idx], max_len)
        dt_cut = _find_oligo_dt_tail(st_cb, L_check)
        if dt_cut is not None:
            L_check = dt_cut
        if L_check < 6 or not st_cb:
            return None
        H_chk, _ = _pos_entropy_and_cov(st_cb, L_check)
        _, np_init = _cross_locus_agreement(st_cb, st_cdna, L_check, H_chk, anchor_win=8, return_stats=True)
        _cr_pre = _bio_min_block_constant_run(st_cdna, med_lens[cdna_idx])
        _confirmed_non_rna = False
        if _cr_pre >= 10 and cdna_const_run_cb is not None:
            _confirmed_non_rna = (cdna_const_run_cb(cdna_idx) >= 10)
        if (np_init < 120 or (_cr_pre >= 10 and cdna_const_run_cb is None)) and not _confirmed_non_rna and len(st_cb) >= max_pilot_reads and grow_paired_cb is not None:
            for grow_n in (64000, 160000):
                s0_g, s1_g = grow_paired_cb(grow_n)
                s_cb_g, s_cd_g = (s0_g, s1_g) if cb_idx == 0 else (s1_g, s0_g)
                st_cb, st_cdna = s_cb_g, s_cd_g
                H_chk, _ = _pos_entropy_and_cov(s_cb_g, L_check)
                _, np_g = _cross_locus_agreement(s_cb_g, s_cd_g, L_check, H_chk, anchor_win=8, return_stats=True)
                cr_g = 0 if cdna_const_run_cb is not None else _bio_min_block_constant_run(s_cd_g, med_lens[cdna_idx])
                if (np_g >= 120 and cr_g < 10) or len(s_cb_g) < grow_n:
                    break
        L = L_check

        # Check staggered conserved linker (inDrop phasing stagger: IQR >= 1.0 & std in 0.5..5.0 within [0..L)!)
        st_cb_trunc = [s[:L] for s in st_cb]
        motifs = _detect_conserved_motifs(st_cb_trunc, k=10, min_frac=0.50)
        staggered = []
        for m in motifs:
            if 0.5 <= m[3] <= 5.0 and len(set(m[0])) >= 3:
                ps = [s.find(m[0]) for s in st_cb_trunc[:2000] if m[0] in s]
                if len(ps) >= 20 and float(np.percentile(ps, 75) - np.percentile(ps, 25)) >= 1.0:
                    staggered.append(m)
        if staggered:
            anc = staggered[0][0]
            left_rev, right_fwd, cdna_al = [], [], []
            for s, c in zip(st_cb, st_cdna):
                idx = s.find(anc)
                if idx >= 8 and idx + len(anc) + 12 <= len(s):
                    left_rev.append(s[:idx][::-1])
                    right_fwd.append(s[idx + len(anc) :])
                    cdna_al.append(c)
            if len(left_rev) < 20 or len(right_fwd) < 20:
                staggered = []
        if staggered:
            Ll = min(30, int(np.max([len(x) for x in left_rev])))
            Lr = min(35, int(np.median([len(x) for x in right_fwd])))
            Hl, cov_l = _pos_entropy_and_cov(left_rev, Ll)
            Hr, cov_r = _pos_entropy_and_cov(right_fwd, Lr)
            l_end = 0
            while l_end < Ll and Hl[l_end] < 1.2:
                l_end += 1
            r_end = 0
            while r_end < Lr and Hr[r_end] < 1.2:
                r_end += 1
            l_var_len = 0
            while l_end + l_var_len < Ll and Hl[l_end + l_var_len] >= 1.2 and cov_l[l_end + l_var_len] >= 0.92:
                l_var_len += 1
            var_seqs, var_cdnas = [], []
            for lr_s, rf_s, c in zip(left_rev, right_fwd, cdna_al):
                if len(lr_s) >= l_end + l_var_len and len(rf_s) >= r_end + 8:
                    var_seqs.append(lr_s[l_end : l_end + l_var_len][::-1] + rf_s[r_end : Lr])
                    var_cdnas.append(c)
            if len(var_seqs) < 20:
                c_seqs, c_cdnas, Lv = [], [], 0
            else:
                Lv = int(np.median([len(x) for x in var_seqs]))
                clean = [(x[:Lv], c) for x, c in zip(var_seqs, var_cdnas) if len(x) >= Lv]
                c_seqs = [x for x, _ in clean]
                c_cdnas = [c for _, c in clean]
            if len(c_seqs) >= 20 and Lv >= 8:
                Hv, _ = _pos_entropy_and_cov(c_seqs, Lv)
                agree = _cross_locus_agreement(c_seqs, c_cdnas, Lv, Hv, anchor_win=8)
                is_cb = (Hv >= 1.2) & (agree > 0.50)
                cb_len_s = int(np.sum(is_cb))
                umi_len_s = int(np.sum((Hv >= 1.2) & (~is_cb)))
            else:
                cb_len_s, umi_len_s = 0, 0
            if cb_len_s > 0:
                r_cb_len = max(0, cb_len_s - l_var_len)
                a_spec = f"{anc}:{l_end}:{l_var_len}:{r_end}:{r_cb_len}:{umi_len_s}"
                return ChemistrySpec(
                    mode="anchor_relative_stagger", cb_stream=cb_idx, cdna_stream=cdna_idx,
                    cb_len=cb_len_s, umi_len=umi_len_s, anchor_seq=anc, anchor_spec=a_spec, anchor_relative=True,
                    pilot_reads=len(st_cb), map_rates=map_rates,
                    cdna_median_len=int(np.median([len(s) for s in st_cdna])) if st_cdna else 0,
                    cdna_min_block_const_run=(
                        lambda _cr: (
                            cdna_const_run_cb(cdna_idx) if (_cr >= 10 and cdna_const_run_cb is not None) else _cr
                        )
                    )(_bio_min_block_constant_run(st_cdna, int(np.median([len(s) for s in st_cdna])) if st_cdna else 0)),
                )

        # Standard or multi-linker combinatorial (10x v2/v3/3.1/5', untrimmed 150bp R1, Drop-seq, Parse/SPLiT-seq, PIP-seq)
        H, _ = _pos_entropy_and_cov(st_cb, L)
        is_var = H >= 1.2
        agree = _cross_locus_agreement(st_cb, st_cdna, L, H, anchor_win=8)
        # If >= 2 genuine constant linkers (H < 0.8) separate >= 3 variable blocks, run leave-one-block-out
        # combinatorial cross-fitting so short (6-bp) or low-cardinality split-pool tiers resolve cleanly!
        vblocks: list[tuple[int, int]] = []
        vi = 0
        while vi < L:
            if is_var[vi]:
                vj = vi
                while vj < L and is_var[vj]:
                    vj += 1
                if vj - vi >= 4:
                    vblocks.append((vi, vj))
                vi = vj
            else:
                vi += 1
        n_const_gaps = sum(
            1 for k in range(len(vblocks) - 1)
            if (vblocks[k + 1][0] - vblocks[k][1]) >= 2 and bool(np.all(H[vblocks[k][1] : vblocks[k + 1][0]] < 0.80))
        )
        if n_const_gaps >= 2:
            ag_lobo = _cross_locus_agreement_combinatorial_lobo(st_cb, st_cdna, L, H, vblocks)
            if ag_lobo is not None:
                agree = np.maximum(agree, ag_lobo)
        hi_ag = agree[is_var & (agree > 0.42)]
        cb_top = float(np.median(hi_ag)) if hi_ag.size > 0 else 0.25
        ag_thr = max(0.42, 0.5 * (0.25 + cb_top)) if (np.any(is_var) and float(np.max(agree[is_var])) > 0.50) else 0.50
        is_cb = is_var & (agree > ag_thr)

        # Bridge any single non-conserved cycle (1-bp interior gap g with H[g] >= 1.0 bits) flanked by is_cb bases:
        # real split-pool linkers are conserved low-entropy sequences (H < 0.8) or >= 4 bp UMIs, whereas a single
        # high-entropy cycle dipping below ag_thr inside a contiguous barcode is never a 1-bp linker.
        is_cb_bridged = is_cb.copy()
        for g in range(1, L - 1):
            if (not is_cb_bridged[g]) and is_cb_bridged[g - 1] and is_cb_bridged[g + 1] and H[g] >= 1.0:
                is_cb_bridged[g] = True
        is_cb = is_cb_bridged

        cb_spans: list[tuple[int, int]] = []
        i = 0
        while i < L:
            if is_cb[i]:
                j = i
                while j < L and is_cb[j]:
                    j += 1
                if j - i >= 6:
                    cb_spans.append((i, j))
                i = j
            else:
                i += 1
        cb_len_c = sum(b - a for a, b in cb_spans)
        if cb_len_c <= 0:
            return None

        rem_var = is_var & (~is_cb)
        umi_spans: list[tuple[int, int]] = []
        i = 0
        while i < L:
            if rem_var[i]:
                j = i
                while j < L and rem_var[j]:
                    j += 1
                if j - i >= 4:
                    umi_spans.append((i, j))
                i = j
            else:
                i += 1
        n_frac_u = _non_acgt_frac(st_cb, L)
        def _clip_dead_umi_edges(sp: tuple[int, int]) -> tuple[int, int]:
            u0_c, u1_c = sp
            while u0_c < u1_c and n_frac_u[u0_c] >= 0.50:
                u0_c += 1
            while u1_c > u0_c and n_frac_u[u1_c - 1] >= 0.50:
                u1_c -= 1
            return (u0_c, u1_c) if (u1_c - u0_c) >= 4 else sp

        if umi_spans and cb_spans:
            cb_min, cb_max = cb_spans[0][0], cb_spans[-1][1]
            trimmed_umis: list[tuple[int, int]] = []
            for sp in umi_spans:
                sp = _clip_dead_umi_edges(sp)
                if sp[0] == cb_max or sp[1] == cb_min:
                    sp = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, sp[0], sp[1])
                trimmed_umis.append(sp)
            def _umi_rank(sp: tuple[int, int]) -> tuple[int, int]:
                valid_n = sum(1 for p in range(sp[0], sp[1]) if n_frac_u[p] < 0.50)
                return (valid_n, sp[1] - sp[0])

            bounded_umis = [sp for sp in trimmed_umis if 4 <= (sp[1] - sp[0]) <= 24]
            adj_umis = [sp for sp in bounded_umis if sp[0] == cb_max or sp[1] == cb_min]
            if adj_umis:
                umi_span = max(adj_umis, key=_umi_rank)
            elif bounded_umis:
                umi_span = max(bounded_umis, key=_umi_rank)
            else:
                umi_span = None
        else:
            cand_u = [sp for sp in (_clip_dead_umi_edges(s) for s in umi_spans) if 4 <= (sp[1] - sp[0]) <= 24]
            umi_span = max(cand_u, key=lambda sp: sp[1] - sp[0]) if cand_u else None
        umi_len_c = (umi_span[1] - umi_span[0]) if umi_span else 0
        if len(cb_spans) == 1 and cb_len_c > 36:
            return None
        return ChemistrySpec(
            mode="combinatorial" if len(cb_spans) > 1 else "standard_droplet",
            cb_stream=cb_idx,
            cdna_stream=cdna_idx,
            cb_spans=cb_spans,
            umi_span=umi_span,
            cb_len=cb_len_c,
            umi_len=umi_len_c,
            pilot_reads=len(st_cb),
            map_rates=map_rates,
            cdna_median_len=int(np.median([len(s) for s in st_cdna])) if st_cdna else 0,
            cdna_min_block_const_run=(
                lambda _cr: (
                    cdna_const_run_cb(cdna_idx) if (_cr >= 10 and cdna_const_run_cb is not None) else _cr
                )
            )(_bio_min_block_constant_run(st_cdna, int(np.median([len(s) for s in st_cdna])) if st_cdna else 0)),
        )

    if comb_cands:
        for cand_s in comb_cands:
            spec_c = _infer_paired_for_orientation(cand_s)
            if spec_c is not None and spec_c.mode == "combinatorial" and len(spec_c.cb_spans) >= 2:
                return spec_c
        return ChemistrySpec(
            mode="paired_no_cb", cb_stream=None, cdna_stream="paired",
            cb_spans=[], umi_span=None, cb_len=0, umi_len=0,
            pilot_reads=len(streams[0]), map_rates=map_rates,
        )

    spec = _infer_paired_for_orientation(cb_stream)
    alt_cb = 1 - cb_stream
    if spec is not None:
        if native_index is None and spec.umi_len == 0 and spec.cb_len > 36 and streams[alt_cb]:
            spec_alt_full = _infer_paired_for_orientation(alt_cb)
            if (
                spec_alt_full is not None
                and 0 < spec_alt_full.cb_len <= 36
                and spec_alt_full.umi_len > 0
            ):
                return spec_alt_full
        return spec

    if streams[alt_cb]:
        spec_alt_comb = _infer_paired_for_orientation(alt_cb, max_len=90)
        if spec_alt_comb is not None and spec_alt_comb.mode == "combinatorial" and len(spec_alt_comb.cb_spans) >= 2:
            return spec_alt_comb
    L_alt = min(med_lens[alt_cb], 48)
    if L_alt >= 16 and streams[alt_cb]:
        spec_alt = _infer_paired_for_orientation(alt_cb, max_len=48)
        if (
            spec_alt is not None
            and spec_alt.mode == "standard_droplet"
            and len(spec_alt.cb_spans) == 1
            and spec_alt.cb_spans[0][0] == 0
            and 10 <= spec_alt.cb_len <= 26
            and _has_5p_droplet_boundary(alt_cb)
        ):
            return spec_alt

    dt_cb = _find_oligo_dt_tail(streams[cb_stream], min(med_lens[cb_stream], 90))
    if dt_cb is not None:
        H_pre, _ = _pos_entropy_and_cov(streams[cb_stream], dt_cb)
        if sum(1 for h in H_pre if h >= 1.2) < 10:
            return ChemistrySpec(
                mode="paired_no_cb",
                cb_stream=None,
                cdna_stream="paired",
                cb_spans=[],
                umi_span=None,
                cb_len=0,
                umi_len=0,
                pilot_reads=len(streams[0]),
                map_rates=map_rates,
            )
    bio_idx_err = 1 if med_lens[1] >= med_lens[0] else 0
    tso_diag = detect_tso_concatemer(streams[bio_idx_err])
    if float(tso_diag["concatemer_2plus_fraction"]) >= 0.50:
        raise UnresolvedChemistryError(
            f"VERNIER detected a TSO concatemer artifact ({tso_diag['concatemer_2plus_fraction']*100:.1f}% of reads "
            "contain >=2 TSO copies; cb_len=0).",
            status="tso_concatemer_artifact",
            exit_code=3,
            diagnostics={"tso_diagnostics": tso_diag},
        )
    raise UnresolvedChemistryError(
        "VERNIER blind chemistry detection could not identify a cell barcode span in the technical read "
        "(cb_len=0). Provide a declarative --seqspec YAML file or an explicit ChemistrySpec.",
        status="unresolved_chemistry",
        exit_code=3,
        diagnostics={"tso_diagnostics": tso_diag},
    )
