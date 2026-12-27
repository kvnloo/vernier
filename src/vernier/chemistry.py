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
LINKED_TAG = "__LINKED__ "
LINKED_HEAD = 24                                      # numbers before the UMI columns in a linked layout string


_ACGT = np.frombuffer(b"ACGT", dtype=np.uint8)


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
    """Where the primer's run of T (A on the other strand) starts: the first of >= min_run positions at which most reads have
    that base. Beads made a base or two short, and reads slipping along the run, keep it from being pure."""
    if L < min_run + 4 or not seqs:
        return None
    sample = seqs[: min(len(seqs), 2000)]
    run = {"T": 0, "A": 0}
    for pos in range(L):
        col = Counter(x[pos].upper() for x in sample if len(x) > pos)
        n = sum(col[b] for b in "ACGT")
        for b in run:
            run[b] = run[b] + 1 if col[b] * 2 > n else 0
            if run[b] >= min_run:
                return pos + 1 - min_run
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
    """At most a fifth N, and not one letter throughout: two-colour instruments write G where they see no signal."""
    return bool(s) and s.count("N") * 5 <= len(s) and max(s.count(b) for b in "ACGT") * 5 <= len(s) * 4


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
        bases = np.zeros((4, b - a), dtype=np.float64)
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
                            bases["ACGT".index(ca), k] += 1.0
                            bases["ACGT".index(cb_c), k] += 1.0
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
            agree = _beyond_chance(same, tot, bases)
            for k in range(b - a):
                if tot[k] >= 20:
                    ag_lobo[a + k] = agree[k]
    return ag_lobo if any_ok else None


def _non_acgt_share(seqs: Sequence[str], length: int) -> np.ndarray:
    """Share of reads without a base at each position."""
    n = max(1, len(seqs))
    return np.array([sum(1 for x in seqs if len(x) > p and x[p] not in "ACGT") / n for p in range(length)], dtype=np.float64)


def _umi_end(st_cb: Sequence[str], cb_spans: Sequence[tuple[int, int]], u0: int, u1: int) -> tuple[int, int] | None:
    """Where a UMI [u0, u1) beside the barcode ends, by copies of one molecule; None when there are too few to tell."""
    if u1 - u0 <= 8:
        return u0, u1
    rightward = u0 >= cb_spans[-1][1]
    order = list(range(u0, u1)) if rightward else list(range(u1 - 1, u0 - 1, -1))
    dead = _non_acgt_share(st_cb, u1)
    near = [p for p in order if dead[p] < 0.5][:8]
    if not near:
        return u0, u1
    last: dict[str, str] = {}
    reads: dict[str, int] = {}
    keys: dict[str, int] = {}
    same, pairs = np.zeros(len(order)), np.zeros(len(order))
    use = np.zeros((4, len(order)))
    for x in st_cb:
        if len(x) < u1:
            continue
        cell = "".join(x[a:b] for a, b in cb_spans)
        key = cell + "".join(x[p] for p in near)
        if "N" in key:
            continue
        reads[cell] = reads.get(cell, 0) + 1
        keys[cell] = keys.get(cell, 0) + (key not in last)
        for k, p in enumerate(order):
            b = "ACGT".find(x[p])
            if b >= 0:
                use[b, k] += 1.0
        if key in last:
            y = last[key]
            same += [x[p] == y[p] != "N" for p in order]
            pairs += [x[p] != "N" != y[p] for p in order]
        last[key] = x
    chance = ((use / np.maximum(use.sum(axis=0), 1.0)) ** 2).sum(axis=0)
    room = 1.0 / max(1e-12, float(np.prod([max(0.25, float(chance[order.index(p)])) for p in near])))
    true = float(pairs.max())
    for n_reads, n_keys in zip(reads.values(), keys.values()):
        molecules = -room * math.log(max(1e-12, 1.0 - n_keys / room))
        true -= n_reads * max(0.0, 1.0 - n_keys / molecules)
    if true < 20:
        return None
    true /= float(pairs.max())
    n = next((k for k in range(8, len(order)) if pairs[k] >= 20 and same[k] < (chance[k] + true * (1.0 - chance[k]) / 2.0) * pairs[k]), len(order))
    while n > 1 and dead[order[n - 1]] >= 0.5:
        n -= 1
    return (u0, u0 + n) if rightward else (u1 - n, u1)



def _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0: int, u1: int) -> tuple[int, int]:
    del st_cdna
    return _umi_end(st_cb, cb_spans, u0, u1) or (u0, u1)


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


def _halfway(agree: np.ndarray, width: int = 8) -> float:
    """Midway between chance (0.25) and what barcode bases reach: the mean of the `width` most agreeing positions, about as
    many as the shortest barcodes have. At least one position must agree more often than not."""
    if agree.size == 0 or float(np.max(agree)) <= 0.50:
        return 0.50
    return 0.5 * (0.25 + float(np.mean(np.sort(agree)[-width:])))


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


def _beyond_chance(same: np.ndarray, pairs: np.ndarray, bases: np.ndarray) -> np.ndarray:
    """Agreement of read pairs on the scale of evenly used bases: 0.25 is chance, 1 is complete.

    Chance is what these very pairs would show if their bases were dealt out anew, bases[b, t] counting base b at position t
    over both reads of every pair. Reads that share a run of T agree along the whole run, and so would any other two such
    reads: that names no cell. A barcode base differs from cell to cell and keeps its full agreement.
    """
    n = np.maximum(1.0, bases.sum(axis=0))
    chance = ((bases / n) ** 2).sum(axis=0)
    beyond = np.maximum(0.0, same - pairs * chance) / (pairs * (1.0 - chance) + 1.0)
    return 0.25 + 0.75 * beyond


def _without_read_through(cb_seqs: Sequence[str], cdna_seqs: Sequence[str], L: int, k: int = 12):
    """Reads without an abundant sequence that sits at no fixed place.

    A linker lies at one offset, or at a few where beads are staggered. An adapter read after a short insert starts anywhere, and
    such reads agree with each other better than reads of one cell do. Only where a barcode (36 bases at most) can lie: farther on,
    behind barcode and UMI, a read may hold what it likes. Kept whole when most reads would go.
    """
    L = min(L, 36)
    n = min(len(cb_seqs), len(cdna_seqs))
    at: dict[str, Counter] = defaultdict(Counter)
    for s in cb_seqs[:10000]:
        for p in range(min(L, len(s)) - k + 1):
            at[s[p : p + k]][p] += 1
    few = max(20, min(n, 10000) // 200)
    wandering = set()
    for word, places in at.items():
        total = sum(places.values())
        if total >= few and max(map(word.count, "ACGT")) <= k - 3 and total * total > 4 * sum(c * c for c in places.values()):
            wandering.add(word)
    if not wandering:
        return cb_seqs, cdna_seqs
    kept = [i for i in range(n) if not any(cb_seqs[i][p : p + k] in wandering for p in range(min(L, len(cb_seqs[i])) - k + 1))]
    if 2 * len(kept) <= n:
        return cb_seqs, cdna_seqs
    return [cb_seqs[i] for i in kept], [cdna_seqs[i] for i in kept]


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
    Agreement is counted beyond the chance of the same pairs (Cohen's kappa, see _beyond_chance). W starts as eight bases on
    which more reads agree than chance allows and then grows to the whole barcode (see _settle).
    """
    dead_n = _non_acgt_share(cb_seqs[:10000], L)
    var_pos = [i for i in range(L) if H[i] >= 1.2 and dead_n[i] < 0.50]
    if len(var_pos) < anchor_win:
        res0 = np.full(L, 0.25)
        return (res0, 0) if return_stats else res0

    valid_rows = [s[:L] for s in cb_seqs if len(s) >= L]
    full_mat = None
    if len(valid_rows) == len(cb_seqs) and cb_seqs:
        full_mat = np.frombuffer("".join(valid_rows).encode("ascii"), dtype=np.uint8).reshape(len(cb_seqs), L)
    lean = np.array([max(c.count(b) for b in "ACGT") / max(1, len(c) - c.count("N")) for c in ("".join(s[p] for s in valid_rows[:10000]) for p in range(L))]) if valid_rows else np.zeros(L)

    def _pair_agree_and_counts(pairs_list: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        if full_mat is not None:
            idx1 = np.fromiter((a for a, _ in pairs_list), dtype=np.int64, count=len(pairs_list))
            idx2 = np.fromiter((b for _, b in pairs_list), dtype=np.int64, count=len(pairs_list))
            a1, a2 = full_mat[idx1], full_mat[idx2]
        else:
            a1 = np.frombuffer("".join(cb_seqs[a][:L] for a, _ in pairs_list).encode("ascii"), dtype=np.uint8).reshape(-1, L)
            a2 = np.frombuffer("".join(cb_seqs[b][:L] for _, b in pairs_list).encode("ascii"), dtype=np.uint8).reshape(-1, L)
        valid = np.isin(a1, _ACGT) & np.isin(a2, _ACGT)
        vc = valid.sum(axis=0).astype(np.float64)
        same = (valid & (a1 == a2)).sum(axis=0).astype(np.float64)
        bases = np.array([(valid & (a1 == x)).sum(axis=0) + (valid & (a2 == x)).sum(axis=0) for x in _ACGT], dtype=np.float64)
        return _beyond_chance(same, vc, bases), vc

    def _are_copies(pairs_list: list[tuple[int, int]], cols: list[int]) -> np.ndarray:
        """Which pairs sharing a barcode are copies of one molecule? Two molecules of a cell may agree on clonal cDNA
        behind a TSO, but not on eight contiguous non-leaning UMI bases."""
        if not pairs_list or not cols:
            return np.zeros(len(pairs_list), dtype=bool)
        cols = [p for p in cols if lean[p] <= 0.5] or cols
        ix = np.array(pairs_list)
        if full_mat is not None:
            a, b = full_mat[ix[:, 0]][:, cols], full_mat[ix[:, 1]][:, cols]
        else:
            a, b = (np.array([[ord(cb_seqs[r][p]) for p in cols] for r in ix[:, k]], dtype=np.uint8) for k in (0, 1))
        known = (a != 78) & (b != 78)
        other = ((a != b) & known).astype(np.int32)
        most = 1.0 - other.sum(axis=1) / np.maximum(known.sum(axis=1), 1) >= 0.8125
        w = min(8, len(cols))
        run = np.pad(np.cumsum(other, axis=1), ((0, 0), (1, 0)))
        return most & ((run[:, w:] - run[:, :-w]).max(axis=1) < 0.375 * w)

    evidence = [0]
    starved: list[tuple[np.ndarray, int]] = []               # sets that too few pairs of reads share, with their number
    copies_too = False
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
            prs.extend((chosen[a], chosen[b]) for a in range(len(chosen)) for b in range(a + 1, len(chosen)))
            if len(prs) >= 16000:
                break
        # Fragments of one molecule start at different places of its cDNA, yet agree on everything, UMI included: they are not
        # two molecules of a cell.
        outside = [p for p in var_pos if p not in set(cond_pos)]
        copies = _are_copies(prs, outside) if prs and outside else np.zeros(len(prs), dtype=bool)
        own = [x for x, cp in zip(prs, copies) if not cp][:4000]
        evidence[0] = len(own)
        if not copies_too:
            prs = own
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

    flat = np.full(L, 0.25, dtype=np.float64)
    var_set = np.zeros(L, dtype=bool)
    var_set[var_pos] = True

    def _shared_beyond_chance(win: tuple[int, ...]) -> float:
        """Pairs of reads that agree throughout the window, less those that would if its positions were independent."""
        if full_mat is not None:
            sub = full_mat[:, list(win)]
            sub = sub[(sub != 78).all(axis=1)]
            if len(sub) < 2:
                return 0.0
            c = np.unique(np.ascontiguousarray(sub).view(np.uint64).ravel(), return_counts=True)[1].astype(np.float64)
        else:
            sub = np.array([[ord(x[p]) for p in win] for x in cb_seqs if len(x) >= L and "N" not in x[:L]], dtype=np.uint8)
            if len(sub) < 2:
                return 0.0
            c = np.unique(sub, axis=0, return_counts=True)[1].astype(np.float64)
        f = np.array([(sub == x).mean(axis=0) for x in _ACGT])
        return float((c * (c - 1) / 2).sum() - len(sub) * (len(sub) - 1) / 2 * np.prod((f**2).sum(axis=0)))

    def _settle(win: tuple[int, ...]) -> tuple[np.ndarray, int, np.ndarray] | None:
        """Grow and prune a set of positions until the reads that agree on all of it but one base agree on that base too, and
        no position outside is linked to it that could be taken in on the same terms. Such a set is what names the cell."""
        held = np.zeros(L, dtype=bool)
        held[list(win)] = True
        tried: set[bytes] = set()
        stable = None
        while held.tobytes() not in tried:
            tried.add(held.tobytes())
            inside = np.flatnonzero(held).tolist()
            if not 2 <= len(inside) <= 36:
                break
            rest = [_agree_given([p for p in inside if p != q]) for q in inside]
            whole = _agree_given(inside)
            n_own = evidence[0]
            if whole is None or any(x is None for x in rest):
                starved.append((held, n_own))
                break
            agree = whole[0].copy()
            for q, x in zip(inside, rest):
                agree[q] = x[0][q]
            keep = held & (agree > _halfway(agree[var_pos]))
            if keep.sum() == held.sum():
                stable = (agree, n_own, held)
            # A few bases of a barcode do not name one cell where cells are many, or where its halves come from small pools:
            # the other bases then agree less, but more than the rest of the read, and more than chance would show in any of L bases.
            out = var_set & ~held
            add = np.zeros(L, dtype=bool)
            if out.any():
                linked = max(0.25 + 2.0 * math.sqrt(math.log(L) * 0.1875 / whole[2]), 0.5 * (0.25 + float(np.sort(agree[out])[-8:].mean())))
                add = out & (agree > linked)
            held = held | add if add.any() else keep
        if stable is None and held.sum() > 36:               # agrees on and on: sequence, not a barcode
            whole = _agree_given(np.flatnonzero(held)[:16].tolist())
            if whole is not None:
                return whole[0], evidence[0], held
        return stable

    def _no_longer_than_a_barcode(ag: np.ndarray, n_own: int, held: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
        """Leave out stretches longer than any barcode (36 bases): sequence that a cell's reads share (e.g. clonal 5' cDNA)."""
        same = np.flatnonzero(held | (ag > _halfway(ag[var_pos])))
        name, long = held.copy(), np.zeros(L, dtype=bool)
        for run in np.split(same, np.flatnonzero(np.diff(same) > 4) + 1):
            if len(run) > 36:
                long[run] = True
        name &= ~long
        if not long.any() or name.sum() < anchor_win:
            return ag, n_own, held
        alone = _agree_given(np.flatnonzero(name).tolist())
        return (ag, n_own, held) if alone is None else (np.where(long, 0.25, alone[0]), evidence[0], name)

    def _others_random(held: np.ndarray) -> bool:
        """Is at least one variable stretch beside the barcode written at random, as a UMI is?"""
        if full_mat is None:
            return True
        free = var_set & ~held
        runs = []
        at = np.flatnonzero(held)
        for step in (1, -1):
            for p in at + step:
                run = []
                while 0 <= p < L and free[p]:
                    run.append(int(p))
                    p += step
                if len(run) >= 4:
                    runs.append(sorted(run))
        if not runs:
            return True
        judged = False
        any_rand = False
        for run in runs:
            # Test the immediately adjacent <=8 bases beside the barcode so a truncated half-barcode followed by
            # remaining barcode + UMI (e.g. [9..25]) is not masked as unique by the trailing UMI bases.
            chk_run = (run[:8] if run[0] > at[-1] else run[-8:]) if len(run) > 8 else run
            sub = full_mat[:n_rows]
            rows = np.flatnonzero(~(sub[:, chk_run] == 78).any(axis=1))
            sub = sub[rows]
            if len(sub) < 20:
                continue
            use = np.stack([(sub[:, chk_run] == b).mean(axis=0) for b in _ACGT])
            rare = np.prod([np.select([sub[:, p] == b for b in _ACGT], list(use[:, j]), 0.0) for j, p in enumerate(chk_run)], axis=0)
            m = int(min(len(sub), 1.0 / max(float(np.median(rare)), 1e-12)))
            sub, rare = sub[:m], rare[:m]
            if m < 20:
                continue
            judged = True
            order = np.lexsort([sub[:, p] for p in chk_run])
            key = sub[order][:, chk_run]
            starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)])
            size = np.diff(np.r_[starts, m])
            own, first, many = np.arange(m), np.repeat(starts, size), np.repeat(size, size)
            other = first + (own - first + (many + 1) // 2) % many
            far = [a != b and _is_diff_locus(cdna_seqs[rows[order[a]]], cdna_seqs[rows[order[b]]]) for a, b in zip(own, other)]
            shared, chance = float(np.mean(far)), float((1.0 - np.exp(-m * rare)).mean())
            if 2.0 * (shared - chance) <= 1.0 - chance:
                any_rand = True
                continue
            both = np.unique(np.hstack([sub[:, chk_run], sub[:, at]]), axis=0, return_index=True)[1]
            sub, rare, n = sub[both], rare[both], len(both)
            starts = np.flatnonzero(np.r_[True, (sub[1:, chk_run] != sub[:-1, chk_run]).any(axis=1)])
            size = np.diff(np.r_[starts, n])
            first, many = np.repeat(starts, size), np.repeat(size, size)
            other = first + (np.arange(n) - first + (many + 1) // 2) % many
            apart = int(((sub[:, at] != sub[other][:, at]).mean(axis=1) > 0.375).sum())
            due = float((1.0 - np.exp(-n * rare)).sum())
            is_rand = apart <= due + math.sqrt(2.0 * math.log(n) * max(due, 1.0))
            if not is_rand and len(run) <= 24:
                return False
            if is_rand:
                any_rand = True
        return any_rand or (not judged)

    ranked = sorted(((_shared_beyond_chance(w), tuple(-p for p in w), w) for w in cand_windows), reverse=True)
    best_key: tuple[int, int, float, int] | None = None
    best_agree, best_pairs, best_held = flat, 0, None
    for copies_too in (False, True):
        covered: dict[int, set[int]] = {1: set(), 2: set()}
        no_barcode: list[set[int]] = []
        for excess, _, win_t in ranked:
            done = covered[win_t[1] - win_t[0]]
            if excess <= 0.0 or any(p in done for p in win_t) or any(x.issuperset(win_t) for x in no_barcode):
                continue
            done.update(win_t)
            res = _settle(win_t)
            if res is None:
                continue
            ag, n_own, held = _no_longer_than_a_barcode(*res)
            at = np.flatnonzero(held)
            bounded = len(at) <= 36
            free = var_set & ~held & (ag < _halfway(ag[var_pos]))
            umi = bounded and any(
                free[p + 1 : p + 5].sum() == 4 or (p >= 4 and free[p - 4 : p].all()) for p in at
            )
            if not copies_too and (not umi or not _others_random(held)):
                continue
            if umi:
                done.update(at.tolist())
            else:
                no_barcode.append(set(at.tolist()))
            kappa2 = np.sort(((ag[var_pos] - 0.25) / 0.75) ** 2)[::-1]
            key = (int(umi), int(bounded), float(kappa2[: 2 * anchor_win].sum()), n_own)
            if best_key is None or key > best_key:
                best_key, best_agree, best_pairs, best_held = key, ag, n_own, held
        if best_key is not None:
            break
    if copies_too:
        best_pairs = 0
    if best_held is not None:
        best_pairs = min([best_pairs] + [n for h, n in starved if (best_held & ~h).sum() == 0 and best_held.sum() < h.sum() <= 36])
    return (best_agree, int(best_pairs)) if return_stats else best_agree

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



def _holds_sequence(seqs: Sequence[str], width: int = 30) -> bool:
    """Do reads with a fixed handle also carry an insert long enough to map (30 bases)?

    Probes for transcripts (10x Flex) do: most reads share their 30 bases with other reads of the same probe. Antibody tags and
    guides are shorter than that, and a longer open stretch in such a read holds random bases, which hardly ever recur.
    """
    n_pos = min(150, int(np.median([len(s) for s in seqs]))) if len(seqs) >= 20 else 0
    if n_pos < width:
        return False
    entropy, cov = _pos_entropy_and_cov(seqs, n_pos)
    is_open = (entropy >= 0.80) & (cov >= 0.50)
    for a in range(0, n_pos - width + 1, 5):
        if is_open[a : a + width].all():
            seen = Counter(s[a : a + width] for s in seqs if len(s) >= a + width)
            total = sum(seen.values())
            if 2 * sum(c for c in seen.values() if c > 1) > total:
                return True
    return False


def _behind_constant_linker(H_arr: np.ndarray, a: int, width: int = 12) -> bool:
    """Pure sequence-agnostic check: does position `a` sit immediately behind a >=12-bp constant linker (H < 0.80)?"""
    return a >= width and a <= len(H_arr) and bool((H_arr[a - width : a] < 0.80).all())


def _oligo_run(bio: Sequence[str], med: int, exact=None) -> int:
    """Longest constant stretch in reads that are nothing but an oligo (antibody tag, guide); 0 when they hold an insert to map."""
    run = _bio_min_block_constant_run(bio, med)
    if run >= 10 and exact is not None:
        run = exact()
    return 0 if run >= 10 and _holds_sequence(bio) else run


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


def _infer_linked_layout(streams, grow_paired_cb, max_pilot_reads, map_rates, cdna_const_run_cb) -> ChemistrySpec | None:
    """Barcodes in two or more parts joined by constant linkers (split-pool ligation, multi-part beads).

    One template with its own insertion and deletion rates is learned from the reads, so parts are found by the linkers
    beside them and not by fixed offsets. Returns None when neither mate carries such a barcode.
    """
    from ._native_bridge import fit_linked_layout

    def fit(i: int) -> str:
        reads, mates = streams[i], streams[1 - i]
        if not reads:
            return ""
        whole = fit_linked_layout(reads, mates)
        if whole:
            return whole
        # Fragments ligated in either orientation give two kinds of reads, each with a fixed start of its own, and only one of
        # them carries the barcode. One template cannot describe both.
        for start, n in Counter(s[:12] for s in reads if len(s) >= 12).most_common(2):
            kind = [k for k, s in enumerate(reads) if s[:12] == start] if n > 1 else []
            one = fit_linked_layout([reads[k] for k in kind], [mates[k] for k in kind if k < len(mates)]) if kind else ""
            if one:
                return one
        return ""

    fits = [fit(i) for i in (0, 1)]
    if not any(fits):
        return None
    if grow_paired_cb is not None and min(len(st) for st in streams) >= max_pilot_reads:
        streams = list(grow_paired_cb(40000))              # enough reads to see every well
        fits = [(fit(i) if fits[i] else "") for i in (0, 1)]
        if not any(fits):
            return None
    parsed = [_parse_linked(f) for f in fits]
    cb = max((i for i in (0, 1) if fits[i]), key=lambda i: len(parsed[i][0]))
    spans, umi = parsed[cb]
    bio = streams[1 - cb]
    med = int(np.median([len(s) for s in bio])) if bio else 0
    const_run = _bio_min_block_constant_run(bio, med)
    if const_run >= 10 and cdna_const_run_cb is not None:
        const_run = cdna_const_run_cb(1 - cb)
    return ChemistrySpec(
        mode="combinatorial", cb_stream=cb, cdna_stream=1 - cb, cb_spans=spans, umi_span=umi,
        cb_len=sum(b - a for a, b in spans), umi_len=(umi[1] - umi[0]) if umi else 0,
        anchor_spec=LINKED_TAG + fits[cb],
        pilot_reads=len(streams[cb]), map_rates=map_rates, cdna_median_len=med, cdna_min_block_const_run=const_run,
    )


def _without_barcode(streams: Sequence[Sequence[str]], map_rates: list[float]) -> ChemistrySpec:
    """Both mates are cDNA, of one cell or of bulk RNA. A mate that is mostly one base repeated is not: that read failed."""
    for i, st in enumerate(streams):
        n_one = sum(max(map(x.count, "ACGT")) > 0.625 * len(x) for x in st)               # midway between even use and one base only
        if 2 * n_one > len(st) > 0:
            raise UnresolvedChemistryError(
                f"VERNIER found no barcode: read {i + 1} is one base repeated in {100 * n_one / len(st):.0f}% of reads, so it failed "
                "or its barcode was not sequenced (cb_len=0).",
                status="no_barcode", exit_code=3, diagnostics={"read": i + 1, "one_base_fraction": round(n_one / len(st), 4)},
            )
    return ChemistrySpec(
        mode="paired_no_cb", cb_stream=None, cdna_stream="paired",
        cb_spans=[], umi_span=None, cb_len=0, umi_len=0,
        pilot_reads=len(streams[0]), map_rates=map_rates,
    )


def _parse_linked(layout: str) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """Barcode spans and UMI span, in template columns, of a layout string from the native fit."""
    if not layout or layout == "?":
        return [], None
    f = layout.split()
    if f[0] == "V2":
        f = f[1:]
        n_col, shift = int(f[0]), int(f[1])
        ua, ub = int(f[LINKED_HEAD]), int(f[LINKED_HEAD + 1])
        at = LINKED_HEAD + 2 + 3 * n_col
        n_ver = int(f[at])
        at += 1 + n_ver * (3 + (2 * shift + 1) + 4 * n_col)
    else:
        n_col, shift = int(f[0]), int(f[1])
        ua, ub = int(f[LINKED_HEAD]), int(f[LINKED_HEAD + 1])
        at = LINKED_HEAD + 3 + (2 * shift + 1) + 5 * n_col
    spans = []
    n_parts = int(f[at])
    at += 1
    for _ in range(n_parts):
        a, b, n_wells = int(f[at]), int(f[at + 1]), int(f[at + 2])
        spans.append((a, b))
        at += 3 + 3 * n_wells
    return spans, ((ua, ub) if ub > ua else None)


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
    # CASE 2: Paired-end reads (10x v2/v3/5', untrimmed 150x150 R1, Drop-seq, CEL-seq2, Parse, inDrop, Smart-seq2/3, swapped SRA)
    # -------------------------------------------------------------------------
    linked = _infer_linked_layout(streams, grow_paired_cb, max_pilot_reads, map_rates, cdna_const_run_cb)
    if linked is not None:
        return linked

    def _infer_paired_for_orientation(cb_idx: int, max_len: int = 90, allow_grow: bool = True, starved_out: list[bool] | None = None) -> ChemistrySpec | None:
        cdna_idx = 1 - cb_idx
        L_check = min(med_lens[cb_idx], max_len)
        n_given = len(streams[cb_idx])
        st_cb, st_cdna = _without_read_through(streams[cb_idx], streams[cdna_idx], L_check)
        dt_cut = _find_oligo_dt_tail(st_cb, L_check)
        if dt_cut is not None:
            L_check = dt_cut
        if L_check < 6 or not st_cb:
            return None
        H_chk, _ = _pos_entropy_and_cov(st_cb, L_check)
        agree_chk, np_init = _cross_locus_agreement(st_cb, st_cdna, L_check, H_chk, anchor_win=8, return_stats=True)
        _cr_pre = _bio_min_block_constant_run(st_cdna, med_lens[cdna_idx])
        exact_run = (lambda: cdna_const_run_cb(cdna_idx)) if cdna_const_run_cb is not None else None
        _confirmed_non_rna = exact_run is not None and _oligo_run(st_cdna, med_lens[cdna_idx], exact_run) >= 10
        _needs_grow = (np_init < 120 or (_cr_pre >= 10 and cdna_const_run_cb is None and not _holds_sequence(st_cdna))) and not _confirmed_non_rna and n_given >= max_pilot_reads and grow_paired_cb is not None
        if starved_out is not None and _needs_grow:
            starved_out[0] = True
        if allow_grow and _needs_grow:
            for grow_n in (64000, 160000):
                s0_g, s1_g = grow_paired_cb(grow_n)
                s_cb_g, s_cd_g = (s0_g, s1_g) if cb_idx == 0 else (s1_g, s0_g)
                n_given = len(s_cb_g)
                s_cb_g, s_cd_g = _without_read_through(s_cb_g, s_cd_g, L_check)
                st_cb, st_cdna = s_cb_g, s_cd_g
                H_chk, _ = _pos_entropy_and_cov(s_cb_g, L_check)
                agree_chk, np_g = _cross_locus_agreement(s_cb_g, s_cd_g, L_check, H_chk, anchor_win=8, return_stats=True)
                cr_g = 0 if cdna_const_run_cb is not None else _oligo_run(s_cd_g, med_lens[cdna_idx])
                if (np_g >= 120 and cr_g < 10) or n_given < grow_n:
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
                    cdna_min_block_const_run=_oligo_run(st_cdna, int(np.median([len(s) for s in st_cdna])) if st_cdna else 0, exact_run),
                )

        # Standard or multi-linker combinatorial (10x v2/v3/3.1/5', untrimmed 150bp R1, Drop-seq, CEL-seq2, Parse, PIP-seq)
        H = H_chk
        n_frac_u = _non_acgt_share(st_cb, L)
        is_var = (H >= 1.2) & (n_frac_u < 0.50)
        agree = agree_chk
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
        cut = _halfway(agree[is_var])
        is_cb = is_var & (agree > cut)

        is_cb_bridged = is_cb.copy()
        for g in range(1, L - 1):
            if is_cb[g] or not (is_cb[g - 1] and is_cb[g + 1]):
                continue
            before, behind = is_cb[:g][::-1], is_cb[g + 1 :]
            shorter = min(int(np.cumprod(before).sum()), int(np.cumprod(behind).sum()))
            is_cb_bridged[g] = H[g] >= 1.0 or agree[g] > cut or shorter < 6 or n_frac_u[g] >= 0.50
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

        # Multi-cell invariance: a single conserved 5' tag (e.g. Smart-seq3 ATTGCGCAATG) vanishes when its single
        # most frequent barcode sequence (within 1 mismatch) is excluded; a genuine multi-cell library retains its barcode.
        if len(cb_spans) == 1 and cb_spans[0][0] == 0:
            a0, b0 = cb_spans[0]
            k_p5 = max(1, min(b0, int(math.ceil(math.log(max(4, len(st_cb)), 4)))))
            p5_cnt = Counter(s[:k_p5] for s in st_cb[:4000] if len(s) >= b0 and "N" not in s[:k_p5])
            if p5_cnt:
                top_p5, top_n = p5_cnt.most_common(1)[0]
                tot_p5 = sum(p5_cnt.values())
                if top_n >= max(20, int(0.10 * tot_p5)):
                    rem_a, rem_b = [], []
                    for s_a, s_b in zip(st_cb, st_cdna):
                        if len(s_a) < k_p5 or sum(x != y for x, y in zip(s_a[:k_p5], top_p5)) > 1:
                            rem_a.append(s_a)
                            rem_b.append(s_b)
                    if len(rem_a) < 40:
                        return None
                    Hr, _ = _pos_entropy_and_cov(rem_a, L)
                    ag_r, np_r = _cross_locus_agreement(rem_a, rem_b, L, Hr, anchor_win=min(8, cb_len_c), return_stats=True)
                    if float(np.mean(ag_r[a0:b0])) <= 0.50:
                        return None

        rem_var = (H >= 1.2) & (~is_cb)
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
                    end = _umi_end(st_cb, cb_spans, sp[0], sp[1])
                    more_behind = sp[1] < med_lens[cb_idx] if sp[0] == cb_max else sp[0] > 0
                    if end is None and (more_behind or sp[1] - sp[0] > 24) and grow_paired_cb is not None and n_given >= max_pilot_reads:
                        end = _umi_end(grow_paired_cb(160000)[cb_idx], cb_spans, sp[0], sp[1])
                    sp = end or sp
                trimmed_umis.append(sp)
            def _umi_rank(sp: tuple[int, int]) -> tuple[int, int]:
                valid_n = sum(1 for p in range(sp[0], sp[1]) if n_frac_u[p] < 0.50)
                return (valid_n, sp[1] - sp[0])

            bounded_umis = [sp for sp in trimmed_umis if 4 <= (sp[1] - sp[0]) <= 24]
            adj_umis = [sp for sp in bounded_umis if sp[0] == cb_max or sp[1] == cb_min]
            if adj_umis:
                umi_span = max(adj_umis, key=_umi_rank)
            elif written := [sp for sp in bounded_umis if not _behind_constant_linker(H, sp[0])]:
                umi_span = max(written, key=_umi_rank)
            else:
                umi_span = None
        else:
            cand_u = [sp for sp in (_clip_dead_umi_edges(s) for s in umi_spans) if 4 <= (sp[1] - sp[0]) <= 24]
            umi_span = max(cand_u, key=lambda sp: sp[1] - sp[0]) if cand_u else None
        umi_len_c = (umi_span[1] - umi_span[0]) if umi_span else 0
        if len(cb_spans) == 1 and cb_len_c > 36:
            return None
        varying = np.flatnonzero(is_var)
        for near in (varying[varying < cb_spans[0][0]][-4:], varying[varying >= cb_spans[-1][1]][:4]):
            if near.size and float(np.mean(agree[near])) > 0.5 * (0.25 + cut):
                return None
        if umi_span is None and stream_scores and native_index is not None and stream_scores[cb_idx] > 0.40:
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
            cdna_min_block_const_run=_oligo_run(st_cdna, int(np.median([len(s) for s in st_cdna])) if st_cdna else 0, exact_run),
        )

    def _is_clean_droplet(sp: ChemistrySpec | None) -> bool:
        return (
            sp is not None
            and 6 <= sp.cb_len <= 36
            and sp.umi_len >= 4
            and sp.cdna_median_len >= 30
            and sp.cdna_min_block_const_run < 10
        )

    def _spec_quality(sp: ChemistrySpec) -> tuple:
        valid_cb = 6 <= sp.cb_len <= 36
        has_umi = sp.umi_len >= 4
        valid_cdna = (sp.cdna_median_len >= 30) and (sp.cdna_min_block_const_run < 10)
        is_std = sp.mode in ("standard_droplet", "combinatorial")
        cdna_map = map_rates[sp.cdna_stream] if (len(map_rates) == 2 and isinstance(sp.cdna_stream, int)) else 0.0
        starts_5p = int(sp.cb_spans[0][0] == 0) if sp.cb_spans else 0
        # Prefer shorter clean barcodes (e.g. 16bp 10x CB over a 28bp cDNA artifact) when both clear all checks
        compact_cb = int(sp.cb_len <= 24)
        return (
            int(valid_cb and has_umi and valid_cdna),
            int(valid_cdna),
            int(has_umi),
            int(is_std),
            round(cdna_map, 2),
            compact_cb,
            starts_5p,
        )

    def _try_mate(cb_idx: int, allow_grow: bool = True) -> tuple[ChemistrySpec | None, bool]:
        if not streams[cb_idx]:
            return None, False
        if allow_grow and med_lens[cb_idx] >= 60:
            # On expensive 160k grow for long reads, test the 48-bp 5' droplet prefix first (4x faster than 90bp cDNA!).
            st48_g = [False]
            sp48_g = _infer_paired_for_orientation(cb_idx, max_len=48, allow_grow=True, starved_out=st48_g)
            if _is_clean_droplet(sp48_g) and sp48_g.cb_spans and sp48_g.cb_spans[0][0] == 0 and sp48_g.cb_spans[-1][1] < 44:
                return sp48_g, False
        st90 = [False]
        sp90 = _infer_paired_for_orientation(cb_idx, max_len=90, allow_grow=allow_grow, starved_out=st90)
        if _is_clean_droplet(sp90) and not st90[0]:
            return sp90, False
        if med_lens[cb_idx] >= 60 and not allow_grow:
            st48 = [False]
            sp48 = _infer_paired_for_orientation(cb_idx, max_len=48, allow_grow=False, starved_out=st48)
            # Only accept a 48-bp prefix window for a genuine 5'-anchored droplet barcode strictly ending before the
            # artificial 48-bp cut (never truncated 5' cDNA behind a Smart-seq3 tag+UMI!).
            if (
                sp48 is not None
                and sp48.cb_spans
                and sp48.cb_spans[0][0] == 0
                and sp48.cb_spans[-1][1] < 44
                and (sp90 is None or _spec_quality(sp48) > _spec_quality(sp90))
            ):
                return sp48, st48[0]
        return sp90, st90[0]

    if native_index is not None and stream_scores[0] != stream_scores[1]:
        first_cb = 0 if stream_scores[0] < stream_scores[1] else 1
    else:
        first_cb = 0 if med_lens[0] <= med_lens[1] else 1
    second_cb = 1 - first_cb

    # Two-pass symmetric evaluation: first probe fast on the 10k pilot (no expensive 160k grow on cDNA mate!);
    # grow to 64k->160k only on a mate that needs more reads (either neither mate is clean, or the winning mate starved).
    def _is_full_short_cb(sp: ChemistrySpec | None, idx: int) -> bool:
        return sp is not None and sp.umi_len == 0 and med_lens[idx] < 24 and sp.cb_len >= med_lens[idx]

    def _valid_for_dual_mapped(sp: ChemistrySpec | None) -> bool:
        if sp is None:
            return False
        if native_index is not None and len(map_rates) == 2 and min(map_rates) > 0.40:
            if not (sp.cb_spans and sp.cb_spans[0][0] == 0 and sp.umi_span is not None and sp.cb_len <= 24):
                return False
            cb_end = sp.cb_spans[-1][1]
            if abs(sp.umi_span[0] - cb_end) > 2:
                return False
        return True

    sp_first, st_first = _try_mate(first_cb, allow_grow=False)
    if not _valid_for_dual_mapped(sp_first):
        sp_first = None
    sp_second, st_second = (None, False)
    if (not _is_full_short_cb(sp_first, first_cb)) and ((not _is_clean_droplet(sp_first)) or st_first or min(med_lens) >= 45 or med_lens[0] == med_lens[1]):
        sp_second, st_second = _try_mate(second_cb, allow_grow=False)
        if not _valid_for_dual_mapped(sp_second):
            sp_second = None

    settled_first = (_is_clean_droplet(sp_first) and not st_first) or _is_full_short_cb(sp_first, first_cb)
    settled_second = (_is_clean_droplet(sp_second) and not st_second) or _is_full_short_cb(sp_second, second_cb)
    if not (settled_first or settled_second) and grow_paired_cb is not None:
        if _is_clean_droplet(sp_first) and st_first:
            g_first, _ = _try_mate(first_cb, allow_grow=True)
            if _valid_for_dual_mapped(g_first):
                sp_first = g_first
        elif _is_clean_droplet(sp_second) and st_second:
            g_second, _ = _try_mate(second_cb, allow_grow=True)
            if _valid_for_dual_mapped(g_second):
                sp_second = g_second
        else:
            if st_first:
                g_first, _ = _try_mate(first_cb, allow_grow=True)
                if _valid_for_dual_mapped(g_first) and (sp_first is None or _spec_quality(g_first) > _spec_quality(sp_first)):
                    sp_first = g_first
            if not _is_clean_droplet(sp_first) and not _is_full_short_cb(sp_first, first_cb) and st_second:
                g_second, _ = _try_mate(second_cb, allow_grow=True)
                if _valid_for_dual_mapped(g_second) and (sp_second is None or _spec_quality(g_second) > _spec_quality(sp_second)):
                    sp_second = g_second

    def _canonical_tie_key(sp: ChemistrySpec) -> tuple:
        st_s = streams[sp.cb_stream] if isinstance(sp.cb_stream, int) else []
        a0 = sp.cb_spans[0][0] if sp.cb_spans else 0
        b0 = sp.cb_spans[0][1] if sp.cb_spans else 0
        top_cb = ""
        if st_s and b0 > a0:
            cnt = Counter(s[a0:b0] for s in st_s[:2000] if len(s) >= b0)
            if not cnt:
                cnt = Counter(s[a0:b0] for s in st_s if len(s) >= b0)
            if cnt:
                top_cb = cnt.most_common(1)[0][0]
        return (tuple(sp.cb_spans), sp.umi_span or (-1, -1), top_cb)

    cands = [sp for sp in (sp_first, sp_second) if sp is not None]
    if cands:
        if len(cands) == 2:
            q0, q1 = _spec_quality(cands[0]), _spec_quality(cands[1])
            if q0 != q1:
                return cands[0] if q0 > q1 else cands[1]
            return cands[0] if _canonical_tie_key(cands[0]) <= _canonical_tie_key(cands[1]) else cands[1]
        return cands[0]

    # Neither mate carries a multi-cell droplet barcode: check Smart-seq3 5'-UMI tag symmetrically across both mates.
    ss3_hits = []
    for tag_s_idx in (0, 1):
        ss3 = _detect_5p_umi_tag(streams[tag_s_idx])
        if ss3 is not None:
            ss3_hits.append((ss3, tag_s_idx))
    if ss3_hits:
        ss3_hits.sort(key=lambda x: (-len(x[0][0]), x[0][0], x[0][2]))
        (tag_s, u_len, sp_s), tag_s_idx = ss3_hits[0]
        return ChemistrySpec(
            mode="smartseq3_umi", cb_stream=None, cdna_stream=tag_s_idx,
            cb_spans=[], umi_span=(len(tag_s), len(tag_s) + u_len),
            cb_len=0, umi_len=u_len, anchor_seq=f"{tag_s}|{sp_s}",
            pilot_reads=len(streams[0]), map_rates=map_rates,
        )

    for cand_s in (first_cb, second_cb):
        L_dt = min(med_lens[cand_s], 90)
        dt_cb = _find_oligo_dt_tail(streams[cand_s], L_dt)
        if dt_cb is not None and med_lens[cand_s] >= 60:
            H_all, _ = _pos_entropy_and_cov(streams[cand_s], L_dt)
            if sum(1 for h in H_all[:dt_cb] if h >= 1.2) < 10 and sum(1 for h in H_all[dt_cb:] if h >= 1.2) >= 10:
                return _without_barcode(streams, map_rates)
    if len(stream_scores) == 2 and min(stream_scores) > 0.40:
        return _without_barcode(streams, map_rates)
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
    if _oligo_run(streams[bio_idx_err], med_lens[bio_idx_err]) >= 10:
        raise UnresolvedChemistryError(
            "VERNIER detected a fixed-oligo / short-tag biological mate with no cell barcode (cb_len=0).",
            status="atac_or_short_tag_only",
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
