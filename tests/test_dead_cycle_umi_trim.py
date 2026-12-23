"""Regression tests for _trim_umi_span_pcr_dup() with dead sequencing cycles ('N')."""
from __future__ import annotations

from pathlib import Path
import random

from vernier import Vernier
from vernier.chemistry import _trim_umi_span_pcr_dup


def _make_mini_genome(tmp_path: Path):
    rng = random.Random(2026)
    bases = "ACGT"

    def rseq(n: int) -> str:
        return "".join(bases[rng.randrange(4)] for _ in range(n))

    c1 = list(rseq(3000))
    c1[550:552] = list("GT")
    c1[948:950] = list("AG")
    c1[1150:1152] = list("GT")
    c1[1548:1550] = list("AG")
    c1_s = "".join(c1)

    c2 = list(rseq(2500))
    c2[500:502] = list("GT")
    c2[898:900] = list("AG")
    c2_s = "".join(c2)

    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    fa.write_text(f">chrA\n{c1_s}\n>chrB\n{c2_s}\n")
    gtf.write_text(
        'chrA\tsim\texon\t401\t550\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrA\tsim\texon\t951\t1150\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrA\tsim\texon\t1551\t1750\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrB\tsim\texon\t301\t500\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
        'chrB\tsim\texon\t901\t1150\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
    )
    g1_tx = c1_s[400:550] + c1_s[950:1150] + c1_s[1550:1750]
    g2_tx = c2_s[300:500] + c2_s[900:1150]
    return fa, gtf, g1_tx, g2_tx


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def _make_well_separated_strings(rng: random.Random, count: int, length: int, min_dist: int = 3) -> list[str]:
    bases = "ACGT"
    out: list[str] = []
    while len(out) < count:
        cand = "".join(bases[rng.randrange(4)] for _ in range(length))
        if all(_hamming(cand, prev) >= min_dist for prev in out):
            out.append(cand)
    return out


def _sim_pcr_dup_pairs(
    *,
    grow_right: bool,
    umi_len: int,
    noise_len: int,
    dead_offsets: tuple[int, ...] = (),
    dead_noise_offsets: tuple[int, ...] = (),
    all_n_noise: bool = False,
    seed: int = 202604,
):
    rng = random.Random(seed)
    bases = "ACGT"

    def rseq(n: int) -> str:
        return "".join(bases[rng.randrange(4)] for _ in range(n))

    cbs = [rseq(16) for _ in range(30)]
    st_cb: list[str] = []
    st_cdna: list[str] = []
    for cb in cbs:
        for _ in range(8):
            umi = list(rseq(umi_len))
            for off in dead_offsets:
                umi[off] = "N"
            umi_s = "".join(umi)
            cdna = rseq(90)
            for _ in range(4):
                if all_n_noise:
                    noise = ["N"] * noise_len
                else:
                    noise = list(rseq(noise_len))
                for noff in dead_noise_offsets:
                    noise[noff] = "N"
                noise_s = "".join(noise)
                if grow_right:
                    r1 = cb + umi_s + noise_s
                else:
                    r1 = noise_s + umi_s + cb
                st_cb.append(r1)
                st_cdna.append(cdna)

    if grow_right:
        cb_spans = [(0, 16)]
        u0, u1 = 16, 16 + umi_len + noise_len
    else:
        cb_spans = [(noise_len + umi_len, noise_len + umi_len + 16)]
        u0, u1 = 0, noise_len + umi_len
    return st_cb, st_cdna, cb_spans, u0, u1


def test_dead_cycle_inside_umi_does_not_truncate_grow_right():
    # Untrimmed R1: 16 bp CB + 12 bp UMI (dead cycle 'N' at offset 6) + 40 bp de-phased noise
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=40, dead_offsets=(6,), seed=101
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (16, 28), f"Expected full 12-bp UMI (16, 28), got {got}"


def test_dead_cycle_inside_umi_does_not_truncate_grow_left():
    # Symmetric layout: 40 bp noise + 12 bp UMI (dead cycle 'N' at offset 5 from UMI start) + 16 bp CB
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=40, dead_offsets=(5,), seed=202
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (40, 52), f"Expected full 12-bp UMI (40, 52), got {got}"


def test_trailing_dead_cycle_on_clean_r1_trims_consistently():
    # Clean 28-bp R1 (no trailing noise) with dead cycle at the final UMI base (offset 11)
    # trims to (16, 27), matching the with-noise boundary so native umi_is_valid keeps reads.
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=0, dead_offsets=(11,), seed=303
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (16, 27), f"Expected trailing dead cycle to trim to (16, 27), got {got}"

    st_cb_n, st_cdna_n, cb_spans_n, u0_n, u1_n = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=20, dead_offsets=(11,), seed=303
    )
    got_n = _trim_umi_span_pcr_dup(st_cb_n, st_cdna_n, cb_spans_n, u0_n, u1_n)
    assert got_n == got, f"Boundary discontinuity: without noise {got} vs with noise {got_n}"


def test_leading_dead_cycle_on_clean_grow_left_trims_consistently():
    # Mirror case: clean grow-left read (no leading noise) with dead cycle at offset 0 trims to (1, 12)
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=0, dead_offsets=(0,), seed=304
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (1, 12), f"Expected leading dead cycle to trim to (1, 12), got {got}"

    st_cb_n, st_cdna_n, cb_spans_n, u0_n, u1_n = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=20, dead_offsets=(0,), seed=304
    )
    got_n = _trim_umi_span_pcr_dup(st_cb_n, st_cdna_n, cb_spans_n, u0_n, u1_n)
    assert got_n == (21, 32), f"Expected leading dead cycle with noise to trim to (21, 32), got {got_n}"


def test_trailing_all_n_tail_trims_to_umi_end():
    # 16 bp CB + 12 bp UMI + 20x'N' tail (all tail positions have tot[k] == 0)
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=20, all_n_noise=True, seed=305
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (16, 28), f"Trailing all-'N' tail was not trimmed: {got}"


def test_leading_all_n_tail_trims_to_umi_start():
    # Symmetric mirror: 20x'N' leading tail + 12 bp UMI + 16 bp CB
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=20, all_n_noise=True, seed=306
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (20, 32), f"Leading all-'N' tail was not trimmed: {got}"


def test_empty_check_window_preserves_span():
    # When every position in the anchor check window has tot[k] == 0, return (u0, u1) without NaN warnings.
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=0, dead_offsets=(4, 5, 6, 7), seed=307
    )
    assert _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1) == (u0, u1)

    st_cb_l, st_cdna_l, cb_spans_l, u0_l, u1_l = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=0, dead_offsets=(4, 5, 6, 7), seed=308
    )
    assert _trim_umi_span_pcr_dup(st_cb_l, st_cdna_l, cb_spans_l, u0_l, u1_l) == (u0_l, u1_l)


def test_dead_cycle_at_first_noise_base_does_not_extend_umi():
    # Boundary case: 'N' at the first noise position (offset umi_len) followed by random noise
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=40, dead_noise_offsets=(0,), seed=405
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (16, 28), f"Dead noise base leaked into trimmed UMI span: {got}"


def test_normal_dephased_polyt_without_dead_cycles_trims_exact_boundary():
    # Symmetric opposite control: normal untrimmed NovaSeq R1 with no dead cycles trims cleanly at 12 bp
    st_cb, st_cdna, cb_spans, u0, u1 = _sim_pcr_dup_pairs(
        grow_right=True, umi_len=12, noise_len=40, dead_offsets=(), seed=505
    )
    got = _trim_umi_span_pcr_dup(st_cb, st_cdna, cb_spans, u0, u1)
    assert got == (16, 28)

    st_cb_l, st_cdna_l, cb_spans_l, u0_l, u1_l = _sim_pcr_dup_pairs(
        grow_right=False, umi_len=12, noise_len=40, dead_offsets=(), seed=606
    )
    got_l = _trim_umi_span_pcr_dup(st_cb_l, st_cdna_l, cb_spans_l, u0_l, u1_l)
    assert got_l == (40, 52)


def test_end_to_end_trailing_n_tail_quantifies_normally(tmp_path: Path):
    # 16 bp CB + 12 bp UMI + 20x'N': _pos_entropy_and_cov scores all-'N' as H = 2.0,
    # so _trim_umi_span_pcr_dup must trim the candidate (16, 48) span down to (16, 28).
    fa, gtf, g1_tx, g2_tx = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(701)
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)
    tail = "N" * 20
    r1_lines: list[str] = []
    r2_lines: list[str] = []
    for ci, cb in enumerate(cbs):
        umis = _make_well_separated_strings(rng, 8, 12, min_dist=3)
        for mi, umi in enumerate(umis):
            tx = g1_tx if (ci + mi) % 2 == 0 else g2_tx
            off = (mi * 47) % (len(tx) - 90)
            r2 = tx[off : off + 90]
            for dup in range(3):
                r1 = cb + umi + tail
                r1_lines.append(f"@t{ci}_{mi}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                r2_lines.append(f"@t{ci}_{mi}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")
    p1, p2 = tmp_path / "trail_n_1.fq", tmp_path / "trail_n_2.fq"
    p1.write_text("".join(r1_lines))
    p2.write_text("".join(r2_lines))

    sp = v.detect_chemistry([p1, p2])
    assert sp.cb_spans == [(0, 16)] and sp.umi_span == (16, 28) and sp.umi_len == 12, sp.to_dict()
    ad = v.map_and_quantify([p1, p2], chemistry=sp)
    assert ad.n_obs == 25, f"Expected 25 cells, got {ad.n_obs}"
    assert abs(float(ad.X.sum()) - 200.0) < 0.05, f"Expected ~200.0 UMIs, got {float(ad.X.sum())}"


def test_end_to_end_file_wide_dead_last_umi_base_quantifies_normally(tmp_path: Path):
    # Clean 28-bp R1 with pos 27 == 'N' across all reads: must trim to (16, 27)
    # so native umi_is_valid retains every read instead of dropping the whole library.
    fa, gtf, g1_tx, g2_tx = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(702)
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)
    r1_lines: list[str] = []
    r2_lines: list[str] = []
    for ci, cb in enumerate(cbs):
        umis11 = _make_well_separated_strings(rng, 8, 11, min_dist=3)
        for mi, umi11 in enumerate(umis11):
            tx = g1_tx if (ci + mi) % 2 == 0 else g2_tx
            off = (mi * 47) % (len(tx) - 90)
            r2 = tx[off : off + 90]
            for dup in range(3):
                r1 = cb + umi11 + "N"
                r1_lines.append(f"@d{ci}_{mi}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                r2_lines.append(f"@d{ci}_{mi}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")
    p1, p2 = tmp_path / "dead_last_1.fq", tmp_path / "dead_last_2.fq"
    p1.write_text("".join(r1_lines))
    p2.write_text("".join(r2_lines))

    sp = v.detect_chemistry([p1, p2])
    assert sp.cb_spans == [(0, 16)] and sp.umi_span == (16, 27) and sp.umi_len == 11, sp.to_dict()
    ad = v.map_and_quantify([p1, p2], chemistry=sp)
    assert ad.n_obs == 25, f"Expected 25 cells, got {ad.n_obs}"
    assert abs(float(ad.X.sum()) - 200.0) < 0.05, f"Expected ~200.0 UMIs, got {float(ad.X.sum())}"


def test_end_to_end_tile_local_interior_dead_cycle_recovers_full_umi(tmp_path: Path):
    # First 10,000 reads (head pilot tile) have a dead cycle ('N') at UMI offset 6 (pos 22);
    # subsequent clean reads carry valid 12-bp UMIs sharing 6-bp prefixes in pairs.
    # Truncating to (16, 22) leaves pos 22 outside umi_span (so head-tile reads pass
    # umi_is_valid on a 6-bp UMI) and collapses clean pairs sharing a 6-bp prefix.
    # With interior dead-cycle bridging, umi_span stays (16, 28): head-tile reads carry
    # 'N' inside umi_span and are excluded by umi_is_valid, while the 200 clean downstream
    # molecules resolve on the full 12-bp UMI.
    fa, gtf, g1_tx, g2_tx = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(703)
    bases = "ACGT"
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)
    loci = [
        g1_tx[0:90],
        g1_tx[120:210],
        g1_tx[240:330],
        g1_tx[360:450],
        g2_tx[0:90],
        g2_tx[120:210],
    ]
    r1_lines: list[str] = []
    r2_lines: list[str] = []

    # Head tile: 25 cells * 100 molecules * 4 PCR dups = 10,000 reads (covers default max_pilot_reads=10000).
    for ci, cb in enumerate(cbs):
        for mi in range(100):
            umi = "".join(bases[rng.randrange(4)] for _ in range(12))
            umi_dead = umi[:6] + "N" + umi[7:]
            r2 = loci[(ci + mi) % len(loci)]
            for dup in range(4):
                noise = "".join(bases[rng.randrange(4)] for _ in range(40))
                r1 = cb + umi_dead + noise
                r1_lines.append(f"@h{ci}_{mi}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                r2_lines.append(f"@h{ci}_{mi}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")

    # Clean downstream tile: 25 cells * 4 pairs * 2 molecules/pair = 200 distinct molecules (3x PCR dup).
    for ci, cb in enumerate(cbs):
        prefixes = _make_well_separated_strings(rng, 4, 6, min_dist=3)
        for pi, pref in enumerate(prefixes):
            r2 = loci[(ci + pi) % len(loci)]
            for si, suf in enumerate(("AAAAAA", "CCCCCC")):
                umi = pref + suf
                for dup in range(3):
                    noise = "".join(bases[rng.randrange(4)] for _ in range(40))
                    r1 = cb + umi + noise
                    r1_lines.append(f"@c{ci}_{pi}_{si}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                    r2_lines.append(f"@c{ci}_{pi}_{si}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")

    p1, p2 = tmp_path / "tile_dead_1.fq", tmp_path / "tile_dead_2.fq"
    p1.write_text("".join(r1_lines))
    p2.write_text("".join(r2_lines))

    sp = v.detect_chemistry([p1, p2])
    assert sp.pilot_reads == 10000, f"Expected pilot capped inside head tile, got {sp.pilot_reads}"
    assert sp.cb_spans == [(0, 16)] and sp.umi_span == (16, 28) and sp.umi_len == 12, sp.to_dict()
    ad = v.map_and_quantify([p1, p2], chemistry=sp)
    assert ad.n_obs == 25, f"Expected 25 cells, got {ad.n_obs}"
    assert abs(float(ad.X.sum()) - 200.0) < 0.05, f"Expected ~200.0 full-UMI molecules, got {float(ad.X.sum())}"


def test_end_to_end_file_wide_interior_dead_umi_cycle_recovers_live_molecules(tmp_path: Path):
    """File-wide 100% 'N' interior UMI cycle (cycle 5 of 12-bp UMI) must be skipped before umi_is_valid
    so all clean molecules recover on the remaining 11 live cycles, while sporadic 'N' bases on live cycles
    remain rejected."""
    fa, gtf, g1_tx, g2_tx = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(709)
    bases = "ACGT"
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)
    loci = [g1_tx[0:90], g1_tx[120:210], g1_tx[240:330], g1_tx[360:450], g2_tx[0:90], g2_tx[120:210]]
    r1_lines: list[str] = []
    r2_lines: list[str] = []

    for ci, cb in enumerate(cbs):
        umis = _make_well_separated_strings(rng, 10, 12, min_dist=4)
        for mi, umi in enumerate(umis):
            umi_fw = umi[:5] + "N" + umi[6:]
            r2 = loci[(ci + mi) % len(loci)]
            for dup in range(3):
                noise = "".join(bases[rng.randrange(4)] for _ in range(40))
                r1 = cb + umi_fw + noise
                r1_lines.append(f"@m{ci}_{mi}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                r2_lines.append(f"@m{ci}_{mi}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")
        bad_umis = _make_well_separated_strings(rng, 2, 12, min_dist=4)
        for bi, bu in enumerate(bad_umis):
            umi_bad = bu[:2] + "N" + bu[3:5] + "N" + bu[6:]
            r2 = loci[(ci + bi + 3) % len(loci)]
            for dup in range(2):
                noise = "".join(bases[rng.randrange(4)] for _ in range(40))
                r1 = cb + umi_bad + noise
                r1_lines.append(f"@b{ci}_{bi}_{dup}\n{r1}\n+\n{'I' * len(r1)}\n")
                r2_lines.append(f"@b{ci}_{bi}_{dup}\n{r2}\n+\n{'I' * len(r2)}\n")

    p1, p2 = tmp_path / "fw_interior_dead_1.fq", tmp_path / "fw_interior_dead_2.fq"
    p1.write_text("".join(r1_lines))
    p2.write_text("".join(r2_lines))

    sp = v.detect_chemistry([p1, p2])
    assert sp.cb_spans == [(0, 16)] and sp.umi_span == (16, 28) and sp.umi_len == 12, sp.to_dict()
    ad = v.map_and_quantify([p1, p2], chemistry=sp)
    assert ad.n_obs == 25, f"Expected 25 cells, got {ad.n_obs}"
    assert abs(float(ad.X.sum()) - 250.0) < 0.5, f"Expected ~250 live molecules (rejecting 50 sporadic-N reads), got {float(ad.X.sum())}"
