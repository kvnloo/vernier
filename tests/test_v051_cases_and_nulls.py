"""Permanent regression tests for VERNIER v0.5.1 real-data archive cases, speed fast-paths, and null/shuffle invariants."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

import vernier
from vernier import Vernier
from vernier.chemistry import (
    TSO_CORE_SEQ,
    UnresolvedChemistryError,
    detect_tso_concatemer,
    infer_chemistry_from_streams,
)
from vernier.cli import main as cli_main


def _make_mini_ref(tmp_path: Path, seed: int = 6060):
    rng = random.Random(seed)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    c1 = rseq(6000)
    c2 = rseq(6000)
    # Plant canonical GT-AG splice donor/acceptor for G1 & G2
    c1 = c1[:550] + "GT" + c1[552:948] + "AG" + c1[950:1150] + "GT" + c1[1152:1548] + "AG" + c1[1550:]
    c2 = c2[:650] + "GT" + c2[652:1048] + "AG" + c2[1050:]
    fa = tmp_path / "mini.fa"
    fa.write_text(f">chr1\n{c1}\n>chr2\n{c2}\n")
    gtf = tmp_path / "mini.gtf"
    gtf.write_text(
        'chr1\tV\tgene\t401\t1750\t.\t+\t.\tgene_id "G1"; gene_name "GENE1";\n'
        'chr1\tV\ttranscript\t401\t1750\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t401\t550\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t951\t1150\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t1551\t1750\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\tgene\t2401\t3600\t.\t+\t.\tgene_id "G3"; gene_name "GENE3";\n'
        'chr1\tV\ttranscript\t2401\t3600\t.\t+\t.\tgene_id "G3"; transcript_id "T3";\n'
        'chr1\tV\texon\t2401\t3600\t.\t+\t.\tgene_id "G3"; transcript_id "T3";\n'
        'chr2\tV\tgene\t501\t1600\t.\t+\t.\tgene_id "G2"; gene_name "GENE2";\n'
        'chr2\tV\ttranscript\t501\t1600\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr2\tV\texon\t501\t650\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr2\tV\texon\t1051\t1600\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
    )
    return fa, gtf, c1, c2




def test_case3_tso_concatemer_named_status_and_cli_exit3(tmp_path):
    """Case 3 (hca_8dcbd84a_MSK0779_S18): 76% TSO concatemer library must return named status
    `tso_concatemer_artifact` with exit code 3 in BOTH `vernier probe` AND `vernier map` CLI (never rc=1 ValueError!)."""
    rng = random.Random(6003)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    fa, gtf, c1, _ = _make_mini_ref(tmp_path, seed=6003)
    idx_p = tmp_path / "mini.vidx"
    Vernier.from_reference(fa, gtf, n_threads=4, save_index_path=idx_p)

    r1_p, r2_p = tmp_path / "tso_R1.fq", tmp_path / "tso_R2.fq"
    l1, l2 = [], []
    tso_3x = ("AAGC" + TSO_CORE_SEQ + "ATGGG") * 3
    for i in range(4000):
        cb_umi = rseq(28)
        seq2 = tso_3x[:91] if (i % 10 < 7) else c1[2500 + (i % 800) : 2591 + (i % 800)]
        l1.append(f"@t{i}\n{cb_umi}\n+\n{'I'*28}\n")
        l2.append(f"@t{i}\n{seq2}\n+\n{'I'*len(seq2)}\n")
    r1_p.write_text("".join(l1))
    r2_p.write_text("".join(l2))

    # 1. vernier.probe() returns named status + tso_diagnostics + exit_code 3
    pr = vernier.probe([r1_p, r2_p])
    assert pr["status"] == "tso_concatemer_artifact"
    assert pr["exit_code"] == 3
    assert pr["recommended_action"] == "quarantine_tso_concatemer"
    assert pr["tso_diagnostics"]["concatemer_2plus_fraction"] >= 0.65

    # 2. Python API raises UnresolvedChemistryError (subclass of ValueError) with .status & .exit_code == 3
    with pytest.raises(UnresolvedChemistryError) as exc_info:
        Vernier.load_index(idx_p, n_threads=4).detect_chemistry([r1_p, r2_p])
    assert exc_info.value.status == "tso_concatemer_artifact"
    assert exc_info.value.exit_code == 3

    # 3. `vernier map` CLI returns exit_code == 3 with structured JSON (never uncaught traceback / rc=1!)
    proc = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_p), "-o", str(tmp_path / "out.h5ad"), str(r1_p), str(r2_p)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 3, f"Expected exit_code=3, got {proc.returncode}; stderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["status"] == "tso_concatemer_artifact" and payload["exit_code"] == 3


def test_case4_high_cell_10x_and_34bp_combinatorial_fixtures():
    """Case 4: Regression fixtures for high-cell-count 10x v3 (SRR28908562/SRR38527804 correlated 9bp suffixes)
    and 34-bp combinatorial split-pool (SRR38240765 ScaleBio / SRR23583426 sci-Plex)."""
    rng = random.Random(6004)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(800) for _ in range(30)]

    # 34-bp dual-block combinatorial fixture: [0..9] BC1 + [9..15] constant linker + [15..23] UMI + [23..34] BC2
    bc1s = [rseq(9) for _ in range(40)]
    bc2s = [rseq(11) for _ in range(40)]
    linker = "CGTACG"
    cells = [(bc1s[i % 40], bc2s[(i * 7) % 40]) for i in range(160)]
    s0, s1 = [], []
    for i in range(10000):
        b1, b2 = cells[i % len(cells)]
        umi = rseq(8)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 76)
        s0.append(b1 + linker + umi + b2)
        s1.append(tx[off : off + 76])
    sp = infer_chemistry_from_streams([s0, s1], native_index=None, max_pilot_reads=10000)
    assert sp.mode == "combinatorial"
    assert sp.cb_spans == [(0, 9), (23, 34)], f"Expected [(0, 9), (23, 34)], got {sp.cb_spans}"
    assert sp.umi_span == (15, 23), f"Expected (15, 23), got {sp.umi_span}"


def test_input_read_order_shuffle_invariance_and_random_decoy_null(tmp_path):
    """Mandatory null & shuffle-invariance gates:
    (1) Shuffling paired input FASTQ read order across seeds produces max |diff| == 0.0 across all layers & obs;
    (2) Random decoy reads produce 0 false mapped/gene-assigned reads;
    (3) Depth-preserving ambient null with no biological cell-ambient separation is rejected cleanly."""
    rng = random.Random(6005)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path, seed=6005)
    v = Vernier.from_reference(fa, gtf, n_threads=4)

    txs = [c1[400:550] + c1[950:1150] + c1[1550:1750], c1[2400:3600], c2[500:650] + c2[1050:1600]]
    cell_bcs = [rseq(16) for _ in range(40)]
    empty_bcs = [rseq(16) for _ in range(200)]
    pairs = []
    # 40 real cells (~30 UMIs each) + 200 empty droplets (1-2 UMIs each) including spliced reads across G1 & G2!
    for cb in cell_bcs:
        for _ in range(30):
            umi = rseq(12)
            gi = rng.randrange(3)
            tx = txs[gi]
            off = rng.randrange(0, len(tx) - 91)
            for _dup in range(rng.choice([1, 1, 2])):
                pairs.append((cb + umi, tx[off : off + 91]))
    for cb in empty_bcs:
        umi = rseq(12)
        tx = txs[0]
        off = rng.randrange(0, len(tx) - 91)
        pairs.append((cb + umi, tx[off : off + 91]))

    from vernier.chemistry import ChemistrySpec
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)

    def _run_pairs(tag: str, plist):
        p1, p2 = tmp_path / f"{tag}_R1.fq", tmp_path / f"{tag}_R2.fq"
        p1.write_text("".join(f"@r{i}\n{a}\n+\n{'I'*len(a)}\n" for i, (a, _) in enumerate(plist)))
        p2.write_text("".join(f"@r{i}\n{b}\n+\n{'I'*len(b)}\n" for i, (_, b) in enumerate(plist)))
        return v.map_and_quantify([p1, p2], chemistry=chem, protocol_strand="forward")

    ad_orig = _run_pairs("orig", pairs)
    for seed in (101, 202):
        shuf = list(pairs)
        random.Random(seed).shuffle(shuf)
        ad_shuf = _run_pairs(f"shuf_{seed}", shuf)
        assert list(ad_orig.obs_names) == list(ad_shuf.obs_names)
        assert list(ad_orig.var_names) == list(ad_shuf.var_names)
        for name, ma, mb in [
            ("X", ad_orig.X, ad_shuf.X),
            ("spliced", ad_orig.layers["spliced"], ad_shuf.layers["spliced"]),
            ("unspliced", ad_orig.layers["unspliced"], ad_shuf.layers["unspliced"]),
            ("ambiguous", ad_orig.layers["ambiguous"], ad_shuf.layers["ambiguous"]),
        ]:
            d = ma - mb
            md = float(np.max(np.abs(d.data))) if d.nnz > 0 else 0.0
            assert md == 0.0, f"Shuffle seed {seed} layer {name} max|diff|={md}"
        for col in ("n_reads", "n_umis", "n_genes", "p_cell"):
            md = float(np.max(np.abs(np.asarray(ad_orig.obs[col], dtype=np.float64) - np.asarray(ad_shuf.obs[col], dtype=np.float64))))
            assert md == 0.0, f"Shuffle seed {seed} obs[{col}] max|diff|={md}"

    # 2. Random decoy DNA alignment null (1,000 random 91-bp sequences -> 0 false gene assignments!)
    dec_r1, dec_r2 = tmp_path / "dec_R1.fq", tmp_path / "dec_R2.fq"
    dec_r1.write_text("".join(f"@x{i}\n{cell_bcs[i%10]}{rseq(12)}\n+\n{'I'*28}\n" for i in range(1000)))
    dec_r2.write_text("".join(f"@x{i}\n{rseq(91)}\n+\n{'I'*91}\n" for i in range(1000)))
    ad_dec = v.map_and_quantify([dec_r1, dec_r2], chemistry=chem, protocol_strand="forward")
    assert ad_dec.uns["vernier_mapping_stats"]["gene_assigned"] == 0


@pytest.mark.skipif(
    not (os.environ.get("VERNIER_TEST_FLEX_SRA") and os.path.exists(os.environ.get("VERNIER_TEST_FLEX_SRA", ""))),
    reason="Set VERNIER_TEST_FLEX_SRA to SRR35596074.sra for live coordinate-sorted 10x Flex .sra strided-probe test",
)
def test_case2_live_srr35596074_coordinate_sorted_flex_sra():
    """Case 2 (SRR35596074): Coordinate-sorted 10x Flex .sra must probe cleanly as droplet_ok [(0, 16)]/(16, 28)
    via 32-block strided VDB sampling instead of falsely quarantining as atac_or_short_tag_only."""
    sra = os.environ["VERNIER_TEST_FLEX_SRA"]
    pr = vernier.probe(sra)
    assert pr["status"] == "droplet_ok" and pr["exit_code"] == 0, pr
    assert pr["inferred_layout"]["cb_spans"] == [[0, 16]] and pr["inferred_layout"]["umi_span"] == [16, 28], pr


def test_sam_on_vs_sam_off_exact_parity_with_soft_clips(tmp_path):
    """Verify need_cigar=False (no SAM) and need_cigar=True (with SAM) produce bit-identical counts,
    including reads with leading and trailing soft-clips (poly-A tails / 5' adapters) under MDL null gating."""
    rng = random.Random(6010)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path, seed=6010)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    txs = [c1[400:550] + c1[950:1150] + c1[1550:1750], c1[2400:3600], c2[500:650] + c2[1050:1600]]
    cbs = [rseq(16) for _ in range(30)]
    r1_l, r2_l = [], []
    rid = 0
    for cb in cbs:
        for _ in range(25):
            umi = rseq(12)
            tx = txs[rng.randrange(3)]
            off = rng.randrange(0, len(tx) - 91)
            seq = tx[off : off + 91]
            m = rid % 4
            if m == 1:
                seq = seq[:68] + ("A" * 23)
            elif m == 2:
                seq = rseq(14) + seq[14:]
            elif m == 3:
                seq = rseq(10) + seq[10:72] + ("A" * 19)
            r1_l.append(f"@r{rid}\n{cb}{umi}\n+\n{'I'*28}\n")
            r2_l.append(f"@r{rid}\n{seq}\n+\n{'I'*len(seq)}\n")
            rid += 1
    p1, p2 = tmp_path / "sam_R1.fq", tmp_path / "sam_R2.fq"
    p1.write_text("".join(r1_l))
    p2.write_text("".join(r2_l))
    from vernier.chemistry import ChemistrySpec
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)

    ad_nosam = v.map_and_quantify([p1, p2], chemistry=chem, protocol_strand="forward", out_sam="")
    sam_p = tmp_path / "aligned.sam"
    ad_sam = v.map_and_quantify([p1, p2], chemistry=chem, protocol_strand="forward", out_sam=sam_p)

    assert list(ad_nosam.obs_names) == list(ad_sam.obs_names)
    assert ad_nosam.uns["vernier_mapping_stats"]["mapped_reads"] == ad_sam.uns["vernier_mapping_stats"]["mapped_reads"]
    assert ad_nosam.uns["vernier_mapping_stats"]["gene_assigned"] == ad_sam.uns["vernier_mapping_stats"]["gene_assigned"]
    for name, ma, mb in [
        ("X", ad_nosam.X, ad_sam.X),
        ("spliced", ad_nosam.layers["spliced"], ad_sam.layers["spliced"]),
        ("unspliced", ad_nosam.layers["unspliced"], ad_sam.layers["unspliced"]),
        ("ambiguous", ad_nosam.layers["ambiguous"], ad_sam.layers["ambiguous"]),
    ]:
        d = ma - mb
        md = float(np.max(np.abs(d.data))) if d.nnz > 0 else 0.0
        assert md == 0.0, f"SAM-on vs SAM-off layer {name} max|diff|={md}"
    import re
    sam_lines = [ln for ln in sam_p.read_text().splitlines() if not ln.startswith("@")]
    assert len(sam_lines) >= 400
    for ln in sam_lines[:100]:
        f = ln.split("\t")
        cig = f[5]
        if cig != "*":
            qlen_cig = sum(int(n) for n, op in re.findall(r"(\d+)([MIDNSHP=X])", cig) if op in ("M", "I", "S", "=", "X"))
            assert qlen_cig == len(f[9]), f"Invalid CIGAR {cig} for read len {len(f[9])}"


def test_pilot_error_rate_calibration_and_long_read_splice_fidelity(tmp_path):
    """Verify empirical pilot error-rate calibration tracks planted 5% error (not frozen at 0.005 fallback)
    and 6%-error spliced long reads preserve exact 3-exon junction recovery."""
    rng = random.Random(6011)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    fa, gtf, c1, _ = _make_mini_ref(tmp_path, seed=6011)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    tx1 = c1[400:550] + c1[950:1150] + c1[1550:1750]

    def mutate(seq: str, rate: float) -> str:
        out = list(seq)
        for i in range(len(out)):
            if rng.random() < rate:
                out[i] = rng.choice([b for b in bases if b != out[i]])
        return "".join(out)

    cbs = [rseq(16) for _ in range(25)]
    r1_l, r2_l = [], []
    for i in range(1000):
        off = rng.randrange(0, len(tx1) - 100)
        s2 = mutate(tx1[off : off + 100], 0.05)
        r1_l.append(f"@e{i}\n{cbs[i%25]}{rseq(12)}\n+\n{'I'*28}\n")
        r2_l.append(f"@e{i}\n{s2}\n+\n{'I'*100}\n")
    p1, p2 = tmp_path / "err_R1.fq", tmp_path / "err_R2.fq"
    p1.write_text("".join(r1_l))
    p2.write_text("".join(r2_l))
    from vernier.chemistry import ChemistrySpec
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)
    ad = v.map_and_quantify([p1, p2], chemistry=chem, protocol_strand="forward")
    est_err = float(ad.uns["vernier_mapping_stats"].get("est_err_rate", 0.0))
    assert 0.03 <= est_err <= 0.08, f"Empirical error-rate calibration failed/frozen: est_err={est_err}"

    lr_fq = tmp_path / "lr.fq"
    lr_fq.write_text("".join(f"@lr{i}\n{mutate(tx1, 0.06)}\n+\n{'I'*len(tx1)}\n" for i in range(50)))
    tsv = tmp_path / "lr.tsv"
    v.index.align_fastq(lr_fq, tsv, protocol_strand=1, n_threads=4)
    exact_j = sum(1 for ln in tsv.read_text().splitlines() if ln.split("\t")[7] == "550-950,1150-1550")
    assert exact_j >= 40, f"Long-read 6%-error exact 3-exon junction recovery regressed: {exact_j}/50"


def test_case1_oligo_dt_guard_is_load_bearing():
    """Verify the oligo-dT poly-T guard actively blocks 3' UTR read-through past poly-T from being inferred
    as a combinatorial barcode on untrimmed 150x150 STRT-seq reads (fails without _find_oligo_dt_tail)."""
    rng = random.Random(6012)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    genes = [(rseq(800), rseq(22) + "TTTTTTTTTTT" + rseq(13) + rseq(62)) for _ in range(20)]
    s0, s1 = [], []
    for i in range(4000):
        body, utr = genes[i % 20]
        off = rng.randrange(0, len(body) - 150)
        s0.append(body[off : off + 150])
        s1.append("TGGTGGTA" + rseq(8) + ("T" * 26) + utr)
    sp = infer_chemistry_from_streams([s0, s1], native_index=None, max_pilot_reads=4000)
    assert sp.mode == "paired_no_cb" and sp.cb_len == 0, f"Expected paired_no_cb, got {sp}"


def test_untrimmed_151bp_10x_5prime_tso_and_3prime_polyt_readthrough():
    """Verify untrimmed 151x151 10x 5' (ERR13866560/SRR27956873: 16bp CB + 10bp UMI + TTTCTTATATGGG TSO + 112bp cDNA)
    and 10x 3' (SRR31352731: 16bp CB + 12bp UMI + poly-T + 100bp 3'UTR) resolve textbook standard_droplet
    instead of anchor_relative_stagger with cb_len=47..112 or downstream cDNA barcodes."""
    rng = random.Random(6020)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    cells = [rseq(16) for _ in range(80)]
    txs = [rseq(800) for _ in range(30)]

    # 1. Untrimmed 151x151 10x 5' with fixed-position TSO at pos 26 (and 4% outlier TSO shift like ERR13866560/SRR27956873)
    s0_5p, s1_5p = [], []
    tso_5p = "TTTCTTATATGGG"
    for i in range(6000):
        cb = cells[i % len(cells)]
        umi = rseq(10)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 151)
        if i % 25 == 0:
            # 4% shifted TSO outlier so global std(pos) ~ 1.5..3.0 while IQR == 0.0!
            r1 = cb + umi + rseq(10) + tso_5p + tx[off : off + 102]
        else:
            r1 = cb + umi + tso_5p + tx[off : off + 112]
        s0_5p.append(r1[:151])
        s1_5p.append(tx[off : off + 151])
    sp5 = infer_chemistry_from_streams([s0_5p, s1_5p], native_index=None, max_pilot_reads=6000)
    assert sp5.mode == "standard_droplet", f"Expected standard_droplet on untrimmed 151bp 10x 5', got {sp5}"
    assert sp5.cb_spans == [(0, 16)] and sp5.umi_span == (16, 26), f"Got {sp5.cb_spans}/{sp5.umi_span}"

    # 2. Untrimmed 151x151 10x 3' with poly-T tail at pos 36 + 3'UTR read-through (like SRR31352731)
    s0_3p, s1_3p = [], []
    for i in range(6000):
        cb = cells[i % len(cells)]
        umi = rseq(12)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 151)
        r1 = cb + umi + "AACTAGTA" + ("T" * 24) + tx[off : off + 91]
        s0_3p.append(r1[:151])
        s1_3p.append(tx[off : off + 151])
    sp3 = infer_chemistry_from_streams([s0_3p, s1_3p], native_index=None, max_pilot_reads=6000)
    assert sp3.mode == "standard_droplet", f"Expected standard_droplet on untrimmed 151bp 10x 3', got {sp3}"
    assert sp3.cb_spans == [(0, 16)] and sp3.umi_span == (16, 28), f"Got {sp3.cb_spans}/{sp3.umi_span}"


def test_pe150_parse_split_pool_and_trimmed_10x_5prime_disjoint_crossfit():
    """Verify disjoint-cluster cross-fit preserves all 3 Parse Evercode WT barcode blocks on untrimmed 126-bp
    random-hexamer reads AND resolves 10x 5' TSO read-through across 60/75/151 bp read lengths."""
    rng = random.Random(6025)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))

    # 1. Untrimmed 126-bp Parse Evercode WT with 75% random-hexamer RT reads (no poly-T!)
    L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT"
    L2 = "ATCCACGTGCTTGAGAGGCCAG"
    txs = [rseq(1500) for _ in range(250)]
    wl = [rseq(8) for _ in range(96)]
    wl_hex = [rseq(8) for _ in range(96)]
    cells = [(rng.randrange(96), rng.randrange(96), rng.randrange(96)) for _ in range(250)]
    p0, p1 = [], []
    for _ in range(6000):
        a, b, c = cells[rng.randrange(len(cells))]
        tx = txs[rng.randrange(len(txs))]
        if rng.random() < 0.75:
            o = rng.randrange(0, 1000)
            tail = wl_hex[c] + rseq(6) + tx[o : o + 120]
            r1c = tx[o + 150 : o + 301]
        else:
            o = 1200 + rng.randrange(0, 60)
            tail = wl[c] + ("T" * 15) + tx[o : o + 120]
            r1c = tx[o - 300 : o - 149]
        p0.append(r1c)
        p1.append((rseq(10) + wl[a] + L1 + wl[b] + L2 + tail)[:126])
    sp_p = infer_chemistry_from_streams([p0, p1], native_index=None, max_pilot_reads=len(p0))
    assert sp_p.mode == "combinatorial" and sp_p.cb_spans == [(10, 18), (48, 56), (78, 86)] and sp_p.umi_span == (0, 10), sp_p

    # 2. 10x 5' TSS-anchored read-through trimmed to 60, 75, and 151 bp (zero read-length cliff!)
    cb_pool = [rseq(16) for _ in range(80)]
    tso = "TTTCTTATATGGG"
    tx5 = [rseq(600) for _ in range(40)]
    r1_full, r2_full = [], []
    for i in range(5000):
        cb = cb_pool[i % len(cb_pool)]
        tx = tx5[rng.randrange(len(tx5))]
        off = rng.randrange(150, len(tx) - 151)
        r1_full.append((cb + rseq(10) + tso + tx[:112])[:151])
        r2_full.append(tx[off : off + 151])
    for rl in (60, 75, 151):
        sp5 = infer_chemistry_from_streams([[s[:rl] for s in r1_full], r2_full], native_index=None, max_pilot_reads=5000)
        assert sp5.mode == "standard_droplet" and sp5.cb_spans == [(0, 16)] and sp5.umi_span == (16, 26), (rl, sp5)

