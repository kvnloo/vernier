"""Permanent regression tests for VERNIER v0.5.2 blind layout & probe fixes."""
from __future__ import annotations
from vernier import probe

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

import vernier
from vernier import ChemistrySpec, UnresolvedChemistryError, Vernier
from vernier.chemistry import infer_chemistry


def _make_mini_genome(tmp_path: Path):
    rng = random.Random(2026052)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    c1 = list(rseq(3000))
    c1[550:552] = list("GT")
    c1[948:950] = list("AG")
    c1_s = "".join(c1)
    c2 = list(rseq(2500))
    c2[500:502] = list("GT")
    c2[898:900] = list("AG")
    c2_s = "".join(c2)
    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    fa.write_text(f">chr1\n{c1_s}\n>chr2\n{c2_s}\n")
    gtf.write_text(
        'chr1\tsim\texon\t401\t550\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
        'chr1\tsim\texon\t951\t1450\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
        'chr2\tsim\texon\t301\t500\t.\t+\t.\tgene_id "G2"; gene_name "G2"; transcript_id "T2";\n'
        'chr2\tsim\texon\t901\t1400\t.\t+\t.\tgene_id "G2"; gene_name "G2"; transcript_id "T2";\n'
    )
    return fa, gtf, c1_s[400:550] + c1_s[950:1450], c2_s[300:500] + c2_s[900:1400]


def test_split_synthesized_16bp_cb_with_dinucleotide_junction(tmp_path: Path):
    """Split-synthesized 28x90 10x Multiome (737K-arc-v1) geometry: 7-bp left pool x 9-bp right pool at ~8k cells / 12k reads must recover [[0,16]]/[16,28] (v0.5.1 truncates to [[7,16]])."""
    rng = random.Random(2026052)
    r1_p, r2_p = tmp_path / "split_R1.fastq", tmp_path / "split_R2.fastq"
    # Mirrors real SRR16976508 (737K-arc-v1): ~2,200 7-bp left blocks x ~2,200 9-bp right blocks -> ~8,000 cells in 12,000 reads!
    # Every 8-bp contiguous window inside [7,16] predicts pos 7 at ~100% but collides across ~4 cells on [0,7], causing v0.5.1 to truncate to [[7,16]].
    # Mirrors SRR16976508 (737K-arc-v1): ~300 7-bp left blocks x ~300 9-bp right blocks -> 6,000 distinct 16-bp CBs
    # sampled randomly at ~1.4 reads/cell (every 8-bp contiguous half repeats ~35x across distinct cells while full 16-bp CBs repeat ~1.4x)!
    # Exact SRR16976508 737K-arc-v1 density: 2,200 left 7-mers x 2,200 right 9-mers -> 15,000 cells sampled in 10,000 reads!
    # In 10k reads, each 9-bp right block repeats ~4.5x across ~3 cells (so contiguous [8,16] locks onto [7,16] in v0.5.1!),
    # while v0.5.2's 2-strided 8-bp conditioning + 4-fold cross-fit resolves all 16 bases [[0,16]]/[16,28]!
    # 800 left 7-mers x 800 right 9-mers -> 40,000 distinct 16-bp CBs sampled in 10,000 reads (~1,150 full-CB pairs vs ~9,200 right-9-mer pairs):
    # v0.5.1's contiguous [8,16] window locks onto [[7,16]] (truncating 7 bp), while v0.5.2's 2-strided + 4-fold cross-fit recovers [[0,16]]/[16,28]!
    left7 = ["".join(rng.choices("ACGT", k=7)) for _ in range(400)]
    right9 = ["".join(rng.choices("ACGT", k=9)) for _ in range(400)]
    cells = [left7[rng.randrange(400)] + right9[rng.randrange(400)] for _ in range(50000)]
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for idx in range(10000):
            cb = rng.choice(cells)
            umi = "".join(rng.choices("ACGT", k=12))
            cdna = "".join(rng.choices("ACGT", k=90))
            f1.write(f"@r{idx}\n{cb}{umi}\n+\n{'I'*28}\n")
            f2.write(f"@r{idx}\n{cdna}\n+\n{'I'*90}\n")
    res = probe([str(r1_p), str(r2_p)])
    assert res["status"] == "droplet_ok", res
    assert res["inferred_layout"]["cb_spans"] == [[0, 16]], res["inferred_layout"]
    assert res["inferred_layout"]["umi_span"] == [16, 28], res["inferred_layout"]


def test_dropseq_and_celseq2_trailing_dead_n_cycles_clipped(tmp_path: Path):
    """Trailing dead ('N') cycles on Drop-seq (12 CB + 8 UMI + 12xN) and CEL-Seq2-like
    (6 UMI + 8 CB + 18xN) must be clipped cleanly even with zero PCR duplicates in pilot."""
    rng = random.Random(20262)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(600) for _ in range(30)]

    # Drop-seq: 12 bp CB + 8 bp UMI + 12 trailing 'N' (no PCR duplicates -> n_pairs_dup == 0)
    cbs12 = [rseq(12) for _ in range(150)]
    l1, l2 = [], []
    for i in range(2500):
        cb = cbs12[i % 150]
        umi = rseq(8)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 64)
        l1.append(f"@d{i}\n{cb}{umi}{'N'*12}\n+\n{'I'*20}{'#'*12}\n")
        l2.append(f"@d{i}\n{tx[off:off+64]}\n+\n{'I'*64}\n")
    dp1, dp2 = tmp_path / "dropseq_dead_1.fq", tmp_path / "dropseq_dead_2.fq"
    dp1.write_text("".join(l1))
    dp2.write_text("".join(l2))

    sp_d = infer_chemistry([dp1, dp2])
    assert sp_d.cb_spans == [(0, 12)] and sp_d.umi_span == (12, 20), sp_d.to_dict()
    pr_d = vernier.probe([dp1, dp2])
    assert pr_d["exit_code"] == 0
    assert pr_d["inferred_layout"]["cb_spans"] == [[0, 12]]
    assert pr_d["inferred_layout"]["umi_span"] == [12, 20]
    assert pr_d["inferred_layout"]["dead_cycles"]["R1"] == list(range(20, 32))

    # CEL-Seq2-like: 6 bp UMI + 8 bp CB + 18 trailing 'N'
    cbs8 = [rseq(8) for _ in range(80)]
    c1, c2 = [], []
    for i in range(2500):
        cb = cbs8[i % 80]
        umi = rseq(6)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 64)
        c1.append(f"@c{i}\n{umi}{cb}{'N'*18}\n+\n{'I'*14}{'#'*18}\n")
        c2.append(f"@c{i}\n{tx[off:off+64]}\n+\n{'I'*64}\n")
    cp1, cp2 = tmp_path / "celseq_dead_1.fq", tmp_path / "celseq_dead_2.fq"
    cp1.write_text("".join(c1))
    cp2.write_text("".join(c2))
    sp_c = infer_chemistry([cp1, cp2])
    assert sp_c.cb_spans == [(6, 14)] and sp_c.umi_span == (0, 6), sp_c.to_dict()


def test_untrimmed_150bp_10x_5p_tss_cdna_does_not_steal_cb(tmp_path: Path):
    """Untrimmed 150x150 10x 5' with 13-bp TSO + clonal 5'-TSS cDNA read-through in [39,150] must recover [[0,16]]/[16,26] (v0.5.1 picked [[39,90]] or failed)."""
    rng = random.Random(2026053)
    r1_p, r2_p = tmp_path / "untrimmed5p_R1.fastq", tmp_path / "untrimmed5p_R2.fastq"
    tso = "TTTCTTATATGGG"
    # 12 clonal 5'-TSS cDNA sequences spanning [39,150] (> 36 bp unbounded cluster with stronger raw agreement than 200 cells!)
    tss_clones = ["".join(rng.choices("ACGT", k=111)) for _ in range(12)]
    cells = ["".join(rng.choices("ACGT", k=16)) for _ in range(200)]
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for idx in range(6000):
            cb = cells[idx % len(cells)]
            umi = "".join(rng.choices("ACGT", k=10))
            tss = tss_clones[idx % len(tss_clones)]
            r1 = cb + umi + tso + tss
            r2 = "".join(rng.choices("ACGT", k=150))
            f1.write(f"@r{idx}\n{r1}\n+\n{'I'*len(r1)}\n")
            f2.write(f"@r{idx}\n{r2}\n+\n{'I'*len(r2)}\n")
    res = probe([str(r1_p), str(r2_p)])
    assert res["status"] == "droplet_ok", res
    assert res["inferred_layout"]["cb_spans"] == [[0, 16]], res["inferred_layout"]
    assert res["inferred_layout"]["umi_span"] == [16, 26], res["inferred_layout"]


def test_long_read_unresolved_and_no_cb_exit_3_never_pseudobulk(tmp_path: Path):
    """Unbarcoded / unresolved long reads must raise UnresolvedChemistryError (CLI exit 3) on blind
    map_and_quantify rather than writing a 1-cell pseudobulk matrix or crashing with bare ValueError."""
    fa, gtf, g1_tx, g2_tx = _make_mini_genome(tmp_path)
    idx_p = tmp_path / "mini.vidx"
    v = Vernier.from_reference(fa, gtf, n_threads=2, save_index_path=idx_p)
    rng = random.Random(20264)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))

    # Case A: Long reads with no cell barcode (long_read_no_cb) -> detect_chemistry keeps long_read_no_cb,
    # but blind map_and_quantify / CLI map raises UnresolvedChemistryError (exit 3), unless allow_unbarcoded=True.
    lr_no_cb = tmp_path / "lr_no_cb.fq"
    lr_no_cb.write_text(
        "".join(f"@nb{i}\n{(g1_tx if i % 2 == 0 else g2_tx)}\n+\n{'I'*len(g1_tx if i % 2 == 0 else g2_tx)}\n" for i in range(120))
    )
    sp_nb = v.detect_chemistry([lr_no_cb])
    assert sp_nb.mode == "long_read_no_cb" and sp_nb.cb_len == 0

    with pytest.raises(UnresolvedChemistryError) as exc_nb:
        v.map_and_quantify([lr_no_cb])
    assert exc_nb.value.exit_code == 3

    out_h5 = tmp_path / "should_not_exist.h5ad"
    res_cli = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_p), "-o", str(out_h5), str(lr_no_cb)],
        capture_output=True, text=True,
    )
    assert res_cli.returncode == 3 and not out_h5.exists()
    assert json.loads(res_cli.stdout)["exit_code"] == 3

    # Explicit opt-in allow_unbarcoded=True succeeds
    ad_ok = v.map_and_quantify([lr_no_cb], allow_unbarcoded=True)
    assert ad_ok.n_obs == 1 and float(ad_ok.X.sum()) > 0

    # Case B: Long-read cassette with adapter + poly-T at fixed distance but all-random segment (cb_len == 0)
    # must raise UnresolvedChemistryError (subclass of ValueError, exit 3) instead of bare ValueError.
    anc = "CTACACGACGCTCTTCCGATCT"
    lr_bad_cb = tmp_path / "lr_bad_cb.fq"
    lr_lines = []
    for i in range(250):
        tx = g1_tx if i % 2 == 0 else g2_tx
        seq = anc + rseq(28) + "T" * 15 + tx
        lr_lines.append(f"@bc{i}\n{seq}\n+\n{'I'*len(seq)}\n")
    lr_bad_cb.write_text("".join(lr_lines))

    with pytest.raises(UnresolvedChemistryError) as exc_bc:
        infer_chemistry([lr_bad_cb])
    assert exc_bc.value.exit_code == 3
    res_cli2 = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_p), "-o", str(out_h5), str(lr_bad_cb)],
        capture_output=True, text=True,
    )
    assert res_cli2.returncode == 3 and not out_h5.exists()


def test_v052_non_rna_adt_short_tag_rejected_by_map(tmp_path: Path):
    """Blind map_and_quantify on a fixed-oligo CITE-seq ADT/HTO library (16+12 CB+UMI on R1, fixed handle + 15-bp antibody tag on R2) must raise UnresolvedChemistryError(exit_code=3) instead of writing phantom cells (fails on v0.5.1)."""
    from vernier import Vernier, UnresolvedChemistryError
    rng = random.Random(2026077)
    # Build tiny reference containing the 15-bp antibody tag inside a gene so v0.5.1 maps it and emits phantom cells!
    # Real 10x TotalSeq-B/Feature-Barcoding layout: 15-bp antibody barcode at [0,15] + 22-bp constant capture handle at [15,37]!
    tags = ["".join(rng.choices("ACGT", k=15)) for _ in range(25)]
    handle = "GCTTTAAGGCCGGTCCTAGCAA"  # 22-bp constant antibody capture handle (const_run = 22 >= 10!)
    genome_seq = "".join(rng.choices("ACGT", k=400)) + ("".join(t + handle for t in tags)) + "".join(rng.choices("ACGT", k=400))
    fa = tmp_path / "ref.fa"; gtf = tmp_path / "ref.gtf"
    fa.write_text(f">chr1\n{genome_seq}\n")
    gtf.write_text(f'chr1\tt\tgene\t100\t{len(genome_seq)-100}\t.\t+\t.\tgene_id "G1";\nchr1\tt\texon\t100\t{len(genome_seq)-100}\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    r1_p, r2_p = tmp_path / "adt_R1.fastq", tmp_path / "adt_R2.fastq"
    cells = ["".join(rng.choices("ACGT", k=16)) for _ in range(30)]
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for i in range(1500):
            cb = cells[i % 30]
            umi = "".join(rng.choices("ACGT", k=12))
            tag = tags[(i * 7 + (i // 30)) % len(tags)]
            r2 = tag + handle + "".join(rng.choices("ACGT", k=25))  # 62 bp: 15-bp antibody tag + 22-bp constant capture handle + tail
            f1.write(f"@adt{i}\n{cb}{umi}\n+\n{'I'*28}\n")
            f2.write(f"@adt{i}\n{r2}\n+\n{'I'*len(r2)}\n")
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    with pytest.raises(UnresolvedChemistryError) as exc_info:
        v.map_and_quantify([str(r1_p), str(r2_p)])
    assert exc_info.value.status == "atac_or_short_tag_only"
    assert exc_info.value.exit_code == 3


def test_v052_blind_sra_non_rna_guard_uses_native_probe(tmp_path: Path, monkeypatch):
    """Blind map_and_quantify on a .sra path must invoke probe_fastqs_native (never undefined sample_sra_reads) and quarantine non-RNA fixed-oligo .sra cleanly."""
    import vernier.pipeline as vp
    from vernier import Vernier, ChemistrySpec, UnresolvedChemistryError
    fake_sra = tmp_path / "dummy.sra"
    fake_sra.write_bytes(b"NCBI.sra")
    fa = tmp_path / "m.fa"; gtf = tmp_path / "m.gtf"
    fa.write_text(">chr1\n" + "ACGT" * 200 + "\n")
    gtf.write_text('chr1\tt\tgene\t10\t700\t.\t+\t.\tgene_id "G1";\nchr1\tt\texon\t10\t700\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    monkeypatch.setattr(v, "detect_chemistry", lambda *a, **k: ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12))
    # Simulate a non-RNA fixed-oligo ADT .sra returned by probe_fastqs_native
    handle = "GCTTTAAGGCCGGTCCTAGCAA"
    monkeypatch.setattr(vp, "probe_fastqs_native", lambda *a, **k: ({"ok": True, "n_streams": 2}, [["A" * 28] * 300, [handle + "ACGT" * 8] * 300]))
    with pytest.raises(UnresolvedChemistryError) as exc_info:
        v.map_and_quantify(fake_sra)
    assert exc_info.value.status == "atac_or_short_tag_only"
    assert exc_info.value.exit_code == 3
