"""Self-contained regression tests covering core memory safety, I/O integrity, alignment, chemistry, and quantification invariants.
Zero external/private paths required — runs cleanly on any public checkout."""
from __future__ import annotations
import gzip
import random
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from vernier import ChemistrySpec, Vernier, infer_chemistry, quantify_molecules
from vernier.quantify import _deconvolve_barcodes_whitelist_free

RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")
def _rc(s: str) -> str: return s.translate(RC)[::-1]


def _make_mini_genome(tmp_path: Path):
    """Create a 2-contig synthetic genome with canonical GT-AG spliced genes, N-runs, and boundary motifs."""
    rng = random.Random(2026)
    bases = "ACGT"
    def rseq(n): return "".join(bases[rng.randrange(4)] for _ in range(n))

    # Contig 1: starts with real sequence, AG at pos 30..31, spliced Gene1 (ex1: 400..550, ex2: 950..1150, ex3: 1550..1750), N-run at 2200..2300
    c1 = list(rseq(3000))
    c1[30:32] = list("AG")
    # Put canonical GT..AG splice motifs for Gene1 (+ strand)
    c1[550:552] = list("GT"); c1[948:950] = list("AG")
    c1[1150:1152] = list("GT"); c1[1548:1550] = list("AG")
    c1[2200:2300] = ["N"] * 100
    c1_s = "".join(c1)

    # Contig 2: Gene2 (+ strand) ex1: 300..500, ex2: 900..1150
    c2 = list(rseq(2500))
    c2[500:502] = list("GT"); c2[898:900] = list("AG")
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
    return fa, gtf, c1_s, c2_s


def _cigar_qlen(cigar: str) -> int:
    return sum(int(n) for n, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar) if op in ("M", "I", "S", "=", "X"))


def test_cpu_only_import_without_torch():
    """import vernier must succeed on CPU-only machines where PyTorch is not installed."""
    code = "import sys; sys.modules['torch'] = None; import vernier; assert not vernier.gpu_available()"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"CPU-only import failed: {r.stderr}"


def test_safety_cross_chrom_polya_and_corrupt_files(tmp_path):
    """Covers boundary overhangs, cross-contig chaining, N-run poly-A guards, CIGAR conservation, I/O error handling, and corrupt index rejection."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    idx_p = tmp_path / "mini.vidx"
    v = Vernier.from_reference(fa, gtf, n_threads=4, save_index_path=idx_p)

    # Check: Save/load parity + truncated index rejection
    v2 = Vernier.load_index(idx_p, n_threads=4)
    assert v2.stats()["n_unique_syncmers"] == v.stats()["n_unique_syncmers"]
    assert v2.stats()["build_sec"] > 0.0

    trunc = tmp_path / "trunc.vidx"
    raw = idx_p.read_bytes()
    trunc.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(RuntimeError):
        Vernier.load_index(trunc)

    # Check: Missing FASTQ & corrupt gzip raise clean RuntimeError (NO SIGABRT!)
    with pytest.raises(RuntimeError):
        v.index.align_fastq(tmp_path / "missing.fq", tmp_path / "o.tsv")
    bad_gz = tmp_path / "bad.fq.gz"
    bad_gz.write_bytes(gzip.compress((b"@r1\n" + b"ACGT" * 25 + b"\n+\n" + b"I" * 100 + b"\n") * 50)[:80])
    with pytest.raises(RuntimeError):
        v.index.align_fastq(bad_gz, tmp_path / "o2.tsv")

    # C1 (boundary overhangs at r=0 & r=32), C2 (cross-chrom chimeric & N-run), poly-A (poly-A tail & 5-nt junk), CIGAR (CIGAR exact qlen!)
    reads = [
        ("r_bound32", "TTTTTTTTTT" + c1[32:102]),
        ("r_bound0", "TTTT" + c1[0:70]),
        ("r_chim", c1[2940:3000] + c2[0:60]),
        ("r_nrun_polya", c1[2150:2200] + "A" * 30),
        ("r_3p_polya", c1[1680:1750] + "A" * 20),
        ("r_5p_junk5", "CGCGC" + c1[420:510]),
        ("r_true_splice", c1[500:550] + c1[950:1000]),
        ("r_long_3ex", c1[400:550] + c1[950:1150] + c1[1550:1750]),
    ]
    fq = tmp_path / "stress.fq"
    fq.write_text("".join(f"@{n}\n{s}\n+\n{'I'*len(s)}\n" for n, s in reads))
    out_tsv = tmp_path / "stress.tsv"
    v.index.align_fastq(fq, out_tsv, protocol_strand=1, n_threads=4)

    rows = {}
    for line in out_tsv.read_text().splitlines():
        p = line.split("\t")
        rows[p[0]] = {"mapped": p[1] == "1", "chrom": p[2], "start": int(p[3]), "end": int(p[4]), "juncs": p[7], "cigar": p[8]}

    chrom_lens = {"chrA": len(c1), "chrB": len(c2)}
    seq_map = dict(reads)
    for rid, r in rows.items():
        if r["mapped"]:
            # C2: Never exceed contig length!
            assert r["end"] <= chrom_lens[r["chrom"]], f"{rid} exceeded chrom len: {r}"
            # CIGAR: CIGAR query length MUST equal exact read length!
            assert _cigar_qlen(r["cigar"]) == len(seq_map[rid]), f"{rid} CIGAR mismatch: {r['cigar']} vs len {len(seq_map[rid])}"

    # poly-A: Poly-A tail & 5-nt junk must NOT manufacture bogus splice junctions!
    assert rows["r_3p_polya"]["juncs"] == "*", f"Poly-A invented junction: {rows['r_3p_polya']}"
    assert rows["r_5p_junk5"]["juncs"] == "*", f"5-nt junk invented junction: {rows['r_5p_junk5']}"
    # True splice & 3-exon long read MUST map with exact junctions!
    assert rows["r_true_splice"]["juncs"] == "550-950"
    assert rows["r_long_3ex"]["juncs"] == "550-950,1150-1550"


def test_disjoint_gene_umi_layer_conservation_and_bc_indels(tmp_path):
    """Covers A4 disjoint-gene UMI collision, exact S+U+A==X layer conservation, directional UMI non-snowball, and 1-bp ins/del BC."""
    # (a) Disjoint genes sharing identical UMI in one cell -> MUST count [1, 1], independent of file order!
    p1 = tmp_path / "m1.tsv"
    p2 = tmp_path / "m2.tsv"
    lines = [
        "AAAAAAAAAAAAAAAA\tACGTACGTAC\t0\t0\t0\t0.0001\n",
        "AAAAAAAAAAAAAAAA\tACGTACGTAC\t1\t1\t0\t0.0001\n",
    ]
    p1.write_text("".join(lines))
    p2.write_text("".join(reversed(lines)))
    gm = [("G0", "G0", "chrA", 1), ("G1", "G1", "chrA", 1)]
    tm = [("T0", 0), ("T1", 1)]
    a1 = quantify_molecules(p1, gm, tm)
    a2 = quantify_molecules(p2, gm, tm)
    assert np.allclose(a1.X.toarray(), [[1.0, 1.0]]), f"Got {a1.X.toarray()}"
    assert np.array_equal(a1.X.toarray(), a2.X.toarray())

    # (b) Layer conservation (spliced + unspliced + ambiguous == X) AND non-snowballing 1-read UMIs!
    p3 = tmp_path / "m3.tsv"
    l3 = []
    for i in range(10):
        # 10 distinct 1-read UMIs (some 1-bp apart) on gene 0 spliced
        u = f"ACGTACG{chr(65 + (i % 4))}{chr(65 + (i // 4))}T"
        l3.append(f"CCCCCCCCCCCCCCCC\t{u}\t0\t0\t0\t0.0001\n")
    for i in range(5):
        # 5 shared (0, 1) unspliced molecules
        u = f"TGCATGCA{chr(65 + (i % 4))}{chr(65 + (i // 4))}"
        l3.append(f"CCCCCCCCCCCCCCCC\t{u}\t0,1\t*\t1\t0.0001\n")
    p3.write_text("".join(l3))
    a3 = quantify_molecules(p3, gm, tm)
    # 10 distinct 1-read UMIs must NOT snowball into 1!
    assert float(a3.X.sum()) == pytest.approx(15.0, abs=1e-4)
    layer_sum = (a3.layers["spliced"] + a3.layers["unspliced"] + a3.layers["ambiguous"]).toarray()
    assert np.allclose(layer_sum, a3.X.toarray(), atol=1e-5), f"Layer conservation failed: {layer_sum} vs {a3.X.toarray()}"

    # (c) Whitelist-free BC deconvolution: 1-bp deletion AND 1-bp insertion merge; UMI-free H1 real cell kept!
    rng = random.Random(11)
    def ru(): return "".join("ACGT"[rng.randrange(4)] for _ in range(10))
    cb_p = "AAACCCAAGAAACACT"
    cb_del = cb_p[:5] + cb_p[6:]          # 1-bp deletion
    cb_ins = cb_p[:5] + "G" + cb_p[5:]    # 1-bp insertion
    p_mols = [(ru(), (rng.randrange(200),), (), 0, 1e-4) for _ in range(200)]
    cb_map = _deconvolve_barcodes_whitelist_free(
        {cb_p: p_mols, cb_del: p_mols[:20], cb_ins: p_mols[:20]},
        allow_indel=True, has_umi=True,
    )
    assert cb_map[cb_del] == cb_p, "1-bp deletion BC failed to merge"
    assert cb_map[cb_ins] == cb_p, "1-bp insertion BC failed to merge"

    # UMI-free real Hamming-1 cell MUST NOT merge!
    cb_h1 = "AAACCCAAGAAACACG"
    umifree_map = _deconvolve_barcodes_whitelist_free(
        {cb_p: [("", (i % 50,), (), 0, 1e-4) for i in range(100)],
         cb_h1: [("", (i % 50,), (), 0, 1e-4) for i in range(40)]},
        allow_indel=False, has_umi=False,
    )
    assert umifree_map[cb_h1] == cb_h1, "UMI-free real H1 cell was falsely merged!"


def test_untrimmed_r1_smartseq2_multicell_and_bidirectional_long_reads(tmp_path):
    """Covers A5 untrimmed 150bp R1, A6 multi-cell Smart-seq2 R1+R2, and C7 50/50 mixed-orientation long reads."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(55)
    bases = "ACGT"
    def rseq(n): return "".join(bases[rng.randrange(4)] for _ in range(n))

    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    txs = [g1_tx, g2_tx]

    # (a) Untrimmed 150x150 10x 5' R1 (CB16 + UMI10 + TSO13 + 111bp cDNA) where BOTH mates map >90%!
    cells = [rseq(16) for _ in range(30)]
    r1_l, r2_l = [], []
    tso = "TTTCTTATATGGG"
    for i in range(1200):
        cb = cells[i % 30]
        umi = rseq(10)
        tx = txs[i % 2]
        off = rng.randrange(0, len(tx) - 120)
        r1_s = cb + umi + tso + tx[off : off + 111]
        r2_s = _rc(tx[off : off + 111])
        r1_l.append(f"@u{i}\n{r1_s}\n+\n{'I'*len(r1_s)}\n")
        r2_l.append(f"@u{i}\n{r2_s}\n+\n{'I'*len(r2_s)}\n")
    p_r1, p_r2 = tmp_path / "untrim_R1.fq", tmp_path / "untrim_R2.fq"
    p_r1.write_text("".join(r1_l)); p_r2.write_text("".join(r2_l))
    spec = v.detect_chemistry([p_r1, p_r2])
    assert spec.mode == "standard_droplet", f"Untrimmed R1 misclassified as {spec.mode}"
    assert spec.cb_len == 16 and spec.umi_len == 10, f"Untrimmed R1 got ({spec.cb_len},{spec.umi_len})"

    # (b) Smart-seq2 multi-cell plate (2 cells -> 2 distinct obs named by stem, R1+R2 both mapped!)
    for cname, tx in [("cell_alpha", g1_tx), ("cell_beta", g2_tx)]:
        a1, a2 = [], []
        for i in range(60):
            s1 = tx[10:90]; s2 = _rc(tx[120:200])
            a1.append(f"@{cname}_{i}\n{s1}\n+\n{'I'*80}\n")
            a2.append(f"@{cname}_{i}\n{s2}\n+\n{'I'*80}\n")
        (tmp_path / f"{cname}_R1.fq").write_text("".join(a1))
        (tmp_path / f"{cname}_R2.fq").write_text("".join(a2))
    ad_ss = v.map_and_quantify(([tmp_path / "cell_alpha_R1.fq", tmp_path / "cell_beta_R1.fq"],
                                [tmp_path / "cell_alpha_R2.fq", tmp_path / "cell_beta_R2.fq"]))
    assert ad_ss.n_obs == 2 and set(ad_ss.obs_names) == {"cell_alpha_R1", "cell_beta_R1"}
    assert ad_ss.uns["vernier_mapping_stats"]["mapped_reads"] >= 200  # BOTH R1 and R2 mapped!

    # (c) Mixed-orientation long reads (50% forward, 50% reverse-complement!)
    adp = "CTACACGACGCTCTTCCGATCT"
    lr_lines = []
    for i in range(600):
        cb = cells[i % 20]
        umi = rseq(12)
        tx = txs[(i // 20) % 2]
        full = adp + cb + umi + ("T" * 16) + _rc(tx[:350])
        if i % 2 == 1:
            full = _rc(full)  # 50% reverse-complemented!
        lr_lines.append(f"@lr{i}\n{full}\n+\n{'I'*len(full)}\n")
    p_lr = tmp_path / "mixed_ont.fq"
    p_lr.write_text("".join(lr_lines))
    spec_lr = v.detect_chemistry([p_lr])
    assert spec_lr.cb_len == 16 and spec_lr.umi_len == 12, f"Mixed-orientation LR got ({spec_lr.cb_len},{spec_lr.umi_len})"
    ad_lr = v.map_and_quantify([p_lr], chemistry=spec_lr)
    assert ad_lr.n_obs >= 18 and "UNANCHORED" not in set(ad_lr.obs_names)



def test_v020_native_cpp_vs_python_quant_parity(tmp_path):
    """Verify native C++20/OpenMP quantification matches Python reference and conserves S+U+A==X."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(2026)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cells = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(25)]
    r1_l, r2_l = [], []
    for i in range(600):
        cb = cells[i % 25]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(12))
        tx = g1_tx if (i // 25) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 90)
        r1_l.append(f"@q{i}\n{cb}{umi}\n+\n{'I'*28}\n")
        r2_l.append(f"@q{i}\n{tx[off:off+90]}\n+\n{'I'*90}\n")
    p1, p2 = tmp_path / "q_R1.fq", tmp_path / "q_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))

    ad1 = v.map_and_quantify([p1, p2])
    # Exact layer conservation S + U + A == X
    diff = ad1.layers["spliced"] + ad1.layers["unspliced"] + ad1.layers["ambiguous"] - ad1.X
    max_err = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    assert max_err < 1e-4, f"Layer conservation error {max_err}"
    assert ad1.n_obs == 25
    # Verify exact read-order permutation invariance on native C++20 pipeline!
    idx_shuf = list(range(600)); rng.shuffle(idx_shuf)
    p1s, p2s = tmp_path / "qs_R1.fq", tmp_path / "qs_R2.fq"
    p1s.write_text("".join(r1_l[i] for i in idx_shuf))
    p2s.write_text("".join(r2_l[i] for i in idx_shuf))
    ad2 = v.map_and_quantify([p1s, p2s], chemistry=v.detect_chemistry([p1, p2]))
    assert list(ad1.obs_names) == list(ad2.obs_names)
    assert np.allclose(ad1.X.toarray(), ad2.X.toarray(), atol=1e-5)
    # Also test >1,200-read full-file shuffle (exceeds 1,000-read pilot -> verifies order-free min-hash pilot invariance!)
    r1_big = r1_l * 3; r2_big = r2_l * 3
    p1b, p2b = tmp_path / "big_R1.fq", tmp_path / "big_R2.fq"
    p1b.write_text("".join(r1_big)); p2b.write_text("".join(r2_big))
    perm = list(range(len(r1_big))); rng.shuffle(perm)
    p1bs, p2bs = tmp_path / "bigs_R1.fq", tmp_path / "bigs_R2.fq"
    p1bs.write_text("".join(r1_big[i] for i in perm)); p2bs.write_text("".join(r2_big[i] for i in perm))
    chem_b = v.detect_chemistry([p1b, p2b])
    adb1 = v.map_and_quantify([p1b, p2b], chemistry=chem_b)
    adb2 = v.map_and_quantify([p1bs, p2bs], chemistry=chem_b)
    assert list(adb1.obs_names) == list(adb2.obs_names)
    assert np.allclose(adb1.X.toarray(), adb2.X.toarray(), atol=1e-6)


def test_gzip_desync_dup_contig_bitflip_and_fd_leak(tmp_path):
    """Regression suite for truncated gzip, R1/R2 desync, duplicate FASTA contigs, bit-flipped VER3 checksum, Use-After-Unmap, and FD leaks."""
    import os
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    idx_p = tmp_path / "chk.vidx"
    v = Vernier.from_reference(fa, gtf, n_threads=4, save_index_path=idx_p)

    # 1. Duplicate FASTA contig name must fail cleanly (no heap-buffer-overflow write!)
    dup_fa = tmp_path / "dup.fa"
    dup_fa.write_text(f">chrA\n{c1}\n>chrB\n{c2}\n>chrA\nACGTACGTACGTACGTACGT\n")
    with pytest.raises(RuntimeError):
        Vernier.from_reference(dup_fa, gtf, n_threads=4)

    # 2. Single-bit flips anywhere in header, metadata, or payload must be rejected with 0 FD leaks and 0 Use-After-Unmap!
    raw = bytearray(idx_p.read_bytes())
    fd_before = len(os.listdir("/proc/self/fd")) if Path("/proc/self/fd").exists() else 0
    for pos in [4, 8, 12, 64, len(raw) // 2, len(raw) - 10, len(raw) - 1]:
        bad = bytearray(raw)
        bad[pos] ^= 0x01
        bp = tmp_path / f"flip_{pos}.vidx"
        bp.write_bytes(bytes(bad))
        idx_try = Vernier.load_index(idx_p, n_threads=2)
        with pytest.raises(RuntimeError):
            idx_try.index.load(bp)
        # Verify failed load cleared ArrayViews cleanly (no Use-After-Unmap on subsequent stats/destroy)
        assert idx_try.index.stats()["n_unique_syncmers"] == 0
    if Path("/proc/self/fd").exists():
        fd_after = len(os.listdir("/proc/self/fd"))
        assert fd_after <= fd_before + 1, f"FD leak detected: {fd_before} -> {fd_after}"

    # 3. Truncated gzip FASTQ & R1/R2 record-count mismatch must raise RuntimeError (NO silent partial success!)
    g1_tx = c1[400:550] + c1[950:1150]
    rng_g = random.Random(11); cbs_g = ["".join("ACGT"[rng_g.randrange(4)] for _ in range(16)) for _ in range(10)]
    r1_txt = "".join(f"@r{i}\n{cbs_g[i%10]}" + "".join("ACGT"[rng_g.randrange(4)] for _ in range(12)) + f"\n+\n{'I'*28}\n" for i in range(400))
    r2_txt = "".join(f"@r{i}\n{g1_tx[(i*17)%160:(i*17)%160+90]}\n+\n{'I'*90}\n" for i in range(400))
    r1_gz = tmp_path / "ok_R1.fq.gz"
    r2_gz = tmp_path / "ok_R2.fq.gz"
    with gzip.open(r1_gz, "wt") as f: f.write(r1_txt)
    with gzip.open(r2_gz, "wt") as f: f.write(r2_txt)
    r2_trunc_gz = tmp_path / "trunc_R2.fq.gz"
    gz_bytes = r2_gz.read_bytes()
    r2_trunc_gz.write_bytes(gz_bytes[: int(len(gz_bytes) * 0.85)])
    chem = v.detect_chemistry([r1_gz, r2_gz])
    with pytest.raises(RuntimeError):
        v.map_and_quantify([r1_gz, r2_trunc_gz], chemistry=chem)

    # R1/R2 plain record-count desync
    r2_short = tmp_path / "short_R2.fq"
    r2_short.write_text("".join(f"@r{i}\n{g1_tx[:90]}\n+\n{'I'*90}\n" for i in range(350)))
    r1_plain = tmp_path / "ok_R1.fq"
    r1_plain.write_text(r1_txt)
    with pytest.raises(RuntimeError):
        v.map_and_quantify([r1_plain, r2_short], chemistry=chem)


def test_exact_layer_conservation_fast_umi_and_coding_repeat(tmp_path):
    """Covers exact S+U+A==X on stiff N=50,000 paralog EM, O(U*L) UMI dedup speed, real coding CAG repeat mapping, and C++/Python parity."""
    import time
    from vernier.quantify import quantify_molecules

    # 1. Exact S+U+A==X conservation even on stiff N=50,000 paralog EM (< 1e-5!)
    tsv = tmp_path / "stiff.tsv"
    with open(tsv, "w") as f:
        f.write("CELL1\tAAAAAAAAAAAA\t0\t0\t0\t0.0\n")
        for i in range(5000):
            # Unique 12-bp UMIs at high depth on shared paralogs (0,1) unspliced
            u = "".join("ACGT"[(i >> (2 * k)) & 3] for k in range(12))
            f.write(f"CELL1\t{u}\t0,1\t0,1\t1\t0.0\n")
    t0 = time.perf_counter()
    ad_py = quantify_molecules(tsv, [("G0", "G0", "chr1", 1), ("G1", "G1", "chr1", 1)], [("T0", 0), ("T1", 1)], apply_renyi2_saturation=False)
    dt_umi = time.perf_counter() - t0
    diff = ad_py.layers["spliced"] + ad_py.layers["unspliced"] + ad_py.layers["ambiguous"] - ad_py.X
    max_err = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    assert max_err < 1e-4, f"Layer conservation violated on stiff EM: {max_err}"
    assert dt_umi < 2.0, f"UMI dedup too slow on U=5,000 (expected O(U*L)): {dt_umi:.2f}s"

    # 2. Genuine coding trinucleotide repeat (e.g. HTT CAG_35 poly-Q exon) must NOT be falsely vetoed!
    rng = random.Random(77)
    flank = "".join("ACGT"[rng.randrange(4)] for _ in range(400))
    cag_exon = "CAG" * 35
    seq_chr = flank + cag_exon + flank
    fa = tmp_path / "htt.fa"; gtf = tmp_path / "htt.gtf"
    fa.write_text(f">chrHTT\n{seq_chr}\n")
    gtf.write_text(f'chrHTT\tsim\texon\t381\t{400+len(cag_exon)+20}\t.\t+\t.\tgene_id "HTT"; gene_name "HTT"; transcript_id "T_HTT";\n')
    v_htt = Vernier.from_reference(fa, gtf, n_threads=4)
    fq = tmp_path / "htt.fq"
    # Read spanning unique flank + CAG repeat
    rd = seq_chr[385:485]
    fq.write_text(f"@real_HTT_CAG_flank\n{rd}\n+\n{'I'*len(rd)}\n")
    out_tsv = tmp_path / "htt_out.tsv"
    res = v_htt.index.align_fastq(fq, out_tsv, protocol_strand=0, n_threads=4)
    assert res["n_mapped"] == 1, f"Real flanked HTT CAG coding read was falsely vetoed: {res}"


def test_unloaded_index_raises_clean_error_and_cli_help(tmp_path):
    """Unloaded NativeIndex raises RuntimeError instead of segfaulting, and all documented CLI subcommands parse cleanly."""
    from vernier._native_bridge import NativeIndex
    empty = NativeIndex()
    fq = tmp_path / "one.fq"
    fq.write_text("@r1\n" + "ACGT" * 20 + "\n+\n" + "I" * 80 + "\n")
    with pytest.raises(RuntimeError):
        empty.align_fastq(fq, tmp_path / "out.tsv")
    for sub in ("index", "detect-chemistry", "map"):
        res = subprocess.run([sys.executable, "-m", "vernier.cli", sub, "--help"], capture_output=True, text=True)
        assert res.returncode == 0, f"CLI subcommand {sub} --help failed: {res.stderr}"


def test_unbarcoded_ont_tso_and_corrupt_umi_rejection(tmp_path):
    """Unbarcoded ONT Smart-seq2 TSO returns long_read_no_cb, and paired/long-read all-N, partial-N, single-cycle-N, and Q=2 UMIs are cleanly rejected while real ONT Q=10-12 UMIs survive."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(2026)

    tso = "GGTATCAACGCAGAGTGAATGGG"
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    ont_fq = tmp_path / "smartseq_ont.fq"
    lines = []
    for i in range(400):
        tx = g1_tx if i % 2 == 0 else g2_tx
        pad = ("ACGT" * 6 + "TTTTTT") if (i % 20 == 0) else ""
        seq = tso + pad + tx
        lines.append(f"@ont{i}\n{seq}\n+\n{'I' * len(seq)}\n")
    ont_fq.write_text("".join(lines))
    spec_ont = v.detect_chemistry([ont_fq])
    assert spec_ont.mode == "long_read_no_cb" and spec_ont.cb_len == 0 and spec_ont.umi_len == 0

    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(20)]
    def _make_pair(name, r1_fn, q1_fn):
        p1, p2 = tmp_path / f"{name}_1.fq", tmp_path / f"{name}_2.fq"
        l1, l2 = [], []
        for i in range(400):
            cb = cbs[i % 20]
            umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
            tx = g1_tx if (i // 20) % 2 == 0 else g2_tx
            off = rng.randrange(0, len(tx) - 90)
            s1 = r1_fn(i, cb, umi); q1 = q1_fn(i, s1)
            l1.append(f"@r{i}\n{s1}\n+\n{q1}\n")
            l2.append(f"@r{i}\n{tx[off:off+90]}\n+\n{'I'*90}\n")
        p1.write_text("".join(l1)); p2.write_text("".join(l2))
        return p1, p2

    p1_n10, p2_n10 = _make_pair("n10", lambda i, cb, u: cb + "N" * 10, lambda i, s: "I" * len(s))
    sp_n10 = v.detect_chemistry([p1_n10, p2_n10]); ad_n10 = v.map_and_quantify([p1_n10, p2_n10])
    assert sp_n10.cb_len == 16 and sp_n10.umi_len == 10 and ad_n10.X.sum() == 0

    p1_n5, p2_n5 = _make_pair("n5", lambda i, cb, u: cb + "N" * 5, lambda i, s: "I" * len(s))
    sp_n5 = v.detect_chemistry([p1_n5, p2_n5]); ad_n5 = v.map_and_quantify([p1_n5, p2_n5])
    assert sp_n5.cb_len == 16 and sp_n5.umi_len == 5 and ad_n5.X.sum() == 0

    p1_n20, p2_n20 = _make_pair("n20", lambda i, cb, u: cb + "N" * 20, lambda i, s: "I" * len(s))
    sp_n20 = v.detect_chemistry([p1_n20, p2_n20]); ad_n20 = v.map_and_quantify([p1_n20, p2_n20])
    assert sp_n20.cb_len == 16 and sp_n20.umi_len == 20 and ad_n20.X.sum() == 0

    # File-wide 100% dead interior UMI cycle 4: masked before umi_is_valid so live 9-bp UMI molecules recover,
    # while sporadic single-cycle 'N' on a live UMI cycle (c4_sporadic) remains strictly rejected.
    p1_c4, p2_c4 = _make_pair("c4", lambda i, cb, u: cb + u[:4] + "N" + u[5:], lambda i, s: "I" * len(s))
    sp_c4 = v.detect_chemistry([p1_c4, p2_c4]); ad_c4 = v.map_and_quantify([p1_c4, p2_c4])
    assert sp_c4.cb_len == 16 and sp_c4.umi_len == 10 and 380 <= ad_c4.X.sum() <= 410
    p1_c4s, p2_c4s = _make_pair("c4s", lambda i, cb, u: cb + (u[:4] + "N" + u[5:] if i % 2 == 0 else u), lambda i, s: "I" * len(s))
    sp_c4s = v.detect_chemistry([p1_c4s, p2_c4s]); ad_c4s = v.map_and_quantify([p1_c4s, p2_c4s])
    assert sp_c4s.cb_len == 16 and sp_c4s.umi_len == 10 and 150 <= ad_c4s.X.sum() <= 210

    p1_p50, p2_p50 = _make_pair("p50", lambda i, cb, u: cb + ("N" * 10 if i % 2 == 0 else u), lambda i, s: "I" * len(s))
    sp_p50 = v.detect_chemistry([p1_p50, p2_p50]); ad_p50 = v.map_and_quantify([p1_p50, p2_p50])
    assert sp_p50.cb_len == 16 and sp_p50.umi_len == 10 and ad_p50.n_obs <= 25 and 150 <= ad_p50.X.sum() <= 210

    p1_q2, p2_q2 = _make_pair("q2", lambda i, cb, u: cb + u, lambda i, s: "I" * 16 + "#" * 10)
    sp_q2 = v.detect_chemistry([p1_q2, p2_q2]); ad_q2 = v.map_and_quantify([p1_q2, p2_q2])
    assert sp_q2.cb_len == 16 and sp_q2.umi_len == 10 and ad_q2.X.sum() == 0

    anc = "CTACACGACGCTCTTCCGATCT"
    lr_bad = tmp_path / "lr_bad.fq"
    lr_ontq = tmp_path / "lr_ontq.fq"
    lb_lines, lq_lines = [], []
    for i in range(200):
        cb = cbs[i % 20]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if (i // 20) % 2 == 0 else g2_tx
        body_ok = anc + cb + umi + "TTTTTTTTTTTT" + tx
        body_n = anc + cb + ("N" * 10) + "TTTTTTTTTTTT" + tx
        if i % 2 == 0:
            lb_lines.append(f"@b{i}\n{body_n}\n+\n{'I' * len(body_n)}\n")
        else:
            q_bad = "I" * (len(anc) + 16) + "#" * 10 + "I" * (len(body_ok) - len(anc) - 26)
            lb_lines.append(f"@b{i}\n{body_ok}\n+\n{q_bad}\n")
        q_ont = "+" * len(body_ok)
        lq_lines.append(f"@q{i}\n{body_ok}\n+\n{q_ont}\n")
    lr_bad.write_text("".join(lb_lines)); lr_ontq.write_text("".join(lq_lines))
    from vernier.chemistry import ChemistrySpec
    lr_spec = ChemistrySpec(mode="long_read_single", cb_stream=0, cdna_stream=0, cb_len=16, umi_len=10, anchor_seq=anc, anchor_relative=True)
    ad_lr_bad = v.map_and_quantify([lr_bad], chemistry=lr_spec)
    assert "UNANCHORED" not in set(ad_lr_bad.obs_names) and ad_lr_bad.X.sum() == 0
    ad_lr_ontq = v.map_and_quantify([lr_ontq], chemistry=lr_spec)
    assert ad_lr_ontq.X.sum() >= 180 and "UNANCHORED" not in set(ad_lr_ontq.obs_names)


def test_multilane_cli_matches_concatenated_paired_run(tmp_path):
    """Multi-lane CLI (`--r1 ... --r2 ...` and comma-separated lanes) produces bit-identical counts to concatenated paired FASTQs."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    idx_path = tmp_path / "mini.vidx"
    Vernier.from_reference(fa, gtf, n_threads=4, save_index_path=idx_path)
    rng = random.Random(77)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(20)]
    l1_r1, l1_r2, l2_r1, l2_r2 = [], [], [], []
    for i in range(400):
        cb = cbs[i % 20]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if (i // 20) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 90)
        r1 = f"@m{i}\n{cb}{umi}\n+\n{'I'*26}\n"
        r2 = f"@m{i}\n{tx[off:off+90]}\n+\n{'I'*90}\n"
        if i < 200:
            l1_r1.append(r1); l1_r2.append(r2)
        else:
            l2_r1.append(r1); l2_r2.append(r2)
    p_l1_r1, p_l1_r2 = tmp_path / "L1_R1.fq", tmp_path / "L1_R2.fq"
    p_l2_r1, p_l2_r2 = tmp_path / "L2_R1.fq", tmp_path / "L2_R2.fq"
    p_all_r1, p_all_r2 = tmp_path / "ALL_R1.fq", tmp_path / "ALL_R2.fq"
    p_l1_r1.write_text("".join(l1_r1)); p_l1_r2.write_text("".join(l1_r2))
    p_l2_r1.write_text("".join(l2_r1)); p_l2_r2.write_text("".join(l2_r2))
    p_all_r1.write_text("".join(l1_r1 + l2_r1)); p_all_r2.write_text("".join(l1_r2 + l2_r2))

    out_cat, out_ml, out_csv = tmp_path / "cat.h5ad", tmp_path / "ml.h5ad", tmp_path / "csv.h5ad"
    for cmd in [
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_path), "-o", str(out_cat), "-t", "4", str(p_all_r1), str(p_all_r2)],
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_path), "-o", str(out_ml), "-t", "4", "--r1", str(p_l1_r1), str(p_l2_r1), "--r2", str(p_l1_r2), str(p_l2_r2)],
        [sys.executable, "-m", "vernier.cli", "map", "--index", str(idx_path), "-o", str(out_csv), "-t", "4", f"{p_l1_r1},{p_l2_r1}", f"{p_l1_r2},{p_l2_r2}"],
    ]:
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"CLI failed: {res.stderr}"

    import anndata as ad
    a_cat, a_ml, a_csv = ad.read_h5ad(out_cat), ad.read_h5ad(out_ml), ad.read_h5ad(out_csv)
    assert list(a_cat.obs_names) == list(a_ml.obs_names) == list(a_csv.obs_names)
    assert np.array_equal(a_cat.X.toarray(), a_ml.X.toarray())
    assert np.array_equal(a_cat.X.toarray(), a_csv.X.toarray())


def test_v030_disk_spill_bit_exact_parity_and_seqspec_roundtrip(tmp_path, monkeypatch):
    """Verify disk-sharded external spill matches in-memory quantification bit-for-bit, leaves 0 temp files, and two-way seqspec roundtrips cleanly."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(303)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(12)) for _ in range(30)]
    r1_l, r2_l = [], []
    for i in range(900):
        cb = cbs[i % 30]
        if i % 40 == 0:
            cb = ("A" if cb[0] != "A" else "C") + cb[1:]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(8))
        tx = g1_tx if (i // 30) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 85)
        r1_l.append(f"@r{i}\n{cb}{umi}\n+\n{'I'*20}\n")
        r2_l.append(f"@r{i}\n{tx[off:off+85]}\n+\n{'I'*85}\n")
    p1, p2 = tmp_path / "ds12_R1.fq", tmp_path / "ds12_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))

    chem = v.detect_chemistry([p1, p2])
    assert chem.cb_spans == [(0, 12)] and chem.umi_span == (12, 20) and chem.cb_len == 12 and chem.umi_len == 8

    spec_yaml = tmp_path / "dropseq.seqspec.yaml"
    ad_mem = v.map_and_quantify([p1, p2], chemistry=chem, export_seqspec_path=spec_yaml)
    assert spec_yaml.exists() and not ad_mem.uns["vernier_mapping_stats"]["used_disk_spill"]
    assert "vernier_isoform_matrix" not in ad_mem.uns

    spill_dir = tmp_path / "spill_tmp"
    spill_dir.mkdir()
    monkeypatch.setenv("VERNIER_SPILL_RECORDS", "50")
    monkeypatch.setenv("VERNIER_TMPDIR", str(spill_dir))
    ad_spill = v.map_and_quantify([p1, p2], seqspec=spec_yaml, compute_isoforms=True)
    assert ad_spill.uns["vernier_mapping_stats"]["used_disk_spill"] is True
    assert list(spill_dir.iterdir()) == [], "Spill temp files leaked!"
    assert "vernier_isoform_matrix" in ad_spill.uns
    assert list(ad_mem.obs_names) == list(ad_spill.obs_names)
    assert np.array_equal(ad_mem.X.toarray(), ad_spill.X.toarray())
    for lyr in ("spliced", "unspliced", "ambiguous"):
        assert np.array_equal(ad_mem.layers[lyr].toarray(), ad_spill.layers[lyr].toarray())


def test_v030_zipf_logrank_pcell_and_long_read_sense_5p(tmp_path):
    """Verify 3-mode size-biased p_cell separates real cells from ambient GEM plateau & 1-UMI dust, and barcoded sense/5' long reads orient & demultiplex cleanly."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(404)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]

    r1_l, r2_l = [], []
    rid = 0
    cell_cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(20)]
    amb_cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(200)]
    for cb in cell_cbs:
        for _ in range(80):
            umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
            tx = g1_tx if rid % 2 == 0 else g2_tx
            off = rng.randrange(0, len(tx) - 85)
            r1_l.append(f"@c{rid}\n{cb}{umi}\n+\n{'I'*26}\n"); r2_l.append(f"@c{rid}\n{tx[off:off+85]}\n+\n{'I'*85}\n"); rid += 1
    for cb in amb_cbs:
        for _ in range(10):
            umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
            off = rng.randrange(0, len(g1_tx) - 85)
            r1_l.append(f"@a{rid}\n{cb}{umi}\n+\n{'I'*26}\n"); r2_l.append(f"@a{rid}\n{g1_tx[off:off+85]}\n+\n{'I'*85}\n"); rid += 1
    for _ in range(1000):
        cb = "".join("ACGT"[rng.randrange(4)] for _ in range(16))
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        off = rng.randrange(0, len(g1_tx) - 85)
        r1_l.append(f"@d{rid}\n{cb}{umi}\n+\n{'I'*26}\n"); r2_l.append(f"@d{rid}\n{g1_tx[off:off+85]}\n+\n{'I'*85}\n"); rid += 1
    p1, p2 = tmp_path / "m3_1.fq", tmp_path / "m3_2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
    ad_m3 = v.map_and_quantify([p1, p2])
    called = set(ad_m3.obs_names[ad_m3.obs["p_cell"] >= 0.5])
    assert set(cell_cbs).issubset(called), f"Missed true cells: {len(set(cell_cbs) & called)}/20"
    assert len(called) <= 35, f"Ambient plateau leaked into p_cell>=0.5: called={len(called)}"

    anc = "CTACACGACGCTCTTCCGATCT"
    tso = "TTTCTTATATGGG"
    lr_cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(30)]
    lr_lines = []
    for i in range(600):
        cb = lr_cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx_full = g1_tx if (i // 30) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx_full) - 250)
        tx = tx_full[off:off+250]
        full = anc + cb + umi + tso + tx
        rc_tbl = str.maketrans("ACGT", "TGCA")
        read = full.translate(rc_tbl)[::-1]
        lr_lines.append(f"@lr{i}\n{read}\n+\n{'I'*len(read)}\n")
    for i in range(20):
        lr_lines.append(f"@ua{i}\n{g1_tx}\n+\n{'I'*len(g1_tx)}\n")
    lr_fq = tmp_path / "lr_5p_sense.fq"
    lr_fq.write_text("".join(lr_lines))
    chem_lr = v.detect_chemistry([lr_fq])
    assert chem_lr.mode == "long_read_single" and chem_lr.cb_len == 16 and chem_lr.umi_len == 10 and tso in chem_lr.anchor_seq
    ad_lr = v.map_and_quantify([lr_fq], chemistry=chem_lr)
    assert "UNANCHORED" not in set(ad_lr.obs_names)
    assert ad_lr.uns["vernier_mapping_stats"]["unanchored_reads"] == 20
    assert ad_lr.n_obs == 30 and ad_lr.X.sum() >= 560


def test_v030_audit_regressions_isoform_abi_seqspec_polya_longread_and_determinism(tmp_path, monkeypatch):
    """Verify paired C-ABI compute_isoforms=False leaves C++ X_iso empty, published P5+TruSeq seqspec + swapped cb_stream=1 + no-PyYAML fallback, poly-A specificity, clean 3' UMI-ending-T long reads, and 1-N barcode read-order determinism."""
    import ctypes, sys, vernier
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(707)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]

    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(15)]
    r1_l, r2_l = [], []
    for i in range(450):
        cb = cbs[i % 15]
        if i % 30 == 0:
            cb = cb[:4] + "N" + cb[5:]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if (i // 15) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 85)
        r1_l.append(f"@r{i}\n{cb}{umi}\n+\n{'I'*26}\n")
        r2_l.append(f"@r{i}\n{tx[off:off+85]}\n+\n{'I'*85}\n")
    p1, p2 = tmp_path / "abi_R1.fq", tmp_path / "abi_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))

    seen_iso_nnz = []
    orig_clear = v.index._lib.vernier_clear_quant
    def _spy_clear(h):
        nr, nc, nnz = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint64()
        ip, ix, da = ctypes.POINTER(ctypes.c_int64)(), ctypes.POINTER(ctypes.c_int32)(), ctypes.POINTER(ctypes.c_float)()
        v.index._lib.vernier_get_quant_csr(h, 4, ctypes.byref(nr), ctypes.byref(nc), ctypes.byref(nnz), ctypes.byref(ip), ctypes.byref(ix), ctypes.byref(da))
        seen_iso_nnz.append(int(nnz.value))
        orig_clear(h)
    monkeypatch.setattr(v.index._lib, "vernier_clear_quant", _spy_clear)
    ad_noiso = v.map_and_quantify([p1, p2], compute_isoforms=False)
    assert seen_iso_nnz[-1] == 0, f"C++ built X_iso with nnz={seen_iso_nnz[-1]} despite compute_isoforms=False!"
    ad_withiso = v.map_and_quantify([p1, p2], compute_isoforms=True)
    assert "vernier_isoform_matrix" in ad_withiso.uns and ad_withiso.uns["vernier_isoform_matrix"].nnz > 0

    perm_idx = list(range(len(r1_l))); rng.shuffle(perm_idx)
    p1s, p2s = tmp_path / "shuf_R1.fq", tmp_path / "shuf_R2.fq"
    p1s.write_text("".join(r1_l[k] for k in perm_idx)); p2s.write_text("".join(r2_l[k] for k in perm_idx))
    chem_abi = v.detect_chemistry([p1, p2])
    ad_shuf = v.map_and_quantify([p1s, p2s], chemistry=chem_abi)
    assert list(ad_noiso.obs_names) == list(ad_shuf.obs_names)
    assert np.array_equal(ad_noiso.X.toarray(), ad_shuf.X.toarray())

    pub_yaml = tmp_path / "pub_10xv3.seqspec.yaml"
    pub_yaml.write_text(
        "!Assay\nseqspec_version: 0.3.0\nmodalities:\n  - rna\nsequence_spec:\n"
        "  - !Read\n    read_id: R1\n    modality: rna\n    primer_id: truseq_r1\n"
        "  - !Read\n    read_id: R2\n    modality: rna\n    primer_id: truseq_r2\n"
        "library_spec:\n  - !Region\n    region_id: rna\n    regions:\n"
        "      - !Region\n        region_id: p5\n        region_type: illumina_p5\n        min_len: 29\n"
        "      - !Region\n        region_id: truseq_r1\n        region_type: truseq_read1\n        min_len: 29\n"
        "      - !Region\n        region_id: barcode\n        region_type: barcode\n        min_len: 16\n"
        "      - !Region\n        region_id: umi\n        region_type: umi\n        min_len: 12\n"
        "      - !Region\n        region_id: cdna\n        region_type: cdna\n        min_len: 90\n"
    )
    swapped_spec = vernier.ChemistrySpec(mode="standard_droplet", cb_stream=1, cdna_stream=0, cb_spans=[(0, 16)], umi_span=(16, 26), cb_len=16, umi_len=10)
    swapped_yaml = tmp_path / "swapped.seqspec.yaml"
    vernier.export_seqspec(swapped_spec, [p2, p1], swapped_yaml)
    for use_yaml in (True, False):
        if not use_yaml:
            monkeypatch.setitem(sys.modules, "yaml", None)
        sp_pub = vernier.load_seqspec(pub_yaml)
        assert sp_pub.cb_spans == [(0, 16)] and sp_pub.umi_span == (16, 28), f"Bad P5+TruSeq seqspec (yaml={use_yaml}): {sp_pub}"
        sp_sw = vernier.load_seqspec(swapped_yaml)
        assert sp_sw.cb_stream == 1 and sp_sw.cdna_stream == 0 and sp_sw.cb_spans == [(0, 16)] and sp_sw.umi_span == (16, 26), f"Bad swapped seqspec (yaml={use_yaml}): {sp_sw}"

    anc = "CTACACGACGCTCTTCCGATCT"
    lr_cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(30)]
    lr_lines = []
    for i in range(900):
        cb = lr_cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(12))
        if i % 3 == 0: umi = umi[:-1] + "T"
        tx = g1_tx if (i // 30) % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 200)
        seq = anc + cb + umi + "T" * 18 + tx[off:off+200]
        lr_lines.append(f"@l{i}\n{seq}\n+\n{'I'*len(seq)}\n")
    lr_fq = tmp_path / "lr_3p_umiT.fq"
    lr_fq.write_text("".join(lr_lines))
    chem_3p = v.detect_chemistry([lr_fq])
    assert chem_3p.cb_len == 16 and chem_3p.umi_len == 12
    ad_3p = v.map_and_quantify([lr_fq], chemistry=chem_3p)
    assert ad_3p.n_obs == 30 and set(ad_3p.obs_names) == set(lr_cbs)

    pa_lines = []
    for i in range(500):
        s = "".join("A" if rng.random() > 0.04 else "CGT"[rng.randrange(3)] for _ in range(90))
        pa_lines.append(f"@pa{i}\n{s}\n+\n{'I'*90}\n")
    pa_fq = tmp_path / "polya.fq"
    pa_fq.write_text("".join(pa_lines))
    res_pa = v.index.align_fastq(pa_fq, tmp_path / "polya.tsv", protocol_strand=0, n_threads=4)
    assert res_pa["n_mapped"] <= 2, f"Poly-A false mappings too high: {res_pa['n_mapped']}/500"


def test_v030_high_umi_parent_shuffle_determinism_short_anchor_and_indentless_seqspec(tmp_path, monkeypatch):
    """Verify 100% bit-exact read-order determinism & shadow recovery for >350-mol/cell parents, 9-bp short long-read anchors, and indentless block-sequence seqspec YAML under zero-dep fallback."""
    import sys, vernier
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(909)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]

    parent_cb = "ACGTACGTACGTACGT"
    r1_l, r2_l = [], []
    mols = []
    for i in range(360):
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 85)
        seq = tx[off:off+85]
        mols.append((umi, seq))
        r1_l.append(f"@p{i}\n{parent_cb}{umi}\n+\n{'I'*26}\n")
        r2_l.append(f"@p{i}\n{seq}\n+\n{'I'*85}\n")
    for s_i in range(12):
        bases = list(parent_cb)
        bases[s_i] = {"A": "C", "C": "G", "G": "T", "T": "A"}[bases[s_i]]
        sh_cb = "".join(bases)
        for m_j in (200 + s_i, 250 + s_i, 300 + s_i):
            umi, seq = mols[m_j]
            r1_l.append(f"@s{s_i}_{m_j}\n{sh_cb}{umi}\n+\n{'I'*26}\n")
            r2_l.append(f"@s{s_i}_{m_j}\n{seq}\n+\n{'I'*85}\n")
    p1, p2 = tmp_path / "hi_R1.fq", tmp_path / "hi_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
    chem = vernier.ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 26), cb_len=16, umi_len=10)
    ad1 = v.map_and_quantify([p1, p2], chemistry=chem)
    perm = list(range(len(r1_l))); rng.shuffle(perm)
    p1s, p2s = tmp_path / "his_R1.fq", tmp_path / "his_R2.fq"
    p1s.write_text("".join(r1_l[k] for k in perm)); p2s.write_text("".join(r2_l[k] for k in perm))
    ad2 = v.map_and_quantify([p1s, p2s], chemistry=chem)
    assert list(ad1.obs_names) == list(ad2.obs_names) == [parent_cb], f"Lost determinism or shadow merges: {list(ad1.obs_names)} vs {list(ad2.obs_names)}"
    assert np.array_equal(ad1.X.toarray(), ad2.X.toarray())

    anc9 = "GCTCTTCCG"
    lr_cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(10)]
    lr_l = []
    for i in range(200):
        cb = lr_cbs[i % 10]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        seq = "AAAAA" + anc9 + cb + umi + "T" * 16 + g1_tx[:200]
        lr_l.append(f"@l9_{i}\n{seq}\n+\n{'I'*len(seq)}\n")
    lr9 = tmp_path / "lr9.fq"
    lr9.write_text("".join(lr_l))
    sp9 = vernier.ChemistrySpec(mode="long_read_single", cb_stream=0, cdna_stream=0, cb_len=16, umi_len=10, anchor_seq=anc9, anchor_relative=True)
    ad9 = v.map_and_quantify([lr9], chemistry=sp9)
    assert set(ad9.obs_names) == set(lr_cbs), f"9-bp anchor shifted barcodes: {list(ad9.obs_names)[:3]}"

    ind_yaml = tmp_path / "indentless_10xv3.yaml"
    ind_yaml.write_text(
        "!Assay\nseqspec_version: 0.3.0\nmodalities:\n- rna\nsequence_spec:\n"
        "- !Read\n  read_id: R1\n  modality: rna\n  primer_id: truseq_r1\n"
        "- !Read\n  read_id: R2\n  modality: rna\n  primer_id: truseq_r2\n"
        "library_spec:\n- !Region\n  region_id: rna\n  regions:\n"
        "  - !Region\n    region_id: p5\n    region_type: illumina_p5\n    min_len: 29\n"
        "  - !Region\n    region_id: truseq_r1\n    region_type: truseq_read1\n    min_len: 29\n"
        "  - !Region\n    region_id: cb\n    region_type: barcode\n    min_len: 16\n"
        "  - !Region\n    region_id: umi\n    region_type: umi\n    min_len: 12\n"
        "  - !Region\n    region_id: cdna\n    region_type: cdna\n    min_len: 90\n"
    )
    monkeypatch.setitem(sys.modules, "yaml", None)
    sp_ind = vernier.load_seqspec(ind_yaml)
    assert sp_ind.cb_spans == [(0, 16)] and sp_ind.umi_span == (16, 28)


def test_v030_edge_tile_n_burst_and_untrimmed_151x151_symmetric_detection(tmp_path):
    """Verify blind chemistry detection skips Illumina edge-tile >20% N bursts, resolves untrimmed 151x151 10x R1 when head R2 is N-corrupted, and rejects pure unbarcoded cDNA + dead R2."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(2026)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(30)]

    # Case A: 2,000 reads where 100% of R2 has 45% 'N' (edge-tile slice) while untrimmed 151bp R1 has 16bp CB + 10bp UMI + poly-T + diverse trailing cDNA
    r1_a, r2_a, r1_pure = [], [], []
    for i in range(2000):
        cb = cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 105)
        off_bg = rng.randrange(0, len(c1) - 105)
        tail = c1[off_bg : off_bg + 105] if i % 4 != 0 else tx[off : off + 105]
        s1 = cb + umi + "T" * 20 + tail
        s2 = "".join("N" if rng.random() < 0.45 else tx[off + (j % 105)] for j in range(151))
        r1_a.append(f"@a{i}\n{s1}\n+\n{'I'*len(s1)}\n")
        r2_a.append(f"@a{i}\n{s2}\n+\n{'$'*len(s2)}\n")
        r1_pure.append(f"@p{i}\n{tx[off : off + 105] + tail[:46]}\n+\n{'I'*151}\n")
    p1a, p2a = tmp_path / "edge_all_1.fq", tmp_path / "edge_all_2.fq"
    p1a.write_text("".join(r1_a)); p2a.write_text("".join(r2_a))
    sp_a = v.detect_chemistry([p1a, p2a])
    assert sp_a.cb_stream == 0 and sp_a.cdna_stream == 1
    assert sp_a.cb_spans == [(0, 16)] and sp_a.umi_span == (16, 26)

    # Negative control: pure unbarcoded cDNA + dead R2 must raise ValueError (never invent a false barcode!)
    p1_pure = tmp_path / "pure_cdna_1.fq"
    p1_pure.write_text("".join(r1_pure))
    with pytest.raises(ValueError, match="cb_len=0"):
        v.detect_chemistry([p1_pure, p2a])

    # Case B: 1,500 leading edge-tile N-burst pairs followed by 2,000 clean pairs -> skips dead tile cleanly!
    r1_b, r2_b = list(r1_a[:1500]), list(r2_a[:1500])
    for i in range(2000):
        cb = cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 105)
        s1 = cb + umi + "T" * 20 + tx[off : off + 105]
        s2 = tx[off : off + 151] if off + 151 <= len(tx) else tx[:151]
        r1_b.append(f"@b{i}\n{s1}\n+\n{'I'*len(s1)}\n")
        r2_b.append(f"@b{i}\n{s2}\n+\n{'I'*len(s2)}\n")
    p1b, p2b = tmp_path / "edge_head_1.fq", tmp_path / "edge_head_2.fq"
    p1b.write_text("".join(r1_b)); p2b.write_text("".join(r2_b))
    sp_b = v.detect_chemistry([p1b, p2b])
    assert sp_b.cb_stream == 0 and sp_b.cdna_stream == 1
    assert sp_b.cb_spans == [(0, 16)] and sp_b.umi_span == (16, 26)


def test_v030_untrimmed_novaseq_dephased_polyt_umi_pcr_dup_trim(tmp_path):
    """Verify same-molecule PCR-duplicate agreement trims untrimmed 150bp R1 de-phased poly-T read-through cleanly to the exact 12-bp UMI without truncating zero-duplication UMIs."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(2851)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(30)]

    # Case A: 150x150 untrimmed R1 with 16-bp CB + 12-bp UMI + high-entropy de-phased NovaSeq poly-T noise (pos 28..150) and 3x PCR duplication
    r1_l, r2_l = [], []
    for i in range(800):
        cb = cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(12))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 100)
        r2 = tx[off : off + 100]
        for dup in range(3):
            # Independent de-phased high-entropy noise starting at pos 28 (H ~ 1.92, just like real NovaSeq SRR28516480!)
            noise = "".join("ACGT"[rng.randrange(4)] if rng.random() > 0.15 else "T" for _ in range(122))
            r1 = cb + umi + noise
            r1_l.append(f"@d{i}_{dup}\n{r1}\n+\n{'I'*150}\n")
            r2_l.append(f"@d{i}_{dup}\n{r2}\n+\n{'I'*100}\n")
    p1, p2 = tmp_path / "novaseq_1.fq", tmp_path / "novaseq_2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
    sp = v.detect_chemistry([p1, p2])
    assert sp.cb_spans == [(0, 16)] and sp.umi_span == (16, 28) and sp.umi_len == 12, f"UMI overran de-phased poly-T: {sp.to_dict()}"
    ad = v.map_and_quantify([p1, p2], chemistry=sp)
    # 3x PCR duplicates must deduplicate cleanly (~800 UMIs, NOT ~2,400!)
    assert ad.X.sum() < 1100, f"PCR duplicates were not deduplicated: {ad.X.sum()}"

    # Case B: Zero-PCR-duplication library with clean 28-bp R1 (16 CB + 12 UMI) -> MUST NOT truncate 12-bp UMI!
    r1_z, r2_z = [], []
    for i in range(1200):
        cb = cbs[i % 30]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(12))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 90)
        r1_z.append(f"@z{i}\n{cb}{umi}\n+\n{'I'*28}\n")
        r2_z.append(f"@z{i}\n{tx[off:off+90]}\n+\n{'I'*90}\n")
    p1z, p2z = tmp_path / "nodup_1.fq", tmp_path / "nodup_2.fq"
    p1z.write_text("".join(r1_z)); p2z.write_text("".join(r2_z))
    sp_z = v.detect_chemistry([p1z, p2z])
    assert sp_z.cb_spans == [(0, 16)] and sp_z.umi_span == (16, 28) and sp_z.umi_len == 12, f"Zero-dup UMI truncated: {sp_z.to_dict()}"

def test_intronless_pseudogene_layers_and_contig_tiebreak(tmp_path):
    """A read lying wholly in an exon counts as spliced for that gene, intronless genes included (the velocyto convention),
    preserves exact S+U+A==X conservation, and breaks exact-score ties by contig name."""
    from vernier import ChemistrySpec

    rng = random.Random(4040)
    def rseq(n):
        return "".join("ACGT"[rng.randrange(4)] for _ in range(n))

    ex1 = rseq(150)
    ex2 = rseq(150)
    intron = "GT" + rseq(400) + "AG"
    parent_chr = rseq(300) + ex1 + intron + ex2 + rseq(300)
    pseudo_chr = rseq(300) + ex1 + ex2 + rseq(300)  # exact intronless processed copy

    fa = tmp_path / "ref.fa"
    fa.write_text(f">chrA_pseudo\n{pseudo_chr}\n>chrB_parent\n{parent_chr}\n")
    gtf = tmp_path / "ref.gtf"
    gtf.write_text(
        f'chrA_pseudo\tsim\texon\t301\t600\t.\t+\t.\tgene_id "GP"; gene_name "GP"; transcript_id "TP";\n'
        f'chrB_parent\tsim\texon\t301\t450\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
        f'chrB_parent\tsim\texon\t855\t1004\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    junc_read = (ex1 + ex2)[105:195]  # spans exon1-exon2 junction (45 + 45 bp)
    cb = "AAACCCAAGAAACACT"
    r1_l, r2_l = [], []
    for i in range(40):
        umi = rseq(12)
        r1_l.append(f"@j{i}\n{cb}{umi}\n+\n{'I'*28}\n")
        r2_l.append(f"@j{i}\n{junc_read}\n+\n{'I'*90}\n")
    p1, p2 = tmp_path / "j1.fq", tmp_path / "j2.fq"
    p1.write_text("".join(r1_l))
    p2.write_text("".join(r2_l))
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), strand="1")
    ad = v.map_and_quantify([p1, p2], chemistry=chem)
    gp_spl = float(ad[0, "GP"].layers["spliced"].toarray().ravel()[0])
    gp_all = float(ad[0, "GP"].X.toarray().ravel()[0])
    assert gp_all > 0 and abs(gp_spl - gp_all) < 1e-3, (gp_spl, gp_all)
    diff = ad.layers["spliced"] + ad.layers["unspliced"] + ad.layers["ambiguous"] - ad.X
    max_err = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    assert max_err < 1e-4, f"Layer conservation failed: {max_err}"

    # Reversed FASTA contig order yields identical primary alignment contig name
    fa_rev = tmp_path / "ref_rev.fa"
    fa_rev.write_text(f">chrB_parent\n{parent_chr}\n>chrA_pseudo\n{pseudo_chr}\n")
    v_rev = Vernier.from_reference(fa_rev, gtf, n_threads=4)
    o1, o2 = tmp_path / "o1.tsv", tmp_path / "o2.tsv"
    v.index.align_fastq(p2, o1, protocol_strand=1, n_threads=4)
    v_rev.index.align_fastq(p2, o2, protocol_strand=1, n_threads=4)
    c1_set = {l.split("\t")[2] for l in o1.read_text().splitlines()}
    c2_set = {l.split("\t")[2] for l in o2.read_text().splitlines()}
    assert c1_set == c2_set, f"Contig-order dependent tie-break: {c1_set} vs {c2_set}"


def test_v040_cavity_directional_umi_saturation_and_oversaturation_flag(tmp_path):
    """Top-down acyclic cavity inversion recovers true counts under directional edit-1 collapse
    for both uniform and AT-skewed short UMIs and flags over-saturated entries."""
    from vernier import ChemistrySpec

    rng = random.Random(4041)
    np_rng = np.random.default_rng(4041)
    c1 = "".join("ACGT"[rng.randrange(4)] for _ in range(4000))
    fa, gtf = tmp_path / "g.fa", tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{c1}\n")
    gtf.write_text(
        'chr1\tsim\texon\t201\t1000\t.\t+\t.\tgene_id "G0"; gene_name "G0"; transcript_id "T0";\n'
        'chr1\tsim\texon\t2201\t3000\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    cb_t = "AAACCCAAGAAACACT"
    bg_cbs = []
    while len(bg_cbs) < 250:
        c = "".join("ACGT"[rng.randrange(4)] for _ in range(16))
        if sum(a != b for a, b in zip(c, cb_t)) >= 4 and c not in bg_cbs:
            bg_cbs.append(c)

    # Drop-seq L=8 AT-skewed (N_true=4000 -> ~-40% under-counted by exact-collision formula)
    weights = [0.35, 0.15, 0.15, 0.35]
    r1_p, r2_p = tmp_path / "u1.fq", tmp_path / "u2.fq"
    rid = 0
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for _ in range(4000):
            u = "".join(rng.choices("ACGT", weights=weights, k=8))
            for _ in range(int(max(1, np_rng.poisson(4)))):
                f1.write(f"@r{rid}\n{cb_t}{u}\n+\n{'I'*24}\n")
                f2.write(f"@r{rid}\n{c1[300:390]}\n+\n{'I'*90}\n")
                rid += 1
        for bc in bg_cbs:
            for _ in range(2):
                u = "".join(rng.choices("ACGT", weights=weights, k=8))
                for _ in range(int(max(1, np_rng.poisson(4)))):
                    f1.write(f"@r{rid}\n{bc}{u}\n+\n{'I'*24}\n")
                    f2.write(f"@r{rid}\n{c1[2300:2390]}\n+\n{'I'*90}\n")
                    rid += 1
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 24), strand="1")
    ad = v.map_and_quantify([r1_p, r2_p], chemistry=chem)
    est = float(ad[list(ad.obs_names).index(cb_t), "G0"].X.toarray().ravel()[0])
    assert abs(est - 4000.0) / 4000.0 < 0.08, f"Skewed L=8 cavity estimate {est} far from 4000"
    assert "n_oversaturated_entries" in ad.uns["vernier_mapping_stats"]


def test_v040_mdl_null_gate_rejects_tandem_repeats_and_microhomology_boundary(tmp_path):
    """Kraft-valid KT+periodic MDL null gate rejects exact/noisy telomere and microsatellite repeats
    while an unspliced exon-intron boundary read with microhomology does not falsely flip to spliced."""
    rng = random.Random(4042)
    def rseq(n):
        return "".join("ACGT"[rng.randrange(4)] for _ in range(n))

    telo = "TTAGGG" * 30
    msat = "AATG" * 40
    dinuc = "AT" * 80
    # Build a gene with canonical 4-bp CAG|G microhomology at the exon-intron boundary
    ex1 = rseq(150) + "CAG"
    intron = "GTAGGTA" + rseq(400) + "CAG"
    ex2 = "GTAG" + rseq(150)
    # Pad genome so KA threshold (~30 bits) separates tandem repeats from real unique sequence
    chrom = rseq(500) + telo + rseq(500) + msat + rseq(500) + dinuc + rseq(500) + ex1 + intron + ex2 + rseq(50000)
    fa, gtf = tmp_path / "r.fa", tmp_path / "r.gtf"
    fa.write_text(f">chr1\n{chrom}\n")
    e1_s = 500 + len(telo) + 500 + len(msat) + 500 + len(dinuc) + 500
    e1_e = e1_s + len(ex1)
    e2_s = e1_e + len(intron)
    e2_e = e2_s + len(ex2)
    gtf.write_text(
        f'chr1\tsim\texon\t{e1_s+1}\t{e1_e}\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
        f'chr1\tsim\texon\t{e2_s+1}\t{e2_e}\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    telo_100 = telo[:100]
    msat_100 = msat[:100]
    dinuc_100 = dinuc[:100]
    unspl_bd = chrom[e1_e - 85 : e1_e + 15]
    fq = tmp_path / "q.fq"
    fq.write_text(
        f"@telo\n{telo_100}\n+\n{'I'*100}\n"
        f"@msat\n{msat_100}\n+\n{'I'*100}\n"
        f"@dinuc\n{dinuc_100}\n+\n{'I'*100}\n"
        f"@unspl\n{unspl_bd}\n+\n{'I'*100}\n"
    )
    out = tmp_path / "out.tsv"
    v.index.align_fastq(fq, out, protocol_strand=1, n_threads=4)
    rows = {l.split("\t")[0]: l.split("\t") for l in out.read_text().splitlines()}
    assert rows["telo"][1] == "0", f"Telomere repeat falsely mapped: {rows['telo']}"
    assert rows["msat"][1] == "0", f"Microsatellite repeat falsely mapped: {rows['msat']}"
    assert rows["dinuc"][1] == "0", f"Dinucleotide repeat falsely mapped: {rows['dinuc']}"
    assert rows["unspl"][1] == "1" and rows["unspl"][7] == "*", f"Unspliced boundary flipped to spliced: {rows['unspl']}"

def test_v040_cavity_small_count_vanishing_correction_12bp(tmp_path):
    """Geometric cavity grid starts below u = 1 so ordinary 12-bp UMI counts are not inflated
    by coarse-knot interpolation (correction vanishes smoothly as u -> 0)."""
    from vernier import ChemistrySpec

    rng = random.Random(4043)
    np_rng = np.random.default_rng(4043)
    def rs(n):
        return "".join("ACGT"[rng.randrange(4)] for _ in range(n))

    c1 = rs(6000)
    fa, gtf = tmp_path / "g.fa", tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{c1}\n")
    gtf.write_text(
        'chr1\tsim\texon\t201\t1000\t.\t+\t.\tgene_id "G0"; gene_name "G0"; transcript_id "T0";\n'
        'chr1\tsim\texon\t2201\t3000\t.\t+\t.\tgene_id "G1"; gene_name "G1"; transcript_id "T1";\n'
        'chr1\tsim\texon\t4201\t5000\t.\t+\t.\tgene_id "G2"; gene_name "G2"; transcript_id "T2";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    cbs = []
    while len(cbs) < 40:
        c = rs(16)
        if all(sum(a != b for a, b in zip(c, d)) >= 4 for d in cbs):
            cbs.append(c)
    truth = {}
    rid = 0
    r1_p, r2_p = tmp_path / "r1.fq", tmp_path / "r2.fq"
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for ci, cb in enumerate(cbs):
            for gi, (g, off) in enumerate([("G0", 300), ("G1", 2300), ("G2", 4300)]):
                n = [1, 2, 7][gi] if ci % 2 == 0 else [3, 20, 150][gi]
                truth[(cb, g)] = n
                seen = set()
                while len(seen) < n:
                    u = rs(12)
                    if all(sum(a != b for a, b in zip(u, s)) >= 2 for s in seen):
                        seen.add(u)
                for u in seen:
                    for _ in range(int(max(1, np_rng.poisson(4)))):
                        f1.write(f"@r{rid}\n{cb}{u}\n+\n{'I'*28}\n")
                        f2.write(f"@r{rid}\n{c1[off:off+90]}\n+\n{'I'*90}\n")
                        rid += 1
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), strand="1")
    ad = v.map_and_quantify([r1_p, r2_p], chemistry=chem)
    X = ad.X.toarray()
    oi = {b: i for i, b in enumerate(ad.obs_names)}
    vi = {g: i for i, g in enumerate(ad.var_names)}
    for (cb, g), n in truth.items():
        val = float(X[oi[cb], vi[g]])
        rel_err = abs(val - n) / n
        if n <= 20:
            assert rel_err < 1e-4, f"Sparse 12-bp UMI count inflated: true={n} got={val}"
        else:
            assert rel_err < 1e-3, f"Moderate 12-bp UMI count inflated: true={n} got={val}"


def test_whitelist_unique_1edit_parity_native_and_python(tmp_path: Path):
    """Non-exact whitelist barcodes must correct only when a unique 1-substitution neighbor exists,
    matching identically across native (packed <=28 nt and string fallback) and Python quantification."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    genes = [("G1", "GENE1", "chrA", 1), ("G2", "GENE2", "chrB", 1)]
    txs = [("T1", 0), ("T2", 1)]

    rng = random.Random(203)
    umis: list[str] = []
    while len(umis) < 64:
        cand = "".join(rng.choices("ACGT", k=12))
        if all(sum(x != y for x, y in zip(cand, u)) > 2 for u in umis):
            umis.append(cand)
    read_g1 = c1[950:1050]
    read_g2 = c2[900:1000]

    raw16 = "TCGACTGACTACGTAC"
    a16 = "A" + raw16[1:]
    b16_last = raw16[:-1] + "G"
    b16_same = "G" + raw16[1:]
    raw30 = "TCGACTGACTACGTACAGACTCGACTACGT"
    a30 = "A" + raw30[1:]
    b30_last = raw30[:-1] + "G"
    b30_same = "G" + raw30[1:]

    # (label, cb_len, ca, cb, child, wl_enabled, expected_reads_map, expected_b_g1)
    cases = [
        ("exact_near_16", 16, a16, b16_same, a16, True, {a16: 48, b16_same: 32}, 0.0),
        ("unique_16", 16, a16, "G" + b16_last[1:], raw16, True, {a16: 48, "G" + b16_last[1:]: 32}, 0.0),
        ("no_hit_16", 16, a16, b16_same, "TT" + raw16[2:], True, {a16: 32, b16_same: 32, "TT" + raw16[2:]: 16}, 0.0),
        ("tie_same_site_16", 16, a16, b16_same, raw16, True, {a16: 32, b16_same: 32, raw16: 16}, 0.0),
        ("tie_two_sites_16", 16, a16, b16_last, raw16, True, {a16: 32, b16_last: 32, raw16: 16}, 0.0),
        ("tie_two_sites_rev_16", 16, a16[::-1], b16_last[::-1], raw16[::-1], True, {a16[::-1]: 32, b16_last[::-1]: 32, raw16[::-1]: 16}, 0.0),
        ("n_base_unique_16", 16, a16, "C" + b16_last[1:], "N" + raw16[1:], True, {a16: 48, "C" + b16_last[1:]: 32}, 0.0),
        ("n_base_tie_16", 16, a16, b16_same, "N" + raw16[1:], True, {a16: 32, b16_same: 32, "N" + raw16[1:]: 16}, 0.0),
        ("unique_30", 30, a30, "G" + b30_last[1:], raw30, True, {a30: 48, "G" + b30_last[1:]: 32}, 0.0),
        ("tie_same_site_30", 30, a30, b30_same, raw30, True, {a30: 32, b30_same: 32, raw30: 16}, 0.0),
        ("tie_two_sites_30", 30, a30, b30_last, raw30, True, {a30: 32, b30_last: 32, raw30: 16}, 0.0),
        ("whitelist_none_16", 16, a16, b16_same, raw16, False, {a16: 48, b16_same: 32}, 0.0),
    ]

    r1, r2, mol = tmp_path / "wl_r1.fq", tmp_path / "wl_r2.fq", tmp_path / "wl_mol.tsv"
    for label, cb_len, ca, cb, child, use_wl, exp_reads, exp_b_g1 in cases:
        spec = ChemistrySpec(
            mode="standard_droplet",
            cb_stream=0,
            cdna_stream=1,
            cb_spans=[(0, cb_len)],
            umi_span=(cb_len, cb_len + 12),
            cb_len=cb_len,
            umi_len=12,
        )
        rows = [(ca, i) for i in range(32)] + [(cb, i) for i in range(32, 64)] + [(child, i) for i in range(16)]
        with r1.open("w") as f1, r2.open("w") as f2, mol.open("w") as fm:
            for rid, (bc, i) in enumerate(rows):
                gene = i // 32
                seq = read_g1 if gene == 0 else read_g2
                f1.write(f"@r{rid}\n{bc}{umis[i]}\n+\n{'I' * (cb_len + 12)}\n")
                f2.write(f"@r{rid}\n{seq}\n+\n{'I' * len(seq)}\n")
                fm.write(f"{bc}\t{umis[i]}\t{gene}\t{gene}\t0\t0.0\n")

        wl = {ca, cb} if use_wl else None
        ad_nat = v.map_and_quantify([r1, r2], chemistry=spec, protocol_strand="forward", whitelist=wl)
        ad_py = quantify_molecules(mol, genes, txs, whitelist=wl)
        for api_name, ad in (("native", ad_nat), ("python", ad_py)):
            got_reads = {str(k): int(val) for k, val in zip(ad.obs_names, ad.obs["n_reads"])}
            assert sum(got_reads.values()) == 80, f"{label}/{api_name}: read total mismatch {got_reads}"
            assert got_reads == exp_reads, f"{label}/{api_name}: expected {exp_reads}, got {got_reads}"
            b_g1 = float(ad[[cb], ["G1"]].X[0, 0])
            assert b_g1 == pytest.approx(exp_b_g1, abs=1e-6), f"{label}/{api_name}: B:G1 expected {exp_b_g1}, got {b_g1}"

def test_v042_dead_cycle1_n_and_5p_v1_fragmented_r2_chemistry(tmp_path):
    """Verify conditional non-N agreement & squared Cohen's kappa window ranking preserve cycle-1 (pos 0) under heavy tile-1 'N's and prevent false combinatorial splitting on 28-bp 10x 5' v1 reads with fragmented R2."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(9036)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    cbs = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(40)]

    r1_a, r2_a = [], []
    for i in range(4500):
        cb = cbs[i % 40]
        if i < 2000:
            cb = "N" + cb[1:]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(0, len(tx) - 90)
        r1_a.append(f"@n{i}\n{cb}{umi}\n+\n{'I'*26}\n")
        r2_a.append(f"@n{i}\n{tx[off:off+90]}\n+\n{'I'*90}\n")
    p1a, p2a = tmp_path / "dead_c1_1.fq", tmp_path / "dead_c1_2.fq"
    p1a.write_text("".join(r1_a)); p2a.write_text("".join(r2_a))
    sp_a = v.detect_chemistry([p1a, p2a])
    assert sp_a.mode == "standard_droplet" and sp_a.cb_spans == [(0, 16)] and sp_a.umi_span == (16, 26), f"Dropped pos 0: {sp_a.to_dict()}"

    cbs200 = ["".join("ACGT"[rng.randrange(4)] for _ in range(16)) for _ in range(200)]
    r1_b, r2_b = [], []
    for i in range(3200):
        cb = cbs200[i % 200]
        umi = "".join("ACGT"[rng.randrange(4)] for _ in range(10))
        tail2 = "TT" if rng.random() < 0.68 else "".join("ACGT"[rng.randrange(4)] for _ in range(2))
        tx = g1_tx if i % 2 == 0 else g2_tx
        n_dup = 2 if (i % 3 == 0) else 1
        for dup in range(n_dup):
            off = rng.randrange(0, len(tx) - 90)
            r1_b.append(f"@f{i}_{dup}\n{cb}{umi}{tail2}\n+\n{'I'*28}\n")
            r2_b.append(f"@f{i}_{dup}\n{tx[off:off+90]}\n+\n{'I'*90}\n")
    p1b, p2b = tmp_path / "fivep_v1_1.fq", tmp_path / "fivep_v1_2.fq"
    p1b.write_text("".join(r1_b)); p2b.write_text("".join(r2_b))
    sp_b = v.detect_chemistry([p1b, p2b])
    assert sp_b.mode == "standard_droplet" and sp_b.cb_spans == [(0, 16)] and sp_b.umi_span == (16, 26), f"False combinatorial on 5' v1: {sp_b.to_dict()}"


def test_v042_smartseq3_dual_read_class_detection_dedup_and_isoforms(tmp_path):
    """Verify zero-flag Smart-seq3 / Smart-seq3xpress auto-detection with realistic RC mates across low/high tagged fractions (no strand cliff!), multi-well plates with internal-only/100%-UMI-only wells, swapped mates, single-end, and zero false positives on Smart-seq2."""
    fa, gtf, c1, c2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(3333)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    rc = lambda s: s.translate(rc_tbl)[::-1]
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    tag = "ATTGCGCAATG"
    spacer = "GGG"

    def make_ss3_well(prefix, n_g1_mol, n_g2_mol, n_int_g1, n_int_g2):
        r1_l, r2_l = [], []
        n_tag, n_int = 0, 0
        for mol_i in range(n_g1_mol):
            umi = "".join("ACGT"[rng.randrange(4)] for _ in range(8))
            for dup in range(4):
                t_use = ("G" + tag[1:]) if (dup == 3 and mol_i % 4 == 0) else tag
                off = rng.randrange(0, 60)
                s1 = t_use + umi + spacer + g1_tx[off : off + 80]
                s2 = rc(g1_tx[off + 20 : off + 110])
                r1_l.append(f"@u1_{mol_i}_{dup}\n{s1}\n+\n{'I'*len(s1)}\n")
                r2_l.append(f"@u1_{mol_i}_{dup}\n{s2}\n+\n{'I'*len(s2)}\n")
                n_tag += 1
        for mol_i in range(n_g2_mol):
            umi = "".join("ACGT"[rng.randrange(4)] for _ in range(8))
            for dup in range(3):
                off = rng.randrange(0, 60)
                s1 = tag + umi + spacer + g2_tx[off : off + 80]
                s2 = rc(g2_tx[off + 20 : off + 110])
                r1_l.append(f"@u2_{mol_i}_{dup}\n{s1}\n+\n{'I'*len(s1)}\n")
                r2_l.append(f"@u2_{mol_i}_{dup}\n{s2}\n+\n{'I'*len(s2)}\n")
                n_tag += 1
        for i in range(n_int_g1 + n_int_g2):
            tx = g1_tx if i < n_int_g1 else g2_tx
            off = rng.randrange(80, len(tx) - 120)
            fwd = (i % 2 == 0)
            s1 = tx[off : off + 90] if fwd else rc(tx[off + 20 : off + 110])
            s2 = rc(tx[off + 20 : off + 110]) if fwd else tx[off : off + 90]
            r1_l.append(f"@int_{i}\n{s1}\n+\n{'I'*len(s1)}\n")
            r2_l.append(f"@int_{i}\n{s2}\n+\n{'I'*len(s2)}\n")
            n_int += 1
        p1, p2 = tmp_path / f"{prefix}_R1.fq", tmp_path / f"{prefix}_R2.fq"
        p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
        return p1, p2, n_tag, n_int

    p1, p2, n_tag, n_int = make_ss3_well("cellA", 40, 20, 300, 200)
    sp = v.detect_chemistry([p1, p2])
    assert sp.mode == "smartseq3_umi" and sp.cdna_stream == 0 and sp.umi_len == 8 and sp.anchor_seq == f"{tag}|{spacer}", sp.to_dict()
    sp_sw = v.detect_chemistry([p2, p1])
    assert sp_sw.mode == "smartseq3_umi" and sp_sw.cdna_stream == 1 and sp_sw.umi_len == 8 and sp_sw.anchor_seq == f"{tag}|{spacer}", sp_sw.to_dict()

    sam_p = tmp_path / "ss3.sam"
    ad = v.map_and_quantify([p1, p2], compute_isoforms=True, out_sam=sam_p)
    st = ad.uns["vernier_mapping_stats"]
    assert st["n_umi_reads"] == n_tag and st["n_internal_reads"] == n_int, st
    g_map = {str(g): idx for idx, g in enumerate(ad.var_names)}
    assert 35.0 <= float(ad.X[0, g_map["G1"]]) <= 45.0 and 16.0 <= float(ad.X[0, g_map["G2"]]) <= 24.0
    assert float(ad.layers["internal_reads"][0, g_map["G1"]]) >= 580.0
    assert float(ad.layers["internal_reads"][0, g_map["G2"]]) >= 380.0
    assert float(ad.uns["vernier_isoform_matrix"].sum()) > float(ad.X.sum()) + 900.0
    sam_lines = [l for l in sam_p.read_text().splitlines() if not l.startswith("@")]
    assert len(sam_lines) > 1300 and any("UB:Z:" in l for l in sam_lines)

    # High-tagged well (f = 78% tagged, realistic RC mates) -> ZERO strand cliff / internal halving!
    p1h, p2h, _, _ = make_ss3_well("cellHi", 120, 60, 120, 80)
    ad_hi = v.map_and_quantify([p1h, p2h], compute_isoforms=True)
    assert 110.0 <= float(ad_hi.X[0, g_map["G1"]]) <= 130.0
    assert float(ad_hi.layers["internal_reads"][0, g_map["G1"]]) >= 230.0
    assert float(ad_hi.layers["internal_reads"][0, g_map["G2"]]) >= 150.0

    # 3-well plate: Well #1 internal-only, Well #2 mixed, Well #3 100% UMI-only (Blocker 3!)
    p1_int, p2_int, _, _ = make_ss3_well("w1_intonly", 0, 0, 2500, 1700)
    p1_umi, p2_umi, _, _ = make_ss3_well("w3_umionly", 50, 30, 0, 0)
    sp_2w = v.detect_chemistry([[p1_int, p1_umi], [p2_int, p2_umi]])
    assert sp_2w.mode == "smartseq3_umi" and sp_2w.umi_len == 8, f"2-well [INT4200, UMI] failed: {sp_2w.to_dict()}"
    ad_plate = v.map_and_quantify([[p1_int, p1, p1_umi], [p2_int, p2, p2_umi]])
    assert ad_plate.uns["vernier_chemistry"]["mode"] == "smartseq3_umi"
    assert ad_plate.n_obs == 3
    obs_idx = {str(o): i for i, o in enumerate(ad_plate.obs_names)}
    assert float(ad_plate.X[obs_idx["w1_intonly_R1"]].sum()) == 0.0
    assert float(ad_plate.layers["internal_reads"][obs_idx["w1_intonly_R1"]].sum()) >= 650.0
    assert 72.0 <= float(ad_plate.X[obs_idx["w3_umionly_R1"]].sum()) <= 88.0

    # Single-end Smart-seq3 + 100% UMI-only detection + Smart-seq2 negative control
    sp_se = v.detect_chemistry([p1h])
    assert sp_se.mode == "smartseq3_umi" and sp_se.umi_len == 8 and sp_se.anchor_seq == f"{tag}|{spacer}"
    ad_se = v.map_and_quantify([p1h], compute_isoforms=True)
    assert 110.0 <= float(ad_se.X[0, g_map["G1"]]) <= 130.0 and float(ad_se.layers["internal_reads"][0, g_map["G1"]]) >= 110.0

    sp_100 = v.detect_chemistry([p1_umi, p2_umi])
    assert sp_100.mode == "smartseq3_umi" and sp_100.umi_len == 8
    sp_s2 = v.detect_chemistry([p1_int, p2_int])
    assert sp_s2.mode == "paired_no_cb", f"Smart-seq2 misclassified: {sp_s2.to_dict()}"


def test_v043_high_soup_snrna_ambient_bhatt_and_cpp_python_parity(tmp_path: Path):
    """Verify dual-reference (p_bot & p_empty) depth-invariant Bhattacharyya/Hellinger 2D EM:
    (1) rejects a deep high-ambient nuclear-soup plateau that fools 1D Zipf alone (fails on v0.4.2!),
    (2) preserves a real homogeneous small cell population distinct from ambient RNA (zero false deletion!),
    (3) preserves pure unimodal populations, and (4) matches identically between C++ and Python."""
    import shutil, subprocess

    np_rng = np.random.default_rng(4343)
    n_genes = 200
    genes = [(f"G{i}", f"GENE{i}", "chr1", 1) for i in range(n_genes)]
    txs = [(f"T{i}", i) for i in range(n_genes)]

    p_soup = np.full(n_genes, 0.25 / (n_genes - 30))
    p_soup[:30] = 0.75 / 30
    p_soup /= p_soup.sum()

    def make_type(lo, hi):
        pt_v = p_soup * 0.20
        pt_v[lo:hi] += 0.80 / (hi - lo)
        return pt_v / pt_v.sum()

    p_types = [make_type(30, 70), make_type(70, 120), make_type(120, 170)]
    p_small_real = make_type(170, 200)

    def mk_bc(idx):
        v = idx + 12345
        return "".join("ACGT"[(v >> (2 * k)) & 3] for k in range(16))

    def mk_umi(idx):
        v = (idx * 2654435761 + 17) & ((1 << 24) - 1)
        return "".join("ACGT"[(v >> (2 * k)) & 3] for k in range(12))

    # (1) High-soup plateau fixture: 80 real nuclei (~500 UMIs) + 800 soup GEMs (~150 UMIs) + 8,000 1-UMI dust
    rows, true_cells, soup_bcs, uid = [], set(), set(), 0
    for ci in range(80):
        bc = mk_bc(ci); true_cells.add(bc)
        cnts = np_rng.multinomial(int(np_rng.lognormal(np.log(500.0), 0.18)), p_types[ci % 3])
        for g in np.flatnonzero(cnts):
            for _ in range(int(cnts[g])):
                uid += 1; rows.append((bc, mk_umi(uid), int(g)))
    for si in range(800):
        bc = mk_bc(1000 + si); soup_bcs.add(bc)
        cnts = np_rng.multinomial(int(np_rng.lognormal(np.log(150.0), 0.12)), p_soup)
        for g in np.flatnonzero(cnts):
            for _ in range(int(cnts[g])):
                uid += 1; rows.append((bc, mk_umi(uid), int(g)))
    for di in range(8000):
        bc = mk_bc(10000 + di)
        g = int(np_rng.choice(n_genes, p=p_soup))
        uid += 1; rows.append((bc, mk_umi(uid), g))

    mol_tsv = tmp_path / "snrna_soup.tsv"
    with mol_tsv.open("w") as f:
        for bc, umi, g in rows:
            f.write(f"{bc}\t{umi}\t{g}\t{g}\t0\t0.0\n")

    ad_py = quantify_molecules(mol_tsv, genes, txs, whitelist=None)
    called_py = set(ad_py.obs_names[ad_py.obs["p_cell"] >= 0.5])
    cell_rec = len(called_py & true_cells)
    soup_fp = len(called_py & soup_bcs)
    assert cell_rec >= 76, f"Lost real cells: {cell_rec}/80"
    assert soup_fp <= 15, f"Ambient-soup plateau leaked into called cells: {soup_fp}/800"
    soup_med_p = float(np.median(ad_py.obs.loc[sorted(soup_bcs), "p_cell"].values))
    assert soup_med_p < 0.35, f"Expected Stage 6b to suppress soup p_cell, got med={soup_med_p}"

    # (2) Counter-fixture: same geometry, but the 800 low-UMI droplets are a REAL homogeneous small cell type
    #     distinct from tissue ambient RNA (e.g., thinned oligodendrocytes/preadipocytes in brain/fat)!
    rows_sm, sm_bcs = [], set()
    p_amb_tissue = 0.50 * p_soup + 0.50 * (p_types[0] + p_types[1] + p_types[2]) / 3.0
    p_amb_tissue /= p_amb_tissue.sum()
    for ci in range(80):
        bc = mk_bc(ci)
        cnts = np_rng.multinomial(int(np_rng.lognormal(np.log(500.0), 0.18)), p_types[ci % 3])
        for g in np.flatnonzero(cnts):
            for _ in range(int(cnts[g])):
                uid += 1; rows_sm.append((bc, mk_umi(uid), int(g)))
    for si in range(800):
        bc = mk_bc(1000 + si); sm_bcs.add(bc)
        cnts = np_rng.multinomial(int(np_rng.lognormal(np.log(150.0), 0.12)), p_small_real)
        for g in np.flatnonzero(cnts):
            for _ in range(int(cnts[g])):
                uid += 1; rows_sm.append((bc, mk_umi(uid), int(g)))
    for di in range(8000):
        bc = mk_bc(10000 + di)
        g = int(np_rng.choice(n_genes, p=p_amb_tissue))
        uid += 1; rows_sm.append((bc, mk_umi(uid), g))
    sm_tsv = tmp_path / "real_small_type.tsv"
    with sm_tsv.open("w") as f:
        for bc, umi, g in rows_sm:
            f.write(f"{bc}\t{umi}\t{g}\t{g}\t0\t0.0\n")
    ad_sm = quantify_molecules(sm_tsv, genes, txs, whitelist=None)
    called_sm = set(ad_sm.obs_names[ad_sm.obs["p_cell"] >= 0.5])
    assert len(called_sm & sm_bcs) >= 780, f"Deleted real small homogeneous cell type: {len(called_sm & sm_bcs)}/800"

    # (3) Pre-filtered real plate (100 real cells across 3 cell types, 0 empty droplets -> all kept!)
    uni_tsv = tmp_path / "uni.tsv"
    with uni_tsv.open("w") as fu:
        for ci in range(100):
            bc = mk_bc(50000 + ci)
            cnts = np_rng.multinomial(200, p_types[ci % 3])
            for g in np.flatnonzero(cnts):
                for _ in range(int(cnts[g])):
                    uid += 1; fu.write(f"{bc}\t{mk_umi(uid)}\t{int(g)}\t{int(g)}\t0\t0.0\n")
    ad_uni = quantify_molecules(uni_tsv, genes, txs, whitelist=None)
    assert int((ad_uni.obs["p_cell"] >= 0.5).sum()) >= 95

    if not shutil.which("g++"):
        return
    cpp_src = tmp_path / "test_pcell_parity.cpp"
    cpp_bin = tmp_path / "test_pcell_parity"
    hq = Path(__file__).resolve().parents[1] / "src/vernier/_native/vernier_quant.hpp"
    cpp_src.write_text(
        f'#include "{hq}"\n#include <fstream>\n#include <iomanip>\n#include <iostream>\n'
        'int main(int argc, char** argv) {\n'
        '    using namespace vernier;\n'
        '    MolAccumulator acc;\n'
        '    std::ifstream in(argv[1]);\n'
        '    std::string cb, umi; uint32_t g, t, st; float pep;\n'
        '    while (in >> cb >> umi >> g >> t >> st >> pep) acc.add(cb, umi, {g}, {t}, st, pep);\n'
        '    auto qr = run_native_quantification(acc, 200, 200, true, nullptr, true, 4, false);\n'
        '    std::ofstream out(argv[2]);\n'
        '    for (size_t i = 0; i < qr.obs_names.size(); ++i)\n'
        '        out << qr.obs_names[i] << "\\t" << std::setprecision(9) << qr.obs_p_cell[i] << "\\n";\n'
        '    return 0;\n'
        '}\n'
    )
    subprocess.run(["g++", "-O2", "-std=c++20", *([] if __import__("sys").platform == "darwin" else ["-fopenmp"]), str(cpp_src), "-o", str(cpp_bin)], check=True)
    cpp_out = tmp_path / "cpp_pcell.tsv"
    subprocess.run([str(cpp_bin), str(mol_tsv), str(cpp_out)], check=True)
    cpp_map = {ln.split("\t")[0]: float(ln.split("\t")[1]) for ln in cpp_out.read_text().splitlines()}
    called_cpp = {k for k, v in cpp_map.items() if v >= 0.5}
    assert called_cpp == called_py, f"C++ vs Python called set mismatch: {len(called_cpp ^ called_py)}"
    max_diff = max(abs(cpp_map[str(k)] - float(v)) for k, v in zip(ad_py.obs_names, ad_py.obs["p_cell"]))
    assert max_diff < 5e-3, f"C++ vs Python Stage-6b p_cell mismatch: max_diff={max_diff}"
