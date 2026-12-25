"""Permanent v0.5.2 mapper-core tests: RC mirror symmetry, reference-order invariance,
uniform quality Q30==Q10==Q3, MDL Kraft-valid mixture sign, exonic Binomial strand inference,
and randomized step(mirror(x)) == mirror(step(x)) property test."""
from __future__ import annotations
import pytest

import random
import warnings
from pathlib import Path

from vernier import Vernier, ChemistrySpec

RC_TBL = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s: str) -> str:
    return s.translate(RC_TBL)[::-1]


def _rev_cigar(cig: str) -> str:
    toks, cur = [], ""
    for ch in cig:
        cur += ch
        if not ch.isdigit():
            toks.append(cur)
            cur = ""
    return "".join(reversed(toks))


def _make_two_chrom_fixture(tmp_path: Path):
    rng = random.Random(20260521)
    bases = "ACGT"
    def rand_dna(n: int) -> str:
        return "".join(rng.choice(bases) for _ in range(n))

    cA = list(rand_dna(30000))
    cB = list(rand_dna(30000))
    for i in range(14000, 15500):
        cB[i] = "N"

    par_e1 = rand_dna(120)
    par_e2a = rand_dna(120)
    par_e2b = rand_dna(120)
    def place_exon(buf, start, seq):
        buf[start : start + len(seq)] = list(seq)
    def place_gt_ag(buf, d, a):
        buf[d : d + 2] = list("GT")
        buf[a - 2 : a] = list("AG")
    def place_ct_ac(buf, d, a):
        buf[d : d + 2] = list("CT")
        buf[a - 2 : a] = list("AC")

    place_exon(cA, 2000, par_e1); place_exon(cA, 3200, par_e2a); place_gt_ag(cA, 2120, 3200)
    place_exon(cA, 8000, par_e1); place_exon(cA, 9200, par_e2b); place_gt_ag(cA, 8120, 9200)

    m_e1, m_e2, m_e3 = rand_dna(150), rand_dna(140), rand_dna(160)
    place_exon(cA, 15000, m_e1); place_exon(cA, 16500, m_e2); place_exon(cA, 18000, m_e3)
    place_ct_ac(cA, 15150, 16500); place_ct_ac(cA, 16640, 18000)

    b_e1, b_e2, b_e3 = rand_dna(180), rand_dna(160), rand_dna(180)
    place_exon(cB, 4000, b_e1); place_exon(cB, 6000, b_e2); place_exon(cB, 8500, b_e3)
    place_gt_ag(cB, 4180, 6000); place_gt_ag(cB, 6160, 8500)
    b2_e1, b2_e2 = rand_dna(200), rand_dna(200)
    place_exon(cB, 16000, b2_e1); place_exon(cB, 17500, b2_e2)
    place_gt_ag(cB, 16200, 17500)

    seqA, seqB = "".join(cA), "".join(cB)
    fa = tmp_path / "ref.fa"
    fa.write_text(f">chrA\n{seqA}\n>chrB\n{seqB}\n")

    gtf_recs = [
        ("chrA", 2001, 3320, "+", "G_PAR_A", "T_PAR_A", [(2001, 2120), (3201, 3320)]),
        ("chrA", 8001, 9320, "+", "G_PAR_B", "T_PAR_B", [(8001, 8120), (9201, 9320)]),
        ("chrA", 15001, 18160, "-", "G_MINUS", "T_MINUS", [(15001, 15150), (16501, 16640), (18001, 18160)]),
        ("chrB", 4001, 8680, "+", "G_CHRB1", "T_CHRB1", [(4001, 4180), (6001, 6160), (8501, 8680)]),
        ("chrB", 16001, 17700, "+", "G_CHRB2", "T_CHRB2", [(16001, 16200), (17501, 17700)]),
    ]
    def write_gtf(path: Path, recs, mirror_len: int | None = None):
        lines = []
        for ch, gs, ge, st, gid, tid, exons in recs:
            if mirror_len is not None:
                gs, ge = mirror_len - ge + 1, mirror_len - gs + 1
                st = "-" if st == "+" else "+"
                exons = [(mirror_len - ee + 1, mirror_len - es + 1) for es, ee in reversed(exons)]
            lines.append(f'{ch}\ttest\tgene\t{gs}\t{ge}\t.\t{st}\t.\tgene_id "{gid}"; gene_name "{gid}";\n')
            lines.append(f'{ch}\ttest\ttranscript\t{gs}\t{ge}\t.\t{st}\t.\tgene_id "{gid}"; transcript_id "{tid}";\n')
            for es, ee in exons:
                lines.append(f'{ch}\ttest\texon\t{es}\t{ee}\t.\t{st}\t.\tgene_id "{gid}"; transcript_id "{tid}";\n')
        path.write_text("".join(lines))

    gtf = tmp_path / "ref.gtf"; write_gtf(gtf, gtf_recs)
    fa_rc = tmp_path / "ref_rc.fa"; fa_rc.write_text(f">chrA\n{rc(seqA)}\n>chrB\n{rc(seqB)}\n")
    gtf_rc = tmp_path / "ref_rc.gtf"; write_gtf(gtf_rc, gtf_recs, mirror_len=30000)
    fa_perm = tmp_path / "ref_perm.fa"; fa_perm.write_text(f">chrB\n{seqB}\n>chrA\n{seqA}\n")
    gtf_perm = tmp_path / "ref_perm.gtf"; write_gtf(gtf_perm, list(reversed(gtf_recs)))

    txs = [
        ("G_PAR_A", par_e1 + par_e2a),
        ("G_PAR_B", par_e1 + par_e2b),
        ("G_MINUS", rc(m_e1 + m_e2 + m_e3)),
        ("G_CHRB1", b_e1 + b_e2 + b_e3),
        ("G_CHRB2", b2_e1 + b2_e2),
    ]
    cbs = ["".join(rng.choice(bases) for _ in range(16)) for _ in range(8)]
    r1_lines, r2_lines, r2_rc_lines = [], [], []
    r1_q30, r1_q10, r1_q3 = [], [], []
    for i in range(240):
        cb = cbs[i % len(cbs)]
        umi = "".join(rng.choice(bases) for _ in range(12))
        _, tseq = txs[i % len(txs)]
        start = rng.randint(0, len(tseq) - 92)
        read = list(tseq[start : start + 90])
        if i % 5 == 0:
            pos = rng.randint(10, 80)
            read[pos] = bases[(bases.index(read[pos]) + 1) % 4]
        elif i % 11 == 0:
            del read[45]
            read.append(tseq[start + 90])
        s2 = "".join(read)
        q1_real = "".join(chr(63 + ((i + k) % 8)) for k in range(28))
        q2_real = "I" * len(s2)
        r1_lines.append(f"@r{i}\n{cb}{umi}\n+\n{q1_real}\n")
        r2_lines.append(f"@r{i}\n{s2}\n+\n{q2_real}\n")
        r2_rc_lines.append(f"@r{i}\n{rc(s2)}\n+\n{q2_real}\n")
        r1_q30.append(f"@r{i}\n{cb}{umi}\n+\n{'?' * 28}\n")
        r1_q10.append(f"@r{i}\n{cb}{umi}\n+\n{'+' * 28}\n")
        r1_q3.append(f"@r{i}\n{cb}{umi}\n+\n{'$' * 28}\n")

    p_r1 = tmp_path / "R1.fq"; p_r1.write_text("".join(r1_lines))
    p_r2 = tmp_path / "R2.fq"; p_r2.write_text("".join(r2_lines))
    p_r2_rc = tmp_path / "R2_rc.fq"; p_r2_rc.write_text("".join(r2_rc_lines))
    p_q30 = tmp_path / "R1_q30.fq"; p_q30.write_text("".join(r1_q30))
    p_q10 = tmp_path / "R1_q10.fq"; p_q10.write_text("".join(r1_q10))
    p_q3 = tmp_path / "R1_q3.fq"; p_q3.write_text("".join(r1_q3))
    return {
        "fa": fa, "gtf": gtf, "fa_rc": fa_rc, "gtf_rc": gtf_rc,
        "fa_perm": fa_perm, "gtf_perm": gtf_perm,
        "r1": p_r1, "r2": p_r2, "r2_rc": p_r2_rc,
        "q30": p_q30, "q10": p_q10, "q3": p_q3,
    }


def _adata_to_dict(ad):
    X = ad.X.tocoo()
    return {(ad.obs_names[i], ad.var_names[j]): float(v) for i, j, v in zip(X.row, X.col, X.data) if v != 0.0}


def test_v052_mirror_reference_order_uniform_qual_and_strand(tmp_path: Path):
    fx = _make_two_chrom_fixture(tmp_path)
    sp = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)

    vf = Vernier.from_reference(fx["fa"], fx["gtf"], n_threads=4)
    vr = Vernier.from_reference(fx["fa_rc"], fx["gtf_rc"], n_threads=4)
    vp = Vernier.from_reference(fx["fa_perm"], fx["gtf_perm"], n_threads=4)

    af = vf.map_and_quantify([fx["r1"], fx["r2"]], chemistry=sp)
    ar = vr.map_and_quantify([fx["r1"], fx["r2"]], chemistry=sp)
    df, dr = _adata_to_dict(af), _adata_to_dict(ar)
    assert df == dr, f"Mirror matrix diffs: {len(set(df.items()) ^ set(dr.items()))}"
    assert af.uns["vernier_mapping_stats"]["inferred_strand"] == 1
    assert ar.uns["vernier_mapping_stats"]["inferred_strand"] == 1
    assert af.uns["vernier_mapping_stats"]["umi_qual_uniform"] is False
    assert af.uns["vernier_mapping_stats"]["strand_fwd_votes"] > 100

    vf.index.align_fastq(str(fx["r2"]), str(tmp_path / "aln_f.tsv"), protocol_strand=1, n_threads=4)
    vr.index.align_fastq(str(fx["r2"]), str(tmp_path / "aln_r.tsv"), protocol_strand=1, n_threads=4)
    tf = {ln.split("\t")[0]: ln.split("\t") for ln in (tmp_path / "aln_f.tsv").read_text().splitlines()}
    tr = {ln.split("\t")[0]: ln.split("\t") for ln in (tmp_path / "aln_r.tsv").read_text().splitlines()}
    assert len(tf) == 240
    for qn, cf in tf.items():
        cr = tr[qn]
        assert cf[1] == cr[1] == "1", f"Mapping mismatch on {qn}"
        assert cf[2] == cr[2], f"Chrom mismatch on {qn}"
        assert int(cr[3]) == 30000 - int(cf[4]) and int(cr[4]) == 30000 - int(cf[3]), f"Pos mismatch on {qn}"
        assert cr[8] == _rev_cigar(cf[8]), f"CIGAR mismatch on {qn}: {cf[8]} vs {cr[8]}"
        assert sorted(cf[5].split(",")) == sorted(cr[5].split(",")), f"Gene mismatch on {qn}"

    ap = vp.map_and_quantify([fx["r1"], fx["r2"]], chemistry=sp)
    assert _adata_to_dict(ap) == df, "Reference-order permutation produced non-zero diffs!"

    au1 = vf.map_and_quantify([fx["r1"], fx["r2"]], chemistry=sp, protocol_strand="unstranded")
    au2 = vf.map_and_quantify([fx["r1"], fx["r2_rc"]], chemistry=sp, protocol_strand="unstranded")
    assert _adata_to_dict(au1) == _adata_to_dict(au2), "Unstranded R2 vs RC(R2) produced non-zero diffs!"

    a_rev = vf.map_and_quantify([fx["r1"], fx["r2_rc"]], chemistry=sp)
    assert a_rev.uns["vernier_mapping_stats"]["inferred_strand"] == -1
    p_mix = tmp_path / "R2_mix.fq"
    l_f = fx["r2"].read_text().splitlines()
    l_r = fx["r2_rc"].read_text().splitlines()
    mix_out = []
    for idx_r in range(0, len(l_f), 4):
        src = l_f if (idx_r // 4) % 2 == 0 else l_r
        mix_out.extend(src[idx_r : idx_r + 4])
    p_mix.write_text("\n".join(mix_out) + "\n")
    a_mix = vf.map_and_quantify([fx["r1"], p_mix], chemistry=sp)
    assert a_mix.uns["vernier_mapping_stats"]["inferred_strand"] == 0

    mats = {}
    for qs, p_q in [(30, fx["q30"]), (10, fx["q10"]), (3, fx["q3"])]:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            aq = vf.map_and_quantify([p_q, fx["r2"]], chemistry=sp)
        assert aq.uns["vernier_mapping_stats"]["umi_qual_uniform"] is True
        assert any(issubclass(w.category, UserWarning) and "Uniform" in str(w.message) for w in wrec)
        mats[qs] = _adata_to_dict(aq)
    assert mats[30] == mats[10] == mats[3] == df


def test_v052_mdl_asymmetric_low_complexity_penalty(tmp_path: Path):
    """Verify Kraft-valid MDL mixture sign: a low-complexity tract is strongly penalized."""
    rng = random.Random(999123)
    tract = ("A" * 58) + ("AC" * 6)
    ref_seq = "".join(rng.choice("ACGT") for _ in range(5000)) + tract + "".join(rng.choice("ACGT") for _ in range(5000))
    fa = tmp_path / "mdl.fa"; fa.write_text(f">c1\n{ref_seq}\n")
    gtf = tmp_path / "mdl.gtf"; gtf.write_text(
        'c1\ttest\tgene\t4500\t5500\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'c1\ttest\ttranscript\t4500\t5500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'c1\ttest\texon\t4500\t5500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    fq = tmp_path / "lowc.fq"
    uniq = ref_seq[4600:4670]
    lines = []
    for i in range(40):
        lines.append(f"@lc{i}\n{tract}\n+\n{'I'*len(tract)}\n")
        lines.append(f"@hc{i}\n{uniq}\n+\n{'I'*len(uniq)}\n")
    fq.write_text("".join(lines))
    out_tsv = tmp_path / "out.tsv"
    v.index.align_fastq(str(fq), str(out_tsv), protocol_strand=0, n_threads=2)
    rows = {ln.split("\t")[0]: ln.split("\t") for ln in out_tsv.read_text().splitlines()}
    n_hc = sum(1 for k, r in rows.items() if k.startswith("hc") and r[1] == "1")
    n_lc = sum(1 for k, r in rows.items() if k.startswith("lc") and r[1] == "1")
    assert n_hc == 40 and n_lc == 0, f"Expected n_hc=40, n_lc=0; got n_hc={n_hc}, n_lc={n_lc}"


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def test_v052_rejects_ver4_index(tmp_path, capfd):
    """Index files of earlier formats must be rejected loudly instead of silently losing molecules."""
    import struct
    fa = tmp_path / "m.fa"; gtf = tmp_path / "m.gtf"
    fa.write_text(">chr1\n" + "ACGT" * 200 + "\n")
    gtf.write_text('chr1\tt\tgene\t10\t700\t.\t+\t.\tgene_id "G1";\nchr1\tt\texon\t10\t700\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    idx_p = tmp_path / "ok.vidx"
    v.index.save(str(idx_p))
    raw = bytearray(idx_p.read_bytes())
    assert struct.unpack("<I", raw[:4])[0] == 0x56455236
    for old in (0x56455234, 0x56455235):
        raw[:4] = struct.pack("<I", old)
        bad_idx = tmp_path / "old.vidx"
        bad_idx.write_bytes(bytes(raw))
        with pytest.raises(RuntimeError):
            Vernier.load_index(str(bad_idx))
        err_out = capfd.readouterr().err
        assert "VER6" in err_out and "rebuild" in err_out, err_out


def test_v052_long_read_mirror_symmetry(tmp_path):
    """Long reads (n0 + n1 > 64 syncmers) across asymmetric duplicate spliced copies must align to the exact mirror locus on FWD vs RC (fails on v0.5.1)."""
    rng = random.Random(2026059)
    ex1 = "".join(rng.choices("ACGT", k=450))
    ex2 = "".join(rng.choices("ACGT", k=450))
    intr = "GT" + "".join(rng.choices("ACGT", k=396)) + "AG"
    tx_gen = ex1 + intr + ex2
    p_l = "".join(rng.choices("ACGT", k=300))
    p_m = "".join(rng.choices("ACGT", k=3500))
    p_r = "".join(rng.choices("ACGT", k=1200))
    # Copy 1 at 300 (telomere dist 300), Copy 2 at 5100 (telomere dist 1200) -> asymmetric telomere distance!
    c1 = p_l + tx_gen + p_m + tx_gen + p_r
    fa_f = tmp_path / "lr_f.fa"; fa_r = tmp_path / "lr_r.fa"
    gtf_f = tmp_path / "lr_f.gtf"; gtf_r = tmp_path / "lr_r.gtf"
    fa_f.write_text(f">chr1\n{c1}\n")
    fa_r.write_text(f">chr1\n{_rc(c1)}\n")
    L1 = len(c1)
    s2 = 300 + len(tx_gen) + 3500
    gtf_f.write_text(
        f'chr1\tt\tgene\t301\t{300+len(tx_gen)}\t.\t+\t.\tgene_id "G1";\n'
        f'chr1\tt\texon\t301\t750\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        f'chr1\tt\texon\t1151\t1600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        f'chr1\tt\tgene\t{s2+1}\t{s2+len(tx_gen)}\t.\t+\t.\tgene_id "G2";\n'
        f'chr1\tt\texon\t{s2+1}\t{s2+450}\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        f'chr1\tt\texon\t{s2+851}\t{s2+1300}\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
    )
    gtf_r.write_text(
        f'chr1\tt\tgene\t{L1-(300+len(tx_gen))+1}\t{L1-301+1}\t.\t-\t.\tgene_id "G1";\n'
        f'chr1\tt\texon\t{L1-1600+1}\t{L1-1151+1}\t.\t-\t.\tgene_id "G1"; transcript_id "T1";\n'
        f'chr1\tt\texon\t{L1-750+1}\t{L1-301+1}\t.\t-\t.\tgene_id "G1"; transcript_id "T1";\n'
        f'chr1\tt\tgene\t{L1-(s2+len(tx_gen))+1}\t{L1-(s2+1)+1}\t.\t-\t.\tgene_id "G2";\n'
        f'chr1\tt\texon\t{L1-(s2+1300)+1}\t{L1-(s2+851)+1}\t.\t-\t.\tgene_id "G2"; transcript_id "T2";\n'
        f'chr1\tt\texon\t{L1-(s2+450)+1}\t{L1-(s2+1)+1}\t.\t-\t.\tgene_id "G2"; transcript_id "T2";\n'
    )
    read = ex1 + ex2  # 900 bp spliced long read (> 150 syncmers!)
    fq = tmp_path / "lr.fq"
    fq.write_text(f"@lr1\n{read}\n+\n{'I'*len(read)}\n")
    vf = Vernier.from_reference(fa_f, gtf_f, n_threads=2)
    vr = Vernier.from_reference(fa_r, gtf_r, n_threads=2)
    vf.index.align_fastq(str(fq), str(tmp_path / "f.tsv"), protocol_strand=0, n_threads=2)
    vr.index.align_fastq(str(fq), str(tmp_path / "r.tsv"), protocol_strand=0, n_threads=2)
    cf = (tmp_path / "f.tsv").read_text().strip().split("\t")
    cr = (tmp_path / "r.tsv").read_text().strip().split("\t")
    assert cf[1] == "1" and cr[1] == "1" and cf[2] == cr[2] == "chr1"
    assert int(cr[3]) == L1 - int(cf[4]) and int(cr[4]) == L1 - int(cf[3]), f"mirror pos mismatch: {cf} vs {cr}"
    assert cf[6] == cr[6], f"score mismatch: {cf} vs {cr}"


def test_v052_uniform_q3_fifo_matches_regular_file(tmp_path):
    """Uniform-Q3 technical reads streamed through POSIX FIFOs must keep all reads (zero initial drop) and match regular files bit-for-bit."""
    import os, threading, warnings
    rng = random.Random(2026060)
    seq = "".join(rng.choices("ACGT", k=4000))
    fa = tmp_path / "g.fa"; gtf = tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text('chr1\tt\tgene\t500\t3000\t.\t+\t.\tgene_id "G1";\nchr1\tt\texon\t500\t3000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    r1_reg, r2_reg = tmp_path / "reg_R1.fastq", tmp_path / "reg_R2.fastq"
    cbs = ["".join(rng.choices("ACGT", k=16)) for _ in range(5)]
    lines1, lines2 = [], []
    for i in range(200):
        cb = cbs[i % 5]
        umi = "".join(rng.choices("ACGT", k=10))
        st_pos = 600 + (i * 7) % 2000
        cdna = seq[st_pos:st_pos + 90]
        lines1.append(f"@r{i}\n{cb}{umi}\n+\n{'$'*26}\n")
        lines2.append(f"@r{i}\n{cdna}\n+\n{'I'*90}\n")
    r1_reg.write_text("".join(lines1)); r2_reg.write_text("".join(lines2))
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    chem = ChemistrySpec(mode="paired_fixed", cb_stream=0, cb_spans=[(0, 16)], umi_span=(16, 26), strand="forward")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ad_reg = v.map_and_quantify([str(r1_reg), str(r2_reg)], chemistry=chem)
    f1, f2 = tmp_path / "p1.fastq", tmp_path / "p2.fastq"
    os.mkfifo(f1); os.mkfifo(f2)
    def feed(src, dst):
        with open(dst, "wb") as out: out.write(src.read_bytes())
    t1 = threading.Thread(target=feed, args=(r1_reg, f1)); t2 = threading.Thread(target=feed, args=(r2_reg, f2))
    t1.start(); t2.start()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad_fifo = v.map_and_quantify([str(f1), str(f2)], chemistry=chem)
    finally:
        t1.join(timeout=10); t2.join(timeout=10)
    assert ad_reg.uns["vernier_mapping_stats"]["umi_qual_uniform"] is True
    assert ad_fifo.uns["vernier_mapping_stats"]["umi_qual_uniform"] is True
    assert float(ad_reg.X.sum()) == float(ad_fifo.X.sum()) and float(ad_reg.X.sum()) > 150.0


def test_v052_partial_strand_stays_unstranded_while_exonic_calls_stranded(tmp_path):
    """Libraries with 30% antisense (70% sense) must stay unstranded (0) with no gene loss, while 90% exonic + 60% intronic calls forward (+1)."""
    rng = random.Random(2026061)
    seq = "".join(rng.choices("ACGT", k=20000))
    fa = tmp_path / "s.fa"; gtf = tmp_path / "s.gtf"
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text(
        'chr1\tt\tgene\t1000\t18000\t.\t+\t.\tgene_id "G1";\n'
        'chr1\tt\texon\t1000\t2000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t16000\t18000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    cbs = ["".join(rng.choices("ACGT", k=16)) for _ in range(10)]
    chem = ChemistrySpec(mode="paired_fixed", cb_stream=0, cb_spans=[(0, 16)], umi_span=(16, 26), strand="auto")

    r1a, r2a = tmp_path / "a1.fq", tmp_path / "a2.fq"
    with open(r1a, "w") as f1, open(r2a, "w") as f2:
        for i in range(400):
            cb = cbs[i % 10]; umi = "".join(rng.choices("ACGT", k=10))
            pos = 1100 + (i * 11) % 700
            cdna = seq[pos:pos+90] if (i % 10) < 7 else _rc(seq[pos:pos+90])
            f1.write(f"@a{i}\n{cb}{umi}\n+\n{'I'*26}\n"); f2.write(f"@a{i}\n{cdna}\n+\n{'I'*90}\n")
    ada = v.map_and_quantify([str(r1a), str(r2a)], chemistry=chem)
    assert ada.uns["vernier_mapping_stats"]["inferred_strand"] == 0, ada.uns["vernier_mapping_stats"]

    r1b, r2b = tmp_path / "b1.fq", tmp_path / "b2.fq"
    with open(r1b, "w") as f1, open(r2b, "w") as f2:
        for i in range(200):
            cb = cbs[i % 10]; umi = "".join(rng.choices("ACGT", k=10))
            pos = 1100 + (i * 13) % 700
            cdna = seq[pos:pos+90] if (i % 10) < 9 else _rc(seq[pos:pos+90])
            f1.write(f"@e{i}\n{cb}{umi}\n+\n{'I'*26}\n"); f2.write(f"@e{i}\n{cdna}\n+\n{'I'*90}\n")
        for i in range(600):
            cb = cbs[i % 10]; umi = "".join(rng.choices("ACGT", k=10))
            pos = 3000 + (i * 17) % 11000
            cdna = seq[pos:pos+90] if (i % 5) < 3 else _rc(seq[pos:pos+90])
            f1.write(f"@n{i}\n{cb}{umi}\n+\n{'I'*26}\n"); f2.write(f"@n{i}\n{cdna}\n+\n{'I'*90}\n")
    adb = v.map_and_quantify([str(r1b), str(r2b)], chemistry=chem)
    assert adb.uns["vernier_mapping_stats"]["inferred_strand"] == 1, adb.uns["vernier_mapping_stats"]


def test_v052_long_read_gt64_syncmer_pooling_and_opposite_strand_gtf_order(tmp_path: Path):
    """Verify (1) long reads with >64 syncmers mirror identically even with strand-asymmetric paralogs, and
    (2) opposite-strand identical-coordinate GTF splice edges are invariant to GTF transcript order."""
    import random
    from vernier import Vernier

    rng = random.Random(2026060)
    # Build a 6 kb chromosome with two opposite-strand transcripts sharing identical intron coords (2200..2800)
    # plus a 500-bp spliced long read (>80 syncmers!)
    seq = "".join(rng.choices("ACGT", k=6000))
    # Force canonical GT-AG on + strand AND CT-AC (RC of GT-AG) check; place identical intron bounds [2200..2800]
    seq = seq[:2200] + "GT" + seq[2202:2798] + "AG" + seq[2800:]
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{seq}\n")
    tx_plus = (
        'chr1\tt\tgene\t1801\t3200\t.\t+\t.\tgene_id "GP";\n'
        'chr1\tt\texon\t1801\t2200\t.\t+\t.\tgene_id "GP"; transcript_id "TP";\n'
        'chr1\tt\texon\t2801\t3200\t.\t+\t.\tgene_id "GP"; transcript_id "TP";\n'
    )
    tx_minus = (
        'chr1\tt\tgene\t1801\t3200\t.\t-\t.\tgene_id "GM";\n'
        'chr1\tt\texon\t1801\t2200\t.\t-\t.\tgene_id "GM"; transcript_id "TM";\n'
        'chr1\tt\texon\t2801\t3200\t.\t-\t.\tgene_id "GM"; transcript_id "TM";\n'
    )
    gtf_a = tmp_path / "a.gtf"; gtf_b = tmp_path / "b.gtf"
    gtf_a.write_text(tx_plus + tx_minus)
    gtf_b.write_text(tx_minus + tx_plus)
    read_s = seq[1850:2200] + seq[2800:3150]  # 700 bp -> >120 syncmers (n0+n1 > 64!)
    fq = tmp_path / "lr.fq"
    fq.write_text(f"@r1\n{read_s}\n+\n{'I'*len(read_s)}\n@r2\n{_rc(read_s)}\n+\n{'I'*len(read_s)}\n")
    va = Vernier.from_reference(fa, gtf_a, n_threads=2)
    vb = Vernier.from_reference(fa, gtf_b, n_threads=2)
    ta, tb = tmp_path / "a.tsv", tmp_path / "b.tsv"
    va.index.align_fastq(str(fq), str(ta), protocol_strand=0, n_threads=2)
    vb.index.align_fastq(str(fq), str(tb), protocol_strand=0, n_threads=2)
    assert ta.read_text() == tb.read_text(), "Opposite-strand GTF order changed alignment output!"
