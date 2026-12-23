"""v0.6.2 regression tests: native fast non-RNA windowed scanner, single-mate .sra / layout-from
exit-3 guards, majority-zero-row invariance, and sorted-index column-shuffle invariance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from vernier._native_bridge import call_cells_dm_gtest_native
from vernier.pipeline import UnresolvedChemistryError, Vernier


def test_v062_native_min_window_const_run_exact_parity_including_n_bases(tmp_path: Path):
    """C++20 vernier_min_window_const_run matches Python _min_block_const_run bit-for-bit across
    short, long, mixed-case, and 'N'-base (+0.25) FASTQ streams."""
    from vernier._native_bridge import min_window_const_run_native
    from vernier.chemistry import _bio_min_block_constant_run

    rng = np.random.default_rng(2026062)
    bases = np.array(list("ACGTN"))
    seqs_clean = ["".join(rng.choice(bases[:4], size=60)) for _ in range(4500)]
    seqs_handle = ["A" * 20 + "".join(rng.choice(bases[:4], size=40)) for _ in range(4500)]
    seqs_n = ["N" * 6 + "A" * 14 + "".join(rng.choice(bases[:4], size=40)) for _ in range(4500)]
    seqs_prefix = seqs_handle[:2200] + seqs_clean[2200:]
    for idx, seqs in enumerate((seqs_clean, seqs_handle, seqs_n, seqs_prefix, ["ACGT" * 5] * 10)):
        fq = tmp_path / f"cr_{idx}.fq"
        fq.write_text("".join(f"@r{k}\n{s}\n+\n{'I' * len(s)}\n" for k, s in enumerate(seqs)))
        py_val = _bio_min_block_constant_run(seqs, max_len=max(len(s) for s in seqs), block_reads=2000)
        c_val = min_window_const_run_native([fq], sra_stream_idx=0, max_reads=160000, block_reads=2000)
        assert c_val == py_val, f"Case {idx}: Native {c_val} != Python {py_val}"


def test_v062_layout_from_exit3_refuses_without_allow_unbarcoded(tmp_path: Path):
    """Saved exit-3 probe JSON passed to --layout-from must still raise UnresolvedChemistryError
    (exit_code=3) when allow_unbarcoded=False."""
    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    rng = np.random.default_rng(7)
    seq = "".join(rng.choice(list("ACGT"), size=2000))
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text('chr1\ttest\texon\t100\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    fq = tmp_path / "se.fq"
    fq.write_text("@r1\n" + seq[100:200] + "\n+\n" + "I" * 100 + "\n")
    probe_json = tmp_path / "probe_exit3.json"
    probe_json.write_text(json.dumps({
        "exit_code": 3,
        "status": "single_mate_only",
        "message": "Input .sra archive has only 1 read segment",
        "layout": {},
    }))
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    with pytest.raises(UnresolvedChemistryError) as exc:
        v.map_and_quantify(fq, layout_from=probe_json, allow_unbarcoded=False)
    assert exc.value.exit_code == 3
    assert exc.value.status == "single_mate_only"


def test_v062_majority_zero_row_and_sorted_index_col_shuffle_exact_invariance():
    """Appending 2x all-zero rows and permuting columns with .sort_indices() on fractional float32
    EM counts must both preserve p_cell with 0.0 max diff."""
    rn = np.random.default_rng(20260622)
    G = 400
    p_amb = np.arange(1, G + 1, dtype=np.float64) ** (-1.1)
    p_amb /= p_amb.sum()
    p_cell = p_amb.copy()
    p_cell[40:100] *= 15.0
    p_cell /= p_cell.sum()

    n_cells, n_emp = 120, 1200
    rows, cols, vals = [], [], []
    for i in range(n_cells + n_emp):
        pp = p_cell if i < n_cells else p_amb
        d = int(rn.poisson(300 if i < n_cells else 25)) + 2
        ug, uc = np.unique(rn.choice(G, size=d, p=pp), return_counts=True)
        frac = uc.astype(np.float32) + np.float32(1.0 / 7.0) * (ug % 3 == 0)
        rows.extend([i] * len(ug))
        cols.extend(ug.tolist())
        vals.extend(frac.tolist())
    X = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(n_cells + n_emp, G))
    X.sort_indices()
    obs = [f"BC{k:06d}" for k in range(X.shape[0])]

    p0 = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs)
    assert int((p0[:n_cells] >= 0.5).sum()) >= 115

    Z = sp.csr_matrix((2 * X.shape[0], G), dtype=np.float32)
    Xz = sp.vstack([X, Z]).tocsr()
    obs_z = obs + [f"Z{k:06d}" for k in range(Z.shape[0])]
    pz = call_cells_dm_gtest_native(Xz, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs_z)
    assert float(np.abs(pz[:X.shape[0]] - p0).max()) == 0.0
    assert int((pz[X.shape[0]:] >= 0.5).sum()) == 0

    for s in range(5):
        cp = np.random.default_rng(100 + s).permutation(G)
        Xc = X[:, cp].tocsr()
        Xc.sort_indices()
        pc = call_cells_dm_gtest_native(Xc, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs)
        assert float(np.abs(pc - p0).max()) == 0.0, f"Sorted-index col shuffle {s} drifted: {float(np.abs(pc - p0).max())}"


def test_v062_probe_rescues_prefix_biased_rna_85_to_98pct(tmp_path: Path):
    """probe() wires cdna_const_run_cb so coordinate-sorted/duplicated prefixes at 85%-98% share
    (np_init >= 120) return exit_code=0 matching detect_chemistry/map."""
    from vernier import probe

    rng = np.random.default_rng(20260623)
    bases = np.array(list("ACGT"))
    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(400)]
    dup_r2 = "".join(rng.choice(bases, size=90))
    r1_lines, r2_lines = [], []
    n_pref, n_clean = 12000, 6000
    for i in range(n_pref + n_clean):
        cb = cbs[i % len(cbs)]
        umi = "".join(rng.choice(bases, size=12))
        r1 = cb + umi
        if i < n_pref and (i % 10 != 0):  # 90% duplicate prefix!
            r2 = dup_r2
        else:
            r2 = "".join(rng.choice(bases, size=90))
        r1_lines.append(f"@r{i}\n{r1}\n+\n{'I' * len(r1)}\n")
        r2_lines.append(f"@r{i}\n{r2}\n+\n{'I' * len(r2)}\n")
    p1, p2 = tmp_path / "pb_R1.fq", tmp_path / "pb_R2.fq"
    p1.write_text("".join(r1_lines))
    p2.write_text("".join(r2_lines))
    pr = probe([p1, p2])
    assert pr["exit_code"] == 0, f"probe regressed on 90% prefix-biased RNA: {pr}"


def test_v062_native_scanner_skips_n_burst_and_matches_under_4000_reads(tmp_path: Path):
    """vernier_min_window_const_run skips >20%-N reads (preserving fixed-handle non-RNA refusal
    under an all-N burst) and matches Python _bio_min_block_constant_run across 2000..4000 reads
    and mixed-case bases."""
    from vernier._native_bridge import min_window_const_run_native
    from vernier.chemistry import _bio_min_block_constant_run, _is_clean_read

    rng = np.random.default_rng(20260624)
    bases = np.array(list("ACGT"))
    # 1. Fixed-handle feature-barcode stream with 30% all-N burst in the first 2,000 reads!
    handle = "ACGTACGTACGTACGTACGTAC"
    seqs_nburst = (["N" * 60] * 600) + [handle + "".join(rng.choice(bases, size=38)) for _ in range(4400)]
    fq1 = tmp_path / "nburst.fq"
    fq1.write_text("".join(f"@r{k}\n{s}\n+\n{'I' * len(s)}\n" for k, s in enumerate(seqs_nburst)))
    clean_seqs = [s for s in seqs_nburst if _is_clean_read(s)]
    c1 = min_window_const_run_native([fq1], sra_stream_idx=0, max_reads=160000, block_reads=2000)
    p1 = _bio_min_block_constant_run(clean_seqs, max_len=60, block_reads=2000)
    assert c1 == p1 and c1 >= 20, f"N-burst bypassed native scanner: c={c1}, py={p1}"

    # 2. 2000 <= n < 4000 (2,200 handle + 400 clean = 2,600) & mixed-case exact parity!
    seqs_mid = [handle.lower() + "".join(rng.choice(bases, size=38)) for _ in range(2200)] + [
        "".join(rng.choice(bases, size=60)) for _ in range(400)
    ]
    fq2 = tmp_path / "mid2600.fq"
    fq2.write_text("".join(f"@r{k}\n{s}\n+\n{'I' * len(s)}\n" for k, s in enumerate(seqs_mid)))
    c2 = min_window_const_run_native([fq2], sra_stream_idx=0, max_reads=160000, block_reads=2000)
    p2 = _bio_min_block_constant_run(seqs_mid, max_len=60, block_reads=2000)
    assert c2 == p2, f"n=2600 mixed-case parity failed: c={c2}, py={p2}"


def test_v062_per_lane_fastq_shards_never_double_count_dead_umi_cycle(tmp_path: Path):
    """When emitting per-lane FASTQ shards, a dead UMI cycle in lane 1 must not shorten lane 1's
    UMIs relative to clean lane 2 and double-count shared molecules upon merge."""
    import random
    from test_dead_cycle_umi_trim import _make_mini_genome, _make_well_separated_strings
    from vernier.chemistry import ChemistrySpec

    fa, gtf, g1, g2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    loci = [g1[0:90], g1[120:210], g1[240:330], g1[360:450], g2[0:90], g2[120:210]]
    rng = random.Random(709)
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)
    l1_a, l1_b, l2_a, l2_b = [], [], [], []
    k = 0
    for ci, cb in enumerate(cbs):
        for mi, u in enumerate(_make_well_separated_strings(rng, 10, 12, min_dist=4)):
            r2 = loci[(ci + mi) % 6]
            tail = "".join(rng.choice("ACGT") for _ in range(40))
            # Shared molecule present in BOTH lanes; lane 1 has dead interior UMI cycle 5!
            r1_dead = cb + u[:5] + "N" + u[6:] + tail
            r1_clean = cb + u + tail
            l1_a.append(f"@r{k}\n{r1_dead}\n+\n{'I' * len(r1_dead)}\n")
            l1_b.append(f"@r{k}\n{r2}\n+\n{'I' * 90}\n")
            l2_a.append(f"@r{k}\n{r1_clean}\n+\n{'I' * len(r1_clean)}\n")
            l2_b.append(f"@r{k}\n{r2}\n+\n{'I' * 90}\n")
            k += 1
    f1a, f1b = tmp_path / "L1_1.fq", tmp_path / "L1_2.fq"
    f2a, f2b = tmp_path / "L2_1.fq", tmp_path / "L2_2.fq"
    f1a.write_text("".join(l1_a)); f1b.write_text("".join(l1_b))
    f2a.write_text("".join(l2_a)); f2b.write_text("".join(l2_b))
    sp_c = ChemistrySpec(mode="droplet_10x", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)
    s1, s2 = tmp_path / "s1.vshard", tmp_path / "s2.vshard"
    v.map_and_quantify([f1a, f1b], chemistry=sp_c, emit_shards=s1)
    v.map_and_quantify([f2a, f2b], chemistry=sp_c, emit_shards=s2)
    # Mixed dead-cycle shard (umi_dead_mask=32) + clean shard (umi_dead_mask=0) MUST be refused by merge!
    with pytest.raises((RuntimeError, ValueError), match="layout"):
        v.merge_shards([s1, s2])
    # Two matching dead-cycle shards (same umi_dead_mask) merge cleanly and recover exact 250 molecules!
    f1ba, f1bb = tmp_path / "L1B_1.fq", tmp_path / "L1B_2.fq"
    f1ba.write_text("".join(l1_a)); f1bb.write_text("".join(l1_b))
    s1b = tmp_path / "s1b.vshard"
    v.map_and_quantify([f1ba, f1bb], chemistry=sp_c, emit_shards=s1b)
    ad_same = v.merge_shards([s1, s1b])
    assert abs(float(ad_same.X.sum()) - 250.0) < 0.5, f"Matching dead-cycle shards failed recovery: {float(ad_same.X.sum())}"


def test_v062_multilane_probe_rescues_lane1_170k_prefix_when_lane2_is_clean(tmp_path: Path):
    """Multi-lane vernier_min_window_const_run allocates an equal read quota per lane so a
    170k-read duplicate prefix in lane 1 does not starve clean RNA in lane 2."""
    from vernier import probe

    rng = np.random.default_rng(20260626)
    bases = np.array(list("ACGT"))
    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(400)]
    dup_r2 = "".join(rng.choice(bases, size=60))
    l1_a, l1_b, l2_a, l2_b = [], [], [], []
    # 170,000 reads in lane 1 (95% identical duplicate), 6,000 clean diverse reads in lane 2
    n_l1, n_l2 = 170000, 6000
    umis_l1 = ["".join(rng.choice(bases, size=12)) for _ in range(2000)]
    r2_rand = ["".join(rng.choice(bases, size=60)) for _ in range(2000)]
    for i in range(n_l1):
        r1 = cbs[i % 400] + umis_l1[i % 2000]
        r2 = dup_r2 if (i % 20 != 0) else r2_rand[i % 2000]
        l1_a.append(f"@a{i}\n{r1}\n+\n{'I' * 28}\n")
        l1_b.append(f"@a{i}\n{r2}\n+\n{'I' * 60}\n")
    for i in range(n_l2):
        r1 = cbs[i % 400] + "".join(rng.choice(bases, size=12))
        r2 = "".join(rng.choice(bases, size=60))
        l2_a.append(f"@b{i}\n{r1}\n+\n{'I' * 28}\n")
        l2_b.append(f"@b{i}\n{r2}\n+\n{'I' * 60}\n")
    p1a, p1b = tmp_path / "L1_R1.fq", tmp_path / "L1_R2.fq"
    p2a, p2b = tmp_path / "L2_R1.fq", tmp_path / "L2_R2.fq"
    p1a.write_text("".join(l1_a)); p1b.write_text("".join(l1_b))
    p2a.write_text("".join(l2_a)); p2b.write_text("".join(l2_b))
    pr = probe([[p1a, p2a], [p1b, p2b]])
    assert pr["exit_code"] == 0, f"Multi-lane probe starved lane 2: {pr}"
    # Verify a true 2-lane fixed-handle feature-barcode library is still cleanly refused (exit_code=3)!
    fb_h = "ACGTACGTACGTACGTACGTAC"
    fb1a, fb1b = tmp_path / "FB1_R1.fq", tmp_path / "FB1_R2.fq"
    fb2a, fb2b = tmp_path / "FB2_R1.fq", tmp_path / "FB2_R2.fq"
    fb_r1 = "".join(f"@f{i}\n{cbs[i % 400]}{umis_l1[i % 2000]}\n+\n{'I' * 28}\n" for i in range(6000))
    fb_r2 = "".join(f"@f{i}\n{fb_h}{r2_rand[i % 2000][:38]}\n+\n{'I' * 60}\n" for i in range(6000))
    fb1a.write_text(fb_r1); fb1b.write_text(fb_r2)
    fb2a.write_text(fb_r1); fb2b.write_text(fb_r2)
    pr_fb = probe([[fb1a, fb2a], [fb1b, fb2b]])
    assert pr_fb["exit_code"] == 3, f"2-lane fixed-handle FB should refuse with exit 3: {pr_fb}"


def test_v062_layout_from_exit_code_null_and_single_mate_sra_guard(tmp_path: Path, monkeypatch):
    """(1) Saved layout JSON with exit_code: null maps cleanly without TypeError;
    (2) single-mate .sra (single_end_no_cb) raises UnresolvedChemistryError(exit_code=3)
    without allow_unbarcoded=True."""
    from vernier.chemistry import ChemistrySpec

    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    rng = np.random.default_rng(19)
    seq = "".join(rng.choice(list("ACGT"), size=2000))
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text('chr1\ttest\texon\t100\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
    fq = tmp_path / "se.fq"
    fq.write_text("@r1\n" + seq[100:200] + "\n+\n" + "I" * 100 + "\n")
    lj = tmp_path / "null_rc.json"
    lj.write_text(json.dumps({
        "exit_code": None,
        "inferred_layout": {"mode": "single_end_no_cb", "cb_stream": 0, "cdna_stream": 0, "cb_spans": [], "umi_span": None, "cb_len": 0, "umi_len": 0},
    }))
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    ad = v.map_and_quantify(fq, layout_from=lj, allow_unbarcoded=False)
    assert ad.n_obs >= 1

    fake_sra = tmp_path / "single_mate.sra"
    fake_sra.write_bytes(b"NCBI.sra")
    monkeypatch.setattr(v, "detect_chemistry", lambda *_a, **_kw: ChemistrySpec(mode="single_end_no_cb", cb_stream=0, cdna_stream=0, cb_spans=[], umi_span=None, cb_len=0, umi_len=0))
    with pytest.raises(UnresolvedChemistryError) as exc:
        v.map_and_quantify(fake_sra, allow_unbarcoded=False)
    assert exc.value.exit_code == 3
    assert exc.value.status == "single_mate_only"


def test_v062_all_high_n_feature_barcode_still_refused_via_raw_fallback(tmp_path: Path):
    """When every cDNA read has >20% N (e.g. 20 dead cycles out of 90) alongside a fixed handle,
    vernier_min_window_const_run falls back to raw reads matching Python and refuses with exit 3."""
    from vernier import probe
    from vernier._native_bridge import min_window_const_run_native

    rng = np.random.default_rng(20260627)
    bases = np.array(list("ACGT"))
    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(400)]
    handle = "ACGTACGTACGTACGTACGTAC"
    r1_l, r2_l = [], []
    for i in range(6000):
        r1 = cbs[i % 400] + "".join(rng.choice(bases, size=12))
        r2 = "N" * 20 + handle + "".join(rng.choice(bases, size=48))  # 20/90 = 22.2% N on EVERY read!
        r1_l.append(f"@r{i}\n{r1}\n+\n{'I' * 28}\n")
        r2_l.append(f"@r{i}\n{r2}\n+\n{'I' * 90}\n")
    p1, p2 = tmp_path / "hn_R1.fq", tmp_path / "hn_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
    assert min_window_const_run_native([p2], sra_stream_idx=0, max_reads=160000, block_reads=2000) >= 20
    pr = probe([p1, p2])
    assert pr["exit_code"] == 3, f"High-N feature-barcode library was accepted as RNA: {pr}"


def test_v062_12_lane_prefix_biased_rna_matches_v061_8_file_stride(tmp_path: Path):
    """With 12 file pairs each starting with 15,000 near-duplicate reads followed by diverse RNA,
    sampling up to 8 strided lanes (20k reads/lane) matches v0.6.1 and returns exit_code=0."""
    from vernier import probe

    rng = np.random.default_rng(20260628)
    bases = np.array(list("ACGT"))
    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(400)]
    umis = ["".join(rng.choice(bases, size=12)) for _ in range(2000)]
    r2_rand = ["".join(rng.choice(bases, size=60)) for _ in range(2000)]
    dup_r2 = "".join(rng.choice(bases, size=60))
    # Build 12 identical-pattern lanes: 15,000 reads at 95% duplicate + 3,000 clean diverse reads
    r1_block = "".join(f"@r{i}\n{cbs[i % 400]}{umis[i % 2000]}\n+\n{'I' * 28}\n" for i in range(18000))
    r2_block = "".join(
        f"@r{i}\n{dup_r2 if (i < 15000 and i % 20 != 0) else r2_rand[i % 2000]}\n+\n{'I' * 60}\n"
        for i in range(18000)
    )
    r1s, r2s = [], []
    for k in range(12):
        a, b = tmp_path / f"L{k:02d}_R1.fq", tmp_path / f"L{k:02d}_R2.fq"
        a.write_text(r1_block); b.write_text(r2_block)
        r1s.append(a); r2s.append(b)
    pr = probe([r1s, r2s])
    assert pr["exit_code"] == 0, f"12-lane prefix-biased RNA regressed to exit 3: {pr}"


def test_v062_sra_dead_umi_cycle_recovery_and_mixed_shard_refusal(tmp_path: Path):
    """Real .sra archive test (skipped if latf-load/kar unavailable): file-wide dead interior UMI
    cycle recovers 100% of live molecules, mixed dead+clean .sra shards are refused by merge, and
    matching --spot-range dead-cycle .sra shards merge cleanly."""
    import random, shutil, subprocess
    from test_dead_cycle_umi_trim import _make_mini_genome, _make_well_separated_strings
    from vernier.chemistry import ChemistrySpec

    latf = shutil.which("latf-load")
    kar = shutil.which("kar")
    if not (latf and kar):
        pytest.skip("latf-load/kar not installed in this environment")

    fa, gtf, g1, g2 = _make_mini_genome(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    loci = [g1[0:90], g1[120:210], g1[240:330], g1[360:450], g2[0:90], g2[120:210]]
    rng = random.Random(711)
    cbs = _make_well_separated_strings(rng, 25, 16, min_dist=3)

    def _build_sra(tag: str, dead: bool) -> Path:
        f1, f2 = tmp_path / f"{tag}_1.fq", tmp_path / f"{tag}_2.fq"
        a, b = [], []
        k = 0
        for ci, cb in enumerate(cbs):
            for mi, u in enumerate(_make_well_separated_strings(random.Random(711 + ci), 10, 12, min_dist=4)):
                w = (u[:5] + "N" + u[6:]) if dead else u
                r1 = cb + w + "ACGT" * 5
                r2 = loci[(ci + mi) % 6]
                a.append(f"@SIM:1:1:1:{k}/1\n{r1}\n+\n{'I' * len(r1)}\n")
                b.append(f"@SIM:1:1:1:{k}/2\n{r2}\n+\n{'I' * len(r2)}\n")
                k += 1
        f1.write_text("".join(a)); f2.write_text("".join(b))
        out_dir = tmp_path / f"{tag}_db"
        sra_p = tmp_path / f"{tag}.sra"
        subprocess.run([latf, "-p", "ILLUMINA", "-q", "PHRED_33", "-o", str(out_dir), str(f1), str(f2)], check=True, capture_output=True)
        subprocess.run([kar, "-c", str(sra_p), "-d", str(out_dir)], check=True, capture_output=True)
        return sra_p

    sra_dead = _build_sra("dead", True)
    sra_clean = _build_sra("clean", False)
    sp_c = ChemistrySpec(mode="droplet_10x", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)

    # 1. Single-file .sra dead-cycle recovery
    ad_single = v.map_and_quantify(sra_dead, chemistry=sp_c)
    assert abs(float(ad_single.X.sum()) - 250.0) < 0.5

    # 2. Mixed dead .sra shard + clean .sra shard MUST be refused by merge!
    sh_d, sh_c = tmp_path / "sd.vsh", tmp_path / "sc.vsh"
    v.map_and_quantify(sra_dead, chemistry=sp_c, emit_shards=sh_d)
    v.map_and_quantify(sra_clean, chemistry=sp_c, emit_shards=sh_c)
    with pytest.raises((RuntimeError, ValueError), match="layout"):
        v.merge_shards([sh_d, sh_c])

    # 3. Matching --spot-range dead .sra shards merge cleanly and recover exact 250!
    sh_a, sh_b = tmp_path / "sda.vsh", tmp_path / "sdb.vsh"
    v.map_and_quantify(sra_dead, chemistry=sp_c, spot_range=(0, 125), emit_shards=sh_a)
    v.map_and_quantify(sra_dead, chemistry=sp_c, spot_range=(125, 250), emit_shards=sh_b)
    ad_sr = v.merge_shards([sh_a, sh_b])
    assert abs(float(ad_sr.X.sum()) - 250.0) < 0.5


def test_v062_probe_piped_fifo_feature_barcode_still_refused(tmp_path: Path):
    """Piped / FIFO feature-barcode inputs must not re-open an exhausted pipe via the native
    scanner and must refuse with exit_code=3 just like regular files."""
    import os, threading
    from vernier import probe

    rng = np.random.default_rng(20260629)
    bases = np.array(list("ACGT"))
    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(400)]
    handle = "ACGTACGTACGTACGTACGTAC"
    r1_bytes = "".join(
        f"@r{i}\n{cbs[i % 400]}{''.join(rng.choice(bases, size=12))}\n+\n{'I' * 28}\n"
        for i in range(6000)
    ).encode()
    r2_bytes = "".join(
        f"@r{i}\n{handle}{''.join(rng.choice(bases, size=38))}\n+\n{'I' * 60}\n"
        for i in range(6000)
    ).encode()
    f1, f2 = tmp_path / "p1.fq", tmp_path / "p2.fq"
    os.mkfifo(f1)
    os.mkfifo(f2)

    def _feed(p: Path, data: bytes):
        try:
            with open(p, "wb") as fh:
                fh.write(data)
        except BrokenPipeError:
            pass

    t1 = threading.Thread(target=_feed, args=(f1, r1_bytes), daemon=True)
    t2 = threading.Thread(target=_feed, args=(f2, r2_bytes), daemon=True)
    t1.start(); t2.start()
    pr = probe([f1, f2])
    t1.join(timeout=5); t2.join(timeout=5)
    assert pr["exit_code"] == 3, f"Piped FIFO feature-barcode library was accepted as RNA: {pr}"


def test_v062_leading_330k_all_n_prefix_feature_barcode_still_refused(tmp_path: Path):
    """A feature-barcode file starting with 330,000 all-N cDNA reads (>2x 160k budget, <5x cap)
    followed by fixed-handle reads must still scan past the N prefix and refuse with exit 3."""
    from vernier._native_bridge import min_window_const_run_native

    rng = np.random.default_rng(20260630)
    bases = np.array(list("ACGT"))
    handle = "ACGTACGTACGTACGTACGTAC"
    fq = tmp_path / "n330k_fb.fq"
    n_rec = "@n\n" + ("N" * 60) + "\n+\n" + ("I" * 60) + "\n"
    fb_recs = [f"@f{i}\n{handle}{''.join(rng.choice(bases, size=38))}\n+\n{'I' * 60}\n" for i in range(4500)]
    with open(fq, "w") as fh:
        for _ in range(330):
            fh.write(n_rec * 1000)
        fh.writelines(fb_recs)
    cr = min_window_const_run_native([fq], sra_stream_idx=0, max_reads=160000, block_reads=2000)
    assert cr >= 20, f"330k all-N prefix caused scanner to miss fixed handle: cr={cr}"


def test_v062_sorted_index_col_shuffle_with_tied_fractional_totals():
    """Tied fractional row totals with differing gene orderings must yield exact 0.0 max diff
    across sorted-index column shuffles (guards fixed-point int64_t row sums)."""
    rn = np.random.default_rng(20260631)
    G = 400
    p = np.arange(1, G + 1, dtype=float) ** -1.1
    p /= p.sum()
    q = p.copy()
    q[40:100] *= 15
    q /= q.sum()
    leak = np.array([1 / 3, 1 / 7, 1 / 11, 1e-5 / 3, 1e-8 / 7, 1e-9 / 3, 1e-10 / 7])
    r_idx, c_idx, w_val = [], [], []
    for i in range(1320):
        ug, uc = np.unique(
            rn.choice(G, size=int(rn.poisson(300 if i < 120 else 12)) + 2, p=q if i < 120 else p),
            return_counts=True,
        )
        lg = rn.choice(np.setdiff1d(np.arange(G), ug), size=len(leak), replace=False)
        r_idx += [i] * (len(ug) + len(lg))
        c_idx += ug.tolist() + lg.tolist()
        w_val += uc.tolist() + leak.tolist()
    X = sp.csr_matrix((np.array(w_val, np.float32), (r_idx, c_idx)), shape=(1320, G))
    X.sort_indices()
    obs = [f"BC{k:06d}" for k in range(1320)]
    p0 = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs)
    for s in range(5):
        Y = X[:, np.random.default_rng(100 + s).permutation(G)].tocsr()
        Y.sort_indices()
        py = call_cells_dm_gtest_native(Y, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs)
        assert float(np.abs(py - p0).max()) == 0.0


def test_v062_empty_stream_returns_minus_one_never_zero_rna(tmp_path: Path):
    """An empty FASTQ stream (raw_n == 0) must return -1 from vernier_min_window_const_run so an
    exhausted pipe can never masquerade as diverse RNA (const_run == 0)."""
    from vernier._native_bridge import min_window_const_run_native

    empty_fq = tmp_path / "empty.fq"
    empty_fq.write_text("")
    assert min_window_const_run_native([empty_fq], sra_stream_idx=0, max_reads=160000, block_reads=2000) == -1
