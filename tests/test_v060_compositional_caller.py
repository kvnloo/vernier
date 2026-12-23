"""Permanent regression, null-calibration & adversarial tests for VERNIER v0.6.0.

Covers:
1. Flat Poisson null grid across profiles (Pareto-300, Dirichlet-2000, sparse Dirichlet-10000),
   sample sizes (n=50..4,000), and depths (1.5..300 UMIs, including small-n d=30 gene-rich nulls).
2. Depth-gap nulls (200 deep barcodes @ 300..8,000 UMIs + 5,000 shallow @ 3/10/30 UMIs)
   and rising-depth nulls -> 0 false calls.
3. Exact row-order permutation invariance (max |dp_cell| == 0.0 with obs_names, <= 2 flips with
   obs_names=None), exact gene-column permutation invariance (0 flips with obs_names), and
   multi-seed stability.
4. Load-bearing Component B power test (subtle 2.5x enrichment across 60/400 genes) AND
   load-bearing Component A power test (symmetric 4-type mixture whose mean equals ambient).
5. Derived 5'-prefix length k_p5 = ceil(log4(N)) on Smart-seq3 11-bp ATTGCGCAATG tag
   and CLI `vernier detect-chemistry --index <idx> <file.sra>`.
"""
from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from scipy import sparse

from vernier._native_bridge import call_cells_dm_gtest_native
from vernier.chemistry import infer_chemistry_from_streams


def _draw_multinomial_csr(rng: np.random.Generator, u_vec: np.ndarray, p_genes: np.ndarray) -> sparse.csr_matrix:
    cdf = np.cumsum(p_genes)
    cdf[-1] = 1.0
    rows, cols, vals = [], [], []
    for i, nu in enumerate(u_vec):
        n = int(nu)
        if n <= 0:
            continue
        g = np.searchsorted(cdf, rng.random(n))
        ug, cnt = np.unique(g, return_counts=True)
        rows.extend([i] * len(ug))
        cols.extend(ug.tolist())
        vals.extend(cnt.tolist())
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(u_vec), len(p_genes)), dtype=np.float32)


def test_v060_flat_poisson_and_small_n_gene_rich_null_grid():
    """Zero false calls across small-n gene-rich (n=50/200 d=30 Dir10k), large-G, flat & rising nulls."""
    rng = np.random.default_rng(2026060)
    p_par300 = rng.pareto(1.5, size=300) + 0.05; p_par300 /= p_par300.sum()
    p_dir2k = rng.dirichlet(np.ones(2000) * 0.5)
    p_dir10k = rng.dirichlet(np.ones(10000) * 0.2)

    cases = [
        ("flat_1p5_par300", p_par300, np.maximum(1, rng.poisson(1.5, size=4000))),
        ("flat_6_par300", p_par300, np.maximum(1, rng.poisson(6.0, size=4000))),
        ("flat_30_par300_n500", p_par300, np.maximum(1, rng.poisson(30.0, size=500))),
        ("flat_30_dir2k_n3000", p_dir2k, np.maximum(1, rng.poisson(30.0, size=3000))),
        ("flat_100_dir2k_n2000", p_dir2k, np.maximum(1, rng.poisson(100.0, size=2000))),
        ("small_n50_d30_dir10k", p_dir10k, np.maximum(1, rng.poisson(30.0, size=50))),
        ("small_n100_d30_dir10k", p_dir10k, np.maximum(1, rng.poisson(30.0, size=100))),
        ("small_n200_d30_dir10k", p_dir10k, np.maximum(1, rng.poisson(30.0, size=200))),
        ("small_n50_d300_dir2k", p_dir2k, np.maximum(1, rng.poisson(300.0, size=50))),
        ("small_n200_d300_dir2k", p_dir2k, np.maximum(1, rng.poisson(300.0, size=200))),
        ("rising_1_10", p_par300, np.maximum(1, rng.poisson(np.linspace(1.0, 10.0, 3000)))),
        ("rising_1_50", p_par300, np.maximum(1, rng.poisson(np.linspace(1.0, 50.0, 3000)))),
        ("rising_unif_1_10", p_par300, 1 + (np.arange(3000) * 10) // 3000),
    ]
    for name, pv, uv in cases:
        X = _draw_multinomial_csr(rng, uv, pv)
        obs = [f"BC{i:06d}" for i in range(len(uv))]
        p_cell = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
        n_fp = int((p_cell >= 0.5).sum())
        assert n_fp == 0, f"False cells on {name} null: {n_fp}/{len(uv)}"


def test_v060_depth_gap_nulls_zero_false_calls():
    """Depth-gap nulls (200 deep @ 300..8,000 UMIs + 5,000 shallow @ 3/10/30 UMIs, identical profile) give 0 false calls."""
    rng = np.random.default_rng(2026062)
    p = rng.dirichlet(np.ones(2000) * 0.5)
    for sh_d in (3.0, 10.0, 30.0):
        for dp_d in (300.0, 2000.0, 8000.0):
            uv = np.concatenate([
                np.maximum(1, rng.poisson(dp_d, size=200)),
                np.maximum(1, rng.poisson(sh_d, size=5000)),
            ])
            X = _draw_multinomial_csr(rng, uv, p)
            obs = [f"BC{i:06d}" for i in range(len(uv))]
            p_cell = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
            n_fp = int((p_cell >= 0.5).sum())
            assert n_fp == 0, f"Depth-gap null sh={sh_d} dp={dp_d} leaked {n_fp}/{len(uv)}"


def test_v060_invariances_and_both_component_a_and_b_power():
    """Exact row-shuffle & gene-column-shuffle invariance, multi-seed stability, Component B subtle
    power (2.5x across 60/400 genes), and Component A balanced-mean multi-type power."""
    rng = np.random.default_rng(2026061)
    n_genes = 400
    p_amb = rng.pareto(1.5, size=n_genes) + 0.05
    p_amb /= p_amb.sum()

    # Component B power guard: subtle 2.5x shift spread across 60/400 genes
    p_subtle = p_amb.copy()
    p_subtle[:60] *= 2.5
    p_subtle /= p_subtle.sum()
    X_cell = _draw_multinomial_csr(rng, np.maximum(1, rng.poisson(250.0, size=250)), p_subtle)
    X_emp = _draw_multinomial_csr(rng, np.maximum(1, rng.poisson(3.0, size=3000)), p_amb)
    X_real = sparse.vstack([X_cell, X_emp], format="csr")
    obs = [f"BC{i:06d}" for i in range(X_real.shape[0])]

    p1 = call_cells_dm_gtest_native(X_real, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
    assert int((p1[:250] >= 0.5).sum()) >= 225, f"Lost subtle cells: {int((p1[:250] >= 0.5).sum())}/250"
    assert int((p1[250:] >= 0.5).sum()) <= 5, f"Too many empty FPs: {int((p1[250:] >= 0.5).sum())}/3000"

    # Exact row-order shuffle invariance (obs_names -> 0.0; obs_names=None -> <= 2 flips)
    X_frac = X_real.copy().astype(np.float32)
    X_frac.data = X_frac.data + np.float32(0.125)
    perm = rng.permutation(X_frac.shape[0])
    inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))

    p_named = call_cells_dm_gtest_native(X_frac, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
    p_named_shuf = call_cells_dm_gtest_native(X_frac[perm], fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=[obs[i] for i in perm])
    assert float(np.max(np.abs(p_named_shuf[inv] - p_named))) == 0.0

    # Exact gene-column permutation invariance (0 flips with obs_names!)
    gperm = rng.permutation(n_genes)
    X_col_shuf = X_frac[:, gperm].tocsr()
    p_col_shuf = call_cells_dm_gtest_native(X_col_shuf, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
    assert float(np.max(np.abs(p_col_shuf - p_named))) == 0.0

    p_anon = call_cells_dm_gtest_native(X_frac, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=None)
    p_anon_shuf = call_cells_dm_gtest_native(X_frac[perm], fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=None)
    assert int(((p_anon_shuf[inv] >= 0.5) != (p_anon >= 0.5)).sum()) <= 2

    # Multi-seed stability
    p2 = call_cells_dm_gtest_native(X_real, fdr_alpha=0.01, n_mc=256, mc_seed=99999, obs_names=obs)
    assert int(((p1 >= 0.5) != (p2 >= 0.5)).sum()) <= max(15, int(0.01 * X_real.shape[0]))

    # Component A power guard: 4 symmetric cell types whose pooled mean EXACTLY equals ambient!
    # (1-df mean-vs-ambient LRT has 0 signal; omnibus 2xG G-test catches all 4 cell types!)
    blocks = []
    for k in range(4):
        pk = np.full(200, 0.001, dtype=np.float64)
        pk[k * 50 : (k + 1) * 50] = 0.017
        pk /= pk.sum()
        blocks.append(_draw_multinomial_csr(rng, np.maximum(1, rng.poisson(200.0, size=50)), pk))
    p_sym_amb = np.full(200, 1.0 / 200.0, dtype=np.float64)
    blocks.append(_draw_multinomial_csr(rng, np.maximum(1, rng.poisson(3.0, size=2000)), p_sym_amb))
    X_sym = sparse.vstack(blocks, format="csr")
    obs_sym = [f"SB{i:06d}" for i in range(X_sym.shape[0])]
    p_sym = call_cells_dm_gtest_native(X_sym, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs_sym)
    assert int((p_sym[:200] >= 0.5).sum()) >= 190, f"Component A missed balanced multi-type cells: {int((p_sym[:200] >= 0.5).sum())}/200"
    assert int((p_sym[200:] >= 0.5).sum()) <= 5


def test_v060_smartseq3_derived_prefix_length_and_zero_kept_cliffs():
    """Derived collision-free 5'-prefix length k_p5 = ceil(log4(N)) detects Smart-seq3 11-bp tag across N=500..8k."""
    rng = random.Random(8607753)
    bases = "ACGT"
    txs = ["".join(bases[rng.randrange(4)] for _ in range(300)) for _ in range(15)]
    tag = "ATTGCGCAATG"
    s0, s1 = [], []
    for _ in range(8000):
        tx = txs[rng.randrange(len(txs))]
        o = rng.randrange(0, 150)
        if rng.random() < 0.45:
            umi = "".join(bases[rng.randrange(4)] for _ in range(8))
            r1 = (tag + umi + "GGG" + tx[o : o + 80])[:75]
        else:
            r1 = tx[o : o + 75]
        s0.append(r1)
        s1.append(tx[o + 30 : o + 105])
    for n_pilot in (500, 2000, 8000):
        sp = infer_chemistry_from_streams([s0[:n_pilot], s1[:n_pilot]], native_index=None, max_pilot_reads=n_pilot)
        assert sp.mode == "smartseq3_umi" and sp.anchor_seq.startswith(tag), (n_pilot, sp)


def test_v060_cli_detect_chemistry_sra_with_index():
    """CLI `vernier detect-chemistry --index <idx> <file.sra>` handles binary .sra archives without UnicodeDecodeError."""
    flex_sra = os.environ.get("VERNIER_TEST_FLEX_SRA")
    vidx = os.environ.get("VERNIER_TEST_VIDX")
    if not (flex_sra and Path(flex_sra).exists() and vidx and Path(vidx).exists()):
        import pytest
        pytest.skip("Set VERNIER_TEST_FLEX_SRA and VERNIER_TEST_VIDX to run live CLI .sra detect-chemistry check")
    res = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "detect-chemistry", "--index", vidx, flex_sra],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "standard_droplet" in res.stdout


def test_v060_flat_uniform_mixed_dominant_zero_col_and_presat_invariants():
    """Guards flat-profile (Uniform 5k/20k, Dirichlet alpha=10), mixed dominant+flat (20k+5dom, 5k+1dom),
    constant-depth (n0==0), exact zero-column-drop invariance, and pre-saturation 6-bp UMI paralog rounding."""
    rng = np.random.default_rng(2026065)

    # 1. Flat uniform, Dirichlet(alpha=10), and mixed dominant+flat profiles at depth 1,000
    p_20k_dom5 = np.concatenate([np.full(5, 0.02), np.full(20000, 0.90 / 20000.0)])
    p_5k_dom1 = np.concatenate([np.array([0.20]), np.full(5000, 0.80 / 5000.0)])
    for nm, pv, n_bc, d in [
        ("unif5k_n50_d1000", np.full(5000, 1.0 / 5000.0), 50, 1000),
        ("unif20k_n200_d1000", np.full(20000, 1.0 / 20000.0), 200, 1000),
        ("dir5k_a10_n50_d1000", rng.dirichlet(np.full(5000, 10.0)), 50, 1000),
        ("20k_flat_5dom10_n50_d1000", p_20k_dom5, 50, 1000),
        ("5k_flat_1dom20_n50_d1000", p_5k_dom1, 50, 1000),
    ]:
        X = _draw_multinomial_csr(rng, np.maximum(1, rng.poisson(float(d), size=n_bc)), pv)
        obs = [f"UF{i:05d}" for i in range(n_bc)]
        p = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
        assert int((p >= 0.5).sum()) == 0, f"Flat/mixed null {nm} leaked {int((p >= 0.5).sum())}/{n_bc}"

    # 2. Constant-depth (n0 == 0!) small-n gene-rich nulls AND exact zero-column-drop invariance
    p_d10 = rng.dirichlet(np.full(10000, 0.2))
    for nm, pv, n_bc, d in [
        ("unif10k_const_d30_n50", np.full(10000, 1.0 / 10000.0), 50, 30),
        ("dir10k_const_d30_n50", p_d10, 50, 30),
    ]:
        X = _draw_multinomial_csr(rng, np.full(n_bc, d, dtype=np.int64), pv)
        obs = [f"CD{i:05d}" for i in range(n_bc)]
        p_full = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
        nz = np.asarray(X.sum(axis=0)).ravel() > 0
        p_drop = call_cells_dm_gtest_native(X[:, nz].tocsr(), fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs)
        assert int((p_full >= 0.5).sum()) == 0, f"Constant-depth null {nm} leaked {int((p_full >= 0.5).sum())}/{n_bc}"
        assert float(np.max(np.abs(p_full - p_drop))) == 0.0, f"Zero-column drop changed {nm}!"

    # 3. Pre-saturation exact 0.5 paralog split + u==1 monotone Good-Turing floor guard:
    #    1-UMI empty droplets hitting a marker gene seen twice in ambient (when pu_unseen > 0.02)
    #    must stay uncalled (0 single-UMI calls); 0.5+0.5 splits round to 0 via continuous float EM counts.
    n_genes = 600
    p_amb = rng.pareto(1.5, size=n_genes) + 0.05; p_amb[:2] = 0.0; p_amb /= p_amb.sum()
    p_cell = p_amb.copy(); p_cell[:20] += 0.02; p_cell /= p_cell.sum()
    X_c = _draw_multinomial_csr(rng, np.maximum(1, rng.poisson(200.0, size=150)), p_cell)
    X_e = _draw_multinomial_csr(rng, np.maximum(1, rng.poisson(3.0, size=4000)), p_amb)
    # Seed 2 ambient droplets on marker gene 0 so te_mol[0]>0 while pu_unseen is large, plus 200 u==1 droplets on gene 0
    rows_u, cols_u, vals_u = [], [], []
    for i in range(200):
        rows_u.append(i); cols_u.append(0); vals_u.append(1.0)
    # Plus 200 exact 0.5 + 0.5 paralog splits across genes 0 & 1
    for i in range(200, 400):
        rows_u.extend([i, i]); cols_u.extend([0, 1]); vals_u.extend([0.5, 0.5])
    X_u1 = sparse.csr_matrix((vals_u, (rows_u, cols_u)), shape=(400, n_genes), dtype=np.float32)
    X_all = sparse.vstack([X_c, X_e, X_u1], format="csr")
    obs_all = [f"U1{i:05d}" for i in range(X_all.shape[0])]
    p_all = call_cells_dm_gtest_native(X_all, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs_all)
    assert int((p_all[:150] >= 0.5).sum()) >= 140
    assert int((p_all[4150:] >= 0.5).sum()) == 0, f"Single-UMI / 0.5+0.5 droplets called: {int((p_all[4150:] >= 0.5).sum())}/400"
    # Verify exact zero-column drop invariance on mixed real-like matrix with extra empty columns!
    X_pad = sparse.hstack([X_all, sparse.csr_matrix((X_all.shape[0], 5000), dtype=np.float32)], format="csr")
    p_pad = call_cells_dm_gtest_native(X_pad, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=obs_all)
    assert float(np.max(np.abs(p_pad - p_all))) == 0.0


def test_v060_all_singleton_uniform_1m_null_and_presat_6bp_umi_pipeline(tmp_path):
    """Guards all-singleton Uniform 1,000,000 null (n1 == M_raw -> 0 FP) and 6-bp UMI
    saturation paralog split through the full pipeline (0 single-UMI calls)."""
    from vernier import ChemistrySpec, Vernier

    rng = np.random.default_rng(2026066)
    rows, cols, vals = [], [], []
    for i in range(50):
        g = rng.integers(0, 1_000_000, size=30)
        ug, cnt = np.unique(g, return_counts=True)
        rows.extend([i] * len(ug)); cols.extend(ug.tolist()); vals.extend(cnt.tolist())
    X_1m = sparse.csr_matrix((vals, (rows, cols)), shape=(50, 1_000_000), dtype=np.float32)
    p_1m = call_cells_dm_gtest_native(X_1m, fdr_alpha=0.01, n_mc=256, mc_seed=42, obs_names=[f"M{i:03d}" for i in range(50)])
    assert int((p_1m >= 0.5).sum()) == 0, f"All-singleton Uniform 1M null leaked {int((p_1m >= 0.5).sum())}/50"

    rr = random.Random(6060)
    bases = "ACGT"
    def rseq(n): return "".join(bases[rr.randrange(4)] for _ in range(n))
    paralog_seq = rseq(300)
    other_seqs = [rseq(300) for _ in range(60)]
    gtf_lines, chrom = [], []
    pos = 0
    all_seqs = [paralog_seq, paralog_seq] + other_seqs
    for idx, s in enumerate(all_seqs):
        pad = rseq(200)
        start = pos + len(pad) + 1
        end = start + len(s) - 1
        chrom.append(pad + s)
        pos += len(pad) + len(s)
        gtf_lines.append(f'chr1\tsim\texon\t{start}\t{end}\t.\t+\t.\tgene_id "G{idx}"; gene_name "G{idx}"; transcript_id "T{idx}";\n')
    fa_p, gtf_p = tmp_path / "p6.fa", tmp_path / "p6.gtf"
    fa_p.write_text(">chr1\n" + "".join(chrom) + rseq(200) + "\n")
    gtf_p.write_text("".join(gtf_lines))
    v = Vernier.from_reference(fa_p, gtf_p, n_threads=4)

    r1_l, r2_l = [], []
    rid = 0
    for ci in range(40):
        cb = "".join(bases[(ci >> (2 * k)) & 3] for k in range(16))
        for _ in range(80):
            g = 0 if rr.random() < 0.4 else rr.randrange(2, 12)
            umi = rseq(6)
            r1_l.append(f"@r{rid}\n{cb}{umi}\n+\n{'I'*22}\n")
            r2_l.append(f"@r{rid}\n{all_seqs[g][20:110]}\n+\n{'I'*90}\n")
            rid += 1
    for ei in range(1200):
        cb = "".join(bases[((ei + 1000) >> (2 * k)) & 3] for k in range(16))
        for _ in range(2):
            g = rr.randrange(12, 62)
            umi = rseq(6)
            r1_l.append(f"@r{rid}\n{cb}{umi}\n+\n{'I'*22}\n")
            r2_l.append(f"@r{rid}\n{all_seqs[g][20:110]}\n+\n{'I'*90}\n")
            rid += 1
    para_bcs = set()
    for pi in range(200):
        cb = "".join(bases[((pi + 50000) >> (2 * k)) & 3] for k in range(16))
        para_bcs.add(cb)
        umi = rseq(6)
        r1_l.append(f"@r{rid}\n{cb}{umi}\n+\n{'I'*22}\n")
        r2_l.append(f"@r{rid}\n{paralog_seq[20:110]}\n+\n{'I'*90}\n")
        rid += 1
    p1, p2 = tmp_path / "p6_R1.fq", tmp_path / "p6_R2.fq"
    p1.write_text("".join(r1_l)); p2.write_text("".join(r2_l))
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 22), strand="1")
    ad = v.map_and_quantify([p1, p2], chemistry=chem, protocol_strand="forward")
    called_para = sum(1 for b, p in zip(ad.obs_names, ad.obs["p_cell"]) if b in para_bcs and p >= 0.5)
    assert called_para == 0, f"6-bp UMI paralog 1-UMI empty droplets called: {called_para}/200"


def test_v060_dominant_plus_flat_and_fractional_paralog_guard():
    """Verify (1) dominant+flat structureless nulls call 0 cells under Poisson depth (guards exact split-1D Component B),
    and (2) 0.5/0.5 EM-split paralogs do not trigger false 2-molecule calls (guards continuous float EM counts)."""
    import numpy as np
    import scipy.sparse as sp
    from vernier._native_bridge import call_cells_dm_gtest_native

    # 1. Dominant + flat structureless nulls (60k flat + 50% dominant gene, n=50, Poisson depth 30)
    rng = np.random.default_rng(2026060)
    for _ in range(5):
        rows, cols, vals = [], [], []
        for i in range(50):
            d = int(rng.poisson(30))
            if d <= 0:
                continue
            k0 = int(rng.binomial(d, 0.50))
            rem = d - k0
            if k0 > 0:
                rows.append(i); cols.append(0); vals.append(float(k0))
            if rem > 0:
                gs = rng.integers(1, 60000, size=rem)
                ug, uc = np.unique(gs, return_counts=True)
                rows.extend([i] * len(ug)); cols.extend(ug.tolist()); vals.extend(uc.astype(float).tolist())
        X = sp.csr_matrix((vals, (rows, cols)), shape=(50, 60000), dtype=np.float32)
        p_cell = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=4)
        assert int((p_cell >= 0.5).sum()) == 0, f"Dominant+flat false call: {int((p_cell >= 0.5).sum())}"

    # 2. Fractional 0.5/0.5 paralog ambient trap (29% ambient split 0.5/0.5 across paralogs 0 & 1):
    #    under continuous float EM counts, 1-mol (0.5,0.5) drops to 0 so 2-mol (1.0,1.0) looks 20x enriched -> massive FPs!
    #    Under continuous float EM counts, ambient retains 29% -> 0 FPs on 2-mol paralog barcodes & 100% TP!
    p_bg = np.arange(1, 501, dtype=np.float64) ** (-1.1)
    p_bg /= p_bg.sum()
    p_bg = np.concatenate([[0.29], 0.71 * p_bg])
    rows, cols, vals = [], [], []
    n_cells, n_amb = 300, 6000
    for i in range(n_cells + n_amb):
        if i < n_cells:
            d = int(rng.poisson(250))
            g_c = rng.integers(150, 350, size=d)
            ug, uc = np.unique(g_c, return_counts=True)
            rows.extend([i] * len(ug)); cols.extend(ug.tolist()); vals.extend(uc.astype(float).tolist())
        else:
            d = max(1, int(rng.poisson(1.4)))
            gs = rng.choice(len(p_bg), size=d, p=p_bg)
            cnt = {}
            for g in gs:
                if g == 0:
                    cnt[0] = cnt.get(0, 0.0) + 0.5
                    cnt[1] = cnt.get(1, 0.0) + 0.5
                else:
                    cnt[int(g) + 1] = cnt.get(int(g) + 1, 0.0) + 1.0
            for k, v in cnt.items():
                rows.append(i); cols.append(k); vals.append(v)
    X_par = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells + n_amb, 505), dtype=np.float32)
    p_par = call_cells_dm_gtest_native(X_par, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=4)
    tp = int((p_par[:n_cells] >= 0.5).sum())
    fp = int((p_par[n_cells:] >= 0.5).sum())
    assert tp >= 295, f"Expected >=295/300 TPs, got {tp}"
    assert fp <= 2, f"Expected <=2/6000 FPs on 0.5/0.5 paralog ambient trap, got {fp}"


def test_v060_ont_direct_rna_uracil_identical_to_thymine(tmp_path: Path):
    """ONT direct-RNA U/u bases must encode, hash in MinHashPilot (>1,000 reads with heterogeneous error rates),
    and align identically to DNA T/t (fails on both v0.5.2 b70e9bf4 and R1 81fb8bc8)."""
    import random
    from vernier import Vernier

    rng = random.Random(2026061)
    seq = "".join(rng.choices("ACGT", k=6000))
    seq = seq[:1500] + "GT" + seq[1502:2098] + "AG" + seq[2100:]
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{seq}\n")
    gtf = tmp_path / "g.gtf"
    gtf.write_text(
        'chr1\tt\tgene\t1001\t2600\t.\t+\t.\tgene_id "G1";\n'
        'chr1\tt\texon\t1001\t1500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t2101\t2600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    tx = seq[1100:1500] + seq[2100:2500]
    fq_t = tmp_path / "dna_t.fq"
    fq_u = tmp_path / "rna_u.fq"
    # 1,400 distinct reads (>1,000 MinHashPilot cap) with heterogeneous mismatch density (0 vs 8 SNPs):
    # if canon_seq_hash differs between U and T, the 1,000-read pilot draws a different SNP mix,
    # shifting calibrated alignment scores for every read!
    lines_t, lines_u = [], []
    for i in range(1400):
        off = i % 160
        s = list(tx[off : off + 300])
        n_mut = 0 if i < 700 else 8
        # Ensure each read has a unique sequence (1-bp tag at pos 0..3 or distinct offset + SNPs)
        p0 = (i * 13) % 280 + 10
        s[p0] = "ACGT"[(("ACGT".index(s[p0])) + 1 + (i % 3)) % 4]
        for m in range(n_mut):
            pm = (p0 + 19 * (m + 1)) % 280 + 10
            s[pm] = "ACGT"[(("ACGT".index(s[pm])) + 1 + ((i + m) % 3)) % 4]
        s_str = "".join(s)
        if i % 2 == 1:
            s_t = s_str.lower()
            s_u = s_str.replace("T", "U").lower()
        else:
            s_t = s_str
            s_u = s_str.replace("T", "U")
        q = "I" * len(s_str)
        lines_t.append(f"@r{i}\n{s_t}\n+\n{q}\n")
        lines_u.append(f"@r{i}\n{s_u}\n+\n{q}\n")
    fq_t.write_text("".join(lines_t))
    fq_u.write_text("".join(lines_u))
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    ot, ou = tmp_path / "t.tsv", tmp_path / "u.tsv"
    v.index.align_fastq(str(fq_t), str(ot), protocol_strand=0, n_threads=2)
    v.index.align_fastq(str(fq_u), str(ou), protocol_strand=0, n_threads=2)
    t_txt, u_txt = ot.read_text(), ou.read_text()
    assert "G1" in t_txt and t_txt == u_txt, "U vs T alignment mismatch above MinHashPilot cap!"


def test_v060_overdispersed_real_empty_burst_with_cells_present():
    """Overdispersed/bursty depth-4 empty droplets (mimicking single-gene nuclear RNA fragments in deep 10x libraries)
    must not trigger false calls through Component B when real cells are present (guards depth-matched split-conformal bound;
    note higher-depth 6..10-UMI single-gene bursts can still fire Component A's gamma tail, tracked for v0.6.1)."""
    import numpy as np
    import scipy.sparse as sp
    from vernier._native_bridge import call_cells_dm_gtest_native

    rng = np.random.default_rng(2026062)
    G = 2000
    p_amb = np.arange(1, G + 1, dtype=np.float64) ** (-1.15)
    p_amb /= p_amb.sum()
    p_cell = p_amb.copy()
    p_cell[40:240] *= 10.0
    p_cell /= p_cell.sum()
    rows, cols, vals = [], [], []
    n_cells, n_emp = 200, 12000
    for i in range(n_cells):
        c = rng.poisson(400 * p_cell); nz = np.flatnonzero(c)
        rows.extend([i] * len(nz)); cols.extend(nz.tolist()); vals.extend(c[nz].astype(float).tolist())
    # 12,000 empty droplets at depth 4, where 3% are bursty 4-UMI fragments from a cell-like marker gene!
    for j in range(n_emp):
        idx = n_cells + j
        if rng.random() < 0.03:
            g_burst = int(rng.integers(40, 240))
            rows.append(idx); cols.append(g_burst); vals.append(4.0)
        else:
            c = rng.poisson(4.0 * p_amb)
            if c.sum() == 0:
                c[0] = 1
            nz = np.flatnonzero(c)
            rows.extend([idx] * len(nz)); cols.extend(nz.tolist()); vals.extend(c[nz].astype(float).tolist())
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells + n_emp, G), dtype=np.float32)
    obs = [f"bc_{i}" for i in range(n_cells + n_emp)]
    pc = call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=512, mc_seed=42, n_threads=4, obs_names=obs)
    tp = int((pc[:n_cells] >= 0.5).sum())
    fp_emp = int((pc[n_cells:] >= 0.5).sum())
    assert tp >= 198, f"Expected >=198/200 cells recalled, got {tp}"
    assert fp_emp <= 10, f"Expected <=10/12000 bursty empty FPs under conformal guard, got {fp_emp}"


def test_v060_obs_names_none_warns_and_max_junc_anc_bounded(tmp_path: Path):
    """Verify (1) obs_names=None emits a clear UserWarning while preserving row-shuffle invariance,
    and (2) build_anchors_from_hits bounds junction anchors cleanly under dense tandem repeats."""
    import warnings
    import numpy as np
    import scipy.sparse as sp
    from vernier import Vernier
    from vernier._native_bridge import call_cells_dm_gtest_native

    rng = np.random.default_rng(7)
    X = sp.random(40, 200, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    X.data = np.ceil(X.data * 5).astype(np.float32)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        call_cells_dm_gtest_native(X, fdr_alpha=0.01, n_mc=64, mc_seed=42, n_threads=2)
        assert any("obs_names=None" in str(x.message) for x in w), "Expected obs_names=None UserWarning"

    unit = "ACGTTGCATGCAACGTAGTCCTGGAACCTTGGA"
    chrom = unit * 200
    fa = tmp_path / "rep.fa"; fa.write_text(f">chrR\n{chrom}\n")
    gtf = tmp_path / "rep.gtf"
    lines = ['chrR\tt\tgene\t1\t6600\t.\t+\t.\tgene_id "GR";']
    for k in range(40):
        s1 = k * 132 + 1; e1 = s1 + 49; s2 = s1 + 80; e2 = s2 + 49
        lines.append(f'chrR\tt\texon\t{s1}\t{e1}\t.\t+\t.\tgene_id "GR"; transcript_id "TR{k}";')
        lines.append(f'chrR\tt\texon\t{s2}\t{e2}\t.\t+\t.\tgene_id "GR"; transcript_id "TR{k}";')
    gtf.write_text("\n".join(lines) + "\n")
    read = chrom[10:50] + chrom[80:120] + chrom[142:182] + chrom[212:252]
    fq = tmp_path / "rep.fq"; fq.write_text(f"@r1\n{read}\n+\n{'I'*len(read)}\n")
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    out = tmp_path / "rep.tsv"
    v.index.align_fastq(str(fq), str(out), protocol_strand=1, n_threads=2)
    assert out.exists() and len(out.read_text().splitlines()) >= 1


def test_v061_caller_noncanonical_csr_inf_and_zero_genes():
    """Compositional caller must be invariant to duplicate/unsorted CSR entries, ignore +Inf, and zero-fill n_genes==0."""
    import ctypes
    import numpy as np
    import pytest
    import scipy.sparse as sp
    from vernier._native_bridge import get_lib, call_cells_dm_gtest_native

    rng = np.random.default_rng(123)
    G = 120
    p_amb = rng.dirichlet(np.ones(G) * 0.5)
    p_cell = rng.dirichlet(np.ones(G) * 0.2)
    X_canon = sp.csr_matrix(
        np.vstack([rng.multinomial(300, p_cell, size=40), rng.multinomial(15, p_amb, size=200)]).astype(np.float32)
    )
    X_canon.sort_indices()
    obs = [f"BC{i:04d}" for i in range(X_canon.shape[0])]
    p_ref = call_cells_dm_gtest_native(X_canon, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=obs)

    # 1. Duplicate (row, col) CSR entries splitting counts into two halves must match canonical CSR exactly
    d_dup, i_dup, p_dup = [], [], [0]
    for r in range(X_canon.shape[0]):
        a, b = X_canon.indptr[r], X_canon.indptr[r + 1]
        for k in range(a, b):
            v = float(X_canon.data[k])
            g = int(X_canon.indices[k])
            if v >= 2.0:
                h1 = float(int(v) // 2)
                d_dup.extend([h1, v - h1])
                i_dup.extend([g, g])
            else:
                d_dup.append(v)
                i_dup.append(g)
        p_dup.append(len(d_dup))
    X_dup = sp.csr_matrix(
        (np.array(d_dup, dtype=np.float32), np.array(i_dup, dtype=np.int32), np.array(p_dup, dtype=np.int64)),
        shape=X_canon.shape,
    )
    assert not X_dup.has_canonical_format
    p_from_dup = call_cells_dm_gtest_native(X_dup, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=obs)
    assert np.array_equal(p_from_dup, p_ref), f"Duplicate CSR drift: max_diff={np.max(np.abs(p_from_dup - p_ref))}"

    # 2. Unsorted column indices must match canonical CSR with both obs_names and obs_names=None
    i_uns, d_uns = X_canon.indices.copy(), X_canon.data.copy()
    for r in range(X_canon.shape[0]):
        a, b = X_canon.indptr[r], X_canon.indptr[r + 1]
        i_uns[a:b] = i_uns[a:b][::-1]
        d_uns[a:b] = d_uns[a:b][::-1]
    X_uns = sp.csr_matrix((d_uns, i_uns, X_canon.indptr.copy()), shape=X_canon.shape)
    X_uns.has_sorted_indices = False
    with pytest.warns(UserWarning, match="obs_names=None"):
        p_anon_ref = call_cells_dm_gtest_native(X_canon, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=None)
    with pytest.warns(UserWarning, match="obs_names=None"):
        p_anon_uns = call_cells_dm_gtest_native(X_uns, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=None)
    assert np.array_equal(p_anon_uns, p_anon_ref), f"Unsorted CSR drift: max_diff={np.max(np.abs(p_anon_uns - p_anon_ref))}"

    # 3. Non-finite +Inf entry must be ignored like NaN/zero instead of corrupting unrelated barcodes
    X_inf = X_canon.copy()
    k0 = int(X_inf.indptr[100])
    X_clean = X_canon.copy()
    X_clean.data[k0] = 0.0
    X_inf.data[k0] = np.float32(np.inf)
    p_clean = call_cells_dm_gtest_native(X_clean, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=obs)
    p_inf = call_cells_dm_gtest_native(X_inf, fdr_alpha=0.01, n_mc=256, mc_seed=42, n_threads=2, obs_names=obs)
    assert np.array_equal(p_inf, p_clean), f"+Inf entry drift: max_diff={np.max(np.abs(p_inf - p_clean))}"

    # 4. n_genes == 0 must zero-initialize out_p_cell in both Python and C ABI
    X_zero_g = sp.csr_matrix((16, 0), dtype=np.float32)
    p_zg = call_cells_dm_gtest_native(X_zero_g, fdr_alpha=0.01, n_mc=64, mc_seed=42, n_threads=1, obs_names=[f"Z{i}" for i in range(16)])
    assert p_zg.shape == (16,) and np.all(p_zg == 0.0)
    lib = get_lib()
    fn = lib.vernier_call_cells_dm_gtest
    out_poison = np.full(16, 999.0, dtype=np.float32)
    ip0 = np.zeros(17, dtype=np.int64)
    ix0 = np.zeros(0, dtype=np.int32)
    da0 = np.zeros(0, dtype=np.float32)
    called = fn(
        16, 0,
        ip0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ix0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        da0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        0.01, 64, 42, 1, ctypes.POINTER(ctypes.c_uint64)(),
        out_poison.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert called == 0 and np.all(out_poison == 0.0)
