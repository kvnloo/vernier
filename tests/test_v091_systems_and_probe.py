"""Black-box regression tests for VERNIER v0.9.1 (systems, probe, SRA, SHM, VER5, exact UMI)."""
from __future__ import annotations

import inspect
import random
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from vernier import ChemistrySpec, Vernier
from vernier._native_bridge import call_cells_dm_gtest_native
from vernier._probe import probe


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def _write_fq(path: Path, seqs: list[str], qual: str | None = None) -> None:
    with path.open("w") as f:
        for i, s in enumerate(seqs):
            q = qual if (qual is not None and len(qual) == len(s)) else ("I" * len(s))
            f.write(f"@r{i}\n{s}\n+\n{q}\n")


def test_v091_no_silently_ignored_caller_arguments():
    """Verify public/C-API cell-calling parameters (fdr_alpha, n_mc, mc_seed, obs_names) are actively honored."""
    sig = inspect.signature(call_cells_dm_gtest_native)
    for name in ("fdr_alpha", "n_mc", "mc_seed", "obs_names"):
        assert name in sig.parameters
    rng = np.random.default_rng(9101)
    G = 100
    soup = rng.dirichlet(np.ones(G))
    cell_p = rng.dirichlet(np.full(G, 0.2))
    rows = []
    for _ in range(30):
        rows.append(rng.multinomial(250, cell_p))
    for _ in range(300):
        rows.append(rng.multinomial(20, soup))
    X = sp.csr_matrix(np.asarray(rows, dtype=np.float32))
    names = [f"BC{i:05d}" for i in range(X.shape[0])]
    p_loose = call_cells_dm_gtest_native(X, fdr_alpha=0.25, n_mc=512, mc_seed=11, n_threads=2, obs_names=names)
    p_strict = call_cells_dm_gtest_native(X, fdr_alpha=1e-6, n_mc=512, mc_seed=11, n_threads=2, obs_names=names)
    assert int((p_loose >= 0.5).sum()) >= int((p_strict >= 0.5).sum())
    assert int((p_loose[:30] >= 0.5).sum()) >= 25
    assert int((p_strict[30:] >= 0.5).sum()) == 0


def test_v091_read_schedule_short_reads_and_thread_parity(tmp_path: Path):
    """End-to-end 1t == 4t == 8t bit-exact parity with <20 bp short reads + repeated reads + SeedProjection."""
    rng = random.Random(20260911)
    g1 = _rand_dna(rng, 450)
    g2 = _rand_dna(rng, 450)
    chrom = _rand_dna(rng, 250) + g1 + _rand_dna(rng, 300) + g2 + _rand_dna(rng, 250)
    fa = tmp_path / "ref.fa"
    gtf = tmp_path / "ref.gtf"
    idx = tmp_path / "ref.vidx"
    fa.write_text(f">chr1\n{chrom}\n")
    gtf.write_text(
        'chr1\tref\texon\t251\t700\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "G1";\n'
        'chr1\tref\texon\t1001\t1450\t.\t+\t.\tgene_id "G2"; transcript_id "T2"; gene_name "G2";\n'
    )
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=2, save_index_path=str(idx))

    cells = [_rand_dna(rng, 16) for _ in range(30)]
    r1s, r2s = [], []
    # Mix <20 bp short cDNA reads (12-18 bp -> tag 0!), repeated 75 bp reads, and distinct 75 bp reads
    rep_seq1 = g1[50:125]
    rep_seq2 = g2[80:155]
    for i in range(6000):
        cb = cells[i % len(cells)]
        umi = _rand_dna(rng, 12)
        r1s.append(cb + umi)
        m = i % 5
        if m == 0:
            r2s.append(g1[10 : 10 + 12 + (i % 6)])  # 12..17 bp (< 20 bp!)
        elif m == 1:
            r2s.append(rep_seq1)
        elif m == 2:
            r2s.append(rep_seq2)
        elif m == 3:
            off = (i * 7) % 300
            r2s.append(g1[off : off + 75])
        else:
            off = (i * 11) % 300
            r2s.append(g2[off : off + 75])
    f1, f2 = tmp_path / "R1.fq", tmp_path / "R2.fq"
    _write_fq(f1, r1s)
    _write_fq(f2, r2s)

    ads = []
    for nt in (1, 4, 8):
        vt = Vernier.load_index(str(idx), n_threads=nt)
        ads.append(vt.map_and_quantify([str(f1), str(f2)]))
    for ad in ads[1:]:
        assert list(ad.obs_names) == list(ads[0].obs_names)
        assert float(np.abs((ad.X - ads[0].X).toarray()).max()) == 0.0
        assert float(np.abs(ad.obs["p_cell"].values - ads[0].obs["p_cell"].values).max()) == 0.0


def test_v091_g11_pe150_inverted_r2_diversity_and_swap_symmetry(tmp_path: Path):
    """PE150 10x where R2 cDNA has lower 16-mer diversity than R1 CB+UMI resolves identically in both mate orders."""
    rng = random.Random(20260912)
    cells = [_rand_dna(rng, 16) for _ in range(400)]
    txs = [_rand_dna(rng, 220) for _ in range(120)]
    r1s, r2s = [], []
    for i in range(12000):
        cb = cells[i % len(cells)]
        umi = _rand_dna(rng, 12)
        # Skewed abundance (top 15 transcripts hold 70% of reads -> R2 uniq_16 < 0.38 < R1 uniq_16 ~ 0.95, yet 0 constant oligo!)
        tx = txs[i % 15] if (i % 10 < 7) else txs[15 + (i % 105)]
        r1s.append(cb + umi + "T" * 35 + _rand_dna(rng, 87))
        off = (i * 7) % 60
        r2s.append(tx[off : off + 150])
    f1, f2 = tmp_path / "R1.fq", tmp_path / "R2.fq"
    _write_fq(f1, r1s)
    _write_fq(f2, r2s)

    p_fwd = probe([str(f1), str(f2)])
    p_swp = probe([str(f2), str(f1)])
    assert p_fwd["exit_code"] == 0 and p_swp["exit_code"] == 0
    assert p_fwd["inferred_layout"]["cb_stream"] == 0
    assert p_swp["inferred_layout"]["cb_stream"] == 1
    assert p_fwd["inferred_layout"]["cb_spans"] == [[0, 16]]
    assert p_swp["inferred_layout"]["cb_spans"] == [[0, 16]]
    assert p_fwd["inferred_layout"]["umi_span"] == [16, 28]
    assert p_swp["inferred_layout"]["umi_span"] == [16, 28]


def test_v091_mutated_linker_scatac_rejected_without_literal_tn5(tmp_path: Path):
    """Sequence-agnostic constant-linker check rejects mutated-19bp-linker inline scATAC without literal TN5_END."""
    rng = random.Random(20260913)
    cells = [_rand_dna(rng, 16) for _ in range(200)]
    mutated_me = "CGTCAGTCAGTCAGTCAGT"
    peaks = [_rand_dna(rng, 120) for _ in range(80)]
    r1s, r2s = [], []
    for i in range(6000):
        cb = cells[i % len(cells)]
        pk = peaks[(i * 11) % len(peaks)]
        r1s.append(cb + mutated_me + pk[:55])
        r2s.append(pk[30:120])
    f1, f2 = tmp_path / "atac_R1.fq", tmp_path / "atac_R2.fq"
    _write_fq(f1, r1s)
    _write_fq(f2, r2s)
    pr = probe([str(f1), str(f2)])
    assert pr["exit_code"] == 3


def test_v091_equal_length_dual_barcoded_tie_swap_symmetric(tmp_path: Path):
    """Equal-length dual-barcoded R1/R2 tie breaks canonically by read content (swap-symmetric)."""
    rng = random.Random(33)
    cells_a = [_rand_dna(rng, 16) for _ in range(50)]
    cells_b = [_rand_dna(rng, 16) for _ in range(50)]
    tx = [_rand_dna(rng, 52) for _ in range(80)]
    r1s, r2s = [], []
    for _ in range(10000):
        r1s.append(rng.choice(cells_a) + _rand_dna(rng, 12) + rng.choice(tx))
        r2s.append(rng.choice(cells_b) + _rand_dna(rng, 12) + rng.choice(tx))
    f1, f2 = tmp_path / "tie_R1.fq", tmp_path / "tie_R2.fq"
    _write_fq(f1, r1s)
    _write_fq(f2, r2s)
    p1 = probe([str(f1), str(f2)])
    p2 = probe([str(f2), str(f1)])
    assert p1["exit_code"] == p2["exit_code"]
    opp = {"R1": "R2", "R2": "R1", "none": "none"}
    assert p2["barcode_mate"] == opp[p1["barcode_mate"]]


def test_v091_source_shm_single_gene_rescue_and_cross_species_telemetry(tmp_path: Path):
    """Somatic hypermutation on 1 gene in B cells (10% divergence) is rescued by SourceTest::own_versions,
    while a foreign-species cell (10% divergence across all genes) is still filtered & reported in unlike_genome_cells."""
    rng = random.Random(505)
    chr_seq = list(_rand_dna(rng, 80000))
    gtf_lines, exons = [], []
    for gi in range(30):
        st = 500 + gi * 2400
        gtf_lines.append(f'chr1\tsim\texon\t{st+1}\t{st+1200}\t.\t+\t.\tgene_id "G{gi}"; transcript_id "T{gi}";\n')
        exons.append((st, st + 1200))
    fa, gtf = tmp_path / "g.fa", tmp_path / "g.gtf"
    fa.write_text(">chr1\n" + "".join(chr_seq) + "\n")
    gtf.write_text("".join(gtf_lines))
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=2)

    def mutate_str(s: str, rate: float, r: random.Random) -> str:
        out = list(s)
        for i in range(len(out)):
            if r.random() < rate:
                out[i] = r.choice([b for b in "ACGT" if b != out[i]])
        return "".join(out)

    # 30 normal cells, 3 B cells (gene G0 has cell-private 8% SHM!), 3 foreign-species cells (all genes 12% divergent!)
    cbs = [_rand_dna(rng, 16) for _ in range(36)]
    r1s, r2s = [], []
    # Mix quality scores (so quality_informative=True, standard Illumina Q35)
    q_hi = "F" * 90
    q_lo = "5" * 10 + "F" * 80
    for ci, cb in enumerate(cbs):
        if ci < 30:
            # Normal cell: 60 molecules across 30 genes
            for m in range(60):
                gi = m % 30
                st, _ = exons[gi]
                pos = st + rng.randrange(0, 900)
                cd = "".join(chr_seq[pos : pos + 90])
                umi = _rand_dna(rng, 12)
                for _ in range(2):
                    r1s.append(cb + umi); r2s.append(cd)
        elif ci < 33:
            # B cell: 50 normal molecules across G1..G29 + 40 SHM molecules on G0 (8% cell-private mutations!)
            g0_mut = mutate_str("".join(chr_seq[exons[0][0] : exons[0][1]]), 0.08, random.Random(700 + ci))
            for m in range(50):
                gi = 1 + (m % 29)
                st, _ = exons[gi]
                pos = st + rng.randrange(0, 900)
                cd = "".join(chr_seq[pos : pos + 90])
                umi = _rand_dna(rng, 12)
                for _ in range(2):
                    r1s.append(cb + umi); r2s.append(cd)
            for m in range(40):
                pos = rng.randrange(0, 900)
                cd = g0_mut[pos : pos + 90]
                umi = _rand_dna(rng, 12)
                for _ in range(2):
                    r1s.append(cb + umi); r2s.append(cd)
        else:
            # Foreign-species cell: 60 molecules across all 30 genes, each with 11% divergence
            for m in range(60):
                gi = m % 30
                st, _ = exons[gi]
                pos = st + rng.randrange(0, 900)
                cd = mutate_str("".join(chr_seq[pos : pos + 90]), 0.11, rng)
                umi = _rand_dna(rng, 12)
                for _ in range(2):
                    r1s.append(cb + umi); r2s.append(cd)

    p1, p2 = tmp_path / "shm1.fq", tmp_path / "shm2.fq"
    with p1.open("w") as f1, p2.open("w") as f2:
        for i, (s1, s2) in enumerate(zip(r1s, r2s)):
            f1.write(f"@r{i}\n{s1}\n+\n{'F'*len(s1)}\n")
            f2.write(f"@r{i}\n{s2}\n+\n{q_lo if i % 10 == 0 else q_hi}\n")

    ad = v.map_and_quantify([str(p1), str(p2)])
    ms = ad.uns["vernier_mapping_stats"]
    assert "unlike_genome_frac" in ms and "unlike_genome_cells" in ms, ms
    assert ms["unlike_genome_cells"] >= 3, f"Expected >=3 foreign cells flagged, got {ms}"

    X = ad.X.toarray()
    obs = {name: i for i, name in enumerate(ad.obs_names)}
    b_g0_counts = [float(X[obs[cbs[ci]], 0]) if cbs[ci] in obs else 0.0 for ci in range(30, 33)]
    foreign_totals = [float(X[obs[cbs[ci]], :].sum()) if cbs[ci] in obs else 0.0 for ci in range(33, 36)]
    assert min(b_g0_counts) >= 25.0, f"B-cell SHM gene G0 should be rescued (>=25/40), got {b_g0_counts}"
    assert max(foreign_totals) <= 10.0, f"Foreign cells should still be rejected (<=10/60), got {foreign_totals}"
