"""Regression tests for native fallback (>28 bp) UMI edit-1 deduplication and order-invariant tie-breaking."""
from __future__ import annotations

import gzip
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vernier import ChemistrySpec, Vernier, quantify_molecules


def _make_mini_ref(tmp_path: Path):
    rng = random.Random(202603)
    bases = "ACGT"

    def rseq(n: int) -> str:
        return "".join(bases[rng.randrange(4)] for _ in range(n))

    c1 = list(rseq(3000))
    c1[550:552] = list("GT")
    c1[948:950] = list("AG")
    c1_s = "".join(c1)

    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    fa.write_text(f">chrA\n{c1_s}\n")
    gtf.write_text(
        'chrA\tsim\texon\t401\t550\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrA\tsim\texon\t951\t1150\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
    )
    return fa, gtf, c1_s


def _write_fq_gz(path: Path, recs: list[tuple[str, str]]) -> None:
    with gzip.open(path, "wt") as f:
        for rid, s in recs:
            f.write(f"@{rid}\n{s}\n+\n{'I' * len(s)}\n")


def test_fallback_30bp_umi_sub1_dedup_and_no_overmerge(tmp_path: Path):
    fa, gtf, c1 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    cb = "ACGTACGTACGTACGT"
    cdna_spl = c1[480:550] + c1[950:1010]

    # Parent UMI (count 10) + edit-1 child (count 1) -> must collapse to 1.0 UMI
    umi_parent = "ACGTACGTACGTACGTACGTACGTACGTAA"  # 30 bp
    umi_child1 = "ACGTACGTACGTACGTACGTACGTACGTAT"  # Hamming 1 from parent
    # Distinct 30-bp UMI at Hamming 2 (count 1) -> must NOT merge
    umi_dist2 = "ACGTACGTACGTACGTACGTACGTACGTCC"
    # Near-equal-count Hamming-1 UMI pair (count 5 vs 4 fails 5 >= max(2, 2*4-1)=7) -> must NOT merge
    umi_eq_a = "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTA"
    umi_eq_b = "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTC"

    r1_recs = (
        [(f"p_{i}", cb + umi_parent) for i in range(10)]
        + [("c1", cb + umi_child1)]
        + [("d2", cb + umi_dist2)]
        + [(f"ea_{i}", cb + umi_eq_a) for i in range(5)]
        + [(f"eb_{i}", cb + umi_eq_b) for i in range(4)]
    )
    r2_recs = [(rid, cdna_spl) for rid, _ in r1_recs]

    p1 = tmp_path / "u30_R1.fq.gz"
    p2 = tmp_path / "u30_R2.fq.gz"
    _write_fq_gz(p1, r1_recs)
    _write_fq_gz(p2, r2_recs)

    chem = ChemistrySpec(
        mode="standard_droplet",
        cb_stream=0,
        cdna_stream=1,
        cb_spans=[(0, 16)],
        umi_span=(16, 46),
        cb_len=16,
        umi_len=30,
    )
    ad_native = v.map_and_quantify([p1, p2], chemistry=chem, whitelist={cb})

    mol_tsv = tmp_path / "u30_mols.tsv"
    mol_tsv.write_text("".join(f"{cb}\t{s[16:]}\t0\t*\t0\t0.0\n" for _, s in r1_recs))
    ad_py = quantify_molecules(mol_tsv, [("G1", "GENE1", "protein_coding", 0)], [], whitelist={cb})

    # Expected: 4 molecules (parent+child1, dist2, eq_a, eq_b)
    assert float(ad_py.X.sum()) == 4.0
    assert float(ad_native.X.sum()) == float(ad_py.X.sum())


def test_fallback_30bp_umi_tie_break_is_read_order_invariant(tmp_path: Path):
    fa, gtf, c1 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    cb = "ACGTACGTACGTACGT"
    cdna_spl = c1[480:550] + c1[950:1010]   # spliced (status 0)
    cdna_uns = c1[560:690]                  # unspliced intronic (status 1)

    # Two tied 30-bp parents (count 6 each), both Hamming-1 from child (count 1)
    # P_alpha has spliced reads only; P_beta has unspliced reads only; child has unspliced read.
    # Because P_alpha < P_beta lexicographically, child MUST always merge into P_alpha regardless of FASTQ order!
    umi_alpha = "ACGTACGTACGTACGTACGTACGTACGTAA"
    umi_beta = "ACGTACGTACGTACGTACGTACGTACGTCC"
    umi_child = "ACGTACGTACGTACGTACGTACGTACGTAC"  # Hamming-1 to BOTH alpha (pos 29) and beta (pos 28)

    recs_ab = (
        [(f"a_{i}", cb + umi_alpha, cdna_spl, 0) for i in range(6)]
        + [(f"b_{i}", cb + umi_beta, cdna_uns, 1) for i in range(6)]
        + [("ch", cb + umi_child, cdna_uns, 1)]
    )
    recs_ba = (
        [(f"b_{i}", cb + umi_beta, cdna_uns, 1) for i in range(6)]
        + [(f"a_{i}", cb + umi_alpha, cdna_spl, 0) for i in range(6)]
        + [("ch", cb + umi_child, cdna_uns, 1)]
    )

    chem = ChemistrySpec(
        mode="standard_droplet",
        cb_stream=0,
        cdna_stream=1,
        cb_spans=[(0, 16)],
        umi_span=(16, 46),
        cb_len=16,
        umi_len=30,
    )

    results = []
    for tag, recs in (("ab", recs_ab), ("ba", recs_ba)):
        p1 = tmp_path / f"tie_{tag}_R1.fq.gz"
        p2 = tmp_path / f"tie_{tag}_R2.fq.gz"
        _write_fq_gz(p1, [(rid, s1) for rid, s1, _, _ in recs])
        _write_fq_gz(p2, [(rid, s2) for rid, _, s2, _ in recs])
        results.append(v.map_and_quantify([p1, p2], chemistry=chem, whitelist={cb}))

    ad_ab, ad_ba = results
    mol_tsv = tmp_path / "tie_mols.tsv"
    mol_tsv.write_text("".join(f"{cb}\t{s1[16:]}\t0\t*\t{st}\t0.0\n" for _, s1, _, st in recs_ab))
    ad_py = quantify_molecules(mol_tsv, [("G1", "GENE1", "protein_coding", 0)], [], whitelist={cb})

    # Total molecules = 2; child (unspliced) merges into P_alpha (spliced) in both orders, matching Python.
    # A molecule with any intronic read is unspliced, so both are; were the child to join P_beta, P_alpha would stay spliced.
    assert float(ad_ab.X.sum()) == 2.0
    assert float(ad_ba.X.sum()) == 2.0
    assert float(ad_ab.layers["ambiguous"].sum()) == 0.0
    assert float(ad_ab.layers["unspliced"].sum()) == 2.0
    assert float(ad_ab.layers["spliced"].sum()) == 0.0
    for layer in ("spliced", "unspliced", "ambiguous"):
        np.testing.assert_allclose(
            ad_ab.layers[layer].toarray(),
            ad_ba.layers[layer].toarray(),
            rtol=0,
            atol=0,
            err_msg=f"Order-dependent fallback tie-break in layer {layer}",
        )
        np.testing.assert_allclose(
            ad_ab.layers[layer].toarray(),
            ad_py.layers[layer].toarray(),
            rtol=0,
            atol=0,
            err_msg=f"Native vs Python tie-break mismatch in layer {layer}",
        )


def test_fallback_umi_varlen_and_n_sub_native_cpp(tmp_path: Path):
    """Compile a minimal C++ driver against vernier_quant.hpp for 28<->29/29<->30 indels and N-containing UMIs."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler {cxx!r} not found")
    hdr_dir = Path(__file__).resolve().parents[1] / "src" / "vernier" / "_native"
    if not (hdr_dir / "vernier_quant.hpp").exists():
        pytest.skip("Native headers not present in installed package layout")

    src = tmp_path / "test_fb_indel.cpp"
    exe = tmp_path / "test_fb_indel"
    src.write_text(
        '#include "vernier_quant.hpp"\n'
        '#include <cmath>\n'
        '#include <iostream>\n'
        'int main() {\n'
        '    using namespace vernier;\n'
        '    auto run_case = [](const std::string& p_umi, const std::string& c_umi) -> float {\n'
        '        MolAccumulator acc;\n'
        '        std::vector<uint32_t> g = {0}, tx;\n'
        '        for (int i = 0; i < 8; ++i) acc.add("ACGTACGTACGTACGT", p_umi, g, tx, 0, 0.0f);\n'
        '        acc.add("ACGTACGTACGTACGT", c_umi, g, tx, 0, 0.0f);\n'
        '        auto qr = run_native_quantification(acc, 1, 0, true, nullptr, true, 1, false);\n'
        '        float sum = 0.0f; for (float x : qr.obs_umis) sum += x;\n'
        '        return sum;\n'
        '    };\n'
        '    std::string u28 = "ACGTACGTACGTACGTACGTACGTACGT";\n'
        '    std::string u29 = "ACGTACGTACGTACGTACGTACGTACGTA";\n'
        '    std::string u30 = "ACGTACGTACGTACGTACGTACGTACGTAC";\n'
        '    std::string u30_far = "ACGTACGTACGTACGTACGTACGTACGGGG";\n'
        '    std::string u10_acgt = "ACGTACGTAC";\n'
        '    std::string u10_n    = "ACGTNCGTAC";\n'
        '    float s_29_to_28 = run_case(u29, u28);\n'
        '    float s_28_to_29 = run_case(u28, u29);\n'
        '    float s_30_to_29 = run_case(u30, u29);\n'
        '    float s_29_to_30 = run_case(u29, u30);\n'
        '    float s_29_far   = run_case(u29, u30_far);\n'
        '    float s_acgt_n   = run_case(u10_acgt, u10_n);\n'
        '    float s_n_acgt   = run_case(u10_n, u10_acgt);\n'
        '    std::cout << s_29_to_28 << " " << s_28_to_29 << " " << s_30_to_29 << " "\n'
        '              << s_29_to_30 << " " << s_29_far << " " << s_acgt_n << " " << s_n_acgt << "\\n";\n'
        '    return (std::fabs(s_29_to_28 - 1.0f) < 1e-4f && std::fabs(s_28_to_29 - 1.0f) < 1e-4f &&\n'
        '            std::fabs(s_30_to_29 - 1.0f) < 1e-4f && std::fabs(s_29_to_30 - 1.0f) < 1e-4f &&\n'
        '            std::fabs(s_29_far   - 2.0f) < 1e-4f && std::fabs(s_acgt_n   - 1.0f) < 1e-4f &&\n'
        '            std::fabs(s_n_acgt   - 1.0f) < 1e-4f) ? 0 : 1;\n'
        '}\n'
    )
    cmd = [cxx, "-O0", "-std=c++20", f"-I{hdr_dir}", str(src), "-o", str(exe)]
    if sys.platform != "darwin":
        cmd.insert(2, "-fopenmp")
    r_cc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r_cc.returncode == 0, f"Compile failed: {r_cc.stderr}"
    r_run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert r_run.returncode == 0, f"Fallback assertions failed: stdout={r_run.stdout} stderr={r_run.stderr}"
