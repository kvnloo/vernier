"""Black-box oracle tests for zero-leakage paralog tie-breaking EM (v096-zero-leak-paralog-em)."""
from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np

from vernier import ChemistrySpec, Vernier

CPP_ORACLE = r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include "vernier_quant.hpp"
using namespace vernier;
int main() {
    // Gene 0 (A) has lib_uniq_cells=1, Gene 1 (B) has lib_uniq_cells=100 (100x opposing prior!).
    // Cell has 1 unique read for A and 1000 shared {A, B} reads -> ZERO leakage onto B!
    std::vector<uint64_t> lib_uc = {1, 100};
        std::vector<uint32_t> form = {2, 4}; // distinct genomic loci
    std::vector<EqItem> items;
    items.push_back({{0}, 1.0, {1.0}});
    items.push_back({{0, 1}, 1000.0, {1.0, 1.0}});
    std::vector<std::pair<uint32_t, double>> cnts;
    std::unordered_map<uint32_t, double> theta;
    solve_cell_em_squarem(items, cnts, theta, 1e-6, 500, &lib_uc, &form);
    const double leak_b = theta[1] / (theta[0] + theta[1]);
    std::cout << "leak_b=" << leak_b << "\n";
    assert(leak_b < 1e-4);

    // Purely tied cell (0 unique for A or B, 100 shared {A, B}) with lib_uniq_cells={100, 10} -> A >= 0.85!
    std::vector<uint64_t> lib_uc2 = {100, 10};
    std::vector<EqItem> items_tie = {{{0, 1}, 100.0, {1.0, 1.0}}};
    std::unordered_map<uint32_t, double> theta_tie;
    solve_cell_em_squarem(items_tie, cnts, theta_tie, 1e-6, 500, &lib_uc2, &form);
    const double share_a = theta_tie[0] / (theta_tie[0] + theta_tie[1]);
    std::cout << "tie_share_a=" << share_a << "\n";
    assert(share_a >= 0.85);

    // Symmetric paralogs G_SYMA (0, uc=10) & G_SYMB (1, uc=10) linked to H1 (2, uc=100) & H2 (3, uc=10) -> EXACT 0.5000!
    std::vector<uint64_t> lib_uc3 = {10, 10, 100, 10};
        std::vector<uint32_t> form3 = {2, 4, 6, 8};
    std::vector<EqItem> items_sym = {
        {{0, 1}, 100.0, {1.0, 1.0}},
        {{0, 2}, 1.0, {1.0, 1.0}},
        {{1, 3}, 1.0, {1.0, 1.0}},
        {{2}, 50.0, {1.0}},
        {{3}, 50.0, {1.0}},
    };
    std::unordered_map<uint32_t, double> theta_sym;
    solve_cell_em_squarem(items_sym, cnts, theta_sym, 1e-6, 500, &lib_uc3, &form3);
    const double sym_a = theta_sym[0] / (theta_sym[0] + theta_sym[1]);
    std::cout << "sym_a=" << sym_a << "\n";
    assert(std::abs(sym_a - 0.5) <= 1e-3);
    return 0;
}
"""


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def _write_fq(path: Path, seqs: list[str]) -> None:
    with path.open("w") as f:
        for i, s in enumerate(seqs):
            f.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")


def _spec_10x() -> ChemistrySpec:
    return ChemistrySpec(mode="fixed", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)


def test_v096_oracle1_zero_leakage_pure_tie_and_symmetric_paralogs(tmp_path: Path):
    """1 unique A + 1000 shared (100x opposing prior) -> <1e-4 leakage; pure tie 100:10 -> >=0.85; symmetric paralogs -> 0.5000."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp_p = tmp_path / "chk_zero_leak.cpp"
    bin_p = tmp_path / "chk_zero_leak"
    cpp_p.write_text(CPP_ORACLE)
    r_b = subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", f"-I{repo_root}/src/vernier/_native", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
    assert r_b.returncode == 0, f"Compile failed: {r_b.stderr[:500]}"
    r_r = subprocess.run([str(bin_p)], capture_output=True, text=True)
    assert r_r.returncode == 0, f"Oracle failed: {r_r.stdout}\n{r_r.stderr}"


def test_v096_oracle2_end_to_end_paralog_tiebreak_spill_shuffle_and_merge_shards_invariant(tmp_path: Path):
    """End-to-end: purely tied cells resolve >= 85% to library-prevalent paralog, unique cells have 0% leakage, and in-memory == spill == shuffled-spill == merge_shards."""
    rng = random.Random(10002)
    shared = _rand_dna(rng, 140)
    uniq_a = _rand_dna(rng, 140)
    uniq_b = _rand_dna(rng, 140)
    ga = uniq_a + shared
    gb = uniq_b + shared
    fl0, fl1, fl2 = _rand_dna(rng, 250), _rand_dna(rng, 300), _rand_dna(rng, 250)
    a_s, a_e = 251, 250 + len(ga)
    b_s, b_e = a_e + 301, a_e + 300 + len(gb)
    fa, gtf = tmp_path / "p.fa", tmp_path / "p.gtf"
    fa.write_text(f">chr1\n{fl0}{ga}{fl1}{gb}{fl2}\n")
    gtf.write_text(
        f'chr1\tref\texon\t{a_s}\t{a_e}\t.\t+\t.\tgene_id "GA"; transcript_id "TA"; gene_name "GA";\n'
        f'chr1\tref\texon\t{b_s}\t{b_e}\t.\t+\t.\tgene_id "GB"; transcript_id "TB"; gene_name "GB";\n'
    )
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=4)
    cbs_a = [_rand_dna(rng, 16) for _ in range(100)]
    cbs_b = [_rand_dna(rng, 16) for _ in range(5)]
    cbs_tie = [_rand_dna(rng, 16) for _ in range(30)]
    cbs_b_only_test = [_rand_dna(rng, 16) for _ in range(10)]
    r1s, r2s = [], []
    for cb in cbs_a:
        for _ in range(3): r1s.append(cb + _rand_dna(rng, 12)); r2s.append(uniq_a[:100])
    for cb in cbs_b:
        for _ in range(3): r1s.append(cb + _rand_dna(rng, 12)); r2s.append(uniq_b[:100])
    for cb in cbs_tie:
        for _ in range(10): r1s.append(cb + _rand_dna(rng, 12)); r2s.append(shared[10:110])
    for cb in cbs_b_only_test:
        r1s.append(cb + _rand_dna(rng, 12)); r2s.append(uniq_b[:100])
        for _ in range(25): r1s.append(cb + _rand_dna(rng, 12)); r2s.append(shared[10:110])

    f1, f2 = tmp_path / "r1.fq", tmp_path / "r2.fq"
    _write_fq(f1, r1s); _write_fq(f2, r2s)

    ad_mem = v.map_and_quantify([str(f1), str(f2)], chemistry=_spec_10x(), protocol_strand="forward")
    tie_a = float(ad_mem[cbs_tie, "GA"].X.sum())
    tie_b = float(ad_mem[cbs_tie, "GB"].X.sum())
    assert tie_a / (tie_a + tie_b) >= 0.85, f"Purely tied cells did not resolve to GA: {tie_a:.1f} vs {tie_b:.1f}"
    bo_a = float(ad_mem[cbs_b_only_test, "GA"].X.sum())
    bo_b = float(ad_mem[cbs_b_only_test, "GB"].X.sum())
    assert bo_a / (bo_a + bo_b) <= 1e-3, f"Leakage onto GA in B-unique cells: GA={bo_a:.3f}, GB={bo_b:.3f}"

    old_env = os.environ.get("VERNIER_SPILL_RECORDS")
    try:
        os.environ["VERNIER_SPILL_RECORDS"] = "200"
        idx = list(range(len(r1s)))
        rng.shuffle(idx)
        f1s, f2s = tmp_path / "r1s.fq", tmp_path / "r2s.fq"
        _write_fq(f1s, [r1s[i] for i in idx]); _write_fq(f2s, [r2s[i] for i in idx])
        ad_sp = v.map_and_quantify([str(f1s), str(f2s)], chemistry=_spec_10x(), protocol_strand="forward")
        ad_sp = ad_sp[ad_mem.obs_names, ad_mem.var_names]
        assert float(np.abs((ad_mem.X - ad_sp.X).toarray()).max()) <= 1e-4

        mid = len(r1s) // 2
        a1, a2, b1, b2 = tmp_path / "a1.fq", tmp_path / "a2.fq", tmp_path / "b1.fq", tmp_path / "b2.fq"
        _write_fq(a1, r1s[:mid]); _write_fq(a2, r2s[:mid])
        _write_fq(b1, r1s[mid:]); _write_fq(b2, r2s[mid:])
        sh1, sh2 = tmp_path / "s1.vsh", tmp_path / "s2.vsh"
        v.map_and_quantify([str(a1), str(a2)], chemistry=_spec_10x(), protocol_strand="forward", emit_shards=str(sh1))
        v.map_and_quantify([str(b1), str(b2)], chemistry=_spec_10x(), protocol_strand="forward", emit_shards=str(sh2))
        ad_mg = v.merge_shards([str(sh1), str(sh2)])
        ad_mg = ad_mg[ad_mem.obs_names, ad_mem.var_names]
        assert float(np.abs((ad_mem.X - ad_mg.X).toarray()).max()) <= 1e-4
    finally:
        if old_env is None: os.environ.pop("VERNIER_SPILL_RECORDS", None)
        else: os.environ["VERNIER_SPILL_RECORDS"] = old_env
