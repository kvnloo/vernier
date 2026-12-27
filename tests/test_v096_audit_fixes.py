"""Regression tests for v0.9.6 R1 audit findings: multi-component SQUAREM pure-tie independence, SS3 unlike_genome_cells dedup, same-locus neutrality, and tol=1e-3 extreme opposing-prior invariance."""
from __future__ import annotations

import random
import subprocess
from pathlib import Path
import numpy as np
from vernier import Vernier
from vernier.chemistry import ChemistrySpec


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def _compile_and_run(tmp_path: Path, name: str, cpp: str, repo_root: Path) -> str:
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(cpp)
    rc = subprocess.run(
        ["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fopenmp", f"-I{repo_root}/src/vernier/_native", str(src), "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, f"Compile {name} failed:\n{rc.stderr[-1500:]}"
    rr = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert rr.returncode == 0, f"Run {name} failed (rc={rr.returncode}):\nSTDOUT:\n{rr.stdout}\nSTDERR:\n{rr.stderr}"
    return rr.stdout


def test_v096_blocker1_multicomponent_pure_tie_independence_e2e(tmp_path: Path):
    """Unrelated spliced/retrocopy component {GC, GD} in the same cell must NOT reset pure-tie {GA, GB} to 50/50."""
    rng = random.Random(10021)
    sh_ab = _rand_dna(rng, 220)
    uq_a, uq_b = _rand_dna(rng, 220), _rand_dna(rng, 220)
    ex_c1, ex_c2 = _rand_dna(rng, 160), _rand_dna(rng, 160)
    intron_c = _rand_dna(rng, 500)
    uq_c = _rand_dna(rng, 160)

    fa, gtf = tmp_path / "ref.fa", tmp_path / "ref.gtf"
    seqs, glines = [], []
    def add_contig(name, seq): seqs.append(f">{name}\n{seq}\n")
    def add_gene(ch, gid, exons):
        s0, e0 = exons[0][0], exons[-1][1]
        glines.append(f'{ch}\tsim\tgene\t{s0}\t{e0}\t.\t+\t.\tgene_id "{gid}"; gene_name "{gid}";\n')
        glines.append(f'{ch}\tsim\ttranscript\t{s0}\t{e0}\t.\t+\t.\tgene_id "{gid}"; transcript_id "{gid}.1"; gene_name "{gid}";\n')
        for a, b in exons:
            glines.append(f'{ch}\tsim\texon\t{a}\t{b}\t.\t+\t.\tgene_id "{gid}"; transcript_id "{gid}.1"; gene_name "{gid}";\n')

    # GA and GB on separate contigs (distinct loci) sharing sh_ab
    add_contig("chrA", _rand_dna(rng, 80) + uq_a + sh_ab + _rand_dna(rng, 80))
    add_gene("chrA", "GA", [(81, 80 + len(uq_a) + len(sh_ab))])
    add_contig("chrB", _rand_dna(rng, 80) + uq_b + sh_ab + _rand_dna(rng, 80))
    add_gene("chrB", "GB", [(81, 80 + len(uq_b) + len(sh_ab))])
    # GC: 2-exon spliced gene; GD: 1-exon intronless retrocopy on separate contig sharing ex_c1+ex_c2
    add_contig("chrC", _rand_dna(rng, 80) + uq_c + ex_c1 + intron_c + ex_c2 + _rand_dna(rng, 80))
    add_gene("chrC", "GC", [(81, 80 + len(uq_c) + len(ex_c1)), (81 + len(uq_c) + len(ex_c1) + len(intron_c), 80 + len(uq_c) + len(ex_c1) + len(intron_c) + len(ex_c2))])
    add_contig("chrD", _rand_dna(rng, 80) + ex_c1 + ex_c2 + _rand_dna(rng, 80))
    add_gene("chrD", "GD", [(81, 80 + len(ex_c1) + len(ex_c2))])
    fa.write_text("".join(seqs)); gtf.write_text("".join(glines))

    v = Vernier.from_reference(fa, gtf, n_threads=2)
    idx_p = tmp_path / "ref.vidx"; v.index.save(str(idx_p))

    def run_panel(with_cd: bool) -> float:
        r1, r2 = tmp_path / f"r1_{with_cd}.fq", tmp_path / f"r2_{with_cd}.fq"
        cbs_a = [_rand_dna(rng, 16) for _ in range(100)]
        cb_b = _rand_dna(rng, 16)
        cbs_cd = [_rand_dna(rng, 16) for _ in range(1200)]
        cb_tie = _rand_dna(rng, 16)
        rid = 0
        with open(r1, "w") as f1, open(r2, "w") as f2:
            def wrec(cb, cdna):
                nonlocal rid
                umi = _rand_dna(rng, 10)
                f1.write(f"@r{rid}\n{cb}{umi}\n+\n{'I'*26}\n")
                f2.write(f"@r{rid}\n{cdna}\n+\n{'I'*len(cdna)}\n")
                rid += 1
            for cb in cbs_a:
                for k in range(3): wrec(cb, uq_a[20 + k*10 : 105 + k*10])
            for k in range(3): wrec(cb_b, uq_b[20 + k*10 : 105 + k*10])
            # Give GC strong unique prevalence so spliced vs retrocopy has strong unequal usual weights
            for cb in cbs_cd:
                wrec(cb, uq_c[20:105])
            # Pure-tie target cell: 200 shared {GA, GB} reads (0 unique for GA or GB)
            for k in range(200):
                off = (k * 7) % 120
                wrec(cb_tie, sh_ab[off : off + 85])
            if with_cd:
                # Unrelated spliced/retrocopy {GC, GD} reads in the SAME cell (large count + splice junction!)
                sj_cd = ex_c1[-42:] + ex_c2[:43]
                for k in range(3000): wrec(cb_tie, sj_cd)
        v2 = Vernier.load_index(idx_p, n_threads=2)
        spec10 = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=((0, 16),), umi_span=(16, 26))
        ad = v2.map_and_quantify([str(r1), str(r2)], chemistry=spec10, protocol_strand="forward")
        ga = float(ad[cb_tie, "GA"].X.sum())
        gb = float(ad[cb_tie, "GB"].X.sum())
        assert ga + gb >= 180.0, f"low total {ga}+{gb}"
        return ga / (ga + gb)

    sh_alone = run_panel(False)
    sh_with_cd = run_panel(True)
    assert sh_alone > 0.95, f"expected ~0.98 alone, got {sh_alone:.6f}"
    assert abs(sh_with_cd - sh_alone) < 0.01, f"SQUAREM component interference! alone={sh_alone:.6f} with_cd={sh_with_cd:.6f}"


def test_v096_ss3_unlike_genome_cells_dedup(tmp_path: Path):
    """merge_ss3_quant_results must take std::max (not sum) of unlike_cells across UMI and internal passes."""
    rng = random.Random(10022)
    exons = [_rand_dna(rng, 450) for _ in range(12)]
    fa, gtf = tmp_path / "ref.fa", tmp_path / "ref.gtf"
    seq, glines, pos = [], [], 1
    for i, ex in enumerate(exons):
        pad = _rand_dna(rng, 100); seq.append(ex + pad)
        s, e = pos, pos + len(ex) - 1
        glines.append(f'chr1\tsim\tgene\t{s}\t{e}\t.\t+\t.\tgene_id "G{i}"; gene_name "G{i}";\n')
        glines.append(f'chr1\tsim\ttranscript\t{s}\t{e}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}"; gene_name "G{i}";\n')
        glines.append(f'chr1\tsim\texon\t{s}\t{e}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}"; gene_name "G{i}";\n')
        pos += len(ex) + len(pad)
    fa.write_text(">chr1\n" + "".join(seq) + "\n"); gtf.write_text("".join(glines))
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    idx_p = tmp_path / "ref.vidx"; v.index.save(str(idx_p))

    def mutate_rand(s: str, n_mut: int) -> str:
        b = list(s)
        for p in rng.sample(range(6, len(b) - 6), n_mut):
            b[p] = "ACGT"[("ACGT".index(b[p]) + 1 + (p % 3)) & 3]
        return "".join(b)

    # 8 native wells (0 mismatches) + 2 foreign wells (~9% high-Q random mismatches on BOTH UMI & internal passes!)
    ss3_pre = "ATTGCGCAATG"
    f1s, f2s = [], []
    for w in range(10):
        p1, p2 = tmp_path / f"well{w}_R1.fq", tmp_path / f"well{w}_R2.fq"
        is_foreign = (w >= 8)
        with open(p1, "w") as o1, open(p2, "w") as o2:
            for r in range(400):
                ex = exons[r % len(exons)]
                off = 20 + (r % 250)
                frag = ex[off : off + 100]
                q_frag = ["I"] * len(frag)
                if is_foreign:
                    # 8 high-Q (I) foreign-genome substitutions (consistent across reads of foreign cell, non-low-Q)
                    frag = mutate_rand(frag, 8)
                elif r % 3 == 0:
                    # Native sequencing errors occur at low Phred Q ('#'), calibrating quality_informative=True!
                    b = list(frag); p0 = 20 + (r % 55)
                    b[p0] = "ACGT"[("ACGT".index(b[p0]) + 1) & 3]
                    frag = "".join(b); q_frag[p0] = "#"
                rc_frag = frag[::-1].translate(str.maketrans("ACGT", "TGCA"))
                q_rc = "".join(q_frag[::-1])
                if r % 2 == 0:
                    s1 = ss3_pre + _rand_dna(rng, 8) + "GGG" + frag[:78]
                    q1 = "I" * (len(ss3_pre) + 8 + 3) + "".join(q_frag[:78])
                else:
                    s1 = frag; q1 = "".join(q_frag)
                o1.write(f"@w{w}_{r}\n{s1}\n+\n{q1}\n")
                o2.write(f"@w{w}_{r}\n{rc_frag}\n+\n{q_rc}\n")
        f1s.append(str(p1)); f2s.append(str(p2))

    v2 = Vernier.load_index(idx_p, n_threads=2)
    spec_ss3 = ChemistrySpec(mode="smartseq3_umi", cb_stream=None, cdna_stream=0, cb_spans=[], umi_span=(11, 19), umi_len=8, anchor_seq=f"{ss3_pre}|GGG")
    ad = v2.map_and_quantify([f1s, f2s], chemistry=spec_ss3)
    ms = ad.uns.get("vernier_mapping_stats", {})
    assert int(ms.get("n_umi_reads", 0)) > 100 and int(ms.get("n_internal_reads", 0)) > 100, f"SS3 split missing: {ms}"
    unlike = int(ms.get("unlike_genome_cells", -1))
    assert unlike == 2, f"Expected unlike_genome_cells==2 (std::max across UMI & internal passes; v0.9.4 double-counted 4!), got {unlike} (stats={ms})"


def test_v096_same_locus_neutrality_and_tol1e3_opposing_prior(tmp_path: Path):
    """Verify comp_multi_locus keeps same-locus pure ties at 50/50 AND !comp_has_uniq keeps tol=1e-3 identical under 100x vs 100000x opposing prior."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>
#include "vernier_quant.hpp"
using namespace vernier;

int main() {
    // 1. Same-locus pure-tie neutrality (gene_form = {2, 3} -> same locus 1, one unspliced & one spliced)
    {
        std::vector<EqItem> items = {{{0, 1}, 200.0, {}}};
        std::vector<uint64_t> lib_uc = {500, 1};
        std::vector<uint32_t> form = {2, 3}; // both locus 1 (>>1 == 1)
        std::vector<std::pair<uint32_t, double>> tot;
        std::unordered_map<uint32_t, double> th;
        solve_cell_em_squarem(items, tot, th, 1e-3, 200, &lib_uc, &form);
        if (std::fabs(th[0] - 0.5) > 1e-4 || std::fabs(th[1] - 0.5) > 1e-4) {
            std::cerr << "FAIL same-locus neutrality: th0=" << th[0] << " th1=" << th[1] << "\n";
            return 1;
        }
    }
    // 2. Production tol=1e-3, max_iter=200 opposing-prior invariance (!comp_has_uniq):
    //    1 unique read for gene 0 + 1000 shared {0,1} must give IDENTICAL output for opp=100 vs opp=100000!
    {
        std::vector<EqItem> items = {{{0}, 1.0, {}}, {{0, 1}, 1000.0, {}}};
        std::vector<uint32_t> form = {2, 4}; // distinct loci 1 & 2
        std::vector<uint64_t> uc1 = {1, 100}, uc2 = {1, 100000};
        std::vector<std::pair<uint32_t, double>> t1, t2;
        std::unordered_map<uint32_t, double> th1, th2;
        solve_cell_em_squarem(items, t1, th1, 1e-3, 200, &uc1, &form);
        solve_cell_em_squarem(items, t2, th2, 1e-3, 200, &uc2, &form);
        if (std::fabs(th1[1] - th2[1]) > 1e-12 || th1[1] > 0.002) {
            std::cerr << "FAIL opposing-prior invariance: th1[1]=" << th1[1] << " th2[1]=" << th2[1] << "\n";
            return 2;
        }
    }
    // 3. Direct C++ multi-component SQUAREM independence (pure-tie {0,1} + unequal-weight {2,3})
    {
        std::vector<EqItem> items = {
            {{0, 1}, 10.0, {}},
            {{2, 3}, 1000.0, {1.0, 0.05}},
        };
        std::vector<uint64_t> lib_uc = {1000, 10, 5000, 5000};
        std::vector<uint32_t> form = {2, 4, 6, 8};
        std::vector<std::pair<uint32_t, double>> tot;
        std::unordered_map<uint32_t, double> th;
        solve_cell_em_squarem(items, tot, th, 1e-3, 200, &lib_uc, &form);
        double share0 = th[0] / (th[0] + th[1]);
        double exp0 = 1001.0 / 1012.0;
        if (std::fabs(share0 - exp0) > 1e-4) {
            std::cerr << "FAIL direct multi-comp SQUAREM: share0=" << share0 << " exp=" << exp0 << "\n";
            return 3;
        }
    }
    std::cout << "Same-locus + tol1e3 + direct multi-comp SQUAREM PASS\n";
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_r2_em", cpp, repo_root)


def test_v096_m2_squarem_asymmetric_component_mass_ratio():
    """Pure-tie component {A,B} stays exact under asymmetric partner component {C,D} (c_ab=10, c_cd=500, w_d=0.5)."""
    src = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>
#include "vernier_quant.hpp"
int main() {
    using namespace vernier;
    // Component 0: pure-tie {0, 1} across distinct loci with c_ab = 10, lib_uniq_cells = {1000, 10}.
    // Component 1: asymmetric spliced/retrocopy {2, 3} with c_cd = 500, w_d = 0.5, lib_uniq_cells = {100000, 100000}.
    std::vector<EqItem> items = {
        {{0, 1}, 10.0, {1.0, 1.0}},
        {{2, 3}, 500.0, {1.0, 0.5}},
    };
    std::vector<uint64_t> lib_uc = {1000, 10, 100000, 100000};
    std::vector<uint32_t> form = {0, 2, 4, 6}; // all distinct loci
    std::vector<std::pair<uint32_t, double>> out_c;
    std::unordered_map<uint32_t, double> out_th;
    solve_cell_em_squarem(items, out_c, out_th, 1e-3, 200, &lib_uc, &form);
    std::unordered_map<uint32_t, double> cnt(out_c.begin(), out_c.end());
    double exp_a = 10.0 * (1001.0 / 1012.0);
    double exp_b = 10.0 * (11.0 / 1012.0);
    std::printf("A=%.6f (exp=%.6f) B=%.6f (exp=%.6f) C=%.4f D=%.4f\n", cnt[0], exp_a, cnt[1], exp_b, cnt[2], cnt[3]);
    assert(std::fabs(cnt[0] - exp_a) < 1e-4);
    assert(std::fabs(cnt[1] - exp_b) < 1e-4);
    assert(cnt[2] > 495.0 && cnt[3] < 5.0);
    return 0;
}
"""
    import subprocess, tempfile
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "m2_test.cpp"; exe = Path(td) / "m2_test"
        cpp.write_text(src)
        subprocess.run(["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", f"-I{repo}/src/vernier/_native", str(cpp), "-o", str(exe), "-lz"], check=True)
        r = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "A=9.8913" in r.stdout, r.stdout
