"""Regression tests for v0.9.1 R1 audit blockers (all proven to fail on 61bb9574 and pass on v0.9.1 R2)."""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np

from vernier import ChemistrySpec, Vernier, chemistry as ch


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def _write_fq(path: Path, seqs: list[str], quals: list[str] | None = None) -> None:
    with path.open("w") as f:
        for i, s in enumerate(seqs):
            q = quals[i] if quals is not None else ("I" * len(s))
            f.write(f"@r{i}\n{s}\n+\n{q}\n")


def test_r2_blocker1_gene_forms_long_read_and_smartseq3(tmp_path: Path):
    """gene_forms(idx.gtf) must break spliced-parent vs intronless-retrocopy ties on BOTH long-read and Smart-seq3."""
    rng = random.Random(91201)
    ex1 = _rand_dna(rng, 100)
    ex2 = _rand_dna(rng, 100)
    ex3 = _rand_dna(rng, 100)
    intron1 = _rand_dna(rng, 350)
    intron2 = _rand_dna(rng, 350)
    parent_seq = ex1 + intron1 + ex2 + intron2 + ex3
    retro_seq = ex1 + ex2 + ex3
    gtf_lines = []
    pos = 251
    chrom_parts = [_rand_dna(rng, 250)]

    chrom_parts.append(parent_seq)
    gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+99}\t.\t+\t.\tgene_id "PARENT"; transcript_id "TP"; gene_name "PARENT";')
    gtf_lines.append(f'chr1\tref\texon\t{pos+450}\t{pos+549}\t.\t+\t.\tgene_id "PARENT"; transcript_id "TP"; gene_name "PARENT";')
    gtf_lines.append(f'chr1\tref\texon\t{pos+900}\t{pos+999}\t.\t+\t.\tgene_id "PARENT"; transcript_id "TP"; gene_name "PARENT";')
    pos += len(parent_seq) + 300
    chrom_parts.append(_rand_dna(rng, 300))

    chrom_parts.append(retro_seq)
    gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+299}\t.\t+\t.\tgene_id "RETRO"; transcript_id "TR"; gene_name "RETRO";')
    pos += len(retro_seq) + 300
    chrom_parts.append(_rand_dna(rng, 300))

    bg_spliced_reads = []
    for k in range(8):
        e_a, intr, e_b = _rand_dna(rng, 90), _rand_dna(rng, 250), _rand_dna(rng, 90)
        chrom_parts.append(e_a + intr + e_b)
        gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+89}\t.\t+\t.\tgene_id "SP{k}"; transcript_id "TSP{k}"; gene_name "SP{k}";')
        gtf_lines.append(f'chr1\tref\texon\t{pos+340}\t{pos+429}\t.\t+\t.\tgene_id "SP{k}"; transcript_id "TSP{k}"; gene_name "SP{k}";')
        bg_spliced_reads.append(e_a[:80])
        pos += 430 + 250
        chrom_parts.append(_rand_dna(rng, 250))
    for k in range(20):
        se = _rand_dna(rng, 180)
        chrom_parts.append(se)
        gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+179}\t.\t+\t.\tgene_id "SE{k}"; transcript_id "TSE{k}"; gene_name "SE{k}";')
        pos += 180 + 250
        chrom_parts.append(_rand_dna(rng, 250))

    fa = tmp_path / "gf.fa"; gtf = tmp_path / "gf.gtf"
    fa.write_text(">chr1\n" + "".join(chrom_parts) + "\n")
    gtf.write_text("\n".join(gtf_lines) + "\n")
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=2)

    # (a) Long-read mode
    cb = _rand_dna(rng, 16)
    lr_seqs = [cb + _rand_dna(rng, 10) + ex2[:85] for _ in range(50)]
    for s in bg_spliced_reads:
        for _ in range(4):
            lr_seqs.append(cb + _rand_dna(rng, 10) + s)
    lr_fq = tmp_path / "lr.fq"
    _write_fq(lr_fq, lr_seqs)
    spec_lr = ChemistrySpec(mode="long_read", cb_stream=0, cdna_stream=0, cb_spans=[(0, 16)], umi_span=(16, 26), cb_len=16, umi_len=10)
    ad_lr = v.map_and_quantify([str(lr_fq)], chemistry=spec_lr, protocol_strand="forward")
    gn_lr = list(ad_lr.var["gene_name"]); tot_lr = np.asarray(ad_lr.X.sum(axis=0)).ravel()
    p_lr, r_lr = float(tot_lr[gn_lr.index("PARENT")]), float(tot_lr[gn_lr.index("RETRO")])
    assert p_lr >= 45.0 and r_lr <= 5.0, f"Long-read missing gene_forms prior: PARENT={p_lr}, RETRO={r_lr}"

    # (b) Smart-seq3 paired mode (mode="smartseq3_umi", anchor_seq="tag|spacer")
    tag = "ATTGCGCAATG"
    ss3_r1, ss3_r2 = [], []
    for _ in range(50):
        ss3_r1.append(tag + _rand_dna(rng, 8) + "GGG" + ex2[:75])
        ss3_r2.append(ex2[:75])
    for s in bg_spliced_reads:
        for _ in range(4):
            ss3_r1.append(tag + _rand_dna(rng, 8) + "GGG" + s[:75])
            ss3_r2.append(s[:75])
    f1, f2 = tmp_path / "ss3_1.fq", tmp_path / "ss3_2.fq"
    _write_fq(f1, ss3_r1); _write_fq(f2, ss3_r2)
    spec_ss3 = ChemistrySpec(mode="smartseq3_umi", cb_stream=0, cdna_stream=0, umi_len=8, anchor_seq=f"{tag}|GGG")
    ad_ss3 = v.map_and_quantify([str(f1), str(f2)], chemistry=spec_ss3, protocol_strand="forward")
    gn_s = list(ad_ss3.var["gene_name"]); tot_s = np.asarray(ad_ss3.X.sum(axis=0)).ravel()
    p_s, r_s = float(tot_s[gn_s.index("PARENT")]), float(tot_s[gn_s.index("RETRO")])
    assert p_s >= 45.0 and r_s <= 5.0, f"Smart-seq3 missing gene_forms prior: PARENT={p_s}, RETRO={r_s}"


def test_r2_blocker2_linked_refit_read_order_shuffle_invariant(tmp_path: Path):
    """__LINKED__ split-pool libraries must refit LinkedLayout over whole-file MinHashPilot for exact read-order invariance."""
    rng = random.Random(91202)
    exons = [_rand_dna(rng, 220) for _ in range(16)]
    parts = [_rand_dna(rng, 250)]
    gtf_lines = []
    pos = 251
    for gi, ex in enumerate(exons):
        parts.append(ex)
        gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+219}\t.\t+\t.\tgene_id "G{gi}"; transcript_id "T{gi}"; gene_name "G{gi}";')
        pos += 220 + 250
        parts.append(_rand_dna(rng, 250))
    fa = tmp_path / "lk.fa"; gtf = tmp_path / "lk.gtf"
    fa.write_text(">chr1\n" + "".join(parts) + "\n")
    gtf.write_text("\n".join(gtf_lines) + "\n")
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=4)

    L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT"
    L2 = "ATCCACGTGCTTGAGACTGTGG"
    w = [[_rand_dna(rng, 8) for _ in range(96)] for _ in range(3)]
    cells = [tuple(rng.randrange(96) for _ in range(3)) for _ in range(120)]

    def mutate_linker(lk: str) -> str:
        op = rng.randrange(3)
        p = rng.randrange(2, len(lk) - 2)
        if op == 0:
            return lk[:p] + lk[p + 1:]
        if op == 1:
            return lk[:p] + rng.choice("ACGT") + lk[p:]
        return lk[:p] + rng.choice([b for b in "ACGT" if b != lk[p]]) + lk[p + 1:]

    pairs = []
    for i in range(60000):
        x, y, z = cells[i % len(cells)]
        umi = _rand_dna(rng, 10)
        if i < 32000:
            s = umi + w[0][x] + L1 + w[1][y] + L2 + w[2][z] + "T" * 15 + _rand_dna(rng, 10)
        else:
            l1 = mutate_linker(L1) if (i % 2 == 0) else L1
            l2 = mutate_linker(L2) if (i % 2 == 1) else L2
            s = umi + w[0][x] + l1 + w[1][y] + l2 + w[2][z] + "T" * 15 + _rand_dna(rng, 10)
        # Small 0..2 bp prefix trim as in Parse libraries so __LINKED__ mode is discovered blindly
        t = s[rng.choice((0, 0, 1, 2)):][:105]
        ex = exons[i % len(exons)]
        c = ex[(i * 7) % 100 : ((i * 7) % 100) + 85]
        pairs.append((t, c))

    o1, o2 = tmp_path / "orig_1.fq", tmp_path / "orig_2.fq"
    _write_fq(o1, [p[0] for p in pairs]); _write_fq(o2, [p[1] for p in pairs])
    shuf = list(pairs); rng.shuffle(shuf)
    s1, s2 = tmp_path / "shuf_1.fq", tmp_path / "shuf_2.fq"
    _write_fq(s1, [p[0] for p in shuf]); _write_fq(s2, [p[1] for p in shuf])

    ad_o = v.map_and_quantify([str(o1), str(o2)], protocol_strand="forward")
    ad_s = v.map_and_quantify([str(s1), str(s2)], protocol_strand="forward")
    assert ad_o.uns["vernier_chemistry"]["mode"] == "combinatorial", ad_o.uns["vernier_chemistry"]
    assert set(ad_o.obs_names) == set(ad_s.obs_names), (
        f"Linked refit order-dependent obs mismatch: {len(ad_o.obs_names)} vs {len(ad_s.obs_names)}"
    )
    ad_s = ad_s[ad_o.obs_names, ad_o.var_names]
    max_d = float(np.abs((ad_o.X - ad_s.X).toarray()).max())
    assert max_d == 0.0, f"Linked refit read-order diff: max_dX={max_d}"


def test_r2_blocker3_source_test_excludes_multigene_sentinel(tmp_path: Path):
    """SourceTest::cell_private_loci must exclude UINT32_MAX multi-gene sentinel from top1/top2 and n_own_genes."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp_lines = [
        "#include <cassert>",
        "#include <iostream>",
        "#include <vector>",
        "#include <cstdint>",
        '#include "src/vernier/_native/vernier_source.hpp"',
        "using namespace vernier;",
        "int main() {",
        "    auto own_ev = SourceTest::Evidence{int8_t(30), int8_t(30)}.bits();",
        "    auto unl_ev = SourceTest::Evidence{int8_t(-30), int8_t(-30)}.bits();",
        "    std::vector<std::pair<uint16_t, float>> rA;",
        "    std::vector<uint32_t> gA;",
        "    for (uint32_t g = 0; g < 5; ++g) for (int k = 0; k < 2; ++k) { rA.push_back({own_ev, 0.001f}); gA.push_back(g); }",
        "    for (int k = 0; k < 40; ++k) { rA.push_back({unl_ev, 0.001f}); gA.push_back(UINT32_MAX); }",
        "    auto apA = SourceTest::cell_private_loci(rA, gA);",
        "    double max_rescued_multi = 0.0;",
        "    for (size_t i = 10; i < apA.size(); ++i) max_rescued_multi = std::max(max_rescued_multi, apA[i]);",
        '    if (max_rescued_multi > 0.0) { std::cerr << "FAIL Case A: rescued UINT32_MAX w=" << max_rescued_multi << std::endl; return 1; }',
        "    std::vector<std::pair<uint16_t, float>> rB;",
        "    std::vector<uint32_t> gB;",
        "    for (uint32_t g = 0; g < 5; ++g) for (int k = 0; k < 2; ++k) { rB.push_back({own_ev, 0.001f}); gB.push_back(g); }",
        "    for (int k = 0; k < 20; ++k) { rB.push_back({unl_ev, 0.001f}); gB.push_back(100); }",
        "    for (int k = 0; k < 15; ++k) { rB.push_back({unl_ev, 0.001f}); gB.push_back(101); }",
        "    for (int k = 0; k < 25; ++k) { rB.push_back({unl_ev, 0.001f}); gB.push_back(UINT32_MAX); }",
        "    auto apB = SourceTest::cell_private_loci(rB, gB);",
        "    if (apB.size() != rB.size() || apB[10] <= 0.0 || apB[30] <= 0.0 || apB[45] > 0.0) {",
        '        std::cerr << "FAIL Case B: sz=" << apB.size() << " ighv=" << (apB.size() > 10 ? apB[10] : -1.0)',
        '                  << " igkv=" << (apB.size() > 30 ? apB[30] : -1.0) << " multi=" << (apB.size() > 45 ? apB[45] : -1.0) << std::endl;',
        "        return 2;",
        "    }",
        "    return 0;",
        "}",
    ]
    cpp_p = tmp_path / "chk_b3.cpp"
    bin_p = tmp_path / "chk_b3"
    cpp_p.write_text("\n".join(cpp_lines) + "\n")
    subprocess.run(["g++", "-O2", "-std=c++20", f"-I{repo_root}", str(cpp_p), "-o", str(bin_p)], check=True)
    res = subprocess.run([str(bin_p)], capture_output=True, text=True)
    assert res.returncode == 0, f"Blocker 3 native test failed: {res.stderr}"


def test_r2_blocker4_canonical_tie_empty_prefix_and_36bp_swap_symmetry():
    """_canonical_tie_key must not crash when first 2000 reads are shorter than b0, and 36x36 equal-length mates must be swap-symmetric."""
    rng = random.Random(91204)
    cbs_a = [_rand_dna(rng, 16) for _ in range(40)]
    cbs_b = [_rand_dna(rng, 16) for _ in range(40)]
    r1_a = [_rand_dna(rng, 15) for _ in range(2000)]
    r2_a = [_rand_dna(rng, 15) for _ in range(2000)]
    for i in range(25000):
        r1_a.append(cbs_a[i % 40] + _rand_dna(rng, 10) + _rand_dna(rng, 54))
        r2_a.append(cbs_b[(i * 7 + (i // 40)) % 40] + _rand_dna(rng, 10) + _rand_dna(rng, 54))
    sp_ab = ch.infer_chemistry_from_streams([r1_a, r2_a])
    sp_ba = ch.infer_chemistry_from_streams([r2_a, r1_a])
    assert sp_ab.cb_spans == sp_ba.cb_spans and sp_ab.umi_span == sp_ba.umi_span
    assert sp_ab.cb_stream == 1 - sp_ba.cb_stream

    s1 = [cbs_a[i % 40] + _rand_dna(rng, 10) + _rand_dna(rng, 10) for i in range(8000)]
    s2 = [cbs_b[(i * 11 + (i // 40)) % 40] + _rand_dna(rng, 10) + _rand_dna(rng, 10) for i in range(8000)]
    sp12 = ch.infer_chemistry_from_streams([s1, s2])
    sp21 = ch.infer_chemistry_from_streams([s2, s1])
    assert sp12.cb_spans == sp21.cb_spans and sp12.umi_span == sp21.umi_span
    assert sp12.cb_stream == 1 - sp21.cb_stream, (
        f"36x36 equal-length swap broke symmetry: (1,2) cb_stream={sp12.cb_stream} vs (2,1) cb_stream={sp21.cb_stream}"
    )
