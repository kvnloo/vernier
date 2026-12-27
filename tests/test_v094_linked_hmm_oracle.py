"""Black-box oracle tests for Rebuild C (v0.9.4): MDL Mixture Profile-HMM vernier_linked.hpp & bit-exact Direct==merge_shards."""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np

from vernier import Vernier
from vernier._native_bridge import fit_linked_layout
from vernier.chemistry import _parse_linked

L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT"
L2 = "ATCCACGTGCTTGAGACTGTGG"
L3 = "CGACTCACTACAGGG"


def _mk(seed: int):
    rng = random.Random(seed)
    return rng, (lambda n: "".join(rng.choices("ACGT", k=n)))


def _write_fq(path: Path, seqs: list[str]) -> None:
    with path.open("w") as f:
        for i, s in enumerate(seqs):
            f.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")


def _mutate_read(rng: random.Random, s: str, sub_p: float = 0.005, indel_p: float = 0.003) -> str:
    out = []
    for ch in s:
        u = rng.random()
        if u < indel_p * 0.5:
            continue
        if u < indel_p:
            out.append(rng.choice("ACGT"))
        if rng.random() < sub_p:
            out.append(rng.choice([b for b in "ACGT" if b != ch]))
        else:
            out.append(ch)
    return "".join(out)


def test_oracle_direct_equals_merge_shards_parse_beyond_pilot(tmp_path: Path):
    """Full-library Parse twin-primer merge beyond 40k pilot: 0/12 split twin pairs and Direct == merge_shards bit-exact."""
    rng, rs = _mk(94001)
    exons = [rs(200) for _ in range(12)]
    parts = [rs(250)]
    gtf_lines = []
    pos = 251
    for gi, ex in enumerate(exons):
        parts.append(ex)
        gtf_lines.append(f'chr1\tref\texon\t{pos}\t{pos+199}\t.\t+\t.\tgene_id "G{gi}"; transcript_id "T{gi}"; gene_name "G{gi}";')
        pos += 200 + 250
        parts.append(rs(250))
    fa, gtf = tmp_path / "p.fa", tmp_path / "p.gtf"
    fa.write_text(">chr1\n" + "".join(parts) + "\n")
    gtf.write_text("\n".join(gtf_lines) + "\n")
    v = Vernier.from_reference(str(fa), str(gtf), n_threads=4)

    w1 = [rs(8) for _ in range(24)]
    w2 = [rs(8) for _ in range(24)]
    w3_dt = [rs(8) for _ in range(12)]
    w3_hx = [rs(8) for _ in range(12)]
    cells = sorted({(rng.randrange(24), rng.randrange(24), tid) for tid in range(12) for _ in range(12)})

    pairs = []
    for i in range(42000):
        x, y, tid = cells[i % len(cells)]
        use_hx = (tid < 6) and (i % 5 == 0)
        b3 = w3_hx[tid] if use_hx else w3_dt[tid]
        t = (rs(10) + w1[x] + L1 + w2[y] + L2 + b3 + ("T" * 15 if not use_hx else rs(15)))[rng.choice((0, 0, 1)):][:104]
        ex = exons[i % len(exons)]
        c = ex[(i * 7) % 100 : ((i * 7) % 100) + 80]
        pairs.append((t, c))
    # Seed isolated single-read appearances of w3_hx[6..11] in pilot (zero twin co-occurrence in first 42k!),
    # then full twin co-occurrence in reads 42000..66000!
    for tid in range(6, 12):
        for k in range(30):
            x, y = (tid * 3 + k) % 24, (tid * 5 + k * 7) % 24
            t = (rs(10) + w1[x] + L1 + w2[y] + L2 + w3_hx[tid] + rs(15))[:104]
            pairs[tid * 200 + k] = (t, exons[k % len(exons)][:80])
    for i in range(24000):
        x, y, tid = cells[i % len(cells)]
        use_hx = (tid >= 6) or (i % 4 == 0)
        b3 = w3_hx[tid] if use_hx else w3_dt[tid]
        t = (rs(10) + w1[x] + L1 + w2[y] + L2 + b3 + ("T" * 15 if not use_hx else rs(15)))[rng.choice((0, 0, 1)):][:104]
        ex = exons[(i + 3) % len(exons)]
        c = ex[(i * 11) % 100 : ((i * 11) % 100) + 80]
        pairs.append((t, c))

    f1, f2 = tmp_path / "all_1.fq", tmp_path / "all_2.fq"
    _write_fq(f1, [p[0] for p in pairs]); _write_fq(f2, [p[1] for p in pairs])
    a1, a2 = tmp_path / "s1_1.fq", tmp_path / "s1_2.fq"
    b1, b2 = tmp_path / "s2_1.fq", tmp_path / "s2_2.fq"
    half = len(pairs) // 2
    _write_fq(a1, [p[0] for p in pairs[:half]]); _write_fq(a2, [p[1] for p in pairs[:half]])
    _write_fq(b1, [p[0] for p in pairs[half:]]); _write_fq(b2, [p[1] for p in pairs[half:]])

    ad_dir = v.map_and_quantify([str(f1), str(f2)], protocol_strand="forward")
    obs_set = set(ad_dir.obs_names)
    split_twins = 0
    for tid in range(12):
        if any((w1[x] + w2[y] + w3_dt[tid]) in obs_set and (w1[x] + w2[y] + w3_hx[tid]) in obs_set for x, y, t0 in cells if t0 == tid):
            split_twins += 1
    assert split_twins == 0, f"Full-library partner merge left {split_twins}/12 twin pairs split!"

    spec = v.detect_chemistry([str(f1), str(f2)])
    layout_dict = spec.to_dict()
    ad_dir_spec = v.map_and_quantify([str(f1), str(f2)], layout_from=layout_dict, protocol_strand="forward")
    sh1, sh2 = tmp_path / "sh1", tmp_path / "sh2"
    v.map_and_quantify([str(a1), str(a2)], layout_from=layout_dict, protocol_strand="forward", emit_shards=str(sh1))
    v.map_and_quantify([str(b1), str(b2)], layout_from=layout_dict, protocol_strand="forward", emit_shards=str(sh2))
    ad_mrg = v.merge_shards([str(sh1), str(sh2)])
    for lbl, ad_chk in (("ad_dir_spec", ad_dir_spec), ("ad_mrg", ad_mrg)):
        oset = set(ad_chk.obs_names)
        sp = sum(
            1 for tid in range(12)
            if any((w1[x] + w2[y] + w3_dt[tid]) in oset and (w1[x] + w2[y] + w3_hx[tid]) in oset for x, y, t0 in cells if t0 == tid)
        )
        assert sp == 0, f"{lbl} left {sp}/12 twin pairs split beyond pilot!"
    assert set(ad_dir_spec.obs_names) == set(ad_mrg.obs_names), (
        f"Direct ({len(ad_dir_spec.obs_names)}) != merge_shards ({len(ad_mrg.obs_names)}) obs mismatch"
    )
    ad_mrg = ad_mrg[ad_dir_spec.obs_names, ad_dir_spec.var_names]
    max_d = float(np.abs((ad_dir_spec.X - ad_mrg.X).toarray()).max())
    assert max_d == 0.0, f"Direct != merge_shards max_dX={max_d}"


def test_oracle_transition_rates_no_nan_inf_under_extreme_indels(tmp_path: Path):
    """LinkedLayout::set_rates / fit / dump / parse must never produce NaN/Inf under extreme absent columns or indels."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp_src = """
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "src/vernier/_native/vernier_linked.hpp"
using namespace vernier;
int main() {
    LinkedLayout lk;
    lk.T = 80; lk.J = 10;
    std::vector<double> abs_hi(80, 0.0);
    for (int j = 20; j < 65; ++j) abs_hi[j] = 0.95;
    lk.set_rates(0.45, 0.45, 0.45, abs_hi);
    if (!std::isfinite(lk.ins) || !std::isfinite(lk.del) || !std::isfinite(lk.brk) || !std::isfinite(lk.stay)) {
        std::cerr << "FAIL non-finite scalar rate" << std::endl; return 1;
    }
    for (int j = 0; j < lk.T; ++j) {
        if (!std::isfinite(lk.lose[j]) || !std::isfinite(lk.keep[j])) {
            std::cerr << "FAIL non-finite lose/keep at " << j << std::endl; return 2;
        }
    }
    std::mt19937 rng(94002);
    auto rs = [&](int n) { std::string s(n, 'A'); for (char& c : s) c = "ACGT"[rng() & 3]; return s; };
    std::string l1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", l2 = "ATCCACGTGCTTGAGACTGTGG";
    std::vector<std::string> w1(32), w2(32), w3(32);
    for (int i = 0; i < 32; ++i) { w1[i] = rs(8); w2[i] = rs(8); w3[i] = rs(8); }
    std::vector<std::string> reads;
    for (int i = 0; i < 4000; ++i) {
        int c = i % 80;
        std::string s = rs(10) + w1[c % 32] + l1 + w2[(c * 3) % 32] + l2 + w3[(c * 7) % 32];
        if (i % 2 == 0) s.erase(25, 4);
        reads.push_back(s);
    }
    LinkedLayout fit_lk;
    if (!fit_lk.fit(reads, 2)) { std::cerr << "FAIL fit on 50% absent-filler reads" << std::endl; return 3; }
    std::string dumped = fit_lk.dump();
    LinkedLayout rt;
    if (!rt.parse(dumped)) { std::cerr << "FAIL parse(dump())" << std::endl; return 4; }
    if (rt.parts.size() != 3) { std::cerr << "FAIL parts=" << rt.parts.size() << std::endl; return 5; }
    return 0;
}
"""
    cpp_p = tmp_path / "chk_rates.cpp"
    bin_p = tmp_path / "chk_rates"
    cpp_p.write_text(cpp_src)
    r_c = subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", f"-I{repo_root}", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
    assert r_c.returncode == 0, f"Compile failed (v1 lacks set_rates/lose/keep):\n{r_c.stderr[:800]}"
    r_run = subprocess.run([str(bin_p)], capture_output=True, text=True)
    assert r_run.returncode == 0, f"Native rate/absent test failed: {r_run.stderr}"


def test_oracle_14_splitpool_kits_and_4_partner_nulls(tmp_path: Path):
    """All 14 split-pool / multi-part kit geometries must be discovered cleanly, and all 4 partner-merge nulls must have 0 false merges."""
    rng, rs = _mk(94003)
    genes = [rs(400) for _ in range(250)]

    def make_bio(n: int) -> list[str]:
        return [genes[rng.randrange(len(genes))][o : o + 85] for o in (rng.randrange(300) for _ in range(n))]

    def mk_wells(n_parts: int, wlen: int = 8, n_wells: int = 48):
        return [[rs(wlen) for _ in range(n_wells)] for _ in range(n_parts)]

    kits = []
    def kit_parse_v2():
        w = mk_wells(4, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = []
        for _ in range(8000):
            x, y, z = rng.choice(cells)
            tail = w[3][z] + rs(40) if rng.random() < 0.6 else w[2][z] + "T" * 15 + rs(25)
            s = rs(10) + w[0][x] + L1 + w[1][y] + L2 + tail
            tech.append(s[rng.choice((0, 0, 1, 2, 3)):][:112])
        return tech, make_bio(8000), 3
    kits.append(("parse_v2", kit_parse_v2))

    def kit_splitseq():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = [rs(10) + w[0][x] + L1 + w[1][y] + L2 + w[2][z] for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("splitseq", kit_splitseq))

    def kit_scalebio():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = [w[0][x] + L1[:18] + w[1][y] + L2[:18] + w[2][z] + rs(10) for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("scalebio", kit_scalebio))

    def kit_rhapsody():
        w = mk_wells(3, 9, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        l1r, l2r = "ACTGGCCTGCGA", "GGTAGCGGTGACA"
        stags = ["", "G", "GT", "GTA"]
        tech = [rng.choice(stags) + w[0][x] + l1r + w[1][y] + l2r + w[2][z] + rs(8) + "T" * 16 for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("bd_rhapsody", kit_rhapsody))

    def kit_pipseq():
        w = [[rs(L) for _ in range(48)] for L in (8, 6, 6, 8)]
        cells = [tuple(rng.randrange(48) for _ in range(4)) for _ in range(220)]
        lp1, lp2, lp3 = "ATGCTAGCTGCA", "CGTAACGTTAGC", "GCTTAGCATCGA"
        tech = [w[0][a] + lp1 + w[1][b] + lp2 + w[2][c] + lp3 + w[3][d] + rs(12) for a, b, c, d in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 4
    kits.append(("pipseq_4tier", kit_pipseq))

    def kit_indrops_v1():
        w1 = [rs(8) for _ in range(48)]; w2 = [rs(8) for _ in range(48)]
        w1_lnk = "GAGTGATTGCTTGTGACGCCTT"
        cells = [(rng.randrange(48), rng.randrange(48)) for _ in range(200)]
        tech = [rs(rng.randrange(4)) + w1[a] + w1_lnk + w2[b] + rs(6) + "T" * 15 for a, b in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 2
    kits.append(("indrops_v1", kit_indrops_v1))

    def kit_scirna3():
        w = mk_wells(2, 10, 48); cells = [(rng.randrange(48), rng.randrange(48)) for _ in range(200)]
        tech = [w[0][a] + "CAGAGCGCTAGCTA" + w[1][b] + rs(8) for a, b in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 2
    kits.append(("scirna3", kit_scirna3))

    def kit_shareseq():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = [w[0][x] + L1[:20] + w[1][y] + L2[:20] + w[2][z] + rs(10) for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("shareseq", kit_shareseq))

    def kit_absent_filler():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        l1_a, l1_b = L1[:14], L1[14:]
        tech = [rs(10) + w[0][x] + l1_a + ("ACGT" if rng.random() < 0.5 else "") + l1_b + w[1][y] + L2 + w[2][z] for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("absent_filler_50pct", kit_absent_filler))

    def kit_mixture_35pct_other():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        dimer = "CTACACGACGCTCTTCCGATCTAGATCGGAAGAGCACACGTCTGAACTCCAGTCACTTTTTTTTTT"
        tech = []
        for _ in range(8000):
            if rng.random() < 0.35:
                tech.append(_mutate_read(rng, dimer + rs(20), 0.01, 0.005)[:98])
            else:
                x, y, z = rng.choice(cells)
                tech.append(rs(10) + w[0][x] + L1 + w[1][y] + L2 + w[2][z])
        return tech, make_bio(8000), 3
    kits.append(("mixture_35pct_other", kit_mixture_35pct_other))

    def kit_two_version_linkers():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        l1b, l2b = "TGCAATGCTAGCTAGTCGATCGTAGCTACG", "CGTTAGCATGCTAGCTGATCGA"
        tech = []
        for _ in range(8000):
            x, y, z = rng.choice(cells)
            if rng.random() < 0.55:
                tech.append(rs(10) + w[0][x] + L1 + w[1][y] + L2 + w[2][z])
            else:
                tech.append(rs(10) + w[0][x] + l1b + w[1][y] + l2b + w[2][z])
        return tech, make_bio(8000), 3
    kits.append(("two_version_linkers", kit_two_version_linkers))

    def kit_noisy_parse():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = [_mutate_read(rng, rs(10) + w[0][x] + L1 + w[1][y] + L2 + w[2][z], 0.02, 0.015) for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("noisy_parse", kit_noisy_parse))

    def kit_middle_umi():
        w = mk_wells(3, 8, 48); cells = [tuple(rng.randrange(48) for _ in range(3)) for _ in range(220)]
        tech = [w[0][x] + L1[:16] + rs(10) + L2[:16] + w[1][y] + L3 + w[2][z] for x, y, z in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 3
    kits.append(("middle_umi", kit_middle_umi))

    def kit_short_linker_2part():
        w = mk_wells(2, 8, 48); cells = [(rng.randrange(48), rng.randrange(48)) for _ in range(200)]
        tech = [rs(10) + w[0][a] + "GCTAGCATGC" + w[1][b] + "T" * 15 for a, b in (rng.choice(cells) for _ in range(8000))]
        return tech, make_bio(8000), 2
    kits.append(("short_linker_2part", kit_short_linker_2part))

    failed_kits = []
    for name, fn in kits:
        tech, bio, exp_parts = fn()
        raw = fit_linked_layout(tech, bio)
        spans, _ = _parse_linked(raw) if raw and raw != "?" else ([], None)
        if len(spans) != exp_parts:
            failed_kits.append((name, exp_parts, len(spans), raw[:80]))
    assert not failed_kits, f"Failed split-pool kits: {failed_kits}"

    repo_root = Path(__file__).resolve().parent.parent
    null_cpp = """
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "src/vernier/_native/vernier_linked.hpp"
using namespace vernier;
int run_null(const char* name, int mode) {
    LinkedLayout lk;
    lk.parts.resize(3);
    for (int p = 0; p < 3; ++p) {
        lk.parts[p].wells.resize(48);
        for (int i = 0; i < 48; ++i) { lk.parts[p].wells[i].seq = "AAAAAAAA"; lk.parts[p].wells[i].count = 100; }
    }
    std::mt19937 rng(94100 + mode);
    std::vector<std::pair<std::vector<int>, double>> tc;
    for (int cell = 0; cell < 3000; ++cell) {
        int a, b, c;
        if (mode == 0) { a = rng() % 48; b = rng() % 48; c = rng() % 48; }
        else if (mode == 1) { a = (rng() % 10 < 7) ? (rng() % 8) : (8 + rng() % 40); b = rng() % 48; c = rng() % 48; }
        else if (mode == 2) { a = rng() % 48; b = rng() % 48; c = rng() % 48; }
        else { int batch = cell % 2; a = batch * 24 + (rng() % 24); b = batch * 24 + (rng() % 24); c = rng() % 48; }
        double cnt = (mode == 2 && (cell % 20 == 0)) ? 250.0 : (1.0 + double(rng() % 20));
        tc.push_back({{a, b, c}, cnt});
    }
    if (lk.merge_partners_from_counts(tc)) {
        std::cerr << "FAIL false partner merge on null " << name << std::endl; return 1;
    }
    return 0;
}
int main() {
    if (run_null("uniform", 0)) return 1;
    if (run_null("uneven", 1)) return 2;
    if (run_null("skewed", 2)) return 3;
    if (run_null("2batch", 3)) return 4;
    return 0;
}
"""
    cpp_p = tmp_path / "chk_nulls.cpp"
    bin_p = tmp_path / "chk_nulls"
    cpp_p.write_text(null_cpp)
    r_c = subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", f"-I{repo_root}", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
    assert r_c.returncode == 0, f"Compile failed (v1 lacks merge_partners_from_counts):\n{r_c.stderr[:800]}"
    r_run = subprocess.run([str(bin_p)], capture_output=True, text=True)
    assert r_run.returncode == 0, f"Partner null failed: {r_run.stderr}"


def test_oracle_mdl_single_vs_mixture_and_v080_compat(tmp_path: Path):
    """Clean single-template kit keeps K=1 (no spurious MDL split), while two-version linker kit selects K>=2 cleanly."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp_src = """
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "src/vernier/_native/vernier_linked.hpp"
using namespace vernier;
int main() {
    std::mt19937 rng(94004);
    auto rs = [&](int n) { std::string s(n, 'A'); for (char& c : s) c = "ACGT"[rng() & 3]; return s; };
    std::string l1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", l2 = "ATCCACGTGCTTGAGACTGTGG";
    std::string l1b = "TGCAATGCTAGCTAGTCGATCGTAGCTACG", l2b = "CGTTAGCATGCTAGCTGATCGA";
    std::vector<std::string> w1(32), w2(32), w3(32);
    for (int i = 0; i < 32; ++i) { w1[i] = rs(8); w2[i] = rs(8); w3[i] = rs(8); }
    std::vector<std::string> single, mixed;
    for (int i = 0; i < 5000; ++i) {
        int c = i % 100;
        single.push_back(rs(10) + w1[c % 32] + l1 + w2[(c * 3) % 32] + l2 + w3[(c * 7) % 32]);
        if (i % 2 == 0) mixed.push_back(single.back());
        else mixed.push_back(rs(10) + w1[c % 32] + l1b + w2[(c * 3) % 32] + l2b + w3[(c * 7) % 32]);
    }
    LinkedLayout a, b;
    if (!a.fit(single, 2)) { std::cerr << "FAIL single" << std::endl; return 1; }
    if (a.versions.size() != 1) { std::cerr << "FAIL spurious MDL split: K=" << a.versions.size() << std::endl; return 2; }
    if (!b.fit(mixed, 2)) { std::cerr << "FAIL mixed" << std::endl; return 3; }
    if (b.versions.size() < 2 || b.parts.size() != 3) { std::cerr << "FAIL mixed K=" << b.versions.size() << " P=" << b.parts.size() << std::endl; return 4; }
    return 0;
}
"""
    cpp_p = tmp_path / "chk_mdl.cpp"
    bin_p = tmp_path / "chk_mdl"
    cpp_p.write_text(cpp_src)
    r_c = subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", f"-I{repo_root}", str(cpp_p), "-o", str(bin_p)], capture_output=True, text=True)
    assert r_c.returncode == 0, f"Compile failed (v1 lacks versions):\n{r_c.stderr[:800]}"
    r_run = subprocess.run([str(bin_p)], capture_output=True, text=True)
    assert r_run.returncode == 0, f"MDL test failed: {r_run.stderr}"
