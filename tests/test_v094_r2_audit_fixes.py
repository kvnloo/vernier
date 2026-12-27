"""Regression tests for v0.9.4 R1 blockers: transitive cb_remap + LBF partner visibility, exact align_version/AVX2 DP, pure K=1..4 MDL stability, and parse() cycle safety."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _compile_and_run(tmp_path: Path, name: str, cpp: str, repo_root: Path) -> str:
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(cpp)
    rc = subprocess.run(
        ["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fopenmp", f"-I{repo_root}/src/vernier/_native", str(src), "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, f"Compile {name} failed:\n{rc.stderr[-1500:]}"
    rr = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
    assert rr.returncode == 0, f"Run {name} failed (rc={rr.returncode}):\nSTDOUT:\n{rr.stdout}\nSTDERR:\n{rr.stderr}"
    return rr.stdout


def test_v094_r2_blocker1_transitive_cb_remap_and_lbf_partner_visibility(tmp_path: Path):
    """Partner-merge cb_remap must collapse transitively across whitelist & LBF correction, and LBF raw-shard scans must see partner-merged src_pk molecules."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <iostream>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>
#include "vernier_quant.hpp"
using namespace vernier;

static LinkedLayout make_2part_layout(const std::vector<std::string>& w0, const std::vector<std::string>& w1) {
    LinkedLayout lk;
    lk.parts.resize(2);
    lk.parts[0].a = 0; lk.parts[0].b = 8;
    for (auto& s : w0) lk.parts[0].wells.push_back({s, 100.0, -1});
    lk.parts[1].a = 8; lk.parts[1].b = 16;
    for (auto& s : w1) lk.parts[1].wells.push_back({s, 100.0, -1});
    lk.parts[1].wells[8].same_as = 0;
    lk.err = 0.01; lk.indel = 0.01;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) lk.sub[a][b] = (a == b) ? 0.97 : 0.01;
    lk.build_table(lk.parts[0]);
    lk.build_table(lk.parts[1]);
    return lk;
}

static std::map<std::string, double> obs_totals(const QuantResult& qr) {
    std::map<std::string, double> m;
    for (size_t i = 0; i < qr.obs_names.size(); ++i) m[qr.obs_names[i]] = double(qr.obs_umis[i]);
    return m;
}

int main() {
    std::vector<std::string> w0 = {
        "AAAAAAAA", "AAAAAAAC", "CCCCAAAA", "GGGGAAAA",
        "TTTTAAAA", "ACACAAAA", "GTGTAAAA", "AGAGAAAA", "TCTCAAAA"
    };
    std::vector<std::string> w1 = {
        "CCCCCCCC", "CCCCCCCA", "AAAACCCC", "GGGGCCCC",
        "TTTTCCCC", "ACACCCCC", "GTGTCCCC", "AGAGCCCC", "TTTTTTTT"
    };
    {
        LinkedLayout lk = make_2part_layout(w0, w1);
        MolAccumulator acc;
        std::vector<uint32_t> g0 = {0}, t0 = {0};
        std::string src = w0[1] + w1[8];
        std::string dst = w0[1] + w1[0];
        std::string wl  = w0[0] + w1[0];
        acc.add(src, "ACGTACGTAA", g0, t0, 0, 1.0f, nullptr, nullptr, 0);
        acc.add(dst, "ACGTACGTAC", g0, t0, 0, 1.0f, nullptr, nullptr, 0);
        acc.add(wl,  "ACGTACGTAG", g0, t0, 0, 1.0f, nullptr, nullptr, 0);
        std::unordered_set<std::string> wls = {wl};
        QuantResult qr = run_native_quantification(acc, 4, 4, true, &wls, false, 2, false, {}, &lk);
        auto m = obs_totals(qr);
        std::cout << "3A: wl=" << m[wl] << " dst=" << m[dst] << " src=" << m[src] << "\n";
        if (m[wl] < 2.5 || m[dst] > 0.0 || m[src] > 0.0) { std::cerr << "FAIL 3A\n"; return 1; }
    }
    {
        LinkedLayout lk = make_2part_layout(w0, w1);
        MolAccumulator acc;
        std::string parent = w0[0] + w1[0];
        std::string dst    = w0[1] + w1[0];
        std::string src    = w0[1] + w1[8];
        for (int i = 0; i < 94; ++i) {
            std::vector<uint32_t> g = {uint32_t(i % 120)}, t0 = {0};
            std::string umi = "AAAAAA";
            umi[0] = "ACGT"[i & 3]; umi[1] = "ACGT"[(i >> 2) & 3]; umi[2] = "ACGT"[(i >> 4) & 3]; umi[3] = "ACGT"[(i >> 6) & 3];
            acc.add(parent, umi + "ACGT", g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
        for (int i = 0; i < 3; ++i) {
            std::vector<uint32_t> g = {uint32_t(i % 120)}, t0 = {0};
            std::string umi = "AAAAAA";
            umi[0] = "ACGT"[i & 3]; umi[1] = "ACGT"[(i >> 2) & 3];
            acc.add(dst, umi + "ACGT", g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
        for (int i = 0; i < 2; ++i) {
            std::vector<uint32_t> g = {uint32_t(100 + i)}, t0 = {0};
            acc.add(src, i == 0 ? "TTTTTTACGT" : "GGGGGGACGT", g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
        QuantResult qr = run_native_quantification(acc, 150, 150, true, nullptr, false, 2, false, {}, &lk);
        auto m = obs_totals(qr);
        std::cout << "3B: parent=" << m[parent] << " dst=" << m[dst] << " src=" << m[src] << "\n";
        if (m[dst] > 0.0 || m[src] > 0.0 || m[parent] < 95.0) { std::cerr << "FAIL 3B\n"; return 2; }
    }
    {
        LinkedLayout lk = make_2part_layout(w0, w1);
        MolAccumulator acc;
        std::string parent    = w0[0] + w1[0];
        std::string src       = w0[0] + w1[8];
        std::string err_child = w0[1] + w1[0];
        for (int i = 0; i < 100; ++i) {
            std::vector<uint32_t> g = {uint32_t(i % 120)}, t0 = {0};
            std::string umi = "AAAAAA";
            umi[0] = "ACGT"[i & 3]; umi[1] = "ACGT"[(i >> 2) & 3]; umi[2] = "ACGT"[(i >> 4) & 3]; umi[3] = "ACGT"[(i >> 6) & 3];
            acc.add(src, umi + "ACGT", g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
        for (int i = 0; i < 3; ++i) {
            std::vector<uint32_t> g = {uint32_t(i % 120)}, t0 = {0};
            std::string umi = "AAAAAA";
            umi[0] = "ACGT"[i & 3]; umi[1] = "ACGT"[(i >> 2) & 3];
            acc.add(err_child, umi + "ACGT", g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
        QuantResult qr = run_native_quantification(acc, 150, 150, true, nullptr, false, 2, false, {}, &lk);
        auto m = obs_totals(qr);
        std::cout << "3C: parent=" << m[parent] << " err_child=" << m[err_child] << " src=" << m[src] << "\n";
        if (m[err_child] > 0.0 || m[src] > 0.0 || m[parent] < 95.0) { std::cerr << "FAIL 3C\n"; return 3; }
    }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_b1", cpp, repo_root)


def test_v094_r2_blocker2_align_version_fastpath_and_avx2_exact_parity(tmp_path: Path):
    """align_version, align_plain, and align_avx2 must agree identically when lose[j] > keep[j] (absent[j] = 0.85)."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <cmath>
#include <iostream>
#include <vector>
#include "vernier_linked.hpp"
using namespace vernier;
int main() {
    LinkedLayout lk;
    lk.T = 40; lk.J = 8;
    std::vector<double> ab(40, 0.01);
    for (int j = 15; j < 20; ++j) ab[j] = 0.85;
    lk.set_rates(0.005, 0.005, 0.005, ab);
    LinkedLayout::Version v;
    v.weight = 0.0f; v.carries = true; v.consensus = std::string(40, 'A');
    v.start.assign(17, -8.0f); v.start[8] = -0.05f;
    v.lod.assign(40, {-2.0f, -2.0f, -2.0f, -2.0f, 0.0f});
    for (int j = 0; j < 40; ++j) v.lod[j][j & 3] = 1.9f;
    lk.versions = {v};
    lk.finish_profile();
    std::vector<uint8_t> r(40);
    for (int j = 0; j < 40; ++j) r[j] = uint8_t(j & 3);
    LinkedLayout::Work w1, w2, w3;
    w2.at.assign(40, -1); w2.tb.assign(40 * 17, 0);
    w3.at.assign(40, -1); w3.tb.assign(40 * 17, 0);
    double sv = lk.align_version(lk.versions[0], r.data(), 40, w1);
    double sp = lk.align_plain(lk.versions[0], r.data(), 40, w2) - double(lk.placements);
    double sa = sp;
#if VERNIER_HAS_X86_SIMD
    if (__builtin_cpu_supports("avx2")) sa = lk.align_avx2(lk.versions[0], r.data(), 40, w3) - double(lk.placements);
#endif
    if (std::fabs(sv - sp) > 1e-4 || std::fabs(sa - sp) > 1e-4 || w1.at != w2.at) {
        std::cerr << "FAIL sv=" << sv << " sp=" << sp << " sa=" << sa << "\n";
        return 1;
    }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_b2", cpp, repo_root)


def test_v094_r2_blocker3_pure_mdl_10seed_stability_k3_and_absent(tmp_path: Path):
    """Pure MDL K=1..4: 10/10 short_linker W=96 stay K=1, >=9/10 mixture_35pct_other recover P=3, K=3 recovers all 3 versions, absent 4bp/8bp stay K=1 P=3."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include "vernier_linked.hpp"
using namespace vernier;
static std::string rdna(std::mt19937& g, int n) { std::string s(size_t(n), 'A'); for (int i = 0; i < n; ++i) s[size_t(i)] = "ACGT"[g() & 3]; return s; }
static std::vector<std::string> wells(std::mt19937& g, int W, int L) {
    std::vector<std::string> v;
    while (int(v.size()) < W) { std::string w = rdna(g, L); bool ok = true; for (auto& x : v) { int d = 0; for (int i = 0; i < L; ++i) d += (x[i] != w[i]); if (d < 3) { ok = false; break; } } if (ok) v.push_back(w); }
    return v;
}
static int count_dec(const LinkedLayout& ll, const std::vector<std::string>& reads) {
    int dec = 0; LinkedLayout::Work wk; std::vector<uint8_t> buf; int well[16]; int u0 = 0, u1 = 0;
    for (auto& r : reads) if (ll.decode(r.data(), int(r.size()), wk, buf, well, u0, u1)) ++dec;
    return dec;
}
int main() {
    const std::string L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", L2 = "ATCCACGTGCTTGAGACTGTGG";
    const std::string dimer = "CTACACGACGCTCTTCCGATCTAGATCGGAAGAGCACACGTCTGAACTCCAGTCACTTTTTTTTTT";
    for (int s = 1; s <= 10; ++s) {
        std::mt19937 g(29600 + s);
        auto w0 = wells(g, 96, 8), w1 = wells(g, 96, 8);
        std::vector<std::pair<int,int>> cells;
        for (int c = 0; c < 200; ++c) cells.push_back({int(g()%96), int(g()%96)});
        std::string lk = rdna(g, 10);
        std::vector<std::string> reads;
        for (int i = 0; i < 8000; ++i) { auto [a,b] = cells[g()%200]; reads.push_back(rdna(g, 10) + w0[a] + lk + w1[b] + std::string(15, 'T')); }
        LinkedLayout ll;
        if (!ll.fit(reads, 2) || ll.versions.size() != 1 || ll.parts.size() != 2 || count_dec(ll, reads) < 7900) {
            std::cerr << "FAIL short_linker W=96 seed=" << s << "\n"; return 1;
        }
    }
    int mix_ok = 0;
    for (int s = 1; s <= 10; ++s) {
        std::mt19937 g(1000 + s);
        auto w0 = wells(g, 48, 8), w1 = wells(g, 48, 8), w2 = wells(g, 48, 8);
        std::vector<std::tuple<int,int,int>> cells;
        for (int c = 0; c < 220; ++c) cells.push_back({int(g()%48), int(g()%48), int(g()%48)});
        std::vector<std::string> reads;
        for (int i = 0; i < 8000; ++i) {
            if ((g() % 100) < 35) reads.push_back((dimer + rdna(g, 20)).substr(0, 98));
            else { auto [a,b,c] = cells[g()%220]; reads.push_back(rdna(g, 10) + w0[a] + L1 + w1[b] + L2 + w2[c]); }
        }
        LinkedLayout ll;
        if (ll.fit(reads, 2) && ll.versions.size() >= 2 && ll.parts.size() == 3) ++mix_ok;
    }
    if (mix_ok < 9) { std::cerr << "FAIL mix_ok=" << mix_ok << "/10\n"; return 2; }
    {
        std::mt19937 g(3001);
        auto w0 = wells(g, 48, 8), w1 = wells(g, 48, 8), w2 = wells(g, 48, 8);
        std::vector<std::tuple<int,int,int>> cells;
        for (int c = 0; c < 220; ++c) cells.push_back({int(g()%48), int(g()%48), int(g()%48)});
        std::string l2a = rdna(g, 20), l2b = rdna(g, 20), l2c = rdna(g, 20);
        std::vector<std::string> reads;
        for (int i = 0; i < 9000; ++i) {
            auto [a,b,c] = cells[g()%220];
            const std::string& l2 = (i%3==0) ? l2a : (i%3==1 ? l2b : l2c);
            reads.push_back(rdna(g, 10) + w0[a] + L1 + w1[b] + l2 + w2[c]);
        }
        LinkedLayout ll;
        if (!ll.fit(reads, 2) || ll.versions.size() != 3 || ll.parts.size() != 3 || count_dec(ll, reads) < 8800) {
            std::cerr << "FAIL K=3\n"; return 3;
        }
    }
    for (int flen : {4, 8}) {
        std::mt19937 g(4000 + flen);
        auto w0 = wells(g, 48, 8), w1 = wells(g, 48, 8), w2 = wells(g, 48, 8);
        std::vector<std::tuple<int,int,int>> cells;
        for (int c = 0; c < 220; ++c) cells.push_back({int(g()%48), int(g()%48), int(g()%48)});
        std::string filler = rdna(g, flen);
        std::vector<std::string> reads;
        for (int i = 0; i < 6000; ++i) {
            auto [a,b,c] = cells[g()%220];
            reads.push_back(rdna(g, 10) + w0[a] + L1.substr(0,14) + ((i%2==0) ? filler : "") + L1.substr(14) + w1[b] + L2 + w2[c]);
        }
        LinkedLayout ll;
        if (!ll.fit(reads, 2) || ll.versions.size() != 1 || ll.parts.size() != 3 || count_dec(ll, reads) < 5800) {
            std::cerr << "FAIL absent_" << flen << "bp\n"; return 4;
        }
    }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_b3", cpp, repo_root)


def test_v094_r2_nonblocker1_parse_rejects_same_as_cycle(tmp_path: Path):
    """LinkedLayout::parse must reject any cycle in same_as (preventing infinite loop in merge_partners_from_counts)."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <iostream>
#include <string>
#include <vector>
#include "vernier_linked.hpp"
using namespace vernier;
int main() {
    LinkedLayout lk;
    lk.T = 16; lk.J = 2;
    lk.set_rates(0.01, 0.01, 0.01, {});
    lk.err = 0.01; lk.indel = 0.01;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) lk.sub[a][b] = (a == b) ? 0.97 : 0.01;
    lk.ua = 0; lk.ub = 0;
    lk.cls.assign(16, 0);
    LinkedLayout::Version v;
    v.weight = 0.0f; v.carries = true; v.consensus = std::string(16, 'A');
    v.start.assign(5, -2.0f); v.start[2] = -0.1f;
    v.lod.assign(16, {1.0f, -1.0f, -1.0f, -1.0f, 0.0f});
    lk.versions = {v};
    lk.finish_profile();
    lk.parts.resize(1);
    lk.parts[0].a = 0; lk.parts[0].b = 4;
    lk.parts[0].wells = {{"AAAA", 10.0, 1}, {"CCCC", 10.0, 0}};
    std::string bad = lk.dump();
    LinkedLayout out;
    if (out.parse(bad)) { std::cerr << "FAIL parse accepted same_as 2-cycle\n"; return 1; }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_cyc", cpp, repo_root)
