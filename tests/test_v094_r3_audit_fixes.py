"""Regression tests for v0.9.4 R2 audit blockers: two-version linker decode >=95% (5/5 seeds + AttackD), exact align_version under early brk (Case2B + ZERO_ABSENT), and parse() same_as path compression."""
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


def test_v094_r3_blocker2_two_version_linkers_5seeds_and_attack_d(tmp_path: Path):
    """seed_residual_component structure alignment must decode >=95% of BOTH versions on 5/5 fresh seeds & AttackD."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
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
    for (const auto& r : reads) if (ll.decode(r.data(), int(r.size()), wk, buf, well, u0, u1)) ++dec;
    return dec;
}
int main() {
    const std::string L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", L2 = "ATCCACGTGCTTGAGACTGTGG";
    const std::string L1b = "TGCAATGCTAGCTAGTCGATCGTAGCTACG", L2b = "CGTTAGCATGCTAGCTGATCGA";
    for (int s = 1; s <= 5; ++s) {
        std::mt19937 g(5000 + s);
        auto w0 = wells(g, 48, 8), w1 = wells(g, 48, 8), w2 = wells(g, 48, 8);
        std::vector<std::tuple<int,int,int>> cells;
        for (int c = 0; c < 220; ++c) cells.push_back({int(g()%48), int(g()%48), int(g()%48)});
        std::vector<std::string> reads, rA, rB;
        for (int i = 0; i < 8000; ++i) {
            auto [a,b,c] = cells[g()%220];
            bool isA = (g() % 100) < 55;
            std::string r = rdna(g, 10) + w0[a] + (isA ? L1 : L1b) + w1[b] + (isA ? L2 : L2b) + w2[c];
            reads.push_back(r);
            (isA ? rA : rB).push_back(r);
        }
        LinkedLayout ll;
        if (!ll.fit(reads, 2) || ll.parts.size() != 3) { std::cerr << "FAIL fit seed=" << s << "\n"; return 1; }
        int dA = count_dec(ll, rA), dB = count_dec(ll, rB);
        std::cout << "seed=" << s << " K=" << ll.versions.size() << " dA=" << dA << "/" << rA.size() << " dB=" << dB << "/" << rB.size() << "\n";
        if (double(dA) / rA.size() < 0.95 || double(dB) / rB.size() < 0.95) {
            std::cerr << "FAIL low decode seed=" << s << "\n"; return 2;
        }
    }
    // AttackD: 15,000 reads 60/40 completely distinct random linkers
    {
        std::mt19937 g(94999);
        auto w0 = wells(g, 48, 8), w1 = wells(g, 48, 8), w2 = wells(g, 48, 8);
        std::vector<std::tuple<int,int,int>> cells;
        for (int c = 0; c < 250; ++c) cells.push_back({int(g()%48), int(g()%48), int(g()%48)});
        std::string a1 = rdna(g, 30), a2 = rdna(g, 22), b1 = rdna(g, 30), b2 = rdna(g, 22);
        std::vector<std::string> reads, rA, rB;
        for (int i = 0; i < 15000; ++i) {
            auto [x,y,z] = cells[g()%250];
            bool isA = (i % 5) < 3;
            std::string r = rdna(g, 10) + w0[x] + (isA ? a1 : b1) + w1[y] + (isA ? a2 : b2) + w2[z];
            reads.push_back(r); (isA ? rA : rB).push_back(r);
        }
        LinkedLayout ll;
        if (!ll.fit(reads, 2) || ll.parts.size() != 3) { std::cerr << "FAIL AttackD fit\n"; return 3; }
        int dA = count_dec(ll, rA), dB = count_dec(ll, rB);
        std::cout << "AttackD K=" << ll.versions.size() << " dA=" << dA << "/" << rA.size() << " dB=" << dB << "/" << rB.size() << "\n";
        if (double(dA) / rA.size() < 0.95 || double(dB) / rB.size() < 0.95) { std::cerr << "FAIL AttackD decode\n"; return 4; }
    }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_r3_b2", cpp, repo_root)


def test_v094_r3_blocker3_align_version_exact_under_early_brk_and_fuzz(tmp_path: Path):
    """align_version must match align_plain == align_avx2 on Case2B (absent=0.35), ZERO_ABSENT_EARLY_BRK, and 500 random trials incl short reads."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "vernier_linked.hpp"
using namespace vernier;

static bool check_case(const char* name, const LinkedLayout& lk, const std::vector<uint8_t>& r) {
    LinkedLayout::Work w1, w2, w3;
    const int W = 2 * lk.J + 1;
    w2.at.assign(size_t(lk.T), -1); w2.tb.assign(size_t(lk.T) * size_t(W), 0);
    w3.at.assign(size_t(lk.T), -1); w3.tb.assign(size_t(lk.T) * size_t(W), 0);
    double sv = lk.align_version(lk.versions[0], r.data(), int(r.size()), w1);
    double sp = lk.align_plain(lk.versions[0], r.data(), int(r.size()), w2) - double(lk.placements);
    double sa = sp;
#if VERNIER_HAS_X86_SIMD
    if (__builtin_cpu_supports("avx2")) sa = lk.align_avx2(lk.versions[0], r.data(), int(r.size()), w3) - double(lk.placements);
#endif
    if (std::fabs(sv - sp) > 1e-4 || std::fabs(sa - sp) > 1e-4 || w1.at != w2.at) {
        std::cerr << "FAIL " << name << " sv=" << sv << " sp=" << sp << " sa=" << sa << " at_same=" << (w1.at == w2.at) << "\n";
        return false;
    }
    return true;
}

int main() {
    // 1. Case2B_early_brk_absent35: 20 fixed + 20 variable cols with absent=0.35
    {
        LinkedLayout lk; lk.T = 40; lk.J = 8;
        std::vector<double> ab(40, 0.0);
        for (int j = 20; j < 40; ++j) ab[size_t(j)] = 0.35;
        lk.set_rates(0.005, 0.005, 0.005, ab);
        LinkedLayout::Version v;
        v.weight = 0.0f; v.carries = true; v.consensus = std::string(20, 'A') + std::string(20, 'N');
        v.start.assign(17, -12.0f); v.start[8] = -0.05f;
        v.lod.assign(40, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        for (int j = 0; j < 20; ++j) { v.lod[size_t(j)] = {-3.0f, -3.0f, -3.0f, -3.0f, 0.0f}; v.lod[size_t(j)][j & 3] = 1.95f; }
        lk.versions = {v}; lk.finish_profile();
        std::vector<uint8_t> r(40, 0);
        for (int j = 0; j < 20; ++j) r[size_t(j)] = uint8_t(j & 3);
        if (!check_case("Case2B_early_brk_absent35", lk, r)) return 1;
    }
    // 2. ZERO_ABSENT_EARLY_BRK: zero absent cols, r_brk=0.10, 20 fixed + 40 variable cols
    {
        LinkedLayout lk; lk.T = 60; lk.J = 8;
        lk.set_rates(0.005, 0.005, 0.10, std::vector<double>(60, 0.0));
        LinkedLayout::Version v;
        v.weight = 0.0f; v.carries = true; v.consensus = std::string(20, 'A') + std::string(40, 'N');
        v.start.assign(17, -12.0f); v.start[8] = -0.05f;
        v.lod.assign(60, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        for (int j = 0; j < 20; ++j) { v.lod[size_t(j)] = {-3.0f, -3.0f, -3.0f, -3.0f, 0.0f}; v.lod[size_t(j)][j & 3] = 1.95f; }
        lk.versions = {v}; lk.finish_profile();
        std::vector<uint8_t> r(60, 0);
        for (int j = 0; j < 20; ++j) r[size_t(j)] = uint8_t(j & 3);
        if (!check_case("ZERO_ABSENT_EARLY_BRK", lk, r)) return 2;
    }
    // 3. 500 random profiles (varying absent, r_brk, start offsets, and short reads n < T)
    std::mt19937 g(94033);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int it = 0; it < 500; ++it) {
        LinkedLayout lk; lk.T = 24 + int(g() % 40); lk.J = 4 + int(g() % 8);
        double ri = 0.001 + 0.04 * u01(g), rd = 0.001 + 0.04 * u01(g), rb = 0.001 + 0.15 * u01(g);
        std::vector<double> ab(size_t(lk.T), 0.0);
        for (int j = 0; j < lk.T; ++j) if (u01(g) < 0.35) ab[size_t(j)] = 0.9 * u01(g);
        lk.set_rates(ri, rd, rb, ab);
        LinkedLayout::Version v; v.weight = 0.0f; v.carries = true;
        v.consensus.assign(size_t(lk.T), 'N');
        v.start.assign(size_t(2 * lk.J + 1), -10.0f);
        for (int d = 0; d < 2 * lk.J + 1; ++d) v.start[size_t(d)] = float(-12.0 * u01(g));
        v.lod.assign(size_t(lk.T), {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        for (int j = 0; j < lk.T; ++j) {
            if (u01(g) < 0.5) {
                v.consensus[size_t(j)] = "ACGT"[j & 3];
                for (int b = 0; b < 4; ++b) v.lod[size_t(j)][size_t(b)] = (b == (j & 3)) ? float(0.5 + 1.5 * u01(g)) : float(-3.0 * u01(g));
            }
        }
        lk.versions = {v}; lk.finish_profile();
        int rn = std::max(8, lk.T - int(g() % 12));
        std::vector<uint8_t> r(size_t(rn), 0);
        for (int j = 0; j < rn; ++j) r[size_t(j)] = uint8_t(g() & 3);
        if (!check_case("fuzz", lk, r)) return 3;
    }
    std::cout << "Blocker 3 align_version exactness PASS\n";
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_r3_b3", cpp, repo_root)


def test_v094_r3_nonblocker2_parse_path_compresses_same_as_chains(tmp_path: Path):
    """LinkedLayout::parse must path-compress acyclic multi-hop same_as chains (2 -> 1 -> 0 becomes 2 -> 0)."""
    repo_root = Path(__file__).resolve().parent.parent
    cpp = r"""
#include <iostream>
#include <string>
#include <vector>
#include "vernier_linked.hpp"
using namespace vernier;
int main() {
    LinkedLayout lk; lk.T = 16; lk.J = 2;
    lk.set_rates(0.01, 0.01, 0.01, {});
    lk.err = 0.01; lk.indel = 0.01;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) lk.sub[a][b] = (a == b) ? 0.97 : 0.01;
    lk.ua = 0; lk.ub = 0; lk.cls.assign(16, 0);
    LinkedLayout::Version v; v.weight = 0.0f; v.carries = true; v.consensus = std::string(16, 'A');
    v.start.assign(5, -2.0f); v.start[2] = -0.1f;
    v.lod.assign(16, {1.0f, -1.0f, -1.0f, -1.0f, 0.0f});
    lk.versions = {v}; lk.finish_profile();
    lk.parts.resize(1); lk.parts[0].a = 0; lk.parts[0].b = 4;
    lk.parts[0].wells = {{"AAAA", 100.0, -1}, {"CCCC", 50.0, 0}, {"GGGG", 25.0, 1}};
    std::string dumped = lk.dump();
    LinkedLayout out;
    if (!out.parse(dumped)) { std::cerr << "FAIL parse valid chain\n"; return 1; }
    if (out.parts[0].wells[2].same_as != 0 || out.parts[0].wells[1].same_as != 0 || out.parts[0].wells[0].same_as != -1) {
        std::cerr << "FAIL not path-compressed: " << out.parts[0].wells[2].same_as << "\n";
        return 2;
    }
    return 0;
}
"""
    _compile_and_run(tmp_path, "chk_r3_nb2", cpp, repo_root)
