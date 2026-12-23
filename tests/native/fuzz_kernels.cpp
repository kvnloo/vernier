// Every "prove it or run the reference" kernel against the reference code, on random and repetitive sequences.
// usage: fuzz_kernels <seed> <number of end extensions>
#include "vernier_capi.cpp"
#include <random>
static std::mt19937_64 rng;
static uint32_t R(uint32_t n) { return uint32_t(rng() % n); }
static std::string rnd_seq(size_t n) {
    std::string s; s.reserve(n + 64);
    while (s.size() < n) {
        const uint32_t t = R(10);
        if (t < 5) { size_t m = 10 + R(150); for (size_t i = 0; i < m; ++i) s += "ACGT"[R(4)]; }
        else if (t < 6) { char c = "ACGT"[R(4)]; size_t m = 5 + R(60); s.append(m, c); }
        else if (t < 8) { std::string u; size_t k = 1 + R(7); for (size_t i = 0; i < k; ++i) u += "ACGT"[R(4)]; size_t m = 2 + R(20); for (size_t i = 0; i < m; ++i) s += u; }
        else if (t < 9) { size_t m = 20 + R(120); for (size_t i = 0; i < m; ++i) s += "AACT"[R(4)]; }
        else if (s.size() > 400) { size_t m = 30 + R(150), p = R(uint32_t(s.size() - m)); std::string c = s.substr(p, m); for (auto& ch : c) if (R(20) == 0) ch = "ACGT"[R(4)]; s += c; }
    }
    s.resize(n); return s;
}
static std::string mutate(const std::string& a, int subs, int indels) {
    std::string s = a;
    for (int i = 0; i < subs && !s.empty(); ++i) s[R(uint32_t(s.size()))] = "ACGTN"[R(40) ? R(4) : 4];
    for (int i = 0; i < indels && s.size() > 5; ++i) { size_t p = R(uint32_t(s.size())), k = 1 + R(R(3) ? 3 : 16); if (R(2)) s.insert(p, rnd_seq(k)); else s.erase(p, k); }
    return s;
}
int main(int argc, char** argv) {
    const uint64_t seed = argc > 1 ? std::stoull(argv[1]) : 1, N = argc > 2 ? std::stoull(argv[2]) : 200000;
    rng.seed(seed);
    uint64_t bad = 0, ne = 0, nproved = 0, nb = 0, nbr = 0, nbr_used = 0;
    GTFModel gtf; for (int i = 0; i < 26; ++i) gtf.intron_logp[i] = std::log2(std::max(1e-6, 0.02 + 0.1 * std::exp(-0.5 * (i - 11.0) * (i - 11.0) / 9.0)));
    while (bad == 0 && ne < N) {
        const std::string g = rnd_seq(120000);
        const std::string fa = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/fuzz_" + std::to_string(seed) + ".fa";
        { std::ofstream o(fa); std::string h = g; for (int z = 0; z < 6; ++z) { size_t p = R(uint32_t(h.size() - 50)); for (size_t i = 0; i < 1 + R(40); ++i) h[p + i] = 'N'; } o << ">c1\n" << h << "\n"; }
        PackedGenome G; G.load_fasta(fa); std::remove(fa.c_str());
        const uint64_t len = G.chroms[0].length;
        for (int it = 0; it < 4000; ++it) {
            ScoringModel sm = ScoringModel::from_error_rate(std::pow(10.0, -4.0 + 3.4 * (R(1000) / 1000.0)), std::pow(10.0, -4.5 + 3.4 * (R(1000) / 1000.0)), std::pow(10.0, -4.5 + 3.4 * (R(1000) / 1000.0)), 0.3 + 0.4 * (R(1000) / 1000.0));
            // --- end extension
            const uint32_t alen = 16 + R(40), cl = 1 + R(80), cr = 1 + R(80);
            const uint64_t a = 200 + R(uint32_t(len - 600));
            std::string anchor = g.substr(a, alen), left = g.substr(a - cl, cl), right = g.substr(a + alen, cr);
            const int mode = R(4);
            left = mode == 0 ? rnd_seq(cl) : mutate(left, R(8), R(3)); right = mode == 1 ? rnd_seq(cr) : mutate(right, R(8), R(3));
            if (R(3) == 0) { left = rnd_seq(1 + R(30)) + left; right += rnd_seq(1 + R(30)); }
            const std::string q = left + anchor + right;
            std::vector<uint8_t> codes(q.size()); for (size_t i = 0; i < q.size(); ++i) codes[i] = base2bit(q[i]);
            PackedRead pq; pq.set_codes(codes.data(), uint32_t(q.size()));
            for (int dir : {-1, +1}) {
                const uint32_t qa = dir < 0 ? uint32_t(left.size()) : uint32_t(left.size() + alen);
                const uint64_t ra = dir < 0 ? a : a + alen;
                const int qm = dir < 0 ? int(qa) : int(q.size() - qa);
                if (qm <= 0) continue;
                const int rm = int(std::min<uint64_t>(dir < 0 ? ra : len - ra, uint64_t(qm) + 14));
                auto [i0, j0, s0] = banded_end_extend(q, qa, qm, dir, G, ra, rm, sm, nullptr);
                auto [i1, j1, s1] = banded_end_extend(q, qa, qm, dir, G, ra, rm, sm, &pq);
                ++ne;
                if (i0 != i1 || j0 != j1 || (s0 > 0.0) != (s1 > 0.0) || std::abs(s0 - s1) > 1e-6) {
                    ++bad;
                    if (bad < 4) printf("END mismatch dir=%d ref=(%d,%d,%.6f) new=(%d,%d,%.6f) m=%.4f x=%.4f go=%.4f ge=%.4f\n q=%s qa=%u ra=%llu\n g=%s\n", dir, i0, j0, s0, i1, j1, s1, sm.match, sm.mismatch, sm.gap_open, sm.gap_ext, q.c_str(), qa, (unsigned long long)ra, g.substr(ra - 80, 160).c_str());
                }
#if VERNIER_HAS_X86_SIMD
                if (rm >= std::min(qm, 56) && !G.has_n(dir > 0 ? ra : ra - std::min(rm, std::min(qm, 56) + 14), std::min(rm, std::min(qm, 56) + 14))) {
                    VfEndUnits u; u.set(sm); alignas(32) uint8_t win[256]; std::memset(win, 0xFF, sizeof win); int bl; double bs; const int n = std::min(qm, 56), rl = std::min(rm, n + 14);
                    if (u.ok) {
                        if (dir > 0) { vf_unpack_avx2(G, ra, 3, win + 128); std::memset(win + 128 + rl, 0xFF, 96 - rl); nproved += vf_end_proof_avx2(pq.b() + qa, win + 128, 1, n, u, bl, bs); }
                        else { vf_unpack_avx2(G, ra - 96, 3, win + 32); std::memset(win + 32, 0xFF, 96 - rl); nproved += vf_end_proof_avx2(pq.b() + qa - 1, win + 127, -1, n, u, bl, bs); }
                    }
                }
#endif
            }
            // --- block score
            {
                const uint32_t q0 = R(uint32_t(q.size() - 1)), q1 = q0 + 1 + R(uint32_t(q.size() - q0));
                const int64_t dg = R(3) ? 0 : int(R(9)) - 4;
                const uint64_t r0 = uint64_t(int64_t(a) - int64_t(left.size()) + q0 + (R(3) ? 0 : int64_t(R(5)) - 2)), r1 = uint64_t(std::max<int64_t>(int64_t(r0) + 1, int64_t(r0) + int64_t(q1 - q0) + dg));
                const double x0 = align_exon_block_score(q, q0, q1, G, r0, r1, sm, nullptr), x1 = align_exon_block_score(q, q0, q1, G, r0, r1, sm, &pq);
                ++nb;
                if (x0 != x1) { ++bad; if (bad < 4) printf("BLOCK mismatch %.12f %.12f q0=%u q1=%u r0=%llu r1=%llu q=%s\n", x0, x1, q0, q1, (unsigned long long)r0, (unsigned long long)r1, q.c_str()); }
            }
            // --- 8-mer bridge
            if (it % 8 == 0) {
                std::string piece = rnd_seq(24 + R(70));
                const uint64_t w0 = 100 + R(uint32_t(len - 80000)), w1 = w0 + 2000 + R(70000);
                if (R(2)) { const uint64_t p = w0 + 50 + R(uint32_t(w1 - w0 - 400)); piece = mutate(g.substr(p, 20 + R(60)), R(4), R(2)); if (R(2)) piece += mutate(g.substr(p + 60 + R(200), 15 + R(40)), R(3), 0); }
                if (piece.size() < 10) continue;
                std::vector<uint8_t> pc(piece.size()); for (size_t i = 0; i < piece.size(); ++i) pc[i] = base2bit(piece[i]);
                PackedRead pp; pp.set_codes(pc.data(), uint32_t(piece.size()));
                for (int side : {-1, 0, 1}) {
                    std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> A, B, a2, b2;
                    bridge_local_gap_8mer(piece, 0, uint32_t(piece.size()), G, w0, w1, gtf, A, side, nullptr);
                    bridge_local_gap_8mer(piece, 0, uint32_t(piece.size()), G, w0, w1, gtf, B, side, &pp);
                    for (auto& t : A) if (std::get<1>(t) > std::get<0>(t) + 16) a2.push_back(t);
                    for (auto& t : B) if (std::get<1>(t) > std::get<0>(t) + 16) b2.push_back(t);
                    ++nbr; nbr_used += !a2.empty();
                    if (a2 != b2) { ++bad; if (bad < 4) { printf("BRIDGE mismatch side=%d sizes %zu %zu piece=%s w=%llu-%llu\n", side, a2.size(), b2.size(), piece.c_str(), (unsigned long long)w0, (unsigned long long)w1); for (auto& t : a2) printf("  ref %u-%u %llu-%llu\n", std::get<0>(t), std::get<1>(t), (unsigned long long)std::get<2>(t), (unsigned long long)std::get<3>(t)); for (auto& t : b2) printf("  new %u-%u %llu-%llu\n", std::get<0>(t), std::get<1>(t), (unsigned long long)std::get<2>(t), (unsigned long long)std::get<3>(t)); } }
                }
            }
        }
    }
    // --- chain scoring: vector kernel against the one it replaces
    uint64_t nch = 0;
#if VERNIER_HAS_X86_SIMD
    if (cpu_has_avx2_fma()) for (int it = 0; it < int(N / 100) && bad < 4; ++it) {
        const size_t n = 2 + R(R(3) ? 60 : 700), pad = n + 8;
        std::vector<uint64_t> r(pad, 0); std::vector<uint32_t> qa(pad, 0), la(pad, 0); std::vector<double> w(pad, 0.0), self(pad, 0.0), d0(pad), d1(pad); std::vector<int32_t> p0(pad), p1(pad);
        const uint32_t spread = R(2) ? 40 : 20000; uint64_t at = 1000 + R(100000);
        for (size_t i = 0; i < n; ++i) { at += R(4) ? R(spread) : R(4); r[i] = at; }
        for (size_t i = 0; i < n; ++i) { qa[i] = R(R(4) ? 150 : 6000); la[i] = 8 + R(R(3) ? 20 : 120); w[i] = 1.0 + 0.12 * double(float(R(300)) / 10.0f); self[i] = double(la[i]) * w[i]; }
        const uint64_t mi = 500000;
        chain_dp_comp_avx2(0, n, 0, mi, r.data(), qa.data(), la.data(), w.data(), self.data(), gtf.intron_logp, d0.data(), p0.data());
        vf_chain_dp_avx2(0, n, 0, mi, r.data(), qa.data(), la.data(), w.data(), self.data(), gtf.intron_logp, d1.data(), p1.data());
        ++nch;
        for (size_t i = 0; i < n; ++i) if (d0[i] != d1[i] || p0[i] != p1[i]) { ++bad; printf("CHAIN mismatch n=%zu i=%zu %.12f %.12f %d %d\n", n, i, d0[i], d1[i], p0[i], p1[i]); break; }
    }
#endif
    // --- null-gate code length, and its early bound
    uint64_t nml = 0, nabove = 0;
    for (int it = 0; it < int(N / 10) && bad < 4; ++it) {
        const size_t L = 1 + R(R(4) ? 160 : 400); std::string s = rnd_seq(L); if (R(5) == 0) s[R(uint32_t(L))] = 'N';
        AlignmentResult r; r.is_rc = R(2); r.lead_soft_clip = R(4) ? 0 : R(uint32_t(L)); r.trail_soft_clip = R(4) ? 0 : R(uint32_t(L));
        double bg[4]; double t = 0; for (int b = 0; b < 2; ++b) { bg[b] = bg[3 - b] = 0.1 + R(1000) / 1000.0; t += 2 * bg[b]; } for (double& v : bg) v /= t;
        size_t n0 = 0, n1 = 0, n2 = 0;
        const double a0 = mdl_null_adjustment_bits_ref(s, r, bg, n0), a1 = mdl_null_adjustment_bits(s, r, bg, n1), slack = R(80);
        ++nml;
        if (a0 != a1 || n0 != n1) { ++bad; printf("MDL mismatch %.15f %.15f n %zu %zu s=%s\n", a0, a1, n0, n1, s.c_str()); }
        if (vf_mdl_above(s, r.is_rc, r.lead_soft_clip, r.trail_soft_clip, bg, 1e9, slack, n2)) { ++nabove; if (a0 < -slack) { ++bad; printf("MDL bound broken %.6f slack %.1f s=%s\n", a0, slack, s.c_str()); } }
    }
    printf("chains %llu, code lengths %llu (bounded %llu)\n", (unsigned long long)nch, (unsigned long long)nml, (unsigned long long)nabove);
    printf("seed %llu: end extensions %llu (proved %.3f), blocks %llu, bridges %llu (with blocks %llu), mismatches %llu\n", (unsigned long long)seed, (unsigned long long)ne, double(nproved) / ne, (unsigned long long)nb, (unsigned long long)nbr, (unsigned long long)nbr_used, (unsigned long long)bad);
    return bad ? 1 : 0;
}
