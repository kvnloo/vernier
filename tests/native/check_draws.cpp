// The caller's Poisson, alias and x log x short cuts against the library calls they replace, draw by draw.
#include "vernier_quant.hpp"
#include <chrono>
using namespace vernier;
struct OldAlias { int n; std::vector<double> prob; std::vector<int> alias; inline int sample(uint64_t& state) const { state ^= state >> 12; state ^= state << 25; state ^= state >> 27; uint64_t r = state * 2685821657736338717ULL; int i = (int)((r >> 32) % (uint64_t)n); double u = (double)(r & 0xFFFFFFFFULL) * (1.0 / 4294967296.0); return (u < prob[i]) ? i : alias[i]; } };
int main() {
    std::mt19937_64 g(7); uint64_t bad = 0, nd = 0;
    double t_old = 0, t_new = 0;
    for (int rep = 0; rep < 60; ++rep) {
        const size_t G = 20000; std::vector<double> p(G); double s = 0; for (auto& x : p) { x = std::exp(-14.0 * std::generate_canonical<double, 53>(g)); s += x; } for (auto& x : p) x /= s; std::sort(p.begin(), p.end(), std::greater<double>());
        const double mult = std::exp(1.0 + 13.0 * std::generate_canonical<double, 53>(g)); CompPoissonList L; L.set(p, mult);
        const uint64_t seed = g(); std::mt19937_64 a(seed), b(seed); std::vector<int> va(G), vb(G);
        auto c0 = std::chrono::steady_clock::now();
        for (int z = 0; z < 4; ++z) for (size_t i = 0; i < G; ++i) va[i] = std::poisson_distribution<int>(mult * p[i])(a);
        auto c1 = std::chrono::steady_clock::now();
        for (int z = 0; z < 4; ++z) L.draw(b, [&](size_t i, int c) { vb[i] = c; });
        auto c2 = std::chrono::steady_clock::now(); t_old += std::chrono::duration<double>(c1 - c0).count(); t_new += std::chrono::duration<double>(c2 - c1).count();
        nd += G; for (size_t i = 0; i < G; ++i) bad += va[i] != vb[i]; if (a() != b()) { ++bad; }
        CompAliasTable T; T.build(p); OldAlias O{T.n, T.prob, T.alias}; uint64_t s1 = seed | 1, s2 = seed | 1; for (int z = 0; z < 200000; ++z) bad += T.sample(s1) != O.sample(s2);
    }
    CompXlogxTable X; for (int64_t i = 0; i < 20000; ++i) bad += X(i) != comp_xlogx(double(i));
    printf("poisson lists %llu genes, mismatches %llu; old %.3f s new %.3f s\n", (unsigned long long)nd, (unsigned long long)bad, t_old, t_new);
    return bad != 0;
}
