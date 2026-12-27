// ASan + UBSan stress harness for vernier_linked.hpp: MDL K=1..2 mixture profile-HMM, high-indel
// transition safety, dump/parse V2 round-trip, and full Viterbi decoding under Address/UB sanitizers.
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include "vernier_linked.hpp"

using namespace vernier;

int main() {
    std::mt19937 rng(9401);
    auto rseq = [&](int n) { std::string s(n, 'A'); for (char& c : s) c = "ACGT"[rng() & 3]; return s; };
    const std::string L1a = "GTGGCCGATGTTTCGCATCGGCGTACGACT";
    const std::string L1b = "ACGTACGTTAGCTAACGTTCGATCGTACGA";
    const std::string L2 = "ATCCACGTGCTTGAGACTGTGG";
    std::vector<std::string> w1(48), w2(48), w3(48);
    for (int i = 0; i < 48; ++i) { w1[i] = rseq(8); w2[i] = rseq(8); w3[i] = rseq(8); }
    std::vector<std::string> reads;
    reads.reserve(4000);
    for (int i = 0; i < 4000; ++i) {
        std::string r = rseq(10) + w1[i % 48] + ((i & 1) ? L1a : L1b) + w2[(i / 3) % 48] + L2 + w3[(i / 7) % 48];
        if (i % 17 == 0) r.erase(r.begin() + 25);
        if (i % 23 == 0) r.insert(r.begin() + 50, 'G');
        reads.push_back(std::move(r));
    }
    LinkedLayout ll;
    std::string why;
    bool ok = ll.fit(reads, 2, &why);
    assert(ok && ll.versions.size() == 2 && ll.parts.size() == 3);
    for (const auto& tm : ll.versions) {
        assert(std::isfinite(tm.weight) && std::isfinite(tm.best_sum));
        for (float v : tm.start) assert(std::isfinite(v));
        for (const auto& row : tm.lod) for (float v : row) assert(std::isfinite(v));
    }
    for (float v : ll.keep) assert(std::isfinite(v));
    for (float v : ll.lose) assert(std::isfinite(v));
    std::string dumped = ll.dump();
    LinkedLayout ll2;
    assert(ll2.parse(dumped) && ll2.versions.size() == 2 && ll2.parts.size() == 3);
    int n_ok = 0;
    LinkedLayout::Work wk;
    std::vector<uint8_t> buf;
    int well[8] = {}, u0 = 0, u1 = 0;
    for (const auto& r : reads) if (ll2.decode(r.data(), int(r.size()), wk, buf, well, u0, u1)) ++n_ok;
    assert(n_ok > 3800);
    std::cout << "check_linked_asan: OK (K=" << ll.versions.size() << ", decoded=" << n_ok << "/4000)" << std::endl;
    return 0;
}
