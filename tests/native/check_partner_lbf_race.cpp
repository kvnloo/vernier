// Multi-thread ASan+UBSan stress harness for partner-merged LBF raw-shard scans
// (vernier_quant.hpp children[*ci].mols & parent_mols[*pi]) across nt=1, 4, 8.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "vernier_quant.hpp"

using namespace vernier;

static LinkedLayout make_partner_layout(const std::vector<std::string>& w0, const std::vector<std::string>& w1) {
    LinkedLayout lk;
    lk.parts.resize(2);
    lk.parts[0].a = 0; lk.parts[0].b = 8;
    for (const auto& s : w0) lk.parts[0].wells.push_back({s, 100.0, -1});
    lk.parts[1].a = 8; lk.parts[1].b = 16;
    for (const auto& s : w1) lk.parts[1].wells.push_back({s, 100.0, -1});
    // Map multiple partner wells in part 1 onto well 0 so twin barcodes land in DIFFERENT raw shards!
    lk.parts[1].wells[6].same_as = 0;
    lk.parts[1].wells[7].same_as = 0;
    lk.parts[1].wells[8].same_as = 0;
    lk.err = 0.01; lk.indel = 0.01;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) lk.sub[a][b] = (a == b) ? 0.97 : 0.01;
    lk.build_table(lk.parts[0]);
    lk.build_table(lk.parts[1]);
    return lk;
}

static std::string make_umi(int i) {
    static const char B[4] = {'A', 'C', 'G', 'T'};
    std::string u(10, 'A');
    for (int k = 0; k < 10; ++k) u[size_t(k)] = B[(i >> (2 * k)) & 3];
    return u;
}

static std::map<std::string, double> run_case(int nt) {
    const std::vector<std::string> w0 = {
        "AAAAAAAA", "AAAAAAAC", "AAAAAAAG", "AAAAAAAT",
        "CCCCAAAA", "CCCCAAAC", "GGGGAAAA", "TTTTAAAA", "ACACAAAA"
    };
    const std::vector<std::string> w1 = {
        "CCCCCCCC", "CCCCCCCA", "AAAACCCC", "GGGGCCCC",
        "TTTTCCCC", "ACACCCCC", "GTGTCCCC", "AGAGCCCC", "TTTTTTTT"
    };
    LinkedLayout lk = make_partner_layout(w0, w1);
    MolAccumulator acc;
    std::vector<uint32_t> t0 = {0};

    // Case A (stresses L1286 parent_mols): parent split across 4 distinct partner wells (different raw shards!)
    // while edit-1 children share its molecules.
    for (int i = 0; i < 400; ++i) {
        std::vector<uint32_t> g = {uint32_t(i % 150)};
        const int w1_idx = (i % 4 == 0) ? 0 : (5 + (i % 4)); // 0, 6, 7, 8 -> all map to w1[0]
        acc.add(w0[0] + w1[size_t(w1_idx)], make_umi(i), g, t0, 0, 1.0f, nullptr, nullptr, 0);
    }
    // Case B (stresses L1261 children.mols): edit-1 children ALSO split across 4 partner wells (different shards!)
    for (int ci = 1; ci <= 3; ++ci) {
        for (int i = 0; i < 12; ++i) {
            std::vector<uint32_t> g = {uint32_t((i * 3) % 150)};
            const int w1_idx = (i % 4 == 0) ? 0 : (5 + (i % 4));
            acc.add(w0[size_t(ci)] + w1[size_t(w1_idx)], make_umi(i * 3), g, t0, 0, 1.0f, nullptr, nullptr, 0);
        }
    }
    // Second parent+child family for extra cross-shard contention
    for (int i = 0; i < 300; ++i) {
        std::vector<uint32_t> g = {uint32_t(200 + (i % 150))};
        const int w1_idx = (i % 4 == 0) ? 0 : (5 + (i % 4));
        acc.add(w0[4] + w1[size_t(w1_idx)], make_umi(1000 + i), g, t0, 0, 1.0f, nullptr, nullptr, 0);
    }
    for (int i = 0; i < 12; ++i) {
        std::vector<uint32_t> g = {uint32_t(200 + ((i * 5) % 150))};
        const int w1_idx = (i % 4 == 0) ? 0 : (5 + (i % 4));
        acc.add(w0[5] + w1[size_t(w1_idx)], make_umi(1000 + i * 5), g, t0, 0, 1.0f, nullptr, nullptr, 0);
    }

    QuantResult qr = run_native_quantification(acc, 400, 400, true, nullptr, false, nt, false, {}, &lk);
    std::map<std::string, double> out;
    for (size_t i = 0; i < qr.obs_names.size(); ++i) out[qr.obs_names[i]] = double(qr.obs_umis[i]);
    return out;
}

int main() {
    const auto ref = run_case(1);
    assert(ref.at("AAAAAAAACCCCCCCC") >= 390.0);
    assert(ref.count("AAAAAAACCCCCCCCC") == 0);
    assert(ref.at("CCCCAAAACCCCCCCC") >= 290.0);
    assert(ref.count("CCCCAAACCCCCCCCC") == 0);
    for (int rep = 0; rep < 10; ++rep) {
        for (int nt : {4, 8}) {
            const auto got = run_case(nt);
            if (got != ref) {
                std::cerr << "FAIL parity mismatch rep=" << rep << " nt=" << nt << "\n";
                return 1;
            }
        }
    }
    std::cout << "check_partner_lbf_race PASS (10x nt=4,8 == nt=1 exact)\n";
    return 0;
}
