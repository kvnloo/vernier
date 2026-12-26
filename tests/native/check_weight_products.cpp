// The rounded likelihood for two genes must not depend on the order,
// whether the records spilled to disk, or how many workers read them.
#include <array>
#include <iostream>
#include "vernier_quant.hpp"

using namespace vernier;

static std::vector<float> quantify(const std::array<int, 3>& order, int extra, int nt, bool spill, bool collapsed) {
    MolAccumulator acc;
    if (spill) acc.spill_threshold = 1;
    const std::vector<uint32_t> genes{0, 1, 2};
    const auto add = [&](const std::vector<uint8_t>& w) {
        acc.add("ACGTACGT", "AACCTTGG", genes, {}, 0, 0., nullptr, &w);
    };
    if (collapsed) {
        // 255 * (3/4) * (102/255) * (35/255) is exactly 10.5, so becomes 11.
        add({255, 11, 1});
    } else {
        const std::vector<uint8_t> rows[] = {{4, 3, 255}, {255, 102, 1}, {255, 35, 1}};
        for (int i : order) add(rows[i]);
        // Common factors leave the ratio unchanged even beyond machine precision.
        for (int i = 0; i < extra; ++i) add({255, 255, 1});
    }
    acc.add("ACGTACGT", "ACACACAC", {0}, {}, 0, 0.);
    acc.add("ACGTACGT", "CACACACA", {1}, {}, 0, 0.);
    acc.add("ACGTACGT", "TGTGTGTG", {2}, {}, 0, 0.);
    auto result = run_native_quantification(acc, 3, 0, false, nullptr, false, nt);
    if (result.used_disk_spill != spill) throw std::runtime_error("Wrong fixture storage path");
    return result.X_tot.data;
}

int main() {
    std::array<int, 3> order{0, 1, 2};
    auto expected = quantify(order, 0, 1, false, true);
    if (expected.size() != 3) return 1;
    do {
        for (int extra : {0, 8, 32, 4096}) for (int nt : {1, 4}) for (bool spill : {false, true}) {
            if (quantify(order, extra, nt, spill, false) != expected) {
                std::cerr << "Half-step changed with order " << order[0] << order[1] << order[2]
                          << ", extra=" << extra << ", threads=" << nt << ", spill=" << spill << '\n';
                return 2;
            }
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return 0;
}
