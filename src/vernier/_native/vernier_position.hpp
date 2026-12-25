// vernier_position.hpp — where along a transcript do this library's reads fall?
//
// A read that fits two genes says more about the one that would put a read there more often. Three-prime libraries read
// close to a transcript's end, five-prime ones close to its start, full-length ones anywhere; reads of unspliced molecules
// fall anywhere along the gene. Which of these holds, and how steeply, is learned from the library's own reads of one gene.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vernier {

class PositionModel {
public:
    struct Place { uint64_t before, after, length; bool retained; };   // transcript bases on either side of the read; its own bases included in length
    enum Kind : int { FROM_END = 0, FROM_START = 1, ANYWHERE = 2 };

    bool ready() const { return ready_; }
    Kind kind() const { return kind_; }
    double unspliced_share() const { return unspliced_; }

    // Probability, per base, that a molecule of this transcript is read at this place.
    double density(const Place& p) const {
        const double n = double(std::max<uint64_t>(1, p.length));
        if (p.retained) return unspliced_ / n;
        if (kind_ == ANYWHERE) return (1.0 - unspliced_) / n;
        const size_t d = std::min<uint64_t>(kind_ == FROM_END ? p.after : p.before, LAST), l = std::min<uint64_t>(p.length, LAST);
        return (1.0 - unspliced_) * f_[d] / sum_[std::max(d, l)];
    }

    void learn(const std::vector<Place>& seen) {
        ready_ = false;
        std::vector<Place> mature;
        for (const auto& p : seen) if (!p.retained) mature.push_back(p);
        unspliced_ = (1.0 + double(seen.size() - mature.size())) / (2.0 + double(seen.size()));
        std::vector<double> f[2], sum[2];
        double fit[3] = {0.0, 0.0, 0.0};
        for (const auto& p : mature) fit[ANYWHERE] -= std::log2(double(std::max<uint64_t>(1, p.length)));
        for (int k = 0; k < 2; ++k) {
            // Mass per doubling of the distance, one read's worth added to each; the density runs straight between their middles.
            std::array<double, OCTAVES> mass{};
            mass.fill(1.0);
            double total = double(OCTAVES);
            for (const auto& p : mature) { mass[octave(k == FROM_END ? p.after : p.before)] += 1.0; total += 1.0; }
            f[k].resize(LAST + 1); sum[k].resize(LAST + 1);
            std::array<double, OCTAVES> level{};
            for (int o = 0; o < OCTAVES; ++o) level[size_t(o)] = std::log2(mass[size_t(o)] / total) - double(o);
            double run = 0.0;
            for (size_t d = 0; d <= LAST; ++d) {
                const double at = std::clamp(std::log2(double(d) + 1.0) - 0.5, 0.0, double(OCTAVES - 1));
                const int o = std::min(int(at), OCTAVES - 2);
                f[k][d] = std::exp2(level[size_t(o)] + (at - o) * (level[size_t(o) + 1] - level[size_t(o)]));
                sum[k][d] = run += f[k][d];
            }
            for (const auto& p : mature) {
                const size_t d = std::min<uint64_t>(k == FROM_END ? p.after : p.before, LAST), l = std::min<uint64_t>(p.length, LAST);
                fit[k] += std::log2(f[k][d] / sum[k][std::max(d, l)]);
            }
        }
        kind_ = Kind(std::max_element(fit, fit + 3) - fit);
        if (kind_ != ANYWHERE) { f_ = std::move(f[kind_]); sum_ = std::move(sum[kind_]); }
        ready_ = true;
    }

private:
    static constexpr int OCTAVES = 16;
    static constexpr size_t LAST = (size_t(1) << OCTAVES) - 2;
    static size_t octave(uint64_t d) { return std::min<size_t>(OCTAVES - 1, size_t(std::log2(double(d) + 1.0))); }
    bool ready_ = false;
    Kind kind_ = ANYWHERE;
    double unspliced_ = 0.5;
    std::vector<double> f_, sum_;
};

} // namespace vernier
