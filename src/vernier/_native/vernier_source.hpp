// vernier_source.hpp — did this read come from this genome?
//
// The alignment score answers "is this similarity chance?". Conserved genes of another species are not chance: they align
// end to end, only with more differences than sequencing makes. So each aligned read is weighed between three accounts of
// its differences, beyond those its base qualities already explain:
//   as the reference   the sampled individual hardly differs here: rates from an exponential law of mean ORDINARY
//   an allele          the individual's own version of the gene, which differs at a rate of its own: an exponential law whose
//                      mean is itself unknown, 1/mean following an exponential law of mean 1/ORDINARY. The rates then fall
//                      off as ORDINARY / (ORDINARY + rate)^2: most alleles are close, some (HLA, distant strains) are not
//   something else     every rate from 0 to 3/4 (unrelated bases) equally likely
// each averaged over the rate. Who carries what then tells them apart. An individual has two copies of a gene, so an allele
// is on none, half or all of that gene's reads; foreign reads are a share of a cell, or of a sample, and are few in every
// gene. The three genotypes are equally likely beforehand, and so is every foreign share, in a gene as in a cell. No cutoff on
// mismatches or length.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

namespace vernier {

class SourceTest {
public:
    static constexpr double ORDINARY = 0.001;                // two people differ at about 1 base in 1,000

    // `excess`: how many times more often than their qualities say the bases of this library are misread (1 or more).
    explicit SourceTest(double excess = 1.0) : excess_(std::max(1.0, excess)) { build(); }
    static const SourceTest& get() { static const SourceTest t; return t; }
    double excess() const { return excess_; }

    // Qualities can promise too much. Misreadings grow rarer as the quality rises; differences of the molecule itself, from an
    // allele to another species, do not. So the differences at each quality are taken as a multiple of the stated error rate
    // plus a constant, both the most likely ones, and only the multiple is held against the qualities.
    static double learn_excess(const std::array<double, 94>& bases, const std::array<double, 94>& differ) {
        std::array<double, 94> stated{};
        double n = 0.0, x = 0.0, e = 0.0;
        for (size_t q = 0; q < stated.size(); ++q) { stated[q] = std::min(0.75, std::pow(10.0, -double(q) / 10.0)); n += bases[q]; x += differ[q]; e += bases[q] * stated[q]; }
        if (x <= 0.0 || e <= 0.0) return 1.0;
        double times = 0.5 * x / e, constant = 0.5 * x / n;
        for (int round = 0; round < 100000; ++round) {
            double misread = 0.0;
            for (size_t q = 0; q < stated.size(); ++q) if (differ[q] > 0.0) misread += differ[q] * times * stated[q] / (times * stated[q] + constant);
            const double next = misread / e, step = std::abs(next - times);
            times = next; constant = std::max(1e-300, (x - misread) / n);
            if (step <= 1e-7 * times) break;
        }
        return std::max(1.0, times);
    }

    // Evidence of one read in quarter bits, each account against "something else". NONE: the question was not asked.
    struct Evidence {
        int8_t ordinary = INT8_MAX, allele = INT8_MAX;
        bool asked() const { return ordinary != INT8_MAX; }
        uint16_t bits() const { return uint16_t(uint8_t(ordinary)) | uint16_t(uint16_t(uint8_t(allele)) << 8); }
        static Evidence from(uint16_t v) { Evidence e; e.ordinary = int8_t(v & 0xFFU); e.allele = int8_t(v >> 8); return e; }
    };

    // same[q] and diff[q] count the compared bases of quality q that match or differ.
    Evidence weigh(const std::array<uint32_t, 94>& same, const std::array<uint32_t, 94>& diff) const {
        std::array<double, J> ll{};
        for (size_t q = 0; q < same.size(); ++q) if (same[q] | diff[q]) for (size_t j = 0; j < J; ++j) ll[j] += same[q] * match_[q][j] + diff[q] * miss_[q][j];
        return odds(ll);
    }
    // A read without any difference, whatever its qualities.
    Evidence unvaried(uint32_t n) const { return unvaried_[std::min<uint32_t>(n, LONG - 1)]; }

    // How likely each gene's reads are to carry an allele, learned from the whole library. A sample's foreign part expresses
    // other genes than the sample itself, so foreign reads can be any share of a gene: that share is learned gene by gene,
    // together with how many copies of the allele there are, and only what it leaves unexplained speaks for an allele.
    struct Seen { uint32_t gene; uint16_t evidence; double reads; };       // sorted by gene
    static std::vector<float> learn_alleles(const std::vector<Seen>& seen, size_t n_genes) {
        std::vector<float> allele(n_genes, 0.5f);
        for (size_t i = 0, j = 0; i < seen.size(); i = j) {
            double reads = 0.0, share = 0.5;
            for (j = i; j < seen.size() && seen[j].gene == seen[i].gene; ++j) reads += seen[j].reads;
            for (int round = 0; round < 1000; ++round) {
                std::array<double, 3> ll{}, other{1.0, 1.0, 1.0};           // no copy, one, two
                for (size_t k = i; k < j; ++k) {
                    const auto [z, a] = lift(seen[k].evidence);
                    for (size_t g = 0; g < 3; ++g) {
                        const double p = (1.0 - share) * ((1.0 - 0.5 * double(g)) * z + 0.5 * double(g) * a) + share;
                        ll[g] += seen[k].reads * std::log(p);
                        other[g] += seen[k].reads * share / p;
                    }
                }
                const double top = std::max({ll[0], ll[1], ll[2]});
                double sum = 0.0, next = 0.0, copies = 0.0;
                for (size_t g = 0; g < 3; ++g) { const double p = std::exp(ll[g] - top); sum += p; next += p * other[g] / (reads + 2.0); copies += p * double(g); }
                allele[seen[i].gene] = float(0.5 * copies / sum);
                const double step = std::abs(next / sum - share);
                share = next / sum;
                if (step < 1e-6) break;
            }
        }
        return allele;
    }

    // One read, seen alone: the odds that it is the sample's own vs foreign.
    static double own_odds(uint16_t v, double allele) { const auto [z, a] = lift(v); return (1.0 - allele) * z + allele * a; }

    // Per-cell leave-top-2-loci-out test for private somatic hypermutation / allelic divergence (e.g., B-cell IgV heavy+light).
    // If all OTHER single-gene loci in the cell (>= 4 own genes, >= 8 own reads) plus any multi-gene reads remain own-species,
    // 1-2 concentrated single-gene unlike loci receive a smooth posterior weight w = (1 - rest_share) / (1 - rest_share + 4 * rest_share).
    static std::vector<double> cell_private_loci(
        const std::vector<std::pair<uint16_t, float>>& reads,
        const std::vector<uint32_t>& genes
    ) {
        std::map<uint32_t, std::pair<uint32_t, uint32_t>> by_gene;  // single gene id -> {own_cnt, unlike_cnt}
        for (size_t i = 0; i < reads.size(); ++i) {
            if (genes[i] == UINT32_MAX || !Evidence::from(reads[i].first).asked()) continue;
            auto& p = by_gene[genes[i]];
            if (own_odds(reads[i].first, reads[i].second) < 1.0) p.second++;
            else p.first++;
        }
        // Top 2 unlike genes (deterministic tie-break by smaller gene id)
        uint32_t top1 = UINT32_MAX, top2 = UINT32_MAX, u1 = 0, u2 = 0;
        for (const auto& [g, oc] : by_gene) {
            if (oc.second > u1) { top2 = top1; u2 = u1; top1 = g; u1 = oc.second; }
            else if (oc.second > u2) { top2 = g; u2 = oc.second; }
        }
        if (u1 < 2) return {};
        uint32_t rest_own = 0, n_own_genes = 0;
        for (const auto& [g, oc] : by_gene) {
            if (g == top1 || (u2 >= 2 && g == top2)) continue;
            if (oc.first > 0) { rest_own += oc.first; n_own_genes++; }
        }
        if (n_own_genes < 4 || rest_own < 8) return {};
        std::vector<std::pair<uint16_t, float>> rest_reads;
        rest_reads.reserve(reads.size());
        for (size_t i = 0; i < reads.size(); ++i) {
            if (genes[i] == top1 || (u2 >= 2 && genes[i] == top2)) continue;
            rest_reads.push_back(reads[i]);
        }
        const double rest_share = foreign_share(rest_reads);
        // Smooth continuous posterior weight (zero discontinuous cutoff): near 1 when rest of cell is own-species,
        // decays smoothly toward 0 as rest_share rises (e.g. ~0.96 at 0.01, ~0.20 at 0.50 doublet, ~0.002 at 0.99 wrong-species).
        const double w = (1.0 - rest_share) / (1.0 - rest_share + 4.0 * rest_share);
        if (w <= 1e-4) return {};
        std::vector<double> apart(reads.size(), 0.0);
        for (size_t i = 0; i < reads.size(); ++i) {
            if ((genes[i] == top1 || (u2 >= 2 && genes[i] == top2)) &&
                Evidence::from(reads[i].first).asked() &&
                own_odds(reads[i].first, reads[i].second) < 1.0) {
                apart[i] = w;
            }
        }
        return apart;
    }

    // The share of foreign reads in one cell (or one sample), given each read's evidence and its gene's allele share.
    static double foreign_share(const std::vector<std::pair<uint16_t, float>>& reads, const std::vector<double>& apart = {}) {
        std::map<std::pair<uint16_t, float>, double> count;
        double total = 2.0, share = 0.5;
        for (size_t i = 0; i < reads.size(); ++i) if (Evidence::from(reads[i].first).asked()) {
            const double n = apart.empty() ? 1.0 : 1.0 - apart[i];
            count[reads[i]] += n;
            total += n;
        }
        for (int round = 0; round < 1000 && !count.empty(); ++round) {
            double other = 1.0;
            for (const auto& [r, c] : count) other += c * foreign(r.first, r.second, share);
            const double next = other / total, step = std::abs(next - share);
            share = next;
            if (step < 1e-6) break;
        }
        return share;
    }
    static bool kept(uint16_t evidence, float allele, double share, double apart = 0.0) { return !Evidence::from(evidence).asked() || (1.0 - apart) * foreign(evidence, allele, share) <= 0.5; }

    // Error rate (as a quality) of reads whose qualities say nothing. Read by read, a sample that is foreign throughout looks
    // like a poor instrument. Place by place it does not: errors fall anywhere, but a difference between two genomes is seen
    // again by the next read there. So each place holds one base, the reference's, or a second one as well in any proportion;
    // what is left over is error. How many places hold a second base follows the law of rates above, so that differences which
    // no second read confirms count as errors.
    using Pileup = std::map<std::array<uint32_t, 3>, double>;               // reads as the reference, with the commonest other base, with the rest -> places
    static int learn_error(const Pileup& places) {
        double best = -1e300; int best_q = 30;
        for (int q = 45; q >= 5 && !places.empty(); --q) {
            const double error = std::pow(10.0, -q / 10.0), wrong = std::log(error / 3.0), right = std::log1p(-error);
            std::vector<std::pair<double, double>> lik;                     // second base present, relative to absent; places
            double fit = 0.0, total = 2.0, share = 0.5;
            for (const auto& [c, n] : places) {
                const double ref = c[0], k = c[1], none = ref * right + k * wrong;
                const double two = std::lgamma(k + 1.0) + std::lgamma(ref + 1.0) - std::lgamma(ref + k + 2.0) + (ref + k) * right - (k > 0.0 ? std::log(3.0) : 0.0);
                fit += n * (none + c[2] * wrong);
                lik.push_back({std::exp(std::min(700.0, two - none)), n});
                total += n;
            }
            for (int round = 0; round < 1000; ++round) {
                double other = 1.0;
                for (const auto& [r, n] : lik) other += n * share * r / (1.0 - share + share * r);
                const double next = other / total, step = std::abs(next - share);
                share = next;
                if (step < 1e-7) break;
            }
            for (const auto& [r, n] : lik) fit += n * std::log(1.0 - share + share * r);
            fit += std::log(ORDINARY) - 2.0 * std::log(ORDINARY + share);
            if (fit > best) { best = fit; best_q = q; }
        }
        return best_q;
    }

private:
    static constexpr size_t J = 96;                          // rates averaged over
    static constexpr uint32_t LONG = 512;                    // compared bases beyond which a perfect read says no more
    std::array<std::array<double, J>, 94> match_{}, miss_{};
    std::array<double, J> ordinary_{}, here_{}, any_{};
    std::vector<Evidence> unvaried_;
    double excess_ = 1.0;

    static std::pair<double, double> lift(uint16_t v) {
        static const std::array<double, 256> power = [] { std::array<double, 256> t{}; for (int i = 0; i < 256; ++i) t[size_t(i)] = std::exp2(double(int8_t(uint8_t(i))) / 4.0); return t; }();
        return {power[v & 0xFFU], power[v >> 8]};
    }
    static double foreign(uint16_t v, double allele, double share) {
        return share / (share + (1.0 - share) * own_odds(v, allele));
    }
    void build() {
        const double top = 0.75, low = 1e-4, step = std::pow(top / low, 1.0 / double(J - 1));
        const auto law = [top](double a, double b, double mean) { return (std::exp(-a / mean) - std::exp(-b / mean)) / (1.0 - std::exp(-top / mean)); };
        const auto open_law = [top](double a, double b, double m) { return (m / (m + a) - m / (m + b)) / (1.0 - m / (m + top)); };
        double a = 0.0;
        for (size_t j = 0; j < J; ++j) {
            const double b = (j + 1 == J) ? top : low * std::pow(step, double(j)), mid = 0.5 * (a + b);
            ordinary_[j] = law(a, b, ORDINARY); here_[j] = open_law(a, b, ORDINARY); any_[j] = (b - a) / top;
            for (size_t q = 0; q < match_.size(); ++q) {
                const double p = std::min(top, excess_ * std::pow(10.0, -double(q) / 10.0) + mid);
                match_[q][j] = std::log2(1.0 - p); miss_[q][j] = std::log2(p / 3.0);
            }
            a = b;
        }
        for (uint32_t n = 0; n < LONG; ++n) {
            std::array<double, J> ll{};
            for (size_t j = 0; j < J; ++j) ll[j] = n * match_[93][j];
            unvaried_.push_back(odds(ll));
        }
    }
    Evidence odds(const std::array<double, J>& ll) const {
        double top = ll[0], z = 0.0, h = 0.0, o = 0.0;
        for (double v : ll) top = std::max(top, v);
        for (size_t j = 0; j < J; ++j) { const double w = std::exp2(ll[j] - top); z += ordinary_[j] * w; h += here_[j] * w; o += any_[j] * w; }
        const auto quarter = [o](double p) { return int8_t(std::lround(std::clamp(4.0 * (std::log2(std::max(p, 1e-300)) - std::log2(o)), -127.0, 126.0))); };
        Evidence e; e.ordinary = quarter(z); e.allele = quarter(h);
        return e;
    }
};

} // namespace vernier
