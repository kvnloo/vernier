#include "vernier_core.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <unordered_map>
#include <vector>

using namespace vernier;

static std::vector<uint64_t> scalar_scan6(const std::vector<uint64_t>& bits, uint64_t lo, uint64_t hi, const uint8_t b[6], bool rev) {
    std::vector<uint64_t> out;
    const uint64_t max_bp = bits.size() * 32ULL;
    const uint64_t end = std::min(hi, max_bp);
    if (lo >= end) return out;
    uint16_t pat = 0;
    for (unsigned i = 0; i < 6; ++i) pat |= uint16_t(b[i]) << (2 * i);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(bits.data());
    const size_t size = bits.size() * sizeof(uint64_t);
    auto match_at = [&](uint64_t pos) -> bool {
        if (pos + 6 > max_bp) return false;
        const size_t byte_i = pos / 4;
        if (byte_i >= size) return false;
        uint32_t v = 0;
        std::memcpy(&v, p + byte_i, std::min<size_t>(3, size - byte_i));
        return ((v >> (2 * (pos % 4))) & 4095U) == pat;
    };
    if (!rev) {
        for (uint64_t pos = lo; pos < end; ++pos) if (match_at(pos)) out.push_back(pos);
    } else {
        for (uint64_t pos = end; pos-- > lo;) if (match_at(pos)) out.push_back(pos);
    }
    return out;
}

static void test_word6_boundaries() {
#if VERNIER_HAS_X86_SIMD
    if (!cpu_has_avx2()) {
        std::printf("word6: skipped (no avx2)\n");
        return;
    }
    std::mt19937_64 rng(2026091ULL);
    // Test tiny & odd buffer sizes covering 0..35 bytes (0..5 uint64_t) plus multi-tile buffers!
    const std::vector<size_t> word_counts = {0, 1, 2, 3, 4, 5, 6, 8, 9, 17, 33};
    for (size_t nw : word_counts) {
        std::vector<uint64_t> bits(nw);
        for (auto& w : bits) w = rng();
        const uint64_t max_bp = nw * 32ULL;
        const uint8_t b[6] = {
            uint8_t(rng() & 3), uint8_t(rng() & 3), uint8_t(rng() & 3),
            uint8_t(rng() & 3), uint8_t(rng() & 3), uint8_t(rng() & 3),
        };
        const Word6 w6(b);
        // Hostile bounds: lo == hi, lo > hi, hi > max_bp, lo == max_bp (base == size!), lo > max_bp (base > size!)
        const std::vector<std::pair<uint64_t, uint64_t>> ranges = {
            {0, 0},
            {10, 10},
            {20, 5},
            {0, max_bp},
            {0, max_bp + 128},
            {max_bp, max_bp + 64},
            {max_bp + 40, max_bp + 200},
            {max_bp > 12 ? max_bp - 12 : 0, max_bp + 16},
            {1, max_bp > 3 ? max_bp - 3 : max_bp},
            {3, max_bp > 7 ? max_bp - 1 : max_bp},
        };
        for (auto [lo, hi] : ranges) {
            std::vector<uint64_t> fwd_got, rev_got;
            auto f_fn = [&](uint64_t pos) { fwd_got.push_back(pos); };
            auto r_fn = [&](uint64_t pos) { rev_got.push_back(pos); };
            w6.scan<false>(bits.data(), bits.size(), lo, hi, f_fn);
            w6.scan<true>(bits.data(), bits.size(), lo, hi, r_fn);
            // Only compare strictly valid positions (< max_bp - 5) since scalar_scan6 enforces pos+6 <= max_bp
            auto exp_f = scalar_scan6(bits, lo, std::min(hi, max_bp > 5 ? max_bp - 5 : 0), b, false);
            auto exp_r = scalar_scan6(bits, lo, std::min(hi, max_bp > 5 ? max_bp - 5 : 0), b, true);
            std::vector<uint64_t> got_f_valid, got_r_valid;
            for (uint64_t p : fwd_got) if (p + 6 <= max_bp) got_f_valid.push_back(p);
            for (uint64_t p : rev_got) if (p + 6 <= max_bp) got_r_valid.push_back(p);
            if (got_f_valid != exp_f) {
                std::fprintf(stderr, "Word6 fwd mismatch nw=%zu lo=%llu hi=%llu\n", nw, (unsigned long long)lo, (unsigned long long)hi);
                std::exit(1);
            }
            if (got_r_valid != exp_r) {
                std::fprintf(stderr, "Word6 rev mismatch nw=%zu lo=%llu hi=%llu\n", nw, (unsigned long long)lo, (unsigned long long)hi);
                std::exit(1);
            }
        }
    }
    std::printf("word6: OK\n");
#else
    std::printf("word6: skipped (non-x86)\n");
#endif
}

static std::vector<uint32_t> build_schedule_slots(const std::vector<uint32_t>& tags, int nt, size_t defer_gap) {
    const std::string pfx = (std::filesystem::temp_directory_path() / "vernier_check_rs").string();
    ReadSchedule rs;
    rs.begin(64ULL << 20);
    uint32_t* dst = rs.extend(tags.size());
    assert(dst != nullptr);
    std::memcpy(dst, tags.data(), tags.size() * sizeof(uint32_t));
    rs.build(pfx, nt, defer_gap);
    assert(rs.ready());
    const uint32_t* got = rs.take(tags.size());
    assert(got != nullptr);
    return std::vector<uint32_t>(got, got + tags.size());
}

static void test_read_schedule_short_and_concurrent() {
    std::mt19937 rng(9102026U);
    constexpr size_t N = 40000;
    constexpr size_t DEFER = 2048;
    std::vector<uint32_t> tags(N, 0);
    // Mix 30% short (<20 bp -> tag 0) reads, 40% repeated tags, 30% unique tags
    for (size_t i = 0; i < N; ++i) {
        const uint32_t r = rng() % 100;
        if (r < 30) {
            tags[i] = 0; // <20 bp read sentinel!
        } else if (r < 70) {
            // Burst repeats that finish and start inside the same batch!
            const uint32_t blk = uint32_t(i / 512);
            tags[i] = 100000U + blk * 300U + (rng() % 250U);
        } else {
            tags[i] = 90000000U + uint32_t(i);
        }
    }
    const auto s1 = build_schedule_slots(tags, 1, DEFER);
    const auto s4 = build_schedule_slots(tags, 4, DEFER);
    const auto s8 = build_schedule_slots(tags, 8, DEFER);
    assert(s1 == s4 && s1 == s8);

    // Invariant 1: ZERO short reads (tag == 0) receive a non-zero slot!
    for (size_t i = 0; i < N; ++i) {
        if (tags[i] == 0 && s1[i] != 0) {
            std::fprintf(stderr, "FAIL: short read (tag=0) at i=%zu received non-zero slot %u\n", i, s1[i]);
            std::exit(1);
        }
    }
    // Invariant 2: NO two distinct tags within any DEFER-read window ever share a non-zero slot!
    std::unordered_map<uint32_t, std::pair<uint32_t, size_t>> last_owner; // slot -> (tag, last_idx)
    size_t reused_hits = 0;
    for (size_t i = 0; i < N; ++i) {
        const uint32_t sl = s1[i];
        if (!sl) continue;
        auto it = last_owner.find(sl);
        if (it != last_owner.end()) {
            if (it->second.first != tags[i]) {
                if (i < it->second.second + DEFER) {
                    std::fprintf(stderr, "FAIL: concurrent slot reuse! slot=%u tagA=%u@%zu tagB=%u@%zu (gap=%zu < %zu)\n",
                                 sl, it->second.first, it->second.second, tags[i], i, i - it->second.second, DEFER);
                    std::exit(1);
                }
            } else {
                reused_hits++;
            }
        }
        last_owner[sl] = {tags[i], i};
    }
    assert(reused_hits > 5000);
    std::printf("read_schedule: OK (reused_hits=%zu, zero tag-0 chains, zero concurrent batch collisions)\n", reused_hits);
}

int main() {
    test_word6_boundaries();
    test_read_schedule_short_and_concurrent();
    return 0;
}
