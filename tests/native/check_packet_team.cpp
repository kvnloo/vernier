// ASan + UBSan stress harness for vernier::PacketTeam: 0/1/2/4/8/16 threads,
// prime/empty/single-item partitions, repeated create/run/close lifecycles, and
// exception propagation from worker 0 and non-zero workers without dangling refs.
#include <atomic>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "vernier_team.hpp"

int main() {
    using vernier::PacketTeam;

    // 1. Thread counts {0, 1, 2, 4, 8, 16} x partition sizes {0, 1, 2, 7, 17, 1009}
    for (int nt : {0, 1, 2, 4, 8, 16}) {
        PacketTeam team(nt);
        assert(team.size() == size_t(nt > 1 ? nt : 1));
        for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(7), size_t(17), size_t(1009)}) {
            std::vector<uint8_t> seen(n, 0);
            std::vector<uint64_t> sums(team.size(), 0);
            team.ranges(n, [&](size_t tid, size_t lo, size_t hi) {
                assert(tid < team.size());
                uint64_t s = 0;
                for (size_t i = lo; i < hi; ++i) {
                    assert(seen[i] == 0);
                    seen[i] = 1;
                    s += uint64_t(i + 1);
                }
                sums[tid] = s;
            });
            for (size_t i = 0; i < n; ++i) assert(seen[i] == 1);
            uint64_t tot = std::accumulate(sums.begin(), sums.end(), uint64_t(0));
            assert(tot == uint64_t(n) * uint64_t(n + 1) / 2);
        }
        // Repeated create/run/close + safe fallback after close()
        team.close();
        int ran = 0;
        team.run([&](int tid) { assert(tid == 0); ++ran; });
        assert(ran == 1);
    }

    // 2. High-frequency packet barrier stress (500 consecutive epochs on 8 threads)
    {
        PacketTeam team(8);
        std::atomic<uint64_t> acc{0};
        for (int ep = 0; ep < 500; ++ep) {
            team.run([&](int tid) { acc.fetch_add(uint64_t(tid + 1), std::memory_order_relaxed); });
        }
        assert(acc.load() == 500ULL * 36ULL);
    }

    // 3. Exception safety: worker 0 throws, worker >0 throws, and all workers throw
    for (int throw_tid : {0, 3, -1}) {
        PacketTeam team(6);
        std::atomic<int> done{0};
        bool caught = false;
        try {
            team.run([&](int tid) {
                done.fetch_add(1, std::memory_order_relaxed);
                if (throw_tid == -1 || tid == throw_tid) throw std::runtime_error("boom");
            });
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()) == "boom");
            caught = true;
        }
        assert(caught);
        assert(done.load() == 6);
        // Team remains reusable after an exception!
        std::atomic<int> after{0};
        team.run([&](int) { after.fetch_add(1, std::memory_order_relaxed); });
        assert(after.load() == 6);
    }

    std::cout << "check_packet_team PASS\n";
    return 0;
}
