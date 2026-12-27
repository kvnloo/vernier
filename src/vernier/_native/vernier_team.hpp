#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vernier {

// A mapping call reuses its workers from the first pilot packet through the
// last aligned read. Between packets wait for work, not for a spin budget:
// at those barriers the threads doing decompression must be able to run.
// One producer, no concurrent run() calls on the same team. The caller
// participates as worker zero and owns every captured object until return.
class PacketTeam {
    std::mutex lock;
    std::condition_variable available, finished;
    std::vector<std::thread> workers;
    size_t epoch = 0, active = 0;
    bool stopping = false;
    std::function<void(int)> packet;
    std::exception_ptr error;

    void execute(int i) noexcept {
        try { packet(i); }
        catch (...) {
            std::lock_guard guard(lock);
            if (!error) error = std::current_exception();
        }
    }
    void serve(int i) {
        size_t seen = 0;
        std::unique_lock guard(lock);
        for (;;) {
            available.wait(guard, [&] { return stopping || seen != epoch; });
            if (stopping) return;
            seen = epoch;
            guard.unlock();
            execute(i);
            guard.lock();
            if (!--active) finished.notify_one();
        }
    }
public:
    explicit PacketTeam(int n) {
        try {
            for (int i = 1; i < n; ++i) workers.emplace_back([this, i] { serve(i); });
        } catch (...) { close(); throw; }
    }
    PacketTeam(const PacketTeam&) = delete;
    ~PacketTeam() { close(); }
    void close() {
        { std::lock_guard guard(lock); stopping = true; }
        available.notify_all();
        for (auto& t : workers) t.join();
        workers.clear();
    }
    size_t size() const { return workers.size() + 1; }
    template<class F>
    void run(F task) {
        if (workers.empty()) { task(0); return; }
        {
            std::lock_guard guard(lock);
            error = nullptr;
            packet = std::ref(task);
            active = workers.size();
            ++epoch;
        }
        available.notify_all();
        execute(0);
        std::unique_lock guard(lock);
        finished.wait(guard, [&] { return active == 0; });
        packet = {};
        if (error) std::rethrow_exception(error);
    }
    // Contiguous static partitions, giving the first groups the extra items.
    template<class F>
    void ranges(size_t n, F task) {
        const size_t q = n / size(), r = n % size();
        run([&](size_t i) {
            const size_t start = i * q + std::min(i, r);
            task(i, start, start + q + (i < r));
        });
    }
};

} // namespace vernier
