#pragma once
// The calibration pass over a seekable library can also tell us which lists of
// reference positions to bring into memory. A mark is only a caching hint. All
// keys, including a shuffled read's seeds, still see the complete index.
#include "vernier_team.hpp"
#include <array>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <atomic>
#include <bit>
#include <cerrno>
#include <fcntl.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <exception>
#include <stdexcept>
#include <deque>
#include <vector>
#include <unistd.h>

namespace vernier {

// The same transfer size as the writer's integrity pass. All reads are from the
// open index, never from a pathname that could have been replaced since load.
inline constexpr size_t INDEX_BUFFER_BYTES = 1U << 22;
inline bool index_read(int fd, size_t at, void* dst, size_t n) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    while (n) {
        const ssize_t got = ::pread(fd, p, n, static_cast<off_t>(at));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        n -= size_t(got); at += size_t(got); p += got;
    }
    return true;
}

// A list can refer directly to either on-disk coordinate type or to a
// compact array in RAM. Read only the requested bytes, even at the end of
// a page. In particular, no alignment or padding of a list is required.
struct PostingList {
    const uint8_t* ptr = nullptr;
    uint32_t count = 0, stride = 0;
    static uint64_t read(const uint8_t* p, uint32_t bytes) {
        if (bytes == sizeof(uint32_t)) {
            uint32_t v;
            std::memcpy(&v, p, sizeof(v));
            return v;
        }
        uint64_t v = 0;
        if (bytes == sizeof(v)) std::memcpy(&v, p, sizeof(v));
        else std::memcpy(&v, p, bytes);
        return v;
    }
    uint64_t operator[](size_t i) const { return read(ptr + i * stride, stride); }
};

// Keep native 32-bit words, but for a wide genome do not store all eight
// bytes of an address when fewer are sufficient. An index whose coordinates
// already fit uses the original representation and needs no conversion.
class Coordinates {
    std::unique_ptr<uint8_t[]> mem;
    uint32_t stride = 0;
public:
    void allocate(size_t n, uint32_t bytes) {
        if (n > SIZE_MAX / bytes) throw std::length_error("Position array too large");
        mem.reset(new uint8_t[n * bytes]);
        stride = bytes;
    }
    static uint32_t width(uint64_t length, uint32_t disk) {
        if (std::endian::native != std::endian::little || disk == sizeof(uint32_t)) return disk;
        return std::max<uint32_t>(sizeof(uint32_t), (std::bit_width(length - 1) + 7) / 8);
    }
    // Each writer has its own range of positions.
    void put(size_t first, const uint8_t* src, size_t n, uint32_t disk) {
        uint8_t* p = mem.get() + first * stride;
        if (disk == stride) {
            std::memcpy(p, src, n * disk);
            return;
        }
        for (size_t j = 0; j < n; ++j) {
            const uint64_t v = PostingList::read(src + j * disk, disk);
            if (v >> (stride * 8)) throw std::runtime_error("Position exceeds reference width");
            std::memcpy(p + stride * j, &v, stride);
        }
    }
    bool allocated() const { return bool(mem); }
    PostingList list(size_t i, uint32_t n) const { return {mem.get() + i * stride, n, stride}; }
    uint64_t operator[](size_t i) const { return list(i, 1)[0]; }
};

// The aligner borrows the lists until it finishes this read. New lists may
// arrive in the meantime, so growing this pool must not move their data.
struct ColdLists {
    std::vector<std::vector<uint8_t>> lists;
    size_t used = 0;
    uint8_t* next(size_t bytes) {
        if (used == lists.size()) lists.emplace_back();
        auto& v = lists[used++];
        v.resize(bytes);
        return v.data();
    }
};

// Schedule the existing read cache from the calibration pass. A slot is
// needed only between the first and last observation of a sequence. Coloring
// these intervals in start order is optimal: opening a new slot when no slot
// is free proves that many intervals intersect. Hashes are hints for slot
// assignment only. A hit still requires the read cache's full, strand-aware
// key and its original quality and output eligibility checks.
class ReadSchedule {
    static constexpr unsigned half = std::numeric_limits<uint32_t>::digits / 2;
    static constexpr size_t radix = size_t(1) << half;
    std::vector<uint32_t> key, active;
    size_t bound = 0, length = 0, cursor = 0, colors = 0;
    int fd = -1;
public:
    ReadSchedule() = default;
    ReadSchedule(const ReadSchedule&) = delete;
    ~ReadSchedule() { if (fd >= 0) ::close(fd); }
    void reset() { if (fd >= 0) { ::close(fd); fd = -1; } length = cursor = 0; colors = 0; std::vector<uint32_t>().swap(key); std::vector<uint32_t>().swap(active); }
    bool ready() const { return fd >= 0; }
    size_t slots(size_t bytes_per_slot) const {
        // Do not spend more on the schedule than its two temporary arrays.
        return std::min(colors, length * 2 * sizeof(uint32_t) / bytes_per_slot);
    }
    void begin(size_t capacity) {
        bound = std::min<size_t>(UINT32_MAX, capacity / (2 * sizeof(uint32_t)));
    }
    uint32_t* extend(size_t n) {
        if (!bound) return nullptr;
        if (n > bound - key.size()) {
            bound = 0; std::vector<uint32_t>().swap(key); return nullptr;
        }
        const size_t at = key.size(); key.resize(at + n);
        return key.data() + at;
    }
    void build(const std::string& prefix, int nt, size_t defer_gap = 0) {
        (void)nt;
        if (key.empty() || prefix.empty()) { std::vector<uint32_t>().swap(key); return; }
        const size_t n = key.size();
        // Stable radix pass by upper half; then each bucket owns disjoint
        // addresses and can build next-occurrence links independently.
        // Tag 0 is the explicit sentinel for short (<20 bp) or uncached reads: never chain tag 0!
        std::vector<size_t> start(radix + 1);
        for (uint32_t k : key) ++start[k >> half];
        size_t count = 0;
        for (size_t& x : start) { count += x; x = count; }
        std::vector<uint32_t> slot(n);
        for (size_t i = n; i > 0; --i) slot[--start[key[i - 1] >> half]] = uint32_t(i - 1);
        #pragma omp parallel num_threads(nt)
        {
            struct Last { uint32_t group, row; };
            std::vector<Last> seen(radix);
            #pragma omp for schedule(static)
            for (size_t group = 0; group < radix; ++group) {
                for (size_t x = start[group]; x < start[group + 1]; ++x) {
                    const uint32_t i = slot[x];
                    const uint32_t kv = key[i];
                    key[i] = 0;
                    if (!kv) continue;
                    Last& prev = seen[kv & (radix - 1)];
                    if (prev.group == group + 1) key[prev.row] = i;
                    prev = {uint32_t(group + 1), i};
                }
            }
        }
        std::vector<uint32_t> free;
        std::deque<std::pair<size_t, uint32_t>> pending;
        std::fill(slot.begin(), slot.end(), 0);
        colors = 0;
        for (size_t i = 0; i < n; ++i) {
            while (!pending.empty() && pending.front().first <= i) {
                free.push_back(pending.front().second);
                pending.pop_front();
            }
            const size_t next = key[i];
            if (next) {
                if (!slot[i]) {
                    if (free.empty()) slot[i] = ++colors;
                    else { slot[i] = free.back(); free.pop_back(); }
                }
                slot[next] = slot[i];
            } else if (slot[i]) {
                if (defer_gap == 0) free.push_back(slot[i]);
                else pending.emplace_back(i + defer_gap, slot[i]);
            }
        }
        std::vector<uint32_t>().swap(key);
        std::string name = prefix + ".reuse.XXXXXX";
        fd = ::mkstemp(name.data());
        if (fd < 0) return;
        if (::unlink(name.c_str()) || ::fcntl(fd, F_SETFD, FD_CLOEXEC))
            throw std::runtime_error("Cannot open temporary read schedule");
        for (size_t done = 0; done < n * sizeof(uint32_t); ) {
            const auto* p = reinterpret_cast<const uint8_t*>(slot.data());
            const ssize_t got = ::write(fd, p + done, n * sizeof(uint32_t) - done);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) { ::close(fd); fd = -1; return; }      // a hint only: keep the direct-mapped cache
            done += size_t(got);
        }
        length = n;
    }
    // Only the input reader touches cursor/active; workers receive a copy
    // of the slot number attached to the corresponding FASTQ record.
    const uint32_t* take(size_t n) {
        if (!ready() || n > length - cursor) return nullptr;
        active.resize(n);
        if (!index_read(fd, cursor * sizeof(uint32_t), active.data(), n * sizeof(uint32_t)))
            throw std::runtime_error("Cannot read temporary read schedule");
        cursor += n;
        return active.data();
    }
};

// Words seen in a single input window, including known misses, can be
// read together instead of kept for the entire run. The temporary file is
// unlinked at creation. A complete index lookup remains valid at any time,
// even for an out-of-window pilot, a reordered file or a generated decoy.
class WordWindows {
    struct Extent { size_t offset, length; };
    struct Run {
        size_t count = 0, bytes = 0;
        std::vector<Extent> blocks;
        std::vector<uint8_t> tail;
    };
    struct Active {
        size_t window = 0;
        std::vector<uint8_t> bytes;
        std::vector<const uint8_t*> slots;
    };
    int fd = -1;
    size_t tail_limit = 0, width = 0, n_windows = 0;
    std::atomic<size_t> end{0};
    std::atomic<bool> full{false};  // scratch ran out: every window's words use the complete index instead
    std::vector<Run> runs;         // each writer owns one set of windows
    Active current[2];             // a batch can straddle a window boundary

    static uint64_t word(const uint8_t* p) {
        uint64_t v; std::memcpy(&v, p, sizeof(v)); return v;
    }
    static uint32_t lengths(const uint8_t* p) {
        uint32_t v; std::memcpy(&v, p + sizeof(uint64_t), sizeof(v)); return v;
    }
    static constexpr size_t header = sizeof(uint64_t) + sizeof(uint32_t);
    void flush(Run& run) {
        const size_t size = run.tail.size();
        if (!size) return;
        if (full.load(std::memory_order_relaxed)) { run.tail.clear(); return; }
        const size_t offset = end.fetch_add(size, std::memory_order_relaxed);
        for (size_t done = 0; done < size; ) {
            const ssize_t got = ::pwrite(fd, run.tail.data() + done, size - done, static_cast<off_t>(offset + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) { full.store(true, std::memory_order_relaxed); run.tail.clear(); return; }
            done += size_t(got);
        }
        run.blocks.push_back({offset, size});
        run.tail.clear();
    }
    void load(size_t window) {
        Active& a = current[window % 2];
        if (a.window == window) return;
        size_t bytes = 0, count = 0;
        for (size_t i = window - 1; i < runs.size(); i += n_windows) {
            bytes += runs[i].bytes; count += runs[i].count;
        }
        a.window = window; a.bytes.resize(bytes);
        size_t copied = 0;
        for (size_t i = window - 1; i < runs.size(); i += n_windows) {
            for (const auto& block : runs[i].blocks) {
                if (!index_read(fd, block.offset, a.bytes.data() + copied, block.length))
                    throw std::runtime_error("Cannot read temporary seed lists");
                copied += block.length;
            }
        }
        a.slots.assign(std::bit_ceil(2 * count), nullptr);
        const size_t mask = a.slots.size() - 1;
        for (size_t i = 0; i < bytes;) {
            const uint8_t* p = a.bytes.data() + i;
            if (bytes - i < header) throw std::runtime_error("Truncated temporary seed list");
            const uint32_t counts = lengths(p);
            const size_t step = header + width * ((counts & 0xffffU) + (counts >> 16));
            if (step > bytes - i) throw std::runtime_error("Invalid temporary seed list");
            size_t j = mix64(word(p)) & mask;
            while (a.slots[j]) j = (j + 1) & mask;
            a.slots[j] = p;
            i += step;
        }
    }
public:
    WordWindows() = default;
    WordWindows(const WordWindows&) = delete;
    ~WordWindows() { if (fd >= 0) ::close(fd); }
    void open(const std::string& prefix, size_t n, size_t w, size_t writers) {
        if (n <= 1 || writers == 0 || prefix.empty() || n > SIZE_MAX / writers) return;
        std::string name = prefix + ".seeds.XXXXXX";
        fd = ::mkstemp(name.data());
        if (fd < 0) return;     // no scratch directory: retain lists in memory
        if (::unlink(name.c_str()) != 0 || ::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0)
            throw std::runtime_error("Cannot make private temporary seed storage");
        runs.resize(n * writers); width = w; n_windows = n;
        tail_limit = std::max<size_t>(1, INDEX_BUFFER_BYTES / n);
    }
    bool enabled() const { return !runs.empty(); }
    void finish() {
        for (auto& r : runs) {
            flush(r);
            std::vector<uint8_t>().swap(r.tail);
        }
        if (full.load(std::memory_order_relaxed)) { ::close(fd); fd = -1; }   // give the space back at once
    }
    void append(size_t window, uint64_t key, uint32_t f, uint32_t b, const uint8_t* data, size_t writer = 0) {
        Run& r = runs[writer * n_windows + window - 1];
        const uint32_t counts = f | (b << 16);
        const size_t n = header + width * (f + b);
        if (!r.tail.empty() && r.tail.size() + n > tail_limit) flush(r);
        const size_t i = r.tail.size(); r.tail.resize(i + n);
        auto* p = r.tail.data() + i;
        std::memcpy(p, &key, sizeof(key)); std::memcpy(p + sizeof(key), &counts, sizeof(counts));
        if (n > header) std::memcpy(p + header, data, n - header);
        ++r.count; r.bytes += n;
    }
    void activate(uint64_t first, uint64_t last) {
        if (!enabled() || full.load(std::memory_order_relaxed) || !first || last < first || last > n_windows) return;
        // Rejecting barcodes can span more than two windows; any earlier
        // words still go through the exact bucket reader below.
        if (last > first) load(size_t(last - 1));
        load(size_t(last));
    }
    bool lookup(uint64_t key, bool rev, PostingList (&hits)[2]) const {
        for (const Active& a : current) if (!a.slots.empty()) {
            const size_t mask = a.slots.size() - 1;
            size_t i = mix64(key) & mask;
            for (const uint8_t* p; (p = a.slots[i]); i = (i + 1) & mask) {
                if (word(p) != key) continue;
                const uint32_t n = lengths(p), f = n & 0xffffU, b = n >> 16;
                if (f) hits[rev] = {p + header, f, uint32_t(width)};
                if (b) hits[!rev] = {p + header + f * width, b, uint32_t(width)};
                return true;
            }
        }
        return false;
    }
};

template<class Index>
class SeedProjection {
    const Index& idx;
    static constexpr unsigned count_bits = std::bit_width(Index::MAX_COPIES);
    static constexpr unsigned key_bits = 31 - 2 * count_bits;
    static constexpr uint32_t direct = 1U << 31;
    static constexpr uint32_t shared = UINT32_MAX;
    using Syncmers = std::vector<std::pair<uint32_t, uint64_t>>;
#if VERNIER_HAS_X86_SIMD
    // For a centered syncmer, all windows containing this center compete
    // under the very same hash order. Assign equal ranks to tied hashes;
    // comparing to the minimum on both sides then needs one strict test.
    std::vector<uint32_t> rank;
    void index_subwords() {
        const size_t n = size_t(1) << (2 * idx.s);
        if (2 * idx.t != idx.k - idx.s || n > INDEX_BUFFER_BYTES / sizeof(uint32_t) || !cpu_has_avx2()) return;
        std::vector<std::pair<uint64_t, uint32_t>> order(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t canonical = std::min<uint64_t>(i, Index::rc_kmer_bits(i, idx.s));
            order[i] = {mix64(canonical), uint32_t(i)};
        }
        std::sort(order.begin(), order.end());
        rank.resize(n);
        uint32_t r = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i && order[i].first != order[i - 1].first) ++r;
            rank[order[i].second] = r;
        }
    }
    __attribute__((target("avx2"))) void centered(const uint8_t* seq, uint32_t n, Syncmers& fwd, Syncmers& rev) const {
        const unsigned k = idx.k, flank = idx.t;
        fwd.clear(); rev.clear();
        if (n < k) return;
        thread_local std::vector<uint32_t> hashes;
        thread_local std::vector<uint64_t> words;
        constexpr size_t lanes = sizeof(__m256i) / sizeof(uint32_t);
        hashes.resize(size_t(n) + lanes); words.resize(n);
        const uint64_t mask = (uint64_t(1) << (2 * k)) - 1, sub = rank.size() - 1;
        const unsigned span = (1U << k) - 1U;
        uint64_t value = 0;
        unsigned bad = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t x = seq[i];
            value = (value << 2) | (x & 3U); bad = (bad << 1) | (x > 3);
            hashes[i] = rank[value & sub];
            words[i] = (bad & span) ? UINT64_MAX : value & mask;
        }
        for (size_t end = k - 1; end < n; end += lanes) {
            const uint32_t* p = hashes.data() + end - flank;
            const __m256i center = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            __m256i neighbor = _mm256_set1_epi32(INT32_MAX);
            for (size_t j = 1; j <= flank; ++j) {
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p - j));
                const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
                neighbor = _mm256_min_epi32(neighbor, _mm256_min_epi32(a, b));
            }
            const auto winners = _mm256_cmpgt_epi32(neighbor, center);
            auto bits = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(winners)));
            bits &= (1U << std::min(lanes, size_t(n) - end)) - 1U;
            for (; bits; bits &= bits - 1U) {
                const size_t i = end + std::countr_zero(bits);
                const uint64_t word = words[i];
                if (word == UINT64_MAX) continue;
                const uint64_t rc = Index::rc_kmer_bits(word, k);
                if (word == rc) continue;
                fwd.emplace_back(uint32_t(i + 1 - k), word);
                rev.emplace_back(uint32_t(n - i - 1), rc);
            }
        }
        std::reverse(rev.begin(), rev.end());
    }
#endif
    WordWindows windows;
    std::string prefix_path;
    uint32_t last_window = 0;
    static constexpr uint32_t count_mask = (1U << count_bits) - 1U;
    static constexpr uint32_t key_mask = (1U << key_bits) - 1U;
    // A quotient directory holds the high bits of each observed word. All its
    // low bits, not a fingerprint, fit alongside the two list lengths. The two
    // orientations of a non-palindrome are adjacent in canonical order in VER6.
    struct Entry { uint32_t key, offset; };
    // Track the lifetime of observed words, not the entire 4^k universe. Workers
    // append compact suffixes to private bins. The bins are disjoint on
    // reduction, so no hit needs a shared lock or an atomic increment.
    struct Slot { uint32_t word, window; };
    struct Bin {
        std::vector<Slot> slots;
        size_t used = 0;
        uint32_t last = 0;
        Slot& lookup(uint32_t word) {
            size_t mask = slots.size() - 1;
            size_t i = size_t(mix64(word)) & mask;
            while (slots[i].window && slots[i].word != word) i = (i + 1) & mask;
            return slots[i];
        }
        void add(Slot obs) {
            if (2 * used >= slots.size()) {
                auto old = std::move(slots);
                slots.assign(std::max<size_t>(2, old.size() * 2), {});
                for (const auto& x : old) if (x.window) lookup(x.word) = x;
            }
            auto& v = lookup(obs.word);
            if (!v.window) { ++used; v = obs; }
            else if (v.window != obs.window) v.window = shared;
            if (obs.window != shared) last = std::max(last, obs.window);
        }
    };
    using Runs = std::vector<std::vector<Slot>>;
    std::vector<Runs> incoming;
    std::vector<Bin> bins;
    unsigned bin_bits = 0, rest = 0;
    uint64_t bin_mask = 0;
    // Restore the low bits from the bin and the high bits by XOR. This
    // bijection makes each bin a contiguous prefix of the final directory,
    // so building bins in parallel needs neither atomics nor a second sort.
    uint64_t order(uint64_t key) const {
        const uint64_t high = key >> bin_bits;
        return (((key ^ high) & bin_mask) << rest) | high;
    }
    uint64_t original(uint64_t order) const {
        const uint64_t high = order & ((uint64_t(1) << rest) - 1);
        return (high << bin_bits) | (((order >> rest) ^ high) & bin_mask);
    }
    std::vector<uint64_t> marked;
    std::vector<uint32_t> start;
    std::vector<Entry> table;
    unsigned low = 0;
    Coordinates positions, repeated;
    // Prefix directory and short tags for sorted paired keys. The full key is
    // checked on every tag match. This level is absent from wide indexes.
    std::vector<uint32_t> prefix;
    std::vector<uint16_t> tag;
    unsigned shift = 0;
    // Original hash bucket -> interval of positions, stored in Elias-Fano
    // form. Low bits are packed consecutively; the i-th one bit stores the
    // high part plus i. Every word of the high bitmap can be skipped by a
    // popcount. The directory turns a chain of late file reads into one.
    struct BucketDirectory {
        std::vector<uint64_t> high, low, samples;
        unsigned bits = 0;
        static constexpr size_t word = std::numeric_limits<uint64_t>::digits;
        uint64_t mask() const { return (uint64_t(1) << bits) - 1; }
        void init(size_t n, size_t postings) {
            const size_t mean = postings / n;
            bits = mean ? std::bit_width(mean) - 1 : 0;
            low.resize((n * bits + word - 1) / word + 1);
            high.resize((n + (postings >> bits) + word - 1) / word);
            samples.resize((n + word - 1) / word);
        }
        void add(size_t i, uint32_t offset) {
            const size_t bit = i + (uint64_t(offset) >> bits);
            high[bit / word] |= uint64_t(1) << (bit % word);
            if (!(i % word)) samples[i / word] = bit;
            const size_t p = i * bits, shift = p % word;
            const uint64_t v = offset & mask();
            low[p / word] |= v << shift;
            if (shift + bits > word) low[p / word + 1] |= v >> (word - shift);
        }
        size_t value(size_t i, size_t bit) const {
            const size_t p = i * bits, shift = p % word;
            uint64_t v = low[p / word] >> shift;
            if (shift + bits > word) v |= low[p / word + 1] << (word - shift);
            return ((bit - i) << bits) | (v & mask());
        }
        std::pair<size_t, size_t> bounds(size_t i) const {
            size_t bit = samples[i / word], j = bit / word, rank = i % word;
            uint64_t x = high[j] & (~uint64_t(0) << (bit % word));
            for (;;) {
                const size_t count = std::popcount(x);
                if (rank < count) break;
                rank -= count; x = high[++j];
            }
            while (rank) { x &= x - 1; --rank; }
            const size_t begin = value(i, j * word + std::countr_zero(x));
            x &= x - 1;
            while (!x) x = high[++j];
            return {begin, value(i + 1, j * word + std::countr_zero(x))};
        }
    } buckets;
    mutable std::atomic<bool> failed{false};

    bool fail() const { failed.store(true, std::memory_order_relaxed); return false; }
    template<class View>
    bool read(const View& v, size_t i, size_t n, void* out) const {
        if (i > v.size() || n > v.size() - i) return fail();
        if (n == 0) return true;
        const auto* start = reinterpret_cast<const uint8_t*>(v.data() + i);
        const auto* base = static_cast<const uint8_t*>(idx.mmap_base);
        return index_read(idx.mmap_fd, size_t(start - base), out, n * sizeof(v[0])) || fail();
    }
    bool read_pos(size_t i, size_t n, void* out) const {
        return idx.use_64bit_pos ? read(idx.postings64, i, n, out) : read(idx.postings32, i, n, out);
    }
    uint32_t width() const { return idx.use_64bit_pos ? sizeof(uint64_t) : sizeof(uint32_t); }

    // The suffixes within one repeat list are in lexical order. Store the
    // leading word only at the end of each tile, plus one bit per location
    // for strand and one for validity up to the maximum indexed extension.
    using Mask = uint32_t;
    static constexpr size_t tile_size = std::numeric_limits<Mask>::digits;
    struct RepeatTile { uint64_t suffix; Mask reverse, clear; };
    std::vector<RepeatTile> repeats;
    std::vector<size_t> frequent;
    void index_frequent(int nt) {
        (void)nt;
        const size_t groups = idx.hv_keys.size();
        if (!groups) return;
        const size_t n = idx.use_64bit_pos ? idx.hv_pos64.size() : idx.hv_pos32.size();
        if (idx.hv_off[0] != 0 || idx.hv_off[groups] != n) throw std::runtime_error("Invalid repeat offsets");
        frequent.resize(std::bit_ceil(groups * 2), groups);
        for (size_t i = 0; i < groups; ++i) {
            if (idx.hv_off[i + 1] <= idx.hv_off[i]) throw std::runtime_error("Invalid repeat list");
            size_t j = mix64(idx.hv_keys[i]) & (frequent.size() - 1);
            while (frequent[j] != groups) j = (j + 1) & (frequent.size() - 1);
            frequent[j] = i;
        }
        const auto& g = idx.genome;
        constexpr size_t span = 32 * Index::HV_BLOCKS;
        const uint32_t bytes = Coordinates::width(g.total_len, width());
        if (bytes < width()) {
            repeated.allocate(n, bytes);
            std::vector<uint64_t> block(INDEX_BUFFER_BYTES / sizeof(uint64_t));
            for (size_t i = 0; i < n; i += block.size()) {
                const size_t size = std::min(n - i, block.size());
                if (!read(idx.hv_pos64, i, size, block.data())) check();
                repeated.put(i, reinterpret_cast<const uint8_t*>(block.data()), size, width());
            }
        }
        repeats.resize((n + tile_size - 1) / tile_size);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (size_t t = 0; t < repeats.size(); ++t) {
            const size_t first = t * tile_size, last = std::min(n, first + tile_size);
            bool valid = true;
            for (size_t i = first; i < last; ++i) {
                const uint64_t p = repeat_position(i);
                if (p >= g.total_len || size_t(idx.k) > g.total_len - p) { valid = false; break; }
                __builtin_prefetch(g.bits.data() + (p >> 5), 0, 0);
            }
            if (!valid) { fail(); continue; }
            const auto* ends = idx.hv_off.data() + 1;
            size_t h = std::upper_bound(ends, ends + groups, first) - ends;
            RepeatTile row{};
            for (size_t i = first; i < last; ++i) {
                if (i == ends[h]) ++h;
                const uint64_t p = repeat_position(i);
                const bool rev = g.get_kmer(p, idx.k) != idx.hv_keys[h];
                const Mask bit = Mask(1) << (i - first);
                if (rev) row.reverse |= bit;
                uint64_t local = 0;
                const auto& chr = g.chroms[g.global_to_chrom(p, local)];
                const size_t from = rev ? p - span : p;
                if ((!rev || local >= span) && from + idx.k + span <= chr.offset + chr.length &&
                    !g.has_n(from, idx.k + span)) row.clear |= bit;
                if (i + 1 == last) row.suffix = idx.context(p, rev, 0);
            }
            repeats[t] = row;
        }
        check();
    }
    void index_pairs() {
        const size_t n = idx.l2_keys.size();
        if (!n) return;
        // Each prefix usually addresses one cache line of tags.
        const unsigned bits = std::bit_width((n - 1) / (64 / sizeof(uint16_t)));
        shift = 64 - bits;
        prefix.resize((size_t(1) << bits) + 1);
        tag.resize(n);
        std::vector<uint64_t> buf(INDEX_BUFFER_BYTES / sizeof(uint64_t));
        size_t next = 0;
        for (size_t i = 0; i < n; i += buf.size()) {
            const size_t size = std::min(buf.size(), n - i);
            if (!read(idx.l2_keys, i, size, buf.data())) check();
            for (size_t j = 0; j < size; ++j) {
                const size_t b = bits ? buf[j] >> shift : 0;
                while (next <= b) prefix[next++] = uint32_t(i + j);
                tag[i + j] = uint16_t(buf[j]);
            }
        }
        while (next < prefix.size()) prefix[next++] = uint32_t(n);
    }
    static void mark(std::vector<uint64_t>& set, uint64_t i) {
        uint64_t* const word = &set[i >> 6];
        const uint64_t bit = uint64_t(1) << (i & 63);
        if (!(__atomic_load_n(word, __ATOMIC_RELAXED) & bit)) __atomic_fetch_or(word, bit, __ATOMIC_RELAXED);
    }
    bool dictionary(int nt) {
        size_t n = 0;
        for (const Bin& bin : bins) { n += bin.used; last_window = std::max(last_window, bin.last); }
        windows.open(prefix_path, last_window, width(), size_t(nt));
        if (!n || n > UINT32_MAX) return false;
        // One cache line of words per directory slot on average.
        constexpr size_t line = 64 / sizeof(Entry);
        const unsigned bits = 2 * idx.k, target = std::bit_width((n - 1) / line);
        low = std::min({key_bits, rest, bits - std::min(bits, target)});
        const size_t groups = size_t(1) << (bits - low);
        const size_t cost = n * sizeof(Entry) + (groups + 1) * sizeof(uint32_t);
        if (cost >= idx.mmap_size) return false;
        table.resize(n); start.resize(groups + 1);
        std::vector<size_t> rows(bins.size() + 1);
        for (size_t i = 0; i < bins.size(); ++i) rows[i + 1] = rows[i] + bins[i].used;
        const unsigned shift = rest - low;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (size_t i = 0; i < bins.size(); ++i) {
            const auto& bin = bins[i];
            auto* groups = start.data() + (i << shift);
            for (const Slot& s : bin.slots) if (s.window) ++groups[s.word >> low];
            uint32_t pos = uint32_t(rows[i]);
            for (size_t j = 0; j < (size_t(1) << shift); ++j) { pos += groups[j]; groups[j] = pos; }
            for (const Slot& s : bin.slots) if (s.window) {
                const bool local = windows.enabled() && s.window != shared;
                const uint64_t code = (uint64_t(i) << rest) | s.word;
                table[--groups[s.word >> low]] = {(uint32_t(code) & key_mask) | (local ? direct : 0), s.window};
            }
        }
        start.back() = uint32_t(n);
        std::vector<Bin>().swap(bins);
        std::vector<Runs>().swap(incoming);
        return true;
    }
    template<bool installing = false>
    size_t find(uint64_t key) const {
        key = order(key);
        const size_t group = key >> low;
        const uint32_t tag = uint32_t(key) & key_mask;
        for (uint32_t j = start[group]; j < start[group + 1]; ++j) {
            const uint32_t word = installing ? __atomic_load_n(&table[j].key, __ATOMIC_RELAXED) : table[j].key;
            if ((word & key_mask) == tag) return j;
        }
        return table.size();
    }
public:
    explicit SeedProjection(const Index& index) : idx(index) {}
    void activate(uint64_t first, uint64_t last) { windows.activate(first, last); }
    bool begin(int nt, const std::string& path = {}) {
        prefix_path = path;
#if VERNIER_HAS_X86_SIMD
        index_subwords();
#endif
        const unsigned bits = unsigned(2 * idx.k);
        bin_bits = std::max<unsigned>(bits > 32 ? bits - 32 : 0U, std::bit_width(unsigned(nt - 1)));
        if (bin_bits > bits) return false;
        rest = bits - bin_bits;
        const size_t n = size_t(1) << bin_bits;
        bin_mask = n - 1;
        if (n > idx.mmap_size / (sizeof(Bin) + size_t(nt) * sizeof(std::vector<Slot>))) return false;
        bins.resize(n);
        incoming.resize(nt);
        for (auto& v : incoming) v.resize(n);
        return true;
    }

    bool merge(int nt) { PacketTeam team(nt); return merge(team); }
    bool merge(PacketTeam& team) {
        team.ranges(bins.size(), [&](size_t, size_t first, size_t last) {
            for (size_t i = first; i < last; ++i) {
            auto& bin = bins[i];
            for (auto& in : incoming) {
                const auto& part = in[i];
                // Overlap independent cache misses of one line of incoming
                // words. Rehashes only waste hints, never addresses.
                constexpr size_t stride = 64 / sizeof(Slot);
                for (size_t j = 0; j < part.size(); ++j) {
                    if (j + stride < part.size() && !bin.slots.empty())
                        __builtin_prefetch(&bin.slots[mix64(part[j + stride].word) & (bin.slots.size() - 1)], 1, 1);
                    bin.add(part[j]);
                }
                in[i].clear();
            }
            }
        });
        size_t bytes = 0;
        for (const auto& bin : bins) bytes += bin.slots.size() * sizeof(Slot);
        // The next doubling holds the old and the new tables together. Stop while
        // that still fits in what mapping the complete index would take.
        return bytes < idx.mmap_size / 3;
    }
    void check() const {
        if (failed.load(std::memory_order_relaxed)) throw std::runtime_error("Cannot read VERNIER seed lists");
    }
    void extract(const uint8_t* seq, uint32_t n, Syncmers& fwd, Syncmers& rev) const {
#if VERNIER_HAS_X86_SIMD
        if (!rank.empty()) return centered(seq, n, fwd, rev);
#endif
        idx.extract_syncmers_both(seq, n, fwd, rev);
    }
    void observe(const std::string& s, size_t tid, uint64_t window = shared) {
        thread_local std::vector<uint8_t> codes;
        thread_local std::vector<std::pair<uint32_t, uint64_t>> fwd, rev;
        codes.resize(s.size());
        for (size_t i = 0; i < s.size(); ++i) codes[i] = base2bit(s[i]);
        extract(codes.data(), uint32_t(s.size()), fwd, rev);
        auto& in = incoming[tid];
        for (size_t i = 0; i < fwd.size(); ++i) {
            const uint64_t key = std::min(fwd[i].second, rev[fwd.size() - 1 - i].second);
            const uint32_t high = uint32_t(key >> bin_bits);
            in[(key ^ high) & (in.size() - 1)].push_back({high, (window && window < shared) ? uint32_t(window) : shared});
        }
    }

    // Keep every matching fingerprint on both strands. Collisions waste
    // a little memory here but cannot change an alignment.
    void select_lists(int nt) {
        (void)nt;
        marked.resize((idx.fp_arr.size() + 63) / 64);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (size_t group = 0; group < start.size() - 1; ++group) {
            for (uint32_t i = start[group]; i < start[group + 1]; ++i) {
                const uint64_t k = original((uint64_t(group) << low) | (table[i].key & key_mask));
                const uint64_t r = Index::rc_kmer_bits(k, idx.k), h = mix64(k), rh = mix64(r);
                const uint32_t b = uint32_t(h) & idx.bkt_mask;
                const uint32_t lo = idx.bucket_start[b], hi = idx.bucket_start[b + 1];
                if (hi > idx.fp_arr.size()) { fail(); continue; }
                for (uint32_t j = lo; j < hi; ++j) {
                    const uint8_t fp = idx.fp_arr[j];
                    if (fp == uint8_t(h >> 56) || fp == uint8_t(rh >> 56)) mark(marked, j);
                }
            }
        }
        check();
    }

    // Build the dictionary, then visit the original offsets and positions
    // in order. Only a complete word verified against the genome can enter.
    bool build(int nt = 1) {
        check();
        if (!merge(nt) || !dictionary(nt)) return false;
        select_lists(nt);
        struct Copy { uint32_t first, n; };
        std::vector<Copy> source;
        size_t count = 0, total = 0;
        for (uint64_t v : marked) count += std::popcount(v);
        source.reserve(count);
        const size_t keys = idx.fp_arr.size(), block = INDEX_BUFFER_BYTES / sizeof(uint32_t);
        const size_t nb = idx.bucket_start.size();
        size_t bucket = 0, last_word = 0, last_post = 0;
        buckets.init(nb, idx.num_postings());
        std::vector<uint32_t> tmp(block + 1);
        for (size_t i = 0; i < keys; i += block) {
            const size_t n = std::min(block, keys - i);
            if (!read(idx.post_off, i, n + 1, tmp.data())) check();
            while (bucket < nb) {
                const size_t row = idx.bucket_start[bucket];
                if (row > i + n) break;
                if (row < last_word || row < i || tmp[row - i] < last_post || tmp[row - i] > idx.num_postings())
                    throw std::runtime_error("Invalid VERNIER bucket offsets");
                last_word = row; last_post = tmp[row - i];
                buckets.add(bucket++, uint32_t(last_post));
            }
            for (size_t j = 0; j < n; j += 64) {
                for (uint64_t v = marked[(i + j) >> 6]; v; v &= v - 1) {
                    const size_t t = j + std::countr_zero(v);
                    const uint32_t first = tmp[t], last = tmp[t + 1];
                    if (last <= first || last - first > Index::MAX_COPIES || last > idx.num_postings() ||
                        (!source.empty() && source.back().first + source.back().n > first) || last - first > UINT32_MAX - total)
                        throw std::runtime_error("Invalid VERNIER posting range");
                    source.push_back({first, last - first});
                    total += last - first;
                }
            }
        }
        if (!keys) return false;
        if (bucket != nb) throw std::runtime_error("Invalid VERNIER bucket offset");
        // Neither fingerprints nor the bucket map are live in the next
        // pass, which follows repeat positions through the packed genome.
        idx.release_resident();
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
        index_frequent(nt);
        idx.release_resident();
        std::vector<uint64_t>().swap(marked);
        const size_t w = width();
        const uint32_t stored = Coordinates::width(idx.genome.total_len, width());
        const size_t new_bytes = start.size() * sizeof(uint32_t) + table.size() * sizeof(Entry) + total * stored;
        const size_t old_bytes = idx.bucket_start.size() * sizeof(uint32_t) + idx.fp_arr.size() +
                                 idx.post_off.size() * sizeof(uint32_t) + idx.num_postings() * w;
        if (new_bytes >= old_bytes) return false;
        // Split at original bucket boundaries. Both strands of any word
        // belong to one bucket, so a worker sees the complete pair. Its
        // output occupies a disjoint slice; only touched pages are backed.
        positions.allocate(total, stored);
        const size_t step = INDEX_BUFFER_BYTES / w;
        std::vector<size_t> cut(size_t(nt) + 1), base(size_t(nt) + 1);
        for (int i = 1; i < nt; ++i) {
            const size_t p = buckets.bounds((nb - 1) * size_t(i) / size_t(nt)).first;
            cut[i] = std::lower_bound(source.begin(), source.end(), p,
                [](const Copy& row, size_t pos) { return row.first < pos; }) - source.begin();
        }
        cut[nt] = source.size();
        for (int i = 0; i < nt; ++i) {
            base[i + 1] = base[i];
            for (size_t j = cut[i]; j < cut[i + 1]; ++j) base[i + 1] += source[j].n;
        }
        std::exception_ptr error;
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int lane = 0; lane < nt; ++lane) {
            try {
                const size_t end = cut[lane + 1];
                size_t cursor = base[lane];
                std::vector<uint8_t> buf((step + 2 * Index::MAX_COPIES) * w);
                for (size_t j = cut[lane]; j < end;) {
                    const size_t first = source[j].first;
                    const size_t n = std::min(idx.num_postings() - first, step + 2 * Index::MAX_COPIES);
                    if (!read_pos(first, n, buf.data())) check();
                    const auto data = [&](size_t i) { return buf.data() + (source[i].first - first) * w; };
                    while (j < end && source[j].first - first < step) {
                        // Stage the three dependent reads: reference sequence,
                        // directory slot and complete-key match. Include the
                        // next row when a pair might straddle a tile boundary.
                        constexpr size_t tile = 64;
                        size_t stop = j;
                        while (stop < end && stop - j < tile && source[stop].first - first < step) ++stop;
                        const size_t extra = stop < end && source[stop].first - first < step + Index::MAX_COPIES;
                        const size_t fill = stop - j + extra;
                        uint64_t q[tile + 1];
                        bool rev[tile + 1];
                        for (size_t t = 0; t < fill; ++t) {
                            const uint64_t pos = idx.posting(data(j + t), 0);
                            if (pos >= idx.genome.total_len || uint64_t(idx.k) > idx.genome.total_len - pos)
                                throw std::runtime_error("Invalid VERNIER seed position");
                            __builtin_prefetch(idx.genome.bits.data() + (pos >> 5), 0, 1);
                        }
                        for (size_t t = 0; t < fill; ++t) {
                            const uint64_t km = idx.genome.get_kmer(idx.posting(data(j + t), 0), idx.k);
                            q[t] = idx.canon_kmer(km); rev[t] = km != q[t];
                            prefetch(q[t]);
                        }
                        for (size_t t = 0; t < fill; ++t)
                            __builtin_prefetch(table.data() + start[order(q[t]) >> low], 0, 1);
                        const size_t first_row = j;
                        while (j < stop) {
                            const size_t t = j - first_row;
                            const size_t id = find<true>(q[t]);
                            const auto* p = data(j);
                            const auto& src = source[j++];
                            if (id == table.size()) continue;
                            uint32_t f = rev[t] ? 0U : src.n, b = f ? 0U : src.n;
                            if (f && t + 1 < fill && q[t + 1] == q[t] && rev[t + 1] && src.first + f == source[j].first) {
                                b = source[j++].n;
                            }
                            Entry& rec = table[id];
                            const uint32_t add_bits = (f << key_bits) | (b << (key_bits + count_bits));
                            const uint32_t old = __atomic_fetch_or(&rec.key, add_bits, __ATOMIC_RELAXED);
                            const uint32_t old_f = (old >> key_bits) & count_mask;
                            const uint32_t old_b = (old >> (key_bits + count_bits)) & count_mask;
                            if ((f && old_f) || (b && old_b)) throw std::runtime_error("Duplicate VERNIER seed list");
                            if (old & direct) {
                                windows.append(rec.offset, q[t], f, b, p, lane);
                            } else if (old_f || old_b) {
                                throw std::runtime_error("Corrupt VER6 index: non-adjacent seed strand pair");
                            } else {
                                rec.offset = uint32_t(cursor);
                                positions.put(cursor, p, f + b, width());
                                cursor += f + b;
                            }
                        }
                    }
                }
            } catch (...) {
                #pragma omp critical(vernier_compile_error)
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
        std::vector<Copy>().swap(source);
        if (windows.enabled()) {
            uint32_t out = 0;
            for (size_t group = 0; group + 1 < start.size(); ++group) {
                const uint32_t from = start[group];
                start[group] = out;
                for (uint32_t i = from; i < start[group + 1]; ++i) {
                    const Entry& rec = table[i];
                    if (!(rec.key & direct)) table[out++] = rec;
                    else if (!((rec.key & ~direct) >> key_bits)) {
                        const uint64_t q = original((uint64_t(group) << low) | (rec.key & key_mask));
                        windows.append(rec.offset, q, 0, 0, nullptr);
                    }
                }
            }
            windows.finish();
            start.back() = out;
            table.resize(out); table.shrink_to_fit();
        }
        index_pairs();
        idx.release_resident();
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
        return true;
    }
    // All unseen words, including decoys, follow the same complete-key test
    // as the memory-mapped reader. A file error invalidates the whole run.
    void cold(uint64_t k, uint64_t r, ColdLists& late, PostingList (&hits)[2]) const {
        const uint64_t h = mix64(k), rh = mix64(r);
        const size_t bucket = uint32_t((k < r) ? h : rh) & idx.bkt_mask;
        if (!buckets.samples.empty()) {
            const auto [first, stop] = buckets.bounds(bucket);
            if (first == stop) return;
            // Lists of a word are contiguous in a VER6 bucket. Compare all
            // complete words: no tag, even a colliding one, decides a hit.
            const size_t n = stop - first;
            auto* p = late.next(n * width());
            if (!read_pos(first, n, p)) return;
            for (size_t j = 0; j < n; ++j) {
                const uint64_t pos = idx.posting(p, j);
                if (pos >= idx.genome.total_len || uint64_t(idx.k) > idx.genome.total_len - pos) { fail(); return; }
                __builtin_prefetch(idx.genome.bits.data() + (pos >> 5), 0, 1);
            }
            for (size_t j = 0; j < n; ++j) {
                const uint64_t word = idx.genome.get_kmer(idx.posting(p, j), idx.k);
                if (word == k || word == r) {
                    auto& hit = hits[word != k];
                    if (!hit.count) hit = {p + j * width(), 0, width()};
                    ++hit.count;
                }
            }
            if (k == r) hits[1] = hits[0];
            return;
        }
        uint32_t bounds[2];
        if (!read(idx.bucket_start, bucket, 2, bounds)) return;
        if (bounds[1] < bounds[0] || bounds[1] > idx.fp_arr.size()) { fail(); return; }
        thread_local std::vector<uint8_t> tags;
        tags.resize(bounds[1] - bounds[0]);
        if (!read(idx.fp_arr, bounds[0], tags.size(), tags.data())) return;
        for (size_t j = 0; j < tags.size(); ++j) {
            if (tags[j] != uint8_t(h >> 56) && tags[j] != uint8_t(rh >> 56)) continue;
            uint32_t span[2];
            if (!read(idx.post_off, bounds[0] + j, 2, span)) return;
            if (span[1] < span[0]) { fail(); return; }
            const uint32_t n = span[1] - span[0];
            if (!n || n > Index::MAX_COPIES) { fail(); return; }
            auto* out = late.next(n * width());
            if (!read_pos(span[0], n, out)) return;
            const uint64_t pos = idx.posting(out, 0);
            if (pos >= idx.genome.total_len || uint64_t(idx.k) > idx.genome.total_len - pos) { fail(); return; }
            const uint64_t word = idx.genome.get_kmer(pos, idx.k);
            if (k == word) hits[0] = {out, n, width()};
            if (r == word) hits[1] = {out, n, width()};
        }
    }
    void prefetch(uint64_t key) const { __builtin_prefetch(&start[order(key) >> low], 0, 1); }
    void lookup(uint64_t k, uint64_t r, ColdLists& late, PostingList (&hits)[2]) const {
        const uint64_t q = std::min(k, r);
        const size_t id = find(q);
        if (id == table.size()) {
            if (windows.lookup(q, k > r, hits)) { if (k == r) hits[1] = hits[0]; return; }
            return cold(k, r, late, hits);
        }
        const Entry rec = table[id];
        const uint32_t f = (rec.key >> key_bits) & count_mask, b = (rec.key >> (key_bits + count_bits)) & count_mask;
        if (!(f + b)) return;
        if (f) hits[k > r] = positions.list(rec.offset, f);
        if (b) hits[k <= r] = positions.list(size_t(rec.offset) + f, b);
        if (k == r) hits[1] = hits[0];
    }
    uint64_t repeat_position(size_t i) const { return repeated.allocated() ? repeated[i] : idx.hv_posting(i); }
    bool reverse(size_t pos) const { return (repeats[pos / tile_size].reverse >> (pos % tile_size)) & 1U; }
    bool clear(size_t pos) const { return (repeats[pos / tile_size].clear >> (pos % tile_size)) & 1U; }
    // Only test tile endpoints inside this list. Equality past the first
    // 32 bases uses the full reference, exactly as in the final bisection.
    template<class Before>
    void narrow(uint64_t& lo, uint64_t& hi, uint64_t first, uint32_t m, Before before) const {
        if (lo >= hi) return;
        size_t a = lo / tile_size, b = (hi - 1) / tile_size;
        while (a < b) {
            const size_t mid = a + (b - a) / 2;
            const uint64_t v = repeats[mid].suffix;
            if (v < first || (v == first && m > 32 && before((mid + 1) * tile_size - 1))) a = mid + 1;
            else b = mid;
        }
        lo = std::max<uint64_t>(lo, a * tile_size);
        hi = std::min<uint64_t>(hi, (a + 1) * tile_size);
        for (size_t i = lo; i < hi; ++i) __builtin_prefetch(idx.genome.bits.data() + (repeat_position(i) >> 5), 0, 0);
    }
    size_t frequent_id(uint64_t key) const {
        const size_t groups = idx.hv_keys.size();
        if (frequent.empty()) return groups;
        size_t j = mix64(key) & (frequent.size() - 1);
        while (frequent[j] != groups && idx.hv_keys[frequent[j]] != key) j = (j + 1) & (frequent.size() - 1);
        return frequent[j];
    }
    std::pair<uint32_t, uint32_t> pair_range(uint64_t key) const {
        if (prefix.empty()) return {};
        const size_t b = shift == 64 ? 0 : key >> shift;
        for (size_t i = prefix[b]; i < prefix[b + 1]; ++i) if (tag[i] == uint16_t(key)) {
            uint64_t full;
            if (!read(idx.l2_keys, i, 1, &full)) return {};
            if (full != key) continue;
            uint32_t span[2];
            if (!read(idx.l2_off, i, 2, span)) return {};
            if (span[1] < span[0] || span[1] > idx.l2_vals.size()) { fail(); return {}; }
            return {span[0], span[1]};
        }
        return {};
    }
    bool pair_positions(uint32_t lo, uint32_t hi, uint64_t* out) const {
        return read(idx.l2_vals, lo, hi - lo, out);
    }
};

} // namespace vernier
