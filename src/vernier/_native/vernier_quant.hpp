#pragma once
#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <random>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "vernier_source.hpp"
#include "vernier_linked.hpp"
#include <atomic>
#include <tuple>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
#include <chrono>
#ifndef VERNIER_OMP_SHIM_DEFINED
#define VERNIER_OMP_SHIM_DEFINED
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_thread_num() { return 0; }
static inline double omp_get_wtime() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#endif
#endif

namespace vernier {

static inline uint64_t q_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t q_fnv1a(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : s) { h ^= c; h *= 0x100000001b3ULL; }
    return h;
}

// Pack ACGT strings up to 28 bp into a single uint64_t:
//   bit 63 == 0 -> inline 2-bit packed: bits [58..62] = length (0..28), bits [0..2L-1] = 2-bit bases
//   bit 63 == 1 -> fallback string-pool index in bits [0..62] (for >28 bp or strings containing 'N'/non-ACGT)
static inline bool pack_dna_inline_ptr(const char* s, size_t n, uint64_t& out) {
    if (n > 28) return false;
    static constexpr uint8_t LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    };
    uint64_t v = uint64_t(n) << 58;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = LUT[static_cast<unsigned char>(s[i])];
        if (b >= 4) return false;
        v |= (uint64_t(b) << (2 * i));
    }
    out = v;
    return true;
}

static inline bool pack_dna_inline(const std::string& s, uint64_t& out) {
    if (s.size() > 28) return false;
    uint64_t v = uint64_t(s.size()) << 58;
    for (size_t i = 0; i < s.size(); ++i) {
        uint64_t b = 4;
        switch (s[i]) {
            case 'A': case 'a': b = 0; break;
            case 'C': case 'c': b = 1; break;
            case 'G': case 'g': b = 2; break;
            case 'T': case 't': case 'U': case 'u': b = 3; break;
            default: return false;
        }
        v |= (b << (2 * i));
    }
    out = v;
    return true;
}

static inline std::string unpack_dna_inline(uint64_t pk) {
    static constexpr char T[4] = {'A', 'C', 'G', 'T'};
    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
    std::string out(L, 'A');
    for (size_t i = 0; i < L; ++i) out[i] = T[(pk >> (2 * i)) & 3ULL];
    return out;
}

static inline size_t packed_dna_len(uint64_t pk, const std::vector<std::string>& fallback_pool) {
    if ((pk >> 63) == 0) return static_cast<size_t>((pk >> 58) & 31ULL);
    return fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)].size();
}

static inline std::string packed_dna_str(uint64_t pk, const std::vector<std::string>& fallback_pool) {
    if ((pk >> 63) == 0) return unpack_dna_inline(pk);
    return fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
}

// Fixed-size 32-byte disk-spillable molecule record (zero heap allocations per read!)
struct PackedRec {
    uint64_t cb_pk;   // inline 2-bit DNA or fallback pool key (bit 63 == 1)
    uint64_t umi_pk;  // inline 2-bit DNA or fallback pool key (bit 63 == 1)
    uint32_t g_eq_id;
    uint32_t t_eq_id; // UINT32_MAX if none
    uint32_t label;   // low byte: 0=spliced, 1=unspliced, 2=ambiguous; high half: evidence that the read is from this genome
    float pep;
    uint32_t status() const { return label & 0xFFU; }
    uint16_t evidence() const { return static_cast<uint16_t>(label >> 16); }
    static uint32_t with(uint32_t status, uint16_t evidence) { return status | (uint32_t(evidence) << 16); }
};
static_assert(sizeof(PackedRec) == 32, "PackedRec must be exactly 32 bytes");

struct VecU32Hash {
    size_t operator()(const std::vector<uint32_t>& v) const noexcept {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (uint32_t x : v) { h ^= x; h *= 0x100000001b3ULL; }
        return static_cast<size_t>(h);
    }
};

// Open-addressing map from 64-bit keys to 64-bit values. Built by one thread, then read by many.
struct U64Map {
    struct Slot { uint64_t key, val; };
    std::vector<Slot> t;
    std::vector<uint8_t> used;
    size_t n = 0, mask = 0;
    size_t size() const { return n; }
    static inline uint64_t hash(uint64_t k) { return q_mix64(k ^ 0x9e3779b97f4a7c15ULL); }
    void grow() {
        std::vector<Slot> o; std::vector<uint8_t> ou;
        o.swap(t); ou.swap(used);
        const size_t cap = o.empty() ? 64 : o.size() * 2;
        t.resize(cap); used.assign(cap, 0); mask = cap - 1; n = 0;
        for (size_t i = 0; i < o.size(); ++i) if (ou[i]) put(o[i].key, o[i].val);
    }
    void put(uint64_t k, uint64_t v) {
        if (2 * (n + 1) > t.size()) grow();
        size_t i = hash(k) & mask;
        while (used[i]) { if (t[i].key == k) { t[i].val = v; return; } i = (i + 1) & mask; }
        used[i] = 1; t[i] = {k, v}; ++n;
    }
    inline const uint64_t* find(uint64_t k) const {
        if (t.empty()) return nullptr;
        size_t i = hash(k) & mask;
        while (used[i]) { if (t[i].key == k) return &t[i].val; i = (i + 1) & mask; }
        return nullptr;
    }
};

// 64-bit keys, each with any number of 32-bit ids: ids of one key form a chain.
struct U64Lists {
    U64Map last;                                             // key -> id added last
    std::vector<uint32_t> before;                            // id -> the one added before it under the same key
    void add(uint64_t k, uint32_t id) {
        if (before.size() <= id) before.resize(size_t(id) + 1);
        const uint64_t* p = last.find(k);
        before[id] = p ? static_cast<uint32_t>(*p) : UINT32_MAX;
        last.put(k, id);
    }
    void append(uint64_t k, std::vector<uint32_t>& out) const {
        const uint64_t* p = last.find(k);
        for (uint32_t id = p ? static_cast<uint32_t>(*p) : UINT32_MAX; id != UINT32_MAX; id = before[id]) out.push_back(id);
    }
};

struct FileCloser { void operator()(FILE* f) const { std::fclose(f); } };

// Bounded-RAM Barcode-Hash Sharded Accumulator:
//   - Keeps records in RAM for small runs (<= spill_threshold, default 4M mapped reads = 128 MB -> zero disk overhead!)
//   - Automatically spills to 32 RAII barcode-hash binary shard files in $TMPDIR for 50M-2B read datasets (bounded spill memory)
class MoleculeRun {
    static_assert(std::is_trivially_copyable_v<PackedRec>);
    size_t rows;
    uint8_t first[sizeof(PackedRec)]{}, column[sizeof(PackedRec)]{};
    unsigned width = 0;
    std::vector<uint8_t> bytes;
public:
    explicit MoleculeRun(const std::vector<PackedRec>& batch) : rows(batch.size()) {
        if (!rows) return;
        std::memcpy(first, &batch.front(), sizeof(first));
        uint8_t diff[sizeof(PackedRec)]{};
        for (const auto& row : batch) {
            const auto* p = reinterpret_cast<const uint8_t*>(&row);
            for (unsigned j = 0; j < sizeof(first); ++j) diff[j] |= p[j] ^ first[j];
        }
        for (unsigned j = 0; j < sizeof(first); ++j) if (diff[j]) column[width++] = j;
        bytes.resize(rows * width);
        size_t i = 0;
        for (const auto& row : batch) {
            const auto* p = reinterpret_cast<const uint8_t*>(&row);
            for (unsigned j = 0; j < width; ++j) bytes[i++] = p[column[j]];
        }
    }
    size_t size() const { return rows; }
    void append(std::vector<PackedRec>& dst) const {
        const size_t start = dst.size();
        dst.resize(start + rows);
        size_t i = 0;
        for (size_t r = start; r < dst.size(); ++r) {
            auto* p = reinterpret_cast<uint8_t*>(&dst[r]);
            std::memcpy(p, first, sizeof(first));
            for (unsigned j = 0; j < width; ++j) p[column[j]] = bytes[i++];
        }
    }
};


struct MolAccumulator {
    static constexpr uint32_t N_SHARDS = 32;

    std::vector<std::string> cb_fallback_pool;
    std::unordered_map<std::string, uint64_t> cb_fallback_map;
    std::vector<std::string> umi_fallback_pool;
    std::unordered_map<std::string, uint64_t> umi_fallback_map;

    // Compact global barcode counts (~24 B per distinct CB) + 64-byte exact UMI base composition for Rényi-2 M_eff
    std::unordered_map<uint64_t, uint64_t> cb_counts;
    std::unordered_map<uint64_t, uint64_t> cb_counts_sh[N_SHARDS];
    void merge_shard_cb_counts() {
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            if (cb_counts_sh[sh].empty()) continue;
            for (const auto& [pk, cnt] : cb_counts_sh[sh]) cb_counts[pk] += cnt;
            cb_counts_sh[sh].clear();
        }
    }
    uint64_t umi_base_cnt[4] = {0, 0, 0, 0};
    uint64_t umi_len_sum = 0;
    uint64_t umi_n_obs = 0;
    size_t min_umi_len = SIZE_MAX;
    size_t max_umi_len = 0;

    struct GeneEqKey {
        std::vector<uint32_t> genes;
        std::vector<uint8_t> masks;
        std::vector<uint8_t> weights;
        bool operator==(const GeneEqKey& o) const {
            return genes == o.genes && masks == o.masks && weights == o.weights;
        }
    };
    struct GeneEqKeyHash {
        size_t operator()(const GeneEqKey& k) const noexcept {
            uint64_t h = 0xcbf29ce484222325ULL;
            for (uint32_t x : k.genes) { h ^= x; h *= 0x100000001b3ULL; }
            h ^= 0x9e3779b97f4a7c15ULL;
            for (uint8_t x : k.masks) { h ^= x; h *= 0x100000001b3ULL; }
            for (uint8_t x : k.weights) { h ^= x; h *= 0x100000001b3ULL; }
            return static_cast<size_t>(h);
        }
    };
    struct GeneEqMeta {
        std::vector<uint8_t> masks;   // empty when single-gene (use rec.status())
        std::vector<uint8_t> weights; // empty when single-gene or all-255
    };
    std::vector<std::vector<uint32_t>> gene_eq_pool;
    std::vector<GeneEqMeta> gene_eq_meta;
    // gene_eq_meta stores per-gene splice masks & alignment likelihood weights (parallel to gene_eq_pool)
    std::unordered_map<GeneEqKey, uint32_t, GeneEqKeyHash> gene_eq_map;
    std::vector<uint32_t> single_gene_eq_id;

    std::vector<std::vector<uint32_t>> tx_eq_pool;
    std::unordered_map<std::vector<uint32_t>, uint32_t, VecU32Hash> tx_eq_map;
    std::vector<uint32_t> single_tx_eq_id;

    std::vector<PackedRec> shard_bufs[N_SHARDS];
    std::string shard_paths[N_SHARDS];
    FILE* shard_fps[N_SHARDS] = {nullptr};
    uint64_t shard_disk_recs[N_SHARDS] = {0};
    bool spilled = false;
    uint64_t total_recs = 0;
    uint64_t spill_threshold = 4000000ULL; // 4M records (~128 MB); overridable via VERNIER_SPILL_RECORDS
    std::string spill_prefix;

    MolAccumulator() {
        if (const char* env = std::getenv("VERNIER_SPILL_RECORDS")) {
            long long v = std::atoll(env);
            if (v > 0) spill_threshold = static_cast<uint64_t>(v);
        }
        const char* tmpd = std::getenv("VERNIER_TMPDIR");
        if (!tmpd || !tmpd[0]) tmpd = std::getenv("TMPDIR");
        if (!tmpd || !tmpd[0]) tmpd = "/tmp";
        spill_prefix = std::string(tmpd) + "/vernier_qspill_" + std::to_string(getpid()) + "_" +
                       std::to_string(reinterpret_cast<uintptr_t>(this));
    }

    ~MolAccumulator() { cleanup_spill(); }
    MolAccumulator(const MolAccumulator&) = delete;
    MolAccumulator& operator=(const MolAccumulator&) = delete;

    void cleanup_spill() {
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            if (shard_fps[sh]) { std::fclose(shard_fps[sh]); shard_fps[sh] = nullptr; }
            if (!shard_paths[sh].empty()) { std::remove(shard_paths[sh].c_str()); shard_paths[sh].clear(); }
        }
    }

    uint64_t encode_cb(const std::string& s) {
        uint64_t pk = 0;
        if (pack_dna_inline(s, pk)) return pk;
        auto [it, ins] = cb_fallback_map.emplace(s, (1ULL << 63) | static_cast<uint64_t>(cb_fallback_pool.size()));
        if (ins) cb_fallback_pool.push_back(s);
        return it->second;
    }

    uint64_t encode_umi(const std::string& s) {
        uint64_t pk = 0;
        if (pack_dna_inline(s, pk)) return pk;
        auto [it, ins] = umi_fallback_map.emplace(s, (1ULL << 63) | static_cast<uint64_t>(umi_fallback_pool.size()));
        if (ins) umi_fallback_pool.push_back(s);
        return it->second;
    }

    uint32_t intern_gene_eq_raw(
        const uint32_t* g_ptr, uint32_t g_len, uint8_t status,
        const uint8_t* gm_ptr, const uint8_t* gw_ptr
    ) {
        if (__builtin_expect(g_len == 1, 1)) {
            uint32_t g = g_ptr[0];
            if (__builtin_expect(g >= single_gene_eq_id.size(), 0)) single_gene_eq_id.resize(g + 1024, UINT32_MAX);
            uint32_t& id = single_gene_eq_id[g];
            if (__builtin_expect(id == UINT32_MAX, 0)) {
                id = static_cast<uint32_t>(gene_eq_pool.size());
                gene_eq_pool.push_back({g});
                gene_eq_meta.push_back({});
            }
            return id;
        }
        GeneEqKey key;
        key.genes.assign(g_ptr, g_ptr + g_len);
        if (gm_ptr) key.masks.assign(gm_ptr, gm_ptr + g_len);
        else key.masks.assign(g_len, static_cast<uint8_t>(1u << std::min<uint8_t>(2, status)));
        bool all_255 = true;
        if (gw_ptr) {
            for (uint32_t i = 0; i < g_len; ++i) if (gw_ptr[i] != 255) { all_255 = false; break; }
            if (!all_255) key.weights.assign(gw_ptr, gw_ptr + g_len);
        }
        auto [it, ins] = gene_eq_map.emplace(std::move(key), static_cast<uint32_t>(gene_eq_pool.size()));
        if (ins) {
            gene_eq_pool.push_back(it->first.genes);
            gene_eq_meta.push_back({it->first.masks, it->first.weights});
        }
        return it->second;
    }

    uint32_t intern_tx_eq_raw(const uint32_t* t_ptr, uint32_t t_len) {
        if (t_len == 0) return UINT32_MAX;
        if (t_len == 1) {
            uint32_t t = t_ptr[0];
            if (t >= single_tx_eq_id.size()) single_tx_eq_id.resize(t + 4096, UINT32_MAX);
            uint32_t& id = single_tx_eq_id[t];
            if (id == UINT32_MAX) { id = static_cast<uint32_t>(tx_eq_pool.size()); tx_eq_pool.push_back({t}); }
            return id;
        }
        std::vector<uint32_t> tv(t_ptr, t_ptr + t_len);
        auto [it, ins] = tx_eq_map.emplace(std::move(tv), static_cast<uint32_t>(tx_eq_pool.size()));
        if (ins) tx_eq_pool.push_back(it->first);
        return it->second;
    }

    uint32_t intern_gene_eq(
        const std::vector<uint32_t>& v,
        uint8_t status,
        const std::vector<uint8_t>* masks = nullptr,
        const std::vector<uint8_t>* weights = nullptr
    ) {
        if (v.size() == 1) {
            uint32_t g = v[0];
            if (g >= single_gene_eq_id.size()) single_gene_eq_id.resize(g + 1024, UINT32_MAX);
            uint32_t& id = single_gene_eq_id[g];
            if (id == UINT32_MAX) {
                id = static_cast<uint32_t>(gene_eq_pool.size());
                gene_eq_pool.push_back(v);
                gene_eq_meta.push_back({});
            }
            return id;
        }
        GeneEqKey key;
        key.genes = v;
        if (masks && masks->size() == v.size()) key.masks = *masks;
        else key.masks.assign(v.size(), static_cast<uint8_t>(1u << std::min<uint8_t>(2, status)));
        bool all_255 = true;
        if (weights && weights->size() == v.size()) {
            for (uint8_t w : *weights) if (w != 255) { all_255 = false; break; }
            if (!all_255) key.weights = *weights;
        }
        auto [it, ins] = gene_eq_map.emplace(std::move(key), static_cast<uint32_t>(gene_eq_pool.size()));
        if (ins) {
            gene_eq_pool.push_back(it->first.genes);
            gene_eq_meta.push_back({it->first.masks, it->first.weights});
        }
        return it->second;
    }

    uint32_t intern_tx_eq(const std::vector<uint32_t>& v) {
        if (v.empty()) return UINT32_MAX;
        if (v.size() == 1) {
            uint32_t t = v[0];
            if (t >= single_tx_eq_id.size()) single_tx_eq_id.resize(t + 4096, UINT32_MAX);
            uint32_t& id = single_tx_eq_id[t];
            if (id == UINT32_MAX) { id = static_cast<uint32_t>(tx_eq_pool.size()); tx_eq_pool.push_back(v); }
            return id;
        }
        auto [it, ins] = tx_eq_map.emplace(v, static_cast<uint32_t>(tx_eq_pool.size()));
        if (ins) tx_eq_pool.push_back(v);
        return it->second;
    }

    inline uint32_t shard_for(uint64_t cb_pk) const {
        uint64_t h = ((cb_pk >> 63) == 0) ? q_mix64(cb_pk) : q_fnv1a(cb_fallback_pool[static_cast<size_t>(cb_pk & 0x7FFFFFFFFFFFFFFFULL)]);
        return static_cast<uint32_t>(h) & (N_SHARDS - 1);
    }

    void flush_shard_to_disk(uint32_t sh) {
        if (!shard_fps[sh]) {
            shard_paths[sh] = spill_prefix + "_s" + std::to_string(sh) + ".bin";
            shard_fps[sh] = std::fopen(shard_paths[sh].c_str(), "wb");
            if (!shard_fps[sh]) throw std::runtime_error("Cannot open quantification spill shard: " + shard_paths[sh]);
        }
        if (!shard_bufs[sh].empty()) {
            size_t n = shard_bufs[sh].size();
            if (std::fwrite(shard_bufs[sh].data(), sizeof(PackedRec), n, shard_fps[sh]) != n)
                throw std::runtime_error("Disk write error on quantification spill shard (check TMPDIR space)");
            shard_disk_recs[sh] += n;
            shard_bufs[sh].clear();
        }
    }

    void trigger_spill() {
        if (spilled) return;
        spilled = true;
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            flush_shard_to_disk(sh);
            shard_bufs[sh].shrink_to_fit();
            shard_bufs[sh].reserve(4096);
        }
    }

    void finalize_writes() {
        if (!spilled) return;
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            flush_shard_to_disk(sh);
            if (shard_fps[sh]) {
                if (std::fclose(shard_fps[sh]) != 0) throw std::runtime_error("Failed closing quantification spill shard");
                shard_fps[sh] = nullptr;
            }
            shard_bufs[sh].clear();
            shard_bufs[sh].shrink_to_fit();
        }
    }

    void add(const std::string& cb, const std::string& umi,
             const std::vector<uint32_t>& genes, const std::vector<uint32_t>& txs,
             uint8_t status, float pep,
             const std::vector<uint8_t>* gene_masks = nullptr,
             const std::vector<uint8_t>* gene_weights = nullptr,
             uint16_t evidence = SourceTest::Evidence{}.bits()) {
        if (genes.empty()) return;
        uint64_t cb_pk = encode_cb(cb);
        uint64_t umi_pk = encode_umi(umi);
        uint32_t gid = intern_gene_eq(genes, status, gene_masks, gene_weights);
        uint32_t tid = intern_tx_eq(txs);
        cb_counts[cb_pk]++;
        if (!umi.empty()) {
            umi_n_obs++;
            umi_len_sum += umi.size();
            if (umi.size() < min_umi_len) min_umi_len = umi.size();
            if (umi.size() > max_umi_len) max_umi_len = umi.size();
            for (char c : umi) {
                switch (c) {
                    case 'A': case 'a': umi_base_cnt[0]++; break;
                    case 'C': case 'c': umi_base_cnt[1]++; break;
                    case 'G': case 'g': umi_base_cnt[2]++; break;
                    case 'T': case 't': case 'U': case 'u': umi_base_cnt[3]++; break;
                    default: break;
                }
            }
        }
        uint32_t sh = shard_for(cb_pk);
        shard_bufs[sh].push_back({cb_pk, umi_pk, gid, tid, PackedRec::with(status, evidence), pep});
        total_recs++;
        if (!spilled && total_recs >= spill_threshold) trigger_spill();
        else if (spilled && shard_bufs[sh].size() >= 8192) flush_shard_to_disk(sh);
    }

    // Run f(shard, records, n) over all raw records, several shards at a time, in pieces of a few MB.
    template <class F, class End>
    void for_each_raw_shard(int nt, F&& f, End&& on_end) const {
        (void)nt;
        std::exception_ptr err = nullptr;
        #pragma omp parallel num_threads(std::max(1, std::min<int>(nt, N_SHARDS)))
        {
            std::vector<PackedRec> buf;
            #pragma omp for schedule(dynamic, 1)
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                try {
                    if (!spilled) {
                        f(sh, shard_bufs[sh].data(), shard_bufs[sh].size());
                        on_end(sh);
                        continue;
                    }
                    if (shard_paths[sh].empty() || shard_disk_recs[sh] == 0) {
                        on_end(sh);
                        continue;
                    }
                    const std::unique_ptr<FILE, FileCloser> file(std::fopen(shard_paths[sh].c_str(), "rb"));
                    if (!file) throw std::runtime_error("Cannot open VERNIER raw spill shard for read: " + shard_paths[sh]);
                    if (buf.empty()) buf.resize(65536);
                    uint64_t left = shard_disk_recs[sh];
                    while (left > 0) {
                        const size_t n = std::fread(buf.data(), sizeof(PackedRec), static_cast<size_t>(std::min<uint64_t>(left, buf.size())), file.get());
                        if (n == 0) throw std::runtime_error("Truncated quantification spill shard read");
                        f(sh, buf.data(), n);
                        left -= n;
                    }
                    on_end(sh);
                } catch (...) {
                    #pragma omp critical(vernier_shard_err)
                    { if (!err) err = std::current_exception(); }
                }
            }
        }
        if (err) std::rethrow_exception(err);
    }
    template <class F>
    void for_each_raw_shard(int nt, F&& f) const {
        for_each_raw_shard(nt, std::forward<F>(f), [](uint32_t) {});
    }
    // Load all records of raw shard `sh` into `out` (zero-copy move if in-memory, fread if spilled)
    void read_raw_shard(uint32_t sh, std::vector<PackedRec>& out) const {
        if (!spilled) {
            out = shard_bufs[sh];
            return;
        }
        out.clear();
        if (shard_paths[sh].empty()) return;
        if (shard_disk_recs[sh] == 0) return;
        FILE* f = std::fopen(shard_paths[sh].c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open VERNIER raw spill shard for read: " + shard_paths[sh]);
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        size_t n = (sz > 0) ? (static_cast<size_t>(sz) / sizeof(PackedRec)) : 0;
        out.resize(n);
        if (n && std::fread(out.data(), sizeof(PackedRec), n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("Truncated quantification spill shard read");
        }
        std::fclose(f);
    }
};

struct CSRMatrix {
    uint32_t n_rows = 0;
    uint32_t n_cols = 0;
    std::vector<int64_t> indptr;
    std::vector<int32_t> indices;
    std::vector<float> data;
    void clear_and_free() {
        std::vector<int64_t>().swap(indptr);
        std::vector<int32_t>().swap(indices);
        std::vector<float>().swap(data);
        n_rows = n_cols = 0;
    }
};

struct QuantResult {
    std::vector<std::string> obs_names;
    std::vector<int64_t> obs_reads;
    std::vector<float> obs_umis;
    std::vector<int64_t> obs_genes;
    std::vector<float> obs_pep;
    std::vector<float> obs_p_cell;
    std::vector<uint8_t> obs_is_cell;

    CSRMatrix X_tot, X_spl, X_uns, X_amb, X_iso, X_internal;
    double quant_sec = 0.0;
    double umi_m_eff = 0.0;
    uint64_t unlike[3] = {0, 0, 0};                          // reads left out as another genome's, by splice status
    uint64_t unlike_reads() const { return unlike[0] + unlike[1] + unlike[2]; }
    uint64_t unlike_cells = 0;
    int64_t n_cells_called = 0;
    int64_t n_bc_merged = 0;
    int64_t n_oversaturated_entries = 0;
    bool used_disk_spill = false;
};

struct EqItem {
    std::vector<uint32_t> genes;
    double count;
    std::vector<float> weights; // optional per-gene likelihood weights (empty => all 1.0)
};

// Monotone SQUAREM Pure Per-Cell EM Solver with optional alignment likelihood weights
static inline void solve_cell_em_squarem(
    const std::vector<EqItem>& items_in,
    std::vector<std::pair<uint32_t, double>>& out_counts,
    std::unordered_map<uint32_t, double>& out_theta,
    double tol = 1e-3,
    int max_iter = 200,
    const std::vector<uint64_t>* lib_uniq_cells = nullptr,
    const std::vector<uint32_t>* gene_form = nullptr
) {
    out_counts.clear();
    out_theta.clear();
    if (items_in.empty()) return;

    bool all_unique = true;
    for (const auto& it : items_in) {
        if (it.genes.size() > 1) { all_unique = false; break; }
    }
    if (all_unique) {
        double tot = 0.0;
        for (const auto& it : items_in) tot += it.count;
        out_counts.reserve(items_in.size());
        for (const auto& it : items_in) {
            out_counts.push_back({it.genes[0], it.count});
            out_theta[it.genes[0]] = (tot > 0.0) ? (it.count / tot) : 0.0;
        }
        return;
    }

    std::vector<uint32_t> genes_set;
    genes_set.reserve(items_in.size() * 2);
    for (const auto& it : items_in) for (uint32_t g : it.genes) genes_set.push_back(g);
    std::sort(genes_set.begin(), genes_set.end());
    genes_set.erase(std::unique(genes_set.begin(), genes_set.end()), genes_set.end());
    const size_t G = genes_set.size();
    std::unordered_map<uint32_t, uint32_t> g2i;
    g2i.reserve(G * 2);
    for (size_t i = 0; i < G; ++i) g2i[genes_set[i]] = static_cast<uint32_t>(i);

    struct LocalEq { std::vector<uint32_t> idxs; std::vector<double> w; double c; };
    std::vector<LocalEq> items;
    items.reserve(items_in.size());
    double tot = 0.0;
    for (const auto& it : items_in) {
        std::vector<uint32_t> idxs; idxs.reserve(it.genes.size());
        for (uint32_t g : it.genes) idxs.push_back(g2i[g]);
        std::vector<double> wv;
        if (!it.weights.empty() && it.weights.size() == it.genes.size()) {
            wv.resize(it.weights.size());
            for (size_t j = 0; j < it.weights.size(); ++j) wv[j] = double(it.weights[j]);
        }
        items.push_back({std::move(idxs), std::move(wv), it.count});
        tot += it.count;
    }
    if (tot <= 0.0) return;

    std::vector<double> theta(G, 1.0 / double(G));
    // Zero-leakage unidentifiable-tie symmetry breaking:
    // Any equivalence component with cell-intrinsic unique evidence keeps uniform initialization (so pure EM
    // converges to exact 0.000% leakage onto unexpressed paralogs regardless of library prevalence).
    // Only unidentifiable pure-tie components (0 unique reads in this cell for any member) spanning distinct
    // genomic loci initialize proportionally to local whole-library unique-cell prevalence `1 + lib_uniq_cells[g]`.
    if (lib_uniq_cells != nullptr && !lib_uniq_cells->empty()) {
        std::vector<uint32_t> comp(G);
        for (size_t i = 0; i < G; ++i) comp[i] = static_cast<uint32_t>(i);
        auto find_c = [&](uint32_t x) {
            while (comp[x] != x) { comp[x] = comp[comp[x]]; x = comp[x]; }
            return x;
        };
        std::vector<uint8_t> has_uniq(G, 0);
        for (const auto& [idxs, wv, c] : items) {
            if (c <= 0.0 || idxs.empty()) continue;
            if (idxs.size() == 1) { has_uniq[idxs[0]] = 1; continue; }
            const uint32_t r0 = find_c(idxs[0]);
            for (size_t j = 1; j < idxs.size(); ++j) comp[find_c(idxs[j])] = r0;
        }
        std::vector<uint8_t> comp_has_uniq(G, 0), comp_multi_locus(G, 0);
        std::vector<uint32_t> comp_locus(G, UINT32_MAX);
        for (size_t i = 0; i < G; ++i) {
            const uint32_t r = find_c(static_cast<uint32_t>(i));
            if (has_uniq[i]) comp_has_uniq[r] = 1;
            if (gene_form && genes_set[i] < gene_form->size()) {
                const uint32_t loc = (*gene_form)[genes_set[i]] >> 1;
                if (comp_locus[r] == UINT32_MAX) comp_locus[r] = loc;
                else if (comp_locus[r] != loc) comp_multi_locus[r] = 1;
            } else {
                comp_multi_locus[r] = 1;
            }
        }
        std::vector<double> comp_reads(G, 0.0), raw_w(G, 1.0), comp_wsum(G, 0.0);
        for (const auto& [idxs, wv, c] : items) {
            if (c <= 0.0 || idxs.empty()) continue;
            comp_reads[find_c(idxs[0])] += c;
        }
        for (size_t i = 0; i < G; ++i) {
            const uint32_t r = find_c(static_cast<uint32_t>(i));
            const uint32_t g = genes_set[i];
            if (!comp_has_uniq[r] && comp_multi_locus[r] && g < lib_uniq_cells->size()) {
                raw_w[i] = 1.0 + double((*lib_uniq_cells)[g]);
            }
            comp_wsum[r] += raw_w[i];
        }
        double th_sum = 0.0;
        for (size_t i = 0; i < G; ++i) {
            const uint32_t r = find_c(static_cast<uint32_t>(i));
            theta[i] = (comp_wsum[r] > 0.0 && comp_reads[r] > 0.0)
                ? (comp_reads[r] * (raw_w[i] / comp_wsum[r]))
                : raw_w[i];
            th_sum += theta[i];
        }
        if (th_sum > 0.0) for (double& v : theta) v /= th_sum;
    }
    const double inv_denom = 1.0 / tot;

    auto loglik = [&](const std::vector<double>& th) -> double {
        double ll = 0.0;
        for (const auto& [idxs, wv, c] : items) {
            double s = 0.0;
            if (wv.empty()) { for (uint32_t k : idxs) s += th[k]; }
            else { for (size_t j = 0; j < idxs.size(); ++j) s += wv[j] * th[idxs[j]]; }
            ll += c * std::log(std::max(1e-300, s));
        }
        return ll;
    };

    auto em_step = [&](const std::vector<double>& th, std::vector<double>& dst) {
        dst.assign(G, 0.0);
        for (const auto& [idxs, wv, c] : items) {
            if (idxs.size() == 1) { dst[idxs[0]] += c; continue; }
            double s = 0.0;
            if (wv.empty()) {
                for (uint32_t k : idxs) s += th[k];
                if (s > 1e-300) {
                    double inv = c / s;
                    for (uint32_t k : idxs) dst[k] += th[k] * inv;
                } else {
                    double w = c / double(idxs.size());
                    for (uint32_t k : idxs) dst[k] += w;
                }
            } else {
                for (size_t j = 0; j < idxs.size(); ++j) s += wv[j] * th[idxs[j]];
                if (s > 1e-300) {
                    double inv = c / s;
                    for (size_t j = 0; j < idxs.size(); ++j) dst[idxs[j]] += (wv[j] * th[idxs[j]]) * inv;
                } else {
                    double ws = 0.0;
                    for (double x : wv) ws += x;
                    double inv = (ws > 1e-300) ? (c / ws) : (c / double(idxs.size()));
                    for (size_t j = 0; j < idxs.size(); ++j) dst[idxs[j]] += (ws > 1e-300 ? wv[j] : 1.0) * inv;
                }
            }
        }
        for (size_t i = 0; i < G; ++i) dst[i] *= inv_denom;
    };

    auto max_diff_mol = [&](const std::vector<double>& a, const std::vector<double>& b) -> double {
        double m = 0.0;
        for (size_t i = 0; i < G; ++i) m = std::max(m, std::abs(a[i] - b[i]) * tot);
        return m;
    };

    std::vector<double> t1(G), t2(G), tq(G), tq_em(G);
    for (int it = 0; it < max_iter; ++it) {
        em_step(theta, t1);
        if (max_diff_mol(t1, theta) < tol) { theta = t1; break; }
        em_step(t1, t2);
        if (max_diff_mol(t2, t1) < tol) { theta = t2; break; }
        double r2 = 0.0, v2 = 0.0;
        for (size_t i = 0; i < G; ++i) {
            double r = t1[i] - theta[i];
            double v = (t2[i] - t1[i]) - r;
            r2 += r * r; v2 += v * v;
        }
        const std::vector<double>* next_p = &t2;
        if (v2 > 1e-30) {
            double alpha = -std::sqrt(r2 / v2);
            if (alpha < -1.0) {
                alpha = std::max(alpha, -50.0);
                double sum_q = 0.0;
                for (size_t i = 0; i < G; ++i) {
                    double r = t1[i] - theta[i];
                    double v = (t2[i] - t1[i]) - r;
                    double q = std::max(0.0, theta[i] - 2.0 * alpha * r + alpha * alpha * v);
                    tq[i] = q; sum_q += q;
                }
                if (sum_q > 1e-12) {
                    double inv_q = 1.0 / sum_q;
                    for (size_t i = 0; i < G; ++i) tq[i] *= inv_q;
                    em_step(tq, tq_em);
                    if (loglik(tq_em) >= loglik(t2) - 1e-9) next_p = &tq_em;
                }
            }
        }
        if (max_diff_mol(*next_p, theta) < tol) { theta = *next_p; break; }
        theta = *next_p;
    }

    out_counts.reserve(G);
    out_theta.reserve(G * 2);
    for (size_t i = 0; i < G; ++i) {
        out_theta[genes_set[i]] = theta[i];
        double val = theta[i] * tot;
        if (val > 1e-9) out_counts.push_back({genes_set[i], val});
    }
}

// Helper: probe all 1-edit substitution neighbours of an inline 2-bit packed DNA key (3*L probes, ZERO heap alloc!)
template <typename Callback>
static inline void for_each_sub1_u64(uint64_t pk, Callback&& fn) {
    if ((pk >> 63) != 0) return;
    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
    for (size_t i = 0; i < L; ++i) {
        uint64_t sh = 2ULL * i;
        fn(pk ^ (1ULL << sh));
        fn(pk ^ (2ULL << sh));
        fn(pk ^ (3ULL << sh));
    }
}

// Helper: delete 1 base at position `pos` of an inline 2-bit packed DNA key (for variable-length long-read indel matching!)
static inline uint64_t del1_u64(uint64_t pk, size_t pos, size_t L) {
    uint64_t low_mask = (pos == 0) ? 0ULL : ((1ULL << (2ULL * pos)) - 1ULL);
    uint64_t low = pk & low_mask;
    uint64_t high = (pk & ((1ULL << 58) - 1ULL)) >> (2ULL * (pos + 1));
    return (uint64_t(L - 1) << 58) | low | (high << (2ULL * pos));
}

// Top-down acyclic cavity inversion for directional edit-1 star-collapse UMI saturation.
// Since r(c) = max(2, 2c - 1) > c strictly for all c >= 1, the survival dependency graph on the
// Hamming-1 graph is a strict DAG ordered by descending read count c:
//   s(c) = (1 - S_surv(max(2, 2c - 1)) * (k_nb / (3L)))^(3L),   S_surv(r) = sum_{k >= r} P_lam(k) * s(k)
// where P_lam is the compound-Poisson slot-count PMF computed via Panjer recursion from the empirical
// single-molecule PCR count PMF P_C, and k_nb = sum_j (1 - p_{2,j}) / p_{2,j} is the exact anisotropic
// Hamming-1 collision factor (equals 3L identically for uniform bases).
struct CavityInverter {
    bool valid = false;
    double u_peak = 0.0;
    double n_peak = 0.0;
    std::vector<double> u_tab;
    std::vector<double> n_tab;

    void fit(double m_eff, double L_umi, double k_nb, const uint64_t* pcr_hist, size_t max_c_in) {
        valid = false;
        u_tab.clear(); n_tab.clear();
        if (m_eff <= 100.0 || L_umi < 1.0) return;

        uint64_t tot_h = 0;
        size_t K_max = 0;
        for (size_t c = 1; c <= max_c_in; ++c) {
            tot_h += pcr_hist[c];
            if (pcr_hist[c] > 0) K_max = c;
        }
        if (tot_h < 20 || K_max == 0) return;

        std::vector<double> pc(K_max + 1, 0.0);
        double inv_th = 1.0 / double(tot_h);
        for (size_t c = 1; c <= K_max; ++c) pc[c] = double(pcr_hist[c]) * inv_th;

        const size_t C_max = std::min<size_t>(512, std::max<size_t>(64, K_max * 8));
        const double deg_geom = std::max(1.0, 3.0 * L_umi);
        const double aniso_scale = k_nb / deg_geom;
        std::vector<double> p_lam(C_max + 1, 0.0);
        std::vector<double> s_surv(C_max + 2, 0.0);

        auto eval_eu = [&](double lam) -> double {
            if (lam <= 0.0) return 0.0;
            // Panjer recursion for compound-Poisson PMF P_lam(c)
            p_lam[0] = std::exp(-std::min(lam, 100.0));
            double csum = p_lam[0];
            for (size_t c = 1; c <= C_max; ++c) {
                double acc = 0.0;
                size_t jlim = std::min(c, K_max);
                for (size_t j = 1; j <= jlim; ++j) {
                    if (pc[j] > 0.0) acc += double(j) * pc[j] * p_lam[c - j];
                }
                double v = (lam / double(c)) * acc;
                p_lam[c] = v;
                csum += v;
            }
            // Place truncated high-count tail above C_max (survives with probability ~1)
            s_surv[C_max + 1] = std::max(0.0, 1.0 - csum);
            for (size_t c = C_max; c >= 1; --c) {
                size_t r = std::max<size_t>(2, 2 * c - 1);
                double tail = (r <= C_max) ? s_surv[r] : s_surv[C_max + 1];
                double q_hit = std::clamp(tail * aniso_scale, 0.0, 1.0);
                double surv = std::pow(1.0 - q_hit, deg_geom);
                s_surv[c] = s_surv[c + 1] + p_lam[c] * surv;
            }
            return m_eff * s_surv[1];
        };

        // Golden-section search for the unimodal peak log(lam_peak) in [-10, 2.5]
        double lo = -10.0, hi = 2.5;
        constexpr double PHI = 0.6180339887498949;
        double x1 = hi - PHI * (hi - lo);
        double x2 = lo + PHI * (hi - lo);
        double f1 = eval_eu(std::exp(x1));
        double f2 = eval_eu(std::exp(x2));
        for (int it = 0; it < 40; ++it) {
            if (f1 < f2) {
                lo = x1; x1 = x2; f1 = f2;
                x2 = lo + PHI * (hi - lo);
                f2 = eval_eu(std::exp(x2));
            } else {
                hi = x2; x2 = x1; f2 = f1;
                x1 = hi - PHI * (hi - lo);
                f1 = eval_eu(std::exp(x1));
            }
        }
        double lam_peak = std::exp(0.5 * (lo + hi));
        u_peak = eval_eu(lam_peak);
        n_peak = lam_peak * m_eff;
        if (u_peak <= 0.0) return;

        constexpr size_t N_PTS = 256;
        u_tab.reserve(N_PTS + 1);
        n_tab.reserve(N_PTS + 1);
        u_tab.push_back(0.0);
        n_tab.push_back(0.0);
        // Geometric grid starting at <= 0.5 / m_eff (below u = 1) so the correction vanishes
        // smoothly as u -> 0 without linear-interpolation inflation on sparse 10–12 bp UMIs.
        const double lam_min = std::min(lam_peak * 0.5, 0.5 / m_eff);
        const double log_min = std::log(std::max(1e-18, lam_min));
        const double log_max = std::log(std::max(lam_min * 1.0001, lam_peak));
        for (size_t i = 0; i < N_PTS; ++i) {
            double frac = double(i) / double(N_PTS - 1);
            double lam = std::exp(log_min + frac * (log_max - log_min));
            double eu = eval_eu(lam);
            if (eu > u_tab.back()) {
                u_tab.push_back(eu);
                n_tab.push_back(lam * m_eff);
            }
        }
        if (u_tab.back() < u_peak) {
            u_tab.push_back(u_peak);
            n_tab.push_back(n_peak);
        }
        valid = (u_tab.size() >= 2);
    }

    inline double invert(double u, bool& oversat) const {
        oversat = false;
        if (!valid || u <= 0.0) return u;
        if (u >= u_tab.back()) { oversat = true; return n_tab.back(); }
        auto it = std::upper_bound(u_tab.begin(), u_tab.end(), u);
        size_t hi = static_cast<size_t>(it - u_tab.begin());
        if (hi == 0) return u;
        size_t lo = hi - 1;
        double du = u_tab[hi] - u_tab[lo];
        if (du <= 1e-18) return n_tab[lo];
        double alpha = (u - u_tab[lo]) / du;
        return n_tab[lo] + alpha * (n_tab[hi] - n_tab[lo]);
    }
};


// =============================================================================
// Stage 6: Exact Two-Sample Harmonic-M_eff Compositional Cell Caller
//   Tests every barcode i (raw integer molecule counts c_i, total u_i) against
//   the unbiased equal-barcode ambient pool p_amb = (1/|A|) sum_{j in A} c_j/u_j
//   with exact variance-matched harmonic effective pool size:
//     M_eff = |A|^2 / sum_{j in A} (1 / u_j)   (Var(p_amb[g]) = p_g(1-p_g)/M_eff)
//   and exact integer-molecule Good-Turing unseen mass pu_mol = N1_mol/(M_raw+1)
//   (continuous mass-conserving EM counts, zero ceil(v-0.5) paralog erasure, exact split-independent 1D Component B,
//   zero post-hoc p-value floor, zero knee branch):
//     (A) Exact 2-sample 2xG contingency-table G-test G^{(2)}_i comparing (c_i, u_i)
//         to (M_eff * p_amb, M_eff), calibrated by 2-sample (c*, A*) Monte Carlo.
//     (B) 31 canonical 5-fold cross-fits (80% train / 20% test) with depth-matched split-conformal guard, combined via Meinshausen-Meier-Buhlmann
//         (2009) 2 * median aggregation, disjoint ambient/high pools, collapsed
//         Good-Turing unseen category, exact 2-sample effective sample size
//         n_eff = u_i * M_eff_loo / (u_i + M_eff_loo) inside Lugannani-Rice
//         Saddlepoint, and 2-pass ambient refinement (zero iteration-parity 2-cycle).
//   Combined via Bonferroni-of-2 under Benjamini-Hochberg FDR control (alpha = 0.01).
// =============================================================================
static inline double comp_xlogx(double x) {
    return (x > 0.0) ? (x * std::log(x)) : 0.0;
}

// Poisson draws for a fixed list of means, sorted from large to small. Same algorithm and same use of the random stream as
// drawing std::poisson_distribution<int>(mean)(rng) for each mean in turn; the constants of each mean are computed once.
struct CompPoissonList {
    std::vector<std::poisson_distribution<int>::param_type> big;   // means >= 12: rejection sampling
    std::vector<uint64_t> zero;                                    // means < 12: the draw is 0 iff the raw random word <= zero
    std::vector<double> thr;                                       //             product-of-uniforms threshold exp(-mean)
    static inline double unit(uint64_t r) {                        // r / 2^64, rounded to nearest, kept below 1
        const double d = (r >> 56) ? 2.0 * double(static_cast<int64_t>((r >> 1) | (r & 1ULL))) : double(static_cast<int64_t>(r));
        const double x = d * 0x1p-64;
        return (x >= 1.0) ? 0x1.fffffffffffffp-1 : x;
    }
    void set(const std::vector<double>& p, double mult) {
        big.clear(); zero.clear(); thr.clear();
        size_t g = 0;
        for (; g < p.size() && mult * p[g] >= 12.0; ++g) big.emplace_back(mult * p[g]);
#if defined(__GLIBCXX__)
        zero.reserve(p.size() - g); thr.reserve(p.size() - g);
        for (; g < p.size(); ++g) {
            const double t = std::exp(-(mult * p[g]));
            uint64_t z = ~0ULL;
            if (t < 1.0) {
                z = static_cast<uint64_t>(t * 0x1p64);
                const uint64_t half = z >> 54;                     // up to half a unit in the last place rounds down to t
                z += half;
                while (unit(z) > t) --z;
                while (z != ~0ULL && unit(z + 1) <= t) ++z;
            }
            zero.push_back(z); thr.push_back(t);
        }
#else
        for (; g < p.size(); ++g) big.emplace_back(mult * p[g]);
#endif
    }
    template <typename F>
    inline void draw(std::mt19937_64& rng, F&& take) const {       // take(g, count) for every g in order
        size_t g = 0;
        for (; g < big.size(); ++g) take(g, std::poisson_distribution<int>(big[g])(rng));
        for (size_t j = 0; j < zero.size(); ++j, ++g) {
            const uint64_t r = rng();
            if (r <= zero[j]) { take(g, 0); continue; }
            double prod = unit(r);
            int x = 1;
            do { prod *= unit(rng()); ++x; } while (prod > thr[j]);
            take(g, x - 1);
        }
    }
};

// x log x for small integers, from the same expression as comp_xlogx.
struct CompXlogxTable {
    static constexpr int N = 8192;
    double v[N];
    CompXlogxTable() { for (int i = 0; i < N; ++i) v[i] = comp_xlogx(double(i)); }
    inline double operator()(int64_t x) const { return (x < N) ? v[x] : comp_xlogx(double(x)); }
};

struct CompAliasTable {
    int n = 0;
    std::vector<double> prob;
    std::vector<int> alias;
    void build(const std::vector<double>& p) {
        n = static_cast<int>(p.size());
        prob.assign(static_cast<size_t>(n), 0.0);
        alias.assign(static_cast<size_t>(n), 0);
        if (n == 0) return;
        std::vector<int> small, large;
        small.reserve(static_cast<size_t>(n));
        large.reserve(static_cast<size_t>(n));
        std::vector<double> sc(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            sc[static_cast<size_t>(i)] = p[static_cast<size_t>(i)] * double(n);
            (sc[static_cast<size_t>(i)] < 1.0 ? small : large).push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            int l = small.back(); small.pop_back();
            int g = large.back(); large.pop_back();
            prob[static_cast<size_t>(l)] = sc[static_cast<size_t>(l)];
            alias[static_cast<size_t>(l)] = g;
            sc[static_cast<size_t>(g)] = (sc[static_cast<size_t>(g)] + sc[static_cast<size_t>(l)]) - 1.0;
            (sc[static_cast<size_t>(g)] < 1.0 ? small : large).push_back(g);
        }
        for (int g : large) prob[static_cast<size_t>(g)] = 1.0;
        for (int l : small) prob[static_cast<size_t>(l)] = 1.0;
        cut.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const double t = std::ceil(prob[static_cast<size_t>(i)] * 4294967296.0);  // keep i iff the low word < t
            if (t >= 4294967296.0) { cut[static_cast<size_t>(i)] = {0xFFFFFFFFU, i}; continue; }
            cut[static_cast<size_t>(i)] = {static_cast<uint32_t>(std::max(0.0, t)), alias[static_cast<size_t>(i)]};
        }
        inv = ~0ULL / static_cast<uint64_t>(n) + 1ULL;
    }
    struct Cut { uint32_t below; int32_t other; };
    std::vector<Cut> cut;
    uint64_t inv = 0;                                              // for the remainder of a 32-bit word by n
    inline int sample(uint64_t& state) const {
        state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
        const uint64_t r = state * 2685821657736338717ULL;
#if defined(__SIZEOF_INT128__)
        const int i = (n > 1) ? static_cast<int>((static_cast<unsigned __int128>(inv * (r >> 32)) * static_cast<uint64_t>(n)) >> 64) : 0;
#else
        const int i = static_cast<int>((r >> 32) % static_cast<uint64_t>(n));
#endif
        const Cut c = cut[static_cast<size_t>(i)];
        return (static_cast<uint32_t>(r) < c.below) ? i : c.other;
    }
};

static inline double comp_gamma_sf(double k, double x) {
    if (x <= 0.0) return 1.0;
    if (k <= 0.0) return 0.0;
    const double lgk = std::lgamma(k);
    if (x < k + 1.0) {
        double ap = k, sum = 1.0 / k, del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0; del *= x / ap; sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        return std::clamp(1.0 - sum * std::exp(-x + k * std::log(x) - lgk), 0.0, 1.0);
    }
    double b = x + 1.0 - k, c = 1e30, d = 1.0 / b, h = d;
    for (int i = 1; i <= 400; ++i) {
        double an = -double(i) * (double(i) - k);
        b += 2.0;
        d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::clamp(std::exp(-x + k * std::log(x) - lgk) * h, 0.0, 1.0);
}

static inline double comp_shifted_gamma_sf(double x, double mu, double sd, double skew) {
    if (sd <= 1e-12) return (x > mu + 1e-12) ? 0.0 : 1.0;
    double z = (x - mu) / sd;
    if (skew < 0.05) return 0.5 * std::erfc(z * 0.7071067811865475244);
    double k = 4.0 / (skew * skew);
    double theta = 0.5 * skew * sd;
    double x0 = mu - k * theta;
    double xs = (x - x0) / theta;
    if (xs <= 0.0) return 1.0;
    return comp_gamma_sf(k, xs);
}

static inline void comp_bh_fdr(const std::vector<double>& pvals, std::vector<double>& qvals) {
    const size_t n = pvals.size();
    qvals.assign(n, 1.0);
    std::vector<size_t> pord(n);
    std::iota(pord.begin(), pord.end(), 0);
    std::stable_sort(pord.begin(), pord.end(), [&](size_t a, size_t b) { return pvals[a] < pvals[b]; });
    double run_min = 1.0;
    for (int64_t r = static_cast<int64_t>(n) - 1; r >= 0; --r) {
        double v = pvals[pord[static_cast<size_t>(r)]] * (double(n) / double(r + 1));
        if (v < run_min) run_min = v;
        qvals[pord[static_cast<size_t>(r)]] = std::min(1.0, run_min);
    }
}

static inline void comp_bh_fdr_pos(const std::vector<double>& pvals, std::vector<double>& qvals, const std::vector<double>& u) {
    const size_t n = pvals.size();
    qvals.assign(n, 1.0);
    std::vector<size_t> pord;
    pord.reserve(n);
    for (size_t i = 0; i < n; ++i) if (u[i] > 0.0) pord.push_back(i);
    const size_t m = pord.size();
    if (m == 0) return;
    std::stable_sort(pord.begin(), pord.end(), [&](size_t a, size_t b) { return pvals[a] < pvals[b]; });
    double run_min = 1.0;
    for (int64_t r = static_cast<int64_t>(m) - 1; r >= 0; --r) {
        double v = pvals[pord[static_cast<size_t>(r)]] * (double(m) / double(r + 1));
        if (v < run_min) run_min = v;
        qvals[pord[static_cast<size_t>(r)]] = std::min(1.0, run_min);
    }
}

struct CompExact2SampleSaddle {
    std::vector<double> p, w;
    double mu1 = 0.0, var1 = 1e-12, w_max = 0.0, p_at_max = 0.0;
    std::vector<double> t_g, k_g, kp_g, kpp_g;
    std::vector<std::pair<double, double>> w_sorted;
    std::vector<double> tail1;

    void build(const std::vector<double>& probs, const std::vector<double>& weights, int n_threads = 1) {
        (void)n_threads;
        p.clear(); w.clear();
        std::vector<std::pair<double, double>> wp;
        wp.reserve(probs.size());
        for (size_t g = 0; g < probs.size(); ++g) {
            if (probs[g] > 0.0) wp.push_back({weights[g], probs[g]});
        }
        const size_t G = wp.size();
        if (G == 0) return;
        std::sort(wp.begin(), wp.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        w.resize(G); p.resize(G);
        for (size_t i = 0; i < G; ++i) { w[i] = wp[i].first; p[i] = wp[i].second; }
        mu1 = 0.0; w_max = w[0];
        for (size_t i = 0; i < G; ++i) {
            mu1 += p[i] * w[i];
            if (w[i] > w_max) w_max = w[i];
        }
        var1 = 0.0; p_at_max = 0.0;
        for (size_t i = 0; i < G; ++i) {
            double d = w[i] - mu1;
            var1 += p[i] * d * d;
            if (w[i] >= w_max - 1e-12) p_at_max += p[i];
        }
        if (var1 < 1e-12) var1 = 1e-12;

        w_sorted.resize(G);
        for (size_t i = 0; i < G; ++i) w_sorted[i] = {w[i], p[i]};
        std::sort(w_sorted.begin(), w_sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        tail1.resize(G);
        double acc = 0.0;
        for (int64_t i = static_cast<int64_t>(G) - 1; i >= 0; --i) {
            acc += w_sorted[static_cast<size_t>(i)].second;
            tail1[static_cast<size_t>(i)] = std::min(1.0, acc);
        }

        const double scale = 1.0 / std::sqrt(var1);
        constexpr int N_GRID = 128;
        std::vector<double> tv(N_GRID + 1, 0.0), kv(N_GRID + 1, 0.0), kpv(N_GRID + 1, 0.0), kppv(N_GRID + 1, 0.0);
        std::vector<uint8_t> ok(N_GRID + 1, 0);
        #pragma omp parallel for schedule(static) num_threads(std::max(1, n_threads))
        for (int i = 0; i <= N_GRID; ++i) {
            double frac = double(i) / double(N_GRID);
            double t = (i == 0) ? 0.0 : (40.0 * scale * (std::pow(1000.0, frac) - 1.0) / 999.0);
            double mx = -1e300;
            for (size_t j = 0; j < G; ++j) { double v = t * w[j]; if (v > mx) mx = v; }
            double z0 = 0.0, z1 = 0.0, z2 = 0.0;
            for (size_t j = 0; j < G; ++j) {
                double e = p[j] * std::exp(t * w[j] - mx);
                z0 += e; z1 += e * w[j]; z2 += e * w[j] * w[j];
            }
            if (z0 <= 0.0) continue;
            double k = mx + std::log(z0);
            double kp = z1 / z0;
            double kpp = std::max(1e-15, (z2 / z0) - kp * kp);
            tv[static_cast<size_t>(i)] = t;
            kv[static_cast<size_t>(i)] = k;
            kpv[static_cast<size_t>(i)] = kp;
            kppv[static_cast<size_t>(i)] = kpp;
            ok[static_cast<size_t>(i)] = 1;
        }
        t_g.clear(); k_g.clear(); kp_g.clear(); kpp_g.clear();
        for (int i = 0; i <= N_GRID; ++i) {
            if (!ok[static_cast<size_t>(i)]) break;
            if (!kp_g.empty() && kpv[static_cast<size_t>(i)] <= kp_g.back() + 1e-12) continue;
            t_g.push_back(tv[static_cast<size_t>(i)]);
            k_g.push_back(kv[static_cast<size_t>(i)]);
            kp_g.push_back(kpv[static_cast<size_t>(i)]);
            kpp_g.push_back(kppv[static_cast<size_t>(i)]);
        }
    }

    inline double sf(double u_i, double M_eff_loo, double xbar, double pu_unseen = 0.0) const {
        if (w_sorted.empty() || u_i <= 0.0 || M_eff_loo <= 1.0) return 1.0;
        const double n_eff = (u_i * M_eff_loo) / (u_i + M_eff_loo);
        if (xbar <= mu1) return 0.5 * std::erfc((xbar - mu1) * std::sqrt(n_eff / (2.0 * var1)));
        if (u_i <= 1.01) {
            auto it = std::lower_bound(w_sorted.begin(), w_sorted.end(), std::make_pair(xbar - 1e-12, -1.0));
            double t_mass = (it == w_sorted.end()) ? p_at_max : tail1[static_cast<size_t>(it - w_sorted.begin())];
            return std::clamp(std::max(pu_unseen, (1.0 + t_mass * M_eff_loo) / (1.0 + M_eff_loo)), 0.0, 1.0);
        }
        if (xbar >= w_max - 1e-12 || kp_g.size() < 2) {
            double pm = std::max(1.0 / (1.0 + M_eff_loo), p_at_max);
            return std::pow(pm, n_eff);
        }
        auto ub = std::lower_bound(kp_g.begin(), kp_g.end(), xbar);
        size_t idx = static_cast<size_t>(ub - kp_g.begin());
        if (idx == 0) return 0.5;
        if (idx >= kp_g.size()) {
            size_t last = kp_g.size() - 1;
            double ex = n_eff * (k_g[last] - t_g[last] * xbar);
            return (ex < -700.0) ? 0.0 : std::min(1.0, std::exp(ex));
        }
        double f = (xbar - kp_g[idx - 1]) / std::max(1e-15, kp_g[idx] - kp_g[idx - 1]);
        double t = (1.0 - f) * t_g[idx - 1] + f * t_g[idx];
        double k = (1.0 - f) * k_g[idx - 1] + f * k_g[idx];
        double kpp = (1.0 - f) * kpp_g[idx - 1] + f * kpp_g[idx];
        double r2 = std::max(0.0, 2.0 * n_eff * (t * xbar - k));
        if (r2 < 1e-10) return 0.5 * std::erfc((xbar - mu1) * std::sqrt(n_eff / (2.0 * var1)));
        double ww = std::sqrt(r2);
        double uu = t * std::sqrt(n_eff * kpp);
        double phi = 0.3989422804014327 * std::exp(-0.5 * ww * ww);
        double tail = 0.5 * std::erfc(ww * 0.7071067811865475244);
        double corr = (uu > 1e-9 && ww > 1e-9) ? (phi * (1.0 / uu - 1.0 / ww)) : 0.0;
        double pv = tail + corr;
        if (!std::isfinite(pv) || pv < 0.0) pv = tail;
        return std::clamp(pv, 0.0, 1.0);
    }
};

static inline void comp_build_eqbc_ambient(
    const std::vector<size_t>& idxs,
    const std::vector<uint8_t>& amb,
    const std::vector<size_t>& indptr,
    const std::vector<uint32_t>& indices,
    const std::vector<double>& data,
    const std::vector<double>& u,
    const std::vector<double>& All_raw,
    size_t n_genes,
    std::vector<double>& p_out,
    double& out_n_bc,
    double& out_sum_inv_u,
    double& out_M_eff,
    double& out_pu_mol
) {
    std::vector<double> g_eq(n_genes, 0.0);
    std::vector<double> g_mol(n_genes, 0.0);
    double n_bc = 0.0, sum_inv_u = 0.0, M_raw = 0.0;
    for (size_t i : idxs) if (amb[i] && u[i] > 0.0) {
        double inv_u = 1.0 / u[i];
        n_bc += 1.0;
        sum_inv_u += inv_u;
        M_raw += u[i];
        for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            uint32_t g = indices[k];
            g_eq[g] += data[k] * inv_u;
            g_mol[g] += data[k];
        }
    }
    out_n_bc = n_bc;
    out_sum_inv_u = sum_inv_u;
    out_M_eff = (sum_inv_u > 0.0) ? ((n_bc * n_bc) / sum_inv_u) : 0.0;
    p_out.assign(n_genes, 0.0);
    out_pu_mol = 0.0;
    if (n_bc <= 0.0 || M_raw <= 0.0) return;

    double n1 = 0.0;
    int64_t n0 = 0, n_act = 0;
    for (size_t g = 0; g < n_genes; ++g) if (All_raw[g] > 0.0) {
        n_act++;
        if (g_mol[g] > 0.0 && g_mol[g] <= 1.0 + 1e-6) n1 += g_mol[g];
        else if (g_mol[g] <= 0.0) n0++;
    }
    double pu = 0.0;
    if (n0 > 0) {
        if (n1 > 0.0) pu = std::min(1.0, n1 / (M_raw + 1.0));
        else pu = double(n0) / (M_raw + double(std::max<int64_t>(1, n_act)));
    }
    out_pu_mol = pu;
    const double inv_n = 1.0 / n_bc;
    const double inv_n0 = (n0 > 0) ? (pu / double(n0)) : 0.0;
    double psum = 0.0;
    for (size_t g = 0; g < n_genes; ++g) if (All_raw[g] > 0.0) {
        p_out[g] = (g_eq[g] > 0.0) ? ((1.0 - pu) * (g_eq[g] * inv_n)) : inv_n0;
        psum += p_out[g];
    }
    if (psum > 0.0) {
        double inv_s = 1.0 / psum;
        for (double& v : p_out) v *= inv_s;
    }
}

static inline int64_t call_cells_dm_gtest_csr(
    size_t n_obs,
    size_t n_genes,
    const int64_t* csr_indptr,
    const int32_t* csr_indices,
    const float* csr_data,
    std::vector<float>& out_p_cell,
    std::vector<uint8_t>& out_is_cell,
    int n_threads = 1,
    double fdr_alpha = 0.01,
    int n_mc = 2048,
    uint64_t mc_seed = 42ULL,
    const uint64_t* obs_hashes = nullptr
) {
    out_p_cell.assign(n_obs, 0.0f);
    out_is_cell.assign(n_obs, 0);
    if (n_obs == 0 || n_genes == 0) return 0;

    const int nt = std::max(1, n_threads);
    (void)nt;
    const int n_rep = std::max(64, std::min(n_mc, 2048));

    // Exact continuous EM molecule counts (zero ceil(v-0.5) paralog erasure; bit-identical on integer counts)
    std::vector<size_t> indptr(n_obs + 1, 0);
    std::vector<uint32_t> indices;
    std::vector<double> data;
    const size_t est_nnz = static_cast<size_t>(std::max<int64_t>(0, csr_indptr[n_obs]));
    indices.reserve(est_nnz);
    data.reserve(est_nnz);
    std::vector<double> u(n_obs, 0.0);
    std::vector<double> All_raw(n_genes, 0.0);
    std::vector<uint64_t> row_hash(n_obs, 0ULL);
    int u_max = 0;

    std::vector<std::pair<uint32_t, double>> row_buf;
    for (size_t i = 0; i < n_obs; ++i) {
        const size_t row_start = indices.size();
        indptr[i] = row_start;
        bool canonical = true;
        uint32_t prev_g = 0;
        for (int64_t k = csr_indptr[i]; k < csr_indptr[i + 1]; ++k) {
            float fv = csr_data[k];
            if (!std::isfinite(fv) || !(fv > 0.0f)) continue;
            int32_t raw_g = csr_indices[k];
            if (raw_g < 0 || static_cast<size_t>(raw_g) >= n_genes) continue;
            uint32_t g = static_cast<uint32_t>(raw_g);
            if (indices.size() > row_start && g <= prev_g) canonical = false;
            prev_g = g;
            indices.push_back(g);
            data.push_back(double(fv));
        }
        if (!canonical) {
            const size_t row_end = indices.size();
            row_buf.clear();
            row_buf.reserve(row_end - row_start);
            for (size_t p = row_start; p < row_end; ++p) row_buf.emplace_back(indices[p], data[p]);
            std::sort(row_buf.begin(), row_buf.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            size_t w = row_start;
            for (const auto& kv : row_buf) {
                if (w > row_start && indices[w - 1] == kv.first) {
                    data[w - 1] += kv.second;
                } else {
                    indices[w] = kv.first;
                    data[w] = kv.second;
                    ++w;
                }
            }
            indices.resize(w);
            data.resize(w);
        }
        int64_t ui_q = 0;
        double ui_big = 0.0;
        bool use_big = false;
        uint64_t h = 14695981039346656037ULL;
        for (size_t p = row_start; p < indices.size(); ++p) {
            uint32_t g = indices[p];
            double c = data[p];
            if (!obs_hashes) {
                float fv = static_cast<float>(c);
                uint32_t fbits = 0;
                std::memcpy(&fbits, &fv, sizeof(uint32_t));
                h ^= (static_cast<uint64_t>(g) << 32) ^ static_cast<uint64_t>(fbits);
                h *= 1099511628211ULL;
            }
            if (!use_big && c < 1e10 && std::abs(ui_q) < 4000000000000000000LL) {
                ui_q += std::llround(c * 1048576.0);
            } else {
                if (!use_big) { ui_big = double(ui_q) * (1.0 / 1048576.0); use_big = true; }
                ui_big += c;
            }
            All_raw[g] += c;
        }
        double ui = use_big ? ui_big : (double(ui_q) * (1.0 / 1048576.0));
        u[i] = ui;
        row_hash[i] = obs_hashes ? obs_hashes[i] : h;
        int ui_i = static_cast<int>(std::llround(ui));
        if (ui_i > u_max) u_max = ui_i;
    }
    indptr[n_obs] = indices.size();
    if (u_max <= 0) return 0;

    // Canonical barcode order for bit-exact floating-point summation invariance under row permutation
    std::vector<size_t> ord(n_obs);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (u[a] != u[b]) return u[a] < u[b];
        return row_hash[a] < row_hash[b];
    });
    size_t pos0 = 0;
    while (pos0 < n_obs && u[ord[pos0]] <= 0.0) ++pos0;
    const size_t n_pos = n_obs - pos0;
    if (n_pos == 0) return 0;
    if (n_pos < 20 || n_genes < 2) {
        for (size_t oi = pos0; oi < n_obs; ++oi) {
            out_p_cell[ord[oi]] = 1.0f;
            out_is_cell[ord[oi]] = 1;
        }
        return static_cast<int64_t>(n_pos);
    }
    const double u_med = u[ord[pos0 + n_pos / 2]];

    // =========================================================================
    // Component A: Exact 2-Sample 2xG Contingency-Table G-Test (Harmonic M_eff)
    // =========================================================================
    std::vector<uint8_t> amb_a(n_obs, 0), prev_called_a(n_obs, 0);
    for (size_t i = 0; i < n_obs; ++i) if (u[i] > 0.0 && u[i] <= u_med) amb_a[i] = 1;
    std::vector<double> pvals_a(n_obs, 1.0), qvals_a(n_obs, 1.0);

    for (int it = 0; it < 2; ++it) {
        std::vector<double> p_amb;
        double n_bc = 0.0, s_inv_u = 0.0, M_eff = 0.0, pu_mol = 0.0;
        comp_build_eqbc_ambient(ord, amb_a, indptr, indices, data, u, All_raw, n_genes, p_amb, n_bc, s_inv_u, M_eff, pu_mol);
        if (M_eff < 10.0) break;

        std::vector<double> A_eff(n_genes, 0.0);
        const double mean_sc = M_eff / std::max(1.0, n_bc);
        for (size_t i : ord) if (amb_a[i] && u[i] > 0.0) {
            double sc = mean_sc / double(u[i]);
            for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) A_eff[indices[k]] += double(data[k]) * sc;
        }

        std::vector<double> G2_obs(n_obs, 0.0);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (size_t i = 0; i < n_obs; ++i) {
            double ui = u[i];
            if (ui <= 0.0) continue;
            double n_loo = amb_a[i] ? (n_bc - 1.0) : n_bc;
            double siu_loo = amb_a[i] ? (s_inv_u - 1.0 / double(ui)) : s_inv_u;
            double M_loo = (siu_loo > 1e-12 && n_loo >= 2.0) ? ((n_loo * n_loo) / siu_loo) : 0.0;
            if (M_loo <= 2.0) continue;
            double sc_self = amb_a[i] ? (mean_sc / double(ui)) : 0.0;
            double renorm = amb_a[i] ? (M_loo / std::max(1e-9, M_eff - mean_sc)) : 1.0;
            double s = 0.0;
            for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                double cg = double(data[k]);
                double ag = std::max(0.0, (A_eff[indices[k]] - cg * sc_self) * renorm);
                s += comp_xlogx(cg) + comp_xlogx(ag) - comp_xlogx(cg + ag);
            }
            s -= (comp_xlogx(double(ui)) + comp_xlogx(M_loo) - comp_xlogx(double(ui) + M_loo));
            G2_obs[i] = std::max(0.0, 2.0 * s);
        }

        // De-bias Component A's simulation distribution via Kiefer-Wolfowitz (1956)
        // Poisson-mixture NPMLE on the ambient pool frequency-of-frequencies {(r, N_r)}
        // augmented with Chao1 unseen-gene count N_0 = ceil(c1^2 / (2*c2)).
        // Strictly invariant to adding/removing all-zero gene columns (no n_genes cap)
        // and deconvolves flat backgrounds even in the presence of dominant genes.
        std::vector<double> p_act;
        double M_sim_eff = M_eff;
        if (n_bc >= double(n_pos) - 0.5 && n_bc > 2.0) {
            double mean_inv_u = s_inv_u / n_bc;
            double siu_loo_avg = std::max(1e-12, s_inv_u - mean_inv_u);
            M_sim_eff = ((n_bc - 1.0) * (n_bc - 1.0)) / siu_loo_avg;
        }
        {
            std::vector<double> gm(n_genes, 0.0);
            double m_raw_a = 0.0;
            for (size_t i : ord) if (amb_a[i] && u[i] > 0.0) {
                m_raw_a += u[i];
                for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) gm[indices[k]] += data[k];
            }
            std::vector<int64_t> nz_gm;
            nz_gm.reserve(n_genes);
            int64_t c1 = 0, c2 = 0, gm_max = 0;
            for (size_t g = 0; g < n_genes; ++g) {
                if (gm[g] <= 0.0) continue;
                int64_t c = std::max<int64_t>(1, static_cast<int64_t>(std::llround(gm[g])));
                nz_gm.push_back(c);
                if (c == 1) c1++;
                else if (c == 2) c2++;
                if (c > gm_max) gm_max = c;
            }
            const size_t n_seen = nz_gm.size();
            size_t k_unseen = 0;
            if (c1 > 0 && m_raw_a > 0.0) {
                double chao = (c2 > 0)
                    ? (double(c1) * double(c1) / (2.0 * double(c2)))
                    : (0.5 * double(c1) * double(std::max<int64_t>(0, c1 - 1)));
                k_unseen = static_cast<size_t>(std::max(1.0, std::ceil(chao)));
                const size_t k_cap = std::max<size_t>(1000, static_cast<size_t>(m_raw_a) * 20);
                if (k_unseen > k_cap) k_unseen = k_cap;
            }
            const size_t s_hat = n_seen + k_unseen;
            if (s_hat >= 2 && m_raw_a > 0.0) {
                std::sort(nz_gm.begin(), nz_gm.end());
                std::vector<int64_t> uniq_r;
                std::vector<double> uniq_n;
                if (k_unseen > 0) { uniq_r.push_back(0); uniq_n.push_back(double(k_unseen)); }
                for (size_t i = 0; i < n_seen; ) {
                    size_t j = i + 1;
                    while (j < n_seen && nz_gm[j] == nz_gm[i]) ++j;
                    uniq_r.push_back(nz_gm[i]);
                    uniq_n.push_back(double(j - i));
                    i = j;
                }
                const size_t U = uniq_r.size();

                // Build log-spaced Poisson-rate support grid spanning [lam_min, gm_max] + exact bulk mean
                const double mean_gm = double(m_raw_a) / double(s_hat);
                const double lam_min = 0.25 * std::min(1.0, mean_gm);
                const double lam_max = std::max(double(gm_max), mean_gm + 1e-6);
                constexpr int M_GRID = 64;
                std::vector<double> grid_lam;
                grid_lam.reserve(M_GRID + 2);
                const double l0 = std::log(lam_min);
                const double l1 = std::log(lam_max);
                for (int m = 0; m < M_GRID; ++m) {
                    grid_lam.push_back(std::exp(l0 + (l1 - l0) * double(m) / double(M_GRID - 1)));
                }
                grid_lam.push_back(mean_gm);
                std::sort(grid_lam.begin(), grid_lam.end());
                const size_t M = grid_lam.size();

                // Precompute Poisson log-likelihood matrix L[u, m] = log Pois(r_u; lam_m)
                std::vector<double> log_lam(M), lfact(U);
                for (size_t m = 0; m < M; ++m) log_lam[m] = std::log(grid_lam[m]);
                for (size_t ui = 0; ui < U; ++ui) lfact[ui] = std::lgamma(double(uniq_r[ui]) + 1.0);
                std::vector<double> lik(U * M, 0.0);
                for (size_t ui = 0; ui < U; ++ui) {
                    const double r = double(uniq_r[ui]);
                    double mx = -1e300;
                    for (size_t m = 0; m < M; ++m) {
                        double lv = r * log_lam[m] - grid_lam[m] - lfact[ui];
                        lik[ui * M + m] = lv;
                        if (lv > mx) mx = lv;
                    }
                    for (size_t m = 0; m < M; ++m) {
                        double d = lik[ui * M + m] - mx;
                        lik[ui * M + m] = (d > -700.0) ? std::exp(d) : 0.0;
                    }
                }

                // Kiefer-Wolfowitz NPMLE EM (40 iterations on strictly concave Poisson-mixture log-likelihood)
                std::vector<double> pi(M, 1.0 / double(M)), pi_new(M, 0.0);
                const double inv_s_hat = 1.0 / double(s_hat);
                for (int em = 0; em < 40; ++em) {
                    std::fill(pi_new.begin(), pi_new.end(), 0.0);
                    for (size_t ui = 0; ui < U; ++ui) {
                        const double* row = &lik[ui * M];
                        double denom = 0.0;
                        for (size_t m = 0; m < M; ++m) denom += pi[m] * row[m];
                        if (denom <= 0.0) continue;
                        double w_u = uniq_n[ui] / denom;
                        for (size_t m = 0; m < M; ++m) pi_new[m] += w_u * pi[m] * row[m];
                    }
                    double ps = 0.0;
                    for (size_t m = 0; m < M; ++m) { pi[m] = pi_new[m] * inv_s_hat; ps += pi[m]; }
                    if (ps > 0.0) { double inv = 1.0 / ps; for (double& v : pi) v *= inv; }
                }

                // Compute exact Bayes posterior mean lambda_hat(r_u) = E_G[lambda | gm = r_u]
                std::vector<double> post_lam(U, 0.0);
                double tot_lam = 0.0;
                for (size_t ui = 0; ui < U; ++ui) {
                    const double* row = &lik[ui * M];
                    double num = 0.0, den = 0.0;
                    for (size_t m = 0; m < M; ++m) {
                        double t = pi[m] * row[m];
                        den += t;
                        num += t * grid_lam[m];
                    }
                    post_lam[ui] = (den > 0.0) ? (num / den) : double(uniq_r[ui]);
                    tot_lam += uniq_n[ui] * post_lam[ui];
                }
                if (tot_lam > 0.0) {
                    const double inv_tot = 1.0 / tot_lam;
                    p_act.reserve(s_hat);
                    for (size_t ui = 0; ui < U; ++ui) {
                        double pv = post_lam[ui] * inv_tot;
                        if (pv > 0.0) p_act.insert(p_act.end(), static_cast<size_t>(uniq_n[ui]), pv);
                    }
                    std::sort(p_act.begin(), p_act.end(), std::greater<double>());
                }
            }
        }
        if (p_act.size() < 2) break;

        std::vector<int> grid;
        std::vector<uint8_t> has_u(static_cast<size_t>(std::min(u_max, 128)) + 1, 0);
        for (double xf : u) { int x = static_cast<int>(std::llround(xf)); if (x > 0 && x <= 128) has_u[static_cast<size_t>(x)] = 1; }
        for (size_t x = 1; x < has_u.size(); ++x) if (has_u[x]) grid.push_back(static_cast<int>(x));
        if (u_max > 128) {
            double l0 = std::log(128.0), l1 = std::log(double(u_max));
            for (int k = 1; k <= 40; ++k) {
                int v = static_cast<int>(std::round(std::exp(l0 + (l1 - l0) * double(k) / 40.0)));
                if (grid.empty() || v > grid.back()) grid.push_back(v);
            }
            if (grid.back() < u_max) grid.push_back(u_max);
        }

        CompAliasTable at;
        at.build(p_act);
        const int G_act = static_cast<int>(p_act.size());
        const int n_grid = static_cast<int>(grid.size());
        std::vector<std::vector<double>> sim_G(static_cast<size_t>(n_grid), std::vector<double>(static_cast<size_t>(n_rep), 0.0));
        int max_walk = 0;
        for (int gi = 0; gi < n_grid; ++gi) if (grid[static_cast<size_t>(gi)] <= 512) max_walk = grid[static_cast<size_t>(gi)];
        std::vector<int> d2g(static_cast<size_t>(max_walk + 1), -1);
        for (int gi = 0; gi < n_grid; ++gi) {
            if (grid[static_cast<size_t>(gi)] <= max_walk) d2g[static_cast<size_t>(grid[static_cast<size_t>(gi)])] = gi;
        }

        // Poisson constants: the ambient pool, and every depth so large that drawing gene by gene is cheaper than molecule by molecule
        static const CompXlogxTable xlogx;
        CompPoissonList pool_draw;
        pool_draw.set(p_act, M_sim_eff);
        std::vector<CompPoissonList> deep_draw(static_cast<size_t>(n_grid));
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
        for (int gi = 0; gi < n_grid; ++gi) {
            const int nu = grid[static_cast<size_t>(gi)];
            if (nu > max_walk && nu >= G_act / 2) deep_draw[static_cast<size_t>(gi)].set(p_act, double(nu));
        }

        #pragma omp parallel num_threads(nt)
        {
            std::vector<int> A_sim(static_cast<size_t>(G_act), 0), cnt(static_cast<size_t>(G_act), 0), touched;
            touched.reserve(static_cast<size_t>(std::max(max_walk, 1024)));
            #pragma omp for schedule(static)
            for (int r = 0; r < n_rep; ++r) {
                uint64_t seed_r = mc_seed ^ 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(r + 1 + it * 100003) * 0xbf58476d1ce4e5b9ULL);
                std::mt19937_64 prng(seed_r);
                int64_t M_sim = 0;
                pool_draw.draw(prng, [&](size_t g, int a) { A_sim[g] = a; M_sim += a; });
                if (M_sim < 2) M_sim = 2;
                if (max_walk > 0) {
                    double cur_sum = 0.0;
                    for (int t = 1; t <= max_walk; ++t) {
                        int g = at.sample(seed_r);
                        int oc = cnt[static_cast<size_t>(g)];
                        int nc = oc + 1;
                        if (oc == 0) touched.push_back(g);
                        cnt[static_cast<size_t>(g)] = nc;
                        const int ag = A_sim[static_cast<size_t>(g)];
                        double old_t = (oc > 0) ? (xlogx(oc) + xlogx(ag) - xlogx(int64_t(oc) + ag)) : 0.0;
                        double new_t = xlogx(nc) + xlogx(ag) - xlogx(int64_t(nc) + ag);
                        cur_sum += (new_t - old_t);
                        int gi = d2g[static_cast<size_t>(t)];
                        if (gi >= 0) {
                            double g2 = 2.0 * (cur_sum - (comp_xlogx(double(t)) + comp_xlogx(double(M_sim)) - comp_xlogx(double(t + M_sim))));
                            sim_G[static_cast<size_t>(gi)][static_cast<size_t>(r)] = std::max(0.0, g2);
                        }
                    }
                    for (int g : touched) cnt[static_cast<size_t>(g)] = 0;
                    touched.clear();
                }
                for (int gi = 0; gi < n_grid; ++gi) {
                    if (grid[static_cast<size_t>(gi)] <= max_walk) continue;
                    int nu = grid[static_cast<size_t>(gi)];
                    double s = 0.0;
                    if (nu < G_act / 2) {
                        for (int t = 0; t < nu; ++t) {
                            int g = at.sample(seed_r);
                            if (cnt[static_cast<size_t>(g)] == 0) touched.push_back(g);
                            cnt[static_cast<size_t>(g)]++;
                        }
                        for (int g : touched) {
                            const int cg = cnt[static_cast<size_t>(g)], ag = A_sim[static_cast<size_t>(g)];
                            s += xlogx(cg) + xlogx(ag) - xlogx(int64_t(cg) + ag);
                            cnt[static_cast<size_t>(g)] = 0;
                        }
                        touched.clear();
                    } else {
                        int64_t nu_act = 0;
                        deep_draw[static_cast<size_t>(gi)].draw(prng, [&](size_t g, int c) {
                            if (c > 0) {
                                nu_act += c;
                                const int ag = A_sim[g];
                                s += xlogx(c) + xlogx(ag) - xlogx(int64_t(c) + ag);
                            }
                        });
                        nu = static_cast<int>(std::max<int64_t>(1, nu_act));
                    }
                    double g2 = 2.0 * (s - (comp_xlogx(double(nu)) + comp_xlogx(double(M_sim)) - comp_xlogx(double(nu + M_sim))));
                    sim_G[static_cast<size_t>(gi)][static_cast<size_t>(r)] = std::max(0.0, g2);
                }
            }
        }

        std::vector<double> mc_mu(static_cast<size_t>(n_grid), 0.0);
        std::vector<double> mc_sd(static_cast<size_t>(n_grid), 1.0);
        std::vector<double> mc_sk(static_cast<size_t>(n_grid), 0.0);
        for (int gi = 0; gi < n_grid; ++gi) {
            auto& v = sim_G[static_cast<size_t>(gi)];
            std::sort(v.begin(), v.end());
            double inv_m = 1.0 / double(v.size()), mu = 0.0, m2 = 0.0, m3 = 0.0;
            for (double x : v) mu += x;
            mu *= inv_m;
            for (double x : v) { double d = x - mu; m2 += d * d; m3 += d * d * d; }
            double sd = std::sqrt(std::max(1e-12, m2 * inv_m));
            double sk = (m2 > 1e-12) ? ((m3 * inv_m) / (sd * sd * sd)) : 0.0;
            mc_mu[static_cast<size_t>(gi)] = mu;
            mc_sd[static_cast<size_t>(gi)] = sd;
            mc_sk[static_cast<size_t>(gi)] = std::max(0.0, sk);
        }

        pvals_a.assign(n_obs, 1.0);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (size_t i = 0; i < n_obs; ++i) {
            double ni_f = u[i];
            if (ni_f <= 0.0) continue;
            int ni = std::max(1, static_cast<int>(std::llround(ni_f)));
            if (ni <= max_walk && d2g[static_cast<size_t>(ni)] >= 0) {
                int gi = d2g[static_cast<size_t>(ni)];
                const auto& ts = sim_G[static_cast<size_t>(gi)];
                auto lb = std::lower_bound(ts.begin(), ts.end(), G2_obs[i] - 1e-12);
                int ge = static_cast<int>(ts.end() - lb);
                double p_mc = (1.0 + double(ge)) / double(ts.size() + 1);
                if (ge > 0 || ni_f <= 1.01) pvals_a[i] = p_mc;
                else pvals_a[i] = std::min(p_mc, comp_shifted_gamma_sf(G2_obs[i], mc_mu[static_cast<size_t>(gi)], mc_sd[static_cast<size_t>(gi)], mc_sk[static_cast<size_t>(gi)]));
            } else {
                auto ub = std::lower_bound(grid.begin(), grid.end(), ni);
                int g1 = static_cast<int>(std::min<ptrdiff_t>(n_grid - 1, ub - grid.begin()));
                int g0 = std::max(0, g1 - 1);
                double w_i = (grid[static_cast<size_t>(g1)] == grid[static_cast<size_t>(g0)]) ? 0.0
                    : double(ni - grid[static_cast<size_t>(g0)]) / double(grid[static_cast<size_t>(g1)] - grid[static_cast<size_t>(g0)]);
                double mu = (1.0 - w_i) * mc_mu[static_cast<size_t>(g0)] + w_i * mc_mu[static_cast<size_t>(g1)];
                double sd = std::max(1e-6, (1.0 - w_i) * mc_sd[static_cast<size_t>(g0)] + w_i * mc_sd[static_cast<size_t>(g1)]);
                double sk = (1.0 - w_i) * mc_sk[static_cast<size_t>(g0)] + w_i * mc_sk[static_cast<size_t>(g1)];
                pvals_a[i] = comp_shifted_gamma_sf(G2_obs[i], mu, sd, sk);
            }
        }
        comp_bh_fdr_pos(pvals_a, qvals_a, u);
        std::vector<uint8_t> cur_called(n_obs, 0);
        size_t n_call = 0;
        for (size_t i = 0; i < n_obs; ++i) if (u[i] > 0.0 && qvals_a[i] <= fdr_alpha) { cur_called[i] = 1; n_call++; }
        if (n_call == 0 || cur_called == prev_called_a) break;
        prev_called_a = cur_called;
        if (n_pos - n_call >= std::max<size_t>(20, n_pos / 20)) {
            for (size_t i = 0; i < n_obs; ++i) amb_a[i] = (u[i] > 0.0 && !cur_called[i]) ? 1 : 0;
        } else break;
    }

    // =========================================================================
    // Component B: Multi-Split (31x Canonical 5-Fold Cross-Fit, 80% Train / 20% Test, 2 * median)
    //   Exact 2-Sample Harmonic-M_eff Saddlepoint LRT with disjoint c_lo/c_hi,
    //   collapsed Good-Turing unseen category, and 2-pass ambient refinement.
    // =========================================================================
    std::vector<double> pvals_b(n_obs, 1.0), qvals_b(n_obs, 1.0);
    constexpr int N_SPLITS = 31;
    constexpr int K_FOLDS = 5;
    std::vector<std::vector<uint8_t>> splits(N_SPLITS, std::vector<uint8_t>(n_obs, 0));
    std::mt19937_64 frng(mc_seed ^ 0x517cc1b727220a95ULL);
    for (int sp_i = 0; sp_i < N_SPLITS; ++sp_i) {
        for (size_t base = pos0; base < n_obs; base += K_FOLDS) {
            uint8_t perm[K_FOLDS];
            for (int k = 0; k < K_FOLDS; ++k) perm[k] = static_cast<uint8_t>(k);
            for (int k = K_FOLDS - 1; k > 0; --k) {
                int j = static_cast<int>(frng() % static_cast<uint64_t>(k + 1));
                std::swap(perm[k], perm[j]);
            }
            for (int k = 0; k < K_FOLDS && base + static_cast<size_t>(k) < n_obs; ++k) {
                splits[sp_i][ord[base + static_cast<size_t>(k)]] = perm[k];
            }
        }
    }

    std::vector<uint8_t> amb_b(n_obs, 0), prev_called_b(n_obs, 0);
    for (size_t i = 0; i < n_obs; ++i) if (u[i] > 0.0 && u[i] <= u_med) amb_b[i] = 1;

    for (int it = 0; it < 2; ++it) {
        std::vector<std::vector<double>> pvals_all(N_SPLITS, std::vector<double>(n_obs, 1.0));
        #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(nt, N_SPLITS * K_FOLDS))
        for (int task = 0; task < N_SPLITS * K_FOLDS; ++task) {
            const int sp_i = task / K_FOLDS;
            const int f = task % K_FOLDS;
            const auto& fold = splits[static_cast<size_t>(sp_i)];
            auto& pvals_sp = pvals_all[static_cast<size_t>(sp_i)];
            {
                std::vector<size_t> tr_idx, te_idx;
                tr_idx.reserve(n_obs / 2 + 8);
                te_idx.reserve(n_obs / 2 + 8);
                for (size_t oi = pos0; oi < n_obs; ++oi) { size_t i = ord[oi]; (fold[i] == static_cast<uint8_t>(f) ? te_idx : tr_idx).push_back(i); }
            if (tr_idx.size() < 10 || te_idx.size() < 4) continue;

            std::sort(tr_idx.begin(), tr_idx.end(), [&](size_t a, size_t b) {
                if (u[a] != u[b]) return u[a] < u[b];
                return row_hash[a] < row_hash[b];
            });
            size_t n_prev_tr = 0;
            for (size_t i : tr_idx) if (prev_called_b[i]) n_prev_tr++;
            const bool use_prev = (it > 0 && n_prev_tr >= 10);
            const size_t hi_start = static_cast<size_t>(double(tr_idx.size()) * 0.95);
            const double u_hi_thr = u[tr_idx[std::min(tr_idx.size() - 1, hi_start)]];

            std::vector<double> c_lo(n_genes, 0.0), c_hi(n_genes, 0.0);
            std::vector<double> tr_mol(n_genes, 0.0);
            double n_lo_bc = 0.0, s_inv_lo = 0.0, N_hi = 0.0, tr_M = 0.0;
            for (size_t i : tr_idx) {
                if (u[i] <= 0.0) continue;
                bool is_hi = use_prev ? (prev_called_b[i] != 0) : (u[i] >= u_hi_thr && u[i] > u_med);
                bool is_lo = (amb_b[i] != 0) && !is_hi;
                if (!is_lo && !is_hi) continue;
                double inv_u = 1.0 / double(u[i]);
                if (is_lo) { n_lo_bc += 1.0; s_inv_lo += inv_u; tr_M += u[i]; }
                for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                    double c = double(data[k]);
                    uint32_t g = indices[k];
                    if (is_lo) { c_lo[g] += c * inv_u; tr_mol[g] += data[k]; }
                    if (is_hi) { c_hi[g] += c; N_hi += c; }
                }
            }
            const double M_lo_eff = (s_inv_lo > 0.0) ? ((n_lo_bc * n_lo_bc) / s_inv_lo) : 0.0;
            if (M_lo_eff <= 10.0 || N_hi <= 10.0) continue;

            std::vector<double> w(n_genes, 0.0);
            const double inv_n_eff = (1.0 / M_lo_eff) + (1.0 / N_hi);
            const double pseudo = 1.0 / std::min(M_lo_eff, N_hi);
            for (size_t g = 0; g < n_genes; ++g) {
                if (c_lo[g] <= 0.0 && c_hi[g] <= 0.0) continue;
                double p0 = c_lo[g] / n_lo_bc;
                double p1 = c_hi[g] / N_hi;
                double pbar = (M_lo_eff * p0 + N_hi * p1) / (M_lo_eff + N_hi);
                double vg = std::max(1e-18, pbar * (1.0 - pbar) * inv_n_eff);
                double z2 = ((p1 - p0) * (p1 - p0)) / vg;
                w[g] = (z2 / (z2 + 1.0)) * std::log((p1 + pseudo) / (p0 + pseudo));
            }

            // Collapsed Good-Turing unseen-category log-odds (>= 0; unseen in ambient cannot be ambient-enriched)
            double tr_n1 = 0.0;
            double c_hi_u = 0.0;
            for (size_t g = 0; g < n_genes; ++g) {
                if (tr_mol[g] > 0.0 && tr_mol[g] <= 1.0 + 1e-6) tr_n1 += tr_mol[g];
                if (c_lo[g] <= 0.0) c_hi_u += c_hi[g];
            }
            const double p0_u = (tr_M > 0.0 && tr_n1 > 0.0) ? std::min(1.0, tr_n1 / (tr_M + 1.0)) : 0.0;
            const double p1_u = c_hi_u / N_hi;
            double w_unseen = 0.0;
            if (p0_u > 0.0 || p1_u > 0.0) {
                double pb = (M_lo_eff * p0_u + N_hi * p1_u) / (M_lo_eff + N_hi);
                double vu = std::max(1e-18, pb * (1.0 - pb) * inv_n_eff);
                double z2u = ((p1_u - p0_u) * (p1_u - p0_u)) / vu;
                w_unseen = std::max(0.0, (z2u / (z2u + 1.0)) * std::log((p1_u + pseudo) / (p0_u + pseudo)));
            }

            // Strict split-independent 1D empirical distribution of W = w_eval[G] over te_amb:
            // w_eval depends ONLY on tr_idx (independent of te_idx!), so raw equal-barcode frequencies
            // over te_amb give the exact unbiased 1D distribution of W with zero Good-Turing distortion.
            // Good-Turing unseen mass te_pu is retained strictly as the 1-molecule (u_i <= 1) unseen bound.
            std::vector<double> te_eq(n_genes, 0.0), te_mol(n_genes, 0.0);
            double te_n_bc = 0.0, te_siu = 0.0, te_M_raw = 0.0;
            for (size_t i : te_idx) if (amb_b[i] && u[i] > 0.0) {
                double inv_u = 1.0 / u[i];
                te_n_bc += 1.0;
                te_siu += inv_u;
                te_M_raw += u[i];
                for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                    uint32_t g = indices[k];
                    te_eq[g] += data[k] * inv_u;
                    te_mol[g] += data[k];
                }
            }
            const double te_M_eff = (te_siu > 0.0) ? ((te_n_bc * te_n_bc) / te_siu) : 0.0;
            if (te_M_eff < 10.0) continue;
            double te_n1 = 0.0;
            int64_t te_n0 = 0, te_nact = 0;
            for (size_t g = 0; g < n_genes; ++g) if (All_raw[g] > 0.0) {
                te_nact++;
                if (te_mol[g] > 0.0 && te_mol[g] <= 1.0 + 1e-6) te_n1 += te_mol[g];
                else if (te_mol[g] <= 0.0) te_n0++;
            }
            double te_pu = 0.0;
            if (te_n0 > 0) {
                if (te_n1 > 0.0) te_pu = std::min(1.0, te_n1 / (te_M_raw + 1.0));
                else te_pu = double(te_n0) / (te_M_raw + double(std::max<int64_t>(1, te_nact)));
            }

            std::vector<double> w_eval(n_genes, w_unseen);
            double w_max_all = w_unseen, w_max_te = -1e300;
            for (size_t g = 0; g < n_genes; ++g) if (All_raw[g] > 0.0) {
                if (c_lo[g] > 0.0 || c_hi[g] > 0.0) w_eval[g] = w[g];
                if (w_eval[g] > w_max_all) w_max_all = w_eval[g];
            }
            std::vector<double> p_sp, w_sp;
            p_sp.reserve(n_genes + 1);
            w_sp.reserve(n_genes + 1);
            const double inv_te_n = 1.0 / te_n_bc;
            for (size_t g = 0; g < n_genes; ++g) if (te_eq[g] > 0.0) {
                p_sp.push_back(te_eq[g] * inv_te_n);
                w_sp.push_back(w_eval[g]);
                if (w_eval[g] > w_max_te) w_max_te = w_eval[g];
            }
            if (w_max_all > w_max_te + 1e-12) {
                const double p_lap = 1.0 / (te_M_eff + 1.0);
                for (double& v : p_sp) v *= (1.0 - p_lap);
                p_sp.push_back(p_lap);
                w_sp.push_back(w_max_all);
            }

            CompExact2SampleSaddle sp;
            sp.build(p_sp, w_sp, 1);

            // Exact depth-matched split-conformal empirical ambient rank guard (zero extra constants):
            // active at any rounded integer depth ub = llround(u) whose te_amb pool satisfies
            // n_ref * fdr_alpha >= 1.0 (empirical resolution 1/(1+n_ref) <= fdr_alpha). Strictly
            // conservative on pure Multinomial nulls while rejecting overdispersed real empty droplets.
            double te_eq_w = 0.0;
            std::unordered_map<int, std::vector<double>> amb_by_u;
            for (size_t i : te_idx) if (amb_b[i] && u[i] > 0.0) {
                double s = 0.0;
                for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) s += data[k] * w_eval[indices[k]];
                double xb = s / u[i];
                te_eq_w += xb;
                int ub = static_cast<int>(std::llround(u[i]));
                if (ub >= 1) amb_by_u[ub].push_back(xb);
            }
            for (auto& kv : amb_by_u) {
                if (kv.second.size() > 1) std::sort(kv.second.begin(), kv.second.end());
            }

            for (size_t idx = 0; idx < te_idx.size(); ++idx) {
                size_t i = te_idx[idx];
                double ui = u[i];
                if (ui <= 0.0) continue;
                double s1 = 0.0;
                for (size_t k = indptr[i]; k < indptr[i + 1]; ++k) {
                    s1 += data[k] * w_eval[indices[k]];
                }
                double xbar_raw = s1 / ui;
                double xbar = xbar_raw;
                double n_loo = amb_b[i] ? (te_n_bc - 1.0) : te_n_bc;
                double siu_loo = amb_b[i] ? (te_siu - 1.0 / ui) : te_siu;
                double M_eff_loo = (siu_loo > 1e-12 && n_loo >= 2.0) ? ((n_loo * n_loo) / siu_loo) : 0.0;
                if (M_eff_loo <= 1.0) continue;
                if (amb_b[i]) {
                    double mu_full = te_eq_w / te_n_bc;
                    double mu_loo = (te_eq_w - xbar) / n_loo;
                    xbar += (mu_full - mu_loo);
                }
                double pv = sp.sf(ui, M_eff_loo, xbar, te_pu);
                int ub = static_cast<int>(std::llround(ui));
                auto it_u = amb_by_u.find(ub);
                if (it_u != amb_by_u.end()) {
                    const auto& scv = it_u->second;
                    size_t n_ref = amb_b[i] ? (scv.size() - 1) : scv.size();
                    if (double(n_ref) * fdr_alpha >= 1.0) {
                        auto lb = std::lower_bound(scv.begin(), scv.end(), xbar_raw - 1e-12);
                        size_t ge = static_cast<size_t>(scv.end() - lb);
                        if (amb_b[i] && ge > 0) ge--;
                        double p_conf = double(1 + ge) / double(1 + n_ref);
                        if (p_conf > pv) pv = p_conf;
                    }
                }
                pvals_sp[i] = pv;
            }
            }
        }
        // Meinshausen-Meier-Buhlmann (2009 JASA) exact valid multi-split median aggregation: p_B = min(1, 2 * median(p_1..p_31))
        pvals_b.assign(n_obs, 1.0);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (size_t i = 0; i < n_obs; ++i) {
            double v[N_SPLITS];
            for (int s = 0; s < N_SPLITS; ++s) v[s] = pvals_all[static_cast<size_t>(s)][i];
            std::sort(v, v + N_SPLITS);
            pvals_b[i] = std::min(1.0, 2.0 * v[N_SPLITS / 2]);
        }
        comp_bh_fdr_pos(pvals_b, qvals_b, u);
        std::vector<uint8_t> cur_called(n_obs, 0);
        size_t n_call = 0;
        for (size_t i = 0; i < n_obs; ++i) if (u[i] > 0.0 && qvals_b[i] <= fdr_alpha) { cur_called[i] = 1; n_call++; }
        if (n_call == 0 || cur_called == prev_called_b) break;
        prev_called_b = cur_called;
        if (n_pos - n_call >= std::max<size_t>(20, n_pos / 20)) {
            for (size_t i = 0; i < n_obs; ++i) amb_b[i] = (u[i] > 0.0 && !cur_called[i]) ? 1 : 0;
        } else break;
    }

    // Exact Bonferroni-of-2 combination under BH FDR control + smooth monotone posterior odds
    std::vector<double> pcomb(n_obs, 1.0), qcomb(n_obs, 1.0);
    for (size_t i = 0; i < n_obs; ++i) pcomb[i] = std::min(1.0, 2.0 * std::min(pvals_a[i], pvals_b[i]));
    comp_bh_fdr_pos(pcomb, qcomb, u);

    int64_t n_called = 0;
    for (size_t i = 0; i < n_obs; ++i) {
        double qv = qcomb[i];
        double pc = (fdr_alpha > 0.0) ? (fdr_alpha / (fdr_alpha + std::max(0.0, qv))) : (qv <= 0.0 ? 1.0 : 0.0);
        if (qv <= fdr_alpha) {
            out_is_cell[i] = 1;
            out_p_cell[i] = static_cast<float>(std::max(0.5, pc));
            n_called++;
        } else {
            out_is_cell[i] = 0;
            out_p_cell[i] = std::min(std::nextafter(0.5f, 0.0f), static_cast<float>(pc));
        }
    }
    return n_called;
}

// A molecule's likelihood for gene j is proportional to the product P[j] of
// the supplied bytes. An unweighted observation contributes 255 to every
// gene, so it cancels. Keep rigorous outward bounds on each product; their
// precision affects only how often a half-step comparison needs more digits.
struct WeightProduct {
    static constexpr uint64_t twice = 2 * UINT8_MAX;
    uint64_t low = 1, high = 1;
    size_t shift = 0;

    void multiply(uint8_t w) {
        low *= w;
        high *= w;
        // 2 * 255 times a bound plus the denominator must fit below 2^64.
        if (high > UINT64_MAX / (twice + 1)) {
            low >>= 8;
            high = (high + UINT8_MAX) >> 8;
            shift += 8;
        }
    }

    // Is 510 P[a] >= d P[b]? Cancel prime factors first, including those
    // of d, so that even very deep exact ties leave two empty products.
    template<class Weight>
    static bool at_least(size_t a, size_t b, unsigned d, size_t n, const Weight& weight) {
        int64_t count[twice + 1] = {};
        ++count[twice]; --count[d];
        for (size_t i = 0; i < n; ++i) {
            ++count[weight(i, a)]; --count[weight(i, b)];
        }
        std::vector<uint32_t> lhs{1}, rhs{1};
        for (uint32_t f = twice; f > 1; --f) {
            if (!count[f]) continue;
            uint32_t p = 2;
            while (p * p <= f && f % p) ++p;
            if (p * p <= f) {
                count[p] += count[f];
                count[f / p] += count[f];
                continue;
            }
            auto& digits = count[f] > 0 ? lhs : rhs;
            for (int64_t k = 0; k < std::abs(count[f]); ++k) {
                uint64_t carry = 0;
                for (auto& word : digits) {
                    carry += uint64_t(word) * f;
                    word = uint32_t(carry);
                    carry >>= 32;
                }
                if (carry) digits.push_back(uint32_t(carry));
            }
        }
        if (lhs.size() != rhs.size()) return lhs.size() > rhs.size();
        return !std::lexicographical_compare(lhs.rbegin(), lhs.rend(), rhs.rbegin(), rhs.rend());
    }

    template<class Weight>
    static std::vector<uint8_t> relative(std::vector<WeightProduct>& products, size_t n, const Weight& weight) {
        size_t scale = 0;
        for (auto& p : products) scale = std::max(scale, p.shift);
        uint64_t best_low = 0, best_high = 0;
        for (auto& p : products) {
            size_t distance = scale - p.shift;
            p.low = distance < 64 ? p.low >> distance : 0;
            p.high = distance < 64 ? 1 + ((p.high - 1) >> distance) : 1;
            best_low = std::max(best_low, p.low);
            best_high = std::max(best_high, p.high);
        }
        std::vector<uint8_t> result;
        result.reserve(products.size());
        for (size_t a = 0; a < products.size(); ++a) {
            const auto& p = products[a];
            // Q[a] = max(1, round(255 P[a] / max P)), rounding halves up.
            uint64_t lo = std::max<uint64_t>(1, (twice * p.low + best_high) / (2 * best_high));
            uint64_t hi = best_low ? std::min<uint64_t>(UINT8_MAX, (twice * p.high + best_low) / (2 * best_low)) : 255;
            while (lo < hi) {
                const uint64_t q = (lo + hi + 1) / 2;
                bool ok = true;
                for (size_t b = 0; ok && b < products.size(); ++b)
                    if (a != b && products[b].high >= best_low)
                        ok = at_least(a, b, unsigned(2 * q - 1), n, weight);
                if (ok) lo = q;
                else hi = q - 1;
            }
            result.push_back(uint8_t(lo));
        }
        if (std::all_of(result.begin(), result.end(), [](uint8_t q) { return q == 255; })) result.clear();
        return result;
    }
};

static inline QuantResult run_native_quantification(
    MolAccumulator& acc,
    uint32_t n_genes,
    uint32_t n_txs,
    bool apply_renyi2,
    const std::unordered_set<std::string>* whitelist,
    bool allow_indel_umi,
    int nt,
    bool compute_isoforms = false,
    const std::vector<uint32_t>& form = {},                  // by gene: 2 x its place (genes that share exons share it) + has an intron
    LinkedLayout* linked = nullptr
) {
    (void)nt;
    double t0 = omp_get_wtime();
    QuantResult qr;
    acc.finalize_writes();
    qr.used_disk_spill = acc.spilled;
    qr.X_tot.n_cols = qr.X_spl.n_cols = qr.X_uns.n_cols = qr.X_amb.n_cols = n_genes;
    if (compute_isoforms) qr.X_iso.n_cols = n_txs;
    if (acc.total_recs == 0) return qr;

    // 1. Inspect barcode & UMI length heterogeneity (only build indel deletion maps if variable-length exists!)
    size_t min_cb_len = SIZE_MAX, max_cb_len = 0;
    for (const auto& [pk, cnt] : acc.cb_counts) {
        (void)cnt;
        size_t l = packed_dna_len(pk, acc.cb_fallback_pool);
        if (l < min_cb_len) min_cb_len = l;
        if (l > max_cb_len) max_cb_len = l;
    }
    const bool has_varlen_cb = allow_indel_umi && (min_cb_len != max_cb_len);
    const bool has_umi = (acc.umi_n_obs > 0);
    const bool has_varlen_umi = allow_indel_umi && has_umi && (acc.min_umi_len != acc.max_umi_len);

    // Exact nucleotide-composition Rényi-2 effective UMI diversity M_eff = (1 / sum_b p_b^2)^L_umi
    double m_eff = 0.0;
    if (has_umi) {
        double tot_b = double(acc.umi_base_cnt[0] + acc.umi_base_cnt[1] + acc.umi_base_cnt[2] + acc.umi_base_cnt[3]);
        double avg_l = double(acc.umi_len_sum) / double(acc.umi_n_obs);
        if (tot_b > 0.0 && avg_l >= 1.0) {
            double p2 = 0.0;
            for (int b = 0; b < 4; ++b) {
                double pb = double(acc.umi_base_cnt[b]) / tot_b;
                p2 += pb * pb;
            }
            if (p2 > 0.0) m_eff = std::pow(1.0 / p2, std::min(avg_l, 20.0));
        }
    }
    qr.umi_m_eff = m_eff;

    // 2. Compact Global Barcode Error Correction (2-bit packed uint64_t neighbour probing -> ~24 B/parent CB!)
    std::unordered_map<uint64_t, uint64_t> cb_remap;
    U64Map partner_map; // raw cb_pk -> corrected cb_pk (only entries that changed!)
    int64_t n_bc_merged = 0;

    if (linked != nullptr && linked->parts.size() >= 2 && !acc.cb_counts.empty()) {
        // Full-library partner merge on exact whole-library barcode counts (100% read-order, thread, and shard invariant).
        const size_t P = linked->parts.size();
        std::vector<size_t> part_lens(P, 0);
        size_t total_len = 0;
        bool fixed_parts = true;
        for (size_t x = 0; x < P; ++x) {
            if (linked->parts[x].wells.empty()) { fixed_parts = false; break; }
            part_lens[x] = linked->parts[x].wells[0].seq.size();
            for (const auto& w : linked->parts[x].wells) if (w.seq.size() != part_lens[x]) { fixed_parts = false; break; }
            total_len += part_lens[x];
        }
        if (fixed_parts && total_len > 0) {
            struct DecEntry { uint64_t pk; std::vector<int> wt; double cnt; };
            std::vector<DecEntry> dec;
            dec.reserve(acc.cb_counts.size());
            std::vector<int> wt(P);
            for (const auto& [pk, cnt] : acc.cb_counts) {
                const std::string s = packed_dna_str(pk, acc.cb_fallback_pool);
                if (s.size() != total_len) continue;
                size_t off = 0;
                bool ok = true;
                for (size_t x = 0; x < P; ++x) {
                    uint64_t wkey = 0;
                    if (!LinkedLayout::pack(s.data() + off, int(part_lens[x]), wkey)) { ok = false; break; }
                    auto it = linked->parts[x].exact.find(wkey);
                    if (it == linked->parts[x].exact.end()) { ok = false; break; }
                    wt[x] = it->second;
                    off += part_lens[x];
                }
                if (ok) dec.push_back({pk, wt, double(cnt)});
            }
            std::sort(dec.begin(), dec.end(), [](const DecEntry& a, const DecEntry& b) { return a.wt < b.wt; });
            std::vector<std::pair<std::vector<int>, double>> tc;
            tc.reserve(dec.size());
            for (const auto& d : dec) tc.emplace_back(d.wt, d.cnt);
            bool any_partner = linked->merge_partners_from_counts(tc);
            if (!any_partner) {
                for (const auto& pt : linked->parts)
                    for (const auto& w : pt.wells)
                        if (w.same_as >= 0) { any_partner = true; break; }
            }
            if (any_partner) {
                std::vector<std::pair<uint64_t, uint64_t>> partner_moves;
                for (const auto& d : dec) {
                    bool moved_any = false;
                    std::string canon;
                    canon.reserve(total_len);
                    for (size_t x = 0; x < P; ++x) {
                        int g = linked->parts[x].wells[size_t(d.wt[x])].same_as;
                        if (g >= 0 && g != d.wt[x]) moved_any = true;
                        canon += linked->parts[x].wells[size_t(g >= 0 ? g : d.wt[x])].seq;
                    }
                    if (!moved_any) continue;
                    uint64_t canon_pk = acc.encode_cb(canon);
                    if (canon_pk != d.pk) partner_moves.push_back({d.pk, canon_pk});
                }
                for (const auto& [src_pk, dst_pk] : partner_moves) {
                    auto it_s = acc.cb_counts.find(src_pk);
                    if (it_s != acc.cb_counts.end()) {
                        acc.cb_counts[dst_pk] += it_s->second;
                        acc.cb_counts.erase(it_s);
                    }
                    cb_remap[src_pk] = dst_pk;
                    partner_map.put(src_pk, dst_pk);
                }
            }
        }
    }
    if (whitelist && !whitelist->empty()) {
        std::unordered_set<uint64_t> wl_u64;
        wl_u64.reserve(whitelist->size() * 2);
        std::unordered_set<std::string> wl_str;
        for (const auto& w : *whitelist) {
            uint64_t pk = 0;
            if (pack_dna_inline(w, pk)) wl_u64.insert(pk);
            else wl_str.insert(w);
        }
        for (const auto& [pk, cnt] : acc.cb_counts) {
            (void)cnt;
            if ((pk >> 63) == 0) {
                if (wl_u64.count(pk)) continue;
                uint64_t hit = 0; unsigned matches = 0;
                size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                for (size_t i = 0; i < L && matches < 2; ++i) {
                    uint64_t sh = 2ULL * i;
                    for (uint64_t d = 1; d <= 3; ++d) {
                        uint64_t nb = pk ^ (d << sh);
                        if (wl_u64.count(nb)) { hit = nb; if (++matches > 1) break; }
                    }
                }
                if (matches == 1) { cb_remap[pk] = hit; n_bc_merged++; }
            } else {
                const std::string s = acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
                if (whitelist->count(s)) continue;
                static constexpr char ACGT[4] = {'A', 'C', 'G', 'T'};
                std::string tmp = s, hit; unsigned matches = 0;
                for (size_t i = 0; i < s.size() && matches < 2; ++i) {
                    char orig = s[i];
                    for (char b : ACGT) {
                        if (b == orig) continue;
                        tmp[i] = b;
                        if (whitelist->count(tmp)) {
                            hit = tmp;
                            if (++matches > 1) break;
                        }
                    }
                    tmp[i] = orig;
                }
                if (matches == 1) { cb_remap[pk] = acc.encode_cb(hit); n_bc_merged++; }
            }
        }
    } else if (acc.cb_counts.size() >= 2) {
        // Whitelist-free shared-(gene, UMI) edit-1 deconvolution using 2-bit packed uint64_t probing!
        std::vector<std::pair<uint64_t, uint64_t>> cb_list(acc.cb_counts.begin(), acc.cb_counts.end());

        // Build compact parent set (cb_counts >= 10 reads)
        U64Map parent_u64;                                 // parent cb_pk -> read count
        std::unordered_map<std::string, uint64_t> parent_str;
        // Optional indel deletion map ONLY when variable-length barcodes exist!
        std::unordered_map<uint64_t, std::vector<uint64_t>> parent_del1;
        for (const auto& [pk, cnt] : cb_list) {
            if (cnt < 10) continue;
            if ((pk >> 63) == 0) {
                parent_u64.put(pk, cnt);
                if (has_varlen_cb) {
                    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                    if (L > 2) {
                        for (size_t i = 0; i < L; ++i) parent_del1[del1_u64(pk, i, L)].push_back(pk);
                    }
                }
            } else {
                parent_str[acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)]] = pk;
            }
        }

        if (parent_u64.size() > 0 || !parent_str.empty()) {
            // Find which children actually have >= 1 candidate parent (usually a small subset!)
            // and which parents actually need their (g_eq, umi) set collected for LBF scoring!
            struct Child { uint64_t pk, n; std::vector<uint64_t> cands, mols; };
            std::vector<Child> children;
            {
                const int n_thr = std::max(1, nt);
                std::vector<std::vector<Child>> found(static_cast<size_t>(n_thr));
                #pragma omp parallel for num_threads(n_thr) schedule(static)
                for (size_t ci = 0; ci < cb_list.size(); ++ci) {
                    const auto [pk, n_c] = cb_list[ci];
                    std::vector<uint64_t> cands;
                    auto consider = [&, n_c = n_c](uint64_t nb) { const uint64_t* np = parent_u64.find(nb); if (np && *np > n_c) cands.push_back(nb); };
                    if ((pk >> 63) == 0) {
                        size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                        for_each_sub1_u64(pk, consider);
                        if (has_varlen_cb) {
                            // Child is 1 base shorter than parent (deletion in child)
                            auto itd = parent_del1.find(pk);
                            if (itd != parent_del1.end()) for (uint64_t ppk : itd->second) consider(ppk);
                            // Child is 1 base longer than parent (insertion in child)
                            if (L > 2) for (size_t i = 0; i < L; ++i) consider(del1_u64(pk, i, L));
                        }
                    } else {
                        const std::string& s = acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
                        static constexpr char ACGT[4] = {'A', 'C', 'G', 'T'};
                        std::string tmp = s;
                        for (size_t i = 0; i < s.size(); ++i) {
                            char orig = s[i];
                            for (char b : ACGT) {
                                if (b == orig) continue;
                                tmp[i] = b;
                                uint64_t npk = 0;
                                if (pack_dna_inline(tmp, npk)) consider(npk);
                                else {
                                    auto it = parent_str.find(tmp);
                                    if (it != parent_str.end() && acc.cb_counts.at(it->second) > n_c) cands.push_back(it->second);
                                }
                            }
                            tmp[i] = orig;
                        }
                    }
                    if (!cands.empty()) {
                        std::sort(cands.begin(), cands.end());
                        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
                        found[static_cast<size_t>(omp_get_thread_num())].push_back({pk, n_c, std::move(cands), {}});
                    }
                }
                for (auto& f : found) for (auto& c : f) children.push_back(std::move(c));
            }

            // Collect exact content-hashed (gene_eq_hash, umi_hash) molecules for error-child barcodes first
            // (tiny set), then retain only matching hashes for candidate parents in one streaming pass:
            // 100% exact shared-molecule recall, 100% order- and thread-invariant, and strictly bounded RAM!
            // A barcode lives in one shard, so the shards are read side by side without sharing anything.
            std::vector<std::vector<uint64_t>> parent_mols;
            U64Map parent_id;                              // candidate parent cb_pk -> index into parent_mols
            uint64_t n_genes_obs = 1;
            if (has_umi && !children.empty()) {
                std::vector<uint64_t> gene_eq_hash(acc.gene_eq_pool.size(), 0);
                #pragma omp parallel for num_threads(std::max(1, nt)) schedule(static)
                for (size_t gi = 0; gi < acc.gene_eq_pool.size(); ++gi) {
                    gene_eq_hash[gi] = static_cast<uint64_t>(VecU32Hash{}(acc.gene_eq_pool[gi]));
                }
                auto mol_hash = [&](const PackedRec& rec) -> uint64_t {
                    const uint64_t u_h = ((rec.umi_pk >> 63) == 0)
                        ? q_mix64(rec.umi_pk)
                        : q_fnv1a(acc.umi_fallback_pool[static_cast<size_t>(rec.umi_pk & 0x7FFFFFFFFFFFFFFFULL)]);
                    return q_mix64(gene_eq_hash[rec.g_eq_id] ^ u_h);
                };
                U64Map child_id;                           // child cb_pk -> index into children
                for (size_t i = 0; i < children.size(); ++i) {
                    child_id.put(children[i].pk, i);
                    for (uint64_t ppk : children[i].cands) if (!parent_id.find(ppk)) parent_id.put(ppk, parent_id.size());
                }
                parent_mols.resize(parent_id.size());

                std::vector<uint8_t> gene_eq_seen(acc.gene_eq_pool.size(), 0);
                std::array<std::mutex, 64> mol_mtx;
                const bool use_partner_lock = (partner_map.size() > 0);
                acc.for_each_raw_shard(nt, [&](uint32_t, const PackedRec* p, size_t n) {
                    for (const PackedRec* e = p + n; p != e; ++p) {
                        const PackedRec& rec = *p;
                        __atomic_store_n(&gene_eq_seen[rec.g_eq_id], uint8_t(1), __ATOMIC_RELAXED);
                        const uint64_t* pto = use_partner_lock ? partner_map.find(rec.cb_pk) : nullptr;
                        const uint64_t eff_pk = pto ? *pto : rec.cb_pk;
                        if (const uint64_t* ci = child_id.find(eff_pk)) {
                            const size_t cidx = static_cast<size_t>(*ci);
                            const uint64_t mh = mol_hash(rec);
                            if (use_partner_lock) {
                                std::lock_guard<std::mutex> lk(mol_mtx[cidx & 63]);
                                children[cidx].mols.push_back(mh);
                            } else {
                                children[cidx].mols.push_back(mh);
                            }
                        }
                    }
                });
                // Gene sets, not gene sets per splice label: the labels must not move the primary counts.
                std::vector<uint32_t> seen_ids;
                for (size_t gi = 0; gi < gene_eq_seen.size(); ++gi) if (gene_eq_seen[gi]) seen_ids.push_back(static_cast<uint32_t>(gi));
                std::sort(seen_ids.begin(), seen_ids.end(), [&](uint32_t a, uint32_t b) { return acc.gene_eq_pool[a] < acc.gene_eq_pool[b]; });
                const uint64_t n_seen = static_cast<uint64_t>(std::unique(seen_ids.begin(), seen_ids.end(), [&](uint32_t a, uint32_t b) { return acc.gene_eq_pool[a] == acc.gene_eq_pool[b]; }) - seen_ids.begin());
                n_genes_obs = std::max<uint64_t>(100ULL, std::min<uint64_t>(200000ULL, n_seen));
                U64Map child_mol_set;
                for (auto& ch : children) {
                    std::sort(ch.mols.begin(), ch.mols.end());
                    ch.mols.erase(std::unique(ch.mols.begin(), ch.mols.end()), ch.mols.end());
                    for (uint64_t mh : ch.mols) child_mol_set.put(mh, 1);
                }

                if (child_mol_set.size() > 0) {
                    acc.for_each_raw_shard(nt, [&](uint32_t, const PackedRec* p, size_t n) {
                        for (const PackedRec* e = p + n; p != e; ++p) {
                            const PackedRec& rec = *p;
                            const uint64_t* pto = use_partner_lock ? partner_map.find(rec.cb_pk) : nullptr;
                            const uint64_t eff_pk = pto ? *pto : rec.cb_pk;
                            const uint64_t* pi = parent_id.find(eff_pk);
                            if (!pi) continue;
                            const uint64_t mh = mol_hash(rec);
                            if (child_mol_set.find(mh)) {
                                const size_t pidx = static_cast<size_t>(*pi);
                                if (use_partner_lock) {
                                    std::lock_guard<std::mutex> lk(mol_mtx[pidx & 63]);
                                    parent_mols[pidx].push_back(mh);
                                } else {
                                    parent_mols[pidx].push_back(mh);
                                }
                            }
                        }
                    });
                    #pragma omp parallel for num_threads(std::max(1, nt)) schedule(dynamic, 64)
                    for (size_t i = 0; i < parent_mols.size(); ++i) {
                        auto& mv = parent_mols[i];
                        std::sort(mv.begin(), mv.end());
                        mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
                    }
                }
            }
            const double m_space = std::max(1000.0, m_eff);
            const double p_rand_scale = 1.0 / (double(n_genes_obs) * m_space);

            std::unordered_map<uint64_t, uint64_t> direct_parent;
            direct_parent.reserve(children.size() * 2);
            for (const Child& child : children) {
                const uint64_t pk = child.pk, n_c = child.n;
                const auto& cands = child.cands;
                if (!has_umi) {
                    if (n_c == 1) {
                        uint64_t best_n = 0, best_p = pk;
                        for (uint64_t ppk : cands) {
                            uint64_t np = acc.cb_counts[ppk];
                            if (np >= 500 && (np > best_n || (np == best_n && packed_dna_str(ppk, acc.cb_fallback_pool) < packed_dna_str(best_p, acc.cb_fallback_pool)))) {
                                best_n = np; best_p = ppk;
                            }
                        }
                        if (best_p != pk) direct_parent[pk] = best_p;
                    }
                    continue;
                }
                const auto& cm = child.mols;
                if (cm.empty()) continue;
                uint64_t best_p = pk;
                double best_lbf = 0.0;
                for (uint64_t ppk : cands) {
                    size_t ov = 0;
                    if (const uint64_t* pi = parent_id.find(ppk)) {
                        const auto& pm = parent_mols[static_cast<size_t>(*pi)];
                        size_t ia = 0, ib = 0;
                        while (ia < cm.size() && ib < pm.size()) {
                            if (cm[ia] == pm[ib]) { ov++; ia++; ib++; }
                            else if (cm[ia] < pm[ib]) ia++;
                            else ib++;
                        }
                    }
                    size_t non_ov = cm.size() - ov;
                    double p_rand = std::min(0.5, std::max(1e-12, double(acc.cb_counts[ppk]) * p_rand_scale));
                    double lbf_mol = (ov > 0)
                        ? (double(ov) * (-std::log(p_rand)) - 1.5 * double(non_ov))
                        : -std::min(15.0, 4.0 * double(cm.size()));
                    double lbf_prior = std::log(std::max(1e-6, double(acc.cb_counts[ppk]) / std::max(1.0, 20.0 * double(n_c))));
                    double lbf = lbf_prior + lbf_mol;
                    if (lbf > best_lbf || (std::abs(lbf - best_lbf) <= 1e-12 && best_p != pk &&
                        packed_dna_str(ppk, acc.cb_fallback_pool) < packed_dna_str(best_p, acc.cb_fallback_pool))) {
                        best_lbf = lbf; best_p = ppk;
                    }
                }
                if (best_p != pk) direct_parent[pk] = best_p;
            }
            // Path compression to root parent
            for (const auto& [pk, p0] : direct_parent) {
                uint64_t cur = p0;
                for (int hop = 0; hop < 8; ++hop) {
                    auto it = direct_parent.find(cur);
                    if (it == direct_parent.end()) break;
                    cur = it->second;
                }
                if (cur != pk) { cb_remap[pk] = cur; n_bc_merged++; }
            }
        }
    }
    qr.n_bc_merged = n_bc_merged;

    constexpr size_t CAV_MAX_C = 128;
    const size_t umi_mode_len = has_umi
        ? std::min<size_t>(20, std::max<size_t>(1, static_cast<size_t>(std::llround(double(acc.umi_len_sum) / double(acc.umi_n_obs)))))
        : 0;
    const double unsat_cut = std::max(2.0, 0.002 * m_eff);
    struct ThreadUmiStats {
        uint64_t pos_cnt[20][4]{};
        uint64_t pos_tot[20]{};
        uint64_t pcr_unsat[CAV_MAX_C + 1]{};
        uint64_t pcr_all[CAV_MAX_C + 1]{};
    };
    const int n_th_slots = std::max(1, (nt > 0) ? nt : omp_get_max_threads());
    std::vector<ThreadUmiStats> tls_ustats(static_cast<size_t>(n_th_slots));

    {
        // 3. A corrected barcode may belong to another shard. Pick up those records first (few), so that every shard can be
        //    completed on its own below: its records then arrive in the order (source shard, position in it).
        constexpr uint32_t NS = MolAccumulator::N_SHARDS;
        U64Map remap;
        for (const auto& [pk, to] : cb_remap) {
            uint64_t cur = to;
            for (int hop = 0; hop < 16; ++hop) {
                auto it = cb_remap.find(cur);
                if (it == cb_remap.end() || it->second == cur || it->second == pk) break;
                cur = it->second;
            }
            if (cur != pk) remap.put(pk, cur);
        }
        std::unordered_map<uint64_t, uint64_t>().swap(cb_remap);
        std::vector<std::vector<PackedRec>> moved(size_t(NS) * NS);   // [destination * NS + source]
        if (remap.size() > 0) {
            acc.for_each_raw_shard(nt, [&](uint32_t sh, const PackedRec* p, size_t n) {
                for (const PackedRec* e = p + n; p != e; ++p) {
                    const uint64_t* to = remap.find(p->cb_pk);
                    if (!to) continue;
                    const uint32_t dsh = acc.shard_for(*to);
                    if (dsh == sh) continue;
                    auto& dst = moved[size_t(dsh) * NS + sh];
                    dst.push_back(*p);
                    dst.back().cb_pk = *to;
                }
            });
        }
        // Free global maps before bucket-by-bucket quantification to keep RAM minimal!
        std::unordered_map<uint64_t, uint64_t>().swap(acc.cb_counts);

        // One shard, ready to be quantified: its records, and for every barcode (sorted by name) the records it owns.
        struct ShardCells {
            std::vector<PackedRec> recs;
            std::vector<std::pair<std::string, uint32_t>> names;       // barcode, group
            std::vector<size_t> start, idx;                            // group g owns idx[start[g] .. start[g + 1])
            std::exception_ptr err = nullptr;
        };
        std::atomic<uint64_t> unlike[3] = {};
        std::atomic<uint64_t> unlike_cells{0};
        // Which genes carry alleles that differ from the reference, from all reads together.
        std::vector<uint32_t> lead(acc.gene_eq_pool.size());           // the gene that suits a set of genes best
        for (size_t id = 0; id < lead.size(); ++id) {
            const auto& w = acc.gene_eq_meta[id].weights;
            if (std::find(w.begin(), w.end(), 0) != w.end()) throw std::runtime_error("Zero read weight");
            lead[id] = acc.gene_eq_pool[id][w.empty() ? 0 : size_t(std::max_element(w.begin(), w.end()) - w.begin())];
        }
        std::vector<float> allele;
        {
            std::vector<std::unordered_map<uint64_t, uint64_t>> part(64);
            std::vector<std::mutex> hold(part.size());
            acc.for_each_raw_shard(nt, [&](uint32_t, const PackedRec* r, size_t n) {
                std::unordered_map<uint64_t, uint64_t> mine;
                for (size_t i = 0; i < n; ++i) if (SourceTest::Evidence::from(r[i].evidence()).asked()) mine[(uint64_t(lead[r[i].g_eq_id]) << 16) | r[i].evidence()]++;
                for (const auto& [k, c] : mine) { const size_t p = (k >> 16) % part.size(); std::lock_guard<std::mutex> g(hold[p]); part[p][k] += c; }
            });
            std::vector<SourceTest::Seen> seen;
            for (const auto& p : part) for (const auto& [k, c] : p) seen.push_back({uint32_t(k >> 16), uint16_t(k & 0xFFFFU), double(c)});
            std::sort(seen.begin(), seen.end(), [](const auto& a, const auto& b) { return std::tie(a.gene, a.evidence) < std::tie(b.gene, b.evidence); });
            allele = SourceTest::learn_alleles(seen, n_genes);
        }
        auto load_shard = [&](uint32_t d, ShardCells& sc) {
            sc.recs.clear(); sc.names.clear(); sc.start.clear(); sc.idx.clear(); sc.err = nullptr;
            try {
                std::vector<PackedRec> own;
                if (acc.spilled) {
                    acc.read_raw_shard(d, own);
                    if (!acc.shard_paths[d].empty()) { std::remove(acc.shard_paths[d].c_str()); acc.shard_paths[d].clear(); }
                } else own.swap(acc.shard_bufs[d]);
                size_t w = 0;
                if (remap.size() > 0) {
                    for (size_t i = 0; i < own.size(); ++i) {
                        PackedRec rec = own[i];
                        if (const uint64_t* to = remap.find(rec.cb_pk)) {
                            if (acc.shard_for(*to) != d) continue;
                            rec.cb_pk = *to;
                        }
                        own[w++] = rec;
                    }
                    own.resize(w);
                }
                size_t n_in = 0;
                for (uint32_t s = 0; s < NS; ++s) n_in += moved[size_t(d) * NS + s].size();
                if (n_in == 0) sc.recs.swap(own);
                else {
                    sc.recs.reserve(own.size() + n_in);
                    for (uint32_t s = 0; s < NS; ++s) {
                        auto& part = (s == d) ? own : moved[size_t(d) * NS + s];
                        sc.recs.insert(sc.recs.end(), part.begin(), part.end());
                        std::vector<PackedRec>().swap(part);
                    }
                }
                U64Map group;
                std::vector<uint32_t> of(sc.recs.size());
                std::vector<uint64_t> key;
                for (size_t i = 0; i < sc.recs.size(); ++i) {
                    const uint64_t cb = sc.recs[i].cb_pk;
                    uint32_t g;
                    if (const uint64_t* p = group.find(cb)) g = static_cast<uint32_t>(*p);
                    else { g = static_cast<uint32_t>(key.size()); key.push_back(cb); group.put(cb, g); sc.start.push_back(0); }
                    of[i] = g; ++sc.start[g];
                }
                size_t at = 0;
                for (size_t& v : sc.start) { const size_t c = v; v = at; at += c; }
                sc.start.push_back(at);
                sc.idx.resize(at);
                std::vector<size_t> fill(sc.start.begin(), sc.start.end());
                for (size_t i = 0; i < of.size(); ++i) sc.idx[fill[of[i]]++] = i;
                // Reads that came from another genome leave here, each judged with the rest of its cell.
                {
                    std::vector<std::pair<uint16_t, float>> reads;
                    size_t w2 = 0, from = 0;
                    for (size_t g = 0; g < key.size(); ++g) {
                        const size_t to = sc.start[g + 1];
                        reads.clear();
                        for (size_t i = from; i < to; ++i) { const PackedRec& rec = sc.recs[sc.idx[i]]; reads.push_back({rec.evidence(), allele[lead[rec.g_eq_id]]}); }
                        size_t n_asked = 0;
                        for (const auto& pr : reads) if (SourceTest::Evidence::from(pr.first).asked()) n_asked++;
                        std::vector<uint32_t> rg(to - from);
                        for (size_t i = from; i < to; ++i) {
                            const auto& gv = acc.gene_eq_pool[sc.recs[sc.idx[i]].g_eq_id];
                            rg[i - from] = (gv.size() == 1) ? gv[0] : UINT32_MAX;
                        }
                        const auto apart = SourceTest::cell_private_loci(reads, rg);
                        const double share = SourceTest::foreign_share(reads, apart);
                        sc.start[g] = w2;
                        size_t n_cell_kept = 0, n_cell_drop = 0;
                        for (size_t i = from; i < to; ++i) {
                            if (SourceTest::kept(reads[i - from].first, reads[i - from].second, share, apart.empty() ? 0.0 : apart[i - from])) {
                                sc.idx[w2++] = sc.idx[i];
                                if (SourceTest::Evidence::from(reads[i - from].first).asked()) n_cell_kept++;
                            } else {
                                unlike[std::min<uint32_t>(2, sc.recs[sc.idx[i]].status())]++;
                                n_cell_drop++;
                            }
                        }
                        if (n_asked >= 10 && n_cell_drop > n_cell_kept) unlike_cells++;
                        from = to;
                    }
                    sc.start[key.size()] = w2;
                    sc.idx.resize(w2);
                }
                sc.names.reserve(key.size());
                for (uint32_t g = 0; g < key.size(); ++g) if (sc.start[g + 1] > sc.start[g]) sc.names.push_back({packed_dna_str(key[g], acc.cb_fallback_pool), g});
                std::sort(sc.names.begin(), sc.names.end(), [&](const auto& a, const auto& b) {
                    const int c = a.first.compare(b.first);
                    return (c != 0) ? (c < 0) : (key[a.second] < key[b.second]);
                });
            } catch (...) { sc.err = std::current_exception(); }
        };

        // Reads that suit two genes equally still come from one of them, and most often from one of the kind that is
        // expressed: unspliced copies of genes rarely are. The library says how rarely, by the share of its single-exon genes,
        // and of its spliced ones, that have any read of their own.
        std::vector<double> usual(n_genes, 1.0);
        std::vector<uint64_t> lib_uniq_cells(n_genes, 0);
        {
            std::vector<uint8_t> own(n_genes, 0);
            std::vector<uint64_t> reads(acc.gene_eq_pool.size(), 0);           // that suit each set of genes
            std::vector<std::vector<std::pair<uint64_t, uint32_t>>> shard_uniq(MolAccumulator::N_SHARDS);
            std::vector<size_t> shard_compact_at(MolAccumulator::N_SHARDS, 131072U);
            acc.for_each_raw_shard(nt, [&](uint32_t sh, const PackedRec* r, size_t n) {
                auto& uniq_pairs = shard_uniq[sh];
                size_t& compact_at = shard_compact_at[sh];
                for (size_t i = 0; i < n; ++i) {
                    const auto& g = acc.gene_eq_pool[r[i].g_eq_id];
                    if (g.size() > 1) __atomic_fetch_add(&reads[r[i].g_eq_id], uint64_t(1), __ATOMIC_RELAXED);
                    else if (g.size() == 1 && SourceTest::kept(r[i].evidence(), allele[g[0]], 0.5)) {
                        __atomic_store_n(&own[g[0]], uint8_t(1), __ATOMIC_RELAXED);
                        uniq_pairs.push_back({r[i].cb_pk, g[0]});
                        if (uniq_pairs.size() >= compact_at) {
                            std::sort(uniq_pairs.begin(), uniq_pairs.end());
                            uniq_pairs.erase(std::unique(uniq_pairs.begin(), uniq_pairs.end()), uniq_pairs.end());
                            compact_at = std::max<size_t>(131072U, uniq_pairs.size() * 2U);
                        }
                    }
                }
            }, [&](uint32_t sh) {
                auto& uniq_pairs = shard_uniq[sh];
                if (uniq_pairs.empty()) return;
                std::sort(uniq_pairs.begin(), uniq_pairs.end());
                uniq_pairs.erase(std::unique(uniq_pairs.begin(), uniq_pairs.end()), uniq_pairs.end());
                for (const auto& [cb, gi] : uniq_pairs) __atomic_fetch_add(&lib_uniq_cells[gi], uint64_t(1), __ATOMIC_RELAXED);
                std::vector<std::pair<uint64_t, uint32_t>>().swap(uniq_pairs);
            });
            if (form.size() == n_genes) {
            // A copy lies elsewhere than its parent. A gene annotated as one exon whose reads suit a spliced gene in the same
            // place (the constant segments of immunoglobulins), more often than one elsewhere, is no copy.
            std::vector<uint64_t> here(n_genes, 0), elsewhere(n_genes, 0);
            for (size_t id = 0; id < reads.size(); ++id) if (reads[id]) for (uint32_t g : acc.gene_eq_pool[id]) if (!(form[g] & 1U)) {
                bool h = false, e = false;
                for (uint32_t o : acc.gene_eq_pool[id]) if (form[o] & 1U) ((form[o] >> 1) == (form[g] >> 1) ? h : e) = true;
                if (e) elsewhere[g] += reads[id]; else if (h) here[g] += reads[id];
            }
            const auto spliced = [&](size_t g) { return size_t((form[g] & 1U) != 0 || here[g] > elsewhere[g]); };
            double genes[2] = {2.0, 2.0}, seen[2] = {1.0, 1.0};
            for (size_t g = 0; g < n_genes; ++g) { genes[spliced(g)] += 1.0; seen[spliced(g)] += own[g]; }
            const double share[2] = {seen[0] / genes[0], seen[1] / genes[1]};
            for (size_t g = 0; g < n_genes; ++g) usual[g] = share[spliced(g)] / std::max(share[0], share[1]);
            }
        }

        // 4. Bucket-by-Bucket Parallel Per-Cell UMI Dedup + SQUAREM EM + Direct CSR Assembly!
        //    Only 1/32nd of cells reside in RAM at any instant!
        qr.X_tot.n_cols = n_genes; qr.X_tot.indptr.push_back(0);
        qr.X_spl.n_cols = n_genes; qr.X_spl.indptr.push_back(0);
        qr.X_uns.n_cols = n_genes; qr.X_uns.indptr.push_back(0);
        qr.X_amb.n_cols = n_genes; qr.X_amb.indptr.push_back(0);
        if (compute_isoforms) { qr.X_iso.n_cols = n_txs; qr.X_iso.indptr.push_back(0); }

        struct CellOut {
            std::string name;
            int64_t n_reads = 0;
            float tot_umis = 0.0f, spl_frac = 0.0f, uns_frac = 0.0f, mean_pep = 0.0f;
            std::vector<std::pair<uint32_t, float>> tot, spl, uns, amb, iso;
        };

        // The next shard is loaded while the cells of the current one are being quantified.
        ShardCells cur_sh, next_sh;
        load_shard(0, cur_sh);
        for (uint32_t sh = 0; sh < NS; ++sh) {
            struct Joiner { std::thread th; ~Joiner() { if (th.joinable()) th.join(); } } loader;
            if (sh + 1 < NS) {
                if (nt >= 2) loader.th = std::thread([&load_shard, &next_sh, sh]() { load_shard(sh + 1, next_sh); });
                else load_shard(sh + 1, next_sh);
            }
            if (cur_sh.err) std::rethrow_exception(cur_sh.err);
            for (int k = 0; k < 3; ++k) qr.unlike[k] = unlike[k].load();
            qr.unlike_cells = unlike_cells.load();
            const std::vector<PackedRec>& b_recs = cur_sh.recs;
            const auto& shard_cbs = cur_sh.names;
            const size_t n_sh_cells = shard_cbs.size();
            std::vector<CellOut> sh_outs(n_sh_cells);

            #pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
            for (size_t ci = 0; ci < n_sh_cells; ++ci) {
                CellOut& co = sh_outs[ci];
                co.name = shard_cbs[ci].first;
                struct Rows { const size_t *b, *e; const size_t* begin() const { return b; } const size_t* end() const { return e; } size_t size() const { return size_t(e - b); } };
                const uint32_t grp = shard_cbs[ci].second;
                const Rows ridxs{cur_sh.idx.data() + cur_sh.start[grp], cur_sh.idx.data() + cur_sh.start[grp + 1]};
                co.n_reads = static_cast<int64_t>(ridxs.size());
                double pep_sum = 0.0;
                for (size_t ri : ridxs) pep_sum += b_recs[ri].pep;
                co.mean_pep = static_cast<float>(pep_sum / std::max<size_t>(1, ridxs.size()));

                struct MolEqKey {
                    std::vector<uint32_t> genes;
                    std::vector<uint8_t> layers;  // per-gene layer: 0=spliced, 1=unspliced, 2=ambiguous
                    std::vector<uint8_t> weights; // quantized 1..255 relative weight (empty => all 1.0)
                    bool operator==(const MolEqKey& o) const { return genes == o.genes && layers == o.layers && weights == o.weights; }
                };
                struct MolEqHash {
                    size_t operator()(const MolEqKey& k) const noexcept {
                        uint64_t h = 0xcbf29ce484222325ULL;
                        for (uint32_t x : k.genes) { h ^= x; h *= 0x100000001b3ULL; }
                        h ^= 0x9e3779b97f4a7c15ULL;
                        for (uint8_t x : k.layers) { h ^= x; h *= 0x100000001b3ULL; }
                        for (uint8_t x : k.weights) { h ^= x; h *= 0x100000001b3ULL; }
                        return static_cast<size_t>(h);
                    }
                };
                std::unordered_map<MolEqKey, double, MolEqHash> eq_tot;
                std::unordered_map<std::vector<uint32_t>, double, VecU32Hash> eq_tx;

                auto mask_to_layer = [](uint8_t mk) -> uint8_t {
                    // One molecule: a read inside an intron means the intron is still there, whatever its other reads show.
                    if (mk & 2u) return 1;
                    return (mk == 1u) ? 0 : 2;
                };

                if (!has_umi) {
                    for (size_t ri : ridxs) {
                        const auto& rec = b_recs[ri];
                        const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                        const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                        MolEqKey mk;
                        mk.genes = gv;
                        if (gv.size() == 1 || meta.masks.empty()) {
                            mk.layers.assign(gv.size(), static_cast<uint8_t>(std::min<uint32_t>(2, rec.status())));
                        } else {
                            mk.layers.resize(gv.size());
                            for (size_t j = 0; j < gv.size(); ++j) mk.layers[j] = mask_to_layer(meta.masks[j]);
                        }
                        if (gv.size() > 1 && !meta.weights.empty()) mk.weights = meta.weights;
                        eq_tot[std::move(mk)] += 1.0;
                        if (compute_isoforms && rec.t_eq_id != UINT32_MAX) eq_tx[acc.tx_eq_pool[rec.t_eq_id]] += 1.0;
                    }
                } else {
                    std::vector<std::pair<uint64_t, size_t>> by_umi;
                    by_umi.reserve(ridxs.size());
                    for (size_t ri : ridxs) by_umi.push_back({b_recs[ri].umi_pk, ri});
                    std::sort(by_umi.begin(), by_umi.end());

                    struct PreMol {
                        uint64_t umi_pk;
                        uint32_t orig_cnt;
                        std::vector<uint32_t> g_union;
                        std::vector<size_t> rec_ids;
                    };
                    std::vector<PreMol> pre_mols;
                    pre_mols.reserve(by_umi.size());
                    for (size_t at = 0, to; at < by_umi.size(); at = to) {
                        const uint64_t upk = by_umi[at].first;
                        std::vector<size_t> u_recs;
                        for (to = at; to < by_umi.size() && by_umi[to].first == upk; ++to) u_recs.push_back(by_umi[to].second);
                        if (u_recs.size() == 1) {
                            const uint32_t eq = b_recs[u_recs[0]].g_eq_id;
                            pre_mols.push_back({upk, 1, acc.gene_eq_pool[eq], std::move(u_recs)});
                            continue;
                        }
                        std::sort(u_recs.begin(), u_recs.end(), [&](size_t a, size_t b) {
                            const auto& ga = acc.gene_eq_pool[b_recs[a].g_eq_id];
                            const auto& gb = acc.gene_eq_pool[b_recs[b].g_eq_id];
                            if (ga != gb) return ga < gb;
                            return b_recs[a].status() < b_recs[b].status();
                        });
                        std::vector<std::pair<std::vector<uint32_t>, std::vector<size_t>>> comps;
                        for (size_t ri : u_recs) {
                            const auto& gv = acc.gene_eq_pool[b_recs[ri].g_eq_id];
                            std::vector<size_t> hit_idx;
                            for (size_t k = 0; k < comps.size(); ++k) {
                                const auto& cg = comps[k].first;
                                bool ov = false;
                                size_t ia = 0, ib = 0;
                                while (ia < gv.size() && ib < cg.size()) {
                                    if (gv[ia] == cg[ib]) { ov = true; break; }
                                    if (gv[ia] < cg[ib]) ia++; else ib++;
                                }
                                if (ov) hit_idx.push_back(k);
                            }
                            if (hit_idx.empty()) comps.push_back({gv, {ri}});
                            else {
                                size_t b0 = hit_idx[0];
                                auto& bg = comps[b0].first; auto& br = comps[b0].second;
                                bg.insert(bg.end(), gv.begin(), gv.end());
                                br.push_back(ri);
                                for (size_t hi = hit_idx.size(); hi-- > 1; ) {
                                    size_t k = hit_idx[hi];
                                    bg.insert(bg.end(), comps[k].first.begin(), comps[k].first.end());
                                    br.insert(br.end(), comps[k].second.begin(), comps[k].second.end());
                                    comps.erase(comps.begin() + k);
                                }
                                std::sort(bg.begin(), bg.end());
                                bg.erase(std::unique(bg.begin(), bg.end()), bg.end());
                            }
                        }
                        for (auto& [cg, cr] : comps) pre_mols.push_back({upk, static_cast<uint32_t>(cr.size()), std::move(cg), std::move(cr)});
                    }

                    constexpr uint64_t FB_MASK = 0x7FFFFFFFFFFFFFFFULL;
                    auto umi_cmp = [&](uint64_t a, uint64_t b) -> int {
                        if (a == b) return 0;
                        const bool fa = (a >> 63) != 0, fb = (b >> 63) != 0;
                        if (fa != fb) return fa ? 1 : -1;
                        if (!fa) return (a < b) ? -1 : 1;
                        return acc.umi_fallback_pool[static_cast<size_t>(a & FB_MASK)].compare(
                            acc.umi_fallback_pool[static_cast<size_t>(b & FB_MASK)]
                        );
                    };

                    std::sort(pre_mols.begin(), pre_mols.end(), [&](const PreMol& a, const PreMol& b) {
                        if (a.orig_cnt != b.orig_cnt) return a.orig_cnt > b.orig_cnt;
                        if (int c = umi_cmp(a.umi_pk, b.umi_pk); c != 0) return c < 0;
                        return a.g_union < b.g_union;
                    });

                    // Compact 2-bit packed uint64_t directional UMI deduplication (~24 B/mol instead of 3.3 KB/mol!)
                    struct MolCluster {
                        uint64_t rep_umi;
                        uint32_t orig_cnt;
                        std::vector<uint32_t> g_union;
                        std::vector<size_t> rec_ids;
                    };
                    std::vector<MolCluster> mols;
                    mols.reserve(pre_mols.size());
                    // Only molecules read at least twice can take in another, so only they are looked up.
                    U64Lists umi_u64_idx;
                    std::unordered_map<uint64_t, std::vector<uint32_t>> umi_del1_idx;
                    if (has_varlen_umi) umi_del1_idx.reserve(pre_mols.size() * 4 + 16);

                    bool has_fallback_umi = false;
                    for (const auto& pm : pre_mols) {
                        if ((pm.umi_pk >> 63) != 0) { has_fallback_umi = true; break; }
                    }
                    std::unordered_map<std::string, std::vector<uint32_t>> umi_str_idx;
                    std::unordered_map<std::string, std::vector<uint32_t>> umi_str_del1_idx;
                    if (has_fallback_umi) {
                        umi_str_idx.reserve(pre_mols.size() * 2 + 16);
                        if (has_varlen_umi) umi_str_del1_idx.reserve(pre_mols.size() * 4 + 16);
                    }

                    std::vector<uint32_t> cand_mids;
                    for (auto& pm : pre_mols) {
                        cand_mids.clear();
                        if ((pm.umi_pk >> 63) == 0) {
                            size_t L = static_cast<size_t>((pm.umi_pk >> 58) & 31ULL);
                            if (L > 0) {
                                for_each_sub1_u64(pm.umi_pk, [&](uint64_t nb) {
                                    umi_u64_idx.append(nb, cand_mids);
                                });
                                if (has_varlen_umi) {
                                    auto itd = umi_del1_idx.find(pm.umi_pk);
                                    if (itd != umi_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    if (L > 1) {
                                        for (size_t i = 0; i < L; ++i) {
                                            umi_u64_idx.append(del1_u64(pm.umi_pk, i, L), cand_mids);
                                        }
                                    }
                                }
                                if (has_fallback_umi) {
                                    std::string us = unpack_dna_inline(pm.umi_pk);
                                    std::string tmp = us;
                                    for (size_t i = 0; i < L; ++i) {
                                        char orig = us[i];
                                        tmp[i] = 'N';
                                        auto it = umi_str_idx.find(tmp);
                                        if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                        tmp[i] = orig;
                                    }
                                    if (has_varlen_umi) {
                                        auto itd = umi_str_del1_idx.find(us);
                                        if (itd != umi_str_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    }
                                }
                            }
                        } else {
                            const std::string& us = acc.umi_fallback_pool[static_cast<size_t>(pm.umi_pk & 0x7FFFFFFFFFFFFFFFULL)];
                            size_t L = us.size();
                            if (L > 0) {
                                static constexpr char BASES[5] = {'A', 'C', 'G', 'T', 'N'};
                                std::string tmp = us;
                                for (size_t i = 0; i < L; ++i) {
                                    char orig = us[i];
                                    for (char alt : BASES) {
                                        if (alt == orig) continue;
                                        tmp[i] = alt;
                                        auto it = umi_str_idx.find(tmp);
                                        if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                        uint64_t pk_nb = 0;
                                        if (L <= 28 && pack_dna_inline(tmp, pk_nb)) umi_u64_idx.append(pk_nb, cand_mids);
                                    }
                                    tmp[i] = orig;
                                }
                                if (has_varlen_umi) {
                                    auto itd = umi_str_del1_idx.find(us);
                                    if (itd != umi_str_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    if (L > 1) {
                                        std::string del_s;
                                        del_s.reserve(L - 1);
                                        for (size_t i = 0; i < L; ++i) {
                                            del_s.assign(us, 0, i);
                                            del_s.append(us, i + 1, L - i - 1);
                                            auto it = umi_str_idx.find(del_s);
                                            if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                            uint64_t d_pk = 0;
                                            if (del_s.size() <= 28 && pack_dna_inline(del_s, d_pk)) umi_u64_idx.append(d_pk, cand_mids);
                                        }
                                    }
                                }
                            }
                        }

                        int best_m = -1;
                        uint32_t best_cnt = 0;
                        uint32_t req_parent = std::max<uint32_t>(2, 2 * pm.orig_cnt - 1);
                        if (!cand_mids.empty()) {
                            std::sort(cand_mids.begin(), cand_mids.end());
                            cand_mids.erase(std::unique(cand_mids.begin(), cand_mids.end()), cand_mids.end());
                            for (uint32_t mid : cand_mids) {
                                const auto& mc = mols[mid];
                                if (mc.orig_cnt < req_parent) continue;
                                bool share_g = false;
                                size_t ia = 0, ib = 0;
                                while (ia < pm.g_union.size() && ib < mc.g_union.size()) {
                                    if (pm.g_union[ia] == mc.g_union[ib]) { share_g = true; break; }
                                    if (pm.g_union[ia] < mc.g_union[ib]) ia++; else ib++;
                                }
                                if (!share_g) continue;
                                if (mc.orig_cnt > best_cnt || (mc.orig_cnt == best_cnt && best_m >= 0 && umi_cmp(mc.rep_umi, mols[best_m].rep_umi) < 0)) {
                                    best_cnt = mc.orig_cnt; best_m = static_cast<int>(mid);
                                }
                            }
                        }

                        if (best_m >= 0) {
                            auto& dst = mols[best_m];
                            dst.rec_ids.insert(dst.rec_ids.end(), pm.rec_ids.begin(), pm.rec_ids.end());
                            dst.g_union.insert(dst.g_union.end(), pm.g_union.begin(), pm.g_union.end());
                            std::sort(dst.g_union.begin(), dst.g_union.end());
                            dst.g_union.erase(std::unique(dst.g_union.begin(), dst.g_union.end()), dst.g_union.end());
                        } else {
                            uint32_t mid = static_cast<uint32_t>(mols.size());
                            uint64_t upk = pm.umi_pk;
                            mols.push_back({upk, pm.orig_cnt, std::move(pm.g_union), std::move(pm.rec_ids)});
                            if (pm.orig_cnt < 2) continue;
                            if ((upk >> 63) == 0) {
                                size_t L = static_cast<size_t>((upk >> 58) & 31ULL);
                                if (L > 0) {
                                    umi_u64_idx.add(upk, mid);
                                    if (has_varlen_umi && L > 1) {
                                        for (size_t i = 0; i < L; ++i) umi_del1_idx[del1_u64(upk, i, L)].push_back(mid);
                                    }
                                }
                            } else {
                                const std::string& us = acc.umi_fallback_pool[static_cast<size_t>(upk & 0x7FFFFFFFFFFFFFFFULL)];
                                size_t L = us.size();
                                if (L > 0) {
                                    umi_str_idx[us].push_back(mid);
                                    if (has_varlen_umi && L > 1) {
                                        std::string del_s;
                                        del_s.reserve(L - 1);
                                        for (size_t i = 0; i < L; ++i) {
                                            del_s.assign(us, 0, i);
                                            del_s.append(us, i + 1, L - i - 1);
                                            umi_str_del1_idx[del_s].push_back(mid);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    std::unordered_map<uint32_t, uint32_t> single_g_mol_cnt;
                    if (apply_renyi2 && m_eff > 100.0) {
                        for (const auto& m : mols) {
                            if (m.g_union.size() == 1) single_g_mol_cnt[m.g_union[0]]++;
                        }
                        auto& ts = tls_ustats[static_cast<size_t>(omp_get_thread_num())];
                        for (const auto& m : mols) {
                            if ((m.rep_umi >> 63) == 0) {
                                size_t lu = static_cast<size_t>((m.rep_umi >> 58) & 31ULL);
                                if (lu == umi_mode_len) {
                                    for (size_t j = 0; j < lu && j < 20; ++j) {
                                        uint64_t b = (m.rep_umi >> (2ULL * j)) & 3ULL;
                                        ts.pos_cnt[j][b]++;
                                        ts.pos_tot[j]++;
                                    }
                                }
                            }
                            size_t cb = std::min<size_t>(CAV_MAX_C, std::max<size_t>(1, m.orig_cnt));
                            ts.pcr_all[cb]++;
                            if (m.g_union.size() == 1) {
                                auto it = single_g_mol_cnt.find(m.g_union[0]);
                                if (it != single_g_mol_cnt.end() && double(it->second) < unsat_cut) {
                                    ts.pcr_unsat[cb]++;
                                }
                            }
                        }
                    }

                    for (const auto& m : mols) {
                        std::vector<uint32_t> g_inter;
                        bool first_g = true;
                        for (size_t ri : m.rec_ids) {
                            const auto& gv = acc.gene_eq_pool[b_recs[ri].g_eq_id];
                            if (first_g) { g_inter = gv; first_g = false; }
                            else if (!g_inter.empty()) {
                                std::vector<uint32_t> tmp;
                                std::set_intersection(g_inter.begin(), g_inter.end(), gv.begin(), gv.end(), std::back_inserter(tmp));
                                g_inter.swap(tmp);
                            }
                        }
                        std::vector<uint32_t> g_final = g_inter.empty() ? m.g_union : std::move(g_inter);
                        MolEqKey mk;
                        if (g_final.size() == 1) {
                            uint32_t g0 = g_final[0];
                            uint8_t comb_mask = 0;
                            for (size_t ri : m.rec_ids) {
                                const auto& rec = b_recs[ri];
                                const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                                const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                                if (gv.size() == 1 || meta.masks.empty()) {
                                    comb_mask |= static_cast<uint8_t>(1u << std::min<uint32_t>(2, rec.status()));
                                } else {
                                    auto it = std::lower_bound(gv.begin(), gv.end(), g0);
                                    if (it != gv.end() && *it == g0) comb_mask |= meta.masks[size_t(it - gv.begin())];
                                }
                            }
                            mk.genes = std::move(g_final);
                            mk.layers = {comb_mask ? mask_to_layer(comb_mask) : uint8_t(2)};
                        } else if (m.rec_ids.size() == 1) {
                            const auto& rec = b_recs[m.rec_ids[0]];
                            const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                            mk.genes = std::move(g_final);
                            if (meta.masks.size() == mk.genes.size()) {
                                mk.layers.resize(mk.genes.size());
                                for (size_t j = 0; j < mk.genes.size(); ++j) mk.layers[j] = mask_to_layer(meta.masks[j]);
                            } else {
                                mk.layers.assign(mk.genes.size(), static_cast<uint8_t>(std::min<uint32_t>(2, rec.status())));
                            }
                            if (meta.weights.size() == mk.genes.size()) mk.weights = meta.weights;
                        } else {
                            const size_t ng = g_final.size();
                            std::vector<uint8_t> cmask(ng, 0);
                            std::vector<WeightProduct> products(ng);
                            bool weighted = false;
                            for (size_t ri : m.rec_ids) {
                                const auto& rec = b_recs[ri];
                                const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                                const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                                const bool use = meta.weights.size() == gv.size();
                                weighted |= use;
                                size_t ig = 0;
                                for (size_t j = 0; j < ng; ++j) {
                                    while (ig < gv.size() && gv[ig] < g_final[j]) ++ig;
                                    const bool present = ig < gv.size() && gv[ig] == g_final[j];
                                    if (present) cmask[j] |= (meta.masks.size() == gv.size()) ? meta.masks[ig] : static_cast<uint8_t>(1u << std::min<uint32_t>(2, rec.status()));
                                    if (use) products[j].multiply(present ? meta.weights[ig] : 255);
                                }
                            }
                            mk.genes = std::move(g_final);
                            mk.layers.resize(ng);
                            for (size_t j = 0; j < ng; ++j) mk.layers[j] = cmask[j] ? mask_to_layer(cmask[j]) : uint8_t(2);
                            if (weighted) {
                                mk.weights = WeightProduct::relative(products, m.rec_ids.size(), [&](size_t i, size_t j) -> uint8_t {
                                    const auto id = b_recs[m.rec_ids[i]].g_eq_id;
                                    const auto& gv = acc.gene_eq_pool[id];
                                    const auto& weights = acc.gene_eq_meta[id].weights;
                                    if (weights.size() != gv.size()) return 255;
                                    const auto it = std::lower_bound(gv.begin(), gv.end(), mk.genes[j]);
                                    return it != gv.end() && *it == mk.genes[j] ? weights[size_t(it - gv.begin())] : 255;
                                });
                            }
                        }
                        eq_tot[std::move(mk)] += 1.0;

                        if (compute_isoforms) {
                            std::vector<uint32_t> t_inter, t_union;
                            bool first_t = true;
                            for (size_t ri : m.rec_ids) {
                                uint32_t tid = b_recs[ri].t_eq_id;
                                if (tid == UINT32_MAX) continue;
                                const auto& tv = acc.tx_eq_pool[tid];
                                t_union.insert(t_union.end(), tv.begin(), tv.end());
                                if (first_t) { t_inter = tv; first_t = false; }
                                else if (!t_inter.empty()) {
                                    std::vector<uint32_t> tmp;
                                    std::set_intersection(t_inter.begin(), t_inter.end(), tv.begin(), tv.end(), std::back_inserter(tmp));
                                    t_inter.swap(tmp);
                                }
                            }
                            if (!t_inter.empty()) eq_tx[t_inter] += 1.0;
                            else if (!t_union.empty()) {
                                std::sort(t_union.begin(), t_union.end());
                                t_union.erase(std::unique(t_union.begin(), t_union.end()), t_union.end());
                                eq_tx[t_union] += 1.0;
                            }
                        }
                    }
                }

                // how well gene j of a set accounts for its molecules, before counting how many there are
                auto fit = [&](const MolEqKey& mk, size_t j) { return usual[mk.genes[j]] * (mk.weights.size() == mk.genes.size() ? double(mk.weights[j]) / 255.0 : 1.0); };
                std::vector<EqItem> g_items;
                g_items.reserve(eq_tot.size());
                for (const auto& [mk, c] : eq_tot) {
                    std::vector<float> fw;
                    if (mk.genes.size() > 1) for (size_t j = 0; j < mk.genes.size(); ++j) fw.push_back(float(fit(mk, j)));
                    g_items.push_back({mk.genes, c, std::move(fw)});
                }
                std::sort(g_items.begin(), g_items.end(), [](const EqItem& a, const EqItem& b) {
                    if (a.genes != b.genes) return a.genes < b.genes;
                    return a.weights < b.weights;
                });
                // Merge identical (genes, weights) differing only by splice layer before EM
                std::vector<EqItem> g_em_items;
                g_em_items.reserve(g_items.size());
                for (auto& it : g_items) {
                    if (!g_em_items.empty() && g_em_items.back().genes == it.genes && g_em_items.back().weights == it.weights) {
                        g_em_items.back().count += it.count;
                    } else {
                        g_em_items.push_back(std::move(it));
                    }
                }

                std::vector<std::pair<uint32_t, double>> g_tot, t_tot;
                std::unordered_map<uint32_t, double> theta_g, theta_t;
                solve_cell_em_squarem(g_em_items, g_tot, theta_g, 1e-3, 200, &lib_uniq_cells, form.size() == n_genes ? &form : nullptr);
                if (compute_isoforms && !eq_tx.empty()) {
                    std::vector<EqItem> tx_items; tx_items.reserve(eq_tx.size());
                    for (const auto& [gv, c] : eq_tx) tx_items.push_back({gv, c, {}});
                    std::sort(tx_items.begin(), tx_items.end(), [](const EqItem& a, const EqItem& b) { return a.genes < b.genes; });
                    solve_cell_em_squarem(tx_items, t_tot, theta_t);
                }

                // Single-pass per-gene splice-typed projection: exact algebraic S + U + A == X,
                // sorted deterministically by key so floating-point summation is 100% order-invariant!
                std::vector<const std::pair<const MolEqKey, double>*> eq_sorted;
                eq_sorted.reserve(eq_tot.size());
                for (const auto& kv : eq_tot) eq_sorted.push_back(&kv);
                std::sort(eq_sorted.begin(), eq_sorted.end(), [](const auto* a, const auto* b) {
                    if (a->first.genes != b->first.genes) return a->first.genes < b->first.genes;
                    if (a->first.weights != b->first.weights) return a->first.weights < b->first.weights;
                    return a->first.layers < b->first.layers;
                });
                std::unordered_map<uint32_t, double> g_spl, g_uns, g_amb, g_tot_map;
                for (const auto* kvp : eq_sorted) {
                    const auto& mk = kvp->first;
                    const double c = kvp->second;
                    if (mk.genes.size() == 1) {
                        uint32_t g = mk.genes[0];
                        g_tot_map[g] += c;
                        uint8_t ly = mk.layers.empty() ? 2 : mk.layers[0];
                        if (ly == 0) g_spl[g] += c; else if (ly == 1) g_uns[g] += c; else g_amb[g] += c;
                        continue;
                    }
                    double s = 0.0;
                    for (size_t j = 0; j < mk.genes.size(); ++j) {
                        auto it = theta_g.find(mk.genes[j]);
                        double th = (it != theta_g.end()) ? it->second : 0.0;
                        double w = fit(mk, j);
                        s += w * th;
                    }
                    if (s > 1e-300) {
                        double inv = c / s;
                        for (size_t j = 0; j < mk.genes.size(); ++j) {
                            auto it = theta_g.find(mk.genes[j]);
                            double th = (it != theta_g.end()) ? it->second : 0.0;
                            double w = fit(mk, j);
                            double v = w * th * inv;
                            if (v > 0.0) {
                                uint32_t g = mk.genes[j];
                                g_tot_map[g] += v;
                                uint8_t ly = mk.layers[j];
                                if (ly == 0) g_spl[g] += v; else if (ly == 1) g_uns[g] += v; else g_amb[g] += v;
                            }
                        }
                    } else {
                        double ws = 0.0;
                        for (size_t j = 0; j < mk.genes.size(); ++j) ws += fit(mk, j);
                        for (size_t j = 0; j < mk.genes.size(); ++j) {
                            double w = ws > 1e-300 ? fit(mk, j) / ws : 1.0 / double(mk.genes.size());
                            double v = c * w;
                            uint32_t g = mk.genes[j];
                            g_tot_map[g] += v;
                            uint8_t ly = mk.layers[j];
                            if (ly == 0) g_spl[g] += v; else if (ly == 1) g_uns[g] += v; else g_amb[g] += v;
                        }
                    }
                }
                g_tot.clear(); g_tot.reserve(g_tot_map.size());
                for (const auto& [g, v] : g_tot_map) if (v > 1e-12) g_tot.push_back({g, v});

                // Saturation correction is applied smoothly post-shard via top-down acyclic cavity inversion.

                std::sort(g_tot.begin(), g_tot.end());
                double tot_u = 0.0, spl_u = 0.0, uns_u = 0.0;
                co.tot.reserve(g_tot.size());
                for (const auto& [g, v] : g_tot) { tot_u += v; co.tot.push_back({g, static_cast<float>(v)}); }
                for (const auto& [g, v] : g_spl) spl_u += v;
                for (const auto& [g, v] : g_uns) uns_u += v;
                auto sort_map = [](const std::unordered_map<uint32_t, double>& mp, std::vector<std::pair<uint32_t, float>>& dst) {
                    dst.reserve(mp.size());
                    for (const auto& [g, v] : mp) if (v > 1e-9) dst.push_back({g, static_cast<float>(v)});
                    std::sort(dst.begin(), dst.end());
                };
                sort_map(g_spl, co.spl);
                sort_map(g_uns, co.uns);
                sort_map(g_amb, co.amb);
                if (compute_isoforms) {
                    std::sort(t_tot.begin(), t_tot.end());
                    co.iso.reserve(t_tot.size());
                    for (const auto& [t, v] : t_tot) co.iso.push_back({t, static_cast<float>(v)});
                }
                co.tot_umis = static_cast<float>(tot_u);
                co.spl_frac = static_cast<float>(spl_u / std::max(1.0, tot_u));
                co.uns_frac = static_cast<float>(uns_u / std::max(1.0, tot_u));
            }

            // Append this shard's cells directly to final CSRs and immediately free shard memory!
            for (size_t ci = 0; ci < n_sh_cells; ++ci) {
                auto& co = sh_outs[ci];
                qr.obs_names.push_back(std::move(co.name));
                qr.obs_reads.push_back(co.n_reads);
                qr.obs_umis.push_back(co.tot_umis);
                qr.obs_genes.push_back(static_cast<int64_t>(co.tot.size()));
                qr.obs_pep.push_back(co.mean_pep);
            }
            auto append = [&](CSRMatrix& X, std::vector<std::pair<uint32_t, float>> CellOut::* part) {
                const size_t row0 = X.indptr.size() - 1;
                X.indptr.resize(row0 + 1 + n_sh_cells);
                int64_t at = static_cast<int64_t>(X.indices.size());
                for (size_t ci = 0; ci < n_sh_cells; ++ci) { at += static_cast<int64_t>((sh_outs[ci].*part).size()); X.indptr[row0 + 1 + ci] = at; }
                X.indices.resize(static_cast<size_t>(at)); X.data.resize(static_cast<size_t>(at));
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (size_t ci = 0; ci < n_sh_cells; ++ci) {
                    size_t o = static_cast<size_t>(X.indptr[row0 + ci]);
                    for (const auto& [g, v] : sh_outs[ci].*part) { X.indices[o] = int32_t(g); X.data[o] = v; ++o; }
                }
            };
            append(qr.X_tot, &CellOut::tot);
            append(qr.X_spl, &CellOut::spl);
            append(qr.X_uns, &CellOut::uns);
            append(qr.X_amb, &CellOut::amb);
            if (compute_isoforms) append(qr.X_iso, &CellOut::iso);
            if (loader.th.joinable()) loader.th.join();
            std::swap(cur_sh, next_sh);
        }
    }

    const size_t n_cells = qr.obs_names.size();
    qr.X_tot.n_rows = qr.X_spl.n_rows = qr.X_uns.n_rows = qr.X_amb.n_rows = static_cast<uint32_t>(n_cells);
    if (compute_isoforms) qr.X_iso.n_rows = static_cast<uint32_t>(n_cells);

    // 4b. Top-down acyclic cavity inversion for directional edit-1 UMI saturation
    //     using per-position deduplicated M_eff and empirical single-molecule PCR PMF.
    const std::vector<float> x_tot_presat = qr.X_tot.data;
    if (apply_renyi2 && has_umi && n_cells > 0) {
        ThreadUmiStats gstat;
        for (const auto& ts : tls_ustats) {
            for (size_t j = 0; j < 20; ++j) {
                gstat.pos_tot[j] += ts.pos_tot[j];
                for (int b = 0; b < 4; ++b) gstat.pos_cnt[j][b] += ts.pos_cnt[j][b];
            }
            for (size_t c = 0; c <= CAV_MAX_C; ++c) {
                gstat.pcr_unsat[c] += ts.pcr_unsat[c];
                gstat.pcr_all[c] += ts.pcr_all[c];
            }
        }
        double eff_m = m_eff;
        double k_nb = 3.0 * double(std::max<size_t>(1, umi_mode_len));
        if (umi_mode_len >= 1 && gstat.pos_tot[0] >= 20) {
            double pm = 1.0, pknb = 0.0;
            bool ok_pos = true;
            for (size_t j = 0; j < umi_mode_len; ++j) {
                if (gstat.pos_tot[j] < 20) { ok_pos = false; break; }
                double inv_t = 1.0 / double(gstat.pos_tot[j]);
                double p2 = 0.0;
                for (int b = 0; b < 4; ++b) { double pb = double(gstat.pos_cnt[j][b]) * inv_t; p2 += pb * pb; }
                if (p2 <= 0.0) { ok_pos = false; break; }
                pm *= (1.0 / p2);
                pknb += (1.0 - p2) / p2;
            }
            if (ok_pos && std::isfinite(pm) && pm > 1.0) { eff_m = pm; k_nb = pknb; }
        }
        qr.umi_m_eff = eff_m;

        if (eff_m > 100.0) {
            double max_u = 0.0;
            for (float v : qr.X_tot.data) if (double(v) > max_u) max_u = double(v);
            if (max_u * k_nb / eff_m > 1e-6) {
                uint64_t n_unsat = 0;
                for (size_t c = 1; c <= CAV_MAX_C; ++c) n_unsat += gstat.pcr_unsat[c];
                const uint64_t* hist = (n_unsat >= 50) ? gstat.pcr_unsat : gstat.pcr_all;
                CavityInverter inv;
                inv.fit(eff_m, double(std::max<size_t>(1, umi_mode_len)), k_nb, hist, CAV_MAX_C);
                if (inv.valid) {
                    int64_t n_over = 0;
                    for (size_t ci = 0; ci < n_cells; ++ci) {
                        int64_t t0i = qr.X_tot.indptr[ci], t1i = qr.X_tot.indptr[ci + 1];
                        int64_t sp = qr.X_spl.indptr[ci], se = qr.X_spl.indptr[ci + 1];
                        int64_t up = qr.X_uns.indptr[ci], ue = qr.X_uns.indptr[ci + 1];
                        int64_t ap = qr.X_amb.indptr[ci], ae = qr.X_amb.indptr[ci + 1];
                        double row_sum = 0.0;
                        bool row_changed = false;
                        for (int64_t ti = t0i; ti < t1i; ++ti) {
                            double u = double(qr.X_tot.data[ti]);
                            bool ov = false;
                            double u_c = inv.invert(u, ov);
                            if (ov) n_over++;
                            double sc = (u > 1e-12) ? (u_c / u) : 1.0;
                            if (std::abs(sc - 1.0) > 1e-7) {
                                int32_t g = qr.X_tot.indices[ti];
                                float sf = 0.0f, uf = 0.0f, af = 0.0f;
                                while (sp < se && qr.X_spl.indices[sp] < g) ++sp;
                                if (sp < se && qr.X_spl.indices[sp] == g) { sf = static_cast<float>(double(qr.X_spl.data[sp]) * sc); qr.X_spl.data[sp] = sf; }
                                while (up < ue && qr.X_uns.indices[up] < g) ++up;
                                if (up < ue && qr.X_uns.indices[up] == g) { uf = static_cast<float>(double(qr.X_uns.data[up]) * sc); qr.X_uns.data[up] = uf; }
                                while (ap < ae && qr.X_amb.indices[ap] < g) ++ap;
                                if (ap < ae && qr.X_amb.indices[ap] == g) { af = static_cast<float>(double(qr.X_amb.data[ap]) * sc); qr.X_amb.data[ap] = af; }
                                float sum_f = sf + uf + af;
                                qr.X_tot.data[ti] = (sum_f > 0.0f) ? sum_f : static_cast<float>(u_c);
                                row_changed = true;
                            }
                            row_sum += double(qr.X_tot.data[ti]);
                        }
                        if (row_changed) qr.obs_umis[ci] = static_cast<float>(row_sum);
                    }
                    qr.n_oversaturated_entries = n_over;
                }
            }
        }
    }

    // 5. Output row order is deterministic (content-hashed shard order, sorted lexicographically within each shard).

    // 6. Compositional Ambient-Profile Cell Caller (2-sample G-test + 31x5-fold Saddlepoint/Conformal LRT, BH FDR = 0.01; legacy C ABI name call_cells_dm_gtest_csr)
    std::vector<uint64_t> bc_hashes(n_cells, 0ULL);
    for (size_t i = 0; i < n_cells; ++i) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char ch : qr.obs_names[i]) { h ^= uint64_t(ch); h *= 1099511628211ULL; }
        bc_hashes[i] = h;
    }
    qr.n_cells_called = call_cells_dm_gtest_csr(
        n_cells, n_genes,
        qr.X_tot.indptr.data(), qr.X_tot.indices.data(), x_tot_presat.data(),
        qr.obs_p_cell, qr.obs_is_cell, nt, 0.01, 2048, 42ULL,
        n_cells ? bc_hashes.data() : nullptr
    );

    qr.quant_sec = omp_get_wtime() - t0;
    return qr;
}

} // namespace vernier
