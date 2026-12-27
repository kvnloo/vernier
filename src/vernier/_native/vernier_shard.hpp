#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "vernier_quant.hpp"

namespace vernier {

// Compact RFC 6234 SHA-256 for deterministic index & shard header verification (zero external deps).
struct Sha256 {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t blen = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t b[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) |
                   (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            size_t take = std::min(len, 64 - blen);
            std::memcpy(buf + blen, p, take);
            blen += take; p += take; len -= take;
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }

    template <typename T>
    void update_pod(const T& v) { update(&v, sizeof(T)); }

    void update_str(const std::string& s) {
        uint64_t n = static_cast<uint64_t>(s.size());
        update_pod(n);
        if (n > 0) update(s.data(), s.size());
    }

    std::string hex_digest() {
        uint64_t bits = total_bits;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (blen != 56) update(&z, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        update(len_be, 8);
        static constexpr char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = HEX[(st[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }
};


static constexpr char VERNIER_SHARD_MAGIC[8] = {'V','R','N','S','H','D','0','1'};
static constexpr uint32_t VERNIER_SHARD_VERSION = 2;
static constexpr uint64_t VERNIER_SHARD_TRAILER = 0x56524E534844454EULL; // "VRNSHDEN"

static constexpr uint32_t SHARD_FLAG_IS_SS3 = 1u << 0;
static constexpr uint32_t SHARD_FLAG_COMPUTE_ISOFORMS = 1u << 1;
static constexpr uint32_t SHARD_FLAG_HAS_SPOT_RANGE = 1u << 2;
static constexpr uint32_t SHARD_KNOWN_FLAGS = SHARD_FLAG_IS_SS3 | SHARD_FLAG_COMPUTE_ISOFORMS | SHARD_FLAG_HAS_SPOT_RANGE;

struct ShardHeaderMeta {
    uint32_t version = VERNIER_SHARD_VERSION;
    uint32_t flags = 0;
    std::string index_sha256;
    uint32_t n_genes = 0;
    uint32_t n_txs = 0;
    std::string layout_json;
    std::string source_id;
    uint64_t spot_start = 0;
    uint64_t spot_end = 0;
    uint64_t total_reads = 0;
    uint64_t mapped_reads = 0;
    uint64_t gene_assigned = 0;
    uint64_t n_spliced = 0;
    uint64_t n_unspliced = 0;
    uint64_t n_ambig = 0;
    uint64_t n_umi_reads = 0;
    uint64_t n_internal_reads = 0;
    int32_t inferred_strand = 0;
};

namespace detail {

struct FileGuard {
    FILE* fp = nullptr;
    explicit FileGuard(FILE* f) : fp(f) {}
    ~FileGuard() { if (fp) std::fclose(fp); }
    FileGuard(const FileGuard&) = delete;
    FileGuard& operator=(const FileGuard&) = delete;
};

static inline void wr_exact(FILE* fp, const void* ptr, size_t bytes, const std::string& path, Sha256* hasher = nullptr) {
    if (bytes > 0) {
        if (hasher) hasher->update(ptr, bytes);
        if (std::fwrite(ptr, 1, bytes, fp) != bytes) {
            throw std::runtime_error("Disk write error writing VERNIER shard: " + path);
        }
    }
}

static inline void rd_exact(FILE* fp, void* ptr, size_t bytes, const std::string& path, Sha256* hasher = nullptr) {
    if (bytes > 0) {
        if (std::fread(ptr, 1, bytes, fp) != bytes) {
            throw std::runtime_error("Truncated or corrupt VERNIER shard: " + path);
        }
        if (hasher) hasher->update(ptr, bytes);
    }
}

template <typename T>
static inline void wr_pod(FILE* fp, const T& v, const std::string& path, Sha256* hasher = nullptr) {
    wr_exact(fp, &v, sizeof(T), path, hasher);
}

template <typename T>
static inline T rd_pod(FILE* fp, const std::string& path, Sha256* hasher = nullptr) {
    T v{};
    rd_exact(fp, &v, sizeof(T), path, hasher);
    return v;
}

static inline void wr_str(FILE* fp, const std::string& s, const std::string& path, Sha256* hasher = nullptr) {
    uint32_t n = static_cast<uint32_t>(s.size());
    wr_pod(fp, n, path, hasher);
    if (n > 0) wr_exact(fp, s.data(), n, path, hasher);
}

static inline std::string rd_str(FILE* fp, const std::string& path, uint32_t max_len = 64u * 1024u * 1024u, Sha256* hasher = nullptr) {
    uint32_t n = rd_pod<uint32_t>(fp, path, hasher);
    if (n > max_len) throw std::runtime_error("Corrupt string length in VERNIER shard: " + path);
    std::string s(n, '\0');
    if (n > 0) rd_exact(fp, s.data(), n, path, hasher);
    return s;
}

static inline uint64_t write_accumulator(FILE* fp, MolAccumulator& acc, const std::string& path, Sha256* hasher) {
    acc.finalize_writes();
    for (int b = 0; b < 4; ++b) wr_pod(fp, acc.umi_base_cnt[b], path, hasher);
    wr_pod(fp, acc.umi_len_sum, path, hasher);
    wr_pod(fp, acc.umi_n_obs, path, hasher);
    uint64_t min_u = (acc.min_umi_len == SIZE_MAX) ? UINT64_MAX : static_cast<uint64_t>(acc.min_umi_len);
    uint64_t max_u = static_cast<uint64_t>(acc.max_umi_len);
    wr_pod(fp, min_u, path, hasher);
    wr_pod(fp, max_u, path, hasher);

    uint64_t n_cb_fb = static_cast<uint64_t>(acc.cb_fallback_pool.size());
    wr_pod(fp, n_cb_fb, path, hasher);
    for (const auto& s : acc.cb_fallback_pool) wr_str(fp, s, path, hasher);

    uint64_t n_umi_fb = static_cast<uint64_t>(acc.umi_fallback_pool.size());
    wr_pod(fp, n_umi_fb, path, hasher);
    for (const auto& s : acc.umi_fallback_pool) wr_str(fp, s, path, hasher);

    uint64_t n_geq = static_cast<uint64_t>(acc.gene_eq_pool.size());
    wr_pod(fp, n_geq, path, hasher);
    for (size_t i = 0; i < acc.gene_eq_pool.size(); ++i) {
        const auto& gv = acc.gene_eq_pool[i];
        uint32_t gl = static_cast<uint32_t>(gv.size());
        wr_pod(fp, gl, path, hasher);
        if (gl > 0) wr_exact(fp, gv.data(), gl * sizeof(uint32_t), path, hasher);
        const auto& gm = acc.gene_eq_meta[i];
        uint32_t ml = static_cast<uint32_t>(gm.masks.size());
        wr_pod(fp, ml, path, hasher);
        if (ml > 0) wr_exact(fp, gm.masks.data(), ml, path, hasher);
        uint32_t wl = static_cast<uint32_t>(gm.weights.size());
        wr_pod(fp, wl, path, hasher);
        if (wl > 0) wr_exact(fp, gm.weights.data(), wl, path, hasher);
    }

    uint64_t n_teq = static_cast<uint64_t>(acc.tx_eq_pool.size());
    wr_pod(fp, n_teq, path, hasher);
    for (const auto& tv : acc.tx_eq_pool) {
        uint32_t tl = static_cast<uint32_t>(tv.size());
        wr_pod(fp, tl, path, hasher);
        if (tl > 0) wr_exact(fp, tv.data(), tl * sizeof(uint32_t), path, hasher);
    }

    uint64_t tot_written = 0;
    wr_pod(fp, static_cast<uint32_t>(MolAccumulator::N_SHARDS), path, hasher);
    std::vector<PackedRec> chunk(65536);
    for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
        if (!acc.spilled) {
            uint64_t n = static_cast<uint64_t>(acc.shard_bufs[sh].size());
            wr_pod(fp, n, path, hasher);
            if (n > 0) wr_exact(fp, acc.shard_bufs[sh].data(), n * sizeof(PackedRec), path, hasher);
            tot_written += n;
        } else {
            uint64_t n = acc.shard_disk_recs[sh];
            wr_pod(fp, n, path, hasher);
            if (n > 0) {
                FileGuard sfg(std::fopen(acc.shard_paths[sh].c_str(), "rb"));
                if (!sfg.fp) throw std::runtime_error("Cannot reopen quantification spill shard: " + acc.shard_paths[sh]);
                uint64_t rem = n;
                while (rem > 0) {
                    size_t take = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
                    if (std::fread(chunk.data(), sizeof(PackedRec), take, sfg.fp) != take) {
                        throw std::runtime_error("Read error streaming spill shard into .vsh");
                    }
                    wr_exact(fp, chunk.data(), take * sizeof(PackedRec), path, hasher);
                    rem -= take;
                    tot_written += take;
                }
            }
        }
    }
    return tot_written;
}

static inline uint64_t stream_merge_accumulator(
    FILE* fp,
    MolAccumulator& dst,
    const std::string& path,
    uint32_t expected_n_genes,
    uint32_t expected_n_txs,
    Sha256* hasher
) {
    for (int b = 0; b < 4; ++b) dst.umi_base_cnt[b] += rd_pod<uint64_t>(fp, path, hasher);
    dst.umi_len_sum += rd_pod<uint64_t>(fp, path, hasher);
    dst.umi_n_obs += rd_pod<uint64_t>(fp, path, hasher);
    uint64_t min_u = rd_pod<uint64_t>(fp, path, hasher);
    uint64_t max_u = rd_pod<uint64_t>(fp, path, hasher);
    if (min_u != UINT64_MAX && static_cast<size_t>(min_u) < dst.min_umi_len) dst.min_umi_len = static_cast<size_t>(min_u);
    if (static_cast<size_t>(max_u) > dst.max_umi_len) dst.max_umi_len = static_cast<size_t>(max_u);

    uint64_t n_cb_fb = rd_pod<uint64_t>(fp, path, hasher);
    if (n_cb_fb > (1ULL << 28)) throw std::runtime_error("Corrupt cb_fallback_pool size in VERNIER shard: " + path);
    std::vector<uint64_t> cb_fb_remap(static_cast<size_t>(n_cb_fb));
    for (uint64_t i = 0; i < n_cb_fb; ++i) {
        cb_fb_remap[static_cast<size_t>(i)] = dst.encode_cb(rd_str(fp, path, 65536, hasher));
    }

    uint64_t n_umi_fb = rd_pod<uint64_t>(fp, path, hasher);
    if (n_umi_fb > (1ULL << 28)) throw std::runtime_error("Corrupt umi_fallback_pool size in VERNIER shard: " + path);
    std::vector<uint64_t> umi_fb_remap(static_cast<size_t>(n_umi_fb));
    for (uint64_t i = 0; i < n_umi_fb; ++i) {
        umi_fb_remap[static_cast<size_t>(i)] = dst.encode_umi(rd_str(fp, path, 65536, hasher));
    }

    uint64_t n_geq = rd_pod<uint64_t>(fp, path, hasher);
    if (n_geq > (1ULL << 28)) throw std::runtime_error("Corrupt gene_eq_pool size in VERNIER shard: " + path);
    std::vector<uint32_t> geq_remap(static_cast<size_t>(n_geq));
    std::vector<uint32_t> gv;
    std::vector<uint8_t> gm, gw;
    for (uint64_t i = 0; i < n_geq; ++i) {
        uint32_t gl = rd_pod<uint32_t>(fp, path, hasher);
        if (gl == 0 || gl > expected_n_genes) {
            throw std::runtime_error("Corrupt gene equivalence class length (" + std::to_string(gl) + ") in VERNIER shard: " + path);
        }
        gv.resize(gl);
        rd_exact(fp, gv.data(), gl * sizeof(uint32_t), path, hasher);
        for (uint32_t g : gv) {
            if (g >= expected_n_genes) {
                throw std::runtime_error("Corrupt out-of-range gene ID (" + std::to_string(g) + " >= " + std::to_string(expected_n_genes) + ") in VERNIER shard: " + path);
            }
        }
        uint32_t ml = rd_pod<uint32_t>(fp, path, hasher);
        if (ml != 0 && ml != gl) {
            throw std::runtime_error("Corrupt gene splice-mask length in VERNIER shard: " + path);
        }
        gm.resize(ml);
        if (ml > 0) rd_exact(fp, gm.data(), ml, path, hasher);
        uint32_t wl = rd_pod<uint32_t>(fp, path, hasher);
        if (wl != 0 && wl != gl) {
            throw std::runtime_error("Corrupt gene weight length in VERNIER shard: " + path);
        }
        gw.resize(wl);
        if (wl > 0) rd_exact(fp, gw.data(), wl, path, hasher);
        geq_remap[static_cast<size_t>(i)] = dst.intern_gene_eq(
            gv, 0,
            gm.empty() ? nullptr : &gm,
            gw.empty() ? nullptr : &gw
        );
    }

    uint64_t n_teq = rd_pod<uint64_t>(fp, path, hasher);
    if (n_teq > (1ULL << 28)) throw std::runtime_error("Corrupt tx_eq_pool size in VERNIER shard: " + path);
    std::vector<uint32_t> teq_remap(static_cast<size_t>(n_teq));
    std::vector<uint32_t> tv;
    for (uint64_t i = 0; i < n_teq; ++i) {
        uint32_t tl = rd_pod<uint32_t>(fp, path, hasher);
        if (tl > expected_n_txs) {
            throw std::runtime_error("Corrupt transcript equivalence class length (" + std::to_string(tl) + ") in VERNIER shard: " + path);
        }
        tv.resize(tl);
        if (tl > 0) rd_exact(fp, tv.data(), tl * sizeof(uint32_t), path, hasher);
        for (uint32_t t : tv) {
            if (t >= expected_n_txs) {
                throw std::runtime_error("Corrupt out-of-range transcript ID (" + std::to_string(t) + " >= " + std::to_string(expected_n_txs) + ") in VERNIER shard: " + path);
            }
        }
        teq_remap[static_cast<size_t>(i)] = dst.intern_tx_eq(tv);
    }

    uint32_t n_sh = rd_pod<uint32_t>(fp, path, hasher);
    if (n_sh != MolAccumulator::N_SHARDS) {
        throw std::runtime_error("Incompatible shard bucket count in VERNIER shard: " + path);
    }

    uint64_t tot_read = 0;
    std::vector<PackedRec> chunk(65536);
    for (uint32_t sh = 0; sh < n_sh; ++sh) {
        uint64_t n = rd_pod<uint64_t>(fp, path, hasher);
        uint64_t rem = n;
        while (rem > 0) {
            size_t take = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
            rd_exact(fp, chunk.data(), take * sizeof(PackedRec), path, hasher);
            for (size_t k = 0; k < take; ++k) {
                PackedRec rec = chunk[k];
                if (rec.status() > 2u) {
                    throw std::runtime_error("Corrupt splice status (" + std::to_string(rec.status()) + ") in VERNIER shard: " + path);
                }
                if ((rec.cb_pk >> 63) != 0) {
                    size_t idx = static_cast<size_t>(rec.cb_pk & 0x7FFFFFFFFFFFFFFFULL);
                    if (idx >= cb_fb_remap.size()) throw std::runtime_error("Corrupt cb_pk index in shard: " + path);
                    rec.cb_pk = cb_fb_remap[idx];
                }
                if ((rec.umi_pk >> 63) != 0) {
                    size_t idx = static_cast<size_t>(rec.umi_pk & 0x7FFFFFFFFFFFFFFFULL);
                    if (idx >= umi_fb_remap.size()) throw std::runtime_error("Corrupt umi_pk index in shard: " + path);
                    rec.umi_pk = umi_fb_remap[idx];
                }
                if (rec.g_eq_id >= geq_remap.size()) throw std::runtime_error("Corrupt g_eq_id in shard: " + path);
                rec.g_eq_id = geq_remap[rec.g_eq_id];
                if (rec.t_eq_id != UINT32_MAX) {
                    if (rec.t_eq_id >= teq_remap.size()) throw std::runtime_error("Corrupt t_eq_id in shard: " + path);
                    rec.t_eq_id = teq_remap[rec.t_eq_id];
                }
                uint32_t dsh = dst.shard_for(rec.cb_pk);
                dst.cb_counts_sh[dsh][rec.cb_pk]++;
                dst.shard_bufs[dsh].push_back(rec);
                dst.total_recs++;
                if (!dst.spilled && dst.total_recs >= dst.spill_threshold) dst.trigger_spill();
                else if (dst.spilled && dst.shard_bufs[dsh].size() >= 8192) dst.flush_shard_to_disk(dsh);
            }
            rem -= take;
            tot_read += take;
        }
    }
    return tot_read;
}

static inline void write_shard_header(FILE* fp, const ShardHeaderMeta& meta, const std::string& path, Sha256* hasher) {
    wr_exact(fp, VERNIER_SHARD_MAGIC, 8, path, hasher);
    wr_pod(fp, meta.version, path, hasher);
    wr_pod(fp, meta.flags, path, hasher);
    wr_str(fp, meta.index_sha256, path, hasher);
    wr_pod(fp, meta.n_genes, path, hasher);
    wr_pod(fp, meta.n_txs, path, hasher);
    wr_str(fp, meta.layout_json, path, hasher);
    wr_str(fp, meta.source_id, path, hasher);
    wr_pod(fp, meta.spot_start, path, hasher);
    wr_pod(fp, meta.spot_end, path, hasher);
    wr_pod(fp, meta.total_reads, path, hasher);
    wr_pod(fp, meta.mapped_reads, path, hasher);
    wr_pod(fp, meta.gene_assigned, path, hasher);
    wr_pod(fp, meta.n_spliced, path, hasher);
    wr_pod(fp, meta.n_unspliced, path, hasher);
    wr_pod(fp, meta.n_ambig, path, hasher);
    wr_pod(fp, meta.n_umi_reads, path, hasher);
    wr_pod(fp, meta.n_internal_reads, path, hasher);
    wr_pod(fp, meta.inferred_strand, path, hasher);
}

static inline ShardHeaderMeta read_shard_header(FILE* fp, const std::string& path, Sha256* hasher = nullptr) {
    char magic[8] = {0};
    rd_exact(fp, magic, 8, path, hasher);
    if (std::memcmp(magic, VERNIER_SHARD_MAGIC, 8) != 0) {
        throw std::runtime_error("Invalid VERNIER shard magic header (not a .vsh file): " + path);
    }
    ShardHeaderMeta m;
    m.version = rd_pod<uint32_t>(fp, path, hasher);
    if (m.version != VERNIER_SHARD_VERSION) {
        throw std::runtime_error(
            "Unsupported VERNIER shard format version " + std::to_string(m.version) +
            " (expected " + std::to_string(VERNIER_SHARD_VERSION) + ") in: " + path
        );
    }
    m.flags = rd_pod<uint32_t>(fp, path, hasher);
    if ((m.flags & ~SHARD_KNOWN_FLAGS) != 0u) {
        throw std::runtime_error("Corrupt or unknown header flag bits in VERNIER shard: " + path);
    }
    m.index_sha256 = rd_str(fp, path, 256, hasher);
    m.n_genes = rd_pod<uint32_t>(fp, path, hasher);
    m.n_txs = rd_pod<uint32_t>(fp, path, hasher);
    m.layout_json = rd_str(fp, path, 262144, hasher);
    m.source_id = rd_str(fp, path, 4096, hasher);
    m.spot_start = rd_pod<uint64_t>(fp, path, hasher);
    m.spot_end = rd_pod<uint64_t>(fp, path, hasher);
    m.total_reads = rd_pod<uint64_t>(fp, path, hasher);
    m.mapped_reads = rd_pod<uint64_t>(fp, path, hasher);
    m.gene_assigned = rd_pod<uint64_t>(fp, path, hasher);
    m.n_spliced = rd_pod<uint64_t>(fp, path, hasher);
    m.n_unspliced = rd_pod<uint64_t>(fp, path, hasher);
    m.n_ambig = rd_pod<uint64_t>(fp, path, hasher);
    m.n_umi_reads = rd_pod<uint64_t>(fp, path, hasher);
    m.n_internal_reads = rd_pod<uint64_t>(fp, path, hasher);
    m.inferred_strand = rd_pod<int32_t>(fp, path, hasher);
    return m;
}

} // namespace detail

static inline void write_vernier_shard(
    const std::string& path,
    const ShardHeaderMeta& meta,
    MolAccumulator& mol_acc,
    MolAccumulator* internal_acc = nullptr,
    MolAccumulator* full_iso_acc = nullptr
) {
    std::string tmp_path = path + ".tmp." + std::to_string(getpid());
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open VERNIER shard output path: " + path);
    try {
        Sha256 full_hasher;
        detail::write_shard_header(fp, meta, tmp_path, &full_hasher);
        uint64_t tot_recs = detail::write_accumulator(fp, mol_acc, tmp_path, &full_hasher);
        if (meta.flags & SHARD_FLAG_IS_SS3) {
            if (!internal_acc) throw std::runtime_error("Internal error: missing internal_acc for Smart-seq3 shard");
            tot_recs += detail::write_accumulator(fp, *internal_acc, tmp_path, &full_hasher);
            if (meta.flags & SHARD_FLAG_COMPUTE_ISOFORMS) {
                if (!full_iso_acc) throw std::runtime_error("Internal error: missing full_iso_acc for Smart-seq3 isoform shard");
                tot_recs += detail::write_accumulator(fp, *full_iso_acc, tmp_path, &full_hasher);
            }
        }
        std::string payload_sha = full_hasher.hex_digest();
        detail::wr_exact(fp, payload_sha.data(), 64, tmp_path);
        detail::wr_pod(fp, VERNIER_SHARD_TRAILER, tmp_path);
        detail::wr_pod(fp, tot_recs, tmp_path);
        if (std::fclose(fp) != 0) {
            fp = nullptr;
            throw std::runtime_error("Failed closing VERNIER shard output: " + tmp_path);
        }
        fp = nullptr;
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Failed moving completed VERNIER shard into place: " + path);
        }
    } catch (...) {
        if (fp) std::fclose(fp);
        std::remove(tmp_path.c_str());
        throw;
    }
}

static inline ShardHeaderMeta read_and_merge_vernier_shards(
    const std::vector<std::string>& paths,
    const std::string& expected_index_sha256,
    uint32_t expected_n_genes,
    uint32_t expected_n_txs,
    MolAccumulator& mol_acc,
    MolAccumulator& internal_acc,
    MolAccumulator& full_iso_acc
) {
    if (paths.empty()) throw std::runtime_error("vernier merge requires at least one shard file");

    struct ShardEntry {
        std::string path;
        ShardHeaderMeta meta;
    };
    std::vector<ShardEntry> entries;
    entries.reserve(paths.size());

    for (const auto& p : paths) {
        detail::FileGuard fg(std::fopen(p.c_str(), "rb"));
        if (!fg.fp) throw std::runtime_error("Cannot open VERNIER shard file: " + p);
        ShardHeaderMeta m = detail::read_shard_header(fg.fp, p);

        if (!expected_index_sha256.empty() && m.index_sha256 != expected_index_sha256) {
            throw std::runtime_error(
                "Shard index mismatch in '" + p + "': shard was mapped against index " +
                m.index_sha256 + " but loaded index is " + expected_index_sha256
            );
        }
        if (m.n_genes != expected_n_genes || m.n_txs != expected_n_txs) {
            throw std::runtime_error(
                "Shard gene/transcript count mismatch in '" + p + "': shard has (" +
                std::to_string(m.n_genes) + ", " + std::to_string(m.n_txs) + ") vs loaded index (" +
                std::to_string(expected_n_genes) + ", " + std::to_string(expected_n_txs) + ")"
            );
        }
        entries.push_back({p, std::move(m)});
    }

    const auto& ref = entries[0].meta;
    for (size_t i = 1; i < entries.size(); ++i) {
        const auto& m = entries[i].meta;
        if (m.index_sha256 != ref.index_sha256) {
            throw std::runtime_error("Shard index SHA-256 mismatch between '" + entries[0].path + "' and '" + entries[i].path + "'");
        }
        if (m.layout_json != ref.layout_json) {
            throw std::runtime_error(
                "Shard chemistry layout mismatch between '" + entries[0].path + "' (" + ref.layout_json +
                ") and '" + entries[i].path + "' (" + m.layout_json + "). Use --layout-from <probe.json> across shards."
            );
        }
        const uint32_t compat_mask = SHARD_FLAG_IS_SS3 | SHARD_FLAG_COMPUTE_ISOFORMS;
        if ((m.flags & compat_mask) != (ref.flags & compat_mask)) {
            throw std::runtime_error("Shard mode/isoform flag mismatch between '" + entries[0].path + "' and '" + entries[i].path + "'");
        }
        if (m.inferred_strand != ref.inferred_strand) {
            throw std::runtime_error(
                "Shard strand orientation mismatch between '" + entries[0].path + "' (" + std::to_string(ref.inferred_strand) +
                ") and '" + entries[i].path + "' (" + std::to_string(m.inferred_strand) + ")"
            );
        }
    }

    std::sort(entries.begin(), entries.end(), [](const ShardEntry& a, const ShardEntry& b) {
        if (a.meta.source_id != b.meta.source_id) return a.meta.source_id < b.meta.source_id;
        if (a.meta.spot_start != b.meta.spot_start) return a.meta.spot_start < b.meta.spot_start;
        if (a.meta.spot_end != b.meta.spot_end) return a.meta.spot_end < b.meta.spot_end;
        return a.path < b.path;
    });

    for (size_t i = 1; i < entries.size(); ++i) {
        const auto& prev = entries[i - 1];
        const auto& cur = entries[i];
        if (!cur.meta.source_id.empty() && prev.meta.source_id == cur.meta.source_id) {
            bool prev_rng = (prev.meta.flags & SHARD_FLAG_HAS_SPOT_RANGE) != 0;
            bool cur_rng = (cur.meta.flags & SHARD_FLAG_HAS_SPOT_RANGE) != 0;
            if (prev_rng && cur_rng) {
                if (cur.meta.spot_start < prev.meta.spot_end) {
                    throw std::runtime_error(
                        "Overlapping or duplicate --spot-range for source '" + cur.meta.source_id + "': [" +
                        std::to_string(prev.meta.spot_start) + "," + std::to_string(prev.meta.spot_end) + ") vs [" +
                        std::to_string(cur.meta.spot_start) + "," + std::to_string(cur.meta.spot_end) + ")"
                    );
                }
            } else if (!prev_rng && !cur_rng) {
                throw std::runtime_error(
                    "Duplicate full-source shard detected for '" + cur.meta.source_id + "' ('" +
                    prev.path + "' and '" + cur.path + "')"
                );
            } else {
                throw std::runtime_error(
                    "Cannot mix full-file shard and --spot-range shard for the same source '" + cur.meta.source_id + "'"
                );
            }
        }
    }

    ShardHeaderMeta combined = entries[0].meta;
    combined.total_reads = 0;
    combined.mapped_reads = 0;
    combined.gene_assigned = 0;
    combined.n_spliced = 0;
    combined.n_unspliced = 0;
    combined.n_ambig = 0;
    combined.n_umi_reads = 0;
    combined.n_internal_reads = 0;
    combined.spot_start = entries.front().meta.spot_start;
    combined.spot_end = entries.back().meta.spot_end;

    mol_acc.single_gene_eq_id.assign(expected_n_genes, UINT32_MAX);
    if (combined.flags & SHARD_FLAG_IS_SS3) {
        internal_acc.single_gene_eq_id.assign(expected_n_genes, UINT32_MAX);
        if (combined.flags & SHARD_FLAG_COMPUTE_ISOFORMS) {
            full_iso_acc.single_gene_eq_id.assign(expected_n_genes, UINT32_MAX);
        }
    }

    for (const auto& ent : entries) {
        detail::FileGuard fg(std::fopen(ent.path.c_str(), "rb"));
        if (!fg.fp) throw std::runtime_error("Cannot reopen VERNIER shard: " + ent.path);
        Sha256 full_hasher;
        (void)detail::read_shard_header(fg.fp, ent.path, &full_hasher);
        uint64_t tot_read = detail::stream_merge_accumulator(
            fg.fp, mol_acc, ent.path, expected_n_genes, expected_n_txs, &full_hasher
        );
        if (ent.meta.flags & SHARD_FLAG_IS_SS3) {
            tot_read += detail::stream_merge_accumulator(
                fg.fp, internal_acc, ent.path, expected_n_genes, expected_n_txs, &full_hasher
            );
            if (ent.meta.flags & SHARD_FLAG_COMPUTE_ISOFORMS) {
                tot_read += detail::stream_merge_accumulator(
                    fg.fp, full_iso_acc, ent.path, expected_n_genes, expected_n_txs, &full_hasher
                );
            }
        }
        char stored_sha[64] = {0};
        detail::rd_exact(fg.fp, stored_sha, 64, ent.path);
        uint64_t tr_magic = detail::rd_pod<uint64_t>(fg.fp, ent.path);
        uint64_t tr_recs = detail::rd_pod<uint64_t>(fg.fp, ent.path);
        const std::string computed_sha = full_hasher.hex_digest();
        if (std::memcmp(stored_sha, computed_sha.data(), 64) != 0) {
            throw std::runtime_error("Corrupt VERNIER shard payload (SHA-256 checksum mismatch) in: " + ent.path);
        }
        if (tr_magic != VERNIER_SHARD_TRAILER || tr_recs != tot_read) {
            throw std::runtime_error("Corrupt or truncated VERNIER shard trailer in: " + ent.path);
        }
        if (std::fgetc(fg.fp) != EOF) {
            throw std::runtime_error("Corrupt VERNIER shard (unexpected trailing bytes after trailer) in: " + ent.path);
        }

        combined.total_reads += ent.meta.total_reads;
        combined.mapped_reads += ent.meta.mapped_reads;
        combined.gene_assigned += ent.meta.gene_assigned;
        combined.n_spliced += ent.meta.n_spliced;
        combined.n_unspliced += ent.meta.n_unspliced;
        combined.n_ambig += ent.meta.n_ambig;
        combined.n_umi_reads += ent.meta.n_umi_reads;
        combined.n_internal_reads += ent.meta.n_internal_reads;
    }

    mol_acc.merge_shard_cb_counts();
    if (combined.flags & SHARD_FLAG_IS_SS3) {
        internal_acc.merge_shard_cb_counts();
        if (combined.flags & SHARD_FLAG_COMPUTE_ISOFORMS) full_iso_acc.merge_shard_cb_counts();
    }
    return combined;
}

} // namespace vernier
