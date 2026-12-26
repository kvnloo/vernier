#pragma once
#include "vernier_core.hpp"
#include "vernier_source.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace vernier {

// Whether the alignment is new or cached, it is this read's own qualities
// that count. A space means the two bases could not be compared.
inline SourceTest::Evidence weigh_qualities(const SourceTest& test, const char* state, const char* qual, size_t n) {
    std::array<uint32_t, 94> same{}, diff{};
    for (size_t i = 0; i < n; ++i) if (state[i] != ' ') {
        const int q = std::clamp(int(uint8_t(qual[i])) - 33, 0, 93);
        ++(state[i] == 'X' ? diff : same)[size_t(q)];
    }
    return test.weigh(same, diff);
}

// A finished alignment may be reused only for the same sequence, strand
// and availability of qualities within this calibration. A slot number
// never proves equality: we store and compare every base. If the entry is
// busy, too long, or contains a symbol that we cannot represent, align as
// usual. No thread ever waits on another thread's alignment.
class ReadCache {
public:
    static constexpr unsigned direct_bits = 20;       // unchanged 64 MiB direct cache for unplanned input
    static constexpr size_t line = 64;                // bytes per cache line
private:
    using Payload = std::array<uint8_t, line - sizeof(std::atomic_flag)>;
    struct alignas(line) Slot {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        Payload data{};
    };
    static_assert(sizeof(Slot) == line);
    static constexpr size_t header = 4 + sizeof(float);      // length, strand, flags, gene count, PEP
    static constexpr size_t gene_bytes = sizeof(uint32_t) + 2;  // id, splice mask, weight
    static constexpr uint8_t mapped = 1, quality = 2, replay = 4;
    static constexpr unsigned status_shift = 3;
    const size_t count;
    std::unique_ptr<Slot[]> slots;
public:
    static constexpr size_t max_genes = (sizeof(Payload) - header) / gene_bytes;
    struct Result {
        float pep = 1.0f;
        uint8_t mapped = 0, status = 2, n_genes = 0;
        uint32_t genes[max_genes]{};
        uint8_t mask[max_genes]{}, weight[max_genes]{};
        uint16_t evidence = SourceTest::Evidence{}.bits();
    };
    explicit ReadCache(size_t n) : count(n), slots(n ? new Slot[n] : nullptr) {}
    bool on() const { return count > 0; }
    size_t prefetch(size_t hint) const {
        const size_t i = hint < count ? hint : hint % count;
        __builtin_prefetch(&slots[i], 0, 1);
        return i;
    }
    bool get(size_t i, const std::string& seq, int8_t strand, const char* qual,
             const SourceTest& test, Result& out) const {
        Slot& slot = slots[i];
        if (slot.busy.test_and_set(std::memory_order_acquire)) return false;
        const auto buf = slot.data;
        slot.busy.clear(std::memory_order_release);
        if (!buf[0] || buf[0] != seq.size() || buf[1] != uint8_t(strand)) return false;
        const uint8_t flags = buf[2], genes = buf[3];
        if (bool(flags & quality) != bool(qual)) return false;
        const bool weigh = flags & replay;
        const auto* p = buf.data() + header;
        if (!weigh) p += sizeof(out.evidence);
        const auto* s = p + genes * gene_bytes;
        // A base needs two bits, or four with its match state.
        char state[4 * sizeof(Payload)];
        for (size_t j = 0; j < seq.size(); ++j) {
            const unsigned v = weigh ? s[j / 2] >> (4 * (j % 2)) : s[j / 4] >> (2 * (j % 4));
            if (seq[j] != "ACGT"[v & 3U]) return false;
            if (weigh) state[j] = " =X"[(v >> 2) & 3U];
        }
        if (weigh) out.evidence = weigh_qualities(test, state, qual, seq.size()).bits();
        else std::memcpy(&out.evidence, buf.data() + header, sizeof(out.evidence));
        out.mapped = flags & mapped; out.status = flags >> status_shift; out.n_genes = genes;
        std::memcpy(&out.pep, buf.data() + 4, sizeof(out.pep));
        std::memcpy(out.genes, p, genes * sizeof(uint32_t)); p += genes * sizeof(uint32_t);
        std::memcpy(out.mask, p, genes); std::memcpy(out.weight, p + genes, genes);
        return true;
    }
    void put(size_t i, const std::string& seq, int8_t strand, bool has_qual,
             const Result& r, const std::string* state) {
        const size_t per_byte = state ? 2 : 4;
        const size_t offset = header + (state ? 0 : sizeof(r.evidence));
        const size_t prefix = offset + r.n_genes * gene_bytes;
        if (seq.empty() || prefix > sizeof(Payload) || seq.size() > (sizeof(Payload) - prefix) * per_byte) return;
        if (state && (!has_qual || state->size() != seq.size())) return;
        Payload buf{};
        buf[0] = uint8_t(seq.size()); buf[1] = uint8_t(strand);
        buf[2] = uint8_t((r.status << status_shift) | (state ? replay : 0) | (has_qual ? quality : 0) | r.mapped);
        buf[3] = r.n_genes;
        std::memcpy(buf.data() + 4, &r.pep, sizeof(r.pep));
        if (!state) std::memcpy(buf.data() + header, &r.evidence, sizeof(r.evidence));
        auto* p = buf.data() + offset;
        std::memcpy(p, r.genes, r.n_genes * sizeof(uint32_t)); p += r.n_genes * sizeof(uint32_t);
        std::memcpy(p, r.mask, r.n_genes); std::memcpy(p + r.n_genes, r.weight, r.n_genes);
        for (size_t j = 0; j < seq.size(); ++j) {
            const uint8_t c = base2bit(seq[j]);
            if (c > 3 || seq[j] != "ACGT"[c]) return;
            if (state) {
                const char d = (*state)[j];
                const uint8_t v = c | (d == ' ' ? 0U : (d == '=' ? 4U : 8U));
                buf[prefix + j / 2] |= v << (4 * (j % 2));
            } else buf[prefix + j / 4] |= c << (2 * (j % 4));
        }
        Slot& slot = slots[i];
        if (slot.busy.test_and_set(std::memory_order_acquire)) return;
        slot.data = buf;
        slot.busy.clear(std::memory_order_release);
    }
};

} // namespace vernier
