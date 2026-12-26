#pragma once
// vernier_gz.hpp — gzip decompression with several threads, delivered in file order.
//
// A gzip file is cut into pieces of equal compressed size. For every piece a worker looks for the first deflate block
// that starts in it and decodes from there. The 32 kB of text before that point are still unknown, so the decoder writes
// 16-bit symbols: a byte, or a marker "k-th byte of the unknown history". Pieces are then joined in file order: when a
// piece starts exactly where the one before it ended, its history is known and the markers are replaced (again in
// parallel); otherwise the guess was wrong and the piece is decoded once more from the known position. BGZF files carry
// recognisable member headers, so their pieces start with an empty history and need no markers.
// Member checksums and lengths are verified as zlib does; the text is that of a serial decompressor or an error.
#include <zlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace vernier {

// Growable buffer that never initialises or zeroes memory.
template <typename T>
struct RawBuf {
    T* p = nullptr;
    size_t cap = 0;
    RawBuf() = default;
    RawBuf(const RawBuf&) = delete;
    RawBuf& operator=(const RawBuf&) = delete;
    RawBuf(RawBuf&& o) noexcept : p(o.p), cap(o.cap) { o.p = nullptr; o.cap = 0; }
    RawBuf& operator=(RawBuf&& o) noexcept { std::swap(p, o.p); std::swap(cap, o.cap); return *this; }
    ~RawBuf() { std::free(p); }
    void reserve(size_t n) {
        if (n <= cap) return;
        void* q = std::realloc(p, n * sizeof(T));
        if (!q) throw std::bad_alloc();
        p = static_cast<T*>(q); cap = n;
    }
};

// ---- Bit input ------------------------------------------------------------------------------------------------------
// Reads [beg, end); the memory must extend GZ_PAD zero bytes past `end`.
constexpr size_t GZ_PAD = 64;
struct GzBits {
    const uint8_t *beg = nullptr, *in = nullptr, *end = nullptr;
    uint64_t buf = 0;
    int cnt = 0;                                        // valid low bits of buf
    inline void refill() {
        uint64_t w;
        std::memcpy(&w, in, 8);
        buf |= w << cnt;
        in += (63 - cnt) >> 3;
        cnt |= 56;
    }
    inline uint32_t peek(int n) const { return static_cast<uint32_t>(buf & ((1ULL << n) - 1ULL)); }
    inline void drop(int n) { buf >>= n; cnt -= n; }
    inline uint32_t get(int n) { const uint32_t v = peek(n); drop(n); return v; }
    uint64_t pos() const { return static_cast<uint64_t>(in - beg) * 8ULL - static_cast<uint64_t>(cnt); }
    uint64_t size_bits() const { return static_cast<uint64_t>(end - beg) * 8ULL; }
    void seek(uint64_t bit) { in = beg + (bit >> 3); buf = 0; cnt = 0; refill(); drop(static_cast<int>(bit & 7ULL)); }
};

// ---- Huffman tables -------------------------------------------------------------------------------------------------
// Entry: bits 0-3 code length to consume, bits 4-5 kind. Literals: bits 6-7 how many (1-3), bits 8-31 the bytes.
// Lengths and distances: bits 8-11 extra bits, bits 16-31 base. Links: bits 8-11 index bits, bits 16-31 subtable offset.
constexpr uint32_t GZ_LIT = 0U << 4, GZ_COPY = 1U << 4, GZ_LINK = 2U << 4, GZ_STOP = 3U << 4, GZ_KIND = 3U << 4;
constexpr uint32_t GZ_EOB = GZ_STOP | (1U << 8);
struct GzTables {
    static constexpr int LB = 11, DB = 8;
    uint32_t lit[2400];
    uint32_t dist[416];
};

// Canonical Huffman decoding table. Accepts what zlib accepts: a complete code, or a single one-bit code.
static inline bool gz_build(const uint8_t* lens, int n, int root, const uint32_t* entry, uint32_t* tab, int cap) {
    int count[16] = {0};
    for (int i = 0; i < n; ++i) count[lens[i]]++;
    int mx = 15;
    while (mx > 0 && count[mx] == 0) --mx;
    for (int i = 0; i < (1 << root); ++i) tab[i] = GZ_STOP;
    if (mx == 0) return true;
    int left = 1;
    for (int l = 1; l <= 15; ++l) { left = (left << 1) - count[l]; if (left < 0) return false; }
    if (left > 0 && mx != 1) return false;
    int offs[17]; offs[1] = 0;
    for (int l = 1; l <= 15; ++l) offs[l + 1] = offs[l] + count[l];
    uint16_t sorted[320];
    for (int i = 0; i < n; ++i) if (lens[i]) sorted[offs[lens[i]]++] = static_cast<uint16_t>(i);
    uint32_t code = 0;                                  // bit-reversed
    int used = 1 << root, sub_bits = 0;
    uint32_t sub_prefix = ~0U, sub_at = 0;
    int remaining[16];
    for (int l = 0; l < 16; ++l) remaining[l] = count[l];
    for (int k = 0, total = offs[15]; k < total; ++k) {
        const int sym = sorted[k], len = lens[sym];
        const uint32_t e = entry[sym] | static_cast<uint32_t>(len);
        if (len <= root) {
            for (uint32_t i = code; i < (1U << root); i += 1U << len) tab[i] = e;
        } else {
            const uint32_t prefix = code & ((1U << root) - 1U);
            if (prefix != sub_prefix) {
                sub_prefix = prefix;
                sub_bits = len - root;
                int room = 1 << sub_bits;
                while (sub_bits + root < mx) { room -= remaining[sub_bits + root]; if (room <= 0) break; ++sub_bits; room <<= 1; }
                sub_at = static_cast<uint32_t>(used);
                used += 1 << sub_bits;
                if (used > cap) return false;
                for (uint32_t i = 0; i < (1U << sub_bits); ++i) tab[sub_at + i] = GZ_STOP;
                tab[prefix] = GZ_LINK | static_cast<uint32_t>(root) | (static_cast<uint32_t>(sub_bits) << 8) | (sub_at << 16);
            }
            for (uint32_t i = code >> root; i < (1U << sub_bits); i += 1U << (len - root)) tab[sub_at + i] = e;
        }
        --remaining[len];
        uint32_t bit = 1U << (len - 1);
        while (code & bit) bit >>= 1;
        if (bit) code = (code & (bit - 1U)) | bit; else code = 0;
    }
    return true;
}

struct GzSymbols {
    uint32_t lit[288], dist[32];
    GzSymbols() {
        static const uint16_t lb[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
        static const uint8_t le[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
        static const uint16_t db[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
        static const uint8_t de[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
        for (int i = 0; i < 256; ++i) lit[i] = GZ_LIT | (1U << 6) | (static_cast<uint32_t>(i) << 8);
        lit[256] = GZ_EOB;
        for (int i = 0; i < 29; ++i) lit[257 + i] = GZ_COPY | (static_cast<uint32_t>(le[i]) << 8) | (static_cast<uint32_t>(lb[i]) << 16);
        lit[286] = lit[287] = GZ_STOP;
        for (int i = 0; i < 30; ++i) dist[i] = GZ_COPY | (static_cast<uint32_t>(de[i]) << 8) | (static_cast<uint32_t>(db[i]) << 16);
        dist[30] = dist[31] = GZ_STOP;
    }
};
static inline const GzSymbols& gz_symbols() { static const GzSymbols s; return s; }

static inline bool gz_make_tables(const uint8_t* lens, int nlit, int ndist, GzTables& t) {
    const GzSymbols& s = gz_symbols();
    if (!gz_build(lens, nlit, GzTables::LB, s.lit, t.lit, 2400)) return false;
    if (!gz_build(lens + nlit, ndist, GzTables::DB, s.dist, t.dist, 416)) return false;
    // Pack runs of short literal codes into one entry. Going down, every shorter index still holds a single symbol.
    for (int i = (1 << GzTables::LB) - 1; i >= 0; --i) {
        uint32_t e = t.lit[i];
        if ((e & GZ_KIND) != GZ_LIT) continue;
        int nb = static_cast<int>(e & 15U), n = 1;
        uint32_t bytes = (e >> 8) & 0xFFU;
        while (n < 3) {
            const uint32_t f = (i == 0) ? e : t.lit[static_cast<uint32_t>(i) >> nb];
            const int fb = static_cast<int>(f & 15U);
            if ((f & GZ_KIND) != GZ_LIT || ((f >> 6) & 3U) == 0 || nb + fb > GzTables::LB) break;
            if (((f >> 6) & 3U) != 1U) break;           // only possible for index 0, handled by its own symbol
            bytes |= ((f >> 8) & 0xFFU) << (8 * n);
            nb += fb; ++n;
        }
        t.lit[i] = GZ_LIT | static_cast<uint32_t>(nb) | (static_cast<uint32_t>(n) << 6) | (bytes << 8);
    }
    return true;
}
static inline const GzTables& gz_fixed_tables() {
    static const std::unique_ptr<GzTables> t = []() {
        auto p = std::make_unique<GzTables>();
        uint8_t l[320];
        for (int i = 0; i < 288; ++i) l[i] = static_cast<uint8_t>(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
        for (int i = 0; i < 32; ++i) l[288 + i] = 5;
        gz_make_tables(l, 288, 32, *p);
        return p;
    }();
    return *t;
}

// Code lengths of a dynamic block, after its 3 type bits. Returns 1 when valid, 0 when not, -1 when input ran out.
static inline int gz_dynamic_lengths(GzBits& b, uint8_t* lens, int& nlit, int& ndist) {
    static const uint8_t order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    b.refill();
    nlit = static_cast<int>(b.get(5)) + 257; ndist = static_cast<int>(b.get(5)) + 1;
    const int nclen = static_cast<int>(b.get(4)) + 4;
    if (nlit > 286 || ndist > 30) return (b.pos() > b.size_bits()) ? -1 : 0;
    uint8_t cl[19] = {0};
    for (int i = 0; i < nclen; ++i) { if (b.cnt < 3) b.refill(); cl[order[i]] = static_cast<uint8_t>(b.get(3)); }
    if (b.pos() > b.size_bits()) return -1;
    int count[8] = {0};
    for (int i = 0; i < 19; ++i) count[cl[i]]++;
    int left = 1;
    for (int l = 1; l <= 7; ++l) { left = (left << 1) - count[l]; if (left < 0) return 0; }
    if (left != 0) return 0;
    uint8_t tab[128];                                   // symbol << 3 | length
    {
        uint32_t code = 0;
        for (int l = 1; l <= 7; ++l) for (int s = 0; s < 19; ++s) if (cl[s] == l) {
            for (uint32_t i = code; i < 128U; i += 1U << l) tab[i] = static_cast<uint8_t>((s << 3) | l);
            uint32_t bit = 1U << (l - 1);
            while (code & bit) bit >>= 1;
            code = bit ? ((code & (bit - 1U)) | bit) : 0U;
        }
    }
    const int total = nlit + ndist;
    int i = 0;
    while (i < total) {
        b.refill();
        const uint8_t e = tab[b.peek(7)];
        b.drop(e & 7);
        const int s = e >> 3;
        if (s < 16) { lens[i++] = static_cast<uint8_t>(s); }
        else {
            int rep; uint8_t v = 0;
            if (s == 16) { if (i == 0) return (b.pos() > b.size_bits()) ? -1 : 0; v = lens[i - 1]; rep = 3 + static_cast<int>(b.get(2)); }
            else if (s == 17) rep = 3 + static_cast<int>(b.get(3));
            else rep = 11 + static_cast<int>(b.get(7));
            if (i + rep > total) return (b.pos() > b.size_bits()) ? -1 : 0;
            std::memset(lens + i, v, static_cast<size_t>(rep));
            i += rep;
        }
        if (b.in > b.end + 16) return -1;
    }
    if (b.pos() > b.size_bits()) return -1;
    return lens[256] ? 1 : 0;                           // zlib insists on an end-of-block code
}

// ---- Block bodies ---------------------------------------------------------------------------------------------------
enum class GzStep : uint8_t { Done, Full, NeedInput, Bad };
constexpr size_t GZ_WIN = 32768;
constexpr size_t GZ_SLACK = 320;                        // room a decoding step may write into past its limit

static inline void gz_put(uint8_t* op, uint32_t e) { const uint32_t w = e >> 8; std::memcpy(op, &w, 4); }
static inline void gz_put(uint16_t* op, uint32_t e) {
    uint64_t w = e >> 8;
    w = (w & 0xFFULL) | ((w & 0xFF00ULL) << 8) | ((w & 0xFF0000ULL) << 16);
    std::memcpy(op, &w, 8);
}
template <typename T>
static inline void gz_copy(T* op, size_t dist, size_t len) {
    const T* src = op - dist;
    T* const stop = op + len;
    constexpr size_t W = 16 / sizeof(T);
    if (dist >= W) {
        do { std::memcpy(op, src, 16); op += W; src += W; } while (op < stop);
    } else if (dist == 1) {
        const T v = *src;
        if constexpr (sizeof(T) == 1) std::memset(op, v, len);
        else for (size_t i = 0; i < len; ++i) op[i] = v;
    } else {
        do { *op++ = *src++; } while (op < stop);
    }
}

// Symbols of one Huffman block, from the current position until its end, or until `lim` output symbols are reached (then
// calling again continues). `base` = first element that may be referred to; `lowest` = lowest element a copy started at.
template <typename T>
static inline GzStep gz_body(GzBits& b, const GzTables& t, T*& out, T* const lim, const T* const base, const T*& lowest) {
    GzBits s = b;
    T *op = out, *mark = out;                           // mark: where the previous round began
    const uint32_t LM = (1U << GzTables::LB) - 1U, DM = (1U << GzTables::DB) - 1U;
    GzStep r;
    for (;;) {
        if (__builtin_expect(s.in > s.end, 0) && s.pos() > s.size_bits()) { op = mark; r = GzStep::NeedInput; break; }
        if (op >= lim) { r = GzStep::Full; break; }
        mark = op;
        s.refill();
        uint32_t e = t.lit[s.buf & LM];
        if ((e & GZ_KIND) == GZ_LIT) {
            gz_put(op, e); op += (e >> 6) & 3U; s.drop(static_cast<int>(e & 15U));
            e = t.lit[s.buf & LM];
            if ((e & GZ_KIND) == GZ_LIT) {
                gz_put(op, e); op += (e >> 6) & 3U; s.drop(static_cast<int>(e & 15U));
                e = t.lit[s.buf & LM];
                if ((e & GZ_KIND) == GZ_LIT) { gz_put(op, e); op += (e >> 6) & 3U; s.drop(static_cast<int>(e & 15U)); continue; }
            }
        }
        if ((e & GZ_KIND) == GZ_LINK) {
            e = t.lit[(e >> 16) + ((s.buf >> GzTables::LB) & ((1U << ((e >> 8) & 15U)) - 1U))];
            if ((e & GZ_KIND) == GZ_LIT) { *op++ = static_cast<T>((e >> 8) & 0xFFU); s.drop(static_cast<int>(e & 15U)); continue; }
        }
        if ((e & GZ_KIND) == GZ_COPY) {
            s.drop(static_cast<int>(e & 15U));
            const size_t len = (e >> 16) + s.get(static_cast<int>((e >> 8) & 15U));
            s.refill();
            uint32_t d = t.dist[s.buf & DM];
            if ((d & GZ_KIND) == GZ_LINK) d = t.dist[(d >> 16) + ((s.buf >> GzTables::DB) & ((1U << ((d >> 8) & 15U)) - 1U))];
            if ((d & GZ_KIND) != GZ_COPY) { r = (s.pos() + 15 > s.size_bits()) ? GzStep::NeedInput : GzStep::Bad; break; }
            s.drop(static_cast<int>(d & 15U));
            const size_t dist = (d >> 16) + s.get(static_cast<int>((d >> 8) & 15U));
            if (dist > static_cast<size_t>(op - base)) { r = (s.pos() > s.size_bits()) ? GzStep::NeedInput : GzStep::Bad; break; }
            if (op - dist < lowest) lowest = op - dist;
            gz_copy(op, dist, len);
            op += len;
            continue;
        }
        if (e & (1U << 8)) { s.drop(static_cast<int>(e & 15U)); r = (s.pos() > s.size_bits()) ? GzStep::NeedInput : GzStep::Done; break; }
        r = (s.pos() + 15 > s.size_bits()) ? GzStep::NeedInput : GzStep::Bad;
        break;
    }
    b = s; out = op;
    return r;
}

// ---- Streams --------------------------------------------------------------------------------------------------------
struct GzMember { size_t end; uint32_t crc, isize; };   // where a member's text ends, and its trailer
enum class GzEnd : uint8_t { Boundary, FileEnd, NeedInput, Bad, Oversized };

// Gzip member header at byte p of [d, d + n). Returns the first byte after it, 0 when more input is needed, SIZE_MAX when
// it is not a header zlib would accept.
static inline size_t gz_header_end(const uint8_t* d, size_t n, size_t p) {
    const size_t at = p;
    if (p + 10 > n) {
        if (p < n && d[p] != 0x1f) return SIZE_MAX;
        if (p + 1 < n && d[p + 1] != 0x8b) return SIZE_MAX;
        return 0;
    }
    if (d[p] != 0x1f || d[p + 1] != 0x8b || d[p + 2] != 8 || (d[p + 3] & 0xE0U)) return SIZE_MAX;
    const uint8_t flg = d[p + 3];
    p += 10;
    if (flg & 4U) { if (p + 2 > n) return 0; const size_t x = size_t(d[p]) | (size_t(d[p + 1]) << 8); p += 2 + x; if (p > n) return 0; }
    for (int f = 0; f < 2; ++f) if (flg & (f ? 16U : 8U)) { while (p < n && d[p]) ++p; if (p >= n) return 0; ++p; }
    if (flg & 2U) {
        if (p + 2 > n) return 0;
        const uint32_t c = static_cast<uint32_t>(crc32(crc32(0L, Z_NULL, 0), d + at, static_cast<uInt>(p - at))) & 0xFFFFU;
        if (c != (uint32_t(d[p]) | (uint32_t(d[p + 1]) << 8))) return SIZE_MAX;
        p += 2;
    }
    return p;
}

// Decode from the current position of `b` until the first block start (with `at_members`: member start) at or after bit
// `stop`. v holds GZ_WIN elements of history, then n symbols of text. On NeedInput everything since (good, n) is undone.
template <typename T>
struct GzRun {
    RawBuf<T>* v = nullptr;
    size_t n = 0;                                       // text symbols so far
    size_t floor = 0;                                   // index into v: nothing before it may be referred to
    size_t lowest = GZ_WIN;                             // lowest history element used
    bool at_header = false;
    std::vector<GzMember> members;
    uint64_t good = 0;                                  // bit position of the last block or member start reached

    GzEnd run(GzBits& b, bool file_tail, uint64_t stop, bool at_members, GzTables& dyn, size_t max_out = 0) {
        for (;;) {
            good = b.pos();
            const size_t good_n = n, good_floor = floor, good_low = lowest, good_mem = members.size();
            auto undo = [&](GzEnd e) { n = good_n; floor = good_floor; lowest = good_low; members.resize(good_mem); return e; };
            if (at_header) {
                if (good == b.size_bits() && file_tail) return GzEnd::FileEnd;
                if (at_members && good >= stop) return GzEnd::Boundary;
                const size_t p = gz_header_end(b.beg, static_cast<size_t>(b.end - b.beg), static_cast<size_t>(good >> 3));
                if (p == 0) return GzEnd::NeedInput;
                if (p == SIZE_MAX) return GzEnd::Bad;
                b.seek(static_cast<uint64_t>(p) * 8ULL);
                at_header = false;
                floor = GZ_WIN + n;
                continue;
            }
            if (!at_members && good >= stop) return GzEnd::Boundary;
            if (good + 3 > b.size_bits()) return GzEnd::NeedInput;
            b.refill();
            const uint32_t last = b.get(1), type = b.get(2);
            if (type == 0) {
                const uint64_t at = (b.pos() + 7ULL) >> 3;
                const size_t have = static_cast<size_t>(b.end - b.beg);
                if (at + 4 > have) return undo(GzEnd::NeedInput);
                const uint8_t* d = b.beg + at;
                const uint32_t len = uint32_t(d[0]) | (uint32_t(d[1]) << 8), inv = uint32_t(d[2]) | (uint32_t(d[3]) << 8);
                if ((len ^ inv) != 0xFFFFU) return GzEnd::Bad;
                if (at + 4 + len > have) return undo(GzEnd::NeedInput);
                if (max_out && n + len >= max_out) return undo(GzEnd::Oversized);
                v->reserve(GZ_WIN + n + len + GZ_SLACK);
                T* o = v->p + GZ_WIN + n;
                if constexpr (sizeof(T) == 1) std::memcpy(o, d + 4, len);
                else for (uint32_t i = 0; i < len; ++i) o[i] = d[4 + i];
                n += len;
                b.seek((at + 4 + len) * 8ULL);
            } else {
                const GzTables* t = &dyn;
                if (type == 1) t = &gz_fixed_tables();
                else if (type == 2) {
                    uint8_t lens[320];
                    int nl = 0, nd = 0;
                    const int ok = gz_dynamic_lengths(b, lens, nl, nd);
                    if (ok < 0) return undo(GzEnd::NeedInput);
                    if (ok == 0 || !gz_make_tables(lens, nl, nd, dyn)) return GzEnd::Bad;
                } else return GzEnd::Bad;
                for (;;) {
                    if (v->cap < GZ_WIN + n + 4 * GZ_SLACK) v->reserve(std::max(v->cap + v->cap / 2, GZ_WIN + n + (1U << 16)));
                    T* o = v->p + GZ_WIN + n;
                    const T* low = v->p + lowest;
                    const GzStep s = gz_body(b, *t, o, v->p + v->cap - GZ_SLACK, static_cast<const T*>(v->p + floor), low);
                    n = static_cast<size_t>(o - v->p) - GZ_WIN;
                    if (max_out && n >= max_out) return undo(GzEnd::Oversized);
                    lowest = static_cast<size_t>(low - v->p);
                    if (s == GzStep::Done) break;
                    if (s == GzStep::Full) continue;
                    if (s == GzStep::NeedInput) return file_tail ? GzEnd::NeedInput : undo(GzEnd::NeedInput);
                    return GzEnd::Bad;
                }
            }
            if (last) {
                const uint64_t at = (b.pos() + 7ULL) >> 3;
                if (at + 8 > static_cast<uint64_t>(b.end - b.beg)) return file_tail ? GzEnd::NeedInput : undo(GzEnd::NeedInput);
                const uint8_t* d = b.beg + at;
                auto u32 = [](const uint8_t* q) { return uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24); };
                members.push_back({n, u32(d), u32(d + 4)});
                b.seek((at + 8ULL) * 8ULL);
                at_header = true;
            }
        }
    }
};

// First bit position in [from, to) that carries a plausible dynamic-Huffman block header; UINT64_MAX when there is none.
static inline uint64_t gz_find_block(const uint8_t* beg, const uint8_t* end, uint64_t from, uint64_t to, GzTables& t) {
    static const std::array<uint8_t, 4096> kraft = []() {        // 128ths used by four 3-bit code lengths, capped
        std::array<uint8_t, 4096> a{};
        for (int i = 0; i < 4096; ++i) { int s = 0; for (int k = 0; k < 4; ++k) { const int l = (i >> (3 * k)) & 7; if (l) s += 128 >> l; } a[size_t(i)] = static_cast<uint8_t>(std::min(s, 255)); }
        return a;
    }();
    const uint64_t last = static_cast<uint64_t>(end - beg) * 8ULL;
    to = std::min<uint64_t>(to, last > 200 ? last - 200 : 0);
    for (uint64_t p = from; p < to; ++p) {
        uint64_t w;
        std::memcpy(&w, beg + (p >> 3), 8);
        w >>= (p & 7ULL);
        if (((w >> 1) & 3ULL) != 2ULL) continue;                  // block type 2, the final-block bit may be either
        if (((w >> 3) & 31ULL) > 29ULL || ((w >> 8) & 31ULL) > 29ULL) continue;
        const int nc = static_cast<int>((w >> 13) & 15ULL) + 4;
        uint64_t c;
        const uint64_t q = p + 17;
        std::memcpy(&c, beg + (q >> 3), 8);
        c >>= (q & 7ULL);
        c &= (1ULL << (3 * nc)) - 1ULL;                           // at most 57 bits
        const int sum = kraft[c & 4095U] + kraft[(c >> 12) & 4095U] + kraft[(c >> 24) & 4095U] + kraft[(c >> 36) & 4095U] + kraft[(c >> 48) & 4095U];
        if (sum != 128) continue;
        GzBits b;
        b.beg = beg; b.end = end;
        b.seek(p + 3);
        uint8_t lens[320];
        int nl = 0, nd = 0;
        if (gz_dynamic_lengths(b, lens, nl, nd) != 1) continue;
        if (gz_make_tables(lens, nl, nd, t)) return p;
    }
    return UINT64_MAX;
}

// ---- Parallel reader ------------------------------------------------------------------------------------------------
class ParallelGzip {
public:
    struct Text { const char* p; size_t n; };

    ParallelGzip(const std::string& path, int workers, size_t piece_bytes = size_t(1) << 19, size_t max_piece_out = MAX_PIECE_OUT) : C(std::max<size_t>(piece_bytes, 1024)), max_out(max_piece_out) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open FASTQ: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { ::close(fd); throw std::runtime_error("Cannot stat FASTQ: " + path); }
        F = static_cast<uint64_t>(st.st_size);
        n_pieces = std::max<uint64_t>(1, (F + C - 1) / C);
        uint8_t h[18];
        bgzf = (pread_all(h, 18, 0) == 18) && is_bgzf(h);
        hist.reserve(GZ_WIN);
        workers = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(std::max(workers, 0)), n_pieces));
        slots.resize(static_cast<size_t>(workers + 1));                 // one is being read while the others are filled
        for (auto& s : slots) s = std::make_unique<Slot>();
        try { for (int i = 0; i < workers; ++i) pool.emplace_back([this]() { work(); }); }
        catch (...) { shut_down(); throw; }
    }
    ~ParallelGzip() { shut_down(); }
    ParallelGzip(const ParallelGzip&) = delete;
    ParallelGzip& operator=(const ParallelGzip&) = delete;

    // Next stretch of text in file order, valid until the next call; n == 0 at the end of the file.
    Text next() {
        if (stream_mode) return next_stream();
        for (;;) {
            if (holding) {
                std::lock_guard<std::mutex> g(m);
                slot(consumed).state = Idle;
                ++consumed; holding = false;
                cv.notify_all();
            }
            if (pending_stream) {
                pending_stream = false;
                enter_stream_mode();
                return next_stream();
            }
            if (!failure.empty()) throw std::runtime_error(failure);
            if (consumed >= n_pieces || (ended && consumed > last_piece)) return {nullptr, 0};
            Slot& s = slot(consumed);
            if (pool.empty()) {
                s.index = consumed;
                load(s, C + LOOK);
                s.found = false;
                s.lead = 0;
                join(s);
                finish(s);
                s.state = Ready;
                if (s.last) end_with(s);
            } else {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&]() { return (s.state == Ready && s.index == consumed) || (finished && consumed > last_piece); });
                if (s.state != Ready || s.index != consumed) return {nullptr, 0};
            }
            holding = true;
            ended = s.last;
            size_t n = s.n, from = 0;
            failure = s.error;
            for (size_t k = 0; k < s.members.size(); ++k) {
                const GzMember& e = s.members[k];
                member_crc = static_cast<uint32_t>(crc32_combine(member_crc, s.crc[k], static_cast<z_off_t>(e.end - from)));
                member_len += e.end - from;
                from = e.end;
                if (member_crc != e.crc || static_cast<uint32_t>(member_len) != e.isize) { n = e.end; failure = CORRUPT; break; }
                member_crc = 0; member_len = 0;
            }
            if (n == s.n && n > from) { member_crc = static_cast<uint32_t>(crc32_combine(member_crc, s.crc[s.members.size()], static_cast<z_off_t>(n - from))); member_len += n - from; }
            if (s.oversized && failure.empty()) {
                pending_stream = true;
                stream_bit = s.end;
                stream_header = s.end_header;
            }
            if (n > 0) return {reinterpret_cast<const char*>(s.text.p + GZ_WIN), n};
        }
    }

private:
    static constexpr const char* CORRUPT = "Corrupt or truncated gzip FASTQ stream (zlib inflate error)";
    static constexpr const char* TRUNCATED = "Truncated gzip FASTQ stream (unexpected EOF before gzip trailer)";
    static constexpr size_t LOOK = size_t(1) << 17;     // compressed bytes read past a piece at first; more when needed
    static constexpr size_t MAX_PIECE_OUT = size_t(1) << 25; // 32 MiB cap per piece; oversized single blocks stream via zlib
    enum State : uint8_t { Idle, Decoding, Decoded, Joining, Joined, Ready };

    struct Slot {
        uint64_t index = 0;
        State state = Idle;
        RawBuf<uint8_t> in;  size_t in_n = 0;  bool tail = false;   // compressed bytes from index * C on
        RawBuf<uint8_t> text;                                       // GZ_WIN bytes of history, then the text
        RawBuf<uint16_t> sym;                                       // the same with markers, when the history is unknown
        RawBuf<uint8_t> hist;                                       // history handed over for replacing markers
        bool found = false, wide = false, start_header = false, end_header = false;
        uint64_t start = 0, end = 0;                                // bit positions in the file
        GzEnd how = GzEnd::Bad;
        size_t n = 0, lowest = 0;
        size_t lead = 0;                                            // bytes of text put in front when the piece was joined
        bool last = false;                                          // the text ends with this piece
        std::vector<GzMember> members;
        std::vector<uint32_t> crc;                                  // one per member end, one for the rest
        std::string error;
        bool oversized = false;
        GzTables tables;
    };

    const size_t C, max_out;
    int fd = -1;
    uint64_t F = 0, n_pieces = 0;
    bool bgzf = false;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::thread> pool;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false, joining = false, finished = false;
    uint64_t next_decode = 0, next_join = 0, last_piece = 0;
    // position up to which the text is known, and the text just before it (touched by one joining thread at a time)
    uint64_t cur = 0;
    bool cur_header = true;
    RawBuf<uint8_t> hist;
    size_t hist_n = 0;
    // consumer
    uint64_t consumed = 0;
    bool holding = false, ended = false;
    std::string failure;
    uint32_t member_crc = 0;
    uint64_t member_len = 0;
    // streaming zlib fallback for oversized single deflate blocks (e.g. igzip -0)
    bool pending_stream = false, stream_mode = false, stream_raw = false, stream_header = true, stream_zs_inited = false, stream_eof = false;
    uint64_t stream_bit = 0, stream_off = 0;
    z_stream stream_zs{};
    RawBuf<uint8_t> stream_in, stream_out;

    Slot& slot(uint64_t i) { return *slots[static_cast<size_t>(i % slots.size())]; }
    static bool is_bgzf(const uint8_t* h) {
        return h[0] == 0x1f && h[1] == 0x8b && h[2] == 8 && h[3] == 4 && h[10] == 6 && h[11] == 0 && h[12] == 'B' && h[13] == 'C' && h[14] == 2 && h[15] == 0;
    }
    size_t pread_all(uint8_t* dst, size_t n, uint64_t at) const {
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(fd, dst + got, n - got, static_cast<off_t>(at + got));
            if (r < 0) { if (errno == EINTR) continue; throw std::runtime_error("I/O error reading gzip FASTQ"); }
            if (r == 0) break;
            got += static_cast<size_t>(r);
        }
        return got;
    }
    void stop_workers() {
        { std::lock_guard<std::mutex> g(m); stop = true; cv.notify_all(); }
        for (auto& t : pool) if (t.joinable()) t.join();
        pool.clear();
    }
    void shut_down() {
        stop_workers();
        if (stream_zs_inited) { inflateEnd(&stream_zs); stream_zs_inited = false; }
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
    void stream_refill() {
        if (stream_zs.avail_in > 0) return;
        const size_t want = std::min<size_t>(size_t(1) << 19, static_cast<size_t>(F > stream_off ? F - stream_off : 0ULL));
        if (want == 0) return;
        const size_t got = pread_all(stream_in.p, want, stream_off);
        stream_off += got;
        stream_zs.next_in = stream_in.p;
        stream_zs.avail_in = static_cast<uInt>(got);
    }
    void enter_stream_mode() {
        stop_workers();
        slots.clear();
        stream_mode = true;
        stream_eof = false;
        stream_in.reserve(size_t(1) << 19);
        stream_out.reserve(size_t(1) << 21);
        std::memset(&stream_zs, 0, sizeof(stream_zs));
        stream_off = stream_bit >> 3;
        if (stream_header) {
            stream_raw = false;
            if (inflateInit2(&stream_zs, 16 + MAX_WBITS) != Z_OK) throw std::runtime_error(CORRUPT);
            stream_zs_inited = true;
        } else {
            stream_raw = true;
            if (inflateInit2(&stream_zs, -MAX_WBITS) != Z_OK) throw std::runtime_error(CORRUPT);
            stream_zs_inited = true;
            if (hist_n > 0 && inflateSetDictionary(&stream_zs, hist.p + GZ_WIN - hist_n, static_cast<uInt>(hist_n)) != Z_OK)
                throw std::runtime_error(CORRUPT);
            const int bit = static_cast<int>(stream_bit & 7ULL);
            if (bit != 0) {
                uint8_t b0 = 0;
                if (pread_all(&b0, 1, stream_off) != 1) throw std::runtime_error(TRUNCATED);
                ++stream_off;
                if (inflatePrime(&stream_zs, 8 - bit, static_cast<int>(b0 >> bit)) != Z_OK) throw std::runtime_error(CORRUPT);
            }
        }
    }
    Text next_stream() {
        if (stream_eof) return {nullptr, 0};
        constexpr size_t OUT_CAP = size_t(1) << 21;
        stream_zs.next_out = stream_out.p;
        stream_zs.avail_out = static_cast<uInt>(OUT_CAP);
        while (stream_zs.avail_out == static_cast<uInt>(OUT_CAP)) {
            stream_refill();
            if (stream_zs.avail_in == 0) throw std::runtime_error(TRUNCATED);
            const uInt before_out = stream_zs.avail_out;
            const int ret = inflate(&stream_zs, Z_NO_FLUSH);
            const size_t emitted = static_cast<size_t>(before_out - stream_zs.avail_out);
            if (stream_raw && emitted > 0) {
                member_crc = static_cast<uint32_t>(crc32(member_crc, stream_zs.next_out - emitted, static_cast<uInt>(emitted)));
                member_len += emitted;
            }
            if (ret == Z_STREAM_END) {
                if (stream_raw) {
                    // Verify 8-byte gzip trailer (CRC32 + ISIZE) immediately following the raw deflate stream
                    uint8_t tr[8];
                    for (int k = 0; k < 8; ++k) {
                        stream_refill();
                        if (stream_zs.avail_in == 0) throw std::runtime_error(TRUNCATED);
                        tr[k] = *stream_zs.next_in++;
                        --stream_zs.avail_in;
                    }
                    const uint32_t exp_crc = uint32_t(tr[0]) | (uint32_t(tr[1]) << 8) | (uint32_t(tr[2]) << 16) | (uint32_t(tr[3]) << 24);
                    const uint32_t exp_len = uint32_t(tr[4]) | (uint32_t(tr[5]) << 8) | (uint32_t(tr[6]) << 16) | (uint32_t(tr[7]) << 24);
                    if (member_crc != exp_crc || static_cast<uint32_t>(member_len) != exp_len) throw std::runtime_error(CORRUPT);
                    member_crc = 0; member_len = 0;
                    stream_raw = false;
                    // Rewind stream_off to unread bytes in stream_zs.next_in and switch to full gzip mode,
                    // preserving stream_zs.next_out and stream_zs.avail_out for bytes already written to stream_out!
                    const size_t rem = stream_zs.avail_in;
                    stream_off -= rem;
                    stream_zs.next_in = Z_NULL;
                    stream_zs.avail_in = 0;
                    if (stream_off >= F) { stream_eof = true; break; }
                    if (inflateReset2(&stream_zs, 16 + MAX_WBITS) != Z_OK) throw std::runtime_error(CORRUPT);
                } else {
                    if (stream_zs.avail_in > 0) {
                        if (inflateReset(&stream_zs) != Z_OK) throw std::runtime_error(CORRUPT);
                    } else {
                        stream_refill();
                        if (stream_zs.avail_in == 0) { stream_eof = true; break; }
                        if (inflateReset(&stream_zs) != Z_OK) throw std::runtime_error(CORRUPT);
                    }
                }
            } else if (ret != Z_OK) {
                throw std::runtime_error(CORRUPT);
            }
        }
        const size_t got = OUT_CAP - stream_zs.avail_out;
        return {got ? reinterpret_cast<const char*>(stream_out.p) : nullptr, got};
    }

    // Bring the first `want` compressed bytes of the piece into memory, followed by zero padding.
    void load(Slot& s, size_t want) {
        const uint64_t at = s.index * static_cast<uint64_t>(C);
        want = static_cast<size_t>(std::min<uint64_t>(want, F > at ? F - at : 0ULL));
        s.in.reserve(want + GZ_PAD);
        s.in_n = pread_all(s.in.p, want, at);
        std::memset(s.in.p + s.in_n, 0, GZ_PAD);
        s.tail = (at + s.in_n >= F) || s.in_n < want;
    }
    template <typename T>
    GzEnd run(Slot& s, GzRun<T>& r, uint64_t from_bit, uint64_t stop_bit) {
        GzBits b;
        b.beg = s.in.p; b.end = s.in.p + s.in_n;
        b.seek(from_bit);
        for (;;) {
            const GzEnd e = r.run(b, s.tail, stop_bit, bgzf, s.tables, max_out);
            if (e != GzEnd::NeedInput || s.tail) return e;
            load(s, 2 * s.in_n);
            b.beg = s.in.p; b.end = s.in.p + s.in_n;
            b.seek(r.good);
        }
    }
    template <typename T>
    void keep(Slot& s, GzRun<T>& r, GzEnd e) {
        s.how = e; s.n = r.n; s.lowest = r.lowest; s.members = std::move(r.members);
        s.end = s.index * static_cast<uint64_t>(C) * 8ULL + r.good; s.end_header = r.at_header;
    }

    // Decode a piece without knowing what came before it.
    void decode(Slot& s) {
        s.found = false; s.wide = false; s.oversized = false; s.n = 0; s.lead = 0; s.error.clear(); s.members.clear();
        load(s, C + LOOK);
        const uint64_t base = s.index * static_cast<uint64_t>(C) * 8ULL;
        uint64_t at = UINT64_MAX;
        s.start_header = (s.index == 0) || bgzf;
        if (s.index == 0) at = 0;
        else if (bgzf) { for (size_t p = 0; p < C && p + 18 <= s.in_n; ++p) if (s.in.p[p] == 0x1f && is_bgzf(s.in.p + p)) { at = p * 8ULL; break; } }
        else at = gz_find_block(s.in.p, s.in.p + s.in_n, 0, static_cast<uint64_t>(C) * 8ULL, s.tables);
        if (at == UINT64_MAX) return;
        s.found = true;
        s.start = base + at;
        if (s.start_header) {
            GzRun<uint8_t> r;
            s.text.reserve(GZ_WIN + 6 * C);
            r.v = &s.text; r.at_header = true; r.floor = GZ_WIN;
            const GzEnd e = run(s, r, at, piece_bits());
            if (e == GzEnd::Oversized) { s.found = false; return; }
            keep(s, r, e);
        } else {
            GzRun<uint16_t> r;
            s.sym.reserve(GZ_WIN + 6 * C);
            for (size_t k = 0; k < GZ_WIN; ++k) s.sym.p[k] = static_cast<uint16_t>(0x8000U | k);
            r.v = &s.sym;
            const GzEnd e = run(s, r, at, piece_bits());
            if (e == GzEnd::Oversized) { s.found = false; return; }
            keep(s, r, e);
            s.wide = true;
        }
    }

    uint64_t piece_bits() const { return static_cast<uint64_t>(C) * 8ULL; }
    void end_with(const Slot& s) { last_piece = s.index; finished = true; }  // with several threads: under the lock

    // Append the last bytes of `t[0, n)` to the known text; `since` = bytes of it that later text may refer to.
    void extend_history(const uint8_t* t, size_t n, size_t since) {
        const size_t k = std::min(GZ_WIN, n);
        if (k < GZ_WIN) std::memmove(hist.p, hist.p + k, GZ_WIN - k);
        std::memcpy(hist.p + GZ_WIN - k, t + n - k, k);
        hist_n = since;
    }
    static size_t reach(size_t before, size_t n, const std::vector<GzMember>& mem) {
        return mem.empty() ? std::min(GZ_WIN, before + n) : std::min(GZ_WIN, n - mem.back().end);
    }

    // Connect a decoded piece to the text before it, or decode it again from the known position.
    void join(Slot& s) {
        const uint64_t base = s.index * piece_bits();
        const bool last = (s.index + 1 == n_pieces);
        s.last = false; s.oversized = false;
        if (cur >= base + piece_bits() && !last) { s.n = 0; s.wide = false; s.members.clear(); return; }  // inside a block of an earlier piece
        bool fits = s.found && (s.how == GzEnd::Boundary || s.how == GzEnd::FileEnd);
        if (fits && s.wide && s.start > cur) {
            // The previous piece ended at a block the search skips (stored, or with the standard codes: tools that compress
            // in parallel put empty stored blocks between their pieces). Decode the few blocks up to where this one starts.
            GzRun<uint8_t> r;
            s.text.reserve(GZ_WIN + (size_t(1) << 18));
            std::memcpy(s.text.p, hist.p, GZ_WIN);
            r.v = &s.text; r.at_header = cur_header; r.floor = GZ_WIN - hist_n;
            const GzEnd e = run(s, r, cur - base, s.start - base);
            if (e == GzEnd::Boundary && r.good == s.start - base && !r.at_header) {
                extend_history(s.text.p + GZ_WIN, r.n, reach(hist_n, r.n, r.members));
                s.lead = r.n;
                for (auto& x : s.members) { x.end += r.n; r.members.push_back(x); }
                s.members.swap(r.members);
                s.n += r.n;
                cur = s.start; cur_header = false;
            }
        }
        fits = fits && s.start == cur && s.start_header == cur_header && (!s.wide || s.lowest + hist_n >= GZ_WIN);
        if (!fits) {
            GzRun<uint8_t> r;
            s.lead = 0;
            s.text.reserve(GZ_WIN + 6 * C);
            std::memcpy(s.text.p, hist.p, GZ_WIN);
            r.v = &s.text; r.at_header = cur_header; r.floor = GZ_WIN - hist_n;
            const GzEnd e = run(s, r, cur - base, piece_bits());
            keep(s, r, e);
            s.wide = false;
            if (e == GzEnd::Oversized) s.oversized = true;
            else if (e == GzEnd::NeedInput) s.error = TRUNCATED;
            else if (e == GzEnd::Bad) s.error = CORRUPT;
        }
        // text before the next piece
        if (s.wide) {
            s.hist.reserve(GZ_WIN);
            std::memcpy(s.hist.p, hist.p, GZ_WIN);
            const size_t own = s.n - s.lead, t = std::min(GZ_WIN, own);
            uint8_t tail[GZ_WIN];
            const uint16_t* q = s.sym.p + GZ_WIN + own - t;
            for (size_t k = 0; k < t; ++k) tail[k] = (q[k] & 0x8000U) ? s.hist.p[q[k] & 0x7FFFU] : static_cast<uint8_t>(q[k]);
            const bool fresh = !s.members.empty() && s.members.back().end >= s.lead;    // a member began inside this piece
            extend_history(tail, t, fresh ? std::min(GZ_WIN, s.n - s.members.back().end) : std::min(GZ_WIN, hist_n + own));
        } else {
            extend_history(s.text.p + GZ_WIN, s.n, reach(hist_n, s.n, s.members));
        }
        cur = s.end; cur_header = s.end_header;
        s.last = s.how == GzEnd::FileEnd || s.oversized || !s.error.empty() || last;
        if (last && s.how == GzEnd::Boundary) s.error = CORRUPT; // cannot happen: the last piece runs to the end of the file
    }

    // Replace markers by the text they stand for, and compute checksums.
    static void finish(Slot& s) {
        if (s.wide) {
            s.text.reserve(GZ_WIN + s.n + 64);
            alignas(64) uint8_t lut[GZ_WIN + 256];                  // index: symbol with its top bit flipped
            std::memcpy(lut, s.hist.p, GZ_WIN);
            for (size_t k = 0; k < 256; ++k) lut[GZ_WIN + k] = static_cast<uint8_t>(k);
            const uint16_t* q = s.sym.p + GZ_WIN;
            uint8_t* o = s.text.p + GZ_WIN + s.lead;
            const size_t n = s.n - s.lead;
            size_t k = 0;
#if defined(__x86_64__)
            for (; k + 16 <= n; k += 16) {
                const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + k)), b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + k + 8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(o + k), _mm_packus_epi16(a, b));  // right for plain bytes
                unsigned mk = static_cast<unsigned>(_mm_movemask_epi8(_mm_packs_epi16(_mm_srai_epi16(a, 15), _mm_srai_epi16(b, 15))));
                while (mk) { const int z = __builtin_ctz(mk); mk &= mk - 1U; o[k + static_cast<size_t>(z)] = lut[q[k + static_cast<size_t>(z)] ^ 0x8000U]; }
            }
#endif
            for (; k < n; ++k) o[k] = lut[q[k] ^ 0x8000U];
        }
        s.crc.clear();
        size_t from = 0;
        auto crc_of = [&](size_t to) {
            uLong c = crc32(0L, Z_NULL, 0);
            const uint8_t* p = s.text.p + GZ_WIN + from;
            size_t left = to - from;
            while (left) { const uInt z = static_cast<uInt>(std::min<size_t>(left, size_t(1) << 30)); c = crc32(c, p, z); p += z; left -= z; }
            from = to;
            s.crc.push_back(static_cast<uint32_t>(c));
        };
        for (const auto& e : s.members) crc_of(e.end);
        crc_of(s.n);
    }

    void work() {
        std::unique_lock<std::mutex> lk(m);
        auto guarded = [&](Slot& s, auto&& f) {
            lk.unlock();
            std::string err;
            try { f(s); } catch (const std::exception& e) { err = e.what(); if (err.empty()) err = "error"; }
            lk.lock();
            if (!err.empty()) { s.error = err; s.n = 0; s.wide = false; s.members.clear(); s.crc.assign(1, 0U); }
            return err.empty();
        };
        for (;;) {
            if (stop) return;
            Slot* job = nullptr;
            for (uint64_t i = consumed; i < next_join; ++i) if (slot(i).state == Joined && slot(i).index == i) { job = &slot(i); break; }
            if (job) {                                                    // 1. text of a piece whose history is known
                job->state = Decoding;
                guarded(*job, [](Slot& s) { finish(s); });
                job->state = Ready;
                cv.notify_all();
                continue;
            }
            if (!joining && !finished && next_join < next_decode && slot(next_join).state == Decoded) {   // 2. next piece in file order
                Slot& s = slot(next_join);
                joining = true;
                s.state = Joining;
                if (!s.error.empty() || !guarded(s, [this](Slot& x) { join(x); })) s.last = true;
                if (s.last) end_with(s);
                joining = false;
                s.state = Joined;
                ++next_join;
                cv.notify_all();
                continue;
            }
            if (!finished && next_decode < n_pieces && next_decode < consumed + slots.size() && slot(next_decode).state == Idle) {  // 3. read ahead
                Slot& s = slot(next_decode);
                s.index = next_decode++;
                s.state = Decoding;
                guarded(s, [this](Slot& x) { decode(x); });
                s.state = Decoded;
                cv.notify_all();
                continue;
            }
            cv.wait(lk);
        }
    }
};

// ---- FASTQ text in blocks -------------------------------------------------------------------------------------------
// Reads a FASTQ stream block by block and finds the lines of a block with several threads. Records can then be parsed in
// any order. `Source` provides fill_buf() (bytes of the next stretch of text, 0 at the end) and `text` (where it is).
template <typename Source>
class FastqBlocks {
public:
    FastqBlocks(std::unique_ptr<Source> source, size_t block_bytes) : src(std::move(source)), unit(block_bytes) {}

    // Number of records not yet taken; reads on when there are none. 0 at the end of the file.
    size_t ready(int nt) {
        if (cur < n_rec) return n_rec - cur;
        const size_t rest = n_text - taken;
        if (rest > 0 && taken > 0) std::memmove(buf.p, buf.p + taken, rest);
        n_text = rest; cur = n_rec = taken = 0;
        for (;;) {
            while (!eof && n_text < unit) {
                size_t r = 0;
                try { r = src->fill_buf(); } catch (...) { err = std::current_exception(); }
                if (r == 0) { eof = true; break; }
                if (n_text + r + 64 > buf.cap) buf.reserve(std::max(n_text + r + 64, unit + (unit >> 2)));
                std::memcpy(buf.p + n_text, src->text, r);
                n_text += r;
            }
            if (n_text > 0xFFFFFF00ULL) throw std::runtime_error("FASTQ record too long");
            find_lines(nt);
            n_rec = nl.size() / 4;
            if (n_rec > 0 || eof) break;
            unit *= 2;                                  // a record longer than the block
        }
        if (n_rec == 0) {
            if (err) std::rethrow_exception(err);
            if (!nl.empty()) throw std::runtime_error("Truncated FASTQ record (incomplete 4-line entry)");
            return 0;
        }
        taken = std::min<size_t>(n_text, size_t(nl[4 * n_rec - 1]) + 1);
        return n_rec;
    }
    void take(size_t n) { cur += n; }

    std::string_view read_id(size_t i) const {
        const char *a, *b;
        line(4 * (cur + i), a, b);
        if (a < b && *a == '@') ++a;
        const char* end = static_cast<const char*>(std::memchr(a, ' ', static_cast<size_t>(b - a)));
        if (end) b = end;
        end = static_cast<const char*>(std::memchr(a, '\t', static_cast<size_t>(b - a)));
        return {a, static_cast<size_t>((end ? end : b) - a)};
    }

    // The i-th record not yet taken, as GzFastqReader::next_read_fast returns it.
    void load(size_t i, bool need_id, bool need_qual, std::string& id, std::string& seq, std::string& qual) const {
        const size_t l = 4 * (cur + i);
        if (need_id) id = read_id(i);
        const char *a, *b;
        line(l + 1, a, b);
        seq.assign(a, static_cast<size_t>(b - a));
        for (char& c : seq) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc >= 'a' && uc <= 'z') uc = static_cast<unsigned char>(uc - ('a' - 'A'));
            c = (uc == 'U') ? 'T' : static_cast<char>(uc);
        }
        if (need_qual) { line(l + 3, a, b); qual.assign(a, static_cast<size_t>(b - a)); }
    }

private:
    std::unique_ptr<Source> src;
    RawBuf<char> buf;
    size_t unit, n_text = 0, taken = 0;                 // bytes of the block, bytes covered by its complete records
    size_t n_rec = 0, cur = 0;
    std::vector<uint32_t> nl;                           // end of every line (position of its newline)
    bool eof = false;
    std::exception_ptr err = nullptr;

    void line(size_t k, const char*& a, const char*& b) const {
        a = buf.p + (k ? size_t(nl[k - 1]) + 1 : 0);
        b = buf.p + nl[k];
        if (b > a && b[-1] == '\r' && nl[k] < n_text) --b;
    }
    static void scan(const char* p, size_t from, size_t to, std::vector<uint32_t>& out) {
        size_t i = from;
#if defined(__x86_64__)
        const __m128i n = _mm_set1_epi8('\n');
        for (; i + 64 <= to; i += 64) {
            uint64_t m = 0;
            for (int k = 0; k < 4; ++k) m |= static_cast<uint64_t>(static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 16 * k)), n)))) << (16 * k);
            while (m) { out.push_back(static_cast<uint32_t>(i + static_cast<size_t>(__builtin_ctzll(m)))); m &= m - 1; }
        }
#endif
        for (; i < to; ++i) if (p[i] == '\n') out.push_back(static_cast<uint32_t>(i));
    }
    void find_lines(int nt) {
        const int T = static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, nt)), n_text / (size_t(1) << 18) + 1));
        nl.clear();
        if (T == 1) scan(buf.p, 0, n_text, nl);
        else {
            std::vector<std::vector<uint32_t>> part(static_cast<size_t>(T));
            #pragma omp parallel for num_threads(T) schedule(static, 1)
            for (int t = 0; t < T; ++t) {
                part[static_cast<size_t>(t)].reserve(n_text / static_cast<size_t>(T) / 40 + 64);
                scan(buf.p, n_text * static_cast<size_t>(t) / static_cast<size_t>(T), n_text * static_cast<size_t>(t + 1) / static_cast<size_t>(T), part[static_cast<size_t>(t)]);
            }
            for (const auto& v : part) nl.insert(nl.end(), v.begin(), v.end());
        }
        if (eof && n_text > 0 && buf.p[n_text - 1] != '\n') nl.push_back(static_cast<uint32_t>(n_text));   // last line without a newline
    }
};

// Read pairs from two lists of files.
template <typename Source>
class FastqPairs {
public:
    using Open = std::unique_ptr<FastqBlocks<Source>>;
    template <typename F>
    FastqPairs(size_t n_files, F&& open_file) : n(n_files), open(std::forward<F>(open_file)) {}
    // Pairs ready at the current position, all from file `file()`; 0 after the last file.
    size_t ready(int nt) {
        for (;;) {
            if (!a) {
                if (fi >= n) return 0;
                a = open(fi, 0); b = open(fi, 1);
                ++fi;
            }
            size_t na = 0, nb = 0;
            std::exception_ptr ea = nullptr, eb = nullptr;
            #pragma omp parallel sections num_threads(nt >= 2 ? 2 : 1)
            {
                #pragma omp section
                { try { na = a->ready(std::max(1, nt / 2)); } catch (...) { ea = std::current_exception(); } }
                #pragma omp section
                { try { nb = b->ready(std::max(1, nt / 2)); } catch (...) { eb = std::current_exception(); } }
            }
            if (ea) std::rethrow_exception(ea);
            if (eb) std::rethrow_exception(eb);
            if ((na == 0) != (nb == 0)) throw std::runtime_error("Paired FASTQ record count mismatch (R1/R2 desync or truncated mate)");
            if (na > 0) return std::min(na, nb);
            a.reset(); b.reset();
        }
    }
    // Compare ID tokens, allowing legacy /1, /2 and SRA accession.spot.mate.
    void check_names(size_t i, const std::string& p1, const std::string& p2) const {
        const auto id1 = a->read_id(i), id2 = b->read_id(i);
        if (id1 == id2) return;
        auto stem = [](std::string_view id) {
            if (id.size() > 2 && (id.ends_with("/1") || id.ends_with("/2"))) {
                id.remove_suffix(2);
            } else if ((id.ends_with(".1") || id.ends_with(".2")) &&
                       (id.starts_with("SRR") || id.starts_with("ERR") || id.starts_with("DRR"))) {
                const size_t dot = id.find('.', 3);
                const size_t mate = id.size() - 2;
                // A single dot marks the spot; strip only a separate mate number.
                if (dot > 3 && dot < mate - 1 &&
                    id.substr(3, dot - 3).find_first_not_of("0123456789") == std::string_view::npos &&
                    id.substr(dot + 1, mate - dot - 1).find_first_not_of("0123456789") == std::string_view::npos) {
                    id.remove_suffix(2);
                }
            }
            return id;
        };
        if (stem(id1) != stem(id2)) {
            throw std::runtime_error("Paired FASTQ read name mismatch: " + p1 + " vs " + p2 +
                                     "; check mate file and read order");
        }
    }
    size_t file() const { return fi - 1; }
    void take(size_t k) { a->take(k); b->take(k); }
    Open a, b;

private:
    size_t n, fi = 0;
    std::function<Open(size_t, int)> open;
};

} // namespace vernier
