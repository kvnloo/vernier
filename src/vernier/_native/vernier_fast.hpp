#pragma once
// vernier_fast.hpp — exact "prove it or run the original" kernels for the splice aligner.
// Contract for every function here: same result as the reference kernel it stands in for, bit for bit,
// or a "don't know" answer that sends the caller to the reference kernel.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vernier {

constexpr uint64_t VF_E = 0x5555555555555555ULL;

// Low bits mask for `n` 2-bit symbols (0 <= n <= 32), restricted to the even (match-bit) positions.
static inline uint64_t vf_emask(uint32_t n) { return (n >= 32) ? VF_E : (((1ULL << (n << 1)) - 1ULL) & VF_E); }

// A read in both representations: one code per byte (0..3, 4 = not ACGT) and 2-bit words, first base in the low bits.
struct PackedRead {
    uint32_t L = 0;
    bool any_n = false;
    uint64_t serial = 0;           // unique to every set_codes call, across threads too
    static constexpr size_t PAD = 64;
    std::vector<uint8_t> buf;      // PAD guard bytes on both sides, so that vector loads may start before or end past the read
    std::vector<uint64_t> w, nn;   // nn: match-bit positions of non-ACGT bases
    inline const uint8_t* b() const { return buf.data() + PAD; }

    void set_codes(const uint8_t* codes, uint32_t len) {
        static std::atomic<uint64_t> n_threads{0};
        thread_local uint64_t next_serial = (n_threads.fetch_add(1) + 1ULL) << 40;
        serial = ++next_serial;
        L = len; any_n = false;
        buf.resize(size_t(len) + 2 * PAD);
        std::memset(buf.data(), 4, PAD);
        std::memcpy(buf.data() + PAD, codes, len);
        std::memset(buf.data() + PAD + len, 4, PAD);
        const size_t nw = size_t(len + 31) / 32 + 2;
        w.assign(nw, 0ULL); nn.assign(nw, 0ULL);
        for (uint32_t i = 0; i < len; ++i) {
            const uint8_t c = codes[i];
            if (c < 4) w[i >> 5] |= uint64_t(c) << ((i & 31U) << 1);
            else { nn[i >> 5] |= 1ULL << ((i & 31U) << 1); any_n = true; }
        }
    }
    static inline uint64_t shr_word(const std::vector<uint64_t>& v, uint32_t i) {
        const uint32_t k = i >> 5, o = (i & 31U) << 1;
        return o ? ((v[k] >> o) | (v[k + 1] << (64U - o))) : v[k];
    }
    // Up to 32 bases starting at i (i <= L); bases past the end read as A with no N flag.
    inline uint64_t bases(uint32_t i) const { return shr_word(w, i); }
    inline uint64_t n_at(uint32_t i) const { return any_n ? shr_word(nn, i) : 0ULL; }
};

// Match bits of read[qi, qi+n) against genome[r, r+n), n <= 32. The caller guarantees the genome range is N-free.
static inline uint64_t vf_eq32(const PackedRead& p, uint32_t qi, uint64_t gword, uint32_t n) {
    const uint64_t x = p.bases(qi) ^ gword;
    return ~(x | (x >> 1)) & ~p.n_at(qi) & vf_emask(n);
}

// Compress the 32 match bits (even positions) of a word into its low 32 bits.
static inline uint64_t vf_compress(uint64_t x) {
    x &= VF_E;
    x = (x | (x >> 1)) & 0x3333333333333333ULL;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
    return x;
}
static inline uint64_t vf_rev64(uint64_t x) {
    x = __builtin_bswap64(x);
    x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    x = ((x & 0x3333333333333333ULL) << 2) | ((x >> 2) & 0x3333333333333333ULL);
    x = ((x & 0x5555555555555555ULL) << 1) | ((x >> 1) & 0x5555555555555555ULL);
    return x;
}

// Margin that separates a proof from floating-point noise. Scores are sums of at most a few hundred terms of
// magnitude <= 20 bits, so double rounding stays below 1e-11 and float rounding below 1e-3.
constexpr double VF_EPS = 0.02;

// ---- (A) End extension ------------------------------------------------------------------------------------------
// Reference: banded_end_extend. Read bases move away from the anchor; the affine DP may shift by up to 14 bases, and
// every gap costs at least T = |gap_open|. The answer is ungapped (the first best prefix of the main diagonal) unless a
// path with a gap scores more. The proof follows all other diagonals at once, one byte lane each, one read base per step:
//   - P(i) is the best ungapped prefix within the first i bases;
//   - a diagonal can only be entered at P(i) - T or lower, as long as nothing has beaten P so far;
//   - if no diagonal ever passes P, this holds for every i by induction, for any number of gaps.
// With h = the smallest distance any diagonal kept from P, re-entering the main diagonal starts at P - h - T or lower,
// so it cannot win unless the main diagonal drops and then rises again by more than T + h. The reference also abandons
// rows 25 bits below its best; the ungapped path itself shows that this cannot happen before the best prefix.
// Lanes count in units of 1/k-th of a match: matches are exact, everything else is rounded against the proof.
struct VfEndUnits {
    double m = 0.0, x = 0.0, go = 0.0, T = 0.0, per_bit = 0.0;
    int k = 0, xlo = 0, xhi = 0, Tu = 0;
    bool ok = false;
    void set(const ScoringModel& sm) {
        if (m == sm.match && x == -sm.mismatch && go == -sm.gap_open) return;
        m = sm.match; x = -sm.mismatch; go = -sm.gap_open; T = go - VF_EPS;
        // T plus one more match must fit a byte: a lane at or below T can then take a match without saturating.
        ok = (T > 0.0 && m > 0.0 && x > 0.0 && 250.0 / (T / m + 1.0) >= 1.0);
        if (!ok) return;
        k = std::min(static_cast<int>(250.0 / (T / m + 1.0)), 120);
        per_bit = double(k) / m;
        xlo = std::min(255, static_cast<int>(std::floor(x * per_bit)));
        xhi = static_cast<int>(std::ceil(x * per_bit));
        Tu = static_cast<int>(std::floor(T * per_bit));
    }
};

#if VERNIER_HAS_X86_SIMD
// 32 packed bases (first base in the low bits) to one code per byte.
__attribute__((target("avx2")))
static inline __m256i vf_unpack32(uint64_t w) {
    const __m256i idx = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(w)), idx);
    const __m256i a = _mm256_and_si256(v, _mm256_set1_epi32(0x00000003));
    const __m256i b = _mm256_and_si256(_mm256_srli_epi32(v, 2), _mm256_set1_epi32(0x00000300));
    const __m256i c = _mm256_and_si256(_mm256_srli_epi32(v, 4), _mm256_set1_epi32(0x00030000));
    const __m256i d = _mm256_and_si256(_mm256_srli_epi32(v, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
}

// Genome bases [r, r + 32 n) as one code per byte.
__attribute__((target("avx2")))
static inline void vf_unpack_avx2(const PackedGenome& g, uint64_t r, int n, uint8_t* dst) {
    for (int k = 0; k < n; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32 * k), vf_unpack32(g.get_word32_lsb(r + 32ULL * uint64_t(k))));
}

// qp: first read base beyond the anchor, stepping by `dir`. gp: its partner on the main diagonal in a byte window of the
// genome, same direction; the window holds 0xFF (matches nothing) for 16 bytes on the anchor's side of gp and past the
// last usable genome base, and is readable for 48 bytes either way. n <= 56 read bases.
// Returns true and the length of the best ungapped prefix when the extension is proven to be ungapped.
__attribute__((target("avx2")))
static inline bool vf_end_proof_avx2(const uint8_t* qp, const uint8_t* gp, int dir, int n, const VfEndUnits& S, int& best_len, double& best_sc) {
    // match bits of the main diagonal, outward
    uint64_t c;
    {
        const uint8_t* q0 = (dir > 0) ? qp : (qp - 31);
        const uint8_t* g0 = (dir > 0) ? gp : (gp - 31);
        const uint32_t a = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0)))));
        const uint32_t b = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 32 * dir)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + 32 * dir)))));
        c = (dir > 0) ? ((uint64_t(b) << 32) | a) : vf_rev64((uint64_t(a) << 32) | b);
        c &= ~0ULL >> (64 - n);
    }
    if (c == (~0ULL >> (64 - n))) { best_len = n; best_sc = double(n) * S.m; return true; }
    // Walk its runs: best prefix, growth of P per base (rounded down), and every drop with the rise after it.
    alignas(32) uint8_t grow[64];
    _mm256_store_si256(reinterpret_cast<__m256i*>(grow), _mm256_setzero_si256());
    _mm256_store_si256(reinterpret_cast<__m256i*>(grow + 32), _mm256_setzero_si256());
    double U = 0.0, P = 0.0, low = 0.0;
    double drop_at[32], low_at[32], peak_at[32];
    int nd = 0, bl = 0, mm = 0, mm_best = 0, cu = 0, Pu = 0, b = 0;
    while (b < n) {
        const uint64_t r = c >> b;
        const int z = r ? std::min(n - b, __builtin_ctzll(r)) : (n - b);
        if (z > 0) {
            U -= S.x * double(z); cu -= S.xhi * z; mm += z; b += z;
            low = std::min(low, U);
            if (b >= n) break;
            low_at[nd] = U; drop_at[nd] = P - U; peak_at[nd] = U; ++nd;
        }
        const int o = std::min(n - b, __builtin_ctzll(~(c >> b)));
        const int behind = Pu - cu;
        if (behind < S.k * o) {
            const int t = behind / S.k;
            grow[b + t] = static_cast<uint8_t>(cu + S.k * (t + 1) - Pu);
            for (int j = t + 1; j < o; ++j) grow[b + j] = static_cast<uint8_t>(S.k);
            Pu = cu + S.k * o;
        }
        cu += S.k * o; U += S.m * double(o); b += o;
        if (nd) peak_at[nd - 1] = U;
        if (U > P + 1e-9) {
            if (P - low >= 25.0 - VF_EPS) return false;
            P = U; low = U; bl = b; mm_best = mm;
        } else if (U > P - 1e-9) return false;          // two equally good prefixes: leave the choice to the DP
    }
    double swing = 0.0, later = -1e18;                  // largest min(drop, rise after it)
    for (int t = nd - 1; t >= 0; --t) { later = std::max(later, peak_at[t]); swing = std::max(swing, std::min(drop_at[t], later - low_at[t])); }
    // P in units may lag the true P by one unit per mismatch before the best prefix
    const int Tu = S.Tu - mm_best - 1;
    if (Tu <= 0 || swing >= 25.0 - VF_EPS) return false;
    alignas(32) static const uint8_t lanes[32] = {0,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,255,255,255,255,255,255,255,255,255,255,255,255,255,255,0,0};
    const __m256i LM = _mm256_load_si256(reinterpret_cast<const __m256i*>(lanes));
    const __m256i K = _mm256_set1_epi8(static_cast<char>(S.k)), X = _mm256_set1_epi8(static_cast<char>(S.xlo));
    __m256i u = _mm256_setzero_si256(), top = u;
    const uint8_t* gw = gp - 15;
    for (int i = 0; i < n; ++i, qp += dir, gw += dir) {
        const __m256i e = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gw)), _mm256_set1_epi8(static_cast<char>(*qp))), LM);
        u = _mm256_adds_epu8(_mm256_subs_epu8(u, _mm256_andnot_si256(e, X)), _mm256_and_si256(e, K));
        u = _mm256_subs_epu8(u, _mm256_set1_epi8(static_cast<char>(grow[i])));
        top = _mm256_max_epu8(top, u);
    }
    __m128i h = _mm_max_epu8(_mm256_castsi256_si128(top), _mm256_extracti128_si256(top, 1));
    h = _mm_subs_epu8(_mm_set1_epi8(-1), h);
    const int M = 255 - (_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(h, _mm_srli_epi16(h, 8)))) & 0xFF);
    if (M > Tu) return false;
    if (swing >= S.T + double(Tu - M) / S.per_bit - VF_EPS) return false;
    best_len = bl; best_sc = P;
    return true;
}
#endif

// ---- (B) Block score ----------------------------------------------------------------------------------------------
// Reference: the affine global DP of align_exon_block[_score] on a square block (equal read and genome length) that
// was not settled by the few-mismatch shortcut. Compare any path with K >= 2 gaps to the ungapped one, read base by
// read base. A read base moved to another diagonal gains u = match - mismatch if that repairs a mismatch and loses u
// if it breaks a match; a read base placed inside an insertion gains |mismatch| or loses match. Between K gaps there
// are at most K-1 stretches off the main diagonal and at most K-1 insertions, so with
//   A = best net gain of one stretch on one other diagonal,
//   I = best net gain of one insertion after paying its own extension cost,
//   M = u x (number of main-diagonal mismatches) = most that can ever be repaired,
// the path gains at most min(M, (K-1)(A+I)) - K |gap_open|. If that is negative for every K >= 2 the DP returns the
// ungapped score. `out` gets it accumulated in the DP's own number type and (canonical) order.
template <typename F>
static inline bool vf_square_block_score(
    const PackedRead& q, uint32_t q0, uint32_t n, const PackedGenome& genome, uint64_t r0,
    const ScoringModel& sm, int band, bool flip, double& out
) {
    if (n > 512U || n == 0U) return false;
    const double unit = sm.match - sm.mismatch, go = -sm.gap_open, ge = -sm.gap_ext, x = -sm.mismatch;
    if (!(unit > 0.0) || !(go > 0.0) || !(x > 0.0) || !(ge >= 0.0) || !(sm.match > 0.0)) return false;
    const uint32_t W = (n + 31U) >> 5;
    uint64_t Q[17], NN[17], R[17], E0[17], MM[17];
    for (uint32_t k = 0; k < W; ++k) { Q[k] = q.bases(q0 + 32U * k); NN[k] = q.n_at(q0 + 32U * k); R[k] = genome.get_word32_lsb(r0 + 32ULL * k); }
    const uint32_t tail = n - 32U * (W - 1U);
    R[W - 1] &= (tail >= 32U) ? ~0ULL : ((1ULL << (tail << 1)) - 1ULL);
    uint32_t mmc = 0;
    double I = 0.0;
    {
        // best insertion: maximum-sum run with +(x - ge) per mismatch and -(match + ge) per match, plus one ge
        double cur = 0.0; uint32_t prev = 0; bool any = false;
        for (uint32_t k = 0; k < W; ++k) {
            const uint64_t xx = Q[k] ^ R[k];
            const uint64_t vm = (k + 1U == W) ? vf_emask(tail) : VF_E;
            E0[k] = ~(xx | (xx >> 1)) & ~NN[k] & vm;
            MM[k] = ~E0[k] & vm;
            uint64_t t = MM[k];
            while (t) {
                const uint32_t pos = 32U * k + (uint32_t(__builtin_ctzll(t)) >> 1);
                if (any) cur = std::max(0.0, cur - double(pos - prev - 1U) * (sm.match + ge));
                cur += x - ge;
                if (cur + ge > I) I = cur + ge;
                prev = pos; any = true; ++mmc;
                t &= t - 1ULL;
            }
        }
    }
    const double M = unit * double(mmc);
    auto safe = [&](double A) -> bool {
        for (int K = 2; ; ++K) {
            const double pay = double(K) * go - VF_EPS;
            if (M < pay) return true;                      // holds for this and every larger K
            if (double(K - 1) * (A + I) >= pay) return false;
        }
    };
    int best = 1;                                          // one repaired mismatch is always assumed possible
    if (!safe(unit)) return false;
    const int B = std::min<int>(band, int(n) - 1);
    for (int d = 1; d <= B; ++d) {
        for (int sg = 0; sg < 2; ++sg) {
            // sg 0: read i pairs with genome i + d (0 <= i < n - d); sg 1: with genome i - d (d <= i < n)
            const uint32_t dw = uint32_t(d) >> 5, db = (uint32_t(d) & 31U) << 1;
            unsigned long long carry = 0;
            uint64_t two = 0, Gs[17], Zs[17];
            for (uint32_t k = 0; k < W; ++k) {
                uint64_t a;
                if (sg == 0) {
                    a = (k + dw < W) ? (R[k + dw] >> db) : 0ULL;
                    if (db && k + dw + 1U < W) a |= R[k + dw + 1U] << (64U - db);
                } else {
                    a = (k >= dw) ? (R[k - dw] << db) : 0ULL;
                    if (db && k >= dw + 1U) a |= R[k - dw - 1U] >> (64U - db);
                }
                const uint64_t xx = Q[k] ^ a;
                const int64_t base = int64_t(k) * 32;
                const int64_t lo = ((sg == 0) ? 0 : int64_t(d)) - base, hi = ((sg == 0) ? int64_t(n) - d : int64_t(n)) - base;
                const uint64_t ex = (hi <= 0 || lo >= 32) ? 0ULL
                    : (vf_emask(uint32_t(std::min<int64_t>(32, hi))) & ~(lo > 0 ? vf_emask(uint32_t(lo)) : 0ULL));
                const uint64_t e = ~(xx | (xx >> 1)) & ~NN[k] & ex;
                const uint64_t G = MM[k] & e, Z = G | (E0[k] & ~e);   // repairs; repairs or breaks
                // From every repair ripple a carry upward through neutral positions; if it lands on another repair,
                // two repairs come in a row and this diagonal may be worth more than one of them.
                const uint64_t Fr = ~Z;
                unsigned long long s1, s2;
                const bool c1 = __builtin_uaddll_overflow((unsigned long long)(G << 1), (unsigned long long)Fr, &s1);
                const bool c2 = __builtin_uaddll_overflow(s1, carry, &s2);
                two |= uint64_t(s2) & G;
                carry = (unsigned long long)(c1 || c2);
                Gs[k] = G; Zs[k] = Z;
            }
            if (two) {
                int run = 0, top = 0;
                for (uint32_t k = 0; k < W; ++k) {
                    uint64_t Z = Zs[k];
                    while (Z) {
                        const uint64_t low = Z & (~Z + 1ULL);
                        if (Gs[k] & low) { if (++run > top) top = run; } else if (run > 0) --run;
                        Z ^= low;
                    }
                }
                if (top > best) { best = top; if (!safe(unit * double(best))) return false; }
            }
        }
    }
    F acc = F(0);
    const F fm = static_cast<F>(sm.match), fx = static_cast<F>(sm.mismatch);
    if (!flip) {
        for (uint32_t i = 0; i < n; ++i) acc += ((E0[i >> 5] >> ((i & 31U) << 1)) & 1ULL) ? fm : fx;
    } else {
        for (uint32_t i = n; i-- > 0;) acc += ((E0[i >> 5] >> ((i & 31U) << 1)) & 1ULL) ? fm : fx;
    }
    out = double(acc);
    return true;
}

// Orientation used by the reference block DP: true when (RC(read), RC(genome)) sorts before (read, genome).
static inline bool vf_block_flip(const PackedRead& q, uint32_t q0, uint32_t ql, const PackedGenome& genome, uint64_t r0, uint32_t rl) {
    for (uint32_t i = 0; i < ql; ++i) {
        const uint8_t a = q.b()[q0 + i], c = q.b()[q0 + ql - 1U - i], b = (c < 4) ? static_cast<uint8_t>(3U - c) : c;
        if (a != b) return a > b;
    }
    for (uint32_t j = 0; j < rl; ++j) {
        const uint8_t a = genome.get_base_unchecked(r0 + j), b = static_cast<uint8_t>(3U - genome.get_base_unchecked(r0 + rl - 1U - j));
        if (a != b) return a > b;
    }
    return false;
}

// ---- (C) 8-mer bridge ---------------------------------------------------------------------------------------------
// The reference collects every exact 8-mer hit between a read stretch and up to 180 kb of genome, chains the hits and
// returns the blocks of the best chain. Its callers only ever use blocks that cover at least 17 read bases. The bound
// below runs one extra DP state next to the chain DP: the best chain that could contain such a block, i.e. that has a
// merged hit of >= 17 bases, or a pair of consecutive hits the block rule would fuse ("near": diagonal shift <= 35 or
// genome gap <= 35) whose joint read extent reaches 17 or that continues a near run, or a near pair that steps back
// (negative shift; needed because a later tied chain is reported with already used hits removed, which can fuse its
// neighbours only across such a step). If that best score is below the best chain score, no optimal chain, nor any
// chain reported in its place after a tie, yields a usable block. Otherwise the best chain is read back; it is accepted
// when every alternative (other end, other link, other start) is worse by a margin far above rounding.
struct VfBridge {
    std::vector<uint32_t> hr, hq;             // raw hits: genome offset from window start, read offset; genome order
    std::vector<int32_t> mr, mq, ml;          // hits merged along diagonals, in (genome, read) order
    std::vector<float> A, N, V, PA, PV, cand;
    std::vector<int16_t> slot;                // diagonal hash -> last merged hit
    std::vector<int16_t> prev;
    std::vector<int32_t> path;                // best chain, first hit first
};

#if VERNIER_HAS_X86_SIMD
static inline bool vf_has_vbmi() {
    static const bool has = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                            __builtin_cpu_supports("avx512vbmi");
    return has;
}
// Every 8-mer implies several overlapping shorter words. Give each
// distinct target a color bit, and require that bit to be present at
// all of its offsets. Sharing a color can only add candidates. The
// exact 16-bit membership test removes all of them before chaining.
struct VfTargets {
    const uint64_t* bits;
    uint64_t nwords, lo, end;
    const uint64_t* present;
    const int32_t* head;
    const int32_t* next;
    size_t cap;
    std::vector<uint32_t>& hr;
    std::vector<uint32_t>& hq;
    bool accept(uint64_t p, uint32_t word) const {
        if (!((present[word >> 6] >> (word & 63U)) & 1ULL)) return true;
        int32_t q[3]; size_t n = 0;
        for (int32_t a = head[word]; a >= 0 && n < 3; a = next[a]) q[n++] = a;
        while (n) { hr.push_back(uint32_t(p - lo)); hq.push_back(uint32_t(q[--n])); }
        return hr.size() <= cap;
    }
    bool emit(uint64_t b, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3) const {
        const uint8_t* g = reinterpret_cast<const uint8_t*>(bits);
        for (uint64_t any = f0 | f1 | f2 | f3; any; any &= any - 1) {
            const unsigned i = std::countr_zero(any);
            uint32_t raw; std::memcpy(&raw, g + b + i, sizeof(raw));
            unsigned keep = unsigned((f0 >> i) & 1) | unsigned((f1 >> i) & 1) << 1 |
                            unsigned((f2 >> i) & 1) << 2 | unsigned((f3 >> i) & 1) << 3;
            for (; keep; keep &= keep - 1) {
                const unsigned offset = std::countr_zero(keep);
                const uint64_t p = 4 * (b + i) + offset;
                if (p >= lo && p < end && !accept(p, (raw >> (offset * 2)) & 0xffffU)) return false;
            }
        }
        return true;
    }
    bool tail(uint64_t b) const {
        for (uint64_t p = std::max(lo, b * 4); p < end; ++p) {
            const uint64_t w = p >> 5; const unsigned shift = unsigned(p & 31U) * 2;
            uint64_t v = bits[w] >> shift;
            if (shift > 48 && w + 1 < nwords) v |= bits[w + 1] << (64U - shift);
            if (!accept(p, uint32_t(v & 0xffffU))) return false;
        }
        return true;
    }
};
__attribute__((target("avx512f,avx512bw,avx512vbmi")))
static inline bool vf_scan8_vbmi(const std::vector<uint16_t>& pats, const VfTargets& out) {
    // The four three-base masks overlap by one, two and one bases.
    constexpr unsigned offset[] = {0, 2, 3, 5};
    alignas(64) uint8_t t[4][64]{};
    unsigned id = 0;
    for (uint16_t v : pats) if ((out.present[v >> 6] >> (v & 63U)) & 1ULL) {
        const uint8_t color = uint8_t(1U << (id++ & 7U));
        for (unsigned j = 0; j < 4; ++j) t[j][(v >> (2 * offset[j])) & 63U] |= color;
    }
    const __m512i a = _mm512_load_si512(t[0]), b = _mm512_load_si512(t[1]);
    const __m512i c = _mm512_load_si512(t[2]), d = _mm512_load_si512(t[3]);
    const __m512i m4 = _mm512_set1_epi8(15), m2 = _mm512_set1_epi8(3);
    const uint8_t* g = reinterpret_cast<const uint8_t*>(out.bits);
    uint64_t p = out.lo >> 2;
    for (; p * 4 < out.end && p + 64 + 3 <= out.nwords * 8; p += 64) {
        // Nine adjacent triples at each of 64 byte-aligned origins. The
        // variable byte permute ignores the top two bits of every byte.
        __m512i v[9];
        v[0] = _mm512_loadu_si512(g + p); v[4] = _mm512_loadu_si512(g + p + 1); v[8] = _mm512_loadu_si512(g + p + 2);
        for (int j : {0, 4}) {
            v[j + 1] = _mm512_srli_epi16(v[j], 2);
            v[j + 2] = _mm512_ternarylogic_epi32(m4, _mm512_srli_epi16(v[j], 4), _mm512_slli_epi16(v[j + 4], 4), 0xCA);
            v[j + 3] = _mm512_ternarylogic_epi32(m2, _mm512_srli_epi16(v[j], 6), _mm512_slli_epi16(v[j + 4], 2), 0xCA);
        }
        __mmask64 f[4];
        for (int i = 0; i < 4; ++i) {
            const __m512i l = _mm512_and_si512(_mm512_maskz_permutexvar_epi8(UINT64_MAX, v[i], a), _mm512_maskz_permutexvar_epi8(UINT64_MAX, v[i + 2], b));
            const __m512i r = _mm512_and_si512(_mm512_maskz_permutexvar_epi8(UINT64_MAX, v[i + 3], c), _mm512_maskz_permutexvar_epi8(UINT64_MAX, v[i + 5], d));
            f[i] = _mm512_test_epi8_mask(l, r);
        }
        if ((f[0] | f[1] | f[2] | f[3]) && !out.emit(p, f[0], f[1], f[2], f[3])) return false;
    }
    return out.tail(p);
}

// Each occurrence of an eight-base target at q puts its seven pairs
// into a 16-bit circular mask at offsets q through q + 6. Rotating the
// j-th mask back j steps makes a match at offset o keep bit q - o
// throughout its seven comparisons. Four phases share just ten shuffles
// per byte lane and bank. The exact 16-bit test in emit decides each hit.
__attribute__((target("avx2")))
static inline bool vf_scan8_avx2(const std::vector<uint16_t>& pats, const VfTargets& out) {
    constexpr unsigned Banks = 2, width = 8 * Banks;
    uint32_t use[16]{};
    for (uint16_t v : pats) if ((out.present[v >> 6] >> (v & 63U)) & 1U) {
        const unsigned q = unsigned(out.head[v]);
        for (unsigned t = 0; t < 7; ++t) use[(v >> (2 * t)) & 15U] |= 1U << ((q + t) % width);
    }
    __m256i table[Banks][10];
    for (unsigned j = 0; j < 10; ++j) {
        alignas(16) uint8_t mask[Banks][16];
        for (unsigned x = 0; x < 16; ++x) {
            const auto bits = (use[x] | (use[x] << width)) >> (j % width);
            for (unsigned b = 0; b < Banks; ++b) mask[b][x] = uint8_t(bits >> (8 * b));
        }
        for (unsigned b = 0; b < Banks; ++b)
            table[b][j] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(mask[b])));
    }
    const __m256i nib = _mm256_set1_epi8(15), top = _mm256_set1_epi8(12), bot = _mm256_set1_epi8(3), none = _mm256_setzero_si256();
    const uint8_t* g = reinterpret_cast<const uint8_t*>(out.bits);
    uint64_t p = out.lo >> 2;
    for (; p * 4 < out.end && p + 32 + 3 <= out.nwords * 8; p += 32) {
        __m256i v[10];
        const __m256i a[3] = {
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + p)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + p + 1)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + p + 2))
        };
        for (int j = 0; j < 3; ++j) {
            v[4 * j] = _mm256_and_si256(a[j], nib);
            v[4 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(a[j], 2), nib);
            if (j < 2) {
                v[4 * j + 2] = _mm256_and_si256(_mm256_srli_epi16(a[j], 4), nib);
                v[4 * j + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a[j], 6), bot), _mm256_and_si256(_mm256_slli_epi16(a[j + 1], 2), top));
            }
        }
        __m256i o[4] = {none, none, none, none};
        for (unsigned b = 0; b < Banks; ++b) {
            __m256i m[10];
            for (int j = 0; j < 10; ++j) m[j] = _mm256_shuffle_epi8(table[b][j], v[j]);
            const __m256i middle = _mm256_and_si256(_mm256_and_si256(m[3],m[4]), _mm256_and_si256(m[5],m[6]));
            const __m256i l = _mm256_and_si256(m[1],m[2]), r = _mm256_and_si256(m[7],m[8]);
            o[0] = _mm256_or_si256(o[0],_mm256_and_si256(middle,_mm256_and_si256(l,m[0])));
            o[1] = _mm256_or_si256(o[1],_mm256_and_si256(middle,_mm256_and_si256(l,m[7])));
            o[2] = _mm256_or_si256(o[2],_mm256_and_si256(middle,_mm256_and_si256(r,m[2])));
            o[3] = _mm256_or_si256(o[3],_mm256_and_si256(middle,_mm256_and_si256(r,m[9])));
        }
        const __m256i any = _mm256_or_si256(_mm256_or_si256(o[0],o[1]),_mm256_or_si256(o[2],o[3]));
        if (!_mm256_testz_si256(any,any)) {
            uint32_t f[4];
            for (int j = 0; j < 4; ++j) f[j] = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(o[j],none)));
            if (!out.emit(p,f[0],f[1],f[2],f[3])) return false;
        }
    }
    return out.tail(p);
}

// Score change of linking hit i after eight hits j, the chain code's gain and penalty terms. `ok` marks legal links,
// `far` links the block rule would not fuse, `ext` near links that reach 17 read bases or step back.
struct VfLink { __m256 inc; __m256i ok, far, ext; };
__attribute__((target("avx2"), always_inline))
static inline void vf_link_avx2(
    const VfBridge& w, size_t j, int32_t qi, int32_t ri, int32_t li, const __m256& ilp0, const __m256& ilp1, VfLink& L
) {
    const __m256i zero = _mm256_setzero_si256(), c35 = _mm256_set1_epi32(35);
    const __m256i qj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.mq.data() + j));
    const __m256i rj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.mr.data() + j));
    const __m256i lj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.ml.data() + j));
    const __m256i vq = _mm256_set1_epi32(qi), vr = _mm256_set1_epi32(ri), vl = _mm256_set1_epi32(li);
    const __m256i qei = _mm256_set1_epi32(qi + li), rei = _mm256_set1_epi32(ri + li);
    const __m256i qej = _mm256_add_epi32(qj, lj), rej = _mm256_add_epi32(rj, lj);
    const __m256i gq = _mm256_sub_epi32(vq, qej), gr = _mm256_sub_epi32(vr, rej);
    L.ok = _mm256_and_si256(_mm256_and_si256(_mm256_cmpgt_epi32(vq, qj), _mm256_cmpgt_epi32(vr, rj)),
                            _mm256_and_si256(_mm256_cmpgt_epi32(qei, qej), _mm256_cmpgt_epi32(rei, rej)));
    const __m256i use = _mm256_andnot_si256(_mm256_cmpgt_epi32(gq, _mm256_set1_epi32(4000)), L.ok);
    const __m256i dd = _mm256_sub_epi32(_mm256_sub_epi32(vr, rj), _mm256_sub_epi32(vq, qj));
    __m256i ov = _mm256_max_epi32(zero, _mm256_max_epi32(_mm256_sub_epi32(zero, gq), _mm256_sub_epi32(zero, gr)));
    ov = _mm256_min_epi32(ov, _mm256_min_epi32(vl, lj));
    const __m256 gain = _mm256_sub_ps(_mm256_set1_ps(1.24f * float(li)), _mm256_mul_ps(_mm256_set1_ps(1.24f), _mm256_cvtepi32_ps(ov)));
    const __m256 gqp = _mm256_cvtepi32_ps(_mm256_max_epi32(gq, zero));
    const __m256i ad = _mm256_abs_epi32(dd);
    const __m256 adf = _mm256_cvtepi32_ps(ad);
    const __m256i small = _mm256_cmpgt_epi32(_mm256_set1_epi32(36), ad), big = _mm256_cmpgt_epi32(dd, c35);
    const __m256i intron = _mm256_and_si256(big, _mm256_and_si256(_mm256_cmpgt_epi32(gr, _mm256_set1_epi32(20)), _mm256_cmpgt_epi32(gq, _mm256_set1_epi32(-21))));
    const __m256 p1 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(0.65f), adf), _mm256_mul_ps(_mm256_set1_ps(0.04f), gqp));
    const __m256 p3 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(2.5f), adf), _mm256_mul_ps(_mm256_set1_ps(0.8f), gqp));
    // floor(log2(shift)) from the float exponent (exact below 2^24); index 0 is shift 32..63
    const __m256i lb = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(adf), 23), _mm256_set1_epi32(127 + 5));
    const __m256 il = _mm256_blendv_ps(_mm256_permutevar8x32_ps(ilp0, lb), _mm256_permutevar8x32_ps(ilp1, lb), _mm256_castsi256_ps(_mm256_cmpgt_epi32(lb, _mm256_set1_epi32(7))));
    const __m256 p2 = _mm256_add_ps(il, _mm256_mul_ps(_mm256_set1_ps(0.06f), gqp));
    __m256 pen = _mm256_blendv_ps(p3, p2, _mm256_castsi256_ps(intron));
    pen = _mm256_blendv_ps(pen, p1, _mm256_castsi256_ps(small));
    L.inc = _mm256_blendv_ps(_mm256_set1_ps(-1e9f), _mm256_sub_ps(gain, pen), _mm256_castsi256_ps(use));
    L.far = _mm256_and_si256(big, _mm256_cmpgt_epi32(gr, c35));
    L.ext = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_sub_epi32(qei, qj), _mm256_set1_epi32(16)), _mm256_cmpgt_epi32(zero, dd));
}

__attribute__((target("avx2"), always_inline))
static inline float vf_hmax(const __m256& v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    a = _mm_max_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

enum class VfVerdict { None, Unique, Unknown };

// Margin between a proof and rounding: scores are float sums below 200 bits (error < 1e-3).
constexpr float VF_BR_EPS = 0.02f;

__attribute__((target("avx2")))
static inline VfVerdict vf_bridge_solve_avx2(VfBridge& w, const double* intron_logp, float min_score) {
    const size_t n = w.mr.size(), pad = (n + 15) & ~size_t(7), nb = (n + 7) >> 3;
    w.mr.resize(pad, INT32_MAX); w.mq.resize(pad, INT32_MAX); w.ml.resize(pad, 0);
    w.A.assign(pad, -1e9f); w.N.assign(pad, -1e9f); w.V.assign(pad, -1e9f);
    w.PA.assign(nb, -1e9f); w.PV.assign(nb, -1e9f);
    alignas(32) float ilp[16];
    for (int i = 0; i < 16; ++i) ilp[i] = static_cast<float>(-intron_logp[std::min(25, i + 5)] + 2.0);
    const __m256 ilp0 = _mm256_load_ps(ilp), ilp1 = _mm256_load_ps(ilp + 8), lowest = _mm256_set1_ps(-1e9f);
    int32_t max_l = 0, q_top = 0;
    for (size_t i = 0; i < n; ++i) { max_l = std::max(max_l, w.ml[i]); q_top = std::max(q_top, w.mq[i]); }
    const int32_t near_reach = 36 + std::max(q_top, max_l); // a near link never spans more genome than this
    float s_any = -1e9f, s_valid = -1e9f;
    size_t end = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t li = w.ml[i], qi = w.mq[i], ri = w.mr[i];
        const float self = 1.24f * float(li);
        __m256 bA = lowest, bN = lowest, bV = lowest;
        if (i) for (size_t jb = (i - 1) >> 3; ; --jb) {
            VfLink L;
            vf_link_avx2(w, jb << 3, qi, ri, li, ilp0, ilp1, L);
            if (!_mm256_testz_si256(L.ok, L.ok)) {
                const __m256 Aj = _mm256_loadu_ps(w.A.data() + (jb << 3)), Nj = _mm256_loadu_ps(w.N.data() + (jb << 3)), Vj = _mm256_loadu_ps(w.V.data() + (jb << 3));
                bA = _mm256_max_ps(bA, _mm256_add_ps(Aj, L.inc));
                bN = _mm256_max_ps(bN, _mm256_add_ps(_mm256_blendv_ps(Aj, lowest, _mm256_castsi256_ps(L.far)), L.inc));
                const __m256 nv = _mm256_blendv_ps(_mm256_blendv_ps(Nj, Aj, _mm256_castsi256_ps(L.ext)), lowest, _mm256_castsi256_ps(L.far));
                bV = _mm256_max_ps(bV, _mm256_add_ps(_mm256_max_ps(Vj, nv), L.inc));
            }
            if (jb == 0) break;
            // A link adds at most `self`; stop once no earlier hit can raise any of the three states.
            if (ri - w.mr[(jb << 3) - 1] > near_reach
                && _mm256_movemask_ps(_mm256_cmp_ps(bA, _mm256_set1_ps(w.PA[jb - 1] + self), _CMP_GE_OQ))
                && _mm256_movemask_ps(_mm256_cmp_ps(bV, _mm256_set1_ps(w.PV[jb - 1] + self), _CMP_GE_OQ))) break;
        }
        const float a = std::max(self, vf_hmax(bA));
        w.A[i] = a;
        w.N[i] = std::max(-1e9f, vf_hmax(bN));
        w.V[i] = (li >= 17) ? a : std::max(-1e9f, vf_hmax(bV));
        if (a > s_any) { s_any = a; end = i; }
        if (w.V[i] > s_valid) s_valid = w.V[i];
        const size_t ib = i >> 3;
        w.PA[ib] = std::max(std::max(w.PA[ib], (ib && !(i & 7)) ? w.PA[ib - 1] : -1e9f), a);
        w.PV[ib] = std::max(std::max(w.PV[ib], (ib && !(i & 7)) ? w.PV[ib - 1] : -1e9f), w.V[i]);
    }
    if (s_any < min_score - VF_BR_EPS) return VfVerdict::None;
    const bool no_block = (s_valid < s_any - VF_BR_EPS);
    if (no_block && n <= 128) return VfVerdict::None;
    if (s_any < min_score + VF_BR_EPS) return VfVerdict::Unknown;
    // Read the best chain back. The reference looks at no more than 128 legal hits before (and, in its mirrored pass,
    // after) each hit. Its scores are therefore never above these, and equal to them when every link of this chain is
    // within that reach on both sides.
    bool unique = true;
    for (size_t i = 0; i < n; ++i) if (i != end && w.A[i] > s_any - VF_BR_EPS) { unique = false; break; }
    if (!unique && !no_block) return VfVerdict::Unknown;
    w.path.clear();
    w.cand.resize(pad);
    for (size_t i = end; ; ) {
        w.path.push_back(static_cast<int32_t>(i));
        const float self = 1.24f * float(w.ml[i]);
        for (size_t j = 0; j < i; j += 8) {
            VfLink L;
            vf_link_avx2(w, j, w.mq[i], w.mr[i], w.ml[i], ilp0, ilp1, L);
            _mm256_storeu_ps(w.cand.data() + j, _mm256_add_ps(_mm256_loadu_ps(w.A.data() + j), L.inc));
        }
        float top = self, second = -1e9f; int32_t arg = -1;
        for (size_t j = 0; j < i; ++j) {
            const float c = w.cand[j];
            if (c > top) { second = top; top = c; arg = static_cast<int32_t>(j); }
            else if (c > second) second = c;
        }
        if (second > top - VF_BR_EPS && !no_block) return VfVerdict::Unknown;
        if (arg < 0) break;
        if (n > 128) {
            const int32_t qi = w.mq[i], ri = w.mr[i], li = w.ml[i], qa = w.mq[size_t(arg)], ra = w.mr[size_t(arg)], la = w.ml[size_t(arg)];
            int before = 0, after = 0;
            for (size_t k = size_t(arg) + 1; k < i; ++k)       // legal hits before i that are nearer than `arg`
                before += (w.mq[k] < qi && w.mr[k] < ri && w.mq[k] + w.ml[k] < qi + li && w.mr[k] + w.ml[k] < ri + li);
            for (size_t k = size_t(arg) + 1; k < n; ++k) {     // legal hits after `arg` that end no later than i does
                if (w.mr[k] >= ri + li) break;
                after += (k != i && w.mq[k] > qa && w.mr[k] > ra && w.mq[k] + w.ml[k] > qa + la && w.mr[k] + w.ml[k] > ra + la && w.mr[k] + w.ml[k] <= ri + li);
            }
            if (before >= 127 || after >= 127) return VfVerdict::Unknown;
        }
        i = static_cast<size_t>(arg);
    }
    if (no_block) return VfVerdict::None;
    std::reverse(w.path.begin(), w.path.end());
    return VfVerdict::Unique;
}
#endif

// Merge hits along each diagonal exactly as the chain code does (gap of at most 2 read bases). Hits arrive in
// (genome, read) order, so merged hits are created in that order too.
static inline void vf_merge_hits(VfBridge& w) {
    constexpr uint32_t H = 1024;
    w.slot.assign(H, -1); w.prev.clear();
    w.mr.clear(); w.mq.clear(); w.ml.clear();
    const size_t n = w.hr.size();
    for (size_t i = 0; i < n; ++i) {
        const int32_t r = int32_t(w.hr[i]), q = int32_t(w.hq[i]);
        const uint32_t h = (uint32_t(r - q) * 2654435761U) >> 22;
        int32_t k = w.slot[h];
        while (k >= 0) {
            if (w.mr[size_t(k)] - w.mq[size_t(k)] == r - q) break;
            k = w.prev[size_t(k)];
        }
        if (k >= 0 && q <= w.mq[size_t(k)] + w.ml[size_t(k)] + 2) {
            w.ml[size_t(k)] = std::max(w.mq[size_t(k)] + w.ml[size_t(k)], q + 8) - w.mq[size_t(k)];
            continue;
        }
        w.prev.push_back(static_cast<int16_t>(w.slot[h]));
        w.slot[h] = static_cast<int16_t>(w.mr.size());
        w.mr.push_back(r); w.mq.push_back(q); w.ml.push_back(8);
    }
}

// ---- Chain DP, four predecessors at a time ------------------------------------------------------------------------
// Same recurrence, same operation order and same tie rule (nearest predecessor wins) as chain_dp_comp_avx2, which stays
// in the source as the reference the kernel tests compare with.
#if VERNIER_HAS_X86_SIMD
__attribute__((target("avx2")))
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline void vf_chain_dp_avx2(
    size_t cs, size_t ce, uint64_t cur_c_lo, uint64_t max_intron,
    const uint64_t* r_a, const uint32_t* q_a, const uint32_t* l_a,
    const double* w_arr, const double* self_arr, const double* intron_logp,
    double* dp, int32_t* parent
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr size_t max_look = 128ULL;
    thread_local std::vector<double> pmax_v;
    if (pmax_v.size() < ce + 4) pmax_v.resize(ce + 4);
    double* pmax_dp = pmax_v.data();
    double cur_pmax = -1e18;
    alignas(32) double ilp[28];
    for (int i = 0; i < 26; ++i) ilp[i] = -intron_logp[i] + 2.0;
    const __m256d half = _mm256_set1_pd(0.5), dzero = _mm256_setzero_pd();
    for (size_t i = cs; i < ce; ++i) {
        const uint64_t r_i = r_a[i];
        const uint32_t q_i = q_a[i], len_i = l_a[i];
        const double w_i = w_arr[i], max_gain = self_arr[i];
        const uint64_t min_r = (r_i > max_intron && r_i - max_intron > cur_c_lo) ? (r_i - max_intron) : cur_c_lo;
        double best = max_gain, thresh = 0.0;
        int32_t best_p = -1;
        size_t look = 0;
        int64_t j = int64_t(i) - 1;
        auto scalar_one = [&](int64_t jj) -> int { // 0 = keep going, 1 = stop
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            if (pmax_dp[jj] <= thresh) return 1;
            const uint64_t r_j = r_a[jj];
            if (r_j < min_r) return 1;
            const uint32_t q_j = q_a[jj], len_j_u = l_a[jj];
            if (q_j >= q_i || r_j >= r_i || q_j + len_j_u >= q_i + len_i || r_j + len_j_u >= r_i + len_i) return 0;
            ++look;
            const double dpj = dp[jj];
            if (dpj <= thresh) return 0;
            const int64_t dq = int64_t(q_i - q_j), dr = int64_t(r_i - r_j), len_j = int64_t(len_j_u);
            const int64_t gap_q = dq - len_j;
            if (gap_q > 4000) return 0;
            const int64_t gap_r = dr - len_j, dd = dr - dq;
            if (dq <= 0 || dr <= 0) return 0;
            const int64_t ov = std::max<int64_t>(0, std::max(-gap_q, -gap_r));
            const int64_t ov_c = std::min<int64_t>(ov, std::min<int64_t>(int64_t(len_i), len_j));
            const double gain = double(len_i) * w_i - double(ov_c) * 0.5 * (w_i + w_arr[jj]);
            double pen;
            if (dd >= -35 && dd <= 35) pen = 0.65 * double(std::abs(dd)) + (gap_q > 0 ? 0.04 * double(gap_q) : 0.0);
            else if (dd > 35 && gap_r > 20 && gap_q >= -20) {
                const int lb = std::min(25, 63 - __builtin_clzll(static_cast<uint64_t>(dd)));
                pen = (-intron_logp[lb] + 2.0) + (gap_q > 0 ? 0.06 * double(gap_q) : 0.0);
            } else pen = 2.5 * double(std::abs(dd)) + (gap_q > 0 ? 0.8 * double(gap_q) : 0.0);
            const double cand = dpj + gain - pen;
            if (cand > best) { best = cand; thresh = best - max_gain; best_p = static_cast<int32_t>(jj); }
            return 0;
        };
        bool stop = false;
        if (i - cs >= 8) {
            const __m128i vqi = _mm_set1_epi32(int(q_i)), vli = _mm_set1_epi32(int(len_i)), vqei = _mm_set1_epi32(int(q_i + len_i));
            const __m256i vri = _mm256_set1_epi64x(static_cast<long long>(r_i));
            const __m256d vwi = _mm256_set1_pd(w_i), vself = _mm256_set1_pd(double(len_i) * w_i);
            const __m256i pick = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
            while (j - 3 >= int64_t(cs)) {
                if (pmax_dp[j] <= thresh) { stop = true; break; }
                const int64_t b = j - 3;
                if (r_a[b] < min_r) break; // the window edge falls in this block: finish one by one
                const __m128i qj = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_a + b));
                const __m128i lj = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l_a + b));
                const __m256i drl = _mm256_sub_epi64(vri, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_a + b)));
                const __m128i dr = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(drl, pick)); // 0 <= r_i - r_j <= max_intron < 2^31
                const __m128i dq = _mm_sub_epi32(vqi, qj);
                const __m128i one = _mm_setzero_si128();
                const __m128i qej = _mm_add_epi32(qj, lj);
                const __m128i gr = _mm_sub_epi32(dr, lj), gq = _mm_sub_epi32(dq, lj);
                // q_j < q_i, r_j < r_i, q_j + l_j < q_i + l_i, r_j + l_j < r_i + l_i
                const __m128i ok = _mm_and_si128(_mm_and_si128(_mm_cmpgt_epi32(dq, one), _mm_cmpgt_epi32(dr, one)),
                                                 _mm_and_si128(_mm_cmpgt_epi32(vqei, qej), _mm_cmpgt_epi32(_mm_add_epi32(gr, vli), one)));
                const int okm = _mm_movemask_ps(_mm_castsi128_ps(ok));
                if (!okm) { j -= 4; continue; }
                const int nc = __builtin_popcount(unsigned(okm));
                if (look + size_t(nc) >= max_look) break; // the look-back limit ends in this block: finish one by one
                look += size_t(nc);
                const __m256d dpj = _mm256_loadu_pd(dp + b);
                const __m128i dd = _mm_sub_epi32(dr, dq), ad = _mm_abs_epi32(dd);
                const __m128i ov = _mm_min_epi32(_mm_max_epi32(one, _mm_max_epi32(_mm_sub_epi32(one, gq), _mm_sub_epi32(one, gr))), _mm_min_epi32(vli, lj));
                const __m256d gain = _mm256_sub_pd(vself, _mm256_mul_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(ov), half), _mm256_add_pd(vwi, _mm256_loadu_pd(w_arr + b))));
                const __m256d adf = _mm256_cvtepi32_pd(ad), gqp = _mm256_cvtepi32_pd(gq);
                const __m256d gpos = _mm256_cmp_pd(gqp, dzero, _CMP_GT_OQ);
                const __m128i small = _mm_cmpgt_epi32(_mm_set1_epi32(36), ad);
                const __m128i intron = _mm_and_si128(_mm_cmpgt_epi32(dd, _mm_set1_epi32(35)), _mm_and_si128(_mm_cmpgt_epi32(gr, _mm_set1_epi32(20)), _mm_cmpgt_epi32(gq, _mm_set1_epi32(-21))));
                const __m256d p1 = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(0.65), adf), _mm256_and_pd(gpos, _mm256_mul_pd(_mm256_set1_pd(0.04), gqp)));
                const __m256d p3 = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(2.5), adf), _mm256_and_pd(gpos, _mm256_mul_pd(_mm256_set1_pd(0.8), gqp)));
                __m256d pen = _mm256_blendv_pd(p3, p1, _mm256_castsi256_pd(_mm256_cvtepi32_epi64(small)));
                if (!_mm_testz_si128(intron, ok)) {
                    // floor(log2(dd)) from the double exponent (dd < 2^31 is exact)
                    const __m256i ex = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_castpd_si256(adf), 52), _mm256_set1_epi64x(1023));
                    const __m128i lb = _mm_min_epi32(_mm_max_epi32(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(ex, pick)), one), _mm_set1_epi32(25));
                    const __m256d il = _mm256_setr_pd(ilp[_mm_extract_epi32(lb, 0)], ilp[_mm_extract_epi32(lb, 1)], ilp[_mm_extract_epi32(lb, 2)], ilp[_mm_extract_epi32(lb, 3)]);
                    const __m256d p2 = _mm256_add_pd(il, _mm256_and_pd(gpos, _mm256_mul_pd(_mm256_set1_pd(0.06), gqp)));
                    pen = _mm256_blendv_pd(pen, p2, _mm256_castsi256_pd(_mm256_cvtepi32_epi64(intron)));
                }
                const __m256d cand = _mm256_sub_pd(_mm256_add_pd(dpj, gain), pen);
                const __m128i use = _mm_andnot_si128(_mm_cmpgt_epi32(gq, _mm_set1_epi32(4000)), ok);
                const __m256d hit = _mm256_and_pd(_mm256_cmp_pd(cand, _mm256_set1_pd(best), _CMP_GT_OQ), _mm256_castsi256_pd(_mm256_cvtepi32_epi64(use)));
                int hm = _mm256_movemask_pd(hit);
                if (hm) {
                    alignas(32) double c4[4];
                    _mm256_store_pd(c4, cand);
                    for (int k = 3; k >= 0; --k) {
                        if (((hm >> k) & 1) && c4[k] > best) { best = c4[k]; best_p = static_cast<int32_t>(b + k); }
                    }
                    thresh = best - max_gain;
                }
                j -= 4;
            }
        }
        if (!stop) for (; j >= int64_t(cs) && look < max_look; --j) if (scalar_one(j)) break;
        dp[i] = best; parent[i] = best_p;
        if (best > cur_pmax) cur_pmax = best;
        pmax_dp[i] = cur_pmax;
    }
}
#endif

// ---- (D) Repeat anchors that cannot reach the chain list ----------------------------------------------------------
// The chain code keeps chains that score at least 0.8 x the best single anchor. Chains live inside clusters of anchors
// whose consecutive genome starts are at most max_intron apart, and score at most (read bases covered) x (top weight).
// Genome bins are wider than max_intron, so each cluster lies inside one run of consecutive non-empty bins. A run whose
// anchors together hold too few bases to reach the bar cannot contribute and is dropped before any sorting.
struct VfBins {
    std::vector<uint32_t> sum;
    std::vector<uint64_t> occ, keep;
    int shift = 19;
    void init(uint64_t genome_len, uint64_t max_intron) {
        shift = 0; while ((1ULL << shift) <= max_intron) ++shift;
        const size_t nb = size_t(genome_len >> shift) + 2;
        if (sum.size() != nb) { sum.assign(nb, 0U); occ.assign((nb + 63) >> 6, 0ULL); keep.assign((nb + 63) >> 6, 0ULL); }
    }
    inline void add(uint64_t r, uint32_t bases) {
        const uint32_t b = uint32_t(r >> shift);
        sum[b] += bases; occ[b >> 6] |= 1ULL << (b & 63U);
    }
    inline bool kept(uint64_t r) const { const uint32_t b = uint32_t(r >> shift); return (keep[b >> 6] >> (b & 63U)) & 1ULL; }
    // Mark runs whose base count reaches `need`; clears the counters for the next read.
    void finish(uint32_t need) {
        const size_t nw = occ.size();
        std::memset(keep.data(), 0, nw * 8);
        size_t run_start = 0; uint64_t run_sum = 0; size_t last = size_t(-2);
        auto close = [&](size_t end_incl) {
            if (last == size_t(-2)) return;
            if (run_sum >= need) for (size_t b = run_start; b <= end_incl; ++b) keep[b >> 6] |= 1ULL << (b & 63U);
        };
        for (size_t k = 0; k < nw; ++k) {
            uint64_t v = occ[k];
            if (!v) continue;
            occ[k] = 0;
            while (v) {
                const size_t b = (k << 6) + size_t(__builtin_ctzll(v));
                v &= v - 1ULL;
                if (last == size_t(-2) || b != last + 1) { close(last); run_start = b; run_sum = 0; }
                run_sum += sum[b]; sum[b] = 0; last = b;
            }
        }
        close(last);
    }
};

// ---- (F) End extension, exact ---------------------------------------------------------------------------------------
#if VERNIER_HAS_X86_SIMD
// The reference DP of banded_end_extend walked along anti-diagonals, where all three states vectorise. Every cell is
// computed with the same double operations, so values are identical; the best cell is still the first one in row order,
// and rows are still abandoned once a complete row lies 25 bits below the best.
// qf / rf: codes outward from the anchor; non-ACGT read bases must be >= 0xF0, non-ACGT genome bases 4.
__attribute__((target("avx2")))
static inline void vf_end_dp_avx2(
    const uint8_t* qf, int ql, const uint8_t* rf, int rl, const ScoringModel& sm, int& best_i, int& best_j, double& best_sc
) {
    constexpr int B = 14, OFF = 4, N = 80;
    constexpr double NEG = -1e15;
    alignas(32) double M[3][N], I[3][N], D[3][N], rmax[N], rarg[N];
    for (int z = 0; z < N; ++z) { M[0][z] = I[0][z] = D[0][z] = M[1][z] = I[1][z] = D[1][z] = M[2][z] = I[2][z] = D[2][z] = NEG; rmax[z] = NEG; rarg[z] = 0.0; }
    alignas(32) uint8_t rr[112];
    std::memset(rr, 4, sizeof rr);
    for (int j = 0; j < rl; ++j) rr[16 + j] = rf[rl - 1 - j]; // rf[j - 1] == rr[16 + rl - j]
    const double go = sm.gap_open, ge = sm.gap_ext;
    const __m256d vgo = _mm256_set1_pd(go), vge = _mm256_set1_pd(ge), vm = _mm256_set1_pd(sm.match), vx = _mm256_set1_pd(sm.mismatch);
    const __m256d low = _mm256_set1_pd(-4e15), step = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    M[0][OFF] = 0.0;
    best_i = 0; best_j = 0; best_sc = 0.0;
    int row = 1;
    const int r0 = std::min(rl, B), q0 = std::min(ql, B);
    for (int t = 1; t <= ql + rl; ++t) {
        double *Mc = M[t % 3], *Ic = I[t % 3], *Dc = D[t % 3];
        const double *M1 = M[(t + 2) % 3], *I1 = I[(t + 2) % 3], *D1 = D[(t + 2) % 3];
        const double *M2 = M[(t + 1) % 3], *I2 = I[(t + 1) % 3], *D2 = D[(t + 1) % 3];
        const int lo = std::max(std::max(1, t - rl), (t - B + 1) >> 1), hi = std::min(std::min(ql, t - 1), (t + B) >> 1);
        for (int i = lo; i <= hi; i += 4) {
            const __m256d ii = _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(M1 + OFF + i - 1), vgo), _mm256_add_pd(_mm256_loadu_pd(I1 + OFF + i - 1), vge));
            const __m256d dd = _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(M1 + OFF + i), vgo), _mm256_add_pd(_mm256_loadu_pd(D1 + OFF + i), vge));
            int32_t qw, rw;
            std::memcpy(&qw, qf + i - 1, 4);
            std::memcpy(&rw, rr + 16 + rl - t + i, 4);
            const __m256i eq = _mm256_cvtepi8_epi64(_mm_cmpeq_epi8(_mm_cvtsi32_si128(qw), _mm_cvtsi32_si128(rw)));
            const __m256d s = _mm256_blendv_pd(vx, vm, _mm256_castsi256_pd(eq));
            const __m256d mm = _mm256_add_pd(_mm256_max_pd(_mm256_loadu_pd(M2 + OFF + i - 1), _mm256_max_pd(_mm256_loadu_pd(I2 + OFF + i - 1), _mm256_loadu_pd(D2 + OFF + i - 1))), s);
            _mm256_storeu_pd(Ic + OFF + i, ii); _mm256_storeu_pd(Dc + OFF + i, dd); _mm256_storeu_pd(Mc + OFF + i, mm);
            const __m256d iv = _mm256_add_pd(_mm256_set1_pd(double(i)), step);
            __m256d h = _mm256_max_pd(mm, _mm256_max_pd(ii, dd));
            h = _mm256_blendv_pd(h, low, _mm256_cmp_pd(iv, _mm256_set1_pd(double(hi)), _CMP_GT_OQ));
            const __m256d pr = _mm256_loadu_pd(rmax + i);
            const __m256d gt = _mm256_cmp_pd(h, pr, _CMP_GT_OQ);
            _mm256_storeu_pd(rmax + i, _mm256_blendv_pd(pr, h, gt));
            _mm256_storeu_pd(rarg + i, _mm256_blendv_pd(_mm256_loadu_pd(rarg + i), _mm256_sub_pd(_mm256_set1_pd(double(t)), iv), gt));
        }
        const int a = OFF + lo - 1, b = OFF + std::max(hi, lo - 1) + 1;
        Mc[a] = Ic[a] = Dc[a] = NEG;
        Mc[b] = Ic[b] = Dc[b] = NEG;
        if (t <= r0) { Mc[OFF] = Ic[OFF] = NEG; Dc[OFF] = go + double(t - 1) * ge; }
        else if (lo == 1) { Mc[OFF] = Ic[OFF] = Dc[OFF] = NEG; }
        if (t <= q0) { Mc[OFF + t] = Dc[OFF + t] = NEG; Ic[OFF + t] = go + double(t - 1) * ge; }
        while (row <= ql && row + std::min(rl, row + B) <= t) {
            if (row - B <= rl) {
                if (rmax[row] > best_sc) { best_sc = rmax[row]; best_i = row; best_j = int(rarg[row]); }
                if (rmax[row] < best_sc - 25.0) return;
            } else return;
            ++row;
        }
    }
}
#endif

// ---- (G) How good can a locus be? ---------------------------------------------------------------------------------
// Match bits of the read on one genome diagonal (read base 0 at genome position r0), up to 256 bases.
constexpr uint32_t VF_LOCUS_MAX = 256;
static inline void vf_diag_bits(const PackedRead& q, uint32_t L, const PackedGenome& g, uint64_t r0, uint64_t m[4]) {
    for (uint32_t i = 0, w = 0; i < L; i += 64, ++w) {
        uint64_t a = vf_compress(vf_eq32(q, i, g.get_word32_lsb(r0 + i), std::min(32U, L - i)));
        if (L - i > 32U) a |= vf_compress(vf_eq32(q, i + 32U, g.get_word32_lsb(r0 + i + 32U), std::min(32U, L - i - 32U))) << 32;
        m[w] = a;
    }
}
// First base >= b whose match bit equals `v`, or L.
static inline uint32_t vf_next(const uint64_t m[4], uint32_t b, uint32_t L, bool v) {
    while (b < L) {
        const uint64_t w = (v ? m[b >> 6] : ~m[b >> 6]) >> (b & 63U);
        if (w) return std::min(L, b + static_cast<uint32_t>(__builtin_ctzll(w)));
        b = (b | 63U) + 1U;
    }
    return L;
}
// Best score of a stretch of the diagonal whose match bits are m; every read base outside it costs `clip`.
static inline double vf_diag_walk(const uint64_t m[4], uint32_t L, double match, double mism, double clip) {
    double cur = -1e18, best = -1e18;
    uint32_t b = 0;
    while (b < L) {
        const uint32_t s = vf_next(m, b, L, true);
        if (s >= L) break;
        const uint32_t e = vf_next(m, s, L, false);
        cur = std::max(cur - mism * double(s - b), -clip * double(s)) + match * double(e - s);
        best = std::max(best, cur - clip * double(L - e));
        b = e;
    }
    return best;
}

// ---- (E) Null-gate code lengths -----------------------------------------------------------------------------------
// The reference walks the aligned bases twice (given and reverse-complement order). The period term is a function of
// per-residue base counts only and is the same for both; the background and Markov terms are summed in both orders
// because their floating-point sums are order dependent.
struct VfMdlTables {
    double log2_i[4096], log2_h[4096], lg_i[4096], lg_h[4096];
    VfMdlTables() {
        log2_i[0] = 0.0;
        for (size_t i = 1; i < 4096; ++i) log2_i[i] = std::log2(double(i));
        for (size_t i = 0; i < 4096; ++i) log2_h[i] = std::log2(double(i) + 0.5);
        for (size_t i = 0; i < 4096; ++i) lg_i[i] = std::lgamma(double(i) + 1.0);
        for (size_t i = 0; i < 4096; ++i) lg_h[i] = std::lgamma(double(i) + 0.5);
    }
};
static inline const VfMdlTables& vf_mdl_tables() { static const VfMdlTables t; return t; }

static inline void vf_markov_lengths(const uint8_t* s, uint32_t n, const double nb[4], const VfMdlTables& T, double out[4]) {
    uint16_t c1[4][4], t1[4], c2[16][4], t2[16], c3[64][4], t3[64];
    std::memset(c1, 0, sizeof c1); std::memset(t1, 0, sizeof t1); std::memset(c2, 0, sizeof c2);
    std::memset(t2, 0, sizeof t2); std::memset(c3, 0, sizeof c3); std::memset(t3, 0, sizeof t3);
    double L0 = 0.0, L1 = 0.0, L2 = 0.0, L3 = 0.0;
    uint32_t x1 = 0, x2 = 0, x3 = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t b = s[i];
        L0 += nb[b];
        if (i >= 1) { L1 += T.log2_i[t1[x1] + 2U] - T.log2_h[c1[x1][b]]; c1[x1][b]++; t1[x1]++; } else L1 += 2.0;
        if (i >= 2) { L2 += T.log2_i[t2[x2] + 2U] - T.log2_h[c2[x2][b]]; c2[x2][b]++; t2[x2]++; } else L2 += 2.0;
        if (i >= 3) { L3 += T.log2_i[t3[x3] + 2U] - T.log2_h[c3[x3][b]]; c3[x3][b]++; t3[x3]++; } else L3 += 2.0;
        x1 = b; x2 = ((x2 << 2) | b) & 15U; x3 = ((x3 << 2) | b) & 63U;
    }
    out[0] = L0; out[1] = L1; out[2] = L2; out[3] = L3;
}

// Sum over residue classes of the commonest base, for every period 1..12. n <= 255.
static inline void vf_period_modes(const uint8_t* s, uint32_t n, uint32_t msum[13]) {
    alignas(16) uint8_t cnt[13][4][16];
#if VERNIER_HAS_X86_SIMD
    const __m128i b1 = _mm_set1_epi8(1), b2 = _mm_set1_epi8(2), b3 = _mm_set1_epi8(3), b0 = _mm_setzero_si128();
    for (int p = 7; p <= 12; ++p) {
        __m128i a0 = b0, a1 = b0, a2 = b0, a3 = b0;
        for (uint32_t i = 0; i < n; i += uint32_t(p)) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            a0 = _mm_sub_epi8(a0, _mm_cmpeq_epi8(v, b0)); a1 = _mm_sub_epi8(a1, _mm_cmpeq_epi8(v, b1));
            a2 = _mm_sub_epi8(a2, _mm_cmpeq_epi8(v, b2)); a3 = _mm_sub_epi8(a3, _mm_cmpeq_epi8(v, b3));
        }
        _mm_store_si128(reinterpret_cast<__m128i*>(cnt[p][0]), a0); _mm_store_si128(reinterpret_cast<__m128i*>(cnt[p][1]), a1);
        _mm_store_si128(reinterpret_cast<__m128i*>(cnt[p][2]), a2); _mm_store_si128(reinterpret_cast<__m128i*>(cnt[p][3]), a3);
    }
#else
    for (int p = 7; p <= 12; ++p) {
        std::memset(cnt[p], 0, sizeof cnt[p]);
        uint32_t r = 0;
        for (uint32_t i = 0; i < n; ++i) { cnt[p][s[i]][r]++; if (++r == uint32_t(p)) r = 0; }
    }
#endif
    // A class modulo p is the union of its classes modulo 2p.
    for (int p : {6, 5, 4, 3, 2, 1}) {
        const int P = 2 * p;
        for (int b = 0; b < 4; ++b) for (int r = 0; r < p; ++r) cnt[p][b][r] = uint8_t(cnt[P][b][r] + cnt[P][b][r + p]);
    }
    for (int p = 1; p <= 12; ++p) {
        uint32_t t = 0;
        for (int r = 0; r < p; ++r) t += std::max(std::max(cnt[p][0][r], cnt[p][1][r]), std::max(cnt[p][2][r], cnt[p][3][r]));
        msum[p] = t;
    }
}

// True when the adjustment is proven to be at least -slack. The mixture is never shorter than its shortest member, and a
// member's length depends only on counts, so single-precision sums over running counts are enough (margin 0.05 bits).
// Counts of k-mers give both directions at once: a context is a k-mer that has a successor (all but the last one), or,
// read backwards, a predecessor (all but the first one).
static inline bool vf_mdl_above(
    const std::string& seq, bool is_rc, uint32_t lead_clip, uint32_t trail_clip, const double bg_freq[4], double slack_max, double score_room, size_t& n_out
) {
    const size_t L = seq.size();
    if (L == 0 || L > 1000 || !(score_room > 0.0)) return false;
    size_t qs = is_rc ? size_t(trail_clip) : size_t(lead_clip);
    const size_t te = is_rc ? size_t(lead_clip) : size_t(trail_clip);
    size_t qe = (L > te) ? (L - te) : 0;
    if (qe <= qs) { qs = 0; qe = L; }
    if (qe - qs > 255) return false;
    struct Tab { float a[260], h[260]; Tab() { for (int i = 0; i < 260; ++i) { a[i] = float(std::log2(double(i) + 2.0)); h[i] = float(std::log2(double(i) + 0.5)); } } };
    static const Tab tab;
    uint8_t s[255 + 32];
    uint8_t c1[4] = {0, 0, 0, 0}, c2[16], c3[64], c4[256];
    std::memset(c2, 0, sizeof c2); std::memset(c3, 0, sizeof c3); std::memset(c4, 0, sizeof c4);
    float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f;
    uint32_t n = 0, x = 0;
    for (size_t i = qs; i < qe; ++i) {
        const uint8_t b = base2bit(seq[i]);
        if (b >= 4) continue;
        s[n++] = b;
        x = (x << 2) | b;
        a1 += tab.a[c1[b]++];
        if (n >= 2) { const uint8_t k = c2[x & 15U]++; a2 += tab.a[k]; h2 += tab.h[k]; }
        if (n >= 3) { const uint8_t k = c3[x & 63U]++; a3 += tab.a[k]; h3 += tab.h[k]; }
        if (n >= 4) h4 += tab.h[c4[x & 255U]++];
    }
    if (n < 8) return false;
    const double slack = std::min(slack_max, std::min(0.25 * double(n), score_room));
    const double q_match = std::clamp(bg_freq[0]*bg_freq[0] + bg_freq[1]*bg_freq[1] + bg_freq[2]*bg_freq[2] + bg_freq[3]*bg_freq[3], 0.20, 0.60);
    const double need = double(n) * -std::log2(q_match) - slack + 0.05;
    double l0 = 0.0, l0r = 0.0;
    for (int b = 0; b < 4; ++b) { l0 -= double(c1[b]) * std::log2(std::max(1e-6, bg_freq[b])); l0r -= double(c1[b]) * std::log2(std::max(1e-6, bg_freq[3 - b])); }
    if (l0 < need || l0r < need) return false;
    const uint32_t f1 = s[0], f2 = (f1 << 2) | s[1], f3 = (f2 << 2) | s[2];
    // contexts: drop the last k-mer (forward) or the first one (backward); keep the shorter of the two lengths
    if (2.0 + a1 - std::max(tab.a[c1[x & 3U] - 1], tab.a[c1[f1] - 1]) - h2 < need) return false;
    if (4.0 + a2 - std::max(tab.a[c2[x & 15U] - 1], tab.a[c2[f2] - 1]) - h3 < need) return false;
    if (6.0 + a3 - std::max(tab.a[c3[x & 63U] - 1], tab.a[c3[f3] - 1]) - h4 < need) return false;
    std::memset(s + n, 0xFF, 32);
    const VfMdlTables& T = vf_mdl_tables();
    constexpr double INV_LN2 = 1.4426950408889634, LOG_PI = 1.1447298858494002, LOG2_3 = 1.5849625007211560;
    uint32_t msum[13];
    vf_period_modes(s, n, msum);
    const double lg_n1 = T.lg_i[n];
    for (int p = 1; p <= 12; ++p) {
        const size_t err = size_t(n) - msum[p];
        if (2.0 * double(p) + (lg_n1 - T.lg_h[err] - T.lg_h[msum[p]] + LOG_PI) * INV_LN2 + double(err) * LOG2_3 < need) return false;
    }
    n_out = n;
    return true;
}

// Same value as mdl_null_adjustment_bits_ref for 0 < aligned ACGT bases <= 255; returns false otherwise.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline bool vf_mdl_adjustment(
    const std::string& seq, bool is_rc, uint32_t lead_clip, uint32_t trail_clip, const double bg_freq[4], size_t& n_out, double& adj_out
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const size_t L = seq.size();
    if (L == 0 || L > 1000) return false;
    size_t qs = is_rc ? size_t(trail_clip) : size_t(lead_clip);
    const size_t te = is_rc ? size_t(lead_clip) : size_t(trail_clip);
    size_t qe = (L > te) ? (L - te) : 0;
    if (qe <= qs) { qs = 0; qe = L; }
    if (qe - qs > 255) return false;
    uint8_t s[255 + 32], rc[255 + 32];
    uint32_t n = 0;
    for (size_t i = qs; i < qe; ++i) { const uint8_t b = base2bit(seq[i]); if (b < 4) s[n++] = b; }
    if (n == 0) return false;
    std::memset(s + n, 0xFF, 32);
    for (uint32_t i = 0; i < n; ++i) rc[i] = uint8_t(3U - s[n - 1U - i]);
    const VfMdlTables& T = vf_mdl_tables();
    double nb[4];
    for (int b = 0; b < 4; ++b) nb[b] = -std::log2(std::max(1e-6, bg_freq[b]));
    const double q_match = std::clamp(bg_freq[0]*bg_freq[0] + bg_freq[1]*bg_freq[1] + bg_freq[2]*bg_freq[2] + bg_freq[3]*bg_freq[3], 0.20, 0.60);
    const double bits_per_match = -std::log2(q_match);
    double f[4], r[4];
    vf_markov_lengths(s, n, nb, T, f);
    vf_markov_lengths(rc, n, nb, T, r);
    constexpr double INV_LN2 = 1.4426950408889634, LOG_PI = 1.1447298858494002, LOG2_3 = 1.5849625007211560;
    constexpr double LOG2_12 = 3.5849625007211560, LOG2_5 = 2.3219280948873622;
    uint32_t msum[13];
    vf_period_modes(s, n, msum);
    const double lg_n1 = T.lg_i[n];
    double lp_vals[12], lp_min = 1e300;
    for (int p = 1; p <= 12; ++p) {
        const size_t err = size_t(n) - msum[p];
        const double lp = 2.0 * double(p) + (lg_n1 - T.lg_h[err] - T.lg_h[msum[p]] + LOG_PI) * INV_LN2 + double(err) * LOG2_3;
        lp_vals[p - 1] = lp;
        if (lp < lp_min) lp_min = lp;
    }
    double p_sum = 0.0;
    for (int i = 0; i < 12; ++i) p_sum += std::exp2(std::max(-100.0, lp_min - lp_vals[i]));
    const double Lper = LOG2_12 + lp_min - std::log2(std::max(1e-300, p_sum));
    auto one = [&](const double k[4]) -> double {
        const double comps[5] = {k[0], k[1], k[2], k[3], Lper};
        double lmin = comps[0];
        for (int i = 1; i < 5; ++i) if (comps[i] < lmin) lmin = comps[i];
        double m_sum = 0.0;
        for (int i = 0; i < 5; ++i) m_sum += std::exp2(std::max(-100.0, lmin - comps[i]));
        const double L_mix = LOG2_5 + lmin - std::log2(std::max(1e-300, m_sum));
        return std::min(0.0, L_mix - double(n) * bits_per_match);
    };
    const double a1 = one(f), a2 = one(r);
    const double hi = std::max(a1, a2), lo = std::min(a1, a2);
    const double mix = lo + 1.0 - std::log2(1.0 + std::exp2(lo - hi));
    n_out = n;
    adj_out = std::min(0.0, mix);
    return true;
}

} // namespace vernier
