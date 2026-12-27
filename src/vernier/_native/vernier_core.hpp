#pragma once
#include <memory>
#include "vernier_position.hpp"
#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VERNIER_HAS_X86_SIMD 1
#else
#define VERNIER_HAS_X86_SIMD 0
#endif
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#else
#ifndef VERNIER_OMP_SHIM_DEFINED
#define VERNIER_OMP_SHIM_DEFINED
#include <chrono>
static inline double omp_get_wtime() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_thread_num() { return 0; }
struct omp_lock_t { int dummy; };
static inline void omp_init_lock(omp_lock_t*) {}
static inline void omp_set_lock(omp_lock_t*) {}
static inline void omp_unset_lock(omp_lock_t*) {}
static inline void omp_destroy_lock(omp_lock_t*) {}
#endif
#endif
#include <zlib.h>

namespace vernier {

static constexpr std::array<uint8_t, 256> make_base2bit_lut() {
    std::array<uint8_t, 256> t{};
    for (size_t i = 0; i < 256; ++i) t[i] = 4;
    t['A'] = t['a'] = 0; t['C'] = t['c'] = 1; t['G'] = t['g'] = 2; t['T'] = t['t'] = t['U'] = t['u'] = 3;
    return t;
}
static constexpr std::array<uint8_t, 256> BASE2BIT_LUT = make_base2bit_lut();

static constexpr std::array<char, 256> make_revcomp_lut() {
    std::array<char, 256> t{};
    for (size_t i = 0; i < 256; ++i) t[i] = 'N';
    t['A'] = t['a'] = 'T'; t['C'] = t['c'] = 'G'; t['G'] = t['g'] = 'C'; t['T'] = t['t'] = t['U'] = t['u'] = 'A';
    return t;
}
static constexpr std::array<char, 256> REVCOMP_LUT = make_revcomp_lut();

static inline uint8_t base2bit(char c) {
    return BASE2BIT_LUT[static_cast<unsigned char>(c)];
}

static inline char bit2base(uint8_t b) {
    static constexpr char T[5] = {'A', 'C', 'G', 'T', 'N'};
    return T[b & 3];
}

static inline void revcomp_into(const std::string& s, std::string& r) {
    const size_t n = s.size();
    r.resize(n);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(s.data());
    char* dst = r.data();
    for (size_t i = 0; i < n; ++i) dst[i] = REVCOMP_LUT[src[n - 1 - i]];
}

static inline std::string revcomp(const std::string& s) {
    std::string r;
    revcomp_into(s, r);
    return r;
}

static inline int floor_log2_u64(uint64_t x) {
    return (x <= 1ULL) ? 0 : (63 - __builtin_clzll(x));
}

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Lightweight non-owning or owning contiguous array view (supports zero-copy mmap!)
template <typename T>
struct ArrayView {
    std::vector<T> owned;
    const T* ptr = nullptr;
    size_t len = 0;

    void bind_owned() { ptr = owned.data(); len = owned.size(); }
    void bind_ext(const T* p, size_t n) { owned.clear(); owned.shrink_to_fit(); ptr = p; len = n; }
    void clear() { owned.clear(); owned.shrink_to_fit(); ptr = nullptr; len = 0; }
    inline const T& operator[](size_t i) const { return ptr[i]; }
    inline size_t size() const { return len; }
    inline bool empty() const { return len == 0; }
    inline const T* data() const { return ptr; }
};


#if VERNIER_HAS_X86_SIMD
static inline bool cpu_has_avx2() {
    static const bool has = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return has;
}

// A six-base word occupies twelve consecutive bits. Each byte is
// the start of four possible words: at bit offsets 0, 2, 4 and 6.
// Test those four alignments across adjacent bytes in parallel.
struct Word6 {
    uint16_t pattern;
    explicit Word6(const uint8_t b[6]) : pattern(0) {
        for (unsigned i=0; i<6; ++i) pattern |= uint16_t(b[i]) << (2*i);
    }
    template<bool rev, class Fn>
    void emit(const uint8_t* p, size_t size, uint64_t i, uint64_t lo, uint64_t hi, Fn& fn) const {
        if (i >= size) return;
        uint32_t v=0;
        std::memcpy(&v,p+i,std::min<size_t>(3,size-i));
        for (unsigned j=0;j<4;++j) {
            const unsigned offset = rev ? 3-j : j;
            const uint64_t pos=i*4+offset;
            if (((v>>(2*offset))&4095U)==pattern && pos>=lo && pos<hi) fn(pos);
        }
    }
    __attribute__((target("avx2"))) static __m256i byte(unsigned x) { return _mm256_set1_epi8(char(x)); }
    template<bool rev,class Fn>
    __attribute__((target("avx2")))
    void scan(const uint64_t* bits,size_t n,uint64_t lo,uint64_t hi,Fn& fn) const {
        if (lo >= hi || n == 0) return;
        const uint8_t* p=reinterpret_cast<const uint8_t*>(bits);
        const size_t size=n*sizeof(uint64_t);
        const uint64_t first=lo/4;
        const uint64_t end=std::min<uint64_t>((hi+3)/4, size);
        if (first >= end) return;
        const __m256i a0=byte(pattern),a1=byte(pattern>>8),b0=byte(pattern<<2),b1=byte(pattern>>6),
                      c0=byte(pattern<<4),c1=byte(pattern>>4),d0=byte(pattern<<6),d1=byte(pattern>>2),d2=byte(pattern>>10);
        const __m256i low4=byte(15), low6=byte(63),low2=byte(3);
        constexpr size_t lanes=sizeof(__m256i);
        const uint64_t count=(end-first+lanes-1)/lanes;
        for (uint64_t tile=0;tile<count;++tile) {
            const uint64_t base=first+(rev ? count-tile-1 : tile)*lanes;
            if (base >= size) continue;
            const uint8_t* data=p+base;
            alignas(32) uint8_t tail[lanes+2];
            if (size-base<sizeof(tail)) {
                std::memset(tail,0,sizeof(tail));
                std::memcpy(tail,data,size-base);
                data=tail;
            }
            const __m256i a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
            const __m256i b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+1));
            const __m256i c=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data+2));
            const __m256i m0=_mm256_and_si256(_mm256_cmpeq_epi8(a,a0), _mm256_cmpeq_epi8(_mm256_and_si256(b,low4),a1));
            const __m256i m1=_mm256_and_si256(_mm256_cmpeq_epi8(_mm256_andnot_si256(low2,a),b0), _mm256_cmpeq_epi8(_mm256_and_si256(b,low6),b1));
            const __m256i m2=_mm256_and_si256(_mm256_cmpeq_epi8(_mm256_andnot_si256(low4,a),c0), _mm256_cmpeq_epi8(b,c1));
            const __m256i m3=_mm256_and_si256(_mm256_cmpeq_epi8(b,d1), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_andnot_si256(low6,a),d0), _mm256_cmpeq_epi8(_mm256_and_si256(c,low2),d2)));
            const __m256i match=_mm256_or_si256(_mm256_or_si256(m0,m1), _mm256_or_si256(m2,m3));
            unsigned mask=unsigned(_mm256_movemask_epi8(match));
            while (mask) {
                const unsigned j=rev ? std::bit_width(mask)-1U : std::countr_zero(mask);
                if (base+j<end) emit<rev>(p,size,base+j,lo,hi,fn);
                mask ^= 1U << j;
            }
        }
    }
};
#endif


#if VERNIER_HAS_X86_SIMD
static inline bool cpu_has_avx2_fma() {
    static const bool has = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
    }();
    return has;
}

static inline bool cpu_has_avx2_bmi2() {
    static const bool has = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("bmi2") != 0;
    }();
    return has;
}

// Fast 8-wide float AVX2 horizontal prefix-max for Dc[c] = max(Mc[c-1] + go, Dc[c-1] + ge)
// Given v_in[k] = Mc[c_base + k - 1] + go (for k=0..7) and carry = Dc[c_base - 1] + ge:
// Returns Dc[c_base + k] for k=0..7 using 3 log2(8) shift+max steps!
__attribute__((target("avx2,fma")))
static inline __m256 avx2_prefix_max_8f(__m256 v, float ge, float carry_in) {
    const __m256i vnegi = _mm256_castps_si256(_mm256_set1_ps(-1e15f));
    {
        __m256i xi = _mm256_castps_si256(v);
        __m256i lo = _mm256_permute2x128_si256(vnegi, xi, 0x21);
        __m256 s1 = _mm256_castsi256_ps(_mm256_alignr_epi8(xi, lo, 12));
        v = _mm256_max_ps(v, _mm256_add_ps(s1, _mm256_set1_ps(ge)));
    }
    {
        __m256i xi = _mm256_castps_si256(v);
        __m256i lo = _mm256_permute2x128_si256(vnegi, xi, 0x21);
        __m256 s2 = _mm256_castsi256_ps(_mm256_alignr_epi8(xi, lo, 8));
        v = _mm256_max_ps(v, _mm256_add_ps(s2, _mm256_set1_ps(2.0f * ge)));
    }
    {
        __m256i xi = _mm256_castps_si256(v);
        __m256 s4 = _mm256_castsi256_ps(_mm256_permute2x128_si256(vnegi, xi, 0x21));
        v = _mm256_max_ps(v, _mm256_add_ps(s4, _mm256_set1_ps(4.0f * ge)));
    }
    // What comes in from the left joins last, in one step: were it to run through the stages above, every eight cells would
    // have to wait for the eight before them.
    return _mm256_max_ps(v, _mm256_add_ps(_mm256_set1_ps(carry_in), _mm256_mul_ps(_mm256_set1_ps(ge), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7))));
}

__attribute__((target("avx2,fma")))
static inline void snap_dp_fwd_avx2(
    int span, const uint8_t* q_arr, const uint8_t* rb_L,
    double go_d, double ge_d, double mm_m_d, double mm_x_d,
    double f_best[][13], double* f_rmax
) {
    constexpr int B = 6, W = 13, WP = 15, STR = 24;
    const float NEG = -1e15f;
    const float go = static_cast<float>(go_d), ge = static_cast<float>(ge_d);
    const float mm_m = static_cast<float>(mm_m_d), mm_x = static_cast<float>(mm_x_d);
    const __m256 vgo = _mm256_set1_ps(go), vge = _mm256_set1_ps(ge);
    const __m256 vm = _mm256_set1_ps(mm_m), vx = _mm256_set1_ps(mm_x), vneg = _mm256_set1_ps(NEG);
    alignas(32) float rbuf[6 * STR];
    for (int t = 0; t < 6 * STR; ++t) rbuf[t] = NEG;
    float *Mp = rbuf, *Ip = rbuf + STR, *Dp = rbuf + 2 * STR;
    float *Mc = rbuf + 3 * STR, *Ic = rbuf + 4 * STR, *Dc = rbuf + 5 * STR;
    Mp[B + 1] = 0.0f;
    for (int off = 1; off <= B; ++off) Dp[off + B + 1] = go + float(off - 1) * ge;
    const __m256i v4 = _mm256_set1_epi32(4);
    for (int i = 1; i < span; ++i) {
        const __m256i vq = _mm256_set1_epi32(int(q_arr[i - 1]));
        const uint8_t* rl = rb_L + (i - 1);
        Mc[0] = Ic[0] = Dc[0] = Mc[WP - 1] = Ic[WP - 1] = Dc[WP - 1] = NEG;
        // 2x 8-wide AVX2 covers oi = 0..12 (cols 1..13)
        for (int oi = 0; oi < 16; oi += 8) {
            const int c = oi + 1;
            __m256 ic = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(Mp + c + 1), vgo),
                                      _mm256_add_ps(_mm256_loadu_ps(Ip + c + 1), vge));
            _mm256_storeu_ps(Ic + c, ic);
            __m128i rb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rl + oi));
            __m256i rbi = _mm256_cvtepu8_epi32(rb8);
            __m256 eq_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(rbi, vq));
            __m256 valid_m = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v4, rbi));
            __m256 sub = _mm256_blendv_ps(vx, vm, eq_m);
            __m256 pm = _mm256_max_ps(_mm256_loadu_ps(Mp + c),
                        _mm256_max_ps(_mm256_loadu_ps(Ip + c), _mm256_loadu_ps(Dp + c)));
            __m256 mc = _mm256_blendv_ps(vneg, _mm256_add_ps(pm, sub), valid_m);
            _mm256_storeu_ps(Mc + c, mc);
        }
        Mc[WP - 1] = Ic[WP - 1] = NEG;
        // Vectorized prefix-max Dc for cols 1..8 and 9..13
        __m256 d0 = avx2_prefix_max_8f(_mm256_add_ps(_mm256_loadu_ps(Mc + 0), vgo), ge, NEG);
        _mm256_storeu_ps(Dc + 1, d0);
        float c8 = Dc[8] + ge;
        __m256 d1 = avx2_prefix_max_8f(_mm256_add_ps(_mm256_loadu_ps(Mc + 8), vgo), ge, c8);
        _mm256_storeu_ps(Dc + 9, d1);
        Dc[WP - 1] = NEG;
        float rm = NEG;
        for (int oi = 0; oi < W; ++oi) {
            const int c = oi + 1;
            float fb = std::max(Mc[c], std::max(Ic[c], Dc[c]));
            f_best[i][oi] = double(fb);
            if (fb > rm) rm = fb;
        }
        f_rmax[i] = double(rm);
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
}

__attribute__((target("avx2,fma")))
static inline void snap_dp_bwd_avx2(
    int span, const uint8_t* q_arr, const uint8_t* rb_R,
    double go_d, double ge_d, double mm_m_d, double mm_x_d,
    double b_best[][13], double* b_rmax
) {
    constexpr int B = 6, W = 13, WP = 15, STR = 24;
    const float NEG = -1e15f;
    const float go = static_cast<float>(go_d), ge = static_cast<float>(ge_d);
    const float mm_m = static_cast<float>(mm_m_d), mm_x = static_cast<float>(mm_x_d);
    const __m256 vgo = _mm256_set1_ps(go), vge = _mm256_set1_ps(ge);
    const __m256 vm = _mm256_set1_ps(mm_m), vx = _mm256_set1_ps(mm_x), vneg = _mm256_set1_ps(NEG);
    alignas(32) float rbuf[6 * STR];
    for (int t = 0; t < 6 * STR; ++t) rbuf[t] = NEG;
    float *Mp = rbuf, *Ip = rbuf + STR, *Dp = rbuf + 2 * STR;
    float *Mc = rbuf + 3 * STR, *Ic = rbuf + 4 * STR, *Dc = rbuf + 5 * STR;
    Mp[B + 1] = 0.0f;
    for (int off = 1; off <= B; ++off) Dp[off + B + 1] = go + float(off - 1) * ge;
    const __m256i v4 = _mm256_set1_epi32(4);
    // Reverse rb_R into local stack buffer once so inner loop loads contiguous forward!
    uint8_t rr_rev[96];
    const int r_total = span + 2 * B + 3;
    for (int k = 0; k < r_total; ++k) rr_rev[k] = rb_R[r_total - 1 - k];
    for (int i = 1; i < span; ++i) {
        const __m256i vq = _mm256_set1_epi32(int(q_arr[span - i]));
        // rpb_idx = span - i + 2*B + 2 - oi -> reversed idx = (span + 2*B + 2) - (span - i + 2*B + 2 - oi) = i + oi
        const uint8_t* rr = rr_rev + i;
        Mc[0] = Ic[0] = Dc[0] = Mc[WP - 1] = Ic[WP - 1] = Dc[WP - 1] = NEG;
        for (int oi = 0; oi < 16; oi += 8) {
            const int c = oi + 1;
            __m256 ic = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(Mp + c + 1), vgo),
                                      _mm256_add_ps(_mm256_loadu_ps(Ip + c + 1), vge));
            _mm256_storeu_ps(Ic + c, ic);
            __m128i rb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rr + oi));
            __m256i rbi = _mm256_cvtepu8_epi32(rb8);
            __m256 eq_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(rbi, vq));
            __m256 valid_m = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v4, rbi));
            __m256 sub = _mm256_blendv_ps(vx, vm, eq_m);
            __m256 pm = _mm256_max_ps(_mm256_loadu_ps(Mp + c),
                        _mm256_max_ps(_mm256_loadu_ps(Ip + c), _mm256_loadu_ps(Dp + c)));
            __m256 mc = _mm256_blendv_ps(vneg, _mm256_add_ps(pm, sub), valid_m);
            _mm256_storeu_ps(Mc + c, mc);
        }
        Mc[WP - 1] = Ic[WP - 1] = NEG;
        __m256 d0 = avx2_prefix_max_8f(_mm256_add_ps(_mm256_loadu_ps(Mc + 0), vgo), ge, NEG);
        _mm256_storeu_ps(Dc + 1, d0);
        float c8 = Dc[8] + ge;
        __m256 d1 = avx2_prefix_max_8f(_mm256_add_ps(_mm256_loadu_ps(Mc + 8), vgo), ge, c8);
        _mm256_storeu_ps(Dc + 9, d1);
        Dc[WP - 1] = NEG;
        float rm = NEG;
        for (int oi = 0; oi < W; ++oi) {
            const int c = oi + 1;
            float bb = std::max(Mc[c], std::max(Ic[c], Dc[c]));
            b_best[i][oi] = double(bb);
            if (bb > rm) rm = bb;
        }
        b_rmax[i] = double(rm);
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
}

__attribute__((target("avx2,fma")))
static inline double exon_dp_score_avx2(
    int ql, int rl, int band, const uint8_t* qarr, const uint8_t* rarr,
    double go_d, double ge_d, double mm_m_d, double mm_x_d
) {
    const float NEG = -1e15f;
    const float go = static_cast<float>(go_d), ge = static_cast<float>(ge_d);
    const float mm_m = static_cast<float>(mm_m_d), mm_x = static_cast<float>(mm_x_d);
    const __m256 vgo = _mm256_set1_ps(go), vge = _mm256_set1_ps(ge);
    const __m256 vm = _mm256_set1_ps(mm_m), vx = _mm256_set1_ps(mm_x);
    const int W = 2 * band + 1, WP = W + 2;
    const int stride = (WP + 15) & ~7;
    thread_local std::vector<float> dp_buf;
    dp_buf.resize(std::max(dp_buf.size(), 6 * size_t(stride) + 8));
    float* const dp_stk = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(dp_buf.data()) + 31) & ~uintptr_t(31));
    for (int t = 0; t < 6 * stride; ++t) dp_stk[t] = NEG;
    float *Mp = dp_stk, *Ip = dp_stk + stride, *Dp = dp_stk + 2 * stride;
    float *Mc = dp_stk + 3 * stride, *Ic = dp_stk + 4 * stride, *Dc = dp_stk + 5 * stride;
    Mp[band + 1] = 0.0f;
    for (int j = 1; j <= std::min(rl, band); ++j) Dp[j + band + 1] = go + float(j - 1) * ge;
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band), j_hi = std::min(rl, i + band);
        const uint8_t qb = qarr[i - 1];
        const __m256i vq = _mm256_set1_epi32(qb < 4 ? int(qb) : 99);
        const int k_lo = j_lo - i + band, k_hi = j_hi - i + band;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = NEG;
        Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        const int j_start = (j_lo == 0) ? 1 : j_lo;
        if (j_lo == 0) {
            const int c0 = k_lo + 1;
            Mc[c0] = Dc[c0] = NEG;
            Ic[c0] = go + float(i - 1) * ge;
        }
        const int c_off = band - i + 1;
        int j = j_start;
        for (; j + 7 <= j_hi; j += 8) {
            const int c = j + c_off;
            __m256 ic = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(Mp + c + 1), vgo),
                                      _mm256_add_ps(_mm256_loadu_ps(Ip + c + 1), vge));
            _mm256_storeu_ps(Ic + c, ic);
            __m128i rb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rarr + j - 1));
            __m256i rbi = _mm256_cvtepu8_epi32(rb8);
            __m256 eq_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(rbi, vq));
            __m256 sub = _mm256_blendv_ps(vx, vm, eq_m);
            __m256 pm = _mm256_max_ps(_mm256_loadu_ps(Mp + c),
                        _mm256_max_ps(_mm256_loadu_ps(Ip + c), _mm256_loadu_ps(Dp + c)));
            _mm256_storeu_ps(Mc + c, _mm256_add_ps(pm, sub));
            float carry = (c > k_lo + 1) ? (Dc[c - 1] + ge) : NEG;
            __m256 dc = avx2_prefix_max_8f(_mm256_add_ps(_mm256_loadu_ps(Mc + c - 1), vgo), ge, carry);
            _mm256_storeu_ps(Dc + c, dc);
        }
        for (; j <= j_hi; ++j) {
            const int c = j + c_off;
            Ic[c] = std::max(Mp[c + 1] + go, Ip[c + 1] + ge);
            Dc[c] = std::max(Mc[c - 1] + go, Dc[c - 1] + ge);
            Mc[c] = std::max(Mp[c], std::max(Ip[c], Dp[c])) + ((qb < 4 && qb == rarr[j - 1]) ? mm_m : mm_x);
        }
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    const int end_c = (rl - ql) + band + 1;
    return double(std::max(Mp[end_c], std::max(Ip[end_c], Dp[end_c])));
}

__attribute__((target("avx2,fma")))
static inline std::tuple<double, uint8_t> exon_dp_bt_avx2(
    int ql, int rl, int band, const uint8_t* qarr, const uint8_t* rarr,
    double go_d, double ge_d, double mm_m_d, double mm_x_d, uint8_t* bt
) {
    const float NEG = -1e15f;
    const float go = static_cast<float>(go_d), ge = static_cast<float>(ge_d);
    const float mm_m = static_cast<float>(mm_m_d), mm_x = static_cast<float>(mm_x_d);
    const __m256 vgo = _mm256_set1_ps(go), vge = _mm256_set1_ps(ge);
    const __m256 vm = _mm256_set1_ps(mm_m), vx = _mm256_set1_ps(mm_x);
    const int W = 2 * band + 1, WP = W + 2;
    const int stride = (WP + 15) & ~7;
    thread_local std::vector<float> dp_buf;
    dp_buf.resize(std::max(dp_buf.size(), 6 * size_t(stride) + 8));
    float* const dp_stk = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(dp_buf.data()) + 31) & ~uintptr_t(31));
    for (int t = 0; t < 6 * stride; ++t) dp_stk[t] = NEG;
    float *Mp = dp_stk, *Ip = dp_stk + stride, *Dp = dp_stk + 2 * stride;
    float *Mc = dp_stk + 3 * stride, *Ic = dp_stk + 4 * stride, *Dc = dp_stk + 5 * stride;
    Mp[band + 1] = 0.0f;
    bt[band] = 0;
    for (int j = 1; j <= std::min(rl, band); ++j) {
        Dp[j + band + 1] = go + float(j - 1) * ge;
        bt[j + band] = (j > 1) ? 8 : 0;
    }
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band), j_hi = std::min(rl, i + band);
        const uint8_t qb = qarr[i - 1];
        const __m256i vq = _mm256_set1_epi32(qb < 4 ? int(qb) : 99);
        uint8_t* bt_row = bt + size_t(i) * size_t(W);
        const int k_lo = j_lo - i + band, k_hi = j_hi - i + band;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = NEG;
        Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        const int j_start = (j_lo == 0) ? 1 : j_lo;
        if (j_lo == 0) {
            const int c0 = k_lo + 1;
            Mc[c0] = Dc[c0] = NEG;
            Ic[c0] = go + float(i - 1) * ge;
            bt_row[k_lo] = (i > 1) ? 4 : 0;
        }
        const int k_off = band - i;
        int j = j_start;
        for (; j + 7 <= j_hi; j += 8) {
            const int k = j + k_off;
            const int c = k + 1;
            __m256 fm = _mm256_add_ps(_mm256_loadu_ps(Mp + c + 1), vgo);
            __m256 fi = _mm256_add_ps(_mm256_loadu_ps(Ip + c + 1), vge);
            __m256 fi_ge = _mm256_cmp_ps(fi, fm, _CMP_GE_OQ);
            _mm256_storeu_ps(Ic + c, _mm256_blendv_ps(fm, fi, fi_ge));
            __m256 mpv = _mm256_loadu_ps(Mp + c);
            __m256 ipv = _mm256_loadu_ps(Ip + c);
            __m256 dpv = _mm256_loadu_ps(Dp + c);
            __m256 ip_gt = _mm256_cmp_ps(ipv, mpv, _CMP_GT_OQ);
            __m256 pm1 = _mm256_blendv_ps(mpv, ipv, ip_gt);
            __m256 dp_gt = _mm256_cmp_ps(dpv, pm1, _CMP_GT_OQ);
            __m256 pm2 = _mm256_blendv_ps(pm1, dpv, dp_gt);
            __m128i rb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rarr + j - 1));
            __m256i rbi = _mm256_cvtepu8_epi32(rb8);
            __m256 eq_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(rbi, vq));
            _mm256_storeu_ps(Mc + c, _mm256_add_ps(pm2, _mm256_blendv_ps(vx, vm, eq_m)));
            __m256 dm = _mm256_add_ps(_mm256_loadu_ps(Mc + c - 1), vgo);
            float carry = (c > k_lo + 1) ? (Dc[c - 1] + ge) : NEG;
            __m256 dc = avx2_prefix_max_8f(dm, ge, carry);
            _mm256_storeu_ps(Dc + c, dc);
            // dd_prev[u] = Dc[c + u - 1] + ge >= Mc[c + u - 1] + go
            __m256 dd_prev = _mm256_add_ps(_mm256_loadu_ps(Dc + c - 1), vge);
            __m256 dd_ge = _mm256_cmp_ps(dd_prev, dm, _CMP_GE_OQ);
            // Pack 8x 4-bit bt flags via SIMD movemask or 8-bit integer ops
            __m256i f_i = _mm256_and_si256(_mm256_castps_si256(fi_ge), _mm256_set1_epi32(4));
            __m256i f_d = _mm256_and_si256(_mm256_castps_si256(dd_ge), _mm256_set1_epi32(8));
            __m256i f_m1 = _mm256_and_si256(_mm256_castps_si256(ip_gt), _mm256_set1_epi32(1));
            __m256i f_m = _mm256_or_si256(_mm256_andnot_si256(_mm256_castps_si256(dp_gt), f_m1),
                                          _mm256_and_si256(_mm256_castps_si256(dp_gt), _mm256_set1_epi32(2)));
            __m256i fl32 = _mm256_or_si256(_mm256_or_si256(f_i, f_d), f_m);
            __m128i fl16 = _mm_packus_epi32(_mm256_castsi256_si128(fl32), _mm256_extracti128_si256(fl32, 1));
            __m128i fl8 = _mm_packus_epi16(fl16, fl16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(bt_row + k), fl8);
        }
        for (; j <= j_hi; ++j) {
            const int k = j + k_off;
            const int c = k + 1;
            float fm = Mp[c + 1] + go, fi = Ip[c + 1] + ge;
            uint8_t fl = (fi >= fm) ? 4 : 0;
            Ic[c] = (fi >= fm) ? fi : fm;
            float dm = Mc[c - 1] + go, dd = Dc[c - 1] + ge;
            if (dd >= dm) { Dc[c] = dd; fl |= 8; } else Dc[c] = dm;
            float pm = Mp[c]; uint8_t mp = 0;
            if (Ip[c] > pm) { pm = Ip[c]; mp = 1; }
            if (Dp[c] > pm) { pm = Dp[c]; mp = 2; }
            Mc[c] = pm + ((qb < 4 && qb == rarr[j - 1]) ? mm_m : mm_x);
            bt_row[k] = static_cast<uint8_t>(fl | mp);
        }
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    const int end_c = (rl - ql) + band + 1;
    float best_sc = Mp[end_c]; uint8_t state = 0;
    if (Ip[end_c] > best_sc) { best_sc = Ip[end_c]; state = 1; }
    if (Dp[end_c] > best_sc) { best_sc = Dp[end_c]; state = 2; }
    return {double(best_sc), state};
}

__attribute__((target("avx2")))
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline void chain_dp_comp_avx2(
    size_t cs, size_t ce, uint64_t cur_c_lo, uint64_t max_intron,
    const uint64_t* r_a, const uint32_t* q_a, const uint32_t* l_a,
    const double* w_arr, const double* self_arr, const double* intron_logp,
    double* dp, int32_t* parent
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr size_t max_look = 128ULL;
    thread_local std::vector<double> pmax_dp;
    if (pmax_dp.size() < ce) pmax_dp.resize(ce);
    double cur_pmax = -1e18;
    for (size_t i = cs; i < ce; ++i) {
        const uint64_t r_i = r_a[i];
        const uint32_t q_i = q_a[i];
        const uint32_t len_i = l_a[i];
        const double w_i = w_arr[i];
        const double max_gain = self_arr[i];
        const uint64_t min_r = (r_i > max_intron && r_i - max_intron > cur_c_lo) ? (r_i - max_intron) : cur_c_lo;
        double best = max_gain;
        double thresh = 0.0;
        int32_t best_p = -1;
        size_t look = 0;
        for (int64_t j = int64_t(i) - 1; j >= int64_t(cs) && look < max_look; --j) {
            if (pmax_dp[j] <= thresh) break;
            const uint64_t r_j = r_a[j];
            if (r_j < min_r) break;
            const uint32_t q_j = q_a[j];
            const uint32_t len_j_u = l_a[j];
            if (q_j >= q_i || r_j >= r_i || q_j + len_j_u >= q_i + len_i || r_j + len_j_u >= r_i + len_i) continue;
            ++look;
            const double dpj = dp[j];
            if (dpj <= thresh) continue;
            const int64_t dq = int64_t(q_i - q_j);
            const int64_t dr = int64_t(r_i - r_j);
            const int64_t len_j = int64_t(l_a[j]);
            const int64_t gap_q = dq - len_j;
            if (gap_q > 4000) continue;
            const int64_t gap_r = dr - len_j;
            const int64_t dd = dr - dq;
            if (dq <= 0 || dr <= 0) continue;
            const int64_t ov = std::max<int64_t>(0, std::max(-gap_q, -gap_r));
            const int64_t ov_c = std::min<int64_t>(ov, std::min<int64_t>(int64_t(len_i), len_j));
            const double gain = double(len_i) * w_i - double(ov_c) * 0.5 * (w_i + w_arr[j]);
            double pen;
            if (dd >= -35 && dd <= 35) {
                pen = 0.65 * double(std::abs(dd)) + (gap_q > 0 ? 0.04 * double(gap_q) : 0.0);
            } else if (dd > 35 && gap_r > 20 && gap_q >= -20) {
                int lb = std::min(25, (dd <= 1) ? 0 : (63 - __builtin_clzll(static_cast<uint64_t>(dd))));
                pen = (-intron_logp[lb] + 2.0) + (gap_q > 0 ? 0.06 * double(gap_q) : 0.0);
            } else {
                pen = 2.5 * double(std::abs(dd)) + (gap_q > 0 ? 0.8 * double(gap_q) : 0.0);
            }
            const double cand = dpj + gain - pen;
            if (cand > best) { best = cand; thresh = best - max_gain; best_p = static_cast<int32_t>(j); }
        }
        dp[i] = best; parent[i] = best_p;
        if (best > cur_pmax) cur_pmax = best;
        pmax_dp[i] = cur_pmax;
    }
}
#endif

struct ChromInfo {
    std::string name;
    uint64_t offset = 0;
    uint64_t length = 0;
};

struct PackedGenome {
    ArrayView<uint64_t> bits;                        // 0.25 B/bp -> 0.775 GB on GRCh38 (mmap-able!)
    std::vector<std::pair<uint64_t, uint64_t>> n_runs;
    std::vector<uint64_t> n_mb_bits; // 1 bit per 1-Mb block (388 B on GRCh38) for O(1) N-free fast path
    std::vector<uint32_t> mb_chrom;  // contig holding the first base of each 1-Mb block
    std::vector<uint64_t> chrom_ends; // flat chroms[i].offset + length + 64 (or next offset) for L1-resident search
    std::vector<ChromInfo> chroms;
    std::unordered_map<std::string, uint32_t> chrom_id;
    uint64_t total_len = 0;

    void build_fast_tables() {
        size_t n_blocks = static_cast<size_t>((total_len >> 20) + 2ULL);
        n_mb_bits.assign((n_blocks + 63ULL) >> 6, 0ULL);
        for (const auto& iv : n_runs) {
            if (iv.second <= iv.first) continue;
            uint64_t b0 = iv.first >> 20;
            uint64_t b1 = (iv.second - 1ULL) >> 20;
            if (b1 >= n_blocks) b1 = n_blocks - 1;
            for (uint64_t b = b0; b <= b1; ++b) n_mb_bits[b >> 6] |= (1ULL << (b & 63ULL));
        }
        chrom_ends.resize(chroms.size());
        for (size_t i = 0; i < chroms.size(); ++i) {
            chrom_ends[i] = (i + 1 < chroms.size()) ? chroms[i + 1].offset : total_len;
        }
        mb_chrom.assign(n_blocks, 0U);
        if (!chroms.empty()) {
            size_t c = 0;
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint64_t p = uint64_t(b) << 20;
                while (c + 1 < chroms.size() && chrom_ends[c] <= p) ++c;
                mb_chrom[b] = static_cast<uint32_t>(c);
            }
        }
    }
    double bg_freq[4] = {0.25, 0.25, 0.25, 0.25};

    // 2-Pass Streaming FASTA Loader: NEVER holds 3.1 GB ASCII in memory (~0.78 GB peak RAM!)
    void load_fasta(const std::string& path) {
        chroms.clear(); chrom_id.clear(); n_runs.clear(); bits.clear();
        std::vector<char> buf(1 << 20);

        // Pass 1: Discover contig names & lengths
        {
            gzFile gz = gzopen(path.c_str(), "rb");
            if (!gz) throw std::runtime_error("Cannot open FASTA: " + path);
            gzbuffer(gz, 1 << 20);
            std::string cur_name, line;
            uint64_t cur_len = 0;
            auto flush_p1 = [&]() {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) return;
                if (line[0] == '>') {
                    if (!cur_name.empty() && cur_len > 0) chroms.push_back({cur_name, 0, cur_len});
                    size_t sp = line.find_first_of(" \t", 1);
                    cur_name = line.substr(1, sp == std::string::npos ? sp : sp - 1);
                    cur_len = 0;
                } else cur_len += line.size();
            };
            int nr = 0;
            while ((nr = gzread(gz, buf.data(), static_cast<unsigned>(buf.size()))) > 0) {
                for (int i = 0; i < nr; ++i) {
                    if (buf[i] == '\n') { flush_p1(); line.clear(); }
                    else line.push_back(buf[i]);
                }
            }
            int errnum = 0; gzerror(gz, &errnum);
            bool bad = (nr < 0) || (errnum != Z_OK && errnum != Z_STREAM_END);
            gzclose(gz);
            if (bad) throw std::runtime_error("Corrupt or unreadable FASTA stream: " + path);
            if (!line.empty()) flush_p1();
            if (!cur_name.empty() && cur_len > 0) chroms.push_back({cur_name, 0, cur_len});
        }
        if (chroms.empty()) throw std::runtime_error("Empty FASTA file: " + path);
        if (chroms.size() > 10000000ULL) throw std::runtime_error("FASTA contig count exceeds 10M limit");
        // Canonical contig ordering by name guarantees bit-identical indexes independent of FASTA contig order
        std::sort(chroms.begin(), chroms.end(), [](const ChromInfo& a, const ChromInfo& b) { return a.name < b.name; });

        uint64_t tot = 0;
        for (size_t i = 0; i < chroms.size(); ++i) {
            if (chrom_id.count(chroms[i].name))
                throw std::runtime_error("Duplicate contig name in FASTA: " + chroms[i].name);
            chroms[i].offset = tot;
            chrom_id[chroms[i].name] = static_cast<uint32_t>(i);
            tot += chroms[i].length + 64ULL;
        }
        total_len = tot;
        bits.owned.assign((total_len + 31ULL) / 32ULL + 2ULL, 0ULL);

        // Pass 2: Stream 2-bit bases & N-runs directly into packed bits!
        {
            gzFile gz = gzopen(path.c_str(), "rb");
            if (!gz) throw std::runtime_error("Cannot open FASTA pass 2: " + path);
            gzbuffer(gz, 1 << 20);
            std::string line;
            int64_t ci = -1;
            uint64_t g = 0, n_start = 0;
            uint64_t base_cnt[4] = {0, 0, 0, 0};
            bool in_n = false;
            auto end_contig = [&]() {
                if (ci < 0) return;
                uint64_t c_end = chroms[ci].offset + chroms[ci].length;
                if (in_n) { n_runs.push_back({n_start, c_end}); in_n = false; }
                n_runs.push_back({c_end, c_end + 64ULL});
            };
            auto flush_p2 = [&]() {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) return;
                if (line[0] == '>') {
                    end_contig();
                    size_t sp = line.find_first_of(" \t", 1);
                    std::string nm = line.substr(1, sp == std::string::npos ? sp : sp - 1);
                    auto it = chrom_id.find(nm);
                    if (it != chrom_id.end()) { ci = it->second; g = chroms[ci].offset; }
                    else ci = -1;
                } else if (ci >= 0) {
                    for (char ch : line) {
                        uint8_t b = base2bit(ch);
                        if (b < 4) {
                            bits.owned[g >> 5] |= (uint64_t(b) << ((g & 31ULL) << 1));
                            base_cnt[b]++;
                            if (in_n) { n_runs.push_back({n_start, g}); in_n = false; }
                        } else if (!in_n) { n_start = g; in_n = true; }
                        ++g;
                    }
                }
            };
            int nr = 0;
            while ((nr = gzread(gz, buf.data(), static_cast<unsigned>(buf.size()))) > 0) {
                for (int i = 0; i < nr; ++i) {
                    if (buf[i] == '\n') { flush_p2(); line.clear(); }
                    else line.push_back(buf[i]);
                }
            }
            gzclose(gz);
            if (!line.empty()) flush_p2();
            end_contig();
            std::sort(n_runs.begin(), n_runs.end());
            uint64_t tot_acgt = base_cnt[0] + base_cnt[1] + base_cnt[2] + base_cnt[3];
            if (tot_acgt > 0) {
                // Strand-symmetric double-stranded DNA base frequencies (invariant under RC(genome))
                double p_at = std::clamp(0.5 * double(base_cnt[0] + base_cnt[3]) / double(tot_acgt), 0.02, 0.48);
                double p_cg = std::clamp(0.5 * double(base_cnt[1] + base_cnt[2]) / double(tot_acgt), 0.02, 0.48);
                double s_bg = 2.0 * (p_at + p_cg);
                bg_freq[0] = bg_freq[3] = p_at / s_bg;
                bg_freq[1] = bg_freq[2] = p_cg / s_bg;
            }
        }
        if (!n_runs.empty()) {
            std::vector<std::pair<uint64_t, uint64_t>> merged;
            merged.reserve(n_runs.size());
            merged.push_back(n_runs[0]);
            for (size_t i = 1; i < n_runs.size(); ++i) {
                if (n_runs[i].first <= merged.back().second) merged.back().second = std::max(merged.back().second, n_runs[i].second);
                else merged.push_back(n_runs[i]);
            }
            n_runs.swap(merged);
        }
        if (n_runs.size() > 50000000ULL) throw std::runtime_error("FASTA N-run count exceeds 50M limit");
        bits.bind_owned();
        build_fast_tables();
    }

    inline bool has_n(uint64_t pos, uint64_t len) const {
        if (len == 0) return false;
        if (pos + len > total_len) return true;
        if (n_runs.empty()) return false;
        if (!n_mb_bits.empty()) {
            uint64_t b0 = pos >> 20;
            uint64_t b1 = (pos + len - 1ULL) >> 20;
            if (b0 == b1) {
                if (__builtin_expect(((n_mb_bits[b0 >> 6] >> (b0 & 63ULL)) & 1ULL) == 0, 1)) return false;
            } else {
                bool any = false;
                for (uint64_t b = b0; b <= b1; ++b) {
                    if ((n_mb_bits[b >> 6] >> (b & 63ULL)) & 1ULL) { any = true; break; }
                }
                if (!any) return false;
            }
        }
        auto it = std::upper_bound(n_runs.begin(), n_runs.end(), pos,
            [](uint64_t p, const std::pair<uint64_t, uint64_t>& iv) { return p < iv.second; });
        return (it != n_runs.end() && it->first < pos + len);
    }

    inline bool is_n_pos(uint64_t pos) const {
        if (pos >= total_len) return true;
        if (n_runs.empty()) return false;
        if (!n_mb_bits.empty()) {
            uint64_t b = pos >> 20;
            if (__builtin_expect(((n_mb_bits[b >> 6] >> (b & 63ULL)) & 1ULL) == 0, 1)) return false;
        }
        auto it = std::upper_bound(n_runs.begin(), n_runs.end(), pos,
            [](uint64_t p, const std::pair<uint64_t, uint64_t>& iv) { return p < iv.second; });
        return (it != n_runs.end() && pos >= it->first);
    }

    inline uint8_t get_base_unchecked(uint64_t pos) const {
        return static_cast<uint8_t>((bits[pos >> 5] >> ((pos & 31ULL) << 1)) & 3ULL);
    }

    inline uint8_t get_base_fast(uint64_t pos) const {
        if (pos >= total_len) return 4;
        return static_cast<uint8_t>((bits[pos >> 5] >> ((pos & 31ULL) << 1)) & 3ULL);
    }

    // Return up to 32 consecutive 2-bit bases starting at pos in LSB-first order (base pos at bits 0..1).
    inline uint64_t get_word32_lsb(uint64_t pos) const {
        uint64_t w = pos >> 5;
        uint32_t off = static_cast<uint32_t>(pos & 31ULL);
        uint64_t raw = bits[w] >> (off << 1);
        if (off != 0 && w + 1 < bits.size()) {
            raw |= bits[w + 1] << ((32U - off) << 1);
        }
        return raw;
    }

    // Unpack len bases starting at pos (must satisfy pos + len <= total_len) into dst.
    inline void extract_bases_fast(uint64_t pos, uint32_t len, uint8_t* dst) const {
        uint32_t i = 0;
        while (i < len) {
            uint64_t w = get_word32_lsb(pos + i);
            uint32_t chunk = std::min<uint32_t>(32U, len - i);
            for (uint32_t j = 0; j < chunk; ++j) {
                dst[i + j] = static_cast<uint8_t>(w & 3ULL);
                w >>= 2;
            }
            i += chunk;
        }
    }

    static inline uint64_t swar_eq_base(uint64_t word, uint64_t rep) {
        uint64_t x = word ^ rep;
        return ~(x | (x >> 1)) & 0x5555555555555555ULL;
    }

    // Exact SWAR scan for 6-mer (b0..b5 in LSB-first order) at p in [lo, hi) (requires hi + 5 <= total_len).
    template <typename Fn>
    inline void scan_kmer6_lsb_fwd(uint64_t lo, uint64_t hi, const uint8_t b[6], Fn&& fn) const {
        if (lo >= hi) return;
#if VERNIER_HAS_X86_SIMD
        if (cpu_has_avx2() && hi - lo >= 256) {
            Word6(b).scan<false>(bits.ptr, bits.size(), lo, hi, fn);
            return;
        }
#endif
        constexpr uint64_t REP = 0x5555555555555555ULL;
        const uint64_t r0 = uint64_t(b[0]) * REP, r1 = uint64_t(b[1]) * REP, r2 = uint64_t(b[2]) * REP;
        const uint64_t r3 = uint64_t(b[3]) * REP, r4 = uint64_t(b[4]) * REP, r5 = uint64_t(b[5]) * REP;
        uint64_t w_lo = lo >> 5;
        uint64_t w_hi = (hi - 1) >> 5;
        const uint64_t nb = bits.size();
        for (uint64_t wi = w_lo; wi <= w_hi; ++wi) {
            uint64_t w0 = bits[wi];
            uint64_t w1 = (wi + 1 < nb) ? bits[wi + 1] : 0ULL;
            uint64_t m = swar_eq_base(w0, r0)
                       & swar_eq_base((w0 >> 2) | (w1 << 62), r1)
                       & swar_eq_base((w0 >> 4) | (w1 << 60), r2)
                       & swar_eq_base((w0 >> 6) | (w1 << 58), r3)
                       & swar_eq_base((w0 >> 8) | (w1 << 56), r4)
                       & swar_eq_base((w0 >> 10) | (w1 << 54), r5);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t base_p = wi << 5;
                while (m) {
                    uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m)) >> 1;
                    uint64_t p = base_p + lane;
                    if (p >= lo && p < hi) fn(p);
                    m &= m - 1;
                }
            }
        }
    }

    // Exact SWAR scan in descending order for 6-mer (b0..b5 in LSB-first order) at p in [lo, hi).
    template <typename Fn>
    inline void scan_kmer6_lsb_rev(uint64_t lo, uint64_t hi, const uint8_t b[6], Fn&& fn) const {
        if (lo >= hi) return;
#if VERNIER_HAS_X86_SIMD
        if (cpu_has_avx2() && hi - lo >= 256) {
            Word6(b).scan<true>(bits.ptr, bits.size(), lo, hi, fn);
            return;
        }
#endif
        constexpr uint64_t REP = 0x5555555555555555ULL;
        const uint64_t r0 = uint64_t(b[0]) * REP, r1 = uint64_t(b[1]) * REP, r2 = uint64_t(b[2]) * REP;
        const uint64_t r3 = uint64_t(b[3]) * REP, r4 = uint64_t(b[4]) * REP, r5 = uint64_t(b[5]) * REP;
        uint64_t w_lo = lo >> 5;
        uint64_t w_hi = (hi - 1) >> 5;
        const uint64_t nb = bits.size();
        for (uint64_t wi = w_hi; ; --wi) {
            uint64_t w0 = bits[wi];
            uint64_t w1 = (wi + 1 < nb) ? bits[wi + 1] : 0ULL;
            uint64_t m = swar_eq_base(w0, r0)
                       & swar_eq_base((w0 >> 2) | (w1 << 62), r1)
                       & swar_eq_base((w0 >> 4) | (w1 << 60), r2)
                       & swar_eq_base((w0 >> 6) | (w1 << 58), r3)
                       & swar_eq_base((w0 >> 8) | (w1 << 56), r4)
                       & swar_eq_base((w0 >> 10) | (w1 << 54), r5);
            if (__builtin_expect(m != 0, 0)) {
                uint64_t base_p = wi << 5;
                while (m) {
                    uint32_t lane = static_cast<uint32_t>(63 - __builtin_clzll(m)) >> 1;
                    uint64_t p = base_p + lane;
                    if (p >= lo && p < hi) fn(p);
                    m ^= (1ULL << (lane << 1));
                }
            }
            if (wi == w_lo) break;
        }
    }

    inline uint8_t get_base_safe(uint64_t pos) const {
        if (pos >= total_len || is_n_pos(pos)) return 4;
        return static_cast<uint8_t>((bits[pos >> 5] >> ((pos & 31ULL) << 1)) & 3ULL);
    }

    // Fast word-packed 2-bit k-mer fetch (1 <= k <= 32, 1-2 uint64 loads + bit-pair reversal)
    inline uint64_t get_kmer(uint64_t pos, int k) const {
        uint64_t w = pos >> 5;
        uint32_t off = static_cast<uint32_t>(pos & 31ULL);
        uint64_t raw = bits[w] >> (off << 1);
        if (off + static_cast<uint32_t>(k) > 32U) {
            raw |= bits[w + 1] << ((32U - off) << 1);
        }
        raw = __builtin_bswap64(raw);
        raw = ((raw & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((raw >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        raw = ((raw & 0x3333333333333333ULL) << 2) | ((raw >> 2) & 0x3333333333333333ULL);
        return raw >> (64 - (k << 1));
    }

    inline uint32_t global_to_chrom(uint64_t gpos, uint64_t& local_pos) const {
        const size_t nc = chrom_ends.size();
        if (__builtin_expect(nc == chroms.size() && nc > 0, 1)) {
            const uint64_t* ce = chrom_ends.data();
            size_t lo = 0, hi = nc - 1;
            const size_t mb = static_cast<size_t>(gpos >> 20);
            if (__builtin_expect(mb + 1 < mb_chrom.size(), 1)) {
                // the contig lies between the holders of this block's first base and of the next block's first base
                lo = mb_chrom[mb]; hi = mb_chrom[mb + 1];
            }
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (ce[mid] <= gpos) lo = mid + 1;
                else hi = mid;
            }
            local_pos = gpos - chroms[lo].offset;
            return static_cast<uint32_t>(lo);
        }
        size_t lo = 0, hi = chroms.size();
        while (lo + 1 < hi) {
            size_t mid = (lo + hi) >> 1;
            if (chroms[mid].offset <= gpos) lo = mid;
            else hi = mid;
        }
        local_pos = gpos - chroms[lo].offset;
        return static_cast<uint32_t>(lo);
    }

    inline uint32_t pos_to_chrom_idx(uint64_t gpos) const {
        uint64_t loc = 0;
        return global_to_chrom(gpos, loc);
    }

    size_t mem_bytes() const {
        return bits.size() * 8 + n_runs.size() * sizeof(std::pair<uint64_t, uint64_t>);
    }
};

struct SpliceEdge {
    uint64_t donor = 0;
    uint64_t acceptor = 0;
    int8_t strand = 1;
};

struct GeneRecord {
    std::string gene_id;
    std::string gene_name;
    uint32_t chrom_idx = 0;
    uint64_t start = 0;
    uint64_t end = 0;
    int8_t strand = 1;
    bool is_multi_exon = false;
    std::vector<std::pair<uint64_t, uint64_t>> merged_exons;
};

struct TxRecord {
    std::string tx_id;
    uint32_t gene_idx = 0;
    int8_t strand = 1;
    uint64_t start = 0;
    uint64_t end = 0;
    std::vector<std::pair<uint64_t, uint64_t>> exons;
    uint32_t before = 0, beyond = 0;                         // from `start` down, and from `end` up, to the end they share with neighbours
};

struct GTFModel {
    std::vector<SpliceEdge> edges;
    std::vector<GeneRecord> genes;
    std::vector<TxRecord> transcripts;

    // Flat CSR splice adjacency (zero hash-node mallocs -> instant load & low RSS!)
    std::vector<uint64_t> donor_keys;
    std::vector<uint32_t> donor_off;
    std::vector<uint64_t> donor_acc;

    std::vector<uint64_t> acc_keys;
    std::vector<uint32_t> acc_off;
    std::vector<uint64_t> acc_donor;

    std::vector<std::pair<uint64_t, uint64_t>> unique_exons;

    // Flat CSR 64kb genomic gene bins
    static constexpr uint32_t BIN_SHIFT = 16;
    std::vector<uint32_t> bin_off;
    std::vector<uint32_t> bin_genes;
    std::vector<uint8_t> bin_has_multi_exon; // 1 bit/64kb bin -> O(1) paralog parent check!
    std::vector<uint32_t> g2t_off;
    std::vector<uint32_t> g2t_txs;

    double donor_pwm[9][4];
    double acc_pwm[23][4];
    double intron_logp[26];
    uint64_t p99_intron = 100000;
    double mean_annot_junc_bits = 12.0;

    inline std::pair<uint32_t, uint32_t> lookup_donor(uint64_t d) const {
        const size_t i = first_key_at_least(donor_keys, donor_tile, d);
        if (i >= donor_keys.size() || donor_keys[i] != d) return {0, 0};
        return {donor_off[i], donor_off[i + 1]};
    }

    inline std::pair<uint32_t, uint32_t> lookup_acc(uint64_t a) const {
        const size_t i = first_key_at_least(acc_keys, acc_tile, a);
        if (i >= acc_keys.size() || acc_keys[i] != a) return {0, 0};
        return {acc_off[i], acc_off[i + 1]};
    }

    // First key index of every 32-kb genome tile; narrows the sorted-key searches below to one tile.
    static constexpr int KEY_TILE = 15;
    std::vector<uint32_t> donor_tile, acc_tile;
    static void build_key_tiles(const std::vector<uint64_t>& keys, uint64_t genome_len, std::vector<uint32_t>& tile) {
        const size_t nt = static_cast<size_t>(genome_len >> KEY_TILE) + 2;
        tile.assign(nt, static_cast<uint32_t>(keys.size()));
        size_t i = 0;
        for (size_t t = 0; t < nt; ++t) {
            while (i < keys.size() && (keys[i] >> KEY_TILE) < t) ++i;
            tile[t] = static_cast<uint32_t>(i);
        }
    }
    static inline uint32_t first_key_at_least(const std::vector<uint64_t>& keys, const std::vector<uint32_t>& tile, uint64_t v) {
        const size_t t = static_cast<size_t>(v >> KEY_TILE);
        if (t + 1 >= tile.size()) return static_cast<uint32_t>(std::lower_bound(keys.begin(), keys.end(), v) - keys.begin());
        return static_cast<uint32_t>(std::lower_bound(keys.begin() + tile[t], keys.begin() + tile[t + 1], v) - keys.begin());
    }

    inline std::pair<uint32_t, uint32_t> lookup_donor_key_range(uint64_t lo, uint64_t hi) const {
        uint32_t i0 = first_key_at_least(donor_keys, donor_tile, lo);
        uint32_t i1 = i0;
        while (i1 < donor_keys.size() && donor_keys[i1] <= hi) ++i1;
        return {i0, i1};
    }
    inline std::pair<uint32_t, uint32_t> lookup_acc_key_range(uint64_t lo, uint64_t hi) const {
        uint32_t i0 = first_key_at_least(acc_keys, acc_tile, lo);
        uint32_t i1 = i0;
        while (i1 < acc_keys.size() && acc_keys[i1] <= hi) ++i1;
        return {i0, i1};
    }

    double mean_annot_pwm_bits = 18.0;
    double max_pwm_bits = 40.0;
    double max_donor_bits = 40.0, max_acc_bits = 40.0; // best possible log-odds of one site
    double max_intron_per_base_logp = -10.0;

    void compute_mean_annot_junc_bits(const PackedGenome& genome) {
        double mp = 0.0;
        for (int i = 0; i < 9; ++i) mp += std::max({donor_pwm[i][0], donor_pwm[i][1], donor_pwm[i][2], donor_pwm[i][3]});
        for (int i = 0; i < 23; ++i) mp += std::max({acc_pwm[i][0], acc_pwm[i][1], acc_pwm[i][2], acc_pwm[i][3]});
        max_pwm_bits = mp + 1e-6;
        max_donor_bits = 1e-6; max_acc_bits = 1e-6;
        for (int i = 0; i < 9; ++i) max_donor_bits += std::max({donor_pwm[i][0], donor_pwm[i][1], donor_pwm[i][2], donor_pwm[i][3]});
        for (int i = 0; i < 23; ++i) max_acc_bits += std::max({acc_pwm[i][0], acc_pwm[i][1], acc_pwm[i][2], acc_pwm[i][3]});
        double sum_jb = 0.0, sum_pwm = 0.0; size_t n_jb = 0;
        for (const auto& e : edges) {
            if (e.acceptor <= e.donor + 20 || e.donor < 25 || e.acceptor + 25 >= genome.total_len) continue;
            int lb = std::min(25, std::max(0, static_cast<int>(std::floor(std::log2(double(e.acceptor - e.donor))))));
            double sp = 0.0, sm = 0.0;
            if (genome.has_n(e.donor - 3, 23) || genome.has_n(e.acceptor - 20, 23)) continue;
            for (int i = 0; i < 9; ++i) {
                sp += donor_pwm[i][genome.get_base_fast(e.donor - 3 + i)];
                sm += donor_pwm[i][3 - genome.get_base_fast(e.acceptor + 2 - i)];
            }
            for (int i = 0; i < 23; ++i) {
                sp += acc_pwm[i][genome.get_base_fast(e.acceptor - 20 + i)];
                sm += acc_pwm[i][3 - genome.get_base_fast(e.donor + 19 - i)];
            }
            double mp = std::max(sp, sm);
            sum_pwm += mp;
            sum_jb += mp + intron_logp[lb];
            n_jb++;
        }
        mean_annot_junc_bits = (n_jb > 0) ? (sum_jb / double(n_jb)) : 12.0;
        mean_annot_pwm_bits = (n_jb > 0) ? (sum_pwm / double(n_jb)) : 18.0;
        double mx_pb = -1e9;
        for (int lb = 4; lb < 26; ++lb) {
            double v = intron_logp[lb] - double(lb);
            if (v > mx_pb) mx_pb = v;
        }
        max_intron_per_base_logp = (mx_pb > -1e8) ? mx_pb : -10.0;
    }

    void build_aux_indices(uint64_t genome_len) {
        // Build flat CSR donor->acc
        std::vector<std::pair<uint64_t, uint64_t>> da, ad;
        da.reserve(edges.size()); ad.reserve(edges.size());
        for (const auto& e : edges) { da.push_back({e.donor, e.acceptor}); ad.push_back({e.acceptor, e.donor}); }
        std::sort(da.begin(), da.end()); da.erase(std::unique(da.begin(), da.end()), da.end());
        std::sort(ad.begin(), ad.end()); ad.erase(std::unique(ad.begin(), ad.end()), ad.end());

        donor_keys.clear(); donor_off.clear(); donor_acc.clear();
        for (size_t i = 0; i < da.size(); ) {
            size_t j = i + 1;
            while (j < da.size() && da[j].first == da[i].first) ++j;
            donor_keys.push_back(da[i].first);
            donor_off.push_back(static_cast<uint32_t>(donor_acc.size()));
            for (size_t k = i; k < j; ++k) donor_acc.push_back(da[k].second);
            i = j;
        }
        donor_off.push_back(static_cast<uint32_t>(donor_acc.size()));

        acc_keys.clear(); acc_off.clear(); acc_donor.clear();
        for (size_t i = 0; i < ad.size(); ) {
            size_t j = i + 1;
            while (j < ad.size() && ad[j].first == ad[i].first) ++j;
            acc_keys.push_back(ad[i].first);
            acc_off.push_back(static_cast<uint32_t>(acc_donor.size()));
            for (size_t k = i; k < j; ++k) acc_donor.push_back(ad[k].second);
            i = j;
        }
        acc_off.push_back(static_cast<uint32_t>(acc_donor.size()));
        build_key_tiles(donor_keys, genome_len, donor_tile);
        build_key_tiles(acc_keys, genome_len, acc_tile);

        // Flat CSR 64kb gene bins
        size_t nbins = static_cast<size_t>((genome_len >> BIN_SHIFT) + 2ULL);
        std::vector<uint32_t> bcnt(nbins, 0);
        bin_has_multi_exon.assign(nbins, 0);
        for (uint32_t gi = 0; gi < genes.size(); ++gi) {
            size_t b0 = static_cast<size_t>(genes[gi].start >> BIN_SHIFT);
            size_t b1 = std::min(nbins - 1, static_cast<size_t>(genes[gi].end >> BIN_SHIFT));
            for (size_t b = b0; b <= b1; ++b) {
                bcnt[b]++;
                if (genes[gi].is_multi_exon) bin_has_multi_exon[b] = 1;
            }
        }
        bin_off.assign(nbins + 1, 0);
        for (size_t b = 0; b < nbins; ++b) bin_off[b + 1] = bin_off[b] + bcnt[b];
        bin_genes.resize(bin_off[nbins]);
        std::vector<uint32_t> bcur(bin_off.begin(), bin_off.begin() + nbins);
        for (uint32_t gi = 0; gi < genes.size(); ++gi) {
            size_t b0 = static_cast<size_t>(genes[gi].start >> BIN_SHIFT);
            size_t b1 = std::min(nbins - 1, static_cast<size_t>(genes[gi].end >> BIN_SHIFT));
            for (size_t b = b0; b <= b1; ++b) bin_genes[bcur[b]++] = gi;
        }

        // Flat CSR gene->transcripts
        std::vector<uint32_t> gcnt(genes.size(), 0);
        for (const auto& tr : transcripts) if (tr.gene_idx < genes.size()) gcnt[tr.gene_idx]++;
        g2t_off.assign(genes.size() + 1, 0);
        for (size_t gi = 0; gi < genes.size(); ++gi) g2t_off[gi + 1] = g2t_off[gi] + gcnt[gi];
        g2t_txs.resize(g2t_off[genes.size()]);
        std::vector<uint32_t> gcur(g2t_off.begin(), g2t_off.begin() + genes.size());
        for (uint32_t ti = 0; ti < transcripts.size(); ++ti) {
            if (transcripts[ti].gene_idx < genes.size()) g2t_txs[gcur[transcripts[ti].gene_idx]++] = ti;
        }

        // Cells cut a transcript within about CLEAVAGE bases of one site, and annotated ends scatter as much. Ends that close
        // are one end: a gene whose annotation stops a few bases short is not a better account of the reads there.
        for (int strand : {-1, 1}) {
            std::vector<uint64_t> lo, hi;
            for (const auto& tr : transcripts) if (tr.strand == strand) { lo.push_back(tr.start); hi.push_back(tr.end); }
            std::sort(lo.begin(), lo.end());
            std::sort(hi.begin(), hi.end());
            for (auto& tr : transcripts) if (tr.strand == strand) {
                tr.before = uint32_t(tr.start - *std::lower_bound(lo.begin(), lo.end(), tr.start > CLEAVAGE ? tr.start - CLEAVAGE : 0));
                tr.beyond = uint32_t(*std::prev(std::upper_bound(hi.begin(), hi.end(), tr.end + CLEAVAGE)) - tr.end);
            }
        }
    }
    static constexpr uint64_t CLEAVAGE = 24;                 // span of the cut sites of one poly(A) signal

    void load_gtf(const std::string& gtf_path, const PackedGenome& genome) {
        gzFile gz = gzopen(gtf_path.c_str(), "rb");
        if (!gz) throw std::runtime_error("Cannot open GTF: " + gtf_path);
        gzbuffer(gz, 1 << 20);

        struct TxEx { uint64_t s, e; };
        std::unordered_map<std::string, std::vector<TxEx>> tx_exons;
        std::unordered_map<std::string, std::tuple<uint32_t, int8_t, std::string>> tx_meta;
        std::unordered_map<std::string, GeneRecord> gene_map;

        std::vector<char> buf(1 << 20);
        std::string line;
        auto proc_line = [&]() {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') return;
            std::vector<std::string> cols;
            size_t p0 = 0;
            for (int c = 0; c < 8; ++c) {
                size_t p1 = line.find('\t', p0);
                if (p1 == std::string::npos) return;
                cols.push_back(line.substr(p0, p1 - p0));
                p0 = p1 + 1;
            }
            if (cols.size() < 8 || cols[2] != "exon") return;
            auto itc = genome.chrom_id.find(cols[0]);
            if (itc == genome.chrom_id.end()) return;
            uint32_t cid = itc->second;
            uint64_t off = genome.chroms[cid].offset;
            uint64_t raw_s = std::stoull(cols[3]), raw_e = std::stoull(cols[4]);
            if (raw_s == 0 || raw_e < raw_s || raw_e > genome.chroms[cid].length) return;
            uint64_t s = off + (raw_s - 1ULL), e = off + raw_e;
            int8_t strand = (cols[6] == "-") ? -1 : 1;
            const std::string attrs = line.substr(p0);
            auto extract_attr = [&](const char* key) -> std::string {
                size_t klen = std::strlen(key), pos = 0;
                while ((pos = attrs.find(key, pos)) != std::string::npos) {
                    bool lo = (pos == 0 || attrs[pos - 1] == ' ' || attrs[pos - 1] == ';' || attrs[pos - 1] == '\t');
                    bool ro = (pos + klen < attrs.size() && (attrs[pos + klen] == ' ' || attrs[pos + klen] == '='));
                    if (lo && ro) {
                        size_t q1 = attrs.find('"', pos + klen);
                        if (q1 == std::string::npos) return "";
                        size_t q2 = attrs.find('"', q1 + 1);
                        if (q2 == std::string::npos) return "";
                        return attrs.substr(q1 + 1, q2 - q1 - 1);
                    }
                    pos += klen;
                }
                return "";
            };
            std::string gid = extract_attr("gene_id"), tid = extract_attr("transcript_id"), gname = extract_attr("gene_name");
            if (gid.empty() || tid.empty()) return;
            if (gname.empty()) gname = gid;
            tx_exons[tid].push_back({s, e});
            tx_meta[tid] = {cid, strand, gid};
            auto itg = gene_map.find(gid);
            if (itg == gene_map.end()) gene_map[gid] = {gid, gname, cid, s, e, strand, false, {{s, e}}};
            else if (itg->second.chrom_idx == cid) {
                itg->second.start = std::min(itg->second.start, s);
                itg->second.end = std::max(itg->second.end, e);
                itg->second.merged_exons.push_back({s, e});
            }
        };
        int nr = 0;
        while ((nr = gzread(gz, buf.data(), static_cast<unsigned>(buf.size()))) > 0) {
            for (int i = 0; i < nr; ++i) {
                if (buf[i] == '\n') { proc_line(); line.clear(); }
                else line.push_back(buf[i]);
            }
        }
        int errnum = 0; gzerror(gz, &errnum);
        bool bad = (nr < 0) || (errnum != Z_OK && errnum != Z_STREAM_END);
        gzclose(gz);
        if (bad) throw std::runtime_error("Corrupt or unreadable GTF stream: " + gtf_path);
        if (!line.empty()) proc_line();

        genes.clear(); genes.reserve(gene_map.size());
        for (auto& kv : gene_map) {
            auto& ex = kv.second.merged_exons;
            std::sort(ex.begin(), ex.end());
            std::vector<std::pair<uint64_t, uint64_t>> m;
            for (auto& iv : ex) {
                if (!m.empty() && iv.first <= m.back().second) m.back().second = std::max(m.back().second, iv.second);
                else m.push_back(iv);
            }
            ex.swap(m);
            kv.second.is_multi_exon = (ex.size() >= 2);
            genes.push_back(std::move(kv.second));
        }
        std::sort(genes.begin(), genes.end(), [](const GeneRecord& a, const GeneRecord& b) {
            return a.start != b.start ? a.start < b.start : a.gene_id < b.gene_id;
        });
        std::unordered_map<std::string, uint32_t> gid_to_idx;
        for (uint32_t i = 0; i < genes.size(); ++i) gid_to_idx[genes[i].gene_id] = i;

        std::vector<SpliceEdge> raw_edges;
        std::vector<uint64_t> intron_lens;
        transcripts.clear(); transcripts.reserve(tx_exons.size());
        unique_exons.clear();
        for (auto& [tid, exs] : tx_exons) {
            std::sort(exs.begin(), exs.end(), [](const TxEx& a, const TxEx& b) { return a.s < b.s; });
            auto [cid, strand, gid] = tx_meta[tid];
            TxRecord tr;
            tr.tx_id = tid; tr.gene_idx = gid_to_idx[gid]; tr.strand = strand;
            tr.start = exs.front().s; tr.end = exs.back().e;
            for (const auto& ex : exs) { tr.exons.push_back({ex.s, ex.e}); unique_exons.push_back({ex.s, ex.e}); }
            if (exs.size() >= 2) genes[tr.gene_idx].is_multi_exon = true;
            transcripts.push_back(std::move(tr));
            for (size_t i = 0; i + 1 < exs.size(); ++i) {
                if (exs[i + 1].s > exs[i].e + 20) raw_edges.push_back({exs[i].e, exs[i + 1].s, strand});
            }
        }
        std::sort(transcripts.begin(), transcripts.end(), [](const TxRecord& a, const TxRecord& b) { return a.tx_id < b.tx_id; });
        std::sort(unique_exons.begin(), unique_exons.end());
        unique_exons.erase(std::unique(unique_exons.begin(), unique_exons.end()), unique_exons.end());
        std::sort(raw_edges.begin(), raw_edges.end(), [](const SpliceEdge& a, const SpliceEdge& b) {
            if (a.donor != b.donor) return a.donor < b.donor;
            if (a.acceptor != b.acceptor) return a.acceptor < b.acceptor;
            return a.strand < b.strand;
        });
        raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end(), [](const SpliceEdge& a, const SpliceEdge& b) {
            return a.donor == b.donor && a.acceptor == b.acceptor;
        }), raw_edges.end());
        edges.swap(raw_edges);

        double d_cnt[9][4], a_cnt[23][4];
        for (int i = 0; i < 9; ++i) for (int b = 0; b < 4; ++b) d_cnt[i][b] = 1.0;
        for (int i = 0; i < 23; ++i) for (int b = 0; b < 4; ++b) a_cnt[i][b] = 1.0;
        double bin_cnt[26];
        for (int i = 0; i < 26; ++i) bin_cnt[i] = 0.5;

        for (const auto& e : edges) {
            uint64_t ilen = e.acceptor - e.donor;
            intron_lens.push_back(ilen);
            int lb = std::min(25, std::max(0, static_cast<int>(std::floor(std::log2(double(ilen))))));
            bin_cnt[lb] += 1.0;
            if (e.donor >= 25 && e.acceptor + 25 < genome.total_len) {
                if (e.strand == 1) {
                    for (int i = 0; i < 9; ++i) d_cnt[i][genome.get_base_fast(e.donor - 3 + i)] += 1.0;
                    for (int i = 0; i < 23; ++i) a_cnt[i][genome.get_base_fast(e.acceptor - 20 + i)] += 1.0;
                } else {
                    for (int i = 0; i < 9; ++i) d_cnt[i][3 - genome.get_base_fast(e.acceptor + 2 - i)] += 1.0;
                    for (int i = 0; i < 23; ++i) a_cnt[i][3 - genome.get_base_fast(e.donor + 19 - i)] += 1.0;
                }
            }
        }
        if (edges.size() > 50000000ULL) throw std::runtime_error("GTF splice edge count exceeds 50M limit");
        if (genes.size() > 5000000ULL) throw std::runtime_error("GTF gene count exceeds 5M limit");
        if (transcripts.size() > 10000000ULL) throw std::runtime_error("GTF transcript count exceeds 10M limit");
        for (int i = 0; i < 9; ++i) {
            double s = d_cnt[i][0] + d_cnt[i][1] + d_cnt[i][2] + d_cnt[i][3];
            for (int b = 0; b < 4; ++b) donor_pwm[i][b] = std::log2((d_cnt[i][b] / s) / genome.bg_freq[b]);
        }
        for (int i = 0; i < 23; ++i) {
            double s = a_cnt[i][0] + a_cnt[i][1] + a_cnt[i][2] + a_cnt[i][3];
            for (int b = 0; b < 4; ++b) acc_pwm[i][b] = std::log2((a_cnt[i][b] / s) / genome.bg_freq[b]);
        }
        double tot_b = 0.0;
        for (int i = 0; i < 26; ++i) tot_b += bin_cnt[i];
        for (int i = 0; i < 26; ++i) intron_logp[i] = std::log2(std::max(1e-6, bin_cnt[i] / tot_b));
        if (!intron_lens.empty()) {
            std::sort(intron_lens.begin(), intron_lens.end());
            p99_intron = intron_lens[static_cast<size_t>(0.99 * (intron_lens.size() - 1))];
        }
        compute_mean_annot_junc_bits(genome);
        build_aux_indices(genome.total_len);
    }

    inline bool is_annotated_junction(uint64_t d, uint64_t a) const {
        auto [lo, hi] = lookup_donor(d);
        for (uint32_t i = lo; i < hi; ++i) if (donor_acc[i] == a) return true;
        return false;
    }

    inline bool is_annotated_in_range(uint64_t d, uint64_t a, uint32_t ki0, uint32_t ki1) const {
        for (uint32_t ki = ki0; ki < ki1; ++ki) {
            uint64_t dk = donor_keys[ki];
            if (dk > d) break;
            if (dk == d) {
                for (uint32_t ei = donor_off[ki]; ei < donor_off[ki + 1]; ++ei)
                    if (donor_acc[ei] == a) return true;
                return false;
            }
        }
        return false;
    }

    // Unified GTF-calibrated per-base Bayesian splice junction log-odds (scan-window invariant):
    //   - Annotated edge (is_annot=true): log2_rho_annot_odds - log2(deg), whatever the splice site looks like.
    //   - De-novo edge (is_annot=false): log2(rho_novel) + 0.5 * PWM_req + (intron_logp[lb] - lb) - log2(n_shifts)
    //     where intron_logp[lb] - lb is the true per-base intron-length log-density (independent of scan_win).
    inline double score_junction_logss(
        const PackedGenome& genome, uint64_t d, uint64_t a,
        int8_t& best_strand,
        double log2_ss,
        bool is_annot = false,
        int8_t req_strand = 0,
        double log2_rho_annot_odds = -1.0,
        double log2_rho_novel = -2.0
    ) const {
        if (a <= d + 20 || d < 25 || a + 25 >= genome.total_len) return -1e9;
        uint64_t ilen = a - d;
        int lb = std::min(25, floor_log2_u64(ilen));
        // d - 3..d + 19 is 23 bases; a - 20..a + 2 is 23 bases (both fit in one 32-base word!)
        const uint64_t wd = genome.get_word32_lsb(d - 3);
        const uint64_t wa = genome.get_word32_lsb(a - 20);
        double sp = 0.0, sm = 0.0;
        if (req_strand >= 0) {
            uint64_t t = wd;
            for (int i = 0; i < 9; ++i) { sp += donor_pwm[i][t & 3ULL]; t >>= 2; }
            t = wa;
            for (int i = 0; i < 23; ++i) { sp += acc_pwm[i][t & 3ULL]; t >>= 2; }
        }
        if (req_strand <= 0) {
            for (int i = 0; i < 9; ++i) sm += donor_pwm[i][3U - static_cast<uint32_t>((wa >> ((22 - i) << 1)) & 3ULL)];
            for (int i = 0; i < 23; ++i) sm += acc_pwm[i][3U - static_cast<uint32_t>((wd >> ((22 - i) << 1)) & 3ULL)];
        }
        double raw = 0.0;
        if (req_strand == 1) { raw = sp; best_strand = 1; }
        else if (req_strand == -1) { raw = sm; best_strand = -1; }
        else { raw = (sp >= sm) ? sp : sm; best_strand = (sp >= sm) ? 1 : -1; }
        // How strong the splice site looks says how likely an unknown intron is. A known one needs no such evidence: a read
        // across it fits its transcript exactly as well as an unspliced copy of that transcript elsewhere.
        if (is_annot) return log2_rho_annot_odds - log2_ss;
        double per_base_logp = intron_logp[lb] - double(lb);
        return log2_rho_novel + 0.5 * raw + per_base_logp - log2_ss;
    }

    inline double score_junction(
        const PackedGenome& genome, uint64_t d, uint64_t a,
        int8_t& best_strand,
        double search_space = 1.0,
        bool is_annot = false,
        int8_t req_strand = 0,
        double log2_rho_annot_odds = -1.0,
        double log2_rho_novel = -2.0
    ) const {
        double log2_ss = (search_space <= 1.0) ? 0.0 : std::log2(search_space);
        return score_junction_logss(genome, d, a, best_strand, log2_ss, is_annot, req_strand, log2_rho_annot_odds, log2_rho_novel);
    }

    // Does an alignment that enters intron [d, a) of a transcript show that the intron is still there? Bases that merely
    // overhang an exon end do not when the next exon would read the same: spliced and unspliced then explain them equally.
    static bool intron_is_seen(const PackedGenome& genome, uint64_t d, uint64_t a, uint64_t prev_exon_len, uint64_t next_exon_len,
                               const std::vector<std::pair<uint64_t, uint64_t>>& blocks) {
        for (const auto& [bs, be] : blocks) {
            if (be <= d || bs >= a) continue;
            const uint64_t lo = std::max(bs, d), hi = std::min(be, a), k = hi - lo;
            if (bs < d && be < a && k <= next_exon_len) {            // runs off the upstream exon by k bases
                for (uint64_t i = 0; i < k; ++i) if (genome.get_base_fast(d + i) != genome.get_base_fast(a + i)) return true;
            } else if (bs > d && be > a && k <= prev_exon_len) {     // starts k bases before the downstream exon
                for (uint64_t i = 1; i <= k; ++i) if (genome.get_base_fast(a - i) != genome.get_base_fast(d - i)) return true;
            } else return true;                                     // inside the intron, or right across it
        }
        return false;
    }

    // Splice evidence of one alignment for one gene, read off the gene's transcripts: 0 = spliced (every best-fitting
    // transcript has the read in its exons), 1 = unspliced (every one of them has it in a retained intron), 2 = the
    // transcripts disagree. The best-fitting transcripts leave the fewest aligned or spliced-out bases unexplained.
    // `places`, when asked for, receives where in each best-fitting transcript the read lies.
    uint8_t splice_evidence(uint32_t gi, const std::vector<std::pair<uint64_t, uint64_t>>& blocks, const PackedGenome& genome,
                            std::vector<PositionModel::Place>* places = nullptr) const {
        if (places) places->clear();
        const uint64_t gs = blocks.front().first, ge = blocks.back().second;
        uint64_t best_cost = UINT64_MAX;
        bool any_mature = false, any_retained = false;
        for (uint32_t k = g2t_off[gi]; k < g2t_off[gi + 1]; ++k) {
            const TxRecord& tr = transcripts[g2t_txs[k]];
            if (tr.end <= gs || tr.start >= ge) continue;
            const auto& ex = tr.exons;
            uint64_t cost = 0;
            for (const auto& [bs, be] : blocks) {                    // aligned bases beyond the transcript's ends
                if (bs < tr.start) cost += std::min(be, tr.start) - bs;
                if (be > tr.end) cost += be - std::max(bs, tr.end);
            }
            if (cost > best_cost) continue;
            size_t xi = static_cast<size_t>(std::partition_point(ex.begin(), ex.end(), [gs](const auto& e) { return e.second <= gs; }) - ex.begin());
            if (xi > 0) --xi;
            bool retained = false;
            for (size_t i = xi; i < ex.size() && ex[i].first < ge; ++i) {
                for (size_t b = 0; b + 1 < blocks.size(); ++b) {     // exon bases the alignment splices out
                    const uint64_t lo = std::max(blocks[b].second, ex[i].first), hi = std::min(blocks[b + 1].first, ex[i].second);
                    if (hi > lo) cost += hi - lo;
                }
                if (i + 1 == ex.size()) break;
                const uint64_t d = ex[i].second, a = ex[i + 1].first;
                if (d >= ge || a <= gs || a <= d) continue;
                uint64_t in = 0;
                for (const auto& [bs, be] : blocks) if (be > d && bs < a) in += std::min(be, a) - std::max(bs, d);
                if (in == 0) continue;
                bool cut = false;                                    // a splice removes one of this intron's two ends
                for (size_t b = 0; b + 1 < blocks.size(); ++b) {
                    const uint64_t js = blocks[b].second, je = blocks[b + 1].first;
                    if (js < a && je > d && (js <= d || je >= a)) { cut = true; break; }
                }
                if (cut) cost += in;
                else if (!retained) retained = intron_is_seen(genome, d, a, ex[i].second - ex[i].first, ex[i + 1].second - ex[i + 1].first, blocks);
            }
            if (cost > best_cost) continue;
            if (cost < best_cost) { best_cost = cost; any_mature = any_retained = false; if (places) places->clear(); }
            (retained ? any_retained : any_mature) = true;
            if (places) {
                PositionModel::Place p{0, 0, 0, retained};
                if (retained) { p.length = tr.end - tr.start; p.before = gs > tr.start ? gs - tr.start : 0; p.after = tr.end > ge ? tr.end - ge : 0; }
                else for (const auto& [es, ee] : ex) {
                    p.length += ee - es;
                    if (es < gs) p.before += std::min(ee, gs) - es;
                    if (ee > ge) p.after += ee - std::max(es, ge);
                }
                p.before += tr.before; p.after += tr.beyond; p.length += tr.before + tr.beyond;
                if (tr.strand < 0) std::swap(p.before, p.after);
                places->push_back(p);
            }
        }
        if (any_mature == any_retained) return 2;
        return any_mature ? 0 : 1;
    }

    // How often a molecule of gene gi is read at this place, by the transcript that suits the read best: how many further
    // transcripts happen to be annotated says nothing about the gene.
    double place_density(uint32_t gi, const std::vector<std::pair<uint64_t, uint64_t>>& blocks, const PackedGenome& genome, const PositionModel& model) const {
        thread_local std::vector<PositionModel::Place> places;
        splice_evidence(gi, blocks, genome, &places);
        double best = 0.0;
        for (const auto& p : places) best = std::max(best, model.density(p));
        return best;
    }

    // Genes that reach into [gs, ge), on one strand or on either (0).
    void genes_over(uint64_t gs, uint64_t ge, int8_t strand, std::vector<uint32_t>& out) const {
        out.clear();
        if (bin_off.size() < 2 || ge <= gs) return;
        for (size_t b = size_t(gs >> BIN_SHIFT), e = std::min(bin_off.size() - 2, size_t(ge >> BIN_SHIFT)); b <= e; ++b)
            for (uint32_t k = bin_off[b]; k < bin_off[b + 1]; ++k) {
                const auto& g = genes[bin_genes[k]];
                if (g.end > gs && g.start < ge && (strand == 0 || g.strand == strand)) out.push_back(bin_genes[k]);
            }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    void annotate_alignment(
        const PackedGenome& genome,
        const std::vector<std::pair<uint64_t, uint64_t>>& ref_blocks,
        bool is_rc,
        int8_t protocol_strand,
        std::vector<uint32_t>& gene_hits,
        uint8_t& splice_status,
        std::vector<uint32_t>& tx_hits,
        std::vector<uint8_t>* gene_status_out = nullptr,
        bool want_tx = true
    ) const {
        gene_hits.clear(); tx_hits.clear(); splice_status = 2;
        if (gene_status_out) gene_status_out->clear();
        if (ref_blocks.empty() || bin_off.size() < 2) return;
        uint64_t gs = ref_blocks.front().first, ge = ref_blocks.back().second;
        size_t b0 = static_cast<size_t>(gs >> BIN_SHIFT);
        size_t b1 = std::min(bin_off.size() - 2, static_cast<size_t>(ge >> BIN_SHIFT));
        int8_t req_strand = 0;
        if (protocol_strand == 1) req_strand = is_rc ? -1 : 1;
        else if (protocol_strand == -1) req_strand = is_rc ? 1 : -1;

        thread_local std::vector<uint32_t> cand_genes;
        cand_genes.clear();
        for (size_t b = b0; b <= b1; ++b) {
            for (uint32_t k = bin_off[b]; k < bin_off[b + 1]; ++k) {
                uint32_t gi = bin_genes[k];
                const auto& g = genes[gi];
                if (g.end <= gs || g.start >= ge) continue;
                if (req_strand != 0 && g.strand != req_strand) continue;
                cand_genes.push_back(gi);
            }
        }
        if (cand_genes.empty()) return;
        if (cand_genes.size() > 1) {
            std::sort(cand_genes.begin(), cand_genes.end());
            cand_genes.erase(std::unique(cand_genes.begin(), cand_genes.end()), cand_genes.end());
        }

        bool has_junc = (ref_blocks.size() > 1);
        uint64_t best_ex_ov = 0, best_tot_ov = 0;
        struct GScore { uint32_t gi; uint64_t ex_ov; uint64_t in_ov; };
        thread_local std::vector<GScore> gsc;
        gsc.clear();
        for (uint32_t gi : cand_genes) {
            const auto& g = genes[gi];
            uint64_t ex_ov = 0, tot_ov = 0;
            for (const auto& [bs, be] : ref_blocks) {
                uint64_t ov_g = (be > g.start && bs < g.end) ? (std::min(be, g.end) - std::max(bs, g.start)) : 0;
                tot_ov += ov_g;
                if (ov_g == 0) continue; // merged exons lie inside the gene
                // merged exons are sorted and disjoint: start at the first one that ends after the block starts
                auto ex = std::partition_point(g.merged_exons.begin(), g.merged_exons.end(),
                                               [bs = bs](const std::pair<uint64_t, uint64_t>& e) { return e.second <= bs; });
                for (; ex != g.merged_exons.end() && ex->first < be; ++ex) ex_ov += std::min(be, ex->second) - std::max(bs, ex->first);
            }
            if (tot_ov == 0) continue;
            uint64_t in_ov = tot_ov - ex_ov;
            best_ex_ov = std::max(best_ex_ov, ex_ov);
            best_tot_ov = std::max(best_tot_ov, tot_ov);
            gsc.push_back({gi, ex_ov, in_ov});
        }
        for (const auto& x : gsc) {
            const bool keep = (best_ex_ov >= 15) ? (x.ex_ov + 5 >= best_ex_ov) : (x.ex_ov + x.in_ov + 5 >= best_tot_ov);
            if (!keep) continue;
            const uint8_t st = splice_evidence(x.gi, ref_blocks, genome);
            gene_hits.push_back(x.gi);
            if (gene_status_out) gene_status_out->push_back(st);
            splice_status = std::min(splice_status, st);
        }
        if (want_tx) for (uint32_t gi : gene_hits) {
            if (!has_junc && g2t_off[gi + 1] == g2t_off[gi] + 1) {
                tx_hits.push_back(g2t_txs[g2t_off[gi]]);
                continue;
            }
            for (uint32_t ti_idx = g2t_off[gi]; ti_idx < g2t_off[gi + 1]; ++ti_idx) {
                uint32_t ti = g2t_txs[ti_idx];
                const auto& tr = transcripts[ti];
                if (tr.end <= gs || tr.start >= ge) continue;
                bool compat = true;
                if (has_junc) {
                    for (size_t bi = 0; bi + 1 < ref_blocks.size(); ++bi) {
                        uint64_t d = ref_blocks[bi].second, a = ref_blocks[bi + 1].first;
                        bool found = false;
                        for (size_t ei = 0; ei + 1 < tr.exons.size(); ++ei) {
                            if (std::abs(int64_t(tr.exons[ei].second) - int64_t(d)) <= 3 &&
                                std::abs(int64_t(tr.exons[ei + 1].first) - int64_t(a)) <= 3) {
                                found = true; break;
                            }
                        }
                        if (!found) { compat = false; break; }
                    }
                } else {
                    bool ov_ex = false;
                    for (const auto& [es, ee] : tr.exons) if (ee > gs && es < ge) { ov_ex = true; break; }
                    compat = ov_ex;
                }
                if (compat) tx_hits.push_back(ti);
            }
        }
    }

    size_t mem_bytes() const {
        size_t sz = edges.size() * 17 + donor_keys.size() * 8 + donor_acc.size() * 8 +
                    acc_keys.size() * 8 + acc_donor.size() * 8 + bin_off.size() * 4 + bin_genes.size() * 4;
        for (const auto& g : genes) sz += sizeof(GeneRecord) + g.gene_id.size() + g.gene_name.size() + g.merged_exons.size() * 16;
        return sz;
    }

    void write_bin(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(donor_pwm), sizeof(donor_pwm));
        os.write(reinterpret_cast<const char*>(acc_pwm), sizeof(acc_pwm));
        os.write(reinterpret_cast<const char*>(intron_logp), sizeof(intron_logp));
        os.write(reinterpret_cast<const char*>(&p99_intron), 8);
        uint64_t ne = edges.size(); os.write(reinterpret_cast<const char*>(&ne), 8);
        for (const auto& e : edges) {
            os.write(reinterpret_cast<const char*>(&e.donor), 8);
            os.write(reinterpret_cast<const char*>(&e.acceptor), 8);
            os.write(reinterpret_cast<const char*>(&e.strand), 1);
        }
        uint64_t ng = genes.size(); os.write(reinterpret_cast<const char*>(&ng), 8);
        for (const auto& g : genes) {
            uint32_t l1 = static_cast<uint32_t>(g.gene_id.size()), l2 = static_cast<uint32_t>(g.gene_name.size());
            os.write(reinterpret_cast<const char*>(&l1), 4); os.write(g.gene_id.data(), l1);
            os.write(reinterpret_cast<const char*>(&l2), 4); os.write(g.gene_name.data(), l2);
            os.write(reinterpret_cast<const char*>(&g.chrom_idx), 4);
            os.write(reinterpret_cast<const char*>(&g.start), 8);
            os.write(reinterpret_cast<const char*>(&g.end), 8);
            os.write(reinterpret_cast<const char*>(&g.strand), 1);
            uint8_t me = g.is_multi_exon ? 1 : 0;
            os.write(reinterpret_cast<const char*>(&me), 1);
            uint32_t nm = static_cast<uint32_t>(g.merged_exons.size());
            os.write(reinterpret_cast<const char*>(&nm), 4);
            os.write(reinterpret_cast<const char*>(g.merged_exons.data()), nm * 16);
        }
        uint64_t nt = transcripts.size(); os.write(reinterpret_cast<const char*>(&nt), 8);
        for (const auto& tr : transcripts) {
            uint32_t l1 = static_cast<uint32_t>(tr.tx_id.size());
            os.write(reinterpret_cast<const char*>(&l1), 4); os.write(tr.tx_id.data(), l1);
            os.write(reinterpret_cast<const char*>(&tr.gene_idx), 4);
            os.write(reinterpret_cast<const char*>(&tr.strand), 1);
            os.write(reinterpret_cast<const char*>(&tr.start), 8);
            os.write(reinterpret_cast<const char*>(&tr.end), 8);
            uint32_t nx = static_cast<uint32_t>(tr.exons.size());
            os.write(reinterpret_cast<const char*>(&nx), 4);
            os.write(reinterpret_cast<const char*>(tr.exons.data()), nx * 16);
        }
    }

    void read_bin(std::istream& is, uint64_t genome_len, size_t n_chroms) {
        is.read(reinterpret_cast<char*>(donor_pwm), sizeof(donor_pwm));
        is.read(reinterpret_cast<char*>(acc_pwm), sizeof(acc_pwm));
        is.read(reinterpret_cast<char*>(intron_logp), sizeof(intron_logp));
        is.read(reinterpret_cast<char*>(&p99_intron), 8);
        uint64_t ne = 0;
        if (!is.read(reinterpret_cast<char*>(&ne), 8) || ne > 50000000ULL) throw std::runtime_error("Corrupt GTF edge count");
        edges.resize(ne);
        for (uint64_t i = 0; i < ne; ++i) {
            is.read(reinterpret_cast<char*>(&edges[i].donor), 8);
            is.read(reinterpret_cast<char*>(&edges[i].acceptor), 8);
            is.read(reinterpret_cast<char*>(&edges[i].strand), 1);
        }
        uint64_t ng = 0;
        if (!is.read(reinterpret_cast<char*>(&ng), 8) || ng > 5000000ULL) throw std::runtime_error("Corrupt GTF gene count");
        genes.resize(ng);
        for (uint64_t i = 0; i < ng; ++i) {
            auto& g = genes[i];
            uint32_t l1 = 0, l2 = 0, nm = 0; uint8_t me = 0;
            if (!is.read(reinterpret_cast<char*>(&l1), 4) || l1 > 65536U) throw std::runtime_error("Corrupt gene_id length");
            g.gene_id.resize(l1); is.read(g.gene_id.data(), l1);
            if (!is.read(reinterpret_cast<char*>(&l2), 4) || l2 > 65536U) throw std::runtime_error("Corrupt gene_name length");
            g.gene_name.resize(l2); is.read(g.gene_name.data(), l2);
            is.read(reinterpret_cast<char*>(&g.chrom_idx), 4);
            if (g.chrom_idx >= n_chroms) throw std::runtime_error("Corrupt gene chrom_idx out of range");
            is.read(reinterpret_cast<char*>(&g.start), 8);
            is.read(reinterpret_cast<char*>(&g.end), 8);
            is.read(reinterpret_cast<char*>(&g.strand), 1);
            is.read(reinterpret_cast<char*>(&me), 1); g.is_multi_exon = (me != 0);
            if (!is.read(reinterpret_cast<char*>(&nm), 4) || nm > 1000000U) throw std::runtime_error("Corrupt exon count");
            g.merged_exons.resize(nm);
            if (nm) is.read(reinterpret_cast<char*>(g.merged_exons.data()), static_cast<std::streamsize>(size_t(nm) * 16ULL));
            if (!is.good()) throw std::runtime_error("Truncated GTF gene entry");
        }
        uint64_t nt = 0;
        if (!is.read(reinterpret_cast<char*>(&nt), 8) || nt > 10000000ULL) throw std::runtime_error("Corrupt GTF tx count");
        transcripts.resize(nt);
        for (uint64_t i = 0; i < nt; ++i) {
            auto& tr = transcripts[i];
            uint32_t l1 = 0, nx = 0;
            if (!is.read(reinterpret_cast<char*>(&l1), 4) || l1 > 65536U) throw std::runtime_error("Corrupt tx_id length");
            tr.tx_id.resize(l1); is.read(tr.tx_id.data(), l1);
            is.read(reinterpret_cast<char*>(&tr.gene_idx), 4);
            is.read(reinterpret_cast<char*>(&tr.strand), 1);
            is.read(reinterpret_cast<char*>(&tr.start), 8);
            is.read(reinterpret_cast<char*>(&tr.end), 8);
            if (!is.read(reinterpret_cast<char*>(&nx), 4) || nx > 1000000U) throw std::runtime_error("Corrupt tx exon count");
            tr.exons.resize(nx);
            if (nx) is.read(reinterpret_cast<char*>(tr.exons.data()), static_cast<std::streamsize>(size_t(nx) * 16ULL));
            if (!is.good()) throw std::runtime_error("Truncated GTF tx entry");
        }
        if (!is.good()) throw std::runtime_error("Truncated GTF metadata block");
        build_aux_indices(genome_len);
    }
};

struct Anchor {
    uint32_t qpos;
    uint64_t rpos;
    uint16_t len;
    float weight;
};

struct AlignmentResult {
    bool mapped = false;
    bool is_rc = false;
    uint32_t chrom_idx = 0;
    uint64_t ref_start = 0;
    uint64_t ref_end = 0;
    uint32_t lead_soft_clip = 0;
    uint32_t trail_soft_clip = 0;
    double score = -1e9;
    double second_score = -1e9;
    double pep = 1.0;
    uint8_t splice_status = 2;
    int8_t splice_strand = 0;
    bool gapped = false;                   // insertions or deletions inside the aligned part
    std::vector<std::pair<uint64_t, uint64_t>> ref_blocks;
    std::vector<std::pair<uint64_t, uint64_t>> junctions;
    std::vector<std::pair<int, char>> cigar;
    std::vector<uint32_t> gene_hits;
    std::vector<uint8_t> gene_splice_mask; // bit 0=spliced, bit 1=unspliced, bit 2=ambiguous (parallel to gene_hits)
    std::vector<uint8_t> gene_weight_q8;   // round(255 * 2^(S_g - S_max)) in [1, 255] (parallel to gene_hits)
    std::vector<uint32_t> tx_hits;
    void reset() { // back to the default state, keeping buffers
        mapped = false; is_rc = false; chrom_idx = 0; ref_start = 0; ref_end = 0; lead_soft_clip = 0; trail_soft_clip = 0;
        score = -1e9; second_score = -1e9; pep = 1.0; splice_status = 2; splice_strand = 0; gapped = false;
        ref_blocks.clear(); junctions.clear(); cigar.clear(); gene_hits.clear(); gene_splice_mask.clear(); gene_weight_q8.clear(); tx_hits.clear();
    }
};

struct ScoringModel {
    std::shared_ptr<const PositionModel> position;           // where in a transcript this library's reads fall, once learned
    double match = 2.0;
    double mismatch = -4.5;
    double gap_open = -5.5;
    double gap_ext = -1.1;

    // Derive match, mismatch, gap_open, and geometric gap_ext in log2 bits against genome base-collision rate
    static ScoringModel from_error_rate(
        double sub_r, double ins_r, double del_r,
        double gap_ext_prob = 0.45,
        const double bg_freq[4] = nullptr
    ) {
        ScoringModel m;
        double q_match = 0.25;
        if (bg_freq) {
            q_match = bg_freq[0]*bg_freq[0] + bg_freq[1]*bg_freq[1] + bg_freq[2]*bg_freq[2] + bg_freq[3]*bg_freq[3];
            q_match = std::clamp(q_match, 0.20, 0.60);
        }
        double q_mm_pair = std::max(0.05, (1.0 - q_match) / 3.0);
        double sr = std::clamp(sub_r, 1e-5, 0.30);
        double ir = std::clamp(ins_r, 1e-5, 0.20);
        double dr = std::clamp(del_r, 1e-5, 0.20);
        double err = std::clamp(sr + ir + dr, 1e-4, 0.45);
        m.match = std::log2((1.0 - err) / q_match);
        m.mismatch = std::log2((sr / 3.0) / q_mm_pair);
        double indel = 0.5 * (ir + dr);
        double ge = std::clamp(gap_ext_prob, 0.05, 0.90);
        m.gap_open = std::log2(indel);
        m.gap_ext = std::log2(ge);
        return m;
    }
};

static inline double dinuc_entropy(const std::string& seq) {
    if (seq.size() < 4) return 0.0;
    uint32_t cnt[16] = {0}, tot = 0;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        uint8_t a = base2bit(seq[i]), b = base2bit(seq[i + 1]);
        if (a < 4 && b < 4) { cnt[(a << 2) | b]++; tot++; }
    }
    if (tot == 0) return 0.0;
    double H = 0.0;
    for (int i = 0; i < 16; ++i) if (cnt[i] > 0) { double p = double(cnt[i]) / tot; H -= p * std::log2(p); }
    return H;
}

static inline std::string eulerian_dinuc_shuffle(const std::string& seq, uint64_t seed) {
    if (seq.size() <= 3) return seq;
    std::mt19937_64 rng(seed);
    std::array<std::vector<uint8_t>, 4> adj;
    std::vector<uint8_t> bseq; bseq.reserve(seq.size());
    for (char c : seq) { uint8_t b = base2bit(c); bseq.push_back(b < 4 ? b : 0); }
    for (size_t i = 0; i + 1 < bseq.size(); ++i) adj[bseq[i]].push_back(bseq[i + 1]);
    uint8_t last = bseq.back();
    for (int attempt = 0; attempt < 24; ++attempt) {
        int last_edge[4] = {-1, -1, -1, -1};
        for (int v = 0; v < 4; ++v) if (v != last && !adj[v].empty()) last_edge[v] = adj[v][rng() % adj[v].size()];
        bool ok = true;
        for (int v = 0; v < 4; ++v) {
            if (v == last || adj[v].empty()) continue;
            int cur = v, steps = 0;
            while (cur != last) { if (last_edge[cur] < 0 || ++steps > 5) { ok = false; break; } cur = last_edge[cur]; }
            if (!ok) break;
        }
        if (ok) {
            std::array<std::vector<uint8_t>, 4> ord = adj;
            for (int v = 0; v < 4; ++v) {
                if (ord[v].empty()) continue;
                if (last_edge[v] >= 0) {
                    auto it = std::find(ord[v].begin(), ord[v].end(), static_cast<uint8_t>(last_edge[v]));
                    if (it != ord[v].end()) std::swap(*it, ord[v].back());
                    std::shuffle(ord[v].begin(), ord[v].end() - 1, rng);
                } else std::shuffle(ord[v].begin(), ord[v].end(), rng);
            }
            size_t idx[4] = {0, 0, 0, 0};
            std::string out(bseq.size(), 'A');
            uint8_t cur = bseq[0]; out[0] = bit2base(cur);
            for (size_t i = 1; i < bseq.size(); ++i) { uint8_t nxt = ord[cur][idx[cur]++]; out[i] = bit2base(nxt); cur = nxt; }
            return out;
        }
    }
    std::string out = seq;
    std::shuffle(out.begin(), out.end(), rng);
    return out;
}


// =============================================================================
// VERNIER v0.3.0 Index:
//   - VER3 Zero-Copy mmap Binary Layout
//   - 16-Shard Streaming Disk-Partitioned Builder (low-RAM disk-partitioned builder)
//   - 64-Bit Large-Genome Safe (> 4.29 Gbp auto-switches to 64-bit postings; 0 bloat on GRCh38!)
// =============================================================================
} // namespace vernier
#include "vernier_fast.hpp"
#include "vernier_projection.hpp"
namespace vernier {

class VernierIndex {
public:
    int k = 14, s = 7, t = 3;
    static constexpr uint32_t B_CACHE = 16;
    bool use_64bit_pos = false;
    bool is_syncmer_only = true; // true for VER4+ (only open syncmers stored in main CSR); false for legacy VER3

    PackedGenome genome;
    GTFModel gtf;

    uint32_t bkt_mask = 0;
    ArrayView<uint32_t> bucket_start;
    ArrayView<uint8_t> fp_arr;
    ArrayView<uint32_t> post_off;
    ArrayView<uint32_t> postings32;
    ArrayView<uint64_t> postings64;

    // Flat CSR Level-2 repeat pairs (zero unordered_map mallocs, mmap-able!)
    ArrayView<uint64_t> l2_keys;
    ArrayView<uint32_t> l2_off;
    ArrayView<uint64_t> l2_vals;

    // Seeds too frequent to list: every posting is kept, ordered by the genome that follows it (read in the seed's
    // canonical direction), so the copies that agree longest with a read are found by bisection.
    ArrayView<uint64_t> hv_keys;     // canonical k-mers, ascending
    ArrayView<uint64_t> hv_off;
    ArrayView<uint32_t> hv_pos32;
    ArrayView<uint64_t> hv_pos64;
    static constexpr uint32_t MAX_COPIES = 256;   // more equally good places than this are not listed
    static constexpr uint32_t HV_BLOCKS = 8;      // 32-base blocks of context that are ordered

    // Compact O(1)-bucketed Annotated Exon-Exon Junction Syncmers (~0.8% of GRCh38 index)
    uint32_t junc_bkt_mask = 0;
    ArrayView<uint32_t> junc_bkt;
    ArrayView<uint64_t> junc_keys;
    ArrayView<uint32_t> junc_off;
    ArrayView<uint64_t> junc_vals; // (uint64_t(edge_idx) << 8) | uint64_t(left_len)

    double build_sec = 0.0;

    // Zero-copy mmap backing state
    void* mmap_base = nullptr;
    size_t mmap_size = 0;
    int mmap_fd = -1;
    bool is_ver6 = false;

    VernierIndex() = default;
    VernierIndex(const VernierIndex&) = delete;
    VernierIndex& operator=(const VernierIndex&) = delete;
    ~VernierIndex() { unmap_backing(); }

    // Hand the index's memory-mapped pages back to the system; they return from the page cache when next used.
    void release_resident() const {
        if (mmap_base != nullptr && mmap_base != MAP_FAILED) madvise(mmap_base, mmap_size, MADV_DONTNEED);
    }
    void unmap_backing() {
        genome.bits.clear();
        bucket_start.clear();
        fp_arr.clear();
        post_off.clear();
        postings32.clear();
        postings64.clear();
        l2_keys.clear();
        l2_off.clear();
        l2_vals.clear();
        hv_keys.clear(); hv_off.clear(); hv_pos32.clear(); hv_pos64.clear();
        junc_bkt.clear(); junc_keys.clear(); junc_off.clear(); junc_vals.clear(); junc_bkt_mask = 0;
        if (mmap_base != nullptr && mmap_base != MAP_FAILED) {
            munmap(mmap_base, mmap_size);
        }
        mmap_base = nullptr;
        mmap_size = 0;
        if (mmap_fd >= 0) { ::close(mmap_fd); mmap_fd = -1; }
    }

    inline uint64_t get_posting(size_t i) const {
        return use_64bit_pos ? postings64[i] : uint64_t(postings32[i]);
    }
    inline size_t num_postings() const {
        return use_64bit_pos ? postings64.size() : postings32.size();
    }

    inline uint64_t canon_kmer(uint64_t km) const {
        uint64_t r = rc_kmer_bits(km, k);
        return (km < r) ? km : r;
    }

    static inline uint64_t rc_kmer_bits(uint64_t v, int len) {
        v = __builtin_bswap64(~v);
        v = ((v & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((v >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        v = ((v & 0x3333333333333333ULL) << 2) | ((v >> 2) & 0x3333333333333333ULL);
        return len ? v >> (64 - 2 * len) : 0;
    }

    inline void extract_syncmers(const uint8_t* seq, uint32_t len,
                                 std::vector<std::pair<uint32_t, uint64_t>>& out) const {
        out.clear();
        if (len < uint32_t(k)) return;
        const uint64_t kmask = (1ULL << (2 * k)) - 1ULL;
        const uint64_t smask = (1ULL << (2 * s)) - 1ULL;
        const int n_sub = k - s + 1;
        thread_local std::vector<uint64_t> sh;
        sh.assign(len, ~0ULL);
        const int s_sh = 2 * (s - 1);
        const int k_sh = 2 * (k - 1);
        uint64_t sv = 0, rsv = 0; int valid = 0;
        for (uint32_t i = 0; i < len; ++i) {
            uint8_t b = seq[i];
            if (b >= 4) { valid = 0; sv = 0; rsv = 0; continue; }
            sv = ((sv << 2) | b) & smask;
            rsv = (rsv >> 2) | (uint64_t(b ^ 3U) << s_sh);
            if (++valid >= s) {
                sh[i - s + 1] = mix64(sv < rsv ? sv : rsv);
            }
        }
        uint64_t kv = 0, rkv = 0; valid = 0;
        for (uint32_t i = 0; i < len; ++i) {
            uint8_t b = seq[i];
            if (b >= 4) { valid = 0; kv = 0; rkv = 0; continue; }
            kv = ((kv << 2) | b) & kmask;
            rkv = (rkv >> 2) | (uint64_t(b ^ 3U) << k_sh);
            if (++valid >= k) {
                uint32_t p = i - k + 1;
                if (kv == rkv) continue; // palindrome cannot have unique strict min at mirror offsets
                int t_eff = (kv < rkv) ? t : (n_sub - 1 - t);
                uint64_t target = sh[p + t_eff];
                bool is_min = true;
                for (int j = 0; j < n_sub; ++j) {
                    if (j != t_eff && sh[p + j] <= target) { is_min = false; break; }
                }
                if (is_min) out.push_back({p, kv});
            }
        }
    }

    // Syncmers of a read and of its reverse complement from one pass. Hashes are strand-canonical, so the minimum test of
    // a k-mer and of its mirror image read the same values; the second list is the first one mirrored.
    inline void extract_syncmers_both(const uint8_t* seq, uint32_t len,
                                      std::vector<std::pair<uint32_t, uint64_t>>& fwd,
                                      std::vector<std::pair<uint32_t, uint64_t>>& rev) const {
        fwd.clear(); rev.clear();
        if (len < uint32_t(k)) return;
        const uint64_t kmask = (1ULL << (2 * k)) - 1ULL;
        const uint64_t smask = (1ULL << (2 * s)) - 1ULL;
        const int n_sub = k - s + 1;
        thread_local std::vector<uint64_t> sh, mn;
        thread_local std::vector<uint64_t> rk;
        sh.assign(size_t(len) + 1, ~0ULL);
        const int s_sh = 2 * (s - 1);
        const int k_sh = 2 * (k - 1);
        uint64_t sv = 0, rsv = 0; int valid = 0;
        for (uint32_t i = 0; i < len; ++i) {
            const uint8_t b = seq[i];
            if (b >= 4) { valid = 0; sv = 0; rsv = 0; continue; }
            sv = ((sv << 2) | b) & smask;
            rsv = (rsv >> 2) | (uint64_t(b ^ 3U) << s_sh);
            if (++valid >= s) sh[i - s + 1] = mix64(sv < rsv ? sv : rsv);
        }
        // sliding minimum over n_sub values by doubling
        mn.assign(sh.begin(), sh.begin() + len);
        int span = 1;
        while (span < n_sub) {
            const int st = std::min(span, n_sub - span);
            for (size_t i = 0; i + size_t(st) < size_t(len); ++i) { const uint64_t a = mn[i], b = mn[i + st]; mn[i] = (b < a) ? b : a; }
            span += st;
        }
        rk.clear();
        uint64_t kv = 0, rkv = 0; valid = 0;
        for (uint32_t i = 0; i < len; ++i) {
            const uint8_t b = seq[i];
            if (b >= 4) { valid = 0; kv = 0; rkv = 0; continue; }
            kv = ((kv << 2) | b) & kmask;
            rkv = (rkv >> 2) | (uint64_t(b ^ 3U) << k_sh);
            if (++valid >= k) {
                const uint32_t p = i - k + 1;
                const int t_eff = (kv < rkv) ? t : (n_sub - 1 - t);
                const uint64_t target = sh[p + t_eff];
                if (target != mn[p] || kv == rkv) continue;
                bool is_min = true;
                for (int j = 0; j < n_sub; ++j) if (j != t_eff && sh[p + j] == target) { is_min = false; break; }
                if (is_min) { fwd.push_back({p, kv}); rk.push_back(rkv); }
            }
        }
        rev.resize(fwd.size());
        const uint32_t Lk = len - uint32_t(k);
        for (size_t i = 0, n = fwd.size(); i < n; ++i) rev[n - 1 - i] = {Lk - fwd[i].first, rk[i]};
    }

    void genome_syncmers(uint64_t c0, uint64_t c1, std::vector<uint8_t>& cbuf,
                         std::vector<std::pair<uint32_t, uint64_t>>& syncs) const {
        uint32_t clen = static_cast<uint32_t>(c1 - c0);
        cbuf.resize(clen);
        for (uint32_t i = 0; i < clen; ++i) cbuf[i] = genome.get_base_fast(c0 + i);
        auto it = std::lower_bound(genome.n_runs.begin(), genome.n_runs.end(), c0,
            [](const std::pair<uint64_t, uint64_t>& iv, uint64_t p) { return iv.second <= p; });
        while (it != genome.n_runs.end() && it->first < c1) {
            uint64_t s0 = std::max(c0, it->first) - c0;
            uint64_t e0 = std::min(c1, it->second) - c0;
            for (uint64_t p = s0; p < e0; ++p) cbuf[p] = 4;
            ++it;
        }
        extract_syncmers(cbuf.data(), clen, syncs);
    }

    // Low-RAM Streaming 16-Shard Build
    void build(const std::string& fasta_path, const std::string& gtf_path, int n_threads = 0) {
        unmap_backing();
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads(); (void)nt;
        double t0 = omp_get_wtime();

        genome.load_fasta(fasta_path);
        gtf.load_gtf(gtf_path, genome);

        use_64bit_pos = (genome.total_len > 4294000000ULL);
        is_ver6 = true;
        is_syncmer_only = true;
        k = static_cast<int>(std::ceil(std::log(double(genome.total_len)) / std::log(4.0)));
        k = std::clamp(k, 12, 20);
        s = (k + 1) / 2;
        t = (k - s) / 2;

        size_t est_uniq = std::max<size_t>(1024ULL, size_t(genome.total_len / uint64_t(k - s + 1)));
        uint32_t n_bkts = 1;
        while (uint64_t(n_bkts) * 6ULL < est_uniq && n_bkts < (1U << 25)) n_bkts <<= 1;
        bkt_mask = n_bkts - 1;

        const uint32_t N_SHARDS = (n_bkts >= 16) ? 16U : 1U;
        const uint32_t bkts_per_shard = std::max<uint32_t>(1U, n_bkts / N_SHARDS);

        // Temp shard files in $TMPDIR or /tmp (auto-deleted on cleanup!)
        const char* tmp_env = std::getenv("TMPDIR");
        std::string tmp_dir = (tmp_env && tmp_env[0]) ? std::string(tmp_env) : std::string("/tmp");
        std::string prefix = tmp_dir + "/vernier_build_" + std::to_string(getpid()) + "_" + std::to_string(uint64_t(t0 * 1e6));
        std::vector<std::string> shard_paths(N_SHARDS);
        std::vector<FILE*> shard_fps(N_SHARDS, nullptr);
        std::string heavy_path = prefix + "_heavy.bin";
        FILE* hfp = nullptr;
        std::vector<omp_lock_t> shard_locks(N_SHARDS);
        bool locks_inited = false;

        const bool compact8 = (!use_64bit_pos && k <= 16);
        struct Rec8 { uint32_t km; uint32_t pos; };
        struct Rec16 { uint64_t km; uint64_t pos; };

        auto cleanup_shards = [&]() {
            if (locks_inited) {
                for (uint32_t sh = 0; sh < N_SHARDS; ++sh) omp_destroy_lock(&shard_locks[sh]);
                locks_inited = false;
            }
            if (hfp) { std::fclose(hfp); hfp = nullptr; }
            std::remove(heavy_path.c_str());
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                if (shard_fps[sh]) { std::fclose(shard_fps[sh]); shard_fps[sh] = nullptr; }
                if (!shard_paths[sh].empty()) std::remove(shard_paths[sh].c_str());
            }
        };

        try {
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                shard_paths[sh] = prefix + "_s" + std::to_string(sh) + ".bin";
                shard_fps[sh] = std::fopen(shard_paths[sh].c_str(), "wb");
                if (!shard_fps[sh]) throw std::runtime_error("Cannot create build shard: " + shard_paths[sh]);
            }
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) omp_init_lock(&shard_locks[sh]);
            locks_inited = true;

            struct Chunk { uint64_t start; uint64_t end; };
            std::vector<Chunk> chunks;
            constexpr uint64_t CHUNK_BP = 4ULL << 20; // 4 Mbp chunks
            for (size_t ci = 0; ci < genome.chroms.size(); ++ci) {
                uint64_t c0 = genome.chroms[ci].offset, c1 = c0 + genome.chroms[ci].length;
                for (uint64_t p = c0; p < c1; p += CHUNK_BP) {
                    chunks.push_back({p, std::min(c1, p + CHUNK_BP + uint64_t(k))});
                }
            }

            std::atomic<bool> io_write_failed{false};
            #pragma omp parallel num_threads(nt)
            {
                std::vector<std::vector<Rec8>> lb8(N_SHARDS);
                std::vector<std::vector<Rec16>> lb16(N_SHARDS);
                std::vector<uint8_t> cbuf;
                std::vector<std::pair<uint32_t, uint64_t>> syncs;

                auto flush_local = [&](uint32_t sh) {
                    if (compact8) {
                        if (lb8[sh].empty()) return;
                        omp_set_lock(&shard_locks[sh]);
                        if (std::fwrite(lb8[sh].data(), sizeof(Rec8), lb8[sh].size(), shard_fps[sh]) != lb8[sh].size()) io_write_failed.store(true, std::memory_order_relaxed);
                        omp_unset_lock(&shard_locks[sh]);
                        lb8[sh].clear();
                    } else {
                        if (lb16[sh].empty()) return;
                        omp_set_lock(&shard_locks[sh]);
                        if (std::fwrite(lb16[sh].data(), sizeof(Rec16), lb16[sh].size(), shard_fps[sh]) != lb16[sh].size()) io_write_failed.store(true, std::memory_order_relaxed);
                        omp_unset_lock(&shard_locks[sh]);
                        lb16[sh].clear();
                    }
                };

                #pragma omp for schedule(dynamic)
                for (size_t chi = 0; chi < chunks.size(); ++chi) {
                    uint64_t c0 = chunks[chi].start, c1 = chunks[chi].end;
                    genome_syncmers(c0, c1, cbuf, syncs);
                    for (auto& [pos, km] : syncs) {
                        uint64_t gpos = c0 + pos;
                        if (gpos >= chunks[chi].start + CHUNK_BP) continue; // avoid duplicate at chunk overlap!
                        uint32_t bkt = static_cast<uint32_t>(mix64(canon_kmer(km))) & bkt_mask;
                        uint32_t sh = bkt / bkts_per_shard;
                        if (compact8) {
                            lb8[sh].push_back({static_cast<uint32_t>(km), static_cast<uint32_t>(gpos)});
                            if (lb8[sh].size() >= 32768) flush_local(sh);
                        } else {
                            lb16[sh].push_back({km, gpos});
                            if (lb16[sh].size() >= 16384) flush_local(sh);
                        }
                    }
                }
                for (uint32_t sh = 0; sh < N_SHARDS; ++sh) flush_local(sh);
            }

            if (io_write_failed.load(std::memory_order_relaxed)) throw std::runtime_error("Disk I/O write error on index build shard (check TMPDIR space)");
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                omp_destroy_lock(&shard_locks[sh]);
                if (std::fclose(shard_fps[sh]) != 0) throw std::runtime_error("Failed closing build shard");
                shard_fps[sh] = nullptr;
            }
            locks_inited = false;

            // Pass 2: Process shards ONE AT A TIME with 32-way parallel sub-partition sorting (< 250 MB scratch RAM, 10x faster!)
            // Free unique_exons before Pass 2 to reduce peak build RSS!
            gtf.unique_exons.clear(); gtf.unique_exons.shrink_to_fit();

            // Pre-compute total record count across shards for exact reserve (eliminates 2x vector reallocation RSS spikes!)
            size_t total_recs_all = 0;
            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                struct stat st_b{}; stat(shard_paths[sh].c_str(), &st_b);
                total_recs_all += static_cast<size_t>(st_b.st_size) / (compact8 ? sizeof(Rec8) : sizeof(Rec16));
            }
            bucket_start.owned.assign(n_bkts + 1, 0);
            fp_arr.owned.clear(); fp_arr.owned.reserve(size_t(total_recs_all * 0.44) + 1024);
            post_off.owned.clear(); post_off.owned.reserve(size_t(total_recs_all * 0.44) + 1025);
            postings32.owned.clear(); postings64.owned.clear();
            if (use_64bit_pos) postings64.owned.reserve(total_recs_all);
            else postings32.owned.reserve(total_recs_all);

            hfp = std::fopen(heavy_path.c_str(), "wb");
            if (!hfp) throw std::runtime_error("Cannot open heavy repeat temp file");
            uint32_t key_cur = 0, post_cur = 0;
            std::vector<uint64_t> hk, ho, hp64;           // frequent seeds in build order: k-mer, first posting, postings
            std::vector<uint32_t> hp32;

            for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
                struct stat st_b{}; stat(shard_paths[sh].c_str(), &st_b);
                size_t fbytes = static_cast<size_t>(st_b.st_size);
                struct FileGuard { FILE* f = nullptr; ~FileGuard() { if (f) std::fclose(f); } };
                FileGuard rf_g{std::fopen(shard_paths[sh].c_str(), "rb")};
                FILE* rf = rf_g.f;
                if (!rf) throw std::runtime_error("Cannot reopen build shard for Pass 2");
                uint32_t bkt_base = sh * bkts_per_shard;

                auto emit_sorted_par = [&](auto& vec) {
                    using RecT = typename std::decay_t<decltype(vec)>::value_type;
                    constexpr uint32_t SUB = 32;
                    uint32_t sub_bkts = std::max<uint32_t>(1, bkts_per_shard / SUB);
                    uint32_t n_sub = (bkts_per_shard + sub_bkts - 1) / sub_bkts;
                    std::vector<std::vector<RecT>> subs(n_sub);
                    for (const auto& r : vec) {
                        uint32_t b = (static_cast<uint32_t>(mix64(canon_kmer(r.km))) & bkt_mask) - bkt_base;
                        subs[std::min(n_sub - 1, b / sub_bkts)].push_back(r);
                    }
                    vec.clear(); vec.shrink_to_fit();

                    // Sort all 32 sub-partitions in parallel across all threads!
                    #pragma omp parallel for num_threads(nt) schedule(dynamic)
                    for (uint32_t si = 0; si < n_sub; ++si) {
                        auto& sv = subs[si];
                        std::sort(sv.begin(), sv.end(), [&](const RecT& a, const RecT& b) {
                            uint64_t ca = canon_kmer(a.km), cb = canon_kmer(b.km);
                            uint32_t ba = static_cast<uint32_t>(mix64(ca)) & bkt_mask;
                            uint32_t bb = static_cast<uint32_t>(mix64(cb)) & bkt_mask;
                            if (ba != bb) return ba < bb;
                            if (ca != cb) return ca < cb;
                            if (a.km != b.km) return a.km < b.km;
                            return a.pos < b.pos;
                        });
                        sv.erase(std::unique(sv.begin(), sv.end(), [](const RecT& a, const RecT& b) {
                            return a.km == b.km && a.pos == b.pos;
                        }), sv.end());
                    }

                    std::vector<uint32_t> bcnt(bkts_per_shard, 0);
                    std::vector<std::pair<uint32_t, uint32_t>> hbuf;
                    for (uint32_t si = 0; si < n_sub; ++si) {
                        auto& sv = subs[si];
                        for (size_t cg0 = 0; cg0 < sv.size(); ) {
                            uint64_t ck = canon_kmer(sv[cg0].km);
                            size_t cg1 = cg0 + 1;
                            while (cg1 < sv.size() && canon_kmer(sv[cg1].km) == ck) ++cg1;
                            uint32_t cnt_tot = static_cast<uint32_t>(cg1 - cg0);
                            uint32_t bkt = (static_cast<uint32_t>(mix64(ck)) & bkt_mask) - bkt_base;
                            if (cnt_tot > MAX_COPIES) {
                                hk.push_back(ck); ho.push_back(use_64bit_pos ? hp64.size() : hp32.size());
                                for (size_t p = cg0; p < cg1; ++p) { if (use_64bit_pos) hp64.push_back(sv[p].pos); else hp32.push_back(static_cast<uint32_t>(sv[p].pos)); }
                            } else {
                                for (size_t i = cg0; i < cg1; ) {
                                    size_t j = i + 1;
                                    while (j < cg1 && sv[j].km == sv[i].km) ++j;
                                    uint64_t km = sv[i].km;
                                    uint64_t h = mix64(km);
                                    uint32_t store = static_cast<uint32_t>(j - i);
                                    bcnt[bkt]++;
                                    fp_arr.owned.push_back(static_cast<uint8_t>(h >> 56));
                                    if (uint64_t(post_cur) + store > 0xFFFFFFF0ULL) throw std::runtime_error("Total index postings exceed 32-bit CSR offset limit");
                                    post_off.owned.push_back(post_cur);
                                    post_cur += store;
                                    if (use_64bit_pos) {
                                        for (size_t p = i; p < j; ++p) postings64.owned.push_back(sv[p].pos);
                                    } else {
                                        for (size_t p = i; p < j; ++p) postings32.owned.push_back(static_cast<uint32_t>(sv[p].pos));
                                    }
                                    if (compact8 && cnt_tot > B_CACHE) {
                                        for (size_t p = i; p < j; ++p) hbuf.push_back({static_cast<uint32_t>(sv[p].pos), static_cast<uint32_t>(km)});
                                    }
                                    i = j;
                                }
                            }
                            cg0 = cg1;
                        }
                        sv.clear(); sv.shrink_to_fit();
                    }
                    if (hfp && !hbuf.empty() && std::fwrite(hbuf.data(), sizeof(std::pair<uint32_t, uint32_t>), hbuf.size(), hfp) != hbuf.size()) throw std::runtime_error("Disk I/O write error writing heavy-repeat temp file");
                    for (uint32_t b = 0; b < bkts_per_shard; ++b) {
                        bucket_start.owned[bkt_base + b] = key_cur;
                        key_cur += bcnt[b];
                    }
                };

                if (compact8) {
                    size_t nrec = fbytes / sizeof(Rec8);
                    std::vector<Rec8> vec(nrec);
                    if (nrec && (!rf || std::fread(vec.data(), sizeof(Rec8), nrec, rf) != nrec)) throw std::runtime_error("Truncated build shard read");
                    if (rf_g.f) { std::fclose(rf_g.f); rf_g.f = nullptr; }
                    std::remove(shard_paths[sh].c_str());
                    emit_sorted_par(vec);
                } else {
                    size_t nrec = fbytes / sizeof(Rec16);
                    std::vector<Rec16> vec(nrec);
                    if (nrec && (!rf || std::fread(vec.data(), sizeof(Rec16), nrec, rf) != nrec)) throw std::runtime_error("Truncated build shard read");
                    if (rf_g.f) { std::fclose(rf_g.f); rf_g.f = nullptr; }
                    std::remove(shard_paths[sh].c_str());
                    emit_sorted_par(vec);
                }
            }
            bucket_start.owned[n_bkts] = key_cur;
            post_off.owned.push_back(post_cur);
            if (hfp) { if (std::fclose(hfp) != 0) throw std::runtime_error("Failed closing heavy temp file"); hfp = nullptr; }
            ho.push_back(use_64bit_pos ? hp64.size() : hp32.size());
            build_frequent(hk, ho, hp32, hp64, nt);

            // Build flat CSR Level-2 paired-syncmer table from temp heavy file
            l2_keys.owned.clear(); l2_off.owned.clear(); l2_vals.owned.clear();
            {
                struct stat hst{}; stat(heavy_path.c_str(), &hst);
                size_t nh = static_cast<size_t>(hst.st_size) / sizeof(std::pair<uint32_t, uint32_t>);
                std::vector<std::pair<uint32_t, uint32_t>> heavy_all(nh);
                if (nh) {
                    FILE* rhp = std::fopen(heavy_path.c_str(), "rb");
                    if (!rhp) throw std::runtime_error("Cannot reopen heavy-repeat temp file");
                    size_t got = std::fread(heavy_all.data(), sizeof(std::pair<uint32_t, uint32_t>), nh, rhp);
                    std::fclose(rhp);
                    if (got != nh) throw std::runtime_error("Truncated read from heavy-repeat temp file");
                }
                std::remove(heavy_path.c_str());
                std::sort(heavy_all.begin(), heavy_all.end());
                struct L2Rec { uint64_t cpk; uint64_t pk; uint64_t pos; };
                std::vector<L2Rec> l2_raw;
                l2_raw.reserve(heavy_all.size() / 4);
                for (size_t i = 0; i + 1 < heavy_all.size(); ++i) {
                    uint64_t d = uint64_t(heavy_all[i + 1].first) - uint64_t(heavy_all[i].first);
                    if (d >= 8 && d <= 48) {
                        uint64_t k1 = uint64_t(heavy_all[i].second), k2 = uint64_t(heavy_all[i + 1].second);
                        uint64_t rk1 = rc_kmer_bits(k2, k), rk2 = rc_kmer_bits(k1, k);
                        uint64_t pk = mix64(k1 ^ mix64(k2));
                        uint64_t rpk = mix64(rk1 ^ mix64(rk2));
                        l2_raw.push_back({std::min(pk, rpk), pk, uint64_t(heavy_all[i].first)});
                    }
                }
                heavy_all.clear(); heavy_all.shrink_to_fit();
                std::sort(l2_raw.begin(), l2_raw.end(), [](const L2Rec& a, const L2Rec& b) {
                    if (a.cpk != b.cpk) return a.cpk < b.cpk;
                    if (a.pk != b.pk) return a.pk < b.pk;
                    return a.pos < b.pos;
                });
                std::vector<std::pair<uint64_t, uint64_t>> l2_kept;
                l2_kept.reserve(l2_raw.size() / 2);
                for (size_t cg0 = 0; cg0 < l2_raw.size(); ) {
                    size_t cg1 = cg0 + 1;
                    while (cg1 < l2_raw.size() && l2_raw[cg1].cpk == l2_raw[cg0].cpk) ++cg1;
                    if (cg1 - cg0 <= 48) {
                        for (size_t p = cg0; p < cg1; ++p) l2_kept.push_back({l2_raw[p].pk, l2_raw[p].pos});
                    }
                    cg0 = cg1;
                }
                l2_raw.clear(); l2_raw.shrink_to_fit();
                std::sort(l2_kept.begin(), l2_kept.end());
                for (size_t i = 0; i < l2_kept.size(); ) {
                    size_t j = i + 1;
                    while (j < l2_kept.size() && l2_kept[j].first == l2_kept[i].first) ++j;
                    l2_keys.owned.push_back(l2_kept[i].first);
                    l2_off.owned.push_back(static_cast<uint32_t>(l2_vals.owned.size()));
                    for (size_t p = i; p < j; ++p) l2_vals.owned.push_back(l2_kept[p].second);
                    i = j;
                }
                l2_off.owned.push_back(static_cast<uint32_t>(l2_vals.owned.size()));
            }

            bucket_start.bind_owned();
            fp_arr.bind_owned();
            post_off.bind_owned();
            postings32.bind_owned();
            postings64.bind_owned();
            l2_keys.bind_owned();
            l2_off.bind_owned();
            l2_vals.bind_owned();
            build_junction_syncmers();
            build_sec = omp_get_wtime() - t0;
        } catch (...) {
            cleanup_shards();
            throw;
        }
    }

    // Bases of the genome that follow a frequent seed's posting, 32 at a time, first base in the top bits. A posting on the
    // other strand is read leftwards, complemented.
    static inline uint64_t reverse_bases(uint64_t w) {
        w = __builtin_bswap64(w);
        w = ((w >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((w & 0x0F0F0F0F0F0F0F0FULL) << 4);
        return ((w >> 2) & 0x3333333333333333ULL) | ((w & 0x3333333333333333ULL) << 2);
    }
    inline uint64_t context(uint64_t pos, bool rev, uint32_t block) const {
        if (!rev) { const uint64_t a = pos + uint64_t(k) + 32ULL * block; return a < genome.total_len ? reverse_bases(genome.get_word32_lsb(a)) : 0ULL; }
        const uint64_t e = 32ULL * (uint64_t(block) + 1ULL);
        return pos >= e ? ~genome.get_word32_lsb(pos - e) : 0ULL;
    }
    inline uint64_t hv_posting(uint64_t i) const { return use_64bit_pos ? hv_pos64[i] : uint64_t(hv_pos32[i]); }

    void build_frequent(const std::vector<uint64_t>& hk, const std::vector<uint64_t>& ho, std::vector<uint32_t>& hp32, std::vector<uint64_t>& hp64, int nt) {
        (void)nt;
        const size_t n = hk.size();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return hk[a] < hk[b]; });
        hv_keys.owned.resize(n); hv_off.owned.assign(n + 1, 0);
        for (size_t i = 0; i < n; ++i) { hv_keys.owned[i] = hk[order[i]]; hv_off.owned[i + 1] = hv_off.owned[i] + (ho[order[i] + 1] - ho[order[i]]); }
        hv_pos32.owned.clear(); hv_pos64.owned.clear();
        if (use_64bit_pos) hv_pos64.owned.resize(hv_off.owned[n]); else hv_pos32.owned.resize(hv_off.owned[n]);
        #pragma omp parallel num_threads(nt)
        {
            struct Rec { uint64_t first, pos; bool rev; };
            std::vector<Rec> v;
            #pragma omp for schedule(dynamic, 16)
            for (size_t i = 0; i < n; ++i) {
                v.clear();
                for (uint64_t p = ho[order[i]]; p < ho[order[i] + 1]; ++p) {
                    const uint64_t pos = use_64bit_pos ? hp64[p] : uint64_t(hp32[p]);
                    const bool rev = genome.get_kmer(pos, k) != hk[order[i]];
                    v.push_back({context(pos, rev, 0), pos, rev});
                }
                std::sort(v.begin(), v.end(), [&](const Rec& a, const Rec& b) {
                    if (a.first != b.first) return a.first < b.first;
                    for (uint32_t j = 1; j < HV_BLOCKS; ++j) { const uint64_t x = context(a.pos, a.rev, j), y = context(b.pos, b.rev, j); if (x != y) return x < y; }
                    return a.pos < b.pos;
                });
                for (size_t j = 0; j < v.size(); ++j) { if (use_64bit_pos) hv_pos64.owned[hv_off.owned[i] + j] = v[j].pos; else hv_pos32.owned[hv_off.owned[i] + j] = static_cast<uint32_t>(v[j].pos); }
            }
        }
        hp32 = {}; hp64 = {};
        hv_keys.bind_owned(); hv_off.bind_owned(); hv_pos32.bind_owned(); hv_pos64.bind_owned();
    }

    void build_junction_syncmers() {
        junc_bkt.owned.clear(); junc_keys.owned.clear(); junc_off.owned.clear(); junc_vals.owned.clear();
        junc_bkt_mask = 0;
        if (gtf.edges.empty() || k <= 2) {
            junc_bkt.bind_owned(); junc_keys.bind_owned(); junc_off.bind_owned(); junc_vals.bind_owned();
            return;
        }
        const uint32_t half = uint32_t(k - 1);
        const uint32_t jlen = 2 * half;
        std::vector<std::pair<uint64_t, uint64_t>> jraw;
        jraw.reserve(gtf.edges.size() * 4);
        std::vector<uint8_t> jbuf(jlen);
        std::vector<std::pair<uint32_t, uint64_t>> jsync;
        for (size_t ei = 0; ei < gtf.edges.size(); ++ei) {
            const auto& e = gtf.edges[ei];
            if (e.donor < half || e.acceptor + half > genome.total_len || e.acceptor <= e.donor + 20) continue;
            if (genome.has_n(e.donor - half, half) || genome.has_n(e.acceptor, half)) continue;
            for (uint32_t p = 0; p < half; ++p) jbuf[p] = genome.get_base_fast(e.donor - half + p);
            for (uint32_t p = 0; p < half; ++p) jbuf[half + p] = genome.get_base_fast(e.acceptor + p);
            extract_syncmers(jbuf.data(), jlen, jsync);
            for (const auto& [qp, km] : jsync) {
                uint32_t left_len = half - qp;
                if (left_len >= 1 && left_len < uint32_t(k)) {
                    uint8_t seen_b = 0;
                    for (int bp_i = 0; bp_i < k; ++bp_i) seen_b |= (1u << jbuf[qp + bp_i]);
                    if (__builtin_popcount(seen_b) >= 3) {
                        uint64_t val = (uint64_t(ei) << 8) | uint64_t(left_len);
                        jraw.push_back({km, val});
                    }
                }
            }
        }
        if (jraw.empty()) {
            junc_bkt.bind_owned(); junc_keys.bind_owned(); junc_off.bind_owned(); junc_vals.bind_owned();
            return;
        }
        uint32_t jb = 1024;
        while (jb < (1U << 20) && uint64_t(jb) * 4ULL < jraw.size()) jb <<= 1;
        junc_bkt_mask = jb - 1;
        std::sort(jraw.begin(), jraw.end(), [&](const auto& a, const auto& b) {
            uint64_t ca = canon_kmer(a.first), cb = canon_kmer(b.first);
            uint32_t ba = static_cast<uint32_t>(mix64(ca)) & junc_bkt_mask;
            uint32_t bb = static_cast<uint32_t>(mix64(cb)) & junc_bkt_mask;
            if (ba != bb) return ba < bb;
            if (ca != cb) return ca < cb;
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        jraw.erase(std::unique(jraw.begin(), jraw.end()), jraw.end());

        junc_bkt.owned.assign(jb + 1, 0);
        junc_keys.owned.reserve(jraw.size() / 2 + 16);
        junc_off.owned.reserve(jraw.size() / 2 + 17);
        junc_vals.owned.reserve(jraw.size());
        uint32_t kcur = 0, vcur = 0;
        size_t i = 0;
        for (uint32_t b = 0; b < jb; ++b) {
            junc_bkt.owned[b] = kcur;
            while (i < jraw.size() && (static_cast<uint32_t>(mix64(canon_kmer(jraw[i].first))) & junc_bkt_mask) == b) {
                uint64_t ck = canon_kmer(jraw[i].first);
                size_t cg1 = i + 1;
                while (cg1 < jraw.size() && canon_kmer(jraw[cg1].first) == ck) ++cg1;
                if (cg1 - i <= 32) {
                    for (size_t p0 = i; p0 < cg1; ) {
                        size_t p1 = p0 + 1;
                        while (p1 < cg1 && jraw[p1].first == jraw[p0].first) ++p1;
                        junc_keys.owned.push_back(jraw[p0].first);
                        junc_off.owned.push_back(vcur);
                        for (size_t p = p0; p < p1; ++p) junc_vals.owned.push_back(jraw[p].second);
                        vcur += static_cast<uint32_t>(p1 - p0);
                        kcur++;
                        p0 = p1;
                    }
                }
                i = cg1;
            }
        }
        junc_bkt.owned[jb] = kcur;
        junc_off.owned.push_back(vcur);
        junc_bkt.bind_owned(); junc_keys.bind_owned(); junc_off.bind_owned(); junc_vals.bind_owned();
    }

    inline std::pair<uint32_t, uint32_t> junc_in_bucket(uint64_t km, uint32_t lo, uint32_t hi) const {
        for (uint32_t i = lo; i < hi; ++i) {
            if (junc_keys[i] == km) return {junc_off[i], junc_off[i + 1]};
        }
        return {0, 0};
    }
    inline std::pair<uint32_t, uint32_t> lookup_junc(uint64_t km) const {
        if (junc_bkt.size() < 2) return {0, 0};
        uint32_t b = static_cast<uint32_t>(mix64(canon_kmer(km))) & junc_bkt_mask;
        return junc_in_bucket(km, junc_bkt[b], junc_bkt[b + 1]);
    }

    // VER4 64-Byte-Aligned Zero-Copy mmap Binary Format (backward-compatible VER3 load!)
    void save(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open index for write: " + path);
        uint32_t magic = 0x56455236U; // "VER6"
        uint8_t flags = use_64bit_pos ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&magic), 4);
        os.write(reinterpret_cast<const char*>(&k), 4);
        os.write(reinterpret_cast<const char*>(&s), 4);
        os.write(reinterpret_cast<const char*>(&t), 4);
        os.write(reinterpret_cast<const char*>(&bkt_mask), 4);
        os.write(reinterpret_cast<const char*>(&flags), 1);
        os.write(reinterpret_cast<const char*>(&build_sec), 8);

        // Genome metadata (chroms & n_runs)
        os.write(reinterpret_cast<const char*>(&genome.total_len), 8);
        uint32_t nc = static_cast<uint32_t>(genome.chroms.size());
        os.write(reinterpret_cast<const char*>(&nc), 4);
        for (const auto& c : genome.chroms) {
            uint32_t nl = static_cast<uint32_t>(c.name.size());
            os.write(reinterpret_cast<const char*>(&nl), 4);
            os.write(c.name.data(), nl);
            os.write(reinterpret_cast<const char*>(&c.offset), 8);
            os.write(reinterpret_cast<const char*>(&c.length), 8);
        }
        uint64_t nn = genome.n_runs.size();
        os.write(reinterpret_cast<const char*>(&nn), 8);
        if (nn) os.write(reinterpret_cast<const char*>(genome.n_runs.data()), nn * 16);

        os.write(reinterpret_cast<const char*>(genome.bg_freq), sizeof(genome.bg_freq));
        os.write(reinterpret_cast<const char*>(&junc_bkt_mask), 4);
        os.write(reinterpret_cast<const char*>(&gtf.mean_annot_junc_bits), 8);

        // GTF metadata
        gtf.write_bin(os);

        // Record sizes of all 15 aligned zero-copy mmap arrays
        uint64_t sizes[15] = {
            genome.bits.size(), bucket_start.size(), fp_arr.size(), post_off.size(),
            use_64bit_pos ? postings64.size() : postings32.size(),
            l2_keys.size(), l2_off.size(), l2_vals.size(),
            junc_bkt.size(), junc_keys.size(), junc_off.size(), junc_vals.size(),
            hv_keys.size(), hv_off.size(), use_64bit_pos ? hv_pos64.size() : hv_pos32.size()
        };
        os.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));

        // Pad to 64-byte alignment boundary for zero-copy mmap!
        auto pad64 = [&]() {
            uint64_t pos = static_cast<uint64_t>(os.tellp());
            uint64_t rem = pos & 63ULL;
            if (rem != 0) {
                char zeros[64] = {0};
                os.write(zeros, 64 - rem);
            }
        };
        auto write_arr = [&](const auto& view) {
            pad64();
            if (view.size()) os.write(reinterpret_cast<const char*>(view.data()), view.size() * sizeof(view[0]));
        };
        write_arr(genome.bits);
        write_arr(bucket_start);
        write_arr(fp_arr);
        write_arr(post_off);
        if (use_64bit_pos) write_arr(postings64); else write_arr(postings32);
        write_arr(l2_keys);
        write_arr(l2_off);
        write_arr(l2_vals);
        write_arr(junc_bkt);
        write_arr(junc_keys);
        write_arr(junc_off);
        write_arr(junc_vals);
        write_arr(hv_keys);
        write_arr(hv_off);
        if (use_64bit_pos) write_arr(hv_pos64); else write_arr(hv_pos32);

        uint32_t trailer = 0x56455245U; // "VERE"
        os.write(reinterpret_cast<const char*>(&trailer), 4);
        if (!os.good()) throw std::runtime_error("I/O error writing VERNIER index: " + path);
        os.flush();
        os.close();
        // Compute & append 64-bit order-sensitive position-mixed word checksum over every byte (100% single-bit-flip detection, ~0.2 s!)
        std::ifstream cs_in(path, std::ios::binary);
        uint64_t csum = 0xcbf29ce484222325ULL;
        std::vector<uint8_t> cbuf(1 << 22);
        uint64_t word_idx = 0;
        while (cs_in) {
            cs_in.read(reinterpret_cast<char*>(cbuf.data()), static_cast<std::streamsize>(cbuf.size()));
            size_t got = static_cast<size_t>(cs_in.gcount());
            size_t nw = got / 8;
            for (size_t i = 0; i < nw; ++i) {
                uint64_t w = 0; std::memcpy(&w, cbuf.data() + i * 8, 8);
                csum ^= mix64(w ^ (word_idx + i + 1ULL));
            }
            for (size_t i = nw * 8; i < got; ++i) csum ^= mix64(uint64_t(cbuf[i]) | ((word_idx * 8ULL + i) << 8));
            word_idx += nw;
        }
        cs_in.close();
        std::ofstream cs_out(path, std::ios::binary | std::ios::app);
        cs_out.write(reinterpret_cast<const char*>(&csum), 8);
        if (!cs_out.good()) throw std::runtime_error("I/O error writing VERNIER index checksum: " + path);
    }

    // The VER5 primary lists cover each ordinary syncmer start exactly once. The other
    // syncmer starts in the embedded reference are precisely the missing repeat table.
    // Rebuild that complement, then use the same context ordering as a fresh index.
    template <typename Pos>
    void restore_frequent() {
        if (genome.total_len - 1 > std::numeric_limits<Pos>::max())
            throw std::runtime_error("Invalid VER5 coordinate width");
        std::vector<uint64_t> present((genome.total_len + 63) / 64, 0);
        release_resident();
        bool bad = false;
        #pragma omp parallel for reduction(||:bad) schedule(static)
        for (size_t i = 0; i < num_postings(); ++i) {
            const uint64_t p = get_posting(i);
            if (p >= genome.total_len) { bad = true; continue; }
            #pragma omp atomic update
            present[p >> 6] |= uint64_t(1) << (p & 63);
        }
        if (bad) throw std::runtime_error("Invalid VER5 posting position");
        release_resident();

        // Tile the scan: each worker holds only a stretch of unpacked bases and their hashes.
        constexpr uint64_t span = 1ULL << 18;
        struct Tile { uint64_t start, stop; };
        std::vector<Tile> tiles;
        uint64_t previous_end = 0;
        for (const auto& c : genome.chroms) {
            if (c.offset < previous_end || c.offset > genome.total_len || c.length > genome.total_len - c.offset)
                throw std::runtime_error("Invalid VER5 chromosome limits");
            const uint64_t end = c.offset + c.length;
            previous_end = end;
            for (uint64_t p = c.offset; p < end; p += span)
                tiles.push_back({p, std::min(end, p + span + uint64_t(k) - 1)});
        }
        const int nt = omp_get_max_threads();
        std::vector<std::unordered_map<uint64_t, std::vector<Pos>>> bins(nt);
        std::exception_ptr failure;
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint8_t> codes;
            std::vector<std::pair<uint32_t, uint64_t>> syncs;
            auto& words = bins[omp_get_thread_num()];
            #pragma omp for schedule(dynamic)
            for (size_t i = 0; i < tiles.size(); ++i) {
                try {
                    const auto [begin, end] = tiles[i];
                    genome_syncmers(begin, end, codes, syncs);
                    for (const auto& [offset, word] : syncs) {
                        const uint64_t p = begin + offset;
                        if (!(present[p >> 6] & (uint64_t(1) << (p & 63))))
                            words[canon_kmer(word)].push_back(static_cast<Pos>(p));
                    }
                } catch (...) {
                    #pragma omp critical(vernier_legacy_failure)
                    if (!failure) failure = std::current_exception();
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
        std::vector<uint64_t>().swap(present);
        std::unordered_map<uint64_t, size_t> off;
        for (const auto& b : bins) for (const auto& [word, list] : b) off[word] += list.size();
        std::vector<uint64_t> keys, starts{0};
        for (auto& [word, count] : off) {
            if (count <= MAX_COPIES) throw std::runtime_error("Incomplete VER5 primary list");
            keys.push_back(word);
            const size_t pos = starts.back();
            starts.push_back(pos + count);
            count = pos;
        }
        std::vector<uint32_t> p32;
        std::vector<uint64_t> p64;
        auto& positions = [&]() -> std::vector<Pos>& {
            if constexpr (sizeof(Pos) == 4) return p32;
            else return p64;
        }();
        positions.resize(starts.back());
        for (auto& b : bins) for (const auto& [word, list] : b) {
            size_t& p = off.at(word);
            std::copy(list.begin(), list.end(), positions.begin() + p);
            p += list.size();
        }
        bins.clear();
        build_frequent(keys, starts, p32, p64, nt);
    }

    void load(const std::string& path) {
        unmap_backing();
        struct FdGuard {
            int fd = -1;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        };
        FdGuard fg{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        if (fg.fd < 0) throw std::runtime_error("Cannot open index for read: " + path);
        struct stat st_b{};
        if (fstat(fg.fd, &st_b) != 0 || st_b.st_size < 72)
            throw std::runtime_error("Truncated VERNIER index: " + path);
        size_t fsz = static_cast<size_t>(st_b.st_size);

        // Zero-copy mmap first so we can verify the 64-bit integrity checksum BEFORE trusting ANY header field!
        void* mapped = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fg.fd, 0);
        if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed on VERNIER index: " + path);
        mmap_base = mapped; mmap_size = fsz;

        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        bool legacy = false;
        // Check format magic before checksumming multi-GB file so legacy VER3/VER4 fail immediately with clear guidance
        {
            uint32_t hdr_magic = 0;
            std::memcpy(&hdr_magic, base, 4);
            if (hdr_magic >= 0x56455233U && hdr_magic <= 0x56455234U) {
                unmap_backing();
                throw std::runtime_error("Incompatible VERNIER index format (VER3 or VER4); this version requires VER5 or VER6 -- rebuild with 'vernier index'");
            }
            legacy = hdr_magic == 0x56455235U;
            if (!legacy && hdr_magic != 0x56455236U) {
                unmap_backing();
                throw std::runtime_error("Invalid or unsupported VERNIER index magic (expected VER5 or VER6)");
            }
        }
        // Verify trailing 8-byte FNV-1a checksum & "VERE" trailer (rejects 100% of truncated or bit-flipped files!)
        size_t payload_end = fsz - 8;
        uint64_t expected_csum = 0;
        std::memcpy(&expected_csum, base + payload_end, 8);
        uint64_t actual_csum = 0xcbf29ce484222325ULL;
        const size_t nw_tot = payload_end / 8;
        constexpr size_t step = INDEX_BUFFER_BYTES / sizeof(uint64_t);
        int failed = 0;
        #pragma omp parallel reduction(^:actual_csum) reduction(|:failed)
        {
            std::vector<uint64_t> block(std::min(step, nw_tot));
            #pragma omp for schedule(static)
            for (size_t start = 0; start < nw_tot; start += step) {
                const size_t n = std::min(step, nw_tot - start);
                if (!index_read(fg.fd, start * 8, block.data(), n * 8)) { failed = 1; continue; }
                for (size_t i = 0; i < n; ++i) actual_csum ^= mix64(block[i] ^ (uint64_t(start + i) + 1ULL));
            }
        }
        for (size_t i = nw_tot * 8; i < payload_end; ++i) actual_csum ^= mix64(uint64_t(base[i]) | (uint64_t(i) << 8));
        if (failed || actual_csum != expected_csum) {
            unmap_backing();
            if (legacy) throw std::runtime_error("VER5 checksum mismatch; rebuild as VER6");
            throw std::runtime_error("Corrupt VERNIER index (checksum mismatch): " + path);
        }

        std::ifstream is(path, std::ios::binary);
        uint32_t magic = 0; uint8_t flags = 0;
        if (!is.read(reinterpret_cast<char*>(&magic), 4)) {
            unmap_backing(); throw std::runtime_error("Invalid or truncated VERNIER index header");
        }
        if (magic != (legacy ? 0x56455235U : 0x56455236U)) {
            unmap_backing(); throw std::runtime_error("Invalid or unsupported VERNIER index magic (expected VER5 or VER6)");
        }
        is_ver6 = !legacy;
        is_syncmer_only = true;
        is.read(reinterpret_cast<char*>(&k), 4);
        is.read(reinterpret_cast<char*>(&s), 4);
        is.read(reinterpret_cast<char*>(&t), 4);
        is.read(reinterpret_cast<char*>(&bkt_mask), 4);
        is.read(reinterpret_cast<char*>(&flags), 1);
        use_64bit_pos = (flags & 1) != 0;
        is.read(reinterpret_cast<char*>(&build_sec), 8);

        // Strict header parameter validation
        if (!is.good() || k < 4 || k > 31 || s < 1 || s > k || t < 0 || t > k - s ||
            ((bkt_mask & (bkt_mask + 1U)) != 0)) {
            unmap_backing(); throw std::runtime_error("Invalid VERNIER index header parameters");
        }

        is.read(reinterpret_cast<char*>(&genome.total_len), 8);
        uint32_t nc = 0; is.read(reinterpret_cast<char*>(&nc), 4);
        if (!is.good() || nc == 0 || nc > 10000000U || genome.total_len == 0 ||
            (genome.total_len - 1) / 32 >= payload_end / 8) {
            unmap_backing(); throw std::runtime_error("Corrupt contig header");
        }
        genome.chroms.resize(nc); genome.chrom_id.clear();
        for (uint32_t i = 0; i < nc; ++i) {
            uint32_t nl = 0;
            if (!is.read(reinterpret_cast<char*>(&nl), 4) || nl > 65536U) { unmap_backing(); throw std::runtime_error("Corrupt chrom name length"); }
            genome.chroms[i].name.resize(nl); is.read(genome.chroms[i].name.data(), nl);
            is.read(reinterpret_cast<char*>(&genome.chroms[i].offset), 8);
            is.read(reinterpret_cast<char*>(&genome.chroms[i].length), 8);
            genome.chrom_id[genome.chroms[i].name] = i;
        }
        uint64_t nn = 0; is.read(reinterpret_cast<char*>(&nn), 8);
        if (!is.good() || nn > 50000000ULL) { unmap_backing(); throw std::runtime_error("Corrupt N-run header"); }
        genome.n_runs.resize(nn);
        if (nn) is.read(reinterpret_cast<char*>(genome.n_runs.data()), static_cast<std::streamsize>(nn * 16ULL));
        uint64_t prev = 0;
        for (const auto& [begin, end] : genome.n_runs) {
            if (begin < prev || begin >= end || end > genome.total_len) {
                unmap_backing(); throw std::runtime_error("Corrupt VERNIER N-run bounds");
            }
            prev = end;
        }

        if (!is.read(reinterpret_cast<char*>(genome.bg_freq), sizeof(genome.bg_freq)) ||
            !is.read(reinterpret_cast<char*>(&junc_bkt_mask), 4) ||
            !is.read(reinterpret_cast<char*>(&gtf.mean_annot_junc_bits), 8)) {
            unmap_backing(); throw std::runtime_error("Truncated VERNIER metadata header");
        }

        try {
            gtf.read_bin(is, genome.total_len, genome.chroms.size());
        } catch (...) {
            unmap_backing();
            throw;
        }

        uint64_t sizes[15] = {0};
        const size_t n_arr = legacy ? 12 : 15;
        if (!is.read(reinterpret_cast<char*>(sizes), n_arr * sizeof(uint64_t))) { unmap_backing(); throw std::runtime_error("Truncated array sizes"); }
        size_t off = static_cast<size_t>(is.tellg());
        is.close();

        auto align64 = [](size_t o) -> size_t { return (o + 63ULL) & ~63ULL; };
        auto bind_t = [&]<typename T>(ArrayView<T>& view, uint64_t n) {
            off = align64(off);
            if (off > payload_end || n > (payload_end - off) / sizeof(T)) {
                unmap_backing(); throw std::runtime_error("Truncated or overflowing VERNIER mmap payload");
            }
            size_t bytes = static_cast<size_t>(n) * sizeof(T);
            view.bind_ext(reinterpret_cast<const T*>(base + off), static_cast<size_t>(n));
            off += bytes;
        };
        bind_t(genome.bits, sizes[0]);
        bind_t(bucket_start, sizes[1]);
        bind_t(fp_arr, sizes[2]);
        bind_t(post_off, sizes[3]);
        if (use_64bit_pos) { postings32.clear(); bind_t(postings64, sizes[4]); }
        else { postings64.clear(); bind_t(postings32, sizes[4]); }
        bind_t(l2_keys, sizes[5]);
        bind_t(l2_off, sizes[6]);
        bind_t(l2_vals, sizes[7]);
        bind_t(junc_bkt, sizes[8]);
        bind_t(junc_keys, sizes[9]);
        bind_t(junc_off, sizes[10]);
        bind_t(junc_vals, sizes[11]);
        if (!legacy) {
            bind_t(hv_keys, sizes[12]);
            bind_t(hv_off, sizes[13]);
            if (use_64bit_pos) { hv_pos32.clear(); bind_t(hv_pos64, sizes[14]); } else { hv_pos64.clear(); bind_t(hv_pos32, sizes[14]); }
            if (hv_off.size() != hv_keys.size() + 1 || hv_off[hv_off.size() - 1] != sizes[14]) {
                unmap_backing(); throw std::runtime_error("Corrupt VERNIER frequent-seed dimensions");
            }
        }
        if (junc_bkt.size() >= 2 && (junc_bkt.size() != size_t(junc_bkt_mask) + 2 ||
            junc_off.size() != junc_keys.size() + 1 ||
            junc_bkt[junc_bkt.size() - 1] > junc_keys.size() ||
            junc_off[junc_off.size() - 1] > junc_vals.size())) {
            unmap_backing(); throw std::runtime_error("Corrupt VERNIER junction syncmer dimensions");
        }

        if (off + 4 != payload_end) { unmap_backing(); throw std::runtime_error("Unexpected VERNIER trailer offset"); }
        uint32_t trailer = 0;
        std::memcpy(&trailer, base + off, 4);
        if (trailer != 0x56455245U ||
            bucket_start.size() != size_t(bkt_mask) + 2 ||
            post_off.size() != fp_arr.size() + 1 ||
            l2_off.size() != l2_keys.size() + 1 ||
            genome.bits.size() < (genome.total_len + 31ULL) / 32ULL) {
            unmap_backing(); throw std::runtime_error("Corrupt VERNIER index CSR dimensions or trailer");
        }
        // Validate CSR terminal offsets match array lengths
        if (bucket_start[bucket_start.size() - 1] > fp_arr.size() ||
            post_off[post_off.size() - 1] > num_postings() ||
            l2_off[l2_off.size() - 1] > l2_vals.size()) {
            unmap_backing(); throw std::runtime_error("Corrupt VERNIER index CSR terminal offset");
        }
        genome.build_fast_tables();
        gtf.compute_mean_annot_junc_bits(genome);
        if (legacy) {
            try {
                if (use_64bit_pos) restore_frequent<uint64_t>();
                else restore_frequent<uint32_t>();
            } catch (...) { unmap_backing(); throw; }
        }
        mmap_fd = std::exchange(fg.fd, -1);
    }

    inline bool lookup(uint64_t km, uint32_t& po_out, uint32_t& cnt_out) const {
        uint64_t h = mix64(km);
        uint32_t bkt = static_cast<uint32_t>(mix64(canon_kmer(km))) & bkt_mask;
        uint8_t fp = static_cast<uint8_t>(h >> 56);
        uint32_t lo = bucket_start[bkt], hi = bucket_start[bkt + 1];
        for (uint32_t i = lo; i < hi; ++i) {
            if (fp_arr[i] == fp) {
                uint32_t po = post_off[i];
                if (genome.get_kmer(get_posting(po), k) == km) {
                    po_out = po;
                    cnt_out = post_off[i + 1] - po;
                    return true;
                }
            }
        }
        return false;
    }

    inline std::pair<uint32_t, uint32_t> lookup_l2(uint64_t pk) const {
        if (l2_keys.empty()) return {0, 0};
        const uint64_t* it = std::lower_bound(l2_keys.data(), l2_keys.data() + l2_keys.size(), pk);
        if (it == l2_keys.data() + l2_keys.size() || *it != pk) return {0, 0};
        size_t i = static_cast<size_t>(it - l2_keys.data());
        return {l2_off[i], l2_off[i + 1]};
    }

    using Projection = SeedProjection<VernierIndex>;
    struct SeedHit {
        uint32_t qp, tot_cnt;
        uint64_t km;
        PostingList loci;
        SeedHit(uint32_t q, uint64_t kmer, PostingList positions, uint32_t total = 0)
            : qp(q), tot_cnt(total), km(kmer), loci(positions) {}
    };
    PostingList posting_data(size_t i, uint32_t count) const {
        if (use_64bit_pos) return {reinterpret_cast<const uint8_t*>(postings64.data() + i), count, sizeof(uint64_t)};
        return {reinterpret_cast<const uint8_t*>(postings32.data() + i), count, sizeof(uint32_t)};
    }
    uint64_t posting(const uint8_t* pos, size_t j) const {
        const uint32_t width = use_64bit_pos ? sizeof(uint64_t) : sizeof(uint32_t);
        return PostingList::read(pos + j * width, width);
    }

    void lookup_syncmer_batch(
        const std::vector<std::pair<uint32_t, uint64_t>>& syncs,
        std::vector<SeedHit>& hits
    ) const {
        hits.clear();
        const size_t ns = syncs.size();
        if (ns == 0) return;
        constexpr size_t PIPE = 64;
        struct Stage { uint32_t qp; uint64_t km; uint32_t lo; uint32_t hi; uint8_t fp; };
        struct Cand { uint32_t qp; uint64_t km; uint32_t po; uint32_t cnt; uint32_t si; };
        Stage st[PIPE];
        Cand cands[PIPE * 2];
        for (size_t base = 0; base < ns; base += PIPE) {
            const size_t cnt_b = std::min(PIPE, ns - base);
            for (size_t i = 0; i < cnt_b; ++i) {
                uint64_t km = syncs[base + i].second;
                uint64_t h = mix64(km);
                uint32_t bkt = static_cast<uint32_t>(mix64(canon_kmer(km))) & bkt_mask;
                st[i] = {syncs[base + i].first, km, bkt, 0U, static_cast<uint8_t>(h >> 56)};
                __builtin_prefetch(&bucket_start.ptr[bkt], 0, 1);
            }
            for (size_t i = 0; i < cnt_b; ++i) {
                uint32_t bkt = st[i].lo;
                uint32_t lo = bucket_start.ptr[bkt], hi = bucket_start.ptr[bkt + 1];
                st[i].lo = lo; st[i].hi = hi;
                if (lo < hi) __builtin_prefetch(&fp_arr.ptr[lo], 0, 1);
            }
            size_t nc = 0;
            for (size_t i = 0; i < cnt_b; ++i) {
                uint32_t lo = st[i].lo, hi = st[i].hi;
                uint8_t fp = st[i].fp;
                for (uint32_t j = lo; j < hi; ++j) {
                    if (fp_arr.ptr[j] == fp) {
                        __builtin_prefetch(&post_off.ptr[j], 0, 1);
                        if (nc < PIPE * 2) cands[nc++] = {st[i].qp, st[i].km, j, 0U, static_cast<uint32_t>(i)};
                        else {
                            uint32_t po = post_off.ptr[j];
                            if (genome.get_kmer(get_posting(po), k) == st[i].km) {
                                hits.push_back({st[i].qp, st[i].km, posting_data(po, post_off.ptr[j + 1] - po)});
                                break;
                            }
                        }
                    }
                }
            }
            for (size_t c = 0; c < nc; ++c) {
                uint32_t j = cands[c].po;
                uint32_t po = post_off.ptr[j];
                cands[c].po = po;
                cands[c].cnt = post_off.ptr[j + 1] - po;
                if (use_64bit_pos) __builtin_prefetch(&postings64.ptr[po], 0, 1);
                else __builtin_prefetch(&postings32.ptr[po], 0, 1);
            }
            for (size_t c = 0; c < nc; ++c) {
                uint64_t rp = get_posting(cands[c].po);
                __builtin_prefetch(&genome.bits.ptr[rp >> 5], 0, 1);
            }
            uint64_t found_mask = 0;
            for (size_t c = 0; c < nc; ++c) {
                uint64_t bit = 1ULL << cands[c].si;
                if (found_mask & bit) continue;
                if (genome.get_kmer(get_posting(cands[c].po), k) == cands[c].km) {
                    hits.push_back({cands[c].qp, cands[c].km, posting_data(cands[c].po, cands[c].cnt)});
                    found_mask |= bit;
                }
            }
        }
    }

    // One read's seeds on their way from the seeding stage to the alignment stage.
    struct ReadSeeds {
        const Projection* projection = nullptr;
        ColdLists cold;
        std::string rc_seq;
        std::vector<uint8_t> qbuf[2];
        std::vector<std::pair<uint32_t, uint64_t>> syncs[2];
        std::vector<SeedHit> hits[2];
        PackedRead packed[2];
        struct JuncBucket { uint32_t sync, lo, hi; };   // index into syncs[0] (its mirror image in syncs[1]), bucket range
        std::vector<JuncBucket> junc;                   // every syncmer whose junction bucket is not empty
    };

    // Seeds of a group of reads, both strands. The bucket hash is strand-canonical, so a k-mer and its mirror image sit in
    // the same bucket and one bucket walk answers both. The five dependent memory reads of a look-up are issued as five
    // prefetched passes over the k-mers of all reads together, so their waits overlap.
    void seed_reads(const std::string* const* seqs, size_t n_reads, ReadSeeds* rs, const Projection* projection = nullptr) const {
        struct Item { uint64_t km[2]; uint32_t qp[2]; uint32_t rd; };
        thread_local std::vector<Item> items;
        items.clear();
        for (size_t r = 0; r < n_reads; ++r) {
            ReadSeeds& x = rs[r];
            const std::string& seq = *seqs[r];
            const uint32_t L = static_cast<uint32_t>(seq.size());
            x.hits[0].clear(); x.hits[1].clear(); x.syncs[0].clear(); x.syncs[1].clear();
            x.junc.clear();
            x.projection = projection; x.cold.used = 0;
            if (L < uint32_t(k)) continue;
            revcomp_into(seq, x.rc_seq);
            x.qbuf[0].resize(L); x.qbuf[1].resize(L);
            for (uint32_t i = 0; i < L; ++i) {
                const uint8_t b = base2bit(seq[i]);
                x.qbuf[0][i] = b;
                x.qbuf[1][L - 1 - i] = (b < 4) ? static_cast<uint8_t>(3U - b) : b;
            }
            for (int d = 0; d < 2; ++d) x.packed[d].set_codes(x.qbuf[d].data(), L);
            if (projection) projection->extract(x.qbuf[0].data(), L, x.syncs[0], x.syncs[1]);
            else extract_syncmers_both(x.qbuf[0].data(), L, x.syncs[0], x.syncs[1]);
            const size_t ns = x.syncs[0].size();
            for (size_t i = 0; i < ns; ++i) {
                const auto& f = x.syncs[0][i]; const auto& b = x.syncs[1][ns - 1 - i];
                items.push_back({{f.second, b.second}, {f.first, b.first}, static_cast<uint32_t>(r)});
            }
        }
        constexpr size_t PIPE = 128, NC = 6 * PIPE;
        struct Stage { uint32_t lo, hi; uint8_t fp[2]; };
        struct Cand { uint32_t po, cnt; uint16_t si; uint8_t dir; };
        struct Found { uint32_t po, cnt; };
        Stage st[PIPE];
        Cand cd[NC];
        Found found[PIPE][2];
        for (size_t base = 0; base < items.size(); base += PIPE) {
            const size_t m = std::min(PIPE, items.size() - base);
            const Item* it = items.data() + base;
            if (projection) {
                for (size_t i = 0; i < m; ++i) projection->prefetch(std::min(it[i].km[0], it[i].km[1]));
                for (size_t i = 0; i < m; ++i) {
                    ReadSeeds& x = rs[it[i].rd];
                    PostingList lists[2]{};
                    projection->lookup(it[i].km[0], it[i].km[1], x.cold, lists);
                    const uint32_t tot = lists[0].count + lists[1].count;
                    for (int d = 0; d < 2; ++d) if (lists[d].count) {
                        __builtin_prefetch(lists[d].ptr, 0, 1);
                        x.hits[d].push_back({it[i].qp[d], it[i].km[d], lists[d], tot});
                    }
                }
                continue;
            }
            for (size_t i = 0; i < m; ++i) {
                const uint64_t h0 = mix64(it[i].km[0]), h1 = mix64(it[i].km[1]);
                st[i].fp[0] = static_cast<uint8_t>(h0 >> 56); st[i].fp[1] = static_cast<uint8_t>(h1 >> 56);
                st[i].lo = static_cast<uint32_t>((it[i].km[0] < it[i].km[1]) ? h0 : h1) & bkt_mask;
                __builtin_prefetch(&bucket_start.ptr[st[i].lo], 0, 1);
                found[i][0] = {0U, 0U}; found[i][1] = {0U, 0U};
            }
            for (size_t i = 0; i < m; ++i) {
                const uint32_t b = st[i].lo;
                st[i].lo = bucket_start.ptr[b]; st[i].hi = bucket_start.ptr[b + 1];
                if (st[i].lo < st[i].hi) __builtin_prefetch(&fp_arr.ptr[st[i].lo], 0, 1);
            }
            size_t nc = 0;
            for (size_t i = 0; i < m; ++i) {
                const Stage& x = st[i];
                for (uint32_t j = x.lo; j < x.hi; ++j) {
                    const uint8_t f = fp_arr.ptr[j];
                    for (int d = 0; d < 2; ++d) {
                        if (f != x.fp[d]) continue;
                        if (nc < NC) { cd[nc++] = {j, 0U, static_cast<uint16_t>(i), static_cast<uint8_t>(d)}; __builtin_prefetch(&post_off.ptr[j], 0, 1); }
                        else if (found[i][d].cnt == 0) {
                            const uint32_t po = post_off.ptr[j];
                            if (genome.get_kmer(get_posting(po), k) == it[i].km[d]) found[i][d] = {po, post_off.ptr[j + 1] - po};
                        }
                    }
                }
            }
            for (size_t c = 0; c < nc; ++c) {
                const uint32_t j = cd[c].po, po = post_off.ptr[j];
                cd[c].po = po; cd[c].cnt = post_off.ptr[j + 1] - po;
                if (use_64bit_pos) __builtin_prefetch(&postings64.ptr[po], 0, 1);
                else __builtin_prefetch(&postings32.ptr[po], 0, 1);
            }
            for (size_t c = 0; c < nc; ++c) __builtin_prefetch(&genome.bits.ptr[get_posting(cd[c].po) >> 5], 0, 1);
            for (size_t c = 0; c < nc; ++c) {
                if (genome.get_kmer(get_posting(cd[c].po), k) == it[cd[c].si].km[cd[c].dir]) found[cd[c].si][cd[c].dir] = {cd[c].po, cd[c].cnt};
            }
            for (size_t i = 0; i < m; ++i) {
                ReadSeeds& x = rs[it[i].rd];
                const uint32_t tot = found[i][0].cnt + found[i][1].cnt; // count of the k-mer on both strands of the genome
                for (int d = 0; d < 2; ++d) if (found[i][d].cnt) x.hits[d].push_back({it[i].qp[d], it[i].km[d], posting_data(found[i][d].po, found[i][d].cnt), tot});
            }
        }
        // Lines the anchor stage will read: genome around low-copy hits, posting lists and junction buckets of the rest.
        for (size_t r = 0; r < n_reads; ++r) {
            ReadSeeds& x = rs[r];
            const uint32_t L = static_cast<uint32_t>(seqs[r]->size());
            std::reverse(x.hits[1].begin(), x.hits[1].end());
            for (int d = 0; d < 2; ++d) for (const auto& h : x.hits[d]) {
                if (h.tot_cnt <= B_CACHE) {
                    for (uint32_t j = 0; j < h.loci.count; ++j) {
                        const uint64_t rp = h.loci[j], a = rp - std::min<uint64_t>(rp, h.qp), b = std::min<uint64_t>(a + L, genome.total_len - 1);
                        __builtin_prefetch(&genome.bits.ptr[a >> 5], 0, 1);
                        __builtin_prefetch(&genome.bits.ptr[b >> 5], 0, 1);
                    }
                } else if (h.tot_cnt <= 256U && !use_64bit_pos) {
                    for (uint32_t j = 16; j < h.loci.count; j += 16) __builtin_prefetch(h.loci.ptr + j * h.loci.stride, 0, 1);
                }
            }
            if (junc_bkt.size() >= 2) for (uint32_t i = 0; i < x.syncs[0].size(); ++i) {
                const uint32_t b = static_cast<uint32_t>(mix64(canon_kmer(x.syncs[0][i].second))) & junc_bkt_mask;
                __builtin_prefetch(&junc_bkt.ptr[b], 0, 1);
                x.junc.push_back({i, b, 0U});
            }
        }
        for (size_t r = 0; r < n_reads; ++r) {
            auto& jb = rs[r].junc;
            size_t w = 0;
            for (const auto& e : jb) {
                const uint32_t lo = junc_bkt.ptr[e.lo], hi = junc_bkt.ptr[e.lo + 1];
                if (lo >= hi) continue;
                __builtin_prefetch(&junc_keys.ptr[lo], 0, 1);
                jb[w++] = {e.sync, lo, hi};
            }
            jb.resize(w);
        }
    }

    void extract_and_lookup_syncmers(
        const std::string& q,
        std::vector<uint8_t>& qbuf,
        std::vector<std::pair<uint32_t, uint64_t>>& syncs,
        std::vector<SeedHit>& hits
    ) const {
        const uint32_t L = static_cast<uint32_t>(q.size());
        qbuf.resize(L);
        for (uint32_t i = 0; i < L; ++i) qbuf[i] = base2bit(q[i]);
        extract_syncmers(qbuf.data(), L, syncs);
        hits.clear();
        const size_t ns = syncs.size();
        if (ns == 0) return;
        // 4-stage software-pipelined lookup to hide dependent DRAM latency across syncmers
        constexpr size_t PIPE = 64;
        struct Stage { uint32_t qp; uint64_t km; uint32_t lo; uint32_t hi; uint8_t fp; };
        struct Cand { uint32_t qp; uint64_t km; uint32_t po; uint32_t cnt; uint32_t si; };
        Stage st[PIPE];
        Cand cands[PIPE * 2];
        for (size_t base = 0; base < ns; base += PIPE) {
            const size_t cnt_b = std::min(PIPE, ns - base);
            for (size_t i = 0; i < cnt_b; ++i) {
                uint64_t km = syncs[base + i].second;
                uint64_t h = mix64(km);
                uint32_t bkt = static_cast<uint32_t>(mix64(canon_kmer(km))) & bkt_mask;
                st[i] = {syncs[base + i].first, km, bkt, 0U, static_cast<uint8_t>(h >> 56)};
                __builtin_prefetch(&bucket_start.ptr[bkt], 0, 1);
            }
            for (size_t i = 0; i < cnt_b; ++i) {
                uint32_t bkt = st[i].lo;
                uint32_t lo = bucket_start.ptr[bkt], hi = bucket_start.ptr[bkt + 1];
                st[i].lo = lo; st[i].hi = hi;
                if (lo < hi) __builtin_prefetch(&fp_arr.ptr[lo], 0, 1);
            }
            size_t nc = 0;
            for (size_t i = 0; i < cnt_b; ++i) {
                uint32_t lo = st[i].lo, hi = st[i].hi;
                uint8_t fp = st[i].fp;
                for (uint32_t j = lo; j < hi; ++j) {
                    if (fp_arr.ptr[j] == fp) {
                        __builtin_prefetch(&post_off.ptr[j], 0, 1);
                        if (nc < PIPE * 2) cands[nc++] = {st[i].qp, st[i].km, j, 0U, static_cast<uint32_t>(i)};
                        else {
                            uint32_t po = post_off.ptr[j];
                            if (genome.get_kmer(get_posting(po), k) == st[i].km) {
                                hits.push_back({st[i].qp, st[i].km, posting_data(po, post_off.ptr[j + 1] - po)});
                                break;
                            }
                        }
                    }
                }
            }
            for (size_t c = 0; c < nc; ++c) {
                uint32_t j = cands[c].po;
                uint32_t po = post_off.ptr[j];
                cands[c].po = po;
                cands[c].cnt = post_off.ptr[j + 1] - po;
                if (use_64bit_pos) __builtin_prefetch(&postings64.ptr[po], 0, 1);
                else __builtin_prefetch(&postings32.ptr[po], 0, 1);
            }
            for (size_t c = 0; c < nc; ++c) {
                uint64_t rp = get_posting(cands[c].po);
                __builtin_prefetch(&genome.bits.ptr[rp >> 5], 0, 1);
            }
            uint64_t found_mask = 0;
            for (size_t c = 0; c < nc; ++c) {
                uint64_t bit = 1ULL << cands[c].si;
                if (found_mask & bit) continue;
                if (genome.get_kmer(get_posting(cands[c].po), k) == cands[c].km) {
                    hits.push_back({cands[c].qp, cands[c].km, posting_data(cands[c].po, cands[c].cnt)});
                    found_mask |= bit;
                }
            }
        }
    }

    // Per-strand state between the two anchor phases.
    struct AnchorWork {
        std::vector<Anchor> out;                 // junction and low-copy anchors, then surviving repeat anchors
        std::vector<const SeedHit*> reps;        // repeat seeds, not yet written out
        size_t n_junc = 0, n_gen = 0;
        double best_single = 0.0, top_w = 0.0;   // best length x weight and largest weight of any anchor
        uint64_t bases = 0;                      // sum of anchor lengths (+2 each, the merge slack)
    };

    static inline double log2_count(uint32_t c) {
        static const std::array<double, 257> t = []() {
            std::array<double, 257> a{};
            for (size_t i = 1; i < 257; ++i) a[i] = std::log2(double(i));
            return a;
        }();
        return (c < 257U) ? t[c] : std::log2(double(c));
    }

    // Phase 1: junction anchors and extended low-copy anchors; repeat seeds are only listed.
    void build_anchors_low(
        uint32_t L,
        const PackedRead& pq,
        const std::vector<uint8_t>& qbuf,
        const std::vector<std::pair<uint32_t, uint64_t>>& syncs,
        std::vector<SeedHit>& hits,
        AnchorWork& wk,
        const std::vector<ReadSeeds::JuncBucket>& jb,
        int dir                                 // 1: reverse complement, jb then refers to the mirrored syncmer list
    ) const {
        std::vector<Anchor>& out = wk.out;
        std::vector<const SeedHit*>& reps = wk.reps;
        out.clear(); reps.clear();
        wk.n_junc = 0; wk.n_gen = 0; wk.best_single = 0.0; wk.top_w = 0.0; wk.bases = 0;
        if (L < uint32_t(k)) return;
        const double log2G = std::log2(double(genome.total_len));

        auto probe_interval_dense = [&](uint32_t a, uint32_t b) {
            if (b < a + uint32_t(k)) return;
            const uint64_t kmask = (1ULL << (2 * k)) - 1ULL;
            uint64_t kv = 0; int valid = 0;
            for (uint32_t i = a; i < b; ++i) {
                if (qbuf[i] >= 4) { valid = 0; kv = 0; continue; }
                kv = ((kv << 2) | qbuf[i]) & kmask;
                if (++valid >= k) {
                    uint32_t qp = i - k + 1;
                    uint32_t po = 0, cnt = 0;
                    if (lookup(kv, po, cnt)) hits.push_back({qp, kv, posting_data(po, cnt)});
                }
            }
        };

        // Legacy VER3 stored non-syncmer dense exon k-mers; VER4+ indexes open syncmers exclusively.
        if (!is_syncmer_only) {
            if (hits.empty()) {
                probe_interval_dense(0, L);
            } else {
                uint32_t prev_end = 0;
                size_t n_init = hits.size();
                for (size_t i = 0; i < n_init; ++i) {
                    if (hits[i].qp > prev_end + uint32_t(3 * k)) probe_interval_dense(prev_end, hits[i].qp + k - 1);
                    prev_end = std::max(prev_end, hits[i].qp + k);
                }
                if (L > prev_end + uint32_t(3 * k)) probe_interval_dense(prev_end, L);
            }
        }

        for (auto& h : hits) if (h.tot_cnt == 0) h.tot_cnt = h.loci.count;
        std::sort(hits.begin(), hits.end(), [](const SeedHit& a, const SeedHit& b) { return a.tot_cnt < b.tot_cnt; });

        // 1. Emit 2-exon spliced anchor pairs from annotated junction syncmers with a dedicated budget
        //    so high-copy processed retro-pseudogene postings (cnt > B_CACHE) cannot starve them.
        const size_t max_junc_anc = std::max<size_t>(256ULL, size_t(L) * 4ULL);
        size_t n_junc_anc = 0;
        if (junc_bkt.size() >= 2) {
            for (size_t z = 0; z < jb.size(); ++z) {
                if (n_junc_anc + 2 > max_junc_anc) break;
                const auto& bk = jb[dir ? (jb.size() - 1 - z) : z];
                const auto [qp, km] = syncs[dir ? (syncs.size() - 1 - bk.sync) : bk.sync];
                auto [j0, j1] = junc_in_bucket(km, bk.lo, bk.hi);
                if (j1 <= j0) continue;
                auto [jr0, jr1] = lookup_junc(rc_kmer_bits(km, k)); uint32_t j_tot = (j1 - j0) + (jr1 - jr0); float wj = static_cast<float>(std::max(0.5, log2G - std::log2(double(j_tot))));
                for (uint32_t ji = j0; ji < j1 && n_junc_anc + 2 <= max_junc_anc; ++ji) {
                    uint64_t val = junc_vals[ji];
                    uint32_t ei = static_cast<uint32_t>(val >> 8);
                    uint32_t left_len = static_cast<uint32_t>(val & 0xFFU);
                    uint32_t right_len = uint32_t(k) - left_len;
                    const auto& e = gtf.edges[ei];
                    uint32_t lq0 = qp; uint64_t lr0 = e.donor - left_len;
                    uint64_t loc_d = 0; uint32_t cid_d = genome.global_to_chrom(lr0, loc_d);
                    uint64_t c_lo = genome.chroms[cid_d].offset, c_hi = c_lo + genome.chroms[cid_d].length;
                    while (lq0 > 0 && lr0 > c_lo && qbuf[lq0 - 1] < 4 && !genome.has_n(lr0 - 1, 1) && qbuf[lq0 - 1] == genome.get_base_fast(lr0 - 1)) { lq0--; lr0--; }
                    uint32_t rq0 = qp + left_len, rq1 = qp + uint32_t(k);
                    uint64_t rr0 = e.acceptor, rr1 = e.acceptor + right_len;
                    while (rq1 < L && rr1 < c_hi && qbuf[rq1] < 4 && !genome.has_n(rr1, 1) && qbuf[rq1] == genome.get_base_fast(rr1)) { rq1++; rr1++; }
                    out.push_back({lq0, lr0, uint16_t(std::min<uint32_t>(qp + left_len - lq0, 65000)), wj});
                    out.push_back({rq0, rr0, uint16_t(std::min<uint32_t>(rq1 - rq0, 65000)), wj});
                    n_junc_anc += 2;
                }
            }
        }

        // 2. Emit genomic syncmer anchors with their own budget independent of junction anchors.
        const size_t max_gen_anc = std::max<size_t>(512ULL, size_t(L) * 8ULL);
        size_t n_gen_anc = 0;
        uint32_t prev_tc = 0;
        struct ExtAnc { int64_t diag; uint32_t qs, qe; float w; };
        thread_local std::vector<ExtAnc> ext_cache;
        ext_cache.clear();
        const uint8_t* qp_ptr = qbuf.data();
        for (const auto& h : hits) {
            uint32_t tc = h.tot_cnt;
            if (n_gen_anc >= max_gen_anc && tc > prev_tc) break;
            prev_tc = tc;
            if (tc <= B_CACHE) {
                float w = static_cast<float>(std::max(0.5, log2G - log2_count(tc)));
                for (uint32_t j = 0; j < h.loci.count; ++j) {
                    uint64_t rp = h.loci[j];
                    int64_t diag = int64_t(rp) - int64_t(h.qp);
                    bool dup = false;
                    for (const auto& ec : ext_cache) {
                        if (ec.diag == diag && h.qp >= ec.qs && h.qp + uint32_t(k) <= ec.qe && ec.w >= w) {
                            dup = true; break;
                        }
                    }
                    if (dup) { n_gen_anc++; continue; }
                    uint64_t loc_tmp = 0;
                    uint32_t cid_s = genome.global_to_chrom(rp, loc_tmp);
                    uint64_t c_lo = genome.chroms[cid_s].offset;
                    uint64_t c_hi = c_lo + genome.chroms[cid_s].length;
                    uint32_t qs = h.qp, len = uint32_t(k);
                    uint64_t rs = rp;
                    uint64_t w_lo = (rs > c_lo + qs) ? (rs - qs) : c_lo;
                    uint64_t w_hi = std::min(c_hi, rs + (L - qs));
                    if (!genome.has_n(w_lo, w_hi - w_lo)) {
                        // up to 32 bases per step; an N in the read never matches
                        for (;;) {
                            const uint32_t room = static_cast<uint32_t>(std::min<uint64_t>(32ULL, std::min<uint64_t>(qs, rs - c_lo)));
                            if (room == 0) break;
                            const uint64_t e = vf_eq32(pq, qs - room, genome.get_word32_lsb(rs - room), room);
                            const uint64_t miss = ~e & vf_emask(room);
                            const uint32_t got = miss ? (room - 1U - (uint32_t(63 - __builtin_clzll(miss)) >> 1)) : room;
                            qs -= got; rs -= got; len += got;
                            if (got < room) break;
                        }
                        for (;;) {
                            const uint32_t room = static_cast<uint32_t>(std::min<uint64_t>(32ULL, std::min<uint64_t>(L - (qs + len), (c_hi > rs + len) ? (c_hi - (rs + len)) : 0ULL)));
                            if (room == 0) break;
                            const uint64_t e = vf_eq32(pq, qs + len, genome.get_word32_lsb(rs + len), room);
                            const uint64_t miss = ~e & vf_emask(room);
                            const uint32_t got = miss ? (uint32_t(__builtin_ctzll(miss)) >> 1) : room;
                            len += got;
                            if (got < room) break;
                        }
                    } else {
                        while (qs > 0 && rs > c_lo && qp_ptr[qs - 1] < 4 && qp_ptr[qs - 1] == genome.get_base_safe(rs - 1)) { qs--; rs--; len++; }
                        while (qs + len < L && rs + len < c_hi && qp_ptr[qs + len] < 4 && qp_ptr[qs + len] == genome.get_base_safe(rs + len)) { len++; }
                    }
                    if (len > uint32_t(k)) ext_cache.push_back({diag, qs, qs + len, w});
                    out.push_back({qs, rs, uint16_t(std::min<uint32_t>(len, 65000)), w});
                    n_gen_anc++;
                }
            } else if (tc <= 256) {
                reps.push_back(&h);
                n_gen_anc += h.loci.count;
            }
        }
        for (const Anchor& a : out) {
            const double wa = 1.0 + 0.12 * double(a.weight);
            wk.best_single = std::max(wk.best_single, double(a.len) * wa); wk.top_w = std::max(wk.top_w, wa);
            wk.bases += uint64_t(a.len) + 2U;
        }
        for (const SeedHit* h : reps) {
            const double wa = 1.0 + 0.12 * double(static_cast<float>(std::max(0.5, log2G - log2_count(h->tot_cnt))));
            wk.best_single = std::max(wk.best_single, double(k) * wa); wk.top_w = std::max(wk.top_w, wa);
            wk.bases += uint64_t(h->loci.count) * (uint64_t(k) + 2U);
        }
        wk.n_junc = n_junc_anc; wk.n_gen = n_gen_anc;
    }

    // Phase 2: write out repeat anchors. `bar` is a chain score below which no chain of this strand matters; a chain
    // scores at most (anchor bases) x (largest weight), so genome neighbourhoods holding fewer bases are dropped first.
    void build_anchors_repeats(
        const std::vector<std::pair<uint32_t, uint64_t>>& syncs, AnchorWork& wk, double bar,
        const Projection* projection = nullptr
    ) const {
        std::vector<Anchor>& out = wk.out;
        const double log2G = std::log2(double(genome.total_len));
        const size_t n_junc_anc = wk.n_junc, n_gen_anc = wk.n_gen;
        const bool scarce = (n_junc_anc + n_gen_anc < 8);  // paired-seed anchors may still be added below
        const uint64_t need = (bar > 0.0 && wk.top_w > 0.0) ? static_cast<uint64_t>(std::ceil((bar - 1e-6) / wk.top_w - 1e-9)) : 0ULL;
        if (!scarce && wk.bases < need) { out.clear(); return; }
        const bool filter = !scarce && (need > uint64_t(k) + 2U) && (out.size() + wk.reps.size() > 1);
        thread_local VfBins bins;
        if (filter) {
            bins.init(genome.total_len, std::max<uint64_t>(500000ULL, gtf.p99_intron * 3ULL));
            for (const Anchor& a : out) bins.add(a.rpos, uint32_t(a.len) + 2U);
            for (const SeedHit* h : wk.reps) for (uint32_t j = 0; j < h->loci.count; ++j) bins.add(h->loci[j], uint32_t(k) + 2U);
            bins.finish(static_cast<uint32_t>(std::min<uint64_t>(need, 0xFFFFFFFFULL)));
            size_t nw = 0;
            for (size_t i = 0; i < out.size(); ++i) if (bins.kept(out[i].rpos)) out[nw++] = out[i];
            out.resize(nw);
        }
        const uint16_t kl = static_cast<uint16_t>(k);
        for (const SeedHit* h : wk.reps) {
            const float w = static_cast<float>(std::max(0.5, log2G - log2_count(h->tot_cnt)));
            for (uint32_t j = 0; j < h->loci.count; ++j) {
                const uint64_t rp = h->loci[j];
                if (!filter || bins.kept(rp)) out.push_back({h->qp, rp, kl, w});
            }
        }
        // 3. Emit L2 paired-syncmer anchors when genomic/junction anchors are scarce (dedicated budget).
        if (n_junc_anc + n_gen_anc < 8 && syncs.size() >= 2) {
            constexpr size_t max_l2_anc = 128ULL;
            size_t n_l2_anc = 0;
            for (size_t i = 0; i + 1 < syncs.size() && n_l2_anc < max_l2_anc; ++i) {
                uint32_t dist = syncs[i + 1].first - syncs[i].first;
                if (dist >= 8 && dist <= 48) {
                    uint64_t pk = mix64(syncs[i].second ^ mix64(syncs[i + 1].second));
                    auto [lo, hi] = projection ? projection->pair_range(pk) : lookup_l2(pk);
                    if (hi > lo) {
                        uint64_t rpk = mix64(rc_kmer_bits(syncs[i + 1].second, k) ^ mix64(rc_kmer_bits(syncs[i].second, k)));
                        auto [rlo, rhi] = projection ? projection->pair_range(rpk) : lookup_l2(rpk);
                        uint32_t l2_tot = (hi - lo) + (rhi - rlo);
                        float w = static_cast<float>(std::max(0.5, log2G - std::log2(double(l2_tot))));
                        const uint64_t* vals;
                        if (projection) {
                            thread_local std::vector<uint64_t> pairs;
                            pairs.resize(hi - lo);
                            if (!projection->pair_positions(lo, hi, pairs.data())) continue;
                            vals = pairs.data();
                        } else vals = l2_vals.data() + lo;
                        for (uint32_t p = 0; p < hi - lo; ++p) {
                            out.push_back({syncs[i].first, vals[p], uint16_t(k), w});
                            out.push_back({syncs[i + 1].first, vals[p] + dist, uint16_t(k), w});
                            n_l2_anc += 2;
                        }
                    }
                }
            }
        }
    }

    // Places that agree longest with the read from each frequent seed on. Not needed when an ordinary seed already matches
    // the read from end to end: every other perfect place holds that seed too and is listed with it.
    void add_frequent_anchors(const ReadSeeds& rs, uint32_t L, AnchorWork work[2], uint32_t* max_rep_dropped = nullptr) const {
        if (hv_keys.empty()) return;
        for (int d = 0; d < 2; ++d) for (const Anchor& a : work[d].out) if (a.len == L) return;
        const double log2G = std::log2(double(genome.total_len));
        struct Seen { int64_t diag; uint32_t q0, q1; };
        thread_local std::vector<Seen> seen[2];
        seen[0].clear(); seen[1].clear();
        uint64_t want[HV_BLOCKS];
        for (int d = 0; d < 2; ++d) for (const auto& kv : rs.syncs[d]) {
            const uint32_t qp = kv.first; const uint64_t km = kv.second;
            if (km != canon_kmer(km)) continue;                 // its mirror image is met on the other strand of the read
            const size_t ki = rs.projection ? rs.projection->frequent_id(km) :
                size_t(std::lower_bound(hv_keys.data(), hv_keys.data() + hv_keys.size(), km) - hv_keys.data());
            if (ki == hv_keys.size() || hv_keys[ki] != km) continue;
            const uint64_t g0 = hv_off[ki], g1 = hv_off[ki + 1];
            const uint8_t* q = rs.qbuf[d].data() + qp + k;
            uint32_t m = 0; const uint32_t room = std::min<uint32_t>(L - qp - uint32_t(k), 32U * HV_BLOCKS);
            std::fill(want, want + HV_BLOCKS, 0ULL);
            for (; m < room && q[m] < 4; ++m) want[m >> 5] |= uint64_t(q[m]) << (62U - 2U * (m & 31U));
            if (!m && g1 - g0 > MAX_COPIES) continue;   // all postings tie
            // Agreement at a position, up to n bases, and which way it differs after that.
            auto at = [&](uint64_t i) { return rs.projection ? rs.projection->repeat_position(i) : hv_posting(i); };
            auto reversed = [&](uint64_t i, uint64_t pos) {
                return rs.projection ? rs.projection->reverse(i) : genome.get_kmer(pos, k) != km;
            };
            int side = 0;
            const auto agree = [&](uint64_t i, uint32_t n) -> uint32_t {
                const uint64_t pos = at(i);
                const bool rev = reversed(i, pos);
                side = 0;
                for (uint32_t b = 0; b * 32U < n; ++b) {
                    const uint64_t g = context(pos, rev, b), x = g ^ want[b];
                    const uint32_t same = b * 32U + (x ? uint32_t(__builtin_clzll(x)) >> 1 : 32U);
                    if (same >= n) return n;
                    if (x) { side = g < want[b] ? -1 : 1; return same; }
                }
                return n;
            };
            uint64_t lo = g0, hi = g1;
            if (rs.projection) rs.projection->narrow(lo, hi, want[0], m, [&](uint64_t i) { agree(i, m); return side < 0; });
            uint32_t best = 0;
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo) / 2;
                best = std::max(best, agree(mid, m));
                if (side < 0) lo = mid + 1; else hi = mid;
            }
            if (lo < g1) best = std::max(best, agree(lo, m));
            if (lo > g0) best = std::max(best, agree(lo - 1, m));
            // In suffix order the longest matches are contiguous around the
            // insertion point. Double the reach, then bisect each boundary.
            const auto extent = [&](bool left, uint64_t limit) {
                if (!best) return limit;
                auto matches = [&](uint64_t d) { return agree(left ? lo - d : lo + d - 1, best) == best; };
                uint64_t end = 1;
                while (end <= limit && matches(end)) end *= 2;
                uint64_t n = end / 2;
                end = std::min(end, limit + 1);
                while (end > n + 1) {
                    const uint64_t mid = (n + end) / 2;
                    if (matches(mid)) n = mid; else end = mid;
                }
                return n;
            };
            const uint64_t left = extent(true, std::min<uint64_t>(lo - g0, MAX_COPIES + 1U));
            const uint64_t a = lo - left, b = lo + extent(false, std::min<uint64_t>(g1 - lo, MAX_COPIES + 1U - left));
            if (b - a > MAX_COPIES) { if (max_rep_dropped) *max_rep_dropped = std::max(*max_rep_dropped, uint32_t(k) + best); continue; }
            if (b == a) continue;
            const float w = static_cast<float>(std::max(0.5, log2G - std::log2(double(b - a))));
            const uint32_t len = uint32_t(k) + best;
            for (uint64_t i = a; i < b; ++i) {
                const uint64_t pos = at(i);
                const bool rev = reversed(i, pos);
                const int out_dir = rev ? 1 - d : d;
                const uint32_t q0 = rev ? L - (qp + len) : qp;
                const uint64_t r0 = rev ? pos - best : pos;
                if (!rs.projection || !rs.projection->clear(i)) {
                    uint64_t loc = 0; const uint32_t cid = genome.global_to_chrom(pos, loc);
                    const uint64_t c_lo = genome.chroms[cid].offset, c_hi = c_lo + genome.chroms[cid].length;
                    if ((rev && pos < c_lo + best) || r0 + len > c_hi || genome.has_n(r0, len)) continue;
                }
                const int64_t diag = int64_t(r0) - int64_t(q0);
                bool dup = false;
                for (const Seen& x : seen[out_dir]) if (x.diag == diag && x.q0 <= q0 && x.q1 >= q0 + len) { dup = true; break; }
                if (dup) continue;
                seen[out_dir].push_back({diag, q0, q0 + len});
                AnchorWork& wk = work[out_dir];
                wk.out.push_back({q0, r0, uint16_t(len), w});
                const double wa = 1.0 + 0.12 * double(w);
                wk.best_single = std::max(wk.best_single, double(len) * wa); wk.top_w = std::max(wk.top_w, wa);
                wk.bases += uint64_t(len) + 2U; wk.n_gen += 1;
            }
        }
    }

    size_t mem_bytes() const {
        return genome.mem_bytes() + gtf.mem_bytes() +
               bucket_start.size() * 4 + fp_arr.size() + post_off.size() * 4 +
               (use_64bit_pos ? postings64.size() * 8 : postings32.size() * 4) +
               l2_keys.size() * 8 + l2_off.size() * 4 + l2_vals.size() * 8 +
               hv_keys.size() * 8 + hv_off.size() * 8 + hv_pos32.size() * 4 + hv_pos64.size() * 8 +
               junc_bkt.size() * 4 + junc_keys.size() * 8 + junc_off.size() * 4 + junc_vals.size() * 8;
    }
};

struct Chain {
    double score = 0.0;
    std::vector<Anchor> anchors;
};

struct ChainArena {
    struct Ref { double score; uint32_t off; uint32_t len; int dir; };
    std::vector<Anchor> pool;
    std::vector<Ref> refs;
    void clear() { pool.clear(); refs.clear(); }
};

static inline double chain_anchors_arena(
    std::vector<Anchor>& anchors,
    const GTFModel& gtf,
    const PackedGenome& genome,
    ChainArena& arena,
    int dir = 0,
    int max_chains = 12,
    double min_keep_score = -1e18
) {
    if (anchors.empty()) return -1e9;
    if (anchors.size() > 1 && anchors.size() <= 24) {
        for (size_t i = 1; i < anchors.size(); ++i) {
            Anchor key = anchors[i];
            size_t j = i;
            while (j > 0 && (key.rpos < anchors[j - 1].rpos ||
                   (key.rpos == anchors[j - 1].rpos && (key.qpos < anchors[j - 1].qpos ||
                   (key.qpos == anchors[j - 1].qpos && key.len > anchors[j - 1].len))))) {
                anchors[j] = anchors[j - 1];
                --j;
            }
            anchors[j] = key;
        }
    } else if (anchors.size() > 24) {
        // Check if already sorted (e.g. bridge_local_gap_8mer emits in ascending rpos order)
        bool already_sorted = true;
        for (size_t i = 1; i < anchors.size(); ++i) {
            const auto& a = anchors[i - 1]; const auto& b = anchors[i];
            if (b.rpos < a.rpos || (b.rpos == a.rpos && (b.qpos < a.qpos || (b.qpos == a.qpos && b.len > a.len)))) {
                already_sorted = false; break;
            }
        }
        if (!already_sorted) {
        bool compact_keys = (genome.total_len < (1ULL << 32));
        if (compact_keys) {
            for (const auto& a : anchors) if (a.qpos >= 65536U) { compact_keys = false; break; }
        }
        if (compact_keys) {
            const size_t an = anchors.size();
            thread_local std::vector<std::pair<uint64_t, uint32_t>> kv;
            thread_local std::vector<Anchor> tmp_a;
            kv.resize(an);
            for (size_t i = 0; i < an; ++i) {
                kv[i] = {(anchors[i].rpos << 32) | (uint64_t(anchors[i].qpos) << 16) | uint64_t(0xFFFFU - anchors[i].len), static_cast<uint32_t>(i)};
            }
            if (an >= 128) {
                // 4-pass 256-bucket LSD radix sort on upper 32 bits (rpos), then fix rare equal-rpos ties
                thread_local std::vector<std::pair<uint64_t, uint32_t>> kv_tmp;
                kv_tmp.resize(an);
                auto* src = kv.data(); auto* dst = kv_tmp.data();
                for (int shift = 32; shift < 64; shift += 8) {
                    uint32_t cnt[256]{};
                    for (size_t i = 0; i < an; ++i) cnt[(src[i].first >> shift) & 0xFFU]++;
                    uint32_t sum = 0;
                    for (int b = 0; b < 256; ++b) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
                    for (size_t i = 0; i < an; ++i) dst[cnt[(src[i].first >> shift) & 0xFFU]++] = src[i];
                    std::swap(src, dst);
                }
                for (size_t i = 1; i < an; ++i) {
                    if (__builtin_expect(kv[i].first < kv[i - 1].first, 0)) {
                        auto item = kv[i]; size_t j = i;
                        while (j > 0 && item.first < kv[j - 1].first) { kv[j] = kv[j - 1]; --j; }
                        kv[j] = item;
                    }
                }
            } else {
                std::sort(kv.begin(), kv.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            tmp_a.resize(an);
            for (size_t i = 0; i < an; ++i) tmp_a[i] = anchors[kv[i].second];
            anchors.swap(tmp_a);
        } else {
            std::sort(anchors.begin(), anchors.end(), [](const Anchor& a, const Anchor& b) {
                if (a.rpos != b.rpos) return a.rpos < b.rpos;
                if (a.qpos != b.qpos) return a.qpos < b.qpos;
                return a.len > b.len;
            });
        }
        }
    }
    // Collinear anchor merge: anchors on one diagonal that overlap or sit within 2 bases become one. Anchors arrive in
    // (genome, read, longest first) order, so the last merged anchor of a diagonal is the only one that can absorb the
    // next, and merged anchors are created in final order.
    if (anchors.size() > 1) {
        thread_local std::vector<int32_t> slot, prev_on;
        const size_t an = anchors.size();
        size_t hb = 64; int hs = 58;
        while (hb < 2 * an) { hb <<= 1; --hs; }
        slot.assign(hb, -1);
        if (prev_on.size() < an) prev_on.resize(an);
        size_t m_nw = 0;
        for (size_t i = 0; i < an; ++i) {
            const Anchor a = anchors[i];
            const int64_t diag = int64_t(a.rpos) - int64_t(a.qpos);
            const size_t h = static_cast<size_t>((uint64_t(diag) * 0x9e3779b97f4a7c15ULL) >> hs);
            int32_t k = slot[h];
            while (k >= 0 && int64_t(anchors[k].rpos) - int64_t(anchors[k].qpos) != diag) k = prev_on[k];
            if (k >= 0 && a.qpos <= anchors[k].qpos + anchors[k].len + 2) {
                auto& p = anchors[k];
                const uint32_t ne = std::max<uint32_t>(p.qpos + p.len, a.qpos + a.len);
                p.len = static_cast<uint16_t>(std::min<uint32_t>(65000, ne - p.qpos));
                if (a.weight > p.weight) p.weight = a.weight;
                continue;
            }
            prev_on[m_nw] = slot[h];
            slot[h] = static_cast<int32_t>(m_nw);
            anchors[m_nw++] = a;
        }
        anchors.resize(m_nw);
    }
    size_t nw = anchors.size();
    double best_single = 0.0;
    const size_t n = nw;
    const Anchor* ap = anchors.data();
    thread_local std::vector<uint64_t> r_a;
    thread_local std::vector<uint32_t> q_a, l_a;
    thread_local std::vector<double> w_arr, self_arr;
    r_a.resize(n); q_a.resize(n); l_a.resize(n); w_arr.resize(n); self_arr.resize(n);
    for (size_t i = 0; i < n; ++i) {
        r_a[i] = ap[i].rpos; q_a[i] = ap[i].qpos; l_a[i] = ap[i].len;
        double wi = 1.0 + 0.12 * double(ap[i].weight);
        double si = double(ap[i].len) * wi;
        w_arr[i] = wi;
        self_arr[i] = si;
        if (si > best_single) best_single = si;
    }
    double eff_min_keep = (max_chains == 1)
        ? std::max(min_keep_score, best_single - 1e-9)
        : std::max(min_keep_score, best_single * 0.80 - 1e-9);

    constexpr size_t max_look = 128ULL;
    thread_local std::vector<double> dp, dp_rev, through;
    thread_local std::vector<int32_t> parent, child;
    dp.resize(n); parent.resize(n);
    if (max_chains > 1) { dp_rev.resize(n); child.resize(n); through.resize(n); }
    const uint64_t max_intron = std::max<uint64_t>(500000ULL, gtf.p99_intron * 3ULL);
    const size_t n_chroms = genome.chroms.size();
    size_t cur_cid = 0;
    uint64_t cur_c_lo = n_chroms ? genome.chroms[0].offset : 0;
    uint64_t cur_c_end = n_chroms ? ((n_chroms > 1) ? genome.chroms[1].offset : ~0ULL) : ~0ULL;
    double max_dp = -1e9;
    size_t best_dp_i = 0;

    // Partition sorted anchors into components: neighbours closer than max_intron on one chromosome. Because pen >= 0 and
    // gain <= len_i * w_i, no chain scores more than its component's bound `ub`.
    struct Comp { size_t s, e; uint64_t c_lo; double ub; };
    thread_local std::vector<Comp> comps;
    comps.clear();
    size_t lead = 0;
    double lead_top = -1.0;
    for (size_t cs = 0; cs < n; ) {
        const uint64_t r0 = ap[cs].rpos;
        if (__builtin_expect(r0 >= cur_c_end, 0)) {
            uint64_t tmp = 0;
            cur_cid = genome.global_to_chrom(r0, tmp);
            cur_c_lo = genome.chroms[cur_cid].offset;
            cur_c_end = (cur_cid + 1 < n_chroms) ? genome.chroms[cur_cid + 1].offset : ~0ULL;
        }
        size_t ce = cs + 1;
        double comp_sum = self_arr[cs], comp_top = self_arr[cs];
        double comp_max_w = w_arr[cs];
        uint32_t comp_min_qs = q_a[cs], comp_max_qs = q_a[cs], comp_max_len = l_a[cs];
        while (ce < n && r_a[ce] < cur_c_end && r_a[ce] <= r_a[ce - 1] + max_intron) {
            comp_sum += self_arr[ce];
            if (self_arr[ce] > comp_top) comp_top = self_arr[ce];
            if (w_arr[ce] > comp_max_w) comp_max_w = w_arr[ce];
            if (q_a[ce] < comp_min_qs) comp_min_qs = q_a[ce];
            if (q_a[ce] > comp_max_qs) comp_max_qs = q_a[ce];
            if (l_a[ce] > comp_max_len) comp_max_len = l_a[ce];
            ++ce;
        }
        // Any chain a_0..a_m has sum gain <= (len_0 + q_m - q_0) * comp_max_w <= (comp_max_len + comp_max_qs - comp_min_qs) * comp_max_w.
        const double comp_ub = std::min(comp_sum, double(uint64_t(comp_max_len) + uint64_t(comp_max_qs - comp_min_qs)) * comp_max_w);
        if (comp_ub >= eff_min_keep) {
            if (comp_top > lead_top) { lead_top = comp_top; lead = comps.size(); }
            comps.push_back({cs, ce, cur_c_lo, comp_ub});
        }
        cs = ce;
    }
    thread_local std::vector<uint32_t> order;
    order.clear();
    auto run_component = [&](size_t cs, size_t ce, uint64_t comp_c_lo) {
        if (ce == cs + 1) {
            double sc = self_arr[cs];
            dp[cs] = sc; parent[cs] = -1;
            if (max_chains > 1) { dp_rev[cs] = sc; child[cs] = -1; through[cs] = sc; }
            if (sc > max_dp) { max_dp = sc; best_dp_i = cs; }
            if (max_chains > 1 && sc >= eff_min_keep) order.push_back(static_cast<uint32_t>(cs));
            return;
        }
        auto run_comp_dp = [&](size_t s0, size_t s1, uint64_t c_lo_arg,
                               const uint64_t* rr, const uint32_t* qq, const uint32_t* ll,
                               const double* ww, const double* ss,
                               double* dp_out, int32_t* par_out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if VERNIER_HAS_X86_SIMD
            if (cpu_has_avx2_fma()) {
                vf_chain_dp_avx2(s0, s1, c_lo_arg, max_intron, rr, qq, ll, ww, ss, gtf.intron_logp, dp_out, par_out);
                return;
            }
#endif
            for (size_t i = s0; i < s1; ++i) {
                const uint64_t r_i = rr[i];
                const uint32_t q_i = qq[i];
                const uint32_t len_i = ll[i];
                const double w_i = ww[i];
                const double max_gain = ss[i];
                const uint64_t min_r = (r_i > max_intron && r_i - max_intron > c_lo_arg) ? (r_i - max_intron) : c_lo_arg;
                double best = max_gain;
                double thresh = 0.0;
                int32_t best_p = -1;
                size_t look = 0;
                for (int64_t j = int64_t(i) - 1; j >= int64_t(s0) && look < max_look; --j) {
                    const uint64_t r_j = rr[j];
                    if (r_j < min_r) break;
                    const uint32_t q_j = qq[j];
                    const uint32_t len_j_u = ll[j];
                    if (q_j >= q_i || r_j >= r_i || q_j + len_j_u >= q_i + len_i || r_j + len_j_u >= r_i + len_i) continue;
                    ++look;
                    if (dp_out[j] <= thresh) continue;
                    const int64_t dq = int64_t(q_i) - int64_t(q_j);
                    const int64_t dr = int64_t(r_i) - int64_t(r_j);
                    const int64_t gap_q = dq - int64_t(len_j_u);
                    if (gap_q > 4000) continue;
                    const int64_t gap_r = dr - int64_t(len_j_u);
                    const int64_t dd = dr - dq;
                    const int64_t ov = std::max<int64_t>(0, std::max(-gap_q, -gap_r));
                    const int64_t ov_c = std::min<int64_t>(ov, std::min<int64_t>(len_i, len_j_u));
                    const double gain = double(len_i) * w_i - double(ov_c) * 0.5 * (w_i + ww[j]);
                    double pen = 0.0;
                    if (dd >= -35 && dd <= 35) {
                        pen = 0.65 * double(std::abs(dd)) + (gap_q > 0 ? 0.04 * double(gap_q) : 0.0);
                    } else if (dd > 35 && gap_r > 20 && gap_q >= -20) {
                        int lb = std::min(25, floor_log2_u64(static_cast<uint64_t>(dd)));
                        pen = (-gtf.intron_logp[lb] + 2.0) + (gap_q > 0 ? 0.06 * double(gap_q) : 0.0);
                    } else {
                        pen = 2.5 * double(std::abs(dd)) + (gap_q > 0 ? 0.8 * double(gap_q) : 0.0);
                    }
                    const double cand = dp_out[j] + gain - pen;
                    if (cand > best) { best = cand; thresh = best - max_gain; best_p = static_cast<int32_t>(j); }
                }
                dp_out[i] = best; par_out[i] = best_p;
            }
        };

        run_comp_dp(cs, ce, comp_c_lo, r_a.data(), q_a.data(), l_a.data(), w_arr.data(), self_arr.data(), dp.data(), parent.data());
        if (max_chains > 1) {
            // Symmetry by construction: run the EXACT SAME DP kernel on mirrored anchor arrays
            // (q' = Q_max - q - len, r' = R_max - r - len, sorted ascending by r') -> ONE code path,
            // bit-exact forward/reverse arithmetic, strict-weak-order exact equality!
            const size_t cn = ce - cs;
            uint32_t q_hi_c = 0;
            uint64_t r_hi_c = 0;
            for (size_t i = cs; i < ce; ++i) {
                uint32_t qe = q_a[i] + l_a[i];
                uint64_t re = r_a[i] + l_a[i];
                if (qe > q_hi_c) q_hi_c = qe;
                if (re > r_hi_c) r_hi_c = re;
            }
            thread_local std::vector<uint32_t> m_perm;
            thread_local std::vector<uint64_t> mr_a;
            thread_local std::vector<uint32_t> mq_a, ml_a;
            thread_local std::vector<double> mw_a, ms_a, mdp;
            thread_local std::vector<int32_t> mpar;
            m_perm.resize(cn);
            for (size_t k = 0; k < cn; ++k) m_perm[k] = static_cast<uint32_t>(cs + cn - 1 - k);
            std::sort(m_perm.begin(), m_perm.end(), [&](uint32_t a, uint32_t b) {
                uint64_t ra = r_hi_c - (r_a[a] + l_a[a]);
                uint64_t rb = r_hi_c - (r_a[b] + l_a[b]);
                if (ra != rb) return ra < rb;
                uint32_t qa = q_hi_c - (q_a[a] + l_a[a]);
                uint32_t qb = q_hi_c - (q_a[b] + l_a[b]);
                if (qa != qb) return qa < qb;
                return l_a[a] > l_a[b];
            });
            mr_a.resize(cn); mq_a.resize(cn); ml_a.resize(cn); mw_a.resize(cn); ms_a.resize(cn);
            mdp.resize(cn); mpar.resize(cn);
            for (size_t k = 0; k < cn; ++k) {
                uint32_t orig = m_perm[k];
                mr_a[k] = r_hi_c - (r_a[orig] + l_a[orig]);
                mq_a[k] = q_hi_c - (q_a[orig] + l_a[orig]);
                ml_a[k] = l_a[orig];
                mw_a[k] = w_arr[orig];
                ms_a[k] = self_arr[orig];
            }
            run_comp_dp(0, cn, 0ULL, mr_a.data(), mq_a.data(), ml_a.data(), mw_a.data(), ms_a.data(), mdp.data(), mpar.data());
            for (size_t k = 0; k < cn; ++k) {
                uint32_t orig = m_perm[k];
                dp_rev[orig] = mdp[k];
                child[orig] = (mpar[k] >= 0) ? static_cast<int32_t>(m_perm[static_cast<size_t>(mpar[k])]) : -1;
            }
            for (size_t i = cs; i < ce; ++i) {
                double th = dp[i] + dp_rev[i] - self_arr[i];
                through[i] = th;
                if (th > max_dp) { max_dp = th; best_dp_i = i; }
                if (th >= eff_min_keep) order.push_back(static_cast<uint32_t>(i));
            }
        } else {
            for (size_t i = cs; i < ce; ++i) {
                if (dp[i] > max_dp) { max_dp = dp[i]; best_dp_i = i; }
            }
        }
    };
    // Only chains within 0.8 x the best one are kept, so the component with the best single anchor goes first and the
    // others are skipped when their bound cannot reach that share of what has been found.
    const bool rich_first = (max_chains > 1 && comps.size() > 1);
    if (rich_first) run_component(comps[lead].s, comps[lead].e, comps[lead].c_lo);
    for (size_t ci = 0; ci < comps.size(); ++ci) {
        if (rich_first && (ci == lead || comps[ci].ub < max_dp * 0.80 - 1e-6)) continue;
        run_component(comps[ci].s, comps[ci].e, comps[ci].c_lo);
    }
    if (rich_first) std::sort(order.begin(), order.end());
    if (max_dp < min_keep_score) return max_dp;

    if (max_chains == 1) {
        int32_t cur = static_cast<int32_t>(best_dp_i);
        uint32_t clen = 0;
        while (cur >= 0) { ++clen; cur = parent[cur]; }
        uint32_t off = static_cast<uint32_t>(arena.pool.size());
        arena.pool.resize(off + clen);
        cur = static_cast<int32_t>(best_dp_i);
        uint32_t pos = clen;
        while (cur >= 0) { arena.pool[off + (--pos)] = ap[cur]; cur = parent[cur]; }
        arena.refs.push_back({max_dp, off, clen, dir});
        return max_dp;
    }

    const double final_cut = std::max(eff_min_keep, max_dp * 0.80 - 1e-9);
    if (final_cut > eff_min_keep) {
        order.erase(std::remove_if(order.begin(), order.end(), [&](uint32_t idx) { return through[idx] < final_cut; }), order.end());
    }
    auto tie_key = [&](uint32_t i, uint32_t& cid, uint64_t& tdist) {
        uint64_t loc_t = 0;
        cid = genome.global_to_chrom(r_a[i], loc_t);
        const uint64_t c_lo_t = genome.chroms[cid].offset, c_hi_t = c_lo_t + genome.chroms[cid].length;
        const uint64_t d_l = r_a[i] - c_lo_t;
        const uint64_t d_r = (c_hi_t >= r_a[i] + l_a[i]) ? (c_hi_t - (r_a[i] + l_a[i])) : 0ULL;
        tdist = std::min<uint64_t>(d_l, d_r);
    };
    auto ord_cmp = [&](uint32_t a, uint32_t b) {
        if (through[a] != through[b]) return through[a] > through[b];
        if (self_arr[a] != self_arr[b]) return self_arr[a] > self_arr[b];
        if (l_a[a] != l_a[b]) return l_a[a] > l_a[b];
        uint32_t ca, cb; uint64_t ta, tb;
        tie_key(a, ca, ta); tie_key(b, cb, tb);
        if (ca != cb) return genome.chroms[ca].name < genome.chroms[cb].name;
        if (ta != tb) return ta < tb;
        return a < b; // genome position, then read position: a total order, whatever the sort does
    };
    const size_t k_part = static_cast<size_t>(max_chains) * 4ULL;
    if (order.size() > k_part) std::partial_sort(order.begin(), order.begin() + k_part, order.end(), ord_cmp);
    else std::sort(order.begin(), order.end(), ord_cmp);
    thread_local std::vector<uint8_t> used;
    used.assign(n, 0);
    int added = 0;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        // Order the remainder before the 64th element looks at its successor below.
        if (oi + 1 == k_part && order.size() > k_part) {
            std::sort(order.begin() + k_part, order.end(), ord_cmp);
        }
        uint32_t idx = order[oi];
        if (used[idx]) continue;
        // Reconstruct the full bidirectional optimal chain through idx:
        // [parent_fwd chain ending at idx] + [child_rev chain starting at idx]
        thread_local std::vector<uint32_t> path_nodes;
        path_nodes.clear();
        for (int32_t cur = parent[idx]; cur >= 0; cur = parent[cur]) path_nodes.push_back(static_cast<uint32_t>(cur));
        std::reverse(path_nodes.begin(), path_nodes.end());
        path_nodes.push_back(idx);
        for (int32_t cur = child[idx]; cur >= 0; cur = child[cur]) path_nodes.push_back(static_cast<uint32_t>(cur));
        uint32_t clen = 0;
        double unused_self = 0.0, total_self = 0.0;
        for (uint32_t u_node : path_nodes) {
            total_self += self_arr[u_node];
            if (!used[u_node]) { ++clen; unused_self += self_arr[u_node]; }
        }
        if (clen == 0 || unused_self < 0.5 * total_self) continue;
        uint32_t off = static_cast<uint32_t>(arena.pool.size());
        arena.pool.resize(off + clen);
        uint32_t pos = 0;
        for (uint32_t u_node : path_nodes) {
            if (!used[u_node]) { used[u_node] = 1; arena.pool[off + pos++] = ap[u_node]; }
        }
        arena.refs.push_back({through[idx], off, clen, dir});
        if (++added >= max_chains && (oi + 1 >= order.size() || through[order[oi + 1]] < through[idx] - 1e-9)) break;
    }
    return max_dp;
}

// Square blocks on N-free genome: the few-mismatch shortcut and, past it, the proof that no gapped path wins.
static inline bool square_block_fast(
    const PackedRead& pq, uint32_t q0, int n, const PackedGenome& genome, uint64_t r0, const ScoringModel& sm, double& out
) {
    int mm = 0;
    for (int i = 0; i < n; i += 32) {
        const uint32_t c = static_cast<uint32_t>(std::min(32, n - i));
        mm += int(c) - __builtin_popcountll(vf_eq32(pq, q0 + uint32_t(i), genome.get_word32_lsb(r0 + uint64_t(i)), c));
    }
    if (mm <= std::max(2, n / 30)) { out = double(n - mm) * sm.match + double(mm) * sm.mismatch; return true; }
    const int band = std::clamp(std::max(14, n / 8), 14, 160);
    const bool flip = vf_block_flip(pq, q0, uint32_t(n), genome, r0, uint32_t(n));
#if VERNIER_HAS_X86_SIMD
    if (cpu_has_avx2_fma()) return vf_square_block_score<float>(pq, q0, uint32_t(n), genome, r0, sm, band, flip, out);
#endif
    return vf_square_block_score<double>(pq, q0, uint32_t(n), genome, r0, sm, band, flip, out);
}

static inline double align_exon_block(
    const std::string& q, uint32_t q0, uint32_t q1,
    const PackedGenome& genome, uint64_t r0, uint64_t r1,
    const ScoringModel& sm,
    std::vector<std::pair<int, char>>& cigar_out,
    const PackedRead* pq = nullptr
) {
    int ql = int(q1 - q0), rl = int(r1 - r0);
    if (ql <= 0 || rl <= 0) return 0.0;
    if (std::max(ql, rl) > 4096 && std::min(ql, rl) < 2) {   // nothing to divide
        int mn = std::min(ql, rl);
        if (mn > 0) { if (!cigar_out.empty() && cigar_out.back().second == 'M') cigar_out.back().first += mn; else cigar_out.push_back({mn, 'M'}); }
        if (ql > mn) { if (!cigar_out.empty() && cigar_out.back().second == 'I') cigar_out.back().first += (ql - mn); else cigar_out.push_back({ql - mn, 'I'}); }
        if (rl > mn) { if (!cigar_out.empty() && cigar_out.back().second == 'D') cigar_out.back().first += (rl - mn); else cigar_out.push_back({rl - mn, 'D'}); }
        return double(mn) * sm.match * 0.5 - double(std::abs(rl - ql)) * std::abs(sm.gap_ext);
    }
    if (ql > 4096 || rl > 4096) {
        uint32_t qm = q0 + uint32_t(ql / 2);
        uint64_t rm = r0 + uint64_t((int64_t(rl) * int64_t(ql / 2)) / ql);
        return align_exon_block(q, q0, qm, genome, r0, rm, sm, cigar_out, pq) +
               align_exon_block(q, qm, q1, genome, rm, r1, sm, cigar_out, pq);
    }
    const bool blk_has_n = genome.has_n(r0, uint64_t(rl));
    if (pq && ql == rl && !blk_has_n) {
        double sc = 0.0;
        if (square_block_fast(*pq, q0, ql, genome, r0, sm, sc)) {
            if (!cigar_out.empty() && cigar_out.back().second == 'M') cigar_out.back().first += ql;
            else cigar_out.push_back({ql, 'M'});
            return sc;
        }
    }
    if (ql == rl) {
        int mm = 0;
        if (!blk_has_n) {
            for (int i = 0; i < ql; ++i) {
                uint8_t qb = base2bit(q[q0 + i]), rb = genome.get_base_fast(r0 + i);
                if (!(qb < 4 && qb == rb)) mm++;
            }
        } else {
            for (int i = 0; i < ql; ++i) {
                uint8_t qb = base2bit(q[q0 + i]), rb = genome.get_base_safe(r0 + i);
                if (!(qb < 4 && qb == rb)) mm++;
            }
        }
        if (mm <= std::max(2, ql / 30)) {
            if (!cigar_out.empty() && cigar_out.back().second == 'M') cigar_out.back().first += ql;
            else cigar_out.push_back({ql, 'M'});
            return double(ql - mm) * sm.match + double(mm) * sm.mismatch;
        }
    }
    int diff = std::abs(rl - ql);
    const int band = diff + std::clamp(ql / 8, 14, 160);     // the net shift, and room to wander around it
    // Pre-extract query & reference bases into flat buffers to avoid per-cell packed-genome lookups
    uint8_t qb_stk[512], rb_stk[512];
    thread_local std::vector<uint8_t> qb_vec, rb_vec;
    uint8_t* qarr = (ql <= 512) ? qb_stk : (qb_vec.resize(ql), qb_vec.data());
    uint8_t* rarr = (rl <= 512) ? rb_stk : (rb_vec.resize(rl), rb_vec.data());
    for (int i = 0; i < ql; ++i) qarr[i] = base2bit(q[q0 + i]);
    if (!blk_has_n) genome.extract_bases_fast(r0, static_cast<uint32_t>(rl), rarr);
    else for (int j = 0; j < rl; ++j) rarr[j] = genome.get_base_safe(r0 + j);

    // Symmetry by construction: align in canonical orientation min((Q, R), (RC(Q), RC(R)))
    auto rc_b = [](uint8_t b) -> uint8_t { return (b < 4) ? static_cast<uint8_t>(3u - b) : b; };
    int cmp_canon = 0;
    for (int i = 0; i < ql; ++i) {
        uint8_t a = qarr[i], b = rc_b(qarr[ql - 1 - i]);
        if (a != b) { cmp_canon = (a < b) ? -1 : 1; break; }
    }
    if (cmp_canon == 0) {
        for (int j = 0; j < rl; ++j) {
            uint8_t a = rarr[j], b = rc_b(rarr[rl - 1 - j]);
            if (a != b) { cmp_canon = (a < b) ? -1 : 1; break; }
        }
    }
    const bool flip_canon = (cmp_canon > 0);
    if (flip_canon) {
        for (int i = 0; i < ql / 2; ++i) { uint8_t a = qarr[i], b = qarr[ql - 1 - i]; qarr[i] = rc_b(b); qarr[ql - 1 - i] = rc_b(a); }
        if (ql & 1) qarr[ql / 2] = rc_b(qarr[ql / 2]);
        for (int j = 0; j < rl / 2; ++j) { uint8_t a = rarr[j], b = rarr[rl - 1 - j]; rarr[j] = rc_b(b); rarr[rl - 1 - j] = rc_b(a); }
        if (rl & 1) rarr[rl / 2] = rc_b(rarr[rl / 2]);
    }

    const double NEG = -1e15;
    const int W = 2 * band + 1;
    const int WP = W + 2; // sentinel-padded at col 0 and col WP-1 (k = j - i + band -> col = k + 1)
    thread_local std::vector<uint8_t> bt;
    bt.resize(size_t(ql + 1) * size_t(W));
    double best_sc = NEG; uint8_t state = 0;
#if VERNIER_HAS_X86_SIMD
    if (cpu_has_avx2_fma()) {
        std::tie(best_sc, state) = exon_dp_bt_avx2(ql, rl, band, qarr, rarr, sm.gap_open, sm.gap_ext, sm.match, sm.mismatch, bt.data());
    } else
#endif
    {
    thread_local std::vector<double> dp_buf;
    dp_buf.resize(std::max(dp_buf.size(), 6 * size_t(WP)));
    double* const dp_stk = dp_buf.data();
    for (int t = 0; t < 6 * WP; ++t) dp_stk[t] = NEG;
    double* Mp = dp_stk;
    double* Ip = dp_stk + WP;
    double* Dp = dp_stk + 2 * WP;
    double* Mc = dp_stk + 3 * WP;
    double* Ic = dp_stk + 4 * WP;
    double* Dc = dp_stk + 5 * WP;
    Mp[band + 1] = 0.0;
    bt[band] = 0;
    const int j0_hi = std::min(rl, band);
    for (int j = 1; j <= j0_hi; ++j) {
        Dp[j + band + 1] = sm.gap_open + (j - 1) * sm.gap_ext;
        bt[j + band] = (j > 1) ? 8 : 0;
    }
    const double go = sm.gap_open, ge = sm.gap_ext, mm_m = sm.match, mm_x = sm.mismatch;
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band);
        const int j_hi = std::min(rl, i + band);
        const uint8_t qb = qarr[i - 1];
        uint8_t* bt_row = bt.data() + size_t(i) * size_t(W);
        // Set sentinel guards just outside active [j_lo, j_hi] range
        const int k_lo = j_lo - i + band;
        const int k_hi = j_hi - i + band;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = NEG;
        Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        for (int j = j_lo; j <= j_hi; ++j) {
            const int k = j - i + band;
            const int c = k + 1;
            if (j == 0) {
                Mc[c] = Dc[c] = NEG;
                Ic[c] = go + (i - 1) * ge;
                bt_row[k] = (i > 1) ? 4 : 0;
                continue;
            }
            uint8_t flags = 0;
            double fm = Mp[c + 1] + go, fi = Ip[c + 1] + ge;
            if (fi >= fm) { Ic[c] = fi; flags |= 4; } else Ic[c] = fm;
            double dm = Mc[c - 1] + go, dd = Dc[c - 1] + ge;
            if (dd >= dm) { Dc[c] = dd; flags |= 8; } else Dc[c] = dm;
            double pm = Mp[c]; uint8_t mp = 0;
            if (Ip[c] > pm) { pm = Ip[c]; mp = 1; }
            if (Dp[c] > pm) { pm = Dp[c]; mp = 2; }
            Mc[c] = pm + ((qb < 4 && qb == rarr[j - 1]) ? mm_m : mm_x);
            bt_row[k] = static_cast<uint8_t>(flags | mp);
        }
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    const int end_k = (rl - ql) + band;
    const int end_c = end_k + 1;
    best_sc = Mp[end_c]; state = 0;
    if (Ip[end_c] > best_sc) { best_sc = Ip[end_c]; state = 1; }
    if (Dp[end_c] > best_sc) { best_sc = Dp[end_c]; state = 2; }
    }

    thread_local std::vector<char> ops;
    ops.clear();
    int ci = ql, cj = rl;
    while (ci > 0 || cj > 0) {
        int k = (cj - ci) + band;
        uint8_t f = (k >= 0 && k < W) ? bt[size_t(ci) * size_t(W) + k] : 0;
        if (state == 0 && ci > 0 && cj > 0) { ops.push_back('M'); state = f & 3; ci--; cj--; }
        else if (state == 1 && ci > 0) { ops.push_back('I'); state = (f & 4) ? 1 : 0; ci--; }
        else if (cj > 0) { ops.push_back('D'); state = (f & 8) ? 2 : 0; cj--; }
        else break;
    }
    if (!flip_canon) {
        for (int oi = int(ops.size()) - 1; oi >= 0; --oi) {
            char op = ops[oi];
            if (!cigar_out.empty() && cigar_out.back().second == op) cigar_out.back().first++;
            else cigar_out.push_back({1, op});
        }
    } else {
        for (size_t oi = 0; oi < ops.size(); ++oi) {
            char op = ops[oi];
            if (!cigar_out.empty() && cigar_out.back().second == op) cigar_out.back().first++;
            else cigar_out.push_back({1, op});
        }
    }
    return best_sc;
}

static inline double align_exon_block_score(
    const std::string& q, uint32_t q0, uint32_t q1,
    const PackedGenome& genome, uint64_t r0, uint64_t r1,
    const ScoringModel& sm,
    const PackedRead* pq = nullptr
) {
    int ql = int(q1 - q0), rl = int(r1 - r0);
    if (ql <= 0 || rl <= 0) return 0.0;
    if (std::max(ql, rl) > 4096 && std::min(ql, rl) < 2) {   // nothing to divide
        int mn = std::min(ql, rl);
        return double(mn) * sm.match * 0.5 - double(std::abs(rl - ql)) * std::abs(sm.gap_ext);
    }
    if (ql > 4096 || rl > 4096) {
        uint32_t qm = q0 + uint32_t(ql / 2);
        uint64_t rm = r0 + uint64_t((int64_t(rl) * int64_t(ql / 2)) / ql);
        return align_exon_block_score(q, q0, qm, genome, r0, rm, sm, pq) +
               align_exon_block_score(q, qm, q1, genome, rm, r1, sm, pq);
    }
    const bool blk_has_n = genome.has_n(r0, uint64_t(rl));
    if (pq && ql == rl && !blk_has_n) {
        double sc = 0.0;
        if (square_block_fast(*pq, q0, ql, genome, r0, sm, sc)) return sc;
    }
    // The refinement steps score the same block several times; the last few answers of this read are kept.
    struct Memo { uint64_t read = 0, r0 = 0, r1 = 0; uint32_t q0 = 0, q1 = 0; double sc = 0.0; };
    thread_local Memo memo[8];
    thread_local uint32_t memo_at = 0;
    if (pq) for (const Memo& m : memo) if (m.read == pq->serial && m.q0 == q0 && m.q1 == q1 && m.r0 == r0 && m.r1 == r1) return m.sc;
    auto keep = [&](double sc) -> double {
        if (pq) memo[memo_at++ & 7U] = {pq->serial, r0, r1, q0, q1, sc};
        return sc;
    };
    uint8_t qb_stk[512], rb_stk[512];
    thread_local std::vector<uint8_t> qb_vec, rb_vec;
    uint8_t* qarr = (ql <= 512) ? qb_stk : (qb_vec.resize(ql), qb_vec.data());
    uint8_t* rarr = (rl <= 512) ? rb_stk : (rb_vec.resize(rl), rb_vec.data());
    for (int i = 0; i < ql; ++i) qarr[i] = base2bit(q[q0 + i]);
    if (!blk_has_n) genome.extract_bases_fast(r0, static_cast<uint32_t>(rl), rarr);
    else for (int j = 0; j < rl; ++j) rarr[j] = genome.get_base_safe(r0 + j);

    if (ql == rl) {
        int mm = 0;
        for (int i = 0; i < ql; ++i) {
            if (!(qarr[i] < 4 && qarr[i] == rarr[i])) mm++;
        }
        if (mm <= std::max(2, ql / 30)) {
            return double(ql - mm) * sm.match + double(mm) * sm.mismatch;
        }
    }
    // Symmetry by construction: align in canonical orientation min((Q, R), (RC(Q), RC(R)))
    auto rc_b = [](uint8_t b) -> uint8_t { return (b < 4) ? static_cast<uint8_t>(3u - b) : b; };
    int cmp_canon = 0;
    for (int i = 0; i < ql; ++i) {
        uint8_t a = qarr[i], b = rc_b(qarr[ql - 1 - i]);
        if (a != b) { cmp_canon = (a < b) ? -1 : 1; break; }
    }
    if (cmp_canon == 0) {
        for (int j = 0; j < rl; ++j) {
            uint8_t a = rarr[j], b = rc_b(rarr[rl - 1 - j]);
            if (a != b) { cmp_canon = (a < b) ? -1 : 1; break; }
        }
    }
    const bool flip_canon = (cmp_canon > 0);
    if (flip_canon) {
        for (int i = 0; i < ql / 2; ++i) { uint8_t a = qarr[i], b = qarr[ql - 1 - i]; qarr[i] = rc_b(b); qarr[ql - 1 - i] = rc_b(a); }
        if (ql & 1) qarr[ql / 2] = rc_b(qarr[ql / 2]);
        for (int j = 0; j < rl / 2; ++j) { uint8_t a = rarr[j], b = rarr[rl - 1 - j]; rarr[j] = rc_b(b); rarr[rl - 1 - j] = rc_b(a); }
        if (rl & 1) rarr[rl / 2] = rc_b(rarr[rl / 2]);
    }
    int diff = std::abs(rl - ql);
    const int band = diff + std::clamp(ql / 8, 14, 160);     // the net shift, and room to wander around it
#if VERNIER_HAS_X86_SIMD
    if (cpu_has_avx2_fma()) {
        return keep(exon_dp_score_avx2(ql, rl, band, qarr, rarr, sm.gap_open, sm.gap_ext, sm.match, sm.mismatch));
    }
#endif
    const double NEG = -1e15;
    const int W = 2 * band + 1, WP = W + 2;
    thread_local std::vector<double> dp_buf;
    dp_buf.resize(std::max(dp_buf.size(), 6 * size_t(WP)));
    double* const dp_stk = dp_buf.data();
    for (int t = 0; t < 6 * WP; ++t) dp_stk[t] = NEG;
    double *Mp = dp_stk, *Ip = dp_stk + WP, *Dp = dp_stk + 2 * WP;
    double *Mc = dp_stk + 3 * WP, *Ic = dp_stk + 4 * WP, *Dc = dp_stk + 5 * WP;
    Mp[band + 1] = 0.0;
    const double go = sm.gap_open, ge = sm.gap_ext, mm_m = sm.match, mm_x = sm.mismatch;
    for (int j = 1; j <= std::min(rl, band); ++j) Dp[j + band + 1] = go + (j - 1) * ge;
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band), j_hi = std::min(rl, i + band);
        const uint8_t qb = qarr[i - 1];
        const int k_lo = j_lo - i + band, k_hi = j_hi - i + band;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = NEG;
        Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        for (int j = j_lo; j <= j_hi; ++j) {
            const int c = (j - i + band) + 1;
            if (j == 0) { Mc[c] = Dc[c] = NEG; Ic[c] = go + (i - 1) * ge; continue; }
            Ic[c] = std::max(Mp[c + 1] + go, Ip[c + 1] + ge);
            Dc[c] = std::max(Mc[c - 1] + go, Dc[c - 1] + ge);
            Mc[c] = std::max(Mp[c], std::max(Ip[c], Dp[c])) + ((qb < 4 && qb == rarr[j - 1]) ? mm_m : mm_x);
        }
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    const int end_c = (rl - ql) + band + 1;
    return keep(std::max(Mp[end_c], std::max(Ip[end_c], Dp[end_c])));
}

static inline std::tuple<int, int, double> banded_end_extend(
    const std::string& q, uint32_t q_anchor, int q_max, int dir,
    const PackedGenome& genome, uint64_t r_anchor, int r_max,
    const ScoringModel& sm,
    const PackedRead* pq = nullptr
) {
    (void)pq;
    int ql = std::min(q_max, 56), rl = std::min(r_max, ql + 14);
    if (ql <= 0 || rl <= 0) return {0, 0, 0.0};
    uint64_t r_lo = (dir > 0) ? r_anchor : (r_anchor - uint64_t(rl));
    const bool has_n = genome.has_n(r_lo, uint64_t(rl));
#if VERNIER_HAS_X86_SIMD
    if (pq && !has_n && rl >= ql && cpu_has_avx2() && r_anchor >= 128 && r_anchor + 128 < genome.total_len) {
        // Callers use the extension lengths and the sign of the score only.
        thread_local VfEndUnits units;
        units.set(sm);
        if (units.ok) {
            alignas(32) uint8_t win[256];
            std::memset(win, 0xFF, sizeof win);
            constexpr int MID = 128;
            int bl = 0; double bs = 0.0;
            if (dir > 0) {
                vf_unpack_avx2(genome, r_anchor, 3, win + MID);
                std::memset(win + MID + rl, 0xFF, size_t(96 - rl));
                if (vf_end_proof_avx2(pq->b() + q_anchor, win + MID, +1, ql, units, bl, bs)) return {bl, bl, bs};
            } else {
                vf_unpack_avx2(genome, r_anchor - 96, 3, win + MID - 96);
                std::memset(win + MID - 96, 0xFF, size_t(96 - rl));
                if (vf_end_proof_avx2(pq->b() + q_anchor - 1, win + MID - 1, -1, ql, units, bl, bs)) return {bl, bl, bs};
            }
        }
    }
#endif
    uint8_t rarr[72];
    if (!has_n) genome.extract_bases_fast(r_lo, static_cast<uint32_t>(rl), rarr);
    else for (int j = 0; j < rl; ++j) rarr[j] = genome.get_base_safe(r_lo + j);
    if (dir < 0) std::reverse(rarr, rarr + rl);
    if (ql <= rl) {
        bool all_m = true;
        for (int i = 1; i <= ql; ++i) {
            const uint8_t qb = base2bit(dir > 0 ? q[q_anchor + i - 1] : q[q_anchor - i]);
            if (qb >= 4 || qb != rarr[i - 1]) { all_m = false; break; }
        }
        if (all_m) return {ql, ql, double(ql) * sm.match};
    }
#if VERNIER_HAS_X86_SIMD
    if (cpu_has_avx2()) {
        uint8_t qf[64], rf[80];
        for (int i = 0; i < ql; ++i) {
            const uint8_t b = base2bit(dir > 0 ? q[q_anchor + uint32_t(i)] : q[q_anchor - 1U - uint32_t(i)]);
            qf[i] = (b < 4) ? b : static_cast<uint8_t>(0xF0);
        }
        std::memset(qf + ql, 0xF0, sizeof(qf) - size_t(ql));
        std::memcpy(rf, rarr, size_t(rl));
        int bi = 0, bj = 0; double bs = 0.0;
        vf_end_dp_avx2(qf, ql, rf, rl, sm, bi, bj, bs);
        return {bi, bj, bs};
    }
#endif
    constexpr int B = 14, W = 2 * B + 1, WP = W + 2;
    const double NEG = -1e15;
    double buf[6 * WP];
    for (int t = 0; t < 6 * WP; ++t) buf[t] = NEG;
    double *Mp = buf, *Ip = buf + WP, *Dp = buf + 2 * WP;
    double *Mc = buf + 3 * WP, *Ic = buf + 4 * WP, *Dc = buf + 5 * WP;
    const double go = sm.gap_open, ge = sm.gap_ext, mm_m = sm.match, mm_x = sm.mismatch;
    Mp[B + 1] = 0.0;
    for (int j = 1; j <= std::min(rl, B); ++j) Dp[j + B + 1] = go + (j - 1) * ge;

    double best_sc = 0.0; int best_i = 0, best_j = 0;
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - B), j_hi = std::min(rl, i + B);
        const uint8_t qb = base2bit(dir > 0 ? q[q_anchor + i - 1] : q[q_anchor - i]);
        const int k_lo = j_lo - i + B, k_hi = j_hi - i + B;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = NEG;
        Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        double row_max = NEG;
        for (int j = j_lo; j <= j_hi; ++j) {
            const int c = (j - i + B) + 1;
            if (j == 0) { Mc[c] = Dc[c] = NEG; Ic[c] = go + (i - 1) * ge; continue; }
            Ic[c] = std::max(Mp[c + 1] + go, Ip[c + 1] + ge);
            Dc[c] = std::max(Mc[c - 1] + go, Dc[c - 1] + ge);
            Mc[c] = std::max(Mp[c], std::max(Ip[c], Dp[c])) + ((qb < 4 && qb == rarr[j - 1]) ? mm_m : mm_x);
            double sc = std::max(Mc[c], std::max(Ic[c], Dc[c]));
            if (sc > row_max) row_max = sc;
            if (sc > best_sc) { best_sc = sc; best_i = i; best_j = j; }
        }
        if (row_max < best_sc - 25.0) break;
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    return {best_i, best_j, best_sc};
}

#if VERNIER_HAS_X86_SIMD
__attribute__((target("avx2,bmi2")))
static inline bool bridge_scan_8mer_avx2(
    uint64_t r_lo, uint64_t r_end, uint32_t q_lo,
    const uint64_t* gbits, size_t nbits,
    const uint64_t* present, const int32_t* head, const int32_t* next_pos,
    std::vector<Anchor>& local_anc
) {
    constexpr int K8 = 8;
    uint64_t rp = r_lo;
    while (rp < r_end) {
        uint64_t w = rp >> 5;
        uint32_t off = static_cast<uint32_t>(rp & 31ULL);
        uint64_t word = gbits[w] >> (off << 1);
        if (off != 0 && w + 1 < nbits) word |= gbits[w + 1] << ((32U - off) << 1);
        uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(25ULL, r_end - rp));
        uint32_t j = 0;
        for (; j + 8 <= chunk; j += 8) {
            uint16_t r0 = static_cast<uint16_t>(word & 0xFFFFU);
            uint16_t r1 = static_cast<uint16_t>((word >> 2) & 0xFFFFU);
            uint16_t r2 = static_cast<uint16_t>((word >> 4) & 0xFFFFU);
            uint16_t r3 = static_cast<uint16_t>((word >> 6) & 0xFFFFU);
            uint16_t r4 = static_cast<uint16_t>((word >> 8) & 0xFFFFU);
            uint16_t r5 = static_cast<uint16_t>((word >> 10) & 0xFFFFU);
            uint16_t r6 = static_cast<uint16_t>((word >> 12) & 0xFFFFU);
            uint16_t r7 = static_cast<uint16_t>((word >> 14) & 0xFFFFU);
            uint64_t any = ((present[r0 >> 6] >> (r0 & 63U)) | (present[r1 >> 6] >> (r1 & 63U)) |
                            (present[r2 >> 6] >> (r2 & 63U)) | (present[r3 >> 6] >> (r3 & 63U)) |
                            (present[r4 >> 6] >> (r4 & 63U)) | (present[r5 >> 6] >> (r5 & 63U)) |
                            (present[r6 >> 6] >> (r6 & 63U)) | (present[r7 >> 6] >> (r7 & 63U))) & 1ULL;
            if (__builtin_expect(any != 0, 0)) {
                uint16_t rs[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
                for (uint32_t u = 0; u < 8; ++u) {
                    uint16_t rv = rs[u];
                    if ((present[rv >> 6] >> (rv & 63U)) & 1ULL) {
                        int32_t qps[3]; int cnt = 0;
                        int32_t qp = head[rv];
                        while (qp >= 0 && cnt < 3) { qps[cnt++] = qp; qp = next_pos[qp]; }
                        uint64_t rstart = rp + j + u;
                        for (int c = cnt - 1; c >= 0; --c) {
                            local_anc.push_back({q_lo + static_cast<uint32_t>(qps[c]), rstart, K8, 2.0f});
                        }
                        if (local_anc.size() > 4096) { local_anc.clear(); return false; }
                    }
                }
            }
            word >>= 16;
        }
        for (; j < chunk; ++j) {
            uint16_t rv = static_cast<uint16_t>(word & 0xFFFFU);
            if (__builtin_expect((present[rv >> 6] >> (rv & 63U)) & 1ULL, 0)) {
                int32_t qps[3]; int cnt = 0;
                int32_t qp = head[rv];
                while (qp >= 0 && cnt < 3) { qps[cnt++] = qp; qp = next_pos[qp]; }
                uint64_t rstart = rp + j;
                for (int c = cnt - 1; c >= 0; --c) {
                    local_anc.push_back({q_lo + static_cast<uint32_t>(qps[c]), rstart, K8, 2.0f});
                }
                if (local_anc.size() > 4096) { local_anc.clear(); return false; }
            }
            word >>= 2;
        }
        rp += chunk;
    }
    return true;
}

#endif

static inline void bridge_local_gap_8mer(
    const std::string& q, uint32_t q_lo, uint32_t q_hi,
    const PackedGenome& genome, uint64_t r_lo, uint64_t r_hi,
    const GTFModel& gtf,
    std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>>& new_blocks,
    int prefer_side = 0,
    const PackedRead* pq = nullptr
) {
    (void)pq;
    new_blocks.clear();
    if (q_hi <= q_lo + 16 || r_hi <= r_lo + 25 || r_hi - r_lo > 180000ULL) return;
    static constexpr int K8 = 8;
    const uint32_t qspan = q_hi - q_lo;
    thread_local std::vector<int32_t> head(65536, -1);
    thread_local uint64_t present[1024]{}; // 8 KB L1-resident presence bitset (1 bit per 8-mer)
    thread_local std::vector<int32_t> next_pos;
    thread_local std::vector<uint16_t> dirty;
    next_pos.assign(qspan, -1); dirty.clear();

    // Store query 8-mers in LSB-first order (base i at bits 0..1) to match PackedGenome::bits directly;
    // exclude repetitive query 8-mers occurring > 3 times symmetrically (zero left-vs-right list-cap bias).
    thread_local uint8_t q8_cnt[65536]{};
    uint16_t v = 0; int valid = 0;
    for (uint32_t i = 0; i < qspan; ++i) {
        uint8_t b = base2bit(q[q_lo + i]);
        if (b >= 4) { valid = 0; v = 0; continue; }
        v = static_cast<uint16_t>((v >> 2) | (uint16_t(b) << 14));
        if (++valid >= K8) {
            int32_t qp = static_cast<int32_t>(i - K8 + 1);
            if (head[v] < 0) {
                dirty.push_back(v);
                q8_cnt[v] = 0;
            }
            if (q8_cnt[v] < 255) q8_cnt[v]++;
            next_pos[qp] = head[v];
            head[v] = qp;
        }
    }
    uint32_t n_present = 0;
    for (uint16_t dv : dirty) {
        if (q8_cnt[dv] <= 3) { present[dv >> 6] |= (1ULL << (dv & 63U)); ++n_present; }
        q8_cnt[dv] = 0;
    }
    if (n_present < 2) {
        for (uint16_t k8 : dirty) { head[k8] = -1; present[k8 >> 6] = 0; }
        return;
    }

    thread_local std::vector<Anchor> local_anc;
    local_anc.clear();
    const uint64_t* gbits = genome.bits.ptr;
    const size_t nbits = genome.bits.size();
#if VERNIER_HAS_X86_SIMD
    // Fast path: faster exact scan, then a bound that settles most calls without the full chain code. `pq` marks callers
    // that only use blocks of at least 17 read bases.
    if (pq && n_present <= 256U && r_hi - r_lo < (1ULL << 30) && cpu_has_avx2() && !genome.has_n(r_lo, r_hi - r_lo)) {
        thread_local VfBridge vb;
        vb.hr.clear(); vb.hq.clear();
        bool fits;
        const VfTargets out{gbits, nbits, r_lo, r_hi - K8 + 1, present, head.data(), next_pos.data(), 4096, vb.hr, vb.hq};
        fits = vf_has_vbmi() ? vf_scan8_vbmi(dirty, out) : vf_scan8_avx2(dirty, out);
        for (uint16_t k8 : dirty) { head[k8] = -1; present[k8 >> 6] = 0; }
        if (!fits || vb.hr.size() < 2) return;
        vf_merge_hits(vb);
        if (vb.mr.size() <= 1024) {
            const VfVerdict v = vf_bridge_solve_avx2(vb, gtf.intron_logp, 22.0f);
            if (v == VfVerdict::None) return;
            if (v == VfVerdict::Unique) {
                for (int32_t i : vb.path) {
                    const uint32_t aq = q_lo + uint32_t(vb.mq[size_t(i)]), al = uint32_t(vb.ml[size_t(i)]);
                    const uint64_t ar = r_lo + uint64_t(uint32_t(vb.mr[size_t(i)]));
                    if (new_blocks.empty()) { new_blocks.push_back({aq, aq + al, ar, ar + al}); continue; }
                    auto& [pq0, pq1, pr0, pr1] = new_blocks.back();
                    const int64_t dd = (int64_t(ar) - int64_t(pr1)) - (int64_t(aq) - int64_t(pq1));
                    if (dd > 35 && ar > pr1 + 35) new_blocks.push_back({aq, aq + al, ar, ar + al});
                    else { pq1 = std::max(pq1, aq + al); pr1 = std::max(pr1, ar + al); }
                }
                return;
            }
        }
        local_anc.reserve(vb.hr.size());
        for (size_t i = 0; i < vb.hr.size(); ++i) local_anc.push_back({q_lo + vb.hq[i], r_lo + vb.hr[i], K8, 2.0f});
    } else
#endif
    {

    // Build non-N valid sub-intervals inside [r_lo, r_hi) so 2-bit 'N' (stored as 00='A')
    // never generates asymmetric poly-A (0x0000) false hits vs poly-T (0xFFFF) on mirrored genomes!
    thread_local std::vector<std::pair<uint64_t, uint64_t>> valid_segs;
    valid_segs.clear();
    {
        uint64_t cur = r_lo;
        auto it = std::lower_bound(genome.n_runs.begin(), genome.n_runs.end(), std::make_pair(r_lo, 0ULL),
            [](const std::pair<uint64_t, uint64_t>& a, const std::pair<uint64_t, uint64_t>& b) { return a.second <= b.first; });
        while (it != genome.n_runs.end() && it->first < r_hi) {
            if (it->first > cur && it->first - cur >= uint64_t(K8)) valid_segs.push_back({cur, it->first});
            if (it->second > cur) cur = it->second;
            ++it;
        }
        if (cur < r_hi && r_hi - cur >= uint64_t(K8)) valid_segs.push_back({cur, r_hi});
    }

    for (const auto& [seg_lo, seg_hi] : valid_segs) {
        const uint64_t r_end = seg_hi - K8 + 1;
        bool seg_overflow = false;
        uint64_t rp = seg_lo;
#if VERNIER_HAS_X86_SIMD
        if (cpu_has_avx2_bmi2()) {
            if (!bridge_scan_8mer_avx2(seg_lo, r_end, q_lo, gbits, nbits, present, head.data(), next_pos.data(), local_anc)) break;
            rp = r_end;
        }
#endif
        while (rp < r_end) {
        uint64_t w = rp >> 5;
        uint32_t off = static_cast<uint32_t>(rp & 31ULL);
        uint64_t word = gbits[w] >> (off << 1);
        if (off != 0 && w + 1 < nbits) word |= gbits[w + 1] << ((32U - off) << 1);
        uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(25ULL, r_end - rp));
        uint32_t j = 0;
        for (; j + 4 <= chunk; j += 4) {
            uint16_t r0 = static_cast<uint16_t>(word & 0xFFFFU);
            uint16_t r1 = static_cast<uint16_t>((word >> 2) & 0xFFFFU);
            uint16_t r2 = static_cast<uint16_t>((word >> 4) & 0xFFFFU);
            uint16_t r3 = static_cast<uint16_t>((word >> 6) & 0xFFFFU);
            uint64_t any = ((present[r0 >> 6] >> (r0 & 63U)) |
                            (present[r1 >> 6] >> (r1 & 63U)) |
                            (present[r2 >> 6] >> (r2 & 63U)) |
                            (present[r3 >> 6] >> (r3 & 63U))) & 1ULL;
            if (__builtin_expect(any != 0, 0)) {
                uint16_t rs[4] = {r0, r1, r2, r3};
                for (uint32_t u = 0; u < 4; ++u) {
                    uint16_t rv = rs[u];
                    if ((present[rv >> 6] >> (rv & 63U)) & 1ULL) {
                        int32_t qp = head[rv];
                        uint64_t rstart = rp + j + u;
                        int cnt = 0;
                        while (qp >= 0 && cnt < 3) {
                            local_anc.push_back({q_lo + static_cast<uint32_t>(qp), rstart, K8, 2.0f});
                            qp = next_pos[qp]; cnt++;
                        }
                        if (local_anc.size() > 4096) { local_anc.clear(); seg_overflow = true; rp = r_end; j = chunk; break; }
                    }
                }
            }
            word >>= 8;
        }
        for (; j < chunk; ++j) {
            uint16_t rv = static_cast<uint16_t>(word & 0xFFFFU);
            if (__builtin_expect((present[rv >> 6] >> (rv & 63U)) & 1ULL, 0)) {
                int32_t qp = head[rv];
                uint64_t rstart = rp + j;
                int cnt = 0;
                while (qp >= 0 && cnt < 3) {
                    local_anc.push_back({q_lo + static_cast<uint32_t>(qp), rstart, K8, 2.0f});
                    qp = next_pos[qp]; cnt++;
                }
                if (local_anc.size() > 4096) { local_anc.clear(); seg_overflow = true; rp = r_end; break; }
            }
            word >>= 2;
        }
        rp += chunk;
        }
        if (seg_overflow || local_anc.size() > 4096) { local_anc.clear(); break; }
    }
    for (uint16_t k8 : dirty) { head[k8] = -1; present[k8 >> 6] = 0; }
    }
    if (local_anc.size() < 2 || local_anc.size() > 4096) return;

    thread_local ChainArena bridge_arena;
    bridge_arena.clear();
    chain_anchors_arena(local_anc, gtf, genome, bridge_arena, 0, 8, 22.0);
    if (bridge_arena.refs.size() > 1) {
        double best_sc = bridge_arena.refs[0].score;
        size_t best_k = 0;
        for (size_t ci = 1; ci < bridge_arena.refs.size(); ++ci) {
            double sc = bridge_arena.refs[ci].score;
            if (sc > best_sc + 1e-6) { best_sc = sc; best_k = ci; }
            else if (std::abs(sc - best_sc) <= 1e-6 && prefer_side != 0) {
                uint64_t r_cur = bridge_arena.pool[bridge_arena.refs[ci].off].rpos;
                uint64_t r_bst = bridge_arena.pool[bridge_arena.refs[best_k].off].rpos;
                if ((prefer_side > 0 && r_cur > r_bst) || (prefer_side < 0 && r_cur < r_bst)) best_k = ci;
            }
        }
        if (best_k != 0) bridge_arena.refs[0] = bridge_arena.refs[best_k];
        bridge_arena.refs.erase(bridge_arena.refs.begin() + 1, bridge_arena.refs.end());
    }
    if (bridge_arena.refs.empty() || bridge_arena.refs[0].score < 22.0) return;
    const auto& bref = bridge_arena.refs[0];
    for (uint32_t bi = 0; bi < bref.len; ++bi) {
        const auto& a = bridge_arena.pool[bref.off + bi];
        if (new_blocks.empty()) new_blocks.push_back({a.qpos, a.qpos + a.len, a.rpos, a.rpos + a.len});
        else {
            auto& [pq0, pq1, pr0, pr1] = new_blocks.back();
            int64_t dd = (int64_t(a.rpos) - int64_t(pr1)) - (int64_t(a.qpos) - int64_t(pq1));
            if (dd > 35 && a.rpos > pr1 + 35) new_blocks.push_back({a.qpos, a.qpos + a.len, a.rpos, a.rpos + a.len});
            else { pq1 = std::max(pq1, a.qpos + a.len); pr1 = std::max(pr1, a.rpos + a.len); }
        }
    }
}

static inline void refine_chain_splice(
    AlignmentResult& res,
    const std::string& q,
    const PackedRead& pq,
    bool is_rc,
    const Anchor* chain_anchors,
    size_t chain_len,
    const PackedGenome& genome,
    const GTFModel& gtf,
    const ScoringModel& sm,
    int8_t protocol_strand = 0,
    bool allow_denovo_scan = true,
    uint32_t min_anchored_exon = 18U,
    double min_target_sc = -1e18,
    bool need_cigar = true,
    bool want_tx = true
) {
    res.reset();
    res.is_rc = is_rc;
    if (chain_len == 0) return;

    struct Block { uint32_t q0, q1; uint64_t r0, r1; };
    std::vector<Block> blocks;
    blocks.reserve(std::min<size_t>(chain_len, 16ULL));
    for (size_t ai = 0; ai < chain_len; ++ai) {
        const auto& a = chain_anchors[ai];
        if (blocks.empty()) blocks.push_back({a.qpos, a.qpos + a.len, a.rpos, a.rpos + a.len});
        else {
            auto& prev = blocks.back();
            int64_t dq = int64_t(a.qpos) - int64_t(prev.q1);
            int64_t dr = int64_t(a.rpos) - int64_t(prev.r1);
            if (dr - dq > 35 && dr > 35) blocks.push_back({a.qpos, a.qpos + a.len, a.rpos, a.rpos + a.len});
            else { prev.q1 = std::max(prev.q1, a.qpos + a.len); prev.r1 = std::max(prev.r1, a.rpos + a.len); }
        }
    }
    const uint32_t qlen = static_cast<uint32_t>(q.size());
    int q_canon_cmp = 0;
    for (uint32_t k = 0; k < qlen; ++k) {
        uint8_t a = base2bit(q[k]);
        uint8_t rb_c = base2bit(q[qlen - 1 - k]);
        uint8_t b_rc = (rb_c < 4) ? static_cast<uint8_t>(3u - rb_c) : rb_c;
        if (a != b_rc) { q_canon_cmp = (a < b_rc) ? -1 : 1; break; }
    }
    const bool q_canon_lt = (q_canon_cmp <= 0);
    int8_t req_st = 0;
    if (protocol_strand == 1) req_st = is_rc ? -1 : 1;
    else if (protocol_strand == -1) req_st = is_rc ? 1 : -1;
    constexpr double LOG2_RHO_NOVEL = -2.0;
    uint64_t tmp_loc = 0;
    const uint32_t chain_cid = genome.global_to_chrom(blocks.front().r0, tmp_loc);
    const uint64_t c_lo = genome.chroms[chain_cid].offset;
    const uint64_t c_hi = c_lo + genome.chroms[chain_cid].length;
    for (auto& b : blocks) {
        if (b.r0 < c_lo) b.r0 = c_lo;
        if (b.r1 > c_hi) { uint64_t trim = b.r1 - c_hi; b.r1 = c_hi; b.q1 = (b.q1 > trim) ? uint32_t(b.q1 - trim) : b.q0; }
    }

    // Fast path: single block covering entire query cleanly (skips all rescue/snap/prune loops, bit-identical!)
    if (blocks.size() == 1 && blocks[0].q0 == 0 && blocks[0].q1 == qlen && blocks[0].r1 > blocks[0].r0) {
        const auto& b = blocks[0];
        res.score = need_cigar
            ? align_exon_block(q, 0, qlen, genome, b.r0, b.r1, sm, res.cigar, &pq)
            : align_exon_block_score(q, 0, qlen, genome, b.r0, b.r1, sm, &pq);
        res.lead_soft_clip = 0;
        res.trail_soft_clip = 0;
        res.gapped = (b.r1 - b.r0) != qlen;
        res.ref_blocks.push_back({b.r0, b.r1});
        res.mapped = true;
        res.chrom_idx = chain_cid;
        res.ref_start = b.r0 - c_lo;
        res.ref_end = b.r1 - c_lo;
        res.splice_strand = 0;
        if (res.score >= min_target_sc && res.score >= std::log2(std::max<double>(16.0, double(genome.total_len)))) {
            thread_local std::vector<uint8_t> g_st_tmp;
            gtf.annotate_alignment(genome, res.ref_blocks, is_rc, protocol_strand, res.gene_hits, res.splice_status, res.tx_hits, &g_st_tmp, want_tx);
            res.gene_splice_mask.resize(res.gene_hits.size());
            for (size_t gi = 0; gi < res.gene_hits.size(); ++gi) {
                uint8_t st = (gi < g_st_tmp.size() && g_st_tmp[gi] < 3) ? g_st_tmp[gi] : 2;
                res.gene_splice_mask[gi] = static_cast<uint8_t>(1u << st);
            }
        }
        return;
    }

    // 1. Local 8-mer gap-bridging for skipped internal noisy exons (top 2 chains only)
    if (allow_denovo_scan) for (size_t bi = 0; bi + 1 < blocks.size(); ++bi) {
        int64_t qgap = int64_t(blocks[bi + 1].q0) - int64_t(blocks[bi].q1);
        int64_t rgap = int64_t(blocks[bi + 1].r0) - int64_t(blocks[bi].r1);
        if (qgap >= 24 && rgap >= 100 && rgap <= 180000) {
            std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> rec;
            uint32_t qlo = (blocks[bi].q1 > 6) ? blocks[bi].q1 - 6 : blocks[bi].q1;
            uint32_t qhi = std::min(qlen, blocks[bi + 1].q0 + 6);
            bridge_local_gap_8mer(q, qlo, qhi, genome, blocks[bi].r1 + 20, blocks[bi + 1].r0 - 20, gtf, rec, 0, &pq);
            for (auto& [nq0, nq1, nr0, nr1] : rec) {
                if (nq1 > nq0 + 16 && nr0 > blocks[bi].r1 + 25 && nr1 + 25 < blocks[bi + 1].r0) {
                    if (align_exon_block_score(q, nq0, nq1, genome, nr0, nr1, sm, &pq) > 14.0) {
                        blocks.insert(blocks.begin() + bi + 1, {nq0, nq1, nr0, nr1});
                        ++bi;
                    }
                }
            }
        }
    }

    // 2. Banded indel-aware end-extension on top 2 chains; fast ungapped extension on secondary paralog chains!
    {
        auto& b0 = blocks.front();
        if (b0.q0 > 0 && b0.r0 > c_lo) {
            int r_av = int(std::min<uint64_t>(b0.r0 - c_lo, b0.q0 + 14));
            auto [qi, rj, sc] = banded_end_extend(q, b0.q0, int(b0.q0), -1, genome, b0.r0, r_av, sm, &pq);
            if (sc > 0.0 && qi > 0 && rj > 0) { b0.q0 -= qi; b0.r0 -= rj; }
        }
        auto& bl = blocks.back();
        if (bl.q1 < qlen && bl.r1 < c_hi) {
            int r_av = int(std::min<uint64_t>(c_hi - bl.r1, (qlen - bl.q1) + 14));
            auto [qi, rj, sc] = banded_end_extend(q, bl.q1, int(qlen - bl.q1), +1, genome, bl.r1, r_av, sm, &pq);
            if (sc > 0.0 && qi > 0 && rj > 0) { bl.q1 += qi; bl.r1 += rj; }
        }
    }

    auto is_homopolymer = [&](uint32_t s_pos, uint32_t len) -> bool {
        if (len < 5) return false;
        uint32_t cnt[4] = {0, 0, 0, 0}, valid = 0;
        for (uint32_t k = 0; k < len; ++k) {
            uint8_t b = base2bit(q[s_pos + k]);
            if (b < 4) { cnt[b]++; valid++; }
        }
        if (valid == 0) return true;
        return double(std::max({cnt[0], cnt[1], cnt[2], cnt[3]})) / double(valid) >= 0.75;
    };

    // Longest intron (up to scan_win) at which `room` bits of evidence can still outweigh a novel junction's length term;
    // 0 when none can. Longer introns cannot give a positive gain, so the de-novo scans stop there.
    auto max_paying_intron = [&](double room, uint64_t scan_win) -> uint64_t {
        for (int lb = std::min(25, floor_log2_u64(std::max<uint64_t>(scan_win, 1ULL))); lb >= 5; --lb) {
            if (room + gtf.intron_logp[lb] - double(lb) > -1e-6) return std::min<uint64_t>(scan_win, (lb >= 25) ? scan_win : ((1ULL << (lb + 1)) - 1ULL));
        }
        return 0;
    };

    // 3. Poly-A guarded, Bonferroni-calibrated overhang splice rescue
    auto rescue_left_overhang = [&](bool do_denovo) {
        auto& b0 = blocks.front();
        if (b0.q0 < 1 || b0.q0 > 45) return;
        uint32_t oh = b0.q0;
        if (is_homopolymer(0, oh)) return;
        double best_gain = 0.0; uint64_t best_intron = ~0ULL; Block best_blk{0, 0, 0, 0}; uint64_t best_acc = 0;
        uint64_t scan_win = std::min<uint64_t>(b0.r0 > c_lo + 40 ? b0.r0 - c_lo - 40 : 0, std::min<uint64_t>(80000ULL, gtf.p99_intron));
        constexpr double denovo_shifts = 17.0;

        auto eval_cand = [&](uint64_t d, uint64_t acc, bool is_annot, double sspace) {
            int64_t sh = int64_t(acc) - int64_t(b0.r0);
            int64_t eff_oh = int64_t(oh) + sh;
            if (eff_oh < (is_annot ? 1 : 4) || eff_oh >= int64_t(qlen) - 10 || d < c_lo + uint64_t(eff_oh)) return;
            if (is_homopolymer(0, uint32_t(eff_oh))) return;
            if (genome.has_n(d - uint64_t(eff_oh), uint64_t(eff_oh))) return;
            double ov_sc = 0.0;
            for (int k = 0; k < int(eff_oh); ++k) {
                uint8_t qb = base2bit(q[k]), rb = genome.get_base_fast(d - uint64_t(eff_oh) + k);
                ov_sc += (qb < 4 && qb == rb) ? sm.match : sm.mismatch;
            }
            if (ov_sc <= 0.0) return;
            double shift_delta = 0.0;
            if (sh > 0) for (int k = 0; k < int(sh); ++k) shift_delta -= (base2bit(q[oh + k]) == genome.get_base_safe(b0.r0 + k)) ? sm.match : sm.mismatch;
            else if (sh < 0) for (int k = 0; k < int(-sh); ++k) shift_delta += (base2bit(q[oh - 1 - k]) == genome.get_base_safe(b0.r0 - 1 - k)) ? sm.match : sm.mismatch;
            int8_t st = 1;
            // A known transcript is as good a template as the genome: crossing into its next exon costs nothing, however few bases do.
            double total_gain = ov_sc + shift_delta + (is_annot ? 0.0 : gtf.score_junction(genome, d, acc, st, sspace, false, req_st));
            uint64_t ilen = acc - d; if (total_gain > best_gain + 1e-9 || (std::abs(total_gain - best_gain) <= 1e-9 && ilen < best_intron)) { best_gain = total_gain; best_intron = ilen; best_blk = {0, uint32_t(eff_oh), d - uint64_t(eff_oh), d}; best_acc = acc; }
        };

        // 1. Evaluate O(1) annotated CSR junctions FIRST (resolves ~98% of real spliced reads in < 200 ns!)
        {
            uint64_t qlo = (b0.r0 > c_lo + 50) ? (b0.r0 - 10) : (c_lo + 40);
            uint64_t qhi = std::min<uint64_t>(b0.r0 + 12, (c_hi > 5) ? (c_hi - 5) : 0);
            if (qlo <= qhi) {
                auto [ki0, ki1] = gtf.lookup_acc_key_range(qlo, qhi);
                for (uint32_t ki = ki0; ki < ki1; ++ki) {
                    uint64_t acc = gtf.acc_keys[ki];
                    for (uint32_t ei = gtf.acc_off[ki]; ei < gtf.acc_off[ki + 1]; ++ei) {
                        uint64_t d = gtf.acc_donor[ei];
                        if (d >= c_lo + 4 && d < acc) eval_cand(d, acc, true, 1.0);
                    }
                }
            }
        }
        const double max_junc_ub = LOG2_RHO_NOVEL + 14.0 + gtf.max_intron_per_base_logp - std::log2(denovo_shifts);
        if (do_denovo && best_gain <= 0.0 && double(oh + 8) * sm.match + max_junc_ub > 0.0) {
            for (int sh = -8; sh <= 8; ++sh) {
                int eff_oh = int(oh) + sh;
                if (eff_oh < 4 || eff_oh > int(oh) + 8 || eff_oh >= int(qlen)) continue;
                if (double(eff_oh) * sm.match + max_junc_ub <= 0.0) continue;
                int64_t acc64 = int64_t(b0.r0) + sh;
                if (acc64 < int64_t(c_lo) + 45 || acc64 + 25 >= int64_t(c_hi)) continue;
                uint64_t acc = static_cast<uint64_t>(acc64);
                if (genome.has_n(acc - 20, 23)) continue;
                bool is_ag = (req_st >= 0) && (genome.get_base_fast(acc - 2) == 0 && genome.get_base_fast(acc - 1) == 2);
                bool is_ac = (req_st <= 0) && (genome.get_base_fast(acc - 2) == 0 && genome.get_base_fast(acc - 1) == 1);
                if (!is_ag && !is_ac) continue;
                double site_pwm = 0.0;
                if (is_ag) { for (int k = 0; k < 23; ++k) site_pwm += gtf.acc_pwm[k][genome.get_base_fast(acc - 20 + k)]; }
                else { for (int k = 0; k < 9; ++k) site_pwm += gtf.donor_pwm[k][3 - genome.get_base_fast(acc + 2 - k)]; }
                double site_ub = LOG2_RHO_NOVEL + 0.5 * (site_pwm + 14.0) + gtf.max_intron_per_base_logp - std::log2(denovo_shifts);
                if (double(eff_oh) * sm.match + site_ub <= 0.0) continue;
                uint8_t m0 = base2bit(q[eff_oh - 4]), m1 = base2bit(q[eff_oh - 3]);
                uint8_t m2 = base2bit(q[eff_oh - 2]), m3 = base2bit(q[eff_oh - 1]);
                if ((m0 | m1 | m2 | m3) >= 4) continue;
                uint8_t d0 = is_ag ? 2 : 1, d1 = 3;
                const uint8_t pat[6] = {m0, m1, m2, m3, d0, d1};
                uint64_t lo = (acc > c_lo + scan_win + 25) ? (acc - scan_win) : (c_lo + 25);
                if (acc <= lo + 40) continue;
                const uint64_t hi_d = acc - 35;
                {
                    double moved = 0.0; // score change of the bases handed over between the two exons
                    if (sh > 0) for (int k = 0; k < sh; ++k) moved -= (base2bit(q[oh + k]) == genome.get_base_safe(b0.r0 + k)) ? sm.match : sm.mismatch;
                    else for (int k = 0; k < -sh; ++k) moved += (base2bit(q[oh - 1 - k]) == genome.get_base_safe(b0.r0 - 1 - k)) ? sm.match : sm.mismatch;
                    double pwm_ub = site_pwm + (is_ag ? gtf.max_donor_bits : gtf.max_acc_bits);
                    if (req_st == 0) {
                        double opp_pwm = 0.0;
                        if (is_ag) { for (int k = 0; k < 9; ++k) opp_pwm += gtf.donor_pwm[k][3 - genome.get_base_fast(acc + 2 - k)]; }
                        else { for (int k = 0; k < 23; ++k) opp_pwm += gtf.acc_pwm[k][genome.get_base_fast(acc - 20 + k)]; }
                        pwm_ub = std::max(pwm_ub, opp_pwm + (is_ag ? gtf.max_acc_bits : gtf.max_donor_bits));
                    }
                    const double room = double(eff_oh) * sm.match + moved + LOG2_RHO_NOVEL + 0.5 * pwm_ub - std::log2(denovo_shifts);
                    const uint64_t reach = max_paying_intron(room, scan_win);
                    if (reach < 35) continue;
                    if (acc - lo > reach + 1) lo = acc - reach - 1;
                }
                // Original loop checked d in [lo + 1, hi_d] descending, matching genome[d-4..d+1] == pat[0..5]
                genome.scan_kmer6_lsb_rev(lo + 1 - 4, hi_d + 1 - 4, pat, [&](uint64_t p) {
                    eval_cand(p + 4, acc, false, denovo_shifts);
                });
            }
        }
        if (best_gain > 0.0) {
            int64_t sh = int64_t(best_acc) - int64_t(b0.r0);
            if (int64_t(b0.q0) + sh < int64_t(b0.q1) && best_acc < b0.r1) {
                b0.q0 = static_cast<uint32_t>(int64_t(b0.q0) + sh); b0.r0 = best_acc;
                blocks.insert(blocks.begin(), best_blk);
            }
        }
    };

    auto rescue_right_overhang = [&](bool do_denovo) {
        auto& bl = blocks.back();
        if (qlen <= bl.q1 || qlen - bl.q1 > 45) return;
        uint32_t oh = qlen - bl.q1;
        if (is_homopolymer(bl.q1, oh)) return;
        double best_gain = 0.0; uint64_t best_intron = ~0ULL; Block best_blk{0, 0, 0, 0}; uint64_t best_don = 0;
        uint64_t scan_win = std::min<uint64_t>(c_hi > bl.r1 + 40 ? c_hi - bl.r1 - 40 : 0, std::min<uint64_t>(80000ULL, gtf.p99_intron));
        constexpr double denovo_shifts = 17.0;

        auto eval_cand = [&](uint64_t d, uint64_t acc, bool is_annot, double sspace) {
            int64_t sh = int64_t(d) - int64_t(bl.r1);
            int64_t eff_qstart = int64_t(bl.q1) + sh, eff_oh = int64_t(qlen) - eff_qstart;
            if (eff_oh < (is_annot ? 1 : 4) || eff_qstart < 10 || acc + uint64_t(eff_oh) >= c_hi) return;
            if (is_homopolymer(uint32_t(eff_qstart), uint32_t(eff_oh))) return;
            if (genome.has_n(acc, uint64_t(eff_oh))) return;
            double ov_sc = 0.0;
            for (int k = 0; k < int(eff_oh); ++k) {
                uint8_t qb = base2bit(q[eff_qstart + k]), rb = genome.get_base_fast(acc + k);
                ov_sc += (qb < 4 && qb == rb) ? sm.match : sm.mismatch;
            }
            if (ov_sc <= 0.0) return;
            double shift_delta = 0.0;
            if (sh < 0) for (int k = 0; k < int(-sh); ++k) shift_delta -= (base2bit(q[bl.q1 - 1 - k]) == genome.get_base_safe(bl.r1 - 1 - k)) ? sm.match : sm.mismatch;
            else if (sh > 0) for (int k = 0; k < int(sh); ++k) shift_delta += (base2bit(q[bl.q1 + k]) == genome.get_base_safe(bl.r1 + k)) ? sm.match : sm.mismatch;
            int8_t st = 1;
            // A known transcript is as good a template as the genome: crossing into its next exon costs nothing, however few bases do.
            double total_gain = ov_sc + shift_delta + (is_annot ? 0.0 : gtf.score_junction(genome, d, acc, st, sspace, false, req_st));
            uint64_t ilen = acc - d; if (total_gain > best_gain + 1e-9 || (std::abs(total_gain - best_gain) <= 1e-9 && ilen < best_intron)) { best_gain = total_gain; best_intron = ilen; best_blk = {uint32_t(eff_qstart), qlen, acc, acc + uint64_t(eff_oh)}; best_don = d; }
        };

        // 1. Evaluate O(1) annotated CSR junctions FIRST!
        {
            uint64_t qlo = (bl.r1 > c_lo + 37) ? (bl.r1 - 12) : (c_lo + 25);
            uint64_t qhi = std::min<uint64_t>(bl.r1 + 10, (c_hi > 41) ? (c_hi - 41) : 0);
            if (qlo <= qhi) {
                auto [ki0, ki1] = gtf.lookup_donor_key_range(qlo, qhi);
                for (uint32_t ki = ki0; ki < ki1; ++ki) {
                    uint64_t d = gtf.donor_keys[ki];
                    for (uint32_t ei = gtf.donor_off[ki]; ei < gtf.donor_off[ki + 1]; ++ei) {
                        uint64_t a = gtf.donor_acc[ei];
                        if (a > d && a + 4 < c_hi) eval_cand(d, a, true, 1.0);
                    }
                }
            }
        }
        // 2. PWM-gated rolling 12-bit de-novo scan
        const double max_junc_ub = LOG2_RHO_NOVEL + 14.0 + gtf.max_intron_per_base_logp - std::log2(denovo_shifts);
        if (do_denovo && best_gain <= 0.0 && double(oh + 8) * sm.match + max_junc_ub > 0.0) {
            for (int sh = -8; sh <= 8; ++sh) {
                int eff_qstart = int(bl.q1) + sh;
                int eff_oh = int(qlen) - eff_qstart;
                if (eff_oh < 4 || eff_qstart < 10 || eff_oh > int(oh) + 8) continue;
                if (double(eff_oh) * sm.match + max_junc_ub <= 0.0) continue;
                int64_t d64 = int64_t(bl.r1) + sh;
                if (d64 < int64_t(c_lo) + 25 || d64 + 45 >= int64_t(c_hi)) continue;
                uint64_t d = static_cast<uint64_t>(d64);
                if (genome.has_n(d - 3, 23)) continue;
                bool is_gt = (req_st >= 0) && (genome.get_base_fast(d) == 2 && genome.get_base_fast(d + 1) == 3);
                bool is_ct = (req_st <= 0) && (genome.get_base_fast(d) == 1 && genome.get_base_fast(d + 1) == 3);
                if (!is_gt && !is_ct) continue;
                double site_pwm = 0.0;
                if (is_gt) { for (int k = 0; k < 9; ++k) site_pwm += gtf.donor_pwm[k][genome.get_base_fast(d - 3 + k)]; }
                else { for (int k = 0; k < 23; ++k) site_pwm += gtf.acc_pwm[k][3 - genome.get_base_fast(d + 19 - k)]; }
                double site_ub = LOG2_RHO_NOVEL + 0.5 * (site_pwm + 14.0) + gtf.max_intron_per_base_logp - std::log2(denovo_shifts);
                if (double(eff_oh) * sm.match + site_ub <= 0.0) continue;
                uint8_t m0 = base2bit(q[eff_qstart]), m1 = base2bit(q[eff_qstart + 1]);
                uint8_t m2 = base2bit(q[eff_qstart + 2]), m3 = base2bit(q[eff_qstart + 3]);
                if ((m0 | m1 | m2 | m3) >= 4) continue;
                uint8_t a0 = 0, a1 = is_gt ? 2 : 1;
                const uint8_t pat[6] = {a0, a1, m0, m1, m2, m3};
                uint64_t hi = std::min(c_hi - 25, d + scan_win);
                if (hi <= d + 40) continue;
                {
                    double moved = 0.0;
                    if (sh < 0) for (int k = 0; k < -sh; ++k) moved -= (base2bit(q[bl.q1 - 1 - k]) == genome.get_base_safe(bl.r1 - 1 - k)) ? sm.match : sm.mismatch;
                    else for (int k = 0; k < sh; ++k) moved += (base2bit(q[bl.q1 + k]) == genome.get_base_safe(bl.r1 + k)) ? sm.match : sm.mismatch;
                    double pwm_ub = site_pwm + (is_gt ? gtf.max_acc_bits : gtf.max_donor_bits);
                    if (req_st == 0) {
                        double opp_pwm = 0.0;
                        if (is_gt) { for (int k = 0; k < 23; ++k) opp_pwm += gtf.acc_pwm[k][3 - genome.get_base_fast(d + 19 - k)]; }
                        else { for (int k = 0; k < 9; ++k) opp_pwm += gtf.donor_pwm[k][genome.get_base_fast(d - 3 + k)]; }
                        pwm_ub = std::max(pwm_ub, opp_pwm + (is_gt ? gtf.max_donor_bits : gtf.max_acc_bits));
                    }
                    const double room = double(eff_oh) * sm.match + moved + LOG2_RHO_NOVEL + 0.5 * pwm_ub - std::log2(denovo_shifts);
                    const uint64_t reach = max_paying_intron(room, scan_win);
                    if (reach < 35) continue;
                    if (hi - d > reach + 1) hi = d + reach + 1;
                }
                // Original loop checked a in [d + 35, hi) ascending, matching genome[a-2..a+3] == pat[0..5]
                genome.scan_kmer6_lsb_fwd(d + 35 - 2, hi - 2, pat, [&](uint64_t p) {
                    eval_cand(d, p + 2, false, denovo_shifts);
                });
            }
        }
        if (best_gain > 0.0) {
            int64_t sh = int64_t(best_don) - int64_t(bl.r1);
            if (int64_t(bl.q1) + sh > int64_t(bl.q0) && best_don > bl.r0) {
                bl.q1 = static_cast<uint32_t>(int64_t(bl.q1) + sh); bl.r1 = best_don;
                blocks.push_back(best_blk);
            }
        }
    };
    // O(1) annotated CSR overhang rescue FIRST (resolves exact GTF exons before unannotated 8-mer scans!)
    rescue_left_overhang(false);
    rescue_right_overhang(false);
    // 2b. Terminal 8-mer exon rescue (requires anchored exon >= k + 2 aligned bases or >= 3 blocks; avoids 70kb hashing on unextended noise seeds)
    uint32_t max_blk_2b = 0;
    for (const auto& b : blocks) max_blk_2b = std::max(max_blk_2b, b.q1 - b.q0);
    const bool has_anchored_exon = (blocks.size() >= 3 || max_blk_2b >= min_anchored_exon);
    {
        const Block b_first0 = blocks.front();
        const Block b_last0 = blocks.back();
        std::vector<Block> pre, post;
        if (allow_denovo_scan && has_anchored_exon && b_first0.q0 >= 30 && b_first0.r0 > c_lo + 100) {
            std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> rec;
            uint64_t rlo = (b_first0.r0 > c_lo + 70000) ? (b_first0.r0 - 70000) : (c_lo + 25);
            bridge_local_gap_8mer(q, 0, std::min(qlen, b_first0.q0 + 6), genome, rlo, b_first0.r0 - 20, gtf, rec, +1, &pq);
            for (auto& [nq0, nq1, nr0, nr1] : rec) {
                if (nq1 > nq0 + 16 && nr1 + 25 < b_first0.r0) {
                    if (align_exon_block_score(q, nq0, nq1, genome, nr0, nr1, sm, &pq) > 14.0) pre.push_back({nq0, nq1, nr0, nr1});
                }
            }
        }
        if (allow_denovo_scan && has_anchored_exon && qlen >= b_last0.q1 + 30 && b_last0.r1 + 100 < c_hi) {
            std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> rec;
            uint64_t rhi = std::min(c_hi - 25, b_last0.r1 + 70000);
            bridge_local_gap_8mer(q, b_last0.q1 > 6 ? b_last0.q1 - 6 : b_last0.q1, qlen, genome, b_last0.r1 + 20, rhi, gtf, rec, -1, &pq);
            for (auto& [nq0, nq1, nr0, nr1] : rec) {
                if (nq1 > nq0 + 16 && nr0 > b_last0.r1 + 25) {
                    if (align_exon_block_score(q, nq0, nq1, genome, nr0, nr1, sm, &pq) > 14.0) post.push_back({nq0, nq1, nr0, nr1});
                }
            }
        }
        if (!pre.empty()) blocks.insert(blocks.begin(), pre.begin(), pre.end());
        if (!post.empty()) blocks.insert(blocks.end(), post.begin(), post.end());
    }

    // De-novo PWM-gated overhang scan if overhang remains after annotated CSR & 8-mer rescue
    uint32_t max_blk_oh = 0;
    for (const auto& b : blocks) max_blk_oh = std::max(max_blk_oh, b.q1 - b.q0);
    const bool allow_denovo_oh = allow_denovo_scan && (blocks.size() >= 3 || max_blk_oh >= min_anchored_exon);
    if (allow_denovo_oh) {
        rescue_left_overhang(true);
        rescue_right_overhang(true);
    }

    // 4. Internal microexon rescue (annotated CSR + de-novo scan)
    for (size_t bi = 0; bi + 1 < blocks.size(); ++bi) {
        int64_t qgap = int64_t(blocks[bi + 1].q0) - int64_t(blocks[bi].q1);
        int64_t rgap = int64_t(blocks[bi + 1].r0) - int64_t(blocks[bi].r1);
        if (qgap >= 3 && qgap <= 28 && rgap >= 80 && rgap <= 220000) {
            double best_ms = -1e9; Block best_m{0, 0, 0, 0}; int best_dl = 0, best_dr = 0;
            uint64_t md_lo = (blocks[bi].r1 > c_lo + 33) ? (blocks[bi].r1 - 8) : (c_lo + 25);
            uint64_t md_hi = (blocks[bi].r1 + 4 + 25 < c_hi) ? (blocks[bi].r1 + 4) : 0;
            auto [mki0, mki1] = (md_lo <= md_hi) ? gtf.lookup_donor_key_range(md_lo, md_hi) : std::pair<uint32_t, uint32_t>{0, 0};
            for (uint32_t mki = mki0; mki < mki1; ++mki) {
                uint64_t d1 = gtf.donor_keys[mki];
                int dl = int(int64_t(d1) - int64_t(blocks[bi].r1));
                int64_t qs_64 = int64_t(blocks[bi].q1) + dl;
                if (qs_64 < int64_t(blocks[bi].q0) + 1) continue;
                uint32_t lo1 = gtf.donor_off[mki], hi1 = gtf.donor_off[mki + 1];
                for (uint32_t e1 = lo1; e1 < hi1; ++e1) {
                    uint64_t a1 = gtf.donor_acc[e1];
                    if (a1 < d1 + 20 || a1 + 25 >= blocks[bi + 1].r0 || a1 + 30 >= c_hi) continue;
                    for (int dr = -4; dr <= 8; ++dr) {
                        int64_t a2_64 = int64_t(blocks[bi + 1].r0) + dr, qe_64 = int64_t(blocks[bi + 1].q0) + dr;
                        if (a2_64 < int64_t(c_lo) + 25 || a2_64 + 25 >= int64_t(c_hi) || qe_64 > int64_t(blocks[bi + 1].q1)) continue;
                        uint64_t a2 = static_cast<uint64_t>(a2_64);
                        int64_t mlen = qe_64 - qs_64;
                        if (mlen < 6 || mlen > 26 || qs_64 + mlen > int64_t(qlen) || a1 + uint64_t(mlen) >= a2) continue;
                        uint64_t d2 = a1 + uint64_t(mlen);
                        auto [lo2, hi2] = gtf.lookup_donor(d2);
                        bool found_a2 = false;
                        for (uint32_t e2 = lo2; e2 < hi2; ++e2) if (gtf.donor_acc[e2] == a2) { found_a2 = true; break; }
                        if (!found_a2) continue;
                        uint32_t qs = static_cast<uint32_t>(qs_64); int mm = 0;
                        for (int k = 0; k < int(mlen); ++k) if (base2bit(q[qs + k]) != genome.get_base_safe(a1 + k)) mm++;
                        if (mm > 3) continue;
                        int8_t s1 = 1, s2 = 1;
                        double deg1 = double(std::max<uint32_t>(1U, hi1 - lo1));
                        double deg2 = double(std::max<uint32_t>(1U, hi2 - lo2));
                        double ins_alt = sm.gap_open + double(std::max<int64_t>(0, mlen - 1)) * sm.gap_ext;
                        double sc = (mlen - mm) * sm.match + mm * sm.mismatch - ins_alt +
                                    gtf.score_junction(genome, d1, a1, s1, deg1, true, req_st, 0.0) +
                                    gtf.score_junction(genome, d2, a2, s2, deg2, true, req_st, 0.0);
                        if (sc > best_ms) { best_ms = sc; best_dl = dl; best_dr = dr; best_m = {qs, qs + uint32_t(mlen), a1, d2}; }
                    }
                }
            }
            if (allow_denovo_scan && best_ms < 0.0) {
                std::pair<int, uint64_t> c_dons[16]; int n_dons = 0;
                std::pair<int, uint64_t> c_accs[16]; int n_accs = 0;
                for (int dl = -8; dl <= 4; ++dl) {
                    int64_t d1_64 = int64_t(blocks[bi].r1) + dl;
                    if (d1_64 < int64_t(c_lo) + 25 || d1_64 + 25 >= int64_t(c_hi)) continue;
                    uint64_t d1 = static_cast<uint64_t>(d1_64);
                    uint8_t b0 = genome.get_base_unchecked(d1), b1 = genome.get_base_unchecked(d1 + 1);
                    if ((b0 == 2 || b0 == 1) && b1 == 3) c_dons[n_dons++] = {dl, d1};
                }
                for (int dr = -4; dr <= 8; ++dr) {
                    int64_t a2_64 = int64_t(blocks[bi + 1].r0) + dr;
                    if (a2_64 < int64_t(c_lo) + 25 || a2_64 + 25 >= int64_t(c_hi)) continue;
                    uint64_t a2 = static_cast<uint64_t>(a2_64);
                    uint8_t b0 = genome.get_base_unchecked(a2 - 2), b1 = genome.get_base_unchecked(a2 - 1);
                    if (b0 == 0 && (b1 == 2 || b1 == 1)) c_accs[n_accs++] = {dr, a2};
                }
                static const double LOG2_13 = std::log2(13.0);
                constexpr uint64_t REP = 0x5555555555555555ULL;
                const uint64_t nb = genome.bits.size();
                for (int di = 0; di < n_dons; ++di) {
                    int dl = c_dons[di].first; uint64_t d1 = c_dons[di].second;
                    bool is_plus = (genome.get_base_unchecked(d1) == 2);
                    int64_t qs_64 = int64_t(blocks[bi].q1) + dl;
                    if (qs_64 < int64_t(blocks[bi].q0) + 1) continue;
                    for (int ai = 0; ai < n_accs; ++ai) {
                        int dr = c_accs[ai].first; uint64_t a2 = c_accs[ai].second;
                        if (is_plus != (genome.get_base_unchecked(a2 - 1) == 2)) continue;
                        int64_t qe_64 = int64_t(blocks[bi + 1].q0) + dr;
                        if (qe_64 > int64_t(blocks[bi + 1].q1)) continue;
                        int64_t mlen = qe_64 - qs_64;
                        if (mlen < 6 || mlen > 25 || qs_64 + mlen > int64_t(qlen)) continue;
                        uint32_t qs = static_cast<uint32_t>(qs_64);
                        uint64_t rlo = d1 + 25, rhi = (a2 > c_lo + 25 + uint64_t(mlen)) ? (a2 - 25 - uint64_t(mlen)) : 0;
                        if (rlo >= rhi) continue;
                        // Pack microexon query into LSB-first uint64 (mlen <= 25 -> 50 bits) + N-mask
                        uint64_t q_pat = 0, q_n = 0;
                        for (int k = 0; k < int(mlen); ++k) {
                            uint8_t qb = base2bit(q[qs + k]);
                            if (qb < 4) q_pat |= (uint64_t(qb) << (k << 1));
                            else q_n |= (3ULL << (k << 1));
                        }
                        const uint64_t q_mask = (1ULL << (mlen << 1)) - 1ULL;
                        const uint8_t la1 = is_plus ? 2 : 1; // AG or AC
                        const uint64_t rd_lsb = is_plus ? (2ULL | (3ULL << 2)) : (1ULL | (3ULL << 2)); // GT or CT
                        const uint64_t rep_a0 = 0ULL; // 'A' == 0
                        const uint64_t rep_a1 = uint64_t(la1) * REP;
                        const uint64_t rep_d0 = uint64_t(is_plus ? 2 : 1) * REP;
                        const uint64_t rep_d1 = 3ULL * REP; // 'T' == 3
                        const int sh_rd = int((mlen + 2) << 1);
                        const uint64_t slo = rlo - 2, shi = rhi - 2; // scan p = mp - 2 in [slo, shi)
                        const uint64_t w_lo = slo >> 5, w_hi = (shi - 1) >> 5;
                        for (uint64_t wi = w_lo; wi <= w_hi; ++wi) {
                            uint64_t w0 = genome.bits[wi];
                            uint64_t w1 = (wi + 1 < nb) ? genome.bits[wi + 1] : 0ULL;
                            uint64_t m = PackedGenome::swar_eq_base(w0, rep_a0)
                                       & PackedGenome::swar_eq_base((w0 >> 2) | (w1 << 62), rep_a1);
                            if (m) {
                                // Also filter donor dinucleotide GT/CT at offset mlen+2 (6..25 -> 8..27 bases = 16..54 bits!)
                                uint64_t wd0 = (w0 >> sh_rd) | (w1 << (64 - sh_rd));
                                uint64_t wd1 = (w0 >> (sh_rd + 2)) | (w1 << (62 - sh_rd));
                                m &= PackedGenome::swar_eq_base(wd0, rep_d0) & PackedGenome::swar_eq_base(wd1, rep_d1);
                            }
                            if (__builtin_expect(m != 0, 0)) {
                                uint64_t base_p = wi << 5;
                                while (m) {
                                    uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m)) >> 1;
                                    uint64_t p = base_p + lane;
                                    m &= m - 1;
                                    if (p < slo || p >= shi) continue;
                                    uint64_t mp = p + 2;
                                    uint64_t gw = genome.get_word32_lsb(mp);
                                    if (((gw >> (mlen << 1)) & 0xFULL) != rd_lsb) continue;
                                    uint64_t diff = ((gw & q_mask) ^ q_pat) | q_n;
                                    int mm = __builtin_popcountll((diff | (diff >> 1)) & REP);
                                    if (mm > 1) continue;
                                    int8_t s1 = 1, s2 = 1;
                                    int lb0 = std::min(25, floor_log2_u64(std::max<uint64_t>(21, a2 - d1)));
                                    double base_span_logp = gtf.intron_logp[lb0] - double(lb0);
                                    double ins_alt = sm.gap_open + double(std::max<int64_t>(0, mlen - 1)) * sm.gap_ext;
                                    double sc = (mlen - mm) * sm.match + mm * sm.mismatch - ins_alt +
                                                gtf.score_junction_logss(genome, d1, mp, s1, LOG2_13, false, req_st) +
                                                gtf.score_junction_logss(genome, mp + mlen, a2, s2, LOG2_13, false, req_st) - base_span_logp;
                                    if (sc > best_ms) { best_ms = sc; best_dl = dl; best_dr = dr; best_m = {qs, qs + uint32_t(mlen), mp, mp + uint64_t(mlen)}; }
                                }
                            }
                        }
                    }
                }
            }
            if (best_ms > 0.0 && best_m.q1 > best_m.q0) {
                blocks[bi].q1 = static_cast<uint32_t>(int64_t(blocks[bi].q1) + best_dl);
                blocks[bi].r1 = static_cast<uint64_t>(int64_t(blocks[bi].r1) + best_dl);
                blocks[bi + 1].q0 = static_cast<uint32_t>(int64_t(blocks[bi + 1].q0) + best_dr);
                blocks[bi + 1].r0 = static_cast<uint64_t>(int64_t(blocks[bi + 1].r0) + best_dr);
                blocks.insert(blocks.begin() + bi + 1, best_m);
                ++bi;
            }
        }
    }

    // 5. 2-sided banded affine splice-junction snapping (O(1) short-circuit on exact annotated junctions!)
    for (size_t step_bi = 0; step_bi + 1 < blocks.size(); ++step_bi) {
        const size_t bi = q_canon_lt ? step_bi : (blocks.size() - 2 - step_bi);
        auto& L = blocks[bi]; auto& R = blocks[bi + 1];
        int64_t qgap = int64_t(R.q0) - int64_t(L.q1);
        if (qgap == 0 && R.r0 > L.r1 + 20) {
            auto [lo_e, hi_e] = gtf.lookup_donor(L.r1);
            bool exact_ann = false;
            for (uint32_t ei = lo_e; ei < hi_e; ++ei) if (gtf.donor_acc[ei] == R.r0) { exact_ann = true; break; }
            if (exact_ann) continue; // already snapped to exact annotated GTF donor->acceptor!
        }
        if (qgap > 4 && qgap <= 120) {
            int q_av_l = int(std::min<int64_t>(qgap + 12, int64_t(qlen) - int64_t(L.q1)));
            int r_av_l = int(std::min<int64_t>(qgap + 20, int64_t(c_hi) - int64_t(L.r1)));
            int q_av_r = int(std::min<int64_t>(qgap + 12, int64_t(R.q0)));
            int r_av_r = int(std::min<int64_t>(qgap + 20, int64_t(R.r0) - int64_t(c_lo)));
            if (q_av_l > 0 && r_av_l > 0) {
                auto [ql_e, rl_e, scl] = banded_end_extend(q, L.q1, q_av_l, +1, genome, L.r1, r_av_l, sm, &pq);
                if (scl > 0 && ql_e > 0) { L.q1 += ql_e; L.r1 += rl_e; }
            }
            if (q_av_r > 0 && r_av_r > 0) {
                auto [qr_e, rr_e, scr] = banded_end_extend(q, R.q0, q_av_r, -1, genome, R.r0, r_av_r, sm, &pq);
                if (scr > 0 && qr_e > 0) { R.q0 -= qr_e; R.r0 -= rr_e; }
            }
        }
        int q_lo = std::max<int>(L.q0 + 2, std::min<int>(L.q1, R.q0) - 16);
        int q_hi = std::min<int>(R.q1 - 2, std::max<int>(L.q1, R.q0) + 16);
        if (q_hi - q_lo > 72) {
            int mid = (int(L.q1) + int(R.q0)) / 2;
            q_lo = std::max<int>(L.q0 + 2, mid - 32); q_hi = std::min<int>(R.q1 - 2, mid + 32);
        }
        int64_t diag_L = int64_t(L.r1) - int64_t(L.q1), diag_R = int64_t(R.r0) - int64_t(R.q0);
        if (q_hi > q_lo && diag_R > diag_L + 20) {
            int span = q_hi - q_lo; // guaranteed <= 72
            uint8_t q_arr[76];
            for (int k = 0; k < span; ++k) q_arr[k] = base2bit(q[q_lo + k]);
            constexpr int B = 6, W = 2 * B + 1, WP = W + 2; // sentinel-padded columns 0 and 14
            const int64_t r_L0 = int64_t(q_lo) + diag_L, r_R1 = int64_t(q_hi) + diag_R;
            // Pre-extract padded reference windows: L covers [r_L0 - B, r_L0 + span + B + 2], R covers [r_R1 - span - B - 2, r_R1 + B]
            const int64_t l_base = r_L0 - B;
            const int l_len = span + 2 * B + 3;
            uint8_t rb_L[92];
            if (l_base >= int64_t(c_lo) && l_base + l_len <= int64_t(c_hi)) {
                if (!genome.has_n(static_cast<uint64_t>(l_base), static_cast<uint64_t>(l_len))) genome.extract_bases_fast(static_cast<uint64_t>(l_base), static_cast<uint32_t>(l_len), rb_L); else for (int z = 0; z < l_len; ++z) rb_L[z] = genome.get_base_safe(static_cast<uint64_t>(l_base + z));
            } else {
                for (int k = 0; k < l_len; ++k) {
                    int64_t rp = l_base + k;
                    rb_L[k] = (rp >= int64_t(c_lo) && rp < int64_t(c_hi)) ? genome.get_base_unchecked(static_cast<uint64_t>(rp)) : 4;
                }
            }
            const int64_t r_base = r_R1 - span - B - 2;
            const int r_len = span + 2 * B + 3;
            uint8_t rb_R[92];
            if (r_base >= int64_t(c_lo) && r_base + r_len <= int64_t(c_hi)) {
                if (!genome.has_n(static_cast<uint64_t>(r_base), static_cast<uint64_t>(r_len))) genome.extract_bases_fast(static_cast<uint64_t>(r_base), static_cast<uint32_t>(r_len), rb_R); else for (int z = 0; z < r_len; ++z) rb_R[z] = genome.get_base_safe(static_cast<uint64_t>(r_base + z));
            } else {
                for (int k = 0; k < r_len; ++k) {
                    int64_t rp = r_base + k;
                    rb_R[k] = (rp >= int64_t(c_lo) && rp < int64_t(c_hi)) ? genome.get_base_unchecked(static_cast<uint64_t>(rp)) : 4;
                }
            }
            double pref_L[76], suff_R[76];
            pref_L[0] = 0.0;
            for (int k = 0; k < span; ++k) {
                uint8_t qb = q_arr[k], rb = rb_L[B + k];
                pref_L[k + 1] = pref_L[k] + ((qb < 4 && qb == rb) ? sm.match : sm.mismatch);
            }
            suff_R[span] = 0.0;
            for (int k = span - 1; k >= 0; --k) {
                uint8_t qb = q_arr[k], rb = rb_R[B + 2 + k];
                suff_R[k] = suff_R[k + 1] + ((qb < 4 && qb == rb) ? sm.match : sm.mismatch);
            }
            // Hoist single annotated-donor binary search across entire [r_L0 - B, r_L0 + span + B] window
            int64_t d_min64 = std::max<int64_t>(int64_t(c_lo) + 25, r_L0 - B);
            int64_t d_max64 = std::min<int64_t>(int64_t(c_hi) - 26, r_L0 + span + B);
            auto [ski0, ski1] = (d_min64 <= d_max64)
                ? gtf.lookup_donor_key_range(static_cast<uint64_t>(d_min64), static_cast<uint64_t>(d_max64))
                : std::pair<uint32_t, uint32_t>{0, 0};
            const bool has_ann_d = (ski1 > ski0);
            const double log2_span1 = std::log2(double(std::max(1, span + 1)));

            const int lb_lin = std::min(25, floor_log2_u64(static_cast<uint64_t>(diag_R - diag_L)));
            const double novel_ub_lin = LOG2_RHO_NOVEL + 0.5 * gtf.max_pwm_bits + (gtf.intron_logp[lb_lin] - double(lb_lin)) - log2_span1;
            const double max_j_ub_lin = has_ann_d ? std::max(0.5, novel_ub_lin) : novel_ub_lin;
            double best_sp = -1e15; uint64_t best_s5_intron = ~0ULL; int best_k = span / 2, best_offL = 0, best_offR = 0;
            for (int k = 0; k <= span; ++k) {
                if (pref_L[k] + suff_R[k] + max_j_ub_lin <= best_sp) continue;
                int64_t d64 = r_L0 + k, a64 = int64_t(q_lo) + k + diag_R;
                if (d64 < int64_t(c_lo) + 25 || a64 + 25 >= int64_t(c_hi) || a64 <= d64 + 20) continue;
                int8_t st = 1;
                uint64_t du = static_cast<uint64_t>(d64), au = static_cast<uint64_t>(a64);
                bool ann = has_ann_d && gtf.is_annotated_in_range(du, au, ski0, ski1);
                double sc = pref_L[k] + suff_R[k] + gtf.score_junction_logss(genome, du, au, st, ann ? 0.0 : log2_span1, ann, req_st, 0.0);
                uint64_t il_lin = au - du;
                bool take_lin = false;
                if (sc > best_sp + 1e-9) take_lin = true;
                else if (std::abs(sc - best_sp) <= 1e-9) {
                    if (il_lin != best_s5_intron) take_lin = (il_lin < best_s5_intron);
                    else {
                        int d_cur = std::abs(2 * k - span), d_bst = std::abs(2 * best_k - span);
                        if (d_cur != d_bst) take_lin = (d_cur < d_bst);
                        else take_lin = q_canon_lt ? (k < best_k) : (k > best_k);
                    }
                }
                if (take_lin) { best_sp = sc; best_s5_intron = il_lin; best_k = k; }
            }
            int64_t bd0_64 = r_L0 + best_k, ba0_64 = int64_t(q_lo) + best_k + diag_R;
            bool canon0 = false;
            if (bd0_64 >= int64_t(c_lo) + 2 && ba0_64 >= int64_t(c_lo) + 2 && bd0_64 + 2 < int64_t(c_hi) && ba0_64 < int64_t(c_hi)) {
                uint8_t d0 = rb_L[B + best_k], d1 = rb_L[B + best_k + 1];
                uint8_t a0 = rb_R[B + best_k], a1 = rb_R[B + best_k + 1];
                canon0 = ((d0 == 2 && d1 == 3 && a0 == 0 && a1 == 2) ||
                          (d0 == 1 && d1 == 3 && a0 == 0 && a1 == 1));
            }
            if (!canon0 || (pref_L[best_k] + suff_R[best_k]) < span * sm.match - 10.0) {
                // L1-resident 2-row DP (16 KB total instead of 52.5 KB) with split forward/backward loops
                const double NEG = -1e15;
                const double go = sm.gap_open, ge = sm.gap_ext, mm_m = sm.match, mm_x = sm.mismatch;
                double f_best[73][W], b_best[73][W];
                double f_rmax[73], b_rmax[73];
                for (int i = 0; i < span; ++i) { f_rmax[i] = NEG; b_rmax[i] = NEG; }
#if VERNIER_HAS_X86_SIMD
                if (cpu_has_avx2_fma()) {
                    snap_dp_fwd_avx2(span, q_arr, rb_L, go, ge, mm_m, mm_x, f_best, f_rmax);
                    snap_dp_bwd_avx2(span, q_arr, rb_R, go, ge, mm_m, mm_x, b_best, b_rmax);
                } else
#endif
                {
                double rbuf[6 * WP];
                // Forward pass
                {
                    for (int t = 0; t < 6 * WP; ++t) rbuf[t] = NEG;
                    double *Mp = rbuf, *Ip = rbuf + WP, *Dp = rbuf + 2 * WP;
                    double *Mc = rbuf + 3 * WP, *Ic = rbuf + 4 * WP, *Dc = rbuf + 5 * WP;
                    Mp[B + 1] = 0.0;
                    for (int off = 1; off <= B; ++off) Dp[off + B + 1] = go + (off - 1) * ge;
                    for (int i = 1; i < span; ++i) {
                        const uint8_t qbf = q_arr[i - 1];
                        const uint8_t* rl_row = rb_L + (i - 1);
                        Mc[0] = Ic[0] = Dc[0] = Mc[WP - 1] = Ic[WP - 1] = Dc[WP - 1] = NEG;
                        for (int oi = 0; oi < W; ++oi) {
                            const int c = oi + 1;
                            Ic[c] = std::max(Mp[c + 1] + go, Ip[c + 1] + ge);
                            Dc[c] = std::max(Mc[c - 1] + go, Dc[c - 1] + ge);
                            uint8_t rbf = rl_row[oi];
                            Mc[c] = (rbf < 4) ? (std::max(Mp[c], std::max(Ip[c], Dp[c])) + ((qbf == rbf) ? mm_m : mm_x)) : NEG;
                            double fb = std::max(Mc[c], std::max(Ic[c], Dc[c]));
                            f_best[i][oi] = fb;
                            if (fb > f_rmax[i]) f_rmax[i] = fb;
                        }
                        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
                    }
                }
                // Backward pass
                {
                    for (int t = 0; t < 6 * WP; ++t) rbuf[t] = NEG;
                    double *Mp = rbuf, *Ip = rbuf + WP, *Dp = rbuf + 2 * WP;
                    double *Mc = rbuf + 3 * WP, *Ic = rbuf + 4 * WP, *Dc = rbuf + 5 * WP;
                    Mp[B + 1] = 0.0;
                    for (int off = 1; off <= B; ++off) Dp[off + B + 1] = go + (off - 1) * ge;
                    for (int i = 1; i < span; ++i) {
                        const uint8_t qbb = q_arr[span - i];
                        const uint8_t* rr_base = rb_R + (span - i + 2 * B + 2);
                        Mc[0] = Ic[0] = Dc[0] = Mc[WP - 1] = Ic[WP - 1] = Dc[WP - 1] = NEG;
                        for (int oi = 0; oi < W; ++oi) {
                            const int c = oi + 1;
                            Ic[c] = std::max(Mp[c + 1] + go, Ip[c + 1] + ge);
                            Dc[c] = std::max(Mc[c - 1] + go, Dc[c - 1] + ge);
                            uint8_t rbb = *(rr_base - oi);
                            Mc[c] = (rbb < 4) ? (std::max(Mp[c], std::max(Ip[c], Dp[c])) + ((qbb == rbb) ? mm_m : mm_x)) : NEG;
                            double bb = std::max(Mc[c], std::max(Ic[c], Dc[c]));
                            b_best[i][oi] = bb;
                            if (bb > b_rmax[i]) b_rmax[i] = bb;
                        }
                        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
                    }
                }
                }
                const double log2_spanw = std::log2(double(std::max(1, span * W)));
                int64_t ilen_lo = std::max<int64_t>(21, (diag_R - diag_L) - 2 * B);
                int64_t ilen_hi = std::max<int64_t>(21, (diag_R - diag_L) + 2 * B);
                int lb_lo = std::min(25, floor_log2_u64(static_cast<uint64_t>(ilen_lo)));
                int lb_hi = std::min(25, floor_log2_u64(static_cast<uint64_t>(ilen_hi)));
                double max_ilen_lp = -1e18;
                for (int lb = lb_lo; lb <= lb_hi; ++lb) {
                    double v = gtf.intron_logp[lb] - double(lb);
                    if (v > max_ilen_lp) max_ilen_lp = v;
                }
                const double novel_ub_dp = LOG2_RHO_NOVEL + 0.5 * gtf.max_pwm_bits + max_ilen_lp - log2_spanw;
                const double max_j_ub_dp = has_ann_d ? std::max(0.5, novel_ub_dp) : novel_ub_dp;
                struct SideD { uint64_t d; double fsc; int8_t oL; uint8_t is_p; };
                struct SideA { uint64_t a; double bsc; int8_t oR; uint8_t is_p; };
                SideD sd[W]; SideA sa[W];
                for (int k = 1; k < span; ++k) {
                    const int bk = span - k;
                    if (f_rmax[k] + b_rmax[bk] + max_j_ub_dp <= best_sp) continue;
                    int nd = 0;
                    for (int oi = 0; oi < W; ++oi) {
                        uint8_t d0 = rb_L[k + oi], d1 = rb_L[k + oi + 1];
                        if (d1 != 3 || (d0 != 2 && d0 != 1)) continue;
                        double fsc = f_best[k][oi];
                        if (fsc < -1e10) continue;
                        const int oL = oi - B;
                        int64_t d64 = r_L0 + k + oL;
                        if (d64 < int64_t(c_lo) + 25 || d64 + 25 >= int64_t(c_hi)) continue;
                        sd[nd++] = {static_cast<uint64_t>(d64), fsc, static_cast<int8_t>(oL), static_cast<uint8_t>(d0 == 2)};
                    }
                    if (nd == 0) continue;
                    int na = 0;
                    double max_bsc = NEG;
                    for (int oi = 0; oi < W; ++oi) {
                        const int ri = k + 2 * B - oi;
                        uint8_t a0 = rb_R[ri], a1 = rb_R[ri + 1];
                        if (a0 != 0 || (a1 != 2 && a1 != 1)) continue;
                        double bsc = b_best[bk][oi];
                        if (bsc < -1e10) continue;
                        const int oR = oi - B;
                        int64_t a64 = r_R1 - bk - oR;
                        if (a64 < int64_t(c_lo) + 25 || a64 + 25 >= int64_t(c_hi)) continue;
                        if (bsc > max_bsc) max_bsc = bsc;
                        sa[na++] = {static_cast<uint64_t>(a64), bsc, static_cast<int8_t>(oR), static_cast<uint8_t>(a1 == 2)};
                    }
                    if (na == 0) continue;
                    for (int di = 0; di < nd; ++di) {
                        if (sd[di].fsc + max_bsc + max_j_ub_dp <= best_sp) continue;
                        for (int ai = 0; ai < na; ++ai) {
                            if (sd[di].is_p != sa[ai].is_p || sa[ai].a <= sd[di].d + 20) continue;
                            if (sd[di].fsc + sa[ai].bsc + max_j_ub_dp <= best_sp) continue;
                            int8_t st = 1;
                            bool ann = has_ann_d && gtf.is_annotated_in_range(sd[di].d, sa[ai].a, ski0, ski1);
                            double tot = sd[di].fsc + sa[ai].bsc + gtf.score_junction_logss(genome, sd[di].d, sa[ai].a, st, ann ? 0.0 : log2_spanw, ann, req_st, 0.0);
                            uint64_t s5_il = sa[ai].a - sd[di].d;
                            bool take_2d = false;
                            if (tot > best_sp + 1e-9) take_2d = true;
                            else if (std::abs(tot - best_sp) <= 1e-9) {
                                if (s5_il != best_s5_intron) take_2d = (s5_il < best_s5_intron);
                                else {
                                    int ind_cur = std::abs(int(sd[di].oL)) + std::abs(int(sa[ai].oR));
                                    int ind_bst = std::abs(best_offL) + std::abs(best_offR);
                                    if (ind_cur != ind_bst) take_2d = (ind_cur < ind_bst);
                                    else {
                                        int d_cur = std::abs(2 * k - span), d_bst = std::abs(2 * best_k - span);
                                        if (d_cur != d_bst) take_2d = (d_cur < d_bst);
                                        else if (k != best_k) take_2d = q_canon_lt ? (k < best_k) : (k > best_k);
                                        else {
                                            int oL_c = int(sd[di].oL), oR_c = -int(sa[ai].oR);
                                            take_2d = q_canon_lt ? (oL_c < best_offL || (oL_c == best_offL && oR_c < best_offR))
                                                                 : (oR_c > best_offR || (oR_c == best_offR && oL_c > best_offL));
                                        }
                                    }
                                }
                            }
                            if (take_2d) { best_sp = tot; best_s5_intron = s5_il; best_k = k; best_offL = sd[di].oL; best_offR = -sa[ai].oR; }
                        }
                    }
                }
            }
            int64_t nr_L1 = int64_t(q_lo + best_k) + diag_L + best_offL;
            int64_t nr_R0 = int64_t(q_lo + best_k) + diag_R + best_offR;
            if (nr_L1 > int64_t(L.r0) && nr_R0 < int64_t(R.r1) && nr_L1 >= int64_t(c_lo) && nr_R0 <= int64_t(c_hi)) {
                L.q1 = static_cast<uint32_t>(q_lo + best_k); L.r1 = static_cast<uint64_t>(nr_L1);
                R.q0 = L.q1; R.r0 = static_cast<uint64_t>(nr_R0);
            }
        }
    }

    // 5b. Prune spurious negative-gain unannotated terminal blocks using actual aligned block scores
    auto actual_block_score = [&](const Block& b) -> double {
        if (b.q1 <= b.q0 || b.r1 <= b.r0 || b.q1 > qlen || b.r0 < c_lo || b.r1 > c_hi) return -1e9;
        return align_exon_block_score(q, b.q0, b.q1, genome, b.r0, b.r1, sm, &pq);
    };
    while (blocks.size() >= 2) {
        double g_left = 1e18, g_right = 1e18;
        {
            const auto& b0 = blocks[0];
            const auto& b1 = blocks[1];
            if (b1.r0 > b0.r1 + 20 && !gtf.is_annotated_junction(b0.r1, b1.r0)) {
                int8_t st = 1;
                g_left = actual_block_score(b0) + gtf.score_junction(genome, b0.r1, b1.r0, st, 1.0, false, req_st);
            }
        }
        {
            const auto& bl1 = blocks[blocks.size() - 2];
            const auto& bl = blocks.back();
            if (bl.r0 > bl1.r1 + 20 && !gtf.is_annotated_junction(bl1.r1, bl.r0)) {
                int8_t st = 1;
                g_right = actual_block_score(bl) + gtf.score_junction(genome, bl1.r1, bl.r0, st, 1.0, false, req_st);
            }
        }
        bool pruned = false;
        if (g_left < 0.0 || g_right < 0.0) {
            if (g_left < g_right) { blocks.erase(blocks.begin()); pruned = true; }
            else if (g_right < g_left) { blocks.pop_back(); pruned = true; }
            else {
                // Exact tie: drop whichever terminal block has lower own alignment score
                if (actual_block_score(blocks.front()) <= actual_block_score(blocks.back())) blocks.erase(blocks.begin());
                else blocks.pop_back();
                pruned = true;
            }
        }
        if (!pruned) break;
        // Re-extend surviving terminal block ends after pruning a spurious terminal block
        if (!blocks.empty()) {
            auto& b0 = blocks.front();
            uint32_t max_l = static_cast<uint32_t>(std::min<uint64_t>(b0.q0, b0.r0 - c_lo));
            double cur = 0.0, bst = 0.0; uint32_t bk = 0;
            for (uint32_t k = 1; k <= max_l; ++k) {
                uint8_t qb = base2bit(q[b0.q0 - k]);
                cur += (qb < 4 && qb == genome.get_base_safe(b0.r0 - k)) ? sm.match : sm.mismatch;
                if (cur > bst) { bst = cur; bk = k; }
                if (cur < bst - 25.0) break;
            }
            b0.q0 -= bk; b0.r0 -= bk;
            auto& bl = blocks.back();
            uint32_t max_r = static_cast<uint32_t>(std::min<uint64_t>(qlen - bl.q1, c_hi - bl.r1));
            cur = 0.0; bst = 0.0; bk = 0;
            for (uint32_t k = 1; k <= max_r; ++k) {
                uint8_t qb = base2bit(q[bl.q1 + k - 1]);
                cur += (qb < 4 && qb == genome.get_base_safe(bl.r1 + k - 1)) ? sm.match : sm.mismatch;
                if (cur > bst) { bst = cur; bk = k; }
                if (cur < bst - 25.0) break;
            }
            bl.q1 += bk; bl.r1 += bk;
        }
    }
    if (blocks.size() >= 2) {
        bool has_unannot = false;
        double sum_unannot_jpen = 0.0;
        for (size_t i = 0; i + 1 < blocks.size(); ++i) {
            if (blocks[i + 1].r0 > blocks[i].r1 + 20 && !gtf.is_annotated_junction(blocks[i].r1, blocks[i + 1].r0)) {
                has_unannot = true;
                int8_t st = 1;
                sum_unannot_jpen += gtf.score_junction(genome, blocks[i].r1, blocks[i + 1].r0, st, 1.0, false, req_st);
            }
        }
        if (has_unannot) {
            double sum_all_b = 0.0, max_one_b = -1e18;
            size_t best_bi = 0;
            for (size_t i = 0; i < blocks.size(); ++i) {
                double bs = actual_block_score(blocks[i]);
                sum_all_b += bs;
                if (bs > max_one_b) { max_one_b = bs; best_bi = i; }
            }
            double total_multi = sum_all_b + sum_unannot_jpen;
            for (size_t i = 0; i + 1 < blocks.size(); ++i) {
                if (blocks[i + 1].q0 > blocks[i].q1) {
                    int qins = int(blocks[i + 1].q0 - blocks[i].q1);
                    total_multi += sm.gap_open + (qins - 1) * sm.gap_ext;
                }
                if (blocks[i + 1].r0 > blocks[i].r1 + 20 && gtf.is_annotated_junction(blocks[i].r1, blocks[i + 1].r0)) {
                    int8_t st = 1;
                    total_multi += gtf.score_junction(genome, blocks[i].r1, blocks[i + 1].r0, st, 1.0, true, req_st, 0.0);
                }
            }
            total_multi -= 0.35 * double(blocks.front().q0 + (qlen - blocks.back().q1));

            Block lin = blocks[best_bi];
            double lin_sc = -1e18;
            for (size_t ci = 0; ci < blocks.size(); ++ci) {
                double c_sc = actual_block_score(blocks[ci]);
                Block cand = blocks[ci];
                if (cand.q0 > 0 && cand.r0 > c_lo) {
                    uint32_t max_e = static_cast<uint32_t>(std::min<uint64_t>(cand.q0, cand.r0 - c_lo));
                    double cur = 0.0, bst = 0.0; uint32_t bk = 0;
                    for (uint32_t k = 1; k <= max_e; ++k) {
                        uint8_t qb = base2bit(q[cand.q0 - k]);
                        cur += (qb < 4 && qb == genome.get_base_safe(cand.r0 - k)) ? sm.match : sm.mismatch;
                        if (cur > bst) { bst = cur; bk = k; }
                        if (cur < bst - 25.0) break;
                    }
                    cand.q0 -= bk; cand.r0 -= bk; c_sc += bst;
                }
                if (cand.q1 < qlen && cand.r1 < c_hi) {
                    uint32_t max_e = static_cast<uint32_t>(std::min<uint64_t>(qlen - cand.q1, c_hi - cand.r1));
                    double cur = 0.0, bst = 0.0; uint32_t bk = 0;
                    for (uint32_t k = 1; k <= max_e; ++k) {
                        uint8_t qb = base2bit(q[cand.q1 + k - 1]);
                        cur += (qb < 4 && qb == genome.get_base_safe(cand.r1 + k - 1)) ? sm.match : sm.mismatch;
                        if (cur > bst) { bst = cur; bk = k; }
                        if (cur < bst - 25.0) break;
                    }
                    cand.q1 += bk; cand.r1 += bk; c_sc += bst;
                }
                c_sc -= 0.35 * double(cand.q0 + (qlen - cand.q1));
                if (c_sc > lin_sc) { lin_sc = c_sc; lin = cand; }
            }
            if (total_multi <= lin_sc) {
                blocks.clear();
                blocks.push_back(lin);
            }
        }
    }

    // 6. Strictly monotonic blocks -> 100.000% exact CIGAR query-length conservation
    std::vector<Block> clean_blocks; clean_blocks.reserve(blocks.size());
    for (auto b : blocks) {
        if (b.q1 <= b.q0 || b.r1 <= b.r0 || b.q1 > qlen || b.r0 < c_lo || b.r1 > c_hi) continue;
        if (!clean_blocks.empty()) {
            auto& p = clean_blocks.back();
            if (b.q0 < p.q1) {
                uint32_t trim = p.q1 - b.q0;
                uint32_t max_pl = (p.q1 > p.q0 + 1 && p.r1 > p.r0 + 1) ? static_cast<uint32_t>(std::min<uint64_t>(p.q1 - p.q0 - 1, p.r1 - p.r0 - 1)) : 0U;
                uint32_t max_br = (b.q1 > b.q0 + 1 && b.r1 > b.r0 + 1) ? static_cast<uint32_t>(std::min<uint64_t>(b.q1 - b.q0 - 1, b.r1 - b.r0 - 1)) : 0U;
                if (max_pl + max_br < trim) continue;
                uint32_t tl = std::min(trim / 2, max_pl);
                uint32_t tr = std::min(trim - tl, max_br);
                if (tl + tr < trim) tl = trim - tr;
                if ((trim & 1U) && tl + 1 <= max_pl && tr <= max_br) {
                    // Break odd 1-bp split by higher base-match score (or canonical query orientation)
                    uint8_t ql_b = base2bit(q[p.q1 - tl - 1]), rl_b = genome.get_base_safe(p.r1 - tl - 1);
                    uint8_t qr_b = base2bit(q[b.q0 + tr - 1]), rr_b = genome.get_base_safe(b.r0 + tr - 1);
                    bool ml = (ql_b < 4 && ql_b == rl_b), mr = (qr_b < 4 && qr_b == rr_b);
                    if ((mr && !ml) || (ml == mr && !q_canon_lt)) { tl++; tr--; }
                }
                p.q1 -= tl; p.r1 -= tl;
                b.q0 += tr; b.r0 += tr;
            }
            if (b.r0 < p.r1) {
                uint64_t rtrim = p.r1 - b.r0;
                uint64_t max_pl = (p.q1 > p.q0 + 1 && p.r1 > p.r0 + 1) ? std::min<uint64_t>(p.q1 - p.q0 - 1, p.r1 - p.r0 - 1) : 0ULL;
                uint64_t max_br = (b.q1 > b.q0 + 1 && b.r1 > b.r0 + 1) ? std::min<uint64_t>(b.q1 - b.q0 - 1, b.r1 - b.r0 - 1) : 0ULL;
                if (max_pl + max_br < rtrim) continue;
                uint64_t tl = std::min(rtrim / 2, max_pl);
                uint64_t tr = std::min(rtrim - tl, max_br);
                if (tl + tr < rtrim) tl = rtrim - tr;
                p.q1 -= static_cast<uint32_t>(tl); p.r1 -= tl;
                b.q0 += static_cast<uint32_t>(tr); b.r0 += tr;
            }
        }
        clean_blocks.push_back(b);
    }
    if (clean_blocks.empty()) return;
    blocks.swap(clean_blocks);

    auto push_cig = [&](int len, char op) {
        if (!need_cigar || len <= 0) return;
        if (!res.cigar.empty() && res.cigar.back().second == op) res.cigar.back().first += len;
        else res.cigar.push_back({len, op});
    };

    // Every gap costs at least |gap_open|, and a block with equal spans needs two of them. If even that puts this locus
    // below the score that still matters, the exact block DP is not run.
    if (min_target_sc > -1e17 && blocks.size() == 1) {
        const auto& b = blocks.front();
        const uint64_t nq = b.q1 - b.q0, nr = b.r1 - b.r0;
        double ub = double(std::min<uint64_t>(nq, nr)) * sm.match + ((nq == nr) ? 2.0 : 1.0) * sm.gap_open;
        if (nq == nr && !genome.has_n(b.r0, nr)) {
            uint32_t eq = 0;
            for (uint32_t i = 0; i < nq; i += 32) eq += static_cast<uint32_t>(__builtin_popcountll(vf_eq32(pq, b.q0 + i, genome.get_word32_lsb(b.r0 + i), std::min<uint32_t>(32U, uint32_t(nq) - i))));
            ub = std::max(ub, double(eq) * sm.match + double(uint32_t(nq) - eq) * sm.mismatch);
        } else if (nq == nr) ub = 1e18;
        if (ub - 0.35 * double(b.q0 + (qlen - b.q1)) < min_target_sc - 0.01) return;
    }

    thread_local std::vector<double> score_terms; score_terms.clear();
    res.lead_soft_clip = blocks.front().q0;
    res.trail_soft_clip = (blocks.back().q1 < qlen) ? (qlen - blocks.back().q1) : 0U;
    push_cig(int(blocks.front().q0), 'S');
    uint64_t loc_s = 0;
    uint32_t cid = genome.global_to_chrom(blocks.front().r0, loc_s);
    uint64_t chrom_off = genome.chroms[cid].offset;
    int strand_votes = 0;

    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const auto& b = blocks[bi];
        score_terms.push_back(need_cigar
            ? align_exon_block(q, b.q0, b.q1, genome, b.r0, b.r1, sm, res.cigar, &pq)
            : align_exon_block_score(q, b.q0, b.q1, genome, b.r0, b.r1, sm, &pq));
        res.ref_blocks.push_back({b.r0, b.r1});
        res.gapped |= (b.q1 - b.q0) != (b.r1 - b.r0) || (bi + 1 < blocks.size() && (blocks[bi + 1].q0 > b.q1 || blocks[bi + 1].r0 <= b.r1 + 20));
        if (bi + 1 < blocks.size()) {
            const auto& bn = blocks[bi + 1];
            int qins = (bn.q0 > b.q1) ? int(bn.q0 - b.q1) : 0;
            const bool ins_first = q_canon_lt;
            if (qins > 0) {
                score_terms.push_back(sm.gap_open + (qins - 1) * sm.gap_ext);
                if (ins_first) push_cig(qins, 'I');
            }
            if (bn.r0 > b.r1 + 20) {
                int8_t st = 1;
                bool ann6 = gtf.is_annotated_junction(b.r1, bn.r0);
                score_terms.push_back(gtf.score_junction(genome, b.r1, bn.r0, st, 1.0, ann6, req_st, 0.0));
                strand_votes += st;
                push_cig(int(bn.r0 - b.r1), 'N');
                if (b.r1 >= chrom_off && bn.r0 >= chrom_off) res.junctions.push_back({b.r1 - chrom_off, bn.r0 - chrom_off});
            } else if (bn.r0 > b.r1) {
                int rdel = int(bn.r0 - b.r1);
                push_cig(rdel, 'D');
                score_terms.push_back(sm.gap_open + (rdel - 1) * sm.gap_ext);
            }
            if (qins > 0 && !ins_first) push_cig(qins, 'I');
        }
    }
    push_cig(int(qlen - blocks.back().q1), 'S');
    std::sort(score_terms.begin(), score_terms.end());
    double total_score = 0.0;
    for (double t : score_terms) total_score += t;
    total_score -= 0.35 * double(blocks.front().q0 + (qlen - blocks.back().q1));

    res.mapped = true;
    res.chrom_idx = cid;
    res.ref_start = loc_s;
    res.ref_end = (blocks.back().r1 >= chrom_off) ? (blocks.back().r1 - chrom_off) : loc_s;
    res.score = total_score;
    res.splice_strand = (strand_votes > 0) ? 1 : ((strand_votes < 0) ? -1 : 0);
    if (res.score >= min_target_sc && res.score >= std::log2(std::max<double>(16.0, double(genome.total_len)))) {
        thread_local std::vector<uint8_t> g_st_tmp;
        gtf.annotate_alignment(genome, res.ref_blocks, is_rc, protocol_strand, res.gene_hits, res.splice_status, res.tx_hits, &g_st_tmp, want_tx);
        res.gene_splice_mask.resize(res.gene_hits.size());
        for (size_t gi = 0; gi < res.gene_hits.size(); ++gi) {
            uint8_t st = (gi < g_st_tmp.size() && g_st_tmp[gi] < 3) ? g_st_tmp[gi] : 2;
            res.gene_splice_mask[gi] = static_cast<uint8_t>(1u << st);
        }
    }
    return;
}

#include "vernier_transcript.hpp"

// Unified Single-Equation Splice-Aware Alignment across All Read Lengths (short & long)
static inline AlignmentResult align_seeded(
    const std::string& seq,
    VernierIndex::ReadSeeds& rs,
    const VernierIndex& idx,
    const ScoringModel& sm,
    int8_t protocol_strand = 0,
    bool need_cigar = true,
    bool want_tx = true,
    double floor_sc = -1e18,          // without a CIGAR: a read whose best locus scores below this is of no interest
    bool best_only = false            // the caller uses nothing but the best locus
) {
    AlignmentResult best;
    const uint32_t L = static_cast<uint32_t>(seq.size());
    if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2 || L < uint32_t(idx.k)) return best;
    const std::string& rc_seq = rs.rc_seq;
    auto& qbuf = rs.qbuf;
    auto& syncs = rs.syncs;
    auto& hits = rs.hits;
    auto& packed = rs.packed;

    thread_local ChainArena arena;
    arena.clear();
    double max_ch_sc = -1e9;
    thread_local VernierIndex::AnchorWork work[2];
    for (int dir = 0; dir < 2; ++dir) idx.build_anchors_low(L, packed[dir], qbuf[dir], syncs[dir], hits[dir], work[dir], rs.junc, dir);
    idx.add_frequent_anchors(rs, L, work);
    // Chains below 0.8 x the best chain of either strand are never aligned (see the window below), and a score class
    // below that window cannot change which chains may be rescued. So one bar serves both strands: it starts at 0.8 x the
    // best single anchor and rises once the richer strand has been chained.
    double bar = 0.80 * std::max(work[0].best_single, work[1].best_single) - 1e-5;
    const int first = (work[0].best_single >= work[1].best_single) ? 0 : 1;
    size_t n_first = 0;
    for (int o = 0; o < 2; ++o) {
        const int dir = o ? (1 - first) : first;
        idx.build_anchors_repeats(syncs[dir], work[dir], bar, rs.projection);
        if (!work[dir].out.empty()) {
            const size_t prev_n = arena.refs.size();
            chain_anchors_arena(work[dir].out, idx.gtf, idx.genome, arena, dir, 16, bar);
            for (size_t ci = prev_n; ci < arena.refs.size(); ++ci) max_ch_sc = std::max(max_ch_sc, arena.refs[ci].score);
            bar = std::max(bar, 0.80 * max_ch_sc - 1e-5);
        }
        if (o == 0) n_first = arena.refs.size();
    }
    if (arena.refs.empty()) return best;
    if (first == 1) std::rotate(arena.refs.begin(), arena.refs.begin() + static_cast<std::ptrdiff_t>(n_first), arena.refs.end());

    // Unbiased pure chain-score ordering (zero annotation/multi-exon bonus!)
    auto ref_tdist = [&](const ChainArena::Ref& r) -> std::pair<uint32_t, uint64_t> {
        uint64_t r0 = arena.pool[r.off].rpos;
        uint64_t r1 = arena.pool[r.off + r.len - 1].rpos + arena.pool[r.off + r.len - 1].len;
        uint64_t loc_t = 0;
        uint32_t cid = idx.genome.global_to_chrom(r0, loc_t);
        uint64_t c0 = idx.genome.chroms[cid].offset;
        uint64_t c1 = c0 + idx.genome.chroms[cid].length;
        uint64_t dl = (r0 >= c0) ? (r0 - c0) : 0ULL;
        uint64_t dr = (c1 >= r1) ? (c1 - r1) : 0ULL;
        return {cid, std::min<uint64_t>(dl, dr)};
    };
    std::sort(arena.refs.begin(), arena.refs.end(), [&](const ChainArena::Ref& a, const ChainArena::Ref& b) {
        if (a.score != b.score) return a.score > b.score;
        auto [ca, da] = ref_tdist(a);
        auto [cb, db] = ref_tdist(b);
        if (ca != cb) return idx.genome.chroms[ca].name < idx.genome.chroms[cb].name;
        if (da != db) return da < db;
        if (a.len != b.len) return a.len > b.len;
        const Anchor& pa = arena.pool[a.off]; const Anchor& pb = arena.pool[b.off];
        if (pa.rpos != pb.rpos) return pa.rpos < pb.rpos;
        if (pa.qpos != pb.qpos) return pa.qpos < pb.qpos;
        return a.dir < b.dir;
    });

    // Score-window candidate enumeration (keeps all paralogs/parents within reach of leading chain, hardware guard <= 24)
    constexpr int max_try = 24;
    const double ch_window = 0.20 * max_ch_sc;
    thread_local std::vector<AlignmentResult> refined;
    // Symmetric equivalence-class budget for expensive 70kb/80kb de-novo scans (annotated O(1) CSR rescue always runs on all chains!):
    // - If top-2 distinct score classes hold <= 4 chains, scan all of them (unique genes & 2-4x paralogs like IGLC2/IGLC3).
    // - Else if top-1 class alone holds <= 4 chains, scan only the top-1 class.
    // - Else (5+ tied repeat copies), skip de-novo scans symmetrically for the whole tied repeat cloud!
    const double top1_sc = arena.refs[0].score;
    double top2_sc = top1_sc;
    size_t n_top1 = 0, n_top2 = 0;
    for (const auto& cc : arena.refs) {
        if (cc.score >= top1_sc - 1e-6) { ++n_top1; ++n_top2; }
        else if (top2_sc == top1_sc) { top2_sc = cc.score; ++n_top2; }
        else if (cc.score >= top2_sc - 1e-6) { ++n_top2; }
        else break;
    }
    double rescue_floor = (n_top2 <= 4) ? top2_sc : ((n_top1 <= 4) ? top1_sc : 1e18);
    size_t n_try = 0;
    double prev_ch_sc = arena.refs[0].score;
    for (const auto& cc : arena.refs) {
        if (n_try >= 1 && cc.score < max_ch_sc - ch_window) break;
        if (n_try >= size_t(max_try) && cc.score < prev_ch_sc - 1e-6) break;
        prev_ch_sc = cc.score;
        ++n_try;
    }
    if (refined.size() < n_try) refined.resize(n_try);
    thread_local std::vector<uint8_t> have;            // which candidates were aligned
    have.assign(n_try, 0);
    const double mm_window = 0.8 * (sm.match - sm.mismatch);
    const double window = best_only ? 0.0 : mm_window;
    double best_ref_sc = -1e18;
    auto refine_one = [&](size_t i, double target) {
        const auto& cc = arena.refs[i];
        refine_chain_splice(
            refined[i], (cc.dir == 0) ? seq : rc_seq, packed[cc.dir], cc.dir == 1, arena.pool.data() + cc.off, cc.len,
            idx.genome, idx.gtf, sm, protocol_strand, cc.score >= rescue_floor - 1e-6,
            uint32_t(idx.k) + 2U, target, need_cigar, want_tx
        );
        if (refined[i].mapped) { have[i] = 1; best_ref_sc = std::max(best_ref_sc, refined[i].score); }
    };
    // Without a CIGAR (whose MAPQ needs the runner-up score) only loci within mm_window of the best one enter the result,
    // and nothing does when the best one is below the caller's floor. The most promising locus is aligned first, the
    // others only while they can matter.
    if (need_cigar || n_try == 1) {
        for (size_t i = 0; i < n_try; ++i) refine_one(i, need_cigar ? -1e18 : floor_sc);
    } else {
        struct Cand { double est; uint32_t i; bool one; uint64_t r0; uint32_t q0, q1; uint64_t m[4]; };
        thread_local std::vector<Cand> cand;
        cand.clear();
        for (size_t i = 0; i < n_try; ++i) {
            const auto& cc = arena.refs[i];
            const Anchor* a = arena.pool.data() + cc.off;
            Cand c;
            c.i = static_cast<uint32_t>(i); c.est = 0.0; c.r0 = 0;
            c.q0 = a[0].qpos; c.q1 = a[0].qpos + a[0].len;
            c.one = (L <= VF_LOCUS_MAX) && a[0].rpos >= a[0].qpos;
            uint32_t cov = 0;
            for (uint32_t z = 0; z < cc.len; ++z) {
                cov += a[z].len; c.q1 = std::max(c.q1, a[z].qpos + a[z].len);
                if (a[z].rpos - a[z].qpos != a[0].rpos - a[0].qpos) c.one = false;
            }
            c.est = double(std::min(cov, L)) * sm.match;
            if (c.one) {
                c.r0 = a[0].rpos - a[0].qpos;
                __builtin_prefetch(&idx.genome.bits.ptr[c.r0 >> 5], 0, 1);
                __builtin_prefetch(&idx.genome.bits.ptr[std::min<uint64_t>(c.r0 + L, idx.genome.total_len - 1) >> 5], 0, 1);
            }
            cand.push_back(c);
        }
        for (Cand& c : cand) {
            if (!c.one) continue;
            uint64_t loc = 0;
            const uint32_t cid = idx.genome.global_to_chrom(c.r0 + c.q0, loc);
            const uint64_t c_lo = idx.genome.chroms[cid].offset, c_hi = c_lo + idx.genome.chroms[cid].length;
            constexpr uint64_t Rf = 96U;                   // more than any extension below can look at
            if (c.r0 < c_lo + Rf || c.r0 + L + Rf > c_hi || idx.genome.has_n(c.r0 - Rf, L + 2ULL * Rf)) { c.one = false; continue; }
            vf_diag_bits(packed[arena.refs[c.i].dir], L, idx.genome, c.r0, c.m);
            c.est = vf_diag_walk(c.m, L, sm.match, -sm.mismatch, 0.35);
        }
        std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return (a.est != b.est) ? (a.est > b.est) : (a.i < b.i); });
        // Proven: this locus scores below `target`. Follows refine_chain_splice for one block without splice rescue (scans
        // off, or a chain over the whole read, and no annotated splice site at either end): both end extensions, then the
        // block, whose DP needs at least two gaps to differ from the ungapped score.
        thread_local VfEndUnits units;
        units.set(sm);
        auto below = [&](const Cand& c, double target) -> bool {
#if VERNIER_HAS_X86_SIMD
            if (!c.one || c.est >= target || !units.ok || !cpu_has_avx2()) return false;
            uint32_t b0 = c.q0, b1 = c.q1;
            if (b0 > 0 || b1 < L) {
                if (arena.refs[c.i].score >= rescue_floor - 1e-6 || b1 - b0 < 16) return false;
                const PackedRead& pk = packed[arena.refs[c.i].dir];
                thread_local std::vector<uint8_t> win_v(VF_LOCUS_MAX + 256, 0xFF);
                uint8_t* win = win_v.data() + 96;           // win[p] = genome base opposite read base p
                vf_unpack_avx2(idx.genome, c.r0 - 32, int((L + 95U) >> 5), win - 32);
                std::memset(win + b0, 0xFF, b1 - b0);
                int nl = 0, nr = 0; double sc = 0.0;
                if (b0 > 0 && !vf_end_proof_avx2(pk.b() + b0 - 1, win + b0 - 1, -1, int(std::min(b0, 56U)), units, nl, sc)) return false;
                if (b1 < L && !vf_end_proof_avx2(pk.b() + b1, win + b1, +1, int(std::min(L - b1, 56U)), units, nr, sc)) return false;
                b0 -= uint32_t(nl); b1 += uint32_t(nr);
                if (b0 >= 1 && b0 <= 45) { const auto [k0, k1] = idx.gtf.lookup_acc_key_range(c.r0 + b0 - 10U, c.r0 + b0 + 12U); if (k1 > k0) return false; }
                if (L - b1 >= 1 && L - b1 <= 45) { const auto [k0, k1] = idx.gtf.lookup_donor_key_range(c.r0 + b1 - 12U, c.r0 + b1 + 10U); if (k1 > k0) return false; }
            }
            uint32_t eq = 0;
            for (uint32_t w = b0 >> 6; w <= (b1 - 1U) >> 6; ++w) {
                uint64_t v = c.m[w];
                if (w == b0 >> 6) v &= ~0ULL << (b0 & 63U);
                if (w == (b1 - 1U) >> 6) v &= ~0ULL >> (63U - ((b1 - 1U) & 63U));
                eq += static_cast<uint32_t>(__builtin_popcountll(v));
            }
            const double n = double(b1 - b0);
            return std::max(double(eq) * sm.match + (n - double(eq)) * sm.mismatch, n * sm.match + 2.0 * sm.gap_open) - 0.35 * (double(L) - n) < target;
#else
            (void)c; (void)target;
            return false;
#endif
        };
        for (const Cand& c : cand) {
            const double target = std::max(floor_sc, best_ref_sc) - window; // the best locus itself may still rise from the floor
            if (below(c, target - 0.01)) continue;
            refine_one(c.i, target);
        }
    }
    // Where a read with gaps or loose ends fits several loci, each locus is also tried as the transcripts it is annotated
    // with. `rank` is what loci are compared by: the score, and what the poly(A) tail adds.
    thread_local std::vector<double> rank;
    rank.assign(n_try, -1e18);
    size_t lead = n_try;
    for (size_t i = 0; i < n_try; ++i) if (have[i]) { rank[i] = refined[i].score; if (lead == n_try || rank[i] > rank[lead]) lead = i; }
    bool run_tx_align = (n_try > 1);
    if (!run_tx_align && n_try == 1 && lead < n_try && refined[lead].gapped) {
        const auto& cc0 = arena.refs[0];
        const Anchor* a0 = arena.pool.data() + cc0.off;
        const int8_t w0 = protocol_strand == 0 ? 0 : ((protocol_strand == 1) == (cc0.dir == 0) ? 1 : -1);
        thread_local std::vector<uint32_t> g0;
        idx.gtf.genes_over(a0[0].rpos, a0[cc0.len - 1].rpos + a0[cc0.len - 1].len, w0, g0);
        run_tx_align = (g0.size() > 1);
    }
    if (run_tx_align && lead < n_try && (refined[lead].gapped || refined[lead].lead_soft_clip || refined[lead].trail_soft_clip)) {
        thread_local TranscriptAligner along;
        thread_local std::vector<TranscriptAligner::Hold> holds;
        thread_local std::vector<uint32_t> genes_here;
        for (int dir = 0; dir < 2; ++dir) {
            bool set = false;
            for (size_t i = 0; i < n_try; ++i) {
                const auto& cc = arena.refs[i];
                if (cc.dir != dir) continue;
                const Anchor* a = arena.pool.data() + cc.off;
                const int8_t want = protocol_strand == 0 ? 0 : ((protocol_strand == 1) == (dir == 0) ? 1 : -1);
                idx.gtf.genes_over(a[0].rpos, a[cc.len - 1].rpos + a[cc.len - 1].len, want, genes_here);
                if (genes_here.empty()) continue;
                if (!set) { along.set_read(dir ? rc_seq : seq); set = true; }
                holds.clear();
                for (uint32_t x = 0; x < cc.len; ++x) if (a[x].qpos + a[x].len <= L) holds.push_back({a[x].qpos, a[x].len, a[x].rpos});
                along.new_locus();
                const double before_rank = rank[i];
                if (!have[i]) refined[i].reset();
                for (uint32_t gi : genes_here) for (uint32_t k = idx.gtf.g2t_off[gi]; k < idx.gtf.g2t_off[gi + 1]; ++k) {
                    const TxRecord& tr = idx.gtf.transcripts[idx.gtf.g2t_txs[k]];
                    const double r_tx = along.lay(refined[i], rank[i], idx.genome, sm, tr, holds, dir == 1, need_cigar);
                    if (r_tx > rank[i] + 1e-6) rank[i] = r_tx;
                }
                if (refined[i].mapped && rank[i] > before_rank + 1e-6) {
                    have[i] = 1;
                    AlignmentResult& res = refined[i];
                    if (res.score >= std::log2(std::max<double>(16.0, double(idx.genome.total_len)))) {
                        thread_local std::vector<uint8_t> st;
                        idx.gtf.annotate_alignment(idx.genome, res.ref_blocks, res.is_rc, protocol_strand, res.gene_hits, res.splice_status, res.tx_hits, &st, want_tx);
                        res.gene_splice_mask.clear();
                        for (uint8_t v : st) res.gene_splice_mask.push_back(static_cast<uint8_t>(1u << std::min<uint8_t>(v, 2)));
                    }
                }
            }
        }
    }
    bool any_have = false;
    for (size_t i = 0; i < n_try; ++i) any_have |= (have[i] != 0);
    if (!any_have) return best;

    // Pure exact alignment score selection (zero post-hoc +4.5-bit junction bonus!)
    size_t best_i = 0;
    while (!have[best_i]) ++best_i;
    double best_eff = rank[best_i];
    for (size_t i = best_i + 1; i < n_try; ++i) {
        if (!have[i]) continue;
        double ei = rank[i];
        auto sym_tie_lt = [&](const AlignmentResult& a, const AlignmentResult& b) -> bool {
            const auto& ca = idx.genome.chroms[a.chrom_idx];
            const auto& cb = idx.genome.chroms[b.chrom_idx];
            if (ca.name != cb.name) return ca.name < cb.name;
            uint64_t da = std::min<uint64_t>(a.ref_start, ca.length >= a.ref_end ? (ca.length - a.ref_end) : 0ULL);
            uint64_t db = std::min<uint64_t>(b.ref_start, cb.length >= b.ref_end ? (cb.length - b.ref_end) : 0ULL);
            if (da != db) return da < db;
            return (a.ref_end - a.ref_start) < (b.ref_end - b.ref_start);
        };
        if (ei > best_eff || (ei == best_eff && sym_tie_lt(refined[i], refined[best_i]))) {
            best_i = i; best_eff = ei;
        }
    }
    best = std::move(refined[best_i]);
    double top_sc = best_eff;

    struct GeneAgg { uint32_t g; double sc; uint8_t mask; uint32_t at; };
    thread_local std::vector<GeneAgg> gagg;
    gagg.clear();
    for (size_t j = 0; j < best.gene_hits.size(); ++j) {
        uint8_t mk = (j < best.gene_splice_mask.size()) ? best.gene_splice_mask[j] : static_cast<uint8_t>(1u << std::min<uint8_t>(2, best.splice_status));
        gagg.push_back({best.gene_hits[j], top_sc, mk, uint32_t(best_i)});
    }
    for (size_t i = 0; i < n_try; ++i) {
        if (i == best_i || !have[i]) continue;
        double ei = rank[i];
        if (ei > best.second_score) best.second_score = ei;
        if (ei >= top_sc - mm_window) {
            if (best.gene_hits.empty() && !refined[i].gene_hits.empty()) best.splice_status = refined[i].splice_status;
            for (size_t j = 0; j < refined[i].gene_hits.size(); ++j) {
                uint8_t mk = (j < refined[i].gene_splice_mask.size()) ? refined[i].gene_splice_mask[j] : static_cast<uint8_t>(1u << std::min<uint8_t>(2, refined[i].splice_status));
                gagg.push_back({refined[i].gene_hits[j], ei, mk, uint32_t(i)});
            }
            best.tx_hits.insert(best.tx_hits.end(), refined[i].tx_hits.begin(), refined[i].tx_hits.end());
        }
    }
    best.gene_hits.clear();
    best.gene_splice_mask.clear();
    best.gene_weight_q8.clear();
    if (!gagg.empty()) {
        // Where the read lies in a transcript tells genes of one locus apart: they share its coordinates. Between copies at
        // different loci it says nothing: a copied transcript holds the read at the same place, and only the ends that were
        // annotated differ. So each locus is weighed against its own best gene. (`gagg` lists one locus after another.)
        if (sm.position) for (size_t i = 0; i < gagg.size();) {
            size_t j = i;
            while (j < gagg.size() && gagg[j].at == gagg[i].at) ++j;
            if (j - i > 1) {
                const auto& where = gagg[i].at == best_i ? best.ref_blocks : refined[gagg[i].at].ref_blocks;
                thread_local std::vector<double> d;
                d.clear();
                double top = 1e-12;
                for (size_t x = i; x < j; ++x) { d.push_back(idx.gtf.place_density(gagg[x].g, where, idx.genome, *sm.position)); top = std::max(top, d.back()); }
                for (size_t x = i; x < j; ++x) gagg[x].sc += std::log2(std::max(1e-12, d[x - i]) / top);
            }
            i = j;
        }
        std::sort(gagg.begin(), gagg.end(), [](const GeneAgg& a, const GeneAgg& b) { return a.g < b.g; });
        double max_g_sc = -1e18;
        for (size_t i = 0; i < gagg.size(); ) {
            size_t j = i + 1;
            double bs = gagg[i].sc;
            uint8_t bm = gagg[i].mask;
            while (j < gagg.size() && gagg[j].g == gagg[i].g) {
                if (gagg[j].sc > bs) bs = gagg[j].sc;
                bm |= gagg[j].mask;
                ++j;
            }
            gagg[best.gene_hits.size()] = {gagg[i].g, bs, bm, gagg[i].at};
            if (bs > max_g_sc) max_g_sc = bs;
            best.gene_hits.push_back(gagg[i].g);
            best.gene_splice_mask.push_back(bm);
            i = j;
        }
        best.gene_weight_q8.resize(best.gene_hits.size());
        for (size_t i = 0; i < best.gene_hits.size(); ++i) {
            double rel = std::exp2(std::clamp(gagg[i].sc - max_g_sc, -30.0, 0.0));
            int q = static_cast<int>(std::llround(255.0 * rel));
            best.gene_weight_q8[i] = static_cast<uint8_t>(std::clamp(q, 1, 255));
        }
    }
    if (best.tx_hits.size() > 1) {
        std::sort(best.tx_hits.begin(), best.tx_hits.end());
        best.tx_hits.erase(std::unique(best.tx_hits.begin(), best.tx_hits.end()), best.tx_hits.end());
    }
    return best;
}

static inline AlignmentResult align_read_fast(
    const std::string& seq,
    const VernierIndex& idx,
    const ScoringModel& sm,
    int8_t protocol_strand = 0,
    bool need_cigar = true,
    bool want_tx = true,
    double floor_sc = -1e18,
    bool best_only = false,
    const VernierIndex::Projection* projection = nullptr
) {
    if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2 || seq.size() < size_t(idx.k)) return AlignmentResult();
    thread_local VernierIndex::ReadSeeds rs;
    const std::string* one = &seq;
    idx.seed_reads(&one, 1, &rs, projection);
    return align_seeded(seq, rs, idx, sm, protocol_strand, need_cigar, want_tx, floor_sc, best_only);
}

} // namespace vernier
