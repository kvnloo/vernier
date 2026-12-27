// vernier_linked.hpp — barcodes built from several parts held together by constant linkers (split-pool ligation,
// multi-part beads, two-level indexing).
//
// One unified generative model: a technical read is drawn from a K-component mixture of profile-HMM templates
// (K in 1..4 selected strictly by Minimum Description Length) with per-column base log-odds and per-column
// presence/absence transition probabilities (clamped strictly inside the simplex so stay/keep/lose are always finite).
// Columns are classified into linker, barcode part, or UMI from cross-molecule linkage; twin-primer wells (e.g.
// oligo-dT + random hexamer) are merged by one canonical Bonferroni Poisson co-occurrence + excess-corrected
// Bhattacharyya affinity test, identically on the pilot and on full-library barcode count tables.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef VERNIER_HAS_X86_SIMD
#if defined(__x86_64__) || defined(_M_X64)
#define VERNIER_HAS_X86_SIMD 1
#else
#define VERNIER_HAS_X86_SIMD 0
#endif
#endif
#if VERNIER_HAS_X86_SIMD
#include <immintrin.h>
#endif

namespace vernier {

struct LinkedLayout {
    struct Well { std::string seq; double count = 0; int same_as = -1; };
    struct Hit { int well = -1; float cost = 1e9f; float other = 0; };   // cost and other: -log2 and probability mass
    struct Part {
        int a = 0, b = 0;                                // template columns
        std::vector<Well> wells;
        std::unordered_map<uint64_t, Hit> table;         // every string within one edit of a well
        std::unordered_map<uint64_t, int> exact;
    };
    struct Version {
        std::vector<std::array<float, 5>> lod;           // log2 odds vs background; [4] = N
        std::vector<float> start;                        // log2 probability of starting shifted by -J..J
        std::vector<uint8_t> fixed_col;
        std::string consensus;
        double best_sum = 0;
        float gap_best = 0;
        float weight = 0.0f;                             // log2(pi_v) mixture prior
        bool carries = true;                             // whether this component carries barcode parts
    };

    int T = 0, J = 0;
    std::vector<Version> versions;
    // Top-level mirrors of versions[0] for backward-compatible inspection & single-template fast paths.
    std::vector<std::array<float, 5>> lod;
    std::vector<float> start;
    std::vector<uint8_t> fixed_col;
    std::string consensus;
    double best_sum = 0;
    float gap_best = 0, placements = 0;

    float ins = -8, del = -8, brk = -8, stay = 0;        // log2 rates per column
    std::vector<float> lose, keep;                       // per-column log2 deletion/stay rates (always finite)
    float keep_sum = 0;
    double err = 0.01, indel = 0.005;
    double sub[4][4] = {};
    std::vector<Part> parts;
    int ua = 0, ub = 0;
    std::vector<uint8_t> cls;                            // per column: 0 linker, 1 barcode, 2 free (UMI), 3 other
    size_t n_fit = 0, n_read = 0;
    std::vector<double> linkage;
    std::vector<double> follows;

    static constexpr size_t PILOT = 40000;
    static constexpr int OLIGO_DT = 12;
    static constexpr double Z = 3.0;
    static constexpr size_t MAX_VERSIONS = 4;

    static uint8_t code(char c) {
        switch (c) { case 'A': case 'a': return 0; case 'C': case 'c': return 1; case 'G': case 'g': return 2;
                     case 'T': case 't': case 'U': case 'u': return 3; default: return 4; }
    }
    static bool pack(const char* s, int n, uint64_t& k) {
        if (n < 0 || n > 28) return false;
        k = 1;
        for (int i = 0; i < n; ++i) { const uint8_t c = code(s[i]); if (c > 3) return false; k = (k << 2) | c; }
        return true;
    }

    // Clamp simplex rates strictly so stay_id >= 0.01 and every per-column lose[j], keep[j] is strictly finite.
    void set_rates(double r_ins, double r_del, double r_brk, const std::vector<double>& absent) {
        r_ins = std::max(1e-9, std::isfinite(r_ins) ? r_ins : 1e-4);
        r_del = std::max(1e-9, std::isfinite(r_del) ? r_del : 1e-4);
        r_brk = std::max(1e-9, std::isfinite(r_brk) ? r_brk : 1e-4);
        const double sum_r = r_ins + r_del + r_brk;
        if (sum_r > 0.99) {
            const double sc = 0.99 / sum_r;
            r_ins *= sc; r_del *= sc; r_brk *= sc;
        }
        const double stay_id = std::max(1e-9, 1.0 - r_ins - r_del - r_brk);
        ins = float(std::log2(r_ins));
        del = float(std::log2(r_del));
        brk = float(std::log2(r_brk));
        stay = float(std::log2(stay_id));
        lose.assign(size_t(std::max(0, T)), del);
        keep.assign(size_t(std::max(0, T)), stay);
        const double max_abs = 1.0 - 1.0 / double(std::max(2, T));
        for (int j = 0; j < T && size_t(j) < absent.size(); ++j) {
            const double a = std::isfinite(absent[size_t(j)]) ? absent[size_t(j)] : 0.0;
            if (a > r_del) {
                const double x = std::clamp(a, r_del, max_abs);
                lose[size_t(j)] = float(std::log2(std::max(1e-9, x)));
                keep[size_t(j)] = float(std::log2(std::max(1e-9, (1.0 - x) * stay_id)));
            }
        }
        keep_sum = 0.0f;
        for (float x : keep) keep_sum += x;
    }

    void sync_primary() {
        if (versions.empty()) return;
        lod = versions[0].lod;
        start = versions[0].start;
        fixed_col = versions[0].fixed_col;
        consensus = versions[0].consensus;
        best_sum = versions[0].best_sum;
        gap_best = versions[0].gap_best;
    }

    void finish_profile() {
        if (versions.empty() && !lod.empty()) {
            Version v;
            v.lod = lod; v.start = start; v.consensus = consensus; v.weight = 0.0f; v.carries = true;
            versions.push_back(std::move(v));
        }
        if (lose.size() != size_t(T) || keep.size() != size_t(T)) {
            lose.assign(size_t(std::max(0, T)), del);
            keep.assign(size_t(std::max(0, T)), stay);
            keep_sum = stay * float(T);
        } else {
            keep_sum = 0.0f;
            for (float x : keep) keep_sum += x;
        }
        for (auto& v : versions) {
            v.fixed_col.assign(size_t(T), 0);
            v.best_sum = 0.0;
            bool any_lose_gt_keep = false;
            float max_del_gain = -1e9f;
            std::vector<float> max_l(size_t(T), 0.0f);
            for (int j = 0; j < T; ++j) {
                const float ml = std::max(0.0f, *std::max_element(v.lod[size_t(j)].begin(), v.lod[size_t(j)].begin() + 4));
                max_l[size_t(j)] = ml;
                v.best_sum += double(ml);
                v.fixed_col[size_t(j)] = (size_t(j) < v.consensus.size() && v.consensus[size_t(j)] != 'N') && (cls.empty() || cls[size_t(j)] == 0);
                if (size_t(j) < lose.size() && size_t(j) < keep.size()) {
                    if (lose[size_t(j)] > keep[size_t(j)] + ml) any_lose_gt_keep = true;
                    max_del_gain = std::max(max_del_gain, lose[size_t(j)] - keep[size_t(j)] - ml);
                }
            }
            // Exact upper bound on the gain from an early break (`brk`) at any fixed column `j`,
            // skipping the remaining suffix sum_{k=j}^{T-1} (keep[k] + max(0, max_lod[k])).
            float max_brk_gain = -1e9f;
            double suf = 0.0;
            for (int j = T - 1; j >= 0; --j) {
                const double kk = (size_t(j) < keep.size()) ? double(keep[size_t(j)]) : 0.0;
                suf += kk + double(max_l[size_t(j)]);
                if (v.fixed_col[size_t(j)]) max_brk_gain = std::max(max_brk_gain, float(double(brk) - suf));
            }
            const float gap_gain = std::max({ins, max_del_gain, max_brk_gain});
            float start_diff = -1e9f;
            const int W = 2 * J + 1;
            if (size_t(J) < v.start.size()) {
                float s = -1e9f;
                for (int d = 0; d < W && size_t(d) < v.start.size(); ++d) if (d != J) s = std::max(s, v.start[size_t(d)]);
                if (s > -1e8f) start_diff = s - v.start[size_t(J)];
            }
            v.gap_best = any_lose_gt_keep ? 1e9f : std::max({start_diff, gap_gain, start_diff + gap_gain});
        }
        placements = float(std::log2(double(2 * J + 1)));
        sync_primary();
    }

    struct Work { std::vector<float> m, nx; std::vector<int8_t> tb, tv; std::vector<int> at; std::vector<uint8_t> pad; };

    double align_version(const Version& v, const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1;
        w.at.assign(size_t(T), -1);
        double s0 = double(v.start[size_t(J)]) + double(keep_sum);
        for (int j = 0; j < T && j < n; ++j) s0 += v.lod[size_t(j)][r[j]];
        if (double(v.start[size_t(J)]) + v.best_sum + double(keep_sum) + double(v.gap_best) - s0 <= -1e-4) {
            for (int j = 0; j < T && j < n; ++j) w.at[size_t(j)] = j;
            return s0 - double(placements);
        }
        w.tb.assign(size_t(T) * size_t(W), 0);
#if VERNIER_HAS_X86_SIMD
        static const bool fast = __builtin_cpu_supports("avx2");
        if (fast) return align_avx2(v, r, n, w) - double(placements);
#endif
        return align_plain(v, r, n, w) - double(placements);
    }

    double align(const uint8_t* r, int n, Work& w, int* best_ver = nullptr) const {
        if (versions.empty()) { if (best_ver) *best_ver = 0; return -1e9; }
        if (versions.size() == 1) {
            if (best_ver) *best_ver = 0;
            return double(versions[0].weight) + align_version(versions[0], r, n, w);
        }
        double best_s = -1e18;
        int bv = 0;
        std::vector<int> best_at;
        for (int vi = 0; vi < int(versions.size()); ++vi) {
            const double s = double(versions[size_t(vi)].weight) + align_version(versions[size_t(vi)], r, n, w);
            if (s > best_s) { best_s = s; bv = vi; best_at = w.at; }
        }
        w.at = std::move(best_at);
        if (best_ver) *best_ver = bv;
        return best_s;
    }

    double align_plain(const Version& ver, const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1;
        w.m.assign(size_t(W), -1e9f);
        for (int d = 0; d < W; ++d) w.m[size_t(d)] = ver.start[size_t(d)];
        std::vector<float>& m = w.m;
        w.nx.assign(size_t(W), -1e9f);
        std::vector<float>& nx = w.nx;
        double end_s = -1e9; int end_j = T, end_d = 0;
        for (int j = 0; j < T; ++j) {
            if (ver.fixed_col[size_t(j)]) {
                const int d = int(std::max_element(m.begin(), m.end()) - m.begin());
                if (m[size_t(d)] + brk > end_s) { end_s = m[size_t(d)] + brk; end_j = j; end_d = d; }
            }
            const float kj = keep[size_t(j)], lj = lose[size_t(j)];
            for (int d = 0; d < W; ++d) {
                const int p = j + d - J;
                float val = m[size_t(d)] + kj + ((p >= 0 && p < n) ? ver.lod[size_t(j)][r[p]] : 0.0f);
                int8_t t = 0;
                if (d + 1 < W && m[size_t(d + 1)] + lj > val) { val = m[size_t(d + 1)] + lj; t = 1; }
                nx[size_t(d)] = val; w.tb[size_t(j) * size_t(W) + size_t(d)] = t;
            }
            for (int d = 1; d < W; ++d) {
                const float val = nx[size_t(d - 1)] + ins;
                if (val > nx[size_t(d)]) { nx[size_t(d)] = val; w.tb[size_t(j) * size_t(W) + size_t(d)] = 2; }
            }
            m.swap(nx);
        }
        const auto it_best = std::max_element(m.begin(), m.end());
        return trace(int(it_best - m.begin()), *it_best, end_s, end_j, end_d, n, w);
    }

    double trace(int d, double s, double end_s, int end_j, int end_d, int n, Work& w) const {
        const int W = 2 * J + 1;
        int jl = T;
        if (end_s > s) { s = end_s; d = end_d; jl = end_j; }
        if (d < 0 || d >= W) return s;
        for (int j = jl - 1; j >= 0;) {
            if (d < 0 || d >= W) break;
            const int8_t t = w.tb[size_t(j) * size_t(W) + size_t(d)];
            if (t == 2) { --d; continue; }
            if (t == 1) { w.at[size_t(j)] = -1; ++d; --j; continue; }
            const int p = j + d - J;
            w.at[size_t(j)] = (p >= 0 && p < n) ? p : -1;
            --j;
        }
        return s;
    }

#if VERNIER_HAS_X86_SIMD
    __attribute__((target("avx2")))
    double align_avx2(const Version& ver, const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1, V = (W + 7) / 8;
        w.m.assign(size_t(V) * 8 + 16, -1e9f);
        w.nx.assign(size_t(V) * 8 + 16, -1e9f);
        w.tv.resize(size_t(V) * 8);
        w.pad.assign(size_t(J) + size_t(std::max(n, T)) + size_t(J) + 24, 5);
        if (n > 0) std::memcpy(w.pad.data() + J, r, size_t(n));
        float *m = w.m.data(), *nx = w.nx.data();
        std::copy(ver.start.begin(), ver.start.end(), m);
        const __m256 none = _mm256_set1_ps(-1e9f), i1 = _mm256_set1_ps(ins), i2 = _mm256_set1_ps(2 * ins), i4 = _mm256_set1_ps(4 * ins);
        const __m256 ramp = _mm256_mul_ps(i1, _mm256_setr_ps(1, 2, 3, 4, 5, 6, 7, 8));
        const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2), lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256 past = _mm256_castsi256_ps(_mm256_cmpgt_epi32(lanes, _mm256_set1_epi32(W - 1 - 8 * (V - 1))));
        const auto top = [&](const float* x) __attribute__((target("avx2"))) {
            __m256 v = _mm256_loadu_ps(x);
            for (int k = 1; k < V; ++k) v = _mm256_max_ps(v, _mm256_loadu_ps(x + 8 * k));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            return _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
        };
        double end_s = -1e9; int end_j = T, end_d = 0;
        for (int j = 0; j < T; ++j) {
            if (ver.fixed_col[size_t(j)]) {
                const float v = top(m);
                if (v + brk > end_s) { const int ed = int(std::find(m, m + W, v) - m); if (ed >= 0 && ed < W) { end_s = v + brk; end_j = j; end_d = ed; } }
            }
            const __m256 vstay = _mm256_set1_ps(keep[size_t(j)]), vdel = _mm256_set1_ps(lose[size_t(j)]);
            alignas(32) float t8[8] = {ver.lod[size_t(j)][0], ver.lod[size_t(j)][1], ver.lod[size_t(j)][2], ver.lod[size_t(j)][3], ver.lod[size_t(j)][4], 0, 0, 0};
            const __m256 table = _mm256_load_ps(t8);
            float carry = -1e9f;
            for (int k = 0; k < V; ++k) {
                const int d = 8 * k;
                const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w.pad.data() + j + d)));
                const __m256 here = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(m + d), vstay), _mm256_permutevar8x32_ps(table, b));
                const __m256 lost = _mm256_add_ps(_mm256_loadu_ps(m + d + 1), vdel);
                const __m256 is_lost = _mm256_cmp_ps(lost, here, _CMP_GT_OQ);
                __m256 v = _mm256_blendv_ps(here, lost, is_lost);
                if (k + 1 == V) v = _mm256_blendv_ps(v, none, past);
                const auto up = [&](__m256 x) __attribute__((target("avx2"))) { return _mm256_castps_si256(_mm256_permute2f128_ps(none, x, 0x21)); };
                __m256 p = _mm256_max_ps(v, _mm256_add_ps(_mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(v), up(v), 12)), i1));
                p = _mm256_max_ps(p, _mm256_add_ps(_mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(p), up(p), 8)), i2));
                p = _mm256_max_ps(p, _mm256_add_ps(_mm256_castsi256_ps(up(p)), i4));
                p = _mm256_max_ps(p, _mm256_add_ps(_mm256_set1_ps(carry), ramp));
                const __m256 extra = _mm256_cmp_ps(p, v, _CMP_GT_OQ);
                if (k + 1 == V) p = _mm256_blendv_ps(p, none, past);
                _mm256_storeu_ps(nx + d, p);
                const __m128 h = _mm256_extractf128_ps(p, 1);
                carry = _mm_cvtss_f32(_mm_shuffle_ps(h, h, 3));
                const __m256i t = _mm256_blendv_epi8(_mm256_and_si256(_mm256_castps_si256(is_lost), one), two, _mm256_castps_si256(extra));
                const __m128i t16 = _mm_packs_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(w.tv.data() + d), _mm_packs_epi16(t16, t16));
            }
            std::memcpy(w.tb.data() + size_t(j) * size_t(W), w.tv.data(), size_t(W));
            std::swap(m, nx);
        }
        const float best = top(m);
        int bd = int(std::find(m, m + W, best) - m);
        if (bd < 0 || bd >= W) bd = 0;
        return trace(bd, best, end_s, end_j, end_d, n, w);
    }
#endif

    using Counts = std::vector<std::array<double, 4>>;

    static void set_version_profile(Version& v, const Counts& cnt, const double bg[4], int T) {
        v.lod.assign(size_t(T), {});
        v.consensus.assign(size_t(T), 'N');
        for (int j = 0; j < T; ++j) {
            const double n = cnt[size_t(j)][0] + cnt[size_t(j)][1] + cnt[size_t(j)][2] + cnt[size_t(j)][3];
            for (int b = 0; b < 4; ++b) v.lod[size_t(j)][size_t(b)] = float(std::log2((cnt[size_t(j)][size_t(b)] + bg[b]) / (n + 1.0) / bg[b]));
            v.lod[size_t(j)][4] = 0.0f;
            const int b = int(std::max_element(cnt[size_t(j)].begin(), cnt[size_t(j)].end()) - cnt[size_t(j)].begin());
            v.consensus[size_t(j)] = (cnt[size_t(j)][size_t(b)] > 0.5 * n) ? "ACGT"[b] : 'N';
        }
    }

    static double linker_bits(const Counts& cnt, const double bg[4], int T) {
        double s = 0;
        for (int j = 0; j < T; ++j) {
            const double n = std::max(1.0, cnt[size_t(j)][0] + cnt[size_t(j)][1] + cnt[size_t(j)][2] + cnt[size_t(j)][3]);
            for (int b = 0; b < 4; ++b) if (cnt[size_t(j)][size_t(b)] > 0) s += cnt[size_t(j)][size_t(b)] / n * std::log2(cnt[size_t(j)][size_t(b)] / n / bg[b]);
        }
        return s;
    }

    static double col_bits(const Counts& cnt, int j) {
        const double t = cnt[size_t(j)][0] + cnt[size_t(j)][1] + cnt[size_t(j)][2] + cnt[size_t(j)][3];
        if (t <= 0.0) return 0.0;
        double x = 0;
        for (int b = 0; b < 4; ++b) if (cnt[size_t(j)][size_t(b)] > 0) x += cnt[size_t(j)][size_t(b)] / t * std::log2(4.0 * cnt[size_t(j)][size_t(b)] / t);
        return x;
    }

    // Joint K-component Mixture Profile-HMM EM with safe clamped per-column absence rates.
    struct MixtureState {
        std::vector<Counts> cnt;
        std::vector<double> absent;
        std::vector<int> at;
        std::vector<uint8_t> ok;
        std::vector<int> ver;
        std::vector<double> sc;
        double r_ins = 0.01, r_del = 0.01, r_brk = 0.01;
        double total_bits = 0.0;
    };

    double run_mixture_em(
        const std::vector<std::vector<uint8_t>>& q,
        const std::vector<int>& len,
        const double bg[4],
        int nt,
        MixtureState& ms,
        int max_iters = 40
    ) {
        (void)nt;
        const size_t n = q.size();
        const size_t K = ms.cnt.size();
        versions.resize(K);
        for (size_t v = 0; v < K; ++v) {
            set_version_profile(versions[v], ms.cnt[v], bg, T);
            if (versions[v].start.size() != size_t(2 * J + 1)) {
                versions[v].start.assign(size_t(2 * J + 1), float(-std::log2(double(2 * J + 1))));
            }
            versions[v].weight = float(-std::log2(double(K)));
            versions[v].carries = true;
        }
        ms.at.assign(n * size_t(T), -1);
        ms.ok.assign(n, 0);
        ms.ver.assign(n, 0);
        ms.sc.assign(n, 0.0);
        double prev = -1e300;
        for (int it = 0; it < max_iters; ++it) {
            set_rates(ms.r_ins, ms.r_del, ms.r_brk, ms.absent);
            finish_profile();
            #pragma omp parallel num_threads(nt)
            {
                Work w;
                #pragma omp for schedule(static)
                for (size_t i = 0; i < n; ++i) {
                    int bv = 0;
                    ms.sc[i] = align(q[i].data(), len[i], w, &bv);
                    std::copy(w.at.begin(), w.at.end(), ms.at.begin() + i * size_t(T));
                    ms.ok[i] = ms.sc[i] > 0.0;
                    ms.ver[i] = bv;
                }
            }
            double tot = 0.0;
            for (double s : ms.sc) tot += std::max(0.0, s);
            for (auto& c : ms.cnt) for (auto& r : c) r = {0, 0, 0, 0};
            std::vector<std::vector<double>> st(K, std::vector<double>(size_t(2 * J + 1), 1.0 / double(2 * J + 1)));
            std::vector<double> vcnt(K, 1.0);
            std::vector<double> gone(size_t(T), 0.0), span(size_t(T), 0.0);
            double ni = 1.0, nd = 1.0, nb = 1.0, nc = double(T);
            for (size_t i = 0; i < n; ++i) if (ms.ok[i]) {
                const size_t v = size_t(ms.ver[i]);
                vcnt[v] += 1.0;
                const int* a = &ms.at[i * size_t(T)];
                int first = -1, last = -1;
                for (int j = 0; j < T; ++j) if (a[j] >= 0) {
                    const uint8_t c = q[i][size_t(a[j])];
                    if (c < 4) ms.cnt[v][size_t(j)][c] += 1.0;
                    if (first < 0) {
                        first = j;
                        st[v][size_t(std::clamp(a[j] - j, -J, J) + J)] += 1.0;
                    } else {
                        if (a[j] - a[last] > j - last) ni += double((a[j] - a[last]) - (j - last));
                        if (a[j] - a[last] < j - last) nd += double((j - last) - (a[j] - a[last]));
                        for (int g = last + 1; g < j; ++g) gone[size_t(g)] += 1.0;
                        nc += double(j - last);
                    }
                    last = j;
                }
                if (first >= 0 && last > first) for (int g = first + 1; g < last; ++g) span[size_t(g)] += 1.0;
                if (last >= 0 && last + 1 < T && a[last] + 1 < len[i]) nb += 1.0;
            }
            double vtot = 0.0; for (double x : vcnt) vtot += x;
            double max_bits = 0.0;
            for (size_t v = 0; v < K; ++v) {
                versions[v].weight = float(std::log2(vcnt[v] / vtot));
                double ss = 0.0; for (double x : st[v]) ss += x;
                for (int d = 0; d < 2 * J + 1; ++d) versions[v].start[size_t(d)] = float(std::log2(st[v][size_t(d)] / ss));
                set_version_profile(versions[v], ms.cnt[v], bg, T);
                max_bits = std::max(max_bits, linker_bits(ms.cnt[v], bg, T));
            }
            // Per-column absent probabilities (only for genuine structural gaps, never subtracting below safe floor).
            ms.absent.assign(size_t(T), 0.0);
            double nd_eff = nd, nc_eff = nc;
            for (int j = 0; j < T; ++j) {
                if (span[size_t(j)] > 0.0 && gone[size_t(j)] * double(T) > span[size_t(j)]) {
                    ms.absent[size_t(j)] = gone[size_t(j)] / span[size_t(j)];
                    nd_eff = std::max(1.0, nd_eff - gone[size_t(j)]);
                    nc_eff = std::max(double(T), nc_eff - span[size_t(j)]);
                }
            }
            ms.r_ins = ni / nc_eff;
            ms.r_del = nd_eff / nc_eff;
            ms.r_brk = nb / nc_eff;
            if (K == 1) {
                const int wider = std::clamp(int(max_bits / std::log2(double(std::max(2, T)))), J, 60);
                if (wider > J) {
                    const float unseen = float(std::log2(1.0 / double(2 * J + 1) / double(n + 1)));
                    versions[0].start.insert(versions[0].start.begin(), size_t(wider - J), unseen);
                    versions[0].start.insert(versions[0].start.end(), size_t(wider - J), unseen);
                    J = wider; prev = tot; continue;
                }
            }
            ms.total_bits = tot;
            if (it >= 2 && tot <= prev * (1.0 + 1e-4)) break;
            prev = tot;
        }
        set_rates(ms.r_ins, ms.r_del, ms.r_brk, ms.absent);
        indel = std::min(ms.r_ins + ms.r_del, 0.03);
        finish_profile();
        return ms.total_bits;
    }

    // Deterministic highest-frequency 8-mer anchor over ALL residual reads (order-invariant, zero cap).
    bool seed_residual_component(
        const std::vector<std::vector<uint8_t>>& q,
        const std::vector<size_t>& res_idx,
        const std::vector<Counts>& existing_cnts,
        Counts& out_cnt
    ) const {
        constexpr int K8 = 8;
        if (res_idx.size() < 50 || T < K8) return false;
        std::vector<uint32_t> freq(1u << (2 * K8), 0);
        const size_t nr = res_idx.size();
        for (size_t idx : res_idx) {
            const auto& r = q[idx];
            const int lim = std::min(int(r.size()), T);
            uint32_t k = 0; int run = 0;
            uint32_t seen_buf[256]; int n_seen = 0;
            for (int j = 0; j < lim; ++j) {
                if (r[size_t(j)] > 3) { run = 0; continue; }
                k = ((k << 2) | r[size_t(j)]) & ((1u << (2 * K8)) - 1u);
                if (++run < K8) continue;
                bool dup = false;
                for (int s = 0; s < n_seen; ++s) if (seen_buf[s] == k) { dup = true; break; }
                if (!dup && n_seen < 256) { seen_buf[n_seen++] = k; ++freq[k]; }
            }
        }
        std::unordered_set<uint32_t> known_k;
        for (const auto& ec : existing_cnts) {
            uint32_t kw = 0; int run = 0;
            for (int j = 0; j < T; ++j) {
                if (col_bits(ec, j) <= 1.0) { run = 0; continue; }
                const int bi = int(std::max_element(ec[size_t(j)].begin(), ec[size_t(j)].end()) - ec[size_t(j)].begin());
                kw = ((kw << 2) | uint32_t(bi)) & ((1u << (2 * K8)) - 1u);
                if (++run >= K8) known_k.insert(kw);
            }
        }
        uint32_t best_k = 0, best_c = 0;
        for (uint32_t k = 0; k < freq.size(); ++k) {
            if (freq[k] > best_c && !known_k.count(k)) { best_c = freq[k]; best_k = k; }
        }
        if (best_c < 20 || best_c * 20 < nr) return false;
        std::vector<uint32_t> pos_cnt(size_t(T), 0);
        std::vector<std::pair<size_t, int>> hits;
        hits.reserve(nr);
        for (size_t idx : res_idx) {
            const auto& r = q[idx];
            const int lim = std::min(int(r.size()), T);
            uint32_t k = 0; int run = 0;
            for (int j = 0; j < lim; ++j) {
                if (r[size_t(j)] > 3) { run = 0; continue; }
                k = ((k << 2) | r[size_t(j)]) & ((1u << (2 * K8)) - 1u);
                if (++run >= K8 && k == best_k) {
                    const int p0 = j + 1 - K8;
                    ++pos_cnt[size_t(p0)];
                    hits.push_back({idx, p0});
                    break;
                }
            }
        }
        if (hits.size() < 20) return false;
        const int mode_p = int(std::max_element(pos_cnt.begin(), pos_cnt.end()) - pos_cnt.begin());
        Counts raw(size_t(T), {0, 0, 0, 0});
        for (const auto& [idx, p0] : hits) {
            const int sh = mode_p - p0;
            const auto& r = q[idx];
            for (int j = 0; j < int(r.size()); ++j) {
                const int col = j + sh;
                if (col >= 0 && col < T && r[size_t(j)] < 4) raw[size_t(col)][r[size_t(j)]] += 1.0;
            }
        }
        const Counts& ref_cnt = existing_cnts[0];
        std::vector<uint8_t> ref_fix(size_t(T), 0), raw_fix(size_t(T), 0);
        std::vector<int8_t> ref_b(size_t(T), -1), raw_b(size_t(T), -1);
        for (int j = 0; j < T; ++j) {
            if (col_bits(ref_cnt, j) > 1.0) {
                ref_fix[size_t(j)] = 1;
                ref_b[size_t(j)] = int8_t(std::max_element(ref_cnt[size_t(j)].begin(), ref_cnt[size_t(j)].end()) - ref_cnt[size_t(j)].begin());
            }
            if (col_bits(raw, j) > 1.0) {
                raw_fix[size_t(j)] = 1;
                raw_b[size_t(j)] = int8_t(std::max_element(raw[size_t(j)].begin(), raw[size_t(j)].end()) - raw[size_t(j)].begin());
            }
        }
        auto score_shift = [&](int d) -> std::pair<int, int> {
            int st = 0, bm = 0;
            for (int j = std::max(0, -d); j < std::min(T, T - d); ++j) {
                if (ref_fix[size_t(j)] == raw_fix[size_t(j + d)]) ++st;
                if (ref_b[size_t(j)] >= 0 && ref_b[size_t(j)] == raw_b[size_t(j + d)]) ++bm;
            }
            return {st, bm};
        };
        int best_by = 0;
        auto best_sc = score_shift(0);
        for (int far = 1; far <= J; ++far) {
            for (int d : {far, -far}) {
                const auto sc = score_shift(d);
                if (sc > best_sc) { best_sc = sc; best_by = d; }
            }
        }
        out_cnt.assign(size_t(T), {0, 0, 0, 0});
        for (int j = std::max(0, -best_by); j < std::min(T, T - best_by); ++j) out_cnt[size_t(j)] = raw[size_t(j + best_by)];
        return true;
    }

    bool fit(const std::vector<std::string>& reads, int nt, std::string* why = nullptr, const std::vector<std::string>* mates = nullptr, bool whole = true) {
        auto fail = [&](const char* m) { if (why) *why = m; return false; };
        const size_t n = reads.size();
        if (n < 200) return fail("too few reads");
        std::vector<int> len(n);
        for (size_t i = 0; i < n; ++i) len[i] = int(reads[i].size());
        std::vector<int> sl = len;
        std::sort(sl.begin(), sl.end());
        const int med_l = sl[n / 2], q75_l = sl[3 * n / 4], q87_l = sl[7 * n / 8];
        T = std::min((q75_l >= med_l + 2 && q75_l == q87_l) ? q75_l : med_l, 250);
        if (T < 12) return fail("short read");

        std::vector<std::vector<uint8_t>> q(n);
        double bgc[4] = {1, 1, 1, 1};
        Counts cnt0(size_t(T), {0, 0, 0, 0});
        for (size_t i = 0; i < n; ++i) {
            q[i].resize(size_t(len[i]));
            for (int j = 0; j < len[i]; ++j) {
                const uint8_t c = q[i][size_t(j)] = code(reads[i][size_t(j)]);
                if (c < 4) { bgc[c] += 1.0; if (j < T) cnt0[size_t(j)][c] += 1.0; }
            }
        }
        const double bt = bgc[0] + bgc[1] + bgc[2] + bgc[3];
        double bg[4]; for (int b = 0; b < 4; ++b) bg[b] = bgc[b] / bt;

        // Step 1: Fit K=1 profile-HMM (with safe per-column absence probabilities).
        MixtureState ms;
        ms.r_ins = 1.0 / double(T); ms.r_del = 1.0 / double(T); ms.r_brk = 1.0 / double(T);
        ms.cnt.assign(1, cnt0);
        const double bits0 = linker_bits(cnt0, bg, T);
        J = std::clamp(int(bits0 / -std::log2(ms.r_ins)), 1, 60);
        versions.clear();
        cls.clear();
        run_mixture_em(q, len, bg, nt, ms, 50);

        // Trim behind a primer oligo-dT / poly(A) homopolymer run (>= 12 bp) where reads slip out of phase.
        if (whole && !versions.empty()) {
            const std::string& cons0 = versions[0].consensus;
            for (int j = 0, run = 0; j < T; ++j) {
                run = (cons0[size_t(j)] == 'T' || cons0[size_t(j)] == 'A')
                    ? (run && cons0[size_t(j)] == cons0[size_t(j - 1)] ? run + 1 : 1) : 0;
                if (run < OLIGO_DT) continue;
                const int from = j + 1 - run;
                if (from < 12) break;
                std::vector<std::string> head(n);
                for (size_t i = 0; i < n; ++i) head[i] = reads[i].substr(0, size_t(from));
                return fit(head, nt, why, mates, false);
            }
        }

        // Step 2: Pure MDL mixture selection (K -> K+1 up to MAX_VERSIONS=4).
        const double comp_cost = 1.5 * double(T) * std::log2(double(n));
        auto conserved_disagree = [&](const Counts& a, const Counts& b) -> int {
            int dis = 0;
            for (int j = 0; j < T; ++j) {
                if (col_bits(a, j) > 1.5 && col_bits(b, j) > 1.5) {
                    const int ba = int(std::max_element(a[size_t(j)].begin(), a[size_t(j)].end()) - a[size_t(j)].begin());
                    const int bb = int(std::max_element(b[size_t(j)].begin(), b[size_t(j)].end()) - b[size_t(j)].begin());
                    if (ba != bb) ++dis;
                }
            }
            return dis;
        };
        auto affine_block_bits = [&](const MixtureState& mstate) -> double {
            double sum_h = 0.0, max_h = 0.0;
            size_t n_ok = 0;
            for (size_t i = 0; i < n; ++i) n_ok += mstate.ok[i];
            for (double a : mstate.absent) {
                if (a > 0.0 && a < 1.0) {
                    const double h = -(a * std::log2(a) + (1.0 - a) * std::log2(1.0 - a));
                    sum_h += h;
                    if (h > max_h) max_h = h;
                }
            }
            return mstate.total_bits + double(n_ok) * (double(placements) + std::max(0.0, sum_h - max_h));
        };

        double cur_mdl = affine_block_bits(ms) - comp_cost;
        std::vector<uint8_t> split_tried(MAX_VERSIONS, 0);
        while (versions.size() < MAX_VERSIONS) {
            std::vector<size_t> res_idx;
            res_idx.reserve(n / 2);
            for (size_t i = 0; i < n; ++i) if (!ms.ok[i]) res_idx.push_back(i);
            bool from_unexplained = (double(res_idx.size()) * double(T) > 2.0 * comp_cost);
            int split_v = -1;
            if (!from_unexplained) {
                const size_t Kcur = versions.size();
                double worst_mean = 1e18;
                for (size_t v = 0; v < Kcur; ++v) {
                    if (split_tried[v]) continue;
                    double sum_s = 0.0; size_t cnt_v = 0;
                    for (size_t i = 0; i < n; ++i) if (ms.ok[i] && size_t(ms.ver[i]) == v) { sum_s += ms.sc[i]; ++cnt_v; }
                    if (cnt_v < 100) continue;
                    const double mn = sum_s / double(cnt_v);
                    if (mn < worst_mean) { worst_mean = mn; split_v = int(v); }
                }
                if (split_v < 0) break;
                split_tried[size_t(split_v)] = 1;
                std::vector<double> scs;
                scs.reserve(n);
                for (size_t i = 0; i < n; ++i) if (ms.ok[i] && size_t(ms.ver[i]) == size_t(split_v)) scs.push_back(ms.sc[i]);
                std::nth_element(scs.begin(), scs.begin() + long(scs.size() / 2), scs.end());
                const double med = scs[scs.size() / 2];
                res_idx.clear();
                for (size_t i = 0; i < n; ++i) if (ms.ok[i] && size_t(ms.ver[i]) == size_t(split_v) && ms.sc[i] <= med) res_idx.push_back(i);
            }
            Counts seed_c;
            if (!seed_residual_component(q, res_idx, ms.cnt, seed_c)) {
                if (from_unexplained) break;
                continue;
            }
            const auto saved_versions = versions;
            const auto saved_ms = ms;
            const int saved_J = J;
            const size_t k_old = saved_versions.size();
            ms.cnt.push_back(std::move(seed_c));
            const double k2_bits = run_mixture_em(q, len, bg, nt, ms, 30);
            (void)k2_bits;
            size_t ok_k2 = 0; for (size_t i = 0; i < n; ++i) ok_k2 += ms.ok[i];
            const double k2_mdl = ms.total_bits + double(ok_k2) * double(placements) - comp_cost * double(versions.size());

            size_t newly_explained = 0;
            for (size_t i = 0; i < n; ++i) if (!saved_ms.ok[i] && ms.ok[i]) ++newly_explained;
            bool distinct_linker = (double(newly_explained) * double(T) > comp_cost);
            if (!distinct_linker) {
                distinct_linker = true;
                for (size_t v = 0; v < k_old; ++v) {
                    if (conserved_disagree(ms.cnt[v], ms.cnt[k_old]) < 4) { distinct_linker = false; break; }
                }
            }

            if (k_old == 1 && k2_mdl > cur_mdl && distinct_linker) {
                const auto best_k2_versions = versions;
                const auto best_k2_ms = ms;
                const int best_k2_J = J;
                const double lb0 = linker_bits(best_k2_ms.cnt[0], bg, T);
                const double lb1 = linker_bits(best_k2_ms.cnt[1], bg, T);
                const size_t dom = (lb1 > lb0) ? 1 : 0;
                MixtureState ms1;
                ms1.cnt.assign(1, best_k2_ms.cnt[dom]);
                ms1.r_ins = 1.0 / double(T); ms1.r_del = 1.0 / double(T); ms1.r_brk = 1.0 / double(T);
                run_mixture_em(q, len, bg, nt, ms1, 30);
                const double k1s_mdl = affine_block_bits(ms1) - comp_cost;
                if (k1s_mdl >= k2_mdl) {
                    ms = std::move(ms1);
                    cur_mdl = k1s_mdl;
                    break;
                }
                versions = best_k2_versions;
                ms = best_k2_ms;
                J = best_k2_J;
                set_rates(ms.r_ins, ms.r_del, ms.r_brk, ms.absent);
                finish_profile();
                cur_mdl = k2_mdl;
                std::fill(split_tried.begin(), split_tried.end(), 0);
            } else if (k2_mdl > cur_mdl && distinct_linker) {
                cur_mdl = k2_mdl;
                std::fill(split_tried.begin(), split_tried.end(), 0);
            } else {
                versions = saved_versions;
                ms = saved_ms;
                J = saved_J;
                set_rates(ms.r_ins, ms.r_del, ms.r_brk, ms.absent);
                finish_profile();
                if (from_unexplained) break;
            }
        }

        // Step 3: Unified column classification & barcode-part discovery across component mask groups.
        const size_t K = versions.size();
        auto eval_group = [&](const std::vector<uint8_t>& active, LinkedLayout& cand, std::string* cwhy) -> bool {
            cand = *this;
            for (size_t v = 0; v < K; ++v) cand.versions[v].carries = active[v] != 0;
            return cand.classify_and_learn(q, ms, active, nt, mates, cwhy);
        };

        if (K == 1) {
            return classify_and_learn(q, ms, std::vector<uint8_t>{1}, nt, mates, why);
        }

        // Group components with matching fixed-column layout (Jaccard >= 0.5) so two-version linker kits pool
        // their barcode evidence cleanly, while distinct-architecture contaminants (e.g. primer dimers) stay separate.
        std::vector<std::vector<uint8_t>> masks;
        std::set<uint32_t> seen_masks;
        std::vector<size_t> v_ord(K);
        std::vector<size_t> v_sz(K, 0);
        for (size_t i = 0; i < n; ++i) if (ms.ok[i]) ++v_sz[size_t(ms.ver[i])];
        for (size_t v = 0; v < K; ++v) v_ord[v] = v;
        std::stable_sort(v_ord.begin(), v_ord.end(), [&](size_t a, size_t b) { return v_sz[a] > v_sz[b]; });
        for (size_t lead : v_ord) {
            if (v_sz[lead] * 20 < n) continue;
            {
                std::vector<uint8_t> solo(K, 0);
                solo[lead] = 1;
                if (seen_masks.insert(1u << lead).second) masks.push_back(std::move(solo));
            }
            std::vector<uint8_t> grp(K, 0);
            uint32_t bits_m = 0;
            for (size_t v = 0; v < K; ++v) {
                int both_f = 0, any_f = 0, var_lead = 0, var_overwrite = 0;
                for (int j = 0; j < T; ++j) {
                    const bool fa = col_bits(ms.cnt[lead], j) > 1.0;
                    const bool fb = col_bits(ms.cnt[v], j) > 1.0;
                    both_f += (fa && fb);
                    any_f += (fa || fb);
                    if (!fa) { ++var_lead; if (fb) ++var_overwrite; }
                }
                if (v == lead || (any_f > 0 && 2 * both_f >= any_f && var_overwrite * 4 <= var_lead)) { grp[v] = 1; bits_m |= (1u << v); }
            }
            if (seen_masks.insert(bits_m).second) masks.push_back(std::move(grp));
        }

        bool found_any = false;
        LinkedLayout best;
        std::string last_err = "no template";
        for (const auto& grp : masks) {
            LinkedLayout cand;
            std::string cwhy;
            if (eval_group(grp, cand, &cwhy)) {
                if (!found_any || cand.parts.size() > best.parts.size() || (cand.parts.size() == best.parts.size() && cand.n_read > best.n_read)) {
                    best = std::move(cand);
                    found_any = true;
                }
            } else if (!cwhy.empty()) {
                last_err = cwhy;
            }
        }
        if (!found_any) return fail(last_err.c_str());
        *this = std::move(best);
        return true;
    }

    bool classify_and_learn(
        const std::vector<std::vector<uint8_t>>& q,
        const MixtureState& ms,
        const std::vector<uint8_t>& active,
        int nt,
        const std::vector<std::string>* mates,
        std::string* why
    ) {
        (void)nt;
        auto fail = [&](const char* m) { if (why) *why = m; return false; };
        const size_t n = q.size();
        const size_t K = versions.size();
        // Pool column counts across active components for variable-column linkage, and keep per-component fixed check.
        Counts cnt(size_t(T), {0, 0, 0, 0});
        for (size_t v = 0; v < K; ++v) if (active[v]) {
            for (int j = 0; j < T; ++j) for (int b = 0; b < 4; ++b) cnt[size_t(j)][size_t(b)] += ms.cnt[v][size_t(j)][size_t(b)];
        }
        // For multi-version linkers (e.g. 2 different linker sequences at the same columns), a column is constant
        // if it is constant within EACH active component (mean within-component bits > 1.0)!
        std::vector<double> col_info(size_t(T), 0.0);
        for (int j = 0; j < T; ++j) {
            double wsum = 0.0, isum = 0.0;
            for (size_t v = 0; v < K; ++v) if (active[v]) {
                const double t = ms.cnt[v][size_t(j)][0] + ms.cnt[v][size_t(j)][1] + ms.cnt[v][size_t(j)][2] + ms.cnt[v][size_t(j)][3];
                if (t > 0.0) { wsum += t; isum += t * col_bits(ms.cnt[v], j); }
            }
            col_info[size_t(j)] = wsum > 0.0 ? (isum / wsum) : 0.0;
        }
        auto constant = [&](int j) { return col_info[size_t(j)] > 1.0; };

        std::vector<size_t> use;
        use.reserve(n);
        for (size_t i = 0; i < n; ++i) if (ms.ok[i] && active[size_t(ms.ver[i])]) use.push_back(i);
        n_fit = use.size();
        if (K == 1 && 2 * use.size() <= n) return fail("no template");
        if (use.size() < 200 || use.size() * 4 < n) return fail("no template");

        const size_t m = use.size();
        std::vector<uint8_t> C(m * size_t(T), 4);
        for (size_t u = 0; u < m; ++u) {
            for (int j = 0; j < T; ++j) {
                const int p = ms.at[use[u] * size_t(T) + size_t(j)];
                if (p >= 0) C[u * size_t(T) + size_t(j)] = q[use[u]][size_t(p)];
            }
        }
        std::vector<double> fmax(size_t(T), 0.0), chance(size_t(T), 0.0);
        for (int j = 0; j < T; ++j) {
            const double t = std::max(1.0, cnt[size_t(j)][0] + cnt[size_t(j)][1] + cnt[size_t(j)][2] + cnt[size_t(j)][3]);
            int bi = 0;
            for (int b = 0; b < 4; ++b) {
                const double f = cnt[size_t(j)][size_t(b)] / t;
                chance[size_t(j)] += f * f;
                if (cnt[size_t(j)][size_t(b)] > cnt[size_t(j)][size_t(bi)]) bi = b;
            }
            fmax[size_t(j)] = cnt[size_t(j)][size_t(bi)] / t;
        }
        std::vector<int> freec;
        std::vector<uint8_t> is_free(size_t(T), 0);
        for (int j = 0; j < T; ++j) if (!constant(j) && fmax[size_t(j)] <= 0.5) { freec.push_back(j); is_free[size_t(j)] = 1; }

        linkage.assign(size_t(T), 0.0);
        std::vector<double> gain(size_t(T), 0.0);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
        for (int c = 0; c < T; ++c) {
            if (constant(c)) continue;
            std::vector<uint32_t> last;
            for (int w = 5; w <= 9; ++w) for (int lo = std::max(0, c - 2 * w); lo + w <= T && lo <= c + w; ++lo) {
                int col[9], k = 0, nf = 0;
                for (int j = lo; j < lo + w; ++j) { nf += is_free[size_t(j)]; if (j != c) col[k++] = j; }
                if (nf < 3 || !is_free[size_t(lo)] || !is_free[size_t(lo + w - 1)]) continue;
                last.assign(size_t(1) << (2 * k), UINT32_MAX);
                double same = 0, pairs = 0, seen[4] = {0, 0, 0, 0};
                for (size_t u = 0; u < m; ++u) {
                    const uint8_t* y = &C[u * size_t(T)];
                    if (y[c] > 3) continue;
                    uint32_t h = 0; bool good = true;
                    for (int x = 0; x < k; ++x) { if (y[col[x]] > 3) { good = false; break; } h = h * 4 + y[col[x]]; }
                    if (!good) continue;
                    const uint32_t before = last[h]; last[h] = uint32_t(u);
                    if (before == UINT32_MAX) continue;
                    const uint8_t* x = &C[size_t(before) * size_t(T)];
                    double ag = 0, nn = 0, ch = 0;
                    for (int j : freec) if (j != c && (j < lo || j >= lo + w) && x[j] < 4 && y[j] < 4) { nn += 1; ag += x[j] == y[j]; ch += chance[size_t(j)]; }
                    if (nn == 0 || ag >= 0.75 * nn + 0.25 * ch) continue;
                    if (x[c] > 3) continue;
                    pairs += 1; same += x[c] == y[c]; seen[x[c]] += 0.5; seen[y[c]] += 0.5;
                }
                if (pairs < 2) continue;
                const double p = same / pairs, low = p - Z * std::sqrt(std::max(p * (1.0 - p), 1.0 / pairs) / pairs);
                double by_chance = 0; for (double f : seen) by_chance += (f / pairs) * (f / pairs);
                if (by_chance >= 1.0) continue;
                linkage[size_t(c)] = std::max(linkage[size_t(c)], (low - by_chance) / (1.0 - by_chance));
                gain[size_t(c)] = std::max(gain[size_t(c)], (low - by_chance) / 0.75);
            }
        }

        cls.assign(size_t(T), 0);
        for (int j = 0; j < T; ++j) {
            if (linkage[size_t(j)] > 0.5) cls[size_t(j)] = 1;
            else if (!constant(j)) cls[size_t(j)] = fmax[size_t(j)] <= 0.5 ? 2 : 3;
        }
        const auto piece = [&](int j, int step) { int n1 = 0; for (; j >= 0 && j < T && linkage[size_t(j)] > 0.5; j += step) ++n1; return n1; };
        for (int j = 1; j + 1 < T; ++j) if (cls[size_t(j)] != 1) {
            const int l = piece(j - 1, -1), r = piece(j + 1, 1);
            if (l && r && std::min(l, r) < 4) cls[size_t(j)] = 1;
        }
        auto runs = [&](int v) {
            std::vector<std::pair<int, int>> o;
            for (int j = 0; j < T;) { int e = j; while (e < T && cls[size_t(e)] == v) ++e; if (e - j >= 4) o.push_back({j, e}); j = std::max(e, j + 1); }
            return o;
        };
        parts.clear(); ua = ub = 0;
        for (auto [x, y] : runs(1)) {
            while (x < y && gain[size_t(x)] <= 0.5) { cls[size_t(x)] = constant(x) ? 0 : 3; ++x; }
            while (y > x && gain[size_t(y - 1)] <= 0.5) { --y; cls[size_t(y)] = constant(y) ? 0 : 3; }
            if (y - x >= 4) { Part p; p.a = x; p.b = y; parts.push_back(std::move(p)); }
        }
        finish_profile();

        // Substitution matrix from constant linker columns of active components.
        double sc[4][4], mt = 0, mm = 0;
        for (auto& r : sc) for (double& x : r) x = 0.25;
        for (size_t v = 0; v < K; ++v) if (active[v]) {
            for (int j = 0; j < T; ++j) if (versions[v].fixed_col[size_t(j)]) {
                const uint8_t c = code(versions[v].consensus[size_t(j)]);
                if (c < 4) for (int b = 0; b < 4; ++b) sc[c][b] += ms.cnt[v][size_t(j)][size_t(b)];
            }
        }
        for (int a = 0; a < 4; ++a) {
            double t = 0; for (int b = 0; b < 4; ++b) t += sc[a][b];
            for (int b = 0; b < 4; ++b) { sub[a][b] = sc[a][b] / t; if (b != a) mm += sc[a][b]; }
            mt += t;
        }
        err = mm / mt;

        {
            std::vector<Part> keep_p;
            for (auto& p : parts) {
                if (learn_wells(p, C, m, q, ms.at, ms.ver, use)) keep_p.push_back(std::move(p));
                else for (int j = p.a; j < p.b; ++j) cls[size_t(j)] = constant(j) ? 0 : 3;
            }
            parts.swap(keep_p);
        }
        if (parts.size() < 2 || parts.size() > 16) return fail("fewer than two barcode parts");

        for (int j = 0; j < T; ++j) {
            if (cls[size_t(j)] == 1 && std::none_of(parts.begin(), parts.end(), [&](const Part& p) { return j >= p.a && j < p.b; })) {
                cls[size_t(j)] = constant(j) ? 0 : 3;
            }
        }
        auto varies = runs(2);
        if (!parts.empty()) {
            const int from = parts.back().b;
            int e = from, n2 = 0;
            while (e < T && cls[size_t(e)] >= 2) n2 += cls[size_t(e++)] == 2;
            if (n2 >= 4) varies.push_back({from, e});
        }
        int best_u = 0;
        for (auto [x, y] : varies) {
            bool touch = false; for (auto& p : parts) touch |= (p.b == x || p.a == y);
            const bool inside = x > parts.front().a && y < parts.back().b;
            const int rank = (touch ? 2000 : inside ? 1000 : 0) + std::min(y - x, 900);
            if (rank >= 1000 && rank > best_u && y - x <= 24) { best_u = rank; ua = x; ub = y; }
        }

        size_t from = 0, best_n = 0;
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            if (pi > 0) {
                int held = 0, stray = 0; double found = 0;
                for (int j = parts[pi - 1].b; j < parts[pi].a; ++j) if (j < ua || j >= ub) {
                    const bool is_f = constant(j);
                    (is_f ? held : stray) += 1;
                    if (is_f) found += col_info[size_t(j)];
                }
                if (held <= stray || found <= std::log2(double(T))) from = pi;
            }
            if (pi + 1 - from > best_n) best_n = pi + 1 - from;
        }
        if (best_n < 2) return fail("no linker between parts");
        if (best_n < parts.size()) return fail("parts not all joined by linkers");

        finish_profile();
        std::vector<int> well; std::vector<uint64_t> umi;
        n_read = decode_pilot(q, nt, well, umi);
        if (mates && transcript_part(well, *mates) >= 0) return fail("a part follows the transcript, not the cell");
        if (!names_cells(well, umi)) return fail("parts do not name cells together");
        find_partners(well, umi);
        return true;
    }

    size_t decode_pilot(const std::vector<std::vector<uint8_t>>& q, int nt, std::vector<int>& well, std::vector<uint64_t>& umi) const {
        (void)nt;
        const size_t n = q.size(), P = parts.size();
        well.assign(n * P, -1); umi.assign(n, 0);
        size_t ok_n = 0;
        #pragma omp parallel num_threads(nt) reduction(+:ok_n)
        {
            Work w; std::vector<uint8_t> buf; std::string s; int wl[16], u0, u1;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                s.resize(q[i].size()); for (size_t j = 0; j < s.size(); ++j) s[j] = "ACGTN"[q[i][j]];
                if (!decode(s.data(), int(s.size()), w, buf, wl, u0, u1)) continue;
                ++ok_n;
                for (size_t x = 0; x < P; ++x) well[i * P + x] = wl[x];
                uint64_t h = 1469598103934665603ULL; for (int j = u0; j < u1; ++j) h = (h ^ uint8_t(s[size_t(j)])) * 1099511628211ULL;
                umi[i] = u1 > u0 ? h : i;
            }
        }
        return ok_n;
    }

    size_t readable(const std::vector<std::string>& reads, int nt) const {
        (void)nt;
        size_t k = 0;
        #pragma omp parallel num_threads(nt) reduction(+:k)
        {
            Work w; std::vector<uint8_t> buf; int wl[16], u0, u1;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < reads.size(); ++i) {
                if (decode(reads[i].data(), int(reads[i].size()), w, buf, wl, u0, u1)) ++k;
            }
        }
        return k;
    }

    int transcript_part(const std::vector<int>& well, const std::vector<std::string>& mates) {
        const size_t P = parts.size(), n = std::min(well.size() / P, mates.size());
        constexpr int K = 16;
        std::vector<uint32_t> word(n, 0); std::vector<uint8_t> has(n, 0);
        for (size_t i = 0; i < n; ++i) if (well[i * P] >= 0) {
            uint32_t w = 0; int run = 0; uint64_t low = UINT64_MAX;
            for (char ch : mates[i]) {
                const uint8_t c = code(ch); if (c > 3) { run = 0; continue; }
                w = (w << 2) | c; if (++run < K) continue;
                uint64_t h = (w ^ (uint64_t(w) << 32)) * 0x9e3779b97f4a7c15ULL; h ^= h >> 29;
                if (h < low) { low = h; word[i] = w; has[i] = 1; }
            }
        }
        follows.assign(P, 0.0);
        int found = -1;
        for (size_t x = 0; x < P; ++x) {
            std::unordered_map<uint32_t, size_t> last; std::vector<double> f(parts[x].wells.size(), 0);
            double pairs = 0, same = 0;
            for (size_t i = 0; i < n; ++i) if (has[i]) {
                auto [it, first] = last.emplace(word[i], i);
                if (first) continue;
                const size_t j = it->second; it->second = i;
                bool other_cell = false; for (size_t y = 0; y < P; ++y) other_cell |= y != x && well[i * P + y] != well[j * P + y];
                if (!other_cell) continue;
                pairs += 1; same += well[i * P + x] == well[j * P + x];
                f[size_t(well[i * P + x])] += 0.5; f[size_t(well[j * P + x])] += 0.5;
            }
            if (pairs < 2) continue;
            double by_chance = 0;
            for (double v : f) by_chance += (v / pairs) * (v / pairs);
            if (by_chance >= 1.0) continue;
            const double pr = same / pairs, low = pr - Z * std::sqrt(std::max(pr * (1.0 - pr), 1.0 / pairs) / pairs);
            follows[x] = (pr - by_chance) / (1.0 - by_chance);
            if ((low - by_chance) / (1.0 - by_chance) > 0 && follows[x] > 0.5 && (found < 0 || follows[x] > follows[size_t(found)])) found = int(x);
        }
        return found;
    }

    bool names_cells(const std::vector<int>& well, const std::vector<uint64_t>& umi) const {
        const size_t P = parts.size(), n = umi.size();
        std::vector<size_t> row; std::unordered_set<uint64_t> seen;
        auto key = [&](size_t i, uint32_t set) {
            uint64_t h = 1469598103934665603ULL;
            for (size_t x = 0; x < P; ++x) if (set >> x & 1) h = (h ^ uint64_t(well[i * P + x] + 1)) * 1099511628211ULL + x;
            return h;
        };
        const uint32_t every = (1u << P) - 1;
        for (size_t i = 0; i < n; ++i) if (well[i * P] >= 0 && seen.insert(key(i, every) * 31 + umi[i]).second) row.push_back(i);
        auto agree = [&](uint32_t set) {
            std::unordered_map<uint64_t, double> c; for (size_t i : row) c[key(i, set)] += 1;
            double t = 0; for (auto& [k, v] : c) t += v * (v - 1) / 2;
            return t;
        };
        const double all = 0.5 * double(row.size()) * (double(row.size()) - 1), both = agree(every);
        for (uint32_t set = 1; set < every; set += 2) {
            const double by_chance = agree(set) * agree(every ^ set) / std::max(1.0, all);
            if (both - Z * std::sqrt(both) <= 2 * by_chance) return false;
        }
        return true;
    }

    template <class At> bool placed(const Part& p, At at) const {
        int k = 0; for (int j = p.a; j < p.b; ++j) k += at(j) >= 0;
        return 2 * k > p.b - p.a;
    }
    template <class At> void anchored_v(const Version& ver, const Part& p, At at, int& l, int& r) const {
        l = r = -1;
        for (int j = p.a - 1; j >= 0; --j) if (ver.fixed_col[size_t(j)] && at(j) >= 0) { l = at(j) + (p.a - j); break; }
        for (int j = p.b; j < T; ++j) if (ver.fixed_col[size_t(j)] && at(j) >= 0) { r = at(j) - (j - p.b); break; }
    }

    bool learn_wells(
        Part& p, const std::vector<uint8_t>& C, size_t m,
        const std::vector<std::vector<uint8_t>>& q, const std::vector<int>& at,
        const std::vector<int>& ver, const std::vector<size_t>& use
    ) {
        const int L = p.b - p.a;
        if (L > 24) return false;
        std::unordered_map<uint64_t, double> cn; double tot = 0;
        std::unordered_set<uint64_t> seen;
        std::vector<int> other; for (int j = 0; j < T; ++j) if ((j < p.a || j >= p.b) && cls[size_t(j)] != 0) other.push_back(j);
        for (size_t u = 0; u < m; ++u) {
            const size_t ri = use[u];
            const std::vector<uint8_t>& read = q[ri];
            const int* pos = &at[ri * size_t(T)];
            const Version& vref = versions[size_t(ver[ri])];
            if (!placed(p, [&](int j) { return pos[j]; })) continue;
            int l, e; anchored_v(vref, p, [&](int j) { return pos[j]; }, l, e);
            if (l < 0) l = e - L;
            if (e < 0) e = l + L;
            if (e - l != L || l < 0 || e > int(read.size())) continue;
            const uint8_t* r = &read[size_t(l)];
            uint64_t k = 1; bool good = true;
            for (int j = 0; j < L; ++j) { if (r[j] > 3) { good = false; break; } k = (k << 2) | r[j]; }
            if (!good) continue;
            uint64_t h = k * 0x9e3779b97f4a7c15ULL;
            for (int j : other) h = (h ^ C[u * size_t(T) + size_t(j)]) * 0x100000001b3ULL;
            if (!seen.insert(h).second) continue;
            cn[k] += 1; tot += 1;
        }
        std::vector<std::pair<uint64_t, double>> v(cn.begin(), cn.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
        auto str = [&](uint64_t k) { std::string x(size_t(L), 'A'); for (int j = 0; j < L; ++j) x[size_t(j)] = "ACGT"[(k >> (2 * (L - 1 - j))) & 3]; return x; };
        auto spill = [&](const std::string& w, const std::string& x) {
            double pre[3][32], suf[3][32];
            for (int s = 0; s < 3; ++s) {
                auto qq = [&](int j) { const int i = j + s - 1; return (i < 0 || i >= L) ? 0.25 : sub[code(w[size_t(i)])][code(x[size_t(j)])]; };
                pre[s][0] = 1; for (int j = 0; j < L; ++j) pre[s][j + 1] = pre[s][j] * qq(j);
                suf[s][L] = 1; for (int j = L; j-- > 0;) suf[s][j] = suf[s][j + 1] * qq(j);
            }
            double qq = pre[1][L];
            for (int j = 0; j < L; ++j) qq += 0.5 * indel * (pre[1][j] * suf[2][j] + pre[1][j + 1] * suf[0][j + 1] + pre[2][j] * suf[1][j + 1] + pre[0][j + 1] * suf[1][j + 1]);
            return qq;
        };
        double left = tot; const double tests = double(v.size()), space = std::pow(4.0, L);
        for (const auto& [k, c] : v) {
            if (c < 2) break;
            const std::string x = str(k);
            double lam = left / space;
            for (const Well& w : p.wells) lam += w.count * spill(w.seq, x);
            if (pois_upper(c, lam) * tests > 0.01) continue;
            Well w; w.seq = x; w.count = c; p.wells.push_back(w); left -= c;
        }
        build_table(p);
        return p.wells.size() >= 2 && left < 0.5 * tot;
    }

    static double pois_upper(double c, double lam) {
        if (lam <= 0) return 0;
        if (c <= lam) return 1;
        double lt = -lam + c * std::log(lam) - std::lgamma(c + 1), t = 1, s = 1;
        for (int i = 1; i < 2000; ++i) { t *= lam / (c + i); s += t; if (t < 1e-12 * s) break; }
        return std::min(1.0, std::exp(lt) * s);
    }
    static double log_pois_upper(double c, double lam) {
        if (lam <= 0) return -1e300;
        if (c <= lam) return 0;
        double t = 1, s = 1;
        for (int i = 1; i < 2000; ++i) { t *= lam / (c + i); s += t; if (t < 1e-12 * s) break; }
        return std::min(0.0, -lam + c * std::log(lam) - std::lgamma(c + 1) + std::log(s));
    }

    void build_table(Part& p) const {
        p.table.clear(); p.exact.clear();
        for (int i = 0; i < int(p.wells.size()); ++i) { uint64_t k; if (pack(p.wells[size_t(i)].seq.data(), int(p.wells[size_t(i)].seq.size()), k)) p.exact.emplace(k, i); }
        double tot = 0; for (auto& w : p.wells) tot += w.count;
        std::unordered_map<uint64_t, std::vector<std::pair<int, double>>> all;
        for (int i = 0; i < int(p.wells.size()); ++i) {
            const std::string& s = p.wells[size_t(i)].seq; const int L = int(s.size());
            const double pr = p.wells[size_t(i)].count / tot;
            std::unordered_map<uint64_t, double> mine; uint64_t k;
            auto add = [&](const std::string& x, double q) { if (pack(x.data(), int(x.size()), k)) mine[k] += pr * q; };
            double q0 = std::max(1e-9, 1.0 - indel * double(L));
            for (char c : s) q0 *= sub[code(c)][code(c)];
            add(s, q0);
            for (int j = 0; j < L; ++j) for (char b : {'A', 'C', 'G', 'T'}) if (b != s[size_t(j)]) { std::string x = s; x[size_t(j)] = b; add(x, q0 * sub[code(s[size_t(j)])][code(b)] / sub[code(s[size_t(j)])][code(s[size_t(j)])]); }
            for (int j = 0; j < L; ++j) add(s.substr(0, size_t(j)) + s.substr(size_t(j + 1)), indel / 2.0);
            for (int j = 0; j <= L; ++j) for (char b : {'A', 'C', 'G', 'T'}) add(s.substr(0, size_t(j)) + b + s.substr(size_t(j)), indel / 8.0);
            for (auto& [kk, q] : mine) all[kk].push_back({i, q});
        }
        for (auto& [k, v] : all) {
            Hit h; double sum = 0, best = -1;
            for (auto& [i, q] : v) { sum += q; if (q > best || (q == best && i < h.well)) { best = q; h.well = i; } }
            if (h.well >= 0 && std::isfinite(best) && std::isfinite(sum) && best > 0.0 && best > 0.5 * sum) {
                h.cost = float(-std::log2(best)); h.other = float(std::max(0.0, sum - best));
                if (std::isfinite(h.cost) && std::isfinite(h.other)) p.table.emplace(k, h);
            }
        }
    }

    bool decode(const char* s, int n, Work& w, std::vector<uint8_t>& buf, int* well, int& u0, int& u1) const {
        if (versions.empty()) return false;
        // Fast exact in-phase check when all components carry parts (single-kit or multi-version linker kit).
        bool all_carry = true;
        for (const auto& v : versions) if (!v.carries) { all_carry = false; break; }
        if (all_carry) {
            bool all = n >= T; uint64_t k;
            for (size_t pi = 0; all && pi < parts.size(); ++pi) {
                const Part& p = parts[pi];
                all = pack(s + p.a, p.b - p.a, k);
                if (!all) break;
                auto it = p.exact.find(k);
                if (it == p.exact.end()) all = false;
                else well[pi] = p.wells[size_t(it->second)].same_as >= 0 ? p.wells[size_t(it->second)].same_as : it->second;
            }
            if (all) { u0 = ua; u1 = ub; return true; }
        }
        buf.resize(size_t(n));
        for (int i = 0; i < n; ++i) buf[size_t(i)] = code(s[i]);
        int bv = 0;
        if (align(buf.data(), n, w, &bv) <= 0.0) return false;
        if (!versions[size_t(bv)].carries) return false;
        const Version& ver = versions[size_t(bv)];
        auto edge = [&](int col, int step) {
            for (int j = col; j >= 0 && j < T; j += step) if (w.at[size_t(j)] >= 0) return w.at[size_t(j)] + (col - j);
            return -1000000;
        };
        u0 = u1 = 0;
        std::vector<std::pair<int, int>>& span = spans_tls(); span.clear();
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const Part& p = parts[pi];
            const int L = p.b - p.a;
            if (!placed(p, [&](int j) { return w.at[size_t(j)]; })) return false;
            int l, r; anchored_v(ver, p, [&](int j) { return w.at[size_t(j)]; }, l, r);
            if (l < 0) l = r - L;
            if (r < 0) r = l + L;
            struct Cand { int well, a, b; double q; } cand[8]; int nc = 0; double other = 0; uint64_t k;
            auto attempt = [&](int a, int b) {
                if (a < 0 || b > n || b <= a) return;
                for (int c = 0; c < nc; ++c) if (cand[c].a == a && cand[c].b == b) return;
                if (!pack(s + a, b - a, k)) return;
                auto it = p.table.find(k);
                if (it == p.table.end()) return;
                other += it->second.other;
                cand[nc++] = {it->second.well, a, b, std::exp2(-double(it->second.cost))};
            };
            attempt(l, r);
            for (int e = -1; e <= 1; ++e) { attempt(l, l + L + e); attempt(r - L - e, r); }
            int bi = -1;
            for (int c = 0; c < nc; ++c) if (bi < 0 || cand[c].q > cand[bi].q) bi = c;
            if (bi < 0) return false;
            for (int c = 0; c < nc; ++c) if (cand[c].well != cand[bi].well) other += cand[c].q;
            if (cand[bi].q <= other) return false;
            const int bw = cand[bi].well, bs = cand[bi].a, be = cand[bi].b;
            well[pi] = p.wells[size_t(bw)].same_as >= 0 ? p.wells[size_t(bw)].same_as : bw;
            span.push_back({bs, be});
        }
        if (ub > ua) {
            const int U = ub - ua;
            int l = -1, r = -1;
            for (size_t pi = 0; pi < parts.size(); ++pi) { if (parts[pi].b == ua) l = span[pi].second; if (parts[pi].a == ub) r = span[pi].first; }
            if (l < 0 && ua > 0) l = edge(ua - 1, -1) + 1;
            if (r < 0 && ub < T) r = edge(ub, +1);
            if (r < 0) r = l + U;
            if (l < 0) l = r - U;
            u0 = std::max(0, std::max(l, r - U)); u1 = std::min(n, r);
            if (u1 <= u0) return false;
        }
        return true;
    }
    static std::vector<std::pair<int, int>>& spans_tls() { thread_local std::vector<std::pair<int, int>> v; return v; }

    // Unified variance-stabilized twin-primer partner merge (zero 3-way-OR):
    // Bonferroni-controlled Poisson cell-co-occurrence p-value AND excess-corrected Bhattacharyya affinity > 0.5.
    bool merge_partners_from_counts(const std::vector<std::pair<std::vector<int>, double>>& tuple_counts) {
        const size_t P = parts.size();
        if (P < 2 || tuple_counts.empty()) return false;
        bool any_merged = false;
        int rounds = 0;
        for (bool changed = true, last = false; changed && !last;) {
            changed = false;
            last = ++rounds >= 8;
            for (size_t x = 0; x < P; ++x) {
                const size_t W = parts[x].wells.size();
                if (W < 2) continue;
                auto name = [&](size_t y, int k) { const int g = parts[y].wells[size_t(k)].same_as; return g >= 0 ? g : k; };
                std::map<std::vector<int>, std::map<int, double>> cells;
                double deepest = 1.0;
                for (const auto& [wt, cnt] : tuple_counts) {
                    if (wt.size() != P || cnt < 1.0) continue;
                    bool ok = true;
                    for (size_t y = 0; y < P; ++y) if (wt[y] < 0 || size_t(wt[y]) >= parts[y].wells.size()) { ok = false; break; }
                    if (!ok) continue;
                    std::vector<int> k;
                    k.reserve(P - 1);
                    for (size_t y = 0; y < P; ++y) if (y != x) k.push_back(name(y, wt[y]));
                    double& v = cells[k][name(x, wt[x])];
                    v += cnt;
                    deepest = std::max(deepest, v);
                }
                if (cells.empty()) continue;
                const int levels = 1 + int(std::log2(std::max(1.0, deepest)));
                const double limit = std::log(0.01 / (0.5 * double(W) * double(W) * double(levels)));
                std::vector<double> best_p(W, 0.0);
                std::vector<int> best(W, -1);
                for (int lv = 0; lv < levels; ++lv) {
                    const double thr = double(size_t(1) << lv);
                    std::vector<double> seen(W, 0.0), tot_mass(W, 0.0);
                    std::map<std::pair<int, int>, double> both, bhatt_num;
                    double all = 0.0, pairs = 0.0;
                    std::vector<std::pair<int, double>> here;
                    for (const auto& [k, v] : cells) {
                        here.clear();
                        for (const auto& [i, c] : v) if (c >= thr) here.emplace_back(i, c);
                        for (size_t i = 0; i < here.size(); ++i) {
                            const int wi = here[i].first;
                            const double ci = here[i].second;
                            seen[size_t(wi)] += 1.0;
                            tot_mass[size_t(wi)] += ci;
                            all += 1.0;
                            for (size_t j = i + 1; j < here.size(); ++j) {
                                const int wj = here[j].first;
                                const double cj = here[j].second;
                                both[{wi, wj}] += 1.0;
                                bhatt_num[{wi, wj}] += std::sqrt(ci * cj);
                                pairs += 1.0;
                            }
                        }
                    }
                    if (all <= 0.0 || pairs <= 0.0) continue;
                    for (const auto& [ab, t] : both) {
                        if (t < 3.0) continue;
                        const size_t a = size_t(ab.first), b = size_t(ab.second);
                        const double chance = 2.0 * pairs * seen[a] * seen[b] / (all * all);
                        const double lp = log_pois_upper(t, chance);
                        if (lp > limit) continue;
                        const double excess_frac = std::max(0.0, 1.0 - chance / t);
                        const double bhatt = bhatt_num[ab] / std::sqrt(std::max(1e-12, tot_mass[a] * tot_mass[b]));
                        if (excess_frac * bhatt <= 0.5) continue;
                        if (lp < best_p[a] || (lp == best_p[a] && (best[a] < 0 || int(b) < best[a]))) { best_p[a] = lp; best[a] = int(b); }
                        if (lp < best_p[b] || (lp == best_p[b] && (best[b] < 0 || int(a) < best[b]))) { best_p[b] = lp; best[b] = int(a); }
                    }
                }
                std::vector<int> root(W);
                for (size_t a = 0; a < W; ++a) root[a] = parts[x].wells[a].same_as >= 0 ? parts[x].wells[a].same_as : int(a);
                auto find = [&](int a) { for (size_t hop = 0; hop <= W && root[size_t(a)] != a; ++hop) a = root[size_t(a)]; return a; };
                for (size_t a = 0; a < W; ++a) if (best[a] >= 0) {
                    const int i = find(int(a)), j = find(best[a]);
                    if (i != j) root[size_t(std::max(i, j))] = std::min(i, j);
                }
                for (size_t a = 0; a < W; ++a) {
                    const int g = find(int(a)), now = g != int(a) ? g : -1;
                    if (parts[x].wells[a].same_as != now) {
                        parts[x].wells[a].same_as = now;
                        changed = true;
                        any_merged = true;
                    }
                }
            }
        }
        return any_merged;
    }

    void find_partners(const std::vector<int>& well, const std::vector<uint64_t>& umi) {
        const size_t n = umi.size(), P = parts.size();
        if (P < 2 || n == 0) return;
        std::map<std::vector<int>, std::unordered_set<uint64_t>> by_cell;
        for (size_t i = 0; i < n; ++i) if (well[i * P] >= 0) {
            std::vector<int> wt(P);
            for (size_t y = 0; y < P; ++y) wt[y] = well[i * P + y];
            by_cell[std::move(wt)].insert(umi[i]);
        }
        std::vector<std::pair<std::vector<int>, double>> tc;
        tc.reserve(by_cell.size());
        for (const auto& [wt, us] : by_cell) tc.emplace_back(wt, double(us.size()));
        merge_partners_from_counts(tc);
    }

    std::string sub_str() const { std::ostringstream o; o.precision(6); for (auto& r : sub) for (double x : r) o << ' ' << x; return o.str(); }

    // Emits exact v0.8.0 format when single-template with uniform del; prepends "V2 " when multi-version or per-column absent.
    std::string dump() const {
        bool has_col_absent = false;
        for (int j = 0; j < T && size_t(j) < lose.size(); ++j) {
            if (std::fabs(lose[size_t(j)] - del) > 1e-5f || std::fabs(keep[size_t(j)] - stay) > 1e-5f) { has_col_absent = true; break; }
        }
        const bool need_v2 = (versions.size() > 1) || has_col_absent;
        std::ostringstream o; o.precision(6);
        if (!need_v2) {
            const Version& v0 = versions[0];
            o << T << ' ' << J << ' ' << ins << ' ' << del << ' ' << brk << ' ' << stay << ' ' << err << ' ' << indel << sub_str() << ' ' << ua << ' ' << ub << ' ' << consensus;
            for (float x : v0.start) o << ' ' << x;
            for (int j = 0; j < T; ++j) { o << ' ' << int(cls[size_t(j)]); for (int b = 0; b < 4; ++b) o << ' ' << v0.lod[size_t(j)][size_t(b)]; }
            o << ' ' << parts.size();
            for (const auto& p : parts) { o << ' ' << p.a << ' ' << p.b << ' ' << p.wells.size(); for (const auto& w : p.wells) o << ' ' << w.seq << ' ' << w.count << ' ' << w.same_as; }
            return o.str();
        }
        o << "V2 " << T << ' ' << J << ' ' << ins << ' ' << del << ' ' << brk << ' ' << stay << ' ' << err << ' ' << indel << sub_str() << ' ' << ua << ' ' << ub;
        for (int j = 0; j < T; ++j) o << ' ' << int(cls[size_t(j)]) << ' ' << lose[size_t(j)] << ' ' << keep[size_t(j)];
        o << ' ' << versions.size();
        for (const auto& v : versions) {
            o << ' ' << v.weight << ' ' << int(v.carries ? 1 : 0) << ' ' << v.consensus;
            for (float x : v.start) o << ' ' << x;
            for (int j = 0; j < T; ++j) for (int b = 0; b < 4; ++b) o << ' ' << v.lod[size_t(j)][size_t(b)];
        }
        o << ' ' << parts.size();
        for (const auto& p : parts) { o << ' ' << p.a << ' ' << p.b << ' ' << p.wells.size(); for (const auto& w : p.wells) o << ' ' << w.seq << ' ' << w.count << ' ' << w.same_as; }
        return o.str();
    }

    // Accepts BOTH V2 multi-version/per-column-absent strings AND legacy v0.8.0 single-template layout strings.
    bool parse(const std::string& s) {
        auto ok_log = [](float x, bool strictly_neg) { return std::isfinite(x) && x >= -1000.0f && (strictly_neg ? x < 0.0f : x <= 0.0f); };
        auto ok_lod = [](float x) { return std::isfinite(x) && x >= -1000.0f && x <= 1000.0f; };
        auto ok_start = [](float x) { return std::isfinite(x) && x >= -1e6f && x <= 0.0f; };
        auto ok_cons = [](const std::string& c, int len) {
            if (int(c.size()) != len) return false;
            for (char ch : c) if (ch != 'A' && ch != 'C' && ch != 'G' && ch != 'T' && ch != 'N') return false;
            return true;
        };
        const bool is_v2 = (s.size() >= 3 && s[0] == 'V' && s[1] == '2' && s[2] == ' ');
        LinkedLayout tmp;
        std::istringstream i(is_v2 ? s.substr(3) : s);
        if (!(i >> tmp.T >> tmp.J >> tmp.ins >> tmp.del >> tmp.brk >> tmp.stay >> tmp.err >> tmp.indel
                >> tmp.sub[0][0] >> tmp.sub[0][1] >> tmp.sub[0][2] >> tmp.sub[0][3]
                >> tmp.sub[1][0] >> tmp.sub[1][1] >> tmp.sub[1][2] >> tmp.sub[1][3]
                >> tmp.sub[2][0] >> tmp.sub[2][1] >> tmp.sub[2][2] >> tmp.sub[2][3]
                >> tmp.sub[3][0] >> tmp.sub[3][1] >> tmp.sub[3][2] >> tmp.sub[3][3]
                >> tmp.ua >> tmp.ub)) return false;
        if (tmp.T < 1 || tmp.T > 1000 || tmp.J < 1 || tmp.J > 100) return false;
        if (!ok_log(tmp.ins, true) || !ok_log(tmp.del, true) || !ok_log(tmp.brk, true) || !ok_log(tmp.stay, false)) return false;
        if (!std::isfinite(tmp.err) || tmp.err < 0.0 || tmp.err >= 1.0) return false;
        if (!std::isfinite(tmp.indel) || tmp.indel < 0.0 || tmp.indel >= 1.0) return false;
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) if (!std::isfinite(tmp.sub[a][b]) || tmp.sub[a][b] <= 0.0 || tmp.sub[a][b] > 1.0) return false;
        if (tmp.ua > tmp.ub || !((tmp.ua == 0 && tmp.ub == 0) || (tmp.ua >= 0 && tmp.ub <= tmp.T))) return false;

        if (!is_v2) {
            Version v0;
            if (!(i >> v0.consensus) || !ok_cons(v0.consensus, tmp.T)) return false;
            v0.start.resize(size_t(2 * tmp.J + 1));
            for (float& x : v0.start) if (!(i >> x) || !ok_start(x)) return false;
            v0.lod.assign(size_t(tmp.T), {}); tmp.cls.assign(size_t(tmp.T), 0);
            for (int j = 0; j < tmp.T; ++j) {
                int c = -1;
                if (!(i >> c) || c < 0 || c > 3) return false;
                tmp.cls[size_t(j)] = uint8_t(c);
                for (int b = 0; b < 4; ++b) if (!(i >> v0.lod[size_t(j)][size_t(b)]) || !ok_lod(v0.lod[size_t(j)][size_t(b)])) return false;
            }
            tmp.lose.assign(size_t(tmp.T), tmp.del);
            tmp.keep.assign(size_t(tmp.T), tmp.stay);
            tmp.versions.push_back(std::move(v0));
        } else {
            tmp.cls.assign(size_t(tmp.T), 0);
            tmp.lose.assign(size_t(tmp.T), tmp.del);
            tmp.keep.assign(size_t(tmp.T), tmp.stay);
            for (int j = 0; j < tmp.T; ++j) {
                int c = -1;
                if (!(i >> c >> tmp.lose[size_t(j)] >> tmp.keep[size_t(j)]) || c < 0 || c > 3 || !ok_log(tmp.lose[size_t(j)], true) || !ok_log(tmp.keep[size_t(j)], false)) return false;
                tmp.cls[size_t(j)] = uint8_t(c);
            }
            size_t nv = 0;
            if (!(i >> nv) || nv < 1 || nv > MAX_VERSIONS) return false;
            tmp.versions.resize(nv);
            for (auto& v : tmp.versions) {
                int car = 1;
                if (!(i >> v.weight >> car >> v.consensus) || !ok_log(v.weight, false) || (car != 0 && car != 1) || !ok_cons(v.consensus, tmp.T)) return false;
                v.carries = (car != 0);
                v.start.resize(size_t(2 * tmp.J + 1));
                for (float& x : v.start) if (!(i >> x) || !ok_start(x)) return false;
                v.lod.assign(size_t(tmp.T), {});
                for (int j = 0; j < tmp.T; ++j) for (int b = 0; b < 4; ++b) if (!(i >> v.lod[size_t(j)][size_t(b)]) || !ok_lod(v.lod[size_t(j)][size_t(b)])) return false;
            }
        }
        size_t np = 0;
        if (!(i >> np) || np < 1 || np > 16) return false;
        tmp.parts.assign(np, {});
        for (auto& p : tmp.parts) {
            size_t nw = 0;
            if (!(i >> p.a >> p.b >> nw) || p.a < 0 || p.a >= p.b || p.b > tmp.T || nw < 1 || nw > 1000000) return false;
            const int plen = p.b - p.a;
            if (plen < 1 || plen > 28) return false;
            if (!(tmp.indel * double(plen) < 1.0)) return false;
            p.wells.resize(nw);
            double tot = 0.0;
            for (auto& w : p.wells) {
                if (!(i >> w.seq >> w.count >> w.same_as)) return false;
                if (int(w.seq.size()) != plen || !std::isfinite(w.count) || w.count <= 0.0 || w.count > 1e15 || w.same_as < -1 || w.same_as >= int(nw)) return false;
                for (char ch : w.seq) if (ch != 'A' && ch != 'C' && ch != 'G' && ch != 'T') return false;
                tot += w.count;
            }
            if (!std::isfinite(tot) || tot <= 0.0) return false;
            for (size_t a = 0; a < nw; ++a) {
                int cur = p.wells[a].same_as, root = -1;
                for (size_t hop = 0; cur >= 0 && hop <= nw; ++hop) {
                    if (cur == int(a)) return false;
                    root = cur;
                    cur = p.wells[size_t(cur)].same_as;
                }
                if (cur >= 0) return false;
                p.wells[a].same_as = root;
            }
        }
        std::string extra;
        if (!i || (i >> extra)) return false;
        for (auto& p : tmp.parts) tmp.build_table(p);
        tmp.finish_profile();
        *this = std::move(tmp);
        return true;
    }
};

} // namespace vernier
