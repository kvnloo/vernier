// vernier_linked.hpp — barcodes built from several parts held together by constant linkers (split-pool ligation,
// multi-part beads, two-level indexing).
//
// One model: a technical read is a noisy copy of one template. Each template column has a base composition learned from
// the reads themselves: nearly fixed in a linker, nearly uniform in a barcode or UMI. A read is placed on the template by
// the best alignment under that composition and the insertion/deletion rates the reads show, so bases lost or gained
// anywhere before a linker move the parts behind it with it. A column belongs to
//   a barcode part when reads of different cells repeat it together with its neighbours (few wells were used) and reads of
//                  one cell agree on it;
//   the UMI        when it is variable and nothing predicts it;
//   a linker       otherwise.
// Wells of each part are read off the pilot; a part is then assigned to the well most likely to have produced it.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__x86_64__)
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
    int T = 0, J = 0;
    std::vector<std::array<float, 5>> lod;               // log2 odds of a base against the reads' own composition; [4] = N
    std::vector<float> start;                            // log2 probability of starting shifted by -J..J
    float ins = -8, del = -8, brk = -8, stay = 0;        // log2 rates per column: base gained, base lost, template left for good
    double err = 0.01, indel = 0.005;
    double sub[4][4] = {};                               // probability that true base a is read as b
    std::vector<Part> parts;
    int ua = 0, ub = 0;
    std::vector<uint8_t> cls;                            // per column: 0 linker, 1 barcode, 2 free (UMI), 3 none of these
    std::string consensus;

    static uint8_t code(char c) {
        switch (c) { case 'A': case 'a': return 0; case 'C': case 'c': return 1; case 'G': case 'g': return 2;
                     case 'T': case 't': case 'U': case 'u': return 3; default: return 4; }
    }
    static bool pack(const char* s, int n, uint64_t& k) {        // length-tagged 2-bit key
        if (n < 0 || n > 28) return false;
        k = 1;
        for (int i = 0; i < n; ++i) { const uint8_t c = code(s[i]); if (c > 3) return false; k = (k << 2) | c; }
        return true;
    }

    // Best alignment of a read to the template. at[j] = read position of column j, or -1. Returns log2 odds against a
    // read with no template in it, already charged for the number of placements tried.
    struct Work { std::vector<float> m, nx; std::vector<int8_t> tb, tv; std::vector<int> at; std::vector<uint8_t> pad; };
    double align(const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1;
        w.at.assign(T, -1);
        // Reads in phase are the common case: when no linker base is lost there, no other placement can score higher
        // than the gap it needs, so the alignment is not run.
        double s0 = start[J] + stay * T;
        for (int j = 0; j < T && j < n; ++j) s0 += lod[j][r[j]];
        if (best_sum + stay * T + gap_best - s0 <= 0) { for (int j = 0; j < T && j < n; ++j) w.at[j] = j; return s0 - placements; }
        w.tb.assign(size_t(T) * W, 0);
#if defined(__x86_64__)
        static const bool fast = __builtin_cpu_supports("avx2");
        if (fast) return align_avx2(r, n, w) - placements;
#endif
        return align_plain(r, n, w) - placements;
    }
    double align_plain(const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1;
        w.m.assign(size_t(W), -1e9f);
        for (int d = 0; d < W; ++d) w.m[d] = start[d];
        std::vector<float>& m = w.m;
        thread_local std::vector<float> nx; nx.assign(W, -1e9f);
        double end_s = -1e9; int end_j = T, end_d = 0;         // the read may leave the template at any linker column
        for (int j = 0; j < T; ++j) {
            if (fixed_col[j]) {
                const int d = int(std::max_element(m.begin(), m.end()) - m.begin());
                if (m[d] + brk > end_s) { end_s = m[d] + brk; end_j = j; end_d = d; }
            }
            for (int d = 0; d < W; ++d) {
                const int p = j + d - J;
                float v = m[d] + stay; int8_t t = 0;
                if (d + 1 < W && m[d + 1] + del > v) { v = m[d + 1] + del; t = 1; }       // column j was lost: at shift d the next column reads one base earlier
                if (t == 0 && p >= 0 && p < n) v += lod[j][r[p]];
                nx[d] = v; w.tb[size_t(j) * W + d] = t;
            }
            for (int d = 1; d < W; ++d) {                                                  // extra read base after column j
                const float v = nx[d - 1] + ins;
                if (v > nx[d]) { nx[d] = v; w.tb[size_t(j) * W + d] = 2; }
            }
            m.swap(nx);
        }
        return trace(int(std::max_element(m.begin(), m.end()) - m.begin()), *std::max_element(m.begin(), m.end()), end_s, end_j, end_d, n, w);
    }
    // From the best end back to the first column.
    double trace(int d, double s, double end_s, int end_j, int end_d, int n, Work& w) const {
        const int W = 2 * J + 1;
        int jl = T;
        if (end_s > s) { s = end_s; d = end_d; jl = end_j; }
        if (d < 0 || d >= W) return s;
        for (int j = jl - 1; j >= 0;) {
            if (d < 0 || d >= W) break;
            const int8_t t = w.tb[size_t(j) * W + d];
            if (t == 2) { --d; continue; }
            if (t == 1) { w.at[j] = -1; ++d; --j; continue; }
            const int p = j + d - J;
            w.at[j] = (p >= 0 && p < n) ? p : -1;
            --j;
        }
        return s;
    }
#if defined(__x86_64__)
    // The same recurrence, eight shifts at a time.
    __attribute__((target("avx2")))
    double align_avx2(const uint8_t* r, int n, Work& w) const {
        const int W = 2 * J + 1, V = (W + 7) / 8;
        w.m.assign(size_t(V) * 8 + 16, -1e9f);
        w.nx.assign(size_t(V) * 8 + 16, -1e9f);
        w.tv.resize(size_t(V) * 8);
        w.pad.assign(size_t(J) + size_t(std::max(n, T)) + size_t(J) + 24, 5);        // outside the read a column neither gains nor loses
        if (n > 0) std::memcpy(w.pad.data() + J, r, size_t(n));
        float *m = w.m.data(), *nx = w.nx.data();
        std::copy(start.begin(), start.end(), m);
        const __m256 none = _mm256_set1_ps(-1e9f), vstay = _mm256_set1_ps(stay), vdel = _mm256_set1_ps(del), i1 = _mm256_set1_ps(ins), i2 = _mm256_set1_ps(2 * ins), i4 = _mm256_set1_ps(4 * ins);
        const __m256 ramp = _mm256_mul_ps(i1, _mm256_setr_ps(1, 2, 3, 4, 5, 6, 7, 8));
        const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2), lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256 past = _mm256_castsi256_ps(_mm256_cmpgt_epi32(lanes, _mm256_set1_epi32(W - 1 - 8 * (V - 1))));      // lanes of the last block that hold no shift
        const auto top = [&](const float* x) __attribute__((target("avx2"))) {
            __m256 v = _mm256_loadu_ps(x);
            for (int k = 1; k < V; ++k) v = _mm256_max_ps(v, _mm256_loadu_ps(x + 8 * k));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            return _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
        };
        double end_s = -1e9; int end_j = T, end_d = 0;
        for (int j = 0; j < T; ++j) {
            if (fixed_col[j]) {
                const float v = top(m);
                if (v + brk > end_s) { const int ed = int(std::find(m, m + W, v) - m); if (ed >= 0 && ed < W) { end_s = v + brk; end_j = j; end_d = ed; } }
            }
            alignas(32) float t8[8] = {lod[j][0], lod[j][1], lod[j][2], lod[j][3], lod[j][4], 0, 0, 0};
            const __m256 table = _mm256_load_ps(t8);
            float carry = -1e9f;
            for (int k = 0; k < V; ++k) {
                const int d = 8 * k;
                const __m256 here = _mm256_add_ps(_mm256_loadu_ps(m + d), vstay), lost = _mm256_add_ps(_mm256_loadu_ps(m + d + 1), vdel);
                const __m256 is_lost = _mm256_cmp_ps(lost, here, _CMP_GT_OQ);
                const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w.pad.data() + j + d)));
                __m256 v = _mm256_blendv_ps(_mm256_add_ps(here, _mm256_permutevar8x32_ps(table, b)), lost, is_lost);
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
    std::vector<uint8_t> fixed_col; double best_sum = 0; float gap_best = 0, placements = 0;
    void finish_profile() {
        fixed_col.assign(T, 0); best_sum = 0;
        for (int j = 0; j < T; ++j) { best_sum += *std::max_element(lod[j].begin(), lod[j].begin() + 4); fixed_col[j] = consensus[j] != 'N' && (cls.empty() || cls[j] == 0); }
        gap_best = std::max({ins, del, brk});
        float s = -1e9f; for (int d = 0; d < 2 * J + 1; ++d) if (d != J) s = std::max(s, start[d]);
        gap_best = std::max(gap_best, s - start[J]);
        placements = float(std::log2(double(2 * J + 1)));
    }


    // ---------------------------------------------------------------- learning from a pilot
    static constexpr size_t PILOT = 40000;               // reads learned from: some hundred per well of a 96-well plate
    static constexpr int OLIGO_DT = 12;                  // the shortest run of T used to prime a poly(A) tail
    static constexpr double Z = 3.0;                     // standard errors a pair statistic must clear

    void set_profile(const std::vector<std::array<double, 4>>& cnt, const double bg[4]) {
        lod.assign(T, {}); consensus.assign(T, 'N');
        for (int j = 0; j < T; ++j) {
            const double n = cnt[j][0] + cnt[j][1] + cnt[j][2] + cnt[j][3];
            for (int b = 0; b < 4; ++b) lod[j][b] = float(std::log2((cnt[j][b] + bg[b]) / (n + 1.0) / bg[b]));
            lod[j][4] = 0.0f;
            const int b = int(std::max_element(cnt[j].begin(), cnt[j].end()) - cnt[j].begin());
            consensus[j] = (cnt[j][b] > 0.5 * n) ? "ACGT"[b] : 'N';
        }
    }
    double linker_bits(const std::vector<std::array<double, 4>>& cnt, const double bg[4]) const {
        double s = 0;
        for (int j = 0; j < T; ++j) {
            const double n = std::max(1.0, cnt[j][0] + cnt[j][1] + cnt[j][2] + cnt[j][3]);
            for (int b = 0; b < 4; ++b) if (cnt[j][b] > 0) s += cnt[j][b] / n * std::log2(cnt[j][b] / n / bg[b]);
        }
        return s;
    }

    bool fit(const std::vector<std::string>& reads, int nt, std::string* why = nullptr, const std::vector<std::string>* mates = nullptr, bool whole = true) {
        auto fail = [&](const char* m) { if (why) *why = m; return false; };
        const size_t n = reads.size();
        if (n < 200) return fail("too few reads");
        std::vector<int> len(n);
        for (size_t i = 0; i < n; ++i) len[i] = int(reads[i].size());
        std::vector<int> sl = len; std::nth_element(sl.begin(), sl.begin() + n / 2, sl.end());
        T = std::min(sl[n / 2], 250);
        if (T < 12) return fail("short read");
        std::vector<std::vector<uint8_t>> q(n);
        double bgc[4] = {1, 1, 1, 1};
        std::vector<std::array<double, 4>> cnt(T, {0, 0, 0, 0});
        for (size_t i = 0; i < n; ++i) {
            q[i].resize(len[i]);
            for (int j = 0; j < len[i]; ++j) {
                const uint8_t c = q[i][j] = code(reads[i][j]);
                if (c < 4) { bgc[c] += 1; if (j < T) cnt[j][c] += 1; }
            }
        }
        const double bt = bgc[0] + bgc[1] + bgc[2] + bgc[3];
        double bg[4]; for (int b = 0; b < 4; ++b) bg[b] = bgc[b] / bt;

        // Template and rates by expectation-maximisation with hard assignments.
        double r_ins = 1.0 / T, r_del = 1.0 / T, r_brk = 1.0 / T;   // before any read is aligned: one event of each kind per read
        set_profile(cnt, bg);
        const double bits = linker_bits(cnt, bg);
        J = std::clamp(int(bits / -std::log2(r_ins)), 1, 60);   // a longer shift costs more than all linkers can repay
        start.assign(2 * J + 1, 0);
        for (int d = -J; d <= J; ++d) start[d + J] = float(std::abs(d) * std::log2(r_ins));
        std::vector<int> at(n * size_t(T));
        std::vector<uint8_t> ok(n);
        double prev = -1e300;
        for (int it = 0; it < 50; ++it) {
            ins = float(std::log2(r_ins)); del = float(std::log2(r_del)); brk = float(std::log2(r_brk)); stay = float(std::log2(1.0 - r_ins - r_del - r_brk));
            finish_profile();
            double tot = 0;
            std::vector<double> sc(n);
            #pragma omp parallel num_threads(nt)
            {
                Work w;
                #pragma omp for schedule(static)
                for (size_t i = 0; i < n; ++i) {
                    sc[i] = align(q[i].data(), len[i], w);
                    std::copy(w.at.begin(), w.at.end(), at.begin() + i * size_t(T));
                    ok[i] = sc[i] > 0;
                }
            }
            for (double s : sc) tot += std::max(0.0, s);
            for (auto& c : cnt) c = {0, 0, 0, 0};
            std::vector<double> st(2 * J + 1, 1.0 / (2 * J + 1));
            double ni = 1, nd = 1, nb = 1, nc = T;
            for (size_t i = 0; i < n; ++i) if (ok[i]) {
                const int* a = &at[i * size_t(T)];
                int first = -1, last = -1;
                for (int j = 0; j < T; ++j) if (a[j] >= 0) {
                    const uint8_t c = q[i][a[j]]; if (c < 4) cnt[j][c] += 1;
                    if (first < 0) { first = j; st[std::clamp(a[j] - j, -J, J) + J] += 1; }
                    else {
                        if (a[j] - a[last] > j - last) ni += (a[j] - a[last]) - (j - last);
                        if (a[j] - a[last] < j - last) nd += (j - last) - (a[j] - a[last]);
                        nc += j - last;
                    }
                    last = j;
                }
                if (last >= 0 && last + 1 < T && a[last] + 1 < len[i]) nb += 1;   // left the template with read to spare
            }
            double ss = 0; for (double x : st) ss += x;
            for (int d = 0; d < 2 * J + 1; ++d) start[d] = float(std::log2(st[d] / ss));
            const float unseen = float(std::log2(1.0 / (2 * J + 1) / ss));
            r_ins = ni / nc; r_del = nd / nc; r_brk = nb / nc;
            set_profile(cnt, bg);
            // Linkers sharpen as reads fall into place, and sharper linkers can follow a read further.
            const int wider = std::clamp(int(linker_bits(cnt, bg) / std::log2(double(T))), J, 60);
            if (wider > J) { start.insert(start.begin(), wider - J, unseen); start.insert(start.end(), wider - J, unseen); J = wider; prev = tot; continue; }
            if (tot <= prev * (1 + 1e-4)) break;
            prev = tot;
        }
        ins = float(std::log2(r_ins)); del = float(std::log2(r_del)); brk = float(std::log2(r_brk)); stay = float(std::log2(1.0 - r_ins - r_del - r_brk));
        indel = r_ins + r_del;
        finish_profile();
        // The primer's run of T (A on the other strand) ends what the bead or plate wrote. Reads slip along it, so behind it
        // nothing is in step any more, and copies of one molecule no longer look like copies. Learn from what comes before.
        if (whole) for (int j = 0, run = 0; j < T; ++j) {
            run = (consensus[j] == 'T' || consensus[j] == 'A') ? (run && consensus[j] == consensus[j - 1] ? run + 1 : 1) : 0;
            if (run < OLIGO_DT) continue;
            const int from = j + 1 - run;
            std::vector<std::string> head(n);
            for (size_t i = 0; i < n; ++i) head[i] = reads[i].substr(0, size_t(from));
            return fit(head, nt, why, mates, false);
        }

        // Column classes.
        std::vector<size_t> use; for (size_t i = 0; i < n; ++i) if (ok[i]) use.push_back(i);
        n_fit = use.size();
        if (2 * use.size() <= n) return fail("no template");       // a layout describes most of the library
        const size_t m = use.size();
        std::vector<uint8_t> C(m * size_t(T), 4);
        for (size_t u = 0; u < m; ++u) for (int j = 0; j < T; ++j) { const int p = at[use[u] * size_t(T) + j]; if (p >= 0) C[u * size_t(T) + j] = q[use[u]][p]; }
        std::vector<double> fmax(T), chance(T);
        for (int j = 0; j < T; ++j) {
            const double t = std::max(1.0, cnt[j][0] + cnt[j][1] + cnt[j][2] + cnt[j][3]);
            int bi = 0; for (int b = 0; b < 4; ++b) { const double f = cnt[j][b] / t; chance[j] += f * f; if (cnt[j][b] > cnt[j][bi]) bi = b; }
            fmax[j] = cnt[j][bi] / t;
        }
        std::vector<int> freec; std::vector<uint8_t> is_free(T, 0); for (int j = 0; j < T; ++j) if (fmax[j] <= 0.5) { freec.push_back(j); is_free[j] = 1; }
        linkage.assign(T, 0.0);
        std::vector<double> gain(T, 0.0);
        double pc = 0; for (int j : freec) pc += chance[j];
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
        for (int c = 0; c < T; ++c) {
            std::vector<uint32_t> last;
            for (int w = 5; w <= 9; ++w) for (int lo = std::max(0, c - 2 * w); lo + w <= T && lo <= c + w; ++lo) {
                int col[9], k = 0, nf = 0;                              // w neighbouring columns, some of them variable
                for (int j = lo; j < lo + w; ++j) { nf += is_free[j]; if (j != c) col[k++] = j; }
                if (nf < 3 || !is_free[lo] || !is_free[lo + w - 1]) continue;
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
                    const uint8_t* x = &C[before * size_t(T)];
                    double ag = 0, nn = 0, ch = 0;                     // copies of one molecule agree everywhere, UMI too: not evidence
                    for (int j : freec) if (j != c && (j < lo || j >= lo + w) && x[j] < 4 && y[j] < 4) { nn += 1; ag += x[j] == y[j]; ch += chance[j]; }
                    if (nn == 0 || ag >= 0.75 * nn + 0.25 * ch) continue;
                    if (x[c] > 3) continue;
                    pairs += 1; same += x[c] == y[c]; seen[x[c]] += 0.5; seen[y[c]] += 0.5;
                }
                if (pairs < 2) continue;
                const double p = same / pairs, low = p - Z * std::sqrt(std::max(p * (1 - p), 1.0 / pairs) / pairs);
                // Chance is what these very pairs would show: contexts that repeat most (a run of T) are not typical reads.
                double by_chance = 0; for (double f : seen) by_chance += (f / pairs) * (f / pairs);
                if (by_chance >= 1.0) continue;
                linkage[c] = std::max(linkage[c], (low - by_chance) / (1.0 - by_chance));
                gain[c] = std::max(gain[c], (low - by_chance) / 0.75);        // 1 = as telling as an evenly used barcode base
            }
        }
        // A linker column is nearer to one fixed base than to a free one. A few cells or clones also favour a base here and
        // there, but that is not a linker.
        auto column_bits = [&](int j) {
            const double t = cnt[j][0] + cnt[j][1] + cnt[j][2] + cnt[j][3];
            double x = 0; for (int b = 0; b < 4; ++b) if (cnt[j][b] > 0) x += cnt[j][b] / t * std::log2(4.0 * cnt[j][b] / t);
            return x;
        };
        auto constant = [&](int j) { return column_bits(j) > 1.0; };
        cls.assign(T, 0);
        for (int j = 0; j < T; ++j) { if (linkage[j] > 0.5) cls[j] = 1; else if (!constant(j)) cls[j] = fmax[j] <= 0.5 ? 2 : 3; }
        // One constant column between two barcode pieces is a linker only if both are long enough to be parts: where few wells were
        // used, they may happen to share a base.
        const auto piece = [&](int j, int step) { int n1 = 0; for (; j >= 0 && j < T && linkage[j] > 0.5; j += step) ++n1; return n1; };
        for (int j = 1; j + 1 < T; ++j) if (cls[j] != 1) { const int l = piece(j - 1, -1), r = piece(j + 1, 1); if (l && r && std::min(l, r) < 4) cls[j] = 1; }
        auto runs = [&](int v) {
            std::vector<std::pair<int, int>> o;
            for (int j = 0; j < T;) { int e = j; while (e < T && (cls[e] == v)) ++e; if (e - j >= 4) o.push_back({j, e}); j = std::max(e, j + 1); }
            return o;
        };
        parts.clear(); ua = ub = 0;
        for (auto [x, y] : runs(1)) {
            // A linker base that follows its neighbour's rare variants says next to nothing about the well.
            while (x < y && gain[x] <= 0.5) { cls[x] = constant(x) ? 0 : 3; ++x; }
            while (y > x && gain[y - 1] <= 0.5) { --y; cls[y] = constant(y) ? 0 : 3; }
            if (y - x >= 4) { Part q; q.a = x; q.b = y; parts.push_back(std::move(q)); }
        }
        finish_profile();
        // Per-base error where the truth is known: the linker columns.
        double sc[4][4], mt = 0, mm = 0;
        for (auto& r : sc) for (double& x : r) x = 0.25;
        for (int j = 0; j < T; ++j) if (fixed_col[j]) { const uint8_t c = code(consensus[j]); if (c < 4) for (int b = 0; b < 4; ++b) sc[c][b] += cnt[j][b]; }
        for (int a = 0; a < 4; ++a) { double t = 0; for (int b = 0; b < 4; ++b) t += sc[a][b]; for (int b = 0; b < 4; ++b) { sub[a][b] = sc[a][b] / t; if (b != a) mm += sc[a][b]; } mt += t; }
        err = mm / mt;
        {
            std::vector<Part> keep;
            for (auto& p : parts) { if (learn_wells(p, C, m, q, at, use)) keep.push_back(std::move(p)); else for (int j = p.a; j < p.b; ++j) cls[j] = constant(j) ? 0 : 3; }
            parts.swap(keep);
        }
        if (parts.size() < 2 || parts.size() > 16) return fail("fewer than two barcode parts");
        // The UMI is the free run that touches a barcode part, or else lies between two of them. Behind the last part it runs
        // on over columns that vary but lean to one base: what follows shows early on beads made one base short.
        for (int j = 0; j < T; ++j) if (cls[j] == 1 && std::none_of(parts.begin(), parts.end(), [&](const Part& p) { return j >= p.a && j < p.b; })) cls[j] = constant(j) ? 0 : 3;
        auto varies = runs(2);
        if (!parts.empty()) {
            const int from = parts.back().b;
            int e = from, n2 = 0;
            while (e < T && cls[e] >= 2) n2 += cls[e++] == 2;
            if (n2 >= 4) varies.push_back({from, e});
        }
        int best = 0;
        for (auto [x, y] : varies) {
            bool touch = false; for (auto& p : parts) touch |= (p.b == x || p.a == y);
            const bool inside = x > parts.front().a && y < parts.back().b;
            const int rank = (touch ? 2000 : inside ? 1000 : 0) + std::min(y - x, 900);
            if (rank >= 1000 && rank > best && y - x <= 24) { best = rank; ua = x; ub = y; }
        }
        // Parts are found by the linkers between them, so what lies between two parts must be linker for the most part. A
        // clonal insert or a few repeated cells leave stretches that are neither linker nor UMI.
        size_t from = 0, best_n = 0;
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            if (pi > 0) {
                // It must also be long enough to have one place in the read: more bits than it takes to name a position.
                int held = 0, stray = 0; double found = 0;
                for (int j = parts[pi - 1].b; j < parts[pi].a; ++j) if (j < ua || j >= ub) { (fixed_col[j] ? held : stray) += 1; if (fixed_col[j]) found += column_bits(j); }
                if (held <= stray || found <= std::log2(double(T))) from = pi;
            }
            if (pi + 1 - from > best_n) best_n = pi + 1 - from;
        }
        if (best_n < 2) return fail("no linker between parts");
        if (best_n < parts.size()) return fail("parts not all joined by linkers");
        std::vector<int> well; std::vector<uint64_t> umi;
        decode_pilot(q, nt, well, umi);
        // Refused, not dropped: a layout missing one true round would join different cells without a word.
        if (mates && transcript_part(well, *mates) >= 0) return fail("a part follows the transcript, not the cell");
        if (!names_cells(well, umi)) return fail("parts do not name cells together");
        find_partners(well, umi);
        return true;
    }

    void decode_pilot(const std::vector<std::vector<uint8_t>>& q, int nt, std::vector<int>& well, std::vector<uint64_t>& umi) const {
        (void)nt;
        const size_t n = q.size(), P = parts.size();
        well.assign(n * P, -1); umi.assign(n, 0);
        #pragma omp parallel num_threads(nt)
        {
            Work w; std::vector<uint8_t> buf; std::string s; int wl[16], u0, u1;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                s.resize(q[i].size()); for (size_t j = 0; j < s.size(); ++j) s[j] = "ACGTN"[q[i][j]];
                if (!decode(s.data(), int(s.size()), w, buf, wl, u0, u1)) continue;
                for (size_t x = 0; x < P; ++x) well[i * P + x] = wl[x];
                uint64_t h = 1469598103934665603ULL; for (int j = u0; j < u1; ++j) h = (h ^ uint8_t(s[j])) * 1099511628211ULL;
                umi[i] = u1 > u0 ? h : i;                       // no UMI: every read stands for itself
            }
        }
    }

    // A barcode tells which cell a molecule came from, never which gene. Take reads of different cells whose cDNA mates
    // overlap: if they mostly share a part, that part is transcript sequence. Returns such a part, or -1.
    int transcript_part(const std::vector<int>& well, const std::vector<std::string>& mates) {
        const size_t P = parts.size(), n = std::min(well.size() / P, mates.size());
        constexpr int K = 16;                                    // 4^16 far exceeds the pilot's bases: a shared word is shared origin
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
            double by_chance = 0;                               // pairs of overlapping mates drawn at random
            for (double v : f) by_chance += (v / pairs) * (v / pairs);
            if (by_chance >= 1) continue;
            const double pr = same / pairs, low = pr - Z * std::sqrt(std::max(pr * (1 - pr), 1.0 / pairs) / pairs);
            follows[x] = (pr - by_chance) / (1 - by_chance);
            if ((low - by_chance) / (1 - by_chance) > 0 && follows[x] > 0.5 && (found < 0 || follows[x] > follows[size_t(found)])) found = int(x);
        }
        return found;
    }
    std::vector<double> follows;                                 // per part: how far it follows the transcript (0 no, 1 wholly)

    // The parts of a cell barcode belong together: two molecules that agree in every part do so mostly because they come from
    // one cell. If the parts can be split into two groups that agree no more often together than by chance, one group is
    // not barcode at all (the insert behind an ordinary barcode, where abundant transcripts recur in every cell).
    bool names_cells(const std::vector<int>& well, const std::vector<uint64_t>& umi) const {
        const size_t P = parts.size(), n = umi.size();
        std::vector<uint64_t> full; std::vector<size_t> row; std::unordered_set<uint64_t> seen;
        auto key = [&](size_t i, uint32_t set) { uint64_t h = 1469598103934665603ULL; for (size_t x = 0; x < P; ++x) if (set >> x & 1) h = (h ^ uint64_t(well[i * P + x] + 1)) * 1099511628211ULL + x; return h; };
        const uint32_t every = (1u << P) - 1;
        for (size_t i = 0; i < n; ++i) if (well[i * P] >= 0 && seen.insert(key(i, every) * 31 + umi[i]).second) row.push_back(i);
        auto agree = [&](uint32_t set) {
            std::unordered_map<uint64_t, double> c; for (size_t i : row) c[key(i, set)] += 1;
            double t = 0; for (auto& [k, v] : c) t += v * (v - 1) / 2;
            return t;
        };
        const double all = 0.5 * double(row.size()) * (double(row.size()) - 1), both = agree(every);
        for (uint32_t set = 1; set < every; set += 2) {         // the first part's group; its complement is the other
            const double by_chance = agree(set) * agree(every ^ set) / std::max(1.0, all);
            if (both - Z * std::sqrt(both) <= 2 * by_chance) return false;
        }
        return true;
    }
    size_t n_fit = 0;
    std::vector<double> linkage;

    template <class At> bool placed(const Part& p, At at) const {      // did the read still follow the template here?
        int k = 0; for (int j = p.a; j < p.b; ++j) k += at(j) >= 0;
        return 2 * k > p.b - p.a;
    }
    // Where a part begins and ends in a read, told by the nearest linker column on each side: a base lost or gained
    // between them leaves the two in disagreement. -1 = no linker on that side.
    template <class At> void anchored(const Part& p, At at, int& l, int& r) const {
        l = r = -1;
        for (int j = p.a - 1; j >= 0; --j) if (fixed_col[j] && at(j) >= 0) { l = at(j) + (p.a - j); break; }
        for (int j = p.b; j < T; ++j) if (fixed_col[j] && at(j) >= 0) { r = at(j) - (j - p.b); break; }
    }

    // Wells = strings seen more often than errors in more abundant wells, or stray sequence, can explain.
    bool learn_wells(Part& p, const std::vector<uint8_t>& C, size_t m, const std::vector<std::vector<uint8_t>>& q, const std::vector<int>& at, const std::vector<size_t>& use) {
        const int L = p.b - p.a;
        if (L > 24) return false;
        std::unordered_map<uint64_t, double> cn; double tot = 0;
        std::unordered_set<uint64_t> seen;
        std::vector<int> other; for (int j = 0; j < T; ++j) if ((j < p.a || j >= p.b) && cls[j] != 0) other.push_back(j);
        for (size_t u = 0; u < m; ++u) {
            const std::vector<uint8_t>& read = q[use[u]];
            const int* pos = &at[use[u] * size_t(T)];
            if (!placed(p, [&](int j) { return pos[j]; })) continue;
            int l, e; anchored(p, [&](int j) { return pos[j]; }, l, e);
            if (l < 0) l = e - L;
            if (e < 0) e = l + L;
            if (e - l != L || l < 0 || e > int(read.size())) continue;
            const uint8_t* r = &read[l];
            uint64_t k = 1; bool good = true;
            for (int j = 0; j < L; ++j) { if (r[j] > 3) { good = false; break; } k = (k << 2) | r[j]; }
            if (!good) continue;
            uint64_t h = k * 0x9e3779b97f4a7c15ULL;                    // copies of one molecule are one observation
            for (int j : other) h = (h ^ C[u * size_t(T) + j]) * 0x100000001b3ULL;
            if (!seen.insert(h).second) continue;
            cn[k] += 1; tot += 1;
        }
        std::vector<std::pair<uint64_t, double>> v(cn.begin(), cn.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
        // How often a well's reads would show string s: substitutions, or one base lost or gained with the neighbour shifted in.
        auto str = [&](uint64_t k) { std::string x(L, 'A'); for (int j = 0; j < L; ++j) x[j] = "ACGT"[(k >> (2 * (L - 1 - j))) & 3]; return x; };
        auto spill = [&](const std::string& w, const std::string& x) {
            // pre[s][j]: probability that bases [0, j) of x copy w shifted by s - 1; suf likewise for [j, L)
            double pre[3][32], suf[3][32];
            for (int s = 0; s < 3; ++s) {
                auto q = [&](int j) { const int i = j + s - 1; return (i < 0 || i >= L) ? 0.25 : sub[code(w[i])][code(x[j])]; };
                pre[s][0] = 1; for (int j = 0; j < L; ++j) pre[s][j + 1] = pre[s][j] * q(j);
                suf[s][L] = 1; for (int j = L; j-- > 0;) suf[s][j] = suf[s][j + 1] * q(j);
            }
            double q = pre[1][L];
            for (int j = 0; j < L; ++j) q += 0.5 * indel * (pre[1][j] * suf[2][j] + pre[1][j + 1] * suf[0][j + 1] + pre[2][j] * suf[1][j + 1] + pre[0][j + 1] * suf[1][j + 1]);
            return q;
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
        return p.wells.size() >= 2 && left < 0.5 * tot;       // a finite pool: its wells account for most molecules
    }
    static double pois_upper(double c, double lam) {       // P(X >= c)
        if (lam <= 0) return 0;
        if (c <= lam) return 1;
        double lt = -lam + c * std::log(lam) - std::lgamma(c + 1), t = 1, s = 1;
        for (int i = 1; i < 2000; ++i) { t *= lam / (c + i); s += t; if (t < 1e-12 * s) break; }
        return std::min(1.0, std::exp(lt) * s);
    }
    static double log_pois_upper(double c, double lam) {   // log P(X >= c)
        if (lam <= 0) return -1e300;
        if (c <= lam) return 0;
        double t = 1, s = 1;
        for (int i = 1; i < 2000; ++i) { t *= lam / (c + i); s += t; if (t < 1e-12 * s) break; }
        return std::min(0.0, -lam + c * std::log(lam) - std::lgamma(c + 1) + std::log(s));
    }

    // Every string one edit away from a well, with the well most likely to have produced it.
    void build_table(Part& p) const {
        p.table.clear(); p.exact.clear();
        for (int i = 0; i < int(p.wells.size()); ++i) { uint64_t k; if (pack(p.wells[i].seq.data(), int(p.wells[i].seq.size()), k)) p.exact.emplace(k, i); }
        double tot = 0; for (auto& w : p.wells) tot += w.count;
        std::unordered_map<uint64_t, std::vector<std::pair<int, double>>> all;
        for (int i = 0; i < int(p.wells.size()); ++i) {
            const std::string& s = p.wells[i].seq; const int L = int(s.size());
            const double pr = p.wells[i].count / tot;
            std::unordered_map<uint64_t, double> mine; uint64_t k;
            auto add = [&](const std::string& x, double q) { if (pack(x.data(), int(x.size()), k)) mine[k] += pr * q; };
            double q0 = 1 - indel * L; for (char c : s) q0 *= sub[code(c)][code(c)];
            add(s, q0);
            for (int j = 0; j < L; ++j) for (char b : {'A', 'C', 'G', 'T'}) if (b != s[j]) { std::string x = s; x[j] = b; add(x, q0 * sub[code(s[j])][code(b)] / sub[code(s[j])][code(s[j])]); }
            for (int j = 0; j < L; ++j) add(s.substr(0, j) + s.substr(j + 1), indel / 2);
            for (int j = 0; j <= L; ++j) for (char b : {'A', 'C', 'G', 'T'}) add(s.substr(0, j) + b + s.substr(j), indel / 8);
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

    // Wells of one read, and where its UMI lies. False when any part cannot be told.
    bool decode(const char* s, int n, Work& w, std::vector<uint8_t>& buf, int* well, int& u0, int& u1) const {
        // Every part of an in-phase read is exactly a well: nothing is left for an alignment to improve.
        {
            bool all = n >= T; uint64_t k;
            for (size_t pi = 0; all && pi < parts.size(); ++pi) {
                const Part& p = parts[pi];
                all = pack(s + p.a, p.b - p.a, k);
                if (!all) break;
                auto it = p.exact.find(k);
                if (it == p.exact.end()) all = false; else well[pi] = p.wells[it->second].same_as >= 0 ? p.wells[it->second].same_as : it->second;
            }
            if (all) { u0 = ua; u1 = ub; return true; }
        }
        buf.resize(n);
        for (int i = 0; i < n; ++i) buf[i] = code(s[i]);
        if (align(buf.data(), n, w) <= 0) return false;
        auto edge = [&](int col, int step) {                 // read position just inside column `col`, from the nearest placed column on its side
            for (int j = col; j >= 0 && j < T; j += step) if (w.at[j] >= 0) return w.at[j] + (col - j);
            return -1000000;
        };
        u0 = u1 = 0;
        std::vector<std::pair<int, int>>& span = spans_tls(); span.clear();
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const Part& p = parts[pi];
            const int L = p.b - p.a;
            if (!placed(p, [&](int j) { return w.at[j]; })) return false;
            // The part starts right after the nearest placed column on its left and ends right before the one on its right;
            // a base lost or gained inside it shows as a length off by one.
int l, r; anchored(p, [&](int j) { return w.at[j]; }, l, r);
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
            well[pi] = p.wells[bw].same_as >= 0 ? p.wells[bw].same_as : bw;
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

    // A cell primed with both oligo-dT and random hexamers carries two barcodes that differ in one part. Seen from the
    // other parts, two such wells hold the same cells: their read profiles over those parts point the same way. Wells
    // of different cells share a profile only by chance. Partners take one name, so a cell is one row.
    void find_partners(const std::vector<int>& well, const std::vector<uint64_t>& umi) {
        const size_t n = umi.size(), P = parts.size();
        int rounds = 0;
        // A cell counted under two names in one part would count twice as evidence in the others, so names found in one round
        // are used in the next until none changes.
        for (bool changed = true, last = false; changed && !last;) {
          changed = false; last = ++rounds >= 8;
          for (size_t x = 0; x < P; ++x) {
            const size_t W = parts[x].wells.size();
            auto name = [&](size_t y, int k) { const int g = parts[y].wells[size_t(k)].same_as; return g >= 0 ? g : k; };
            std::map<std::vector<int>, std::map<int, std::unordered_set<uint64_t>>> cells;       // other parts -> well -> molecules
            for (size_t i = 0; i < n; ++i) if (well[i * P] >= 0) {
                std::vector<int> k; for (size_t y = 0; y < P; ++y) if (y != x) k.push_back(name(y, well[i * P + y]));
                cells[k][well[i * P + x]].insert(umi[i]);
            }
            // Cells are the evidence, not their reads: how many settings of the other parts hold both wells? How many molecules
            // mark a cell and not stray sequence depends on the library, so every doubling is tried and paid for.
            std::vector<double> own(W, 0); double deepest = 1;
            std::map<std::pair<int, int>, double> mol;                                          // molecule pairs across two wells
            for (auto& [k, v] : cells) for (auto a = v.begin(); a != v.end(); ++a) {
                const double c = double(a->second.size());
                own[size_t(a->first)] += c * (c - 1); deepest = std::max(deepest, c);
                for (auto b = std::next(a); b != v.end(); ++b) mol[{a->first, b->first}] += c * double(b->second.size());
            }
            const int levels = 1 + int(std::log2(deepest));
            const double limit = std::log(0.01 / (0.5 * double(W) * double(W) * levels));
            std::vector<double> best_p(W, 0); std::vector<int> best(W, -1);
            for (int lv = 0; lv < levels; ++lv) {
                std::vector<double> seen(W, 0); std::map<std::pair<int, int>, double> both; double all = 0, pairs = 0;
                std::vector<int> here;
                for (auto& [k, v] : cells) {
                    here.clear(); for (auto& [i, u] : v) if (u.size() >= (size_t(1) << lv)) here.push_back(i);
                    for (size_t i = 0; i < here.size(); ++i) { seen[size_t(here[i])] += 1; all += 1; for (size_t j = i + 1; j < here.size(); ++j) { both[{here[i], here[j]}] += 1; pairs += 1; } }
                }
                for (auto& [ab, t] : both) {
                    const size_t a = size_t(ab.first), b = size_t(ab.second);
                    const double chance = 2 * pairs * seen[a] * seen[b] / (all * all), lp = log_pois_upper(t, chance);
                    if (lp > limit || mol[ab] * (1 - chance / t) <= 0.5 * std::sqrt(own[a] * own[b])) continue;      // more alike than not
                    if (lp < best_p[a]) { best_p[a] = lp; best[a] = int(b); }
                    if (lp < best_p[b]) { best_p[b] = lp; best[b] = int(a); }
                }
            }
            std::vector<int> root(W); for (size_t a = 0; a < W; ++a) root[a] = int(a);
            auto find = [&](int a) { while (root[size_t(a)] != a) a = root[size_t(a)]; return a; };
            for (size_t a = 0; a < W; ++a) if (best[a] >= 0) {                                    // wells are sorted by count: the commonest names the group
                const int i = find(int(a)), j = find(best[a]);
                if (i != j) root[size_t(std::max(i, j))] = std::min(i, j);
            }
            for (size_t a = 0; a < W; ++a) { const int g = find(int(a)), now = g != int(a) ? g : -1; changed |= parts[x].wells[a].same_as != now; parts[x].wells[a].same_as = now; }
          }
        }
    }
    std::string sub_str() const { std::ostringstream o; o.precision(6); for (auto& r : sub) for (double x : r) o << ' ' << x; return o.str(); }
    std::string dump() const {
        std::ostringstream o; o.precision(6);
        o << T << ' ' << J << ' ' << ins << ' ' << del << ' ' << brk << ' ' << stay << ' ' << err << ' ' << indel << sub_str() << ' ' << ua << ' ' << ub << ' ' << consensus;
        for (float x : start) o << ' ' << x;
        for (int j = 0; j < T; ++j) { o << ' ' << int(cls[j]); for (int b = 0; b < 4; ++b) o << ' ' << lod[j][b]; }
        o << ' ' << parts.size();
        for (const auto& p : parts) { o << ' ' << p.a << ' ' << p.b << ' ' << p.wells.size(); for (const auto& w : p.wells) o << ' ' << w.seq << ' ' << w.count << ' ' << w.same_as; }
        return o.str();
    }
    bool parse(const std::string& s) {
        auto ok_log = [](float x, bool strictly_neg) {
            return std::isfinite(x) && x >= -1000.0f && (strictly_neg ? x < 0.0f : x <= 0.0f);
        };
        auto ok_lod = [](float x) { return std::isfinite(x) && x >= -1000.0f && x <= 1000.0f; };
        auto ok_start = [](float x) { return std::isfinite(x) && x >= -1e6f && x <= 0.0f; };
        auto ok_cons = [](const std::string& c, int len) {
            if (int(c.size()) != len) return false;
            for (char ch : c) if (ch != 'A' && ch != 'C' && ch != 'G' && ch != 'T' && ch != 'N') return false;
            return true;
        };
        LinkedLayout tmp;
        std::istringstream i(s); size_t np = 0;
        if (!(i >> tmp.T >> tmp.J >> tmp.ins >> tmp.del >> tmp.brk >> tmp.stay >> tmp.err >> tmp.indel
                >> tmp.sub[0][0] >> tmp.sub[0][1] >> tmp.sub[0][2] >> tmp.sub[0][3]
                >> tmp.sub[1][0] >> tmp.sub[1][1] >> tmp.sub[1][2] >> tmp.sub[1][3]
                >> tmp.sub[2][0] >> tmp.sub[2][1] >> tmp.sub[2][2] >> tmp.sub[2][3]
                >> tmp.sub[3][0] >> tmp.sub[3][1] >> tmp.sub[3][2] >> tmp.sub[3][3]
                >> tmp.ua >> tmp.ub >> tmp.consensus)) return false;
        if (tmp.T < 1 || tmp.T > 1000 || tmp.J < 1 || tmp.J > 100) return false;
        if (!ok_log(tmp.ins, true) || !ok_log(tmp.del, true) || !ok_log(tmp.brk, true) || !ok_log(tmp.stay, false)) return false;
        if (!std::isfinite(tmp.err) || tmp.err < 0.0 || tmp.err >= 1.0) return false;
        if (!std::isfinite(tmp.indel) || tmp.indel < 0.0 || tmp.indel >= 1.0) return false;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                if (!std::isfinite(tmp.sub[a][b]) || tmp.sub[a][b] <= 0.0 || tmp.sub[a][b] > 1.0) return false;
            }
        }
        if (!ok_cons(tmp.consensus, tmp.T)) return false;
        if (tmp.ua > tmp.ub || !((tmp.ua == 0 && tmp.ub == 0) || (tmp.ua >= 0 && tmp.ub <= tmp.T))) return false;
        tmp.start.resize(size_t(2 * tmp.J + 1));
        for (float& x : tmp.start) if (!(i >> x) || !ok_start(x)) return false;
        tmp.lod.assign(size_t(tmp.T), {}); tmp.cls.assign(size_t(tmp.T), 0);
        for (int j = 0; j < tmp.T; ++j) {
            int c = -1;
            if (!(i >> c) || c < 0 || c > 3) return false;
            tmp.cls[size_t(j)] = uint8_t(c);
            for (int b = 0; b < 4; ++b) if (!(i >> tmp.lod[size_t(j)][size_t(b)]) || !ok_lod(tmp.lod[size_t(j)][size_t(b)])) return false;
        }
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
