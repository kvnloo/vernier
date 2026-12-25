// vernier_transcript.hpp — align a read to what a molecule is: joined exons followed by a poly(A) tail.
//
// A mature transcript has no cuts. Aligned to the genome it has one at every junction, and a gap close to a junction, an
// exon too short to hold a seed, or an exon at the end of the read costs it points that an unspliced copy of the same
// sequence elsewhere never loses. Reads with sequencing gaps then drift to the copy. Here the read is laid along the
// annotated transcript itself, from one exact match to the next, so that equal sequences score equally. The tail is
// weighed separately: every annotated transcript has one, so a run of A next to a copy is no evidence for the copy.
//
// Included by vernier_core.hpp, inside namespace vernier, after the scoring model and the splice model.
#pragma once

struct FreeEnd {
    double score = 0.0;                                      // best score with the end inside the transcript
    int q = 0, t = 0;                                        // read and transcript bases used by it
    double tail = 0.0;                                       // what the best end in the tail adds
};

static constexpr double CLIP_COST = 0.35;                    // per read base left out, as everywhere in this aligner

// Banded affine alignment of q[0, ql) to t[0, tl), both starts pinned, end free. t[body, tl) is the tail. Using a read base
// saves its CLIP_COST. With `bt`, the choices of every cell are kept for trace_free_end.
static inline FreeEnd extend_free_scalar(const uint8_t* q, int ql, const uint8_t* t, int tl, int body, int band, const ScoringModel& sm, uint8_t* bt) {
    const float NEG = -1e15f, go = float(sm.gap_open), ge = float(sm.gap_ext), cl = float(CLIP_COST), mt = float(sm.match) + cl, mx = float(sm.mismatch) + cl;
    const int W = 2 * band + 1, WP = W + 2;
    thread_local std::vector<float> buf;
    buf.assign(6 * size_t(WP), NEG);
    float *Mp = buf.data(), *Ip = Mp + WP, *Dp = Ip + WP, *Mc = Dp + WP, *Ic = Mc + WP, *Dc = Ic + WP;
    Mp[band + 1] = 0.0f;
    for (int j = 1; j <= std::min(tl, band); ++j) { Dp[j + band + 1] = go + float(j - 1) * ge; if (bt) bt[j + band] = (j > 1) ? 8 : 0; }
    float best = 0.0f, all = 0.0f; int bi = 0, bj = 0;
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band), j_hi = std::min(tl, i + band);
        if (j_lo > j_hi) break;
        const int k_lo = j_lo - i + band, k_hi = j_hi - i + band;
        Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
        for (int j = j_lo; j <= j_hi; ++j) {
            const int c = j - i + band + 1;
            const float fm = Mp[c + 1] + go + cl, fi = Ip[c + 1] + ge + cl;
            uint8_t fl = (fi >= fm) ? 4 : 0;
            Ic[c] = std::max(fm, fi);
            if (j == 0) { Mc[c] = Dc[c] = NEG; }
            else {
                const float dm = Mc[c - 1] + go, dd = Dc[c - 1] + ge;
                if (dd >= dm) fl |= 8;
                Dc[c] = std::max(dm, dd);
                float pm = Mp[c]; uint8_t mp = 0;
                if (Ip[c] > pm) { pm = Ip[c]; mp = 1; }
                if (Dp[c] > pm) { pm = Dp[c]; mp = 2; }
                Mc[c] = pm + ((q[i - 1] < 4 && q[i - 1] == t[j - 1]) ? mt : mx);
                fl |= mp;
                if (Mc[c] > all) all = Mc[c];
                if (j <= body && Mc[c] > best) { best = Mc[c]; bi = i; bj = j; }
            }
            if (bt) bt[size_t(i) * size_t(W) + size_t(c - 1)] = fl;
        }
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    return {double(best), bi, bj, double(all) - double(best)};
}

#if VERNIER_HAS_X86_SIMD
__attribute__((target("avx2,fma")))
static inline int first_equal_avx2(const float* p, int n, float v) {
    const __m256 w = _mm256_set1_ps(v);
    int i = 0;
    while (i + 8 <= n && !_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + i), w, _CMP_EQ_OQ))) i += 8;
    while (i + 1 < n && p[i] != v) ++i;
    return i;
}

// The same recurrence and tie rules, eight cells at a time. The score rises in most rows, so the place of the best cell is
// looked up only once the rise ends: until then its row is still at hand.
__attribute__((target("avx2,fma")))
static inline FreeEnd extend_free_avx2(const uint8_t* q, int ql, const uint8_t* t0, int tl, int body, int band, const ScoringModel& sm) {
    const float NEG = -1e15f, go = float(sm.gap_open), ge = float(sm.gap_ext), cl = float(CLIP_COST), mt = float(sm.match) + cl, mx = float(sm.mismatch) + cl;
    const int stride = (2 * band + 3 + 8 + 7 + 8) & ~7;
    thread_local std::vector<float> buf;
    thread_local std::vector<uint8_t> pad;                   // the transcript with room on both sides: rows are done in whole vectors
    buf.assign(6 * size_t(stride), NEG);
    pad.assign(size_t(tl) + 32, 9);
    std::memcpy(pad.data() + 8, t0, size_t(tl));
    const uint8_t* t = pad.data() + 8;
    float *Mp = buf.data(), *Ip = Mp + stride, *Dp = Ip + stride, *Mc = Dp + stride, *Ic = Mc + stride, *Dc = Ic + stride;
    const __m256 vgi = _mm256_set1_ps(go + cl), vei = _mm256_set1_ps(ge + cl), vgo = _mm256_set1_ps(go), vm = _mm256_set1_ps(mt), vx = _mm256_set1_ps(mx), none = _mm256_set1_ps(NEG);
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), inside = _mm256_set1_epi32(body);
    Mp[band + 1] = 0.0f;
    for (int j = 1; j <= std::min(tl, band); ++j) Dp[j + band + 1] = go + float(j - 1) * ge;
    float best = 0.0f, all = 0.0f; int bi = 0, bj = 0;
    int last = 0;
    bool look = false;                                       // the best cell is in the row before, column unknown
    const auto place = [&](const float* row, int i) {
        const int off = band - i + 1, x0 = std::max(1, i - band), e = std::min(std::min(tl, i + band), body);
        bi = i; bj = x0 + first_equal_avx2(row + x0 + off, e - x0 + 1, best); look = false;
    };
    for (int i = 1; i <= ql; ++i) {
        const int j_lo = std::max(0, i - band), j_hi = std::min(tl, i + band), off = band - i + 1;
        if (j_lo > j_hi) break;
        const uint8_t qb = q[i - 1];
        const __m256i vq = _mm256_set1_epi32(qb < 4 ? int(qb) : 99), end = _mm256_set1_epi32(j_hi);
        // The cell one further on is taken from two whole vectors: a load that straddles two fresh stores would wait for both.
        __m256 m0 = _mm256_loadu_ps(Mp + j_lo + off), i0 = _mm256_loadu_ps(Ip + j_lo + off), before = none;
        __m256 row = none, in = none;
        float carry = NEG;
        for (int j = j_lo; j <= j_hi + 1; j += 8) {
            const int c = j + off;
            const __m256 m1 = _mm256_loadu_ps(Mp + c + 8), i1 = _mm256_loadu_ps(Ip + c + 8);
            const auto on = [&](__m256 a, __m256 b) __attribute__((target("avx2,fma"))) { return _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(_mm256_permute2f128_ps(a, b, 0x21)), _mm256_castps_si256(a), 4)); };
            const __m256i vj = _mm256_add_epi32(_mm256_set1_epi32(j), lanes);
            const __m256 past = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vj, end));
            const __m256 ic = _mm256_max_ps(_mm256_add_ps(on(m0, m1), vgi), _mm256_add_ps(on(i0, i1), vei));
            const __m256 eq = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t + j - 1))), vq));
            const __m256 pm = _mm256_max_ps(m0, _mm256_max_ps(i0, _mm256_loadu_ps(Dp + c)));
            const __m256 mc = _mm256_blendv_ps(_mm256_add_ps(pm, _mm256_blendv_ps(vx, vm, eq)), none, past);
            const __m256 left = _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(mc), _mm256_castps_si256(_mm256_permute2f128_ps(before, mc, 0x21)), 12));
            const __m256 dc = avx2_prefix_max_8f(_mm256_add_ps(left, vgo), ge, carry);
            _mm256_storeu_ps(Mc + c, mc);
            _mm256_storeu_ps(Ic + c, _mm256_blendv_ps(ic, none, past));
            _mm256_storeu_ps(Dc + c, _mm256_blendv_ps(dc, none, past));
            row = _mm256_max_ps(row, mc);
            in = _mm256_max_ps(in, _mm256_blendv_ps(mc, none, _mm256_castsi256_ps(_mm256_cmpgt_epi32(vj, inside))));
            const __m128 hi = _mm256_extractf128_ps(dc, 1);
            carry = _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, 3)) + ge;
            m0 = m1; i0 = i1; before = mc;
        }
        const auto most = [](__m256 v) __attribute__((target("avx2,fma"))) {
            __m128 x = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            x = _mm_max_ps(x, _mm_movehl_ps(x, x));
            return _mm_cvtss_f32(_mm_max_ss(x, _mm_shuffle_ps(x, x, 1)));
        };
        all = std::max(all, most(row));
        const float here = most(in);
        if (here > best) { best = here; look = true; }
        else if (look) place(Mp, i - 1);
        last = i;
        std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
    }
    if (look) place(Mp, last);
    return {double(best), bi, bj, double(all) - double(best)};
}
#endif

static inline FreeEnd extend_free(const uint8_t* q, int ql, const uint8_t* t, int tl, int body, int band, const ScoringModel& sm, uint8_t* bt = nullptr) {
    if (ql <= 0 || tl <= 0) return {};
#if VERNIER_HAS_X86_SIMD
    if (!bt && cpu_has_avx2_fma()) return extend_free_avx2(q, ql, t, tl, body, band, sm);
#endif
    return extend_free_scalar(q, ql, t, tl, body, band, sm, bt);
}

// Lays the read along annotated transcripts, holding on to its exact matches: between two of them the read is aligned to the
// transcript end to end, beyond the outermost ones with a free end. Isoforms share most of these stretches, and each distinct
// stretch is aligned once per locus.
struct TranscriptAligner {
    struct Hold { uint32_t q, n; uint64_t r; };              // an exact match, in read order
    using Parts = std::vector<std::pair<uint64_t, uint64_t>>;
    struct Stretch { int kind; uint32_t q0, q1; size_t tail; Parts parts; FreeEnd end; };      // kind: -1 before, 0 between, +1 after
    std::vector<uint8_t> read, bases, codes, bt;             // the read as codes, in alignment direction; scratch
    std::vector<Stretch> known;
    std::vector<Hold> kept;
    std::vector<uint64_t> kept_t;
    std::vector<size_t> path;
    Parts parts;

    void set_read(const std::string& s) { read.resize(s.size()); for (size_t i = 0; i < s.size(); ++i) read[i] = base2bit(s[i]); }
    void new_locus() { known.clear(); }
    static int band_of(int n) { return std::clamp(n / 8, 14, 160); }

    // Transcript bases [t0, t1) as genome parts, in genome order; t counts from the transcript's lower genome end.
    static void parts_of(const TxRecord& tr, uint64_t t0, uint64_t t1, Parts& out) {
        out.clear();
        uint64_t at = 0;
        for (const auto& [a, b] : tr.exons) {
            const uint64_t n = b - a, lo = std::max(t0, at), hi = std::min(t1, at + n);
            if (lo < hi) out.push_back({a + (lo - at), a + (hi - at)});
            at += n;
            if (at >= t1) break;
        }
    }
    static void bases_of(const PackedGenome& g, const Parts& ps, std::vector<uint8_t>& out) {
        out.clear();
        for (const auto& [a, b] : ps) {
            const size_t w = out.size(), n = size_t(b - a);
            out.resize(w + n);
            if (!g.has_n(a, n)) g.extract_bases_fast(a, uint32_t(n), out.data() + w);
            else for (size_t i = 0; i < n; ++i) out[w + i] = g.get_base_safe(a + i);
        }
    }
    static double between(const uint8_t* q, int ql, const uint8_t* t, int tl, const ScoringModel& sm) {
        if (ql == 0 && tl == 0) return 0.0;
        if (ql == 0 || tl == 0) return sm.gap_open + double(std::max(ql, tl) - 1) * sm.gap_ext;
        if (ql == tl) {                                      // two gaps cost more than this many mismatches
            int x = 0;
            for (int i = 0; i < ql; ++i) x += !(q[i] < 4 && q[i] == t[i]);
            const double flat = double(ql - x) * sm.match + double(x) * sm.mismatch;
            if (flat >= double(ql - 1) * sm.match + 2.0 * sm.gap_open) return flat;
        }
        const int band = std::abs(tl - ql) + band_of(ql);
#if VERNIER_HAS_X86_SIMD
        if (cpu_has_avx2_fma()) return exon_dp_score_avx2(ql, tl, band, q, t, sm.gap_open, sm.gap_ext, sm.match, sm.mismatch);
#endif
        return pinned(q, ql, t, tl, band, sm, nullptr);
    }
    // Both ends pinned; with `ops`, the steps from first to last.
    static double pinned(const uint8_t* q, int ql, const uint8_t* t, int tl, int band, const ScoringModel& sm, std::vector<char>* ops) {
        const double NEG = -1e15;
        const int W = 2 * band + 1, WP = W + 2;
        std::vector<double> buf(6 * size_t(WP), NEG);
        std::vector<uint8_t> from(ops ? size_t(ql + 1) * size_t(W) : 0, 0);
        double *Mp = buf.data(), *Ip = Mp + WP, *Dp = Ip + WP, *Mc = Dp + WP, *Ic = Mc + WP, *Dc = Ic + WP;
        Mp[band + 1] = 0.0;
        for (int j = 1; j <= std::min(tl, band); ++j) { Dp[j + band + 1] = sm.gap_open + (j - 1) * sm.gap_ext; if (ops) from[size_t(j + band)] = j > 1 ? 8 : 0; }
        for (int i = 1; i <= ql; ++i) {
            const int j_lo = std::max(0, i - band), j_hi = std::min(tl, i + band);
            const int k_lo = j_lo - i + band, k_hi = j_hi - i + band;
            Mc[k_lo] = Ic[k_lo] = Dc[k_lo] = Mc[k_hi + 2] = Ic[k_hi + 2] = Dc[k_hi + 2] = NEG;
            for (int j = j_lo; j <= j_hi; ++j) {
                const int c = j - i + band + 1;
                const double fm = Mp[c + 1] + sm.gap_open, fi = Ip[c + 1] + sm.gap_ext;
                uint8_t fl = fi >= fm ? 4 : 0;
                Ic[c] = std::max(fm, fi);
                if (j == 0) Mc[c] = Dc[c] = NEG;
                else {
                    const double dm = Mc[c - 1] + sm.gap_open, dd = Dc[c - 1] + sm.gap_ext;
                    if (dd >= dm) fl |= 8;
                    Dc[c] = std::max(dm, dd);
                    double pm = Mp[c]; uint8_t mp = 0;
                    if (Ip[c] > pm) { pm = Ip[c]; mp = 1; }
                    if (Dp[c] > pm) { pm = Dp[c]; mp = 2; }
                    Mc[c] = pm + ((q[i - 1] < 4 && q[i - 1] == t[j - 1]) ? sm.match : sm.mismatch);
                    fl |= mp;
                }
                if (ops) from[size_t(i) * size_t(W) + size_t(c - 1)] = fl;
            }
            std::swap(Mp, Mc); std::swap(Ip, Ic); std::swap(Dp, Dc);
        }
        const int c = tl - ql + band + 1;
        double best = Mp[c]; uint8_t state = 0;
        if (Ip[c] > best) { best = Ip[c]; state = 1; }
        if (Dp[c] > best) { best = Dp[c]; state = 2; }
        if (ops) {
            ops->clear();
            steps(from, band, ql, tl, state, *ops);
            std::reverse(ops->begin(), ops->end());
        }
        return best;
    }
    static void steps(const std::vector<uint8_t>& from, int band, int i, int j, uint8_t state, std::vector<char>& ops) {
        const int W = 2 * band + 1;
        while (i > 0 || j > 0) {
            const int k = j - i + band;
            const uint8_t f = (k >= 0 && k < W) ? from[size_t(i) * size_t(W) + size_t(k)] : 0;
            if (state == 0 && i > 0 && j > 0) { ops.push_back('M'); state = f & 3; --i; --j; }
            else if (state == 1 && i > 0) { ops.push_back('I'); state = (f & 4) ? 1 : 0; --i; }
            else if (j > 0) { ops.push_back('D'); state = (f & 8) ? 2 : 0; --j; }
            else { ops.push_back('I'); --i; }
        }
    }

    // One stretch: `parts` in genome order, its poly(A) tail (if any) on the outer side.
    size_t stretch(const PackedGenome& g, const ScoringModel& sm, int kind, uint32_t q0, uint32_t q1, size_t tail, uint8_t tail_base) {
        for (size_t i = 0; i < known.size(); ++i) if (known[i].kind == kind && known[i].q0 == q0 && known[i].q1 == q1 && known[i].tail == tail && known[i].parts == parts) return i;
        Stretch s{kind, q0, q1, tail, parts, {}};
        bases_of(g, parts, bases);
        const int ql = int(q1 - q0), body = int(bases.size());
        if (kind == 0) { s.end.score = between(read.data() + q0, ql, bases.data(), body, sm); s.end.q = ql; s.end.t = body; }
        else {
            const uint8_t* q = read.data() + q0;
            if (kind < 0) { std::reverse(bases.begin(), bases.end()); codes.assign(read.begin() + q0, read.begin() + q1); std::reverse(codes.begin(), codes.end()); q = codes.data(); }
            bases.resize(size_t(body) + tail, tail_base);
            s.end = extend_free(q, ql, bases.data(), int(bases.size()), body, band_of(ql), sm);
        }
        known.push_back(std::move(s));
        return known.size() - 1;
    }

    // Returns the score with the tail; `out` receives the alignment when it beats out.score.
    double lay(AlignmentResult& out, double cur_rank, const PackedGenome& g, const ScoringModel& sm, const TxRecord& tr, const std::vector<Hold>& holds, bool is_rc, bool need_cigar) {
        const uint32_t L = uint32_t(read.size());
        kept.clear(); kept_t.clear();
        uint64_t at = 0, size = 0;
        size_t e = 0;
        for (const auto& [a, b] : tr.exons) size += b - a;
        for (const Hold& h : holds) {                        // those that lie inside an exon, one after the other
            while (e < tr.exons.size() && tr.exons[e].second <= h.r) { at += tr.exons[e].second - tr.exons[e].first; ++e; }
            if (e == tr.exons.size()) break;
            if (h.r < tr.exons[e].first || h.r + h.n > tr.exons[e].second) continue;
            Hold k = h;
            uint64_t x = at + (h.r - tr.exons[e].first);
            if (!kept.empty()) {                             // seeds may overlap: the later one gives way
                const uint32_t q_end = kept.back().q + kept.back().n;
                const uint64_t t_end = kept_t.back() + kept.back().n, cut = std::max<uint64_t>(q_end > k.q ? q_end - k.q : 0, t_end > x ? t_end - x : 0);
                if (cut + 4 > k.n) continue;
                k.q += uint32_t(cut); k.r += cut; k.n -= uint32_t(cut); x += cut;
            }
            kept.push_back(k); kept_t.push_back(x);
        }
        if (kept.empty()) return -1e18;
        // No alignment along this transcript can score more than this: bases it leaves out or adds cost a gap each time.
        double most = 0.0;
        for (size_t i = 0; i + 1 < kept.size(); ++i) {
            const double q = double(kept[i + 1].q) - double(kept[i].q + kept[i].n), x = double(kept_t[i + 1]) - double(kept_t[i] + kept[i].n), d = std::abs(q - x);
            if (d > 0.0) most += sm.gap_open + (d - 1.0) * sm.gap_ext;
        }
        if (most + double(L) * sm.match <= cur_rank) return -1e18;
        path.assign(kept.size() + 1, SIZE_MAX);              // before, between ..., after
        double score = -CLIP_COST * double(L), tail = 0.0;
        const uint32_t q0 = kept.front().q, q1 = kept.back().q + kept.back().n;
        const uint64_t t0 = kept_t.front(), t1 = kept_t.back() + kept.back().n;
        const uint8_t tail_base = tr.strand < 0 ? 3 : 0;
        for (size_t i = 0; i < kept.size(); ++i) {
            uint32_t same = 0;                               // seeds up to two bases apart were joined: a match may hold a mismatch
            for (uint32_t k = 0; k < kept[i].n; ++k) same += read[kept[i].q + k] < 4 && read[kept[i].q + k] == g.get_base_safe(kept[i].r + k);
            score += double(same) * sm.match + double(kept[i].n - same) * sm.mismatch + CLIP_COST * double(kept[i].n);
            if (i + 1 == kept.size()) break;
            parts_of(tr, kept_t[i] + kept[i].n, kept_t[i + 1], parts);
            path[i + 1] = stretch(g, sm, 0, kept[i].q + kept[i].n, kept[i + 1].q, 0, 0);
            score += known[path[i + 1]].end.score + CLIP_COST * double(kept[i + 1].q - kept[i].q - kept[i].n);
        }
        if (score + double(q0 + (L - q1)) * (sm.match + CLIP_COST) <= cur_rank) return -1e18;      // not even with perfect ends
        if (q0) {
            const uint64_t want = q0 + uint32_t(band_of(int(q0)));
            parts_of(tr, t0 > want ? t0 - want : 0, t0, parts);
            path.front() = stretch(g, sm, -1, 0, q0, tr.strand < 0 && want > t0 ? size_t(want - t0) : 0, tail_base);
            score += known[path.front()].end.score; tail += known[path.front()].end.tail;
        }
        if (q1 < L) {
            const uint64_t want = (L - q1) + uint32_t(band_of(int(L - q1))), left = size - t1;
            parts_of(tr, t1, std::min(size, t1 + want), parts);
            path.back() = stretch(g, sm, +1, q1, L, tr.strand > 0 && want > left ? size_t(want - left) : 0, tail_base);
            score += known[path.back()].end.score; tail += known[path.back()].end.tail;
        }
        if (score + tail <= cur_rank + 1e-6) return score + tail;
        const FreeEnd l = q0 ? known[path.front()].end : FreeEnd{}, r = q1 < L ? known[path.back()].end : FreeEnd{};
        Parts blocks;
        parts_of(tr, t0 - uint64_t(l.t), t1 + uint64_t(r.t), blocks);
        // exons that touch are one block
        size_t w = 0;
        for (size_t i = 1; i < blocks.size(); ++i) { if (blocks[i].first == blocks[w].second) blocks[w].second = blocks[i].second; else blocks[++w] = blocks[i]; }
        blocks.resize(w + 1);
        uint64_t loc = 0;
        const uint32_t cid = g.global_to_chrom(blocks.front().first, loc);
        const uint64_t c0 = g.chroms[cid].offset;
        out.reset();
        out.mapped = true; out.is_rc = is_rc; out.chrom_idx = cid; out.score = score; out.gapped = true;
        out.ref_start = blocks.front().first - c0; out.ref_end = blocks.back().second - c0;
        out.lead_soft_clip = q0 - uint32_t(l.q); out.trail_soft_clip = L - q1 - uint32_t(r.q);
        out.splice_strand = blocks.size() > 1 ? tr.strand : 0;
        for (size_t i = 0; i + 1 < blocks.size(); ++i) out.junctions.push_back({blocks[i].second - c0, blocks[i + 1].first - c0});
        if (need_cigar) {
            std::vector<char> ops, some;
            if (q0) {
                const Stretch& s = known[path.front()];
                bases_of(g, s.parts, bases); std::reverse(bases.begin(), bases.end());
                codes.assign(read.begin(), read.begin() + q0); std::reverse(codes.begin(), codes.end());
                const int body = int(bases.size()), band = band_of(int(q0));
                bases.resize(size_t(body) + s.tail, tail_base);
                bt.assign(size_t(q0 + 1) * size_t(2 * band + 1), 0);
                extend_free(codes.data(), int(q0), bases.data(), int(bases.size()), body, band, sm, bt.data());
                steps(bt, band, l.q, l.t, 0, ops);
            }
            for (size_t i = 0; i < kept.size(); ++i) {
                ops.insert(ops.end(), kept[i].n, 'M');
                if (i + 1 == kept.size()) break;
                const Stretch& s = known[path[i + 1]];
                bases_of(g, s.parts, bases);
                const int ql = int(s.q1 - s.q0), tl = int(bases.size());
                // the same steps whichever strand the read came from: aligned in the smaller of its two orientations
                codes.assign(read.begin() + s.q0, read.begin() + s.q1);
                const auto turn = [](std::vector<uint8_t>& v) { std::reverse(v.begin(), v.end()); for (auto& b : v) if (b < 4) b = uint8_t(3 - b); };
                std::vector<uint8_t> q2(codes), t2(bases);
                turn(q2); turn(t2);
                const bool flip = std::tie(q2, t2) < std::tie(codes, bases);
                pinned(flip ? q2.data() : codes.data(), ql, flip ? t2.data() : bases.data(), tl, std::abs(tl - ql) + band_of(ql), sm, &some);
                if (flip) std::reverse(some.begin(), some.end());
                ops.insert(ops.end(), some.begin(), some.end());
            }
            if (q1 < L) {
                const Stretch& s = known[path.back()];
                bases_of(g, s.parts, bases);
                const int body = int(bases.size()), rq = int(L - q1), band = band_of(rq);
                bases.resize(size_t(body) + s.tail, tail_base);
                bt.assign(size_t(rq + 1) * size_t(2 * band + 1), 0);
                extend_free(read.data() + q1, rq, bases.data(), int(bases.size()), body, band, sm, bt.data());
                some.clear();
                steps(bt, band, r.q, r.t, 0, some);
                ops.insert(ops.end(), some.rbegin(), some.rend());
            }
            auto put = [&](int len, char op) { if (len <= 0) return; if (!out.cigar.empty() && out.cigar.back().second == op) out.cigar.back().first += len; else out.cigar.push_back({len, op}); };
            put(int(out.lead_soft_clip), 'S');
            size_t b = 0; uint64_t pos = blocks[0].first;
            for (char op : ops) {
                if (op != 'I' && pos == blocks[b].second) { put(int(blocks[b + 1].first - pos), 'N'); pos = blocks[++b].first; }
                put(1, op);
                if (op != 'I') ++pos;
            }
            put(int(out.trail_soft_clip), 'S');
        }
        out.ref_blocks = std::move(blocks);
        return score + tail;
    }
};
