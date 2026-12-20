#include "vernier_core.hpp"
#include "vernier_quant.hpp"
#include "vernier_sra.hpp"
#include "vernier_shard.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <queue>
#include <sys/stat.h>
#include <thread>
#include <zlib.h>

static bool is_non_seekable_path(const std::string& path) {
    if (path == "-") return true;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false; // let fopen report ENOENT
    return !S_ISREG(st.st_mode);
}

using namespace vernier;

static std::string json_escape(const std::string& s) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string o; o.reserve(s.size() + 8);
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc == '"' || uc == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (uc == '\b') o += "\\b";
        else if (uc == '\f') o += "\\f";
        else if (uc == '\n') o += "\\n";
        else if (uc == '\r') o += "\\r";
        else if (uc == '\t') o += "\\t";
        else if (uc < 0x20) {
            o += "\\u00";
            o.push_back(HEX[(uc >> 4) & 0xF]);
            o.push_back(HEX[uc & 0xF]);
        } else {
            o.push_back(c);
        }
    }
    return o;
}

// Strict FASTQ reader:
// - Uses direct FILE* fread for plain FASTQ.
// - Uses explicit zlib inflateInit2(16 + MAX_WBITS) for gzip so truncated/corrupt gzip members
//   (missing CRC32/ISIZE trailer) ALWAYS raise std::runtime_error instead of silent EOF!
// - Raises std::runtime_error on truncated/partial 4-line FASTQ records!
struct GzFastqReader {
    FILE* fp = nullptr;
    bool owns_fp = true;
    bool is_gz = false;
    z_stream zs{};
    bool zs_inited = false;
    bool gz_stream_ended = false;
    std::vector<unsigned char> in_buf;
    std::vector<char> buf;
    size_t pos = 0, len = 0;

    explicit GzFastqReader(const std::string& path) : in_buf(1 << 19), buf(1 << 21) {
        if (path == "-") {
            fp = stdin;
            owns_fp = false;
        } else {
            fp = std::fopen(path.c_str(), "rb");
            if (!fp) throw std::runtime_error("Cannot open FASTQ: " + path);
        }
        // Peek 2 magic bytes WITHOUT rewind() so FIFOs, pipes, and stdin stream cleanly!
        unsigned char magic[2] = {0, 0};
        size_t nr = std::fread(magic, 1, 2, fp);
        if (nr == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
            is_gz = true;
            std::memset(&zs, 0, sizeof(zs));
            if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
                if (owns_fp) std::fclose(fp);
                fp = nullptr;
                throw std::runtime_error("Failed to initialize zlib inflate for: " + path);
            }
            zs_inited = true;
            in_buf[0] = magic[0];
            in_buf[1] = magic[1];
            zs.next_in = in_buf.data();
            zs.avail_in = 2;
        } else if (nr > 0) {
            std::memcpy(buf.data(), magic, nr);
            pos = 0;
            len = nr;
        }
    }
    ~GzFastqReader() {
        if (zs_inited) inflateEnd(&zs);
        if (fp && owns_fp) std::fclose(fp);
    }

    size_t fill_buf() {
        if (!is_gz) {
            size_t r = std::fread(buf.data(), 1, buf.size(), fp);
            if (std::ferror(fp)) throw std::runtime_error("I/O error reading plain FASTQ");
            return r;
        }
        if (gz_stream_ended) return 0;
        zs.next_out = reinterpret_cast<Bytef*>(buf.data());
        zs.avail_out = static_cast<uInt>(buf.size());
        while (zs.avail_out == static_cast<uInt>(buf.size())) {
            if (zs.avail_in == 0) {
                size_t nr = std::fread(in_buf.data(), 1, in_buf.size(), fp);
                if (std::ferror(fp)) throw std::runtime_error("I/O error reading gzip FASTQ");
                if (nr == 0) {
                    throw std::runtime_error("Truncated gzip FASTQ stream (unexpected EOF before gzip trailer)");
                }
                zs.next_in = in_buf.data();
                zs.avail_in = static_cast<uInt>(nr);
            }
            int ret = inflate(&zs, Z_NO_FLUSH);
            if (ret == Z_STREAM_END) {
                if (zs.avail_in > 0) {
                    if (inflateReset(&zs) != Z_OK) throw std::runtime_error("Failed inflateReset on multi-member gzip");
                } else {
                    size_t nr = std::fread(in_buf.data(), 1, in_buf.size(), fp);
                    if (std::ferror(fp)) throw std::runtime_error("I/O error reading gzip FASTQ");
                    if (nr == 0) {
                        gz_stream_ended = true;
                        break;
                    }
                    zs.next_in = in_buf.data();
                    zs.avail_in = static_cast<uInt>(nr);
                    if (inflateReset(&zs) != Z_OK) throw std::runtime_error("Failed inflateReset on multi-member gzip");
                }
            } else if (ret != Z_OK) {
                throw std::runtime_error("Corrupt or truncated gzip FASTQ stream (zlib inflate error)");
            }
        }
        return buf.size() - zs.avail_out;
    }

    bool getline(std::string& out) {
        out.clear();
        while (true) {
            if (pos >= len) {
                size_t r = fill_buf();
                if (r == 0) return !out.empty();
                pos = 0; len = r;
            }
            const char* p = buf.data() + pos;
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', len - pos));
            if (nl) {
                size_t chunk = static_cast<size_t>(nl - p);
                out.append(p, chunk);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                pos = static_cast<size_t>(nl - buf.data()) + 1;
                return true;
            }
            out.append(p, len - pos);
            pos = len;
        }
    }

    bool skip_line() {
        bool saw_any = false;
        while (true) {
            if (pos >= len) {
                size_t r = fill_buf();
                if (r == 0) return saw_any;
                pos = 0; len = r;
            }
            saw_any = true;
            const char* p = buf.data() + pos;
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', len - pos));
            if (nl) {
                pos = static_cast<size_t>(nl - buf.data()) + 1;
                return true;
            }
            pos = len;
        }
    }

    bool next_read_fast(bool need_id, bool need_qual, std::string& id, std::string& seq, std::string& qual) {
        if (need_id) {
            if (!getline(id)) return false;
            size_t start = (!id.empty() && id[0] == '@') ? 1 : 0;
            size_t sp = id.find_first_of(" \t", start);
            size_t end = (sp == std::string::npos) ? id.size() : sp;
            if (start > 0) {
                std::memmove(id.data(), id.data() + start, end - start);
                id.resize(end - start);
            } else if (end < id.size()) {
                id.resize(end);
            }
        } else {
            if (!skip_line()) return false;
        }
        if (!getline(seq) || !skip_line()) {
            throw std::runtime_error("Truncated FASTQ record (incomplete 4-line entry)");
        }
        // Normalize ASCII sequence letters to uppercase (matching chemistry.py str.upper()); never modify qual.
        for (char& c : seq) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc >= 'a' && uc <= 'z') c = static_cast<char>(uc - ('a' - 'A'));
        }
        if (need_qual) {
            if (!getline(qual)) throw std::runtime_error("Truncated FASTQ record (incomplete 4-line entry)");
        } else {
            if (!skip_line()) throw std::runtime_error("Truncated FASTQ record (incomplete 4-line entry)");
        }
        return true;
    }

    bool next_read(std::string& id, std::string& seq, std::string& qual) {
        return next_read_fast(true, true, id, seq, qual);
    }

    // Strict 4-line FASTQ validation used by vernier_probe_fastqs (validates '@' header,
    // printable ASCII nucleotide sequence, '+' separator, and printable Phred quality of equal length).
    bool next_read_strict(std::string& id, std::string& seq, std::string& qual) {
        if (!getline(id)) return false;
        if (id.empty() || id[0] != '@') {
            throw std::runtime_error("Malformed FASTQ header (expected '@' prefix)");
        }
        for (char c : id) {
            unsigned char uc = static_cast<unsigned char>(c);
            if ((uc < 0x20 && uc != '\t') || uc >= 0x7F) {
                throw std::runtime_error("Malformed FASTQ header (non-ASCII or control byte)");
            }
        }
        if (!getline(seq)) {
            throw std::runtime_error("Truncated FASTQ record (missing sequence line)");
        }
        if (seq.empty()) {
            throw std::runtime_error("Malformed FASTQ record (empty sequence line)");
        }
        for (char& c : seq) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc >= 'a' && uc <= 'z') {
                uc = static_cast<unsigned char>(uc - ('a' - 'A'));
                c = static_cast<char>(uc);
            }
            if (!((uc >= 'A' && uc <= 'Z') || uc == '.' || uc == '-')) {
                throw std::runtime_error("Malformed FASTQ sequence (non-nucleotide or binary byte)");
            }
        }
        std::string plus;
        if (!getline(plus)) {
            throw std::runtime_error("Truncated FASTQ record (missing '+' separator line)");
        }
        if (plus.empty() || plus[0] != '+') {
            throw std::runtime_error("Malformed FASTQ separator (expected '+' prefix)");
        }
        for (char c : plus) {
            unsigned char uc = static_cast<unsigned char>(c);
            if ((uc < 0x20 && uc != '\t') || uc >= 0x7F) {
                throw std::runtime_error("Malformed FASTQ separator (non-ASCII or control byte)");
            }
        }
        if (!getline(qual)) {
            throw std::runtime_error("Truncated FASTQ record (missing quality line)");
        }
        if (qual.size() != seq.size()) {
            throw std::runtime_error("Malformed FASTQ record (quality length != sequence length)");
        }
        for (char c : qual) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 0x21 || uc > 0x7E) {
                throw std::runtime_error("Malformed FASTQ quality (non-printable Phred byte)");
            }
        }
        return true;
    }

    // Verify whether the reader is cleanly at EOF (or has buffered unread bytes).
    // For gzip streams whose decompressed buffer is exhausted right at an early-stop boundary,
    // triggers one fill_buf() so a truncated gzip trailer at read N is detected immediately.
    bool check_eof_at_limit(bool allow_blocking_peek) {
        if (pos < len) return false;
        if (is_gz) {
            if (gz_stream_ended) return true;
            if (!allow_blocking_peek) return false;
            size_t r = fill_buf();
            if (r == 0) return true;
            pos = 0; len = r;
            return false;
        }
        if (!allow_blocking_peek) return std::feof(fp) != 0;
        size_t r = fill_buf();
        if (r == 0) return true;
        pos = 0; len = r;
        return false;
    }
};

static inline uint64_t fnv1a_hash(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (char c : s) { h ^= uint8_t(c); h *= 0x100000001b3ULL; }
    return h;
}

// Kraft-valid universal sequential Bayesian mixture null Q_mix over aligned query bases:
//   Q_mix = (1/5) * (Q_0 + Q_KT1 + Q_KT2 + Q_KT3 + Q_per)
// where Q_0 is the genome 0-order background (bg_freq[4]), Q_KT1..3 are Krichevsky-Trofimov (alpha=0.5)
// sequential Markov predictors, and Q_per is a uniform tandem-repeat prior over periods p=1..12
// with an exact Beta(0.5, 0.5)-Binomial substitution error marginal (zero heap allocations).
// Returns the additive log-odds adjustment min(0, L_mix - n_acgt * (-log2(q_match))) in bits.
static inline double mdl_null_adjustment_bits(
    const std::string& seq,
    const AlignmentResult& r,
    const double bg_freq[4],
    size_t& n_acgt_out
) {
    n_acgt_out = 0;
    const size_t L = seq.size();
    if (L == 0) return 0.0;

    // Extract aligned query interval [qs, qe) in original seq coordinates (excluding terminal soft-clips)
    size_t lead_s = 0, trail_s = 0;
    if (!r.cigar.empty()) {
        if (r.cigar.front().second == 'S') lead_s = static_cast<size_t>(r.cigar.front().first);
        if (r.cigar.size() > 1 && r.cigar.back().second == 'S') trail_s = static_cast<size_t>(r.cigar.back().first);
    }
    size_t qs = r.is_rc ? trail_s : lead_s;
    size_t qe = (L > (r.is_rc ? lead_s : trail_s)) ? (L - (r.is_rc ? lead_s : trail_s)) : 0;
    if (qe <= qs) { qs = 0; qe = L; }

    // Precomputed log2 lookup for fast KT sequential coding (zero-overhead exact fallback for >= 4096)
    static const std::array<double, 4096> log2_i = []() {
        std::array<double, 4096> a{};
        for (size_t i = 1; i < 4096; ++i) a[i] = std::log2(double(i));
        return a;
    }();
    static const std::array<double, 4096> log2_h = []() {
        std::array<double, 4096> a{};
        for (size_t i = 0; i < 4096; ++i) a[i] = std::log2(double(i) + 0.5);
        return a;
    }();
    auto fast_log2_ratio_kt = [&](uint32_t c, uint32_t t) -> double {
        double num = (c < 4096) ? log2_h[c] : std::log2(double(c) + 0.5);
        uint32_t td = t + 2;
        double den = (td < 4096) ? log2_i[td] : std::log2(double(td));
        return den - num;
    };

    double neg_log2_bg[4];
    for (int b = 0; b < 4; ++b) neg_log2_bg[b] = -std::log2(std::max(1e-6, bg_freq[b]));
    double q_match = std::clamp(bg_freq[0]*bg_freq[0] + bg_freq[1]*bg_freq[1] + bg_freq[2]*bg_freq[2] + bg_freq[3]*bg_freq[3], 0.20, 0.60);
    double bits_per_match = -std::log2(q_match);

    uint32_t c1[4][4]{}, t1[4]{};
    uint32_t c2[16][4]{}, t2[16]{};
    uint32_t c3[64][4]{}, t3[64]{};
    uint32_t per_cnt[13][12][4]{};
    uint32_t per_rem[13]{};
    uint32_t ctx1 = 0, ctx2 = 0, ctx3 = 0;
    size_t n = 0;
    double L0 = 0.0, L1 = 0.0, L2 = 0.0, L3 = 0.0;

    auto step_base = [&](uint8_t b) {
        L0 += neg_log2_bg[b];
        L1 += (n >= 1) ? fast_log2_ratio_kt(c1[ctx1][b], t1[ctx1]) : 2.0;
        L2 += (n >= 2) ? fast_log2_ratio_kt(c2[ctx2][b], t2[ctx2]) : 2.0;
        L3 += (n >= 3) ? fast_log2_ratio_kt(c3[ctx3][b], t3[ctx3]) : 2.0;
        if (n >= 1) { c1[ctx1][b]++; t1[ctx1]++; }
        if (n >= 2) { c2[ctx2][b]++; t2[ctx2]++; }
        if (n >= 3) { c3[ctx3][b]++; t3[ctx3]++; }
        ctx1 = b;
        ctx2 = ((ctx2 << 2) | b) & 15U;
        ctx3 = ((ctx3 << 2) | b) & 63U;
        for (int p = 1; p <= 12; ++p) {
            uint32_t r_idx = per_rem[p];
            per_cnt[p][r_idx][b]++;
            per_rem[p] = (r_idx + 1U == uint32_t(p)) ? 0U : (r_idx + 1U);
        }
        ++n;
    };

    if (!r.is_rc) {
        for (size_t i = qs; i < qe; ++i) {
            uint8_t b = base2bit(seq[i]);
            if (b < 4) step_base(b);
        }
    } else {
        for (size_t i = qe; i-- > qs; ) {
            uint8_t b = base2bit(seq[i]);
            if (b < 4) step_base(static_cast<uint8_t>(3U - b));
        }
    }
    n_acgt_out = n;
    if (n == 0) return 0.0;

    // Exact Kraft-valid tandem-repeat mixture over p = 1..12 with Beta(0.5, 0.5)-Binomial error marginal
    constexpr double INV_LN2 = 1.4426950408889634;
    constexpr double LOG_PI = 1.1447298858494002;
    constexpr double LOG2_3 = 1.5849625007211560;
    constexpr double LOG2_12 = 3.5849625007211560;
    constexpr double LOG2_5 = 2.3219280948873622;
    static const std::array<double, 4096> lg_i = []() {
        std::array<double, 4096> a{};
        for (size_t i = 0; i < 4096; ++i) a[i] = std::lgamma(double(i) + 1.0);
        return a;
    }();
    static const std::array<double, 4096> lg_h = []() {
        std::array<double, 4096> a{};
        for (size_t i = 0; i < 4096; ++i) a[i] = std::lgamma(double(i) + 0.5);
        return a;
    }();
    const double lg_n1 = (n < 4096) ? lg_i[n] : std::lgamma(double(n) + 1.0);
    double lp_vals[12];
    double lp_min = 1e300;
    for (int p = 1; p <= 12; ++p) {
        size_t msum = 0;
        for (int r_idx = 0; r_idx < p; ++r_idx) {
            uint32_t mx = per_cnt[p][r_idx][0];
            if (per_cnt[p][r_idx][1] > mx) mx = per_cnt[p][r_idx][1];
            if (per_cnt[p][r_idx][2] > mx) mx = per_cnt[p][r_idx][2];
            if (per_cnt[p][r_idx][3] > mx) mx = per_cnt[p][r_idx][3];
            msum += mx;
        }
        size_t err = n - msum;
        double lge = (err < 4096) ? lg_h[err] : std::lgamma(double(err) + 0.5);
        double lgm = (msum < 4096) ? lg_h[msum] : std::lgamma(double(msum) + 0.5);
        double lp = 2.0 * double(p)
            + (lg_n1 - lge - lgm + LOG_PI) * INV_LN2
            + double(err) * LOG2_3;
        lp_vals[p - 1] = lp;
        if (lp < lp_min) lp_min = lp;
    }
    double p_sum = 0.0;
    for (int i = 0; i < 12; ++i) p_sum += std::exp2(std::max(-100.0, lp_min - lp_vals[i]));
    double Lper = LOG2_12 + lp_min - std::log2(std::max(1e-300, p_sum));

    double comps[5] = {L0, L1, L2, L3, Lper};
    double lmin = comps[0];
    for (int i = 1; i < 5; ++i) if (comps[i] < lmin) lmin = comps[i];
    double m_sum = 0.0;
    for (int i = 0; i < 5; ++i) m_sum += std::exp2(std::max(-100.0, lmin - comps[i]));
    double L_mix = LOG2_5 + lmin - std::log2(std::max(1e-300, m_sum));

    double L0_match = double(n) * bits_per_match;
    return std::min(0.0, L_mix - L0_match);
}

// Single-alpha (1e-3) exponential-tail null calibration (beta = 1/ln(2)) + direct-counting CIGAR error model
struct PilotCalibration {
    ScoringModel sm;
    double null_base = 28.0;
    double ka_log2G = 26.0;
    double null_slope = 1.0; // exact Karlin-Altschul extreme-value slope: 1.0 bit per doubling of read length L
    double pilot_ref_len = 50.0;
    static constexpr double ALPHA_BITS = 9.965784284662087; // log2(1 / 1e-3)
    int8_t inferred_strand = 0;
    double est_err_rate = 0.005;

    // Exact Karlin-Altschul theorem: E(S) = G * L * 2^(-S) <= alpha  <=>  S >= log2(G) + log2(L) + log2(1/alpha)
    inline double threshold_for_len(size_t L) const {
        double ka_L = ka_log2G + std::log2(std::max(1.0, double(L)));
        double emp_L = null_base + null_slope * std::log2(std::max(1.0, double(L) / std::max(1.0, pilot_ref_len)));
        return std::max(ka_L, emp_L) + ALPHA_BITS;
    }
};

static inline void count_cigar_errors(
    const std::string& q,
    const AlignmentResult& r,
    const PackedGenome& genome,
    uint64_t& n_match,
    uint64_t& n_mm,
    uint64_t& n_ins_open,
    uint64_t& n_ins_base,
    uint64_t& n_del_open,
    uint64_t& n_del_base
) {
    uint32_t qp = 0;
    uint64_t rp = genome.chroms[r.chrom_idx].offset + r.ref_start;
    const uint64_t c_end = genome.chroms[r.chrom_idx].offset + genome.chroms[r.chrom_idx].length;
    for (const auto& [len, op] : r.cigar) {
        if (op == 'S') { qp += static_cast<uint32_t>(len); }
        else if (op == 'N') { rp += static_cast<uint64_t>(len); }
        else if (op == 'I') { n_ins_open++; n_ins_base += static_cast<uint64_t>(len); qp += static_cast<uint32_t>(len); }
        else if (op == 'D') { n_del_open++; n_del_base += static_cast<uint64_t>(len); rp += static_cast<uint64_t>(len); }
        else if (op == 'M') {
            for (int k = 0; k < len && qp < q.size() && rp < c_end; ++k, ++qp, ++rp) {
                uint8_t qb = base2bit(q[qp]);
                if (qb >= 4) continue;
                uint8_t rb = genome.get_base_safe(rp);
                if (rb >= 4) continue;
                if (qb == rb) n_match++; else n_mm++;
            }
        }
    }
}

static PilotCalibration run_pilot_calibration(
    const std::vector<std::string>& pilot_seqs,
    const VernierIndex& idx,
    int8_t user_strand,
    int nt
) {
    (void)nt;
    PilotCalibration cal;
    if (pilot_seqs.empty()) return cal;
    std::vector<std::string> pilot_sorted = pilot_seqs;
    std::sort(pilot_sorted.begin(), pilot_sorted.end());
    const size_t np = std::min<size_t>(pilot_sorted.size(), 300);

    std::vector<size_t> plens; plens.reserve(np);
    for (size_t i = 0; i < np; ++i) plens.push_back(pilot_sorted[(i * pilot_sorted.size()) / np].size());
    std::sort(plens.begin(), plens.end());
    cal.pilot_ref_len = static_cast<double>(std::max<size_t>(20, plens[plens.size() / 2]));
    cal.ka_log2G = std::log2(std::max<double>(16.0, double(idx.genome.total_len)));
    const double ka_floor = cal.ka_log2G + std::log2(cal.pilot_ref_len);

    // Two-pass direct CIGAR error counting against genome base composition bg_freq[4]
    ScoringModel sm_cur = ScoringModel::from_error_rate(0.015, 0.005, 0.005, 0.45, idx.genome.bg_freq);
    int64_t fwd_votes = 0, rev_votes = 0;
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t tot_m = 0, tot_mm = 0, tot_io = 0, tot_ib = 0, tot_do = 0, tot_db = 0;
        fwd_votes = 0; rev_votes = 0;
        #pragma omp parallel for num_threads(nt) reduction(+:tot_m,tot_mm,tot_io,tot_ib,tot_do,tot_db,fwd_votes,rev_votes) schedule(dynamic)
        for (size_t i = 0; i < np; ++i) {
            size_t ri = (i * pilot_sorted.size()) / np;
            const std::string& s = pilot_sorted[ri];
            auto r = align_read_fast(s, idx, sm_cur, 0);
            if (!r.mapped || r.score < ka_floor + PilotCalibration::ALPHA_BITS) continue;
            const std::string q_aln = r.is_rc ? revcomp(s) : s;
            count_cigar_errors(q_aln, r, idx.genome, tot_m, tot_mm, tot_io, tot_ib, tot_do, tot_db);
            if (r.splice_strand != 0) {
                int8_t obs = (r.is_rc ? -1 : 1) * r.splice_strand;
                if (obs > 0) fwd_votes++; else rev_votes++;
            } else if (r.gene_hits.size() == 1) {
                int8_t gs = idx.gtf.genes[r.gene_hits[0]].strand;
                int8_t obs = (r.is_rc ? -1 : 1) * gs;
                if (obs > 0) fwd_votes++; else rev_votes++;
            }
        }
        uint64_t tot_aln = tot_m + tot_mm;
        if (tot_aln > 200) {
            double sub_r = double(tot_mm + 1) / double(tot_aln + 500);
            double ins_r = double(tot_io + 0.5) / double(tot_aln + 500);
            double del_r = double(tot_do + 0.5) / double(tot_aln + 500);
            uint64_t gap_opens = tot_io + tot_do;
            uint64_t gap_bases = tot_ib + tot_db;
            double ge_prob = (gap_bases > gap_opens && gap_opens >= 2)
                ? (1.0 - double(gap_opens) / double(gap_bases))
                : 0.45;
            cal.est_err_rate = sub_r + ins_r + del_r;
            sm_cur = ScoringModel::from_error_rate(sub_r, ins_r, del_r, ge_prob, idx.genome.bg_freq);
        } else {
            cal.est_err_rate = 0.005;
            sm_cur = ScoringModel::from_error_rate(0.004, 0.0005, 0.0005, 0.45, idx.genome.bg_freq);
            break;
        }
    }
    cal.sm = sm_cur;

    if (user_strand != 99) cal.inferred_strand = user_strand;
    else {
        int64_t tot_v = fwd_votes + rev_votes;
        if (tot_v >= 20) {
            double ff = double(fwd_votes) / double(tot_v);
            if (ff >= 0.80) cal.inferred_strand = 1;
            else if (ff <= 0.20) cal.inferred_strand = -1;
            else cal.inferred_strand = 0;
        }
    }

    // Known-scale (beta = 1 / ln 2) exponential-tail location estimate over Eulerian dinucleotide shuffles
    const size_t nn = std::min<size_t>(pilot_sorted.size(), 250);
    std::vector<double> adj_scores(nn, -1.0);
    #pragma omp parallel for num_threads(nt) schedule(dynamic)
    for (size_t i = 0; i < nn; ++i) {
        size_t ri = (i * pilot_sorted.size()) / nn;
        uint64_t sh = fnv1a_hash(pilot_sorted[ri]);
        std::string shuf = eulerian_dinuc_shuffle(pilot_sorted[ri], 1337ULL ^ sh);
        auto r = align_read_fast(shuf, idx, cal.sm, 0);
        if (r.mapped && r.score > 0.0) {
            size_t n_acgt = 0;
            double s_mdl = r.score + mdl_null_adjustment_bits(shuf, r, idx.genome.bg_freq, n_acgt);
            if (s_mdl > 0.0) {
                double lg = std::log2(std::max(1.0, double(pilot_sorted[ri].size()) / std::max(1.0, cal.pilot_ref_len)));
                adj_scores[i] = std::max(0.0, s_mdl - cal.null_slope * lg);
            }
        }
    }
    constexpr double BETA = 1.4426950408889634; // 1 / ln(2)
    std::vector<double> pos_scores;
    pos_scores.reserve(nn);
    for (double x : adj_scores) if (x >= 0.0) pos_scores.push_back(x);

    double mu_null = ka_floor;
    if (!pos_scores.empty()) {
        double pi = double(pos_scores.size()) / double(std::max<size_t>(1, nn));
        double mean_s = 0.0;
        for (double s : pos_scores) mean_s += s;
        mean_s /= double(pos_scores.size());
        double mu_eff = mean_s - BETA + BETA * std::log(std::max(1e-6, pi));
        mu_null = std::max(ka_floor, mu_eff);
    }
    cal.null_base = mu_null;
    return cal;
}

// Single unified Kraft-valid statistical null gate (single alpha = 1e-3 -> ALPHA_BITS = 9.966 bits):
// Computes the additive MDL log-odds score S_MDL = S_raw + min(0, L_mix(q_aln) - L0_match(q_aln))
// under Q_mix = (1/5)(Q_0 + Q_KT1 + Q_KT2 + Q_KT3 + Q_per), preserving exact unscaled mismatch/gap
// penalties and unique flanking sequence scores while crushing homopolymers and tandem repeats.
static inline void apply_null_gate(
    const std::string& seq,
    AlignmentResult& r,
    const VernierIndex& idx,
    const PilotCalibration& cal,
    uint64_t read_seed
) {
    if (!r.mapped) return;
    double thr = cal.threshold_for_len(seq.size());
    if (r.score < thr) {
        r.pep = 1.0 / (1.0 + std::exp(0.693147 * std::clamp(r.score - thr, -60.0, 60.0)));
        r.mapped = false;
        r.gene_hits.clear();
        r.gene_splice_mask.clear();
        r.gene_weight_q8.clear();
        r.tx_hits.clear();
        r.junctions.clear();
        return;
    }
    size_t n_acgt = 0;
    double mdl_adj = mdl_null_adjustment_bits(seq, r, idx.genome.bg_freq, n_acgt);
    double eff_score = r.score + mdl_adj;
    if (eff_score < thr) {
        r.pep = 1.0 / (1.0 + std::exp(0.693147 * std::clamp(eff_score - thr, -60.0, 60.0)));
        r.mapped = false;
        r.gene_hits.clear();
        r.gene_splice_mask.clear();
        r.gene_weight_q8.clear();
        r.tx_hits.clear();
        r.junctions.clear();
        return;
    }
    if (mdl_adj < -0.25 * double(n_acgt) || eff_score < thr + 2.0 * PilotCalibration::ALPHA_BITS) {
        std::string shuf = eulerian_dinuc_shuffle(seq, 99991ULL + read_seed);
        auto rs = align_read_fast(shuf, idx, cal.sm, 0);
        double dec_sc = 0.0;
        if (rs.mapped) {
            size_t sn = 0;
            dec_sc = std::max(0.0, rs.score + mdl_null_adjustment_bits(shuf, rs, idx.genome.bg_freq, sn));
        }
        thr = std::max(thr, dec_sc + PilotCalibration::ALPHA_BITS);
    }
    r.pep = 1.0 / (1.0 + std::exp(0.693147 * std::clamp(eff_score - thr, -60.0, 60.0)));
    if (eff_score < thr) {
        r.mapped = false;
        r.gene_hits.clear();
        r.gene_splice_mask.clear();
        r.gene_weight_q8.clear();
        r.tx_hits.clear();
        r.junctions.clear();
    }
}

// Principled per-base Phred error-rate + non-ACGT UMI filter:
// Rejects any non-ACGT ('N') base in a UMI and any UMI whose mean per-base Phred error probability
// (1/L) * sum_j 10^(-(Q_j-33)/10) >= 0.35 (rejects 100% of Q<=4 / Q=2 '#' corrupt UMIs where p >= 0.40..0.63
// while preserving real Nanopore Q=7..15 UMIs where p ~ 0.03..0.20 and directional edit-1 dedup operates cleanly).
static inline bool umi_is_valid(const std::string& umi, const std::string& uq) {
    if (umi.empty()) return true;
    static const std::array<double, 128> lut = []() {
        std::array<double, 128> a{};
        for (int c = 0; c < 128; ++c) {
            int q = std::max(0, c - 33);
            a[c] = std::pow(10.0, -double(q) / 10.0);
        }
        return a;
    }();
    double sum_err = 0.0;
    const bool has_q = (uq.size() == umi.size());
    for (size_t i = 0; i < umi.size(); ++i) {
        if (base2bit(umi[i]) >= 4) return false;
        if (has_q) {
            unsigned char qc = static_cast<unsigned char>(uq[i]);
            sum_err += (qc < 128) ? lut[qc] : 0.0;
        }
    }
    return (sum_err / double(umi.size())) < 0.35;
}

static inline bool cb_has_valid_bases(const std::string& cb) {
    int n_bad = 0;
    for (char c : cb) {
        if (base2bit(c) >= 4 && ++n_bad >= 2) return false;
    }
    return !cb.empty();
}

static inline std::string format_cigar(const std::vector<std::pair<int, char>>& cigar) {
    std::string out; out.reserve(cigar.size() * 4);
    for (auto& [len, op] : cigar) { out += std::to_string(len); out.push_back(op); }
    return out;
}

static std::vector<std::string> split_str(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, delim)) if (!tok.empty()) out.push_back(tok);
    return out;
}

static std::string file_stem(const std::string& path) {
    size_t sl = path.find_last_of("/\\");
    std::string fn = (sl == std::string::npos) ? path : path.substr(sl + 1);
    auto strip_ci = [&](const char* suf) -> bool {
        size_t slen = std::strlen(suf);
        if (fn.size() <= slen) return false;
        size_t off = fn.size() - slen;
        for (size_t i = 0; i < slen; ++i) {
            unsigned char a = static_cast<unsigned char>(fn[off + i]);
            unsigned char b = static_cast<unsigned char>(suf[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a + ('a' - 'A'));
            if (a != b) return false;
        }
        fn.resize(off);
        return true;
    };
    strip_ci(".gz") || strip_ci(".bgz");
    strip_ci(".fastq") || strip_ci(".fq") || strip_ci(".fasta") || strip_ci(".fa");
    return fn;
}

// Deterministic order-free min-hash K-read reservoir (selects the exact same K sequences regardless of FASTQ read order!)
struct MinHashPilot {
    size_t cap;
    struct Item {
        uint64_t key;
        std::string seq;
        bool operator<(const Item& o) const {
            return key != o.key ? key < o.key : seq < o.seq;
        }
    };
    std::priority_queue<Item> pq;
    explicit MinHashPilot(size_t k) : cap(k) {}
    void consider(const std::string& s) {
        uint64_t k = mix64(fnv1a_hash(s));
        if (pq.size() < cap) pq.push({k, s});
        else if (k < pq.top().key || (k == pq.top().key && s < pq.top().seq)) {
            pq.pop(); pq.push({k, s});
        }
    }
    std::vector<std::string> extract() {
        std::vector<std::string> out; out.reserve(pq.size());
        while (!pq.empty()) { out.push_back(std::move(const_cast<Item&>(pq.top()).seq)); pq.pop(); }
        return out;
    }
};

struct VernierHandle {
    VernierIndex idx;
    std::string last_json;
    QuantResult last_qr;
    std::string last_obs_blob;
    std::string last_genes_blob;
    std::string last_txs_blob;
};

static std::string compute_index_sha256(const VernierIndex& idx) {
    Sha256 h;
    h.update_pod(idx.genome.total_len);
    uint64_t nc = static_cast<uint64_t>(idx.genome.chroms.size());
    h.update_pod(nc);
    for (const auto& c : idx.genome.chroms) {
        h.update_str(c.name);
        h.update_pod(c.length);
    }
    uint64_t ng = static_cast<uint64_t>(idx.gtf.genes.size());
    h.update_pod(ng);
    for (const auto& g : idx.gtf.genes) {
        h.update_str(g.gene_id);
        h.update_str(g.gene_name);
        h.update_pod(g.chrom_idx);
        h.update_pod(g.start);
        h.update_pod(g.end);
        h.update_pod(g.strand);
    }
    uint64_t nt = static_cast<uint64_t>(idx.gtf.transcripts.size());
    h.update_pod(nt);
    for (const auto& t : idx.gtf.transcripts) {
        h.update_str(t.tx_id);
        h.update_pod(t.gene_idx);
    }
    uint64_t nb = static_cast<uint64_t>(idx.bucket_start.size());
    h.update_pod(nb);
    if (idx.bucket_start.size() > 0) {
        const size_t n = idx.bucket_start.size();
        const size_t step_b = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += step_b) h.update_pod(idx.bucket_start[i]);
        h.update_pod(idx.bucket_start[n - 1]);
    }
    uint64_t nfp = static_cast<uint64_t>(idx.fp_arr.size());
    h.update_pod(nfp);
    if (idx.fp_arr.size() > 0) {
        const size_t n = idx.fp_arr.size();
        const size_t step_f = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += step_f) h.update_pod(idx.fp_arr[i]);
        h.update_pod(idx.fp_arr[n - 1]);
    }
    uint64_t np32 = static_cast<uint64_t>(idx.postings32.size());
    h.update_pod(np32);
    if (idx.postings32.size() > 0) {
        const size_t n = idx.postings32.size();
        const size_t step_p = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += step_p) h.update_pod(idx.postings32[i]);
        h.update_pod(idx.postings32[n - 1]);
    }
    uint64_t np64 = static_cast<uint64_t>(idx.postings64.size());
    h.update_pod(np64);
    if (idx.postings64.size() > 0) {
        const size_t n = idx.postings64.size();
        const size_t step_p = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += step_p) h.update_pod(idx.postings64[i]);
        h.update_pod(idx.postings64[n - 1]);
    }
    return h.hex_digest();
}


static const char* set_err(VernierHandle* vh, const std::string& msg) {
    vh->last_json = std::string("{\"error\":\"") + json_escape(msg) + "\"}";
    return vh->last_json.c_str();
}

static void load_whitelist_file(const char* wl_path, std::unordered_set<std::string>& out) {
    out.clear();
    if (!wl_path || !wl_path[0]) return;
    std::ifstream f(wl_path);
    if (!f) throw std::runtime_error("Cannot open whitelist file: " + std::string(wl_path));
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) out.insert(line);
    }
}

extern "C" {

void* vernier_create() { return new VernierHandle(); }
void vernier_destroy(void* h) { delete static_cast<VernierHandle*>(h); }

int vernier_build(void* h, const char* fasta, const char* gtf, int n_threads) {
    try { static_cast<VernierHandle*>(h)->idx.build(fasta, gtf, n_threads); return 0; }
    catch (const std::exception& e) { std::cerr << "[VERNIER ERROR] " << e.what() << std::endl; return -1; }
}

int vernier_save(void* h, const char* path) {
    try { static_cast<VernierHandle*>(h)->idx.save(path); return 0; }
    catch (const std::exception& e) { std::cerr << "[VERNIER ERROR] " << e.what() << std::endl; return -1; }
}

int vernier_load(void* h, const char* path) {
    try { static_cast<VernierHandle*>(h)->idx.load(path); return 0; }
    catch (const std::exception& e) { std::cerr << "[VERNIER ERROR] " << e.what() << std::endl; return -1; }
}

const char* vernier_stats_json(void* h) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        std::ostringstream os;
        os << "{\"k\":" << idx.k << ",\"s\":" << idx.s << ",\"t\":" << idx.t
           << ",\"bkt_mask\":" << idx.bkt_mask
           << ",\"use_64bit_pos\":" << (idx.use_64bit_pos ? "true" : "false")
           << ",\"genome_bp\":" << idx.genome.total_len
           << ",\"n_chroms\":" << idx.genome.chroms.size()
           << ",\"n_genes\":" << idx.gtf.genes.size()
           << ",\"n_transcripts\":" << idx.gtf.transcripts.size()
           << ",\"n_splice_edges\":" << idx.gtf.edges.size()
           << ",\"n_unique_syncmers\":" << idx.fp_arr.size()
           << ",\"n_postings\":" << idx.num_postings()
           << ",\"p99_intron\":" << idx.gtf.p99_intron
           << ",\"mem_bytes\":" << idx.mem_bytes()
           << ",\"build_sec\":" << idx.build_sec << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

const char* vernier_get_genes_blob(void* h) {
    auto* vh = static_cast<VernierHandle*>(h);
    vh->last_genes_blob.clear();
    vh->last_genes_blob.reserve(vh->idx.gtf.genes.size() * 48);
    for (const auto& g : vh->idx.gtf.genes) {
        vh->last_genes_blob += g.gene_id; vh->last_genes_blob.push_back('\t');
        vh->last_genes_blob += g.gene_name; vh->last_genes_blob.push_back('\t');
        vh->last_genes_blob += vh->idx.genome.chroms[g.chrom_idx].name; vh->last_genes_blob.push_back('\t');
        vh->last_genes_blob += (g.strand < 0 ? "-1\n" : "1\n");
    }
    return vh->last_genes_blob.c_str();
}

const char* vernier_get_txs_blob(void* h) {
    auto* vh = static_cast<VernierHandle*>(h);
    vh->last_txs_blob.clear();
    vh->last_txs_blob.reserve(vh->idx.gtf.transcripts.size() * 24);
    for (const auto& tr : vh->idx.gtf.transcripts) {
        vh->last_txs_blob += tr.tx_id; vh->last_txs_blob.push_back('\n');
    }
    return vh->last_txs_blob.c_str();
}

int vernier_export_gene_meta(void* h, const char* out_genes_tsv, const char* out_txs_tsv) {
    try {
        auto* vh = static_cast<VernierHandle*>(h);
        {
            std::ofstream fg(out_genes_tsv);
            if (!fg) return -1;
            for (size_t i = 0; i < vh->idx.gtf.genes.size(); ++i) {
                const auto& g = vh->idx.gtf.genes[i];
                fg << i << '\t' << g.gene_id << '\t' << g.gene_name << '\t'
                   << vh->idx.genome.chroms[g.chrom_idx].name << '\t' << int(g.strand) << '\n';
            }
        }
        if (out_txs_tsv && out_txs_tsv[0]) {
            std::ofstream ft(out_txs_tsv);
            if (!ft) return -1;
            for (size_t i = 0; i < vh->idx.gtf.transcripts.size(); ++i) {
                const auto& tr = vh->idx.gtf.transcripts[i];
                ft << i << '\t' << tr.tx_id << '\t' << tr.gene_idx << '\n';
            }
        }
        return 0;
    } catch (...) { return -1; }
}

void vernier_get_gpu_ptrs(
    void* h,
    const uint64_t** bits_ptr, uint64_t* bits_len,
    const uint32_t** bkt_ptr, uint64_t* bkt_len,
    const uint8_t** fp_ptr, uint64_t* fp_len,
    const uint32_t** poff_ptr, uint64_t* poff_len,
    const uint32_t** post_ptr, uint64_t* post_len,
    int* k_out, int* s_out, int* t_out, uint32_t* bkt_mask_out,
    int* use_64bit_out
) {
    auto* vh = static_cast<VernierHandle*>(h);
    auto& idx = vh->idx;
    *bits_ptr = idx.genome.bits.data(); *bits_len = idx.genome.bits.size();
    *bkt_ptr = idx.bucket_start.data(); *bkt_len = idx.bucket_start.size();
    *fp_ptr = idx.fp_arr.data(); *fp_len = idx.fp_arr.size();
    *poff_ptr = idx.post_off.data(); *poff_len = idx.post_off.size();
    *post_ptr = idx.postings32.data(); *post_len = idx.postings32.size();
    *k_out = idx.k; *s_out = idx.s; *t_out = idx.t; *bkt_mask_out = idx.bkt_mask;
    if (use_64bit_out) *use_64bit_out = idx.use_64bit_pos ? 1 : 0;
}

void vernier_cpu_lookup_kmers(void* h, const uint64_t* kmers, uint64_t n, uint32_t* po_out, uint32_t* cnt_out) {
    auto* vh = static_cast<VernierHandle*>(h);
    const auto& idx = vh->idx;
    #pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t po = 0, cnt = 0;
        if (idx.lookup(kmers[i], po, cnt)) { po_out[i] = po; cnt_out[i] = cnt; }
        else { po_out[i] = 0xFFFFFFFFU; cnt_out[i] = 0; }
    }
}

double vernier_probe_fastq_mappability(void* h, const char* fq_path, int max_reads) {
    try {
        auto* vh = static_cast<VernierHandle*>(h);
        const auto& idx = vh->idx;
        GzFastqReader fr(fq_path);
        std::vector<std::string> seqs; seqs.reserve(max_reads);
        std::string id, s, q;
        while (int(seqs.size()) < max_reads && fr.next_read(id, s, q)) {
            if (s.size() >= size_t(idx.k)) seqs.push_back(std::move(s));
        }
        if (seqs.empty()) return 0.0;
        uint64_t hits = 0;
        #pragma omp parallel for reduction(+:hits)
        for (size_t i = 0; i < seqs.size(); ++i) {
            bool ok = false;
            std::string rc_s = revcomp(seqs[i]);
            for (int d = 0; d < 2 && !ok; ++d) {
                const std::string& qs = (d == 0) ? seqs[i] : rc_s;
                std::vector<uint8_t> qb(qs.size());
                for (size_t j = 0; j < qs.size(); ++j) qb[j] = base2bit(qs[j]);
                std::vector<std::pair<uint32_t, uint64_t>> syncs;
                idx.extract_syncmers(qb.data(), static_cast<uint32_t>(qs.size()), syncs);
                std::vector<int64_t> diags;
                for (auto& [qp, km] : syncs) {
                    uint32_t po = 0, cnt = 0;
                    if (idx.lookup(km, po, cnt) && cnt <= 32) {
                        for (uint32_t j = 0; j < cnt; ++j) {
                            int64_t dg = int64_t(idx.get_posting(po + j)) - int64_t(qp);
                            for (int64_t prev : diags) { if (std::abs(dg - prev) <= 4) { ok = true; break; } }
                            if (ok) break;
                            if (diags.size() < 64) diags.push_back(dg);
                        }
                    }
                    if (ok) break;
                }
            }
            if (ok) hits++;
        }
        return double(hits) / double(seqs.size());
    } catch (...) { return -1.0; }
}

const char* vernier_align_fastq(
    void* h, const char* fq_path, const char* out_tsv,
    int protocol_strand, uint64_t max_reads, int n_threads
) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2) throw std::runtime_error("VERNIER index is not loaded or built");
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads(); (void)nt;
        GzFastqReader fr(fq_path);
        std::vector<std::tuple<std::string, std::string>> reads;
        std::string id, s, q;
        MinHashPilot mhp(1000);
        while (fr.next_read(id, s, q)) {
            if (s.size() >= 20) mhp.consider(s);
            reads.emplace_back(std::move(id), std::move(s));
            if (max_reads > 0 && reads.size() >= max_reads) break;
        }
        auto pilot = mhp.extract();
        PilotCalibration cal = run_pilot_calibration(pilot, idx, static_cast<int8_t>(protocol_strand), nt);

        double t0 = omp_get_wtime();
        std::vector<AlignmentResult> res(reads.size());
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
        for (size_t i = 0; i < reads.size(); ++i) {
            const auto& seq = std::get<1>(reads[i]);
            auto r = align_read_fast(seq, idx, cal.sm, cal.inferred_strand);
            apply_null_gate(seq, r, idx, cal, fnv1a_hash(seq));
            res[i] = std::move(r);
        }
        double elapsed = omp_get_wtime() - t0;

        std::ofstream fout(out_tsv);
        if (!fout) throw std::runtime_error("Cannot open output TSV: " + std::string(out_tsv));
        uint64_t mapped = 0;
        for (size_t i = 0; i < reads.size(); ++i) {
            const auto& r = res[i];
            if (r.mapped) mapped++;
            fout << std::get<0>(reads[i]) << '\t' << (r.mapped ? 1 : 0) << '\t';
            if (!r.mapped) { fout << "*\t0\t0\t*\t0\t*\t*\t1.0\t2\n"; continue; }
            fout << idx.genome.chroms[r.chrom_idx].name << '\t' << r.ref_start << '\t' << r.ref_end << '\t';
            if (r.gene_hits.empty()) fout << "*";
            else for (size_t j = 0; j < r.gene_hits.size(); ++j) { if (j) fout << ','; fout << idx.gtf.genes[r.gene_hits[j]].gene_id; }
            fout << '\t' << r.score << '\t';
            if (r.junctions.empty()) fout << "*";
            else for (size_t j = 0; j < r.junctions.size(); ++j) { if (j) fout << ','; fout << r.junctions[j].first << '-' << r.junctions[j].second; }
            fout << '\t' << format_cigar(r.cigar) << '\t' << r.pep << '\t' << int(r.splice_status) << '\n';
        }
        std::ostringstream os;
        os << "{\"n_reads\":" << reads.size() << ",\"n_mapped\":" << mapped
           << ",\"elapsed_sec\":" << elapsed << ",\"reads_per_sec\":" << (reads.size() / std::max(1e-6, elapsed))
           << ",\"inferred_strand\":" << int(cal.inferred_strand) << ",\"est_err_rate\":" << cal.est_err_rate << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}


static inline std::vector<std::string> split_keep_empty(const std::string& s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t p = s.find(delim, start);
        if (p == std::string::npos) { out.push_back(s.substr(start)); break; }
        out.push_back(s.substr(start, p - start));
        start = p + 1;
    }
    return out;
}

static inline bool match_ss3_prefix(
    const std::string& s,
    const std::string& tag,
    int umi_len,
    const std::string& spacer
) {
    const size_t tl = tag.size(), sl = spacer.size();
    const size_t min_tot = tl + static_cast<size_t>(umi_len) + sl + 20;
    if (tl < 4 || umi_len <= 0 || s.size() < min_tot) return false;
    int mm_t = 0;
    for (size_t i = 0; i < tl; ++i) {
        if (s[i] != tag[i] && ++mm_t > 1) return false;
    }
    const int max_mm_s = (sl >= 3) ? 1 : 0;
    int mm_s = 0;
    const size_t sp_off = tl + static_cast<size_t>(umi_len);
    for (size_t i = 0; i < sl; ++i) {
        if (s[sp_off + i] != spacer[i] && ++mm_s > max_mm_s) return false;
    }
    return true;
}

static inline void merge_ss3_quant_results(
    QuantResult& qr_umi,
    const QuantResult& qr_int,
    const QuantResult* qr_iso_full,
    uint32_t n_genes,
    uint32_t n_txs
) {
    std::vector<std::string> all_obs = qr_umi.obs_names;
    std::unordered_set<std::string> seen(all_obs.begin(), all_obs.end());
    for (const auto& s : qr_int.obs_names) {
        if (seen.insert(s).second) all_obs.push_back(s);
    }
    std::sort(all_obs.begin(), all_obs.end());
    std::unordered_map<std::string, uint32_t> u_map, i_map, f_map;
    for (uint32_t i = 0; i < qr_umi.obs_names.size(); ++i) u_map[qr_umi.obs_names[i]] = i;
    for (uint32_t i = 0; i < qr_int.obs_names.size(); ++i) i_map[qr_int.obs_names[i]] = i;
    if (qr_iso_full) {
        for (uint32_t i = 0; i < qr_iso_full->obs_names.size(); ++i) f_map[qr_iso_full->obs_names[i]] = i;
    }

    auto reindex_csr = [&](const CSRMatrix& src, const std::unordered_map<std::string, uint32_t>& rmap, uint32_t nc) -> CSRMatrix {
        CSRMatrix out;
        out.n_rows = static_cast<uint32_t>(all_obs.size());
        out.n_cols = nc;
        out.indptr.assign(all_obs.size() + 1, 0);
        for (size_t r = 0; r < all_obs.size(); ++r) {
            auto it = rmap.find(all_obs[r]);
            if (it != rmap.end() && it->second < src.n_rows) {
                int64_t a = src.indptr[it->second], b = src.indptr[it->second + 1];
                for (int64_t k = a; k < b; ++k) {
                    out.indices.push_back(src.indices[k]);
                    out.data.push_back(src.data[k]);
                }
            }
            out.indptr[r + 1] = static_cast<int64_t>(out.data.size());
        }
        return out;
    };

    QuantResult merged;
    merged.obs_names = all_obs;
    merged.obs_reads.assign(all_obs.size(), 0);
    merged.obs_umis.assign(all_obs.size(), 0.0f);
    merged.obs_genes.assign(all_obs.size(), 0);
    merged.obs_pep.assign(all_obs.size(), 0.0f);
    merged.obs_p_cell.assign(all_obs.size(), 1.0f);
    merged.obs_is_cell.assign(all_obs.size(), 1);
    for (size_t r = 0; r < all_obs.size(); ++r) {
        auto iu = u_map.find(all_obs[r]);
        auto ii = i_map.find(all_obs[r]);
        if (iu != u_map.end()) {
            merged.obs_reads[r] += qr_umi.obs_reads[iu->second];
            merged.obs_umis[r] = qr_umi.obs_umis[iu->second];
            merged.obs_genes[r] = qr_umi.obs_genes[iu->second];
            merged.obs_pep[r] = qr_umi.obs_pep[iu->second];
            merged.obs_p_cell[r] = qr_umi.obs_p_cell[iu->second];
            merged.obs_is_cell[r] = qr_umi.obs_is_cell[iu->second];
        }
        if (ii != i_map.end()) {
            merged.obs_reads[r] += qr_int.obs_reads[ii->second];
        }
    }
    merged.X_tot = reindex_csr(qr_umi.X_tot, u_map, n_genes);
    merged.X_spl = reindex_csr(qr_umi.X_spl, u_map, n_genes);
    merged.X_uns = reindex_csr(qr_umi.X_uns, u_map, n_genes);
    merged.X_amb = reindex_csr(qr_umi.X_amb, u_map, n_genes);
    merged.X_internal = reindex_csr(qr_int.X_tot, i_map, n_genes);
    if (qr_iso_full) {
        merged.X_iso = reindex_csr(qr_iso_full->X_iso, f_map, n_txs);
    } else {
        merged.X_iso.n_rows = static_cast<uint32_t>(all_obs.size());
        merged.X_iso.n_cols = n_txs;
        merged.X_iso.indptr.assign(all_obs.size() + 1, 0);
    }
    merged.n_cells_called = static_cast<int64_t>(all_obs.size());
    merged.quant_sec = qr_umi.quant_sec + qr_int.quant_sec + (qr_iso_full ? qr_iso_full->quant_sec : 0.0);
    merged.umi_m_eff = qr_umi.umi_m_eff;
    merged.n_oversaturated_entries = qr_umi.n_oversaturated_entries;
    merged.used_disk_spill = qr_umi.used_disk_spill || qr_int.used_disk_spill;
    qr_umi = std::move(merged);
}

const char* vernier_map_and_quantify_paired(
    void* h,
    const char* r1_list_semi,
    const char* r2_list_semi,
    int cb_stream,
    const char* cb_spans_str,
    const char* umi_span_str,
    const char* anchor_spec_cstr,
    const char* whitelist_path,
    int protocol_strand,
    uint64_t max_reads,
    int n_threads,
    const char* out_sam_path,
    int compute_isoforms
) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2) throw std::runtime_error("VERNIER index is not loaded or built");
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads(); (void)nt;
        auto r1_paths = split_str(r1_list_semi ? r1_list_semi : "", ';');
        auto r2_paths = split_str(r2_list_semi ? r2_list_semi : "", ';');
        if (r1_paths.empty() || r1_paths.size() != r2_paths.size())
            throw std::runtime_error("r1_paths and r2_paths must be non-empty and equal length");

        std::string anchor_spec = anchor_spec_cstr ? anchor_spec_cstr : "";
        bool is_smartseq = (anchor_spec == "__PAIRED_NO_CB__");
        bool is_ss3 = false;
        std::string ss3_tag, ss3_spacer;
        int ss3_umi_len = 0, ss3_tag_stream = 0;
        std::string stag_anc;
        int stag_l_trim = 0, stag_l_cb = 0, stag_r_trim = 0, stag_r_cb = 0, stag_umi = 0;
        bool is_stagger = false;
        if (!anchor_spec.empty() && !is_smartseq) {
            auto parts = split_keep_empty(anchor_spec, ':');
            if (parts.size() == 5 && parts[0] == "__SS3__") {
                is_ss3 = true;
                ss3_tag = parts[1];
                ss3_umi_len = std::stoi(parts[2]);
                ss3_spacer = parts[3];
                ss3_tag_stream = std::stoi(parts[4]);
            } else if (parts.size() == 6) {
                stag_anc = parts[0];
                stag_l_trim = std::stoi(parts[1]); stag_l_cb = std::stoi(parts[2]);
                stag_r_trim = std::stoi(parts[3]); stag_r_cb = std::stoi(parts[4]);
                stag_umi = std::stoi(parts[5]); is_stagger = true;
            }
        }

        std::vector<std::pair<int, int>> cb_spans;
        for (const auto& sp : split_str(cb_spans_str ? cb_spans_str : "", ',')) {
            auto ab = split_str(sp, ':');
            if (ab.size() != 2) throw std::runtime_error("Invalid cb_span: " + sp);
            int a = std::stoi(ab[0]), b = std::stoi(ab[1]);
            if (a < 0 || b <= a) throw std::runtime_error("Invalid cb_span bounds: " + sp);
            cb_spans.push_back({a, b});
        }
        std::pair<int, int> umi_span{0, 0};
        auto uab = split_str(umi_span_str ? umi_span_str : "", ':');
        if (uab.size() == 2) {
            umi_span = {std::stoi(uab[0]), std::stoi(uab[1])};
            if (umi_span.first < 0 || umi_span.second < umi_span.first) throw std::runtime_error("Invalid umi_span bounds");
        }

        std::unordered_set<std::string> wl;
        load_whitelist_file(whitelist_path, wl);

        std::ofstream sam_out;
        if (out_sam_path && out_sam_path[0]) {
            sam_out.open(out_sam_path);
            if (!sam_out) throw std::runtime_error("Cannot open SAM output path: " + std::string(out_sam_path));
            sam_out << "@HD\tVN:1.6\tSO:unsorted\n";
            for (const auto& c : idx.genome.chroms) sam_out << "@SQ\tSN:" << c.name << "\tLN:" << c.length << "\n";
        }
        const bool write_sam = sam_out.is_open();

        // Zero-malloc flat arena for paired batches (eliminates ~8M per-read std::string allocations)
        constexpr size_t BATCH = 262144;
        struct PairRecMeta {
            uint64_t id_off, cb_off, umi_off, cdna_off;
            uint32_t id_len, cb_len, umi_len, cdna_len;
            uint8_t is_internal = 0;
            int8_t read_strand = 99;
        };
        struct PairBatch {
            std::vector<char> data;
            std::vector<PairRecMeta> recs;
            void clear() { data.clear(); recs.clear(); }
            bool empty() const { return recs.empty(); }
            size_t size() const { return recs.size(); }
            void swap(PairBatch& o) noexcept { data.swap(o.data); recs.swap(o.recs); }
            uint64_t append(const char* p, size_t n) {
                uint64_t off = data.size();
                if (n > 0) {
                    data.resize(off + n);
                    std::memcpy(data.data() + off, p, n);
                }
                return off;
            }
        };
        PairBatch cur_batch, next_batch;
        cur_batch.recs.reserve(BATCH); cur_batch.data.reserve(BATCH * 140);
        next_batch.recs.reserve(BATCH); next_batch.data.reserve(BATCH * 140);

        uint64_t total_reads = 0, mapped_reads = 0, gene_assigned = 0;
        uint64_t n_spliced = 0, n_unspliced = 0, n_ambig = 0;
        uint64_t n_umi_reads = 0, n_internal_reads = 0;
        size_t fi = 0;
        std::unique_ptr<GzFastqReader> f1, f2;
        std::string cur_cell_label;
        const bool need_tech_q = is_ss3 || (!is_smartseq && (is_stagger ? stag_umi > 0 : umi_span.second > umi_span.first));
        const bool need_q1 = is_ss3 ? (ss3_tag_stream == 0) : (need_tech_q && (cb_stream == 0));
        const bool need_q2 = is_ss3 ? (ss3_tag_stream != 0) : (need_tech_q && (cb_stream != 0));

        auto fill_next = [&](PairBatch& dst, MinHashPilot* mhp_ptr) {
            dst.clear();
            std::string id1, s1, q1, id2, s2, q2, cb_tmp, umi_tmp, umiq_tmp;
            while (dst.size() < BATCH && (max_reads == 0 || total_reads < max_reads)) {
                while (!f1 && fi < r1_paths.size()) {
                    cur_cell_label = file_stem(r1_paths[fi]);
                    f1 = std::make_unique<GzFastqReader>(r1_paths[fi]);
                    f2 = std::make_unique<GzFastqReader>(r2_paths[fi]);
                    fi++;
                }
                if (!f1) break;
                bool ok1 = f1->next_read_fast(write_sam, need_q1, id1, s1, q1);
                bool ok2 = f2->next_read_fast(write_sam && (is_smartseq || is_ss3), need_q2, id2, s2, q2);
                if (ok1 != ok2) {
                    throw std::runtime_error("Paired FASTQ record count mismatch (R1/R2 desync or truncated mate)");
                }
                if (!ok1) {
                    f1.reset(); f2.reset();
                    continue;
                }
                total_reads++;
                if (is_ss3) {
                    const std::string& t_s = (ss3_tag_stream == 0) ? s1 : s2;
                    const std::string& t_q = (ss3_tag_stream == 0) ? q1 : q2;
                    const std::string& m_s = (ss3_tag_stream == 0) ? s2 : s1;
                    if (mhp_ptr && m_s.size() >= 20) mhp_ptr->consider(m_s);
                    const std::string t_id = (ss3_tag_stream == 0) ? (id1 + "/1") : (id2 + "/2");
                    const std::string m_id = (ss3_tag_stream == 0) ? (id2 + "/2") : (id1 + "/1");
                    const int8_t tag_st = (protocol_strand == 0) ? 0 : ((protocol_strand == -1) ? -1 : 1);
                    const int8_t mate_st = static_cast<int8_t>(-tag_st);
                    if (match_ss3_prefix(t_s, ss3_tag, ss3_umi_len, ss3_spacer)) {
                        umi_tmp.assign(t_s, ss3_tag.size(), ss3_umi_len);
                        umiq_tmp.clear();
                        if (ss3_tag.size() + ss3_umi_len <= t_q.size()) umiq_tmp.assign(t_q, ss3_tag.size(), ss3_umi_len);
                        if (umi_is_valid(umi_tmp, umiq_tmp)) {
                            size_t trim = ss3_tag.size() + static_cast<size_t>(ss3_umi_len) + ss3_spacer.size();
                            size_t tlen = (t_s.size() > trim) ? (t_s.size() - trim) : 0;
                            if (tlen >= 20) {
                                uint64_t io = write_sam ? dst.append(t_id.data(), t_id.size()) : 0;
                                uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                                uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                                uint64_t so = dst.append(t_s.data() + trim, tlen);
                                dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(t_id.size()) : 0U, uint32_t(cur_cell_label.size()), uint32_t(umi_tmp.size()), uint32_t(tlen), 0, tag_st});
                            }
                            if (m_s.size() >= 20) {
                                uint64_t io = write_sam ? dst.append(m_id.data(), m_id.size()) : 0;
                                uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                                uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                                uint64_t so = dst.append(m_s.data(), m_s.size());
                                dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(m_id.size()) : 0U, uint32_t(cur_cell_label.size()), uint32_t(umi_tmp.size()), uint32_t(m_s.size()), 0, mate_st});
                            }
                            n_umi_reads++;
                        }
                    } else {
                        if (s1.size() >= 20) {
                            std::string id1_1 = id1 + "/1";
                            uint64_t io = write_sam ? dst.append(id1_1.data(), id1_1.size()) : 0;
                            uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                            uint64_t so = dst.append(s1.data(), s1.size());
                            dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id1_1.size()) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s1.size()), 1, 0});
                        }
                        if (s2.size() >= 20) {
                            std::string id2_2 = id2 + "/2";
                            uint64_t io = write_sam ? dst.append(id2_2.data(), id2_2.size()) : 0;
                            uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                            uint64_t so = dst.append(s2.data(), s2.size());
                            dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id2_2.size()) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s2.size()), 1, 0});
                        }
                        n_internal_reads++;
                    }
                } else if (is_smartseq) {
                    if (mhp_ptr && s1.size() >= 20) mhp_ptr->consider(s1);
                    if (s1.size() >= 20) {
                        uint64_t io = write_sam ? dst.append((id1 + "/1").data(), id1.size() + 2) : 0;
                        uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                        uint64_t so = dst.append(s1.data(), s1.size());
                        dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id1.size() + 2) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s1.size())});
                    }
                    if (s2.size() >= 20) {
                        uint64_t io = write_sam ? dst.append((id2 + "/2").data(), id2.size() + 2) : 0;
                        uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                        uint64_t so = dst.append(s2.data(), s2.size());
                        dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id2.size() + 2) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s2.size())});
                    }
                } else {
                    const std::string& tech = (cb_stream == 0) ? s1 : s2;
                    const std::string& tech_q = (cb_stream == 0) ? q1 : q2;
                    const std::string& cdna = (cb_stream == 0) ? s2 : s1;
                    if (mhp_ptr && cdna.size() >= 20) mhp_ptr->consider(cdna);
                    cb_tmp.clear(); umi_tmp.clear(); umiq_tmp.clear();
                    bool ok_cb = true;
                    if (is_stagger) {
                        size_t pos_a = tech.find(stag_anc);
                        if (pos_a == std::string::npos || int(pos_a) < stag_l_trim + stag_l_cb ||
                            pos_a + stag_anc.size() + stag_r_trim + stag_r_cb + stag_umi > tech.size()) ok_cb = false;
                        else {
                            cb_tmp.append(tech, pos_a - stag_l_trim - stag_l_cb, stag_l_cb);
                            cb_tmp.append(tech, pos_a + stag_anc.size() + stag_r_trim, stag_r_cb);
                            if (stag_umi > 0) {
                                size_t u0 = pos_a + stag_anc.size() + stag_r_trim + stag_r_cb;
                                umi_tmp.assign(tech, u0, stag_umi);
                                if (u0 + stag_umi <= tech_q.size()) umiq_tmp.assign(tech_q, u0, stag_umi);
                            }
                        }
                    } else {
                        for (auto& [a, b] : cb_spans) {
                            if (b > int(tech.size())) { ok_cb = false; break; }
                            cb_tmp.append(tech, a, b - a);
                        }
                        if (umi_span.second > umi_span.first) {
                            if (umi_span.second > int(tech.size())) ok_cb = false;
                            else {
                                umi_tmp.assign(tech, umi_span.first, umi_span.second - umi_span.first);
                                if (umi_span.second <= int(tech_q.size()))
                                    umiq_tmp.assign(tech_q, umi_span.first, umi_span.second - umi_span.first);
                            }
                        }
                    }
                    if (ok_cb && cb_has_valid_bases(cb_tmp) && umi_is_valid(umi_tmp, umiq_tmp) && cdna.size() >= 20) {
                        uint64_t io = write_sam ? dst.append(id1.data(), id1.size()) : 0;
                        uint64_t co = dst.append(cb_tmp.data(), cb_tmp.size());
                        uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                        uint64_t so = dst.append(cdna.data(), cdna.size());
                        dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(id1.size()) : 0U, uint32_t(cb_tmp.size()), uint32_t(umi_tmp.size()), uint32_t(cdna.size())});
                    }
                }
            }
        };

        // 1. Deterministic order-free MinHash pilot:
        //    - Regular seekable files: full-file pass via fast memchr/skip_line reader (preserves 100% full-file
        //      read-order permutation invariance at any dataset size).
        //    - Non-seekable streams (FIFOs, pipes, stdin "-"): single-pass buffered pilot over the first BATCH
        //      (262,144 valid records; 131,072 pairs in paired-no-CB plate mode) with zero rewind and zero temp disk.
        bool any_stream = false;
        for (const auto& p : r1_paths) if (is_non_seekable_path(p)) { any_stream = true; break; }
        if (!any_stream) {
            for (const auto& p : r2_paths) if (is_non_seekable_path(p)) { any_stream = true; break; }
        }
        MinHashPilot mhp(1000);
        if (any_stream) {
            fill_next(cur_batch, &mhp);
        } else {
            const auto& cdna_paths = is_ss3 ? ((ss3_tag_stream == 0) ? r2_paths : r1_paths) : (is_smartseq ? r1_paths : ((cb_stream == 0) ? r2_paths : r1_paths));
            uint64_t seen = 0;
            std::string pid, ps, pq;
            for (const auto& cp_path : cdna_paths) {
                GzFastqReader fc(cp_path);
                while (fc.next_read_fast(false, false, pid, ps, pq)) {
                    if (ps.size() >= 20) mhp.consider(ps);
                    if (max_reads > 0 && ++seen >= max_reads) break;
                }
                if (max_reads > 0 && seen >= max_reads) break;
            }
        }
        auto pilot = mhp.extract();
        PilotCalibration cal = run_pilot_calibration(pilot, idx, static_cast<int8_t>(protocol_strand), nt);

        // 2. Parallel batched alignment into thread-local zero-malloc arenas with exception-safe RAII thread I/O!
        double t0 = omp_get_wtime();
        if (!any_stream) fill_next(cur_batch, nullptr);

        // Stream directly into bounded-RAM 32-shard MolAccumulator after each batch
        MolAccumulator mol_acc, internal_acc, full_iso_acc;
        mol_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
        if (is_ss3) {
            internal_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
            if (compute_isoforms) full_iso_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
        }
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) mol_acc.cb_counts_sh[sh].reserve(4096);
        struct BatchHit {
            uint32_t rec_idx;
            uint64_t cb_pk;  // UINT64_MAX if fallback string needed
            uint64_t umi_pk; // UINT64_MAX if fallback string needed
            uint32_t g_off, g_len;
            uint32_t t_off, t_len;
            uint8_t status;
            float pep;
        };
        struct ThreadBatch {
            std::vector<BatchHit> hits;
            std::vector<uint32_t> g_buf, t_buf;
            std::vector<uint8_t> gm_buf, gw_buf;
            uint64_t umi_base_cnt[4]{};
            uint64_t umi_len_sum = 0, umi_n_obs = 0;
            size_t min_umi_len = SIZE_MAX, max_umi_len = 0;
        };
        std::vector<ThreadBatch> tls_b(nt);
        for (auto& a : tls_b) { a.hits.reserve(16384); a.g_buf.reserve(24576); a.gm_buf.reserve(24576); a.gw_buf.reserve(24576); a.t_buf.reserve(65536); }
        std::vector<PackedRec> stage_shards[MolAccumulator::N_SHARDS];
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) stage_shards[sh].reserve(BATCH / MolAccumulator::N_SHARDS + 1024);
        std::vector<std::string> tls_sam(nt);

        auto process_batch = [&](PairBatch& batch) {
            if (batch.empty()) return;
            uint64_t bm = 0, bg = 0, bs = 0, bu = 0, ba = 0;
            const char* bdata = batch.data.data();
            const size_t nrec = batch.size();
            #pragma omp parallel num_threads(nt) reduction(+:bm,bg,bs,bu,ba)
            {
                int tid = omp_get_thread_num();
                auto& ar = tls_b[tid];
                ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                ar.umi_base_cnt[0] = ar.umi_base_cnt[1] = ar.umi_base_cnt[2] = ar.umi_base_cnt[3] = 0;
                ar.umi_len_sum = 0; ar.umi_n_obs = 0; ar.min_umi_len = SIZE_MAX; ar.max_umi_len = 0;
                auto& lsam = tls_sam[tid];
                std::string seq_tmp;
                seq_tmp.reserve(256);
                #pragma omp for schedule(dynamic, 32)
                for (size_t i = 0; i < nrec; ++i) {
                    const auto& rec = batch.recs[i];
                    seq_tmp.assign(bdata + rec.cdna_off, rec.cdna_len);
                    int8_t eff_st = (rec.read_strand == 99) ? cal.inferred_strand : rec.read_strand;
                    auto r = align_read_fast(seq_tmp, idx, cal.sm, eff_st);
                    apply_null_gate(seq_tmp, r, idx, cal, fnv1a_hash(seq_tmp));
                    if (!r.mapped) continue;
                    bm++;
                    if (write_sam) {
                        double diff_mm = (r.second_score > -1e8) ? std::max(0.0, r.score - r.second_score) : 60.0;
                        double p_mm = 1.0 / (1.0 + std::exp(0.693147 * diff_mm));
                        int mapq = std::clamp(int(-10.0 * std::log10(std::max(1e-6, std::max(r.pep, p_mm)))), 0, 60);
                        lsam.append(bdata + rec.id_off, rec.id_len);
                        lsam += "\t" + std::to_string(r.is_rc ? 16 : 0) + "\t" +
                                idx.genome.chroms[r.chrom_idx].name + "\t" + std::to_string(r.ref_start + 1) + "\t" +
                                std::to_string(mapq) + "\t" + format_cigar(r.cigar) + "\t*\t0\t0\t" +
                                (r.is_rc ? revcomp(seq_tmp) : seq_tmp) + "\t*\tCB:Z:";
                        lsam.append(bdata + rec.cb_off, rec.cb_len);
                        lsam += "\tUB:Z:";
                        lsam.append(bdata + rec.umi_off, rec.umi_len);
                        lsam.push_back('\n');
                    }
                    if (!r.gene_hits.empty()) {
                        bg++;
                        if (r.splice_status == 0) bs++;
                        else if (r.splice_status == 1) bu++;
                        else ba++;
                        uint64_t cb_pk = UINT64_MAX, umi_pk = UINT64_MAX;
                        pack_dna_inline_ptr(bdata + rec.cb_off, rec.cb_len, cb_pk);
                        const char* up = bdata + rec.umi_off;
                        const size_t ul = rec.umi_len;
                        pack_dna_inline_ptr(up, ul, umi_pk);
                        if (ul > 0) {
                            ar.umi_n_obs++;
                            ar.umi_len_sum += ul;
                            if (ul < ar.min_umi_len) ar.min_umi_len = ul;
                            if (ul > ar.max_umi_len) ar.max_umi_len = ul;
                            for (size_t ui = 0; ui < ul; ++ui) {
                                uint8_t b = base2bit(up[ui]);
                                if (b < 4) ar.umi_base_cnt[b]++;
                            }
                        }
                        uint32_t go = static_cast<uint32_t>(ar.g_buf.size()), gl = static_cast<uint32_t>(r.gene_hits.size());
                        ar.g_buf.insert(ar.g_buf.end(), r.gene_hits.begin(), r.gene_hits.end());
                        if (r.gene_splice_mask.size() == gl) ar.gm_buf.insert(ar.gm_buf.end(), r.gene_splice_mask.begin(), r.gene_splice_mask.end());
                        else ar.gm_buf.insert(ar.gm_buf.end(), gl, static_cast<uint8_t>(1u << std::min<uint8_t>(2, r.splice_status)));
                        if (r.gene_weight_q8.size() == gl) ar.gw_buf.insert(ar.gw_buf.end(), r.gene_weight_q8.begin(), r.gene_weight_q8.end());
                        else ar.gw_buf.insert(ar.gw_buf.end(), gl, uint8_t(255));
                        uint32_t to = 0, tl = 0;
                        if (compute_isoforms) {
                            to = static_cast<uint32_t>(ar.t_buf.size()); tl = static_cast<uint32_t>(r.tx_hits.size());
                            ar.t_buf.insert(ar.t_buf.end(), r.tx_hits.begin(), r.tx_hits.end());
                        }
                        ar.hits.push_back({static_cast<uint32_t>(i), cb_pk, umi_pk, go, gl, to, tl, r.splice_status, static_cast<float>(r.pep)});
                    }
                }
            }
            mapped_reads += bm; gene_assigned += bg; n_spliced += bs; n_unspliced += bu; n_ambig += ba;
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) stage_shards[sh].clear();
            if (__builtin_expect(is_ss3, 0)) {
                std::vector<uint32_t> tmp_g, tmp_t;
                std::vector<uint8_t> tmp_gm, tmp_gw;
                for (int t_i = 0; t_i < nt; ++t_i) {
                    auto& ar = tls_b[t_i];
                    for (const auto& bh : ar.hits) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        std::string cb_s(bdata + rec.cb_off, rec.cb_len);
                        std::string umi_s(bdata + rec.umi_off, rec.umi_len);
                        tmp_g.assign(ar.g_buf.begin() + bh.g_off, ar.g_buf.begin() + bh.g_off + bh.g_len);
                        tmp_gm.assign(ar.gm_buf.begin() + bh.g_off, ar.gm_buf.begin() + bh.g_off + bh.g_len);
                        tmp_gw.assign(ar.gw_buf.begin() + bh.g_off, ar.gw_buf.begin() + bh.g_off + bh.g_len);
                        if (compute_isoforms && bh.t_len > 0) tmp_t.assign(ar.t_buf.begin() + bh.t_off, ar.t_buf.begin() + bh.t_off + bh.t_len);
                        else tmp_t.clear();
                        if (rec.is_internal) {
                            internal_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                            if (compute_isoforms) full_iso_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                        } else {
                            mol_acc.add(cb_s, umi_s, tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                            if (compute_isoforms) full_iso_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                        }
                    }
                    ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                    if (write_sam && !tls_sam[t_i].empty()) { sam_out << tls_sam[t_i]; tls_sam[t_i].clear(); }
                }
                batch.clear();
                return;
            }
            for (int t_i = 0; t_i < nt; ++t_i) {
                auto& ar = tls_b[t_i];
                for (int b = 0; b < 4; ++b) mol_acc.umi_base_cnt[b] += ar.umi_base_cnt[b];
                mol_acc.umi_len_sum += ar.umi_len_sum;
                mol_acc.umi_n_obs += ar.umi_n_obs;
                if (ar.min_umi_len < mol_acc.min_umi_len) mol_acc.min_umi_len = ar.min_umi_len;
                if (ar.max_umi_len > mol_acc.max_umi_len) mol_acc.max_umi_len = ar.max_umi_len;
                for (const auto& bh : ar.hits) {
                    uint64_t cb_pk = bh.cb_pk;
                    uint64_t umi_pk = bh.umi_pk;
                    if (__builtin_expect(cb_pk == UINT64_MAX, 0)) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        cb_pk = mol_acc.encode_cb(std::string(bdata + rec.cb_off, rec.cb_len));
                    }
                    if (__builtin_expect(umi_pk == UINT64_MAX, 0)) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        umi_pk = mol_acc.encode_umi(std::string(bdata + rec.umi_off, rec.umi_len));
                    }
                    uint32_t gid = mol_acc.intern_gene_eq_raw(
                        ar.g_buf.data() + bh.g_off, bh.g_len, bh.status,
                        ar.gm_buf.data() + bh.g_off, ar.gw_buf.data() + bh.g_off);
                    uint32_t tid = (compute_isoforms && bh.t_len > 0)
                        ? mol_acc.intern_tx_eq_raw(ar.t_buf.data() + bh.t_off, bh.t_len) : UINT32_MAX;
                    uint32_t sh = mol_acc.shard_for(cb_pk);
                    stage_shards[sh].push_back({cb_pk, umi_pk, gid, tid, uint32_t(bh.status), bh.pep});
                }
                ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                if (write_sam && !tls_sam[t_i].empty()) { sam_out << tls_sam[t_i]; tls_sam[t_i].clear(); }
            }
            // Parallel 32-shard cb_counts update + shard_bufs append!
            #pragma omp parallel for num_threads(std::min<int>(nt, MolAccumulator::N_SHARDS)) schedule(static)
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                const auto& stg = stage_shards[sh];
                if (stg.empty()) continue;
                auto& cm = mol_acc.cb_counts_sh[sh];
                for (const auto& pr : stg) cm[pr.cb_pk]++;
                auto& dst_sb = mol_acc.shard_bufs[sh];
                dst_sb.insert(dst_sb.end(), stg.begin(), stg.end());
            }
            mol_acc.total_recs += bg;
            if (!mol_acc.spilled && mol_acc.total_recs >= mol_acc.spill_threshold) mol_acc.trigger_spill();
            else if (mol_acc.spilled) {
                for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                    if (mol_acc.shard_bufs[sh].size() >= 8192) mol_acc.flush_shard_to_disk(sh);
                }
            }
            batch.clear();
        };

        // Exception-safe RAII thread joiner for double-buffered I/O (auto-joins on unwind, zero std::terminate, universal libstdc++ ABI!)
        struct ThreadJoiner {
            std::thread th;
            ~ThreadJoiner() { if (th.joinable()) th.join(); }
        };
        std::exception_ptr io_err = nullptr;
        while (!cur_batch.empty()) {
            {
                ThreadJoiner reader_th{std::thread([&]() {
                    try { fill_next(next_batch, nullptr); } catch (...) { io_err = std::current_exception(); }
                })};
                process_batch(cur_batch);
            }
            if (io_err) std::rethrow_exception(io_err);
            cur_batch.swap(next_batch);
        }
        mol_acc.merge_shard_cb_counts();
        double map_sec = omp_get_wtime() - t0;

        tls_b.clear(); tls_b.shrink_to_fit();
        double intern_sec = 0.0;
        if (is_ss3) {
            QuantResult qr_u = run_native_quantification(mol_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), true, nullptr, true, nt, false);
            QuantResult qr_i = run_native_quantification(internal_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, false);
            QuantResult qr_f;
            if (compute_isoforms) qr_f = run_native_quantification(full_iso_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, true);
            merge_ss3_quant_results(qr_u, qr_i, compute_isoforms ? &qr_f : nullptr, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()));
            vh->last_qr = std::move(qr_u);
        } else {
            vh->last_qr = run_native_quantification(
                mol_acc,
                static_cast<uint32_t>(idx.gtf.genes.size()),
                static_cast<uint32_t>(idx.gtf.transcripts.size()),
                true, wl.empty() ? nullptr : &wl, true, nt, compute_isoforms != 0
            );
        }
        vh->last_obs_blob.clear();
        for (const auto& s : vh->last_qr.obs_names) { vh->last_obs_blob += s; vh->last_obs_blob.push_back('\n'); }

        std::ostringstream os;
        os << "{\"total_reads\":" << total_reads << ",\"mapped_reads\":" << mapped_reads
           << ",\"gene_assigned\":" << gene_assigned << ",\"n_spliced\":" << n_spliced
           << ",\"n_unspliced\":" << n_unspliced << ",\"n_ambiguous\":" << n_ambig
           << ",\"inferred_strand\":" << int(cal.inferred_strand) << ",\"est_err_rate\":" << cal.est_err_rate
           << ",\"elapsed_sec\":" << map_sec << ",\"quant_sec\":" << (vh->last_qr.quant_sec + intern_sec)
           << ",\"reads_per_sec\":" << (total_reads / std::max(1e-6, map_sec))
           << ",\"umi_m_eff\":" << vh->last_qr.umi_m_eff << ",\"n_oversaturated_entries\":" << vh->last_qr.n_oversaturated_entries << ",\"used_disk_spill\":" << (vh->last_qr.used_disk_spill ? "true" : "false") << ",\"n_umi_reads\":" << n_umi_reads << ",\"n_internal_reads\":" << n_internal_reads << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

const char* vernier_map_and_quantify_long(
    void* h,
    const char* fq_list_semi,
    const char* anchor_cstr,
    int cb_len,
    int umi_len,
    const char* whitelist_path,
    int protocol_strand,
    uint64_t max_reads,
    int n_threads,
    int compute_isoforms
) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2) throw std::runtime_error("VERNIER index is not loaded or built");
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads(); (void)nt;
        auto fq_paths = split_str(fq_list_semi ? fq_list_semi : "", ';');
        if (fq_paths.empty()) throw std::runtime_error("fq_paths must be non-empty");
        for (const auto& fp : fq_paths) {
            if (is_non_seekable_path(fp)) {
                throw std::runtime_error(
                    "Non-seekable FASTQ stream ('" + fp + "') is not supported on the two-pass long-read path; "
                    "pass a regular file path instead.");
            }
        }
        std::string anchor_seq = anchor_cstr ? anchor_cstr : "";
        std::string term_seq;
        bool is_ss3_se = false;
        if (anchor_seq.rfind("__SS3_SE__:", 0) == 0) {
            auto sparts = split_keep_empty(anchor_seq, ':');
            if (sparts.size() == 4) {
                is_ss3_se = true;
                anchor_seq = sparts[1];
                umi_len = std::stoi(sparts[2]);
                term_seq = sparts[3];
            }
        } else {
            size_t pipe_p = anchor_seq.find('|');
            if (pipe_p != std::string::npos) {
                term_seq = anchor_seq.substr(pipe_p + 1);
                anchor_seq = anchor_seq.substr(0, pipe_p);
            }
        }
        std::string core_anc = (anchor_seq.size() >= 10) ? anchor_seq.substr(1, 8) : "";
        std::string core_anc2 = (anchor_seq.size() >= 16) ? anchor_seq.substr(anchor_seq.size() - 9, 8) : "";
        std::unordered_set<std::string> wl;
        load_whitelist_file(whitelist_path, wl);

        auto find_anc_fuzzy = [&](const std::string& str, size_t start_pos) -> size_t {
            size_t best = str.find(anchor_seq, start_pos);
            if (!core_anc.empty()) {
                size_t pc = str.find(core_anc, start_pos + 1);
                if (pc != std::string::npos && pc >= 1 && (pc - 1) < best) best = pc - 1;
            }
            if (!core_anc2.empty() && anchor_seq.size() >= 16) {
                size_t off2 = anchor_seq.size() - 9;
                size_t pc2 = str.find(core_anc2, start_pos + off2);
                if (pc2 != std::string::npos && pc2 >= off2 && (pc2 - off2) < best) best = pc2 - off2;
            }
            return best;
        };

        struct SegRec { std::string cb, umi, cdna; bool is_internal = false; int8_t read_strand = 99; };
        auto extract_segments = [&](const std::string& s, const std::string& q, std::vector<SegRec>& dst, bool& saw_anchor) -> bool {
            bool found_any = false;
            saw_anchor = false;
            std::string rc_s;
            for (int ori = 0; ori < 2 && !found_any; ++ori) {
                const std::string& cur = (ori == 0) ? s : (rc_s = revcomp(s));
                size_t pos = 0;
                while (pos + anchor_seq.size() + size_t(cb_len) + size_t(umi_len) + 30 <= cur.size()) {
                    size_t idx_a = find_anc_fuzzy(cur, pos);
                    if (idx_a == std::string::npos) break;
                    saw_anchor = true;
                    size_t tech_s = idx_a + anchor_seq.size();
                    if (tech_s + size_t(cb_len) + size_t(umi_len) + 25 > cur.size()) break;

                    std::string cb = cur.substr(tech_s, size_t(cb_len));
                    std::string umi = (umi_len > 0) ? cur.substr(tech_s + size_t(cb_len), size_t(umi_len)) : "";
                    std::string umi_q;
                    if (umi_len > 0 && q.size() == cur.size()) {
                        if (ori == 0) umi_q = q.substr(tech_s + size_t(cb_len), size_t(umi_len));
                        else {
                            umi_q = q.substr(cur.size() - (tech_s + size_t(cb_len + umi_len)), size_t(umi_len));
                            std::reverse(umi_q.begin(), umi_q.end());
                        }
                    }
                    size_t cdna_s = tech_s + size_t(cb_len + umi_len);
                    size_t search_hi = std::min(cur.size(), cdna_s + 25);
                    if (!term_seq.empty()) {
                        std::string tcore = (term_seq.size() >= 8) ? term_seq.substr(0, 8) : term_seq;
                        size_t tp = cur.find(tcore, cdna_s);
                        if (tp != std::string::npos && tp < search_hi) cdna_s = std::min(cur.size(), tp + term_seq.size());
                    } else {
                        size_t pt = cur.find("TTTTTT", cdna_s);
                        if (pt != std::string::npos && pt < search_hi) {
                            cdna_s = pt + 6;
                            while (cdna_s < cur.size() && cur[cdna_s] == 'T') cdna_s++;
                        }
                    }
                    size_t next_a = find_anc_fuzzy(cur, cdna_s + 50);
                    size_t cdna_e = (next_a != std::string::npos) ? next_a : cur.size();
                    if (cdna_e > cdna_s + 30 && cb_has_valid_bases(cb) && umi_is_valid(umi, umi_q)) {
                        dst.push_back({std::move(cb), std::move(umi), cur.substr(cdna_s, cdna_e - cdna_s)});
                        found_any = true;
                    }
                    pos = (next_a != std::string::npos) ? next_a : cur.size();
                }
            }
            return found_any;
        };

        // Calibrate strand & error model on EXTRACTED ORIENTED cDNA SEGMENTS when barcoded!
        MinHashPilot mhp(400);
        {
            uint64_t seen = 0;
            std::vector<SegRec> p_segs;
            for (const auto& fp : fq_paths) {
                GzFastqReader f(fp);
                std::string id, s, q;
                while (f.next_read(id, s, q)) {
                    if (cb_len > 0 && !anchor_seq.empty()) {
                        p_segs.clear(); bool sa = false;
                        if (extract_segments(s, q, p_segs, sa)) {
                            for (const auto& sg : p_segs) if (sg.cdna.size() >= 60) mhp.consider(sg.cdna);
                        }
                    } else if (s.size() >= 60) {
                        mhp.consider(s);
                    }
                    if (max_reads > 0 && ++seen >= max_reads) break;
                }
                if (max_reads > 0 && seen >= max_reads) break;
            }
        }
        auto pilot = mhp.extract();
        PilotCalibration cal = run_pilot_calibration(pilot, idx, static_cast<int8_t>(protocol_strand), nt);

        double t0 = omp_get_wtime();
        uint64_t total_reads = 0, total_segs = 0, mapped_segs = 0, gene_assigned = 0, unanchored_reads = 0;
        uint64_t n_umi_reads_se = 0, n_internal_reads_se = 0;
        MolAccumulator mol_acc, internal_acc, full_iso_acc;
        std::vector<SegRec> batch; batch.reserve(2048);

        auto process_batch = [&]() {
            if (batch.empty()) return;
            std::vector<AlignmentResult> alns(batch.size());
            #pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
            for (size_t i = 0; i < batch.size(); ++i) {
                int8_t eff_st = (batch[i].read_strand == 99) ? cal.inferred_strand : batch[i].read_strand;
                auto r = align_read_fast(batch[i].cdna, idx, cal.sm, eff_st);
                apply_null_gate(batch[i].cdna, r, idx, cal, fnv1a_hash(batch[i].cdna));
                alns[i] = std::move(r);
            }
            std::vector<uint32_t> empty_tx;
            for (size_t i = 0; i < batch.size(); ++i) {
                total_segs++;
                const auto& r = alns[i];
                if (r.mapped) {
                    mapped_segs++;
                    if (!r.gene_hits.empty()) {
                        gene_assigned++;
                        if (is_ss3_se && batch[i].is_internal) {
                            internal_acc.add(batch[i].cb, "", r.gene_hits, compute_isoforms ? r.tx_hits : empty_tx, r.splice_status, static_cast<float>(r.pep), &r.gene_splice_mask, &r.gene_weight_q8);
                            if (compute_isoforms) full_iso_acc.add(batch[i].cb, "", r.gene_hits, r.tx_hits, r.splice_status, static_cast<float>(r.pep), &r.gene_splice_mask, &r.gene_weight_q8);
                        } else {
                            mol_acc.add(batch[i].cb, batch[i].umi, r.gene_hits, compute_isoforms ? r.tx_hits : empty_tx, r.splice_status, static_cast<float>(r.pep), &r.gene_splice_mask, &r.gene_weight_q8);
                            if (is_ss3_se && compute_isoforms) full_iso_acc.add(batch[i].cb, "", r.gene_hits, r.tx_hits, r.splice_status, static_cast<float>(r.pep), &r.gene_splice_mask, &r.gene_weight_q8);
                        }
                    }
                }
            }
            batch.clear();
        };

        bool done = false;
        for (const auto& fp : fq_paths) {
            if (done) break;
            std::string cell_label = file_stem(fp);
            GzFastqReader f(fp);
            std::string id, s, q;
            while (f.next_read(id, s, q)) {
                total_reads++;
                if (cb_len > 0 && !anchor_seq.empty()) {
                    bool saw_anchor = false;
                    bool found_any = extract_segments(s, q, batch, saw_anchor);
                    if (!found_any && !saw_anchor) unanchored_reads++;
                } else if (is_ss3_se) {
                    const int8_t tag_st = (protocol_strand == 0) ? 0 : ((protocol_strand == -1) ? -1 : 1);
                    if (match_ss3_prefix(s, anchor_seq, umi_len, term_seq)) {
                        std::string umi = s.substr(anchor_seq.size(), umi_len);
                        std::string umi_q = (anchor_seq.size() + umi_len <= q.size()) ? q.substr(anchor_seq.size(), umi_len) : "";
                        if (umi_is_valid(umi, umi_q)) {
                            std::string trimmed = s.substr(anchor_seq.size() + static_cast<size_t>(umi_len) + term_seq.size());
                            if (trimmed.size() >= 20) batch.push_back({cell_label, std::move(umi), std::move(trimmed), false, tag_st});
                            n_umi_reads_se++;
                        }
                    } else if (s.size() >= 20) {
                        batch.push_back({cell_label, "", s, true, 0});
                        n_internal_reads_se++;
                    }
                } else if (s.size() >= 20) {
                    batch.push_back({cell_label, "", s, false, 99});
                }
                if (batch.size() >= 2048) process_batch();
                if (max_reads > 0 && total_reads >= max_reads) { done = true; break; }
            }
        }
        process_batch();
        double map_sec = omp_get_wtime() - t0;

        if (is_ss3_se) {
            QuantResult qr_u = run_native_quantification(mol_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), true, nullptr, true, nt, false);
            QuantResult qr_i = run_native_quantification(internal_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, false);
            QuantResult qr_f;
            if (compute_isoforms) qr_f = run_native_quantification(full_iso_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, true);
            merge_ss3_quant_results(qr_u, qr_i, compute_isoforms ? &qr_f : nullptr, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()));
            vh->last_qr = std::move(qr_u);
        } else {
            vh->last_qr = run_native_quantification(
                mol_acc,
                static_cast<uint32_t>(idx.gtf.genes.size()),
                static_cast<uint32_t>(idx.gtf.transcripts.size()),
                true, wl.empty() ? nullptr : &wl, true, nt, compute_isoforms != 0
            );
        }
        vh->last_obs_blob.clear();
        for (const auto& s : vh->last_qr.obs_names) { vh->last_obs_blob += s; vh->last_obs_blob.push_back('\n'); }

        std::ostringstream os;
        os << "{\"total_reads\":" << total_reads << ",\"total_segments\":" << total_segs
           << ",\"mapped_segments\":" << mapped_segs << ",\"gene_assigned\":" << gene_assigned
           << ",\"unanchored_reads\":" << unanchored_reads << ",\"n_umi_reads\":" << n_umi_reads_se << ",\"n_internal_reads\":" << n_internal_reads_se
           << ",\"inferred_strand\":" << int(cal.inferred_strand) << ",\"est_err_rate\":" << cal.est_err_rate
           << ",\"elapsed_sec\":" << map_sec << ",\"quant_sec\":" << vh->last_qr.quant_sec
           << ",\"umi_m_eff\":" << vh->last_qr.umi_m_eff
           << ",\"n_oversaturated_entries\":" << vh->last_qr.n_oversaturated_entries
           << ",\"used_disk_spill\":" << (vh->last_qr.used_disk_spill ? "true" : "false") << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

void vernier_get_quant_obs(
    void* h,
    uint64_t* n_obs_out,
    const char** obs_blob_out,
    const int64_t** reads_out,
    const float** umis_out,
    const int64_t** genes_out,
    const float** pep_out,
    const float** pcell_out
) {
    auto* vh = static_cast<VernierHandle*>(h);
    const auto& qr = vh->last_qr;
    *n_obs_out = qr.obs_names.size();
    *obs_blob_out = vh->last_obs_blob.c_str();
    *reads_out = qr.obs_reads.data();
    *umis_out = qr.obs_umis.data();
    *genes_out = qr.obs_genes.data();
    *pep_out = qr.obs_pep.data();
    *pcell_out = qr.obs_p_cell.data();
}

void vernier_get_quant_csr(
    void* h,
    int which,
    uint32_t* n_rows_out, uint32_t* n_cols_out, uint64_t* nnz_out,
    const int64_t** indptr_out, const int32_t** indices_out, const float** data_out
) {
    auto* vh = static_cast<VernierHandle*>(h);
    const CSRMatrix* m = &vh->last_qr.X_tot;
    if (which == 1) m = &vh->last_qr.X_spl;
    else if (which == 2) m = &vh->last_qr.X_uns;
    else if (which == 3) m = &vh->last_qr.X_amb;
    else if (which == 4) m = &vh->last_qr.X_iso;
    else if (which == 5) m = &vh->last_qr.X_internal;
    *n_rows_out = m->n_rows; *n_cols_out = m->n_cols; *nnz_out = m->data.size();
    *indptr_out = m->indptr.data(); *indices_out = m->indices.data(); *data_out = m->data.data();
}

void vernier_free_quant_csr(void* h, int which) {
    auto* vh = static_cast<VernierHandle*>(h);
    if (which == 0) vh->last_qr.X_tot.clear_and_free();
    else if (which == 1) vh->last_qr.X_spl.clear_and_free();
    else if (which == 2) vh->last_qr.X_uns.clear_and_free();
    else if (which == 3) vh->last_qr.X_amb.clear_and_free();
    else if (which == 4) vh->last_qr.X_iso.clear_and_free();
    else if (which == 5) vh->last_qr.X_internal.clear_and_free();
}

void vernier_clear_quant(void* h) {
    auto* vh = static_cast<VernierHandle*>(h);
    vh->last_qr = QuantResult{};
    vh->last_obs_blob.clear();
    vh->last_obs_blob.shrink_to_fit();
}


void vernier_free_cstr(char* p) {
    std::free(p);
}

static char* dup_cstr(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out) return nullptr;
    std::memcpy(out, s.data(), s.size() + 1);
    return out;
}

// Single-pass streaming FASTQ preflight probe (works on .fastq.gz, .fastq, FIFOs, and stdin "-").
// Reads at most max_reads records/pairs, strictly validates zlib CRC32/ISIZE and 4-line FASTQ
// structure, computes exact read-length quantiles & dead-cycle-N positions, and returns sampled
// pilot reads in memory so Python chemistry inference never reopens the stream.
int vernier_probe_fastqs(
    const char* r1_paths_nl,
    const char* r2_paths_nl,
    uint64_t max_reads,
    uint64_t pilot_cap,
    char** stats_json_out,
    char** pilot_blob_out
) {
    if (stats_json_out) *stats_json_out = nullptr;
    if (pilot_blob_out) *pilot_blob_out = nullptr;
    if (max_reads == 0) max_reads = 100000;
    if (pilot_cap == 0) pilot_cap = 15000;
    pilot_cap = std::min<uint64_t>(pilot_cap, 200000);

    auto split_nl = [](const char* s) -> std::vector<std::string> {
        std::vector<std::string> out;
        if (!s || !*s) return out;
        std::string cur;
        for (const char* p = s; *p; ++p) {
            if (*p == '\n') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(*p);
            }
        }
        if (!cur.empty()) out.push_back(cur);
        return out;
    };

    const std::vector<std::string> r1_paths = split_nl(r1_paths_nl);
    const std::vector<std::string> r2_paths = split_nl(r2_paths_nl);
    bool is_paired = !r2_paths.empty();
    const bool is_sra_input = (!is_paired && r1_paths.size() == 1 && is_sra_file_path(r1_paths[0]));
    uint64_t sra_num_spots = 0;
    bool sra_has_quality = false;
    std::vector<SraSegmentInfo> sra_segments;
    int sra_seg0 = 0, sra_seg1 = -1;

    static constexpr size_t MAX_CYCLE_TRACK = 200;
    struct StreamAcc {
        bool saw_gzip = false;
        bool saw_plain = false;
        uint64_t total_bases = 0;
        uint64_t total_n = 0;
        std::vector<uint32_t> lens;
        uint64_t cyc_cov[MAX_CYCLE_TRACK]{};
        uint64_t cyc_n[MAX_CYCLE_TRACK]{};

        void observe(const std::string& seq) {
            const size_t L = seq.size();
            lens.push_back(static_cast<uint32_t>(L));
            total_bases += L;
            const size_t lim = std::min(L, MAX_CYCLE_TRACK);
            for (size_t i = 0; i < lim; ++i) {
                cyc_cov[i]++;
                if (seq[i] == 'N') { cyc_n[i]++; total_n++; }
            }
            for (size_t i = lim; i < L; ++i) {
                if (seq[i] == 'N') total_n++;
            }
        }
    };

    auto is_clean_seq = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        size_t n_cnt = 0;
        for (char c : s) if (c == 'N') n_cnt++;
        return n_cnt * 5 <= s.size();
    };

    StreamAcc acc0, acc1;
    uint64_t reads_inspected = 0;
    bool header_ok = true;
    bool ok = true;
    bool file_not_found = false;
    bool gzip_corrupt = false;
    bool saw_skipped_n = false;
    std::string term_reason = "eof_clean";
    std::string err_msg;

    std::vector<std::string> clean_s0, clean_s1, raw_s0, raw_s1;

    auto format_stream_json = [](const StreamAcc& a) -> std::string {
        uint32_t lmin = 0, lp10 = 0, lmed = 0, lp90 = 0, lmax = 0;
        if (!a.lens.empty()) {
            std::vector<uint32_t> sl = a.lens;
            std::sort(sl.begin(), sl.end());
            const size_t n = sl.size();
            lmin = sl.front();
            lmax = sl.back();
            lp10 = sl[static_cast<size_t>((n - 1) * 0.10)];
            lmed = sl[n / 2];
            lp90 = sl[static_cast<size_t>((n - 1) * 0.90)];
        }
        const double n_frac = (a.total_bases > 0) ? (double(a.total_n) / double(a.total_bases)) : 0.0;
        const size_t check_lim = std::min<size_t>(lmed > 0 ? lmed : 0, MAX_CYCLE_TRACK);
        std::string dc = "[";
        bool first = true;
        for (size_t i = 0; i < check_lim; ++i) {
            if (a.cyc_cov[i] > 0 && double(a.cyc_n[i]) / double(a.cyc_cov[i]) >= 0.50) {
                if (!first) dc += ",";
                dc += std::to_string(i);
                first = false;
            }
        }
        dc += "]";
        std::ostringstream oss;
        oss << "{\"is_gzip\":" << (a.saw_gzip ? "true" : "false")
            << ",\"min\":" << lmin
            << ",\"p10\":" << lp10
            << ",\"median\":" << lmed
            << ",\"p90\":" << lp90
            << ",\"max\":" << lmax
            << ",\"n_fraction\":" << n_frac
            << ",\"dead_cycles\":" << dc << "}";
        return oss.str();
    };

    try {
        const size_t cap_r = static_cast<size_t>(std::min<uint64_t>(pilot_cap, max_reads));
        clean_s0.reserve(cap_r);
        raw_s0.reserve(cap_r);
        if (is_sra_input) {
            SraLayout sra_lay = inspect_sra_layout(r1_paths[0]);
            sra_num_spots = sra_lay.num_spots;
            sra_has_quality = sra_lay.has_quality;
            sra_segments = sra_lay.segments;
            sra_seg0 = sra_lay.seg0_idx;
            sra_seg1 = sra_lay.seg1_idx;
            is_paired = sra_lay.is_paired;
            if (is_paired) { clean_s1.reserve(cap_r); raw_s1.reserve(cap_r); }
            if (sra_num_spots == 0) {
                term_reason = "empty_input";
            } else {
                SraCursor cur;
                cur.open(r1_paths[0], /*need_qual=*/false, /*need_meta=*/true, 8ULL * 1024ULL * 1024ULL);
                const uint64_t to_read = std::min<uint64_t>(max_reads, sra_num_spots);
                std::string s0, q0, s1, q1;
                for (uint64_t i = 0; i < to_read; ++i) {
                    int64_t rid = cur.first_row + static_cast<int64_t>(i);
                    if (!cur.read_spot(rid, sra_seg0, sra_seg1, false, false, s0, q0, s1, q1)) {
                        throw std::runtime_error("libncbi-vdb: failed reading spot " + std::to_string(rid) + " in " + r1_paths[0]);
                    }
                    if (s0.empty() || (is_paired && s1.empty())) continue;
                    reads_inspected++;
                    acc0.observe(s0);
                    if (is_paired) acc1.observe(s1);
                    if (raw_s0.size() < pilot_cap) {
                        raw_s0.push_back(s0);
                        if (is_paired) raw_s1.push_back(s1);
                    }
                    if (clean_s0.size() < pilot_cap) {
                        if (is_clean_seq(s0) && (!is_paired || is_clean_seq(s1))) {
                            clean_s0.push_back(std::move(s0));
                            if (is_paired) clean_s1.push_back(std::move(s1));
                        } else {
                            saw_skipped_n = true;
                        }
                    }
                }
                term_reason = (sra_num_spots > max_reads) ? "early_stop_limit" : "eof_clean";
            }
        } else {
        if (is_paired) { clean_s1.reserve(cap_r); raw_s1.reserve(cap_r); }
        size_t stdin_cnt = 0;
        for (const auto& p : r1_paths) if (p == "-") stdin_cnt++;
        for (const auto& p : r2_paths) if (p == "-") stdin_cnt++;
        if (stdin_cnt > 1) {
            ok = false;
            header_ok = false;
            term_reason = "truncated_or_corrupt";
            err_msg = "Cannot read multiple FASTQ streams from stdin ('-')";
        } else if (r1_paths.empty() || (is_paired && r1_paths.size() != r2_paths.size())) {
            ok = false;
            header_ok = false;
            term_reason = "truncated_or_corrupt";
            err_msg = "Invalid input FASTQ list";
        } else {
            bool hit_limit = false;
            for (size_t fi = 0; fi < r1_paths.size() && ok && !hit_limit; ++fi) {
                const bool non_seek0 = is_non_seekable_path(r1_paths[fi]);
                const bool non_seek1 = is_paired ? is_non_seekable_path(r2_paths[fi]) : false;
                if (!non_seek0 && r1_paths[fi] != "-") {
                    struct stat st{};
                    if (::stat(r1_paths[fi].c_str(), &st) != 0) {
                        file_not_found = true;
                        throw std::runtime_error("Cannot open FASTQ: " + r1_paths[fi]);
                    }
                }
                if (is_paired && !non_seek1 && r2_paths[fi] != "-") {
                    struct stat st{};
                    if (::stat(r2_paths[fi].c_str(), &st) != 0) {
                        file_not_found = true;
                        throw std::runtime_error("Cannot open FASTQ: " + r2_paths[fi]);
                    }
                }
                GzFastqReader f0(r1_paths[fi]);
                if (f0.is_gz) acc0.saw_gzip = true; else acc0.saw_plain = true;
                std::unique_ptr<GzFastqReader> f1;
                if (is_paired) {
                    f1 = std::make_unique<GzFastqReader>(r2_paths[fi]);
                    if (f1->is_gz) acc1.saw_gzip = true; else acc1.saw_plain = true;
                }

                std::string id0, s0, q0, id1, s1, q1;
                while (reads_inspected < max_reads) {
                    bool ok0 = f0.next_read_strict(id0, s0, q0);
                    if (!is_paired) {
                        if (!ok0) break;
                        acc0.observe(s0);
                        if (raw_s0.size() < pilot_cap) raw_s0.push_back(s0);
                        if (clean_s0.size() < pilot_cap) {
                            if (is_clean_seq(s0)) clean_s0.push_back(std::move(s0));
                            else saw_skipped_n = true;
                        }
                        reads_inspected++;
                    } else {
                        bool ok1 = f1->next_read_strict(id1, s1, q1);
                        if (!ok0 && !ok1) break;
                        if (ok0 != ok1) {
                            ok = false;
                            header_ok = false;
                            term_reason = "mate_count_mismatch";
                            err_msg = "Paired FASTQ mate count mismatch within inspected prefix";
                            break;
                        }
                        acc0.observe(s0);
                        acc1.observe(s1);
                        if (raw_s0.size() < pilot_cap) { raw_s0.push_back(s0); raw_s1.push_back(s1); }
                        if (clean_s0.size() < pilot_cap) {
                            if (is_clean_seq(s0) && is_clean_seq(s1)) {
                                clean_s0.push_back(std::move(s0));
                                clean_s1.push_back(std::move(s1));
                            } else {
                                saw_skipped_n = true;
                            }
                        }
                        reads_inspected++;
                    }
                }

                if (ok && reads_inspected >= max_reads) {
                    bool eof0 = f0.check_eof_at_limit(!non_seek0);
                    bool eof1 = is_paired ? f1->check_eof_at_limit(!non_seek1) : true;
                    if (is_paired && (eof0 != eof1) && !non_seek0 && !non_seek1) {
                        ok = false;
                        header_ok = false;
                        term_reason = "mate_count_mismatch";
                        err_msg = "Paired FASTQ mate count mismatch at inspection limit";
                    } else if (!(eof0 && eof1) || (fi + 1 < r1_paths.size())) {
                        hit_limit = true;
                    }
                }
            }
            if (ok) {
                if (reads_inspected == 0) {
                    term_reason = "empty_input";
                } else if (hit_limit) {
                    term_reason = "early_stop_limit";
                } else {
                    term_reason = "eof_clean";
                }
            }
        }
        }
    } catch (const std::exception& e) {
        ok = false;
        err_msg = e.what();
        if (file_not_found) {
            term_reason = "file_not_found";
            header_ok = false;
        } else {
            term_reason = "truncated_or_corrupt";
            if (err_msg.find("gzip") != std::string::npos || err_msg.find("zlib") != std::string::npos) {
                gzip_corrupt = true;
            } else if (err_msg.find("Malformed FASTQ") != std::string::npos ||
                       err_msg.find("Truncated FASTQ") != std::string::npos) {
                header_ok = false;
            }
        }
    }

    const bool any_gz = acc0.saw_gzip || acc1.saw_gzip;
    std::string gz_eof_json = "null";
    if (gzip_corrupt) {
        gz_eof_json = "false";
    } else if (any_gz && ok && (term_reason == "eof_clean" || term_reason == "empty_input")) {
        gz_eof_json = "true";
    } else if (any_gz && !ok && term_reason == "truncated_or_corrupt") {
        gz_eof_json = "false";
    }

    const bool use_clean = clean_s0.size() >= std::min<size_t>(500, raw_s0.size());
    const auto& out0 = use_clean ? clean_s0 : raw_s0;
    const auto& out1 = use_clean ? clean_s1 : raw_s1;
    const bool skipped_n_head = use_clean && saw_skipped_n;

    std::string pilot_blob;
    if (ok && reads_inspected > 0) {
        size_t est = 0;
        for (size_t i = 0; i < out0.size(); ++i) est += out0[i].size() + (is_paired ? out1[i].size() + 2 : 1);
        pilot_blob.reserve(est + 16);
        for (size_t i = 0; i < out0.size(); ++i) {
            pilot_blob.append(out0[i]);
            if (is_paired) {
                pilot_blob.push_back('\t');
                pilot_blob.append(out1[i]);
            }
            pilot_blob.push_back('\n');
        }
    }

    std::ostringstream js;
    std::string segs_js = "null";
    if (is_sra_input) {
        std::ostringstream sso;
        sso << "[";
        for (size_t i = 0; i < sra_segments.size(); ++i) {
            if (i > 0) sso << ",";
            sso << "{\"index\":" << sra_segments[i].seg_idx
                << ",\"median_len\":" << sra_segments[i].median_len
                << ",\"type\":\"" << ((sra_segments[i].read_type & 1u) ? "biological" : "technical") << "\""
                << ",\"selected\":" << ((static_cast<int>(sra_segments[i].seg_idx) == sra_seg0 || static_cast<int>(sra_segments[i].seg_idx) == sra_seg1) ? "true" : "false")
                << "}";
        }
        sso << "]";
        segs_js = sso.str();
    }
    js << "{\"ok\":" << (ok ? "true" : "false")
       << ",\"is_paired\":" << (is_paired ? "true" : "false")
       << ",\"is_sra\":" << (is_sra_input ? "true" : "false")
       << ",\"num_spots\":" << (is_sra_input && ok ? std::to_string(sra_num_spots) : std::string("null"))
       << ",\"sra_has_quality\":" << (is_sra_input && ok ? (sra_has_quality ? "true" : "false") : std::string("null"))
       << ",\"sra_segments\":" << segs_js
       << ",\"reads_inspected\":" << reads_inspected
       << ",\"max_reads_limit\":" << max_reads
       << ",\"header_ok\":" << (header_ok ? "true" : "false")
       << ",\"gzip_eof_clean\":" << gz_eof_json
       << ",\"termination_reason\":\"" << json_escape(term_reason) << "\""
       << ",\"skipped_n_head\":" << (skipped_n_head ? "true" : "false")
       << ",\"error\":" << (err_msg.empty() ? "null" : ("\"" + json_escape(err_msg) + "\""))
       << ",\"streams\":[" << format_stream_json(acc0);
    if (is_paired) js << "," << format_stream_json(acc1);
    js << "]}";

    if (stats_json_out) *stats_json_out = dup_cstr(js.str());
    if (pilot_blob_out) *pilot_blob_out = dup_cstr(pilot_blob);
    return ok ? 0 : 1;
}


const char* vernier_index_signature(void* h) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        if (vh->idx.genome.total_len == 0 || vh->idx.bucket_start.size() < 2) {
            throw std::runtime_error("VERNIER index is not loaded or built");
        }
        vh->last_json = compute_index_sha256(vh->idx);
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

// Unified paired/SRA mapper supporting:
//   - Standard FASTQ pairs (r1_list_semi, r2_list_semi)
//   - Native in-process .sra archives via optional dlopen("libncbi-vdb") (r1_list_semi = "file.sra", r2_list_semi = "")
//   - 0-based half-open --spot-range [spot_start, spot_end) on .sra files
//   - Raw unfiltered shard export (--emit-shards <path>) skipping cell calling/quantification
const char* vernier_map_and_quantify_paired_ex(
    void* h,
    const char* r1_list_semi,
    const char* r2_list_semi,
    int cb_stream,
    const char* cb_spans_str,
    const char* umi_span_str,
    const char* anchor_spec_cstr,
    const char* whitelist_path,
    int protocol_strand,
    uint64_t max_reads,
    int n_threads,
    const char* out_sam_path,
    int compute_isoforms,
    uint64_t spot_start,
    uint64_t spot_end,
    const char* emit_shard_path,
    const char* layout_json_cstr,
    const char* source_id_cstr
) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2) {
            throw std::runtime_error("VERNIER index is not loaded or built");
        }
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
        if (nt < 1) nt = 1;

        auto r1_paths = split_str(r1_list_semi ? r1_list_semi : "", ';');
        auto r2_paths = split_str(r2_list_semi ? r2_list_semi : "", ';');
        const bool is_sra = (r1_paths.size() == 1 && r2_paths.empty() && is_sra_file_path(r1_paths[0]));
        const bool has_spot_range = (spot_start > 0 || spot_end > 0);
        const bool do_emit_shard = (emit_shard_path && emit_shard_path[0] != '\0');

        if (!is_sra) {
            if (has_spot_range) {
                throw std::runtime_error("--spot-range START:END is only supported on local .sra inputs");
            }
            if (r1_paths.empty() || r1_paths.size() != r2_paths.size()) {
                throw std::runtime_error("r1_paths and r2_paths must be non-empty and equal length");
            }
        } else {
            if (has_spot_range && spot_end <= spot_start) {
                throw std::runtime_error(
                    "Invalid --spot-range: END (" + std::to_string(spot_end) +
                    ") must be strictly greater than START (" + std::to_string(spot_start) + ")"
                );
            }
        }

        std::string anchor_spec = anchor_spec_cstr ? anchor_spec_cstr : "";
        bool is_smartseq = (anchor_spec == "__PAIRED_NO_CB__");
        bool is_ss3 = false;
        std::string ss3_tag, ss3_spacer;
        int ss3_umi_len = 0, ss3_tag_stream = 0;
        std::string stag_anc;
        int stag_l_trim = 0, stag_l_cb = 0, stag_r_trim = 0, stag_r_cb = 0, stag_umi = 0;
        bool is_stagger = false;
        if (!anchor_spec.empty() && !is_smartseq) {
            auto parts = split_keep_empty(anchor_spec, ':');
            if (parts.size() == 5 && parts[0] == "__SS3__") {
                is_ss3 = true;
                ss3_tag = parts[1];
                ss3_umi_len = std::stoi(parts[2]);
                ss3_spacer = parts[3];
                ss3_tag_stream = std::stoi(parts[4]);
            } else if (parts.size() == 6) {
                stag_anc = parts[0];
                stag_l_trim = std::stoi(parts[1]); stag_l_cb = std::stoi(parts[2]);
                stag_r_trim = std::stoi(parts[3]); stag_r_cb = std::stoi(parts[4]);
                stag_umi = std::stoi(parts[5]); is_stagger = true;
            }
        }

        std::vector<std::pair<int, int>> cb_spans;
        for (const auto& sp : split_str(cb_spans_str ? cb_spans_str : "", ',')) {
            auto ab = split_str(sp, ':');
            if (ab.size() != 2) throw std::runtime_error("Invalid cb_span: " + sp);
            int a = std::stoi(ab[0]), b = std::stoi(ab[1]);
            if (a < 0 || b <= a) throw std::runtime_error("Invalid cb_span bounds: " + sp);
            cb_spans.push_back({a, b});
        }
        std::pair<int, int> umi_span{0, 0};
        auto uab = split_str(umi_span_str ? umi_span_str : "", ':');
        if (uab.size() == 2) {
            umi_span = {std::stoi(uab[0]), std::stoi(uab[1])};
            if (umi_span.first < 0 || umi_span.second < umi_span.first) throw std::runtime_error("Invalid umi_span bounds");
        }

        std::unordered_set<std::string> wl;
        load_whitelist_file(whitelist_path, wl);

        std::ofstream sam_out;
        if (out_sam_path && out_sam_path[0]) {
            sam_out.open(out_sam_path);
            if (!sam_out) throw std::runtime_error("Cannot open SAM output path: " + std::string(out_sam_path));
            sam_out << "@HD\tVN:1.6\tSO:unsorted\n";
            for (const auto& c : idx.genome.chroms) sam_out << "@SQ\tSN:" << c.name << "\tLN:" << c.length << "\n";
        }
        const bool write_sam = sam_out.is_open();

        constexpr size_t BATCH = 262144;
        struct PairRecMeta {
            uint64_t id_off, cb_off, umi_off, cdna_off;
            uint32_t id_len, cb_len, umi_len, cdna_len;
            uint8_t is_internal = 0;
            int8_t read_strand = 99;
        };
        struct PairBatch {
            std::vector<char> data;
            std::vector<PairRecMeta> recs;
            void clear() { data.clear(); recs.clear(); }
            bool empty() const { return recs.empty(); }
            size_t size() const { return recs.size(); }
            void swap(PairBatch& o) noexcept { data.swap(o.data); recs.swap(o.recs); }
            uint64_t append(const char* p, size_t n) {
                uint64_t off = data.size();
                if (n > 0) {
                    data.resize(off + n);
                    std::memcpy(data.data() + off, p, n);
                }
                return off;
            }
        };

        uint64_t total_reads = 0, mapped_reads = 0, gene_assigned = 0;
        uint64_t n_spliced = 0, n_unspliced = 0, n_ambig = 0;
        uint64_t n_umi_reads = 0, n_internal_reads = 0;
        const bool need_tech_q = is_ss3 || (!is_smartseq && (is_stagger ? stag_umi > 0 : umi_span.second > umi_span.first));
        const bool need_q1 = is_ss3 ? (ss3_tag_stream == 0) : (need_tech_q && (cb_stream == 0));
        const bool need_q2 = is_ss3 ? (ss3_tag_stream != 0) : (need_tech_q && (cb_stream != 0));

        auto emit_pair_into = [&](
            PairBatch& dst,
            const std::string& cur_cell_label,
            const std::string& id1, const std::string& s1, const std::string& q1,
            const std::string& id2, const std::string& s2, const std::string& q2,
            MinHashPilot* mhp_ptr,
            std::string& cb_tmp, std::string& umi_tmp, std::string& umiq_tmp,
            uint64_t& loc_umi_reads, uint64_t& loc_int_reads
        ) {
            if (is_ss3) {
                const std::string& t_s = (ss3_tag_stream == 0) ? s1 : s2;
                const std::string& t_q = (ss3_tag_stream == 0) ? q1 : q2;
                const std::string& m_s = (ss3_tag_stream == 0) ? s2 : s1;
                if (mhp_ptr && m_s.size() >= 20) mhp_ptr->consider(m_s);
                const std::string t_id = (ss3_tag_stream == 0) ? (id1 + "/1") : (id2 + "/2");
                const std::string m_id = (ss3_tag_stream == 0) ? (id2 + "/2") : (id1 + "/1");
                const int8_t tag_st = (protocol_strand == 0) ? 0 : ((protocol_strand == -1) ? -1 : 1);
                const int8_t mate_st = static_cast<int8_t>(-tag_st);
                if (match_ss3_prefix(t_s, ss3_tag, ss3_umi_len, ss3_spacer)) {
                    umi_tmp.assign(t_s, ss3_tag.size(), ss3_umi_len);
                    umiq_tmp.clear();
                    if (ss3_tag.size() + ss3_umi_len <= t_q.size()) umiq_tmp.assign(t_q, ss3_tag.size(), ss3_umi_len);
                    if (umi_is_valid(umi_tmp, umiq_tmp)) {
                        size_t trim = ss3_tag.size() + static_cast<size_t>(ss3_umi_len) + ss3_spacer.size();
                        size_t tlen = (t_s.size() > trim) ? (t_s.size() - trim) : 0;
                        if (tlen >= 20) {
                            uint64_t io = write_sam ? dst.append(t_id.data(), t_id.size()) : 0;
                            uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                            uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                            uint64_t so = dst.append(t_s.data() + trim, tlen);
                            dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(t_id.size()) : 0U, uint32_t(cur_cell_label.size()), uint32_t(umi_tmp.size()), uint32_t(tlen), 0, tag_st});
                        }
                        if (m_s.size() >= 20) {
                            uint64_t io = write_sam ? dst.append(m_id.data(), m_id.size()) : 0;
                            uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                            uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                            uint64_t so = dst.append(m_s.data(), m_s.size());
                            dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(m_id.size()) : 0U, uint32_t(cur_cell_label.size()), uint32_t(umi_tmp.size()), uint32_t(m_s.size()), 0, mate_st});
                        }
                        loc_umi_reads++;
                    }
                } else {
                    if (s1.size() >= 20) {
                        std::string id1_1 = id1 + "/1";
                        uint64_t io = write_sam ? dst.append(id1_1.data(), id1_1.size()) : 0;
                        uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                        uint64_t so = dst.append(s1.data(), s1.size());
                        dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id1_1.size()) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s1.size()), 1, 0});
                    }
                    if (s2.size() >= 20) {
                        std::string id2_2 = id2 + "/2";
                        uint64_t io = write_sam ? dst.append(id2_2.data(), id2_2.size()) : 0;
                        uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                        uint64_t so = dst.append(s2.data(), s2.size());
                        dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id2_2.size()) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s2.size()), 1, 0});
                    }
                    loc_int_reads++;
                }
            } else if (is_smartseq) {
                if (mhp_ptr && s1.size() >= 20) mhp_ptr->consider(s1);
                if (s1.size() >= 20) {
                    uint64_t io = write_sam ? dst.append((id1 + "/1").data(), id1.size() + 2) : 0;
                    uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                    uint64_t so = dst.append(s1.data(), s1.size());
                    dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id1.size() + 2) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s1.size())});
                }
                if (s2.size() >= 20) {
                    uint64_t io = write_sam ? dst.append((id2 + "/2").data(), id2.size() + 2) : 0;
                    uint64_t co = dst.append(cur_cell_label.data(), cur_cell_label.size());
                    uint64_t so = dst.append(s2.data(), s2.size());
                    dst.recs.push_back({io, co, 0, so, write_sam ? uint32_t(id2.size() + 2) : 0U, uint32_t(cur_cell_label.size()), 0U, uint32_t(s2.size())});
                }
            } else {
                const std::string& tech = (cb_stream == 0) ? s1 : s2;
                const std::string& tech_q = (cb_stream == 0) ? q1 : q2;
                const std::string& cdna = (cb_stream == 0) ? s2 : s1;
                if (mhp_ptr && cdna.size() >= 20) mhp_ptr->consider(cdna);
                cb_tmp.clear(); umi_tmp.clear(); umiq_tmp.clear();
                bool ok_cb = true;
                if (is_stagger) {
                    size_t pos_a = tech.find(stag_anc);
                    if (pos_a == std::string::npos || int(pos_a) < stag_l_trim + stag_l_cb ||
                        pos_a + stag_anc.size() + stag_r_trim + stag_r_cb + stag_umi > tech.size()) ok_cb = false;
                    else {
                        cb_tmp.append(tech, pos_a - stag_l_trim - stag_l_cb, stag_l_cb);
                        cb_tmp.append(tech, pos_a + stag_anc.size() + stag_r_trim, stag_r_cb);
                        if (stag_umi > 0) {
                            size_t u0 = pos_a + stag_anc.size() + stag_r_trim + stag_r_cb;
                            umi_tmp.assign(tech, u0, stag_umi);
                            if (u0 + stag_umi <= tech_q.size()) umiq_tmp.assign(tech_q, u0, stag_umi);
                        }
                    }
                } else {
                    for (auto& [a, b] : cb_spans) {
                        if (b > int(tech.size())) { ok_cb = false; break; }
                        cb_tmp.append(tech, a, b - a);
                    }
                    if (umi_span.second > umi_span.first) {
                        if (umi_span.second > int(tech.size())) ok_cb = false;
                        else {
                            umi_tmp.assign(tech, umi_span.first, umi_span.second - umi_span.first);
                            if (umi_span.second <= int(tech_q.size()))
                                umiq_tmp.assign(tech_q, umi_span.first, umi_span.second - umi_span.first);
                        }
                    }
                }
                if (ok_cb && cb_has_valid_bases(cb_tmp) && umi_is_valid(umi_tmp, umiq_tmp) && cdna.size() >= 20) {
                    uint64_t io = write_sam ? dst.append(id1.data(), id1.size()) : 0;
                    uint64_t co = dst.append(cb_tmp.data(), cb_tmp.size());
                    uint64_t uo = dst.append(umi_tmp.data(), umi_tmp.size());
                    uint64_t so = dst.append(cdna.data(), cdna.size());
                    dst.recs.push_back({io, co, uo, so, write_sam ? uint32_t(id1.size()) : 0U, uint32_t(cb_tmp.size()), uint32_t(umi_tmp.size()), uint32_t(cdna.size())});
                }
            }
        };

        MolAccumulator mol_acc, internal_acc, full_iso_acc;
        mol_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
        if (is_ss3) {
            internal_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
            if (compute_isoforms) full_iso_acc.single_gene_eq_id.assign(idx.gtf.genes.size(), UINT32_MAX);
        }
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) mol_acc.cb_counts_sh[sh].reserve(4096);

        struct BatchHit {
            uint32_t rec_idx;
            uint64_t cb_pk;
            uint64_t umi_pk;
            uint32_t g_off, g_len;
            uint32_t t_off, t_len;
            uint8_t status;
            float pep;
        };
        struct ThreadBatch {
            std::vector<BatchHit> hits;
            std::vector<uint32_t> g_buf, t_buf;
            std::vector<uint8_t> gm_buf, gw_buf;
            uint64_t umi_base_cnt[4]{};
            uint64_t umi_len_sum = 0, umi_n_obs = 0;
            size_t min_umi_len = SIZE_MAX, max_umi_len = 0;
        };
        std::vector<ThreadBatch> tls_b(nt);
        for (auto& a : tls_b) { a.hits.reserve(16384); a.g_buf.reserve(24576); a.gm_buf.reserve(24576); a.gw_buf.reserve(24576); a.t_buf.reserve(65536); }
        std::vector<PackedRec> stage_shards[MolAccumulator::N_SHARDS];
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) stage_shards[sh].reserve(BATCH / MolAccumulator::N_SHARDS + 1024);
        std::vector<std::string> tls_sam(nt);

        PilotCalibration cal{};
        double t0 = 0.0;
        uint64_t eff_spot_start = spot_start;
        uint64_t eff_spot_end = spot_end;

        auto process_batch = [&](PairBatch& batch) {
            if (batch.empty()) return;
            uint64_t bm = 0, bg = 0, bs = 0, bu = 0, ba = 0;
            const char* bdata = batch.data.data();
            const size_t nrec = batch.size();
            #pragma omp parallel num_threads(nt) reduction(+:bm,bg,bs,bu,ba)
            {
                int tid = omp_get_thread_num();
                auto& ar = tls_b[tid];
                ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                ar.umi_base_cnt[0] = ar.umi_base_cnt[1] = ar.umi_base_cnt[2] = ar.umi_base_cnt[3] = 0;
                ar.umi_len_sum = 0; ar.umi_n_obs = 0; ar.min_umi_len = SIZE_MAX; ar.max_umi_len = 0;
                auto& lsam = tls_sam[tid];
                std::string seq_tmp;
                seq_tmp.reserve(256);
                #pragma omp for schedule(dynamic, 32)
                for (size_t i = 0; i < nrec; ++i) {
                    const auto& rec = batch.recs[i];
                    seq_tmp.assign(bdata + rec.cdna_off, rec.cdna_len);
                    int8_t eff_st = (rec.read_strand == 99) ? cal.inferred_strand : rec.read_strand;
                    auto r = align_read_fast(seq_tmp, idx, cal.sm, eff_st);
                    apply_null_gate(seq_tmp, r, idx, cal, fnv1a_hash(seq_tmp));
                    if (!r.mapped) continue;
                    bm++;
                    if (write_sam) {
                        double diff_mm = (r.second_score > -1e8) ? std::max(0.0, r.score - r.second_score) : 60.0;
                        double p_mm = 1.0 / (1.0 + std::exp(0.693147 * diff_mm));
                        int mapq = std::clamp(int(-10.0 * std::log10(std::max(1e-6, std::max(r.pep, p_mm)))), 0, 60);
                        lsam.append(bdata + rec.id_off, rec.id_len);
                        lsam += "\t" + std::to_string(r.is_rc ? 16 : 0) + "\t" +
                                idx.genome.chroms[r.chrom_idx].name + "\t" + std::to_string(r.ref_start + 1) + "\t" +
                                std::to_string(mapq) + "\t" + format_cigar(r.cigar) + "\t*\t0\t0\t" +
                                (r.is_rc ? revcomp(seq_tmp) : seq_tmp) + "\t*\tCB:Z:";
                        lsam.append(bdata + rec.cb_off, rec.cb_len);
                        lsam += "\tUB:Z:";
                        lsam.append(bdata + rec.umi_off, rec.umi_len);
                        lsam.push_back('\n');
                    }
                    if (!r.gene_hits.empty()) {
                        bg++;
                        if (r.splice_status == 0) bs++;
                        else if (r.splice_status == 1) bu++;
                        else ba++;
                        uint64_t cb_pk = UINT64_MAX, umi_pk = UINT64_MAX;
                        pack_dna_inline_ptr(bdata + rec.cb_off, rec.cb_len, cb_pk);
                        const char* up = bdata + rec.umi_off;
                        const size_t ul = rec.umi_len;
                        pack_dna_inline_ptr(up, ul, umi_pk);
                        if (ul > 0) {
                            ar.umi_n_obs++;
                            ar.umi_len_sum += ul;
                            if (ul < ar.min_umi_len) ar.min_umi_len = ul;
                            if (ul > ar.max_umi_len) ar.max_umi_len = ul;
                            for (size_t ui = 0; ui < ul; ++ui) {
                                uint8_t b = base2bit(up[ui]);
                                if (b < 4) ar.umi_base_cnt[b]++;
                            }
                        }
                        uint32_t go = static_cast<uint32_t>(ar.g_buf.size()), gl = static_cast<uint32_t>(r.gene_hits.size());
                        ar.g_buf.insert(ar.g_buf.end(), r.gene_hits.begin(), r.gene_hits.end());
                        if (r.gene_splice_mask.size() == gl) ar.gm_buf.insert(ar.gm_buf.end(), r.gene_splice_mask.begin(), r.gene_splice_mask.end());
                        else ar.gm_buf.insert(ar.gm_buf.end(), gl, static_cast<uint8_t>(1u << std::min<uint8_t>(2, r.splice_status)));
                        if (r.gene_weight_q8.size() == gl) ar.gw_buf.insert(ar.gw_buf.end(), r.gene_weight_q8.begin(), r.gene_weight_q8.end());
                        else ar.gw_buf.insert(ar.gw_buf.end(), gl, uint8_t(255));
                        uint32_t to = 0, tl = 0;
                        if (compute_isoforms) {
                            to = static_cast<uint32_t>(ar.t_buf.size()); tl = static_cast<uint32_t>(r.tx_hits.size());
                            ar.t_buf.insert(ar.t_buf.end(), r.tx_hits.begin(), r.tx_hits.end());
                        }
                        ar.hits.push_back({static_cast<uint32_t>(i), cb_pk, umi_pk, go, gl, to, tl, r.splice_status, static_cast<float>(r.pep)});
                    }
                }
            }
            mapped_reads += bm; gene_assigned += bg; n_spliced += bs; n_unspliced += bu; n_ambig += ba;
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) stage_shards[sh].clear();
            if (__builtin_expect(is_ss3, 0)) {
                std::vector<uint32_t> tmp_g, tmp_t;
                std::vector<uint8_t> tmp_gm, tmp_gw;
                for (int t_i = 0; t_i < nt; ++t_i) {
                    auto& ar = tls_b[t_i];
                    for (const auto& bh : ar.hits) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        std::string cb_s(bdata + rec.cb_off, rec.cb_len);
                        std::string umi_s(bdata + rec.umi_off, rec.umi_len);
                        tmp_g.assign(ar.g_buf.begin() + bh.g_off, ar.g_buf.begin() + bh.g_off + bh.g_len);
                        tmp_gm.assign(ar.gm_buf.begin() + bh.g_off, ar.gm_buf.begin() + bh.g_off + bh.g_len);
                        tmp_gw.assign(ar.gw_buf.begin() + bh.g_off, ar.gw_buf.begin() + bh.g_off + bh.g_len);
                        if (compute_isoforms && bh.t_len > 0) tmp_t.assign(ar.t_buf.begin() + bh.t_off, ar.t_buf.begin() + bh.t_off + bh.t_len);
                        else tmp_t.clear();
                        if (rec.is_internal) {
                            internal_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                            if (compute_isoforms) full_iso_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                        } else {
                            mol_acc.add(cb_s, umi_s, tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                            if (compute_isoforms) full_iso_acc.add(cb_s, "", tmp_g, tmp_t, bh.status, bh.pep, &tmp_gm, &tmp_gw);
                        }
                    }
                    ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                    if (write_sam && !tls_sam[t_i].empty()) { sam_out << tls_sam[t_i]; tls_sam[t_i].clear(); }
                }
                batch.clear();
                return;
            }
            for (int t_i = 0; t_i < nt; ++t_i) {
                auto& ar = tls_b[t_i];
                for (int b = 0; b < 4; ++b) mol_acc.umi_base_cnt[b] += ar.umi_base_cnt[b];
                mol_acc.umi_len_sum += ar.umi_len_sum;
                mol_acc.umi_n_obs += ar.umi_n_obs;
                if (ar.min_umi_len < mol_acc.min_umi_len) mol_acc.min_umi_len = ar.min_umi_len;
                if (ar.max_umi_len > mol_acc.max_umi_len) mol_acc.max_umi_len = ar.max_umi_len;
                for (const auto& bh : ar.hits) {
                    uint64_t cb_pk = bh.cb_pk;
                    uint64_t umi_pk = bh.umi_pk;
                    if (__builtin_expect(cb_pk == UINT64_MAX, 0)) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        cb_pk = mol_acc.encode_cb(std::string(bdata + rec.cb_off, rec.cb_len));
                    }
                    if (__builtin_expect(umi_pk == UINT64_MAX, 0)) {
                        const auto& rec = batch.recs[bh.rec_idx];
                        umi_pk = mol_acc.encode_umi(std::string(bdata + rec.umi_off, rec.umi_len));
                    }
                    uint32_t gid = mol_acc.intern_gene_eq_raw(
                        ar.g_buf.data() + bh.g_off, bh.g_len, bh.status,
                        ar.gm_buf.data() + bh.g_off, ar.gw_buf.data() + bh.g_off);
                    uint32_t tid = (compute_isoforms && bh.t_len > 0)
                        ? mol_acc.intern_tx_eq_raw(ar.t_buf.data() + bh.t_off, bh.t_len) : UINT32_MAX;
                    uint32_t sh = mol_acc.shard_for(cb_pk);
                    stage_shards[sh].push_back({cb_pk, umi_pk, gid, tid, uint32_t(bh.status), bh.pep});
                }
                ar.hits.clear(); ar.g_buf.clear(); ar.gm_buf.clear(); ar.gw_buf.clear(); ar.t_buf.clear();
                if (write_sam && !tls_sam[t_i].empty()) { sam_out << tls_sam[t_i]; tls_sam[t_i].clear(); }
            }
            #pragma omp parallel for num_threads(std::min<int>(nt, MolAccumulator::N_SHARDS)) schedule(static)
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                const auto& stg = stage_shards[sh];
                if (stg.empty()) continue;
                auto& cm = mol_acc.cb_counts_sh[sh];
                for (const auto& pr : stg) cm[pr.cb_pk]++;
                auto& dst_sb = mol_acc.shard_bufs[sh];
                dst_sb.insert(dst_sb.end(), stg.begin(), stg.end());
            }
            mol_acc.total_recs += bg;
            if (!mol_acc.spilled && mol_acc.total_recs >= mol_acc.spill_threshold) mol_acc.trigger_spill();
            else if (mol_acc.spilled) {
                for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                    if (mol_acc.shard_bufs[sh].size() >= 8192) mol_acc.flush_shard_to_disk(sh);
                }
            }
            batch.clear();
        };

        if (is_sra) {
            const std::string& sra_path = r1_paths[0];
            SraLayout slay = inspect_sra_layout(sra_path);
            if (!slay.is_paired) {
                throw std::runtime_error("Input .sra archive has only 1 read segment (not paired): " + sra_path);
            }
            if (has_spot_range) {
                if (spot_start >= slay.num_spots) {
                    throw std::runtime_error(
                        "--spot-range START (" + std::to_string(spot_start) +
                        ") is >= total spots (" + std::to_string(slay.num_spots) + ") in " + sra_path
                    );
                }
                eff_spot_start = spot_start;
                eff_spot_end = std::min<uint64_t>(spot_end, slay.num_spots);
            } else {
                eff_spot_start = 0;
                eff_spot_end = (max_reads > 0) ? std::min<uint64_t>(max_reads, slay.num_spots) : slay.num_spots;
            }

            const uint64_t pilot_end = (!has_spot_range && max_reads > 0)
                ? std::min<uint64_t>(max_reads, slay.num_spots)
                : slay.num_spots;
            const int cdna_seg = is_ss3
                ? ((ss3_tag_stream == 0) ? slay.seg1_idx : slay.seg0_idx)
                : (is_smartseq ? slay.seg0_idx : ((cb_stream == 0) ? slay.seg1_idx : slay.seg0_idx));

            const int p_nt = std::min<int>(nt, static_cast<int>(std::max<uint64_t>(1, pilot_end / 10000ULL)));
            std::vector<MinHashPilot> tls_mhp;
            tls_mhp.reserve(static_cast<size_t>(p_nt));
            for (int i = 0; i < p_nt; ++i) tls_mhp.emplace_back(1000);
            std::string p_err;
            uint64_t pilot_spots_read = 0;
            #pragma omp parallel for num_threads(p_nt) schedule(static, 1) reduction(+:pilot_spots_read)
            for (int part = 0; part < p_nt; ++part) {
                uint64_t lo = (pilot_end * static_cast<uint64_t>(part)) / static_cast<uint64_t>(p_nt);
                uint64_t hi = (pilot_end * static_cast<uint64_t>(part + 1)) / static_cast<uint64_t>(p_nt);
                try {
                    SraCursor cur;
                    cur.open(sra_path, /*need_qual=*/false, /*need_meta=*/true, 16ULL * 1024ULL * 1024ULL);
                    std::string ps, pq, dummy1, dummy2;
                    auto& lm = tls_mhp[static_cast<size_t>(part)];
                    for (uint64_t idx_s = lo; idx_s < hi; ++idx_s) {
                        int64_t rid = slay.first_row + static_cast<int64_t>(idx_s);
                        if (cur.read_spot(rid, cdna_seg, -1, false, false, ps, pq, dummy1, dummy2)) {
                            pilot_spots_read++;
                            if (ps.size() >= 20) lm.consider(ps);
                        }
                    }
                } catch (const std::exception& e) {
                    #pragma omp critical(sra_perr)
                    { if (p_err.empty()) p_err = e.what(); }
                }
            }
            if (!p_err.empty()) throw std::runtime_error(p_err);
            if (pilot_spots_read != pilot_end) {
                throw std::runtime_error("Internal error: .sra pilot read count mismatch (" +
                                         std::to_string(pilot_spots_read) + " vs " + std::to_string(pilot_end) + ")");
            }
            MinHashPilot mhp(1000);
            for (auto& lm : tls_mhp) {
                for (const auto& s : lm.extract()) mhp.consider(s);
            }
            auto pilot = mhp.extract();
            cal = run_pilot_calibration(pilot, idx, static_cast<int8_t>(protocol_strand), nt);

            t0 = omp_get_wtime();
            const std::string cell_label = file_stem(sra_path);
            const int r_nt = std::min<int>(nt, static_cast<int>(std::max<uint64_t>(1, (eff_spot_end - eff_spot_start) / 4096ULL)));
            std::vector<SraCursor> cursors(static_cast<size_t>(r_nt));
            for (int i = 0; i < r_nt; ++i) {
                cursors[static_cast<size_t>(i)].open(sra_path, /*need_qual=*/need_tech_q, /*need_meta=*/true, 16ULL * 1024ULL * 1024ULL);
            }
            std::vector<PairBatch> t_batches(static_cast<size_t>(r_nt));
            for (auto& tb : t_batches) {
                tb.recs.reserve(BATCH / static_cast<size_t>(r_nt) + 1024);
                tb.data.reserve((BATCH / static_cast<size_t>(r_nt) + 1024) * 140);
            }

            PairBatch cur_batch;
            cur_batch.recs.reserve(BATCH);
            cur_batch.data.reserve(BATCH * 140);

            for (uint64_t chunk_lo = eff_spot_start; chunk_lo < eff_spot_end; chunk_lo += BATCH) {
                const uint64_t chunk_hi = std::min<uint64_t>(chunk_lo + BATCH, eff_spot_end);
                const uint64_t chunk_n = chunk_hi - chunk_lo;
                std::string r_err;
                uint64_t c_umi = 0, c_int = 0;

                uint64_t chunk_spots_read = 0;
                #pragma omp parallel for num_threads(r_nt) schedule(static, 1) reduction(+:c_umi,c_int,chunk_spots_read)
                for (int part = 0; part < r_nt; ++part) {
                    auto& dst = t_batches[static_cast<size_t>(part)];
                    dst.clear();
                    uint64_t lo = chunk_lo + (chunk_n * static_cast<uint64_t>(part)) / static_cast<uint64_t>(r_nt);
                    uint64_t hi = chunk_lo + (chunk_n * static_cast<uint64_t>(part + 1)) / static_cast<uint64_t>(r_nt);
                    std::string id1, s1, q1, s2, q2, cb_tmp, umi_tmp, umiq_tmp;
                    uint64_t lu = 0, li = 0, lread = 0;
                    try {
                        const auto& cur = cursors[static_cast<size_t>(part)];
                        for (uint64_t sp_i = lo; sp_i < hi; ++sp_i) {
                            int64_t rid = slay.first_row + static_cast<int64_t>(sp_i);
                            if (!cur.read_spot(rid, slay.seg0_idx, slay.seg1_idx, need_q1, need_q2, s1, q1, s2, q2)) {
                                throw std::runtime_error("libncbi-vdb: read failed at spot " + std::to_string(rid));
                            }
                            lread++;
                            if (write_sam) id1 = cell_label + "." + std::to_string(rid);
                            emit_pair_into(dst, cell_label, id1, s1, q1, id1, s2, q2, nullptr, cb_tmp, umi_tmp, umiq_tmp, lu, li);
                        }
                    } catch (const std::exception& e) {
                        #pragma omp critical(sra_rerr)
                        { if (r_err.empty()) r_err = e.what(); }
                    }
                    c_umi += lu;
                    c_int += li;
                    chunk_spots_read += lread;
                }
                if (!r_err.empty()) throw std::runtime_error(r_err);
                if (chunk_spots_read != chunk_n) {
                    throw std::runtime_error("Internal error: .sra batch read count mismatch (" +
                                             std::to_string(chunk_spots_read) + " vs " + std::to_string(chunk_n) + ")");
                }
                total_reads += chunk_spots_read;
                n_umi_reads += c_umi;
                n_internal_reads += c_int;

                cur_batch.clear();
                for (int t_i = 0; t_i < r_nt; ++t_i) {
                    const auto& tb = t_batches[static_cast<size_t>(t_i)];
                    if (tb.empty()) continue;
                    const uint64_t base_off = static_cast<uint64_t>(cur_batch.data.size());
                    cur_batch.data.insert(cur_batch.data.end(), tb.data.begin(), tb.data.end());
                    for (auto rec : tb.recs) {
                        if (rec.id_len > 0) rec.id_off += base_off;
                        if (rec.cb_len > 0) rec.cb_off += base_off;
                        if (rec.umi_len > 0) rec.umi_off += base_off;
                        if (rec.cdna_len > 0) rec.cdna_off += base_off;
                        cur_batch.recs.push_back(rec);
                    }
                }
                process_batch(cur_batch);
            }
        } else {
            PairBatch cur_batch, next_batch;
            cur_batch.recs.reserve(BATCH); cur_batch.data.reserve(BATCH * 140);
            next_batch.recs.reserve(BATCH); next_batch.data.reserve(BATCH * 140);

            size_t fi = 0;
            std::unique_ptr<GzFastqReader> f1, f2;
            std::string cur_cell_label;

            auto fill_next = [&](PairBatch& dst, MinHashPilot* mhp_ptr) {
                dst.clear();
                std::string id1, s1, q1, id2, s2, q2, cb_tmp, umi_tmp, umiq_tmp;
                while (dst.size() < BATCH && (max_reads == 0 || total_reads < max_reads)) {
                    while (!f1 && fi < r1_paths.size()) {
                        cur_cell_label = file_stem(r1_paths[fi]);
                        f1 = std::make_unique<GzFastqReader>(r1_paths[fi]);
                        f2 = std::make_unique<GzFastqReader>(r2_paths[fi]);
                        fi++;
                    }
                    if (!f1) break;
                    bool ok1 = f1->next_read_fast(write_sam, need_q1, id1, s1, q1);
                    bool ok2 = f2->next_read_fast(write_sam && (is_smartseq || is_ss3), need_q2, id2, s2, q2);
                    if (ok1 != ok2) {
                        throw std::runtime_error("Paired FASTQ record count mismatch (R1/R2 desync or truncated mate)");
                    }
                    if (!ok1) {
                        f1.reset(); f2.reset();
                        continue;
                    }
                    total_reads++;
                    emit_pair_into(dst, cur_cell_label, id1, s1, q1, id2, s2, q2, mhp_ptr, cb_tmp, umi_tmp, umiq_tmp, n_umi_reads, n_internal_reads);
                }
            };

            bool any_stream = false;
            for (const auto& p : r1_paths) if (is_non_seekable_path(p)) { any_stream = true; break; }
            if (!any_stream) {
                for (const auto& p : r2_paths) if (is_non_seekable_path(p)) { any_stream = true; break; }
            }
            MinHashPilot mhp(1000);
            if (any_stream) {
                fill_next(cur_batch, &mhp);
            } else {
                const auto& cdna_paths = is_ss3 ? ((ss3_tag_stream == 0) ? r2_paths : r1_paths) : (is_smartseq ? r1_paths : ((cb_stream == 0) ? r2_paths : r1_paths));
                uint64_t seen = 0;
                std::string pid, ps, pq;
                for (const auto& cp_path : cdna_paths) {
                    GzFastqReader fc(cp_path);
                    while (fc.next_read_fast(false, false, pid, ps, pq)) {
                        if (ps.size() >= 20) mhp.consider(ps);
                        if (max_reads > 0 && ++seen >= max_reads) break;
                    }
                    if (max_reads > 0 && seen >= max_reads) break;
                }
            }
            auto pilot = mhp.extract();
            cal = run_pilot_calibration(pilot, idx, static_cast<int8_t>(protocol_strand), nt);

            t0 = omp_get_wtime();
            if (!any_stream) fill_next(cur_batch, nullptr);

            struct ThreadJoiner {
                std::thread th;
                ~ThreadJoiner() { if (th.joinable()) th.join(); }
            };
            std::exception_ptr io_err = nullptr;
            while (!cur_batch.empty()) {
                {
                    ThreadJoiner reader_th{std::thread([&]() {
                        try { fill_next(next_batch, nullptr); } catch (...) { io_err = std::current_exception(); }
                    })};
                    process_batch(cur_batch);
                }
                if (io_err) std::rethrow_exception(io_err);
                cur_batch.swap(next_batch);
            }
        }

        mol_acc.merge_shard_cb_counts();
        double map_sec = omp_get_wtime() - t0;
        tls_b.clear(); tls_b.shrink_to_fit();

        if (do_emit_shard) {
            ShardHeaderMeta smeta;
            smeta.version = VERNIER_SHARD_VERSION;
            smeta.flags = 0;
            if (is_ss3) smeta.flags |= SHARD_FLAG_IS_SS3;
            if (compute_isoforms) smeta.flags |= SHARD_FLAG_COMPUTE_ISOFORMS;
            if (has_spot_range) smeta.flags |= SHARD_FLAG_HAS_SPOT_RANGE;
            smeta.index_sha256 = compute_index_sha256(idx);
            smeta.n_genes = static_cast<uint32_t>(idx.gtf.genes.size());
            smeta.n_txs = static_cast<uint32_t>(idx.gtf.transcripts.size());
            smeta.layout_json = (layout_json_cstr && layout_json_cstr[0]) ? std::string(layout_json_cstr) : std::string("{}");
            smeta.source_id = (source_id_cstr && source_id_cstr[0]) ? std::string(source_id_cstr) : file_stem(r1_paths[0]);
            smeta.spot_start = eff_spot_start;
            smeta.spot_end = eff_spot_end;
            smeta.total_reads = total_reads;
            smeta.mapped_reads = mapped_reads;
            smeta.gene_assigned = gene_assigned;
            smeta.n_spliced = n_spliced;
            smeta.n_unspliced = n_unspliced;
            smeta.n_ambig = n_ambig;
            smeta.n_umi_reads = n_umi_reads;
            smeta.n_internal_reads = n_internal_reads;
            smeta.inferred_strand = static_cast<int32_t>(cal.inferred_strand);

            write_vernier_shard(
                emit_shard_path, smeta, mol_acc,
                is_ss3 ? &internal_acc : nullptr,
                (is_ss3 && compute_isoforms) ? &full_iso_acc : nullptr
            );

            std::ostringstream os;
            os << "{\"emitted_shard\":true,\"shard_path\":\"" << json_escape(emit_shard_path) << "\""
               << ",\"index_sha256\":\"" << smeta.index_sha256 << "\""
               << ",\"spot_start\":" << smeta.spot_start << ",\"spot_end\":" << smeta.spot_end
               << ",\"total_reads\":" << total_reads << ",\"mapped_reads\":" << mapped_reads
               << ",\"gene_assigned\":" << gene_assigned << ",\"n_spliced\":" << n_spliced
               << ",\"n_unspliced\":" << n_unspliced << ",\"n_ambiguous\":" << n_ambig
               << ",\"inferred_strand\":" << int(cal.inferred_strand) << ",\"est_err_rate\":" << cal.est_err_rate
               << ",\"elapsed_sec\":" << map_sec << ",\"reads_per_sec\":" << (total_reads / std::max(1e-6, map_sec))
               << ",\"n_umi_reads\":" << n_umi_reads << ",\"n_internal_reads\":" << n_internal_reads << "}";
            vh->last_json = os.str();
            return vh->last_json.c_str();
        }

        double intern_sec = 0.0;
        if (is_ss3) {
            QuantResult qr_u = run_native_quantification(mol_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), true, nullptr, true, nt, false);
            QuantResult qr_i = run_native_quantification(internal_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, false);
            QuantResult qr_f;
            if (compute_isoforms) qr_f = run_native_quantification(full_iso_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, true);
            merge_ss3_quant_results(qr_u, qr_i, compute_isoforms ? &qr_f : nullptr, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()));
            vh->last_qr = std::move(qr_u);
        } else {
            vh->last_qr = run_native_quantification(
                mol_acc,
                static_cast<uint32_t>(idx.gtf.genes.size()),
                static_cast<uint32_t>(idx.gtf.transcripts.size()),
                true, wl.empty() ? nullptr : &wl, true, nt, compute_isoforms != 0
            );
        }
        vh->last_obs_blob.clear();
        for (const auto& s : vh->last_qr.obs_names) { vh->last_obs_blob += s; vh->last_obs_blob.push_back('\n'); }

        std::ostringstream os;
        os << "{\"total_reads\":" << total_reads << ",\"mapped_reads\":" << mapped_reads
           << ",\"gene_assigned\":" << gene_assigned << ",\"n_spliced\":" << n_spliced
           << ",\"n_unspliced\":" << n_unspliced << ",\"n_ambiguous\":" << n_ambig
           << ",\"inferred_strand\":" << int(cal.inferred_strand) << ",\"est_err_rate\":" << cal.est_err_rate
           << ",\"elapsed_sec\":" << map_sec << ",\"quant_sec\":" << (vh->last_qr.quant_sec + intern_sec)
           << ",\"reads_per_sec\":" << (total_reads / std::max(1e-6, map_sec))
           << ",\"umi_m_eff\":" << vh->last_qr.umi_m_eff << ",\"n_oversaturated_entries\":" << vh->last_qr.n_oversaturated_entries
           << ",\"used_disk_spill\":" << (vh->last_qr.used_disk_spill ? "true" : "false")
           << ",\"n_umi_reads\":" << n_umi_reads << ",\"n_internal_reads\":" << n_internal_reads << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

const char* vernier_merge_shards(
    void* h,
    const char* shard_list_semi,
    const char* whitelist_path,
    int n_threads,
    int compute_isoforms
) {
    auto* vh = static_cast<VernierHandle*>(h);
    try {
        const auto& idx = vh->idx;
        if (idx.genome.total_len == 0 || idx.bucket_start.size() < 2) {
            throw std::runtime_error("VERNIER index is not loaded or built");
        }
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
        if (nt < 1) nt = 1;

        auto shard_paths = split_str(shard_list_semi ? shard_list_semi : "", ';');
        if (shard_paths.empty()) throw std::runtime_error("vernier merge requires at least one shard file");

        std::unordered_set<std::string> wl;
        load_whitelist_file(whitelist_path, wl);

        double t0 = omp_get_wtime();
        MolAccumulator mol_acc, internal_acc, full_iso_acc;
        const std::string expected_sha = compute_index_sha256(idx);
        ShardHeaderMeta combined = read_and_merge_vernier_shards(
            shard_paths, expected_sha,
            static_cast<uint32_t>(idx.gtf.genes.size()),
            static_cast<uint32_t>(idx.gtf.transcripts.size()),
            mol_acc, internal_acc, full_iso_acc
        );
        double merge_io_sec = omp_get_wtime() - t0;

        const bool is_ss3 = (combined.flags & SHARD_FLAG_IS_SS3) != 0;
        const bool want_iso = (compute_isoforms != 0) && ((combined.flags & SHARD_FLAG_COMPUTE_ISOFORMS) != 0);
        if (compute_isoforms != 0 && ((combined.flags & SHARD_FLAG_COMPUTE_ISOFORMS) == 0)) {
            throw std::runtime_error("Requested --isoforms during vernier merge, but input shards were mapped without isoform transcript equivalence classes");
        }

        if (is_ss3) {
            QuantResult qr_u = run_native_quantification(mol_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), true, nullptr, true, nt, false);
            QuantResult qr_i = run_native_quantification(internal_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, false);
            QuantResult qr_f;
            if (want_iso) qr_f = run_native_quantification(full_iso_acc, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()), false, nullptr, false, nt, true);
            merge_ss3_quant_results(qr_u, qr_i, want_iso ? &qr_f : nullptr, static_cast<uint32_t>(idx.gtf.genes.size()), static_cast<uint32_t>(idx.gtf.transcripts.size()));
            vh->last_qr = std::move(qr_u);
        } else {
            vh->last_qr = run_native_quantification(
                mol_acc,
                static_cast<uint32_t>(idx.gtf.genes.size()),
                static_cast<uint32_t>(idx.gtf.transcripts.size()),
                true, wl.empty() ? nullptr : &wl, true, nt, want_iso
            );
        }
        vh->last_obs_blob.clear();
        for (const auto& s : vh->last_qr.obs_names) { vh->last_obs_blob += s; vh->last_obs_blob.push_back('\n'); }

        std::ostringstream os;
        os << "{\"n_shards\":" << shard_paths.size()
           << ",\"index_sha256\":\"" << combined.index_sha256 << "\""
           << ",\"layout_json\":\"" << json_escape(combined.layout_json.empty() ? std::string("{}") : combined.layout_json) << "\""
           << ",\"total_reads\":" << combined.total_reads << ",\"mapped_reads\":" << combined.mapped_reads
           << ",\"gene_assigned\":" << combined.gene_assigned << ",\"n_spliced\":" << combined.n_spliced
           << ",\"n_unspliced\":" << combined.n_unspliced << ",\"n_ambiguous\":" << combined.n_ambig
           << ",\"inferred_strand\":" << combined.inferred_strand
           << ",\"merge_io_sec\":" << merge_io_sec << ",\"quant_sec\":" << vh->last_qr.quant_sec
           << ",\"umi_m_eff\":" << vh->last_qr.umi_m_eff << ",\"n_oversaturated_entries\":" << vh->last_qr.n_oversaturated_entries
           << ",\"used_disk_spill\":" << (vh->last_qr.used_disk_spill ? "true" : "false")
           << ",\"n_umi_reads\":" << combined.n_umi_reads << ",\"n_internal_reads\":" << combined.n_internal_reads << "}";
        vh->last_json = os.str();
        return vh->last_json.c_str();
    } catch (const std::exception& e) { return set_err(vh, e.what()); }
}

} // extern "C"
