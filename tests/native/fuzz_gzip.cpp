// The parallel gzip reader against zlib, on good and damaged files: same bytes, or an error from both.
// usage: fuzz_gzip <seed> <number of files> | fuzz_gzip file <path> [threads] [piece bytes]
#include "vernier_gz.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace vernier;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// Reference: the reader's own zlib loop. Appends text to out (or hashes when out == nullptr); returns the error text.
static std::string ref_read(const std::string& path, std::string* out, uint64_t& total, uint32_t& crc) {
    FILE* fp = fopen(path.c_str(), "rb"); std::vector<unsigned char> in(1 << 19); std::vector<char> buf(1 << 21); z_stream zs{}; inflateInit2(&zs, 16 + MAX_WBITS);
    std::string err; total = 0; crc = 0; bool end = false;
    auto fill = [&]() -> size_t {
        if (end) return 0;
        zs.next_out = (Bytef*)buf.data(); zs.avail_out = (uInt)buf.size();
        while (zs.avail_out == (uInt)buf.size()) {
            if (zs.avail_in == 0) { size_t nr = fread(in.data(), 1, in.size(), fp); if (nr == 0) throw std::runtime_error("Truncated gzip FASTQ stream (unexpected EOF before gzip trailer)"); zs.next_in = in.data(); zs.avail_in = (uInt)nr; }
            int ret = inflate(&zs, Z_NO_FLUSH);
            if (ret == Z_STREAM_END) {
                if (zs.avail_in > 0) inflateReset(&zs);
                else { size_t nr = fread(in.data(), 1, in.size(), fp); if (nr == 0) { end = true; break; } zs.next_in = in.data(); zs.avail_in = (uInt)nr; inflateReset(&zs); }
            } else if (ret != Z_OK) throw std::runtime_error("Corrupt or truncated gzip FASTQ stream (zlib inflate error)");
        }
        return buf.size() - zs.avail_out;
    };
    try { for (;;) { size_t n = fill(); if (!n) break; total += n; crc = (uint32_t)crc32(crc, (Bytef*)buf.data(), (uInt)n); if (out) out->append(buf.data(), n); } } catch (const std::exception& e) { err = e.what(); }
    inflateEnd(&zs); fclose(fp); return err;
}
static std::string par_read(const std::string& path, int w, size_t piece, std::string* out, uint64_t& total, uint32_t& crc) {
    total = 0; crc = 0;
    static uint64_t call_n = 0;
    const size_t cap = ((++call_n % 3ULL) == 0ULL) ? 8192ULL : (size_t(1) << 25);
    try { ParallelGzip g(path, w, piece, cap); for (;;) { auto t = g.next(); if (!t.n) break; total += t.n; if (out) out->append(t.p, t.n); else crc = (uint32_t)crc32(crc, (const Bytef*)t.p, (uInt)t.n); } } catch (const std::exception& e) { return e.what(); }
    return "";
}
static std::mt19937_64 rng;
static uint32_t R(uint32_t n) { return uint32_t(rng() % n); }
static std::string fastq(size_t n) {
    std::string s; s.reserve(n + 400); uint64_t id = R(1u << 30);
    while (s.size() < n) { s += "@A00984:207:HGWCKDSXX:" + std::to_string(1 + R(4)) + ":" + std::to_string(1101 + R(600)) + ":" + std::to_string(R(30000)) + ":" + std::to_string(id += R(50)) + " 2:N:0:GATTACA\n"; size_t L = 60 + R(60); std::string q; for (size_t i = 0; i < L; ++i) { s += "ACGTN"[R(200) ? R(4) : 4]; q += (R(12) ? 'F' : ":,#"[R(3)]); } s += "\n+\n" + q + "\n"; }
    s.resize(n); return s;
}
static std::string text(size_t n) {
    const uint32_t t = R(6);
    if (t < 3) return fastq(n);
    std::string s(n, 0);
    if (t == 3) for (auto& c : s) c = char(R(256));
    else if (t == 4) { for (auto& c : s) c = "ab"[R(2)]; }
    else { size_t i = 0; while (i < n) { char c = char(32 + R(90)); size_t k = 1 + R(3000); while (k-- && i < n) s[i++] = c; } }
    return s;
}
static std::string deflate_member(const std::string& s, int level, int strategy, int mem, bool name, int flush_every) {
    z_stream z{}; deflateInit2(&z, level, Z_DEFLATED, 16 + (R(3) ? 15 : 9 + int(R(7))), mem, strategy);
    gz_header h{}; char nm[] = "sample_R2.fastq"; char cm[] = "a comment"; Bytef ex[] = {1, 2, 3, 4, 5};
    if (name) { h.name = (Bytef*)nm; if (R(2)) h.comment = (Bytef*)cm; if (R(2)) { h.extra = ex; h.extra_len = 5; } h.hcrc = int(R(2)); deflateSetHeader(&z, &h); }
    std::string o; std::vector<char> b(1 << 16); size_t at = 0;
    do {
        size_t k = flush_every ? std::min<size_t>(size_t(1 + R(uint32_t(flush_every))), s.size() - at) : s.size() - at;
        z.next_in = (Bytef*)(s.data() + at); z.avail_in = (uInt)k; at += k;
        static const int fl[4] = {Z_NO_FLUSH, Z_SYNC_FLUSH, Z_FULL_FLUSH, Z_PARTIAL_FLUSH};
        const int f = at == s.size() ? Z_FINISH : fl[R(4)];
        do { z.next_out = (Bytef*)b.data(); z.avail_out = (uInt)b.size(); deflate(&z, f); o.append(b.data(), b.size() - z.avail_out); } while (z.avail_out == 0);
    } while (at < s.size());
    deflateEnd(&z); return o;
}
static std::string bgzf(const std::string& s) {
    std::string o; size_t at = 0;
    for (;;) { size_t k = std::min<size_t>(1 + R(65000), s.size() - at); std::string part = s.substr(at, k); at += k; z_stream z{}; deflateInit2(&z, 1 + int(R(9)), Z_DEFLATED, -15, 8, 0); std::vector<char> b(1 << 17); z.next_in = (Bytef*)part.data(); z.avail_in = (uInt)k; z.next_out = (Bytef*)b.data(); z.avail_out = (uInt)b.size(); deflate(&z, Z_FINISH); size_t c = b.size() - z.avail_out; deflateEnd(&z);
        unsigned char h[18] = {0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, 'B', 'C', 2, 0, 0, 0}; size_t bs = c + 25; h[16] = bs & 255; h[17] = (bs >> 8) & 255; o.append((char*)h, 18); o.append(b.data(), c); uint32_t v[2] = {(uint32_t)crc32(0, (Bytef*)part.data(), (uInt)k), (uint32_t)k}; o.append((char*)v, 8); if (k == 0) break; }
    return o;
}
int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "file") {
        const int w = argc > 3 ? atoi(argv[3]) : 16; const size_t piece = argc > 4 ? strtoull(argv[4], 0, 10) : (1u << 19);
        uint64_t n0 = 0, n1 = 0; uint32_t c0 = 0, c1 = 0;
        double t0 = now(); std::string e0 = ref_read(argv[2], nullptr, n0, c0); double t1 = now(); std::string e1 = par_read(argv[2], w, piece, nullptr, n1, c1); double t2 = now();
        printf("%s %s: zlib %.2f s, parallel(%d) %.2f s, %.1f MB text, %s %s\n", (n0 == n1 && c0 == c1 && e0 == e1) ? "SAME" : "DIFFERENT", argv[2], t1 - t0, w, t2 - t1, n0 / 1e6, e0.c_str(), e1.c_str());
        return 0;
    }
    const uint64_t seed = argc > 1 ? strtoull(argv[1], 0, 10) : 1; const int N = argc > 2 ? atoi(argv[2]) : 200; rng.seed(seed);
    const std::string fn = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/gz_" + std::to_string(seed) + ".gz";
    int bad = 0, nerr = 0, nok = 0;
    for (int it = 0; it < N && bad < 5; ++it) {
        std::string gz, what; const int kind = int(R(4)), nm = kind == 0 ? 1 : int(1 + R(6));
        if (kind == 3) { gz = bgzf(text(R(3000000))); what = "bgzf"; }
        else for (int k = 0; k < nm; ++k) { const int st[5] = {Z_DEFAULT_STRATEGY, Z_FILTERED, Z_HUFFMAN_ONLY, Z_RLE, Z_FIXED}; gz += deflate_member(text(R(kind == 0 ? 4000000 : 700000)), int(R(10)), st[R(3) ? 0 : R(5)], 1 + int(R(9)), R(2), R(4) ? 0 : 1 + int(R(200000))); what = "members"; }
        const int harm = int(R(8));
        if (harm == 1) { gz.resize(R(uint32_t(gz.size())) + 1); what += " cut"; }
        else if (harm == 2) { for (int z = 0; z < 1 + int(R(3)); ++z) gz[R(uint32_t(gz.size()))] ^= char(1 << R(8)); what += " flipped"; }
        else if (harm == 3) { gz.append(1 + R(40), R(2) ? '\0' : 'x'); what += " trailing"; }
        else if (harm == 4 && gz.size() > 20) { gz[gz.size() - 1 - R(8)] ^= 1; what += " trailer"; }
        if (gz.size() < 2 || (unsigned char)gz[0] != 0x1f || (unsigned char)gz[1] != 0x8b) continue;
        { FILE* f = fopen(fn.c_str(), "wb"); fwrite(gz.data(), 1, gz.size(), f); fclose(f); }
        std::string a, b; uint64_t n0, n1; uint32_t c0, c1;
        const std::string e0 = ref_read(fn, &a, n0, c0);
        const size_t piece = size_t(1) << (10 + R(10)); const int w = int(R(7));
        const std::string e1 = par_read(fn, w, piece, &b, n1, c1);
        const bool ok = e0.empty() ? (e1.empty() && a == b) : (!e1.empty() && a.compare(0, std::min(a.size(), b.size()), b, 0, std::min(a.size(), b.size())) == 0);
        if (e0.empty()) nok++; else nerr++;
        if (!ok) { ++bad; size_t d = 0; while (d < a.size() && d < b.size() && a[d] == b[d]) ++d; printf("MISMATCH it=%d %s gz=%zu text=%zu/%zu first diff %zu workers=%d piece=%zu ref='%s' new='%s'\n", it, what.c_str(), gz.size(), a.size(), b.size(), d, w, piece, e0.c_str(), e1.c_str()); }
        else if (!e0.empty() && a.size() > b.size() + 400) { static int shown = 0; if (shown++ < 5) printf("note: after damage (%s) zlib gave %zu bytes, new %zu\n", what.c_str(), a.size(), b.size()); }
    }
    printf("seed %llu: %d good files, %d damaged files, mismatches %d\n", (unsigned long long)seed, nok, nerr, bad); remove(fn.c_str());
    return bad != 0;
}
