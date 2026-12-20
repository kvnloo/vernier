#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sys/stat.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace vernier {

// Detect local .sra files strictly on regular files (never blocking on FIFOs/pipes/dirs):
// matches .sra suffix (for regular files or missing paths so callers get crisp .sra errors) OR 8-byte "NCBI.sra" magic.
static inline bool is_sra_file_path(const std::string& path) {
    if (path.empty() || path == "-") return false;
    struct stat st{};
    const bool exists = (::stat(path.c_str(), &st) == 0);
    if (exists && !S_ISREG(st.st_mode)) return false;
    if (path.size() >= 4) {
        std::string ext = path.substr(path.size() - 4);
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".sra") return true;
    }
    if (!exists) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char hdr[8] = {0};
    f.read(hdr, 8);
    return f.gcount() == 8 && std::memcmp(hdr, "NCBI.sra", 8) == 0;
}

// Runtime dlopen() wrapper for libncbi-vdb (NCBI Public Domain).
struct VdbLib {
    using rc_t = uint32_t;
    using FnMakeRead = rc_t (*)(const void**, const void*);
    using FnRelease = rc_t (*)(const void*);
    using FnOpenDB = rc_t (*)(const void*, const void**, const void*, const char*, ...);
    using FnOpenTblMgr = rc_t (*)(const void*, const void**, const void*, const char*, ...);
    using FnOpenTblDB = rc_t (*)(const void*, const void**, const char*, ...);
    using FnCreateCurs = rc_t (*)(const void*, const void**);
    using FnCreateCachedCurs = rc_t (*)(const void*, const void**, size_t);
    using FnAddCol = rc_t (*)(const void*, uint32_t*, const char*, ...);
    using FnOpenCurs = rc_t (*)(const void*);
    using FnIdRange = rc_t (*)(const void*, uint32_t, int64_t*, uint64_t*);
    using FnCellDirect = rc_t (*)(const void*, int64_t, uint32_t, uint32_t*, const void**, uint32_t*, uint32_t*);

    void* handle = nullptr;
    std::string loaded_path;
    FnMakeRead VDBManagerMakeRead = nullptr;
    FnRelease VDBManagerRelease = nullptr;
    FnOpenDB VDBManagerOpenDBRead = nullptr;
    FnOpenTblMgr VDBManagerOpenTableRead = nullptr;
    FnRelease VDatabaseRelease = nullptr;
    FnOpenTblDB VDatabaseOpenTableRead = nullptr;
    FnRelease VTableRelease = nullptr;
    FnCreateCurs VTableCreateCursorRead = nullptr;
    FnCreateCachedCurs VTableCreateCachedCursorRead = nullptr;
    FnRelease VCursorRelease = nullptr;
    FnAddCol VCursorAddColumn = nullptr;
    FnOpenCurs VCursorOpen = nullptr;
    FnIdRange VCursorIdRange = nullptr;
    FnCellDirect VCursorCellDataDirect = nullptr;

    static std::mutex& open_mutex() {
        static std::mutex m;
        return m;
    }

    static std::string dirname_of(const std::string& p) {
        size_t pos = p.find_last_of("/\\");
        return (pos == std::string::npos) ? std::string() : p.substr(0, pos);
    }

    static const VdbLib& load() {
        static std::mutex init_mu;
        static VdbLib inst;

        std::lock_guard<std::mutex> lk(init_mu);
        // Re-check VERNIER_VDB_LIB if previously failed or env changed before first success
        if (inst.handle != nullptr) return inst;

        std::vector<std::string> candidates;
        if (const char* env_lib = std::getenv("VERNIER_VDB_LIB")) {
            if (env_lib[0]) candidates.emplace_back(env_lib);
        }
        // Check directory containing libvernier.so (for bundled shared libs)
        Dl_info dli;
        if (dladdr(reinterpret_cast<const void*>(&VdbLib::load), &dli) != 0 && dli.dli_fname) {
            std::string dir = dirname_of(dli.dli_fname);
            if (!dir.empty()) {
#ifdef __APPLE__
                candidates.push_back(dir + "/libncbi-vdb.3.dylib");
                candidates.push_back(dir + "/libncbi-vdb.dylib");
#else
                candidates.push_back(dir + "/libncbi-vdb.so.3");
                candidates.push_back(dir + "/libncbi-vdb.so");
#endif
            }
        }
        if (const char* cp = std::getenv("CONDA_PREFIX")) {
            if (cp[0]) {
                std::string cdir(cp);
#ifdef __APPLE__
                candidates.push_back(cdir + "/lib/libncbi-vdb.3.dylib");
                candidates.push_back(cdir + "/lib/libncbi-vdb.dylib");
#else
                candidates.push_back(cdir + "/lib/libncbi-vdb.so.3");
                candidates.push_back(cdir + "/lib/libncbi-vdb.so");
#endif
            }
        }
#ifdef __APPLE__
        candidates.push_back("libncbi-vdb.3.dylib");
        candidates.push_back("libncbi-vdb.dylib");
#else
        candidates.push_back("libncbi-vdb.so.3");
        candidates.push_back("libncbi-vdb.so");
#endif

        // If VERNIER_VDB_LIB is explicitly set to a path (including "NONE"/missing for testing),
        // fail cleanly if that explicit path cannot be loaded instead of silently falling back.
        const char* env_explicit = std::getenv("VERNIER_VDB_LIB");
        if (env_explicit && env_explicit[0]) {
            candidates.clear();
            candidates.emplace_back(env_explicit);
        }

        void* h = nullptr;
        std::string last_dlerr;
        std::string used_name;
        for (const auto& cand : candidates) {
            dlerror();
            h = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h) { used_name = cand; break; }
            const char* e = dlerror();
            if (e) last_dlerr = e;
        }
        if (!h) {
            std::string init_err =
                "Direct .sra reading requires optional NCBI libncbi-vdb (Public Domain), which could not be loaded (" +
                (last_dlerr.empty() ? std::string("library not found") : last_dlerr) +
                "). Install ncbi-vdb (e.g. `conda install -c bioconda ncbi-vdb` or `apt install libncbi-vdb-dev`) "
                "or set VERNIER_VDB_LIB=/path/to/libncbi-vdb.so.3 (or unpack to FASTQ with fasterq-dump).";
            throw std::runtime_error(init_err);
        }

        auto load_sym = [&](const char* name) -> void* {
            dlerror();
            void* s = dlsym(h, name);
            if (!s) {
                dlclose(h);
                throw std::runtime_error(
                    std::string("Loaded libncbi-vdb (") + used_name + ") is missing required symbol: " + name
                );
            }
            return s;
        };

        inst.VDBManagerMakeRead = reinterpret_cast<FnMakeRead>(load_sym("VDBManagerMakeRead"));
        inst.VDBManagerRelease = reinterpret_cast<FnRelease>(load_sym("VDBManagerRelease"));
        inst.VDBManagerOpenDBRead = reinterpret_cast<FnOpenDB>(load_sym("VDBManagerOpenDBRead"));
        inst.VDBManagerOpenTableRead = reinterpret_cast<FnOpenTblMgr>(load_sym("VDBManagerOpenTableRead"));
        inst.VDatabaseRelease = reinterpret_cast<FnRelease>(load_sym("VDatabaseRelease"));
        inst.VDatabaseOpenTableRead = reinterpret_cast<FnOpenTblDB>(load_sym("VDatabaseOpenTableRead"));
        inst.VTableRelease = reinterpret_cast<FnRelease>(load_sym("VTableRelease"));
        inst.VTableCreateCursorRead = reinterpret_cast<FnCreateCurs>(load_sym("VTableCreateCursorRead"));
        // Optional cached cursor (present in all VDB 2.x/3.x)
        inst.VTableCreateCachedCursorRead = reinterpret_cast<FnCreateCachedCurs>(dlsym(h, "VTableCreateCachedCursorRead"));
        inst.VCursorRelease = reinterpret_cast<FnRelease>(load_sym("VCursorRelease"));
        inst.VCursorAddColumn = reinterpret_cast<FnAddCol>(load_sym("VCursorAddColumn"));
        inst.VCursorOpen = reinterpret_cast<FnOpenCurs>(load_sym("VCursorOpen"));
        inst.VCursorIdRange = reinterpret_cast<FnIdRange>(load_sym("VCursorIdRange"));
        inst.VCursorCellDataDirect = reinterpret_cast<FnCellDirect>(load_sym("VCursorCellDataDirect"));
        inst.handle = h;
        inst.loaded_path = used_name;
        return inst;
    }
};

struct SraSegmentInfo {
    uint32_t seg_idx = 0;
    uint32_t median_len = 0;
    uint8_t read_type = 0; // bit 0: 0=TECHNICAL, 1=BIOLOGICAL
};

struct SraLayout {
    int64_t first_row = 1;
    uint64_t num_spots = 0;
    bool is_paired = false;
    int seg0_idx = 0;
    int seg1_idx = -1;
    bool has_quality = false;
    bool has_read_start = false;
    bool has_read_len = false;
    bool has_read_type = false;
    std::vector<SraSegmentInfo> segments;
};

// Thread-local RAII VDB cursor. Open/close is serialized via VdbLib::open_mutex();
// row reads via VCursorCellDataDirect are lock-free across independent per-thread cursors.
struct SraCursor {
    const VdbLib* vdb = nullptr;
    const void* mgr = nullptr;
    const void* db = nullptr;
    const void* tbl = nullptr;
    const void* curs = nullptr;

    uint32_t col_read = 0;
    uint32_t col_rstart = 0;
    uint32_t col_rlen = 0;
    uint32_t col_rtype = 0;
    uint32_t col_qual = 0;

    bool has_rstart = false;
    bool has_rlen = false;
    bool has_rtype = false;
    bool has_qual = false;
    int64_t first_row = 1;
    uint64_t num_spots = 0;

    SraCursor() = default;
    SraCursor(const SraCursor&) = delete;
    SraCursor& operator=(const SraCursor&) = delete;

    void close() noexcept {
        if (vdb) {
            std::lock_guard<std::mutex> lk(VdbLib::open_mutex());
            close_unlocked();
        } else {
            reset_meta();
        }
    }

    ~SraCursor() { close(); }

    void open(const std::string& path, bool need_qual, bool need_meta, size_t cache_bytes = 16ULL * 1024ULL * 1024ULL) {
        close();
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            throw std::runtime_error("Cannot open .sra file (does not exist or unreadable): " + path);
        }
        if (!S_ISREG(st.st_mode)) {
            throw std::runtime_error("Cannot open .sra path (not a regular file): " + path);
        }
        const VdbLib& lib = VdbLib::load();
        std::lock_guard<std::mutex> lk(VdbLib::open_mutex());
        vdb = &lib;
        if (lib.VDBManagerMakeRead(&mgr, nullptr) != 0 || !mgr) {
            vdb = nullptr;
            throw std::runtime_error("libncbi-vdb: VDBManagerMakeRead failed");
        }
        VdbLib::rc_t rc_db = lib.VDBManagerOpenDBRead(mgr, &db, nullptr, "%s", path.c_str());
        if (rc_db == 0 && db) {
            if (lib.VDatabaseOpenTableRead(db, &tbl, "SEQUENCE") != 0 || !tbl) {
                if (db) { lib.VDatabaseRelease(db); db = nullptr; }
                if (mgr) { lib.VDBManagerRelease(mgr); mgr = nullptr; }
                vdb = nullptr;
                throw std::runtime_error("libncbi-vdb: cannot open SEQUENCE table in .sra archive: " + path);
            }
        } else {
            db = nullptr;
            if (lib.VDBManagerOpenTableRead(mgr, &tbl, nullptr, "%s", path.c_str()) != 0 || !tbl) {
                if (mgr) { lib.VDBManagerRelease(mgr); mgr = nullptr; }
                vdb = nullptr;
                throw std::runtime_error("libncbi-vdb: cannot open .sra archive (corrupt or not an SRA file): " + path);
            }
        }

        VdbLib::rc_t rc_c = lib.VTableCreateCachedCursorRead
            ? lib.VTableCreateCachedCursorRead(tbl, &curs, cache_bytes)
            : lib.VTableCreateCursorRead(tbl, &curs);
        if (rc_c != 0 || !curs) {
            if (tbl) { lib.VTableRelease(tbl); tbl = nullptr; }
            if (db)  { lib.VDatabaseRelease(db); db = nullptr; }
            if (mgr) { lib.VDBManagerRelease(mgr); mgr = nullptr; }
            vdb = nullptr;
            throw std::runtime_error("libncbi-vdb: VTableCreateCursorRead failed for: " + path);
        }

        if (lib.VCursorAddColumn(curs, &col_read, "(INSDC:dna:text)READ") != 0) {
            if (lib.VCursorAddColumn(curs, &col_read, "READ") != 0) {
                close_unlocked();
                throw std::runtime_error("libncbi-vdb: SEQUENCE table missing READ column in: " + path);
            }
        }
        if (need_meta) {
            if (lib.VCursorAddColumn(curs, &col_rstart, "READ_START") == 0) has_rstart = true;
            if (lib.VCursorAddColumn(curs, &col_rlen, "READ_LEN") == 0) has_rlen = true;
            if (lib.VCursorAddColumn(curs, &col_rtype, "READ_TYPE") == 0) has_rtype = true;
        }
        if (need_qual) {
            if (lib.VCursorAddColumn(curs, &col_qual, "(INSDC:quality:text:phred_33)QUALITY") == 0) {
                has_qual = true;
            }
        }
        if (lib.VCursorOpen(curs) != 0) {
            close_unlocked();
            throw std::runtime_error("libncbi-vdb: VCursorOpen failed for: " + path);
        }
        int64_t fr = 1;
        uint64_t cnt = 0;
        if (lib.VCursorIdRange(curs, col_read, &fr, &cnt) != 0) {
            close_unlocked();
            throw std::runtime_error("libncbi-vdb: VCursorIdRange failed for: " + path);
        }
        first_row = fr;
        num_spots = cnt;
    }

    // Extract selected segment(s) from 1-based VDB row `row_id` into s0/q0 (and s1/q1 if seg1 >= 0).
    // Uppercases bases identically to GzFastqReader; handles both standard .sra and SRA-lite gracefully.
    bool read_spot(
        int64_t row_id,
        int seg0,
        int seg1,
        bool want_q0,
        bool want_q1,
        std::string& s0,
        std::string& q0,
        std::string& s1,
        std::string& q1
    ) const {
        uint32_t eb = 0, boff = 0, read_len_tot = 0;
        const void* read_base = nullptr;
        if (vdb->VCursorCellDataDirect(curs, row_id, col_read, &eb, &read_base, &boff, &read_len_tot) != 0) {
            return false;
        }
        if (!read_base || (boff & 7u) != 0 || eb != 8u) return false;
        const char* rptr = reinterpret_cast<const char*>(static_cast<const uint8_t*>(read_base) + (boff >> 3));

        const char* qptr = nullptr;
        uint32_t qual_len_tot = 0;
        if (has_qual && (want_q0 || want_q1)) {
            const void* qb = nullptr;
            uint32_t qeb = 0, qboff = 0;
            if (vdb->VCursorCellDataDirect(curs, row_id, col_qual, &qeb, &qb, &qboff, &qual_len_tot) == 0 &&
                qb && (qboff & 7u) == 0 && qeb == 8u) {
                qptr = reinterpret_cast<const char*>(static_cast<const uint8_t*>(qb) + (qboff >> 3));
            }
        }

        auto assign_upper = [](std::string& dst, const char* src, size_t n) {
            dst.resize(n);
            for (size_t i = 0; i < n; ++i) {
                unsigned char uc = static_cast<unsigned char>(src[i]);
                if (uc >= 'a' && uc <= 'z') uc = static_cast<unsigned char>(uc - ('a' - 'A'));
                dst[i] = static_cast<char>(uc);
            }
        };

        if (!has_rstart || !has_rlen) {
            assign_upper(s0, rptr, read_len_tot);
            if (want_q0 && qptr && qual_len_tot >= read_len_tot) q0.assign(qptr, read_len_tot);
            else q0.clear();
            s1.clear();
            q1.clear();
            return true;
        }

        const void* rsb = nullptr;
        const void* rlb = nullptr;
        uint32_t rseb = 0, rsboff = 0, n_rs = 0;
        uint32_t rleb = 0, rlboff = 0, n_rl = 0;
        if (vdb->VCursorCellDataDirect(curs, row_id, col_rstart, &rseb, &rsb, &rsboff, &n_rs) != 0 ||
            vdb->VCursorCellDataDirect(curs, row_id, col_rlen, &rleb, &rlb, &rlboff, &n_rl) != 0) {
            return false;
        }
        if (!rsb || !rlb || (rsboff & 7u) != 0 || (rlboff & 7u) != 0 || rseb != 32u || rleb != 32u) return false;
        const int32_t* rs = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(rsb) + (rsboff >> 3));
        const uint32_t* rl = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rlb) + (rlboff >> 3));
        const uint32_t n_seg = std::min(n_rs, n_rl);

        auto extract_seg = [&](int si, bool want_q, std::string& ds, std::string& dq) {
            ds.clear();
            dq.clear();
            if (si < 0 || static_cast<uint32_t>(si) >= n_seg) return;
            int32_t st = rs[si];
            uint32_t ln = rl[si];
            if (st < 0 || ln == 0 || static_cast<uint64_t>(st) + static_cast<uint64_t>(ln) > read_len_tot) return;
            assign_upper(ds, rptr + st, ln);
            if (want_q && qptr && static_cast<uint64_t>(st) + static_cast<uint64_t>(ln) <= qual_len_tot) {
                dq.assign(qptr + st, ln);
            }
        };

        extract_seg(seg0, want_q0, s0, q0);
        if (seg1 >= 0) extract_seg(seg1, want_q1, s1, q1);
        else { s1.clear(); q1.clear(); }
        return true;
    }

private:
    void reset_meta() noexcept {
        col_read = col_rstart = col_rlen = col_rtype = col_qual = 0;
        has_rstart = has_rlen = has_rtype = has_qual = false;
        first_row = 1;
        num_spots = 0;
    }
    void close_unlocked() noexcept {
        if (vdb) {
            if (curs) { vdb->VCursorRelease(curs); curs = nullptr; }
            if (tbl)  { vdb->VTableRelease(tbl); tbl = nullptr; }
            if (db)   { vdb->VDatabaseRelease(db); db = nullptr; }
            if (mgr)  { vdb->VDBManagerRelease(mgr); mgr = nullptr; }
            vdb = nullptr;
        }
        reset_meta();
    }
};

// Inspect a local .sra archive's spot count, segment structure, and quality availability,
// selecting the exact non-index mate pair (matching fasterq-dump --split-files --include-technical
// while automatically skipping 8-10 bp sample-index I1/I2 technical segments in 3/4-read 10x runs).
static inline SraLayout inspect_sra_layout(const std::string& path) {
    SraCursor cur;
    cur.open(path, /*need_qual=*/true, /*need_meta=*/true, 4ULL * 1024ULL * 1024ULL);

    SraLayout lay;
    lay.first_row = cur.first_row;
    lay.num_spots = cur.num_spots;
    lay.has_quality = cur.has_qual;
    lay.has_read_start = cur.has_rstart;
    lay.has_read_len = cur.has_rlen;
    lay.has_read_type = cur.has_rtype;

    if (cur.num_spots == 0) {
        lay.is_paired = false;
        lay.seg0_idx = 0;
        lay.seg1_idx = -1;
        return lay;
    }
    if (!cur.has_rstart || !cur.has_rlen) {
        lay.is_paired = false;
        lay.seg0_idx = 0;
        lay.seg1_idx = -1;
        return lay;
    }

    const uint64_t sample_n = std::min<uint64_t>(cur.num_spots, 1000ULL);
    std::vector<std::vector<uint32_t>> seg_lens;
    std::vector<uint8_t> seg_types;
    for (uint64_t i = 0; i < sample_n; ++i) {
        int64_t rid = cur.first_row + static_cast<int64_t>(i);
        const void* rlb = nullptr;
        uint32_t eb = 0, boff = 0, n_rl = 0;
        if (cur.vdb->VCursorCellDataDirect(cur.curs, rid, cur.col_rlen, &eb, &rlb, &boff, &n_rl) != 0 || n_rl == 0) continue;
        if (!rlb || (boff & 7u) != 0 || eb != 32u) continue;
        const uint32_t* rl = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rlb) + (boff >> 3));
        const uint8_t* rt = nullptr;
        uint32_t n_rt = 0;
        if (cur.has_rtype) {
            const void* rtb = nullptr;
            uint32_t teb = 0, tboff = 0;
            if (cur.vdb->VCursorCellDataDirect(cur.curs, rid, cur.col_rtype, &teb, &rtb, &tboff, &n_rt) == 0 &&
                rtb && (tboff & 7u) == 0 && teb == 8u) {
                rt = static_cast<const uint8_t*>(rtb) + (tboff >> 3);
            }
        }
        if (seg_lens.size() < n_rl) {
            seg_lens.resize(n_rl);
            seg_types.resize(n_rl, 1);
        }
        for (uint32_t k = 0; k < n_rl; ++k) {
            seg_lens[k].push_back(rl[k]);
            if (rt && k < n_rt) seg_types[k] = static_cast<uint8_t>(rt[k] & 1u);
        }
    }

    std::vector<SraSegmentInfo> active;
    for (size_t k = 0; k < seg_lens.size(); ++k) {
        if (seg_lens[k].empty()) continue;
        auto& v = seg_lens[k];
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        uint32_t med = v[v.size() / 2];
        SraSegmentInfo info{static_cast<uint32_t>(k), med, seg_types[k]};
        lay.segments.push_back(info);
        if (med > 0) active.push_back(info);
    }

    if (active.size() <= 1) {
        lay.is_paired = false;
        lay.seg0_idx = active.empty() ? 0 : static_cast<int>(active[0].seg_idx);
        lay.seg1_idx = -1;
        return lay;
    }
    if (active.size() == 2) {
        lay.is_paired = true;
        lay.seg0_idx = static_cast<int>(active[0].seg_idx);
        lay.seg1_idx = static_cast<int>(active[1].seg_idx);
        return lay;
    }

    // 3+ non-empty segments (e.g., 10x I1[8 bp TECH] + R1[26-28 bp TECH] + R2[91 bp BIO], or I1+I2+R1+R2):
    std::vector<SraSegmentInfo> bio, tech;
    for (const auto& s : active) {
        if ((s.read_type & 1u) != 0) bio.push_back(s);
        else tech.push_back(s);
    }
    int s0 = -1, s1 = -1;
    if (bio.size() == 2) {
        s0 = static_cast<int>(bio[0].seg_idx);
        s1 = static_cast<int>(bio[1].seg_idx);
    } else if (bio.size() == 1 && !tech.empty()) {
        auto best_t = std::max_element(tech.begin(), tech.end(), [](const SraSegmentInfo& a, const SraSegmentInfo& b) {
            if (a.median_len != b.median_len) return a.median_len < b.median_len;
            return a.seg_idx > b.seg_idx;
        });
        int a = static_cast<int>(best_t->seg_idx);
        int b = static_cast<int>(bio[0].seg_idx);
        s0 = std::min(a, b);
        s1 = std::max(a, b);
    } else {
        auto sorted = active;
        std::sort(sorted.begin(), sorted.end(), [](const SraSegmentInfo& a, const SraSegmentInfo& b) {
            if (a.median_len != b.median_len) return a.median_len > b.median_len;
            return a.seg_idx < b.seg_idx;
        });
        int a = static_cast<int>(sorted[0].seg_idx);
        int b = static_cast<int>(sorted[1].seg_idx);
        s0 = std::min(a, b);
        s1 = std::max(a, b);
    }
    lay.is_paired = true;
    lay.seg0_idx = s0;
    lay.seg1_idx = s1;
    return lay;
}

} // namespace vernier
