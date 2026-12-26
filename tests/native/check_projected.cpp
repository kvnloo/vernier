// Compare every seed and every posting to the original, file-backed tables.
#include "vernier_core.hpp"
#include "vernier_quant.hpp"
#include "vernier_replay.hpp"
#include <cassert>
#include <filesystem>
#include <random>
#include <set>

using namespace vernier;

static size_t compare(const VernierIndex& idx, const VernierIndex::Projection& view,
                    const std::vector<std::string>& reads) {
    using Seeds = VernierIndex::ReadSeeds;
    std::vector<const std::string*> batch;
    for (const auto& read : reads) batch.push_back(&read);
    std::vector<Seeds> full(reads.size()), small(reads.size());
    idx.seed_reads(batch.data(), batch.size(), full.data());
    idx.seed_reads(batch.data(), batch.size(), small.data(), &view);
    view.check();
    size_t hits = 0;
    for (size_t i = 0; i < reads.size(); ++i) for (int d = 0; d < 2; ++d) {
        const auto& a = full[i].hits[d];
        const auto& b = small[i].hits[d];
        assert(a.size() == b.size());
        for (size_t j = 0; j < a.size(); ++j) {
            assert(a[j].qp == b[j].qp && a[j].km == b[j].km);
            assert(a[j].loci.count == b[j].loci.count && a[j].tot_cnt == b[j].tot_cnt);
            for (uint32_t p = 0; p < a[j].loci.count; ++p)
                assert(a[j].loci[p] == b[j].loci[p]);
            ++hits;
        }
    }
    return hits;
}

// A full scan defines the longest common prefix and all its ties. Compare
// both the ordinary and windowed searches to it, including a zero-length tail.
static void check_repeats(const VernierIndex& idx, const VernierIndex::Projection& view) {
    size_t kept = 0, tied = 0;
    for (size_t h = 0; h < idx.hv_keys.size(); ++h) {
        const uint64_t key = idx.hv_keys[h], lo = idx.hv_off[h], hi = idx.hv_off[h + 1];
        std::vector<std::string> tails;
        for (size_t j = lo; j < hi; ++j) {
            const uint64_t pos = idx.hv_posting(j);
            const bool rev = idx.genome.get_kmer(pos, idx.k) != key;
            std::string s;
            for (uint32_t b = 0; b < VernierIndex::HV_BLOCKS; ++b) {
                const uint64_t word = idx.context(pos, rev, b);
                for (int shift = 62; shift >= 0; shift -= 2) s += char((word >> shift) & 3);
            }
            tails.push_back(s);
        }
        for (size_t m : {0, 1, 8, 31, 32, 33, 63, 128, 256}) for (size_t i : {size_t(0), tails.size() / 2, tails.size() - 1}) {
            auto q = tails[i].substr(0, m);
            if (m && i == tails.size() / 2) q[m / 2] ^= 1;
            std::vector<size_t> winners;
            size_t best = 0;
            for (size_t j = 0; j < tails.size(); ++j) {
                size_t n = 0;
                while (n < m && tails[j][n] == q[n]) ++n;
                if (n > best) { winners.clear(); best = n; }
                if (n == best) winners.push_back(j);
            }
            if (winners.size() > VernierIndex::MAX_COPIES) { ++tied; winners.clear(); }
            else ++kept;
            VernierIndex::ReadSeeds rs;
            rs.syncs[0].emplace_back(0, key);
            auto& bases = rs.qbuf[0];
            bases.resize(size_t(idx.k));
            bases.insert(bases.end(), q.begin(), q.end());
            for (bool projected : {false, true}) {
                rs.projection = projected ? &view : nullptr;
                VernierIndex::AnchorWork work[2];
                idx.add_frequent_anchors(rs, uint32_t(bases.size()), work);
                size_t n[2]{};
                for (size_t j : winners) {
                    const uint64_t pos = idx.hv_posting(lo + j);
                    const bool rev = idx.genome.get_kmer(pos, idx.k) != key;
                    const uint64_t start = rev ? pos - best : pos;
                    const size_t len = best + idx.k;
                    uint64_t local = 0;
                    const auto& chr = idx.genome.chroms[idx.genome.global_to_chrom(pos, local)];
                    if ((rev && local < best) || start + len > chr.offset + chr.length || idx.genome.has_n(start, len)) continue;
                    const Anchor& a = work[rev].out.at(n[rev]++);
                    assert(a.rpos == start && a.qpos == (rev ? m - best : 0U) && a.len == len);
                }
                assert(work[0].out.size() == n[0] && work[1].out.size() == n[1]);
                view.check();
            }
        }
    }
    assert(kept && tied);
}

static void replay(const std::string& path, const std::vector<std::string>& seen,
                   const std::vector<std::string>& fresh) {
    VernierIndex idx;
    idx.load(path);
    std::filesystem::remove(path);  // late reads use the same inode as the original mapping
    VernierIndex::Projection view(idx);
    assert(view.begin(omp_get_max_threads(), path));
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < seen.size(); ++i) view.observe(seen[i], omp_get_thread_num(), 1 + i / 47);
    assert(view.build(2));
    const size_t complete = compare(idx, view, seen);
    assert(complete > 0);
    size_t sliced = 0, empty = 0;
    for (size_t i = 0; i < seen.size(); i += 47) {
        const size_t j = std::min(seen.size(), i + 47);
        view.activate(1 + i / 47, 1 + i / 47);
        const size_t hits = compare(idx, view, std::vector<std::string>(seen.begin() + i, seen.begin() + j));
        sliced += hits;
        if (!hits) ++empty;  // the tail consists solely of high-copy words
    }
    assert(sliced == complete && empty > 0);
    view.activate(1, 2);
    assert(compare(idx, view, fresh) > 0);
    assert(compare(idx, view, seen) == complete);
    assert(!idx.hv_keys.empty() && !idx.l2_keys.empty());
    check_repeats(idx, view);
    for (size_t i = 0; i < idx.l2_keys.size(); ++i) {
        const uint64_t key = idx.l2_keys[i];
        auto [lo, hi] = view.pair_range(key);
        assert(lo == idx.l2_off[i] && hi == idx.l2_off[i + 1]);
        std::vector<uint64_t> pos(hi - lo);
        assert(view.pair_positions(lo, hi, pos.data()));
        assert(std::equal(pos.begin(), pos.end(), idx.l2_vals.data() + lo));
        assert(view.pair_range(key + 1) == idx.lookup_l2(key + 1));
    }
    view.check();
}

static void check_selection() {
    std::mt19937_64 rng(71);
    using Words = std::vector<std::pair<uint32_t, uint64_t>>;
    Words fa, fb, ra, rb;
    for (int k = 1; k <= 31; ++k) {
        for (size_t x = 0; x < 256; ++x) {
            uint64_t v = rng(), z = v, rc = 0;
            for (int b = 0; b < k; ++b, z >>= 2) rc = (rc << 2) | ((z & 3U) ^ 3U);
            assert(VernierIndex::rc_kmer_bits(v, k) == rc);
        }
        if (k < 4) continue;
        VernierIndex idx;
        idx.k = k; idx.s = (k + 1) / 2; idx.t = (k - idx.s) / 2;
        idx.mmap_size = std::numeric_limits<size_t>::max();
        VernierIndex::Projection view(idx);
        if (k <= 21) assert(view.begin(1));
        for (uint32_t n = 0; n < 276; ++n) {
            std::vector<uint8_t> codes(n);
            for (auto& v : codes) v = uint8_t(rng() & 3U);
            for (int i = 0; i < 4; ++i) {
                if (i == 1 && n) codes[rng() % n] = 4;
                if (i == 2) for (size_t j = 0; j < n; ++j) codes[j] = j % 2 ? 3 : 0;
                if (i == 3) std::fill(codes.begin(), codes.end(), 1);
                idx.extract_syncmers_both(codes.data(), n, fa, ra);
                view.extract(codes.data(), n, fb, rb);
                assert(fa == fb && ra == rb);
            }
        }
    }
}

// Compare against direct extraction of each position in order, including
// every six-base word, byte-boundary tails and repeated eight-base hits.
static void check_scans() {
#if VERNIER_HAS_X86_SIMD
    if (!cpu_has_avx2()) return;
    std::mt19937_64 rng(917);
    std::vector<uint64_t> bits, expected, actual;
    std::vector<uint16_t> dirty;
    std::vector<int32_t> head(65536, -1), next;
    std::vector<uint64_t> present(1024, 0);
    for (unsigned k = 0; k < (1U << 12); ++k) {
        const size_t n = 1 + rng() % 100;
        bits.resize(n);
        for (auto& v : bits) v = rng();
        const size_t lo = rng() % std::min<size_t>(32, 32 * n - 7);
        const size_t end = n * 32 - 7;
        const size_t hit = lo + rng() % (end - lo);
        uint8_t pat[6];
        for (size_t j = 0; j < 6; ++j) {
            const size_t a = hit + j, shift = 2 * (a % 32);
            pat[j] = uint8_t((k >> (2 * j)) & 3U);
            bits[a / 32] = (bits[a / 32] & ~(uint64_t(3) << shift)) | (uint64_t(pat[j]) << shift);
        }
        const auto word = [&](size_t i, size_t len) {
            uint16_t v = 0;
            for (size_t j = 0; j < len; ++j) v |= uint16_t((bits[(i + j) / 32] >> (2 * ((i + j) % 32))) & 3U) << (j * 2);
            return v;
        };
        expected.clear(); actual.clear();
        for (size_t i = lo; i < end; ++i) if (word(i, 6) == k) expected.push_back(i);
        auto add = [&](uint64_t p) { actual.push_back(p); };
        Word6(pat).scan<false>(bits.data(), n, lo, end, add);
        assert(!expected.empty() && actual == expected);
        std::reverse(expected.begin(), expected.end()); actual.clear();
        Word6(pat).scan<true>(bits.data(), n, lo, end, add);
        assert(actual == expected);
        if (k % 3 == 0) for (auto& v : bits) v = bits.front();
        const size_t count = 1 + rng() % 256;
        next.clear(); dirty.clear();
        for (size_t j = 0; j < count; ++j) {
            const auto v = word(lo + rng() % (end - lo), 8);
            if (head[v] < 0) dirty.push_back(v);
            next.push_back(head[v]); head[v] = int32_t(j);
        }
        for (uint16_t v : dirty) {
            int copies = 0;
            for (int32_t j = head[v]; j >= 0; j = next[j]) ++copies;
            if (copies <= 3) present[v >> 6] |= 1ULL << (v & 63U);
        }
        std::vector<uint32_t> er, eq, hr, hq;
        for (size_t p = lo; p < end; ++p) {
            const auto v = word(p, 8);
            if (!((present[v >> 6] >> (v & 63U)) & 1U)) continue;
            const size_t first = eq.size();
            for (int32_t j = head[v]; j >= 0; j = next[j]) { er.push_back(uint32_t(p - lo)); eq.push_back(j); }
            std::reverse(eq.begin() + first, eq.end());
        }
        const size_t cap = k % 5 ? er.size() : er.size() / 2;
        const VfTargets out{bits.data(), n, lo, end, present.data(), head.data(), next.data(), cap, hr, hq};
        const auto compare = [&](bool fits) {
            assert(fits == (er.size() <= cap));
            if (fits) assert(er == hr && eq == hq);
            hr.clear(); hq.clear();
        };
        compare(vf_scan8_avx2(dirty, out));
        if (vf_has_vbmi()) compare(vf_scan8_vbmi(dirty, out));
        for (auto v : dirty) { head[v] = -1; present[v >> 6] = 0; }
    }
    std::cout << "AVX2 scans checked. Byte-permute scans checked: " << vf_has_vbmi() << '\n';
#endif
}

static void check_molecules() {
    std::mt19937_64 rng(102);
    std::vector<PackedRec> original, decoded;
    for (unsigned width = 0; width <= sizeof(PackedRec); ++width) {
        for (unsigned rows : {0, 1, 23, 1025}) {
            PackedRec initial{rng(), rng(), uint32_t(rng()), UINT32_MAX, uint32_t(rng()), -0.0f};
            std::vector<PackedRec> part(rows, initial);
            for (auto& row : part) {
                auto* p = reinterpret_cast<uint8_t*>(&row);
                for (unsigned j = 0; j < width; ++j) p[(j + width) % sizeof(PackedRec)] ^= uint8_t(rng());
            }
            original.insert(original.end(), part.begin(), part.end());
            MoleculeRun block(part);
            assert(block.size() == rows);
            block.append(decoded);
        }
    }
    assert(original.size() == decoded.size());
    assert(!std::memcmp(original.data(), decoded.data(), original.size() * sizeof(PackedRec)));
}

// Force complete key collisions and compare quality replay to a fresh
// histogram, regardless of the previous read to occupy the slot.
static void check_cache() {
    ReadCache cache(1);
    const auto& src = SourceTest::get();
    ReadCache::Result r, out;
    r.pep = 0.03125f; r.mapped = 1; r.status = 2;
    std::mt19937_64 rng(17);
    size_t replayed = 0, independent = 0;
    for (size_t n = 1; n <= 255; ++n) for (bool weigh : {false, true}) {
        std::string s(n, 'A'), q(n, '!'), state(n, ' ');
        for (size_t i = 0; i < n; ++i) {
            s[i] = "ACGT"[rng() % 4]; q[i] = char(rng() & 255);
            state[i] = " =X"[rng() % 3];
        }
        state.back() = 'X';
        r.n_genes = uint8_t(1 + rng() % 3);
        for (unsigned j = 0; j < r.n_genes; ++j) {
            r.genes[j] = uint32_t(rng()); r.mask[j] = uint8_t(rng()); r.weight[j] = uint8_t(rng());
        }
        r.evidence = uint16_t(rng());
        const int8_t strand = int8_t(rng() % 3) - 1;
        const size_t slot = cache.prefetch(rng());
        cache.put(slot, s, strand, true, r, weigh ? &state : nullptr);
        if (!cache.get(slot, s, strand, q.data(), src, out)) continue;
        if (weigh) ++replayed; else ++independent;
        assert(!cache.get(slot, s, strand, nullptr, src, out));
        assert(!cache.get(slot, s, strand + 1, q.data(), src, out));
        std::string different = s; different.back() = s.back() == 'A' ? 'T' : 'A';
        assert(!cache.get(slot, different, strand, q.data(), src, out));
        for (int round = 0; round < 3; ++round) {
            assert(cache.get(slot, s, strand, q.data(), src, out));
            assert(r.pep == out.pep && r.mapped == out.mapped && r.status == out.status && r.n_genes == out.n_genes);
            for (unsigned j = 0; j < r.n_genes; ++j)
                assert(r.genes[j] == out.genes[j] && r.mask[j] == out.mask[j] && r.weight[j] == out.weight[j]);
            std::array<uint32_t, 94> same{}, diff{};
            for (size_t j = 0; j < n; ++j) {
                const auto qual = size_t(std::clamp(int(uint8_t(q[j])) - 33, 0, 93));
                if (state[j] == '=') ++same[qual];
                if (state[j] == 'X') ++diff[qual];
            }
            assert(out.evidence == (weigh ? src.weigh(same, diff).bits() : r.evidence));
            q.assign(n, round ? 'I' : '!');
        }
    }
    assert(replayed && independent);
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < 100000; ++i) {
        std::string s(32, 'A');
        for (unsigned j = 0; j < 16; ++j) s[j] = "ACGT"[(i >> (2 * j)) & 3U];
        ReadCache::Result in, hit;
        in.n_genes = 1; in.mapped = 1; in.genes[0] = i;
        cache.put(0, s, 1, false, in, nullptr);
        if (cache.get(0, s, 1, nullptr, src, hit)) assert(hit.genes[0] == i);
    }
}

static void check_positions() {
    std::mt19937_64 rng(448);
    for (int bits = 1; bits <= 64; ++bits) {
        const uint64_t mask = UINT64_MAX >> (64 - bits);
        const uint32_t bytes = Coordinates::width(bits == 64 ? mask : mask + 1, sizeof(uint64_t));
        assert(bytes * 8 >= unsigned(bits) && bytes <= sizeof(uint64_t));
        std::vector<uint64_t> values(1031);
        for (auto& v : values) v = rng() & mask;
        values.front() = 0; values.back() = mask;
        std::vector<uint8_t> src(values.size() * sizeof(uint64_t) + 1);
        std::memcpy(src.data() + 1, values.data(), src.size() - 1);
        Coordinates pos;
        pos.allocate(values.size(), bytes);
        for (size_t i = 0; i < values.size(); i += 23) {
            const size_t n = std::min(values.size() - i, size_t(23));
            pos.put(i, src.data() + 1 + i * sizeof(uint64_t), n, sizeof(uint64_t));
            const auto v = pos.list(i, uint32_t(n));
            for (size_t j = 0; j < n; ++j) assert(v[j] == values[i + j]);
        }
        for (size_t i = 0; i < values.size(); ++i) assert(pos[i] == values[i]);
        if (bytes < sizeof(uint64_t)) {
            uint64_t x = UINT64_MAX;
            bool caught = false;
            try { pos.put(0, reinterpret_cast<const uint8_t*>(&x), 1, sizeof(x)); }
            catch (const std::runtime_error&) { caught = true; }
            assert(caught);
        }
    }
}

static void check_schedule(const std::string& path) {
    ReadSchedule schedule;
    // Tag 0 is the explicit <20 bp / uncached sentinel (must stay slot 0 and never chain); non-zero tags reuse slots!
    const std::vector<uint32_t> tags{3, 1, 3, UINT32_MAX, 1, 7, 9, 7, UINT32_MAX, 5, 6, 5, 0, 0};
    schedule.begin(2 * sizeof(uint32_t) * tags.size());
    std::copy(tags.begin(), tags.end(), schedule.extend(tags.size()));
    schedule.build(path, omp_get_max_threads());
    assert(schedule.ready());
    std::vector<uint32_t> slots;
    for (size_t n : {1, 4, 2, 7}) {
        const auto* x = schedule.take(n);
        slots.insert(slots.end(), x, x + n);
    }
    assert(!schedule.take(1));
    uint32_t max_live = 0;
    for (size_t i = 0; i < tags.size(); ++i) {
        bool has_other = false;
        std::set<uint32_t> live;
        if (tags[i] == 0) { assert(slots[i] == 0); continue; }
        for (size_t j = 0; j < tags.size(); ++j) {
            if (tags[j] == 0) continue;
            if (j != i && tags[i] == tags[j]) { has_other = true; assert(slots[i] == slots[j]); }
            if (j <= i && std::find(tags.begin() + i + 1, tags.end(), tags[j]) != tags.end()) live.insert(tags[j]);
        }
        assert(bool(slots[i]) == has_other);
        max_live = std::max(max_live, uint32_t(live.size()));
        std::set<uint32_t> addresses;
        for (auto t : live) addresses.insert(slots[std::find(tags.begin(), tags.end(), t) - tags.begin()]);
        assert(addresses.size() == live.size());
    }
    assert(*std::max_element(slots.begin(), slots.end()) == max_live);
}

int main() {
    namespace fs = std::filesystem;
    const char* td_env = std::getenv("TMPDIR");
    const fs::path dir = (td_env && *td_env) ? fs::path(td_env) : fs::temp_directory_path();
    const std::string fa = dir / "ref.fa", gtf = dir / "genes.gtf", path = dir / "seeds.vidx";
    check_selection();
    check_scans();
    check_molecules();
    check_cache();
    check_positions();
    check_schedule(path);
    std::mt19937 rng(91);
    auto dna = [&](size_t n) {
        std::string s(n, ' ');
        for (auto& c : s) c = "ACGT"[rng() & 3];
        return s;
    };
    const auto gene = dna(2000000), medium = dna(800), common = dna(400);
    {
        std::ofstream ref(fa);
        ref << ">one\n" << gene << '\n' << ">two\n";
        for (size_t i = 0; i < 32; ++i) ref << (i % 2 ? revcomp(medium) : medium) << "NNN\n";
        for (size_t i = 0; i < 610; ++i) ref << (i % 3 ? common : revcomp(common)) << dna(20) << '\n';
        std::ofstream(gtf) << "one\tt\texon\t1\t1000\t.\t+\t.\tgene_id \"G\"; transcript_id \"T\";\n";
    }
    std::vector<std::string> seen{"", "N", std::string(900, 'N'), medium, revcomp(medium), common}, fresh;
    for (size_t i = 0; i < 250; ++i) {
        auto s = gene.substr(rng() % (gene.size() - 300), 100 + rng() % 200);
        s[rng() % s.size()] = 'N';
        seen.push_back(s);
        seen.push_back(revcomp(s));
        seen.push_back(dna(85));
        fresh.push_back(gene.substr(rng() % (gene.size() - 300), 170));
        fresh.push_back(dna(100));
    }
    for (int i = 0; i < 100; ++i) seen.push_back(common.substr(0, 150));
    VernierIndex src;
    src.build(fa, gtf, 2);
    fs::remove(fa); fs::remove(gtf);
    src.save(path);
    replay(path, seen, fresh);
    src.use_64bit_pos = true;
    src.postings64.owned.assign(src.postings32.owned.begin(), src.postings32.owned.end());
    src.hv_pos64.owned.assign(src.hv_pos32.owned.begin(), src.hv_pos32.owned.end());
    src.postings64.bind_owned(); src.hv_pos64.bind_owned();
    src.save(path);
    replay(path, seen, fresh);
    std::cout << "Projected and complete indexes agree.\n";
}
