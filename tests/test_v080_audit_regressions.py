"""Regression tests for v0.8.0 release-verification findings."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from vernier import ChemistrySpec, Vernier
from vernier.chemistry import UnresolvedChemistryError, infer_chemistry
from vernier.pipeline import merge


def _make_mini_genome(tmp_path, seed: int, n_genes: int = 40):
    rng = random.Random(seed)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    seq = tag(500)
    rows = []
    txs = []
    for g in range(n_genes):
        e = [tag(260), tag(440)]
        a = len(seq) + 1
        seq += e[0]
        coords = [(a, len(seq))]
        seq += "GT" + tag(300) + "AG"
        a = len(seq) + 1
        seq += e[1]
        coords.append((a, len(seq)))
        seq += tag(300)
        for x, y in coords:
            rows.append(f'chr1\tt\texon\t{x}\t{y}\t.\t+\t.\tgene_id "G{g}"; transcript_id "T{g}";\n')
        txs.append("".join(e))
    fa = tmp_path / "g.fa"
    gtf = tmp_path / "g.gtf"
    fa.write_text(">chr1\n" + seq + "\n")
    gtf.write_text("".join(rows))
    return fa, gtf, txs


def test_splitpool_shard_merge_honors_linked_as_given(tmp_path):
    """Merged split-pool lanes with layout_from must honor __LINKED_AS_GIVEN__ without splitting cells."""
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=101, n_genes=60)
    v = Vernier.from_reference(fa, gtf, n_threads=2)

    rng = random.Random(7)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    L1, L2 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", "ATCCACGTGCTTGAGACTGTGG"

    def wells(n, k, far=3):
        out = []
        while len(out) < n:
            s = tag(k)
            if all(sum(a != b for a, b in zip(s, t)) >= far for t in out):
                out.append(s)
        return out

    w0, w1, r3 = wells(96, 8), wells(96, 8), wells(96, 8)
    dT, hexa = r3[:48], r3[48:]
    cells = sorted({(rng.randrange(96), rng.randrange(96), rng.randrange(48)) for _ in range(250)})
    reads = []
    for _ in range(40000):
        x, y, z = rng.choice(cells)
        hx = rng.random() < 0.5
        t = rng.choice(txs)
        s = rng.randrange(0, len(t) - 91)
        te = tag(10) + w0[x] + L1 + w1[y] + L2 + (hexa[z] if hx else dT[z])
        te = "".join(rng.choice(B) if rng.random() < 0.003 else c for c in te)
        reads.append((te, t[s : s + 91]))

    def write_pair(R_list, prefix):
        with open(f"{prefix}_R1.fastq", "w") as a, open(f"{prefix}_R2.fastq", "w") as b:
            for i, (h, s) in enumerate(R_list):
                a.write(f"@r{i}\n{h}\n+\n{'F' * (len(h) - 1)}:\n")
                b.write(f"@r{i}\n{s}\n+\n{'F' * 90}:\n")

    write_pair(reads, tmp_path / "all")
    write_pair(reads[:20000], tmp_path / "l1")
    write_pair(reads[20000:], tmp_path / "l2")

    chem = v.detect_chemistry([str(tmp_path / "all_R1.fastq"), str(tmp_path / "all_R2.fastq")])
    assert chem.mode == "combinatorial"
    assert chem.anchor_spec.startswith("__LINKED__ ")
    layout_p = tmp_path / "layout.json"
    layout_p.write_text(json.dumps(chem.to_dict()))

    shards = []
    for nm in ("l1", "l2"):
        sh_p = str(tmp_path / f"{nm}.vsh")
        v.map_and_quantify(
            [str(tmp_path / f"{nm}_R1.fastq"), str(tmp_path / f"{nm}_R2.fastq")],
            layout_from=str(layout_p),
            emit_shards=sh_p,
        )
        shards.append(sh_p)

    whole = v.map_and_quantify([str(tmp_path / "all_R1.fastq"), str(tmp_path / "all_R2.fastq")], layout_from=str(layout_p))
    merged = merge(shards, index=v)
    tot_w = dict(zip(whole.obs_names, np.asarray(whole.X.sum(1)).ravel()))
    tot_m = dict(zip(merged.obs_names, np.asarray(merged.X.sum(1)).ravel()))
    truth = {}
    for x, y, z in cells:
        p = w0[x] + w1[y]
        truth[p + dT[z]] = truth[p + hexa[z]] = (x, y, z)
    cnt_w = Counter(truth[b] for b, u in tot_w.items() if b in truth and u >= 20)
    cnt_m = Counter(truth[b] for b, u in tot_m.items() if b in truth and u >= 20)
    split_w = sum(1 for n in cnt_w.values() if n > 1)
    split_m = sum(1 for n in cnt_m.values() if n > 1)
    assert len(cnt_m) >= 220
    assert split_m == split_w, f"Merged lanes split {split_m} vs whole {split_w}!"
    big_w = {b for b, u in tot_w.items() if u >= 50}
    big_m = {b for b, u in tot_m.items() if u >= 50}
    assert big_m == big_w, f"Merged shard barcodes differ from whole file: {len(big_m ^ big_w)}"


def test_mixed_quality_lane_order_invariance_paired_and_long(tmp_path):
    """Swapping a constant-Q lane and a varying-Q lane must give 0.0 count diff (paired and long)."""
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=8, n_genes=60)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(8)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    mut = lambda s, r: "".join(rng.choice([b for b in B if b != c]) if rng.random() < r else c for c in s)
    person = [mut(t, 0.001) for t in txs]
    beast = [mut(t, 0.08) for t in txs]
    cells = [tag(16) for _ in range(80)]

    # --- 1. Paired reads (>262,144 in constant-Q lane to cross first-batch boundary) ---
    def mk_paired(n, flat, ff):
        out = []
        for _ in range(n):
            t = (beast if rng.random() < ff else person)[rng.randrange(len(txs))]
            a = rng.randrange(200, len(t) - 91)
            s = list(t[a : a + 91])
            q = "?" * 91 if flat else "".join(rng.choices("FFFFFFFF:,", k=91))
            if rng.random() < 0.25:
                i = rng.randrange(91)
                s[i] = rng.choice(B)
                if not flat:
                    q = q[:i] + "," + q[i + 1 :]
            out.append((rng.choice(cells), tag(12), "".join(s), q))
        return out

    def wr_p(R_list, prefix):
        with open(f"{prefix}_R1.fq", "w") as a, open(f"{prefix}_R2.fq", "w") as b:
            for i, (c, u, s, q) in enumerate(R_list):
                a.write(f"@{i}\n{c}{u}\n+\n{'F' * 27}:\n")
                b.write(f"@{i}\n{s}\n+\n{q}\n")

    wr_p(mk_paired(265000, True, 0.10), tmp_path / "lite")
    wr_p(mk_paired(30000, False, 0.10), tmp_path / "full")
    sp = ChemistrySpec(
        mode="standard_droplet", cb_stream=0, cdna_stream=1,
        cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12, cdna_median_len=91,
    )
    a1 = v.map_and_quantify(([str(tmp_path / "lite_R1.fq"), str(tmp_path / "full_R1.fq")],
                             [str(tmp_path / "lite_R2.fq"), str(tmp_path / "full_R2.fq")]), chemistry=sp)
    a2 = v.map_and_quantify(([str(tmp_path / "full_R1.fq"), str(tmp_path / "lite_R1.fq")],
                             [str(tmp_path / "full_R2.fq"), str(tmp_path / "lite_R2.fq")]), chemistry=sp)
    assert list(a1.obs_names) == list(a2.obs_names)
    assert float(np.max(np.abs((a1.X - a2.X).toarray()))) == 0.0

    # --- 2. Long reads (>2,048 in constant-Q lane to cross first-batch boundary) ---
    def mk_long(n, flat, ff):
        out = []
        for _ in range(n):
            t = (beast if rng.random() < ff else person)[rng.randrange(len(txs))]
            s = list(t[:400])
            q = "?" * len(s) if flat else "".join(rng.choices("FFFFFFFF:,", k=len(s)))
            if rng.random() < 0.25:
                i = rng.randrange(len(s))
                s[i] = rng.choice(B)
                if not flat:
                    q = q[:i] + "," + q[i + 1 :]
            out.append(("".join(s), q))
        return out

    def wr_l(R_list, p):
        with open(p, "w") as f:
            for i, (s, q) in enumerate(R_list):
                f.write(f"@{i}\n{s}\n+\n{q}\n")

    rl_lite = mk_long(2400, True, 0.10)
    rl_full = mk_long(800, False, 0.10)
    wr_l(rl_lite + rl_full, tmp_path / "lab.fq")
    wr_l(rl_full + rl_lite, tmp_path / "lba.fq")
    l1 = v.map_and_quantify([str(tmp_path / "lab.fq")], allow_unbarcoded=True)
    l2 = v.map_and_quantify([str(tmp_path / "lba.fq")], allow_unbarcoded=True)
    assert float(np.max(np.abs((l1.X - l2.X).toarray()))) == 0.0


@pytest.mark.parametrize("base,length", [("T", 28), ("A", 28), ("T", 75), ("A", 75)])
def test_all_t_and_all_a_read1_refused_as_no_barcode(tmp_path, base, length):
    """A failed all-T or all-A Read 1 must raise UnresolvedChemistryError (exit 3), not paired_no_cb."""
    rng = random.Random(42)
    B = "ACGT"
    r1 = tmp_path / f"all_{base}_{length}_R1.fq"
    r2 = tmp_path / f"all_{base}_{length}_R2.fq"
    with open(r1, "w") as f1, open(r2, "w") as f2:
        for i in range(4000):
            s2 = "".join(rng.choices(B, k=91))
            f1.write(f"@{i}\n{base * length}\n+\n{'F' * length}\n")
            f2.write(f"@{i}\n{s2}\n+\n{'F' * 91}\n")
    with pytest.raises(UnresolvedChemistryError) as exc:
        infer_chemistry([str(r1), str(r2)])
    assert exc.value.exit_code == 3


def test_rc_duplicate_read_quality_calibration_invariance(tmp_path):
    """Reverse-complementing reads and reversing qualities must yield identical quality_excess and counts even with duplicate-read quality ties."""
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=19, n_genes=40)
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    rng = random.Random(19)
    B = "ACGT"
    tr = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    tag = lambda n: "".join(rng.choices(B, k=n))
    cells = [tag(16) for _ in range(40)]
    # Create pairs of identical cDNA sequences with different asymmetric quality strings (high-5'/low-3' vs low-5'/high-3')
    reads_f, reads_r = [], []
    for _ in range(4000):
        t = txs[rng.randrange(len(txs))]
        s = t[100:191]
        if rng.random() < 0.15:
            p = rng.randrange(91)
            s = s[:p] + rng.choice([b for b in B if b != s[p]]) + s[p + 1 :]
        cb = rng.choice(cells)
        u = tag(12)
        for q in ("F" * 45 + "," * 46, "," * 45 + "F" * 46):
            reads_f.append((cb + u, s, q))
            reads_r.append((cb + u, s.translate(tr)[::-1], q[::-1]))
    for tag_nm, R_list in (("fwd", reads_f), ("rc", reads_r)):
        with open(tmp_path / f"{tag_nm}_R1.fq", "w") as f1, open(tmp_path / f"{tag_nm}_R2.fq", "w") as f2:
            for i, (tu, s, q) in enumerate(R_list):
                f1.write(f"@{i}\n{tu}\n+\n{'F' * 27}:\n")
                f2.write(f"@{i}\n{s}\n+\n{q}\n")
    sp = ChemistrySpec(
        mode="standard_droplet", cb_stream=0, cdna_stream=1,
        cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12, cdna_median_len=91,
    )
    af = v.map_and_quantify([str(tmp_path / "fwd_R1.fq"), str(tmp_path / "fwd_R2.fq")], chemistry=sp)
    ar = v.map_and_quantify([str(tmp_path / "rc_R1.fq"), str(tmp_path / "rc_R2.fq")], chemistry=sp)
    assert af.uns["vernier_mapping_stats"]["quality_excess"] == ar.uns["vernier_mapping_stats"]["quality_excess"]
    assert list(af.obs_names) == list(ar.obs_names)
    assert float(np.max(np.abs((af.X - ar.X).toarray()))) == 0.0


def test_fulllength_both_strand_read_order_and_thread_invariance(tmp_path):
    """Full-length no-UMI libraries with copies on both strands must be 0.0 invariant to read order, RC, and thread count."""
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=3, n_genes=120)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    rng = random.Random(3)
    B = "ACGT"
    tr = str.maketrans("ACGTN", "TGCAN")
    rc = lambda s: s.translate(tr)[::-1]
    mut = lambda s, r: "".join(rng.choice([b for b in B if b != c]) if rng.random() < r else c for c in s)
    own = [mut(t, 0.001) for t in txs]
    other = [mut(t, rng.choice([0.05, 0.07, 0.09, 0.12])) for t in txs]
    w = [1.0 / (1 + g) ** 1.2 if g < 60 else 0.0 for g in range(120)]
    L = 100
    reads = []
    for _ in range(12000):
        if rng.random() < 0.30:
            g = 60 + rng.randrange(60)
            t = other[g]
        else:
            g = rng.choices(range(120), w)[0]
            t = own[g]
        a = rng.randrange(0, len(t) - L)
        s = list(t[a : a + L])
        if rng.random() >= 0.5:
            s = list(rc("".join(s)))
        q = []
        for i in range(L):
            x = rng.random()
            c = "F" if x > 0.35 * i / L else ("5" if x < 0.12 * i / L else ":")
            e = {"F": 0.0012, ":": 0.016, "5": 0.05}[c]
            q.append(c)
            if rng.random() < e:
                s[i] = rng.choice(B)
        reads.append(("".join(s), "".join(q)))

    def wr(R_list, name):
        p = tmp_path / f"{name}.fq"
        with open(p, "w") as f:
            for i, (s, q) in enumerate(R_list):
                f.write(f"@{i}\n{s}\n+\n{q}\n")
        return str(p)

    p_orig = wr(reads, "orig")
    p_rev = wr(reads[::-1], "rev")
    p_rc = wr([(rc(s), q[::-1]) for s, q in reads], "rc")
    sh = reads[:]
    random.Random(101).shuffle(sh)
    p_sh = wr(sh, "shuf")

    a0 = v.map_and_quantify([p_orig], allow_unbarcoded=True)
    for nm, pth in (("rev", p_rev), ("rc", p_rc), ("shuf", p_sh)):
        ak = v.map_and_quantify([pth], allow_unbarcoded=True)
        assert a0.uns["vernier_mapping_stats"]["quality_excess"] == ak.uns["vernier_mapping_stats"]["quality_excess"], nm
        assert float(np.max(np.abs((a0.X - ak.X).toarray()))) == 0.0, nm

    # Thread-count invariance (1 vs 2 vs 3 vs 4 threads) on same both-strand reads
    for nt in (1, 3, 4):
        v.n_threads = nt
        at = v.map_and_quantify([p_orig], allow_unbarcoded=True)
        assert float(np.max(np.abs((a0.X - at.X).toarray()))) == 0.0, f"threads={nt}"


def _rc(s: str) -> str:
    return s.translate(str.maketrans('ACGTNacgtn', 'TGCANtgcan'))[::-1]


def test_blind_smartseq_paired_fallback_and_refusal_controls(tmp_path):
    """Paired Smart-seq libraries where both mates map (>0.40) must resolve to paired_no_cb even if 5' boundary trips."""
    rng = random.Random(8101)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=8101, n_genes=40)
    v = Vernier.from_reference(fa, gtf, n_threads=2)

    # Construct paired full-length Smart-seq where both mates map (>0.80) AND R1 starts at 16-bp shared 5' fragment
    # prefixes followed by variable cleavage positions (triggering _has_5p_droplet_boundary while no real droplet CB exists).
    r1_p, r2_p = tmp_path / "ss2_R1.fq", tmp_path / "ss2_R2.fq"
    # Give 25 genes diverse 16-bp starts; same R2 end pairs with same 16-bp R1 prefix + variable 3' R1 sequence
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for i in range(6000):
            g = rng.randrange(25)
            t = txs[g]
            # R1 starts at pos 0..16 of gene g (so 16-bp 5' agreement when R2 hits same gene!), followed by shifted slice of t
            off1 = rng.randrange(20, 220)
            s1 = t[:16] + t[off1 : off1 + 59]
            off2 = rng.randrange(300, 420)
            s2 = _rc(t[off2 : off2 + 75])
            f1.write(f"@{i}\n{s1}\n+\n{'F'*len(s1)}\n")
            f2.write(f"@{i}\n{s2}\n+\n{'F'*len(s2)}\n")

    chem = v.detect_chemistry([str(r1_p), str(r2_p)])
    assert chem.mode == "paired_no_cb", f"Expected paired_no_cb, got {chem.mode}"
    ad = v.map_and_quantify([str(r1_p), str(r2_p)], allow_unbarcoded=True)
    assert float(ad.X.sum()) > 1000.0

    ft_r1 = tmp_path / "allT_R1.fq"
    with open(ft_r1, "w") as f1:
        for i in range(4000):
            f1.write(f"@{i}\n{'T'*75}\n+\n{'F'*75}\n")
    with pytest.raises(UnresolvedChemistryError):
        v.detect_chemistry([str(ft_r1), str(r2_p)])


def test_constant_quality_rc_and_read_order_invariance(tmp_path):
    """Constant-quality (SRA Lite) libraries must give 0.0 exact diff under reverse complement, read order, and threads."""
    rng = random.Random(5)
    B = "ACGT"
    mut = lambda s, r: "".join(rng.choice([b for b in B if b != c]) if rng.random() < r else c for c in s)
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=5, n_genes=120)
    v = Vernier.from_reference(fa, gtf, n_threads=2)

    own = [mut(t, 0.001) for t in txs]
    other = [mut(t, rng.choice([0.05, 0.07, 0.09, 0.12])) for t in txs]
    w = [1.0 / (1 + g) ** 1.6 if g < 60 else 0.0 for g in range(120)]
    reads = []
    L = 75
    for _ in range(12000):
        t = other[60 + rng.randrange(60)] if rng.random() < 0.15 else own[rng.choices(range(120), w)[0]]
        a = rng.randrange(0, len(t) - L)
        s = mut(t[a : a + L], 0.004)
        reads.append(s if rng.random() < 0.5 else _rc(s))

    def _run(rs, nt=2):
        fq = tmp_path / "flat.fq"
        with open(fq, "w") as f:
            for i, s in enumerate(rs):
                f.write(f"@{i}\n{s}\n+\n{'?'*len(s)}\n")
        v.n_threads = nt
        return v.map_and_quantify([str(fq)], allow_unbarcoded=True)

    o = _run(reads, 2)
    for label, cand in (
        ("rc", _run([_rc(s) for s in reads], 2)),
        ("rev", _run(reads[::-1], 2)),
        ("shuf", _run(random.Random(101).sample(reads, len(reads)), 2)),
        ("t4", _run(reads, 4)),
    ):
        diff = float(np.max(np.abs((o.X - cand.X).toarray())))
        assert diff == 0.0, f"Constant-Q {label} changed X by {diff}"


def test_sra_vs_fastq_quality_calibration_parity_with_duplicates(tmp_path):
    """Paired .sra input (including duplicate copies with different qualities) must match FASTQ bit-for-bit (0.0 diff)."""
    import os, subprocess, sys
    stub_cpp = tmp_path / "vdb_stub.cpp"
    stub_so = tmp_path / "libvdb_stub.so"
    stub_cpp.write_text(r"""
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>
struct Spot { std::string read, qual; std::vector<int32_t> st; std::vector<uint32_t> ln; std::vector<uint8_t> ty; };
struct File { std::vector<Spot> s; bool has_q = false; };
struct Curs { File* f; std::vector<int> col; };
static std::map<std::string, File*> files; static std::mutex mu;
static File* get(const std::string& p) {
    std::lock_guard<std::mutex> g(mu); auto it = files.find(p); if (it != files.end()) return it->second;
    std::ifstream f(p, std::ios::binary); std::string line; std::getline(f, line); if (line.rfind("NCBI.sra", 0) != 0) return nullptr;
    File* o = new File; o->has_q = line.find("Q") != std::string::npos;
    while (std::getline(f, line)) {
        Spot s; size_t bar = line.find('|'); std::string a = line.substr(0, bar), q = bar == std::string::npos ? "" : line.substr(bar + 1);
        size_t p0 = 0; while (true) { size_t e = a.find('\t', p0); std::string x = a.substr(p0, e == std::string::npos ? std::string::npos : e - p0); s.st.push_back(int32_t(s.read.size())); s.ln.push_back(uint32_t(x.size())); s.ty.push_back(1); s.read += x; if (e == std::string::npos) break; p0 = e + 1; }
        for (char c : q) if (c != '\t') s.qual += c;
        o->s.push_back(std::move(s));
    }
    return files[p] = o;
}
extern "C" {
uint32_t VDBManagerMakeRead(const void** m, const void*) { static int x; *m = &x; return 0; }
uint32_t VDBManagerRelease(const void*) { return 0; }
uint32_t VDBManagerOpenDBRead(const void*, const void** db, const void*, const char* fmt, ...) { va_list a; va_start(a, fmt); char b[4096]; vsnprintf(b, sizeof b, fmt, a); va_end(a); *db = get(b); return *db ? 0 : 1; }
uint32_t VDBManagerOpenTableRead(const void*, const void** t, const void*, const char*, ...) { *t = nullptr; return 1; }
uint32_t VDatabaseRelease(const void*) { return 0; }
uint32_t VDatabaseOpenTableRead(const void* db, const void** t, const char*, ...) { *t = db; return 0; }
uint32_t VTableRelease(const void*) { return 0; }
uint32_t VTableCreateCursorRead(const void* t, const void** c) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VTableCreateCachedCursorRead(const void* t, const void** c, size_t) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VCursorRelease(const void* c) { delete (Curs*)c; return 0; }
uint32_t VCursorAddColumn(const void* cc, uint32_t* i, const char* n, ...) { Curs* c = (Curs*)cc; std::string s(n); int k = s.find("READ_START") != s.npos ? 1 : s.find("READ_LEN") != s.npos ? 2 : s.find("READ_TYPE") != s.npos ? 3 : s.find("QUALITY") != s.npos ? 4 : 0; if (k == 4 && !c->f->has_q) return 1; c->col.push_back(k); *i = uint32_t(c->col.size() - 1); return 0; }
uint32_t VCursorOpen(const void*) { return 0; }
uint32_t VCursorIdRange(const void* c, uint32_t, int64_t* f, uint64_t* n) { *f = 1; *n = ((Curs*)c)->f->s.size(); return 0; }
uint32_t VCursorCellDataDirect(const void* cc, int64_t row, uint32_t col, uint32_t* eb, const void** base, uint32_t* boff, uint32_t* len) {
    const Curs* c = (Curs*)cc; if (row < 1 || uint64_t(row) > c->f->s.size()) return 1; const Spot& s = c->f->s[size_t(row - 1)]; if (boff) *boff = 0;
    switch (c->col[col]) { case 0: *eb = 8; *base = s.read.data(); *len = uint32_t(s.read.size()); break; case 1: *eb = 32; *base = s.st.data(); *len = uint32_t(s.st.size()); break; case 2: *eb = 32; *base = s.ln.data(); *len = uint32_t(s.ln.size()); break; case 3: *eb = 8; *base = s.ty.data(); *len = uint32_t(s.ty.size()); break; default: *eb = 8; *base = s.qual.data(); *len = uint32_t(s.qual.size()); }
    return 0; }
}
""")
    subprocess.run(["g++", "-O2", "-std=c++20", "-fPIC", "-shared", str(stub_cpp), "-o", str(stub_so)], check=True)

    fa, gtf, txs = _make_mini_genome(tmp_path, seed=8202, n_genes=100)
    idx_p = tmp_path / "mini.vidx"
    Vernier.from_reference(fa, gtf, n_threads=2, save_index_path=idx_p)

    rng = random.Random(8202)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    mut = lambda s, r: "".join(rng.choice([b for b in B if b != c]) if rng.random() < r else c for c in s)
    own = [mut(t, 0.001) for t in txs]
    other = [mut(t, rng.choice([0.04, 0.06, 0.08])) for t in txs]
    cells = [tag(16) for _ in range(20)]
    w = [1.0 / (1 + g) ** 1.2 if g < 50 else 0.0 for g in range(100)]
    L = 91
    r1_p, r2_p, sra_p = tmp_path / "d_R1.fq", tmp_path / "d_R2.fq", tmp_path / "d.sra"
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2, open(sra_p, "w") as fs:
        fs.write("NCBI.sra Q\n")
        rid = 0
        for _ in range(6000):
            t = other[50 + rng.randrange(50)] if rng.random() < 0.30 else own[rng.choices(range(100), w)[0]]
            a = rng.randrange(0, len(t) - L)
            s = list(t[a : a + L]); q = []
            for i in range(L):
                x = rng.random()
                c = "F" if x > 0.35 * i / L else ("5" if x < 0.12 * i / L else ":")
                e = {"F": 0.003, ":": 0.035, "5": 0.09}[c]
                q.append(c)
                if rng.random() < e:
                    s[i] = rng.choice(B)
            s_str, q_str = "".join(s), "".join(q)
            h = rng.choice(cells) + tag(12)
            for j in range(2):
                qj = q_str if j == 0 else "".join((rng.choice("F:5") if rng.random() < 0.08 else c) for c in q_str)
                f1.write(f"@{rid}\n{h}\n+\n{'F'*28}\n")
                f2.write(f"@{rid}\n{s_str}\n+\n{qj}\n")
                fs.write(f"{h}\t{s_str}|{'F'*28}\t{qj}\n")
                rid += 1

    env = dict(os.environ)
    env["VERNIER_VDB_LIB"] = str(stub_so)
    if "site-packages" not in str(Path(__import__("vernier").__file__).resolve()):
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = r"""
import json, sys, numpy as np
from vernier import Vernier, ChemistrySpec
v = Vernier.load_index(sys.argv[1], n_threads=2)
sp = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0,16)], umi_span=(16,28), cb_len=16, umi_len=12, cdna_median_len=91)
a = v.map_and_quantify([sys.argv[2], sys.argv[3]], chemistry=sp)
b = v.map_and_quantify(sys.argv[4], chemistry=sp)
assert list(a.obs_names) == list(b.obs_names)
d = float(np.max(np.abs((a.X - b.X).toarray())))
sa, sb = a.uns["vernier_mapping_stats"], b.uns["vernier_mapping_stats"]
print(json.dumps({"max_dX": d, "ex_fq": sa.get("quality_excess"), "ex_sra": sb.get("quality_excess"), "ref_fq": sa.get("unlike_genome"), "ref_sra": sb.get("unlike_genome")}))
"""
    res = json.loads(subprocess.check_output([sys.executable, "-c", code, str(idx_p), str(r1_p), str(r2_p), str(sra_p)], env=env, text=True))
    assert res["max_dX"] == 0.0, f".sra differed from FASTQ: {res}"
    assert res["ex_fq"] == res["ex_sra"], f".sra lost quality_excess: {res}"
    assert res["ex_fq"] > 1.01, f"Expected informative quality_excess > 1.01, got {res}"
    assert res["ref_fq"] == res["ref_sra"], f".sra unlike_genome mismatch: {res}"


def test_linked_layout_parse_rejects_damaged_bounds(tmp_path):
    """LinkedLayout::parse must cleanly reject out-of-bounds part spans, bad same_as indices, and truncated consensus."""
    import os, subprocess
    native_dir = Path(__file__).resolve().parents[1] / "src/vernier/_native"
    chk = tmp_path / "chk_parse.cpp"
    exe = tmp_path / "chk_parse"
    chk.write_text(r"""
#include "vernier_linked.hpp"
#include <cstdio>
#include <random>
using namespace vernier;
int main() {
    std::mt19937_64 g(4);
    auto S = [&](int n) { std::string s; for (int i = 0; i < n; ++i) s += "ACGT"[g() % 4]; return s; };
    std::vector<std::string> w[3];
    for (auto& x : w) for (int i = 0; i < 48; ++i) x.push_back(S(8));
    const std::string L1 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", L2 = "ATCCACGTGCTTGAGACTGTGG";
    std::vector<std::array<int, 3>> cell;
    for (int i = 0; i < 60; ++i) cell.push_back({int(g() % 48), int(g() % 48), int(g() % 48)});
    std::vector<std::string> r;
    for (int i = 0; i < 6000; ++i) { auto& k = cell[g() % 60]; r.push_back(S(10) + w[0][k[0]] + L1 + w[1][k[1]] + L2 + w[2][k[2]]); }
    LinkedLayout base;
    if (!base.fit(r, 2)) return 10;
    { LinkedLayout ok; if (!ok.parse(base.dump())) return 11; }
    { LinkedLayout d = base; d.parts[1].wells[0].same_as = 5000000; LinkedLayout m; if (m.parse(d.dump())) return 1; }
    { LinkedLayout d = base; d.parts[1].wells[0].same_as = -5; LinkedLayout m; if (m.parse(d.dump())) return 2; }
    { LinkedLayout d = base; d.parts[2].b += 40; LinkedLayout m; if (m.parse(d.dump())) return 3; }
    { LinkedLayout d = base; d.parts[0].a = -1; LinkedLayout m; if (m.parse(d.dump())) return 4; }
    { LinkedLayout d = base; d.consensus = d.consensus.substr(0, 5); LinkedLayout m; if (m.parse(d.dump())) return 5; }
    { LinkedLayout d = base; d.parts[0].wells[0].seq = "AC"; LinkedLayout m; if (m.parse(d.dump())) return 6; }
    { LinkedLayout d = base; d.ua = 0; d.ub = d.T + 10; LinkedLayout m; if (m.parse(d.dump())) return 7; }
    { LinkedLayout d = base; d.cls[0] = 3; LinkedLayout m; if (!m.parse(d.dump())) return 8; }
    { LinkedLayout d = base; d.cls[0] = 4; LinkedLayout m; if (m.parse(d.dump())) return 9; }
    { LinkedLayout d = base; d.parts[0].wells[0].seq[2] = 'N'; LinkedLayout m; if (m.parse(d.dump())) return 12; }
    { LinkedLayout d = base; d.parts[0].wells[0].count = -5.0; LinkedLayout m; if (m.parse(d.dump())) return 13; }
    { LinkedLayout d = base; d.parts[0].wells[0].count = 0.0; LinkedLayout m; if (m.parse(d.dump())) return 14; }
    return 0;
}
""")
    subprocess.run(["g++", "-O1", "-g", "-std=c++20", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-fopenmp", f"-I{native_dir}", str(chk), "-o", str(exe)], check=True)
    p = subprocess.run([str(exe)], env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0", "OMP_NUM_THREADS": "2"})
    assert p.returncode == 0, f"LinkedLayout::parse accepted damaged layout (case {p.returncode})!"


def test_structured_two_half_scatac_refused_exit3(tmp_path):
    """10x-style two-half (7+9 bp) UMI-free scATAC libraries must be detected as 16+0 and refused with exit 3."""
    from vernier._probe import probe

    rng = random.Random(2100)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    err = lambda s: "".join(rng.choice(B) if rng.random() < 0.003 else c for c in s)
    h7 = [tag(7) for _ in range(250)]
    h9 = [tag(9) for _ in range(2500)]
    for nc in (500, 1500, 5000):
        cells = [rng.choice(h7) + rng.choice(h9) for _ in range(nc)]
        r1_p, r2_p = tmp_path / f"atac_{nc}_R1.fq", tmp_path / f"atac_{nc}_R2.fq"
        with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
            for i in range(12000):
                cb = err(rng.choice(cells))
                g = tag(50)
                f1.write(f"@r{i}\n{cb}\n+\n{'F'*16}\n")
                f2.write(f"@r{i}\n{g}\n+\n{'F'*50}\n")
        pr = probe([str(r1_p), str(r2_p)])
        assert pr["status"] == "atac_or_short_tag_only" and pr["exit_code"] == 3, f"Structured 7+9 scATAC ({nc} cells) leaked: {pr}"
        assert pr["inferred_layout"]["umi_len"] == 0 and pr["inferred_layout"]["cb_len"] == 16


def test_inline_barcode_scatac_refused_without_allow_unbarcoded(tmp_path):
    """Paired scATAC with an inline barcode (16bp CB + 19bp Tn5 ME + genomic) must raise exit 3 unless allow_unbarcoded=True."""
    rng = random.Random(2101)
    B = "ACGT"
    tag = lambda n: "".join(rng.choices(B, k=n))
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=2101, n_genes=50)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    ME = "AGATGTGTATAAGAGACAG"
    cells = [tag(16) for _ in range(300)]
    r1_p, r2_p = tmp_path / "inl_R1.fq", tmp_path / "inl_R2.fq"
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
        for i in range(12000):
            t = rng.choice(txs)
            off = rng.randrange(0, len(t) - 180)
            frag = t[off : off + 180]
            if rng.random() < 0.5:
                frag = _rc(frag)
            r1 = (rng.choice(cells) + ME + frag)[:100]
            r2 = _rc(frag)[:100]
            f1.write(f"@r{i}\n{r1}\n+\n{'F'*100}\n")
            f2.write(f"@r{i}\n{r2}\n+\n{'F'*100}\n")
    with pytest.raises(UnresolvedChemistryError) as ei:
        v.map_and_quantify([str(r1_p), str(r2_p)])
    assert ei.value.exit_code == 3


def test_linked_layout_parse_exhaustive_field_fuzzer_public_and_asan(tmp_path):
    """Mutating indel/sub/ins/every token of a saved split-pool layout must reject cleanly with 0 crashes."""
    import os, subprocess
    rng = random.Random(8601)
    B = "ACGT"
    S = lambda n: "".join(rng.choices(B, k=n))
    fa, gtf, txs = _make_mini_genome(tmp_path, seed=8601, n_genes=35)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    L1, L2 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", "ATCCACGTGCTTGAGAGGCCAGAGCATTCG"
    w = [[S(8) for _ in range(16)] for _ in range(3)]
    cells = [(rng.randrange(16), rng.randrange(16), rng.randrange(16)) for _ in range(120)]
    r1, r2 = tmp_path / "sp_R1.fq", tmp_path / "sp_R2.fq"
    with open(r1, "w") as f1, open(r2, "w") as f2:
        for i in range(10000):
            c = cells[i % len(cells)]
            s1 = S(10) + w[0][c[0]] + L1 + w[1][c[1]] + L2 + w[2][c[2]]
            t = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(t) - 100)
            s2 = t[off : off + 90]
            f1.write(f"@r{i}\n{s1}\n+\n{'F'*len(s1)}\n")
            f2.write(f"@r{i}\n{s2}\n+\n{'F'*len(s2)}\n")
    chem = v.detect_chemistry([str(r1), str(r2)])
    lay = chem.to_dict()
    aspec = lay["anchor_spec"]
    assert aspec.startswith("__LINKED__ ") or aspec.startswith("__LINKED_AS_GIVEN__ ")
    pfx, body = aspec.split(" ", 1)
    toks = body.split()

    # 1. Exhaustive C++ token fuzzer under BOTH -O3 release AND ASan+UBSan -fno-sanitize-recover=all
    fuzz_cpp = tmp_path / "fuzz_lp_r6.cpp"
    fuzz_cpp.write_text(r"""
#include "vernier_linked.hpp"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using namespace vernier;
int main(int argc, char** argv) {
    std::ifstream f(argv[1]);
    std::string body((std::istreambuf_iterator<char>(f)), {});
    LinkedLayout ok;
    if (!ok.parse(body)) return 1;
    std::vector<std::string> toks;
    { std::istringstream is(body); std::string t; while (is >> t) toks.push_back(t); }
    const std::vector<std::string> bad = {"-1e9","-1","0","0.5","1","1.5","5","125.886","1000","1e9","1e308","nan","inf","-inf","N","Z","ACGN",""};
    std::vector<size_t> idxs;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i < 60 || i + 20 >= toks.size() || (i % 7 == 0)) idxs.push_back(i);
    }
    LinkedLayout::Work wk; std::vector<uint8_t> buf; int wl[16], u0 = 0, u1 = 0;
    for (size_t idx : idxs) {
        const std::string saved = toks[idx];
        for (const auto& bv : bad) {
            toks[idx] = bv;
            std::string cand; cand.reserve(body.size() + 32);
            for (size_t k = 0; k < toks.size(); ++k) { if (k) cand.push_back(' '); cand += toks[k]; }
            LinkedLayout test_l;
            if (test_l.parse(cand)) {
                (void)test_l.decode(ok.consensus.data(), int(ok.consensus.size()), wk, buf, wl, u0, u1);
                (void)test_l.decode("ACGT", 4, wk, buf, wl, u0, u1);
                (void)test_l.decode("", 0, wk, buf, wl, u0, u1);
            }
        }
        toks[idx] = saved;
    }
    for (int k = 0; k < 24; ++k) { LinkedLayout tl; (void)tl.parse(body.substr(0, (body.size() * size_t(k)) / 24)); }
    { LinkedLayout tl; if (tl.parse(body + " 12345")) return 2; }
    auto must_reject = [&](size_t idx, const std::string& val) {
        std::vector<std::string> t2 = toks; t2[idx] = val;
        std::string cand; for (size_t k = 0; k < t2.size(); ++k) { if (k) cand.push_back(' '); cand += t2[k]; }
        LinkedLayout tl; return !tl.parse(cand);
    };
    if (!must_reject(7, "125.886")) return 3;
    if (!must_reject(7, "1000")) return 4;
    if (!must_reject(7, "5")) return 5;
    if (!must_reject(7, "-1000")) return 6;
    if (!must_reject(7, "0.2")) return 7;
    if (!must_reject(2, "0.5")) return 8;
    if (!must_reject(8, "0.0")) return 9;
    if (!must_reject(9, "-0.1")) return 10;
    if (!must_reject(6, "1.5")) return 11;
    return 0;
}
""")
    body_f = tmp_path / "body.txt"
    body_f.write_text(body)
    inc = Path(__file__).resolve().parents[1] / "src" / "vernier" / "_native"
    for tag, flags in (("O3", ["-O3", "-std=c++20"]), ("asan", ["-O1", "-g", "-std=c++20", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])):
        exe = tmp_path / f"fuzz_lp_{tag}"
        subprocess.run(["g++", *flags, f"-I{inc}", str(fuzz_cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe), str(body_f)], env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"}, check=True)

    # 2. Public layout_from end-to-end verification in release build: damaged indel/sub/ins raise cleanly (no segfault!)
    for idx, val in ((7, "125.886"), (7, "1000"), (7, "5"), (7, "-1000"), (2, "0.5"), (8, "0.0")):
        t2 = list(toks)
        t2[idx] = val
        bad_lay = json.loads(json.dumps(lay))
        bad_lay["anchor_spec"] = f"{pfx} " + " ".join(t2)
        bp = tmp_path / f"bad_{idx}_{val}.layout.json"
        bp.write_text(json.dumps(bad_lay))
        with pytest.raises(RuntimeError, match="Unreadable linked-barcode layout"):
            v.map_and_quantify([str(r1), str(r2)], layout_from=str(bp))


def test_single_end_sra_vs_fastq_exact_parity(tmp_path, monkeypatch):
    """Single-end FASTQ and single-end .sra over identical reads must produce bit-identical counts & calibration."""
    import subprocess
    rng = random.Random(8602)
    B = "ACGT"
    parts, gtf_lines, txs, pos = [], [], [], 0
    for i in range(40):
        pad = "".join(rng.choices(B, k=300))
        if i >= 32:
            base = list(txs[i - 32])
            for p in rng.sample(range(len(base)), 14):
                base[p] = rng.choice([c for c in B if c != base[p]])
            ex = "".join(base)
        else:
            ex = "".join(rng.choices(B, k=700))
        s0 = pos + len(pad) + 1
        parts.append(pad + ex)
        txs.append(ex)
        pos += len(pad) + len(ex)
        gtf_lines.append(f'c1\tt\texon\t{s0}\t{s0+len(ex)-1}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n')
    fa_p, gtf_p = tmp_path / "g_se.fa", tmp_path / "g_se.gtf"
    fa_p.write_text(">c1\n" + "".join(parts) + "\n")
    gtf_p.write_text("".join(gtf_lines))
    v = Vernier.from_reference(str(fa_p), str(gtf_p), n_threads=2)

    vdb_cpp = tmp_path / "vdb_stub_se.cpp"
    vdb_cpp.write_text(r"""
// Stand-in for libncbi-vdb: serves the columns VERNIER asks for (READ, READ_START, READ_LEN, READ_TYPE, QUALITY) from a plain file.
// As in a real archive, READ and QUALITY hold the whole spot (all segments joined) and READ_START / READ_LEN say where each segment is.
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>
struct Spot { std::string read, qual; std::vector<int32_t> st; std::vector<uint32_t> ln; std::vector<uint8_t> ty; };
struct File { std::vector<Spot> s; bool has_q = false; };
struct Curs { File* f; std::vector<int> col; };
static std::map<std::string, File*> files; static std::mutex mu;
static File* get(const std::string& p) {
    std::lock_guard<std::mutex> g(mu); auto it = files.find(p); if (it != files.end()) return it->second;
    std::ifstream f(p, std::ios::binary); std::string line; std::getline(f, line); if (line.rfind("NCBI.sra", 0) != 0) return nullptr;
    File* o = new File; o->has_q = line.find("Q") != std::string::npos;
    while (std::getline(f, line)) {              // seg1 \t seg2 ... | qual1 \t qual2 ...
        Spot s; size_t bar = line.find('|'); std::string a = line.substr(0, bar), q = bar == std::string::npos ? "" : line.substr(bar + 1);
        size_t p0 = 0; while (true) { size_t e = a.find('\t', p0); std::string x = a.substr(p0, e == std::string::npos ? std::string::npos : e - p0); s.st.push_back(int32_t(s.read.size())); s.ln.push_back(uint32_t(x.size())); s.ty.push_back(1); s.read += x; if (e == std::string::npos) break; p0 = e + 1; }
        for (char c : q) if (c != '\t') s.qual += c;
        o->s.push_back(std::move(s));
    }
    return files[p] = o;
}
extern "C" {
uint32_t VDBManagerMakeRead(const void** m, const void*) { static int x; *m = &x; return 0; }
uint32_t VDBManagerRelease(const void*) { return 0; }
uint32_t VDBManagerOpenDBRead(const void*, const void** db, const void*, const char* fmt, ...) { va_list a; va_start(a, fmt); char b[4096]; vsnprintf(b, sizeof b, fmt, a); va_end(a); *db = get(b); return *db ? 0 : 1; }
uint32_t VDBManagerOpenTableRead(const void*, const void** t, const void*, const char*, ...) { *t = nullptr; return 1; }
uint32_t VDatabaseRelease(const void*) { return 0; }
uint32_t VDatabaseOpenTableRead(const void* db, const void** t, const char*, ...) { *t = db; return 0; }
uint32_t VTableRelease(const void*) { return 0; }
uint32_t VTableCreateCursorRead(const void* t, const void** c) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VTableCreateCachedCursorRead(const void* t, const void** c, size_t) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VCursorRelease(const void* c) { delete (Curs*)c; return 0; }
uint32_t VCursorAddColumn(const void* cc, uint32_t* i, const char* n, ...) { Curs* c = (Curs*)cc; std::string s(n); int k = s.find("READ_START") != s.npos ? 1 : s.find("READ_LEN") != s.npos ? 2 : s.find("READ_TYPE") != s.npos ? 3 : s.find("QUALITY") != s.npos ? 4 : 0; if (k == 4 && !c->f->has_q) return 1; c->col.push_back(k); *i = uint32_t(c->col.size() - 1); return 0; }
uint32_t VCursorOpen(const void*) { return 0; }
uint32_t VCursorIdRange(const void* c, uint32_t, int64_t* f, uint64_t* n) { *f = 1; *n = ((Curs*)c)->f->s.size(); return 0; }
uint32_t VCursorCellDataDirect(const void* cc, int64_t row, uint32_t col, uint32_t* eb, const void** base, uint32_t* boff, uint32_t* len) {
    const Curs* c = (const Curs*)cc; if (row < 1 || uint64_t(row) > c->f->s.size()) return 1; const Spot& s = c->f->s[size_t(row - 1)]; if (boff) *boff = 0;
    switch (c->col[col]) { case 0: *eb = 8; *base = s.read.data(); *len = uint32_t(s.read.size()); break; case 1: *eb = 32; *base = s.st.data(); *len = uint32_t(s.st.size()); break; case 2: *eb = 32; *base = s.ln.data(); *len = uint32_t(s.ln.size()); break; case 3: *eb = 8; *base = s.ty.data(); *len = uint32_t(s.ty.size()); break; default: *eb = 8; *base = s.qual.data(); *len = uint32_t(s.qual.size()); }
    return 0; }
}
""")
    stub_so = tmp_path / "libncbi-vdb.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", str(vdb_cpp), "-o", str(stub_so)], check=True)
    monkeypatch.setenv("VERNIER_VDB_LIB", str(stub_so))

    fq_p = tmp_path / "se_test.fastq"
    sra_p = tmp_path / "se_test.sra"
    with open(fq_p, "w") as f, open(sra_p, "w") as g:
        g.write("NCBI.sra Q\n")
        for i in range(3000):
            t = txs[rng.randrange(len(txs))]
            L = rng.choice([45, 55, 65, 76])
            off = rng.randrange(0, len(t) - L - 2)
            seq = list(t[off : off + L])
            qual = ["F"] * L
            if i % 4 == 0:
                pe = rng.randrange(L)
                seq[pe] = rng.choice([c for c in B if c != seq[pe]])
                qual[pe] = "#"
            if i % 23 == 0:
                for _ in range(7):
                    pe = rng.randrange(L)
                    seq[pe] = rng.choice([c for c in B if c != seq[pe]])
                    qual[pe] = "F"
            ss, qs = "".join(seq), "".join(qual)
            f.write(f"@r{i}\n{ss}\n+\n{qs}\n")
            g.write(f"{ss}|{qs}\n")

    a_fq = v.map_and_quantify([str(fq_p)], allow_unbarcoded=True)
    a_sra = v.map_and_quantify(str(sra_p), allow_unbarcoded=True)
    diff = np.abs((a_fq.X - a_sra.X).toarray())
    assert float(diff.max()) == 0.0, f"Single-end FASTQ vs .sra count diff: max={diff.max()}"
    st_f = a_fq.uns["vernier_mapping_stats"]
    st_s = a_sra.uns["vernier_mapping_stats"]
    assert st_f["unlike_genome"] == st_s["unlike_genome"]
    assert abs(float(st_f["quality_excess"]) - float(st_s["quality_excess"])) < 1e-6
