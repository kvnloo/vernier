"""SRA split-segment join regression tests (inDrops v3 vs pooled SI-TT index hopping)."""
from __future__ import annotations

import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vernier import Vernier
from vernier._probe import probe


def test_sra_sample_index_not_joined_and_indrops_v3_joined(tmp_path):
    """Multi-set SI-GA & pooled SI-TT .sra sample indexes must not split cells, while true split barcodes (inDrops v3) still join."""
    import json, os, shutil, subprocess, sys
    from pathlib import Path
    if shutil.which("g++") is None:
        pytest.skip("g++ not available for stub VDB")
    stub_cpp = tmp_path / "vdb_stub.cpp"
    stub_cpp.write_text('#include <cstdint>\n#include <cstdarg>\n#include <cstdio>\n#include <fstream>\n#include <map>\n#include <mutex>\n#include <string>\n#include <vector>\nstruct Spot { std::string read, qual; std::vector<int32_t> st; std::vector<uint32_t> ln; std::vector<uint8_t> ty; };\nstruct File { std::vector<Spot> s; bool has_q = false; };\nstruct Curs { File* f; std::vector<int> col; };\nstatic std::map<std::string, File*> files; static std::mutex mu;\nstatic File* get(const std::string& p) {\n    std::lock_guard<std::mutex> g(mu); auto it = files.find(p); if (it != files.end()) return it->second;\n    std::ifstream f(p, std::ios::binary); std::string line; std::getline(f, line); if (line.rfind("NCBI.sra", 0) != 0) return nullptr;\n    File* o = new File; o->has_q = line.find("Q") != std::string::npos; std::vector<int> ty; { size_t a = line.find("T="); if (a != std::string::npos) for (size_t i = a + 2; i < line.size(); ++i) if (line[i]==\'0\'||line[i]==\'1\') ty.push_back(line[i]-\'0\'); }\n    while (std::getline(f, line)) {\n        Spot s; size_t bar = line.find(\'|\'); std::string a = line.substr(0, bar), q = bar == std::string::npos ? "" : line.substr(bar + 1);\n        size_t p0 = 0; int seg = 0;\n        while (true) {\n            size_t e = a.find(\'\\t\', p0);\n            std::string x = a.substr(p0, e == std::string::npos ? std::string::npos : e - p0);\n            s.st.push_back(int32_t(s.read.size())); s.ln.push_back(uint32_t(x.size()));\n            s.ty.push_back(size_t(seg) < ty.size() ? uint8_t(ty[seg]) : uint8_t(seg == 0 ? 0 : 1));\n            s.read += x; ++seg;\n            if (e == std::string::npos) break; p0 = e + 1;\n        }\n        for (char c : q) if (c != \'\\t\') s.qual += c;\n        o->s.push_back(std::move(s));\n    }\n    return files[p] = o;\n}\nextern "C" {\nuint32_t VDBManagerMakeRead(const void** m, const void*) { static int x; *m = &x; return 0; }\nuint32_t VDBManagerRelease(const void*) { return 0; }\nuint32_t VDBManagerOpenDBRead(const void*, const void** db, const void*, const char* fmt, ...) { va_list a; va_start(a, fmt); char b[4096]; vsnprintf(b, sizeof b, fmt, a); va_end(a); *db = get(b); return *db ? 0 : 1; }\nuint32_t VDBManagerOpenTableRead(const void*, const void** t, const void*, const char*, ...) { *t = nullptr; return 1; }\nuint32_t VDatabaseRelease(const void*) { return 0; }\nuint32_t VDatabaseOpenTableRead(const void* db, const void** t, const char*, ...) { *t = db; return 0; }\nuint32_t VTableRelease(const void*) { return 0; }\nuint32_t VTableCreateCursorRead(const void* t, const void** c) { *c = new Curs{(File*)t, {}}; return 0; }\nuint32_t VTableCreateCachedCursorRead(const void* t, const void** c, size_t) { *c = new Curs{(File*)t, {}}; return 0; }\nuint32_t VCursorRelease(const void* c) { delete (Curs*)c; return 0; }\nuint32_t VCursorAddColumn(const void* cc, uint32_t* i, const char* n, ...) { Curs* c = (Curs*)cc; std::string s(n); int k = s.find("READ_START") != s.npos ? 1 : s.find("READ_LEN") != s.npos ? 2 : s.find("READ_TYPE") != s.npos ? 3 : s.find("QUALITY") != s.npos ? 4 : 0; if (k == 4 && !c->f->has_q) return 1; c->col.push_back(k); *i = uint32_t(c->col.size() - 1); return 0; }\nuint32_t VCursorOpen(const void*) { return 0; }\nuint32_t VCursorIdRange(const void* c, uint32_t, int64_t* f, uint64_t* n) { *f = 1; *n = ((Curs*)c)->f->s.size(); return 0; }\nuint32_t VCursorCellDataDirect(const void* cc, int64_t row, uint32_t col, uint32_t* eb, const void** base, uint32_t* boff, uint32_t* len) {\n    const Curs* c = (Curs*)cc; if (row < 1 || uint64_t(row) > c->f->s.size()) return 1; const Spot& s = c->f->s[size_t(row - 1)]; if (boff) *boff = 0;\n    switch (c->col[col]) { case 0: *eb = 8; *base = s.read.data(); *len = uint32_t(s.read.size()); break; case 1: *eb = 32; *base = s.st.data(); *len = uint32_t(s.st.size()); break; case 2: *eb = 32; *base = s.ln.data(); *len = uint32_t(s.ln.size()); break; case 3: *eb = 8; *base = s.ty.data(); *len = uint32_t(s.ty.size()); break; default: *eb = 8; *base = s.qual.data(); *len = uint32_t(s.qual.size()); }\n    return 0; }\n}\n')
    stub_so = tmp_path / "libvdb_stub.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", str(stub_cpp), "-o", str(stub_so)], check=True)

    sub = r"""
import json, random, sys, numpy as np
from vernier import Vernier
W = sys.argv[1]
r = random.Random(1); S = lambda n: "".join(r.choices("ACGT", k=n))
g = S(1_200_000); rows = []; ex = []
for i, p in enumerate(range(2000, 1_190_000, 4000)):
    rows.append(f'chr1\tt\texon\t{p+1}\t{p+1200}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n'); ex.append(p)
open(W + "/a.fa", "w").write(">chr1\n" + g + "\n"); open(W + "/a.gtf", "w").write("".join(rows))
v = Vernier.from_reference(W + "/a.fa", W + "/a.gtf", n_threads=2)

def mdiff(a, b):
    assert list(a.obs_names) == list(b.obs_names), f"obs mismatch {a.n_obs} vs {b.n_obs}"
    D = a.X - b.X
    return float(np.abs(D.data).max()) if D.nnz else 0.0

out = {}
# 1. 2-set SI-GA (8 oligos, 5000 cells, leading I1)
sets2 = [["GGTTTACT", "CTAAACGG", "TCGGCGTC", "AACCGTAA"], ["TTTCATGA", "ACGTCCCT", "CGCATGTG", "GAAGGAAC"]]
rr = random.Random(11)
cells = ["".join(rr.choices("ACGT", k=16)) for _ in range(5000)]
with open(W + "/s2_R1.fq", "w") as f1, open(W + "/s2_R2.fq", "w") as f2, open(W + "/s2.sra", "w") as fs:
    fs.write("NCBI.sra Q T=0,0,1\n"); k = 0
    while k < 90000:
        c = rr.randrange(5000); umi = "".join(rr.choices("ACGT", k=12)); p = rr.choice(ex) + rr.randrange(1100); cd = g[p:p+91]
        for _ in range(rr.choice((1, 1, 2, 3))):
            i1 = "".join(b if rr.random() > 0.003 else rr.choice("ACGT") for b in rr.choice(sets2[c % 2]))
            f1.write(f"@{k}\n{cells[c]}{umi}\n+\n{'F'*28}\n"); f2.write(f"@{k}\n{cd}\n+\n{'F'*91}\n")
            fs.write(f"{i1}\t{cells[c]}{umi}\t{cd}|{'F'*8}\t{'F'*28}\t{'F'*91}\n"); k += 1
afq = v.map_and_quantify([W + "/s2_R1.fq", W + "/s2_R2.fq"]); asra = v.map_and_quantify(W + "/s2.sra")
out["siga2"] = {"n_obs": int(asra.n_obs), "fq_obs": int(afq.n_obs), "diff": mdiff(afq, asra)}

# 2. 12-sample unbalanced multi-oligo last-read labelled biological
rr = random.Random(22)
cells = ["".join(rr.choices("ACGT", k=16)) for _ in range(2428)]
s12 = [["".join(rr.choices("ACGT", k=8)) for _ in range(4)] for _ in range(12)]
with open(W + "/s12_R1.fq", "w") as f1, open(W + "/s12_R2.fq", "w") as f2, open(W + "/s12.sra", "w") as fs:
    fs.write("NCBI.sra Q T=0,1,1\n"); k = 0
    while k < 80000:
        c = rr.randrange(2428); umi = "".join(rr.choices("ACGT", k=12)); p = rr.choice(ex) + rr.randrange(1100); cd = g[p:p+91]
        for _ in range(rr.choice((1, 1, 2, 3))):
            i1 = rr.choices(s12[c % 12], weights=(5, 3, 2, 1), k=1)[0]
            f1.write(f"@{k}\n{cells[c]}{umi}\n+\n{'F'*28}\n"); f2.write(f"@{k}\n{cd}\n+\n{'F'*91}\n")
            fs.write(f"{cells[c]}{umi}\t{cd}\t{i1}|{'F'*28}\t{'F'*91}\t{'F'*8}\n"); k += 1
afq = v.map_and_quantify([W + "/s12_R1.fq", W + "/s12_R2.fq"]); asra = v.map_and_quantify(W + "/s12.sra")
out["s12_last"] = {"n_obs": int(asra.n_obs), "fq_obs": int(afq.n_obs), "diff": mdiff(afq, asra)}

# 3. 12-sample single-oligo SI-TT last-read labelled biological
rr = random.Random(33)
cells = ["".join(rr.choices("ACGT", k=16)) for _ in range(2500)]
tt12 = ["".join(rr.choices("ACGT", k=10)) for _ in range(12)]
with open(W + "/tt12_R1.fq", "w") as f1, open(W + "/tt12_R2.fq", "w") as f2, open(W + "/tt12.sra", "w") as fs:
    fs.write("NCBI.sra Q T=0,1,1\n"); k = 0
    while k < 80000:
        c = rr.randrange(2500); umi = "".join(rr.choices("ACGT", k=12)); p = rr.choice(ex) + rr.randrange(1100); cd = g[p:p+91]
        for _ in range(rr.choice((1, 1, 2, 3))):
            i1 = tt12[c % 12]
            f1.write(f"@{k}\n{cells[c]}{umi}\n+\n{'F'*28}\n"); f2.write(f"@{k}\n{cd}\n+\n{'F'*91}\n")
            fs.write(f"{cells[c]}{umi}\t{cd}\t{i1}|{'F'*28}\t{'F'*91}\t{'F'*10}\n"); k += 1
afq = v.map_and_quantify([W + "/tt12_R1.fq", W + "/tt12_R2.fq"]); asra = v.map_and_quantify(W + "/tt12.sra")
out["sitt12"] = {"n_obs": int(asra.n_obs), "fq_obs": int(afq.n_obs), "diff": mdiff(afq, asra)}

# 4. 4-segment inDrops v3 (CB1 8bp + CB2 8bp + UMI 6bp + 1-oligo sample index 8bp)
rr = random.Random(44)
cb1 = ["".join(rr.choices("ACGT", k=8)) for _ in range(384)]
cb2 = ["".join(rr.choices("ACGT", k=8)) for _ in range(384)]
pairs_id = list({(rr.choice(cb1), rr.choice(cb2)) for _ in range(2200)})[:1800]
ind_rows = []
while len(ind_rows) < 80000:
    b1, b2 = rr.choice(pairs_id); umi = "".join(rr.choices("ACGT", k=6)); p = rr.choice(ex) + rr.randrange(1100); cd = g[p:p+61]
    for _ in range(rr.choice((1, 2, 3))):
        ind_rows.append((b1, b2, umi, cd))
rr.shuffle(ind_rows)
with open(W + "/ind_R1.fq", "w") as f1, open(W + "/ind_R2.fq", "w") as f2, open(W + "/ind.sra", "w") as fs:
    fs.write("NCBI.sra Q T=1,0,0,0\n")
    for k, (b1, b2, umi, cd) in enumerate(ind_rows):
        f1.write(f"@{k}\n{b1}{b2}{umi}\n+\n{'F'*22}\n"); f2.write(f"@{k}\n{cd}\n+\n{'F'*61}\n")
        fs.write(f"{cd}\t{b1}\tGGTTTACT\t{b2}{umi}|{'F'*61}\t{'F'*8}\t{'F'*8}\t{'F'*14}\n")
afq = v.map_and_quantify([W + "/ind_R1.fq", W + "/ind_R2.fq"]); asra = v.map_and_quantify(W + "/ind.sra")
out["indrops_v3"] = {"n_obs": int(asra.n_obs), "fq_obs": int(afq.n_obs), "diff": mdiff(afq, asra), "cb": asra.uns["vernier_chemistry"]["cb_spans"]}
# 5. Optical-duplicate patterned-flowcell 4-set SI-GA (adjacent pairs share identical I1, far copies differ!)
rr = random.Random(55)
cells = ["".join(rr.choices("ACGT", k=16)) for _ in range(4000)]
sets4 = [
    ["GGTTTACT", "CTAAACGG", "TCGGCGTC", "AACCGTAA"],
    ["TTTCATGA", "ACGTCCCT", "CGCATGTG", "GAAGGAAC"],
    ["CAGTACTG", "AGTAGTCT", "GCAGTAGA", "TTCCCGAC"],
    ["TATGATTC", "CCCACAGT", "ATGCTGAA", "GGATGCCG"],
]
mols = []
for _ in range(25000):
    c = rr.randrange(4000); umi = "".join(rr.choices("ACGT", k=12)); p = rr.choice(ex) + rr.randrange(1100)
    mols.append((c, umi, g[p:p+91]))
with open(W + "/opt_R1.fq", "w") as f1, open(W + "/opt_R2.fq", "w") as f2, open(W + "/opt.sra", "w") as fs:
    fs.write("NCBI.sra Q T=0,0,1\n"); k = 0
    for pass_i in range(2):
        for c, umi, cd in mols:
            i1 = rr.choice(sets4[c % 4])
            # Emit an adjacent optical duplicate sharing the EXACT same I1 oligo!
            for _ in range(2 if pass_i == 0 else 1):
                f1.write(f"@{k}\n{cells[c]}{umi}\n+\n{'F'*28}\n"); f2.write(f"@{k}\n{cd}\n+\n{'F'*91}\n")
                fs.write(f"{i1}\t{cells[c]}{umi}\t{cd}|{'F'*8}\t{'F'*28}\t{'F'*91}\n"); k += 1
afq = v.map_and_quantify([W + "/opt_R1.fq", W + "/opt_R2.fq"]); asra = v.map_and_quantify(W + "/opt.sra")
out["siga4_optical_dup"] = {"n_obs": int(asra.n_obs), "fq_obs": int(afq.n_obs), "diff": mdiff(afq, asra)}
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["VERNIER_VDB_LIB"] = str(stub_so)
    if "site-packages" not in str(Path(__import__("vernier").__file__).resolve()):
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    res = json.loads(subprocess.check_output([sys.executable, "-c", sub, str(tmp_path)], env=env, text=True))
    for k in ("siga2", "s12_last", "sitt12", "indrops_v3", "siga4_optical_dup"):
        assert res[k]["diff"] == 0.0 and res[k]["n_obs"] == res[k]["fq_obs"], res
    assert res["indrops_v3"]["cb"] == [[0, 16]], res



def _build_test_vdb_stub(tmp_path: Path) -> Path:
    import shutil
    cpp = tmp_path / "vdb_stub_r3.cpp"
    so = tmp_path / "libvdb_stub_r3.so"
    if so.exists():
        return so
    cpp.write_text(r"""
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
struct Spot { std::string read, qual; std::vector<int32_t> st; std::vector<uint32_t> ln; std::vector<uint8_t> ty; };
struct File { std::vector<Spot> spots; };
struct Curs { File* f; std::vector<int> col; };
static std::map<std::string, File*> files;
static std::mutex mu;
static File* get_f(const std::string& path) {
    std::lock_guard<std::mutex> g(mu);
    auto it = files.find(path);
    if (it != files.end()) return it->second;
    std::ifstream in(path);
    if (!in) return nullptr;
    std::string hdr;
    if (!std::getline(in, hdr) || hdr.rfind("NCBI.sra", 0) != 0) return nullptr;
    std::vector<uint8_t> tys;
    size_t tp = hdr.find("T=");
    if (tp != std::string::npos) {
        std::istringstream is(hdr.substr(tp + 2));
        std::string tok;
        while (std::getline(is, tok, ',')) tys.push_back(uint8_t(std::atoi(tok.c_str())));
    }
    File* o = new File;
    std::string ln;
    while (std::getline(in, ln)) {
        if (ln.empty()) continue;
        size_t bar = ln.find('|');
        std::string seqs = (bar == std::string::npos) ? ln : ln.substr(0, bar);
        std::string quals = (bar == std::string::npos) ? "" : ln.substr(bar + 1);
        Spot s;
        size_t p = 0, idx = 0;
        while (true) {
            size_t t = seqs.find('\t', p);
            std::string seg = (t == std::string::npos) ? seqs.substr(p) : seqs.substr(p, t - p);
            s.st.push_back(int32_t(s.read.size()));
            s.ln.push_back(uint32_t(seg.size()));
            s.ty.push_back(idx < tys.size() ? tys[idx] : 1);
            s.read += seg;
            if (t == std::string::npos) break;
            p = t + 1; ++idx;
        }
        if (!quals.empty()) {
            size_t qp = 0;
            while (true) {
                size_t t = quals.find('\t', qp);
                std::string qs = (t == std::string::npos) ? quals.substr(qp) : quals.substr(qp, t - qp);
                for (char c : qs) s.qual.push_back(char(int(c) - 33));
                if (t == std::string::npos) break;
                qp = t + 1;
            }
        }
        if (s.qual.size() != s.read.size()) s.qual.assign(s.read.size(), char(37));
        o->spots.push_back(std::move(s));
    }
    return files[path] = o;
}
extern "C" {
uint32_t VDBManagerMakeRead(const void** m, const void*) { static int x; *m = &x; return 0; }
uint32_t VDBManagerRelease(const void*) { return 0; }
uint32_t VDBManagerOpenDBRead(const void*, const void** db, const void*, const char* fmt, ...) {
    va_list a; va_start(a, fmt); char b[4096]; vsnprintf(b, sizeof b, fmt, a); va_end(a);
    *db = get_f(b); return *db ? 0 : 1;
}
uint32_t VDBManagerOpenTableRead(const void*, const void** t, const void*, const char*, ...) { *t = nullptr; return 1; }
uint32_t VDatabaseRelease(const void*) { return 0; }
uint32_t VDatabaseOpenTableRead(const void* db, const void** t, const char*, ...) { *t = db; return 0; }
uint32_t VTableRelease(const void*) { return 0; }
uint32_t VTableCreateCursorRead(const void* t, const void** c) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VTableCreateCachedCursorRead(const void* t, const void** c, size_t) { *c = new Curs{(File*)t, {}}; return 0; }
uint32_t VCursorRelease(const void* c) { delete (Curs*)c; return 0; }
uint32_t VCursorAddColumn(const void* cc, uint32_t* i, const char* n, ...) {
    Curs* c = (Curs*)cc; std::string s(n);
    int k = s.find("READ_START") != s.npos ? 1 : s.find("READ_LEN") != s.npos ? 2 : s.find("READ_TYPE") != s.npos ? 3 : s.find("QUALITY") != s.npos ? 4 : 0;
    c->col.push_back(k); *i = uint32_t(c->col.size() - 1); return 0;
}
uint32_t VCursorOpen(const void*) { return 0; }
uint32_t VCursorIdRange(const void* c, uint32_t, int64_t* f, uint64_t* n) { *f = 1; *n = ((Curs*)c)->f->spots.size(); return 0; }
uint32_t VCursorCellDataDirect(const void* cc, int64_t row, uint32_t col, uint32_t* eb, const void** base, uint32_t* boff, uint32_t* len) {
    Curs* c = (Curs*)cc; if (row < 1 || size_t(row) > c->f->spots.size()) return 1;
    const Spot& s = c->f->spots[size_t(row - 1)]; if (boff) *boff = 0;
    switch (c->col[col]) {
        case 0: *eb = 8; *base = s.read.data(); *len = uint32_t(s.read.size()); break;
        case 1: *eb = 32; *base = s.st.data(); *len = uint32_t(s.st.size()); break;
        case 2: *eb = 32; *base = s.ln.data(); *len = uint32_t(s.ln.size()); break;
        case 3: *eb = 8; *base = s.ty.data(); *len = uint32_t(s.ty.size()); break;
        default: *eb = 8; *base = s.qual.data(); *len = uint32_t(s.qual.size()); break;
    }
    return 0;
}
}
""")
    cxx = shutil.which("g++") or shutil.which("clang++")
    subprocess.run([cxx, "-O2", "-std=c++20", "-fPIC", "-shared", str(cpp), "-o", str(so)], check=True)
    return so

def test_sra_sitt_index_error_and_hopping_not_joined(tmp_path):
    """B2 regression: 12-sample pooled SI-TT with realistic 0.65% base error or 0.36% error + 2% hopping must NOT join I1/I2."""
    import numpy as np
    import vernier
    from vernier import Vernier

    vdb_so = _build_test_vdb_stub(tmp_path)
    rng = random.Random(21)
    def seq(n): return "".join(rng.choices("ACGT", k=n))
    genome = seq(400_000)
    exons, gtf_lines = [], []
    for i, pos in enumerate(range(1000, 390_000, 3000)):
        gtf_lines.append(f'chr1\tt\texon\t{pos + 1}\t{pos + 1200}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n')
        exons.append(pos)
    fa, gtf = tmp_path / "g.fa", tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{genome}\n")
    gtf.write_text("".join(gtf_lines))
    idx_path = tmp_path / "g.vidx"
    Vernier.from_reference(str(fa), str(gtf), save_index_path=str(idx_path), n_threads=2)

    for tag, err_rate, hop_rate in (("err065", 0.0065, 0.0), ("err036_hop02", 0.0036, 0.02)):
        rr = random.Random(21 if err_rate > 0.005 else 23)
        def mk(n): return "".join(rr.choices("ACGT", k=n))
        def mut(x):
            return "".join(b if rr.random() >= err_rate else rr.choice([c for c in "ACGT" if c != b]) for b in x)
        cells = [mk(16) for _ in range(1200)]
        i7 = [mk(10) for _ in range(12)]
        i5 = [mk(10) for _ in range(12)]
        recs = []
        while len(recs) < 70_000:
            c = rr.randrange(len(cells))
            umi = mk(12)
            p = rr.choice(exons) + rr.randrange(1050)
            cd = genome[p:p + 91]
            for _ in range(rr.choice((1, 1, 2, 3))):
                s = c % 12
                if hop_rate and rr.random() < hop_rate:
                    s = rr.randrange(12)
                recs.append((mut(i7[s]), mut(i5[s]), cells[c] + umi, cd))
        rr.shuffle(recs)
        r1 = tmp_path / f"{tag}_R1.fq"
        r2 = tmp_path / f"{tag}_R2.fq"
        sra = tmp_path / f"{tag}.sra"
        with r1.open("w") as f1, r2.open("w") as f2, sra.open("w") as fs:
            fs.write("NCBI.sra Q T=0,0,0,1\n")
            for k, (a, b, t, cd) in enumerate(recs):
                f1.write(f"@{k}\n{t}\n+\n{'F'*28}\n")
                f2.write(f"@{k}\n{cd}\n+\n{'F'*91}\n")
                fs.write(f"{a}\t{b}\t{t}\t{cd}|{'F'*10}\t{'F'*10}\t{'F'*28}\t{'F'*91}\n")
        sub = (
            "import json, sys, numpy as np\n"
            "from vernier import Vernier\n"
            "v = Vernier.load_index(sys.argv[1], n_threads=2)\n"
            "A = v.map_and_quantify([sys.argv[2], sys.argv[3]])\n"
            "B = v.map_and_quantify(sys.argv[4])\n"
            "same = list(A.obs_names) == list(B.obs_names)\n"
            "D = (A.X - B.X) if same else None\n"
            "md = (float(np.abs(D.data).max()) if D.nnz else 0.0) if same else -1.0\n"
            "c = B.uns['vernier_chemistry']\n"
            "print(json.dumps({'same': same, 'n_fq': A.n_obs, 'n_sra': B.n_obs, 'md': md, 'cb': c['cb_spans'], 'umi': c['umi_span']}))\n"
        )
        env = {**os.environ, "VERNIER_VDB_LIB": str(vdb_so), "PYTHONPATH": str(Path(vernier.__file__).resolve().parent.parent)}
        res = json.loads(subprocess.check_output([sys.executable, "-c", sub, str(idx_path), str(r1), str(r2), str(sra)], env=env, text=True))
        assert res["same"] and res["md"] == 0.0, f"{tag} split cells: {res}"
        assert res["cb"] == [[0, 16]] and res["umi"] == [16, 28], f"{tag} wrong layout: {res}"


def test_sra_indrops_v3_with_nextera_adapter_readthrough_joined(tmp_path):
    """B1 regression: inDrops v3 contaminated with shifted Nextera-style adapter read-through must still join CB1+CB2 without joining pooled I1."""
    import vernier

    vdb_so = _build_test_vdb_stub(tmp_path)
    rr = random.Random(77)
    def mk(n): return "".join(rr.choices("ACGT", k=n))
    cb1_pool = [mk(8) for _ in range(384)]
    cb2_pool = [mk(8) for _ in range(384)]
    i1_pool = [mk(8) for _ in range(16)]
    cells = [(rr.choice(cb1_pool), rr.choice(cb2_pool), rr.randrange(16)) for _ in range(3000)]
    genes = [mk(120) for _ in range(400)]
    adapter = "CTGTCTCTTATACACATCTCCGAGCCCACGAGAC"
    rc_tbl = str.maketrans("ACGT", "TGCA")
    recs = []
    # 45,000 real molecules (1-2 copies) + 15,000 shifted Nextera read-through dimers!
    while len(recs) < 45_000:
        c1, c2, s = rr.choice(cells)
        umi = mk(6)
        g = rr.choice(genes)
        p = rr.randrange(50)
        cd = g[p:p + 61]
        for _ in range(rr.choice((1, 1, 2))):
            recs.append((cd, c1, i1_pool[s], c2 + umi))
    dimer_inserts = [mk(rr.randint(2, 10)) for _ in range(25)]
    for _ in range(15_000):
        ins = rr.choice(dimer_inserts)
        c1, _, s = rr.choice(cells)
        tech_dim = (ins.translate(rc_tbl)[::-1] + adapter)[:14]
        cd_dim = (ins + adapter + mk(30))[:61]
        recs.append((cd_dim, c1, i1_pool[s], tech_dim))
    rr.shuffle(recs)
    sra = tmp_path / "indrops_nextera.sra"
    with sra.open("w") as fs:
        fs.write("NCBI.sra Q T=1,0,0,0\n")
        for cd, c1, i1, t in recs:
            fs.write(f"{cd}\t{c1}\t{i1}\t{t}|{'F'*61}\t{'F'*8}\t{'F'*8}\t{'F'*14}\n")
    sub = (
        "import json, sys\n"
        "from vernier._probe import probe\n"
        "q = probe([sys.argv[1]])\n"
        "print(json.dumps({'status': q['status'], 'cb': q['inferred_layout']['cb_spans'], "
        "'umi': q['inferred_layout']['umi_span'], 'sel': [s['selected'] for s in q['sra_segments']]}))\n"
    )
    env = {**os.environ, "VERNIER_VDB_LIB": str(vdb_so), "PYTHONPATH": str(Path(vernier.__file__).resolve().parent.parent)}
    res = json.loads(subprocess.check_output([sys.executable, "-c", sub, str(sra)], env=env, text=True))
    assert res["sel"] == [True, True, False, True], f"Wrong segments selected: {res}"
    assert res["cb"] == [[0, 16]] and res["umi"] == [16, 22], f"Wrong joined layout: {res}"


def test_sra_small_archive_40k_optical_dups_not_joined(tmp_path):
    """NB3 regression: small (<= 40,000-spot) 4-set SI-GA archive with adjacent optical duplicates must NOT join I1."""
    import vernier

    vdb_so = _build_test_vdb_stub(tmp_path)
    rr = random.Random(91)
    def mk(n): return "".join(rr.choices("ACGT", k=n))
    cells = [mk(16) for _ in range(1500)]
    sets = [[mk(8) for _ in range(4)] for _ in range(4)]
    genes = [mk(120) for _ in range(300)]
    recs = []
    while len(recs) < 30_000:
        c = rr.randrange(len(cells))
        umi = mk(12)
        g = rr.choice(genes)
        p = rr.randrange(25)
        cd = g[p:p + 91]
        ol = rr.choice(sets[c % 4])
        # Emit bursts of 2-4 adjacent optical duplicates carrying the exact same I1 oligo!
        n_opt = rr.choice((1, 1, 2, 3, 4))
        for _ in range(n_opt):
            recs.append((ol, cells[c] + umi, cd))
    sra = tmp_path / "small30k_optdup.sra"
    with sra.open("w") as fs:
        fs.write("NCBI.sra Q T=0,0,1\n")
        for ol, t, cd in recs[:30_000]:
            fs.write(f"{ol}\t{t}\t{cd}|{'F'*8}\t{'F'*28}\t{'F'*91}\n")
    sub = (
        "import json, sys\n"
        "from vernier._probe import probe\n"
        "q = probe([sys.argv[1]])\n"
        "print(json.dumps({'status': q['status'], 'cb': q['inferred_layout']['cb_spans'], "
        "'umi': q['inferred_layout']['umi_span'], 'sel': [s['selected'] for s in q['sra_segments']]}))\n"
    )
    env = {**os.environ, "VERNIER_VDB_LIB": str(vdb_so), "PYTHONPATH": str(Path(vernier.__file__).resolve().parent.parent)}
    res = json.loads(subprocess.check_output([sys.executable, "-c", sub, str(sra)], env=env, text=True))
    assert res["sel"] == [False, True, True], f"Optical dups in 30k archive falsely joined I1: {res}"
    assert res["cb"] == [[0, 16]] and res["umi"] == [16, 28], f"Wrong layout on 30k archive: {res}"
