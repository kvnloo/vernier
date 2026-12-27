"""The fast kernels, the parallel gzip reader and the read cache must give the reference code's answers, bit for bit."""
from __future__ import annotations

import gzip
import os
import random
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

import vernier
from vernier import ChemistrySpec, Vernier

NATIVE_SRC = Path(vernier.__file__).parent / "_native"
NATIVE_TESTS = Path(__file__).parent / "native"
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
SPEC = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)


@pytest.mark.skipif(CXX is None, reason="no C++ compiler")
@pytest.mark.parametrize("program, args", [("fuzz_kernels", ["11", "40000"]), ("fuzz_gzip", ["12", "60"]), ("check_draws", []), ("check_weight_products", []), ("check_partner_lbf_race", [])])
def test_fast_code_matches_the_reference(tmp_path, program, args):
    exe = tmp_path / program
    import sys as _sys
    extra_inc, extra_lib = [], []
    for base in (Path(_sys.prefix), Path(CXX).resolve().parent.parent):
        if (base / "include" / "zlib.h").exists():
            extra_inc.append(f"-I{base / 'include'}")
        if (base / "lib").exists():
            extra_lib.extend([f"-L{base / 'lib'}", f"-Wl,-rpath,{base / 'lib'}"])
    cmd = [CXX, "-O2", "-std=c++20", "-fopenmp", f"-I{NATIVE_SRC}", *extra_inc, str(NATIVE_TESTS / f"{program}.cpp"), "-o", str(exe), *extra_lib, "-lz", "-ldl", "-pthread"]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode != 0 and "fopenmp" in built.stderr:
        pytest.skip("compiler without OpenMP")
    assert built.returncode == 0, built.stderr[-2000:]
    run = subprocess.run([str(exe), *args], capture_output=True, text=True, env={**os.environ, "TMPDIR": str(tmp_path), "OMP_NUM_THREADS": "2"})
    assert run.returncode == 0, run.stdout[-2000:]


def _dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def _library(tmp_path: Path):
    rng = random.Random(23)
    chrom = list(_dna(rng, 60000))
    chrom[2500:2502], chrom[5998:6000] = "GT", "AG"
    chrom = "".join(chrom)
    fa, gt = tmp_path / "ref.fa", tmp_path / "ref.gtf"
    fa.write_text(f">chr1\n{chrom}\n")
    ex = 'chr1\tsim\texon\t{}\t{}\t.\t{}\t.\tgene_id "{}"; gene_name "{}"; transcript_id "T{}";\n'
    gt.write_text(ex.format(2001, 2500, "+", "A", "A", "A") + ex.format(6001, 6500, "+", "A", "A", "A") + "".join(ex.format(p + 1, p + 900, "+", f"B{p}", f"B{p}", f"B{p}") for p in range(9000, 50000, 3000)))
    inserts = [chrom[2500 - o : 2500] + chrom[6000 : 6000 + 90 - o] for o in range(20, 70, 3)]
    inserts += [chrom[p : p + 90] for p in rng.choices(range(9000, 50000), k=300)]
    inserts += [_dna(rng, 90) for _ in range(20)]
    cells = [_dna(rng, 16) for _ in range(25)]
    r1, r2 = [], []
    for i in range(9000):  # every insert many times, now and then with an error
        s = list(rng.choice(inserts))
        if rng.random() < 0.3:
            s[rng.randrange(90)] = rng.choice("ACGTN")
        r1.append(f"@q{i}\n{rng.choice(cells) + _dna(rng, 12)}\n+\n{'F' * 28}\n")
        r2.append(f"@q{i}\n{''.join(s)}\n+\n{'F' * 90}\n")
    return fa, gt, "".join(r1).encode(), "".join(r2).encode()


def _same(a, b):
    assert list(a.obs_names) == list(b.obs_names) and list(a.var_names) == list(b.var_names)
    for x, y in [(a.X, b.X)] + [(a.layers[k], b.layers[k]) for k in a.layers]:
        assert np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices) and np.array_equal(x.data, y.data)
    for k in ("n_reads", "n_umis", "p_cell"):
        assert np.array_equal(a.obs[k].values, b.obs[k].values)


def _members(data: bytes, size: int, level: int, sync: bool) -> bytes:
    out = b""
    for i in range(0, len(data), size):
        c = zlib.compressobj(level, zlib.DEFLATED, 31)
        part = data[i : i + size]
        out += c.compress(part[: len(part) // 2]) + (c.flush(zlib.Z_SYNC_FLUSH) if sync else b"") + c.compress(part[len(part) // 2 :]) + c.flush()
    return out


def _bgzf(data: bytes) -> bytes:
    out = b""
    for part in [data[i : i + 65000] for i in range(0, len(data), 65000)] + [b""]:
        c = zlib.compressobj(6, zlib.DEFLATED, -15)
        d = c.compress(part) + c.flush()
        out += b"\x1f\x8b\x08\x04\0\0\0\0\0\xff\x06\0BC\x02\0" + struct.pack("<H", len(d) + 25) + d + struct.pack("<II", zlib.crc32(part), len(part))
    return out


def test_input_layout_threads_and_read_cache_do_not_change_the_counts(tmp_path):
    fa, gt, r1, r2 = _library(tmp_path)
    v = Vernier.from_reference(fa, gt, n_threads=2)
    layouts = {
        "plain": lambda d: d,
        "one_member": lambda d: gzip.compress(d, 6),
        "many_members": lambda d: _members(d, 100_001, 4, False),
        "sync_flushed": lambda d: _members(d, 500_000, 1, True),
        "bgzf": _bgzf,
    }
    ref = None
    for name, pack in layouts.items():
        p1, p2 = tmp_path / f"{name}_R1.fq", tmp_path / f"{name}_R2.fq"
        p1.write_bytes(pack(r1))
        p2.write_bytes(pack(r2))
        for nt in (1, 4):
            v.n_threads = nt
            got = v.map_and_quantify(([str(p1)], [str(p2)]), chemistry=SPEC)
            if ref is None:
                ref = got
                assert ref.X.nnz > 0 and ref.uns["vernier_mapping_stats"]["total_reads"] == 9000
            _same(ref, got)
    # A SAM file needs every read aligned, so this run does not use the cache of finished reads.
    _same(ref, v.map_and_quantify(([str(p1)], [str(p2)]), chemistry=SPEC, out_sam=str(tmp_path / "o.sam")))


@pytest.mark.parametrize("cut", [0.35, 0.8, 0.999])
def test_truncated_gzip_is_an_error(tmp_path, cut):
    fa, gt, r1, r2 = _library(tmp_path)
    v = Vernier.from_reference(fa, gt, n_threads=2)
    g1, g2 = gzip.compress(r1, 6), gzip.compress(r2, 6)
    (tmp_path / "a_R1.fq.gz").write_bytes(g1)
    (tmp_path / "a_R2.fq.gz").write_bytes(g2[: int(len(g2) * cut)])
    v.n_threads = 4
    with pytest.raises(RuntimeError, match="[Tt]runcated|desync"):
        v.map_and_quantify(([str(tmp_path / "a_R1.fq.gz")], [str(tmp_path / "a_R2.fq.gz")]), chemistry=SPEC)


def test_early_import_thread_is_non_daemon_and_early_failure_exits_cleanly(tmp_path: Path):
    """Failing early during map_and_quantify must never segfault or hang on interpreter exit."""
    import inspect, sys
    from vernier import _native_bridge

    src = inspect.getsource(_native_bridge.import_output_libraries_early)
    assert "daemon=False" in src and "daemon=True" not in src

    fa = tmp_path / "g.fa"; gtf = tmp_path / "g.gtf"
    seq = "ACGTACGTTAGCTAGCATCGATCGATCGATCG" * 20
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text(
        'chr1\tt\tgene\t1\t600\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'chr1\tt\ttranscript\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    idx_p = tmp_path / "g.vidx"
    Vernier.from_reference(fa, gtf, n_threads=2).index.save(idx_p)
    bad1, bad2 = tmp_path / "bad1.fq", tmp_path / "bad2.fq"
    bad1.write_text("@r1\n" + "A" * 28 + "\n+\n" + "I" * 28 + "\n@r2\nACGT\n")
    bad2.write_text("@r1\n" + seq[:60] + "\n+\n" + "I" * 60 + "\n@r2\nACGT\n")

    code = (
        "from vernier import Vernier\n"
        "from vernier.chemistry import ChemistrySpec\n"
        f"v = Vernier.load_index({str(idx_p)!r}, n_threads=2)\n"
        "sp = ChemistrySpec(mode='standard_droplet', cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28))\n"
        f"try: v.map_and_quantify([{str(bad1)!r}, {str(bad2)!r}], chemistry=sp)\n"
        "except RuntimeError: pass\n"
    )
    for _ in range(15):
        cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
        assert cp.returncode == 0, f"Abnormal exit rc={cp.returncode} stderr={cp.stderr[-400:]}"


def test_unstranded_overhang_rescue_uses_two_strand_intron_bound(tmp_path: Path):
    """When protocol_strand='unstranded' (req_st == 0), de-novo overhang rescue must bound the
    intron length using max(fwd_pwm_ub, rev_pwm_ub) so junctions whose reverse-strand PWM outscores
    the forward-strand PWM are not skipped by max_paying_intron."""
    import random
    from vernier.chemistry import ChemistrySpec

    rng = random.Random(20260702)
    chrom = list("".join(rng.choice("ACGT") for _ in range(90000)))
    gtf_lines = []
    pos = 200
    for k in range(12):
        ilen = 20000 if k >= 10 else 500
        e1s = pos
        d = e1s + 80
        a = d + ilen
        e2e = a + 80
        pos = e2e + 80
        chrom[d - 3 : d + 6] = list("CAGGT" + "".join(rng.choice("AAGT") for _ in range(4)))
        chrom[a - 20 : a + 3] = [rng.choice("TTTTCCCAG") for _ in range(18)] + list("AGGGA")
        gtf_lines.append(f'chr1\tt\tgene\t{e1s+1}\t{e2e}\t.\t+\t.\tgene_id "TR{k}"; gene_name "TR{k}";\n')
        gtf_lines.append(f'chr1\tt\ttranscript\t{e1s+1}\t{e2e}\t.\t+\t.\tgene_id "TR{k}"; transcript_id "TT{k}";\n')
        gtf_lines.append(f'chr1\tt\texon\t{e1s+1}\t{d}\t.\t+\t.\tgene_id "TR{k}"; transcript_id "TT{k}";\n')
        gtf_lines.append(f'chr1\tt\texon\t{a+1}\t{e2e}\t.\t+\t.\tgene_id "TR{k}"; transcript_id "TT{k}";\n')

    # Novel 18,000-bp GT..AG intron whose forward acceptor PWM is G-rich/weak while reverse
    # donor+acceptor PWM is strong: single-strand forward bound skips 18,000 bp, two-strand bound rescues it.
    d_nov, a_nov = 55000, 73000
    chrom[a_nov - 20 : a_nov - 6] = list("GGGGGGGGGGGGGG")
    chrom[a_nov - 6 : a_nov + 3] = list("ACTTAGCTG")
    chrom[d_nov - 3 : d_nov + 20] = list("TCCGTAAAAAAAAAAAAAAAAAA")
    gtf_lines.append('chr1\tt\tgene\t54000\t75000\t.\t+\t.\tgene_id "GNOV"; gene_name "GNOV";\n')
    gtf_lines.append('chr1\tt\ttranscript\t54000\t75000\t.\t+\t.\tgene_id "GNOV"; transcript_id "TNOV";\n')
    gtf_lines.append('chr1\tt\texon\t54000\t75000\t.\t+\t.\tgene_id "GNOV"; transcript_id "TNOV";\n')

    fa = tmp_path / "two_st.fa"; gtf = tmp_path / "two_st.gtf"
    fa.write_text(">chr1\n" + "".join(chrom) + "\n")
    gtf.write_text("".join(gtf_lines))
    v = Vernier.from_reference(fa, gtf, n_threads=2)

    read_s = "".join(chrom[d_nov - 11 : d_nov]) + "".join(chrom[a_nov : a_nov + 75])
    r1_p, r2_p = tmp_path / "u_R1.fq", tmp_path / "u_R2.fq"
    cb = "ACGTACGTACGTACGT"
    r1_p.write_text("".join(f"@r{i}\n{cb}AAAAACCCCCGG\n+\n{'I'*28}\n" for i in range(6)))
    r2_p.write_text("".join(f"@r{i}\n{read_s}\n+\n{'I'*len(read_s)}\n" for i in range(6)))
    sam_p = tmp_path / "out.sam"
    spec = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28))
    v.map_and_quantify([r1_p, r2_p], chemistry=spec, protocol_strand="unstranded", out_sam=sam_p)
    cigars = [ln.split("\t")[5] for ln in sam_p.read_text().splitlines() if ln and not ln.startswith("@")]
    assert any("11M18000N75M" in c for c in cigars), f"Unstranded 18000-bp novel splice missed! cigars={cigars[:4]}"


def test_plain_fastq_preserves_first_two_bytes_and_nameless_headers(tmp_path: Path):
    """Uncompressed FASTQ inputs must never drop the first 2 magic-peeked bytes (preserving both
    the first read name in SAM output and nameless '@' headers)."""
    from vernier.chemistry import ChemistrySpec

    seq = "ACGTACGTTAGCTAGCATCGATCGATCGATCG" * 20
    fa = tmp_path / "g.fa"; gtf = tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text(
        'chr1\tt\tgene\t1\t600\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'chr1\tt\ttranscript\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    spec = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28))
    cb = "ACGTACGTACGTACGT"
    cdna = seq[40:130]

    # (a) First read name in plain FASTQ SAM output must remain exact ('A00228:1', never '00228:1')
    r1_a, r2_a = tmp_path / "a1.fq", tmp_path / "a2.fq"
    r1_a.write_text(f"@A00228:1\n{cb}AAAAAAAAAAAA\n+\n{'I'*28}\n@A00228:2\n{cb}CCCCCCCCCCCC\n+\n{'I'*28}\n")
    r2_a.write_text(f"@A00228:1\n{cdna}\n+\n{'I'*len(cdna)}\n@A00228:2\n{cdna}\n+\n{'I'*len(cdna)}\n")
    sam_a = tmp_path / "a.sam"
    ad_a = v.map_and_quantify([r1_a, r2_a], chemistry=spec, out_sam=sam_a)
    qnames = [ln.split("\t")[0] for ln in sam_a.read_text().splitlines() if ln and not ln.startswith("@")]
    assert "A00228:1" in qnames and "A00228:2" in qnames, f"First read name corrupted: {qnames}"
    assert float(ad_a.X.sum()) == 2.0

    # (b) Plain FASTQ with nameless '@' headers maps cleanly (both full and with max_reads)
    r1_n, r2_n = tmp_path / "n1.fq", tmp_path / "n2.fq"
    umis = ["AAAAAAAAAAAA", "CCCCCCCCCCCC", "GGGGGGGGGGGG", "TTTTTTTTTTTT"]
    r1_n.write_text("".join(f"@\n{cb}{umis[i % 4]}\n+\n{'I'*28}\n" for i in range(12)))
    r2_n.write_text("".join(f"@\n{cdna}\n+\n{'I'*len(cdna)}\n" for i in range(12)))
    ad_n = v.map_and_quantify([r1_n, r2_n], chemistry=spec)
    assert float(ad_n.X.sum()) == 4.0
    ad_n_cap = v.map_and_quantify([r1_n, r2_n], chemistry=spec, max_reads=8)
    assert float(ad_n_cap.X.sum()) == 4.0


def test_oversized_single_block_gzip_streams_cleanly(tmp_path: Path):
    """A gzip stream whose single deflate block exceeds ParallelGzip's 32 MiB piece output cap
    (e.g. igzip -0 / Z_FIXED single-block archives) must fall back to bounded-memory zlib streaming
    and still detect truncation."""
    import zlib
    from vernier.chemistry import ChemistrySpec

    seq = "ACGTACGTTAGCTAGCATCGATCGATCGATCG" * 20
    fa = tmp_path / "g.fa"; gtf = tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{seq}\n")
    gtf.write_text(
        'chr1\tt\tgene\t1\t600\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'chr1\tt\ttranscript\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t1\t600\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    spec = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28))
    cb = "ACGTACGTACGTACGT"
    cdna = seq[40:130]
    # ~35 MiB uncompressed (> 32 MiB MAX_PIECE_OUT) compressed with Z_FIXED into ONE single deflate block!
    # Highly repetitive reads compress to ~300 KiB (< 512 KiB piece 0!) while expanding past 32 MiB!
    rec1 = f"@r\n{cb}AAAAAAAAAAAA\n+\n{'I'*28}\n".encode()
    rec2 = f"@r\n{cdna}\n+\n{'I'*len(cdna)}\n".encode()
    n_rep = 190_000  # 190k * 190 B ~= 36.1 MiB uncompressed for R2!
    r1_gz = tmp_path / "single1.fq.gz"
    r2_gz = tmp_path / "single2.fq.gz"
    for p, rec in ((r1_gz, rec1), (r2_gz, rec2)):
        co = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=31, strategy=zlib.Z_FIXED)
        raw = co.compress(rec * n_rep) + co.flush()
        p.write_bytes(raw)
    ad = v.map_and_quantify([r1_gz, r2_gz], chemistry=spec)
    assert float(ad.X.sum()) == 1.0

    # Concatenated multi-member gzip where Member 1 triggers the 32 MiB streaming fallback and Member 2
    # carries a distinct UMI: must preserve Member 2 cleanly with zero stale-buffer splicing!
    rec1_m2 = f"@m2\n{cb}CCCCCCCCCCCC\n+\n{'I'*28}\n".encode()
    rec2_m2 = f"@m2\n{cdna}\n+\n{'I'*len(cdna)}\n".encode()
    r1_cat = tmp_path / "cat1.fq.gz"
    r2_cat = tmp_path / "cat2.fq.gz"
    for dst, rec_m1, rec_m2 in ((r1_cat, rec1, rec1_m2), (r2_cat, rec2, rec2_m2)):
        co1 = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=31)
        m1_bytes = co1.compress(rec_m1 * n_rep) + co1.flush()
        co2 = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=31)
        m2_bytes = co2.compress(rec_m2 * 100) + co2.flush()
        dst.write_bytes(m1_bytes + m2_bytes)
    ad_cat = v.map_and_quantify([r1_cat, r2_cat], chemistry=spec)
    assert float(ad_cat.X.sum()) == 2.0

    # Truncated oversized single-block gzip must still raise cleanly!
    r2_trunc = tmp_path / "single2_trunc.fq.gz"
    r2_trunc.write_bytes(r2_gz.read_bytes()[:-12])
    with pytest.raises(RuntimeError):
        v.map_and_quantify([r1_gz, r2_trunc], chemistry=spec)
