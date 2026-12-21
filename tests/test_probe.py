"""Comprehensive tests for native `vernier probe` / `vernier.probe()` streaming preflight triage."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types

import pytest

import vernier
from vernier.cli import main as cli_main
from vernier._probe import EXIT_CORRUPT, EXIT_OK, EXIT_UNSUPPORTED


def _write_fq(path: Path, recs: list[tuple[str, str, str]], gz: bool = False) -> None:
    content = "".join(f"@{rid}\n{seq}\n+\n{qual}\n" for rid, seq, qual in recs)
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(content)
    else:
        path.write_text(content)


def _sim_10x_v3(n_cells: int = 30, mols_per_cell: int = 12, dups: int = 3, seed: int = 101):
    rng = random.Random(seed)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(600) for _ in range(20)]
    cbs = [rseq(16) for _ in range(n_cells)]
    r1s, r2s = [], []
    idx = 0
    for cb in cbs:
        for _ in range(mols_per_cell):
            umi = rseq(12)
            tx = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(tx) - 91)
            cdna = tx[off : off + 91]
            for _ in range(dups):
                idx += 1
                r1s.append((f"r{idx}", cb + umi, "I" * 28))
                r2s.append((f"r{idx}", cdna, "I" * 91))
    return r1s, r2s


def test_probe_droplet_fwd_swapped_lowercase_and_determinism(tmp_path: Path):
    r1s, r2s = _sim_10x_v3()
    p1 = tmp_path / "pbmc_R1.fastq.gz"
    p2 = tmp_path / "pbmc_R2.fastq.gz"
    _write_fq(p1, r1s, gz=True)
    _write_fq(p2, r2s, gz=True)

    res = vernier.probe([p1, p2], max_reads=100000, threads=1)
    assert res["status"] == "droplet_ok"
    assert res["exit_code"] == EXIT_OK
    assert res["barcode_mate"] == "R1"
    assert res["recommended_action"] == "map_with_vernier"
    assert res["reads_inspected"] == len(r1s)
    assert res["gzip_eof_clean"] is True
    assert res["header_ok"] is True
    assert res["termination_reason"] == "eof_clean"
    assert res["species"] is None
    lay = res["inferred_layout"]
    assert lay["mode"] == "standard_droplet"
    assert lay["cb_spans"] == [[0, 16]] and lay["umi_span"] == [16, 28]
    assert lay["orientation"] == "forward"
    assert res["confidence"] > 0.7

    # 1t == Nt exact determinism
    res_8t = vernier.probe([p1, p2], max_reads=100000, threads=8)
    assert res == res_8t

    # Swapped R1/R2 detection
    res_sw = vernier.probe([p2, p1], max_reads=100000)
    assert res_sw["status"] == "droplet_ok"
    assert res_sw["exit_code"] == EXIT_OK
    assert res_sw["barcode_mate"] == "R2"
    assert res_sw["inferred_layout"]["orientation"] == "swapped"
    assert res_sw["recommended_action"] == "swap_r1_r2"

    # Lowercase FASTQ produces identical layout & status
    p1_lo = tmp_path / "pbmc_lo_R1.fastq.gz"
    p2_lo = tmp_path / "pbmc_lo_R2.fastq.gz"
    _write_fq(p1_lo, [(i, s.lower(), q) for i, s, q in r1s], gz=True)
    _write_fq(p2_lo, [(i, s.lower(), q) for i, s, q in r2s], gz=True)
    res_lo = vernier.probe([p1_lo, p2_lo])
    assert res_lo == res


def test_probe_smartseq3_paired_swapped_and_single_end(tmp_path: Path):
    rng = random.Random(202)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    rc_tbl = str.maketrans("ACGT", "TGCA")
    rc = lambda s: s.translate(rc_tbl)[::-1]
    txs = [rseq(600) for _ in range(12)]
    tag, spacer = "ATTGCGCAATG", "GGG"
    r1s, r2s = [], []
    for i in range(400):
        tx = txs[i % len(txs)]
        off = rng.randrange(0, 200)
        if i % 3 == 0:
            s1 = tag + rseq(8) + spacer + tx[off : off + 80]
            s2 = rc(tx[off + 20 : off + 110])
        else:
            s1 = tx[off : off + 90]
            s2 = rc(tx[off + 20 : off + 110])
        r1s.append((f"s{i}", s1, "I" * len(s1)))
        r2s.append((f"s{i}", s2, "I" * len(s2)))

    p1 = tmp_path / "ss3_R1.fq.gz"
    p2 = tmp_path / "ss3_R2.fq.gz"
    _write_fq(p1, r1s, gz=True)
    _write_fq(p2, r2s, gz=True)

    res = vernier.probe([p1, p2])
    assert res["status"] == "smartseq3_ok" and res["exit_code"] == EXIT_OK
    assert res["inferred_layout"]["umi_tag_mate"] == "R1"
    assert res["inferred_layout"]["umi_len"] == 8
    assert res["recommended_action"] == "map_with_vernier"

    res_sw = vernier.probe([p2, p1])
    assert res_sw["status"] == "smartseq3_ok" and res_sw["exit_code"] == EXIT_OK
    assert res_sw["inferred_layout"]["umi_tag_mate"] == "R2"

    res_se = vernier.probe([p1])
    assert res_se["status"] == "smartseq3_ok" and res_se["exit_code"] == EXIT_OK


def test_probe_bulk_single_mate_atac_and_cite_short_tag(tmp_path: Path):
    rng = random.Random(303)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(1200) for _ in range(40)]

    # 1. Paired bulk RNA-seq / Smart-seq2 -> no_barcode_bulk_or_ss2 (exit 3)
    b1, b2 = [], []
    for i in range(600):
        tx = txs[i % len(txs)]
        off = rng.randrange(0, len(tx) - 150)
        b1.append((f"b{i}", tx[off : off + 100], "I" * 100))
        b2.append((f"b{i}", tx[off + 40 : off + 140], "I" * 100))
    bp1, bp2 = tmp_path / "bulk_1.fq.gz", tmp_path / "bulk_2.fq.gz"
    _write_fq(bp1, b1, gz=True)
    _write_fq(bp2, b2, gz=True)
    rb = vernier.probe([bp1, bp2])
    assert rb["status"] == "no_barcode_bulk_or_ss2" and rb["exit_code"] == EXIT_UNSUPPORTED
    assert rb["barcode_mate"] == "none"
    assert rb["recommended_action"] == "check_smartseq2_per_cell"

    # 2. Single-mate only (R2-only cDNA & short R1-only) -> single_mate_only (exit 3)
    rs_r2 = vernier.probe([bp2])
    assert rs_r2["status"] == "single_mate_only" and rs_r2["exit_code"] == EXIT_UNSUPPORTED
    assert rs_r2["barcode_mate"] == "none"

    r1s, r2s = _sim_10x_v3(n_cells=25, mols_per_cell=10, dups=2, seed=304)
    p1_only = tmp_path / "only_r1.fq.gz"
    _write_fq(p1_only, r1s, gz=True)
    rs_r1 = vernier.probe([p1_only])
    assert rs_r1["status"] == "single_mate_only" and rs_r1["exit_code"] == EXIT_UNSUPPORTED
    assert rs_r1["barcode_mate"] == "ambiguous"

    # 3. CITE-seq / ADT short-tag-only (16+12 CB+UMI on R1, 15-bp antibody barcodes on R2) -> atac_or_short_tag_only
    adt_tags = [rseq(15) for _ in range(12)]
    adt_r2 = [(rid, adt_tags[i % len(adt_tags)], "I" * 15) for i, (rid, _, _) in enumerate(r1s)]
    ap1, ap2 = tmp_path / "adt_1.fq.gz", tmp_path / "adt_2.fq.gz"
    _write_fq(ap1, r1s, gz=True)
    _write_fq(ap2, adt_r2, gz=True)
    ra = vernier.probe([ap1, ap2])
    assert ra["status"] == "atac_or_short_tag_only" and ra["exit_code"] == EXIT_UNSUPPORTED
    assert ra["recommended_action"] == "route_to_intaglio_or_adt"

    # 4. CITE-seq ADT padded to 90 bp (collapsed complexity: 10 fixed 20-bp tags + constant poly-A handle)
    adt90_tags = [rseq(20) + "GCTTTAAGGCCGGTCCTAGCAA" + "A" * 48 for _ in range(10)]
    adt90_r2 = [(rid, adt90_tags[i % len(adt90_tags)], "I" * 90) for i, (rid, _, _) in enumerate(r1s)]
    ap90_2 = tmp_path / "adt90_2.fq.gz"
    _write_fq(ap90_2, adt90_r2, gz=True)
    ra90 = vernier.probe([ap1, ap90_2])
    assert ra90["status"] == "atac_or_short_tag_only" and ra90["exit_code"] == EXIT_UNSUPPORTED
    assert ra90["recommended_action"] == "route_to_intaglio_or_adt"

    # 5. 10x scATAC (16-bp CB only, NO UMI!) -> atac_or_short_tag_only
    atac_r1 = [(rid, s[:16], "I" * 16) for rid, s, _ in r1s]
    at1, at2 = tmp_path / "atac_1.fq.gz", tmp_path / "atac_2.fq.gz"
    _write_fq(at1, atac_r1, gz=True)
    _write_fq(at2, r2s, gz=True)
    rat = vernier.probe([at1, at2])
    assert rat["status"] == "atac_or_short_tag_only" and rat["exit_code"] == EXIT_UNSUPPORTED
    assert rat["inferred_layout"]["cb_len"] == 16 and rat["inferred_layout"]["umi_len"] == 0
    assert rat["recommended_action"] == "route_to_intaglio_or_adt"


def test_probe_split_pool_linkers_and_dead_cycles(tmp_path: Path):
    rng = random.Random(404)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(600) for _ in range(20)]
    b1_pool = [rseq(8) for _ in range(16)]
    b2_pool = [rseq(8) for _ in range(16)]
    linker = "ATCCACGTGCTTGAG"
    cells = [(b1_pool[i % 16], b2_pool[(i * 7) % 16]) for i in range(40)]
    r1s, r2s = [], []
    idx = 0
    for c1, c2 in cells:
        for _ in range(12):
            umi = rseq(10)
            tx = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(tx) - 80)
            cdna = tx[off : off + 80]
            # Inject a dead sequencing cycle at R1 pos 0 on 60% of reads
            for dup in range(2):
                idx += 1
                s1 = ("N" + c1[1:] if (idx % 5 != 0) else c1) + linker + c2 + umi
                r1s.append((f"sp{idx}", s1, "I" * len(s1)))
                r2s.append((f"sp{idx}", cdna, "I" * len(cdna)))
    p1, p2 = tmp_path / "sp_1.fq.gz", tmp_path / "sp_2.fq.gz"
    _write_fq(p1, r1s, gz=True)
    _write_fq(p2, r2s, gz=True)
    res = vernier.probe([p1, p2])
    assert res["status"] == "droplet_ok" and res["exit_code"] == EXIT_OK
    lay = res["inferred_layout"]
    assert lay["mode"] == "combinatorial"
    assert len(lay["split_pool_linkers"]) == 1
    assert lay["split_pool_linkers"][0]["consensus"] == linker
    assert 0 in lay["dead_cycles"]["R1"]


def test_probe_stream_integrity_early_stop_vs_corrupt_truncated_empty_and_mismatch(tmp_path: Path):
    r1s, r2s = _sim_10x_v3(n_cells=20, mols_per_cell=10, dups=3, seed=505)  # 600 pairs
    p1, p2 = tmp_path / "ok_1.fq.gz", tmp_path / "ok_2.fq.gz"
    _write_fq(p1, r1s, gz=True)
    _write_fq(p2, r2s, gz=True)

    # 1. Intentional early stop at max_reads=200 (< 600 total) -> clean early_stop_limit, gzip_eof_clean=None
    res_es = vernier.probe([p1, p2], max_reads=200)
    assert res_es["reads_inspected"] == 200
    assert res_es["termination_reason"] == "early_stop_limit"
    assert res_es["gzip_eof_clean"] is None
    assert res_es["header_ok"] is True

    # 2. Truncated gzip (missing final 10 bytes / CRC32+ISIZE trailer) -> truncated_or_corrupt (exit 2)
    raw_gz = p1.read_bytes()
    p1_trunc = tmp_path / "trunc_1.fq.gz"
    p1_trunc.write_bytes(raw_gz[:-10])
    res_tr = vernier.probe([p1_trunc, p2], max_reads=100000)
    assert res_tr["status"] == "truncated_or_corrupt" and res_tr["exit_code"] == EXIT_CORRUPT
    assert res_tr["gzip_eof_clean"] is False
    assert res_tr["recommended_action"] == "quarantine_truncated"

    # 3. Truncated gzip right at the exact max_reads boundary (600 reads, max_reads=600) -> STILL caught!
    res_tr_lim = vernier.probe([p1_trunc, p2], max_reads=600)
    assert res_tr_lim["status"] == "truncated_or_corrupt" and res_tr_lim["exit_code"] == EXIT_CORRUPT
    assert res_tr_lim["gzip_eof_clean"] is False

    # 4. Corrupt deflate bytes inside the inspected prefix -> truncated_or_corrupt (exit 2)
    corrupt_bytes = bytearray(raw_gz)
    for k in range(25, min(60, len(corrupt_bytes) - 10)):
        corrupt_bytes[k] ^= 0xFF
    p1_cor = tmp_path / "corrupt_1.fq.gz"
    p1_cor.write_bytes(bytes(corrupt_bytes))
    res_cor = vernier.probe([p1_cor, p2], max_reads=200)
    assert res_cor["status"] == "truncated_or_corrupt" and res_cor["exit_code"] == EXIT_CORRUPT
    assert res_cor["gzip_eof_clean"] is False

    # 5. Empty plain FASTQ and valid empty gzip FASTQ -> empty_input (exit 2)
    ep_plain = tmp_path / "empty.fq"
    ep_plain.write_text("")
    re_p = vernier.probe([ep_plain])
    assert re_p["status"] == "empty_input" and re_p["exit_code"] == EXIT_CORRUPT
    assert re_p["gzip_eof_clean"] is None

    ep_gz = tmp_path / "empty.fq.gz"
    with gzip.open(ep_gz, "wt") as f:
        f.write("")
    re_g = vernier.probe([ep_gz])
    assert re_g["status"] == "empty_input" and re_g["exit_code"] == EXIT_CORRUPT
    assert re_g["gzip_eof_clean"] is True

    # 6. Malformed header (missing '@'), bad '+' line, qual len != seq len -> truncated_or_corrupt (exit 2)
    bad_hdr = tmp_path / "bad_hdr.fq"
    bad_hdr.write_text("NOT_A_HEADER\nACGTACGT\n+\nIIIIIIII\n")
    r_bh = vernier.probe([bad_hdr])
    assert r_bh["status"] == "truncated_or_corrupt" and r_bh["exit_code"] == EXIT_CORRUPT and not r_bh["header_ok"]

    bad_ql = tmp_path / "bad_ql.fq"
    bad_ql.write_text("@r1\nACGTACGT\n+\nIIII\n")
    r_bq = vernier.probe([bad_ql])
    assert r_bq["status"] == "truncated_or_corrupt" and r_bq["exit_code"] == EXIT_CORRUPT and not r_bq["header_ok"]

    # 7. Mate read-count mismatch within max_reads -> truncated_or_corrupt (mate_count_mismatch, exit 2)
    p2_short = tmp_path / "short_2.fq.gz"
    _write_fq(p2_short, r2s[:400], gz=True)
    r_mm = vernier.probe([p1, p2_short], max_reads=1000)
    assert r_mm["status"] == "truncated_or_corrupt" and r_mm["exit_code"] == EXIT_CORRUPT
    assert r_mm["termination_reason"] == "mate_count_mismatch"

    # 8. Missing file -> truncated_or_corrupt (file_not_found, exit 2)
    r_nf = vernier.probe([tmp_path / "does_not_exist.fq.gz"])
    assert r_nf["status"] == "truncated_or_corrupt" and r_nf["exit_code"] == EXIT_CORRUPT
    assert r_nf["termination_reason"] == "file_not_found"


def test_probe_cli_stdin_pipe_exit_codes_and_optional_species(tmp_path: Path, monkeypatch, capsys):
    r1s, r2s = _sim_10x_v3(n_cells=20, mols_per_cell=10, dups=2, seed=606)
    p1, p2 = tmp_path / "cli_1.fq.gz", tmp_path / "cli_2.fq.gz"
    _write_fq(p1, r1s, gz=True)
    _write_fq(p2, r2s, gz=True)

    # CLI exit code 0 on droplet_ok
    rc = cli_main(["probe", str(p1), str(p2), "--json"])
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "droplet_ok" and out["barcode_mate"] == "R1"

    # CLI exit code 2 on empty file
    ep = tmp_path / "e.fq"
    ep.write_text("")
    rc2 = cli_main(["probe", str(ep), "--json"])
    assert rc2 == EXIT_CORRUPT
    assert json.loads(capsys.readouterr().out)["status"] == "empty_input"

    # CLI stdin pipe `-` (gzipped stream piped directly to stdin in a single pass!)
    env = dict(os.environ)
    if "site-packages" not in str(Path(__import__("vernier").__file__).resolve()):
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "probe", "-", "--json", "--max-reads", "150"],
        input=p2.read_bytes(),
        capture_output=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == EXIT_UNSUPPORTED, proc.stderr.decode()
    st_res = json.loads(proc.stdout.decode())
    assert st_res["status"] == "single_mate_only"
    assert st_res["reads_inspected"] == 150
    assert st_res["termination_reason"] == "early_stop_limit"
    assert st_res["gzip_eof_clean"] is None

    # Optional --species-index Lego-block contract (mocked littoral.profile -> zero hard dependency!)
    fake_idx = tmp_path / "fake.littoral.idx"
    fake_idx.write_bytes(b"LITIDX")

    fake_mod = types.ModuleType("littoral")

    def _fake_profile(index, r1, out_dir, r2=None, threads=1):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "species.tsv").write_text(
            "species_taxid\torganism_name\tcalled\tsequence_abundance\testimated_reads\n"
            "9606\tHomo sapiens\t1\t0.8200\t8200.0\n"
            "10090\tMus musculus\t1\t0.1800\t1800.0\n"
        )
        return {"n_reads_microbial": 10000, "n_reads_host": 0}

    fake_mod.profile = _fake_profile
    monkeypatch.setitem(sys.modules, "littoral", fake_mod)
    res_sp = vernier.probe([p1, p2], species_index=fake_idx, threads=2)
    assert res_sp["status"] == "droplet_ok"
    assert res_sp["species"]["top_species"] == "Homo sapiens"
    assert res_sp["species"]["top_taxid"] == 9606
    assert res_sp["species"]["fraction"] == 0.82
    assert res_sp["species"]["second_species"] == "Mus musculus"
    assert res_sp["species"]["mixed_xenograft_flag"] is True


def test_probe_adversarial_regressions_adt_parse_dead_r2_novaseq_and_binary_bytes(tmp_path: Path):
    rng = random.Random(707)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    txs = [rseq(900) for _ in range(30)]

    # 1. Realistic 70-bp UMI-first Parse/SPLiT-seq (10bp UMI + 8bp BC1 + 18bp L1 + 8bp BC2 + 18bp L2 + 8bp BC3)
    b1p = [rseq(8) for _ in range(20)]
    b2p = [rseq(8) for _ in range(20)]
    b3p = [rseq(8) for _ in range(20)]
    l1 = "GTGGCCGATGTTTCGCAT"
    l2 = "ATCCACGTGCTTGAGACT"
    p_r1, p_r2 = [], []
    idx = 0
    for ci in range(40):
        c1, c2, c3 = b1p[ci % 20], b2p[(ci * 3) % 20], b3p[(ci * 7) % 20]
        for _ in range(15):
            umi = rseq(10)
            tx = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(tx) - 90)
            cdna = tx[off : off + 90]
            for _ in range(2):
                idx += 1
                p_r1.append((f"p{idx}", umi + c1 + l1 + c2 + l2 + c3, "I" * 70))
                p_r2.append((f"p{idx}", cdna, "I" * 90))
    pp1, pp2 = tmp_path / "parse70_1.fq.gz", tmp_path / "parse70_2.fq.gz"
    _write_fq(pp1, p_r1, gz=True)
    _write_fq(pp2, p_r2, gz=True)
    rp = vernier.probe([pp1, pp2])
    assert rp["status"] == "droplet_ok" and rp["exit_code"] == EXIT_OK
    assert rp["barcode_mate"] == "R1"
    assert rp["inferred_layout"]["mode"] == "combinatorial"
    assert rp["inferred_layout"]["cb_spans"] == [[10, 18], [36, 44], [62, 70]]
    assert rp["inferred_layout"]["umi_span"] == [0, 10]

    # 2. Valid 10x v3 with a dead sequencing cycle at R2 pos 10 -> MUST remain droplet_ok (NOT atac!)
    r1s, r2s = _sim_10x_v3(n_cells=25, mols_per_cell=12, dups=3, seed=708)
    r2_dead10 = [(rid, s[:10] + "N" + s[11:], q) for rid, s, q in r2s]
    d1, d2 = tmp_path / "dead_r2_1.fq.gz", tmp_path / "dead_r2_2.fq.gz"
    _write_fq(d1, r1s, gz=True)
    _write_fq(d2, r2_dead10, gz=True)
    rd = vernier.probe([d1, d2])
    assert rd["status"] == "droplet_ok" and rd["exit_code"] == EXIT_OK and rd["barcode_mate"] == "R1"
    assert 10 in rd["inferred_layout"]["dead_cycles"]["R2"]

    # 3. Untrimmed 150x150 NovaSeq CB16 + UMI12 + de-phased poly-T noise (both mates uniq_16 > 0.40!)
    nv1, nv2 = [], []
    cbs = [rseq(16) for _ in range(40)]
    idx = 0
    for cb in cbs:
        for _ in range(20):
            umi = rseq(12)
            tx = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(tx) - 150)
            cdna = tx[off : off + 150]
            for _ in range(2):
                idx += 1
                nv1.append((f"n{idx}", cb + umi + rseq(122), "I" * 150))
                nv2.append((f"n{idx}", cdna, "I" * 150))
    np1, np2 = tmp_path / "nova_1.fq.gz", tmp_path / "nova_2.fq.gz"
    _write_fq(np1, nv1, gz=True)
    _write_fq(np2, nv2, gz=True)
    rnv = vernier.probe([np1, np2])
    assert rnv["status"] == "droplet_ok" and rnv["exit_code"] == EXIT_OK
    assert rnv["inferred_layout"]["cb_spans"] == [[0, 16]] and rnv["inferred_layout"]["umi_span"] == [16, 28]

    # 4. Dominant-cell (25% of reads in 1 cell) untrimmed CB16 + UMI12 + 6-bp handle -> droplet_ok (NOT smartseq3_ok!)
    dom1, dom2 = [], []
    dom_cbs = [rseq(16) for _ in range(30)]
    idx = 0
    for ci, cb in enumerate(dom_cbs):
        n_m = 145 if ci == 0 else 15
        for _ in range(n_m):
            umi = rseq(12)
            tx = txs[rng.randrange(len(txs))]
            off = rng.randrange(0, len(tx) - 90)
            cdna = tx[off : off + 90]
            for _ in range(2):
                idx += 1
                dom1.append((f"dm{idx}", cb + umi + "TTTTTT" + rseq(56), "I" * 90))
                dom2.append((f"dm{idx}", cdna, "I" * 90))
    dp1, dp2 = tmp_path / "dom_1.fq.gz", tmp_path / "dom_2.fq.gz"
    _write_fq(dp1, dom1, gz=True)
    _write_fq(dp2, dom2, gz=True)
    rdom = vernier.probe([dp1, dp2])
    assert rdom["status"] == "droplet_ok" and rdom["exit_code"] == EXIT_OK

    # 5. Realistic TotalSeq-C (280 antibodies) AND 5,000-guide CRISPR sgRNA -> BOTH atac_or_short_tag_only!
    ab_tags = [rseq(15) for _ in range(280)]
    tsc_r2 = [
        (rid, rseq(10) + ab_tags[i % 280] + rseq(9) + "CCCATATAAGAAA" + rseq(26) + "AGATCGGAAGAGCGTCG", "I" * 90)
        for i, (rid, _, _) in enumerate(r1s)
    ]
    tp2 = tmp_path / "totalseqc_2.fq.gz"
    _write_fq(tp2, tsc_r2, gz=True)
    rtsc = vernier.probe([d1, tp2])
    assert rtsc["status"] == "atac_or_short_tag_only" and rtsc["exit_code"] == EXIT_UNSUPPORTED

    scaffold = "GTTTAAGAGCTATGCTGGAAACAGCATAGCAAGTTTAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGT"
    crispr_r2 = [(rid, rseq(20) + scaffold, "I" * 90) for rid, _, _ in r1s]
    cp2 = tmp_path / "crispr_2.fq.gz"
    _write_fq(cp2, crispr_r2, gz=True)
    rcrispr = vernier.probe([d1, cp2])
    assert rcrispr["status"] == "atac_or_short_tag_only" and rcrispr["exit_code"] == EXIT_UNSUPPORTED
    assert rcrispr["barcode_mate"] == "R1" and rcrispr["recommended_action"] == "route_to_intaglio_or_adt"

    # 5b. Bulk/Smart-seq2 with conserved 3' Illumina adapter read-through -> paired_no_cb (no ValueError!)
    adp1, adp2 = [], []
    for i in range(5000):
        tx = txs[i % len(txs)]
        off = rng.randrange(0, len(tx) - 100)
        adp1.append((f"a{i}", tx[off : off + 35] + "AGATCGGAAGAGCAC", "I" * 50))
        adp2.append((f"a{i}", tx[off + 15 : off + 65], "I" * 50))
    ap_1, ap_2 = tmp_path / "adp_1.fq.gz", tmp_path / "adp_2.fq.gz"
    _write_fq(ap_1, adp1, gz=True); _write_fq(ap_2, adp2, gz=True)
    radp = vernier.probe([ap_1, ap_2])
    assert radp["status"] == "no_barcode_bulk_or_ss2" and radp["inferred_layout"]["mode"] == "paired_no_cb"

    # 6. Binary / non-UTF8 / NUL / TAB bytes in sequence & control char in missing path -> clean exit 2 (no crash!)
    for tag, raw_b in [
        ("nonutf8", b"@r1\nACGT\x80\xffACGT\n+\nIIIIIIIIII\n"),
        ("nulbyte", b"@r1\nACGT\x00ACGT\n+\nIIIIIIIII\n"),
        ("tabbyte", b"@r1\nACGT\tACGT\n+\nIIIIIIIII\n"),
    ]:
        bp = tmp_path / f"bin_{tag}.fq"
        bp.write_bytes(raw_b)
        rb = vernier.probe([bp])
        assert rb["status"] == "truncated_or_corrupt" and rb["exit_code"] == EXIT_CORRUPT and not rb["header_ok"], (tag, rb)

    r_tab_path = vernier.probe([str(tmp_path / "no_such\tfile.fq")])
    assert r_tab_path["status"] == "truncated_or_corrupt" and r_tab_path["exit_code"] == EXIT_CORRUPT
    assert r_tab_path["termination_reason"] == "file_not_found"

    r_dup_stdin = vernier.probe(["-", "-"])
    assert r_dup_stdin["status"] == "truncated_or_corrupt" and r_dup_stdin["exit_code"] == EXIT_CORRUPT
