"""Tests for VERNIER v0.5.0 native .sra reading, --spot-range, --emit-shards, vernier merge, and cb_start=7 regression."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import anndata as ad
import numpy as np
import pytest

import vernier
from vernier import Vernier
from vernier.cli import main as cli_main
from vernier.chemistry import ChemistrySpec, infer_chemistry_from_streams


def _make_mini_ref(tmp_path: Path, seed: int = 5050):
    rng = random.Random(seed)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    c1 = rseq(4000)
    c2 = rseq(4000)
    fa = tmp_path / "mini.fa"
    fa.write_text(f">chr1\n{c1}\n>chr2\n{c2}\n")
    gtf = tmp_path / "mini.gtf"
    gtf.write_text(
        'chr1\tV\tgene\t401\t1750\t.\t+\t.\tgene_id "G1"; gene_name "GENE1";\n'
        'chr1\tV\ttranscript\t401\t1750\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t401\t550\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t951\t1150\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tV\texon\t1551\t1750\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr2\tV\tgene\t301\t1150\t.\t+\t.\tgene_id "G2"; gene_name "GENE2";\n'
        'chr2\tV\ttranscript\t301\t1150\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr2\tV\texon\t301\t500\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr2\tV\texon\t901\t1150\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
    )
    return fa, gtf, c1, c2


def _assert_exact_anndata_parity(a: ad.AnnData, b: ad.AnnData):
    assert list(a.obs_names) == list(b.obs_names)
    assert list(a.var_names) == list(b.var_names)
    for ma, mb in [
        (a.X, b.X),
        (a.layers["spliced"], b.layers["spliced"]),
        (a.layers["unspliced"], b.layers["unspliced"]),
        (a.layers["ambiguous"], b.layers["ambiguous"]),
    ]:
        diff = ma - mb
        assert diff.nnz == 0 or float(np.max(np.abs(diff.data))) == 0.0
    for col in a.obs.columns:
        va = np.asarray(a.obs[col])
        vb = np.asarray(b.obs[col])
        if np.issubdtype(va.dtype, np.number) or np.issubdtype(va.dtype, np.bool_):
            assert float(np.max(np.abs(va.astype(np.float64) - vb.astype(np.float64)))) == 0.0
        else:
            assert np.array_equal(va, vb)


def test_fastq_zero_vdb_dependency_and_missing_vdb_error_message(tmp_path: Path):
    """FASTQ probe/map work with VERNIER_VDB_LIB missing; passing .sra yields a crisp actionable error."""
    fa, gtf, c1, _ = _make_mini_ref(tmp_path)
    idx_p = tmp_path / "mini.vidx"
    Vernier.from_reference(fa, gtf, n_threads=2, save_index_path=idx_p)

    # Create tiny valid FASTQ + tiny dummy .sra (with NCBI.sra magic)
    fq1 = tmp_path / "r1.fq"
    fq2 = tmp_path / "r2.fq"
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    fq1.write_text("@r1\n" + "ACGTACGTACGTACGTAAAAAAAAAAAA" + "\n+\n" + "I" * 28 + "\n")
    fq2.write_text(f"@r1\n{g1_tx[:90]}\n+\n{'I'*90}\n")
    fake_sra = tmp_path / "sample.sra"
    fake_sra.write_bytes(b"NCBI.sra\x88\x19\x03\x05\x01\x00\x00\x00" + b"\x00" * 64)

    env = dict(os.environ)
    if "site-packages" not in str(Path(__import__("vernier").__file__).resolve()):
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["VERNIER_VDB_LIB"] = str(tmp_path / "nonexistent_libncbi_vdb.so.3")

    # 1. FASTQ probe succeeds even when libncbi-vdb cannot be loaded!
    p_fq = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "probe", str(fq1), str(fq2), "--json"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    out_fq = json.loads(p_fq.stdout)
    assert out_fq["reads_inspected"] == 1 and out_fq["header_ok"] is True

    # 2. .sra probe returns exit 2 JSON naming VERNIER_VDB_LIB & libncbi-vdb!
    p_sra = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "probe", str(fake_sra), "--json"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert p_sra.returncode == 2
    out_sra = json.loads(p_sra.stdout)
    assert out_sra["status"] == "truncated_or_corrupt"
    assert "VERNIER_VDB_LIB" in (out_sra.get("error") or "")
    assert "libncbi-vdb" in (out_sra.get("error") or "")

    # 3. .sra map raises actionable error naming VERNIER_VDB_LIB
    p_map = subprocess.run(
        [sys.executable, "-c", f"import vernier; vernier.map({str(fake_sra)!r}, index={str(idx_p)!r})"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert p_map.returncode != 0
    assert "VERNIER_VDB_LIB" in p_map.stderr


def test_emit_shards_layout_from_and_order_invariant_merge_parity(tmp_path: Path):
    """Sharded FASTQ map (--layout-from + --emit-shards) + vernier merge matches unsharded bit-for-bit in any order."""
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path, seed=5051)
    idx_p = tmp_path / "mini.vidx"
    v = Vernier.from_reference(fa, gtf, n_threads=4, save_index_path=idx_p)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]

    rng = random.Random(5052)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    cbs = [rseq(16) for _ in range(30)]

    lane_r1s, lane_r2s = [], []
    for lane in range(3):
        l1, l2 = [], []
        for ci, cb in enumerate(cbs):
            for mi in range(10):
                umi = rseq(12)
                tx = g1_tx if ((ci + mi + lane) % 2 == 0) else g2_tx
                off = rng.randrange(0, len(tx) - 91)
                cdna = tx[off : off + 91]
                for dup in range(2):
                    rid = f"L{lane}_c{ci}_m{mi}_d{dup}"
                    l1.append(f"@{rid}\n{cb + umi}\n+\n{'I'*28}\n")
                    l2.append(f"@{rid}\n{cdna}\n+\n{'I'*91}\n")
        p1 = tmp_path / f"lane{lane}_R1.fq"
        p2 = tmp_path / f"lane{lane}_R2.fq"
        p1.write_text("".join(l1))
        p2.write_text("".join(l2))
        lane_r1s.append(p1)
        lane_r2s.append(p2)

    # Probe once -> lock layout JSON
    pr = vernier.probe((lane_r1s, lane_r2s))
    assert pr["status"] == "droplet_ok"
    probe_json = tmp_path / "probe.json"
    probe_json.write_text(json.dumps(pr))

    # Unsharded multi-lane reference
    ad_ref = v.map_and_quantify((lane_r1s, lane_r2s), layout_from=probe_json, compute_isoforms=True)

    # Emit 3 independent shards via CLI `vernier map --layout-from --emit-shards`
    shards = []
    for k in range(3):
        sh_p = tmp_path / f"shard_{k}.vsh"
        rc = cli_main([
            "map", "--index", str(idx_p), "-t", "2",
            "--layout-from", str(probe_json),
            "--emit-shards", str(sh_p),
            "--isoforms", "1",
            str(lane_r1s[k]), str(lane_r2s[k]),
        ])
        assert rc == 0 and sh_p.exists() and sh_p.stat().st_size > 100
        shards.append(sh_p)

    # Merge via CLI in REVERSED order!
    out_h5 = tmp_path / "merged_rev.h5ad"
    out_iso = tmp_path / "merged_iso.h5ad"
    rc_m = cli_main([
        "merge", "--index", str(idx_p), "-t", "4",
        "-o", str(out_h5), "--isoforms", str(out_iso),
        str(shards[2]), str(shards[0]), str(shards[1]),
    ])
    assert rc_m == 0 and out_h5.exists() and out_iso.exists()
    ad_mrg = ad.read_h5ad(out_h5)
    _assert_exact_anndata_parity(ad_ref, ad_mrg)

    # Also verify Python `vernier.merge()` parity in reversed order
    ad_py = vernier.merge(list(reversed(shards)), index=v, compute_isoforms=True)
    _assert_exact_anndata_parity(ad_ref, ad_py)
    iso_diff = ad_ref.uns["vernier_isoform_matrix"] - ad_py.uns["vernier_isoform_matrix"]
    assert iso_diff.nnz == 0 or float(np.max(np.abs(iso_diff.data))) == 0.0

    # Strict validation checks:
    # (a) Duplicate shard rejected
    with pytest.raises(RuntimeError, match="Duplicate"):
        v.merge_shards([shards[0], shards[0]])

    # (b) Index mismatch rejected
    fa2, gtf2, _, _ = _make_mini_ref(tmp_path / "idx2", seed=9999) if (tmp_path / "idx2").mkdir() or True else (None, None, None, None)
    v2 = Vernier.from_reference(fa2, gtf2, n_threads=2)
    with pytest.raises(RuntimeError, match="index mismatch|SHA-256"):
        v2.merge_shards(shards)

    # (c) Chemistry layout mismatch rejected
    alt_layout = dict(pr)
    alt_layout["inferred_layout"] = dict(pr["inferred_layout"], cb_spans=[[0, 14]], umi_span=[14, 28], cb_len=14, umi_len=14)
    sh_bad = tmp_path / "shard_bad_layout.vsh"
    v.map_and_quantify([lane_r1s[0], lane_r2s[0]], layout_from=alt_layout, emit_shards=sh_bad)
    with pytest.raises(RuntimeError, match="layout mismatch"):
        v.merge_shards([shards[1], sh_bad])

    # (d) Truncated shard trailer rejected
    sh_trunc = tmp_path / "shard_trunc.vsh"
    sh_trunc.write_bytes(shards[0].read_bytes()[:-12])
    with pytest.raises(RuntimeError, match="Truncated|Corrupt"):
        v.merge_shards([sh_trunc])

    # (e) --spot-range on FASTQ rejected
    with pytest.raises(ValueError, match="only supported on local .sra"):
        v.map_and_quantify([lane_r1s[0], lane_r2s[0]], spot_range=(0, 100))


def test_cb_start_7_correlated_suffix_high_cell_count_regression():
    """Verify 10x 3M-like correlated 9-bp suffix [7..15] with high 8-mer collision rate resolves [(0, 16)], NOT [(7, 16)]."""
    rng = random.Random(5055)
    bases = "ACGT"
    rseq = lambda n: "".join(bases[rng.randrange(4)] for _ in range(n))
    # Build 2,400 distinct cells using only 240 distinct 9-bp suffixes at [7..15] (so 10 cells share EVERY 8-mer [8..15],
    # mirroring 10x v3's 9-bp correlated suffix sub-block that broke aw=8 into cb_spans=[(7, 16)]!).
    suffixes_9 = [rseq(9) for _ in range(240)]
    cells = []
    for suf in suffixes_9:
        for _ in range(10):
            cells.append(rseq(7) + suf)
    txs = [rseq(800) for _ in range(30)]
    s0, s1 = [], []
    for i in range(16000):
        cb = cells[i % len(cells)]
        umi = rseq(12)
        tx = txs[rng.randrange(len(txs))]
        off = rng.randrange(0, len(tx) - 90)
        s0.append(cb + umi)
        s1.append(tx[off : off + 90])

    sp = infer_chemistry_from_streams([s0, s1], native_index=None, max_pilot_reads=16000)
    assert sp.mode == "standard_droplet"
    assert sp.cb_spans == [(0, 16)], f"Expected full [(0, 16)], got {sp.cb_spans} (cb_start=7 truncation!)"
    assert sp.umi_span == (16, 28), f"Expected umi (16, 28), got {sp.umi_span}"


def test_live_sra_probe_spot_range_and_shuffled_merge_when_available(tmp_path: Path):
    """When VERNIER_TEST_SRA and VERNIER_TEST_VIDX are provided, verify native .sra probe + 4-way split-merge bit-identity."""
    sra_p = os.environ.get("VERNIER_TEST_SRA")
    idx_p = os.environ.get("VERNIER_TEST_VIDX")
    if not sra_p or not idx_p or not Path(sra_p).exists() or not Path(idx_p).exists():
        pytest.skip("Set VERNIER_TEST_SRA and VERNIER_TEST_VIDX to run live .sra integration test")

    pr = vernier.probe(sra_p, max_reads=20000)
    assert pr["is_sra"] is True and pr["num_spots"] > 10000
    assert pr["status"] in ("droplet_ok", "smartseq3_ok")
    pjson = tmp_path / "sra_probe.json"
    pjson.write_text(json.dumps(pr))

    v = Vernier.load_index(idx_p, n_threads=16)
    ad_single = v.map_and_quantify(sra_p, spot_range=(0, 8000), layout_from=pjson)
    shards = []
    for k, (a, b) in enumerate([(0, 1777), (1777, 4000), (4000, 6123), (6123, 8000)]):
        sp = tmp_path / f"sra_sh{k}.vsh"
        v.map_and_quantify(sra_p, spot_range=(a, b), layout_from=pjson, emit_shards=sp)
        shards.append(sp)
    ad_mrg = v.merge_shards([shards[3], shards[1], shards[0], shards[2]])
    _assert_exact_anndata_parity(ad_single, ad_mrg)

    # Overlapping spot range MUST fail cleanly
    sp_ov = tmp_path / "sra_overlap.vsh"
    v.map_and_quantify(sra_p, spot_range=(3500, 5000), layout_from=pjson, emit_shards=sp_ov)
    with pytest.raises(RuntimeError, match="Overlapping"):
        v.merge_shards([shards[0], shards[1], sp_ov])

    # START >= num_spots MUST fail cleanly
    with pytest.raises(RuntimeError, match="total spots"):
        v.map_and_quantify(sra_p, spot_range=(pr["num_spots"], pr["num_spots"] + 100), layout_from=pjson)


def test_corrupt_vsh_payload_checksum_bounds_and_malformed_layout_json(tmp_path: Path):
    """Corrupt .vsh shards (bit flip, out-of-range/0xFFFFFFF0 gene ID, malformed layout_json) fail safely with 0 SEGVs."""
    import struct
    fa, gtf, c1, _ = _make_mini_ref(tmp_path, seed=7777)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    p1 = tmp_path / "r1.fq"; p2 = tmp_path / "r2.fq"
    p1.write_text("".join(f"@r{i}\nACGTACGTACGTACGTAAAACCCCGGGG\n+\n{'I'*28}\n" for i in range(40)))
    p2.write_text("".join(f"@r{i}\n{g1_tx[i*2:i*2+90]}\n+\n{'I'*90}\n" for i in range(40)))
    sh = tmp_path / "ok.vsh"
    chem = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12)
    v.map_and_quantify([p1, p2], chemistry=chem, emit_shards=sh)
    raw = bytearray(sh.read_bytes())

    # 1. Single bit flip inside payload MUST fail SHA-256 checksum cleanly!
    corrupt_flip = bytearray(raw)
    corrupt_flip[len(corrupt_flip) // 2] ^= 0x01
    p_flip = tmp_path / "flip.vsh"
    p_flip.write_bytes(bytes(corrupt_flip))
    with pytest.raises(RuntimeError, match="SHA-256|Corrupt"):
        v.merge_shards([p_flip])

    # 2. Trailing garbage bytes MUST fail cleanly!
    p_trail = tmp_path / "trail.vsh"
    p_trail.write_bytes(bytes(raw) + b"X")
    with pytest.raises(RuntimeError, match="trailing bytes"):
        v.merge_shards([p_trail])

    # 3. Malformed non-JSON layout_json with recomputed valid SHA-256 MUST NOT crash with JSONDecodeError!
    import hashlib
    pos_lay = raw.find(b'{"anchor_seq"')
    assert pos_lay > 8
    bad_lay = bytearray(raw)
    bad_lay[pos_lay : pos_lay + 4] = b'{{!"'
    # Recompute trailer SHA-256 so we specifically exercise the C-API JSON escaping path!
    body_end = len(bad_lay) - 64 - 16
    new_sha = hashlib.sha256(bytes(bad_lay[:body_end])).hexdigest().encode("ascii")
    bad_lay[body_end : body_end + 64] = new_sha
    p_bad_lay = tmp_path / "bad_lay.vsh"
    p_bad_lay.write_bytes(bytes(bad_lay))
    ad_bl = v.merge_shards([p_bad_lay])
    assert ad_bl.n_obs >= 1  # escaped cleanly, zero JSONDecodeError!

    # 4. Targeted 0xFFFFFFF0 gene ID (with valid SHA-256!) MUST be rejected cleanly with RuntimeError (zero SEGV!)
    # Find gene_eq_pool's gene ID 0 (uint32) right after n_geq=1, gl=1 -> struct "<QII" = (1, 1, 0)
    pat = struct.pack("<QII", 1, 1, 0)
    idx_g = raw.rfind(pat, 0, body_end)
    assert idx_g > 0
    bad_gid = bytearray(raw)
    bad_gid[idx_g + 12 : idx_g + 16] = struct.pack("<I", 0xFFFFFFF0)
    bad_gid[body_end : body_end + 64] = hashlib.sha256(bytes(bad_gid[:body_end])).hexdigest().encode("ascii")
    p_gid = tmp_path / "bad_gid.vsh"
    p_gid.write_bytes(bytes(bad_gid))
    with pytest.raises(RuntimeError, match="out-of-range gene ID"):
        v.merge_shards([p_gid])


def test_live_sra_omp_thread_limit_no_silent_drop_and_probe_sra_fields(tmp_path: Path):
    """Verify OMP_THREAD_LIMIT=2 with -t 8 matches -t 1 bit-for-bit (no silent spot loss!) and probe exposes sra_has_quality."""
    sra_p = os.environ.get("VERNIER_TEST_SRA")
    idx_p = os.environ.get("VERNIER_TEST_VIDX")
    if not sra_p or not idx_p or not Path(sra_p).exists() or not Path(idx_p).exists():
        pytest.skip("Set VERNIER_TEST_SRA and VERNIER_TEST_VIDX to run live .sra OMP_THREAD_LIMIT test")

    pr = vernier.probe(sra_p, max_reads=20000)
    assert pr["is_sra"] is True and isinstance(pr["sra_has_quality"], bool) and pr["num_spots"] > 50000
    pjson = tmp_path / "pr.json"
    pjson.write_text(json.dumps(pr))

    env_base = dict(os.environ)
    env_base["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    out1 = tmp_path / "t1.h5ad"
    out8_lim2 = tmp_path / "t8_lim2.h5ad"

    # Run -t 1 on 50,000 spots (so r_nt > 1 when -t 8!)
    p1 = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "map", "--index", idx_p, "-t", "1",
         "--spot-range", "0:50000", "--layout-from", str(pjson), "-o", str(out1), sra_p],
        capture_output=True, text=True, env=env_base, timeout=180,
    )
    assert p1.returncode == 0, p1.stderr

    env_lim = dict(env_base)
    env_lim["OMP_THREAD_LIMIT"] = "2"
    p2 = subprocess.run(
        [sys.executable, "-m", "vernier.cli", "map", "--index", idx_p, "-t", "8",
         "--spot-range", "0:50000", "--layout-from", str(pjson), "-o", str(out8_lim2), sra_p],
        capture_output=True, text=True, env=env_lim, timeout=180,
    )
    assert p2.returncode == 0, p2.stderr
    _assert_exact_anndata_parity(ad.read_h5ad(out1), ad.read_h5ad(out8_lim2))


def test_sra_relative_path_canonicalized_and_diagnostic_hint(tmp_path, monkeypatch):
    """Relative .sra paths are canonicalized via realpath() and open failures surface rc_db + VDB_CONFIG hint."""
    from vernier._native_bridge import probe_fastqs_native

    fake_sra = tmp_path / "rel_test.sra"
    fake_sra.write_bytes(b"NOT_AN_SRA_ARCHIVE_HEADER_0123456789")
    monkeypatch.chdir(tmp_path)
    msg = ""
    try:
        res = probe_fastqs_native(["rel_test.sra"], max_reads=100)
        msg = str(res)
    except RuntimeError as exc:
        msg = str(exc)
    if "could not be loaded" in msg:
        assert "libncbi-vdb" in msg
    else:
        assert str(fake_sra.resolve()) in msg
        assert "rc_db=0x" in msg
        assert "VDB_CONFIG" in msg
