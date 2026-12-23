from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from vernier import Vernier, probe

_RC = str.maketrans("ACGT", "TGCA")
_ANCHOR = "CTACACGACGCTCTTCCGATCT"
_LINKERS = ("GTGGCCGATGTTTCGCATCGGCGTACGACT", "ATCCACGTGCTTGAGACTGTGG")


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    rng = random.Random(61)
    d = tmp_path_factory.mktemp("ref")
    genome = "".join(rng.choices("ACGT", k=24000))
    (d / "g.fa").write_text(f">chr1\n{genome}\n")
    spans = [(300 + i * 1100, 300 + i * 1100 + 700) for i in range(20)]
    (d / "g.gtf").write_text("".join(
        f'chr1\tt\texon\t{a + 1}\t{b}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n' for i, (a, b) in enumerate(spans)
    ))
    return Vernier.from_reference(d / "g.fa", d / "g.gtf", n_threads=2), [genome[a:b] for a, b in spans]


def _library(kind: str, txs: list[str]) -> list[tuple[str, ...]]:
    rng = random.Random(7)
    rs = lambda n: "".join(rng.choices("ACGT", k=n))
    cbs = [rs(16) for _ in range(40)]
    out = []
    for _ in range(2000):
        ci, tx = rng.randrange(40), rng.choice(txs)
        s = rng.randrange(400)
        cdna, cb = tx[s : s + 91], cbs[ci]
        if kind == "droplet_151bp":
            out.append((cb + rs(12) + "T" * 30 + tx[s : s + 93].translate(_RC)[::-1], cdna))
        elif kind == "smartseq3":
            out.append(("ATTGCGCAATG" + rs(8) + "GGG" + tx[s : s + 100], cdna))
        elif kind == "split_pool":
            b1, b2, b3 = (cbs[(ci * q + q) % 40][:8] for q in (1, 3, 7))
            out.append((cdna, rs(10) + b1 + _LINKERS[0] + b2 + _LINKERS[1] + b3))
        else:
            read = rs(rng.randrange(5, 40)) + _ANCHOR + cb + rs(12) + "T" * 25 + tx[s : s + 300].translate(_RC)[::-1]
            pos = rng.randrange(len(read))
            out.append((read[:pos] + rng.choice("ACGT") + read[pos + 1 :],))
    return out


def _write(d: Path, recs: list[tuple[str, ...]], spell) -> list[str]:
    d.mkdir()
    paths = []
    for m in range(len(recs[0])):
        paths.append(d / f"R{m + 1}.fastq")
        paths[-1].write_text("".join(f"@r{i}\n{spell(r[m])}\n+\n{'I' * len(r[m])}\n" for i, r in enumerate(recs)))
    return [str(p) for p in paths]


@pytest.mark.parametrize("kind", ["droplet_151bp", "smartseq3", "split_pool", "long_read"])
def test_uracil_reads_match_thymine_reads_through_chemistry_and_counts(tmp_path: Path, ref, kind: str):
    v, txs = ref
    recs = _library(kind, txs)
    want = None
    for name, spell in (("t", str), ("u", lambda s: s.replace("T", "U")), ("ul", lambda s: s.replace("T", "u").lower())):
        fqs = _write(tmp_path / name, recs, spell)
        arg = tuple(fqs) if len(fqs) == 2 else fqs[0]
        chem = v.detect_chemistry(fqs).to_dict()
        ad = v.map_and_quantify(arg)
        got = (chem, probe(arg), list(ad.obs_names), ad.X.toarray())
        if want is None:
            want = got
            assert ad.X.sum() > 0.9 * len(recs)
            continue
        assert got[:3] == want[:3]
        np.testing.assert_array_equal(got[3], want[3])


def test_saved_layout_with_uracil_anchor_still_maps(tmp_path: Path, ref):
    v, txs = ref
    fq = _write(tmp_path / "t", _library("long_read", txs), lambda s: s)[0]
    layout = v.detect_chemistry([fq]).to_dict()
    assert "T" in layout["anchor_seq"]
    want = v.map_and_quantify(fq).X.toarray()
    for name, anc in (("u", layout["anchor_seq"].replace("T", "U")), ("ul", layout["anchor_seq"].replace("T", "u").lower())):
        saved = tmp_path / f"rna_{name}.json"
        saved.write_text(json.dumps({**layout, "anchor_seq": anc}))
        np.testing.assert_array_equal(v.map_and_quantify(fq, layout_from=saved).X.toarray(), want)


def test_uracil_whitelist_1n_and_long_30bp_barcode_and_parallel_gzip_parity(tmp_path: Path):
    """Canonical U/u -> T works across load_whitelist_file (both <=28 bp 1-N rescue and >28 bp
    string-whitelist path) and across the parallel gzip block reader (vernier_gz.hpp)."""
    import gzip
    from vernier import Vernier
    from vernier.chemistry import ChemistrySpec

    g1 = (
        "ACGTACGTTAGCTAGCTAGCGATCGATCGATAGCGCTAGCTAGCATCGATCGTAGCTAGCTA"
        "GCTAGCGATCGATACGATCGTAGCTAGCGATCGATGCTAGCTAGCATCGATCGATCGATAGC"
        "TGATCGATCGATAGCTAGCGATCGATCGTAGCTAGCATCGATCGTAGCTAGCGATCGATCGA"
    )
    fa = tmp_path / "g.fa"
    gtf = tmp_path / "g.gtf"
    fa.write_text(f">chr1\n{g1}\n")
    gtf.write_text(
        'chr1\ttest\tgene\t1\t180\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'chr1\ttest\ttranscript\t1\t180\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\ttest\texon\t1\t180\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
    )
    v = Vernier.from_reference(fa, gtf, n_threads=4)
    cdna_t = g1[10:100]
    cdna_u = cdna_t.replace("T", "U")
    cdna_ul = cdna_u.lower()

    # (a) 16-bp 1-N barcode rescue against T-spelled AND U-spelled whitelists + parallel gzip parity
    cb16_t = "ACGTACGTACGTACGT"
    cb16_u = cb16_t.replace("T", "U")
    cb16_1n_u = "ACGNACGUACGUACGU"  # 1-N + U spelling
    umis_t = ["AAAAAAAAAAAA", "CCCCCCCCCCCC", "GGGGGGGGGGGG", "TTTTTTTTTTTT"]
    r1_t_gz, r2_t_gz = tmp_path / "t16_R1.fastq.gz", tmp_path / "t16_R2.fastq.gz"
    r1_u_gz, r2_u_gz = tmp_path / "u16_R1.fastq.gz", tmp_path / "u16_R2.fastq.gz"
    with gzip.open(r1_t_gz, "wt") as f1t, gzip.open(r2_t_gz, "wt") as f2t,          gzip.open(r1_u_gz, "wt") as f1u, gzip.open(r2_u_gz, "wt") as f2u:
        for k in range(40):
            u = umis_t[k % 4]
            s1t = (cb16_t if k % 2 == 0 else "ACGNACGTACGTACGT") + u
            s1u = (cb16_u if k % 2 == 0 else cb16_1n_u) + u.replace("T", "u")
            s2u = cdna_u if k % 2 == 0 else cdna_ul
            f1t.write(f"@r{k}\n{s1t}\n+\n{'I' * len(s1t)}\n")
            f2t.write(f"@r{k}\n{cdna_t}\n+\n{'I' * len(cdna_t)}\n")
            f1u.write(f"@r{k}\n{s1u}\n+\n{'I' * len(s1u)}\n")
            f2u.write(f"@r{k}\n{s2u}\n+\n{'I' * len(s2u)}\n")
    chem16 = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28))
    ad_t = v.map_and_quantify([r1_t_gz, r2_t_gz], chemistry=chem16, whitelist={cb16_t})
    ad_u_twl = v.map_and_quantify([r1_u_gz, r2_u_gz], chemistry=chem16, whitelist={cb16_t})
    ad_u_uwl = v.map_and_quantify([r1_u_gz, r2_u_gz], chemistry=chem16, whitelist={cb16_u.lower()})
    assert list(ad_t.obs_names) == [cb16_t] == list(ad_u_twl.obs_names) == list(ad_u_uwl.obs_names)
    assert float(ad_t.X.sum()) == float(ad_u_twl.X.sum()) == float(ad_u_uwl.X.sum()) == 4.0

    # (b) 30-bp (>28 bp string whitelist path!) clean barcode with U-spelled whitelist & U-spelled gzip FASTQs
    cb30_t = "ACGTACGTACGTACGTACGTACGTACGTAC"
    cb30_u = cb30_t.replace("T", "U")
    r1_30, r2_30 = tmp_path / "u30_R1.fastq.gz", tmp_path / "u30_R2.fastq.gz"
    with gzip.open(r1_30, "wt") as f1, gzip.open(r2_30, "wt") as f2:
        for k in range(16):
            u = umis_t[k % 4].replace("T", "U")
            f1.write(f"@r{k}\n{cb30_u}{u}\n+\n{'I' * 42}\n")
            f2.write(f"@r{k}\n{cdna_u}\n+\n{'I' * len(cdna_u)}\n")
    chem30 = ChemistrySpec(mode="standard_droplet", cb_stream=0, cdna_stream=1, cb_spans=[(0, 30)], umi_span=(30, 42))
    ad30 = v.map_and_quantify([r1_30, r2_30], chemistry=chem30, whitelist={cb30_u})
    assert list(ad30.obs_names) == [cb30_t]
    assert float(ad30.X.sum()) == 4.0
