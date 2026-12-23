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
