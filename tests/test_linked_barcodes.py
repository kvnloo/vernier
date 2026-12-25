"""Barcodes in several linker-joined parts: planted truth, look-alikes that must be refused, and splice-layer independence of X."""
import random

import pytest

from vernier._native_bridge import fit_linked_layout
from vernier.chemistry import _parse_linked

L1, L2 = "GTGGCCGATGTTTCGCATCGGCGTACGACT", "ATCCACGTGCTTGAGACTGTGG"


def _mk(seed):
    r = random.Random(seed)
    return r, (lambda n: "".join(r.choice("ACGT") for _ in range(n)))


@pytest.mark.parametrize("hexamer", [0.0, 0.75])
def test_split_pool_with_shifted_reads_is_found(hexamer):
    r, rs = _mk(1)
    w = [[rs(8) for _ in range(96)] for _ in range(4)]
    cells = [tuple(r.randrange(96) for _ in range(3)) for _ in range(250)]
    genes = [rs(400) for _ in range(300)]
    tech, bio = [], []
    for _ in range(8000):
        x, y, z = r.choice(cells)
        tail = w[3][z] + rs(60) if r.random() < hexamer else w[2][z] + "T" * 15 + rs(45)
        s = rs(10) + w[0][x] + L1 + w[1][y] + L2 + tail
        tech.append(s[r.choice((0, 0, 1, 2, 3)):][:115])
        o = r.randrange(300)
        bio.append(r.choice(genes)[o:o + 90])
    spans, umi = _parse_linked(fit_linked_layout(tech, bio))
    assert spans == [(10, 18), (48, 56), (78, 86)] and umi == (0, 10)


@pytest.mark.parametrize("cells,genes,types", [(10, 40, 3), (25, 12, 8), (100, 40, 8), (1000, 200, 8)])
def test_ordinary_barcode_with_recurrent_insert_is_not_split_pool(cells, genes, types):
    r, rs = _mk(cells + genes)
    cb = [rs(16) for _ in range(cells)]
    kind = [r.randrange(types) for _ in range(cells)]
    end, body = [rs(60) for _ in range(genes)], [rs(400) for _ in range(genes)]
    weight = [[r.paretovariate(0.7) for _ in range(genes)] for _ in range(types)]
    tech, bio = [], []
    for _ in range(8000):
        c = r.randrange(cells)
        g = r.choices(range(genes), weight[kind[c]])[0]
        tech.append((cb[c] + rs(12) + "T" * 20 + end[g])[:68])
        o = r.randrange(300)
        bio.append(body[g][o:o + 90])
    assert fit_linked_layout(tech, bio) == ""


def test_scrambled_linkers_are_refused():
    r, rs = _mk(3)
    w = [[rs(8) for _ in range(96)] for _ in range(3)]
    cells = [tuple(r.randrange(96) for _ in range(3)) for _ in range(250)]
    tech = []
    for _ in range(8000):
        x, y, z = r.choice(cells)
        tech.append(rs(10) + w[0][x] + "".join(r.sample(L1, 30)) + w[1][y] + "".join(r.sample(L2, 22)) + w[2][z])
    assert fit_linked_layout(tech, [rs(90) for _ in tech]) == ""
