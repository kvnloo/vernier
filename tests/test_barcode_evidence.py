"""What counts as evidence for a cell barcode: agreement beyond chance, between different molecules, over the whole barcode."""
import os
import random

import pytest

from vernier.chemistry import UnresolvedChemistryError, infer_chemistry

B = "ACGT"


class _Maps:
    """Stands in for an index: the first file does not map, the second does."""

    def probe_mappability(self, path, n):
        return 0.9 if "_2" in os.path.basename(str(path)) or "probe_1" in os.path.basename(str(path)) else 0.05


def _write(tmp_path, pairs):
    paths = [tmp_path / "x_1.fq", tmp_path / "x_2.fq"]
    for k, p in enumerate(paths):
        p.write_text("".join(f"@r{i}\n{pr[k]}\n+\n{'I' * len(pr[k])}\n" for i, pr in enumerate(pairs)))
    return [str(p) for p in paths]


def _seq(rng, n):
    return "".join(rng.choices(B, k=n))


def _err(rng, s, rate=0.003):
    return "".join(rng.choice(B) if rng.random() < rate else c for c in s)


def test_fragments_of_one_molecule_are_not_two_molecules_of_a_cell(tmp_path):
    """Deep library: most read pairs that share a barcode are fragments of one molecule and share its UMI too."""
    rng = random.Random(1)
    cells = [_seq(rng, 16) for _ in range(5000)]
    pairs = []
    for _ in range(1500):
        head = rng.choice(cells) + _seq(rng, 12)
        cdna = _seq(rng, 900)
        for _ in range(8):
            at = rng.randrange(810)
            pairs.append((_err(rng, head), cdna[at : at + 90]))
    rng.shuffle(pairs)
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert (spec.cb_spans, spec.umi_span) == ([(0, 16)], (16, 28))


def test_six_base_well_barcodes_behind_the_umi(tmp_path):
    rng = random.Random(2)
    wells = [_seq(rng, 6) for _ in range(96)]
    pairs = [(_err(rng, _seq(rng, 6) + rng.choice(wells)), _seq(rng, 75)) for _ in range(10000)]
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert (spec.cb_spans, spec.umi_span) == ([(6, 12)], (0, 6))


@pytest.mark.parametrize("stray", [0.0, 0.3])
def test_the_primers_run_of_t_is_never_the_barcode(tmp_path, stray):
    """Untrimmed reads: barcode, UMI, a run of T of uneven length along which reads slip, then cDNA. Some reads have no bead part."""
    rng = random.Random(3)
    cells = [_seq(rng, 12) for _ in range(3000)]
    pairs = []
    for _ in range(12000):
        run = "T" * rng.choice((18, 22, 25, 30, 34))
        run = "".join(rng.choice("ACG") if rng.random() < 0.06 else c for c in run)
        head = _seq(rng, rng.randrange(8, 26)) if rng.random() < stray else rng.choice(cells) + _seq(rng, 8)
        pairs.append((_err(rng, head + run + _seq(rng, 101))[:101], _seq(rng, 90)))
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert spec.cb_spans == [(0, 12)]
    assert spec.umi_span[0] == 12


def test_a_frequent_contaminant_does_not_lengthen_the_barcode(tmp_path):
    """Seven-base wells and an eight-base UMI; one read in twelve is a stray sequence cut at a few places."""
    rng = random.Random(4)
    wells = [_seq(rng, 7) for _ in range(384)]
    stray = _seq(rng, 40)
    pairs = []
    for _ in range(10000):
        at = rng.randrange(6)
        head = stray[at : at + 15] if rng.random() < 1 / 12 else rng.choice(wells) + _seq(rng, 8)
        pairs.append((_err(rng, head), _seq(rng, 75)))
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert (spec.cb_spans, spec.umi_span) == ([(0, 7)], (7, 15))


@pytest.mark.parametrize("seed", range(5))
def test_random_technical_reads_hold_no_barcode(tmp_path, seed):
    rng = random.Random(100 + seed)
    pairs = [(_seq(rng, 28), _seq(rng, 90)) for _ in range(10000)]
    try:
        spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    except ValueError:
        return
    assert not spec.cb_spans


def test_pieces_of_one_sequence_are_not_a_barcode(tmp_path):
    """Random technical read, cDNA on the other mate: overlapping fragments agree with each other, but less and less along the
    read, where a barcode ends from one base to the next."""
    rng = random.Random(5)
    genes = [_seq(rng, 900) for _ in range(400)]
    pairs = []
    for _ in range(12000):
        g, at = rng.choice(genes), int(810 * rng.random() ** 3)
        pairs.append((_seq(rng, 28), _err(rng, g[at : at + 90])))
    with pytest.raises(UnresolvedChemistryError):
        infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())


def test_a_barcode_position_that_hardly_varies_does_not_split_the_part(tmp_path):
    """Third round of a split-pool library from a few wells that share their sixth base."""
    rng = random.Random(6)
    first, second = ([_seq(rng, 8) for _ in range(96)] for _ in range(2))
    third = [s[:5] + "C" + s[6:] for s in (_seq(rng, 8) for _ in range(12))]
    l1, l2 = _seq(rng, 12), _seq(rng, 12)
    cells = [(rng.choice(first), rng.choice(second), rng.choice(third)) for _ in range(300)]
    pairs = []
    for _ in range(12000):
        a, b, c = rng.choice(cells)
        pairs.append((_err(rng, _seq(rng, 10) + a + l1 + b + l2 + c), _seq(rng, 75)))
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert spec.cb_spans == [(10, 18), (30, 38), (50, 58)] and spec.umi_span == (0, 10)


def test_barcode_in_one_of_two_kinds_of_reads(tmp_path):
    """Fragments ligated in either orientation: half the reads start with one fixed sequence and hold a barcode in three parts,
    the other half start with another and hold cDNA."""
    rng = random.Random(7)
    wells = [[_seq(rng, 10) for _ in range(96)] for _ in range(3)]
    front, back, l1, l2 = _seq(rng, 30), _seq(rng, 30), _seq(rng, 4), _seq(rng, 4)
    cells = [[rng.choice(w) for w in wells] for _ in range(400)]
    pairs = []
    for _ in range(16000):
        a, b, c = rng.choice(cells)
        head = front + a + l1 + b + l2 + c + _seq(rng, 8) + "T" * 20 + _seq(rng, 40)
        cdna = back + _seq(rng, 106)
        pairs.append((_err(rng, head), _err(rng, cdna)) if rng.random() < 0.5 else (_err(rng, cdna), _err(rng, head)))
    spec = infer_chemistry(_write(tmp_path, pairs), native_index=_Maps())
    assert spec.cb_spans == [(30, 40), (44, 54), (58, 68)] and spec.umi_span == (68, 76)
