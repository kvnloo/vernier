"""Reads that match more than 64 places equally well."""
from __future__ import annotations

import random

from vernier import Vernier


def _dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def test_every_tied_locus_is_kept(tmp_path):
    """A read with more than 64 equally good loci must report all of them.

    The chainer orders the best 64 candidates and looks at the next one to see whether the tie goes on. That candidate
    used to be read before the rest had been ordered: when a weaker one happened to sit there, every further tied locus
    was dropped.
    """
    rng = random.Random(5)
    seq = _dna(rng, 120)
    parts, gtf, at = [], [], 0
    for i in range(160):  # a weaker, shorter copy before every full one
        parts.append(_dna(rng, 700))
        at += 700
        copy = seq if i % 2 else seq[:108]
        parts.append(copy)
        if i % 2:
            gtf.append(f'chr1\tsim\texon\t{at + 1}\t{at + 120}\t.\t+\t.\tgene_id "G{i}"; gene_name "G{i}"; transcript_id "T{i}";\n')
        at += len(copy)
    parts.append(_dna(rng, 5000))
    fa, gt, fq, out = tmp_path / "g.fa", tmp_path / "g.gtf", tmp_path / "r.fq", tmp_path / "r.tsv"
    fa.write_text(">chr1\n" + "".join(parts) + "\n")
    gt.write_text("".join(gtf))
    fq.write_text(f"@r0\n{seq}\n+\n{'I' * 120}\n")
    v = Vernier.from_reference(fa, gt, n_threads=2)
    v.index.align_fastq(fq, out, protocol_strand=1, n_threads=1)
    row = out.read_text().splitlines()[0].split("\t")
    genes = set(row[5].split(","))
    assert row[1] == "1" and len(genes) == 80, f"{len(genes)} of 80 tied genes reported"
