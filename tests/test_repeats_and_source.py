"""Reads inside high-copy repeats must reach their own copy, and reads of another genome must not be counted."""
import math
import random
import re

import pytest

from vernier import ChemistrySpec, Vernier

B = "ACGT"


def _mutate(rng, s, rate):
    return "".join(rng.choice([b for b in B if b != c]) if rng.random() < rate else c for c in s)


def _rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _align(v, tmp_path, reads, quals, name):
    fq, out = tmp_path / f"{name}.fq", tmp_path / f"{name}.tsv"
    fq.write_text("".join(f"@{i}\n{s}\n+\n{q}\n" for i, (s, q) in enumerate(zip(reads, quals))))
    info = v.index.align_fastq(str(fq), str(out), protocol_strand=0, n_threads=2)
    return info, [ln.split("\t") for ln in out.read_text().splitlines()]


@pytest.fixture(scope="module")
def repeats(tmp_path_factory):
    """900 copies of one 300 bp element, 2% from the ancestor, half of them on the other strand, each in its own gene."""
    d = tmp_path_factory.mktemp("rep")
    rng = random.Random(71)
    element = "".join(rng.choices(B, k=300))
    seq, genes, copies = "", [], []
    for i in range(900):
        seq += "".join(rng.choices(B, k=200))
        c = _mutate(rng, element, 0.02)
        c = c if i % 2 else _rc(c)
        genes.append((len(seq) + 1, len(seq) + 300))
        copies.append(c)
        seq += c
    seq += "".join(rng.choices(B, k=200))
    (d / "g.fa").write_text(">chr1\n" + seq + "\n")
    (d / "g.gtf").write_text("".join(
        f'chr1\tt\t{k}\t{a}\t{b}\t.\t+\t.\tgene_id "G{i}"; transcript_id "T{i}";\n' for i, (a, b) in enumerate(genes) for k in ("gene", "exon")))
    return Vernier.from_reference(d / "g.fa", d / "g.gtf", n_threads=2), copies, seq


def test_reads_in_repeats_reach_their_own_copy(repeats, tmp_path):
    v, copies, _ = repeats
    rng = random.Random(72)
    reads, truth, starts = [], [], []
    for i, c in enumerate(copies):
        for _ in range(3):
            a = rng.randrange(0, 300 - 91)
            s = _mutate(rng, c[a:a + 91], 0.002)
            reads.append(s if rng.random() < 0.5 else _rc(s))
            truth.append(f"G{i}")
            starts.append(a)
    _, rows = _align(v, tmp_path, reads, ["F" * 90 + ":"] * len(reads), "rep")
    # Several copies can fit a read equally well; what must never happen is that none of the best ones is reported.
    element_frame = [c if i % 2 else _rc(c) for i, c in enumerate(copies)]
    missed = 0
    for r, s, t, a in zip(rows, reads, truth, starts):
        i = int(t[1:])
        a = a if i % 2 else 300 - 91 - a
        near = [w[a:a + 91] for w in element_frame]
        s = min((s, _rc(s)), key=lambda q: sum(p != b for p, b in zip(q, near[i])))
        d = [sum(p != b for p, b in zip(s, w)) for w in near]
        missed += not ({f"G{k}" for k, v_ in enumerate(d) if v_ == min(d)} & set(r[5].split(",")))
    # Left over: a sequencing error leaves only stretches shared by more copies than are ever listed.
    assert missed <= 0.02 * len(reads), (missed, len(reads))
    # the mirror image of every read has the same answer
    _, mirrored = _align(v, tmp_path, [_rc(s) for s in reads], [":" + "F" * 90] * len(reads), "rep_rc")
    assert [r[5] for r in rows] == [r[5] for r in mirrored]


def test_index_round_trip_keeps_frequent_seeds(repeats, tmp_path):
    v, copies, _ = repeats
    v.index.save(str(tmp_path / "i.vidx"))
    w = Vernier.load_index(str(tmp_path / "i.vidx"))
    reads = [c[100:191] for c in copies]
    q = ["F" * 90 + ":"] * len(reads)
    assert _align(v, tmp_path, reads, q, "a")[1] == _align(w, tmp_path, reads, q, "b")[1]


def test_reads_of_another_genome_are_refused(repeats, tmp_path):
    v, _, seq = repeats
    rng = random.Random(73)
    starts = [500 * i + 40 for i in range(800)]              # unique sequence between the repeats
    own = [_mutate(rng, seq[a:a + 91], 0.003) for a in starts]
    allele = [_mutate(rng, seq[a:a + 91], 0.02) for a in starts]
    other = [_mutate(rng, seq[a:a + 91], 0.13) for a in starts]
    q = ["F" * 45 + ":" + "F" * 45] * len(starts)
    kept = {}
    for name, reads in (("own", own), ("allele", allele), ("other", other)):
        info, rows = _align(v, tmp_path, reads, q, name)
        assert info["quality_informative"]
        kept[name] = sum(r[1] == "1" for r in rows) / len(rows)
    assert kept["own"] > 0.995 and kept["allele"] > 0.97 and kept["other"] < 0.15, kept
    # the same differences are no evidence of another genome where the bases are doubtful ...
    doubtful = []
    for s, a in zip(other, starts):
        doubtful.append("".join("F" if x == y else "&" for x, y in zip(s, seq[a:a + 91])))
    before = kept["other"]
    after = sum(r[1] == "1" for r in _align(v, tmp_path, other, doubtful, "doubtful")[1]) / len(other)
    assert after > before + 0.3, (before, after)
    # Where every base claims one and the same quality, the error rate is learned from the reads themselves.
    mixed = own + own + other[:200]
    info, rows = _align(v, tmp_path, mixed, ["I" * 91] * len(mixed), "flat")
    assert not info["quality_informative"]
    called = [r[1] == "1" for r in rows]
    # (These reads lie outside genes, so nothing but the reads themselves tells an allele from a foreign read.)
    assert sum(called[:1600]) > 0.995 * 1600 and sum(called[1600:]) < 0.15 * 200, (sum(called[:1600]), sum(called[1600:]))


def test_constant_qualities_do_not_hide_a_foreign_library(repeats, tmp_path):
    """Two libraries that differ from the genome at the same rate and claim one quality for every base. In one the differences
    belong to another genome, so overlapping reads repeat them; in the other they are errors of the instrument."""
    v, _, seq = repeats
    rng = random.Random(77)
    beast = _mutate(rng, seq, 0.09)
    starts = [500 * i + 20 + rng.randrange(60) for i in range(800) for _ in range(3)]
    foreign = [_mutate(rng, beast[a:a + 91], 0.002) for a in starts]
    noisy = [_mutate(rng, seq[a:a + 91], 0.09) for a in starts]
    share = {}
    for name, reads in (("foreign", foreign), ("noisy", noisy)):
        info, rows = _align(v, tmp_path, reads, ["?" * 91] * len(reads), "flat_" + name)
        assert not info["quality_informative"]
        mapped = sum(r[1] == "1" for r in rows)
        share[name] = mapped / max(1, mapped + info["n_unlike_genome"])
    assert share["foreign"] < 0.1 and share["noisy"] > 0.98, share


@pytest.fixture(scope="module")
def genes(tmp_path_factory):
    """60 spliced genes; the first also has an unspliced copy elsewhere, the second lies inside a longer read-through gene."""
    d = tmp_path_factory.mktemp("genes")
    rng = random.Random(81)
    ex, txs, seq = [], [], "".join(rng.choices(B, k=500))
    for g in range(60):
        exons = ["".join(rng.choices(B, k=400)), "".join(rng.choices(B, k=700))]
        a = len(seq) + 1
        seq += exons[0] + "GT" + "".join(rng.choices(B, k=596)) + "AG"
        b = len(seq) + 1
        seq += exons[1]
        ex.append([(a, a + 399), (b, b + 699)])
        txs.append("".join(exons))
        seq += ("GT" + "".join(rng.choices(B, k=996)) + "AG" + "".join(rng.choices(B, k=1500))) if g == 1 else ""
        seq += "".join(rng.choices(B, k=500))
    copy = len(seq) + 1
    seq += txs[0] + "".join(rng.choices(B, k=500))
    rows = [(f"G{g}", e) for g, e in enumerate(ex)]
    rows += [("COPY", [(copy, copy + 1099)]), ("THROUGH", ex[1] + [(ex[1][1][1] + 1001, ex[1][1][1] + 2500)])]
    (d / "g.fa").write_text(">chr1\n" + seq + "\n")
    (d / "g.gtf").write_text("".join(
        f'chr1\tt\texon\t{a}\t{b}\t.\t+\t.\tgene_id "{n}"; transcript_id "T{n}";\n' for n, e in rows for a, b in e))
    return Vernier.from_reference(d / "g.fa", d / "g.gtf", n_threads=2), txs


def _count(v, tmp_path, reads, name):
    """reads: (barcode, umi, cDNA, quality) -> AnnData"""
    r1, r2 = tmp_path / f"{name}_R1.fq", tmp_path / f"{name}_R2.fq"
    r1.write_text("".join(f"@{i}\n{c}{u}\n+\n{'F' * 28}\n" for i, (c, u, _, _) in enumerate(reads)))
    r2.write_text("".join(f"@{i}\n{s}\n+\n{q}\n" for i, (_, _, s, q) in enumerate(reads)))
    spec = ChemistrySpec(mode="10x", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)], umi_span=(16, 28), cb_len=16, umi_len=12, cdna_median_len=91)
    return v.map_and_quantify([str(r1), str(r2)], chemistry=spec)


def _three_prime(rng, tx):
    a = len(tx) - 91 - min(int(rng.expovariate(1 / 150)), len(tx) - 91)
    return tx[a:a + 91]


def _tag(rng, n):
    return "".join(rng.choices(B, k=n))


def test_foreign_cells_and_stray_foreign_reads_are_refused_but_alleles_stay(genes, tmp_path):
    v, txs = genes
    rng = random.Random(82)
    person = [_mutate(rng, t, 0.001) for t in txs]
    person[5] = _mutate(rng, txs[5], 0.04)                    # one gene in a version far from the reference
    beast = [_mutate(rng, t, 0.13) for t in txs]
    qual = "F" * 40 + ":" + "F" * 50
    own_cells, foreign_cells = [_tag(rng, 16) for _ in range(20)], [_tag(rng, 16) for _ in range(5)]
    own = [(c, _tag(rng, 12), _three_prime(rng, person[rng.randrange(60)]), qual) for c in own_cells for _ in range(300)]
    allele = [(c, _tag(rng, 12), _three_prime(rng, person[5]), qual) for c in own_cells for _ in range(10)]
    foreign = [(c, _tag(rng, 12), _three_prime(rng, beast[rng.randrange(60)]), qual) for c in foreign_cells for _ in range(300)]
    stray = [(rng.choice(own_cells), _tag(rng, 12), _three_prime(rng, beast[rng.randrange(60)]), qual) for _ in range(300)]
    alone = _count(v, tmp_path, own + allele, "own")
    both = _count(v, tmp_path, own + allele + foreign + stray, "both")
    assert alone.X.sum() > 0.99 * len(own + allele)
    of = {n: i for i, n in enumerate(both.var["gene_id"])}
    assert both[own_cells].X[:, of["G5"]].sum() > 0.97 * alone[own_cells].X[:, of["G5"]].sum()
    in_foreign = sum(both[c].X.sum() for c in foreign_cells if c in both.obs_names)
    assert in_foreign < 0.02 * len(foreign), in_foreign
    assert abs(both[own_cells].X.sum() - alone[own_cells].X.sum()) < 0.25 * len(stray)
    stats = both.uns["vernier_mapping_stats"]
    assert stats["unlike_genome"] > 0.8 * len(foreign)


def test_reads_go_to_the_gene_that_would_put_them_there(genes, tmp_path):
    """Reads near the end of a gene are its own, not those of a read-through gene ending far away."""
    v, txs = genes
    rng = random.Random(83)
    cells = [_tag(rng, 16) for _ in range(10)]
    reads = [(c, _tag(rng, 12), _three_prime(rng, txs[g]), "F" * 40 + ":" + "F" * 50) for c in cells for g in range(1, 60) for _ in range(10)]
    a = _count(v, tmp_path, reads, "through")
    n = dict(zip(a.var["gene_id"], a.X.sum(0).A1 if hasattr(a.X.sum(0), "A1") else a.X.sum(0)))
    assert n["G1"] > 0.9 * 100 and n["THROUGH"] < 0.1 * 100, (n["G1"], n["THROUGH"])


def test_a_known_junction_costs_nothing(genes, tmp_path):
    """A read crossing into the next exon fits the spliced gene exactly as well as an unspliced copy, by however few bases."""
    v, txs = genes
    reads, wrong = [], 0
    for over in range(1, 90):
        reads.append(txs[0][400 - (91 - over):400 + over])
    _, rows = _align(v, tmp_path, reads, ["F" * 90 + ":"] * len(reads), "junction")
    for r in rows:
        w = dict(zip(r[5].split(","), r[14].split(",")))
        wrong += not (w.get("G0") == "255" and w.get("COPY") == "255")
    assert wrong == 0, wrong


def test_one_variant_does_not_move_a_gene_to_its_unspliced_copy(tmp_path):
    """60 spliced genes, each with an unexpressed copy differing at three places; the person has the copy's base at one."""
    rng = random.Random(84)
    seq, gtf, reads_from = "".join(rng.choices(B, k=500)), [], []

    def add(name, exons):
        nonlocal seq
        for k, e in enumerate(exons):
            if k:
                seq += "GT" + "".join(rng.choices(B, k=596)) + "AG"
            gtf.append(f'chr1\tt\texon\t{len(seq) + 1}\t{len(seq) + len(e)}\t.\t+\t.\tgene_id "{name}"; transcript_id "T{name}";\n')
            seq += e
        seq += "".join(rng.choices(B, k=500))

    for g in range(60):
        tx = "".join(rng.choices(B, k=900))
        copy = list(tx)
        for at in (100, 400, 780):
            copy[at] = rng.choice([b for b in B if b != tx[at]])
        add(f"G{g}", [tx[:350], tx[350:]])
        add(f"C{g}", ["".join(copy)])
        reads_from.append(tx[:780] + copy[780] + tx[781:] if g % 6 == 0 else tx)   # one gene in six carries the variant
    (tmp_path / "g.fa").write_text(">chr1\n" + seq + "\n")
    (tmp_path / "g.gtf").write_text("".join(gtf))
    v = Vernier.from_reference(tmp_path / "g.fa", tmp_path / "g.gtf", n_threads=2)
    cells = [_tag(rng, 16) for _ in range(10)]
    reads = [(c, _tag(rng, 12), _three_prime(rng, t), "F" * 40 + ":" + "F" * 50) for c in cells for t in reads_from for _ in range(20)]
    a = _count(v, tmp_path, reads, "copy")
    is_copy = [k[0] == "C" for k in a.var["gene_id"]]
    copies = float(a.X[:, [i for i, c in enumerate(is_copy) if c]].sum())
    own = 10 * 20 * 10                                        # all molecules of the ten genes with the variant
    assert copies < 0.5 * own, (copies, own)


def _noisy(rng, s, rate):
    """Substitutions, lost and gained bases, as in nanopore reads; returns the read and which bases are wrong."""
    out, bad = [], []
    for c in s:
        u = rng.random()
        if u < 0.4 * rate:
            out.append(rng.choice([b for b in B if b != c]))
            bad.append(True)
        elif u < 0.7 * rate:
            continue
        else:
            out.append(c)
            bad.append(False)
            if u > 1 - 0.3 * rate:
                out.append(rng.choice(B))
                bad.append(True)
    return "".join(out), bad


@pytest.fixture(scope="module")
def retrocopies(tmp_path_factory):
    """40 genes of six exons, two of them 30 bases long, each with an unspliced copy that ends in its own run of A."""
    d = tmp_path_factory.mktemp("retro")
    rng = random.Random(91)
    seq, gtf, txs = _tag(rng, 500), [], {}

    def add(name, exons):
        nonlocal seq
        for k, e in enumerate(exons):
            if k:
                seq += "GT" + _tag(rng, 396) + "AG"
            gtf.append(f'chr1\tt\texon\t{len(seq) + 1}\t{len(seq) + len(e)}\t.\t+\t.\tgene_id "{name}"; transcript_id "T{name}";\n')
            seq += e
        txs[name] = "".join(exons)

    for g in range(40):
        exons = [_tag(rng, n) for n in (60, 30, 90, 30, 80, 110)]
        copy = list("".join(exons))
        for at in (45, 200, 330):
            copy[at] = rng.choice([b for b in B if b != copy[at]])
        add(f"G{g}", exons)
        seq += _tag(rng, 500)
        add(f"C{g}", ["".join(copy)])
        seq += "A" * 25 + _tag(rng, 500)
    (d / "g.fa").write_text(">chr1\n" + seq + "\n")
    (d / "g.gtf").write_text("".join(gtf))
    return Vernier.from_reference(d / "g.fa", d / "g.gtf", n_threads=2), txs


def test_noisy_long_reads_choose_between_a_gene_and_its_unspliced_copy(retrocopies, tmp_path):
    v, txs = retrocopies
    rng = random.Random(92)
    truth = [n for n in txs for _ in range(25)]
    noisy = [_noisy(rng, txs[n] + "A" * 30 + "CTGTCTCTTATACACATCT", 0.06) for n in truth]
    reads = [s if k % 2 else _rc(s) for k, (s, _) in enumerate(noisy)]
    quals = ["".join("&" if e else "5" for e in (b if k % 2 else b[::-1])) for k, (_, b) in enumerate(noisy)]
    _, rows = _align(v, tmp_path, reads, quals, "long")
    wrong = {"G": 0, "C": 0}
    for r, n in zip(rows, truth):
        ids, w = r[5].split(","), r[14].strip().split(",")
        wrong[n[0]] += n not in [i for i, y in zip(ids, w) if y == "255"]
    assert wrong["G"] <= 0.03 * 1000 and wrong["C"] <= 0.03 * 1000, wrong
    # the path in the CIGAR is as long as the read, and the mirror image of a read lands in the same place
    _, mirror = _align(v, tmp_path, [_rc(s) for s in reads], [q[::-1] for q in quals], "mirror")
    assert [(r[1], r[2], r[3], r[5]) for r in rows] == [(r[1], r[2], r[3], r[5]) for r in mirror]
    for r, s in zip(rows, reads):
        if r[1] == "1":
            assert sum(int(k) for k, op in re.findall(r"(\d+)([MIS=X])", r[8])) == len(s)


def test_overconfident_qualities_do_not_make_reads_foreign(retrocopies, tmp_path):
    """Qualities five points too high: errors look like divergence, but they still grow rarer as the quality rises."""
    v, txs = retrocopies
    rng = random.Random(93)
    reads, quals = [], []
    for k in range(1500):
        s, q = [], []
        for c in txs[f"G{k % 40}"]:
            p = min(0.5, 0.09 * rng.gammavariate(0.8, 1.25) + 0.002)
            s.append(rng.choice([b for b in B if b != c]) if rng.random() < p else c)
            q.append(chr(33 + min(45, max(2, round(-10 * math.log10(p) + 5)))))
        reads.append("".join(s))
        quals.append("".join(q))
    info, rows = _align(v, tmp_path, reads, quals, "over")
    assert sum(r[1] == "1" for r in rows) > 0.97 * len(rows), info
    assert info["quality_excess"] > 1.5


def test_an_end_annotated_a_few_bases_short_does_not_take_a_genes_reads(tmp_path):
    """30 pairs: a gene, and a longer one that starts far upstream and ends at the same place, annotated 7 bases short."""
    rng = random.Random(94)
    seq, gtf, txs = _tag(rng, 500), [], []
    for g in range(30):
        ex = []
        for k, n in enumerate((300, 300, 400, 600)):
            if k:
                seq += "GT" + _tag(rng, 596) + "AG"
            ex.append((len(seq) + 1, len(seq) + n))
            seq += _tag(rng, n)
        for name, e in ((f"G{g}", ex[2:]), (f"L{g}", ex[:3] + [(ex[3][0], ex[3][1] - 7)])):
            gtf += [f'chr1\tt\texon\t{a}\t{b}\t.\t+\t.\tgene_id "{name}"; transcript_id "T{name}";\n' for a, b in e]
        txs.append("".join(seq[a - 1:b] for a, b in ex[2:]))
        seq += _tag(rng, 500)
    (tmp_path / "g.fa").write_text(">chr1\n" + seq + "\n")
    (tmp_path / "g.gtf").write_text("".join(gtf))
    v = Vernier.from_reference(tmp_path / "g.fa", tmp_path / "g.gtf", n_threads=2)
    reads = [(c, _tag(rng, 12), _three_prime(rng, t), "F" * 40 + ":" + "F" * 50) for c in [_tag(rng, 16) for _ in range(8)] for t in txs for _ in range(20)]
    a = _count(v, tmp_path, reads, "ends")
    own = float(a.X[:, [i for i, n in enumerate(a.var["gene_id"]) if n[0] == "G"]].sum())
    assert own > 0.9 * float(a.X.sum()), (own, float(a.X.sum()))


def test_a_one_exon_gene_inside_a_spliced_one_is_no_unspliced_copy(tmp_path):
    """Constant segments of immunoglobulins are annotated as one exon and again as the last exon of a spliced gene. In a library
    that hardly expresses one-exon genes, reads of the shared exon must not all go to the spliced one."""
    rng = random.Random(84)
    seq, gtf, txs = _tag(rng, 500), [], []
    for g in range(80):
        exons, out = [_tag(rng, 300), _tag(rng, 400)], []
        for k, e in enumerate(exons):
            if k:
                seq += "GT" + _tag(rng, 396) + "AG"
            out.append((len(seq) + 1, len(seq) + len(e)))
            seq += e
        seq += _tag(rng, 600)
        gtf.append((f"S{g}", out))
        txs.append("".join(exons))
        if g == 0:
            gtf.append(("SEGMENT", out[1:]))
        silent = _tag(rng, 500)
        gtf.append((f"SILENT{g}", [(len(seq) + 1, len(seq) + 500)]))
        seq += silent + _tag(rng, 600)
    (tmp_path / "g.fa").write_text(f">chr1\n{seq}\n")
    (tmp_path / "g.gtf").write_text("".join(
        f'chr1\tt\texon\t{a}\t{b}\t.\t+\t.\tgene_id "{n}"; transcript_id "T{n}";\n' for n, e in gtf for a, b in e))
    v = Vernier.from_reference(tmp_path / "g.fa", tmp_path / "g.gtf", n_threads=2)
    cells, qual = [_tag(rng, 16) for _ in range(20)], "F" * 91
    reads = [(c, _tag(rng, 12), _three_prime(rng, txs[rng.randrange(80)]), qual) for c in cells for _ in range(300)]
    reads += [(c, _tag(rng, 12), _three_prime(rng, txs[0][300:]), qual) for c in cells for _ in range(20)]
    a = _count(v, tmp_path, reads, "segment")
    of = {n: i for i, n in enumerate(a.var["gene_id"])}
    segment, whole = (float(a.X[:, of[n]].sum()) for n in ("SEGMENT", "S0"))
    assert segment > 0.25 * (segment + whole), (segment, whole)
