"""Paired FASTQ mapping uses read IDs, not filenames, to check synchronization."""
import gzip
import random

import pytest

from vernier import ChemistrySpec, Vernier


@pytest.fixture
def mapped_reads(tmp_path):
    chrom = "".join(random.Random(77).choices("ACGT", k=2400))
    fa, gtf = tmp_path / "ref.fa", tmp_path / "ref.gtf"
    fa.write_text(f">chr1\n{chrom}\n")
    gtf.write_text('chr1\ttest\texon\t101\t2000\t.\t+\t.\tgene_id "g"; transcript_id "t";\n')
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    seqs = ("ACGTACGTACGTACGTCATGACCTTGCA", chrom[200:290])
    chem = ChemistrySpec(mode="paired", cb_stream=0, cdna_stream=1, cb_spans=[(0, 16)],
                         umi_span=(16, 28), cb_len=16, umi_len=12, strand="forward")

    def write(name, ids, mate):
        path = tmp_path / name
        seq = seqs[mate]
        qual = ("FI" * len(seq))[:len(seq)]
        data = "".join(f"@{rid}\r\n{seq}\r\n+\r\n{qual}\r\n" for rid in ids)
        path.write_bytes(gzip.compress(data.encode()) if name.endswith(".gz") else data.encode())
        return path

    return write, lambda r1, r2: v.map_and_quantify((r1, r2), chemistry=chem)


@pytest.mark.parametrize("suffix", [".fq", ".fq.gz"])
def test_mate_names_in_order(mapped_reads, suffix):
    # Illustrative headers: CASAVA, pre-CASAVA, SRA/ENA/DRA export, and renames.
    ids = [
        ("A00123:21:H7K2:1:1101:1234:999 1:N:0:ACGT", "A00123:21:H7K2:1:1101:1234:999 2:N:0:TGCA"),
        ("HWUSI-EAS100R:6:73:941:1973#0/1", "HWUSI-EAS100R:6:73:941:1973#0/2"),
        ("NS500:1:7:812:213#ACGT+TGCA/1", "NS500:1:7:812:213#ACGT+TGCA/2"),
        ("SRR123456.7 1 length=28", "SRR123456.7 2 length=90"),
        ("ERR123456.12 HWI:1:33:1:7/1 length=28", "ERR123456.12 HWI:1:33:1:7/2 length=90"),
        ("DRR123456.82/1", "DRR123456.82/2"),
        ("ERR3487613.1.1", "ERR3487613.1.2"),
        ("SRR123456.371/1 old /1", "SRR123456.371 new /2"),
        ("read00009\tcomment1", "read00009\tcomment2"),
        ("000010", "000010"),
        ("m64000_220101_000000/147262003/ccs", "m64000_220101_000000/147262003/ccs"),
        ("m64000_220101_000000/147262003/0_100", "m64000_220101_000000/147262003/0_100"),
        ("renamed/007/1", "renamed/007/2"),
        ("renamed/008:1/2", "renamed/008:1/1"),
        ("RENAMED/9/12", "RENAMED/9/12"),
        ("8b1f1a10-357c-4eeb-a62d-9bc0bf7dd2f7 runid=abcd", "8b1f1a10-357c-4eeb-a62d-9bc0bf7dd2f7 ch=42"),
    ]
    write, run = mapped_reads
    p, q = write("apple" + suffix, [a for a, _ in ids], 0), write("pear" + suffix, [b for _, b in ids], 1)
    result = run([p], [q])
    assert result.uns["vernier_mapping_stats"]["total_reads"] == len(ids)


@pytest.mark.parametrize("suffix", [".fq", ".fq.gz"])
@pytest.mark.parametrize("fault", ["lanes", "within-lane", "distinct-sra-spots"])
def test_mate_names_out_of_order(mapped_reads, suffix, fault):
    write, run = mapped_reads
    ids = [f"SRR123456.{i}" for i in range(1, 97)]
    wrong = ids.copy()
    if fault == "within-lane":
        wrong[-2], wrong[-1] = wrong[-1], wrong[-2]
    if fault == "distinct-sra-spots":
        wrong[0] = "SRR123456.2"  # .1 and .2 are different spots, not mate suffixes.
    second = ids[::-1] if fault == "lanes" else wrong
    r1 = [write("one" + suffix, ids, 0), write("two" + suffix, second, 0)]
    r2 = [write("three" + suffix, ids, 1), write("four" + suffix, ids[::-1] if fault == "lanes" else ids, 1)]
    if fault == "lanes":
        assert run(r1, r2).uns["vernier_mapping_stats"]["total_reads"] == 2 * len(ids)
        r2.reverse()
    with pytest.raises(RuntimeError, match="Paired FASTQ read name mismatch") as exc:
        run(r1, r2)
    fi = 0 if fault == "lanes" else 1
    assert str(r1[fi]) in str(exc.value) and str(r2[fi]) in str(exc.value)
