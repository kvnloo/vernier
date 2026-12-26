"""A VER5 index must reconstruct the same complete repeat table as a fresh build."""
import base64
import hashlib
import zlib
from pathlib import Path

import pytest
from vernier import Vernier


def test_load_ver5_repeats(tmp_path):
    # Produced with vernier-sc 0.7.0 from the exact FASTA and GTF below. Four
    # canonical words occur on both strands, 257 times each, so VER5 omitted
    # their positions. Three ordinary positions remain in its primary table.
    word = "TGCCGTTTGACTCTAGAGCCAATGTCGAACGGC"
    reverse = word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    seq = "".join((word if i % 2 == 0 else reverse) + "N" for i in range(257))
    fa, gt = tmp_path / "t.fa", tmp_path / "t.gtf"
    fa.write_text(">chr1\n" + seq + "NNNNAGGCTTATCCGAATGGAGTGCACCTAGTAA\n")
    gt.write_text('chr1\tt\tgene\t1\t700\t.\t+\t.\tgene_id "g1";\n' + "".join(
        f'chr1\tt\texon\t{i}\t{j}\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
        for i, j in [(4, 99), (126, 167)]
    ))
    fixture = Path(__file__).with_name("data") / "ver5_repeats.vidx.zlib.b64"
    original = zlib.decompress(base64.b64decode(fixture.read_bytes()))
    assert hashlib.sha256(original).hexdigest() == "b08b6f2e837d6dea8aac6e3f1bc0621e0d42528bcf72590c8b26d236a06f05b7"
    old = tmp_path / "old.vidx"
    old.write_bytes(original)
    fresh = tmp_path / "fresh.vidx"
    Vernier.from_reference(fa, gt, n_threads=2, save_index_path=fresh)
    cached = set(tmp_path.iterdir())
    v = Vernier.load_index(old)
    assert old.read_bytes() == original and set(tmp_path.iterdir()) == cached
    new = tmp_path / "converted.vidx"
    v.index.save(new)
    a, b = new.read_bytes(), fresh.read_bytes()
    assert a[:4] == b"6REV"
    # Only build_sec and the checksum that includes it may differ.
    assert a[:21] == b[:21] and a[29:-8] == b[29:-8]
    Vernier.load_index(new)
    corrupt = tmp_path / "broken.vidx"
    corrupt.write_bytes(original[:-1] + bytes((original[-1] ^ 1,)))
    with pytest.raises(RuntimeError):
        Vernier.load_index(corrupt)
