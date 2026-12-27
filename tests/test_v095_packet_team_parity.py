"""Exact bit-for-bit thread-count (1t/4t/16t) and repeated-run parity tests for v0.9.5 PacketTeam."""
from __future__ import annotations

import random
from pathlib import Path
import numpy as np
from vernier import Vernier


def _rand_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choices("ACGT", k=n))


def test_v095_packet_team_exact_thread_and_repeat_parity(tmp_path: Path):
    """PacketTeam must produce bit-identical (0.0 max_dX, 0.0 max_dp) outputs across 1t, 4t, and 16t and repeated runs."""
    rng = random.Random(10101)
    exons = [_rand_dna(rng, 500) for _ in range(40)]
    fa = tmp_path / "ref.fa"
    gtf = tmp_path / "ref.gtf"
    seq_parts, gtf_lines, pos = [], [], 1
    for i, ex in enumerate(exons):
        pad = _rand_dna(rng, 150)
        seq_parts.append(ex + pad)
        s, e = pos, pos + len(ex) - 1
        gid, tid = f"G{i:03d}", f"T{i:03d}"
        gtf_lines.append(f'chr1\tsim\tgene\t{s}\t{e}\t.\t+\t.\tgene_id "{gid}"; gene_name "{gid}";\n')
        gtf_lines.append(f'chr1\tsim\ttranscript\t{s}\t{e}\t.\t+\t.\tgene_id "{gid}"; transcript_id "{tid}"; gene_name "{gid}";\n')
        gtf_lines.append(f'chr1\tsim\texon\t{s}\t{e}\t.\t+\t.\tgene_id "{gid}"; transcript_id "{tid}"; gene_name "{gid}";\n')
        pos += len(ex) + len(pad)
    fa.write_text(">chr1\n" + "".join(seq_parts) + "\n")
    gtf.write_text("".join(gtf_lines))

    cbs = [_rand_dna(rng, 16) for _ in range(60)]
    soup = [_rand_dna(rng, 16) for _ in range(240)]
    r1, r2 = tmp_path / "r1.fq", tmp_path / "r2.fq"
    with open(r1, "w") as f1, open(r2, "w") as f2:
        for i in range(40000):
            cb = cbs[i % 60] if i < 30000 else soup[i % 240]
            umi = _rand_dna(rng, 10)
            ex = exons[i % 40]
            off = (i * 11) % 380
            cdna = ex[off:off + 85]
            f1.write(f"@r{i}\n{cb}{umi}\n+\n{'I'*26}\n")
            f2.write(f"@r{i}\n{cdna}\n+\n{'I'*85}\n")

    idx_path = tmp_path / "ref.vidx"
    v_build = Vernier.from_reference(fa, gtf, n_threads=4)
    v_build.index.save(str(idx_path))

    ads = []
    for nt in (1, 4, 16, 4):
        v = Vernier.load_index(idx_path, n_threads=nt)
        ads.append((nt, v.map_and_quantify([str(r1), str(r2)], protocol_strand="forward")))

    ref_nt, ad0 = ads[0]
    assert ad0.n_obs >= 200
    for nt, ad in ads[1:]:
        assert set(ad.obs_names) == set(ad0.obs_names), f"obs mismatch {ref_nt}t vs {nt}t"
        ad_al = ad[ad0.obs_names, ad0.var_names]
        diff = (ad_al.X - ad0.X).tocsr()
        max_dx = float(np.abs(diff.data).max()) if diff.nnz else 0.0
        max_dp = float(np.abs(ad_al.obs["p_cell"].to_numpy() - ad0.obs["p_cell"].to_numpy()).max())
        assert max_dx == 0.0, f"{ref_nt}t vs {nt}t max_dX={max_dx}"
        assert max_dp == 0.0, f"{ref_nt}t vs {nt}t max_dp={max_dp}"
