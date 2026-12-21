from __future__ import annotations

import random
from pathlib import Path

import pytest

from vernier import UnresolvedChemistryError, Vernier, probe
from vernier.chemistry import infer_chemistry


def test_v061_prefix_and_85pct_tail_biased_rna_pass_while_adt_aborts(tmp_path: Path):
    """Symmetric 4-block non-RNA guard passes prefix-biased RNA (75% identical R2 prefix via pilot escalation)
    AND 85% tail-biased RNA (requires multi-block min across disjoint blocks; fails with n_blocks=1)
    while rejecting true 100%-ADT fixed-handle libraries with exit code 3 in both probe() and map()."""
    rng = random.Random(2026061)
    genome = "".join(rng.choices("ACGT", k=12000))
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{genome}\n")
    gtf = tmp_path / "g.gtf"
    gtf_lines, txs = [], []
    for gi in range(20):
        s = 200 + gi * 500
        e = s + 350
        gtf_lines.append(f'chr1\tt\tgene\t{s}\t{e}\t.\t+\t.\tgene_id "G{gi}";\n')
        gtf_lines.append(f'chr1\tt\texon\t{s}\t{e}\t.\t+\t.\tgene_id "G{gi}"; transcript_id "T{gi}";\n')
        txs.append(genome[s - 1 : e])
    gtf.write_text("".join(gtf_lines))
    v = Vernier.from_reference(fa, gtf, n_threads=2)

    cbs = ["".join(rng.choices("ACGT", k=16)) for _ in range(80)]
    q1, q2 = "I" * 28, "I" * 90
    dup_r2 = txs[0][:90]

    def write_pair(prefix: str, recs: list[tuple[str, str]]) -> tuple[Path, Path]:
        p1, p2 = tmp_path / f"{prefix}_R1.fq", tmp_path / f"{prefix}_R2.fq"
        with p1.open("w") as f1, p2.open("w") as f2:
            for idx, (s1, s2) in enumerate(recs):
                f1.write(f"@r{idx}\n{s1}\n+\n{q1}\n")
                f2.write(f"@r{idx}\n{s2}\n+\n{q2}\n")
        return p1, p2

    real_4k = [
        (cbs[i % len(cbs)] + "".join(rng.choices("ACGT", k=12)), txs[rng.randrange(len(txs))][:90])
        for i in range(4000)
    ]
    bias_12k = [(cbs[i % len(cbs)] + "".join(rng.choices("ACGT", k=12)), dup_r2) for i in range(12000)]

    # 1. Prefix-biased RNA (12,000 identical R2 prefix + 4,000 diverse RNA): probe() & map() exit 0
    p1_pre, p2_pre = write_pair("prefix_rna", bias_12k + real_4k)
    pr_pre = probe([p1_pre, p2_pre])
    assert pr_pre["exit_code"] == 0 and pr_pre["status"] == "droplet_ok", pr_pre
    ad_pre = v.map_and_quantify([p1_pre, p2_pre])
    assert ad_pre.n_obs >= 50

    # 2. 85% tail-biased RNA (1,500 diverse RNA at head + 8,500 identical R2 at tail -> whole-pilot const_run=90,
    #    so n_blocks=1 fails rc=3 while 4-block min sees block 0 const_run=0 and passes!)
    real_1500 = [
        (cbs[i % len(cbs)] + "".join(rng.choices("ACGT", k=12)), txs[rng.randrange(len(txs))][:90])
        for i in range(1500)
    ]
    bias_8500 = [(cbs[i % len(cbs)] + "".join(rng.choices("ACGT", k=12)), dup_r2) for i in range(8500)]
    p1_tail, p2_tail = write_pair("tail85_rna", real_1500 + bias_8500)
    pr_tail = probe([p1_tail, p2_tail])
    assert pr_tail["exit_code"] == 0 and pr_tail["status"] == "droplet_ok", pr_tail
    ad_tail = v.map_and_quantify([p1_tail, p2_tail])
    assert ad_tail.n_obs >= 50

    # 3. True 100%-ADT fixed capture handle: probe() & map() both abort exit 3
    handle = "GCTTTAAGGCCGGTCCTAGCAA"
    tags = ["".join(rng.choices("ACGT", k=15)) for _ in range(20)]
    adt_recs = [
        (cbs[i % len(cbs)] + "".join(rng.choices("ACGT", k=12)), tags[i % len(tags)] + handle + "".join(rng.choices("ACGT", k=53)))
        for i in range(4000)
    ]
    p1_adt, p2_adt = write_pair("true_adt", adt_recs)
    pr_adt = probe([p1_adt, p2_adt])
    assert pr_adt["exit_code"] == 3 and pr_adt["status"] == "atac_or_short_tag_only", pr_adt
    with pytest.raises(UnresolvedChemistryError) as exc_info:
        v.map_and_quantify([p1_adt, p2_adt])
    assert exc_info.value.exit_code == 3


def test_v061_non_conserved_1bp_cb_gap_bridged_while_conserved_linker_kept(tmp_path: Path):
    """A single noisy high-entropy interior cycle inside a 16-bp barcode must bridge cleanly to [(0, 16)]
    (v0.6.0 split it into 15-bp combinatorial [(0, 8), (9, 16)]), while a conserved constant-base linker stays split."""
    rng = random.Random(2026063)
    cbs = ["".join(rng.choices("ACGT", k=16)) for _ in range(150)]
    txs = ["".join(rng.choices("ACGT", k=90)) for _ in range(30)]

    p1a, p2a = tmp_path / "noisy8_R1.fq", tmp_path / "noisy8_R2.fq"
    with p1a.open("w") as f1, p2a.open("w") as f2:
        for i in range(6000):
            cb = list(cbs[i % len(cbs)])
            if rng.random() < 0.65:
                cb[8] = rng.choice("ACGT")
            umi = "".join(rng.choices("ACGT", k=12))
            r2 = txs[rng.randrange(len(txs))]
            f1.write(f"@r{i}\n{''.join(cb) + umi}\n+\n{'I' * 28}\n")
            f2.write(f"@r{i}\n{r2}\n+\n{'I' * 90}\n")
    sp_a = infer_chemistry([p1a, p2a])
    assert sp_a.mode == "standard_droplet" and sp_a.cb_spans == [(0, 16)] and sp_a.cb_len == 16, sp_a

    p1b, p2b = tmp_path / "const8_R1.fq", tmp_path / "const8_R2.fq"
    with p1b.open("w") as f1, p2b.open("w") as f2:
        for i in range(6000):
            cb = cbs[i % len(cbs)]
            umi = "".join(rng.choices("ACGT", k=12))
            r2 = txs[rng.randrange(len(txs))]
            f1.write(f"@r{i}\n{cb[:8] + 'A' + cb[8:] + umi}\n+\n{'I' * 29}\n")
            f2.write(f"@r{i}\n{r2}\n+\n{'I' * 90}\n")
    sp_b = infer_chemistry([p1b, p2b])
    assert sp_b.mode == "combinatorial" and sp_b.cb_spans == [(0, 8), (9, 17)] and sp_b.cb_len == 16, sp_b


def test_v061_multitier_pipseq_lobo_in_probe_and_infer(tmp_path: Path):
    """4-tier combinatorial split-pool architecture (8+6+6+8 CB separated by short 3/3/5-bp linkers + 12-bp UMI,
    with ~55% of R2 reads carrying a 30-bp 5'-TSO matching real SRR24482193) must recover all 4 CB spans
    [[0,8],[11,17],[20,26],[31,39]] and umi=[39,51] in BOTH probe() and infer_chemistry()
    (v0.6.0 failed to resolve the 4 tiers)."""
    rng = random.Random(2026064)
    t1 = ["".join(rng.choices("ACGT", k=8)) for _ in range(24)]
    t2 = ["".join(rng.choices("ACGT", k=6)) for _ in range(24)]
    t3 = ["".join(rng.choices("ACGT", k=6)) for _ in range(24)]
    t4 = ["".join(rng.choices("ACGT", k=8)) for _ in range(24)]
    cells = [
        f"{t1[i % 24]}ATG{t2[(i * 5) % 24]}GAG{t3[(i * 11) % 24]}TCGAG{t4[(i * 17) % 24]}"
        for i in range(2000)
    ]
    tso = "TAAGCAGTGGTATCAACGCAGAGTGAATGG"
    txs = ["".join(rng.choices("ACGT", k=70)) for _ in range(40)]
    p1, p2 = tmp_path / "pip_R1.fq", tmp_path / "pip_R2.fq"
    with p1.open("w") as f1, p2.open("w") as f2:
        for i in range(16000):
            cb_full = cells[i % len(cells)]
            umi = "".join(rng.choices("ACGT", k=12))
            r1 = cb_full + umi + "TTTT"
            tx = txs[rng.randrange(len(txs))]
            # ~55% of R2 reads begin with the 30-bp 5'-TSO (matching real SRR24482193's 54.2% TSO share)
            r2 = (tso + tx[:40]) if rng.random() < 0.55 else tx[:70]
            f1.write(f"@r{i}\n{r1}\n+\n{'I' * len(r1)}\n")
            f2.write(f"@r{i}\n{r2}\n+\n{'I' * len(r2)}\n")
    pr = probe([p1, p2])
    assert pr["exit_code"] == 0 and pr["status"] == "droplet_ok", pr
    assert pr["inferred_layout"]["cb_spans"] == [[0, 8], [11, 17], [20, 26], [31, 39]], pr
    assert pr["inferred_layout"]["umi_span"] == [39, 51], pr
    assert pr["confidence"] >= 0.70, pr
    sp = infer_chemistry([p1, p2])
    assert sp.mode == "combinatorial" and sp.cb_spans == [(0, 8), (11, 17), (20, 26), (31, 39)] and sp.umi_span == (39, 51), sp
