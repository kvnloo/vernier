"""Regression tests for zero-dependency seqspec YAML fallback parsing."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vernier.seqspec_io import _load_yaml, _load_yaml_fallback, load_seqspec

_PUBLISHED_10XV3_WITH_ONLIST = """!Assay
seqspec_version: 0.3.0
assay_id: "10x-RNA-v3" # assay id comment
modalities:
- rna
sequence_spec:
- !Read
  read_id: R1.fastq.gz
  name: "Read 1" # barcode + UMI read
  modality: rna
  primer_id: truseq_r1
  min_len: 28
  max_len: 28
  strand: pos
  files:
  - !File file_id: R1.fastq.gz
    filename: R1.fastq.gz
- !Read
  read_id: R2.fastq.gz
  name: "Read 2"
  modality: rna
  primer_id: truseq_r2
  min_len: 91
  max_len: 91
  strand: neg
  files:
  - !File
    file_id: R2.fastq.gz
    filename: R2.fastq.gz
library_spec:
- !Region
  region_id: rna
  region_type: rna
  name: rna
  regions:
  - !Region
    region_id: truseq_r1
    region_type: truseq_read1
    name: TruSeq Read 1
    min_len: 33
    max_len: 33
    regions: []
  - !Region
    region_id: barcode
    region_type: barcode
    name: "Cell Barcode" # keep quoted value intact
    sequence: "NNNNNNNNNNNNNNNN" # inline comment after quoted seq
    min_len: 16
    max_len: 16
    onlist: !Onlist
      file_id: 3M-february-2018.txt.gz
      filename: 3M-february-2018.txt.gz
      name: 10x-v3-whitelist
      min_len: 99
    regions: []
  - !Region
    region_id: umi
    region_type: umi
    name: UMI
    min_len: 12
    max_len: 12
    onlist: null
    regions: []
  - !Region
    region_id: cdna
    region_type: cdna
    name: cDNA
    min_len: 1
    max_len: 98
    regions: []
"""


def test_yaml_fallback_handles_mapping_tags_inline_tags_and_quoted_comments(tmp_path: Path, monkeypatch):
    yaml_path = tmp_path / "10x_v3.seqspec.yaml"
    yaml_path.write_text(_PUBLISHED_10XV3_WITH_ONLIST, encoding="utf-8")

    parsed = _load_yaml_fallback(_PUBLISHED_10XV3_WITH_ONLIST, yaml_path)
    assert parsed["assay_id"] == "10x-RNA-v3"
    assert parsed["sequence_spec"][0]["name"] == "Read 1"
    assert parsed["sequence_spec"][0]["files"][0]["file_id"] == "R1.fastq.gz"

    bc = parsed["library_spec"][0]["regions"][1]
    assert bc["name"] == "Cell Barcode"
    assert bc["sequence"] == "NNNNNNNNNNNNNNNN"
    assert bc["min_len"] == 16
    assert isinstance(bc["onlist"], dict)
    assert bc["onlist"]["file_id"] == "3M-february-2018.txt.gz"
    assert bc["onlist"]["name"] == "10x-v3-whitelist"

    monkeypatch.setitem(sys.modules, "yaml", None)
    spec = load_seqspec(yaml_path)
    assert spec.mode == "standard_droplet"
    assert spec.cb_stream == 0 and spec.cdna_stream == 1
    assert spec.cb_spans == [(0, 16)] and spec.umi_span == (16, 28)


def test_yaml_fallback_matches_pyyaml_when_available(tmp_path: Path):
    pytest.importorskip("yaml")
    yaml_path = tmp_path / "parity.seqspec.yaml"
    yaml_path.write_text(_PUBLISHED_10XV3_WITH_ONLIST, encoding="utf-8")
    assert _load_yaml_fallback(_PUBLISHED_10XV3_WITH_ONLIST, yaml_path) == _load_yaml(yaml_path)
