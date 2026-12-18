"""VERNIER: Universal Zero-Tuning-Knob Single-Cell Read Mapper & Quantifier."""
from __future__ import annotations

__version__ = "0.4.4"

from .chemistry import ChemistrySpec, infer_chemistry
from .seqspec_io import export_seqspec, load_seqspec
from .pipeline import Vernier
from ._native_bridge import NativeIndex
from .quantify import quantify_molecules
from .gpu_accel import VernierGPUAccelerator, gpu_available

__all__ = [
    "__version__",
    "Vernier",
    "NativeIndex",
    "ChemistrySpec",
    "infer_chemistry",
    "load_seqspec",
    "export_seqspec",
    "quantify_molecules",
    "VernierGPUAccelerator",
    "gpu_available",
]

