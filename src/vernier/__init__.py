"""VERNIER: Universal Zero-Tuning-Knob Single-Cell Read Mapper & Quantifier."""
from __future__ import annotations

import importlib

__version__ = "0.7.0"

_LAZY_EXPORTS = {
    "ChemistrySpec": (".chemistry", "ChemistrySpec"),
    "UnresolvedChemistryError": (".chemistry", "UnresolvedChemistryError"),
    "infer_chemistry": (".chemistry", "infer_chemistry"),
    "export_seqspec": (".seqspec_io", "export_seqspec"),
    "load_seqspec": (".seqspec_io", "load_seqspec"),
    "Vernier": (".pipeline", "Vernier"),
    "map": (".pipeline", "map"),
    "merge": (".pipeline", "merge"),
    "probe": ("._probe", "probe"),
    "NativeIndex": ("._native_bridge", "NativeIndex"),
    "quantify_molecules": (".quantify", "quantify_molecules"),
    "VernierGPUAccelerator": (".gpu_accel", "VernierGPUAccelerator"),
    "gpu_available": (".gpu_accel", "gpu_available"),
}

__all__ = [
    "__version__",
    "Vernier",
    "map",
    "merge",
    "probe",
    "NativeIndex",
    "ChemistrySpec",
    "UnresolvedChemistryError",
    "infer_chemistry",
    "load_seqspec",
    "export_seqspec",
    "quantify_molecules",
    "VernierGPUAccelerator",
    "gpu_available",
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
