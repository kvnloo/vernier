"""Thin ABI-independent ctypes bridge to VERNIER's native C++20/OpenMP library."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Sequence
import numpy as np


def _find_or_compile_lib() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    for candidate in (pkg_dir / "_native" / f"libvernier{ext}", pkg_dir / f"libvernier{ext}"):
        if candidate.exists():
            return candidate
    if os.environ.get("VERNIER_REQUIRE_NATIVE") == "1":
        raise RuntimeError(
            f"VERNIER_REQUIRE_NATIVE=1 set, but precompiled native library was not found in {pkg_dir / '_native'}"
        )
    bundled = pkg_dir / "_native" / f"libvernier{ext}"
    src_cpp = pkg_dir / "_native" / "vernier_capi.cpp"
    if not src_cpp.exists():
        raise RuntimeError(f"VERNIER native library missing at {bundled} and source missing at {src_cpp}")
    sources = [src_cpp, *sorted((pkg_dir / "_native").glob("*.hpp"))]
    h = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()[:16]

    cache_base = Path(os.environ.get("VERNIER_CACHE_DIR", Path.home() / ".cache" / "vernier"))
    try:
        cache_base.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_base = Path(tempfile.gettempdir()) / "vernier_cache"
        cache_base.mkdir(parents=True, exist_ok=True)
    arch = platform.machine() or "unknown"
    target = cache_base / f"libvernier_{h}_{arch}{ext}"
    if target.exists():
        return target
    cxx = os.environ.get("CXX") or ("clang++" if platform.system() == "Darwin" and not shutil.which("g++") else "g++")
    tmp_out = target.with_suffix(f".{os.getpid()}.tmp{ext}")
    flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC"]
    if platform.machine() in ("x86_64", "AMD64"):
        flags.append("-march=native")
    if platform.system() != "Darwin":
        flags.append("-fopenmp")
    else:
        flags.append("-Wno-unknown-pragmas")
    extra_inc, extra_lib = [], []
    cxx_full = shutil.which(cxx)
    prefixes = []
    if cxx_full:
        prefixes.append(Path(cxx_full).resolve().parent.parent)
    if os.environ.get("CONDA_PREFIX"):
        prefixes.append(Path(os.environ["CONDA_PREFIX"]))
    for pref in prefixes:
        if (pref / "include" / "zlib.h").exists():
            extra_inc.append(f"-I{pref / 'include'}")
            if (pref / "lib").exists():
                extra_lib.extend([f"-L{pref / 'lib'}", f"-Wl,-rpath,{pref / 'lib'}"])
            break
    cmd = [cxx, *flags, *extra_inc, str(src_cpp), *extra_lib, "-lz", *(["-ldl"] if platform.system() == "Linux" else []), "-o", str(tmp_out)]
    subprocess.run(cmd, check=True)
    os.replace(tmp_out, target)
    return target


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = _find_or_compile_lib()
    lib = ctypes.CDLL(str(so_path))
    lib.vernier_create.restype = ctypes.c_void_p
    lib.vernier_destroy.argtypes = [ctypes.c_void_p]
    lib.vernier_build.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.vernier_build.restype = ctypes.c_int
    lib.vernier_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.vernier_save.restype = ctypes.c_int
    lib.vernier_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.vernier_load.restype = ctypes.c_int
    lib.vernier_stats_json.argtypes = [ctypes.c_void_p]
    lib.vernier_stats_json.restype = ctypes.c_char_p
    lib.vernier_export_gene_meta.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.vernier_export_gene_meta.restype = ctypes.c_int
    lib.vernier_get_genes_blob.argtypes = [ctypes.c_void_p]
    lib.vernier_get_genes_blob.restype = ctypes.c_char_p
    lib.vernier_get_txs_blob.argtypes = [ctypes.c_void_p]
    lib.vernier_get_txs_blob.restype = ctypes.c_char_p
    lib.vernier_probe_fastq_mappability.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.vernier_probe_fastq_mappability.restype = ctypes.c_double
    lib.vernier_align_fastq.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.vernier_align_fastq.restype = ctypes.c_char_p
    lib.vernier_map_and_quantify_paired.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.vernier_map_and_quantify_paired.restype = ctypes.c_char_p
    lib.vernier_map_and_quantify_long.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ]
    lib.vernier_map_and_quantify_long.restype = ctypes.c_char_p
    lib.vernier_get_quant_obs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
    ]
    lib.vernier_get_quant_csr.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
    ]
    lib.vernier_free_quant_csr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vernier_free_quant_csr.restype = None
    lib.vernier_clear_quant.argtypes = [ctypes.c_void_p]
    lib.vernier_clear_quant.restype = None
    lib.vernier_cpu_lookup_kmers.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.vernier_get_gpu_ptrs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
    ]
    lib.vernier_fit_linked.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.vernier_fit_linked.restype = ctypes.c_void_p
    lib.vernier_free_cstr.argtypes = [ctypes.c_void_p]
    lib.vernier_free_cstr.restype = None
    lib.vernier_probe_fastqs.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.vernier_probe_fastqs.restype = ctypes.c_int
    lib.vernier_min_window_const_run.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.vernier_min_window_const_run.restype = ctypes.c_int
    lib.vernier_index_signature.argtypes = [ctypes.c_void_p]
    lib.vernier_index_signature.restype = ctypes.c_char_p
    lib.vernier_map_and_quantify_paired_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.vernier_map_and_quantify_paired_ex.restype = ctypes.c_char_p
    lib.vernier_merge_shards.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.vernier_merge_shards.restype = ctypes.c_char_p
    _LIB = lib
    return lib


def _parse_json_or_raise(raw: bytes) -> dict:
    d = json.loads(raw.decode())
    if "error" in d:
        raise RuntimeError(f"VERNIER native error: {d['error']}")
    return d


_EARLY_IMPORT_STARTED = False


def import_output_libraries_early() -> None:
    """Import pandas and anndata on a side thread: it takes over a second and overlaps the native mapping call, which releases the GIL."""
    global _EARLY_IMPORT_STARTED
    if _EARLY_IMPORT_STARTED:
        return
    _EARLY_IMPORT_STARTED = True

    def run() -> None:
        try:
            import anndata  # noqa: F401
            import scipy.sparse  # noqa: F401
        except Exception:
            pass  # reported when the output is built

    # Non-daemon so Python shutdown waits cleanly instead of killing C-extension import mid-flight.
    threading.Thread(target=run, name="vernier-imports", daemon=False).start()


class NativeIndex:
    """Managed handle to a native C++20 VERNIER v0.3.0 index."""

    def __init__(self) -> None:
        self._lib = get_lib()
        self._h = self._lib.vernier_create()
        if not self._h:
            raise RuntimeError("Failed to allocate NativeIndex")

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            try:
                self._lib.vernier_destroy(self._h)
            except Exception:
                pass
            self._h = None

    def build(self, fasta_path: str | Path, gtf_path: str | Path, n_threads: int = 0) -> dict:
        rc = self._lib.vernier_build(self._h, str(fasta_path).encode(), str(gtf_path).encode(), int(n_threads))
        if rc != 0:
            raise RuntimeError(f"VERNIER index build failed (rc={rc})")
        self._cached_meta = None
        return self.stats()

    def save(self, path: str | Path) -> None:
        rc = self._lib.vernier_save(self._h, str(path).encode())
        if rc != 0:
            raise RuntimeError(f"Failed to save VERNIER index to {path}")

    def load(self, path: str | Path) -> dict:
        rc = self._lib.vernier_load(self._h, str(path).encode())
        if rc != 0:
            raise RuntimeError(f"Failed to load VERNIER index from {path}")
        self._cached_meta = None
        return self.stats()

    def stats(self) -> dict:
        return _parse_json_or_raise(self._lib.vernier_stats_json(self._h))

    def probe_mappability(self, fq_path: str | Path, max_reads: int = 400) -> float:
        val = float(self._lib.vernier_probe_fastq_mappability(self._h, str(fq_path).encode(), int(max_reads)))
        if val < 0.0:
            raise RuntimeError(f"Failed to probe FASTQ mappability: {fq_path}")
        return val

    def load_gene_and_tx_metadata(self):
        if hasattr(self, "_cached_meta") and self._cached_meta is not None:
            return self._cached_meta
        import io, pandas as pd
        gb = self._lib.vernier_get_genes_blob(self._h).decode()
        tb = self._lib.vernier_get_txs_blob(self._h).decode()
        var_df = pd.read_csv(
            io.StringIO(gb), sep="\t", header=None,
            names=["gene_id", "gene_name", "chrom", "strand"],
            dtype={"gene_id": str, "gene_name": str, "chrom": str, "strand": np.int8},
        )
        var_df.index = var_df["gene_id"].values
        txs = tb.splitlines()
        self._cached_meta = (var_df, txs)
        return var_df, txs

    def get_zero_copy_tables(self) -> dict:
        bits_p = ctypes.POINTER(ctypes.c_uint64)()
        bkt_p = ctypes.POINTER(ctypes.c_uint32)()
        fp_p = ctypes.POINTER(ctypes.c_uint8)()
        poff_p = ctypes.POINTER(ctypes.c_uint32)()
        post_p = ctypes.POINTER(ctypes.c_uint32)()
        bits_n, bkt_n, fp_n, poff_n, post_n = (ctypes.c_uint64() for _ in range(5))
        k_o, s_o, t_o, u64_o = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        bkt_m = ctypes.c_uint32()
        self._lib.vernier_get_gpu_ptrs(
            self._h,
            ctypes.byref(bits_p), ctypes.byref(bits_n),
            ctypes.byref(bkt_p), ctypes.byref(bkt_n),
            ctypes.byref(fp_p), ctypes.byref(fp_n),
            ctypes.byref(poff_p), ctypes.byref(poff_n),
            ctypes.byref(post_p), ctypes.byref(post_n),
            ctypes.byref(k_o), ctypes.byref(s_o), ctypes.byref(t_o), ctypes.byref(bkt_m), ctypes.byref(u64_o),
        )
        if u64_o.value != 0:
            raise NotImplementedError("GPU syncmer lookup currently requires a 32-bit coordinate index (<= 4.29 Gbp).")
        return {
            "k": k_o.value, "s": s_o.value, "t": t_o.value, "bkt_mask": bkt_m.value,
            "genome_bits": np.ctypeslib.as_array(bits_p, shape=(bits_n.value,)),
            "bucket_start": np.ctypeslib.as_array(bkt_p, shape=(bkt_n.value,)),
            "fp_arr": np.ctypeslib.as_array(fp_p, shape=(fp_n.value,)),
            "post_off": np.ctypeslib.as_array(poff_p, shape=(poff_n.value,)),
            "postings": np.ctypeslib.as_array(post_p, shape=(post_n.value,)),
        }

    def cpu_lookup_kmers(self, kmers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(kmers, dtype=np.uint64)
        n = arr.shape[0]
        po = np.empty(n, dtype=np.uint32)
        cnt = np.empty(n, dtype=np.uint32)
        self._lib.vernier_cpu_lookup_kmers(
            self._h,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint64(n),
            po.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        return po, cnt

    def align_fastq(
        self, fq_path: str | Path, out_tsv: str | Path,
        protocol_strand: int = 99, max_reads: int = 0, n_threads: int = 0
    ) -> dict:
        res = self._lib.vernier_align_fastq(
            self._h, str(fq_path).encode(), str(out_tsv).encode(),
            int(protocol_strand), ctypes.c_uint64(max_reads), int(n_threads)
        )
        return _parse_json_or_raise(res)

    def _extract_native_anndata(self, genes_meta, txs_meta, umi_m_eff: float, compute_isoforms: bool = False):
        import anndata as ad
        import pandas as pd

        if genes_meta is None:
            genes_meta, txs_meta = self.load_gene_and_tx_metadata()

        n_obs = ctypes.c_uint64()
        obs_blob = ctypes.c_char_p()
        r_p = ctypes.POINTER(ctypes.c_int64)()
        u_p = ctypes.POINTER(ctypes.c_float)()
        g_p = ctypes.POINTER(ctypes.c_int64)()
        pep_p = ctypes.POINTER(ctypes.c_float)()
        pc_p = ctypes.POINTER(ctypes.c_float)()
        self._lib.vernier_get_quant_obs(
            self._h, ctypes.byref(n_obs), ctypes.byref(obs_blob),
            ctypes.byref(r_p), ctypes.byref(u_p), ctypes.byref(g_p),
            ctypes.byref(pep_p), ctypes.byref(pc_p),
        )
        n = int(n_obs.value)
        cells = obs_blob.value.decode().splitlines() if (n > 0 and obs_blob.value) else []

        import scipy.sparse as sp
        def pull_csr(which: int) -> sp.csr_matrix:
            nr, nc, nnz = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint64()
            ip = ctypes.POINTER(ctypes.c_int64)()
            ix = ctypes.POINTER(ctypes.c_int32)()
            da = ctypes.POINTER(ctypes.c_float)()
            self._lib.vernier_get_quant_csr(
                self._h, int(which), ctypes.byref(nr), ctypes.byref(nc), ctypes.byref(nnz),
                ctypes.byref(ip), ctypes.byref(ix), ctypes.byref(da),
            )
            nrows, ncols, nz = int(nr.value), int(nc.value), int(nnz.value)
            if nrows == 0 or nz == 0:
                self._lib.vernier_free_quant_csr(self._h, int(which))
                return sp.csr_matrix((nrows, ncols), dtype=np.float32)
            indptr = np.ctypeslib.as_array(ip, shape=(nrows + 1,)).copy()
            indices = np.ctypeslib.as_array(ix, shape=(nz,)).copy()
            data = np.ctypeslib.as_array(da, shape=(nz,)).copy()
            self._lib.vernier_free_quant_csr(self._h, int(which))
            return sp.csr_matrix((data, indices, indptr), shape=(nrows, ncols))

        X_tot = pull_csr(0)
        X_spl = pull_csr(1)
        X_uns = pull_csr(2)
        X_amb = pull_csr(3)
        X_iso = pull_csr(4) if compute_isoforms else None
        X_int = pull_csr(5)

        if n > 0:
            obs_df = pd.DataFrame(
                {
                    "n_reads": np.ctypeslib.as_array(r_p, shape=(n,)).copy(),
                    "n_umis": np.ctypeslib.as_array(u_p, shape=(n,)).copy(),
                    "n_genes": np.ctypeslib.as_array(g_p, shape=(n,)).copy(),
                    "mean_pep": np.ctypeslib.as_array(pep_p, shape=(n,)).copy(),
                    "p_cell": np.ctypeslib.as_array(pc_p, shape=(n,)).copy(),
                },
                index=cells,
            )
        else:
            obs_df = pd.DataFrame(columns=["n_reads", "n_umis", "n_genes", "mean_pep", "p_cell"])

        self._lib.vernier_clear_quant(self._h)

        if isinstance(genes_meta, pd.DataFrame):
            var_df = genes_meta.copy()
        else:
            var_df = pd.DataFrame(
                {"gene_id": [g[0] for g in genes_meta], "gene_name": [g[1] for g in genes_meta],
                 "chrom": [g[2] for g in genes_meta], "strand": [g[3] for g in genes_meta]},
                index=[g[0] for g in genes_meta],
            )
        adata = ad.AnnData(X=X_tot, obs=obs_df, var=var_df)
        adata.layers["spliced"] = X_spl
        adata.layers["unspliced"] = X_uns
        adata.layers["ambiguous"] = X_amb
        if X_int.nnz > 0:
            adata.layers["internal_reads"] = X_int
        if X_iso is not None:
            adata.uns["vernier_isoform_matrix"] = X_iso
            adata.uns["vernier_tx_ids"] = [t[0] if isinstance(t, tuple) else t for t in txs_meta]
        adata.uns["vernier_umi_m_eff"] = float(umi_m_eff)
        return adata

    def map_and_quantify_paired_native(
        self,
        r1_paths: list[str | Path],
        r2_paths: list[str | Path],
        cb_stream: int,
        cb_spans: list[tuple[int, int]],
        umi_span: tuple[int, int] | None,
        genes_meta,
        txs_meta,
        anchor_spec: str = "",
        whitelist: set[str] | None = None,
        protocol_strand: int = 99,
        max_reads: int = 0,
        n_threads: int = 0,
        out_sam: str | Path = "",
        compute_isoforms: bool = False,
    ):
        r1_s = ";".join(str(p) for p in r1_paths)
        r2_s = ";".join(str(p) for p in r2_paths)
        cb_s = ",".join(f"{a}:{b}" for a, b in cb_spans)
        umi_s = f"{umi_span[0]}:{umi_span[1]}" if umi_span else ""
        wl_tmp = ""
        td_ctx = None
        try:
            if whitelist is not None:
                td_ctx = tempfile.TemporaryDirectory()
                wl_tmp = os.path.join(td_ctx.name, "wl.txt")
                Path(wl_tmp).write_text("\n".join(sorted(whitelist)) + "\n")
            res = self._lib.vernier_map_and_quantify_paired(
                self._h, r1_s.encode(), r2_s.encode(), int(cb_stream),
                cb_s.encode(), umi_s.encode(), anchor_spec.encode(),
                wl_tmp.encode(), int(protocol_strand), ctypes.c_uint64(max_reads),
                int(n_threads), str(out_sam).encode(),
                1 if compute_isoforms else 0,
            )
            stats = _parse_json_or_raise(res)
            adata = self._extract_native_anndata(genes_meta, txs_meta, stats.get("umi_m_eff", 0.0), compute_isoforms=compute_isoforms)
            return adata, stats
        finally:
            if td_ctx is not None:
                td_ctx.cleanup()

    def map_and_quantify_long_native(
        self,
        fq_paths: list[str | Path],
        anchor_seq: str,
        cb_len: int,
        umi_len: int,
        genes_meta,
        txs_meta,
        whitelist: set[str] | None = None,
        protocol_strand: int = 99,
        max_reads: int = 0,
        n_threads: int = 0,
        compute_isoforms: bool = False,
    ):
        fq_s = ";".join(str(p) for p in fq_paths)
        wl_tmp = ""
        td_ctx = None
        try:
            if whitelist is not None:
                td_ctx = tempfile.TemporaryDirectory()
                wl_tmp = os.path.join(td_ctx.name, "wl.txt")
                Path(wl_tmp).write_text("\n".join(sorted(whitelist)) + "\n")
            res = self._lib.vernier_map_and_quantify_long(
                self._h, fq_s.encode(), anchor_seq.encode(), int(cb_len), int(umi_len),
                wl_tmp.encode(), int(protocol_strand), ctypes.c_uint64(max_reads), int(n_threads),
                1 if compute_isoforms else 0,
            )
            stats = _parse_json_or_raise(res)
            adata = self._extract_native_anndata(genes_meta, txs_meta, stats.get("umi_m_eff", 0.0), compute_isoforms=compute_isoforms)
            return adata, stats
        finally:
            if td_ctx is not None:
                td_ctx.cleanup()


    def index_signature(self) -> str:
        raw = self._lib.vernier_index_signature(self._h).decode()
        if raw.startswith('{"error":'):
            raise RuntimeError(json.loads(raw)["error"])
        return raw

    def map_paired_or_sra_native(
        self,
        r1_paths: Sequence[str | Path],
        r2_paths: Sequence[str | Path] | None,
        cb_stream: int,
        cb_spans: Sequence[tuple[int, int]],
        umi_span: tuple[int, int] | None,
        genes_meta: list[tuple[str, str, str, int]],
        txs_meta: list[tuple[str, int]],
        anchor_spec: str = "",
        whitelist: set[str] | None = None,
        protocol_strand: int = 99,
        max_reads: int = 0,
        n_threads: int = 0,
        out_sam: str | Path = "",
        compute_isoforms: bool = False,
        spot_range: tuple[int, int] | None = None,
        emit_shard_path: str | Path | None = None,
        layout_json: str = "{}",
        source_id: str = "",
    ):
        r1_s = ";".join(str(p) for p in r1_paths).encode()
        r2_s = (";".join(str(p) for p in r2_paths)).encode() if r2_paths else b""
        cb_s = ",".join(f"{a}:{b}" for a, b in cb_spans).encode()
        umi_s = f"{umi_span[0]}:{umi_span[1]}".encode() if umi_span is not None else b""
        wl_tmp = None
        wl_b = b""
        if whitelist:
            tf = tempfile.NamedTemporaryFile("w", suffix=".wl.txt", delete=False)
            tf.write("\n".join(sorted(whitelist)) + "\n")
            tf.close()
            wl_tmp = Path(tf.name)
            wl_b = str(wl_tmp).encode()
        s_start = int(spot_range[0]) if spot_range is not None else 0
        s_end = int(spot_range[1]) if spot_range is not None else 0
        emit_b = str(emit_shard_path).encode() if emit_shard_path else b""
        try:
            raw = self._lib.vernier_map_and_quantify_paired_ex(
                self._h, r1_s, r2_s, int(cb_stream), cb_s, umi_s, anchor_spec.encode(),
                wl_b, int(protocol_strand), int(max_reads), int(n_threads),
                str(out_sam).encode(), 1 if compute_isoforms else 0,
                s_start, s_end, emit_b, layout_json.encode(), source_id.encode(),
            ).decode()
        finally:
            if wl_tmp is not None:
                wl_tmp.unlink(missing_ok=True)
        res = json.loads(raw)
        if "error" in res:
            raise RuntimeError(res["error"])
        if emit_shard_path:
            return None, res
        adata = self._extract_native_anndata(genes_meta, txs_meta, res.get("umi_m_eff", 0.0), compute_isoforms=compute_isoforms)
        return adata, res

    def merge_shards_native(
        self,
        shard_paths: Sequence[str | Path],
        genes_meta: list[tuple[str, str, str, int]],
        txs_meta: list[tuple[str, int]],
        whitelist: set[str] | None = None,
        n_threads: int = 0,
        compute_isoforms: bool = False,
    ):
        sh_s = ";".join(str(p) for p in shard_paths).encode()
        wl_tmp = None
        wl_b = b""
        if whitelist:
            tf = tempfile.NamedTemporaryFile("w", suffix=".wl.txt", delete=False)
            tf.write("\n".join(sorted(whitelist)) + "\n")
            tf.close()
            wl_tmp = Path(tf.name)
            wl_b = str(wl_tmp).encode()
        try:
            raw = self._lib.vernier_merge_shards(
                self._h, sh_s, wl_b, int(n_threads), 1 if compute_isoforms else 0,
            ).decode()
        finally:
            if wl_tmp is not None:
                wl_tmp.unlink(missing_ok=True)
        res = json.loads(raw)
        if "error" in res:
            raise RuntimeError(res["error"])
        if isinstance(res.get("layout_json"), str):
            try:
                res["layout_json"] = json.loads(res["layout_json"])
            except Exception:
                res["layout_json"] = {}
        adata = self._extract_native_anndata(genes_meta, txs_meta, res.get("umi_m_eff", 0.0), compute_isoforms=compute_isoforms)
        return adata, res


def probe_fastqs_native(
    r1_paths: list[str],
    r2_paths: list[str] | None = None,
    max_reads: int = 100000,
    pilot_cap: int = 15000,
) -> tuple[dict, list[list[str]]]:
    """Stream up to `max_reads` records via native C++ GzFastqReader with zero index loaded."""
    lib = get_lib()
    p1_b = "\n".join(str(p) for p in r1_paths).encode()
    p2_b = ("\n".join(str(p) for p in r2_paths)).encode() if r2_paths else b""
    stats_ptr = ctypes.c_void_p()
    pilot_ptr = ctypes.c_void_p()
    try:
        lib.vernier_probe_fastqs(
            p1_b, p2_b, int(max_reads), int(pilot_cap),
            ctypes.byref(stats_ptr), ctypes.byref(pilot_ptr),
        )
        stats_raw = ctypes.cast(stats_ptr, ctypes.c_char_p).value if stats_ptr.value else b"{}"
        pilot_raw = ctypes.cast(pilot_ptr, ctypes.c_char_p).value if pilot_ptr.value else b""
        stats = json.loads(stats_raw.decode("utf-8"))
        pilot_txt = pilot_raw.decode("utf-8")
    finally:
        if stats_ptr.value:
            lib.vernier_free_cstr(stats_ptr)
        if pilot_ptr.value:
            lib.vernier_free_cstr(pilot_ptr)

    is_paired = bool(stats.get("is_paired", False))
    if not pilot_txt:
        return stats, ([[], []] if is_paired else [[]])
    if is_paired:
        s0: list[str] = []
        s1: list[str] = []
        for ln in pilot_txt.splitlines():
            if "\t" in ln:
                a, b = ln.split("\t", 1)
                s0.append(a)
                s1.append(b)
        return stats, [s0, s1]
    return stats, [pilot_txt.splitlines()]


def fit_linked_layout(reads: Sequence[str], mates: Sequence[str] = (), n_threads: int = 0) -> str:
    """Layout of a barcode built from several linker-joined parts, learned from technical reads and their cDNA mates; "" when there is none."""
    lib = get_lib()
    ptr = lib.vernier_fit_linked("\n".join(reads).encode(), "\n".join(m or "N" for m in mates).encode(), int(n_threads))
    try:
        return ctypes.cast(ptr, ctypes.c_char_p).value.decode() if ptr else ""
    finally:
        if ptr:
            lib.vernier_free_cstr(ptr)


def is_sra_path(path: str | Path) -> bool:
    """Detect local .sra files strictly on regular files (never blocking on FIFOs/pipes/dirs)."""
    s = str(path)
    if not s or s == "-":
        return False
    try:
        import stat as _stat
        st = os.stat(s)
        exists = True
        if not _stat.S_ISREG(st.st_mode):
            return False
    except OSError:
        exists = False
    if s.lower().endswith(".sra"):
        return True
    if not exists:
        return False
    try:
        with open(s, "rb") as f:
            return f.read(8) == b"NCBI.sra"
    except OSError:
        return False


def _fnv1a_obs_hashes(obs_names) -> np.ndarray:
    mask = (1 << 64) - 1
    out = np.empty(len(obs_names), dtype=np.uint64)
    for i, s in enumerate(obs_names):
        h = 14695981039346656037
        for b in str(s).encode("utf-8"):
            h = ((h ^ b) * 1099511628211) & mask
        out[i] = h
    return out


def call_cells_dm_gtest_native(
    X_csr,
    fdr_alpha: float = 0.01,
    n_mc: int = 2048,
    mc_seed: int = 42,
    n_threads: int = 0,
    obs_names=None,
) -> np.ndarray:
    """Invoke the compiled C++20 compositional ambient-profile cell caller directly."""
    import os
    lib = get_lib()
    fn = lib.vernier_call_cells_dm_gtest
    fn.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int64
    X = X_csr.tocsr()
    n_obs, n_genes = int(X.shape[0]), int(X.shape[1])
    if n_obs == 0:
        return np.zeros(0, dtype=np.float32)
    ip = np.ascontiguousarray(X.indptr, dtype=np.int64)
    ix = np.ascontiguousarray(X.indices, dtype=np.int32)
    da = np.ascontiguousarray(X.data, dtype=np.float32)
    if obs_names is None:
        import warnings
        warnings.warn(
            "call_cells_dm_gtest_native called with obs_names=None; identical single-molecule rows "
            "use content-based hashing which can mildly correlate cross-fitting splits. "
            "Pass unique obs_names (as the mapping pipeline does) for strict split independence.",
            UserWarning,
            stacklevel=2,
        )
    oh_arr = _fnv1a_obs_hashes(obs_names) if obs_names is not None else None
    oh_ptr = oh_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if oh_arr is not None else ctypes.POINTER(ctypes.c_uint64)()
    out = np.zeros(n_obs, dtype=np.float32)
    nt = int(n_threads) if int(n_threads) > 0 else max(1, min(32, os.cpu_count() or 1))
    fn(
        n_obs, n_genes,
        ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        da.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(fdr_alpha), int(n_mc), int(mc_seed), nt,
        oh_ptr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def min_window_const_run_native(
    paths: Sequence[str | Path],
    sra_stream_idx: int = 0,
    max_reads: int = 160000,
    block_reads: int = 2000,
) -> int:
    """Fast native C++20 streaming 2,000-read windowed constant-run scan (FASTQ/.fastq.gz/.sra)."""
    lib = get_lib()
    p_nl = "\n".join(str(p) for p in paths).encode("utf-8")
    return int(lib.vernier_min_window_const_run(p_nl, int(sra_stream_idx), int(max_reads), int(block_reads)))
