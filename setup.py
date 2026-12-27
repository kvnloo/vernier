"""Build VERNIER's ABI-independent C++20 shared library (`vernier/_native/libvernier.{so,dylib}`)."""
from __future__ import annotations

import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel


class AbiNoneBdistWheel(_bdist_wheel):
    """Tag wheel as py3-none-<platform> since libvernier is loaded via ctypes with zero Python C-API ABI coupling."""

    def get_tag(self):
        _, _, plat = super().get_tag()
        return ("py3", "none", plat)


class VernierBuildExt(build_ext):
    """Compile vernier_capi.cpp as a plain C-ABI shared library (no PyInit_* symbol)."""

    def get_ext_filename(self, fullname: str) -> str:
        norm = fullname.replace("\\", "/").replace(".", "/")
        if norm.endswith("vernier/_native/libvernier"):
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            return os.path.join("vernier", "_native", f"libvernier{suffix}")
        return super().get_ext_filename(fullname)

    def get_ext_fullpath(self, ext_name: str) -> str:
        if ext_name == "vernier._native.libvernier":
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            if self.inplace:
                base = self.get_finalized_command("build_py").get_package_dir("vernier._native")
                return os.path.join(base, f"libvernier{suffix}")
            return os.path.join(self.build_lib, self.get_ext_filename(ext_name))
        return super().get_ext_fullpath(ext_name)

    def get_export_symbols(self, ext):
        if ext.name == "vernier._native.libvernier":
            return []
        return super().get_export_symbols(ext)

    def build_extensions(self):
        # Drop debug symbols inherited from Python sysconfig CFLAGS so wheels stay compact (< 1 MB)
        for attr in ("compiler_so", "compiler_cxx", "compiler_so_cxx"):
            if hasattr(self.compiler, attr):
                val = getattr(self.compiler, attr)
                if isinstance(val, list):
                    setattr(self.compiler, attr, [f for f in val if f != "-g"])
        super().build_extensions()


def _make_extensions() -> list[Extension]:
    if sys.platform == "win32":
        return []
    if sys.platform == "darwin":
        # Portable Apple Silicon / Intel build (zero external libomp dependency)
        compile_args = ["-O3", "-std=c++20", "-ffp-contract=off", "-fPIC", "-Wno-unknown-pragmas"]
        link_args: list[str] = []
    else:
        # Portable Linux x86_64 / aarch64 OpenMP build (no -march=native; auditwheel bundles libgomp)
        compile_args = ["-O3", "-std=c++20", "-ffp-contract=off", "-fPIC", "-fopenmp"]
        link_args = ["-fopenmp"]
    return [
        Extension(
            name="vernier._native.libvernier",
            sources=["src/vernier/_native/vernier_capi.cpp"],
            depends=[
                "src/vernier/_native/vernier_core.hpp",
        "src/vernier/_native/vernier_team.hpp",
                "src/vernier/_native/vernier_fast.hpp",
                "src/vernier/_native/vernier_gz.hpp",
                "src/vernier/_native/vernier_quant.hpp",
                "src/vernier/_native/vernier_sra.hpp",
                "src/vernier/_native/vernier_shard.hpp",
                "src/vernier/_native/vernier_linked.hpp",
                "src/vernier/_native/vernier_position.hpp",
                "src/vernier/_native/vernier_source.hpp",
                "src/vernier/_native/vernier_transcript.hpp",
            ],
            libraries=["z", "dl"] if sys.platform.startswith("linux") else ["z"],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]


setup(
    ext_modules=_make_extensions(),
    cmdclass={"build_ext": VernierBuildExt, "bdist_wheel": AbiNoneBdistWheel},
)
