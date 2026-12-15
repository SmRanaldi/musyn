"""
Build script that compiles the optional Cython C extensions: the adaptive
envelope hot loop and the element-wise NMF update kernels. If Cython or NumPy
headers are unavailable, or compilation fails, the package installs without
them and falls back to Numba JIT or NumPy (same results).
"""
from setuptools import setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Skip an extension that fails to compile instead of failing the install."""

    def run(self):
        try:
            super().run()
        except Exception as exc:  # no compiler
            print(f"WARNING: C extensions not built ({exc}); using Numba/NumPy fallbacks")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:
            print(f"WARNING: {ext.name} not built ({exc}); using Numba/NumPy fallback")


try:
    from Cython.Build import cythonize
    import numpy as np

    ext_modules = cythonize(
        ["src/musyn/envelope/_loop.pyx", "src/musyn/decomposition/_nmf_loop.pyx"],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "nonecheck": False,
        },
        annotate=False,
    )
    include_dirs = [np.get_include()]
except (ImportError, Exception):
    ext_modules = []
    include_dirs = []

setup(ext_modules=ext_modules, include_dirs=include_dirs,
      cmdclass={"build_ext": OptionalBuildExt})
