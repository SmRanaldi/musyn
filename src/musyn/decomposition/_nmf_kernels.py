"""
Element-wise steps of the NMF multiplicative updates, with the backend
pattern of the envelope loop: Cython C extension (``_nmf_loop.pyx``) >
Numba JIT > NumPy.

Each backend applies the same IEEE operations in the same order, so all
three return bit-identical results; the NumPy one is the reference
description and is the code ``nnmf.py`` used before the kernels existed.

    mult_update_delta(X, num, den) -> (X_new, max|X_new - X|, max|X|)
        X_new = max(0, X * (num / (den + spacing(|num|))))      nnmf 'mult'
    mult_update_window(X, num, den, eps) -> X_new
        X_new = X * num / (den + eps)                           NN_mat_fact_sparse.m
"""
from __future__ import annotations

import numpy as np

from musyn.utils.numba_support import NUMBA_AVAILABLE, njit


def _delta_numpy(X, num, den):
    out = np.maximum(0.0, X * (num / (den + np.spacing(np.abs(num)))))
    return out, float(np.max(np.abs(out - X))), float(np.max(np.abs(X)))


def _window_numpy(X, num, den, eps):
    return X * num / (den + eps)


if NUMBA_AVAILABLE:
    import math

    _TINY = 4.9406564584124654e-324

    @njit(cache=True, nogil=True)
    def _spacing_nb(x):
        if x == 0.0:
            return _TINY
        e = math.frexp(x)[1]
        s = math.ldexp(1.0, e - 53)
        return s if s > _TINY else _TINY

    @njit(cache=True, nogil=True)
    def _delta_numba(X, num, den):
        r, c = X.shape
        out = np.empty((r, c))
        dmax = 0.0
        xmax = 0.0
        for i in range(r):
            for j in range(c):
                x = X[i, j]
                n = num[i, j]
                v = x * (n / (den[i, j] + _spacing_nb(abs(n))))
                if 0.0 > v:
                    v = 0.0
                out[i, j] = v
                a = abs(v - x)
                if a > dmax:
                    dmax = a
                a = abs(x)
                if a > xmax:
                    xmax = a
        return out, dmax, xmax

    @njit(cache=True, nogil=True)
    def _window_numba(X, num, den, eps):
        r, c = X.shape
        out = np.empty((r, c))
        for i in range(r):
            for j in range(c):
                out[i, j] = X[i, j] * num[i, j] / (den[i, j] + eps)
        return out

try:
    from musyn.decomposition._nmf_loop import mult_update_delta as _delta_c
    from musyn.decomposition._nmf_loop import mult_update_window as _window_c
    BACKEND = "cython"
except ImportError:
    _delta_c = _window_c = None
    BACKEND = "numba" if NUMBA_AVAILABLE else "numpy"

_IMPL = {
    "numpy": (_delta_numpy, _window_numpy),
    **({"numba": (_delta_numba, _window_numba)} if NUMBA_AVAILABLE else {}),
    **({"cython": (_delta_c, _window_c)} if _delta_c is not None else {}),
}


def available_backends() -> list[str]:
    return list(_IMPL)


def set_backend(name: str) -> None:
    """Force a backend ('cython', 'numba' or 'numpy'), e.g. for tests."""
    global BACKEND
    if name not in _IMPL:
        raise ValueError(f"backend {name!r} not available; have {available_backends()}")
    BACKEND = name


def mult_update_delta(X, num, den):
    f = _IMPL[BACKEND][0]
    if BACKEND == "numpy":
        return f(X, num, den)
    out, dmax, xmax = f(np.ascontiguousarray(X, dtype=float),
                        np.ascontiguousarray(num, dtype=float),
                        np.ascontiguousarray(den, dtype=float))
    return out, float(dmax), float(xmax)


def mult_update_window(X, num, den, eps):
    f = _IMPL[BACKEND][1]
    if BACKEND == "numpy":
        return f(X, num, den, eps)
    return f(np.ascontiguousarray(X, dtype=float), np.ascontiguousarray(num, dtype=float),
             np.ascontiguousarray(den, dtype=float), float(eps))
