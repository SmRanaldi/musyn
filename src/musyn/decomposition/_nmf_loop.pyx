# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""
Fused element-wise steps of the NMF multiplicative updates (C extension).

The matrix products stay in NumPy/BLAS; these kernels replace the chain of
element-wise NumPy temporaries that follows them, with the same IEEE
operations in the same order, so the result is bit-identical to the NumPy
code in ``nnmf.py`` (see ``_nmf_kernels.py`` for the reference description).
"""
import numpy as np
from libc.math cimport INFINITY, fabs
from libc.string cimport memcpy

# np.spacing of a double with biased exponent E: 2^(E-1075), floored at
# 2^-1074 (E = 0, subnormals); nan for inf/nan (E = 2047). Indexed by E.
cdef double _SPACING[2048]
with np.errstate(over="ignore", invalid="ignore"):
    _tbl = np.spacing(np.ldexp(1.0, np.arange(2048) - 1023))
_tbl[0] = 4.9406564584124654e-324
_tbl[2047] = np.nan
for _e in range(2048):
    _SPACING[_e] = _tbl[_e]


cdef inline double _spacing(double x) nogil:
    """np.spacing(x) for x >= 0 (largest double -> inf, as NumPy)."""
    cdef unsigned long long bits
    if x == 1.7976931348623157e308:
        return INFINITY
    memcpy(&bits, &x, 8)
    return _SPACING[(bits >> 52) & 0x7FF]


def mult_update_delta(double[:, ::1] X, double[:, ::1] num, double[:, ::1] den):
    """
    X_new = max(0, X * (num / (den + spacing(|num|))))  (``nnmf`` 'mult').

    Returns (X_new, max|X_new - X|, max|X|).
    """
    cdef Py_ssize_t r = X.shape[0], c = X.shape[1], i, j
    out_arr = np.empty((r, c), dtype=np.float64)
    cdef double[:, ::1] out = out_arr
    cdef double x, n, v, dmax = 0.0, xmax = 0.0, a
    with nogil:
        for i in range(r):
            for j in range(c):
                x = X[i, j]
                n = num[i, j]
                v = x * (n / (den[i, j] + _spacing(fabs(n))))
                if 0.0 > v:
                    v = 0.0
                out[i, j] = v
                a = fabs(v - x)
                if a > dmax or a != a:  # NaN propagates, as np.max
                    dmax = a
                a = fabs(x)
                if a > xmax or a != a:
                    xmax = a
    return out_arr, dmax, xmax


def mult_update_window(double[:, ::1] X, double[:, ::1] num, double[:, ::1] den,
                       double eps):
    """X_new = X * num / (den + eps)  (``NN_mat_fact_sparse.m``)."""
    cdef Py_ssize_t r = X.shape[0], c = X.shape[1], i, j
    out_arr = np.empty((r, c), dtype=np.float64)
    cdef double[:, ::1] out = out_arr
    with nogil:
        for i in range(r):
            for j in range(c):
                out[i, j] = X[i, j] * num[i, j] / (den[i, j] + eps)
    return out_arr
