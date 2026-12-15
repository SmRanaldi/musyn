# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""
Fused element-wise steps of the NMF multiplicative updates (C extension).

The matrix products stay in NumPy/BLAS; these kernels replace the chain of
element-wise NumPy temporaries that follows them, with the same IEEE
operations in the same order, so the result is bit-identical to the NumPy
code in ``nnmf.py`` (see ``_nmf_numpy.py`` for the reference description).
"""
import numpy as np
cimport numpy as cnp
from libc.math cimport frexp, ldexp, fabs

cnp.import_array()

cdef double _TINY = 4.9406564584124654e-324  # spacing(0), smallest subnormal


cdef inline double _spacing(double x) nogil:
    """np.spacing(x) for x >= 0 finite: distance to the next larger double."""
    cdef int e
    cdef double s
    if x == 0.0:
        return _TINY
    frexp(x, &e)
    s = ldexp(1.0, e - 53)
    return s if s > _TINY else _TINY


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
                if a > dmax:
                    dmax = a
                a = fabs(x)
                if a > xmax:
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
