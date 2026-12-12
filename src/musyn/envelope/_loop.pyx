# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""
Cython C extension for the adaptive envelope loop (Ranaldi et al. 2018).

Same algorithm, formulas and convergence rule as the NumPy reference
(``_numpy_loop.py``, whose docstring documents every step and where it
differs from the printed equations); only the loops are compiled. Constants
(p, q, f) and the exact chi-squared entropy table come from the same Python
helpers the other backends use.

If this extension is not compiled, the package falls back to Numba JIT or
NumPy — see adaptive.py.
"""

import numpy as np
cimport numpy as np
from libc.math cimport fabs, pow as c_pow, ceil as c_ceil, round as c_round

from musyn.envelope._entropy import chi2_entropy_table
from musyn.envelope._numpy_loop import _f_alpha_nu, _p_norm, _q_norm

np.import_array()


cdef inline int _window_index(double m, int w_max) noexcept nogil:
    cdef int i = <int>c_round(m)
    if i < 1:
        return 1
    if i > w_max:
        return w_max
    return i


cdef void _local_estimates(
    const double* abs_sig, const double* y_all, int n, int k, double m_k,
    double nu, double q, double exp_env,
    double* env_out, double* a_out, double* b_out,
) noexcept nogil:
    """Envelope w_k and LS derivatives a_k, b_k (see _numpy_loop)."""
    cdef int half = <int>c_ceil(m_k * 0.5)
    cdef int lo = k - half
    cdef int hi = k + half
    cdef int i
    cdef double scale, acc = 0.0
    cdef double t0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0
    cdef double y0 = 0.0, y1 = 0.0, y2 = 0.0
    cdef double u, u2, y, det, det_a, det_c
    if lo < 0:
        lo = 0
    if hi > n - 1:
        hi = n - 1
    scale = <double>(half if half > 1 else 1)
    for i in range(lo, hi + 1):
        acc += c_pow(abs_sig[i], nu)
        u = (i - k) / scale
        u2 = u * u
        y = y_all[i]
        t1 += u
        t2 += u2
        t3 += u2 * u
        t4 += u2 * u2
        y0 += y
        y1 += u * y
        y2 += u2 * y
    t0 = <double>(hi - lo + 1)
    env_out[0] = c_pow(acc / t0 / q, exp_env)

    det = t0 * (t2 * t4 - t3 * t3) - t1 * (t1 * t4 - t3 * t2) + t2 * (t1 * t3 - t2 * t2)
    if fabs(det) < 1e-12:
        a_out[0] = 0.0
        b_out[0] = 0.0
        return
    det_a = t0 * (y1 * t4 - t3 * y2) - y0 * (t1 * t4 - t3 * t2) + t2 * (t1 * y2 - y1 * t2)
    det_c = t0 * (t2 * y2 - y1 * t3) - t1 * (t1 * y2 - y1 * t2) + y0 * (t1 * t3 - t2 * t2)
    a_out[0] = det_a / det / scale
    b_out[0] = 2.0 * det_c / det / (scale * scale)


cdef double _window_length(
    double env_k, double a_k, double b_k,
    double alpha_nu_m1, double f_val, int w_min, int w_max,
) noexcept nogil:
    """MSE-optimal window M_k (Eqs. 3.2-3.4 with w_k² from Eq. 7.16)."""
    cdef double big_a, big_b, den, m_k
    if env_k <= 0.0:
        return <double>w_max
    big_a = 0.5 * a_k
    big_b = (b_k + alpha_nu_m1 * a_k * a_k / (4.0 * env_k)) / 6.0
    den = big_b + 0.5 * alpha_nu_m1 * big_a * big_a / env_k
    if den == 0.0:
        return <double>w_max
    m_k = c_round(c_pow(4.0 * env_k * env_k * f_val / (den * den), 0.2))
    if m_k < <double>w_min:
        m_k = <double>w_min
    if m_k > <double>w_max:
        m_k = <double>w_max
    return m_k


def adaptive_loop_c(
    double[::1] signal not None,
    double[::1] w_init not None,
    double alpha = 1.0,
    double nu = 2.0,
    int max_iter = 100,
    double convergence_threshold = 1.0,
    int w_min = 1,
    int w_max = 10000,
):
    """
    Adaptive envelope loop — Cython implementation (see _numpy_loop).

    Returns
    -------
    envelope : np.ndarray, shape (N,)
    n_iter : int
    n_conv : int
        Number of samples that met the convergence rule.
    window_lengths : np.ndarray, shape (N,)
    """
    cdef int n = signal.shape[0]
    cdef double p = _p_norm(alpha)
    cdef double q = _q_norm(nu)
    cdef double f_val = _f_alpha_nu(alpha, nu)
    cdef double exp_env = 1.0 / (alpha * nu)
    cdef double alpha_nu_m1 = alpha * nu - 1.0
    cdef double[::1] ent = chi2_entropy_table(w_max)

    abs_np = np.abs(np.asarray(signal))
    cdef double[::1] abs_sig = abs_np
    cdef double[::1] y_all = np.ascontiguousarray(abs_np ** (1.0 / alpha) / p)

    cdef double[::1] m = np.array(w_init, dtype=np.float64)
    cdef double[::1] w_env = np.empty(n, dtype=np.float64)
    cdef double[::1] d1 = np.empty(n, dtype=np.float64)
    cdef double[::1] d2 = np.empty(n, dtype=np.float64)
    cdef double[::1] h1 = np.empty(n, dtype=np.float64)
    cdef double[::1] h2 = np.zeros(n, dtype=np.float64)
    cdef unsigned char[::1] frozen = np.zeros(n, dtype=np.uint8)

    cdef int k, iteration, n_conv = 0, n_iter = 0
    cdef double m_cand, h_new

    with nogil:
        for k in range(n):
            _local_estimates(&abs_sig[0], &y_all[0], n, k, m[k], nu, q, exp_env,
                             &w_env[k], &d1[k], &d2[k])
            h1[k] = ent[_window_index(m[k], w_max)]

        for iteration in range(max_iter):
            n_iter = iteration + 1
            for k in range(n):
                if frozen[k]:
                    continue
                m_cand = _window_length(w_env[k], d1[k], d2[k], alpha_nu_m1, f_val, w_min, w_max)
                h_new = ent[_window_index(m_cand, w_max)]
                if iteration >= 1 and (h1[k] - h2[k]) <= (h_new - h1[k]):
                    frozen[k] = 1          # keep the iteration-h estimate
                    n_conv += 1
                    continue
                m[k] = m_cand
                _local_estimates(&abs_sig[0], &y_all[0], n, k, m_cand, nu, q, exp_env,
                                 &w_env[k], &d1[k], &d2[k])
                h2[k] = h1[k]
                h1[k] = h_new
            if n_conv >= convergence_threshold * n:
                break

    return np.asarray(w_env), n_iter, n_conv, np.asarray(m)
