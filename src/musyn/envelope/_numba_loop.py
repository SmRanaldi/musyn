"""
Numba JIT implementation of the adaptive envelope loop (Ranaldi et al. 2018).

Same algorithm, formulas and convergence rule as the NumPy reference
(``_numpy_loop.py``, whose docstring documents every step and where it
differs from the printed equations); only the loops are compiled. When Numba
is not installed, ``adaptive_loop_nb`` delegates to the NumPy backend.
"""
from __future__ import annotations

import math

import numpy as np

from musyn.envelope._entropy import chi2_entropy_table
from musyn.envelope._numpy_loop import _f_alpha_nu, _p_norm, _q_norm
from musyn.utils.numba_support import NUMBA_AVAILABLE, njit


@njit(cache=True)
def _window_index_nb(m: float, w_max: int) -> int:
    i = int(round(m))
    if i < 1:
        return 1
    if i > w_max:
        return w_max
    return i


@njit(cache=True)
def _local_estimates_nb(abs_sig, y_all, k, m_k, nu, q, exp_env):
    """Envelope w_k and LS derivatives a_k, b_k (see _numpy_loop)."""
    n = abs_sig.shape[0]
    half = int(math.ceil(m_k * 0.5))
    lo = max(0, k - half)
    hi = min(n - 1, k + half)
    scale = float(max(half, 1))
    acc = 0.0
    t1 = 0.0
    t2 = 0.0
    t3 = 0.0
    t4 = 0.0
    y0 = 0.0
    y1 = 0.0
    y2 = 0.0
    for i in range(lo, hi + 1):
        acc += abs_sig[i] ** nu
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
    t0 = float(hi - lo + 1)
    env = (acc / t0 / q) ** exp_env

    det = t0 * (t2 * t4 - t3 * t3) - t1 * (t1 * t4 - t3 * t2) + t2 * (t1 * t3 - t2 * t2)
    if abs(det) < 1e-12:
        return env, 0.0, 0.0
    det_a = t0 * (y1 * t4 - t3 * y2) - y0 * (t1 * t4 - t3 * t2) + t2 * (t1 * y2 - y1 * t2)
    det_c = t0 * (t2 * y2 - y1 * t3) - t1 * (t1 * y2 - y1 * t2) + y0 * (t1 * t3 - t2 * t2)
    return env, det_a / det / scale, 2.0 * det_c / det / (scale * scale)


@njit(cache=True)
def _window_length_nb(env_k, a_k, b_k, alpha_nu_m1, f_val, w_min, w_max):
    """MSE-optimal window M_k (Eqs. 3.2-3.4 with w_k² from Eq. 7.16)."""
    if env_k <= 0.0:
        return float(w_max)
    big_a = 0.5 * a_k
    big_b = (b_k + alpha_nu_m1 * a_k * a_k / (4.0 * env_k)) / 6.0
    den = big_b + 0.5 * alpha_nu_m1 * big_a * big_a / env_k
    if den == 0.0:
        return float(w_max)
    m_k = float(round((4.0 * env_k * env_k * f_val / (den * den)) ** 0.2))
    return min(max(m_k, float(w_min)), float(w_max))


@njit(cache=True)
def _adaptive_loop_core(signal, m, alpha, nu, p, q, f_val, ent,
                        max_iter, convergence_threshold, w_min, w_max):
    n = signal.shape[0]
    exp_env = 1.0 / (alpha * nu)
    alpha_nu_m1 = alpha * nu - 1.0
    abs_sig = np.abs(signal)
    y_all = abs_sig ** (1.0 / alpha) / p

    w_env = np.empty(n)
    d1 = np.empty(n)
    d2 = np.empty(n)
    h1 = np.empty(n)
    h2 = np.zeros(n)
    for k in range(n):
        w_env[k], d1[k], d2[k] = _local_estimates_nb(abs_sig, y_all, k, m[k], nu, q, exp_env)
        h1[k] = ent[_window_index_nb(m[k], w_max)]
    frozen = np.zeros(n, dtype=np.uint8)
    n_conv = 0

    n_iter = 0
    for iteration in range(max_iter):
        n_iter = iteration + 1
        for k in range(n):
            if frozen[k]:
                continue
            m_cand = _window_length_nb(w_env[k], d1[k], d2[k], alpha_nu_m1, f_val, w_min, w_max)
            h_new = ent[_window_index_nb(m_cand, w_max)]
            if iteration >= 1 and (h1[k] - h2[k]) <= (h_new - h1[k]):
                frozen[k] = 1
                n_conv += 1
                continue
            m[k] = m_cand
            w_env[k], d1[k], d2[k] = _local_estimates_nb(abs_sig, y_all, k, m_cand, nu, q, exp_env)
            h2[k] = h1[k]
            h1[k] = h_new
        if n_conv >= convergence_threshold * n:
            break
    return w_env, m, n_iter, n_conv


def adaptive_loop_nb(
    signal: np.ndarray,
    w_init: np.ndarray,
    alpha: float = 1.0,
    nu: float = 2.0,
    max_iter: int = 100,
    convergence_threshold: float = 1.0,
    chi2_alpha: float = 0.05,
    w_min: int = 1,
    w_max: int = 10000,
) -> tuple[np.ndarray, dict]:
    """Adaptive envelope loop — Numba JIT implementation (see _numpy_loop)."""
    if not NUMBA_AVAILABLE:
        from musyn.envelope._numpy_loop import adaptive_loop_np
        return adaptive_loop_np(
            signal, w_init, alpha, nu, max_iter,
            convergence_threshold, chi2_alpha, w_min, w_max,
        )
    signal = np.ascontiguousarray(signal, dtype=np.float64)
    n = signal.shape[0]
    envelope, m_arr, n_iter, n_conv = _adaptive_loop_core(
        signal, np.asarray(w_init, dtype=np.float64).copy(),
        float(alpha), float(nu), _p_norm(alpha), _q_norm(nu), _f_alpha_nu(alpha, nu),
        chi2_entropy_table(w_max), int(max_iter), float(convergence_threshold),
        int(w_min), int(w_max),
    )
    frac = n_conv / n if n else 1.0
    return envelope, {
        "iterations": n_iter,
        "converged": frac >= convergence_threshold,
        "converged_fraction": frac,
        "backend": "numba",
        "window_lengths": m_arr,
    }
