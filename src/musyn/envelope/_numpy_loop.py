"""
NumPy implementation of the adaptive envelope loop (Ranaldi et al. 2018).

This file is the reference description of the algorithm. The Cython
(``_loop.pyx``) and Numba (``_numba_loop.py``) backends implement the same
steps with the same formulas, so all three return the same envelope up to
floating-point rounding.

Signal model (Eq. 3.1): s_k = |w_k|^α · n_k, n_k ~ N(0, 1) white.
Constants for Gaussian n:
    p      = E|n|^(1/α)                 (sqrt(2/π) for α = 1)
    q      = E|n|^ν                     (1 for ν = 2)
    f(α,ν) = (√π·Γ(ν+½)/Γ²((ν+1)/2) − 1) / (α·ν)²       (0.5 for α=1, ν=2)

Per sample k, with window half-length L_k = ceil(M_k/2) and offsets
j = i − k inside the window [k − L_k, k + L_k] (clipped at the edges):

1. Envelope, re-linearizer of Eq. 3.8:
       w_k = ( Σ_j |s_{k+j}|^ν / (n_win · q) )^(1/(α·ν))
2. Derivatives a_k, b_k (Appendix B): least-squares fit of
       y_j = |s_{k+j}|^(1/α) / p  ≈  w + a_k·j + (b_k/2)·j²
   solved exactly from the 3×3 normal equations. For a full symmetric window
   this is Eq. 3.6 for a_k and Eq. 3.7 for b_k with the signs of the exact
   least-squares solution:
       b_k = 2[ Σj²y/Σj⁴ − C_k·Σ(1 − j²C_k)y / (2L+1 − C_k·Σj²) ],
       C_k = Σj²/Σj⁴
   (the printed Eqs. 3.7/8.5 show "+" in both places; with them a parabola of
   known curvature is not recovered).
3. Window update, minimum of the MSE of Eq. 7.15 (derivative Eq. 7.16):
       A_k = a_k/2,  B_k = (b_k + (αν−1)·a_k²/(4w_k)) / 6
       M_k = ( 4·w_k²·f(α,ν) / (B_k + ½(αν−1)·A_k²/w_k)² )^(1/5)
   rounded and clipped to [w_min, w_max]. (Eq. 7.17 prints w_k⁴; setting
   Eq. 7.16 to zero gives w_k², which also makes M_k independent of the
   signal's amplitude scale.)
4. Convergence (Section 2.3): exact entropy H(χ²_{M_k}) per iteration; sample
   k stops at the first iteration h with H_h − H_{h−1} <= H_{h+1} − H_h and
   keeps its iteration-h estimate (see ``_entropy``). The loop ends when all
   samples have stopped (``convergence_threshold`` = 1.0) or at ``max_iter``.

Every active sample is updated from its own iteration-h state only, so the
update order does not matter.
"""
from __future__ import annotations

import math

import numpy as np

from musyn.envelope._entropy import chi2_entropy_table, window_index

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def _p_norm(alpha: float) -> float:
    """p = E|n|^(1/α) = 2^(1/(2α))·Γ((α+1)/(2α))/√π; sqrt(2/π) for α = 1."""
    return (2.0 ** (1.0 / (2.0 * alpha))) * math.gamma((alpha + 1.0) / (2.0 * alpha)) / math.sqrt(math.pi)


def _q_norm(nu: float) -> float:
    """q = E|n|^ν = 2^(ν/2)·Γ((ν+1)/2)/√π; 1 for ν = 2."""
    return (2.0 ** (nu / 2.0)) * math.gamma((nu + 1.0) / 2.0) / math.sqrt(math.pi)


def _f_alpha_nu(alpha: float, nu: float) -> float:
    """
    f(α,ν) = (√π·Γ(ν+½)/Γ²((ν+1)/2) − 1)/(α·ν)²: relative variance of the
    ν-order estimate (Filligoi & Mandarini 1984; delta method). Eq. 3.5 prints
    Γ²(ν+½) in the denominator, a typo (it would give 0.083 instead of 0.5
    for α = 1, ν = 2, and not the variance of a squared Gaussian).
    """
    kurt = math.sqrt(math.pi) * math.gamma(nu + 0.5) / math.gamma((nu + 1.0) / 2.0) ** 2
    return (kurt - 1.0) / ((alpha * nu) ** 2)


# ---------------------------------------------------------------------------
# Per-sample kernels
# ---------------------------------------------------------------------------


def _solve_parabola(t0, t1, t2, t3, t4, y0, y1, y2, scale):
    """Least-squares (a, b) of y ≈ w + a·j + (b/2)·j² from moments in u = j/scale."""
    det = t0 * (t2 * t4 - t3 * t3) - t1 * (t1 * t4 - t3 * t2) + t2 * (t1 * t3 - t2 * t2)
    if abs(det) < 1e-12:
        return 0.0, 0.0
    det_a = t0 * (y1 * t4 - t3 * y2) - y0 * (t1 * t4 - t3 * t2) + t2 * (t1 * y2 - y1 * t2)
    det_c = t0 * (t2 * y2 - y1 * t3) - t1 * (t1 * y2 - y1 * t2) + y0 * (t1 * t3 - t2 * t2)
    a = det_a / det / scale
    b = 2.0 * det_c / det / (scale * scale)
    return a, b


def _local_estimates(
    abs_sig: np.ndarray,
    y_all: np.ndarray,
    k: int,
    m_k: float,
    nu: float,
    q: float,
    exp_env: float,
) -> tuple[float, float, float]:
    """Envelope w_k and derivatives a_k, b_k for window length m_k."""
    n = abs_sig.shape[0]
    half = int(math.ceil(m_k * 0.5))
    lo = max(0, k - half)
    hi = min(n - 1, k + half)
    s = abs_sig[lo:hi + 1]
    cnt = s.shape[0]
    env = (float(np.sum(s ** nu)) / cnt / q) ** exp_env

    scale = float(max(half, 1))
    u = (np.arange(lo, hi + 1, dtype=np.float64) - k) / scale
    y = y_all[lo:hi + 1]
    u2 = u * u
    a, b = _solve_parabola(
        float(cnt), float(np.sum(u)), float(np.sum(u2)),
        float(np.sum(u2 * u)), float(np.sum(u2 * u2)),
        float(np.sum(y)), float(np.dot(u, y)), float(np.dot(u2, y)),
        scale,
    )
    return env, a, b


def _window_length(
    env_k: float, a_k: float, b_k: float,
    alpha_nu_m1: float, f_val: float, w_min: int, w_max: int,
) -> float:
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


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def adaptive_loop_np(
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
    """
    Adaptive envelope loop — NumPy implementation (see module docstring).

    Parameters
    ----------
    signal : np.ndarray, shape (N,)
        Pre-whitened sEMG signal (NOT the nu-order detected signal).
    w_init : np.ndarray, shape (N,)
        Initial window lengths M_0 (samples).
    alpha, nu : float
        Signal model parameters (paper defaults: 1.0 and 2.0).
    max_iter : int
        Maximum iterations.
    convergence_threshold : float
        Stop when this fraction of samples has converged (paper: 1.0).
    chi2_alpha : float
        Not used; kept for API consistency.
    w_min, w_max : int
        Window length bounds.

    Returns
    -------
    envelope : np.ndarray, shape (N,)
    info : dict
        ``iterations``, ``converged``, ``converged_fraction``, ``backend``,
        ``window_lengths``.
    """
    signal = np.ascontiguousarray(signal, dtype=np.float64)
    n = signal.shape[0]
    p = _p_norm(alpha)
    q = _q_norm(nu)
    f_val = _f_alpha_nu(alpha, nu)
    exp_env = 1.0 / (alpha * nu)
    alpha_nu_m1 = alpha * nu - 1.0
    ent = chi2_entropy_table(w_max)

    abs_sig = np.abs(signal)
    y_all = abs_sig ** (1.0 / alpha) / p

    m = np.asarray(w_init, dtype=np.float64).copy()
    w_env = np.empty(n)
    d1 = np.empty(n)
    d2 = np.empty(n)
    h1 = np.empty(n)                 # entropy at the current iterate (h)
    h2 = np.zeros(n)                 # entropy at the previous iterate (h-1)
    for k in range(n):
        w_env[k], d1[k], d2[k] = _local_estimates(abs_sig, y_all, k, m[k], nu, q, exp_env)
        h1[k] = ent[window_index(m[k], w_max)]
    frozen = np.zeros(n, dtype=bool)
    n_conv = 0

    n_iter = 0
    for iteration in range(max_iter):
        n_iter = iteration + 1
        for k in range(n):
            if frozen[k]:
                continue
            m_cand = _window_length(w_env[k], d1[k], d2[k], alpha_nu_m1, f_val, w_min, w_max)
            h_new = ent[window_index(m_cand, w_max)]
            if iteration >= 1 and (h1[k] - h2[k]) <= (h_new - h1[k]):
                frozen[k] = True     # keep the iteration-h estimate
                n_conv += 1
                continue
            m[k] = m_cand
            w_env[k], d1[k], d2[k] = _local_estimates(abs_sig, y_all, k, m_cand, nu, q, exp_env)
            h2[k] = h1[k]
            h1[k] = h_new
        if n_conv >= convergence_threshold * n:
            break

    frac = n_conv / n if n else 1.0
    return w_env, {
        "iterations": n_iter,
        "converged": frac >= convergence_threshold,
        "converged_fraction": frac,
        "backend": "numpy",
        "window_lengths": m,
    }
