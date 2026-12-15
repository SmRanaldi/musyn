"""
Backend dispatcher and top-level adaptive loop for envelope extraction.

Selects the fastest available backend:
  1. Cython C extension (``_loop.so``) — compiled at install
  2. Numba JIT (``_numba_loop``) — compiled on first call
  3. NumPy vectorized (``_numpy_loop``) — always available

References
----------
Ranaldi et al. (2018), Section II-C, Equations (3)–(7).
"""
from __future__ import annotations

import numpy as np

# ── Backend selection ────────────────────────────────────────────────────────


def _get_loop():
    # Numba is imported only when the C extension is missing (slow import).
    from musyn.utils.numba_support import get_adaptive_loop
    return get_adaptive_loop()


try:
    from musyn.envelope._loop import adaptive_loop_c as _cython_loop
    _BACKEND = "cython"
    _fallback_loop = None  # loaded on first use: importing Numba is slow
except ImportError:
    _cython_loop = None
    _fallback_loop, _BACKEND = _get_loop()


def backend() -> str:
    """Return the name of the active adaptive-loop backend."""
    return _BACKEND


def adaptive_envelope(
    whitened: np.ndarray,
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
    Run the adaptive envelope algorithm on a pre-processed signal.

    Dispatches to the fastest compiled backend available. The result is
    the point-by-point envelope estimate w_k.

    Parameters
    ----------
    whitened : np.ndarray, shape (N,)
        Pre-whitened signal (output of ``prewhiten``). The nu-order
        detection (``|·|^ν``) is applied internally by each backend.
    w_init : np.ndarray, shape (N,)
        Initial window lengths (output of ``initialize_window_lengths``).
    alpha : float
        Shape parameter. Paper fixes alpha=1. Default 1.0.
    nu : float
        Detection order. Paper fixes nu=2. Default 2.0.
    max_iter : int
        Maximum number of iterations. Default 100.
    convergence_threshold : float
        Stop when this fraction of samples has converged. Default 1.0
        (all samples, as in the paper); lower it only to trade accuracy for speed.
    chi2_alpha : float
        Significance level for chi-squared convergence test (NumPy backend).
    w_min : int
        Minimum window length in samples. Default 1.
    w_max : int
        Maximum window length in samples. Default 10000.

    Returns
    -------
    envelope : np.ndarray, shape (N,)
        Estimated amplitude envelope.
    info : dict
        ``iterations`` (int), ``converged`` (bool), ``backend`` (str).

    Notes
    -----
    Paper notation: ``w_k = (1/M_k) [Σ |s_{k+i}|^ν]^{1/ν}`` (Eq. 6).
    """
    whitened = np.asarray(whitened, dtype=np.float64)
    w_init_arr = np.asarray(w_init, dtype=np.float64)

    if _cython_loop is not None:
        envelope_arr, n_iter, n_conv, window_lengths = _cython_loop(
            np.ascontiguousarray(whitened), np.ascontiguousarray(w_init_arr),
            alpha, nu, max_iter, convergence_threshold, w_min, w_max,
        )
        n = len(whitened)
        frac = n_conv / n if n else 1.0
        return envelope_arr, {
            "iterations": n_iter,
            "converged": frac >= convergence_threshold,
            "converged_fraction": frac,
            "backend": "cython",
            "window_lengths": window_lengths,
        }

    global _fallback_loop
    if _fallback_loop is None:
        _fallback_loop = _get_loop()[0]
    return _fallback_loop(
        whitened, w_init_arr.copy(), alpha, nu, max_iter,
        convergence_threshold, chi2_alpha, w_min, w_max,
    )
