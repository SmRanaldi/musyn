"""
Core NMF loop for muscle synergy extraction.

References
----------
Soomro et al. (2018) "Comparison of Initialization Techniques for Accurate
Extraction of Muscle Synergies from Myoelectric Signals via NNMF."
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from musyn.decomposition.init_strategies import InitStrategy, get_init
from musyn.decomposition.updates import reconstruction_error, update_C, update_W


def run_nnmf(
    D: np.ndarray,
    n_synergies: int,
    init: InitStrategy = "sparse",
    max_iter: int = 100_000,
    tol: float = 1e-5,
    rng=None,
    callback: Callable | None = None,
    window: int = 30,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run NMF with multiplicative update rules.

    Factors D ≈ W @ C where W ≥ 0 (synergy weights) and C ≥ 0
    (activation coefficients).

    Parameters
    ----------
    D : np.ndarray, shape (M x N)
        Non-negative data matrix (EMG envelope).
    n_synergies : int
        Number of synergies k.
    init : {'rand', 'nsvd', 'sparse'}
        Initialization strategy. 'sparse' is empirically best
        (Soomro et al. 2018).
    max_iter : int
        Maximum update iterations. Default 100000, as in the reference
        MATLAB implementation (``NN_mat_fact_sparse.m``).
    tol : float
        Stop when the reconstruction error changed by less than
        ``tol * error`` over the last ``window`` iterations. Default 1e-5.
        The reference MATLAB code stops on an absolute change < 1e-5 of
        ||D - WC||_F over 30 iterations; the relative form used here is the
        same test for ||D - WC||_F = 1 and does not depend on the amplitude
        scale of D.
    rng : int, np.random.Generator, or None
        Random seed / generator.
    window : int
        Number of iterations over which the error change is measured.
        Default 30 (reference MATLAB code).
    callback : callable, optional
        Called each iteration as ``callback(iteration, W, C, error)``.

    Returns
    -------
    W : np.ndarray, shape (M x k)
        Synergy weight matrix.
    C : np.ndarray, shape (k x N)
        Synergy activation matrix.
    info : dict
        ``n_iter`` (int), ``converged`` (bool),
        ``final_error`` (float), ``error_history`` (list[float]).

    Notes
    -----
    Update rules (Soomro et al. 2018, Eq. 2-3):
      W ← W * (D C^T) / (W C C^T + ε)
      C ← C * (W^T D) / (W^T W C + ε)
    """
    W, C = get_init(init, D, n_synergies, rng)

    error_history = [reconstruction_error(D, W, C)]
    converged = False

    for it in range(max_iter):
        W = update_W(D, W, C)
        C = update_C(D, W, C)
        error = reconstruction_error(D, W, C)
        error_history.append(error)

        if callback is not None:
            callback(it, W, C, error)

        if it >= window:
            past = error_history[-1 - window]
            if past > 0 and abs(past - error) < tol * past:
                converged = True
                break

    return W, C, {
        "n_iter": it + 1,
        "converged": converged,
        "final_error": float(error_history[-1]),
        "error_history": error_history,
    }


def run_nnmf_multi(
    D: np.ndarray,
    n_synergies: int,
    n_runs: int = 10,
    init: InitStrategy = "sparse",
    max_iter: int = 100_000,
    tol: float = 1e-5,
    rng=None,
    window: int = 30,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run NMF ``n_runs`` times and return the solution with minimum error.

    Parameters
    ----------
    D : np.ndarray, shape (M x N)
    n_synergies : int
    n_runs : int
        Number of independent restarts. Default 10.
    init : InitStrategy
        Initialization strategy.
    max_iter : int
    tol : float
    rng : int, np.random.Generator, or None
        Master seed; each run gets an independent child generator.
    window : int
        See ``run_nnmf``.

    Returns
    -------
    W : np.ndarray, shape (M x k)
    C : np.ndarray, shape (k x N)
    info : dict
        Same as ``run_nnmf`` plus ``n_runs`` and ``best_run`` index.
    """
    master_rng = np.random.default_rng(rng)
    seeds = master_rng.integers(0, 2**31, size=n_runs)

    best_error = np.inf
    best_W = best_C = best_info = None

    for run_idx, seed in enumerate(seeds):
        W, C, info = run_nnmf(D, n_synergies, init=init, max_iter=max_iter,
                               tol=tol, rng=int(seed), window=window)
        if info["final_error"] < best_error:
            best_error = info["final_error"]
            best_W, best_C, best_info = W, C, info
            best_info["best_run"] = run_idx

    best_info["n_runs"] = n_runs
    return best_W, best_C, best_info
