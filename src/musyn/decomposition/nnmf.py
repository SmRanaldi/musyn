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
from musyn.decomposition.updates import reconstruction_error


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
        Stop when ||D - WC||_F changed by less than ``tol`` (absolute) over
        the last ``window`` iterations. Default 1e-5, as in the reference
        MATLAB code. Being absolute, the test depends on the amplitude scale
        of D, exactly as in the reference code.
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
    Update rules (Soomro et al. 2018, Eq. 2-3), C first as in the reference
    MATLAB code:
      C ← C * (W^T D) / (W^T W C + ε)
      W ← W * (D C^T) / (W C C^T + ε)
    """
    W, C = get_init(init, D, n_synergies, rng)
    D = np.asarray(D, dtype=float)
    eps = np.finfo(float).eps
    norm_D2 = float(np.sum(D * D))

    error_history = [reconstruction_error(D, W, C)]
    converged = False

    for it in range(max_iter):
        # H (= C) first, then W, as in NN_mat_fact_sparse.m
        C = C * (W.T @ D) / (W.T @ W @ C + eps)
        DCt = D @ C.T
        CCt = C @ C.T
        W = W * DCt / (W @ CCt + eps)
        # ||D - WC||_F^2 = ||D||^2 - 2<W, D C^T> + <W^T W, C C^T>, reusing the products above
        sq = norm_D2 - 2.0 * float(np.sum(W * DCt)) + float(np.sum((W.T @ W) * CCt))
        error = float(np.sqrt(max(sq, 0.0)))
        error_history.append(error)

        if callback is not None:
            callback(it, W, C, error)

        if it >= window and abs(error_history[-1 - window] - error) < tol:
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
