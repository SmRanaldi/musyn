"""
Core NMF loop for muscle synergy extraction.

Two reference implementations are reproduced, chosen by the initialization:

- ``init='rand'`` (default): the multiplicative algorithm of MATLAB ``nnmf``
  as called by ``synergiesAICWavelet.m`` (NSyn_Criteria v2.0) for the
  simulations of Ranaldi et al. (2021):
  ``nnmf(M, k, 'algorithm', 'mult', 'replicates', 10,
  'options', statset('MaxIter', 1000, 'TolFun', 1e-4, 'TolX', 1e-4))``.
- ``init='sparse'`` / ``'nsvd'``: ``NN_mat_fact_sparse.m`` (Soomro et al. 2018),
  which stops on the change of ||D - WC||_F over 30 iterations.

References
----------
Soomro et al. (2018) "Comparison of Initialization Techniques for Accurate
Extraction of Muscle Synergies from Myoelectric Signals via NNMF."
Ranaldi et al. (2021) "An Objective, Information-Based Approach for Selecting
the Number of Muscle Synergies via NNMF." IEEE TNSRE.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from musyn.decomposition._nmf_kernels import mult_update_delta, mult_update_window
from musyn.decomposition.init_strategies import InitStrategy, get_init
from musyn.decomposition.updates import reconstruction_error
from musyn.utils.parallel import single_blas_thread_when_sequential

StopRule = Literal["delta", "window"]

# Defaults that reproduce the reference code of each stopping rule.
_RULE_DEFAULTS = {
    "delta": dict(max_iter=1000, tol=1e-4, tol_x=1e-4),
    "window": dict(max_iter=100_000, tol=1e-5, tol_x=None),
}
_INIT_RULE = {"rand": "delta", "sparse": "window", "nsvd": "window"}


def _resolve(init, stop, max_iter, tol, tol_x):
    stop = _INIT_RULE[init] if stop is None else stop
    if stop not in _RULE_DEFAULTS:
        raise ValueError(f"stop must be 'delta' or 'window', got {stop!r}")
    d = _RULE_DEFAULTS[stop]
    max_iter = d["max_iter"] if max_iter is None else max_iter
    tol = d["tol"] if tol is None else tol
    tol_x = d["tol_x"] if tol_x is None else tol_x
    return stop, int(max_iter), float(tol), tol_x


def run_nnmf(
    D: np.ndarray,
    n_synergies: int,
    init: InitStrategy = "rand",
    max_iter: int | None = None,
    tol: float | None = None,
    rng=None,
    callback: Callable | None = None,
    window: int = 30,
    stop: StopRule | None = None,
    tol_x: float | None = None,
    W0: np.ndarray | None = None,
    C0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run NMF with multiplicative update rules (C first, then W).

    Factors D ≈ W @ C where W ≥ 0 (synergy weights) and C ≥ 0
    (activation coefficients). Left at their defaults, the parameters
    reproduce the reference code of the chosen initialization (module
    docstring).

    Parameters
    ----------
    D : np.ndarray, shape (M x N)
        Non-negative data matrix (EMG envelope).
    n_synergies : int
        Number of synergies k.
    init : {'rand', 'nsvd', 'sparse'}
        Initialization strategy. Default 'rand'.
    max_iter : int, optional
        Maximum update iterations. Default 1000 with ``stop='delta'``,
        100000 with ``stop='window'``.
    tol : float, optional
        ``stop='delta'``: stop when the RMS residual decreased by no more than
        ``tol * max(1, previous RMS)`` in one iteration (TolFun of ``nnmf``).
        Default 1e-4.
        ``stop='window'``: stop when ||D - WC||_F changed by less than ``tol``
        (absolute) over the last ``window`` iterations. Default 1e-5.
    rng : int, np.random.Generator, or None
        Random seed / generator.
    callback : callable, optional
        Called each iteration as ``callback(iteration, W, C, error)``.
    window : int
        Iterations over which the change is measured with ``stop='window'``.
        Default 30.
    stop : {'delta', 'window'}, optional
        Stopping rule. Default 'delta' for 'rand', 'window' otherwise.
    tol_x : float, optional
        ``stop='delta'`` only: also stop when the largest change of W or C,
        relative to the largest previous entry, is ≤ ``tol_x`` (TolX of
        ``nnmf``). Default 1e-4.
    W0, C0 : np.ndarray, optional
        Starting matrices; replace the initialization when both are given.

    Returns
    -------
    W : np.ndarray, shape (M x k)
    C : np.ndarray, shape (k x N)
    info : dict
        ``n_iter`` (int), ``converged`` (bool), ``final_error`` (float,
        ||D - WC||_F), ``error_history`` (list[float]).

    Notes
    -----
    ``stop='delta'`` follows ``nnmf`` ('mult')::

      C ← max(0, C * (W^T D) / (W^T W C + spacing(W^T D)))
      W ← max(0, W * (D C^T) / (W C C^T + spacing(D C^T)))

    and, as ``nnmf`` does, rescales the result so that each row of C has unit
    L2 norm and sorts the synergies by decreasing ||W_i||².
    ``stop='window'`` follows ``NN_mat_fact_sparse.m`` with ε = machine eps.
    """
    stop, max_iter, tol, tol_x = _resolve(init, stop, max_iter, tol, tol_x)
    D = np.asarray(D, dtype=float)
    if W0 is not None and C0 is not None:
        W, C = np.array(W0, dtype=float), np.array(C0, dtype=float)
    else:
        W, C = get_init(init, D, n_synergies, rng)
    norm_D2 = float(np.sum(D * D))
    n_el = D.size

    def _frob(W, DCt, CCt):
        # ||D - WC||_F^2 = ||D||^2 - 2<W, D C^T> + <W^T W, C C^T>
        sq = norm_D2 - 2.0 * float(np.sum(W * DCt)) + float(np.sum((W.T @ W) * CCt))
        return float(np.sqrt(max(sq, 0.0)))

    error_history = [reconstruction_error(D, W, C)]
    converged = False
    it = -1

    if stop == "delta":
        sqrteps = np.sqrt(np.finfo(float).eps)
        rms_prev = None
        for it in range(max_iter):
            # C_new = max(0, C * (num / ((W'W) C + spacing(|num|)))), fused (_nmf_kernels)
            C_new, dc_abs, c_max = mult_update_delta(C, W.T @ D, (W.T @ W) @ C)
            DCt = D @ C_new.T
            CCt = C_new @ C_new.T
            W_new, dw_abs, w_max = mult_update_delta(W, DCt, W @ CCt)
            error = _frob(W_new, DCt, CCt)
            rms = error / np.sqrt(n_el)
            dw = dw_abs / (sqrteps + w_max)
            dc = dc_abs / (sqrteps + c_max)
            W, C = W_new, C_new
            error_history.append(error)
            if callback is not None:
                callback(it, W, C, error)
            if it > 0 and (max(dw, dc) <= tol_x
                           or rms_prev - rms <= tol * max(1.0, rms_prev)):
                converged = True
                break
            rms_prev = rms

        # Output convention of nnmf: unit-norm rows of C, synergies by decreasing ||W_i||^2
        hlen = np.sqrt(np.sum(C * C, axis=1))
        hlen[hlen == 0] = 1.0
        W = W * hlen
        C = C / hlen[:, None]
        order = np.argsort(-np.sum(W * W, axis=0), kind="stable")
        W, C = W[:, order], C[order]
    else:
        eps = np.finfo(float).eps
        for it in range(max_iter):
            C = mult_update_window(C, W.T @ D, W.T @ W @ C, eps)
            DCt = D @ C.T
            CCt = C @ C.T
            W = mult_update_window(W, DCt, W @ CCt, eps)
            error = _frob(W, DCt, CCt)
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


def nnmf_run_plan(D, n_synergies, n_runs=10, init="rand", rng=None):
    """
    The ``n_runs`` starts of ``run_nnmf_multi``: a list of
    ``(run_idx, seed, W0, C0)``, so the runs can be executed in any order or
    in parallel (``nnmf_single_run``) and reduced with ``nnmf_pick_best``.
    """
    D = np.asarray(D, dtype=float)
    master_rng = np.random.default_rng(rng)
    seeds = master_rng.integers(0, 2**31, size=n_runs)
    n_rows, n_cols = D.shape
    plan = []
    for run_idx, seed in enumerate(seeds):
        W0 = C0 = None
        if init == "rand" and run_idx == 0:
            if n_synergies == n_cols:
                W0, C0 = D.copy(), np.eye(n_synergies)
            elif n_synergies == n_rows:
                W0, C0 = np.eye(n_synergies), D.copy()
        plan.append((run_idx, int(seed), W0, C0))
    return plan


def nnmf_single_run(D, n_synergies, seed, W0=None, C0=None, init="rand", max_iter=None,
                    tol=None, window=30, stop=None, tol_x=None):
    """One start of ``run_nnmf_multi`` (see ``nnmf_run_plan``)."""
    return run_nnmf(D, n_synergies, init=init, max_iter=max_iter, tol=tol, rng=seed,
                    window=window, stop=stop, tol_x=tol_x, W0=W0, C0=C0)


def nnmf_pick_best(results, n_runs):
    """Minimum-error solution among the runs, in run order (ties: first run)."""
    best_error = np.inf
    best_W = best_C = best_info = None
    for run_idx, (W, C, info) in enumerate(results):
        if info["final_error"] < best_error:
            best_error = info["final_error"]
            best_W, best_C, best_info = W, C, info
            best_info["best_run"] = run_idx
    best_info["n_runs"] = n_runs
    return best_W, best_C, best_info


@single_blas_thread_when_sequential
def run_nnmf_multi(
    D: np.ndarray,
    n_synergies: int,
    n_runs: int = 10,
    init: InitStrategy = "rand",
    max_iter: int | None = None,
    tol: float | None = None,
    rng=None,
    window: int = 30,
    stop: StopRule | None = None,
    tol_x: float | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Run NMF ``n_runs`` times and return the solution with minimum error.

    With ``init='rand'`` the first run starts, as in ``nnmf``, from the exact
    factorization W = D, C = I when k equals the number of columns of D, or
    W = I, C = D when k equals the number of rows.

    Parameters
    ----------
    D : np.ndarray, shape (M x N)
    n_synergies : int
    n_runs : int
        Number of independent restarts. Default 10 (``'replicates', 10``).
    init : InitStrategy
        Initialization strategy. Default 'rand'.
    max_iter, tol, window, stop, tol_x
        See ``run_nnmf``.
    rng : int, np.random.Generator, or None
        Master seed; each run gets an independent child generator.
    n_jobs : int
        Runs executed in parallel (joblib). Default 1. The result does not
        depend on it.

    Returns
    -------
    W : np.ndarray, shape (M x k)
    C : np.ndarray, shape (k x N)
    info : dict
        Same as ``run_nnmf`` plus ``n_runs`` and ``best_run`` index.
    """
    D = np.asarray(D, dtype=float)
    plan = nnmf_run_plan(D, n_synergies, n_runs, init, rng)
    kw = dict(init=init, max_iter=max_iter, tol=tol, window=window, stop=stop, tol_x=tol_x)
    if n_jobs == 1:
        results = [nnmf_single_run(D, n_synergies, seed, W0, C0, **kw)
                   for _, seed, W0, C0 in plan]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs)(
            delayed(nnmf_single_run)(D, n_synergies, seed, W0, C0, **kw)
            for _, seed, W0, C0 in plan)
    return nnmf_pick_best(results, n_runs)
