"""
AIC computation for muscle synergy model order selection.

AIC (Ranaldi et al. 2021, Eq. 5, with the classical -2 log L scaling):

    AIC(k) = Σ_ij (M_ij - M̂_ij)² / σ²_ij + 2·k·N_M + 2·Σ_i Σ_events DoF

The noise variance σ²_ij in the likelihood is selected with ``likelihood``:

- ``'reference'`` (default): the MATLAB code that produced the published
  results (``synergiesAICWavelet.m`` + ``noiseHVar.m``, NSyn_Criteria v2.0):
  σ²_ij = var(M) + σ²_SDN,i with σ²_SDN,i = (Σ_s W_is · std(W_s C_s))².
- ``'paper'``: the formula as printed in the paper (Eqs. 4, 7, 8):
  σ²_ij = var(M) + (c · S̄_ij)², S̄ = envelope smoothed over 1/f_peak.
- ``'legacy'``: musyn <= 0.1.x (port of pysyn.py): var(M) + std(rec_i).
  Its two terms have different units, so the selected k depends on the
  amplitude scale of the envelopes. Kept only to reproduce old results.

In all variants var(M) (variance of all envelope samples) stands for the
measurement-noise term σ²_M, as in the reference code. 'reference' and
'paper' are invariant to rescaling M.

References
----------
Ranaldi et al. (2021) "An Objective, Information-Based Approach for Selecting
the Number of Muscle Synergies via NNMF."
IEEE Trans Neural Syst Rehabil Eng.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from joblib import Parallel, delayed

from musyn.decomposition.init_strategies import InitStrategy
from musyn.decomposition.nnmf import run_nnmf_multi
from musyn.selection.noise import paper_sdn_variance, reference_sdn_variance
from musyn.selection.wavelet_dof import compute_total_dof

Likelihood = Literal["reference", "paper", "legacy"]


def compute_likelihood(
    M: np.ndarray,
    rec: np.ndarray,
    W: np.ndarray | None = None,
    C: np.ndarray | None = None,
    likelihood: Likelihood = "reference",
    sdn_c: float = 0.175,
    events: np.ndarray | None = None,
) -> float:
    """
    Noise-normalised squared reconstruction error, -2·log L up to a constant.

    Parameters
    ----------
    M : np.ndarray, shape (n_muscles x n_samples)
        Observed envelope matrix.
    rec : np.ndarray, shape (n_muscles x n_samples)
        NMF reconstruction W @ C.
    W, C : np.ndarray, optional
        NMF factors; required for ``likelihood='reference'``.
    likelihood : {'reference', 'paper', 'legacy'}
        Noise model, see the module docstring.
    sdn_c : float
        Constant-CV coefficient c for ``'paper'`` (paper: 0.1-0.25).
    events : 1D array-like of int, optional
        Cycle boundaries, used by ``'paper'`` to estimate f_peak.

    Returns
    -------
    L : float
    """
    M = np.asarray(M, dtype=float)
    rec = np.asarray(rec, dtype=float)
    sigma2_m = float(np.var(M))
    if likelihood == "legacy":
        total = 0.0
        for i in range(M.shape[0]):
            channel_noise = sigma2_m + float(np.std(rec[i]))
            total += float(np.sum((rec[i] - M[i]) ** 2) / channel_noise)
        return total
    if likelihood == "reference":
        if W is None or C is None:
            raise ValueError("likelihood='reference' needs the NMF factors W and C")
        sigma2 = sigma2_m + reference_sdn_variance(W, C)
    elif likelihood == "paper":
        sigma2 = sigma2_m + paper_sdn_variance(M, c=sdn_c, events=events)
    else:
        raise ValueError(f"unknown likelihood {likelihood!r}")
    sigma2 = np.maximum(sigma2, np.finfo(float).tiny)
    return float(np.sum((rec - M) ** 2 / sigma2))


def compute_aic_for_k(
    M_matrix: np.ndarray,
    k: int,
    n_muscles: int,
    wavelet: str = "db5",
    n_runs: int = 10,
    init: InitStrategy = "rand",
    events: np.ndarray | None = None,
    rng=None,
    compute_dof: bool = True,
    likelihood: Likelihood = "reference",
    sdn_c: float = 0.175,
    windows: list[tuple[int, int]] | None = None,
) -> tuple[float | None, np.ndarray, np.ndarray]:
    """
    Compute AIC for a single synergy count k.

    AIC(k) = L + 2·k·N_M + 2·Σ_i DoF_i

    Parameters
    ----------
    M_matrix : np.ndarray, shape (n_muscles x n_samples)
    k : int
    n_muscles : int
    wavelet : str
    n_runs : int
        NMF restarts (best solution used).
    init : InitStrategy
    events : 1D array-like of int, optional
        Segment-boundary indices for per-cycle DoF estimation.
    windows : list of (start, stop), optional
        Event-free DoF estimation on random windows (see
        ``musyn.selection.segmentation``). Overrides ``events`` for the DoF.
    rng : seed
    likelihood : {'reference', 'paper', 'legacy'}
        Noise model of the likelihood term (see module docstring).
    sdn_c : float
        Constant-CV coefficient for ``likelihood='paper'``.
    compute_dof : bool
        If False, skip the likelihood and wavelet-DoF terms (the AIC-specific,
        expensive part -- see ``compute_total_dof``) and return ``aic_k=None``.
        Set False by ``select_synergy_number`` when ``method`` doesn't need an
        AIC curve at all (e.g. 'vaf'), since the NMF fit (W, C) is still needed
        by every method but the DoF term only by AIC-curve-based ones.

    Returns
    -------
    aic_k : float or None
        None when ``compute_dof=False``.
    W : np.ndarray, shape (n_muscles x k)
    C : np.ndarray, shape (k x n_samples)
    """
    W, C, _ = run_nnmf_multi(M_matrix, k, n_runs=n_runs, init=init, rng=rng)
    if not compute_dof:
        return None, W, C
    rec = W @ C
    L = compute_likelihood(M_matrix, rec, W, C, likelihood=likelihood,
                           sdn_c=sdn_c, events=events)
    total_dof = compute_total_dof(C, wavelet=wavelet, events=events, windows=windows)
    return L + 2.0 * k * n_muscles + 2.0 * total_dof, W, C


def aic_curve(
    M_matrix: np.ndarray,
    k_range: list[int],
    wavelet: str = "db5",
    n_runs: int = 10,
    init: InitStrategy = "rand",
    events: np.ndarray | None = None,
    n_jobs: int = -1,
    rng=None,
    compute_dof: bool = True,
    likelihood: Likelihood = "reference",
    sdn_c: float = 0.175,
    windows: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray | None, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Compute AIC for each k in k_range (parallelised).

    Parameters
    ----------
    M_matrix : np.ndarray, shape (n_muscles x n_samples)
    k_range : list[int]
    wavelet : str
    n_runs : int
    init : InitStrategy
    events : 1D array-like of int, optional
    windows : list of (start, stop), optional
        Same windows for every k (see ``compute_aic_for_k``).
    n_jobs : int
    rng : seed
    compute_dof : bool
        If False, every k skips the likelihood + wavelet-DoF terms (see
        ``compute_aic_for_k``) and ``aic_values`` comes back as None -- only
        the NMF solutions are computed. Use when the caller's selection
        method doesn't consume an AIC curve.

    Returns
    -------
    aic_values : np.ndarray, shape (len(k_range),), or None
        None when ``compute_dof=False``.
    solutions : list of (W; C) tuples
    """
    n_muscles = M_matrix.shape[0]
    master_rng = np.random.default_rng(rng)
    seeds = master_rng.integers(0, 2 ** 31, size=len(k_range))

    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_aic_for_k)(
            M_matrix, k, n_muscles,
            wavelet=wavelet, n_runs=n_runs, init=init,
            events=events, rng=int(seed), compute_dof=compute_dof,
            likelihood=likelihood, sdn_c=sdn_c, windows=windows,
        )
        for k, seed in zip(k_range, seeds)
    )

    aic_values = np.array([r[0] for r in results]) if compute_dof else None
    solutions = [(r[1], r[2]) for r in results]
    return aic_values, solutions
