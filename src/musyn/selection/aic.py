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
from musyn.decomposition.nnmf import (
    nnmf_pick_best,
    nnmf_run_plan,
    nnmf_single_run,
    run_nnmf_multi,
)
from musyn.selection.noise import paper_sdn_variance, reference_sdn_variance
from musyn.selection.wavelet_dof import compute_total_dof, total_dofs
from musyn.utils.parallel import single_blas_thread_when_sequential

Likelihood = Literal["reference", "paper", "legacy"]


def effective_sample_fraction(x: np.ndarray) -> np.ndarray:
    """
    N_eff / N of each row of ``x`` from its autocorrelation.

    N_eff = N / (1 + 2 Σ_{τ=1}^{τ0} (1 - τ/N) ρ(τ)), summed up to the first
    zero crossing τ0 of the autocorrelation ρ (Bretherton et al. 1999,
    Eq. 31; Trenberth 1984). Returned clipped to [1/N, 1].
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[1]
    out = np.ones(x.shape[0])
    for i, row in enumerate(x):
        row = row - row.mean()
        f = np.fft.rfft(row, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        zc = np.where(ac <= 0)[0]
        t0 = int(zc[0]) if len(zc) else n
        tau = np.arange(1, t0)
        out[i] = 1.0 / (1.0 + 2.0 * np.sum((1 - tau / n) * ac[1:t0]))
    return np.clip(out, 1.0 / n, 1.0)


def compute_likelihood(
    M: np.ndarray,
    rec: np.ndarray,
    W: np.ndarray | None = None,
    C: np.ndarray | None = None,
    likelihood: Likelihood = "reference",
    sdn_c: float = 0.175,
    events: np.ndarray | None = None,
    neff: bool = False,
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
    neff : bool
        If True, each muscle's residual sum is scaled by N_eff/N of its
        residual (``effective_sample_fraction``): autocorrelated residual
        samples are not independent observations, which is the same argument
        the wavelet DoF applies to the activations. Default False
        (reference code).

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
    terms = (rec - M) ** 2 / sigma2
    if neff:
        terms = terms * effective_sample_fraction(rec - M)[:, None]
    return float(np.sum(terms))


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


def fit_dof_linear(k_values, dof_values, k_range):
    """
    Least-squares line DoF(k) = a + b·k through the computed DoF values,
    evaluated on ``k_range``.

    The total DoF grows about linearly with k (each synergy adds an
    activation of similar bandwidth; Bretherton et al. 1999), and the
    deviations from the line are estimation noise that moves the AIC minimum.
    Replacing DoF(k) with the line pools the estimate across k (as in the
    early NSyn_Criteria code, ``ls_fit``, removed in Feb 2021).
    """
    k_values = np.asarray(k_values, float)
    if len(k_values) < 2:
        raise ValueError("the linear DoF fit needs DoF at >= 2 values of k")
    b, a = np.polyfit(k_values, np.asarray(dof_values, float), 1)
    return a + b * np.asarray(k_range, float)


@single_blas_thread_when_sequential
def nmf_solutions(M_matrix, k_range, seeds, n_runs=10, init="rand", n_jobs=-1):
    """
    Best NMF (W, C) of ``run_nnmf_multi(M_matrix, k, n_runs, init, rng=seed)``
    for each k, with all (k, run) pairs executed in parallel. Same result as
    the sequential loop, whatever ``n_jobs``.
    """
    M_matrix = np.asarray(M_matrix, dtype=float)
    plans = [nnmf_run_plan(M_matrix, k, n_runs, init, int(seed))
             for k, seed in zip(k_range, seeds)]
    tasks = [(i, k, run) for i, k in enumerate(k_range) for run in plans[i]]
    # largest k first: longer runs start early, better load balance
    order = sorted(range(len(tasks)), key=lambda t: -tasks[t][1])
    if n_jobs == 1:
        done = {t: nnmf_single_run(M_matrix, tasks[t][1], tasks[t][2][1], tasks[t][2][2],
                                   tasks[t][2][3], init=init) for t in order}
    else:
        res = Parallel(n_jobs=n_jobs)(
            delayed(nnmf_single_run)(M_matrix, tasks[t][1], tasks[t][2][1], tasks[t][2][2],
                                     tasks[t][2][3], init=init) for t in order)
        done = dict(zip(order, res))
    out = []
    for i, k in enumerate(k_range):
        runs = [done[t] for t in range(len(tasks)) if tasks[t][0] == i]
        W, C, _ = nnmf_pick_best(runs, n_runs)
        out.append((W, C))
    return out


@single_blas_thread_when_sequential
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
    dof_fit: str | None = None,
    dof_k: list[int] | None = None,
    neff: bool = False,
    solutions: list[tuple[np.ndarray, np.ndarray]] | None = None,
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
    dof_fit : {None, 'linear', 'data'}
        None (default): the DoF of each k, as in the reference code.
        'linear': DoF(k) replaced by its least-squares line in k
        (``fit_dof_linear``). 'data': DoF(k) = k·b, with b the mean DoF of
        the rows of ``M_matrix`` (same segmentation): the penalty becomes
        2k(N_M + b) and no DoF of the activations is computed.
    neff : bool
        Scale the likelihood by the effective sample fraction of the
        residuals (see ``compute_likelihood``). Default False.
    dof_k : list of int, optional
        With ``dof_fit='linear'``, the values of k at which the DoF is
        computed (at least 2, all in ``k_range``); the line gives the others.
        Default: every k.
    n_jobs : int
    rng : seed
    compute_dof : bool
        If False, every k skips the likelihood + wavelet-DoF terms (see
        ``compute_aic_for_k``) and ``aic_values`` comes back as None -- only
        the NMF solutions are computed. Use when the caller's selection
        method doesn't consume an AIC curve.

    solutions : list of (W, C), optional
        NMF solutions already computed for ``k_range`` (e.g. by
        ``nmf_solutions``); the NMF step is then skipped.

    Returns
    -------
    aic_values : np.ndarray, shape (len(k_range),), or None
        None when ``compute_dof=False``.
    solutions : list of (W; C) tuples
    """
    n_muscles = M_matrix.shape[0]
    k_range = list(k_range)
    master_rng = np.random.default_rng(rng)
    seeds = master_rng.integers(0, 2 ** 31, size=len(k_range))

    if dof_fit not in (None, "linear", "data"):
        raise ValueError(f"dof_fit must be None, 'linear' or 'data', got {dof_fit!r}")
    if dof_k is not None:
        if dof_fit is None:
            raise ValueError("dof_k needs dof_fit='linear'")
        dof_k = sorted(set(int(k) for k in dof_k))
        if not set(dof_k) <= set(k_range):
            raise ValueError("every value of dof_k must be in k_range")
    need = set(k_range if dof_k is None else dof_k)
    if dof_fit == "data":
        need = set()

    if solutions is None:
        solutions = nmf_solutions(M_matrix, k_range, seeds, n_runs, init, n_jobs)
    elif len(solutions) != len(k_range):
        raise ValueError("solutions must have one (W, C) per k of k_range")
    if not compute_dof:
        return None, solutions

    L = np.array([compute_likelihood(M_matrix, W @ C, W, C, likelihood=likelihood,
                                     sdn_c=sdn_c, events=events, neff=neff)
                  for W, C in solutions])
    dof = np.full(len(k_range), np.nan)
    k_need = [i for i, k in enumerate(k_range) if k in need]
    for i, d in zip(k_need, total_dofs([solutions[i][1] for i in k_need], wavelet=wavelet,
                                       events=events, windows=windows, n_jobs=n_jobs)):
        dof[i] = d
    if dof_fit == "data":
        b = compute_total_dof(M_matrix, wavelet=wavelet, events=events,
                              windows=windows) / n_muscles
        dof = b * np.array(k_range, float)
    elif dof_fit == "linear":
        ks = np.array(k_range)
        mask = np.isin(ks, sorted(need))
        dof = fit_dof_linear(ks[mask], dof[mask], ks)
    aic_values = L + 2.0 * np.array(k_range) * n_muscles + 2.0 * dof
    return aic_values, solutions
