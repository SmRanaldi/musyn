"""
High-level API for AIC-based synergy number selection.

References
----------
Ranaldi et al. (2021) "An Objective, Information-Based Approach for Selecting
the Number of Muscle Synergies via NNMF."
IEEE Trans Neural Syst Rehabil Eng.
"""
from __future__ import annotations

import numpy as np

from musyn.decomposition.init_strategies import InitStrategy
from musyn.selection.aic import aic_curve
from musyn.selection.criteria import SelectionMethod, select_synergy_count
from musyn.selection.segmentation import (
    multiscale_windows,
    n_windows_for_coverage,
    periodicity,
    random_windows,
)
from musyn.utils.validation import check_emg_matrix

# Methods that select from an AIC curve (and therefore need the expensive,
# wavelet-based DoF term computed by aic_curve/compute_total_dof). The other
# methods ('vaf', 'r2', 'plateau', 'surrogate') only consume the NMF
# solutions (W, C) -- see criteria.select_synergy_count's _needs_solutions.
_NEEDS_AIC_CURVE: frozenset[str] = frozenset({"min", "der", "firstpeak", "lastpeak"})


def select_synergy_number(
    M_matrix: np.ndarray | list,
    k_range: range | list[int] | None = None,
    method: SelectionMethod = "min",
    n_runs: int = 10,
    wavelet: str = "db5",
    init: InitStrategy = "rand",
    events: np.ndarray | list | None = None,
    n_jobs: int = -1,
    return_full: bool = False,
    seed=None,
    likelihood: str = "reference",
    sdn_c: float = 0.175,
    segmentation: str = "auto",
    n_windows: int | None = None,
    coverage: float | None = None,
    period: int | None = None,
    window_placement: str | None = None,
    snap_to_minima: bool | None = None,
    dof_fit: str | None = None,
    dof_k: list[int] | None = None,
    window_jitter: float = 0.2,
    pow2_length: bool = False,
    neff: bool = False,
    n_bags: int = 5,
    **method_kwargs,
) -> int | dict:
    """
    Select the optimal number of muscle synergies via modified AIC.

    Implements the information-based criterion of Ranaldi et al. (2021).
    The AIC formula is:

      AIC(k) = L(k) + 2·k·N_M + 2·Σ_i DoF_i(k)

    where L is the squared reconstruction error normalised by the
    measurement-noise variance var(M) plus the signal-dependent-noise
    variance (see ``likelihood``), and DoF_i is the
    wavelet-based effective degrees of freedom for the i-th synergy activation.

    Parameters
    ----------
    M_matrix : array-like, shape (n_muscles x n_samples)
        Non-negative sEMG envelope matrix. Obtain from ``extract_envelope``.
    k_range : range, list[int], or None
        Synergy counts to evaluate. Default: ``range(1, n_muscles + 1)``.
    method : SelectionMethod
        Criterion for selecting from the AIC curve:
        - ``'min'``: global minimum (default, paper recommendation).
        - ``'der'``: first stationary point of the normalised derivative.
        - ``'firstpeak'``: first local minimum.
        - ``'lastpeak'``: last local minimum.
        - ``'vaf'``: first k where VAF >= 0.97.
        - ``'r2'``: first k where R² >= 0.95.
        - ``'plateau'``: first k where DVAF <= 5%.
        - ``'surrogate'``: surrogate-data baseline comparison.
    n_runs : int
        NMF restarts per k. Default 10, as ``synergiesAICWavelet.m``.
    wavelet : str
        Wavelet for DoF estimation. Default 'db5' (Daubechies-5).
    init : InitStrategy
        NMF initialization. Default 'rand' (MATLAB ``nnmf`` as in
        ``synergiesAICWavelet.m``; see ``run_nnmf``).
    events : 1D array-like of int, optional
        Segment-boundary sample indices (0-based) marking the start/end of
        each movement cycle or repetition, e.g. ``[0, 1200, 2400, 3600]``
        for three cycles of 1200 samples each.
        Without events, ``segmentation='auto'`` (default) chooses random
        windows of one period, or of random length when the signal has no
        period; ``segmentation='events'`` with no events computes the DoF on
        the full signal, which underestimates the penalty term.
        Unused (and never even computed) for 'vaf', 'r2', 'plateau', and
        'surrogate', which don't build an AIC curve at all -- see ``method``.
    n_jobs : int
        Parallel jobs for AIC k-sweep. Default -1 (all CPUs).
    return_full : bool
        If True, return a dict with the full AIC curve and solutions. Note:
        for 'vaf', 'r2', 'plateau', and 'surrogate' the AIC curve itself is
        never computed (see below), so ``aic_values`` comes back as None.
    seed : int or None
        Random seed.
    likelihood : {'reference', 'paper', 'legacy'}
        Noise model in the AIC likelihood. 'reference' (default) reproduces
        the MATLAB code behind the 2021 paper; 'paper' uses Eqs. 7-8 as
        printed (c·S̄ smoothed over 1/f_peak); 'legacy' is the musyn <= 0.1
        formula, whose result depends on the envelope amplitude scale.
    sdn_c : float
        Constant-CV coefficient c for ``likelihood='paper'``. Default 0.175.
    segmentation : {'auto', 'events', 'random', 'multiscale'}
        How the activations are cut for the wavelet DoF.
        'auto' (default) decides from the data:
          - ``events`` given: 'events', as in the reference code;
          - no events, and the envelopes have a clear fundamental period
            (``periodicity``): 'random' with that period, stratified windows
            snapped to minima and ``dof_fit='linear'``;
          - no events and no clear period: 'multiscale' with
            ``dof_fit='data'``.
        Options left at their default follow that choice; options you set
        are kept. The choice is in the result (``return_full=True``) as
        ``segmentation`` and ``periodicity``.
        'events' uses ``events`` (the whole signal as one segment if None).
        'random' estimates the DoF on random windows of about one
        fundamental period, rescaled to the signal length (see
        ``musyn.selection.segmentation``). 'multiscale' uses random windows
        of random length (``multiscale_windows``), for signals with no
        period. With random windows the same windows are used for every k,
        and ``n_bags`` draws give the statistics of the choice.
    n_windows : int, optional
        'random' only: number of windows K. Default: as many as the periods
        in the signal (``coverage=1``).
    coverage : float, optional
        'random' only: alternative to ``n_windows``, K = round(coverage · N / T0).
    period : int, optional
        'random' only: window length T0 in samples. Default: estimated from
        the autocorrelation of ``M_matrix`` (``estimate_period``).
    window_placement : {'independent', 'stratified'}, optional
        'random' only: independent uniform starts or evenly spaced starts
        with one random offset (systematic sampling; lower variance).
        Default 'independent', 'stratified' when chosen by 'auto'.
    snap_to_minima : bool, optional
        'random' only: start and end each window at local minima of the
        summed envelope. Default False, True when chosen by 'auto'.
    dof_fit : {None, 'linear'}
        None (default, reference code): the DoF of each k. 'linear': DoF(k)
        replaced by its least-squares line in k, which removes the per-k
        estimation noise that moves the AIC minimum (see
        ``musyn.selection.aic.fit_dof_linear``). Works with either
        segmentation.
    dof_k : list of int, optional
        With ``dof_fit='linear'``: the values of k at which the DoF is
        computed (at least 2, in ``k_range``), e.g. ``k_range[::2]``. The
        DoF is the expensive term, so this cuts the time of the curve.
        ``dof_fit='data'`` instead takes the slope from the DoF of the rows
        of ``M_matrix`` and computes no DoF of the activations.
    window_jitter : float
        'random' only: relative jitter of the window length. Default 0.2;
        0 gives windows of exactly one period.
    pow2_length : bool
        'random' only: windows of the power of 2 nearest to the period.
    neff : bool
        Scale the likelihood by the effective sample fraction of the
        residuals (autocorrelation), see ``compute_likelihood``.
    n_bags : int
        'random' only: repeat the window draw ``n_bags`` times on the same
        NMF solutions. The result (``return_full=True``) then also has
        ``k_counts`` (how often each k is chosen) and ``akaike_weights``
        (exp(-ΔAIC/2), normalised, on the mean AIC curve); ``k_opt`` is the
        most frequent k. Default 5; 1 gives a single draw. Ignored with
        segmentation='events'.
    **method_kwargs
        Extra keyword arguments forwarded to the selection criterion
        (e.g., ``vaf_threshold=0.95`` for 'vaf' method).

    Returns
    -------
    k_opt : int
        Optimal number of synergies.
    result : dict, optional
        Only if ``return_full=True``. Keys:
        ``k_opt``, ``aic_values``, ``k_range``, ``solutions``, ``method``;
        with ``segmentation='random'`` also ``period`` and ``windows``.

    References
    ----------
    Ranaldi S, De Marchis C, Severini G, Conforto S (2021)
    "An Objective, Information-Based Approach for Selecting the Number
    of Muscle Synergies to be Extracted via Non-Negative Matrix
    Factorization."
    IEEE Trans Neural Syst Rehabil Eng.

    Examples
    --------
    >>> import numpy as np
    >>> import musyn
    >>> rng = np.random.default_rng(42)
    >>> D = np.abs(rng.normal(size=(8, 2000)))
    >>> k = musyn.select_synergy_number(D, k_range=range(1, 6))
    >>> isinstance(k, int)
    True
    """
    M_matrix = check_emg_matrix(M_matrix)
    n_muscles = M_matrix.shape[0]

    if k_range is None:
        k_range = list(range(1, n_muscles + 1))
    else:
        k_range = list(k_range)

    per = None
    if segmentation == "auto":
        if events is not None or method not in _NEEDS_AIC_CURVE:
            segmentation = "events"
        else:
            per = periodicity(M_matrix)
            if period is not None or per["periodic"]:
                segmentation = "random"
                window_placement = window_placement or "stratified"
                snap_to_minima = True if snap_to_minima is None else snap_to_minima
                dof_fit = dof_fit or "linear"
            else:
                segmentation = "multiscale"
                dof_fit = dof_fit or "data"
    window_placement = window_placement or "independent"
    snap_to_minima = bool(snap_to_minima)
    info = {"segmentation": segmentation, **({"periodicity": per} if per is not None else {})}

    windows = None
    if segmentation in ("random", "multiscale"):
        win_seeds = np.random.default_rng(seed).integers(0, 2**31, size=max(1, int(n_bags)))
        if segmentation == "random":
            if period is None:
                period = per["period"] if per is not None else periodicity(M_matrix)["period"]
            if n_windows is None:
                n_windows = n_windows_for_coverage(M_matrix.shape[1], period,
                                                   1.0 if coverage is None else coverage)
            bags = [random_windows(M_matrix.shape[1], period, n_windows, rng=int(ws),
                                   placement=window_placement, snap_to_minima=snap_to_minima,
                                   profile=M_matrix.sum(axis=0), jitter=window_jitter,
                                   pow2=pow2_length) for ws in win_seeds]
        else:
            bags = [multiscale_windows(M_matrix.shape[1], rng=int(ws),
                                       coverage=1.0 if coverage is None else coverage)
                    for ws in win_seeds]
        windows = bags[0]
        if n_bags > 1 and method in _NEEDS_AIC_CURVE:
            out = _bagged_selection(M_matrix, k_range, bags, method, n_runs, wavelet, init,
                                    n_jobs, seed, likelihood, sdn_c, dof_fit, dof_k, neff,
                                    period, return_full, method_kwargs)
            return {**out, **info} if return_full else out
    elif segmentation != "events":
        raise ValueError("segmentation must be 'auto', 'events', 'random' or 'multiscale', "
                         f"got {segmentation!r}")

    aic_values, solutions = aic_curve(
        M_matrix, k_range,
        wavelet=wavelet, n_runs=n_runs, init=init,
        events=events, n_jobs=n_jobs, rng=seed,
        compute_dof=method in _NEEDS_AIC_CURVE,
        likelihood=likelihood, sdn_c=sdn_c, windows=windows,
        dof_fit=dof_fit, dof_k=dof_k, neff=neff,
    )

    k_opt = select_synergy_count(
        aic_values, k_range, method,
        M_matrix=M_matrix,
        solutions=solutions,
        **method_kwargs,
    )

    if return_full:
        return {
            "k_opt": k_opt,
            "aic_values": aic_values,
            "k_range": k_range,
            "solutions": solutions,
            "method": method,
            **({"period": period, "windows": windows} if windows is not None else {}),
            **info,
        }
    return k_opt


def _bagged_selection(M_matrix, k_range, bags, method, n_runs, wavelet, init, n_jobs,
                      seed, likelihood, sdn_c, dof_fit, dof_k, neff, period,
                      return_full, method_kwargs):
    """One NMF per k, then the AIC curve and the chosen k for every window draw."""
    from musyn.selection.aic import compute_likelihood, fit_dof_linear
    from musyn.selection.wavelet_dof import row_dofs_batch

    _, solutions = aic_curve(M_matrix, k_range, wavelet=wavelet, n_runs=n_runs, init=init,
                             n_jobs=n_jobs, rng=seed, compute_dof=False)
    n_muscles = M_matrix.shape[0]
    ks = np.array(k_range)
    L = np.array([compute_likelihood(M_matrix, W @ C, W, C, likelihood=likelihood,
                                     sdn_c=sdn_c, neff=neff) for W, C in solutions])
    need = ks if dof_k is None else np.array(sorted(dof_k))
    # DoF of every window draw, all draws and rows computed together (in parallel)
    if dof_fit == "data":
        jobs = [(M_matrix, None, win) for win in bags]
    else:
        need_C = [C for k, (_, C) in zip(ks, solutions) if k in need]
        jobs = [(np.concatenate(need_C), None, win) for win in bags]
    rows = row_dofs_batch(jobs, wavelet=wavelet, n_jobs=n_jobs)
    curves, picks = [], []
    for r in rows:
        if dof_fit == "data":
            dof = ks * sum(float(v) for v in r) / n_muscles
        else:
            totals = iter(np.split(r, np.cumsum([C.shape[0] for C in need_C])[:-1]))
            d = np.array([sum(float(v) for v in next(totals)) if k in need else np.nan
                          for k in ks])
            dof = fit_dof_linear(ks[np.isin(ks, need)], d[np.isin(ks, need)], ks) \
                if dof_fit == "linear" else d
        aic = L + 2.0 * ks * n_muscles + 2.0 * dof
        curves.append(aic)
        picks.append(select_synergy_count(aic, k_range, method, M_matrix=M_matrix,
                                          solutions=solutions, **method_kwargs))
    values, counts = np.unique(picks, return_counts=True)
    k_opt = int(values[np.argmax(counts)])
    if not return_full:
        return k_opt
    mean_aic = np.mean(curves, axis=0)
    w = np.exp(-(mean_aic - mean_aic.min()) / 2)
    return {"k_opt": k_opt, "aic_values": mean_aic, "k_range": k_range,
            "solutions": solutions, "method": method, "period": period,
            "windows": bags, "k_counts": dict(zip(values.tolist(), counts.tolist())),
            "akaike_weights": w / w.sum(), "aic_bags": np.array(curves)}
