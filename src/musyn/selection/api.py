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
    estimate_period,
    n_windows_for_coverage,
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
    segmentation: str = "events",
    n_windows: int | None = None,
    coverage: float | None = None,
    period: int | None = None,
    window_placement: str = "independent",
    snap_to_minima: bool = False,
    dof_fit: str | None = None,
    dof_k: list[int] | None = None,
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
        **Strongly recommended**: without events the wavelet DoF is computed
        on the full signal rather than per-cycle, which underestimates the
        penalty term and may suppress the ascending phase of the AIC curve.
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
    segmentation : {'events', 'random'}
        How the activations are cut for the wavelet DoF. 'events' (default)
        uses ``events`` as in the reference code. 'random' needs no events:
        the DoF is estimated on random windows of about one fundamental
        period and rescaled to the signal length (see
        ``musyn.selection.segmentation``). The same windows are used for
        every k.
    n_windows : int, optional
        'random' only: number of windows K. Default: as many as the periods
        in the signal (``coverage=1``).
    coverage : float, optional
        'random' only: alternative to ``n_windows``, K = round(coverage · N / T0).
    period : int, optional
        'random' only: window length T0 in samples. Default: estimated from
        the autocorrelation of ``M_matrix`` (``estimate_period``).
    window_placement : {'independent', 'stratified'}
        'random' only: independent uniform starts (default) or evenly spaced
        starts with one random offset (systematic sampling; lower variance).
    snap_to_minima : bool
        'random' only: start and end each window at local minima of the
        summed envelope. Default False.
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

    windows = None
    if segmentation == "random":
        if period is None:
            period = estimate_period(M_matrix)
        if n_windows is None:
            n_windows = n_windows_for_coverage(M_matrix.shape[1], period,
                                               1.0 if coverage is None else coverage)
        win_seed = np.random.default_rng(seed).integers(0, 2**31)
        windows = random_windows(M_matrix.shape[1], period, n_windows, rng=int(win_seed),
                                 placement=window_placement, snap_to_minima=snap_to_minima,
                                 profile=M_matrix.sum(axis=0))
    elif segmentation != "events":
        raise ValueError(f"segmentation must be 'events' or 'random', got {segmentation!r}")

    aic_values, solutions = aic_curve(
        M_matrix, k_range,
        wavelet=wavelet, n_runs=n_runs, init=init,
        events=events, n_jobs=n_jobs, rng=seed,
        compute_dof=method in _NEEDS_AIC_CURVE,
        likelihood=likelihood, sdn_c=sdn_c, windows=windows,
        dof_fit=dof_fit, dof_k=dof_k,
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
        }
    return k_opt
