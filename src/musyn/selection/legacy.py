"""
Legacy synergy-number criterion: the AIC of Ranaldi et al. (2021) exactly as
published and as in ``musyn`` before the event-free extensions.

The wavelet DoF of every activation is computed per cycle on the ``events``
you give (or on the whole signal when there are none), separately for each
k, with no DoF fit across k, no random windows and no bagging. The result is
the one of ``select_synergy_number`` up to version 0.1 (tag
``ref/pre-optimization`` is later; ``main`` at 66bade4 had this behaviour).
"""
from __future__ import annotations

import numpy as np

from musyn.decomposition.init_strategies import InitStrategy
from musyn.selection.criteria import SelectionMethod


def select_synergy_number_legacy(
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
    **method_kwargs,
) -> int | dict:
    """
    Number of synergies with the 2021 AIC criterion (legacy, event-based).

    Same parameters and result as the original ``select_synergy_number``
    (Ranaldi et al. 2021): AIC(k) = L(k) + 2·k·N_M + 2·Σ DoF_i(k), with the
    wavelet DoF of each activation summed over the cycles delimited by
    ``events``. Without ``events`` the whole signal is one segment, which
    underestimates the DoF (pass the cycle boundaries whenever you have them).

    Equivalent to ``select_synergy_number(..., segmentation='events',
    dof_fit=None, n_bags=1)``. Use it to reproduce published or older results;
    for new analyses without events see ``select_synergy_number``.

    Parameters
    ----------
    M_matrix : array, shape (n_muscles, n_samples)
        Non-negative envelope matrix.
    k_range : iterable of int, optional
        Synergy numbers to test. Default ``1 .. n_muscles``.
    method : str
        Selection rule, see ``musyn.selection.criteria``. Default 'min'.
    n_runs, wavelet, init, n_jobs, seed, likelihood, sdn_c, **method_kwargs
        As in ``select_synergy_number``.
    events : 1D array-like of int, optional
        Cycle boundaries (sample indices).
    return_full : bool
        Return the dict (``k_opt``, ``aic_values``, ``k_range``,
        ``solutions``, ``method``, ``segmentation``) instead of k.

    Returns
    -------
    int or dict
    """
    from musyn.selection.api import select_synergy_number

    return select_synergy_number(
        M_matrix, k_range=k_range, method=method, n_runs=n_runs, wavelet=wavelet,
        init=init, events=events, n_jobs=n_jobs, return_full=return_full, seed=seed,
        likelihood=likelihood, sdn_c=sdn_c, segmentation="events", dof_fit=None,
        dof_k=None, n_bags=1, early_stop=None, **method_kwargs,
    )
