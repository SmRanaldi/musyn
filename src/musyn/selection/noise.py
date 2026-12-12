"""
Signal-dependent noise estimation for AIC computation.

References
----------
Ranaldi et al. (2021), Section II-B:
  σ²_SDN,i,j = (c · S̄_i,j)²  where c ∈ [0.1, 0.25].
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def estimate_measurement_noise(M_matrix: np.ndarray) -> float:
    """
    Estimate additive measurement noise variance σ²_M.

    Uses the Median Absolute Deviation (MAD) of the residuals after
    a rank-1 SVD approximation — robust to outliers and signal content.

    Parameters
    ----------
    M_matrix : np.ndarray, shape (n_muscles x n_samples)
        sEMG envelope matrix.

    Returns
    -------
    sigma2_M : float
        Estimated measurement noise variance.

    Notes
    -----
    Paper notation: σ²_M (Ranaldi et al. 2021, Section II-B).
    """
    # Rank-1 approximation
    U, s, Vt = np.linalg.svd(M_matrix, full_matrices=False)
    rank1 = s[0] * np.outer(U[:, 0], Vt[0, :])
    residuals = M_matrix - rank1
    # MAD estimator: σ ≈ MAD / 0.6745 (consistent with Gaussian noise)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    sigma = mad / 0.6745
    return float(sigma ** 2)


def estimate_sdn_noise(
    M_matrix: np.ndarray,
    c: float = 0.175,
    smoothing_samples: int = 50,
) -> np.ndarray:
    """
    Estimate signal-dependent noise (SDN) variance.

    σ²_SDN,i,j = (c · S̄_i,j)²

    where S̄_i,j is the local mean envelope computed with a rectangular
    window, using fast convolution.

    Parameters
    ----------
    M_matrix : np.ndarray, shape (M x N)
        sEMG envelope matrix.
    c : float
        SDN coefficient. Paper: random ∈ [0.1, 0.25]; default midpoint 0.175.
    smoothing_samples : int
        Window length for local mean computation (samples). Default 50.

    Returns
    -------
    sigma2_sdn : np.ndarray, shape (M x N)
        SDN variance at each (muscle, time) point.

    Notes
    -----
    Paper notation: σ²_SDN,i,j = (c · S̄_i,j)² (Eq. 6, Ranaldi et al. 2021).
    """
    win = np.ones(smoothing_samples) / smoothing_samples
    S_bar = np.apply_along_axis(
        lambda row: fftconvolve(row, win, mode="same"), axis=1, arr=M_matrix
    )
    return (c * S_bar) ** 2


def total_noise_variance(
    M_matrix: np.ndarray,
    sigma2_M: float,
    c: float = 0.175,
    smoothing_samples: int = 50,
) -> np.ndarray:
    """
    Compute total noise variance: σ²_total = σ²_M + σ²_SDN.

    Parameters
    ----------
    M_matrix : np.ndarray, shape (M x N)
    sigma2_M : float
        Measurement noise variance.
    c : float
        SDN coefficient.
    smoothing_samples : int

    Returns
    -------
    sigma2 : np.ndarray, shape (M x N)
        Total noise variance.

    Notes
    -----
    Paper: σ²_i,j = σ²_M + σ²_SDN,i,j (Ranaldi et al. 2021, Section II-B).
    """
    sdn = estimate_sdn_noise(M_matrix, c=c, smoothing_samples=smoothing_samples)
    return sigma2_M + sdn


def reference_sdn_variance(W: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Signal-dependent noise variance as computed by the reference MATLAB
    implementation used for the published results (``noiseHVar.m``,
    SmRanaldi/NSyn_Criteria, v2.0 Feb 2021).

    Each synergy is rescaled so that ``||W[:, i]|| = 1`` (activation absorbs
    the norm). The noise amplitude of synergy i is the standard deviation of
    its rank-1 contribution ``W[:, i] C[i, :]``; it is projected on the muscles
    through W and squared:

        σ²_SDN,j = ( Σ_i W_ji · std(W_i C_i) )²      (constant in time)

    Returns
    -------
    sigma2_sdn : np.ndarray, shape (n_muscles, 1)
        Per-muscle SDN variance; broadcasts against (n_muscles, n_samples).
    """
    W = np.asarray(W, dtype=float)
    C = np.asarray(C, dtype=float)
    norms = np.linalg.norm(W, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    Wn = W / norms
    Cn = C * norms[:, None]
    nH = np.array([np.std(np.outer(Wn[:, i], Cn[i])) for i in range(W.shape[1])])
    return ((Wn @ nH) ** 2)[:, None]


def peak_period_samples(
    M_matrix: np.ndarray,
    events: np.ndarray | None = None,
) -> int:
    """
    Smoothing time constant 1/f_peak, in samples (Ranaldi et al. 2021, II-B).

    f_peak is the frequency of the largest non-DC periodogram bin of each
    envelope, computed per event (cycle) and per muscle; the median across
    all of them is used.
    """
    from scipy.signal import periodogram

    M_matrix = np.asarray(M_matrix, dtype=float)
    n = M_matrix.shape[1]
    if events is None or len(events) < 2:
        bounds = [(0, n)]
    else:
        ev = np.asarray(events, dtype=int)
        bounds = [(ev[i], ev[i + 1]) for i in range(len(ev) - 1) if ev[i + 1] - ev[i] >= 8]
    peaks = []
    for lo, hi in bounds:
        for row in M_matrix[:, lo:hi]:
            f, p = periodogram(row - row.mean())   # f in cycles/sample
            if len(p) > 1 and np.any(p[1:] > 0):
                peaks.append(f[1 + int(np.argmax(p[1:]))])
    if not peaks:
        return 1
    return max(1, int(round(1.0 / float(np.median(peaks)))))


def paper_sdn_variance(
    M_matrix: np.ndarray,
    c: float = 0.175,
    events: np.ndarray | None = None,
) -> np.ndarray:
    """
    σ²_SDN,i,j = (c · S̄_i,j)² with S̄ smoothed over 1/f_peak samples
    (Ranaldi et al. 2021, Eq. 7 and Section II-B, as written in the paper).
    """
    win = peak_period_samples(M_matrix, events)
    return estimate_sdn_noise(M_matrix, c=c, smoothing_samples=win)
