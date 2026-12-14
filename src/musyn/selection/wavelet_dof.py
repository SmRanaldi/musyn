"""
Daubechies-5 wavelet-based degrees-of-freedom (DoF) estimation.

Python port of ``DoFWaveletEvents.m`` (SmRanaldi/NSyn_Criteria, v2.0, Feb 2021),
the code that produced the results of Ranaldi et al. (2021). On the same
activations it returns the same DoF as the MATLAB function.

The algorithm operates on **event-segmented** signals: the activation row is
split into cycles (gait cycles, movement repetitions) by providing
event-boundary indices, and DoF is computed independently for each cycle then
**summed**. Without segmentation the DoF scale is wrong and the AIC curve
loses its ascending phase.

Key algorithm per segment (MATLAB indices are 1-based):
  1. Iterative single-level DWT, n levels (n = floor(log2(N))).
  2. Resample each level's CA and CD back to segment length (polyphase FIR,
     as MATLAB ``resample``); remove the mean; compute the periodogram.
  3. Correlate the detail periodogram of level i (first L = round(L_pS/2^(i-1))
     bins) with the signal periodogram → cpCD vector.
  4. Decorrelation level h: first index where diff(cpCD) exceeds
     ``-0.05 * max(|diff(cpCD)|)`` (NaN values ignored, as MATLAB ``max``);
     h = n - 1 if none, and h is clamped to n - 1.
  5. DoF_cycle = len(CA{h+1}) * (1 + min(1, P_D{h+1} / P_A{h+1})).
  6. Total DoF for the row = sum over all cycles.

References
----------
Ranaldi et al. (2021) "An Objective, Information-Based Approach for Selecting
the Number of Muscle Synergies via NNMF."
IEEE Trans Neural Syst Rehabil Eng.
"""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import periodogram as scipy_periodogram
from scipy.signal import resample_poly

try:
    import pywt
    _PWT_AVAILABLE = True
except ImportError:
    _PWT_AVAILABLE = False
    pywt = None


def _check_pywt() -> None:
    if not _PWT_AVAILABLE:
        raise ImportError(
            "PyWavelets (pywt) is required for AIC-based synergy selection. "
            "Install it with: pip install musyn[wavelet]"
        )


def _resample_to(x: np.ndarray, n: int) -> np.ndarray:
    """MATLAB ``resample(x, n, len(x))``: polyphase FIR with a Kaiser (beta 5) window."""
    g = gcd(n, len(x))
    return resample_poly(x, n // g, len(x) // g, window=("kaiser", 5.0))


def _compute_dof_segment(segment: np.ndarray, wavelet: str) -> float:
    """
    DoF for a single signal segment (mean removed here).

    Matches the inner loop body of ``DoFWaveletEvents.m``. Returns max(1, DoF)
    so degenerate segments contribute at least 1.
    """
    signal = np.asarray(segment, dtype=float)
    signal = signal - np.mean(signal)
    N = len(signal)
    n = int(np.floor(np.log2(N)))
    if n < 2:
        return 1.0

    lca, pca, pcd = [], [], []
    ca = signal
    for _ in range(n):
        ca, cd = pywt.dwt(ca, wavelet)
        lca.append(len(ca))
        rca = _resample_to(ca, N)
        rca -= np.mean(rca)
        rcd = _resample_to(cd, N)
        rcd -= np.mean(rcd)
        pca.append(scipy_periodogram(rca, nfft=N, detrend=False)[1])
        pcd.append(scipy_periodogram(rcd, nfft=N, detrend=False)[1])

    ps = scipy_periodogram(signal, nfft=N, detrend=False)[1]
    L_ps = len(ps)

    # Correlation between each detail spectrum and the signal spectrum,
    # on L2-normalized slices (NaN when a slice is constant, as MATLAB corr).
    cpCD = np.empty(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(n):
            L = max(1, min(int(np.round(L_ps / (2 ** i))), L_ps))
            a = pcd[i][:L]
            b = ps[:L]
            if L < 2 or np.std(a) == 0 or np.std(b) == 0:
                cpCD[i] = np.nan
            else:
                cpCD[i] = float(np.corrcoef(a / np.linalg.norm(a), b / np.linalg.norm(b))[0, 1])

    # Decorrelation index (0-based here; MATLAB idx = this + 1).
    d = np.diff(cpCD)
    finite = np.isfinite(d)
    idx = n - 2  # fallback: CA of the last level
    if finite.any():
        threshold = -0.05 * float(np.max(np.abs(d[finite])))
        hits = np.where(finite & (d > threshold))[0]
        if len(hits):
            idx = min(int(hits[0]), n - 2)

    # DoF = len(CA{h+1}) * (1 + min(1, P_detail / P_approx))
    p_d = float(np.sum(pcd[idx + 1]))
    p_a = float(np.sum(pca[idx + 1]))
    ratio = min(1.0, p_d / p_a) if p_a > 0.0 else 1.0
    dof = float(lca[idx + 1]) * (1.0 + ratio)

    return 1.0 if np.isnan(dof) else max(1.0, dof)


def compute_wavelet_dof(
    C_row: np.ndarray,
    wavelet: str = "db5",
    events: np.ndarray | None = None,
    windows: list[tuple[int, int]] | None = None,
) -> float:
    """
    Compute effective DoF for one synergy activation row.

    When ``events`` is provided the signal is split into cycles and DoF is
    computed independently for each cycle, then **summed** — exactly as in
    the reference implementation. Without ``events`` the whole row is treated
    as a single segment, which gives a different (incorrect) DoF scale.

    Parameters
    ----------
    C_row : np.ndarray, shape (N,)
        One row of the activation matrix C.
    wavelet : str
        Default 'db5' (Daubechies-5), matching the paper.
    events : 1D array-like of int, optional
        Segment-boundary sample indices (0-based). The i-th cycle is
        ``C_row[events[i] : events[i+1]]``. Provide at least 2 values.
        When omitted the whole row is treated as a single cycle.
    windows : list of (start, stop), optional
        Event-free alternative to ``events`` (see ``musyn.selection.segmentation``):
        the DoF is computed in each window and rescaled to the row length,
        N · Σ DoF_w / Σ L_w. Overrides ``events``.

    Returns
    -------
    n_dof : float
        Sum of per-cycle effective DoF, or its window estimate (>= 1).
    """
    _check_pywt()
    arr = np.asarray(C_row, dtype=float)

    if windows is not None:
        dof = length = 0.0
        for a, b in windows:
            seg = arr[a:b]
            if len(seg) >= 4:
                dof += _compute_dof_segment(seg, wavelet)
                length += len(seg)
        if length == 0:
            raise ValueError("no window of at least 4 samples")
        return max(1.0, len(arr) * dof / length)

    if events is None or len(events) < 2:
        return _compute_dof_segment(arr, wavelet)

    total = 0.0
    ev = np.asarray(events, dtype=int)
    for i in range(len(ev) - 1):
        seg = arr[ev[i]: ev[i + 1]]
        if len(seg) >= 4:
            total += _compute_dof_segment(seg, wavelet)
    return max(1.0, total)


def compute_total_dof(
    C: np.ndarray,
    wavelet: str = "db5",
    events: np.ndarray | None = None,
    windows: list[tuple[int, int]] | None = None,
) -> float:
    """
    Sum effective DoF over all rows of the activation matrix C.

    Parameters
    ----------
    C : np.ndarray, shape (k x N)
    wavelet : str
    events : 1D array-like of int, optional
    windows : list of (start, stop), optional
        See ``compute_wavelet_dof``.

    Returns
    -------
    total_dof : float
    """
    return sum(
        compute_wavelet_dof(C[i], wavelet=wavelet, events=events, windows=windows)
        for i in range(C.shape[0])
    )
