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

from functools import lru_cache
from math import gcd

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import firwin, upfirdn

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


def _output_len(len_h: int, in_len: int, up: int, down: int) -> int:
    """Output length of ``upfirdn`` (as scipy.signal._upfirdn._output_len)."""
    in_len_copy = in_len + (len_h + (-len_h % up)) // up - 1
    nt = in_len_copy * up
    need = nt // down
    if nt % down > 0:
        need += 1
    return need


@lru_cache(maxsize=None)
def _poly_filter(up: int, down: int, n_in: int):
    """Zero-padded FIR of ``resample_poly(..., window=('kaiser', 5.0))``.

    Same filter design and padding as scipy's ``resample_poly`` (cached here,
    since scipy redesigns it on every call); the output is bit-identical.
    """
    max_rate = max(up, down)
    half_len = 10 * max_rate
    h = firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0))
    h *= up
    n_pre_pad = down - half_len % down
    n_post_pad = 0
    n_pre_remove = (half_len + n_pre_pad) // down
    n_out = n_in * up
    n_out = n_out // down + bool(n_out % down)
    while _output_len(len(h) + n_pre_pad + n_post_pad, n_in, up, down) < n_out + n_pre_remove:
        n_post_pad += 1
    h = np.concatenate((np.zeros(n_pre_pad), h, np.zeros(n_post_pad)))
    return h, n_pre_remove, n_pre_remove + n_out


def _resample_to(x: np.ndarray, n: int) -> np.ndarray:
    """MATLAB ``resample(x, n, len(x))`` along the last axis: polyphase FIR,
    Kaiser (beta 5) window (= ``scipy.signal.resample_poly``)."""
    n_in = x.shape[-1]
    g = gcd(n, n_in)
    up, down = n // g, n_in // g
    if up == down == 1:
        return np.array(x, dtype=float, copy=True)
    h, a, b = _poly_filter(up, down, n_in)
    return upfirdn(h, x, up, down, axis=-1, mode="constant", cval=0)[..., a:b]


def _periodogram(x: np.ndarray) -> np.ndarray:
    """``scipy.signal.periodogram(x, nfft=N, detrend=False)[1]`` along the last
    axis, with the same operations (boxcar window, density scaling)."""
    n = x.shape[-1]
    X = sp_fft.rfft(x, n=n, axis=-1)
    P = np.conjugate(X) * X
    P *= 1.0 / (1.0 * n)
    if n % 2:
        P[..., 1:] *= 2
    else:
        P[..., 1:-1] *= 2
    return P.real


def _dof_rows(X: np.ndarray, wavelet: str) -> np.ndarray:
    """
    DoF of each row of a segment matrix (rows x N); row r gives the value of
    ``DoFWaveletEvents.m`` on ``X[r]`` (mean removed here), at least 1.

    All rows are transformed together (the per-row operations are the same
    as on a single row). Only the approximation spectrum of the selected
    level is computed, the one the DoF formula uses.
    """
    X = np.asarray(X, dtype=float)
    R, N = X.shape
    n = int(np.floor(np.log2(N))) if N > 0 else 0
    if n < 2:
        return np.ones(R)
    signal = X - np.mean(X, axis=1, keepdims=True)

    cas, lca, pcd = [], [], []
    ca = signal
    for _ in range(n):
        ca, cd = pywt.dwt(ca, wavelet, axis=-1)
        cas.append(ca)
        lca.append(ca.shape[1])
        rcd = _resample_to(cd, N)
        rcd -= np.mean(rcd, axis=1, keepdims=True)
        pcd.append(_periodogram(rcd))
    ps = _periodogram(signal)
    L_ps = ps.shape[1]
    Ls = [max(1, min(int(np.round(L_ps / (2 ** i))), L_ps)) for i in range(n)]

    out = np.empty(R)
    idxs = np.empty(R, dtype=int)
    with np.errstate(invalid="ignore", divide="ignore"):
        for r in range(R):
            # Correlation between each detail spectrum and the signal spectrum,
            # on L2-normalized slices (NaN when a slice is constant, as MATLAB corr).
            cpCD = np.empty(n)
            for i in range(n):
                L = Ls[i]
                a = pcd[i][r, :L]
                b = ps[r, :L]
                if L < 2 or np.std(a) == 0 or np.std(b) == 0:
                    cpCD[i] = np.nan
                else:
                    cpCD[i] = float(np.corrcoef(a / np.linalg.norm(a),
                                                b / np.linalg.norm(b))[0, 1])
            # Decorrelation index (0-based here; MATLAB idx = this + 1).
            d = np.diff(cpCD)
            finite = np.isfinite(d)
            idx = n - 2  # fallback: CA of the last level
            if finite.any():
                threshold = -0.05 * float(np.max(np.abs(d[finite])))
                hits = np.where(finite & (d > threshold))[0]
                if len(hits):
                    idx = min(int(hits[0]), n - 2)
            idxs[r] = idx

    # DoF = len(CA{h+1}) * (1 + min(1, P_detail / P_approx))
    for idx in np.unique(idxs):
        rows = np.where(idxs == idx)[0]
        rca = _resample_to(cas[idx + 1][rows], N)
        rca -= np.mean(rca, axis=1, keepdims=True)
        pca = _periodogram(rca)
        for j, r in enumerate(rows):
            p_d = float(np.sum(pcd[idx + 1][r]))
            p_a = float(np.sum(pca[j]))
            ratio = min(1.0, p_d / p_a) if p_a > 0.0 else 1.0
            dof = float(lca[idx + 1]) * (1.0 + ratio)
            out[r] = 1.0 if np.isnan(dof) else max(1.0, dof)
    return out


def _compute_dof_segment(segment: np.ndarray, wavelet: str) -> float:
    """
    DoF for a single signal segment (mean removed here).

    Matches the inner loop body of ``DoFWaveletEvents.m``. Returns max(1, DoF)
    so degenerate segments contribute at least 1.
    """
    return float(_dof_rows(np.asarray(segment, dtype=float)[None, :], wavelet)[0])


def _segments(n_samples, events, windows):
    """(start, stop) of the segments used, and whether they are windows."""
    if windows is not None:
        return [(a, b) for a, b in windows if len(range(n_samples)[a:b]) >= 4], True
    if events is None or len(events) < 2:
        return None, False
    ev = np.asarray(events, dtype=int)
    return [(ev[i], ev[i + 1]) for i in range(len(ev) - 1)
            if len(range(n_samples)[ev[i]:ev[i + 1]]) >= 4], False


def row_dofs(
    X: np.ndarray,
    wavelet: str = "db5",
    events: np.ndarray | None = None,
    windows: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """
    ``compute_wavelet_dof`` of every row of ``X`` (rows x N), all rows at once.

    Segments of equal length are transformed together; the result equals
    ``[compute_wavelet_dof(x, ...) for x in X]``.
    """
    _check_pywt()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    R, N = X.shape
    segs, is_win = _segments(N, events, windows)
    if segs is None:
        return _dof_rows(X, wavelet)
    seg_dof = np.empty((R, len(segs)))
    by_len: dict[int, list[int]] = {}
    for s, (a, b) in enumerate(segs):
        by_len.setdefault(len(range(N)[a:b]), []).append(s)
    for L, ss in by_len.items():
        stack = np.concatenate([X[:, segs[s][0]:segs[s][1]] for s in ss], axis=0)
        d = _dof_rows(stack, wavelet).reshape(len(ss), R)
        for j, s in enumerate(ss):
            seg_dof[:, s] = d[j]
    out = np.empty(R)
    for r in range(R):
        total = 0.0
        length = 0.0
        for s, (a, b) in enumerate(segs):
            total += seg_dof[r, s]
            length += len(range(N)[a:b])
        if is_win:
            if length == 0:
                raise ValueError("no window of at least 4 samples")
            out[r] = max(1.0, N * total / length)
        else:
            out[r] = max(1.0, total)
    return out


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
    arr = np.asarray(C_row, dtype=float)
    return float(row_dofs(arr[None, :], wavelet, events=events, windows=windows)[0])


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
    return sum(float(v) for v in row_dofs(C, wavelet=wavelet, events=events, windows=windows))


def row_dofs_batch(
    jobs: list,
    wavelet: str = "db5",
    n_jobs: int = 1,
) -> list[np.ndarray]:
    """
    ``row_dofs`` of several matrices, in parallel over chunks of rows.

    ``jobs`` is a list of ``(X, events, windows)``; returns one array of row
    DoF per job. Rows are independent, so the result equals
    ``[row_dofs(X, wavelet, events, windows) for X, events, windows in jobs]``
    whatever the chunking.
    """
    jobs = [(np.atleast_2d(np.asarray(X, dtype=float)), ev, win) for X, ev, win in jobs]
    if n_jobs == 1:
        return [row_dofs(X, wavelet, ev, win) for X, ev, win in jobs]
    from joblib import Parallel, delayed, effective_n_jobs
    n_workers = max(1, effective_n_jobs(n_jobs))
    n_rows = sum(X.shape[0] for X, _, _ in jobs)
    size = max(1, -(-n_rows // (2 * n_workers)))
    tasks = [(j, a, min(a + size, X.shape[0]))
             for j, (X, _, _) in enumerate(jobs) for a in range(0, X.shape[0], size)]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(row_dofs)(jobs[j][0][a:b], wavelet, jobs[j][1], jobs[j][2])
        for j, a, b in tasks)
    out = [[] for _ in jobs]
    for (j, _, _), p in zip(tasks, parts):
        out[j].append(p)
    return [np.concatenate(o) for o in out]


def total_dofs(
    Cs: list[np.ndarray],
    wavelet: str = "db5",
    events: np.ndarray | None = None,
    windows: list[tuple[int, int]] | None = None,
    n_jobs: int = 1,
) -> list[float]:
    """``compute_total_dof`` of each matrix in ``Cs``, all rows computed together."""
    if not Cs:
        return []
    sizes = [np.atleast_2d(C).shape[0] for C in Cs]
    rows = row_dofs_batch([(np.concatenate([np.atleast_2d(C) for C in Cs]), events, windows)],
                          wavelet, n_jobs)[0]
    bounds = np.cumsum([0] + sizes)
    return [sum(float(v) for v in rows[bounds[i]:bounds[i + 1]]) for i in range(len(Cs))]
