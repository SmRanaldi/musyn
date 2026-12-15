"""
Event-free segmentation for the wavelet DoF: random windows of about one
fundamental period.

Without events the wavelet DoF of a whole cyclic activation is dominated by the
cycle frequency. Cutting the signal into windows of about one period, placed at
random, removes that component the way event segmentation does, without
needing the events:

- the DoF is additive across segments and behaves as an effective number of
  observations (Bretherton et al. 1999, J Climate 12:1990; Zięba 2010, Metrol
  Meas Syst 17:3), so the DoF of the whole row is estimated by its density in
  the windows times the row length: N · Σ DoF_w / Σ L_w;
- a random phase makes a cyclostationary signal stationary (Gardner,
  Napolitano & Paura 2006, Signal Process 86:639), so windows placed at random
  are, on average, equivalent to cycles;
- estimating an additive statistic from random subseries and rescaling it is
  subsampling (Carlstein 1986, Ann Stat 14:1171; Politis & Romano 1994,
  Ann Stat 22:2031).

The period is estimated from the autocorrelation of the envelope.

Two variance-reduction options (``random_windows``):

- ``placement='stratified'``: systematic sampling with a random start
  (Cochran 1977, Sampling Techniques, ch. 8): the K starts are evenly spaced
  over the signal, shifted by one common random offset, so the windows fall
  at different phases of the cycle instead of clustering;
- ``snap_to_minima=True``: each window starts and ends at a local minimum of
  the summed envelope, where the activity is low, as event boundaries usually
  are; this limits the edge effects of the db5 transform at the cuts.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import argrelmin


def estimate_period(M: np.ndarray, max_fraction: float = 1 / 3) -> int:
    """
    Fundamental period (samples) of a cyclic envelope matrix.

    For each row: first zero crossing of the autocorrelation, then the lag of
    the largest autocorrelation after it, searched up to ``max_fraction`` of
    the row length. The period is the median over rows.

    Parameters
    ----------
    M : np.ndarray, shape (n_muscles x n_samples) or (n_samples,)
    max_fraction : float
        Longest period searched, as a fraction of the signal length. Default
        1/3 (at least three cycles are needed to see the period).

    Returns
    -------
    period : int
        Estimated period. Falls back to n_samples // 4 when no row shows a
        periodic autocorrelation.
    """
    M = np.atleast_2d(np.asarray(M, dtype=float))
    n = M.shape[1]
    lmax = int(n * max_fraction)
    periods = []
    for x in M:
        x = x - x.mean()
        f = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        zc = np.where(ac < 0)[0]
        if len(zc) == 0 or zc[0] >= lmax - 2:
            continue
        periods.append(int(zc[0] + np.argmax(ac[zc[0]:lmax])))
    return int(np.median(periods)) if periods else n // 4


def random_windows(
    n_samples: int,
    period: int,
    n_windows: int,
    rng=None,
    jitter: float = 0.2,
    min_length: int = 16,
    placement: str = "independent",
    snap_to_minima: bool = False,
    profile: np.ndarray | None = None,
    pow2: bool = False,
) -> list[tuple[int, int]]:
    """
    Random windows of about one period.

    Each window has length ``period * U[1 - jitter, 1 + jitter]``. With
    ``placement='independent'`` each start is drawn uniformly over the signal
    (windows may overlap); with ``'stratified'`` the starts are evenly spaced,
    ``(u + j) / K`` of the free range for j = 0..K-1, with one offset
    u ~ U[0, 1).

    Parameters
    ----------
    n_samples : int
        Signal length N.
    period : int
        Window length before jitter (usually ``estimate_period``).
    n_windows : int
        Number of windows K.
    rng : int, np.random.Generator, or None
    jitter : float
        Relative jitter of the window length. Default 0.2.
    min_length : int
        Shortest window. Default 16 samples.
    placement : {'independent', 'stratified'}
        How the starts are drawn (see above). Default 'independent'.
    snap_to_minima : bool
        Move each start to the nearest local minimum of ``profile`` and each
        end to the minimum nearest to start + length (``snap_windows``).
    profile : np.ndarray, shape (n_samples,), optional
        Needed with ``snap_to_minima``: usually the sum of the envelopes over
        muscles.
    pow2 : bool
        Use the power of 2 nearest to ``period`` as the length of every
        window, with no jitter. The wavelet DoF uses floor(log2 L) levels, so
        windows of one fixed power-of-2 length all get the same
        decomposition depth. ``jitter=0`` alone gives fixed-length windows of
        exactly ``period`` samples.

    Returns
    -------
    windows : list of (start, stop)
        Python slice bounds.
    """
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    if placement not in ("independent", "stratified"):
        raise ValueError(f"placement must be 'independent' or 'stratified', got {placement!r}")
    rng = np.random.default_rng(rng)
    K = int(n_windows)
    if pow2:
        period, jitter = int(2 ** round(np.log2(period))), 0.0
    lengths = [int(min(max(round(period * rng.uniform(1 - jitter, 1 + jitter)), min_length),
                       n_samples)) for _ in range(K)]
    out = []
    if placement == "independent":
        for L in lengths:
            a = int(rng.integers(0, n_samples - L + 1))
            out.append((a, a + L))
    else:
        u = rng.uniform()
        for j, L in enumerate(lengths):
            a = int((u + j) / K * (n_samples - L + 1))
            out.append((a, a + L))
    if snap_to_minima:
        if profile is None:
            raise ValueError("snap_to_minima needs profile")
        out = snap_windows(out, profile, period, min_length=min_length)
    return out


def snap_windows(
    windows: list[tuple[int, int]],
    profile: np.ndarray,
    period: int,
    min_length: int = 16,
) -> list[tuple[int, int]]:
    """
    Move window boundaries to local minima of ``profile``.

    Minima are taken with a neighbourhood of period/10 samples. The start goes
    to the minimum nearest to it; the end to the minimum nearest to
    start + original length among those at least half a period after the
    start (the signal end when there is none). Windows are returned unchanged
    when ``profile`` has fewer than two minima.
    """
    profile = np.asarray(profile, dtype=float)
    n = len(profile)
    mins = argrelmin(profile, order=max(1, int(period) // 10))[0]
    if len(mins) < 2:
        return list(windows)
    out = []
    for a0, b0 in windows:
        a = int(mins[np.argmin(np.abs(mins - a0))])
        cand = mins[mins >= a + max(min_length, int(period) // 2)]
        b = int(cand[np.argmin(np.abs(cand - (a + (b0 - a0))))]) if len(cand) else n
        out.append((a, b))
    return out


def n_windows_for_coverage(n_samples: int, period: int, coverage: float) -> int:
    """Number of one-period windows that cover ``coverage`` × N samples (at least 1)."""
    return max(1, int(round(coverage * n_samples / period)))
