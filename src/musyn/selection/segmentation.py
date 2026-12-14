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
"""
from __future__ import annotations

import numpy as np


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
) -> list[tuple[int, int]]:
    """
    Random windows of about one period.

    Each window has length ``period * U[1 - jitter, 1 + jitter]`` and a start
    drawn uniformly over the signal; windows may overlap.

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

    Returns
    -------
    windows : list of (start, stop)
        Python slice bounds.
    """
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    rng = np.random.default_rng(rng)
    out = []
    for _ in range(int(n_windows)):
        L = int(round(period * rng.uniform(1 - jitter, 1 + jitter)))
        L = int(min(max(L, min_length), n_samples))
        a = int(rng.integers(0, n_samples - L + 1))
        out.append((a, a + L))
    return out


def n_windows_for_coverage(n_samples: int, period: int, coverage: float) -> int:
    """Number of one-period windows that cover ``coverage`` × N samples (at least 1)."""
    return max(1, int(round(coverage * n_samples / period)))
