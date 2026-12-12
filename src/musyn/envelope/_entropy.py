"""
Entropy-based convergence rule of the adaptive envelope (Ranaldi et al. 2018,
Section 2.3), shared by the Cython, Numba and NumPy backends.

The local power S_k is chi-squared distributed with M_k degrees of freedom, so
the entropy of its estimate at iteration h is H(χ²_{M_k^(h)}):

    H(χ²_M) = M/2 + ln(2·Γ(M/2)) + (1 − M/2)·ψ(M/2)

Window lengths are integers (the update rounds them), so the exact entropies
are tabulated once for M = 0 … w_max and looked up by every backend; no
approximation such as log(M) is used.

Convergence (per sample): with H_{h-1}, H_h, H_{h+1} the entropies of three
consecutive iterates, sample k has converged at iteration h when h is the
first stationary or quasi-stationary point of the entropy/iteration curve:

    H_h − H_{h-1}  <=  H_{h+1} − H_h

(a local minimum, a plateau, or an increase that has stopped slowing down).
The estimate kept for that sample is the one of iteration h, and the sample is
not updated again. Iteration 0 is the initial window (``w_init``).
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln


def chi2_entropy(df: np.ndarray | float) -> np.ndarray:
    """Differential entropy (nats) of a chi-squared variable with ``df`` dof."""
    k = np.asarray(df, dtype=np.float64) / 2.0
    return k + np.log(2.0) + gammaln(k) + (1.0 - k) * digamma(k)


def chi2_entropy_table(w_max: int) -> np.ndarray:
    """H(χ²_M) for integer M = 0 … w_max (entry 0 repeats M = 1)."""
    m = np.arange(int(w_max) + 1, dtype=np.float64)
    m[0] = 1.0
    return np.ascontiguousarray(chi2_entropy(m))


def window_index(m: float, w_max: int) -> int:
    """Table index of a window length (rounded, clipped to [1, w_max])."""
    i = int(round(m))
    if i < 1:
        return 1
    if i > w_max:
        return int(w_max)
    return i
