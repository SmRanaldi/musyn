"""
Fixed-seed test datasets for the reference / speed benchmarks.

Every dataset is rebuilt from a seed, so nothing large is stored in git.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]


def _hann_burst(n, centre, width):
    t = np.arange(n)
    x = np.zeros(n)
    a, b = int(centre - width / 2), int(centre + width / 2)
    idx = (t >= a) & (t < b)
    x[idx] = 0.5 - 0.5 * np.cos(2 * np.pi * (t[idx] - a) / max(1, b - a))
    return x


def periodic(seed=11, n_muscles=12, k=4, n_cycles=20, period=500, jitter=0.08,
             noise=0.05):
    """Gait-like data: k synergies with one burst per cycle, cycle length jittered."""
    rng = np.random.default_rng(seed)
    lengths = np.round(period * (1 + jitter * rng.standard_normal(n_cycles))).astype(int)
    events = np.concatenate([[0], np.cumsum(lengths)])
    n = int(events[-1])
    C = np.zeros((k, n))
    phases = np.linspace(0.1, 0.85, k)
    for c in range(n_cycles):
        a, L = events[c], lengths[c]
        for s in range(k):
            ctr = a + L * (phases[s] + 0.03 * rng.standard_normal())
            C[s] += _hann_burst(n, ctr, L * rng.uniform(0.18, 0.3)) * rng.uniform(0.7, 1.0)
    W = rng.uniform(0, 1, (n_muscles, k)) ** 2
    M = W @ C
    M = np.abs(M + noise * M.max() * rng.standard_normal(M.shape) * 0.3
               + noise * rng.uniform(0, 1, M.shape))
    return M, events


def aperiodic(seed=23, n_muscles=10, k=3, n=6000, n_bursts=40, noise=0.05):
    """No fundamental period: k synergies, bursts at random times and widths."""
    rng = np.random.default_rng(seed)
    C = np.zeros((k, n))
    for s in range(k):
        for _ in range(n_bursts // k):
            C[s] += _hann_burst(n, rng.uniform(0, n), rng.uniform(60, 600)) * rng.uniform(0.3, 1)
    W = rng.uniform(0, 1, (n_muscles, k)) ** 2
    M = W @ C
    M = np.abs(M + noise * rng.uniform(0, 1, M.shape) * M.max())
    return M


def sample():
    """examples/data/sample_emg.npz true envelopes (8 x 15000, k=3), first 6000 samples."""
    d = np.load(_ROOT / "examples" / "data" / "sample_emg.npz")
    return np.asarray(d["envelope_true"], float)[:, :6000]


def all_datasets():
    Mp, ev = periodic()
    return {"periodic": (Mp, ev), "aperiodic": (aperiodic(), None), "sample": (sample(), None)}
