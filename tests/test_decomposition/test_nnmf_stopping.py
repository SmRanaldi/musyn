"""NMF stopping rule of the sparse path (window test of NN_mat_fact_sparse.m, absolute)."""
import numpy as np
import pytest

from musyn.decomposition.nnmf import run_nnmf


def _data(scale=1.0):
    rng = np.random.default_rng(0)
    W = rng.uniform(0, 1, (8, 3))
    C = np.abs(np.sin(np.linspace(0, 20, 2000)[None, :] * np.array([[1], [1.7], [2.9]])))
    return scale * (W @ C + 0.01 * rng.uniform(size=(8, 2000)))


def test_stops_on_window_change():
    D = _data()
    W, C, info = run_nnmf(D, 3, init="sparse", rng=1)
    assert info["converged"]
    e = info["error_history"]
    assert abs(e[-1 - 30] - e[-1]) < 1e-5
    assert abs(e[-2 - 30] - e[-2]) >= 1e-5


def test_tracked_error_is_exact():
    D = _data()
    W, C, info = run_nnmf(D, 3, init="sparse", rng=1)
    assert info["final_error"] == pytest.approx(np.linalg.norm(D - W @ C), rel=1e-9)
