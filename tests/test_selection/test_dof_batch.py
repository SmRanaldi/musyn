"""Batched / parallel DoF and NMF equal the one-row, sequential computation."""
import numpy as np
import pytest

pytest.importorskip("pywt")

from musyn.selection.aic import aic_curve, nmf_solutions  # noqa: E402
from musyn.selection.wavelet_dof import (  # noqa: E402
    _dof_rows,
    compute_wavelet_dof,
    row_dofs,
    row_dofs_batch,
    total_dofs,
)


@pytest.fixture
def X(rng):
    X = np.abs(np.cumsum(rng.standard_normal((5, 1500)), axis=1))
    X[2] = 3.0  # constant row
    return X


@pytest.mark.parametrize("seg", [{}, {"events": [0, 300, 517, 900, 1499]},
                                 {"windows": [(0, 256), (100, 400), (1000, 1256), (5, 7)]}])
def test_row_dofs_equal_single_rows(X, seg):
    single = [compute_wavelet_dof(x, **seg) for x in X]
    assert list(row_dofs(X, **seg)) == single
    assert list(row_dofs_batch([(X, seg.get("events"), seg.get("windows"))], n_jobs=2)[0]) == single
    assert total_dofs([X[:2], X[2:]], **seg, n_jobs=2) == [sum(single[:2]), sum(single[2:])]


def test_dof_rows_short_segment():
    assert list(_dof_rows(np.ones((2, 3)), "db5")) == [1.0, 1.0]


def test_aic_curve_independent_of_n_jobs(rng):
    M = np.abs(rng.random((5, 3)) @ rng.random((3, 800)))
    a, sa = aic_curve(M, [1, 2, 3], n_runs=3, rng=2, n_jobs=1, windows=[(0, 300), (400, 700)])
    b, sb = aic_curve(M, [1, 2, 3], n_runs=3, rng=2, n_jobs=2, windows=[(0, 300), (400, 700)])
    assert np.array_equal(a, b)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(sa, sb))
    s1 = nmf_solutions(M, [2, 3], [5, 6], n_runs=2, n_jobs=1)
    s2 = nmf_solutions(M, [2, 3], [5, 6], n_runs=2, n_jobs=3)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(s1, s2))
