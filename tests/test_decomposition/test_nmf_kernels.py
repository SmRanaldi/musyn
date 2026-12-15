"""The fused NMF element-wise kernels give bit-identical results on every backend."""
import numpy as np
import pytest

from musyn.decomposition import _nmf_kernels as K
from musyn.decomposition.nnmf import run_nnmf, run_nnmf_multi

EDGE = np.array([0.0, -0.0, 5e-324, 1e-310, 2.2250738585072014e-308, 1.0, 2.0, 3.0,
                 -7.5, 1e300, 1.7976931348623157e308, np.inf])


@pytest.fixture(autouse=True)
def _restore_backend():
    saved = K.BACKEND
    yield
    K.set_backend(saved)


@pytest.mark.parametrize("backend", K.available_backends())
def test_delta_kernel_bitwise(backend, rng):
    x = np.concatenate([EDGE, rng.standard_normal(5000) * 10.0 ** rng.integers(-300, 300, 5000)])
    X = np.vstack([np.ones_like(x), rng.random(x.size)])
    num = np.vstack([x, rng.random(x.size)])
    den = np.vstack([np.zeros_like(x), rng.random(x.size)])
    with np.errstate(all="ignore"):
        ref = K._delta_numpy(X, num, den)
        K.set_backend(backend)
        out = K.mult_update_delta(X, num, den)
    assert np.array_equal(ref[0], out[0], equal_nan=True)
    assert np.array_equal(ref[1:], out[1:], equal_nan=True)


@pytest.mark.parametrize("backend", K.available_backends())
def test_window_kernel_bitwise(backend, rng):
    X, num, den = rng.random((3, 6, 700))
    ref = K._window_numpy(X, num, den, np.finfo(float).eps)
    K.set_backend(backend)
    assert np.array_equal(ref, K.mult_update_window(X, num, den, np.finfo(float).eps))


@pytest.mark.parametrize("init", ["rand", "sparse"])
def test_nnmf_same_on_all_backends(init, rng):
    D = rng.random((8, 600))
    out = {}
    for b in K.available_backends():
        K.set_backend(b)
        out[b] = run_nnmf(D, 3, init=init, rng=4, max_iter=400)
    ref = out["numpy"]
    for W, C, info in out.values():
        assert np.array_equal(W, ref[0]) and np.array_equal(C, ref[1])
        assert info["n_iter"] == ref[2]["n_iter"]


def test_multi_parallel_equals_sequential(rng):
    D = rng.random((6, 400))
    a = run_nnmf_multi(D, 3, n_runs=4, rng=9)
    b = run_nnmf_multi(D, 3, n_runs=4, rng=9, n_jobs=2)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[2]["best_run"] == b[2]["best_run"]
