"""All envelope backends run the same algorithm (Ranaldi et al. 2018)."""
import numpy as np
import pytest

from musyn.envelope import _numba_loop as nb
from musyn.envelope._entropy import chi2_entropy, chi2_entropy_table
from musyn.envelope._numpy_loop import (
    _f_alpha_nu,
    _local_estimates,
    _p_norm,
    _q_norm,
    adaptive_loop_np,
)
from musyn.envelope.detection import initialize_window_lengths


def _signal(n=1500, seed=3):
    g = np.random.default_rng(seed)
    t = np.arange(n) / 1000.0
    w = np.sin(np.pi * 1.5 * t) ** 2 + 0.05
    return w * g.standard_normal(n)


def test_numba_logic_matches_numpy():
    # Runs the Numba kernels as plain Python when Numba is absent.
    s = _signal()
    w0 = initialize_window_lengths(s.size, 1000.0)
    env_np, info = adaptive_loop_np(s, w0.copy())
    env_nb, m_nb, n_iter, n_conv = nb._adaptive_loop_core(
        s, w0.copy(), 1.0, 2.0, _p_norm(1.0), _q_norm(2.0), _f_alpha_nu(1.0, 2.0),
        chi2_entropy_table(10000), 100, 1.0, 1, 10000,
    )
    np.testing.assert_allclose(env_nb, env_np, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(m_nb, info["window_lengths"])
    assert n_iter == info["iterations"]


def test_cython_matches_numpy():
    loop = pytest.importorskip("musyn.envelope._loop")
    s = _signal()
    w0 = initialize_window_lengths(s.size, 1000.0)
    env_np, info = adaptive_loop_np(s, w0.copy())
    env_c, n_iter, n_conv, m_c = loop.adaptive_loop_c(s, w0.copy())
    np.testing.assert_allclose(env_c, env_np, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(m_c, info["window_lengths"])
    assert n_iter == info["iterations"]
    assert n_conv == s.size                     # every sample met the rule


def test_all_samples_converge_by_default():
    s = _signal()
    _, info = adaptive_loop_np(s, initialize_window_lengths(s.size, 1000.0))
    assert info["converged"] and info["converged_fraction"] == 1.0
    assert info["iterations"] <= 20


def test_derivatives_recover_a_known_parabola():
    # y = |s|/p must equal w + a j + (b/2) j^2 exactly: use s = p * parabola.
    p = _p_norm(1.0)
    j = np.arange(-300, 301, dtype=float)
    w, a, b = 2.0, 0.01, 4e-4
    y = w + a * j + 0.5 * b * j ** 2
    s = p * y
    k = 300
    for m_k in (41.0, 100.0, 301.0):
        _, a_hat, b_hat = _local_estimates(np.abs(s), np.abs(s) / p, k, m_k, 2.0, 1.0, 0.5)
        assert a_hat == pytest.approx(a, rel=1e-8)
        assert b_hat == pytest.approx(b, rel=1e-8)
    # truncated window at the signal edge: slope there is a + b·(5 − 300)
    _, a_hat, b_hat = _local_estimates(np.abs(s), np.abs(s) / p, 5, 60.0, 2.0, 1.0, 0.5)
    assert a_hat == pytest.approx(a + b * (5 - 300), rel=1e-6)
    assert b_hat == pytest.approx(b, rel=1e-6)


def test_window_length_is_amplitude_invariant():
    s = _signal()
    w0 = initialize_window_lengths(s.size, 1000.0)
    _, i1 = adaptive_loop_np(s, w0.copy())
    e2, i2 = adaptive_loop_np(10.0 * s, w0.copy())
    np.testing.assert_array_equal(i1["window_lengths"], i2["window_lengths"])


def test_chi2_entropy_matches_scipy():
    from scipy.stats import chi2
    for df in (1, 2, 7, 60, 400):
        assert chi2_entropy(df) == pytest.approx(chi2.entropy(df), rel=1e-9)
