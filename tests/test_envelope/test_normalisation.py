"""Envelope constants and gain (Ranaldi et al. 2018)."""
import math

import numpy as np
import pytest

from musyn.envelope._numpy_loop import _f_alpha_nu, _p_norm, _q_norm, adaptive_loop_np
from musyn.envelope.detection import initialize_window_lengths


def test_constants_for_paper_defaults():
    assert _q_norm(2.0) == pytest.approx(1.0)                    # E n^2
    assert _p_norm(1.0) == pytest.approx(math.sqrt(2 / math.pi))  # E|n|
    assert _f_alpha_nu(1.0, 2.0) == pytest.approx(0.5)            # (E n^4 - 1)/4


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0])
def test_q_norm_matches_monte_carlo(nu):
    n = np.random.default_rng(0).standard_normal(2_000_000)
    assert _q_norm(nu) == pytest.approx(np.mean(np.abs(n) ** nu), rel=5e-3)


def test_envelope_has_no_constant_gain():
    rng = np.random.default_rng(3)
    amp = 2.0
    s = amp * rng.standard_normal(3000)
    env, _ = adaptive_loop_np(s, initialize_window_lengths(s.size, 1000.0))
    # Small windows bias the RMS slightly low (Jensen); the old code read ~1.08.
    assert np.median(env[200:-200]) / amp == pytest.approx(1.0, abs=0.05)
