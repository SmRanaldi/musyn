"""AIC likelihood: scale invariance and agreement with the reference code."""
import numpy as np
import pytest

from musyn.selection.aic import compute_likelihood
from musyn.selection.noise import peak_period_samples, reference_sdn_variance


def _factors(rng, n_mus=8, k=3, n=600):
    W = rng.uniform(0, 1, (n_mus, k))
    t = np.arange(n)
    C = np.vstack([np.sin(np.pi * (t / 100 + j / k)) ** 2 for j in range(k)])
    M = W @ C + 0.05 * rng.uniform(0, 1, (n_mus, n))
    return M, W, C


@pytest.mark.parametrize("likelihood", ["reference", "paper"])
def test_likelihood_is_scale_invariant(rng, likelihood):
    M, W, C = _factors(rng)
    base = compute_likelihood(M, W @ C, W, C, likelihood=likelihood)
    for a in (0.01, 10.0, 1e3):
        scaled = compute_likelihood(a * M, a * (W @ C), a * W, C, likelihood=likelihood)
        assert scaled == pytest.approx(base, rel=1e-9)


def test_legacy_likelihood_is_not_scale_invariant(rng):
    M, W, C = _factors(rng)
    base = compute_likelihood(M, W @ C, likelihood="legacy")
    scaled = compute_likelihood(100 * M, 100 * (W @ C), likelihood="legacy")
    assert scaled != pytest.approx(base, rel=1e-3)


def test_reference_sdn_matches_noiseHVar(rng):
    # Literal transcription of noiseHVar.m (NSyn_Criteria v2.0)
    _, W, C = _factors(rng)
    Wn, Hn = W.copy(), C.copy()
    for i in range(W.shape[1]):
        Hn[i] = Hn[i] * np.linalg.norm(Wn[:, i])
        Wn[:, i] = Wn[:, i] / np.linalg.norm(Wn[:, i])
    nH = np.array([np.std(np.outer(Wn[:, i], Hn[i])) for i in range(W.shape[1])])
    expected = (Wn @ (nH[:, None] * np.ones_like(Hn))) ** 2
    got = np.broadcast_to(reference_sdn_variance(W, C), expected.shape)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_reference_requires_factors(rng):
    M, W, C = _factors(rng)
    with pytest.raises(ValueError):
        compute_likelihood(M, W @ C, likelihood="reference")


def test_peak_period_of_periodic_envelope():
    t = np.arange(2000)
    M = np.vstack([np.sin(np.pi * t / 200) ** 2] * 3)   # period 200 samples
    assert peak_period_samples(M) == 200
