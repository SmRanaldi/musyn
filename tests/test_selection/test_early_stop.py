"""Early stopping of the AIC sweep: off by default, same NMF per k when on."""
import numpy as np
import pytest

pytest.importorskip("pywt")

import musyn  # noqa: E402
from musyn.selection.api import _rising_tail  # noqa: E402


@pytest.fixture
def M(rng):
    W = rng.random((8, 2))
    t = np.arange(3000)
    C = np.vstack([np.sin(2 * np.pi * t / 300) ** 2, np.cos(2 * np.pi * t / 300 + 1) ** 2])
    return np.abs(W @ C + 0.05 * rng.random((8, 3000)))


def test_rising_tail():
    assert _rising_tail([5, 3, 4, 6], 2)
    assert not _rising_tail([5, 3, 4, 3.5], 2)
    assert not _rising_tail([4, 6], 2)


@pytest.mark.parametrize("seg", [dict(segmentation="events"),
                                 dict(segmentation="random", period=300, n_bags=3)])
def test_early_stop_matches_full_sweep(M, seg):
    kw = dict(k_range=range(1, 9), n_runs=2, seed=3, return_full=True, n_jobs=1, **seg)
    full = musyn.select_synergy_number(M, **kw)
    es = musyn.select_synergy_number(M, early_stop=2, **kw)
    n = len(es["k_range"])
    assert "early_stop" not in full
    assert es["early_stop"]["k_max"] == es["k_range"][-1]
    for (W1, C1), (W2, C2) in zip(full["solutions"][:n], es["solutions"]):
        assert np.array_equal(W1, W2) and np.array_equal(C1, C2)
    if seg["segmentation"] == "events":  # per-k AIC does not depend on the other k
        assert np.array_equal(full["aic_values"][:n], es["aic_values"])
    if es["early_stop"]["stopped"]:
        assert n < 8
    # a stop never computed: same as the full sweep
    big = musyn.select_synergy_number(M, early_stop=50, **kw)
    assert big["k_opt"] == full["k_opt"]
    assert np.array_equal(big["aic_values"], full["aic_values"])


def test_early_stop_rejects_non_aic_method(M):
    with pytest.raises(ValueError):
        musyn.select_synergy_number(M, method="vaf", early_stop=2, n_jobs=1)
