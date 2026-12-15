"""Event-free random-window segmentation for the wavelet DoF."""
import numpy as np
import pytest

pytest.importorskip("pywt")

from musyn.selection.segmentation import (  # noqa: E402
    estimate_period,
    n_windows_for_coverage,
    random_windows,
)
from musyn.selection.wavelet_dof import compute_wavelet_dof  # noqa: E402


def _cyclic(T=250, ncyc=8, seed=0):
    rng = np.random.default_rng(seed)
    one = np.r_[np.hanning(int(0.6 * T)), np.zeros(T - int(0.6 * T))]
    x = np.tile(one, ncyc) + 0.001
    return x * (1 + 0.02 * rng.standard_normal(len(x)))


def test_estimate_period_on_cycles():
    M = np.vstack([np.roll(_cyclic(T=300, seed=s), 40 * s) for s in range(4)])
    assert abs(estimate_period(M) - 300) <= 3


def test_random_windows_bounds_and_lengths():
    w = random_windows(1000, 200, 50, rng=0)
    assert len(w) == 50
    for a, b in w:
        assert 0 <= a < b <= 1000
        assert 160 <= b - a <= 240


def test_coverage():
    assert n_windows_for_coverage(2000, 250, 1.0) == 8
    assert n_windows_for_coverage(2000, 250, 0.01) == 1


def test_windows_estimate_matches_events_on_identical_cycles():
    x = _cyclic(T=250, ncyc=8)
    ev = np.arange(0, 2001, 250)
    d_ev = compute_wavelet_dof(x, events=ev)
    d_rw = compute_wavelet_dof(x, windows=random_windows(len(x), 250, 40, rng=1))
    assert d_rw == pytest.approx(d_ev, rel=0.15)
    # one window per cycle placed on the cycles = events
    cycles = [(int(a), int(b)) for a, b in zip(ev[:-1], ev[1:])]
    assert compute_wavelet_dof(x, windows=cycles) == pytest.approx(d_ev, rel=1e-12)


def test_select_synergy_number_random_runs():
    import musyn
    rng = np.random.default_rng(0)
    W = rng.uniform(0, 1, (6, 2))
    C = np.vstack([_cyclic(T=200, ncyc=6, seed=1), np.roll(_cyclic(T=200, ncyc=6, seed=2), 100)])
    D = W @ C
    res = musyn.select_synergy_number(D, k_range=range(1, 4), segmentation="random",
                                      n_windows=3, n_runs=2, n_jobs=1, seed=0, return_full=True)
    assert 1 <= res["k_opt"] <= 3
    assert len(res["windows"]) == 5 and all(len(w) == 3 for w in res["windows"])
    assert sum(res["k_counts"].values()) == 5
    assert abs(res["period"] - 200) <= 3
    one = musyn.select_synergy_number(D, k_range=range(1, 4), segmentation="random", n_bags=1,
                                      n_windows=3, n_runs=2, n_jobs=1, seed=0, return_full=True)
    assert len(one["windows"]) == 3 and "k_counts" not in one


def test_stratified_windows_are_evenly_spaced():
    w = random_windows(1000, 100, 5, rng=0, placement="stratified", jitter=0.0)
    starts = np.array([a for a, _ in w])
    assert np.allclose(np.diff(starts), 901 / 5, atol=1)


def test_snap_to_minima_lands_on_cycle_boundaries():
    x = _cyclic(T=250, ncyc=8)
    w = random_windows(len(x), 250, 6, rng=3, snap_to_minima=True, profile=x)
    for a, b in w:
        # the gaps of the cyclic signal are its minima
        assert x[a] < 0.1 and (b == len(x) or x[min(b, len(x) - 1)] < 0.1)


def test_linear_dof_fit_and_subset():
    from musyn.selection.aic import aic_curve, fit_dof_linear
    assert np.allclose(fit_dof_linear([1, 3], [10, 30], [1, 2, 3, 4]), [10, 20, 30, 40])
    rng = np.random.default_rng(0)
    W = rng.uniform(0, 1, (6, 2))
    C = np.vstack([_cyclic(T=200, ncyc=6, seed=1), np.roll(_cyclic(T=200, ncyc=6, seed=2), 100)])
    D = W @ C
    ev = np.arange(0, D.shape[1] + 1, 200)
    full, _ = aic_curve(D, [1, 2, 3, 4], n_runs=2, n_jobs=1, rng=0, events=ev, dof_fit="linear")
    sub, _ = aic_curve(D, [1, 2, 3, 4], n_runs=2, n_jobs=1, rng=0, events=ev, dof_fit="linear",
                       dof_k=[1, 2, 3, 4])
    assert np.allclose(full, sub)
    with pytest.raises(ValueError):
        aic_curve(D, [1, 2], n_runs=1, n_jobs=1, dof_k=[1, 2])


def test_pow2_windows_and_neff_and_bagging():
    import musyn
    from musyn.selection.aic import effective_sample_fraction
    w = random_windows(4000, 300, 4, rng=0, pow2=True)
    assert all(b - a == 256 for a, b in w)
    rng = np.random.default_rng(0)
    assert effective_sample_fraction(rng.standard_normal((1, 4000)))[0] > 0.8
    assert effective_sample_fraction(np.sin(np.arange(4000) / 50)[None])[0] < 0.1
    W = rng.uniform(0, 1, (6, 2))
    C = np.vstack([_cyclic(T=200, ncyc=6, seed=1), np.roll(_cyclic(T=200, ncyc=6, seed=2), 100)])
    res = musyn.select_synergy_number(W @ C, k_range=range(1, 4), segmentation="random", n_windows=1,
                                      n_bags=4, dof_fit="linear", neff=True, n_runs=2, n_jobs=1,
                                      seed=0, return_full=True)
    assert sum(res["k_counts"].values()) == 4
    assert np.isclose(res["akaike_weights"].sum(), 1)
    k2 = musyn.select_synergy_number(W @ C, k_range=range(1, 4), dof_fit="data", n_runs=2, n_jobs=1,
                                     events=np.arange(0, 1201, 200), seed=0)
    assert 1 <= k2 <= 3


def _aperiodic(n=2400, seed=0):
    from scipy.signal import butter, filtfilt
    rng = np.random.default_rng(seed)
    b, a = butter(2, 0.02)
    return np.abs(filtfilt(b, a, rng.standard_normal(n))) + 0.001


def test_periodicity_separates_cyclic_and_aperiodic():
    from musyn.selection.segmentation import periodicity
    cyc = np.vstack([np.roll(_cyclic(T=300, seed=s), 40 * s) for s in range(4)])
    ape = np.vstack([_aperiodic(seed=s) for s in range(4)])
    pc, pa = periodicity(cyc), periodicity(ape)
    assert pc["periodic"] and abs(pc["period"] - 300) <= 3 and pc["agreement"] == 1.0
    assert not pa["periodic"]


def test_multiscale_windows_cover_signal():
    from musyn.selection.segmentation import multiscale_windows
    w = multiscale_windows(5000, rng=0)
    assert sum(b - a for a, b in w) >= 5000
    for a, b in w:
        assert 0 <= a < b <= 5000 and 78 <= b - a <= 1250


def test_auto_segmentation_choices():
    import musyn
    W = np.random.default_rng(0).uniform(0, 1, (6, 2))
    kw = dict(k_range=range(1, 4), n_runs=2, n_jobs=1, seed=0, return_full=True, n_bags=2)
    cyc = W @ np.vstack([_cyclic(T=200, ncyc=6, seed=1), np.roll(_cyclic(T=200, ncyc=6, seed=2), 100)])
    ape = W @ np.vstack([_aperiodic(1200, 1), _aperiodic(1200, 2)])
    r = musyn.select_synergy_number(cyc, **kw)
    assert r["segmentation"] == "random" and r["periodicity"]["periodic"] and abs(r["period"] - 200) <= 3
    r = musyn.select_synergy_number(ape, **kw)
    assert r["segmentation"] == "multiscale" and not r["periodicity"]["periodic"]
    assert sum(r["k_counts"].values()) == 2
    r = musyn.select_synergy_number(cyc, events=np.arange(0, 1201, 200), **kw)
    assert r["segmentation"] == "events" and "periodicity" not in r
