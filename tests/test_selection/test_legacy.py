"""The legacy criterion is the event-based 2021 AIC, unchanged."""
import numpy as np
import pytest

pytest.importorskip("pywt")

import musyn  # noqa: E402


def test_legacy_equals_event_settings(rng):
    W = rng.random((6, 2))
    t = np.arange(2400)
    C = np.vstack([np.sin(2 * np.pi * t / 400) ** 2, np.cos(2 * np.pi * t / 400 + 1) ** 2])
    M = np.abs(W @ C + 0.05 * rng.random((6, 2400)))
    ev = np.arange(0, 2401, 400)
    for events in (ev, None):
        a = musyn.select_synergy_number_legacy(M, k_range=range(1, 5), n_runs=2, seed=1,
                                               events=events, return_full=True, n_jobs=1)
        b = musyn.select_synergy_number(M, k_range=range(1, 5), n_runs=2, seed=1,
                                        events=events, segmentation="events", dof_fit=None,
                                        n_bags=1, return_full=True, n_jobs=1)
        assert a["k_opt"] == b["k_opt"] and np.array_equal(a["aic_values"], b["aic_values"])
        assert a["segmentation"] == "events" and "k_counts" not in a
