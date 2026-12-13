"""Wavelet DoF against the reference MATLAB implementation.

Expected values computed with DoFWaveletEvents.m (SmRanaldi/NSyn_Criteria v2.0,
MATLAB R2026a, Wavelet + Signal Processing Toolboxes) on the same signals.
"""
import numpy as np
import pytest

pytest.importorskip("pywt")

from musyn.selection.wavelet_dof import compute_wavelet_dof  # noqa: E402

EVENTS = np.arange(0, 1001, 250)
T = np.arange(1000)
HANN = np.hanning  # = MATLAB hann(n), zero end points

SIGNALS = {
    "single_burst": np.tile(np.r_[HANN(150), np.zeros(100)], 4) + 0.001,
    "two_bursts": np.tile(np.r_[HANN(60), np.zeros(40), 0.5 * HANN(100), np.zeros(50)], 4) + 0.001,
    "sines": np.sin(2 * np.pi * T / 250) ** 2 + 0.3 * np.sin(2 * np.pi * T / 31) ** 2,
}

MATLAB_PER_CYCLE = {
    "single_burst": [69.0000131463498] * 4,
    "two_bursts": [39.0250408610283] * 4,
    "sines": [69.0382525486236, 69.0560281968116, 69.058336202725, 69.0417203588776],
}


@pytest.mark.parametrize("name", list(SIGNALS))
def test_matches_matlab_per_event(name):
    expected = sum(MATLAB_PER_CYCLE[name])
    assert compute_wavelet_dof(SIGNALS[name], events=EVENTS) == pytest.approx(expected, rel=1e-9)


def test_matches_matlab_whole_signal():
    # DoFWaveletEvents(x, [0 1000]) in MATLAB
    assert compute_wavelet_dof(SIGNALS["sines"]) == pytest.approx(135.446118432065, rel=1e-9)


def test_scale_invariant():
    x = SIGNALS["two_bursts"]
    assert compute_wavelet_dof(1e3 * x, events=EVENTS) == pytest.approx(
        compute_wavelet_dof(x, events=EVENTS), rel=1e-9)
