"""NMF 'rand' path against MATLAB nnmf ('mult'), as called by synergiesAICWavelet.m.

Expected values from MATLAB R2026a:
nnmf(D, 3, 'algorithm', 'mult', 'w0', W0, 'h0', H0,
     'options', statset('MaxIter', 1000, 'TolFun', 1e-4, 'TolX', 1e-4))
"""
import numpy as np
import pytest

from musyn.decomposition.nnmf import run_nnmf, run_nnmf_multi

T = np.arange(300)
M = np.arange(1, 9)[:, None]
D = np.abs(np.sin(0.02 * M * T + M)) * (1 + 0.5 * np.cos(0.05 * T)) + 0.01 * M
W0 = 0.5 + 0.4 * np.sin(M * np.arange(1, 4))
C0 = 0.5 + 0.4 * np.cos(np.arange(1, 4)[:, None] * (0.1 * T + 1))

W_MATLAB = np.array([
    [0.564101599671981, 7.33872292371199, 4.68672908118158],
    [0.710438075170054, 7.56504689790103, 6.0098772451589],
    [3.44401406644558, 4.25094293253128, 7.46300008646007],
    [4.6852626164722, 5.14976922791572, 6.24332583121639],
    [6.73179159631114, 0.60707160533583, 8.16888380908501],
    [8.5947441974182, 2.57618784278974, 4.54815181282652],
    [8.06437578393101, 6.44997529781094, 1.80767861702255],
    [7.82658831687289, 8.05884209145079, 0.352773201982202],
])
H_MATLAB_COLS_1_101_300 = np.array([
    [0.0403625368176729, 0.105562770162482, 0.0261847038387203],
    [0.115644050948389, 0.0257992397413518, 0.0507583390614929],
    [0.0546824330907812, 0.0047651783313879, 0.019574637086926],
])
RMS_MATLAB = 0.225131107377957
W_MATLAB_20_ITER = np.array([
    [4.37932889969946, 3.29896538052619, 4.26014927192707],
    [7.49684081126809, 1.53572690617272, 4.79290422532655],
    [4.62812074783287, 3.42643795465205, 6.41278736037035],
    [4.11016717113426, 6.37369793891849, 4.77539180825848],
    [0.953813734188993, 4.73272212867631, 9.14953005666782],
    [3.33327066605875, 8.45839802389928, 3.16957470477985],
    [6.64674353426949, 5.04915684033055, 3.7378650169042],
    [8.82899298765972, 5.82073761828141, 0.823730030560988],
])


def test_matches_matlab_nnmf():
    W, C, info = run_nnmf(D, 3, W0=W0, C0=C0)
    assert info["converged"]
    np.testing.assert_allclose(W, W_MATLAB, rtol=0, atol=1e-10)
    np.testing.assert_allclose(C[:, [0, 100, 299]], H_MATLAB_COLS_1_101_300, rtol=0, atol=1e-10)
    assert info["final_error"] / np.sqrt(D.size) == pytest.approx(RMS_MATLAB, rel=1e-10)


def test_matches_matlab_nnmf_max_iter():
    W, _, info = run_nnmf(D, 3, W0=W0, C0=C0, max_iter=20)
    assert info["n_iter"] == 20
    np.testing.assert_allclose(W, W_MATLAB_20_ITER, rtol=0, atol=1e-10)


def test_rand_output_convention():
    W, C, _ = run_nnmf(D, 3, rng=0)
    np.testing.assert_allclose(np.linalg.norm(C, axis=1), 1.0)
    energy = np.sum(W * W, axis=0)
    assert np.all(np.diff(energy) <= 0)


def test_multi_first_run_exact_when_k_equals_rows():
    # nnmf starts the first replicate from W = I, H = D when k = number of rows
    W, C, info = run_nnmf_multi(D, D.shape[0], n_runs=2, rng=0)
    assert info["best_run"] == 0
    assert np.linalg.norm(D - W @ C) < 1e-8 * np.linalg.norm(D)
