# musyn — Muscle Synergy Analysis

[![Tests](https://github.com/SmRanaldi/musyn/actions/workflows/tests.yml/badge.svg)](https://github.com/SmRanaldi/musyn/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/musyn/badge/?version=latest)](https://musyn.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/musyn.svg)](https://pypi.org/project/musyn/)
[![Python versions](https://img.shields.io/pypi/pyversions/musyn.svg)](https://pypi.org/project/musyn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Python package for muscle synergy analysis from surface EMG (sEMG). Implements
three peer-reviewed algorithms with high-performance backends, plus standard
preprocessing utilities.

**Full documentation: [musyn.readthedocs.io](https://musyn.readthedocs.io)**
— installation, a user guide for each algorithm, the complete API reference,
and annotated examples. This README covers the same ground more tersely.

## Algorithms

| # | Algorithm | Paper | Performance |
|---|-----------|-------|-------------|
| 1 | Adaptive envelope extraction | Ranaldi et al. 2018 | Cython / Numba / NumPy |
| 2 | NMF synergy extraction | Soomro et al. 2018 | BLAS + fused Cython / Numba / NumPy kernel |
| 3 | AIC synergy number selection | Ranaldi et al. 2021 | Parallel (k, run) sweep, batched wavelet DoF |

The synergy-number criterion works with or without cycle events: without
them it segments the signal by itself (random windows of one period, or
multiscale windows for non-cyclic tasks). The original event-based criterion
of the 2021 paper is kept as `musyn.select_synergy_number_legacy`.

**New users: start from the [usage guide](docs/user_guide/usage.md).**

## Installation

```bash
pip install musyn                  # core (envelope + NMF; AIC methods 'vaf'/'r2'/'plateau'/'surrogate')
pip install musyn[wavelet]         # + PyWavelets, for AIC methods 'min'/'der'/'firstpeak'/'lastpeak' (default method='min')
pip install musyn[ecg]             # + ECG removal (requires scikit-learn)
pip install musyn[jit]             # + Numba JIT backend (envelope, NMF kernel)
pip install musyn[plot]            # + matplotlib for examples
pip install musyn[all]             # everything + dev tools
```

Only `numpy`, `scipy`, and `joblib` are hard dependencies — everything else
above is an optional extra. Since `select_synergy_number`'s default
`method='min'` needs a wavelet-based AIC curve, most users will want
`musyn[wavelet]`.

A C compiler is required to build the Cython extensions (adaptive envelope loop,
100–500×; NMF update kernel, ~4×). If unavailable, or if a compilation fails,
the package installs without them and falls back to Numba JIT or NumPy, with
the same results.

---

## Quick Start

```python
import numpy as np
import musyn
from musyn.preprocessing import condition_emg, linear_envelope

# --- Preprocessing (raw EMG, shape (n_samples, n_channels)) ---
emg_clean = condition_emg(raw_emg, fs=2000.0)             # bandpass + notch
envelope  = linear_envelope(emg_clean, fs=2000.0)         # rectify + lowpass

# or, for adaptive envelope (Ranaldi 2018):
envelope_adaptive = musyn.extract_envelope(raw_emg.T, fs=2000.0)  # (M,N) → (M,N)

# --- Synergy number selection (Ranaldi 2021) ---
# envelope for analysis: shape (n_muscles, n_samples)
D = envelope.T                         # (n_muscles, n_samples)
k = musyn.select_synergy_number(D, events=[0, 1200, 2400, 3600])  # with cycle events
k = musyn.select_synergy_number(D)                                 # without: automatic
k = musyn.select_synergy_number_legacy(D, events=[0, 1200, 2400, 3600])  # 2021 criterion as published

# --- Synergy extraction (Soomro 2018) ---
W, C, info = musyn.extract_synergies(D, n_synergies=k)

# --- Quality metrics ---
print(f"VAF  = {musyn.vaf(D, W, C):.3f}")
print(f"R²   = {musyn.r_squared(D, W, C):.3f}")
```

---

## API Reference

### musyn.extract_envelope

```python
envelope = musyn.extract_envelope(signal, fs=1000.0)
```

Adaptive sEMG envelope extraction (Ranaldi et al. 2018). Uses an AR(12)
prewhitening step followed by an adaptive window ν-order detector.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `signal` | array (N,) or (M, N) | — | Raw sEMG, 1-D or multi-channel |
| `fs` | float | — | Sampling frequency in Hz |
| `alpha` | float | 1.0 | Shape parameter |
| `nu` | int | 2 | Detection order |
| `n_jobs` | int | -1 | Parallel channels (-1 = all CPUs) |

Returns `envelope` with the same shape as `signal`, and an `info` dict
reporting the active backend (`'cython'`, `'numba'`, or `'numpy'`).

---

### musyn.extract_synergies

```python
W, C, info = musyn.extract_synergies(envelope, n_synergies=4)
```

NMF-based muscle synergy extraction (Soomro et al. 2018).

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `envelope` | array (M, N) | — | Non-negative envelope matrix |
| `n_synergies` | int | — | Number of synergies k |
| `init` | str | `'rand'` | Initialisation: `'rand'`, `'nsvd'`, `'sparse'`. The defaults reproduce the NMF of the reference MATLAB code: `'rand'` = `nnmf` ('mult', 10 replicates, MaxIter 1000, TolFun/TolX 1e-4); `'sparse'` = `NN_mat_fact_sparse.m` |
| `n_runs` | int | 10 | NMF restarts (best solution returned) |
| `max_iter` | int | None | Max iterations; None = 1000 for `'rand'`, 100000 for `'sparse'`/`'nsvd'` |
| `tol` | float | None | Convergence tolerance; None = 1e-4 for `'rand'`, 1e-5 for `'sparse'`/`'nsvd'` |

Returns:
- `W`: synergy matrix, shape (M, k)
- `C`: activation matrix, shape (k, N)
- `info`: dict with `'vaf'`, `'r_squared'`, `'n_iter'`, `'converged'`

---

### musyn.select_synergy_number

```python
k = musyn.select_synergy_number(envelope, events=[0, 1200, 2400])
```

AIC-based synergy number selection (Ranaldi et al. 2021).

**AIC formula:**

```
AIC(k) = L(k) + 2·k·N_M + 2·Σᵢ DoFᵢ(k)
```

where `L(k)` is the per-channel squared reconstruction error normalised by
signal variance + per-channel reconstruction noise, and `DoFᵢ` is the
Daubechies-5 wavelet-based effective degrees of freedom for synergy i.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `M_matrix` | array (M, N) | — | Envelope matrix |
| `k_range` | range or list | `range(1, M+1)` | Synergy counts to evaluate |
| `method` | str | `'min'` | Selection criterion (see table below) |
| `events` | array-like of int | None | Cycle-boundary indices; used whenever given |
| `segmentation` | str | `'auto'` | `'events'`, `'random'`, `'multiscale'` or `'auto'` (events if given, else periodic → `'random'`, non-periodic → `'multiscale'`) |
| `dof_fit` | str | None (`'auto'` sets it) | `None` per-k DoF; `'linear'` line in k; `'data'` slope from the rows of M |
| `dof_k` | list of int | None | With `'linear'`: compute the DoF only at these k |
| `n_bags` | int | 5 | Window draws on the same NMF (random/multiscale); `k_opt` = most frequent k |
| `period`, `n_windows`, `coverage`, `window_placement`, `snap_to_minima`, `window_jitter`, `pow2_length` | | | Window options, see the docstring |
| `likelihood` | str | `'reference'` | Noise model: `'reference'` (MATLAB code), `'paper'`, `'legacy'` |
| `neff` | bool | False | Scale the likelihood by N_eff/N of the residuals |
| `early_stop` | int | None (off) | Stop the k sweep after this many consecutive AIC increases |
| `n_runs` | int | 10 | NMF restarts per k |
| `init` | str | `'rand'` | NMF init: `'rand'` (MATLAB nnmf), `'sparse'`, `'nsvd'` |
| `wavelet` | str | `'db5'` | Wavelet for DoF estimation |
| `n_jobs` | int | -1 | Parallel jobs; results do not depend on it |
| `return_full` | bool | False | Return full result dict |
| `seed` | int | None | Random seed (NMF starts and windows) |

`musyn.select_synergy_number_legacy` has the original signature (up to
`sdn_c`) and gives the 2021 criterion exactly: per-k DoF on the `events`
cycles (whole signal without events), no windows, no fit, no bagging. It is
`select_synergy_number(..., segmentation='events', dof_fit=None, n_bags=1)`.

#### Selection methods

| `method` | Input | Description |
|----------|-------|-------------|
| `'min'` | AIC curve | Global minimum (default, paper recommendation) |
| `'der'` | AIC curve | First stationary point of normalised derivative |
| `'firstpeak'` | AIC curve | First local minimum |
| `'lastpeak'` | AIC curve | Last local minimum |
| `'vaf'` | solutions | First k where VAF ≥ 0.97 |
| `'r2'` | solutions | First k where R² ≥ 0.95 |
| `'plateau'` | solutions | First k where ΔVAF ≤ 5% (N_5%) |
| `'surrogate'` | solutions | Surrogate-data baseline comparison (N_SURR) |

When `return_full=True`, returns a dict with keys `k_opt`, `aic_values`,
`k_range`, `solutions`, `method`, `segmentation`; with windows also `period`,
`windows`, and with bagging `k_counts`, `aic_bags`, `akaike_weights`
(`aic_values` is then the mean curve); with `early_stop` also `early_stop`.

---

### musyn.preprocessing

Standard sEMG preprocessing utilities. All functions use (n_samples, n_channels)
layout (rows = time).

```python
from musyn.preprocessing import (
    condition_emg,
    linear_envelope,
    remove_ecg_scica,
    segment_envelope,
    time_normalize_envelope,
    normalize_envelope,
)
```

#### condition_emg

```python
emg_clean = condition_emg(data, fs, ecg_channels=None, l_qrs=0.004)
```

Bandpass filter [20–450 Hz] + notch filters at 50–400 Hz harmonics (8 harmonics,
±0.5 Hz each), followed by optional per-channel ECG removal via SC-ICA.

| Argument | Default | Description |
|----------|---------|-------------|
| `ecg_channels` | `None` | List of channel indices for ECG removal |
| `l_qrs` | 0.004 s | QRS duration for ICA embedding window |

#### linear_envelope

```python
env = linear_envelope(data, fs, fc=2.0)
```

Full-wave rectification + 3rd-order Butterworth low-pass at `fc` Hz. Use
`musyn.extract_envelope` for the adaptive algorithm.

#### remove_ecg_scica

```python
clean = remove_ecg_scica(signal, fs=1000, embedding_dim=40)
```

Single-channel ICA ECG removal for a 1-D signal. Uses time-delay (Hankel)
embedding, FastICA decomposition, kurtosis-based ECG component identification,
and diagonal-averaging reconstruction. Requires `scikit-learn`.

Rule of thumb: `embedding_dim / fs` should cover one QRS complex (4–20 ms).

#### segment_envelope

```python
segments, maxima = segment_envelope(data, events, delay_on=500, delay_off=500)
```

Concatenate envelope segments around (start, stop) event pairs with optional
pre/post padding. Returns concatenated array and per-trial maxima.

#### time_normalize_envelope

```python
data_norm, maxima, boundaries = time_normalize_envelope(
    data, events, n_samples=100, delay_on=500, delay_off=500
)
```

Interpolate each trial to a fixed number of samples, enabling cross-trial
averaging for variable-duration movements.

#### normalize_envelope

```python
env_norm = normalize_envelope(env, maxima, percentile=80, floor=1e-4)
```

Amplitude-normalise by the 80th percentile of per-trial maxima. Floors values
at `1e-4` to avoid numerical issues with log-based computations.

---

### Quality metrics

```python
vaf_val = musyn.vaf(D, W, C)          # Variance Accounted For
r2_val  = musyn.r_squared(D, W, C)    # Mean per-channel R²
qr      = musyn.quality_ratio(W, W_ref)  # Synergy quality ratio (0–1)
```

---

## Performance

### Adaptive envelope (hot loop)

| Backend | Speedup | How to get it |
|---------|---------|---------------|
| Cython C extension | 100–500× | C compiler at `pip install` |
| Numba JIT | 100–200× | `pip install musyn[jit]` |
| NumPy vectorized | 5–20× | always available |

The active backend is reported in the `info` dict returned by `extract_envelope`.

### NMF and AIC

- The element-wise part of the multiplicative updates runs in one fused
  kernel (Cython > Numba > NumPy; `MUSYN_NMF_BACKEND` forces one); the
  matrix products stay in BLAS. All backends give bit-identical results.
- Wavelet DoF: all rows and equal-length segments are transformed together
  (~13× per call), with the resampling filter cached.
- Speed changes are checked against the tag `ref/pre-optimization` with
  `benchmarks/reference.py` (all outputs bit-identical; 237 s → 27 s on the
  benchmark set, see `benchmarks/README.md`).

### Parallelism

- Multi-channel envelope: `joblib.Parallel(n_jobs=-1)` over channels.
- Synergy selection: every (k, NMF run) pair and the DoF of all k and window
  draws in one `joblib` pool. Results do not depend on `n_jobs`; with
  `n_jobs=1` BLAS runs on one thread, as in the workers.
- The first parallel call of a session starts the workers (a few seconds).

---

## Package structure

```
src/musyn/
  envelope/           Algorithm 1 — adaptive sEMG envelope
    _loop.pyx           Cython C extension (primary backend)
    _numba_loop.py      Numba JIT fallback
    _numpy_loop.py      NumPy fallback (always available)
    prewhiten.py        AR(12) Yule-Walker prewhitening
    detection.py        nu-order detector, window initialisation
    adaptive.py         backend dispatcher + iterative loop
    api.py              extract_envelope()

  decomposition/      Algorithm 2 — NMF synergy extraction
    init_strategies.py  RAND / NSVD / SPARSE initialisation
    updates.py          multiplicative update rules
    _nmf_loop.pyx       fused update kernel (Cython)
    _nmf_kernels.py     kernel dispatcher, Numba and NumPy versions
    nnmf.py             NMF loop + multi-run (run plan, parallel-safe)
    api.py              extract_synergies()

  selection/          Algorithm 3 — AIC synergy number selection
    noise.py            noise estimation utilities (MAD + SDN)
    wavelet_dof.py      Daubechies-5 DWT effective DoF (PyWavelets)
    segmentation.py     periodicity, random / multiscale windows
    aic.py              likelihood + AIC per k (parallel), DoF fits
    criteria.py         8 selection criteria
    api.py              select_synergy_number()
    legacy.py           select_synergy_number_legacy() (2021 criterion)

  preprocessing/      sEMG signal conditioning
    filtering.py        condition_emg(), linear_envelope()
    ecg.py              remove_ecg_scica() (SC-ICA, requires sklearn)
    segmentation.py     segment / time-normalise / amplitude-normalise

  metrics/quality.py  QR, VAF, R², cosine_similarity
  io/                 load_csv / load_mat / load_npz / save_npz
  utils/              validation, Numba support, BLAS threading, type aliases

tests/                pytest suite
benchmarks/           reference outputs and speed check
examples/             standalone scripts + synthetic sample data
```

---

## Development

```bash
# Install in editable mode (builds Cython extension if possible)
pip install -e ".[all]"

# Generate synthetic sample data (run once)
python examples/generate_sample_data.py

# Run tests
pytest tests/

# Run examples
python examples/01_basic_envelope.py
python examples/03_synergy_number_selection.py

# Rebuild the C extensions in place (Windows: from PowerShell, MSVC needed)
python setup.py build_ext --inplace

# Check that a speed change leaves every result unchanged (see benchmarks/README.md)
python benchmarks/reference.py check
```

---

## MATLAB equivalences

| MATLAB (SmRanaldi repos) | musyn |
|--------------------------|-------|
| `loopFunction.c` (MEX) | `envelope/_loop.pyx` (Cython) |
| `posAutoCorr.c` (MEX) | `scipy.signal.correlate` |
| `whiteningSignal.c` (MEX) | `scipy.linalg.solve_toeplitz` + `scipy.signal.lfilter` |
| `chiTable.mat` (17 MB) | `scipy.stats.chi2.ppf` (exact, no file) |
| `DoFWaveletEvents.m` | `selection/wavelet_dof.py` |
| `findNSynAIC.m` | `selection/criteria.py` |
| `nSyn5Perc.m` | `criteria.select_plateau` |
| `nSynRand.m` | `criteria.select_surrogate` |
| `loopFunction.c` / SC-ICA | `preprocessing/ecg.py` |

---

## References

- Ranaldi S, De Marchis C, Conforto S (2018) *An automatic, adaptive,
  information-based algorithm for the extraction of the sEMG envelope.*
  J Electromyogr Kinesiol.
- Soomro MH, Conforto S, Giunta G, Ranaldi S, De Marchis C (2018)
  *Comparison of Initialization Techniques for the Accurate Extraction of
  Muscle Synergies from Myoelectric Signals via Nonnegative Matrix
  Factorization.*
  Applied Bionics and Biomechanics.
- Ranaldi S, De Marchis C, Severini G, Conforto S (2021)
  *An Objective, Information-Based Approach for Selecting the Number of
  Muscle Synergies to be Extracted via Non-Negative Matrix Factorization.*
  IEEE Trans Neural Syst Rehabil Eng.

If musyn contributes to your research, please cite it — see
[`CITATION.cff`](CITATION.cff) (also used by GitHub's "Cite this repository"
button).

## Contributing

Bug reports, feature requests, and pull requests are welcome — see
[`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, test conventions
(synthetic data only — no real subject EMG), and code style. This project
follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

## License

MIT © Simone Ranaldi
