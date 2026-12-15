# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Performance (results unchanged, bit for bit)
- Speed work on top of tag `ref/pre-optimization`; `benchmarks/reference.py`
  checks every output (k, AIC curves, bags, DoF, likelihoods, W, C) against
  that tag on fixed-seed data (`benchmarks/datasets.py`).
- Wavelet DoF: rows and equal-length segments transformed together, the
  `resample_poly` filter cached, periodogram with the same `scipy.fft`
  operations, approximation spectrum only at the selected level
  (`row_dofs`, `row_dofs_batch`, `total_dofs`); about 13x per call.
- NMF: the element-wise steps of the multiplicative updates fused in a kernel
  (`decomposition/_nmf_loop.pyx`, Cython > Numba > NumPy as for the envelope;
  `MUSYN_NMF_BACKEND` forces one); matrix products unchanged (BLAS).
- Parallelism: all (k, run) NMF starts in one joblib pool
  (`aic.nmf_solutions`, `run_nnmf_multi(n_jobs=…)`), DoF of all k and of
  all window draws computed in parallel; reductions keep the original order.
- Numba and `scipy.stats` imported only when needed (faster worker start-up).
- `setup.py` skips an extension that fails to compile instead of failing.
- With `n_jobs=1`, BLAS runs on one thread (threadpoolctl), as in the joblib
  workers: faster on these small matrices, and n_jobs=1 gives the same bits
  as n_jobs>1 (`musyn.utils.parallel`).

### Added
- `musyn.select_synergy_number_legacy`: the 2021 criterion exactly as
  published (event-based per-k DoF, whole signal without events, no windows,
  no DoF fit, no bagging), with the original signature; bit-identical to
  `select_synergy_number` on main before the event-free extensions.
- Usage guide (`docs/user_guide/usage.md`); README, user guide, API pages
  updated for segmentation, DoF fits, bagging, early stop, legacy criterion
  and the compiled NMF kernel.
- `select_synergy_number(early_stop=s)`: optional early stop of the AIC sweep
  after s consecutive increases (k computed in increasing order, s + 1 at a
  time; same NMF per k). Off by default (`None`): the full k_range, as in the
  reference code.

### Added
- Event-free segmentation for the wavelet DoF (`musyn.selection.segmentation`):
  `estimate_period` (fundamental period from the autocorrelation),
  `random_windows` (K windows of one period ±20%, random starts) and
  `n_windows_for_coverage`. `compute_wavelet_dof`, `compute_total_dof`,
  `compute_aic_for_k` and `aic_curve` accept `windows`; the DoF is estimated
  as N · Σ DoF_w / Σ L_w. `select_synergy_number(segmentation='random',
  n_windows=…, coverage=…, period=…)`. With events, the
  default (`segmentation='auto'`) uses them, as in the reference code.
- `random_windows(placement='stratified')` (evenly spaced starts, one random
  offset) and `snap_to_minima=True` (boundaries at minima of the summed
  envelope, `snap_windows`); `select_synergy_number(window_placement=…,
  snap_to_minima=…)`.
- Linear DoF fit across k: `aic_curve(dof_fit='linear', dof_k=[…])`,
  `fit_dof_linear`, `select_synergy_number(dof_fit=…, dof_k=…)`. With `dof_k`
  the DoF is computed only at those k. Default `dof_fit=None` (reference code).
- `dof_fit='data'` (slope b from the DoF of the rows of M, penalty 2k(N_M + b));
  `neff=True` (likelihood scaled by the residuals' N_eff/N from the
  autocorrelation, `effective_sample_fraction`); `random_windows(pow2=True)`
  and `window_jitter`; `n_bags` (repeated window draws: `k_counts`,
  `akaike_weights`; 5 draws by default with `segmentation='random'`).
- `segmentation='auto'` (new default of `select_synergy_number`): events
  when given; without events, `periodicity` (period, autocorrelation peak,
  agreement across muscles) decides between one-period random windows
  (stratified, snapped to minima, `dof_fit='linear'`) and
  `segmentation='multiscale'` (`multiscale_windows`: random windows of
  log-uniform random length, `dof_fit='data'`) for signals with no period.
  Options set by the caller are kept. The result reports `segmentation` and
  `periodicity`.

### Changed
- NMF defaults now reproduce the NMF used by the reference code for the
  simulations of Ranaldi et al. (2021) (`synergiesAICWavelet.m`, init
  'rand'): MATLAB `nnmf` with the multiplicative algorithm, 10 replicates,
  MaxIter 1000, TolFun 1e-4, TolX 1e-4. `init` defaults to `'rand'` and
  `n_runs` to 10 in `extract_synergies`, `select_synergy_number`,
  `aic_curve`, `run_nnmf` and `run_nnmf_multi` (were `'sparse'`, and 5 runs
  for the AIC). The 'rand' path follows `nnmf` exactly (checked against
  MATLAB R2026a to 1e-14): updates with max(0, ·) and eps(numerator), stop
  on TolX (largest relative change of W or C) or TolFun (decrease of the
  RMS residual ≤ TolFun·max(1, previous)), output rescaled to unit-norm
  rows of C and sorted by decreasing ‖W_i‖², and first replicate started
  from the exact factorisation when k equals the rows or columns of D.
  `init='sparse'` keeps the `NN_mat_fact_sparse.m` rule. `max_iter` and
  `tol` default to None (the reference value for the chosen init); new
  arguments `stop` ('delta' | 'window'), `tol_x`, `W0`, `C0`.

### Fixed
- Wavelet DoF (`selection/wavelet_dof.py`) now returns the same values as
  `DoFWaveletEvents.m` (NSyn_Criteria v2.0), checked against MATLAB R2026a:
  n = floor(log2 N) DWT levels (was n − 1); decorrelation threshold
  −0.05·max|diff(cpCD)| (was the mean); NaN correlations ignored as MATLAB
  `max` does (a NaN made the threshold NaN and sent every such cycle to the
  deepest level, the smallest DoF); polyphase resampling as MATLAB
  `resample` (was FFT). The old code gave on average 38% less DoF than the
  reference on simulated data, which changed the selected k in 1 case out
  of 3.
- NMF follows `NN_mat_fact_sparse.m`: C (H) is updated before W, and the
  run stops when ||D − WC||_F changes by less than 1e-5 (absolute) over a
  window of 30 iterations, up to 100000 iterations (was a per-iteration
  relative change < 1e-4 and at most 1000 iterations, which stopped after
  ~400 iterations against ~4500 in MATLAB). The error is computed from the
  products already formed by the updates, without rebuilding D − WC.
- Sparse NMF initialisation puts the peaks of the k columns of W on
  distinct muscles when k ≤ M (randperm in the reference code).
- AIC likelihood now follows Ranaldi et al. (2021) and the MATLAB reference
  code (NSyn_Criteria v2.0): σ²_ij = var(M) + σ²_SDN with the
  signal-dependent-noise term of `noiseHVar.m`. The previous formula,
  var(M) + std(rec_i), mixed a variance with a standard deviation, so the
  selected number of synergies depended on the envelope amplitude scale
  (e.g. examples/04_full_pipeline.py picked k = 1 instead of the true 3).
- Adaptive envelope: the envelope is normalised by E|n|^ν (= 1 for ν = 2)
  as in Eq. 3.8 of Ranaldi et al. (2018), not by E|n| (removes a constant
  ×(π/2)^(1/4) ≈ 1.12 gain), and f(α,ν) uses the Gaussian value
  (0.5 for α = 1, ν = 2) instead of (π−1)/(αν)² = 0.535 (≈1.4% shorter
  windows). Both changes apply to the NumPy, Numba and Cython backends.

- Adaptive envelope: the Cython, Numba and NumPy backends now run one
  algorithm and agree to floating-point precision (tested). Changes made to
  follow Ranaldi et al. (2018):
  - convergence uses the exact entropy of χ²(M_k), not log(M_k) (Cython,
    Numba), and a converged sample keeps its iteration-h estimate (NumPy
    kept h+1);
  - the loop runs until every sample meets the entropy rule
    (`convergence_threshold` default 1.0, was 0.95);
  - derivatives a_k, b_k are the exact least-squares parabola fit of
    Appendix B, with offsets j measured from sample k (the port was off by
    one sample, and its b_k denominator had a sign error that more than
    doubled the curvature estimate);
  - window length M_k = (4 w_k² f / (B_k + ½(αν−1)A_k²/w_k)²)^(1/5), from
    setting Eq. 7.16 to zero (the port had a factor 16 and (αν−1) instead
    of ½(αν−1)); M_k no longer depends on the signal amplitude.
  On the paper's W2 test waveform at 20 dB SNR the median FVU drops from
  0.066 to 0.034.

### Added
- `select_synergy_number(..., likelihood=...)`: `'reference'` (default,
  MATLAB code behind the paper), `'paper'` (Eqs. 7-8 as printed: c·S̄ with
  S̄ smoothed over 1/f_peak), `'legacy'` (pre-fix behaviour, to reproduce
  old results).
- `noise.reference_sdn_variance`, `noise.peak_period_samples`,
  `noise.paper_sdn_variance`.
- Tests for likelihood scale invariance and envelope constants.

## [0.1.0] - 2026-09-30

### Added
- Initial package structure (src-layout)
- Algorithm 1: adaptive sEMG envelope extraction (Ranaldi et al. 2018)
  - AR(12) Yule-Walker prewhitening
  - Nu-order detection
  - Adaptive iterative loop with entropy convergence
  - Cython C extension for hot loop (primary backend)
  - Numba JIT fallback
  - NumPy vectorized fallback
- Algorithm 2: NMF muscle synergy extraction (Soomro et al. 2018)
  - RAND, NSVD, SPARSE initialization strategies
  - Multiplicative update rules
  - Multi-run with joblib parallelism
- Algorithm 3: AIC-based synergy number selection (Ranaldi et al. 2021)
  - Signal-dependent noise estimation
  - Daubechies-5 wavelet DoF calculation
  - Modified log-likelihood with SDN correction
  - Eight selection criteria (min, der, firstpeak, lastpeak, VAF, R², plateau, surrogate)
- `preprocessing` subpackage for general sEMG conditioning, independent of
  the three papers above: `condition_emg` (bandpass + mains-hum notch),
  `linear_envelope`, `remove_ecg_scica` (single-channel SC-ICA ECG removal),
  `segment_envelope`, `time_normalize_envelope`, `normalize_envelope`
- I/O: load/save CSV, MAT, NPZ formats
- Metrics: QR, VAF, R², cosine similarity
- Example scripts (01–04) and synthetic sample-data generator
- pytest test suite
- Sphinx documentation site (`docs/`), published to Read the Docs
- `CONTRIBUTING.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`
- GitHub Actions CI (test matrix) and PyPI publish workflow
- PEP 561 `py.typed` marker

### Changed
- `condition_emg`'s bandpass (default 20–450 Hz) and mains-hum notch
  (default 50 Hz × 8 harmonics) stages are now individually configurable via
  `apply_bandpass` / `bandpass_range` / `apply_notch` /
  `notch_fundamental_hz` / `notch_harmonics`, instead of being hardcoded on.
  Defaults reproduce the original fixed behavior exactly.
- `PyWavelets` moved from a hard runtime dependency to the optional
  `wavelet` extra (`pip install musyn[wavelet]`), matching the fact that
  only the AIC-curve-based selection methods (`'min'`, `'der'`,
  `'firstpeak'`, `'lastpeak'`) touch `wavelet_dof.py` — `'vaf'`, `'r2'`,
  `'plateau'`, and `'surrogate'` never import it.

### Performance
- `select_synergy_number` now skips the wavelet-based DoF computation
  (`compute_total_dof`, one call per `k` in `k_range`) entirely when
  `method` is `'vaf'`, `'r2'`, `'plateau'`, or `'surrogate'`, since those
  criteria only read the NMF `solutions`, never `aic_values`. Previously
  this was computed unconditionally regardless of `method`.
  `return_full=True` now returns `aic_values=None` for these four methods.

### Fixed
- Corrected the author lists for the Soomro et al. (2018) and Ranaldi et
  al. (2021) paper citations (`CITATION.cff`, `README.md`, docs, and the
  `extract_synergies`/`select_synergy_number` docstrings), which had
  fabricated/incorrect co-authors and a wrong author order. Verified
  against CrossRef, PubMed, and the authors' institutional page.
