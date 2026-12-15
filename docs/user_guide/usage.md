# Usage guide

A practical walkthrough of a synergy analysis with musyn: from raw sEMG to
the number of synergies, the synergies themselves and their quality, with
and without cycle events. The other pages of this guide explain each
algorithm in depth; this one tells you which call to make and why.

## 1. Install

```bash
pip install "musyn[wavelet]"        # what most analyses need
pip install "musyn[wavelet,jit]"    # + Numba, if you have no C compiler
```

`[wavelet]` (PyWavelets) is required by the AIC criterion
(`method='min'`, the default). With a C compiler the compiled backends are
built at install time; without one musyn falls back to Numba or NumPy and
gives the same numbers, only slower. Check what is active with:

```python
import musyn
from musyn.decomposition import _nmf_kernels
from musyn.envelope import adaptive
print(musyn.__version__, adaptive.backend(), _nmf_kernels.BACKEND)
```

## 2. Data layout

| Object | Shape | Rows |
|--------|-------|------|
| raw EMG for `musyn.preprocessing` | `(n_samples, n_channels)` | time |
| envelopes for synergy analysis (`M`, `D`) | `(n_muscles, n_samples)` | muscles |
| synergy weights `W` | `(n_muscles, k)` | muscles |
| activations `C` | `(k, n_samples)` | synergies |

Envelopes must be non-negative. Normalise each muscle to its own peak (or a
reference contraction) before the synergy analysis, so that loud muscles do
not dominate the factorization:

```python
M = M / M.max(axis=1, keepdims=True)
```

## 3. From raw EMG to envelopes

```python
from musyn.preprocessing import condition_emg, linear_envelope

emg = condition_emg(raw_emg, fs=2000.0)        # 20-450 Hz band-pass + 50 Hz notch
env = linear_envelope(emg, fs=2000.0, fc=2.0)  # rectify + 2 Hz low-pass
M = env.T                                      # (n_muscles, n_samples)
```

or the adaptive envelope of Ranaldi et al. (2018), which needs no cut-off
frequency:

```python
M = musyn.extract_envelope(emg.T, fs=2000.0)   # (n_muscles, n_samples)
```

Down-sampling the envelopes (e.g. to 100-200 Hz) before the synergy analysis
does not change their content and makes everything faster.

## 4. Choose the number of synergies

### With cycle events (recommended when you have them)

`events` are the sample indices of the cycle boundaries (heel strikes,
movement onsets, crank top dead centre...), including the end of the last
cycle:

```python
events = [0, 1210, 2390, 3620, 4800]
k = musyn.select_synergy_number(M, events=events)
```

The wavelet degrees of freedom of each activation are computed cycle by
cycle and summed, as in the paper.

### Without events

Just leave them out. With the default `segmentation='auto'` musyn checks
whether the signal is periodic and segments it by itself:

```python
res = musyn.select_synergy_number(M, return_full=True)
res["k_opt"]           # chosen k
res["segmentation"]    # 'random' (cyclic task) or 'multiscale' (non-cyclic)
res["period"]          # estimated cycle length, samples ('random')
res["k_counts"]        # votes of the 5 window draws, e.g. {4: 5}
```

- **Cyclic task** → `'random'`: windows of one estimated period, evenly
  spread, cut at minima of the summed envelope; the DoF is smoothed by a line
  in k (`dof_fit='linear'`).
- **Non-cyclic task** → `'multiscale'`: windows of random length; the DoF
  slope is taken from the envelopes themselves (`dof_fit='data'`).

The window draw is repeated `n_bags=5` times on the same factorizations and
`k_opt` is the most frequent answer. A unanimous vote (`k_counts` with one
key) is a sign of a reliable choice; a split vote means the AIC minimum is
shallow and the choice should be checked (e.g. with VAF, step 6).

If you know the cycle length but not the boundaries, give it:
`select_synergy_number(M, period=1200)`.

### The legacy criterion (2021 paper, as published)

To reproduce published or older results exactly, use the original
event-based criterion, kept unchanged:

```python
k = musyn.select_synergy_number_legacy(M, events=events)
```

It is `select_synergy_number(..., segmentation='events', dof_fit=None,
n_bags=1)`: per-k DoF on the event cycles (whole signal without events), no
windows, no fit across k, no window draws.

### Other criteria

`method=` picks the rule applied to the curve (`'min'`, the default and the
paper's choice; `'der'`, `'firstpeak'`, `'lastpeak'`) or replaces the AIC by
a VAF-based rule (`'vaf'`, `'r2'`, `'plateau'`, `'surrogate'`, which need no
wavelet DoF). See {doc}`selection`.

### Look at the curve

```python
import matplotlib.pyplot as plt
res = musyn.select_synergy_number(M, events=events, return_full=True)
plt.plot(res["k_range"], res["aic_values"], "o-")
plt.axvline(res["k_opt"], ls="--")
plt.xlabel("k"); plt.ylabel("AIC")
```

A clear minimum is a good sign. A curve that only decreases means the DoF
penalty is too weak (typically: no events and segmentation forced to
`'events'`); one that only increases means `k=1` explains the data.

## 5. Extract the synergies

```python
W, C, info = musyn.extract_synergies(M, n_synergies=k, seed=0)
```

You can also reuse the factorization computed during the selection, which
saves time and is exactly the same NMF (10 restarts, best kept):

```python
W, C = res["solutions"][res["k_range"].index(res["k_opt"])]
```

Note that `extract_synergies` normalises each column of `W`
(`normalize_W=True`), while the solutions of the selection keep the NMF
scaling (unit-norm rows of `C`); `W @ C` is the same.

## 6. Check the quality

```python
musyn.vaf(M, W, C)          # global variance accounted for
musyn.r_squared(M, W, C)    # mean per-muscle R²
musyn.quality_ratio(W, W_true)  # only with a known ground truth
```

## 7. Speed and reproducibility

- **Seeds.** `seed=` fixes the NMF restarts and the windows: the same seed
  gives the same result on any machine with the same libraries, whatever
  `n_jobs`.
- **Parallelism.** `n_jobs=-1` (default) uses all cores. The first parallel
  call of a Python session takes a few seconds to start the workers; run
  many subjects in one session to pay it once. With `n_jobs=1` BLAS runs on
  one thread.
- **Fewer computations.** Narrow `k_range`; with `dof_fit='linear'` pass
  `dof_k=[1, 3, 5, 7]` to compute the DoF only at a few k.
- **Early stopping (optional, off by default).** `early_stop=2` computes the
  k in increasing order and stops after two consecutive AIC increases. The
  factorization of each computed k is the same as in the full sweep.

```python
k = musyn.select_synergy_number(M, events=events, k_range=range(1, 9),
                                early_stop=2, seed=0)
```

## 8. A complete script

```python
import numpy as np
import musyn
from musyn.preprocessing import condition_emg, linear_envelope

fs = 2000.0
emg = condition_emg(raw_emg, fs=fs)                 # (n_samples, n_channels)
M = linear_envelope(emg, fs=fs).T                    # (n_muscles, n_samples)
M = M[:, ::20]                                       # 100 Hz is enough
events = np.asarray(cycle_onsets_samples) // 20      # same down-sampling
M = M / M.max(axis=1, keepdims=True)

res = musyn.select_synergy_number(M, events=events, seed=0, return_full=True)
k = res["k_opt"]
W, C = res["solutions"][res["k_range"].index(k)]
print(f"k = {k}, VAF = {musyn.vaf(M, W, C):.3f}")
```

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `ImportError: PyWavelets` | `pip install "musyn[wavelet]"`, or use a VAF method |
| k = n_muscles, AIC always decreasing | DoF on the whole signal: pass `events` or keep `segmentation='auto'` |
| split `k_counts` | shallow minimum: inspect `aic_bags`, compare with VAF |
| slow first call | worker start-up, paid once per session |
| results differ from an old analysis | use `select_synergy_number_legacy` with the same `events`, `seed`, `n_runs` |
