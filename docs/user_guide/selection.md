# AIC-based synergy number selection

Implements Ranaldi, De Marchis, Severini & Conforto (2021), *"An Objective,
Information-Based Approach for Selecting the Number of Muscle Synergies to
be Extracted via Non-Negative Matrix Factorization"* (IEEE TNSRE) —
replacing `findNSynAIC.m`, `DoFWaveletEvents.m`, `nSyn5Perc.m`, and
`nSynRand.m` from
[SmRanaldi/NSyn_Criteria](https://github.com/SmRanaldi/NSyn_Criteria).

## The problem

NMF always reduces reconstruction error as `k` increases — at `k =
n_muscles` the fit is (trivially) near-perfect. Picking `k` by eye from a
VAF or R² curve is subjective and inconsistent across studies. This
algorithm instead builds an information-theoretic criterion that penalizes
model complexity, so the curve has a genuine minimum instead of monotonically
improving.

## The AIC formula

$$
\mathrm{AIC}(k) = L(k) + 2 k N_M + 2 \sum_i \mathrm{DoF}_i(k)
$$

Computed by {func}`musyn.selection.aic.compute_aic_for_k` for each `k`, this
combines three terms:

**1. Likelihood `L(k)`** ({func}`musyn.selection.aic.compute_likelihood`) —
squared reconstruction error normalized by the noise variance, i.e.
−2·log L for Gaussian noise (Ranaldi et al. 2021, Eqs. 4 and 8):

$$
L(k) = \sum_{i,t} \frac{(\hat{M}_{i,t} - M_{i,t})^2}{\sigma_M^2 + \sigma^2_{\mathrm{SDN},i,t}},
\qquad \sigma_M^2 = \operatorname{var}(M)
$$

The signal-dependent-noise term is chosen with `likelihood=`:

- `'reference'` (default) — as in the MATLAB code that produced the
  published results (`noiseHVar.m`): with unit-norm synergy vectors,
  $\sigma^2_{\mathrm{SDN},i} = \big(\sum_s W_{is}\,\operatorname{std}(W_s C_s)\big)^2$.
- `'paper'` — Eq. 7 as printed: $(c\,\bar S_{i,t})^2$, with $\bar S$ the
  envelope smoothed over $1/f_{\mathrm{peak}}$ and `sdn_c` = 0.175.
- `'legacy'` — the musyn ≤ 0.1 formula, var(M) + std($\hat M_i$). It adds a
  variance to a standard deviation, so the chosen `k` changes with the
  envelope amplitude scale; use it only to reproduce old results.

`'reference'` and `'paper'` are invariant to rescaling `M`.

**2. Parameter penalty `2 k N_M`** — the number of free parameters in `W`
grows linearly with `k` and the muscle count `N_M`; this term penalizes
larger `k` directly, the classic AIC complexity term.

**3. Wavelet degrees of freedom `DoF_i(k)`**
({func}`musyn.selection.wavelet_dof.compute_total_dof`) — rather than
counting `C`'s raw sample count as "free parameters" (which would
wildly overpenalize smooth activation signals), each synergy's activation
row is decomposed with a Daubechies-5 discrete wavelet transform, and an
*effective* number of degrees of freedom is estimated from how much of the
signal's energy survives at the decorrelation scale. A smoother activation
signal has fewer effective DoF than a noisy one of the same length.

## Segmenting the activations: events, windows, or neither

The wavelet DoF must be computed on segments of about one movement cycle:
on the whole signal as one block it is underestimated, the penalty is too
weak and `'min'` drifts toward too large a `k`. `segmentation=` chooses how
the segments are obtained:

| `segmentation` | Segments | When |
|----------------|----------|------|
| `'events'` | the cycles between your `events` (whole signal without events) | you know the cycle boundaries; the 2021 paper |
| `'random'` | windows of one period T0 (estimated from the autocorrelation, or `period=`), stratified, start/end at minima of the summed envelope | cyclic task, no events |
| `'multiscale'` | windows of random log-uniform length | non-cyclic task, no events |
| `'auto'` (default) | `'events'` if you pass events; else `'random'` when {func}`musyn.selection.segmentation.periodicity` finds a period, `'multiscale'` otherwise | always a safe choice |

```python
# Four movement cycles of 1200 samples each: the paper's criterion
k = musyn.select_synergy_number(envelope, events=[0, 1200, 2400, 3600, 4800])

# No events: musyn decides (result['segmentation'] tells what it chose)
res = musyn.select_synergy_number(envelope, return_full=True)
```

`events` are segment-boundary sample indices; DoF is computed independently
per segment and **summed**
({func}`musyn.selection.wavelet_dof.compute_wavelet_dof`). With windows the
DoF is rescaled to the signal length, N·Σ DoF_w / Σ L_w.

### DoF across k (`dof_fit`)

The total DoF grows about linearly with `k`; its per-k fluctuations are
estimation noise that can move the AIC minimum. `dof_fit=`:

- `None` — the DoF of each `k` (reference code, and the default with events);
- `'linear'` — DoF(k) replaced by its least-squares line in `k`
  ({func}`musyn.selection.aic.fit_dof_linear`); `dof_k=[...]` computes the DoF
  only at those `k` (faster). Default of `'auto'` → `'random'`;
- `'data'` — DoF(k) = k·b with b the mean DoF of the rows of M, no DoF of the
  activations at all. Default of `'auto'` → `'multiscale'`.

### Window draws (`n_bags`)

With windows, `n_bags` (default 5) repeats the window draw on the same NMF
solutions; `k_opt` is the most frequent choice and `return_full=True` adds
`k_counts` (a unanimous vote is a sign of a reliable choice), `aic_bags` and
`akaike_weights`. `aic_values` is then the mean curve.

### Early stopping (optional)

`early_stop=s` computes the `k` in increasing order and stops once the last
`s` AIC values each rose over the previous one (on every bag). The NMF of each
computed `k` is the one of the full sweep. It is **off by default**
(`early_stop=None`), so the whole `k_range` is evaluated as in the reference
code.

## The legacy criterion

{func}`musyn.select_synergy_number_legacy` is the criterion exactly as in the
2021 paper and in musyn before the event-free extensions: per-k DoF on the
`events` cycles (whole signal without events), no windows, no DoF fit, no
bagging. It has the original signature and is equivalent to
`select_synergy_number(..., segmentation='events', dof_fit=None, n_bags=1)`.
Use it to reproduce published or older results.

```python
k = musyn.select_synergy_number_legacy(envelope, events=events)
```

## Choosing a `method`

Eight criteria are available, split into two families:

**AIC-curve-based** (need `musyn[wavelet]`; build the full AIC curve above):

| `method` | Rule |
|----------|------|
| `'min'` (default) | Global minimum of the AIC curve — the paper's recommended criterion |
| `'der'` | First point where the normalized AIC derivative crosses a plateau threshold |
| `'firstpeak'` | First local minimum |
| `'lastpeak'` | Last local minimum |

**Solutions-based** (only need the NMF fits, not the AIC curve — work
without `musyn[wavelet]`, and are skipped entirely when not selected, see
below):

| `method` | Rule |
|----------|------|
| `'vaf'` | First `k` with global VAF ≥ 0.97 |
| `'r2'` | First `k` with mean per-channel R² ≥ 0.95 |
| `'plateau'` | First `k` where the VAF gain from `k` to `k+1` drops to ≤ 5% |
| `'surrogate'` | First `k` where the real VAF gain falls below 75% of the gain expected from column-shuffled (surrogate) data — a data-driven null baseline instead of a fixed threshold |

If you only ever use `'vaf'`, `'r2'`, `'plateau'`, or `'surrogate'`, you
don't need `musyn[wavelet]` at all: `select_synergy_number` detects this and
skips the wavelet DoF computation entirely (see the performance note below),
so `aic_values` comes back as `None` in the `return_full=True` result.

## Inspecting the full result

```python
result = musyn.select_synergy_number(envelope, events=events, return_full=True)
result["k_opt"]       # selected k
result["aic_values"]  # AIC per k, or None for solutions-based methods
result["k_range"]     # the k values evaluated
result["solutions"]   # list of (W, C) per k — reuse these, no need to re-run NMF
```

`result["solutions"]` lets you plot VAF/R² vs. `k` or inspect intermediate
fits without re-running {func}`musyn.extract_synergies`.

## Performance

Every `method` needs an NMF fit at each `k` in `k_range`
({func}`musyn.decomposition.nnmf.run_nnmf_multi`, `n_runs` restarts each).
All (k, run) pairs run in one `joblib` pool (`n_jobs`, default all cores),
and the DoF of all `k` and window draws are computed together, so the
result does not depend on `n_jobs`. The likelihood/DoF terms are computed only
for the four AIC-curve methods.

Ways to make a sweep faster, from free to approximate:

- keep `n_jobs=-1`; the first call of a session pays a few seconds to start
  the workers, later calls do not;
- narrow `k_range` if you have a prior expectation;
- `dof_fit='linear'` with `dof_k` (fewer DoF computations);
- `early_stop=2` (fewer `k`, off by default).

## Key parameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `method` | `'min'` | See table above |
| `k_range` | `range(1, n_muscles + 1)` | Narrow this to cut runtime if you have a prior expectation |
| `events` | `None` | Cycle boundaries; used whenever given |
| `segmentation` | `'auto'` | `'events'`, `'random'`, `'multiscale'`, `'auto'` |
| `dof_fit` / `dof_k` | `None` | Set by `'auto'` when there are no events |
| `n_bags` | 5 | Window draws (random/multiscale) |
| `early_stop` | `None` | Off; integer s stops after s AIC increases |
| `n_runs` | 10 | NMF restarts per `k` (MATLAB `nnmf` 'replicates', 10) |
| `wavelet` | `'db5'` | Daubechies-5, as in the paper |
