# Benchmarks: reference outputs and speed

Speed work must not change any result. The reference is the git tag
`ref/pre-optimization` (commit d39b7a9, branch `feat/random-segmentation`).

```powershell
# 1. reference outputs from the tagged code (in a separate worktree)
git worktree add --detach ..\musyn_ref ref/pre-optimization
copy benchmarks\*.py ..\musyn_ref\benchmarks\
$env:PYTHONPATH = "..\musyn_ref\src"; py ..\musyn_ref\benchmarks\reference.py save --ref benchmarks\reference\ref.pkl; Remove-Item Env:PYTHONPATH
# 2. current code against it
py benchmarks\reference.py check            # parallel (n_jobs=-1)
py benchmarks\reference.py check --n-jobs 1 # sequential
```

`check` exits 0 only if every chosen k, bag count and segmentation is
identical and every array (AIC curves, per-bag curves, Akaike weights, DoF,
likelihoods, N_eff, W, C, NMF error histories) differs by at most `--tol`
(relative, default 1e-6); it prints the largest difference and the speed-up
per case. `benchmarks/reference/` (about 28 MB) is not in git.

Cases: `datasets.periodic()` (12 muscles, 4 synergies, 20 jittered cycles,
10159 samples) with events, `segmentation='auto'` (stratified windows, 5
bags, linear DoF), one bag, `dof_k`, `likelihood='paper'` + `neff`, sparse
init and `method='vaf'`; `datasets.aperiodic()` (10 x 6000) with 'auto'
(multiscale, `dof_fit='data'`) and per-k DoF; `examples/data/sample_emg.npz`
(8 x 6000).

NMF kernel backend: `MUSYN_NMF_BACKEND=cython|numba|numpy`.
Build the C extensions on Windows from PowerShell:
`py setup.py build_ext --inplace`.
