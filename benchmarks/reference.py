"""
Reference outputs of the synergy-number pipeline, to check that speed work
changes no result.

    py benchmarks/reference.py save  [--out benchmarks/reference/ref.pkl]
    py benchmarks/reference.py check [--ref benchmarks/reference/ref.pkl]
    py benchmarks/reference.py time

``save`` runs every case on the fixed-seed datasets and pickles k choices,
AIC curves (and per-bag curves), DoF values, likelihoods and the NMF factors.
``check`` reruns them and reports, per case, whether the chosen k is identical
and the largest relative difference of every array.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import datasets  # noqa: E402

import musyn  # noqa: E402
from musyn.decomposition.nnmf import run_nnmf, run_nnmf_multi  # noqa: E402
from musyn.selection.aic import compute_likelihood, effective_sample_fraction  # noqa: E402
from musyn.selection.wavelet_dof import compute_total_dof, compute_wavelet_dof  # noqa: E402

SEED = 1234


def _cases(data):
    Mp, ev = data["periodic"]
    Ma, _ = data["aperiodic"]
    Ms, _ = data["sample"]
    kp = list(range(1, 9))
    return {
        # reference code path: cycle events, per-k DoF
        "periodic_events": (Mp, dict(k_range=kp, events=ev, segmentation="events")),
        # default 'auto' -> random stratified windows, minima, linear DoF, 5 bags
        "periodic_auto": (Mp, dict(k_range=kp)),
        "periodic_random_1bag": (Mp, dict(k_range=kp, segmentation="random", n_bags=1)),
        "periodic_random_dofk": (Mp, dict(k_range=kp, segmentation="random", dof_fit="linear",
                                          dof_k=[2, 4, 6, 8], n_bags=3)),
        "periodic_paper_neff": (Mp, dict(k_range=kp, events=ev, segmentation="events",
                                         likelihood="paper", neff=True)),
        "periodic_sparse": (Mp, dict(k_range=[2, 3, 4, 5, 6], events=ev,
                                     segmentation="events", init="sparse", n_runs=3)),
        "periodic_vaf": (Mp, dict(k_range=kp, method="vaf")),
        # default 'auto' on aperiodic -> multiscale + dof_fit='data'
        "aperiodic_auto": (Ma, dict()),
        "aperiodic_multiscale_perk": (Ma, dict(segmentation="multiscale", n_bags=2,
                                               dof_fit=None)),
        "sample_auto": (Ms, dict()),
    }


def _low_level(data):
    """Single NMF runs, DoF of single rows and N_eff, independent of the API."""
    Mp, ev = data["periodic"]
    out = {}
    for k in (1, 3, 5):
        W, C, info = run_nnmf(Mp, k, rng=7)
        out[f"nnmf_rand_k{k}"] = dict(W=W, C=C, n_iter=info["n_iter"],
                                      err=np.array(info["error_history"]))
    W, C, info = run_nnmf(Mp, 4, init="sparse", rng=7, max_iter=3000)
    out["nnmf_sparse_k4"] = dict(W=W, C=C, n_iter=info["n_iter"])
    W, C, info = run_nnmf_multi(Mp, Mp.shape[0], rng=3)  # k = n_rows: exact first start
    out["nnmf_multi_kM"] = dict(W=W, C=C, best=info["best_run"])
    rows = Mp[:4]
    out["dof_rows_events"] = np.array([compute_wavelet_dof(r, events=ev) for r in rows])
    out["dof_rows_whole"] = np.array([compute_wavelet_dof(r) for r in rows])
    win = [(0, 512), (700, 1300), (2000, 2333), (5000, 5900)]
    out["dof_rows_windows"] = np.array([compute_wavelet_dof(r, windows=win) for r in rows])
    out["dof_total_M"] = compute_total_dof(Mp, events=ev)
    W, C, _ = run_nnmf(Mp, 3, rng=1)
    rec = W @ C
    for lk in ("reference", "paper", "legacy"):
        out[f"lik_{lk}"] = compute_likelihood(Mp, rec, W, C, likelihood=lk, events=ev)
    out["lik_neff"] = compute_likelihood(Mp, rec, W, C, neff=True)
    out["neff"] = effective_sample_fraction(rec - Mp)
    return out


def run_all(n_jobs=-1, verbose=True):
    data = datasets.all_datasets()
    res, times = {}, {}
    if n_jobs != 1:
        # Start the joblib workers (each imports musyn) outside the timed cases.
        t0 = time.perf_counter()
        musyn.select_synergy_number(data["aperiodic"][0][:, :600], k_range=[1, 2], n_runs=2,
                                    n_jobs=n_jobs, seed=0)
        if verbose:
            print(f"{'(worker start-up)':28s}      {time.perf_counter() - t0:7.2f} s", flush=True)
    t0 = time.perf_counter()
    res["low_level"] = _low_level(data)
    times["low_level"] = time.perf_counter() - t0
    for name, (M, kw) in _cases(data).items():
        t = time.perf_counter()
        r = musyn.select_synergy_number(M, return_full=True, seed=SEED, n_jobs=n_jobs, **kw)
        times[name] = time.perf_counter() - t
        keep = {key: r[key] for key in ("k_opt", "aic_values", "aic_bags", "k_counts",
                                        "akaike_weights", "segmentation", "period")
                if key in r}
        keep["W"] = [W for W, _ in r["solutions"]]
        keep["C"] = [C for _, C in r["solutions"]]
        res[name] = keep
        if verbose:
            print(f"{name:28s} k={r['k_opt']}  {times[name]:7.2f} s", flush=True)
    return res, times


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], np.ndarray):
        for i, v in enumerate(obj):
            yield f"{prefix}[{i}]", v
    else:
        yield prefix, obj


def compare(ref, new):
    """Per entry: exact match for ints/strings, max relative difference for arrays."""
    a, b = dict(_flatten(ref)), dict(_flatten(new))
    rows, ok = [], True
    for key in a:
        x, y = a[key], b.get(key, "MISSING")
        if isinstance(x, (np.ndarray, float, np.floating)) and not isinstance(y, str):
            x, y = np.asarray(x, float), np.asarray(y, float)
            if x.shape != y.shape:
                rows.append((key, "SHAPE", f"{x.shape} vs {y.shape}")); ok = False
                continue
            fin = np.isfinite(x)
            if not np.array_equal(fin, np.isfinite(y)):
                rows.append((key, "NAN-PATTERN", "")); ok = False
                continue
            d = np.max(np.abs(x[fin] - y[fin]) / (np.abs(x[fin]).max() + 1e-300), initial=0)
            rows.append((key, "rel", d))
        else:
            same = x == y if not isinstance(x, np.ndarray) else np.array_equal(x, y)
            rows.append((key, "eq", bool(same)))
            ok &= bool(same)
    return ok, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["save", "check", "time"])
    p.add_argument("--ref", default=str(HERE / "reference" / "ref.pkl"))
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--tol", type=float, default=1e-6)
    a = p.parse_args()
    res, times = run_all(n_jobs=a.n_jobs)
    print(f"TOTAL {sum(times.values()):.2f} s")
    if a.cmd == "save":
        Path(a.ref).parent.mkdir(parents=True, exist_ok=True)
        with open(a.ref, "wb") as f:
            pickle.dump({"results": res, "times": times}, f)
        print("saved", a.ref)
    elif a.cmd == "check":
        with open(a.ref, "rb") as f:
            ref = pickle.load(f)
        ok, rows = compare(ref["results"], res)
        worst = max((r[2] for r in rows if r[1] == "rel"), default=0.0)
        bad = [r for r in rows if (r[1] == "eq" and not r[2]) or r[1] in ("SHAPE", "NAN-PATTERN", "MISSING")
               or (r[1] == "rel" and r[2] > a.tol)]
        for r in bad:
            print("DIFF", *r)
        print(f"discrete outputs identical: {ok}; max rel diff of arrays: {worst:.3e}")
        print("speedup per case:")
        for k, t in times.items():
            print(f"  {k:28s} {ref['times'][k]:7.2f} -> {t:7.2f} s  x{ref['times'][k] / t:5.2f}")
        tr, tn = sum(ref["times"].values()), sum(times.values())
        print(f"  {'TOTAL':28s} {tr:7.2f} -> {tn:7.2f} s  x{tr / tn:5.2f}")
        sys.exit(0 if ok and not bad else 1)


if __name__ == "__main__":
    main()
