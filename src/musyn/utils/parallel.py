"""BLAS threading for sequential runs (n_jobs=1)."""
from __future__ import annotations

import functools
import inspect
from contextlib import nullcontext

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # threadpoolctl comes with joblib's usual installs, but is optional
    threadpool_limits = None


def blas_single_thread():
    """Context in which BLAS uses one thread (no-op without threadpoolctl)."""
    return threadpool_limits(limits=1, user_api="blas") if threadpool_limits else nullcontext()


def single_blas_thread_when_sequential(fn):
    """
    Run ``fn`` with one BLAS thread when its ``n_jobs`` argument is 1.

    The matrices of an EMG synergy analysis are small (k x M x N with k, M
    of order 10): multi-threaded BLAS on them is slower than one thread, and
    one thread is also what every joblib worker uses, so n_jobs=1 and
    n_jobs>1 give bit-identical results.
    """
    sig = inspect.signature(fn)
    default = sig.parameters["n_jobs"].default

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        n_jobs = sig.bind_partial(*args, **kwargs).arguments.get("n_jobs", default)
        if n_jobs == 1:
            with blas_single_thread():
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper
