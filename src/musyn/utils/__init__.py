from musyn.utils.validation import check_emg_matrix, check_n_synergies, check_signal_1d

__all__ = [
    "check_signal_1d",
    "check_emg_matrix",
    "check_n_synergies",
    "numba_available",
    "get_adaptive_loop",
]


def __getattr__(name):
    # Lazy: musyn.utils.numba_support imports Numba, which is slow to import
    # (every joblib worker imports musyn).
    if name in ("numba_available", "get_adaptive_loop"):
        from musyn.utils import numba_support
        return getattr(numba_support, name)
    raise AttributeError(f"module 'musyn.utils' has no attribute {name!r}")
