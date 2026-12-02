"""Guard BLAS/OpenMP/Rayon thread counts against fatal overflows on many-core HPC nodes.

On servers with >64 or >128 logical CPU cores, bundled OpenBLAS builds can terminate the
process with::

    OpenBLAS : Program is Terminated. Because you tried to allocate too many memory regions.
    Segmentation fault (core dumped)

whenever `OPENBLAS_NUM_THREADS` is unset and large BLAS calls run alongside multi-threaded
libraries (NumPy, SciPy, scikit-learn, SnapATAC2/Rayon, PyTorch). Importing this module
*before* `numpy`/`scipy`/`anndata` caps unset thread environment variables to a safe default
while strictly respecting any explicit values set by the user.
"""

from __future__ import annotations

import importlib
import os

_SAFE_DEFAULT_MAX_THREADS = 16
_THREAD_ENV_VARS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
)

# Record whether the user explicitly specified OpenBLAS/OpenMP thread counts prior to import.
_USER_SPECIFIED_BLAS_THREADS: bool = any(
    var in os.environ for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
)


def apply_default_thread_caps(max_threads: int = _SAFE_DEFAULT_MAX_THREADS) -> int:
    """Cap unset BLAS/OpenMP/Rayon thread environment variables to `min(max_threads, cpu_count)`.

    Never overwrites variables already set by the user in `os.environ`.

    Returns:
        The default thread cap value applied to unset environment variables.
    """
    n_cpus = os.cpu_count() or 8
    cap = max(1, min(int(max_threads), int(n_cpus)))
    cap_str = str(cap)
    for var in _THREAD_ENV_VARS:
        os.environ.setdefault(var, cap_str)
    return cap


def ensure_runtime_blas_cap(max_threads: int = _SAFE_DEFAULT_MAX_THREADS) -> None:
    """Apply runtime OpenBLAS/BLAS thread cap via `threadpoolctl` if `numpy` was pre-imported.

    Only restricts thread pools currently configured above `max_threads` when the user did
    not explicitly configure `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS`.
    """
    if _USER_SPECIFIED_BLAS_THREADS:
        return
    try:
        threadpoolctl = importlib.import_module("threadpoolctl")
        info_list = threadpoolctl.threadpool_info()
    except Exception:
        return
    needs_cap = any(
        isinstance(info, dict)
        and info.get("user_api") in {"blas", "openmp"}
        and int(info.get("num_threads") or 0) > max_threads
        for info in info_list
    )
    if needs_cap:
        try:
            threadpoolctl.threadpool_limits(limits=max_threads)
        except Exception:
            return


# Execute immediately on import (before numpy/scipy/anndata are loaded).
DEFAULT_THREAD_CAP: int = apply_default_thread_caps()
