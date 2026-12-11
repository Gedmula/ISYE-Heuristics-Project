"""Process-pool helpers: independent runs are spread over all logical processors.

Each worker runs one single-threaded search, so numerical libraries in the workers are limited
to one thread (otherwise N workers x N BLAS threads oversubscribe the CPU)."""
import os
from concurrent.futures import ProcessPoolExecutor

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def default_workers():
    """All logical processors."""
    return os.cpu_count() or 1


def resolve(workers):
    """None or <= 0 -> all logical processors."""
    return default_workers() if not workers or workers <= 0 else workers


def pool(workers):
    """ProcessPoolExecutor whose workers inherit single-threaded BLAS/OpenMP settings."""
    for v in _THREAD_VARS:
        os.environ.setdefault(v, "1")
    return ProcessPoolExecutor(max_workers=workers)
