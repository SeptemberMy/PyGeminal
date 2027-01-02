"""Runtime helpers: thread/memory limits and wall-clock timing.

PySCF-based calculations can oversubscribe shared servers when OpenMP,
OpenBLAS/MKL and the Python process all use every available core.  This
module centralises the settings used by the example scripts:

* :func:`configure_runtime` applies a thread count through PySCF's own
  ``lib.num_threads`` and sets ``mol.max_memory`` (in MB).
* :class:`Timer` is a small wall-clock timer based on ``time.perf_counter``.

Environment variables (overridden by explicit function arguments):

* ``PYGEMINAL_THREADS``: number of threads (falls back to
  ``OMP_NUM_THREADS``).
* ``PYGEMINAL_MAX_MEMORY``: memory limit in MB.

Note on BLAS threads: NumPy/OpenBLAS/MKL read ``OMP_NUM_THREADS``,
``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS`` when they are first
imported.  :func:`configure_runtime` sets these variables as a fallback for
libraries imported later and calls ``pyscf.lib.num_threads`` (which takes
effect immediately for PySCF's OpenMP kernels), but to limit an already
loaded BLAS library as well, export the variables in the shell before
starting Python (see ``docs/runtime.md``).
"""

from __future__ import annotations

import os
import time

THREADS_ENV = "PYGEMINAL_THREADS"
MAX_MEMORY_ENV = "PYGEMINAL_MAX_MEMORY"

_BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def resolve_threads(threads=None):
    """Return the thread count from an explicit value or environment variables.

    Resolution order: ``threads`` argument, ``PYGEMINAL_THREADS``,
    ``OMP_NUM_THREADS``.  Returns ``None`` if none of them is set.
    """
    if threads is not None:
        return int(threads)
    value = os.environ.get(THREADS_ENV)
    if value in (None, ""):
        value = os.environ.get("OMP_NUM_THREADS")
    if value in (None, ""):
        return None
    return int(value)


def resolve_max_memory(max_memory=None):
    """Return the memory limit in MB from an argument or environment variable."""
    if max_memory is not None:
        return float(max_memory)
    value = os.environ.get(MAX_MEMORY_ENV)
    if value in (None, ""):
        return None
    return float(value)


def configure_runtime(
    mol=None,
    threads=None,
    max_memory=None,
    default_threads=1,
    verbose=True,
):
    """Apply thread and memory settings for PySCF-based calculations.

    Args:
        mol: optional PySCF Mole object.  When a memory limit is available it
            is assigned to ``mol.max_memory`` (MB).
        threads: explicit number of threads; overrides ``PYGEMINAL_THREADS``
            and ``OMP_NUM_THREADS``.
        max_memory: explicit memory limit in MB; overrides
            ``PYGEMINAL_MAX_MEMORY``.
        default_threads: thread count used when neither ``threads`` nor the
            environment variables are set.  The default of 1 avoids
            oversubscribing shared servers; pass ``None`` to keep PySCF's
            own default.
        verbose: print the applied runtime settings.

    Returns:
        dict with keys ``"threads"`` and ``"max_memory"`` (may be None when
        PySCF defaults are kept).
    """
    from pyscf import lib

    nthreads = resolve_threads(threads)
    if nthreads is None:
        nthreads = default_threads
    applied_threads = None
    if nthreads is not None:
        nthreads = int(nthreads)
        if nthreads < 1:
            raise ValueError("threads must be a positive integer")
        for var in _BLAS_THREAD_VARS:
            os.environ.setdefault(var, str(nthreads))
        lib.num_threads(nthreads)
        applied_threads = int(lib.num_threads())

    mem = resolve_max_memory(max_memory)
    if mem is not None:
        mem = float(mem)
        if mem <= 0:
            raise ValueError("max_memory must be positive (MB)")
        if mol is not None:
            mol.max_memory = mem

    if verbose:
        if mem is not None:
            mem_text = "%.0f MB" % mem
        elif mol is not None and getattr(mol, "max_memory", None):
            mem_text = "%.0f MB (PySCF default)" % float(mol.max_memory)
        else:
            mem_text = "PySCF default"
        threads_text = (
            str(applied_threads) if applied_threads is not None else "PySCF default"
        )
        print(
            "[PyGeminal] runtime: threads=%s  max_memory=%s"
            % (threads_text, mem_text)
        )

    return {"threads": applied_threads, "max_memory": mem}


class Timer:
    """Wall-clock timer in seconds based on ``time.perf_counter``.

    Example:
        >>> with Timer() as t:
        ...     ...
        >>> print(t.elapsed)
    """

    def __init__(self, label=""):
        self.label = str(label)
        self.start_time = None
        self.elapsed = 0.0

    def start(self):
        self.start_time = time.perf_counter()
        return self

    def stop(self):
        if self.start_time is None:
            raise RuntimeError("Timer.start() must be called before stop()")
        self.elapsed = time.perf_counter() - self.start_time
        self.start_time = None
        return self.elapsed

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
