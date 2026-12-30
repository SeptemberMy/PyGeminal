# Runtime settings: threads, memory and timing

PySCF-based calculations can oversubscribe shared servers when OpenMP,
OpenBLAS/MKL and the Python process all use every available core.  PyGeminal
exposes a small runtime helper that centralises thread and memory settings and
a wall-clock timer used by the example scripts.

## Thread and memory control

The recommended way to limit resources is to export the standard thread
variables in the shell **before** starting Python (BLAS libraries read them at
import time):

```bash
# Linux / macOS example
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYGEMINAL_THREADS=8
export PYGEMINAL_MAX_MEMORY=8000   # MB
python examples/water_oopccd_ccpvdz.py
```

```powershell
# Windows PowerShell example
$env:OMP_NUM_THREADS = "8"
$env:OPENBLAS_NUM_THREADS = "8"
$env:MKL_NUM_THREADS = "8"
$env:PYGEMINAL_THREADS = "8"
$env:PYGEMINAL_MAX_MEMORY = "8000"   # MB
python examples/water_oopccd_ccpvdz.py
```

All example scripts call `configure_runtime(mol)`, which reads these variables
and prints the effective settings:

```text
[PyGeminal] runtime: threads=8  max_memory=8000 MB
```

In custom Python scripts the same controls are available as a function:

```python
from pyscf import gto
from PyGeminal import configure_runtime

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
configure_runtime(mol, threads=8, max_memory=8000)
```

or, equivalently, from environment variables only:

```python
configure_runtime(mol)   # reads PYGEMINAL_THREADS / PYGEMINAL_MAX_MEMORY
```

What `configure_runtime` does:

- **Threads**: calls `pyscf.lib.num_threads(n)`, PySCF's recommended control
  for the OpenMP threads of its integral and linear-algebra kernels, and
  populates `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` with `setdefault` for
  libraries imported later.
  Resolution order: explicit `threads` argument, `PYGEMINAL_THREADS`,
  `OMP_NUM_THREADS`, then `default_threads=1`.  Using 1 thread by default in
  the examples avoids accidental oversubscription on shared servers; pass
  `threads=...` or set the environment variables to use more cores.
- **Memory**: sets `mol.max_memory` (in MB) when `max_memory` or
  `PYGEMINAL_MAX_MEMORY` is given.  This is the standard PySCF memory limit
  used for integral caching/storage.  If neither is set, PySCF's default is
  kept.

Note that NumPy/OpenBLAS/MKL read `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/
`MKL_NUM_THREADS` when they are imported.  Calling `configure_runtime` after
NumPy has been imported cannot change an already loaded BLAS library; export
the variables in the shell (as shown above) when strict BLAS thread control is
needed.  `pyscf.lib.num_threads(n)` always takes effect immediately.

For pure PySCF code without PyGeminal helpers, the equivalent calls are:

```python
from pyscf import lib

lib.num_threads(8)       # OpenMP threads in PySCF kernels
mol.max_memory = 8000    # memory limit in MB
```

## Timing

All examples call `configure_runtime(mol)` and report wall-clock times
(seconds) for the RHF, fixed-orbital and orbital-optimized stages and the
total wall time; `examples/run_examples.py` also prints the elapsed time of
each example and the total time of the run.  The same `Timer` helper (backed
by `time.perf_counter`) can be used in custom scripts:

```python
from PyGeminal import APIG, Timer, configure_runtime

configure_runtime(mol, threads=8, max_memory=8000)
with Timer() as t:
    solver = APIG.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
print("APIG time: %.3f s" % t.elapsed)
```

or manually:

```python
timer = Timer().start()
...
print("elapsed: %.3f s" % timer.stop())
```

`Timer` objects expose `elapsed` after `stop()` (or after leaving a
`with Timer() as t:` block).
