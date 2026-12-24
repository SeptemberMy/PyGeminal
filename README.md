# pygeminal

Geminal-based electronic structure methods built on top of
[PySCF](https://pyscf.org).

## Features

- **APIG** (antisymmetrized product of interacting geminals) in the
  seniority-zero space, with analytic gradients and fixed-orbital or
  orbital-optimized variants.
- **APSG** (antisymmetrized product of strongly orthogonal geminals) solved by
  geminal SCF.
- **GVB-pp** (perfect-pairing generalized valence bond) with 1- or 2-orbital
  geminal blocks and pair analysis.
- **SSG/RSSG** (strongly orthogonal geminals with variational geminal
  subspaces).
- **pCCD/AP1roG** (pair coupled cluster doubles, equivalent to the
  antisymmetric product of 1-reference-orbital geminals) with projected
  amplitudes, Lagrange-multiplier orbital optimization, and the variational
  VpCCD variant for comparison.
- **DOCI** reference solver (`pairci`) reusing PySCF's Davidson eigensolver,
  with fixed-orbital (`DOCI_CASCI`) and orbital-optimized (`DOCI_CASSCF`)
  wrappers.
- Orbital optimization through PySCF's existing `mc1step.CASSCF` driver
  (`pygeminal.mcscf`: `CASCI`, `CASSCF`, `APSG_CASCI`, `APSG_CASSCF`,
  `GVBPP_CASCI`, `GVBPP_CASSCF`, `SSG_CASCI`, `SSG_CASSCF`, `PCCD_CASCI`,
  `PCCD_CASSCF`, `VPCCD_CASCI`, `VPCCD_CASSCF`).
- Determinant-string CI tools (`pygeminal.detsrtingci`) and GAMESS-US punch
  (`$DATA`/`$VEC`) readers (`pygeminal.read_gamess_data`).
- Runtime helpers for thread/memory settings and wall-clock timing
  (`pygeminal.runtime`: `configure_runtime`, `Timer`); all examples print
  per-stage and total wall times.

## Installation

Requirements: Python >= 3.9, NumPy, SciPy, and PySCF for molecular
calculations.

```bash
git clone https://github.com/SeptemberMy/pygeminal.git
cd pygeminal
pip install -e .
```

## Project layout

```
pygeminal/
├── pygeminal/         # package sources (methods, core/, mcscf.py, ...)
├── tests/             # unit tests (run_tests.py runs the whole suite)
├── examples/          # runnable example scripts
├── docs/              # Sphinx documentation
├── pyproject.toml
└── README.md
```

For building the documentation:

```bash
pip install -e ".[docs]"
```

## Quick start

```python
from pyscf import gto, scf
from pygeminal import APIG

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
g = APIG.from_mf(mf, ncas=2, nelecas=2, nstarts=3).run()
g.analyze()
print(g.e_tot)
```

More examples (APSG, GVB-pp, SSG, orbital optimization, determinant-string CI
and GAMESS input) are in [`examples/`](examples) and in the documentation.

## Examples

Run from the project root after `pip install -e .`:

```bash
python examples/h2_apig.py
python examples/n2_apig.py
python examples/n2_oo_apig.py
python examples/n2_oo_doci.py
python examples/h4_oo_apig.py
python examples/h4_oo_apsg.py
python examples/h4_oo_ssg.py
python examples/h2o_oo_gvbpp.py
python examples/h2o_ccpvdz_gvbpp.py
python examples/lih_ssg.py
python examples/h2_pccd.py
python examples/water_oopccd_ccpvdz.py   # OO-pCCD for H2O/cc-pVDZ
python examples/h2dimer_det_ci.py
python examples/h2dimer_gamess_dat.py path/to/job.dat
```

## Runtime settings and timing

All examples call `configure_runtime(mol)` and report wall-clock times for
each stage and in total.  Thread and memory limits are controlled through
environment variables (recommended: export them before launching Python) or
directly in Python:

```bash
# Linux / macOS example
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYGEMINAL_THREADS=8
export PYGEMINAL_MAX_MEMORY=8000   # MB
python examples/water_oopccd_ccpvdz.py
```

```python
from pygeminal import Timer, configure_runtime

configure_runtime(mol, threads=8, max_memory=8000)
with Timer() as t:
    ...
print("elapsed: %.3f s" % t.elapsed)
```

`configure_runtime` applies the thread count through `pyscf.lib.num_threads`
and sets `mol.max_memory` (MB); when neither `PYGEMINAL_THREADS` nor
`OMP_NUM_THREADS` is set, examples default to 1 thread to avoid
oversubscribing shared servers.  See `docs/runtime.md` for details, including
the note that BLAS/OpenMP variables must be exported before Python starts to
limit an already loaded NumPy/OpenBLAS/MKL library.

## Tests

Run the whole suite (or selected modules) from the project root:

```bash
python tests/run_tests.py                 # all tests in tests/
python tests/run_tests.py pccd -v         # only tests/test_pccd.py
python tests/run_tests.py core pccd       # several modules
python tests/run_tests.py -k test_h4      # filter by test name
```

`tests/run_tests.py` adds the project root to `sys.path`, so it also works
before `pip install -e .` (PySCF is still required for the molecular tests).
Individual test modules can also be run directly after installation:

```bash
python tests/test_core.py           # pure NumPy/SciPy core tests
python tests/test_pyscf_apig.py     # APIG vs PySCF FCI / DOCI
python tests/test_mcscf.py          # CASCI/CASSCF orbital optimization + RDM checks
python tests/test_apsg.py           # APSG geminal SCF and mcscf wrappers
python tests/test_gvb.py            # GVB-pp core, molecules and H2 curve
python tests/test_ssg.py            # RSSG subspace optimization and mcscf
python tests/test_pccd.py           # pCCD/AP1roG, VpCCD and orbital optimization
python tests/test_detci.py          # determinant-string CI tools
python tests/test_gamess.py         # GAMESS $DATA/$VEC readers
```

A standalone APIG-vs-DOCI comparison script for several small systems is
also available in `tests/compare_apig_doci.py`.

## Documentation

The Sphinx documentation is in [`docs/`](docs). Build it locally with:

```bash
python -m sphinx -b html docs docs/_build/html
```

or on Windows:

```powershell
python -m sphinx -b html docs docs\_build\html
```
