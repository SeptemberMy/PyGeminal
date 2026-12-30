# PyGeminal

Geminal-based electronic structure methods built on top of
[PySCF](https://pyscf.org).

## Features

- **APIG** (antisymmetrized product of interacting geminals) with analytic
  gradients and fixed-orbital or orbital-optimized variants.
- **APSG** (antisymmetrized product of strongly orthogonal geminals) solved by
  geminal SCF.
- **GVB-pp** (perfect-pairing generalized valence bond) with 1- or 2-orbital
  geminal blocks and pair analysis.
- **SSG/RSSG** (strongly orthogonal geminals with variational geminal
  subspaces).
- **pCCD/AP1roG** (pair coupled cluster doubles, equivalent to the
  antisymmetric product of 1-reference-orbital geminals) with projected
  amplitudes, Lagrange-multiplier orbital optimization, and the variational
  pCCD (VpCCD) variant for comparison.
- **DOCI** reference solver (`pairci`) reusing PySCF's Davidson eigensolver,
  with fixed-orbital (`DOCI_CASCI`) and orbital-optimized (`DOCI_CASSCF`)
  wrappers.
- Orbital optimization through PySCF's existing `mc1step.CASSCF` driver
  (`PyGeminal.mcscf`: `CASCI`, `CASSCF`, `APSG_CASCI`, `APSG_CASSCF`,
  `GVBPP_CASCI`, `GVBPP_CASSCF`, `SSG_CASCI`, `SSG_CASSCF`, `PCCD_CASCI`,
  `PCCD_CASSCF`, `VPCCD_CASCI`, `VPCCD_CASSCF`).  These wrappers reuse
  PySCF's CASCI/CASSCF driver machinery; the wavefunction remains the
  selected method (APIG, APSG, GVB-pp, SSG/RSSG, pCCD/AP1roG, VpCCD, DOCI),
  not a conventional CASCI or CASSCF wavefunction.

## Installation

Requirements: Python >= 3.9, NumPy, SciPy, and PySCF for molecular
calculations.

```bash
git clone https://github.com/SeptemberMy/PyGeminal.git
cd PyGeminal
pip install -e .
```

## Project layout

```
PyGeminal/
├── PyGeminal/         # package sources (methods, core/, mcscf.py, ...)
├── tests/             # unit tests (run_tests.py; see tests/README.md)
├── examples/          # runnable example scripts (see examples/README.md)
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
from PyGeminal import APIG

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
g = APIG.from_mf(mf, ncas=2, nelecas=2, nstarts=3).run()
g.analyze()
print(g.e_tot)
```

More examples (APSG, GVB-pp, SSG, orbital optimization, determinant-string CI
and GAMESS input) are in [`examples/`](examples) and in the documentation.

## Examples

Run all examples from the project root (each example runs in its own Python
process; the runner prints PASS/FAIL, the main result lines and elapsed time
for every example, and a final summary):

```bash
python examples/run_examples.py
```

Run a single example (by name through the runner, or directly as a script
after `pip install -e .`):

```bash
python examples/run_examples.py h2_apig
python examples/h2_apig.py
```

See [`examples/README.md`](examples/README.md) for the complete list of
examples and their descriptions.

## Runtime settings

Thread and memory limits are controlled through environment variables
(recommended: export them before launching Python):

```bash
# Linux / macOS example
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYGEMINAL_THREADS=8
export PYGEMINAL_MAX_MEMORY=8000   # MB
```

See `docs/runtime.md` for the Python API (`configure_runtime`), wall-clock
timing (`Timer`) and further details.

## Tests

Run the whole suite (or selected modules) from the project root:

```bash
python tests/run_tests.py                 # all tests in tests/
python tests/run_tests.py pccd -v         # only tests/test_pccd.py
python tests/run_tests.py core pccd       # several modules
python tests/run_tests.py -k test_h4      # filter by test name
```

`tests/run_tests.py` runs every test individually, prints its PASS/FAIL
status, run time and any printed result/comparison lines, and finishes with a
summary (total/passed/failed/errors/skipped, total time, list of failures).
It adds the project root to `sys.path`, so it also works before
`pip install -e .` (PySCF is still required for the molecular tests).
See [`tests/README.md`](tests/README.md) for the individual test modules and
the standalone APIG-vs-DOCI comparison script.

## Documentation

The Sphinx documentation is in [`docs/`](docs). Build it locally with:

```bash
python -m sphinx -b html docs docs/_build/html
```

or on Windows:

```powershell
python -m sphinx -b html docs docs\_build\html
```
