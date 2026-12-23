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
- **DOCI** reference solver (`pairci`) reusing PySCF's Davidson eigensolver,
  with fixed-orbital (`DOCI_CASCI`) and orbital-optimized (`DOCI_CASSCF`)
  wrappers.
- Orbital optimization through PySCF's existing `mc1step.CASSCF` driver
  (`pygeminal.mcscf`: `CASCI`, `CASSCF`, `APSG_CASCI`, `APSG_CASSCF`,
  `GVBPP_CASCI`, `GVBPP_CASSCF`, `SSG_CASCI`, `SSG_CASSCF`).
- Determinant-string CI tools (`pygeminal.detsrtingci`) and GAMESS-US punch
  (`$DATA`/`$VEC`) readers (`pygeminal.read_gamess_data`).

## Installation

Requirements: Python >= 3.9, NumPy, SciPy, and PySCF for molecular
calculations.

```bash
git clone https://github.com/SeptemberMy/pygeminal.git
cd pygeminal
pip install -e .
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
python examples/n2_apig_casscf.py
python examples/n2_doci_casscf.py
python examples/h4_apig_casscf.py
python examples/h4_apsg_casscf.py
python examples/h4_ssg_casscf.py
python examples/h2o_gvbpp_casscf.py
python examples/h2o_ccpvdz_gvbpp.py
python examples/lih_ssg.py
python examples/h2dimer_det_ci.py
python examples/h2dimer_gamess_dat.py path/to/job.dat
```

## Tests

Run from the project root after `pip install -e .`:

```bash
python tests/test_core.py           # pure NumPy/SciPy core tests
python tests/test_pyscf_apig.py     # APIG vs PySCF FCI / DOCI
python tests/test_mcscf.py          # CASCI/CASSCF orbital optimization + RDM checks
python tests/test_apsg.py           # APSG geminal SCF and mcscf wrappers
python tests/test_gvb.py            # GVB-pp core, molecules and H2 curve
python tests/test_ssg.py            # RSSG subspace optimization and mcscf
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
