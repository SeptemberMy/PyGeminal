# Installation

## Requirements

- Python >= 3.9
- NumPy
- SciPy
- PySCF for molecular calculations and for the `pygeminal.mcscf` wrappers

## Install from source

From the project root (the directory containing `pyproject.toml`):

```bash
pip install -e .
```

This exposes the top-level package `pygeminal` (sources in `pygeminal/`).

To install the documentation dependencies as well:

```bash
pip install -e ".[docs]"
```

## Verify the installation

```python
import pygeminal
print(pygeminal.__version__)
```

## Run the tests

The whole suite can be run from the project root with:

```bash
python tests/run_tests.py
python tests/run_tests.py pccd -v      # selected module(s)
```

Individual modules can also be run directly after `pip install -e .`:

```bash
python tests/test_core.py
python tests/test_pyscf_apig.py
python tests/test_mcscf.py
python tests/test_apsg.py
python tests/test_gvb.py
python tests/test_ssg.py
python tests/test_pccd.py
python tests/test_detci.py
python tests/test_gamess.py
```

The `test_core.py` suite uses only NumPy/SciPy. The other test modules and
all molecular examples require PySCF.

## Runtime settings

Threads and memory for examples and custom scripts are controlled through
`pygeminal.configure_runtime` and the environment variables
`PYGEMINAL_THREADS` / `PYGEMINAL_MAX_MEMORY` (with the standard
`OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` variables);
see {doc}`runtime` for details and timing information.
