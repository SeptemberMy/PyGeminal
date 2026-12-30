# Installation

## Requirements

- Python >= 3.9
- NumPy
- SciPy
- PySCF for molecular calculations and for the `PyGeminal.mcscf` wrappers

## Install from source

From the project root (the directory containing `pyproject.toml`):

```bash
pip install -e .
```

This exposes the top-level package `PyGeminal` (sources in `PyGeminal/`).

To install the documentation dependencies as well:

```bash
pip install -e ".[docs]"
```

## Verify the installation

```python
import PyGeminal
print(PyGeminal.__version__)
```

## Run the tests

The whole suite can be run from the project root with:

```bash
python tests/run_tests.py
python tests/run_tests.py pccd -v      # selected module(s)
```

Each test is reported individually with PASS/FAIL status, run time and the
result lines printed by the test; a final summary gives total/passed/failed/
errors/skipped counts and lists failures.

All examples can be run and summarized with:

```bash
python examples/run_examples.py
python examples/run_examples.py --list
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
all molecular examples require PySCF.  See `tests/README.md` and
`examples/README.md` for the complete lists of test modules and examples with
their descriptions.

## Runtime settings

Threads and memory for examples and custom scripts are controlled through
`PyGeminal.configure_runtime` and the environment variables
`PYGEMINAL_THREADS` / `PYGEMINAL_MAX_MEMORY` (with the standard
`OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` variables);
see {doc}`runtime` for details and timing information.
