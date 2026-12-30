# Tests

Run the whole suite (or selected modules) from the project root:

```bash
python tests/run_tests.py                 # all tests in tests/
python tests/run_tests.py pccd -v         # only tests/test_pccd.py
python tests/run_tests.py core pccd       # several modules
python tests/run_tests.py -k test_h4      # filter by test name
python tests/run_tests.py --list          # list matching test files
```

`run_tests.py` runs every test individually, prints its PASS/FAIL status, run
time and any printed result/comparison lines, and finishes with a summary
(total/passed/failed/errors/skipped, total time, list of failures).  It adds
the project root to `sys.path`, so it also works before `pip install -e .`
(PySCF is still required for the molecular tests).

## Test modules

Individual modules can also be run directly after `pip install -e .`:

```bash
python tests/test_core.py           # pure NumPy/SciPy core tests
python tests/test_pyscf_apig.py     # APIG vs PySCF FCI / DOCI
python tests/test_mcscf.py          # APIG orbital optimization + RDM checks
python tests/test_apsg.py           # APSG geminal SCF and mcscf wrappers
python tests/test_gvb.py            # GVB-pp core, molecules and H2 curve
python tests/test_ssg.py            # RSSG subspace optimization and mcscf
python tests/test_pccd.py           # pCCD/AP1roG, VpCCD and orbital optimization
python tests/test_detci.py          # determinant-string CI tools
python tests/test_gamess.py         # GAMESS $DATA/$VEC readers
```

`test_core.py` uses only NumPy/SciPy; the other modules require PySCF.
`tests/data/gamess_h2_sto3g.dat` is the GAMESS punch-file fixture used by
`test_gamess.py`.

A standalone APIG-vs-DOCI comparison script for several small systems is also
available in `tests/compare_apig_doci.py`.
