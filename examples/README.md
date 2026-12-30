# Examples

Run all examples from the project root (each example runs in its own Python
process; the runner prints PASS/FAIL, the main result lines and elapsed time
for every example, and a final summary):

```bash
python examples/run_examples.py
python examples/run_examples.py --list
```

Run a single example (by name through the runner, or directly as a script
after `pip install -e .`):

```bash
python examples/run_examples.py h2_apig
python examples/h2_apig.py
```

All examples call `configure_runtime(mol)` and print the elapsed wall time of
every stage and in total.  Output labels follow the actual calculation:
`<method> (fixed MOs)` means no orbital optimization; for methods that include
orbital optimization in the literature (APSG, GVB-pp, SSG/RSSG) the
orbital-optimized result carries the bare method name, while for methods
normally defined with fixed orbitals (APIG, DOCI, pCCD/AP1roG, VpCCD) it uses
the `OO-` prefix (e.g. `OO-APIG`, `OO-DOCI`, `OO-pCCD`).

## Example scripts

- `h2_apig.py` -- APIG for H2/STO-3G (fixed MOs).
- `n2_apig.py` -- APIG vs DOCI for N2/6-31G (18 orbitals, 14 electrons).
- `n2_oo_apig.py` -- OO-APIG for N2/6-31G.
- `n2_oo_doci.py` -- DOCI (fixed MOs) and OO-DOCI for N2/6-31G.
- `h4_oo_apig.py` -- APIG (fixed MOs) and OO-APIG for square H4/STO-3G.
- `h4_apsg.py` -- APSG (fixed MOs and orbital optimization) for square H4/STO-3G.
- `h4_ssg.py` -- APSG and SSG (fixed MOs and orbital optimization) for square H4/STO-3G.
- `lih_ssg.py` -- APSG and SSG (fixed MOs and orbital optimization) for LiH/6-31G.
- `h2o_gvbpp.py` -- GVB-pp (fixed MOs and orbital optimization) for H2O/STO-3G.
- `h2o_ccpvdz_gvbpp.py` -- GVB-pp (fixed MOs and orbital optimization) for H2O/cc-pVDZ.
- `h2_pccd.py` -- pCCD/AP1roG vs VpCCD for H2/STO-3G.
- `water_oopccd_ccpvdz.py` -- OO-pCCD for H2O/cc-pVDZ.
- `h2dimer_det_ci.py` -- determinant-string CI for the H2 dimer.
- `h2dimer_gamess_dat.py` -- determinant-string CI from a GAMESS-US punch file
  (`$DATA`/`$VEC`); pass the `.dat` path as argument.
- `run_examples.py` -- run all examples and summarize their main results.

Detailed descriptions are in `docs/examples.md`; runtime settings and timing
are described in `docs/runtime.md`.
