# Examples

The `examples/` directory contains self-contained scripts for the main
methods. Run them from the project root after `pip install -e .` (or use the
one-click runner `python examples/run_examples.py`, which runs every example
in a subprocess, prints per-example PASS/FAIL, main result lines and elapsed
time, and finishes with a summary):

```bash
python examples/h2_apig.py                 # APIG for H2/STO-3G
python examples/n2_apig.py                 # APIG vs DOCI for N2/6-31G (18 orbitals, 14 electrons)
python examples/n2_oo_apig.py              # OO-APIG for N2/6-31G
python examples/n2_oo_doci.py              # DOCI (fixed MOs) and OO-DOCI for N2/6-31G
python examples/h4_oo_apig.py              # APIG (fixed MOs) and OO-APIG for square H4/STO-3G
python examples/h4_apsg.py                 # APSG (fixed MOs and orbital optimization) for square H4/STO-3G
python examples/h4_ssg.py                  # SSG (fixed MOs and orbital optimization) for square H4/STO-3G
python examples/h2o_gvbpp.py               # GVB-pp (fixed MOs and orbital optimization) for H2O/STO-3G
python examples/h2o_ccpvdz_gvbpp.py        # GVB-pp (fixed MOs and orbital optimization) for H2O/cc-pVDZ
python examples/lih_ssg.py                 # APSG/SSG (fixed MOs and orbital optimization) for LiH/6-31G
python examples/h2_pccd.py                 # pCCD/AP1roG vs VpCCD for H2/STO-3G
python examples/water_oopccd_ccpvdz.py     # OO-pCCD for H2O/cc-pVDZ
python examples/h2dimer_det_ci.py          # determinant-string CI for the H2 dimer
python examples/h2dimer_gamess_dat.py path/to/job.dat
```

All examples call `configure_runtime(mol)` (threads from `PYGEMINAL_THREADS`
or `OMP_NUM_THREADS`, default 1; memory limit from `PYGEMINAL_MAX_MEMORY`, in
MB) and print the elapsed wall time of every stage and in total.  See
{doc}`runtime` for details.

Output labels follow the actual calculation: `<method> (fixed MOs)` means no
orbital optimization.  For methods that include orbital optimization in the
literature (APSG, GVB-pp, SSG/RSSG), the orbital-optimized result carries the
bare method name (e.g. `APSG`, `GVB-pp`, `SSG`); for methods normally defined
with fixed orbitals (APIG, DOCI, pCCD/AP1roG, VpCCD), the orbital-optimized
result uses the `OO-` prefix (e.g. `OO-APIG`, `OO-DOCI`, `OO-pCCD`).  The
wavefunction is always the named method (APIG, APSG, GVB-pp, SSG/RSSG,
pCCD/AP1roG, VpCCD, DOCI), never a conventional CASCI or CASSCF wavefunction;
orbital optimization is delegated to PySCF's CASCI/CASSCF driver machinery.

## `h2_apig.py`

Builds an H2/STO-3G molecule, runs `stable_rhf`, optimizes APIG in the
2-orbital active space and prints natural orbital occupations.

## `n2_apig.py`

Runs N2/6-31G at a 2.0 Angstrom bond length in the full 18-orbital,
14-electron active space (7 pairs, paired-state dimension 31824) and
compares fixed-orbital APIG with exact DOCI (`pairci.solve`) on the same RHF
MO basis. `symmetry=True` fixes the orientation of degenerate pi orbitals;
fixed-orbital DOCI/APIG energies otherwise depend on rotations within that
degenerate subspace.

## `n2_oo_apig.py`

Runs OO-APIG (`PyGeminal.mcscf.CASSCF`) for the same N2/6-31G (18 orbitals,
14 electrons) system, using PySCF's `mc1step.CASSCF` driver with warm starts
of the geminal coefficients `C` between micro iterations, and compares the
energy with fixed-orbital APIG.

## `n2_oo_doci.py`

Runs exact DOCI for the same N2/6-31G (18 orbitals, 14 electrons) system with
`pairci`, then OO-DOCI (`DOCI_CASSCF`) through PySCF's `mc1step.CASSCF`
driver; compares fixed-orbital and optimized energies and prints the final
active-space 1-RDM occupations.

## `h4_oo_apig.py`

Compares fixed-orbital APIG with OO-APIG (`CASSCF` orbital optimization) for
square H4/STO-3G and prints the final geminal coefficients.

## `h4_apsg.py`

Runs `APSG` with fixed MOs (`APSG_CASCI`) and with orbital optimization
(`APSG_CASSCF`) for square H4/STO-3G, and prints 1-RDM eigenvalues in the
final active MO basis.

## `h4_ssg.py`

Runs `APSG`, `SSG` with fixed MOs (greedy subspace moves, `SSG_CASCI`) and
`SSG` with orbital optimization (`SSG_CASSCF`) for square H4/STO-3G.

## `h2o_gvbpp.py`

Runs `GVBPP` with fixed MOs and with orbital optimization (`GVBPP_CASSCF`)
for H2O/STO-3G with Boys-localized initial active orbitals, and prints
per-pair analysis and the orbital-optimization energy lowering.

## `h2o_ccpvdz_gvbpp.py`

Runs `GVBPP` with fixed MOs and with orbital optimization for H2O/cc-pVDZ
(Cartesian d functions, 25 basis functions, 6 active orbitals, 10 active
electrons; geminal blocks `((0,), (1,), (2,), (3,), (4, 5))`) and prints
the energy lowering from orbital optimization and final 1-RDM eigenvalues.

## `lih_ssg.py`

Runs `APSG` with fixed MOs (default partition), `SSG` with fixed MOs
(single-orbital subspace moves) and `SSG` with orbital optimization
(`SSG_CASSCF`) for LiH/6-31G (all 11 orbitals and 4 electrons active), and
prints the subspace moves and final 1-RDM eigenvalues.

## `h2_pccd.py`

Compares traditional (projected) pCCD/AP1roG with its variational variant
VpCCD and with DOCI/FCI for H2/STO-3G, both with fixed MOs and with orbital
optimization through OO-pCCD (`PCCD_CASSCF`) and OO-VpCCD (`VPCCD_CASSCF`).

## `water_oopccd_ccpvdz.py`

Runs pCCD and OO-pCCD for H2O/cc-pVDZ (spherical d functions, 24 basis
functions, frozen O 1s core, 23 active orbitals, 4 electron pairs) and
prints the fixed-orbital and orbital-optimized energies, convergence flags,
timings and the final amplitudes.

## `h2dimer_det_ci.py`

Reads the 101 determinant strings in `examples/data/h2dimer_101_dets.txt`,
builds an H2 dimer/cc-pVDZ active space from PySCF RHF orbitals, and runs
`ci_from_det_strings`.

## `h2dimer_gamess_dat.py`

Reads geometry, basis and MOs from a GAMESS-US punch file (`$DATA` and
`$VEC`), transforms the active-space integrals with `mo_space_integrals`,
and runs determinant-string CI. Active-space defaults adapt to the file
(`min(6, nmo)` orbitals, electrons from the molecule); override with
`--norb`, `--nalpha`, `--nbeta` and `--dets`.
