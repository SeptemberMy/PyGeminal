# Examples

The `examples/` directory contains self-contained scripts for the main
methods. Run them from the project root after `pip install -e .`:

```bash
python examples/h2_apig.py                 # APIG for H2/STO-3G
python examples/n2_apig.py                 # APIG vs DOCI for N2/6-31G (18 orbitals, 14 electrons)
python examples/n2_oo_apig.py              # OO-APIG orbital optimization for N2/6-31G
python examples/n2_oo_doci.py              # exact DOCI and OO-DOCI for N2/6-31G
python examples/h4_oo_apig.py              # OO-APIG for square H4/STO-3G
python examples/h4_oo_apsg.py              # APSG and OO-APSG for square H4/STO-3G
python examples/h4_oo_ssg.py               # SSG/RSSG and OO-SSG for square H4/STO-3G
python examples/h2o_oo_gvbpp.py            # GVB-pp and OO-GVB-pp for H2O/STO-3G
python examples/h2o_ccpvdz_gvbpp.py        # GVB-pp for H2O/cc-pVDZ (Cartesian d)
python examples/lih_ssg.py                 # APSG/SSG/OO-SSG for LiH/6-31G
python examples/h2_pccd.py                 # pCCD/AP1roG vs VpCCD for H2/STO-3G
python examples/water_oopccd_ccpvdz.py     # OO-pCCD for H2O/cc-pVDZ
python examples/h2dimer_det_ci.py          # determinant-string CI for the H2 dimer
python examples/h2dimer_gamess_dat.py path/to/job.dat
```

All examples call `configure_runtime(mol)` (threads from `PYGEMINAL_THREADS`
or `OMP_NUM_THREADS`, default 1; memory limit from `PYGEMINAL_MAX_MEMORY`, in
MB) and print the elapsed wall time of every stage and in total.  See
{doc}`runtime` for details.

## `h2_apig.py`

Builds an H2/STO-3G molecule, runs `stable_rhf`, optimizes APIG in the
2-orbital active space and prints natural orbital occupations.

## `n2_apig.py`

Runs N2/6-31G at a 2.0 Angstrom bond length in the full 18-orbital,
14-electron active space (7 pairs, seniority-zero dimension 31824) and
compares fixed-orbital APIG with exact DOCI (`pairci.solve`) on the same RHF
MO basis. `symmetry=True` fixes the orientation of degenerate pi orbitals;
fixed-orbital DOCI/APIG energies otherwise depend on rotations within that
degenerate subspace.

## `n2_oo_apig.py`

Runs OO-APIG (`pygeminal.mcscf.CASSCF`) for the same N2/6-31G (18 orbitals,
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

## `h4_oo_apsg.py`

Compares fixed-orbital `APSG` with OO-APSG (`APSG_CASSCF`) for square
H4/STO-3G and prints 1-RDM eigenvalues in the final active MO basis.

## `h4_oo_ssg.py`

Compares `APSG` with `SSG` (fixed orbitals, greedy subspace moves) and runs
OO-SSG (`SSG_CASSCF`) for square H4/STO-3G.

## `h2o_oo_gvbpp.py`

Runs `GVBPP` and OO-GVB-pp (`GVBPP_CASSCF`) for H2O/STO-3G with
Boys-localized initial active orbitals and prints per-pair analysis and the
orbital-optimization energy lowering.

## `h2o_ccpvdz_gvbpp.py`

Runs `GVBPP` and OO-GVB-pp for H2O/cc-pVDZ (Cartesian d functions, 25 basis
functions, 6 active orbitals, 10 active electrons; geminal blocks
`((0,), (1,), (2,), (3,), (4, 5))`) and prints the energy lowering from
orbital optimization and final 1-RDM eigenvalues.

## `lih_ssg.py`

Runs APSG (default partition), fixed-orbital `SSG` (single-orbital subspace
moves) and OO-SSG (`SSG_CASSCF`) for LiH/6-31G (all 11 orbitals and 4
electrons active), and prints the subspace moves and final 1-RDM eigenvalues.

## `h2_pccd.py`

Compares projected pCCD/AP1roG with the variational VpCCD variant and with
DOCI/FCI for H2/STO-3G, both in fixed RHF orbitals and with orbital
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
