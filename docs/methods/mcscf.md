# Orbital optimization (`PyGeminal.mcscf`)

`PyGeminal.mcscf` adapts the geminal solvers to PySCF's
`mc1step.CASSCF` / `casci.CASCI` drivers. Orbital gradients, approximate
Hessians, micro/macro iterations and canonicalization are handled by PySCF;
this module only supplies the FCI-like solver interface and warm starts.

**Naming note:** the suffixes `CASCI` and `CASSCF` follow PySCF's driver
naming and do **not** mean conventional CASCI/CASSCF calculations.  The
active-space CI solver is replaced by the method in the table below
(APIG, DOCI, APSG, GVB-pp, SSG/RSSG, pCCD/AP1roG, VpCCD): `*_CASCI`
means the orbitals are fixed (no orbital optimization) and `*_CASSCF`
means the orbitals are optimized.  Outputs from the examples and tests
label fixed-orbital results as `<method> (fixed MOs)`.  For APSG, GVB-pp
and SSG/RSSG, whose literature definition includes orbital optimization,
the orbital-optimized result carries the bare method name (`APSG`,
`GVB-pp`, `SSG`); for APIG, DOCI, pCCD/AP1roG and VpCCD, which are normally
defined with fixed orbitals, the orbital-optimized result uses the `OO-`
prefix (`OO-APIG`, `OO-DOCI`, `OO-pCCD`, `OO-VpCCD`).

## Classes

| Class | Fixed-orbital | Orbital-optimized |
|---|---|---|
| APIG | `CASCI` | `CASSCF` |
| DOCI | `DOCI_CASCI` | `DOCI_CASSCF` |
| APSG | `APSG_CASCI` | `APSG_CASSCF` |
| GVB-pp | `GVBPP_CASCI` | `GVBPP_CASSCF` |
| SSG/RSSG | `SSG_CASCI` | `SSG_CASSCF` |
| pCCD/AP1roG | `PCCD_CASCI` | `PCCD_CASSCF` |
| VpCCD (variational pCCD) | `VPCCD_CASCI` | `VPCCD_CASSCF` |

All classes accept `(mf_or_mol, ncas, nelecas, ncore=None, ...)` and return
`(e_tot, e_cas, ci, mo_coeff, mo_energy)` from `kernel()`. APIG/APSG/GVB-pp
kwargs are forwarded to the underlying solver. `DOCI_CASCI`/`DOCI_CASSCF`
forward keyword arguments (`tol`, `max_cycle`, `max_space`, `tol_residual`) to
`PyGeminal.pairci.solve` and reuse the previous pair-space eigenvector as the
Davidson initial guess between micro iterations.

## Example

```python
from pyscf import gto
from PyGeminal import stable_rhf
from PyGeminal.mcscf import CASSCF, APSG_CASSCF

mol = gto.M(
    atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
    basis="sto-3g",
    verbose=0,
)
mf = stable_rhf(mol)

mc = CASSCF(mf, 4, 4, nstarts=3, seed=0, verbose=False)
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
print(e_tot, mc.converged)

dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
```

## APSG example with orbital optimization

```python
from PyGeminal.mcscf import APSG_CASSCF

mc = APSG_CASSCF(
    mf,
    4,
    4,
    subspaces=((0, 2), (1, 3)),
    tol=1e-10,
    apsg_verbose=False,
)
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
mc.canonicalization = False
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
print(mc.converged)
```

## Common settings

- `mc.max_cycle_macro`: maximum number of macro iterations (default is
  PySCF's value; 50-300 is typical for small molecules).
- `mc.conv_tol`: macro convergence threshold.
- `mc.canonicalization = False`: disables extra active-space rotations when
  the geminal energy is invariant or the canonicalization is not desired.
- `mc.ci`: solver-specific wavefunction object (APIG vector / geminal
  coefficient matrix for APSG, GVB-pp and SSG).
- `mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)` gives spin-traced
  1- and 2-RDMs in the active MO basis.

For `APSG_CASSCF`, `GVBPP_CASSCF` and `SSG_CASSCF`, pass
`apsg_verbose=False` (or `gvb_kwargs`/`ssg_kwargs`) to suppress inner solver
output. `SSG_CASSCF` additionally exposes `subspace_converged`,
`subspace_history` and `mc.fcisolver.subspaces`.

For `PCCD_CASSCF`, the effective (relaxed) density matrices of the pCCD
Lagrangian are passed to PySCF, which optimizes the orbitals variationally
(vOO-pCCD); `PCCD_CASCI` keeps the orbitals fixed. `occ_orbitals` selects the
reference occupied orbitals of the active space. `VPCCD_CASSCF` optimizes the
orbitals of the variational pCCD (VpCCD) wavefunction using its physical
RDMs.
`pccd_verbose=False` / `vpccd_verbose=False` control inner solver output.
