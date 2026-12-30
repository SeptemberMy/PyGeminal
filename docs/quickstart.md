# Quick start

All molecular examples start from a PySCF molecule and mean-field object.
`stable_rhf` runs RHF and re-optimizes from stability-analysis orbitals when
an internal SCF instability is detected, which is useful for reproducible
orbital bases.  Call `configure_runtime(mol)` after creating the molecule to
apply thread/memory limits (see {doc}`runtime`); `Timer` measures elapsed
wall time.

## APIG

```python
from pyscf import gto
from PyGeminal import APIG, stable_rhf

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
mf = stable_rhf(mol)

solver = APIG.from_mf(
    mf, ncas=2, nelecas=2, nstarts=3, seed=0, verbose=False
).run()
print(solver.e_tot)
print(solver.coeffs)
solver.analyze()
```

## APSG and GVB-pp

```python
from pyscf import gto
from PyGeminal import APSG, GVBPP, stable_rhf

mol = gto.M(
    atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
    basis="sto-3g",
    verbose=0,
)
mf = stable_rhf(mol)
subspaces = ((0, 2), (1, 3))

apsg = APSG.from_mf(
    mf, ncas=4, nelecas=4, subspaces=subspaces, verbose=False
).run()
gvb = GVBPP.from_mf(
    mf, ncas=4, nelecas=4, subspaces=subspaces, verbose=False
).run()
print(apsg.e_tot, gvb.e_tot)
gvb.analyze()
```

## SSG/RSSG

```python
from PyGeminal import SSG, stable_rhf
from PyGeminal.apsg import default_subspaces
from PyGeminal.mcscf import SSG_CASSCF

# continuing with the H4/STO-3G mf from the APSG/GVB-pp example above
subspaces = default_subspaces(4, 2)
ssg = SSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subspaces, verbose=False).run()
print(ssg.e_tot, ssg.subspaces)

mc = SSG_CASSCF(mf, 4, 4, subspaces=subspaces, apsg_verbose=False)
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
mc.canonicalization = False
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
```

## pCCD / AP1roG

```python
from PyGeminal import PCCD, VPCCD, stable_rhf

pccd = PCCD.from_mf(mf, ncas=4, nelecas=4, verbose=False).run()
print(pccd.e_tot, pccd.converged, pccd.t)
vpccd = VPCCD.from_mf(mf, ncas=4, nelecas=4, verbose=False).run()
print(vpccd.e_tot)
```

For orbital optimization use `PCCD_CASSCF` (vOO-pCCD, projected amplitudes
with Lagrange multipliers) or `VPCCD_CASSCF` (variational pCCD, VpCCD) from
`PyGeminal.mcscf`. The `occ_orbitals` argument can be used to choose a custom
set of reference occupied orbitals in the active space.

## Orbital optimization

The `PyGeminal.mcscf` module wraps the APIG, APSG, GVB-pp, SSG, pCCD/AP1roG,
VpCCD and DOCI solvers in PySCF's `mc1step.CASSCF` driver:

```python
from PyGeminal.mcscf import CASSCF, APSG_CASSCF, GVBPP_CASSCF, SSG_CASSCF

mc = CASSCF(mf, 4, 4, nstarts=3, seed=0)
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
```

`CASCI(mf, ncas, nelecas)` gives the fixed-orbital variant.

## Determinant-string CI

```python
from PyGeminal import (
    ci_from_det_strings,
    determinant_energy,
    enumerate_det_strings,
    load_det_strings,
    load_gamess_system,
)
from PyGeminal.integrals import mo_space_integrals

# From a GAMESS-US punch file ($DATA geometry/basis + $VEC MOs):
mol, mo_all = load_gamess_system("job.dat")
norb, nelec = 6, (2, 2)
h1, h2, ecore = mo_space_integrals(mol, mo_all[:, :norb])

# A determinant-string file, or enumerate the full active space:
det_strings = enumerate_det_strings(norb, nelec)
res = ci_from_det_strings(
    h1, h2, ecore, norb, nelec, det_strings, spin_adapted=True
)
print(res["diag"].min(), res["E_det"][0], res["E_csf"][0])

# Diagonal energy of one determinant string:
e_det = determinant_energy(det_strings[0], h1, h2, ecore, norb, nelec)
```

See {doc}`tools/detsrtingci` and {doc}`tools/read_gamess_data` for details.
