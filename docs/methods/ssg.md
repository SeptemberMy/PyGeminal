# SSG/RSSG

Strongly orthogonal geminals with variational optimization of the geminal
subspaces (spin-restricted closed-shell SSG/RSSG). The fixed-partition
wavefunction is the same as APSG; `SSG` additionally moves single orbitals
between geminals when that lowers the energy.

## Entry points

- `PyGeminal.SSG(problem, subspaces=None, c0=None, max_cycle=200, tol=1e-10, damping=1.0, verbose=True, optimize_subspaces=True, move_tol=1e-8, max_move_cycle=100)`
- `SSG.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, subspaces=None, **kwargs)`
- `PyGeminal.ssg.kernel(h1e, eri, norb, nelec, subspaces=None, ecore=0.0, **kwargs)`
- `PyGeminal.ssg.iter_single_orbital_moves(subspaces)`

## Example

```python
from pyscf import gto
from PyGeminal import SSG, stable_rhf
from PyGeminal.apsg import default_subspaces

mol = gto.M(
    atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
    basis="sto-3g",
    verbose=0,
)
mf = stable_rhf(mol)
subspaces = default_subspaces(4, 2)

ssg = SSG.from_mf(
    mf, ncas=4, nelecas=4, subspaces=subspaces, verbose=False
).run()
print(ssg.e_tot, ssg.subspaces)
print(ssg.move_history)
ssg.analyze()
```

## Orbital and subspace optimization

```python
from PyGeminal.mcscf import SSG_CASSCF

mc = SSG_CASSCF(
    mf,
    4,
    4,
    subspaces=default_subspaces(4, 2),
    tol=1e-10,
    apsg_verbose=False,
    max_subspace_cycle=5,
)
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
mc.canonicalization = False
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
print(mc.subspace_converged, mc.fcisolver.subspaces)
```

`SSG_CASSCF` alternates orbital optimization (through PySCF's 1-step CASSCF
driver) with the fixed-orbital subspace search; the wavefunction is still
RSSG/SSG.  `SSG_CASCI` performs fixed-orbital subspace optimization through
PySCF's CASCI driver (no orbital optimization).

## Notes

- `SSG(..., optimize_subspaces=False)` reduces to APSG.
- Subspace moves are accepted greedily when the fixed-orbital geminal SCF
  energy decreases by more than `move_tol`; `move_history` records each
  accepted move (orbital, source block, target block, energies).
- `SSG_CASSCF` exposes `subspace_converged` and `subspace_history` in
  addition to the usual orbital-optimization convergence flag
  (`mc.converged`).
- Orbital optimization is part of the SSG/RSSG method in the literature: the
  orbital-optimized result is labelled `SSG` (`SSG_CASSCF`), and the
  fixed-orbital variant `SSG (fixed MOs)` (`SSG_CASCI`).
