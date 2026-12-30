# DOCI reference (`pairci`)

Exact seniority-zero CI (DOCI) used as a variational reference for the
geminal models. The solver reuses PySCF's Davidson eigensolver and diagonal
preconditioner.

## Entry points

- `PyGeminal.pairci.solve(problem, space=None, x0=None, tol=1e-10, max_cycle=200, max_space=12, tol_residual=None, verbose=0)`
- `PyGeminal.pairci.kernel(h1e, eri, norb, nelec, ecore=0.0, **kwargs)`
- `PyGeminal.mcscf.DOCI_CASCI` / `PyGeminal.mcscf.DOCI_CASSCF`: fixed-orbital
  and orbital-optimized DOCI using PySCF's `casci.CASCI` / `mc1step.CASSCF`
  driver with `PyGeminal.mcscf.DOCIFCISolver` as the FCI-like adapter; the
  wavefunction is seniority-zero DOCI, not a full CASCI/CASSCF wavefunction.

`solve` returns `(e_tot, vec, converged)`, where `vec` is the normalized
eigenvector in the pair-space basis. `kernel` returns `(e_tot, vec)`.

## Example

```python
from pyscf import gto
from PyGeminal import PairHamiltonian, pairci, stable_rhf
from PyGeminal.integrals import active_space_integrals

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
mf = stable_rhf(mol)

problem, meta = active_space_integrals(mf, ncas=2, nelecas=2)
e_tot, vec, converged = pairci.solve(problem)
print(e_tot, converged)
```

Low-level integral interface:

```python
from PyGeminal import pairci

e_tot, vec = pairci.kernel(h1e, eri, norb, nelec, ecore=ecore)
```

## Notes

- Only closed-shell singlets (equal alpha and beta electron numbers) are
  supported, matching the seniority-zero pair-space representation.
- The full pair-space dimension is `C(norb, npair)`; the Davidson solver
  avoids dense diagonalization for larger active spaces.
