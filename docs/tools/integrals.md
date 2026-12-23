# Integral and SCF helpers (`pygeminal.integrals`)

## Functions

- `mo_space_integrals(mol, mo, ncore=0)`: transform AO integrals into an
  arbitrary MO basis and fold a closed-shell core. `mo` has shape
  `(nao, ncore + norb)` ordered as `[core | active]`; returns
  `(h1eff, h2eff, ecore)` with `h2eff` in chemists' notation.
- `active_space_integrals(mf, ncas, nelecas, ncore=None, mo_coeff=None)`:
  build a `PairHamiltonian` from a PySCF mean-field object and a CAS
  specification; returns `(problem, meta)`.
- `stable_rhf(mol, conv_tol=1e-10, max_cycle=200, max_stab_cycle=5)`:
  run RHF, check `mf.stability(return_status=True)` and restart from the
  stability-analysis orbitals when an internal instability is found.

Both integral helpers reuse PySCF's `mcscf.casci.CASCI.get_h1eff` /
`get_h2eff`.

## Example

```python
from pyscf import gto
from pygeminal import stable_rhf
from pygeminal.integrals import active_space_integrals, mo_space_integrals

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
mf = stable_rhf(mol)

# Effective one-electron Hamiltonian, active ERIs and core energy
h1, h2, ecore = mo_space_integrals(mol, mf.mo_coeff)

# PairHamiltonian for the seniority-zero geminal solvers
problem, meta = active_space_integrals(mf, ncas=2, nelecas=2)
print(problem.norb, problem.npair, meta["ncore"])
```

## Notes

- `stable_rhf` is intended for reproducible calculations on systems where
  RHF has multiple stationary points (for example square H4/STO-3G).
- With `ncore > 0`, place the doubly occupied core orbitals first in the MO
  matrix passed to `mo_space_integrals`.
