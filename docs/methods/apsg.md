# APSG

Antisymmetrized product of strongly orthogonal geminals. Each geminal is
expanded in a fixed subspace of active orbitals and the geminal coefficients
are solved by geminal SCF.

## Entry points

- `pygeminal.APSG(problem, subspaces=None, c0=None, max_cycle=200, tol=1e-10, damping=1.0, verbose=True)`
- `APSG.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, subspaces=None, **kwargs)`
- `pygeminal.apsg.kernel(h1e, eri, norb, nelec, subspaces=None, ecore=0.0, **kwargs)`
- `pygeminal.apsg.default_subspaces(norb, npair)`
- `pygeminal.apsg.normalize_subspaces(norb, npair, subspaces=None)`
- `pygeminal.apsg.density_from_coeffs(subspaces, coeffs)`

`subspaces` is a partition of `range(norb)` into `npair` non-empty, disjoint
groups. If omitted, `default_subspaces` gives each geminal one RHF-occupied
orbital and distributes virtual orbitals round-robin.

## Example

```python
from pyscf import gto
from pygeminal import APSG, stable_rhf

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
print(apsg.e_tot)
apsg.analyze()
```

## Orbital optimization

```python
from pygeminal.mcscf import APSG_CASSCF

mc = APSG_CASSCF(
    mf, 4, 4, subspaces=((0, 2), (1, 3)), apsg_verbose=False
)
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
mc.canonicalization = False
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
```

## Notes

- The fixed-orbital solver returns `e_tot`, `coeffs`, `subspaces`,
  `density`, `converged`, `optimality` and `n_cycle`.
- Orbital optimization is non-convex. For water with STO-3G and the default
  partition, starting from canonical RHF orbitals can stall near the RHF
  solution; Boys-localized active orbitals and a larger `max_cycle_macro`
  (e.g. 200-300) are more robust. Check `mc.converged`.
- `APSG` is equivalent to `GVBPP` when every block has one or two orbitals.
