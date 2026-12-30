# APIG

Antisymmetrized product of interacting geminals in the seniority-zero space.

## Entry points

- `PyGeminal.APIG(problem, c0=None, nstarts=1, seed=0, maxiter=500, gtol=1e-8, ftol=1e-14, penalty=10.0, verbose=True)`
- `APIG.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, **kwargs)`
- `PyGeminal.apig.kernel(h1e, eri, norb, nelec, ecore=0.0, C0=None, **kwargs)`
- `PyGeminal.apig_vector(norb, npair, C)`

`from_mf` builds a `PairHamiltonian` from PySCF active-space integrals and
runs the solver. The low-level `apig.kernel` takes one- and two-electron
integrals directly in chemists' notation `(pq|rs)` and returns the solver
object.

## Example

```python
from pyscf import gto
from PyGeminal import APIG, stable_rhf

mol = gto.M(
    atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
    basis="sto-3g",
    verbose=0,
)
mf = stable_rhf(mol)

solver = APIG.from_mf(
    mf, ncas=4, nelecas=4, nstarts=3, seed=0, maxiter=1000, verbose=False
).run()
print(solver.e_tot)
print(solver.coeffs)          # (norb, npair), column norms fixed to one
solver.analyze()
dm1 = solver.make_rdm1()
```

## Attributes

- `e_tot`: total energy including the core/nuclear energy.
- `coeffs`: geminal coefficient matrix `C` of shape `(norb, npair)`.
- `density`: compact pair density object (`n`, `nn`, `M`).
- `converged`: optimizer convergence flag.
- `make_rdm1()`, `make_rdm2()`, `make_rdm12()`: spin-traced RDMs in the
  active MO basis.

## Notes

- The multi-start optimizer uses `nstarts` and `seed`; increasing `nstarts`
  helps with strongly correlated systems.
- For fixed-orbital and orbital-optimized APIG calculations through PySCF's
  CASCI/CASSCF drivers, use `PyGeminal.mcscf.CASCI` (fixed orbitals) and
  `PyGeminal.mcscf.CASSCF` (orbital optimization); the wavefunction is APIG
  in both cases, not a CASCI/CASSCF wavefunction (see {doc}`mcscf`).
- `APIG` is an exponential-cost reference for small active spaces. For
  polynomial-cost geminal models use {doc}`apsg`, {doc}`gvbpp` or {doc}`ssg`.
