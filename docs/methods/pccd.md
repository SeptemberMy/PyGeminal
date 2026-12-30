# pCCD / AP1roG

Pair coupled cluster doubles (pCCD) is a seniority-zero coupled-cluster
method with pair-excitation amplitudes only. It is equivalent to the
antisymmetric product of 1-reference-orbital geminals (AP1roG): each geminal
carries one reference orbital and all geminals share the same virtual
orbitals. The cost is polynomial in the number of active orbitals.

## Wavefunction

For `K` active orbitals, `P` electron pairs and `V = K - P` virtual orbitals:

```text
|Psi> = exp(T) |Phi_0>,    T = sum_{i,a} t_i^a P_a^dagger P_i,
|Psi> = prod_i ( P_i^dagger + sum_a t_i^a P_a^dagger ) |0>.
```

The corresponding geminal coefficient matrix is `C = [I_occ; T]` (shape
`K x P`). The amplitudes are fixed by the projected Schroedinger equation

```text
R_i^a = <Phi_i^a | exp(-T) H exp(T) | Phi_0> = 0,
E     = E_core + H_diag(Phi_0) + sum_{i,a} t_i^a K_{a i}.
```

The energy is therefore not variational with respect to the amplitudes (as in
standard coupled-cluster theory). The variational alternative, VpCCD,
minimizes the Rayleigh quotient with respect to the amplitudes (and orbitals);
in the literature the projected variant is referred to as traditional pCCD
(TpCCD). `VPCCD` implements VpCCD for comparison.

## Entry points

- `PyGeminal.PCCD(problem, occ_orbitals=None, c0=None, tol=1e-10, max_cycle=200, diis_space=8, damping=1.0, solver="diis", solve_lambda=True, verbose=True)`
- `PCCD.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, occ_orbitals=None, **kwargs)`
- `PyGeminal.pccd.kernel(h1e, eri, norb, nelec, ecore=0.0, occ_orbitals=None, amplitudes0=None, **kwargs)`
- `PyGeminal.VPCCD(problem, occ_orbitals=None, c0=None, maxiter=500, gtol=1e-8, verbose=True)` (VpCCD, variational pCCD)
- `VPCCD.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, occ_orbitals=None, **kwargs)`
- `PyGeminal.pccd.vpccd_kernel(h1e, eri, norb, nelec, ecore=0.0, occ_orbitals=None, amplitudes0=None, **kwargs)`

`occ_orbitals` selects the `P` reference (occupied) orbitals in the active MO
basis; it defaults to `range(P)`. The remaining `K - P` orbitals are virtual
orbitals. The orbital order can also be changed by passing a custom
`mo_coeff` to `from_mf`.

## Example

```python
from pyscf import gto
from PyGeminal import PCCD, VPCCD, stable_rhf

mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
mf = stable_rhf(mol)

pccd = PCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
print(pccd.e_tot, pccd.t, pccd.converged)

vpccd = VPCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
print(vpccd.e_tot, vpccd.make_rdm1())
```

For a larger frozen-core example, see `examples/water_oopccd_ccpvdz.py`
(H2O/cc-pVDZ, frozen O 1s, 23 active orbitals, 4 electron pairs).

## Orbital optimization

Two orbital-optimization variants are available through
`PyGeminal.mcscf`:

- `PCCD_CASSCF`: variational orbital optimization of the standard projected
  pCCD (vOO-pCCD). The amplitude response is eliminated with Lagrange
  multipliers `lambda`, solved by `PyGeminal.pccd.solve_lambda`; the
  effective (relaxed) density matrices from the Lagrangian give the exact
  orbital gradient and are used by PySCF's `mc1step.CASSCF` driver.
- `VPCCD_CASSCF`: orbital optimization of VpCCD (variational pCCD) using its
  physical RDMs.

```python
from PyGeminal.mcscf import PCCD_CASSCF, VPCCD_CASSCF

mc = PCCD_CASSCF(mf, 2, 2, pccd_verbose=False)
mc.verbose = 0
mc.max_cycle_macro = 50
mc.conv_tol = 1e-7
e_tot = mc.kernel()[0]
```

`PCCD_CASCI` and `VPCCD_CASCI` are the fixed-orbital wrappers.

## Notes

- Only closed-shell singlets (seniority zero) are supported.
- The standard `PCCD` amplitudes come from the projected Schroedinger
  equation and obey a quadratic system that can have multiple solutions;
  `c0` can be used to provide a starting guess. For `P = 1` the physical
  ground-state amplitudes are used as the initial guess. When the default
  zero-amplitude start fails (for example near symmetry-enforced
  degeneracies where the equations are singular at `t = 0`), the solver
  retries from a perturbative estimate `t_i^a = -K_ai / Delta_i^a` and, for
  small active spaces, from a few deterministic perturbed starts with
  Newton iterations.
- `PCCD.make_rdm1()` and `make_rdm2()` return the effective (relaxed)
  density matrices of the Lagrangian, which are not guaranteed to be
  positive semidefinite. For small active spaces `make_physical_rdm12()`
  expands the state and returns the physical expectation-value RDMs.
- `VPCCD` builds the full seniority-zero state vector (`C(K, P)` size) and
  is intended for small active spaces.
