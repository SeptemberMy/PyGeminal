# GVB-pp

Perfect-pairing generalized valence bond. This is `APSG` with every geminal
subspace restricted to one or two orbitals.

## Entry points

- `PyGeminal.GVBPP(problem, subspaces=None, **kwargs)`
- `GVBPP.from_mf(mf, ncas, nelecas, ncore=None, mo_coeff=None, subspaces=None, **kwargs)`
- `PyGeminal.gvb.kernel(h1e, eri, norb, nelec, subspaces=None, ecore=0.0, **kwargs)`
- `PyGeminal.gvb.normalize_gvb_subspaces(norb, npair, subspaces=None)`

`normalize_gvb_subspaces` validates that each subspace has size 1 or 2
(hence `npair <= norb <= 2 * npair`).

## Example

```python
from pyscf import gto
from PyGeminal import GVBPP, stable_rhf

mol = gto.M(
    atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
    basis="sto-3g",
    verbose=0,
)
mf = stable_rhf(mol)

gvb = GVBPP.from_mf(
    mf, ncas=4, nelecas=4, subspaces=((0, 2), (1, 3)), verbose=False
).run()
print(gvb.e_tot)
info = gvb.analyze()          # info["pairs"] contains per-pair analysis
```

## Pair analysis

`gvb.analyze()` and `gvb.pair_analysis()` report, for each pair:

- `type`: `"correlated_pair"` (two orbitals) or `"closed_shell"` (one orbital);
- `orbitals`: active orbital indices;
- `coeffs`: geminal coefficients;
- `occupations`: spin-summed natural occupations.

## Orbital optimization

```python
from PyGeminal.mcscf import GVBPP_CASSCF

mc = GVBPP_CASSCF(
    mf, 4, 4, subspaces=((0, 2), (1, 3)), tol=1e-10, apsg_verbose=False
)
mc.max_cycle_macro = 100
mc.conv_tol = 1e-7
mc.canonicalization = False
e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
```

`GVBPP_CASCI` provides the fixed-orbital variant.

## Notes

- GVB-pp is a special case of APSG; for identical 1/2-orbital subspaces the
  fixed-orbital energies coincide.
- As with APSG, orbital optimization can have multiple stationary points;
  localized initial orbitals help for stretched bonds and dissociating
  systems.
- Orbital optimization is part of the GVB-pp method in the literature: the
  orbital-optimized result is labelled `GVB-pp` (`GVBPP_CASSCF`), and the
  fixed-orbital variant `GVB-pp (fixed MOs)` (`GVBPP_CASCI`).
