# Determinant-string CI (`pygeminal.detsrtingci`)

Tools for CI in a subspace spanned by a user-supplied list of determinant
strings.

## Conventions

A determinant string has length `2 * norb`:

- character `2*i` is the alpha occupation of spatial orbital `i` (0 or 1);
- character `2*i + 1` is the beta occupation of spatial orbital `i`.

Example: for `norb = 6` and both electrons paired in orbitals 0 and 1, the
closed-shell determinant string is `111100000000`.

## Functions

- `det_string_to_ab(s, norb)` / `ab_to_det_string(A, B, norb)`: convert
  between strings and integer alpha/beta bitmasks.
- `det_address(A, B, norb, nelec)`: determinant index in PySCF's flattened
  FCI ordering.
- `enumerate_det_strings(norb, nelec)`: all determinant strings for
  `(n_alpha, n_beta)`.
- `load_det_strings(path, norb)`: read strings from a text file (blank lines
  and `#` comments are ignored; an optional `<index>:` prefix is stripped).
- `determinant_energy(det_string, h1eff, h2eff, ecore, norb, nelec)`:
  diagonal energy `<det|H|det>` from PySCF's `make_hdiag`.
- `build_fci_matrices(h1eff, h2eff, ecore, norb, nelec)`: dense `H` and
  `S^2` matrices in the full determinant space (small active spaces).
- `ci_from_det_strings(h1eff, h2eff, ecore, norb, nelec, det_strings,
  spin_adapted=True, tol=1e-8, mats=None)`: CI in the determinant subspace.
- `spin_adapted_csfs(det_strings, S2sub, norb, tol=1e-8)`: orthonormal
  singlet CSFs obtained from `S^2` blocks.
- `occ_string_to_det(occ_str, norb)`, `build_csf_vector(terms, norb, nelec)`,
  `ci_from_csf_defs(H, S2, norb, nelec, csf_defs, tol=1e-8)`: hand-written
  CSFs specified with occupation strings such as `"1a 2b 3a 4b"`.
- `solve_generalized_ci(H, S=None, tol=1e-8)`: symmetric or generalized
  diagonalization.
- `report_ci(res, title="CI")`: print a summary of `ci_from_det_strings`.

`ci_from_det_strings` returns a dictionary with:

- `H`, `S2`: submatrices in the determinant basis;
- `idx`: indices in the full determinant space;
- `diag`: diagonal of `H` (determinant energies);
- `E_det`: eigenvalues in the determinant subspace;
- `V`, `labels`, `H_csf`, `E_csf`: CSF basis and eigenvalues when
  `spin_adapted=True`.

## Example

```python
from pyscf import gto
from pygeminal import (
    ci_from_det_strings,
    determinant_energy,
    enumerate_det_strings,
    stable_rhf,
)
from pygeminal.integrals import mo_space_integrals

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
mf = stable_rhf(mol)
h1, h2, ecore = mo_space_integrals(mol, mf.mo_coeff)

norb, nelec = 2, (1, 1)
dets = enumerate_det_strings(norb, nelec)

res = ci_from_det_strings(
    h1, h2, ecore, norb, nelec, dets, spin_adapted=True
)
print(res["diag"].min())
print(res["E_det"][0])
print(res["E_csf"][0])

print(determinant_energy(dets[0], h1, h2, ecore, norb, nelec))
```

## Notes

- Each determinant string must have `n_alpha` alpha ones and `n_beta` beta
  ones matching `nelec = (n_alpha, n_beta)`.
- The dense matrices and subspace extraction are intended for small active
  spaces. Determinant-order indexing follows PySCF
  (`addr = addr_alpha * n_beta + addr_beta`).
