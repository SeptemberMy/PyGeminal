# GAMESS punch-file readers (`pygeminal.read_gamess_data`)

Readers for GAMESS-US punch files (`.dat`) containing `$DATA` (geometry and
basis) and `$VEC` (MO coefficients) blocks.

## Functions

- `read_gamess_vec(path)`: read the `$VEC` block and return an
  `(nao, nmo)` MO coefficient array.
- `read_gamess_dat(path)`: parse `$DATA` and `$VEC`; returns a dictionary
  with keys:
  - `geom`: list of `(element, (x, y, z))`;
  - `basis`: `{element: [[l, [exp, coef], ...], ...]}` in PySCF basis format;
  - `mo`: `(nao, nmo)` MO coefficients, or `None` if no `$VEC` block.
- `load_gamess_system(path, basis=None, charge=0, unit="Angstrom", verbose=0)`:
  build a PySCF `Mole` from `$DATA` (or a supplied `basis`) and return
  `(mol, mo)`.

## Example

```python
from pygeminal import (
    ci_from_det_strings,
    load_det_strings,
    load_gamess_system,
)
from pygeminal.integrals import mo_space_integrals

mol, mo_all = load_gamess_system("job.dat")
print(mol.nelectron, mol.nao_nr(), mo_all.shape)

norb, nelec = 6, (2, 2)
h1, h2, ecore = mo_space_integrals(mol, mo_all[:, :norb])
dets = load_det_strings("dets.txt", norb)

res = ci_from_det_strings(
    h1, h2, ecore, norb, nelec, dets, spin_adapted=True
)
print(res["E_csf"][0])
```

## Notes

- `$DATA` parsing assumes the standard free-format layout produced by
  GAMESS for geometry and shells (`S/P/D/... nprim`, including `SP` shells).
  Symmetry, effective core potentials and other special blocks are not
  parsed.
- Basis coefficients are passed to PySCF as printed in `$DATA`; contracted
  shell normalization is performed by `pyscf.gto.M`.
- `$VEC` records are read as `imo iblk c1 ... c5` blocks with 1-based MO and
  block indices.
