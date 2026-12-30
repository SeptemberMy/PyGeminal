# PyGeminal

Geminal-based electronic structure methods built on top of
[PySCF](https://pyscf.org).

PyGeminal provides geminal-based wavefunction models and utilities for
electronic structure calculations, orbital optimization through PySCF's
CASSCF/CASCI driver machinery (the wavefunction remains the selected method),
and tools for determinant-string CI and GAMESS-US punch files.

## Implemented methods

- **APIG** (antisymmetrized product of interacting geminals)
- **APSG** (antisymmetrized product of strongly orthogonal geminals)
- **GVB-pp** (perfect-pairing generalized valence bond)
- **SSG/RSSG** (strongly orthogonal geminals with variational subspaces)
- **pCCD/AP1roG** (pair coupled cluster doubles / 1-reference-orbital
  geminals) and its variational variant **VpCCD** (variational pCCD)
- **DOCI** reference solver (`pairci`)
- Orbital optimization for all of the above through `PyGeminal.mcscf`

```{toctree}
:maxdepth: 2
:caption: User guide

installation
quickstart
examples
runtime
```

```{toctree}
:maxdepth: 1
:caption: Methods

methods/apig
methods/apsg
methods/gvbpp
methods/ssg
methods/pccd
methods/pairci
methods/mcscf
```

```{toctree}
:maxdepth: 1
:caption: Tools

tools/detsrtingci
tools/read_gamess_data
tools/integrals
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/index
```
