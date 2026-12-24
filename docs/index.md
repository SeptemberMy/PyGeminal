# pygeminal

Geminal-based electronic structure methods built on top of
[PySCF](https://pyscf.org).

pygeminal provides wavefunction models and utilities for seniority-zero
geminal methods, orbital optimization through PySCF's CASSCF machinery, and
tools for determinant-string CI and GAMESS-US punch files.

## Implemented methods

- **APIG** (antisymmetrized product of interacting geminals)
- **APSG** (antisymmetrized product of strongly orthogonal geminals)
- **GVB-pp** (perfect-pairing generalized valence bond)
- **SSG/RSSG** (strongly orthogonal geminals with variational subspaces)
- **pCCD/AP1roG** (pair coupled cluster doubles / 1-reference-orbital
  geminals) and its variational variant **VpCCD**
- **DOCI** reference solver (`pairci`)
- Orbital optimization for all of the above through `pygeminal.mcscf`
- Determinant-string CI (`pygeminal.detsrtingci`)
- GAMESS punch-file readers (`pygeminal.read_gamess_data`)
- Runtime helpers for thread/memory settings and wall-clock timing
  (`pygeminal.runtime`: `configure_runtime`, `Timer`)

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
