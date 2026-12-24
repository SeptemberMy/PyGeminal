"""Example: orbital-optimized pCCD for H2O/cc-pVDZ (frozen O 1s core).

Mirrors the PyBEST example ``src/pybest/data/examples/pccd/
water_oopccd_cc-pvdz.py``: same water geometry (``test/water.xyz``),
cc-pVDZ basis, RHF reference and one frozen core orbital (PyBEST
``AufbauOccModel`` selects ``ncore = 1`` automatically for oxygen), so that
total energies can be compared directly.

PyBEST ``ROOpCCD`` is its restricted orbital-optimized pCCD
(variational orbital optimization, i.e. vOO-pCCD).  Here it corresponds to
:class:`pygeminal.mcscf.PCCD_CASSCF` with ``ncore=1`` and ``frozen=1``
(PySCF convention: orbital 0, the O 1s, is excluded from correlation and
from orbital rotations).

Run from the project root:
    python -m examples.water_oopccd_ccpvdz
or, after ``pip install -e .``:
    python examples/water_oopccd_ccpvdz.py
"""

import numpy as np
from pyscf import gto

from pygeminal import PCCD, stable_rhf
from pygeminal.mcscf import PCCD_CASSCF

# Geometry from PyBEST src/pybest/data/test/water.xyz (Angstrom).
ATOM = """
H   0.783837  -0.492236   0.000000
O   0.000000   0.062020   0.000000
H  -0.783837  -0.492236   0.000000
"""


def main():
    mol = gto.M(atom=ATOM, basis="cc-pvdz", verbose=0)
    mf = stable_rhf(mol)

    ncore = 1                      # frozen O 1s (PyBEST auto_ncore)
    ncas = mol.nao - ncore         # 24 active orbitals for cc-pVDZ
    nelecas = mol.nelectron - 2 * ncore   # 8 active electrons (4 pairs)

    print("H2O/cc-pVDZ: nao=%d  nelec=%d" % (mol.nao, mol.nelectron))
    print("RHF energy (all-electron): %.12f" % mf.e_tot)
    print("Active space: ncore=%d  ncas=%d  nelecas=%d  (pairs=%d)"
          % (ncore, ncas, nelecas, nelecas // 2))

    # Fixed RHF orbitals, frozen O 1s core.
    pccd = PCCD.from_mf(
        mf, ncas=ncas, nelecas=nelecas, ncore=ncore, verbose=False
    ).run()
    print("pCCD (fixed RHF MOs, frozen core): %.12f  |R|=%.2e  converged=%s"
          % (pccd.e_tot, pccd.optimality, pccd.converged))

    # Orbital-optimized pCCD (vOO-pCCD), PyBEST ROOpCCD counterpart.
    mc = PCCD_CASSCF(
        mf, ncas, nelecas, ncore=ncore, frozen=ncore, pccd_verbose=False
    )
    mc.verbose = 0
    mc.max_cycle_macro = 100
    mc.conv_tol = 1e-8
    mc.conv_tol_grad = 1e-5
    e_oo = mc.kernel()[0]
    print("OO-pCCD:                           %.12f  converged=%s"
          % (e_oo, mc.converged))
    print("Orbital optimization lowering:    %.6e Ha"
          % (pccd.e_tot - e_oo))

    # Final pCCD amplitudes from the last CASSCF macro-iteration.
    solver = mc.fcisolver.last_solver
    if solver is not None and solver.t is not None:
        print("Final amplitudes: shape=%s  max|t|=%.6f  norm=%.6f"
              % (solver.t.shape, float(np.max(np.abs(solver.t))),
                 float(np.linalg.norm(solver.t))))


if __name__ == "__main__":
    main()
