"""Example: orbital-optimized pCCD for H2O/cc-pVDZ with a frozen O 1s core.

Water geometry (Angstrom, C2v), cc-pVDZ basis (spherical d functions, 24
basis functions), RHF reference, one frozen core orbital (O 1s,
``ncore = 1``), 23 active orbitals and 8 active electrons (4 electron pairs).

The example compares fixed RHF-orbital pCCD with variationally orbital-
optimized pCCD (vOO-pCCD), which corresponds to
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
from pygeminal.runtime import Timer, configure_runtime

# Water geometry in Angstrom (H-O-H, C2v).
ATOM = """
H   0.783837  -0.492236   0.000000
O   0.000000   0.062020   0.000000
H  -0.783837  -0.492236   0.000000
"""


def main():
    total = Timer().start()
    mol = gto.M(atom=ATOM, basis="cc-pvdz", verbose=0)
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)

    ncore = 1                      # frozen O 1s core
    ncas = mol.nao - ncore         # 23 active orbitals for spherical cc-pVDZ
    nelecas = mol.nelectron - 2 * ncore   # 8 active electrons (4 pairs)

    print("H2O/cc-pVDZ: nao=%d  nelec=%d" % (mol.nao, mol.nelectron))
    print("RHF energy (all-electron): %.12f  (%.3f s)"
          % (mf.e_tot, t_rhf.elapsed))
    print("Active space: ncore=%d  ncas=%d  nelecas=%d  (pairs=%d)"
          % (ncore, ncas, nelecas, nelecas // 2))

    # Fixed RHF orbitals, frozen O 1s core.
    with Timer() as t_fixed:
        pccd = PCCD.from_mf(
            mf, ncas=ncas, nelecas=nelecas, ncore=ncore, verbose=False
        ).run()
    print("pCCD (fixed RHF MOs, frozen core): %.12f  |R|=%.2e  converged=%s  (%.3f s)"
          % (pccd.e_tot, pccd.optimality, pccd.converged, t_fixed.elapsed))

    # Orbital-optimized pCCD (vOO-pCCD).
    with Timer() as t_oo:
        mc = PCCD_CASSCF(
            mf, ncas, nelecas, ncore=ncore, frozen=ncore, pccd_verbose=False
        )
        mc.verbose = 0
        mc.max_cycle_macro = 100
        mc.conv_tol = 1e-8
        mc.conv_tol_grad = 1e-5
        e_oo = mc.kernel()[0]
    print("OO-pCCD:                           %.12f  converged=%s  (%.3f s)"
          % (e_oo, mc.converged, t_oo.elapsed))
    print("Orbital optimization lowering:    %.6e Ha"
          % (pccd.e_tot - e_oo))

    # Final pCCD amplitudes from the last CASSCF macro-iteration.
    solver = mc.fcisolver.last_solver
    if solver is not None and solver.t is not None:
        print("Final amplitudes: shape=%s  max|t|=%.6f  norm=%.6f"
              % (solver.t.shape, float(np.max(np.abs(solver.t))),
                 float(np.linalg.norm(solver.t))))
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
