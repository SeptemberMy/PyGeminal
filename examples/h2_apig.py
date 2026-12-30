"""Example: APIG for H2/STO-3G (P = 1; APIG is exact in the pair space).

Run from the project root after ``pip install -e .``:

    python examples/h2_apig.py
"""

import numpy as np
from pyscf import gto

from PyGeminal import APIG, stable_rhf
from PyGeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    # Single geminal in the 2-orbital space (P = nelec/2 = 1).
    with Timer() as t_apig:
        solver = APIG.from_mf(mf, ncas=2, nelecas=2, nstarts=3, seed=3, verbose=True)
        solver.run()
    solver.analyze()
    print("geminal coefficients C (2 x 1):")
    print(solver.coeffs)
    print("natural orbital occupations:", 2.0 * solver.density.n)
    print("APIG time: %.3f s" % t_apig.elapsed)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
