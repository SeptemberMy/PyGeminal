"""Example: APIG for H2/STO-3G (P = 1; APIG is exact in the pair space).

Run from the project root after ``pip install -e .``:

    python examples/h2_apig.py
"""

import numpy as np
from pyscf import gto

from pygeminal import APIG, stable_rhf


def main():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
    mf = stable_rhf(mol)
    print("RHF energy: %.12f" % mf.e_tot)

    # Single geminal in the 2-orbital space (P = nelec/2 = 1).
    solver = APIG.from_mf(mf, ncas=2, nelecas=2, nstarts=3, seed=3, verbose=True)
    solver.run()
    solver.analyze()
    print("geminal coefficients C (2 x 1):")
    print(solver.coeffs)
    print("natural orbital occupations:", 2.0 * solver.density.n)


if __name__ == "__main__":
    main()
