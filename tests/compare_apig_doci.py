"""Compare APIG against exact seniority-zero CI (DOCI) for small molecules.

Run from the project root after ``pip install -e .``:

    python tests/compare_apig_doci.py

For each system the script builds the seniority-zero Hamiltonian in the
canonical RHF MO basis, optimizes APIG, and diagonalizes the full pair-space
Hamiltonian (DOCI) with PySCF's Davidson solver (``PyGeminal.pairci``).  The
gap E_APIG - E_DOCI is the model error of APIG.
"""

import numpy as np

from pyscf import gto

from PyGeminal import APIG, PairSpace, pairci, stable_rhf


SYSTEMS = [
    ("H2/STO-3G", "H 0 0 0; H 0 0 1.4", "sto-3g", 2, 2),
    ("H4(square)/STO-3G", "H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0", "sto-3g", 4, 4),
    ("H8(linear, 1.0 A)/STO-3G", "H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0; H 0 0 4.0; H 0 0 5.0; H 0 0 6.0; H 0 0 7.0", "sto-3g", 8, 8),
    ("H2O/STO-3G", "O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", "sto-3g", 7, 10),
]


def main():
    for name, atom, basis, ncas, nelecas in SYSTEMS:
        mol = gto.M(atom=atom, basis=basis, verbose=0)
        mf = stable_rhf(mol)
        solver = APIG.from_mf(
            mf, ncas=ncas, nelecas=nelecas, nstarts=4, seed=2026, maxiter=800, verbose=False
        ).run()
        problem = solver.problem
        space = PairSpace(problem.norb, problem.npair)
        e_doci, _, converged = pairci.solve(problem, space=space, tol=1e-10)
        if not converged:
            e_doci = float("nan")
        gap = solver.e_tot - e_doci
        print(
            "%-26s K=%2d P=%2d dim=%5d  E_RHF=%14.9f  E_APIG=%14.9f  E_DOCI=%14.9f  gap=%9.2e Ha"
            % (name, problem.norb, problem.npair, space.dim, mf.e_tot, solver.e_tot, e_doci, gap)
        )


if __name__ == "__main__":
    main()
