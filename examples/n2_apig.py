"""N2/6-31G example: compare APIG and DOCI (fixed RHF orbitals).

N2 with a 2.0 Angstrom bond, 6-31G basis, 18 spatial orbitals and 14
electrons (7 electron pairs, so the seniority-zero space has dimension
C(18, 7) = 31824).

Run from the project root after ``pip install -e .``:

    python examples/n2_apig.py

Notes:
    * ``symmetry=True`` fixes the orientation of degenerate pi orbitals.
      Without it, rotations within the degenerate pi subspace change the
      fixed-orbital DOCI/APIG basis and therefore their energies.
    * Plain RHF is used here; ``pygeminal.stable_rhf`` can converge to a
      different (symmetry-broken) RHF stationary point for this stretched
      geometry.
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import APIG, PairSpace, pairci
from pygeminal.integrals import active_space_integrals
from pygeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(
        atom="N 0 0 0; N 0 0 2.",
        basis="6-31g",
        symmetry=True,
        verbose=0,
    )
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = scf.RHF(mol).run()
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    # Same active space as the PySCF DOCI example: 18 orbitals, 14 electrons.
    ncas, nelecas = 18, 14
    with Timer() as t_int:
        problem, _ = active_space_integrals(mf, ncas=ncas, nelecas=nelecas)
    space = PairSpace(problem.norb, problem.npair)
    print(
        "active space: norb=%d  npair=%d  dim=%d  ecore=%.12f"
        % (problem.norb, problem.npair, space.dim, problem.ecore)
    )

    # Exact DOCI in the seniority-zero space (same Hamiltonian as APIG).
    with Timer() as t_doci:
        e_doci, vec_doci, conv_doci = pairci.solve(
            problem, tol=1e-10, max_cycle=300
        )
    print("DOCI (fixed RHF MOs): %.12f  converged=%s  (%.3f s)"
          % (e_doci, conv_doci, t_doci.elapsed))

    # Variational APIG in the same active space / MO basis.
    with Timer() as t_apig:
        solver = APIG(
            problem,
            nstarts=1,
            seed=3,
            maxiter=3000,
            gtol=1e-5,
            ftol=1e-12,
            verbose=True,
        ).run()
    solver.analyze()
    print("APIG (fixed RHF MOs): %.12f  (%.3f s)" % (solver.e_tot, t_apig.elapsed))
    print("APIG converged: %s  |grad_C|=%.3e" % (solver.converged, solver.optimality))
    print("APIG - DOCI = %.3e Ha" % (solver.e_tot - e_doci))
    print("natural orbital occupations (2 n_p):")
    print(np.array2string(2.0 * solver.density.n, precision=6))
    print("integrals time: %.3f s" % t_int.elapsed)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
