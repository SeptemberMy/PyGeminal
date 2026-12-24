"""Example: orbital-optimized APIG (OO-APIG) for N2/6-31G.

Mirrors the PySCF ``pyscf/doci`` example: N2 with a 2.0 Angstrom bond,
6-31G basis, 18 spatial orbitals and 14 electrons (7 electron pairs,
seniority-zero space dimension C(18, 7) = 31824).

Run from the project root after ``pip install -e .``:

    python examples/n2_oo_apig.py

OO-APIG optimizes the active-space orbitals together with the geminal
coefficients C through PySCF's ``mc1step.CASSCF`` driver; the geminal
coefficients are warm-started between micro iterations.
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import APIG
from pygeminal.mcscf import CASSCF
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

    ncas, nelecas = 18, 14

    # Fixed RHF MOs: only the geminal coefficients C are optimized.
    with Timer() as t_fixed:
        fixed = APIG.from_mf(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            nstarts=1,
            seed=3,
            maxiter=3000,
            gtol=1e-5,
            ftol=1e-12,
            verbose=False,
        ).run()
    print("APIG (fixed RHF MOs): %.12f  (%.3f s)" % (fixed.e_tot, t_fixed.elapsed))

    # Orbital-optimized APIG: orbitals are optimized by PySCF mc1step.CASSCF
    # while the inner APIG solve reuses the previous geminal coefficients C.
    with Timer() as t_oo:
        mc = CASSCF(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            nstarts=1,
            seed=3,
            maxiter=3000,
            gtol=1e-5,
            ftol=1e-12,
            apig_verbose=False,
        )
        mc.verbose = 4
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()

    print("OO-APIG energy: %.12f  (%.3f s)" % (e_tot, t_oo.elapsed))
    print("OO-APIG converged:", mc.converged)
    print("energy lowering from orbital optimization: %.3e Ha" % (fixed.e_tot - e_tot))
    print("geminal coefficients C (active MO basis, columns normalized):")
    print(np.asarray(mc.fcisolver.last_solver.coeffs))

    # Active-space 1-RDM eigenvalues from the final APIG wavefunction.
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    occ = np.linalg.eigvalsh(dm1)
    print("1-RDM eigenvalues in final active MO basis:", np.array2string(occ, precision=6))
    print("E(CI) = %.12f" % e_cas)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
