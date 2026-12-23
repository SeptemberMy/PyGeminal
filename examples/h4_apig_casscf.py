"""Example: orbital-optimized APIG (APIG-CASSCF) for square H4/STO-3G.

Run from the project root (after ``pip install -e .``):

    python examples/h2_apig.py          # fixed-orbital APIG
    python examples/h4_apig_casscf.py   # CASSCF-driven orbital optimization
"""

import numpy as np
from pyscf import gto

from pygeminal import APIG, stable_rhf
from pygeminal.mcscf import CASSCF


def main():
    mol = gto.M(
        atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
        basis="sto-3g",
        verbose=0,
    )
    mf = stable_rhf(mol)
    print("RHF energy: %.12f" % mf.e_tot)

    # Fixed RHF MO basis: only the geminal coefficients C are optimized.
    fixed = APIG.from_mf(
        mf, ncas=4, nelecas=4, nstarts=4, seed=11, maxiter=1000, verbose=False
    ).run()
    print("APIG (fixed RHF MOs): %.12f" % fixed.e_tot)

    # Orbital optimization delegated to PySCF mc1step.CASSCF.
    mc = CASSCF(mf, ncas=4, nelecas=4, nstarts=2, seed=11, maxiter=1000)
    mc.max_cycle_macro = 50
    mc.conv_tol = 1e-7
    e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
    print("APIG-CASSCF (optimized MOs): %.12f" % e_tot)
    print("energy lowering from orbital optimization: %.3e Ha" % (fixed.e_tot - e_tot))
    print("CASSCF converged:", mc.converged)
    print("geminal coefficients (active MO basis, columns normalized):")
    print(mc.fcisolver.last_solver.coeffs)

    # Active-space 1-particle natural occupations from the APIG RDM.
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    occ = np.linalg.eigvalsh(dm1)
    print("1-RDM eigenvalues in final active MO basis:", np.array2string(occ, precision=6))
    print("E(CI) = %.12f" % e_cas)


if __name__ == "__main__":
    main()
