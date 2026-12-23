"""Example: APSG and orbital-optimized APSG for square H4/STO-3G.

Run from the project root (after ``pip install -e .``):

    python examples/h4_apsg_casscf.py
"""

import numpy as np
from pyscf import gto

from pygeminal import APSG, stable_rhf
from pygeminal.mcscf import APSG_CASSCF


def main():
    mol = gto.M(
        atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
        basis="sto-3g",
        verbose=0,
    )
    mf = stable_rhf(mol)
    print("RHF energy: %.12f" % mf.e_tot)

    subspaces = ((0, 2), (1, 3))
    fixed = APSG.from_mf(
        mf, ncas=4, nelecas=4, subspaces=subspaces, verbose=False
    ).run()
    fixed.analyze()
    print("APSG (fixed RHF MOs): %.12f" % fixed.e_tot)

    mc = APSG_CASSCF(
        mf,
        ncas=4,
        nelecas=4,
        subspaces=subspaces,
        tol=1e-10,
        max_cycle=200,
        apsg_verbose=False,
    )
    mc.max_cycle_macro = 50
    mc.conv_tol = 1e-7
    mc.canonicalization = False
    e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
    print("APSG-CASSCF (optimized MOs): %.12f" % e_tot)
    print("energy lowering from orbital optimization: %.3e Ha" % (fixed.e_tot - e_tot))
    print("CASSCF converged:", mc.converged)

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )


if __name__ == "__main__":
    main()
