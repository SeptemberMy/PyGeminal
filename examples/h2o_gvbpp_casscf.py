"""Example: GVB-pp and orbital-optimized GVB-pp for H2O/STO-3G.

Run from the project root (after ``pip install -e .``):

    python examples/h2o_gvbpp_casscf.py
"""

import numpy as np
from pyscf import gto, lo

from pygeminal import GVBPP, stable_rhf
from pygeminal.mcscf import GVBPP_CASSCF


def main():
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="sto-3g",
        verbose=0,
    )
    mf = stable_rhf(mol)
    print("RHF energy: %.12f" % mf.e_tot)

    gvb = GVBPP.from_mf(mf, ncas=7, nelecas=10, verbose=False).run()
    gvb.analyze()

    # Start orbital optimization from Boys-localized active orbitals to avoid
    # the near-RHF local stationary points of the canonical RHF start.
    mf_loc = mf.copy()
    mf_loc.mo_coeff = lo.Boys(mol, mf.mo_coeff).kernel()
    mc = GVBPP_CASSCF(
        mf_loc,
        ncas=7,
        nelecas=10,
        tol=1e-10,
        max_cycle=200,
        apsg_verbose=False,
    )
    mc.max_cycle_macro = 300
    mc.conv_tol = 1e-7
    mc.canonicalization = False
    e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()
    print("GVB-pp (optimized MOs): %.12f" % e_tot)
    print("energy lowering from orbital optimization: %.3e Ha" % (gvb.e_tot - e_tot))
    print("GVB-pp-CASSCF converged:", mc.converged)

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )


if __name__ == "__main__":
    main()
