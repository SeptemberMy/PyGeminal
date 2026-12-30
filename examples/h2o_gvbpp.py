"""Example: GVB-pp for H2O/STO-3G (fixed MOs and orbital-optimized).

Run from the project root (after ``pip install -e .``):

    python examples/h2o_gvbpp.py
"""

import numpy as np
from pyscf import gto, lo

from PyGeminal import GVBPP, stable_rhf
from PyGeminal.mcscf import GVBPP_CASSCF
from PyGeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        basis="sto-3g",
        verbose=0,
    )
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    with Timer() as t_fixed:
        gvb = GVBPP.from_mf(mf, ncas=7, nelecas=10, verbose=False).run()
    gvb.analyze()
    print("GVB-pp (fixed MOs): %.12f  (%.3f s)" % (gvb.e_tot, t_fixed.elapsed))

    # Start orbital optimization from Boys-localized active orbitals to avoid
    # the near-RHF local stationary points of the canonical RHF start.
    mf_loc = mf.copy()
    mf_loc.mo_coeff = lo.Boys(mol, mf.mo_coeff).kernel()
    with Timer() as t_oo:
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
    print("GVB-pp: %.12f  (%.3f s)" % (e_tot, t_oo.elapsed))
    print("energy lowering from orbital optimization: %.3e Ha" % (gvb.e_tot - e_tot))
    print("GVB-pp converged:", mc.converged)

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
