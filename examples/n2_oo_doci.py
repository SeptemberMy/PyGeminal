"""Example: exact DOCI and orbital-optimized DOCI (OO-DOCI) for N2/6-31G.

N2 with a 2.0 Angstrom bond, 6-31G basis, 18 spatial orbitals and 14
electrons (7 electron pairs, seniority-zero dimension C(18, 7) = 31824).

Run from the project root after ``pip install -e .``:

    python examples/n2_oo_doci.py

Here DOCI is solved with ``PyGeminal.pairci`` (PySCF's Davidson eigensolver)
and orbital optimization reuses PySCF's ``mc1step.CASSCF`` driver through
``PyGeminal.mcscf.DOCI_CASSCF``.
"""

import numpy as np
from pyscf import gto, scf

from PyGeminal import pairci
from PyGeminal.integrals import active_space_integrals
from PyGeminal.mcscf import DOCI_CASCI, DOCI_CASSCF
from PyGeminal.runtime import Timer, configure_runtime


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

    # Exact fixed-orbital DOCI (pair-space Davidson solver).
    with Timer() as t_doci:
        problem, _ = active_space_integrals(mf, ncas=ncas, nelecas=nelecas)
        e_doci, vec_doci, conv_doci = pairci.solve(
            problem, tol=1e-10, max_cycle=300
        )
    print("DOCI (fixed MOs, pairci): %.12f  converged=%s  (%.3f s)"
          % (e_doci, conv_doci, t_doci.elapsed))

    # Fixed-orbital DOCI through the fixed-orbital wrapper.
    with Timer() as t_casci:
        mc_ci = DOCI_CASCI(mf, ncas=ncas, nelecas=nelecas, tol=1e-10, max_cycle=300)
        mc_ci.verbose = 0
        e_casci = mc_ci.kernel()[0]
    print("DOCI (fixed MOs, wrapper): %.12f  (%.3f s)" % (e_casci, t_casci.elapsed))

    # Orbital-optimized DOCI via PySCF's mc1step.CASSCF driver.
    with Timer() as t_oo:
        mc = DOCI_CASSCF(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            tol=1e-10,
            max_cycle=300,
        )
        mc.verbose = 4
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()

    print("OO-DOCI energy: %.12f  (%.3f s)" % (e_tot, t_oo.elapsed))
    print("OO-DOCI converged:", mc.converged)
    print("energy lowering from orbital optimization: %.3e Ha" % (e_casci - e_tot))
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    occ = np.linalg.eigvalsh(dm1)
    print("1-RDM eigenvalues in final active MO basis:", np.array2string(occ, precision=6))
    print("E(CI) = %.12f" % e_cas)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
