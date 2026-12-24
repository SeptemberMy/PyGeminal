"""Example: pCCD/AP1roG for H2/STO-3G (fixed orbitals and orbital optimized).

pCCD (pair coupled cluster doubles) is identical to AP1roG (antisymmetric
product of 1-reference-orbital geminals).  This script compares the projected
pCCD energy with the variational VpCCD variant and with full CI.

Run from the project root after ``pip install -e .``:

    python examples/h2_pccd.py
"""

import numpy as np
from pyscf import fci, gto

from pygeminal import PCCD, VPCCD, pairci, stable_rhf
from pygeminal.mcscf import PCCD_CASSCF, VPCCD_CASSCF
from pygeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)
        e_fci = float(fci.FCI(mf).kernel()[0])
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    # fixed RHF orbitals
    with Timer() as t_fixed:
        pccd = PCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        vpccd = VPCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        e_doci, _, conv_doci = pairci.solve(pccd.problem, tol=1e-10)

    print("pCCD (fixed RHF MOs):  %.12f  |R|=%.2e  amplitudes=%s"
          % (pccd.e_tot, pccd.optimality, np.array2string(pccd.t.ravel(), precision=6)))
    print("VpCCD (fixed RHF MOs): %.12f" % vpccd.e_tot)
    print("DOCI reference:        %.12f  converged=%s" % (e_doci, conv_doci))
    print("FCI reference:         %.12f" % e_fci)
    print("fixed-orbital time: %.3f s" % t_fixed.elapsed)

    # orbital optimization: projected pCCD (Lagrange multipliers) vs VpCCD
    with Timer() as t_oo:
        mc = PCCD_CASSCF(mf, 2, 2, pccd_verbose=False)
        mc.verbose = 0
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        e_mc = mc.kernel()[0]
        print("OO-pCCD:           %.12f  converged=%s" % (e_mc, mc.converged))

        mc_v = VPCCD_CASSCF(mf, 2, 2, vpccd_verbose=False)
        mc_v.verbose = 0
        mc_v.max_cycle_macro = 50
        mc_v.conv_tol = 1e-7
        e_mc_v = mc_v.kernel()[0]
        print("OO-VpCCD:          %.12f  converged=%s" % (e_mc_v, mc_v.converged))
    print("orbital-optimization time: %.3f s" % t_oo.elapsed)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
