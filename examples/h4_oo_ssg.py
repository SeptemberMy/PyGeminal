"""Example: RSSG (strongly orthogonal geminals with variational subspaces) for H4/STO-3G.

Run from the project root (after ``pip install -e .``):

    python examples/h4_oo_ssg.py
"""

import numpy as np
from pyscf import gto

from pygeminal import APSG, SSG, stable_rhf
from pygeminal.apsg import default_subspaces
from pygeminal.mcscf import SSG_CASSCF
from pygeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(
        atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
        basis="sto-3g",
        verbose=0,
    )
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)
    subs = default_subspaces(4, 2)
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    with Timer() as t_apsg:
        apsg = APSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
    print("APSG (fixed partition %s): %.12f  (%.3f s)"
          % (apsg.subspaces, apsg.e_tot, t_apsg.elapsed))

    with Timer() as t_ssg:
        ssg = SSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
    print(
        "SSG (fixed orbitals): %.12f  final subspaces=%s  moves=%d  (%.3f s)"
        % (ssg.e_tot, ssg.subspaces, len(ssg.move_history), t_ssg.elapsed)
    )
    for rec in ssg.move_history:
        print(
            "  move orbital %d: block %d -> block %d  E: %.10f -> %.10f"
            % (
                rec["move"][2],
                rec["move"][0],
                rec["move"][1],
                rec["e_before"],
                rec["e_after"],
            )
        )

    with Timer() as t_oo:
        mc = SSG_CASSCF(
            mf,
            4,
            4,
            subspaces=subs,
            tol=1e-10,
            max_cycle=200,
            apsg_verbose=False,
            max_subspace_cycle=5,
            ssg_verbose=False,
        )
        mc.max_cycle_macro = 150
        mc.conv_tol = 1e-7
        e_tot = mc.kernel()[0]
    print(
        "OO-SSG: %.12f  converged=%s  subspace_converged=%s  final subspaces=%s  (%.3f s)"
        % (e_tot, mc.converged, mc.subspace_converged, mc.fcisolver.subspaces,
           t_oo.elapsed)
    )
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
