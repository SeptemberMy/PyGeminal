"""Example: RSSG (strongly orthogonal geminals with variational subspaces) for H4/STO-3G.

Run from the project root (after ``pip install -e .``):

    python examples/h4_ssg_casscf.py
"""

import numpy as np
from pyscf import gto

from pygeminal import APSG, SSG, stable_rhf
from pygeminal.apsg import default_subspaces
from pygeminal.mcscf import SSG_CASSCF


def main():
    mol = gto.M(
        atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
        basis="sto-3g",
        verbose=0,
    )
    mf = stable_rhf(mol)
    subs = default_subspaces(4, 2)
    print("RHF energy: %.12f" % mf.e_tot)

    apsg = APSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
    print("APSG (fixed partition %s): %.12f" % (apsg.subspaces, apsg.e_tot))

    ssg = SSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
    print(
        "SSG (fixed orbitals): %.12f  final subspaces=%s  moves=%d"
        % (ssg.e_tot, ssg.subspaces, len(ssg.move_history))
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
        "SSG-CASSCF: %.12f  converged=%s  subspace_converged=%s  final subspaces=%s"
        % (e_tot, mc.converged, mc.subspace_converged, mc.fcisolver.subspaces)
    )


if __name__ == "__main__":
    main()
