"""Example: SSG (strongly orthogonal geminals, closed-shell RSSG) for LiH/6-31G.

All 6-31G basis functions are active (ncas = mol.nao), with all four
electrons correlated (nelecas = 4, i.e. two geminals/pairs).  SSG with
fixed MOs (variational subspace partition by single-orbital moves) and SSG
with orbital optimization (variational subspaces + orbital optimization
through PySCF mc1step.CASSCF) are both computed.

Run from the project root after ``pip install -e .``:

    python examples/lih_ssg.py
"""

import numpy as np
from pyscf import gto, scf

from PyGeminal import APSG, SSG
from PyGeminal.apsg import default_subspaces
from PyGeminal.mcscf import SSG_CASSCF
from PyGeminal.runtime import Timer, configure_runtime


def main():
    total = Timer().start()
    mol = gto.M(
        atom="Li 0.000000 0.000000 0.000000; H 0.000000 0.000000 1.776000",
        basis="6-31g",
        unit="Angstrom",
        verbose=0,
    )
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = scf.RHF(mol).run()
    print("nao = %d  nelec = %d" % (mol.nao, mol.nelectron))
    print("RHF energy: %.12f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    ncas = mol.nao
    nelecas = mol.nelectron
    npair = nelecas // 2
    subs = default_subspaces(ncas, npair)
    print("initial geminal subspaces:", subs)

    # Reference APSG with the default partition (fixed orbitals and subspaces).
    with Timer() as t_apsg:
        apsg = APSG.from_mf(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            subspaces=subs,
            verbose=False,
        ).run()
    print("APSG (fixed MOs, default partition): %.12f  (%.3f s)" % (apsg.e_tot, t_apsg.elapsed))

    # Fixed MOs: variationally optimize the geminal subspaces.
    with Timer() as t_ssg:
        ssg = SSG.from_mf(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            subspaces=subs,
            verbose=False,
        ).run()
    print(
        "SSG (fixed MOs): %.12f  final subspaces=%s  moves=%d  (%.3f s)"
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

    # SSG with orbital optimization (subspaces + orbitals varied).
    with Timer() as t_oo:
        mc = SSG_CASSCF(
            mf,
            ncas,
            nelecas,
            subspaces=subs,
            tol=1e-10,
            max_cycle=200,
            apsg_verbose=False,
            max_subspace_cycle=20,
            ssg_verbose=False,
        )
        mc.max_cycle_macro = 200
        mc.conv_tol = 1e-7
        e_tot = mc.kernel()[0]
    print(
        "SSG: %.12f  converged=%s  subspace_converged=%s  final subspaces=%s  (%.3f s)"
        % (e_tot, mc.converged, mc.subspace_converged, mc.fcisolver.subspaces,
           t_oo.elapsed)
    )
    print("energy lowering from orbital optimization: %.3e Ha" % (ssg.e_tot - e_tot))

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
