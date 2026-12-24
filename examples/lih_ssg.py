"""Example: SSG (strongly orthogonal geminals, closed-shell RSSG) for LiH/6-31G.

Corresponds to the Q-Chem input:
    $molecule
    0 1
    Li  0.000000  0.000000  0.000000
    H   0.000000  0.000000  1.776000
    $end
    $rem
    JOBTYPE        sp
    METHOD         HF
    BASIS          6-31G
    SSG            1
    $end

Q-Chem's SSG=1 is applied to the full orbital space of the molecule; here all
6-31G basis functions are active (ncas = mol.nao), with all four electrons
correlated (nelecas = 4, i.e. two geminals/pairs).  Fixed-orbital SSG
(variational subspace partition by single-orbital moves) and orbital-
optimized SSG/OO-SSG (variational subspaces + orbital optimization through
PySCF mc1step.CASSCF) are both computed.

Run from the project root after ``pip install -e .``:

    python examples/lih_ssg.py
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import APSG, SSG
from pygeminal.apsg import default_subspaces
from pygeminal.mcscf import SSG_CASSCF


def main():
    mol = gto.M(
        atom="Li 0.000000 0.000000 0.000000; H 0.000000 0.000000 1.776000",
        basis="6-31g",
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    print("nao = %d  nelec = %d" % (mol.nao, mol.nelectron))
    print("RHF energy: %.12f" % mf.e_tot)

    ncas = mol.nao
    nelecas = mol.nelectron
    npair = nelecas // 2
    subs = default_subspaces(ncas, npair)
    print("initial geminal subspaces:", subs)

    # Reference APSG with the default partition (fixed orbitals and subspaces).
    apsg = APSG.from_mf(
        mf,
        ncas=ncas,
        nelecas=nelecas,
        subspaces=subs,
        verbose=False,
    ).run()
    print("APSG (fixed partition): %.12f" % apsg.e_tot)

    # Fixed RHF MOs: variationally optimize the geminal subspaces.
    ssg = SSG.from_mf(
        mf,
        ncas=ncas,
        nelecas=nelecas,
        subspaces=subs,
        verbose=False,
    ).run()
    print(
        "SSG (fixed RHF MOs): %.12f  final subspaces=%s  moves=%d"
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

    # Orbital-optimized SSG (subspaces + orbitals varied).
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
        "OO-SSG: %.12f  converged=%s  subspace_converged=%s  final subspaces=%s"
        % (e_tot, mc.converged, mc.subspace_converged, mc.fcisolver.subspaces)
    )
    print("energy lowering from orbital optimization: %.3e Ha" % (ssg.e_tot - e_tot))

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )


if __name__ == "__main__":
    main()
