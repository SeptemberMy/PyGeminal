"""Example: GVB-pp for H2O/cc-pVDZ (Cartesian d functions, 25 basis functions).

GVB-pp active space used here:
    ncas = 6, nelecas = 10 (5 electron pairs)
    geminal subspaces = 4 closed-shell (singleton) blocks + 1 correlated
    2-orbital block: ((0,), (1,), (2,), (3,), (4, 5))

The first four orbitals are treated as closed-shell core orbitals and
orbitals 4 and 5 form the correlated GVB pair.

Run from the project root after ``pip install -e .``:

    python examples/h2o_ccpvdz_gvbpp.py
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import GVBPP
from pygeminal.mcscf import GVBPP_CASSCF
from pygeminal.runtime import Timer, configure_runtime


# Cartesian coordinates (Angstrom)
ATOM = (
    "O 0.0000000000 0.0000000000 0.0000000000; "
    "H 0.0000000000 0.0000000000 1.0890000836; "
    "H 1.0543130810 0.0000000000 -0.2726640209"
)


def main():
    total = Timer().start()
    mol = gto.M(
        atom=ATOM,
        basis="cc-pvdz",
        unit="Angstrom",
        # six Cartesian d components -> 25 basis functions
        cart=True,
        symmetry=False,
        verbose=0,
    )
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = scf.RHF(mol).run()
    print("nao = %d" % mol.nao)
    print("RHF energy: %.10f  (%.3f s)" % (mf.e_tot, t_rhf.elapsed))

    ncas, nelecas = 6, 10
    subspaces = ((0,), (1,), (2,), (3,), (4, 5))

    # Fixed RHF MOs: geminal coefficients C are optimized within the partition.
    with Timer() as t_fixed:
        gvb = GVBPP.from_mf(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            subspaces=subspaces,
            verbose=False,
        ).run()
    print("GVB-pp (fixed RHF MOs): %.12f  (%.3f s)" % (gvb.e_tot, t_fixed.elapsed))
    gvb.analyze()

    # Orbital-optimized GVB-pp through PySCF's mc1step.CASSCF driver.
    with Timer() as t_oo:
        mc = GVBPP_CASSCF(
            mf,
            ncas=ncas,
            nelecas=nelecas,
            subspaces=subspaces,
            tol=1e-10,
            max_cycle=200,
            apsg_verbose=False,
        )
        mc.verbose = 4
        mc.max_cycle_macro = 200
        mc.conv_tol = 1e-7
        mc.canonicalization = False
        e_tot, e_cas, ci, mo_coeff, mo_energy = mc.kernel()

    print("OO-GVB-pp energy: %.12f  (%.3f s)" % (e_tot, t_oo.elapsed))
    print("OO-GVB-pp converged:", mc.converged)
    print("energy lowering from orbital optimization: %.3e Ha" % (gvb.e_tot - e_tot))

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
