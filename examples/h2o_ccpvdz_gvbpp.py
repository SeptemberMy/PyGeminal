"""Example: GVB-pp for H2O/cc-pVDZ (Cartesian d), equivalent to GAMESS GVB-PP.

Geometry and basis correspond to the GAMESS-US input with:
    SCFTYP=GVB, NCO=4, NPAIR=1, C1 symmetry
    H2O, cc-pVDZ basis, ISPHER=-1 (Cartesian d, 25 basis functions)
The GAMESS $VEC header gives E(RHF) = -75.9944915939 Ha.

GVB-pp active space used here:
    ncas = 6, nelecas = 10 (5 electron pairs)
    geminal subspaces = 4 closed-shell (singleton) blocks + 1 correlated
    2-orbital block: ((0,), (1,), (2,), (3,), (4, 5))
This maps to the GAMESS orbital ordering: first 4 orbitals are closed-shell
core, orbitals 5 and 6 (HOMO and first virtual) form the GVB pair.

Run from the project root after ``pip install -e .``:

    python examples/h2o_ccpvdz_gvbpp.py
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import GVBPP
from pygeminal.mcscf import GVBPP_CASSCF


# Cartesian coordinates (Angstrom) from the GAMESS $DATA section
ATOM = (
    "O 0.0000000000 0.0000000000 0.0000000000; "
    "H 0.0000000000 0.0000000000 1.0890000836; "
    "H 1.0543130810 0.0000000000 -0.2726640209"
)


def main():
    mol = gto.M(
        atom=ATOM,
        basis="cc-pvdz",
        unit="Angstrom",
        # GAMESS ISPHER=-1: six Cartesian d components -> 25 basis functions
        cart=True,
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    print("nao = %d" % mol.nao)
    print("RHF energy: %.10f" % mf.e_tot)

    ncas, nelecas = 6, 10
    subspaces = ((0,), (1,), (2,), (3,), (4, 5))

    # Fixed RHF MOs: geminal coefficients C are optimized within the partition.
    gvb = GVBPP.from_mf(
        mf,
        ncas=ncas,
        nelecas=nelecas,
        subspaces=subspaces,
        verbose=False,
    ).run()
    print("GVB-pp (fixed RHF MOs): %.12f" % gvb.e_tot)
    gvb.analyze()

    # Orbital-optimized GVB-pp through PySCF's mc1step.CASSCF driver.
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

    print("GVB-pp-CASSCF energy: %.12f" % e_tot)
    print("GVB-pp-CASSCF converged:", mc.converged)
    print("energy lowering from orbital optimization: %.3e Ha" % (gvb.e_tot - e_tot))

    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    print(
        "1-RDM eigenvalues in final active MO basis:",
        np.array2string(np.linalg.eigvalsh(dm1), precision=6),
    )


if __name__ == "__main__":
    main()
