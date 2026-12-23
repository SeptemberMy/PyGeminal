"""Example: exact DOCI and orbital-optimized DOCI (DOCI-CASSCF) for N2/6-31G.

Uses the same N2/6-31G setup as the PySCF ``pyscf/doci`` example: 2.0 Angstrom
bond, 18 spatial orbitals, 14 electrons (7 electron pairs, seniority-zero
dimension C(18, 7) = 31824).

Run from the project root after ``pip install -e .``:

    python examples/n2_doci_casscf.py

Here DOCI is solved with ``pygeminal.pairci`` (PySCF's Davidson eigensolver)
and orbital optimization reuses PySCF's ``mc1step.CASSCF`` driver through
``pygeminal.mcscf.DOCI_CASSCF``; ``pyscf.doci`` is not required.
"""

import numpy as np
from pyscf import gto, scf

from pygeminal import pairci
from pygeminal.integrals import active_space_integrals
from pygeminal.mcscf import DOCI_CASCI, DOCI_CASSCF


def main():
    mol = gto.M(
        atom="N 0 0 0; N 0 0 2.",
        basis="6-31g",
        symmetry=True,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    print("RHF energy: %.12f" % mf.e_tot)

    ncas, nelecas = 18, 14

    # Exact fixed-orbital DOCI (pair-space Davidson solver).
    problem, _ = active_space_integrals(mf, ncas=ncas, nelecas=nelecas)
    e_doci, vec_doci, conv_doci = pairci.solve(
        problem, tol=1e-10, max_cycle=300
    )
    print("DOCI (fixed RHF MOs, pairci): %.12f  converged=%s" % (e_doci, conv_doci))

    # Fixed-orbital DOCI via the CASCI wrapper.
    mc_ci = DOCI_CASCI(mf, ncas=ncas, nelecas=nelecas, tol=1e-10, max_cycle=300)
    mc_ci.verbose = 0
    e_casci = mc_ci.kernel()[0]
    print("DOCI_CASCI (fixed RHF MOs): %.12f" % e_casci)

    # Orbital-optimized DOCI via PySCF's mc1step.CASSCF driver.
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

    print("DOCI-CASSCF energy: %.12f" % e_tot)
    print("DOCI-CASSCF converged:", mc.converged)
    print("energy lowering from orbital optimization: %.3e Ha" % (e_casci - e_tot))
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    occ = np.linalg.eigvalsh(dm1)
    print("1-RDM eigenvalues in final active MO basis:", np.array2string(occ, precision=6))
    print("E(CI) = %.12f" % e_cas)


if __name__ == "__main__":
    main()
