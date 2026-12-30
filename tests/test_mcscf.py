"""Tests for orbital-optimized APIG via PySCF's mc1step.CASSCF (PyGeminal.mcscf).

Run from the project root after ``pip install -e .``:

    python tests/test_mcscf.py -v

Requires PySCF.  The core RDM convention is first checked against
pyscf.fci.direct_spin1.make_rdm12; then the fixed-orbital and orbital-
optimization wrappers are checked on small closed-shell molecules.
"""

import unittest

import numpy as np

try:
    from pyscf import fci, gto
    from pyscf.fci import cistring

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from PyGeminal import APIG, PairSpace, stable_rhf
from PyGeminal.core.rdm import pair_density, rdm12_from_pair_density


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_mcscf")
class TestAPIGMCSCF(unittest.TestCase):
    def test_rdm12_matches_pyscf_fci_convention(self):
        for norb, npair, seed in [(3, 2, 0), (4, 2, 1)]:
            rng = np.random.default_rng(seed)
            space = PairSpace(norb, npair)
            vec = rng.normal(size=space.dim)
            vec /= np.linalg.norm(vec)
            nstr = cistring.num_strings(norb, npair)
            ci = np.zeros((nstr, nstr))
            for mask, c in zip(space.masks, vec):
                addr = cistring.str2addr(norb, npair, int(mask))
                ci[addr, addr] = c
            dm1_ref, dm2_ref = fci.direct_spin1.make_rdm12(ci.ravel(), norb, (npair, npair))
            dm1, dm2 = rdm12_from_pair_density(pair_density(space, vec))
            np.testing.assert_allclose(dm1, dm1_ref, atol=1e-12)
            np.testing.assert_allclose(dm2, dm2_ref, atol=1e-12)

    def test_h2_sto3g_fixed_and_orbital_optimization(self):
        from PyGeminal.mcscf import CASCI, CASSCF

        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        e_fci, _ = fci.FCI(mf).kernel()

        mc_ci = CASCI(mf, 2, 2, nstarts=2, seed=1, maxiter=500)
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, float(e_fci), places=7)

        mc = CASSCF(mf, 2, 2, nstarts=2, seed=1, maxiter=500)
        mc.max_cycle_macro = 50
        e_mc = mc.kernel()[0]
        self.assertAlmostEqual(e_mc, float(e_fci), places=7)
        self.assertLessEqual(e_mc, float(mf.e_tot) + 1e-6)

    def test_h4_sto3g_orbital_optimization(self):
        from PyGeminal.mcscf import CASCI, CASSCF

        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        fixed = APIG.from_mf(
            mf, ncas=4, nelecas=4, nstarts=4, seed=11, maxiter=1000, verbose=False
        ).run()

        mc_ci = CASCI(mf, 4, 4, nstarts=4, seed=11, maxiter=1000)
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, fixed.e_tot, places=6)

        mc = CASSCF(mf, 4, 4, nstarts=2, seed=11, maxiter=1000)
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        e_mc = mc.kernel()[0]
        # Orbital optimization cannot raise the variational APIG energy.
        self.assertLessEqual(e_mc, e_ci + 1e-6)
        self.assertLessEqual(e_mc, float(mf.e_tot) + 1e-6)
        self.assertAlmostEqual(e_mc, float(mc.fcisolver.last_solver.e_tot), places=8)
        print(
            "\n[H4/STO-3G square] E_RHF=%.10f  APIG(fixed MOs)=%.10f  "
            "OO-APIG=% .10f  lowering=%.3e Ha"
            % (mf.e_tot, e_ci, e_mc, e_ci - e_mc)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
