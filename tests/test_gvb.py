"""Tests for GVB-pp (perfect-pairing generalized valence bond).

Run from the project root after ``pip install -e .``:

    python tests/test_gvb.py -v

The core tests use only NumPy.  Molecular tests require PySCF.
"""

import unittest

import numpy as np

try:
    from pyscf import fci, gto

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from PyGeminal import APSG, GVBPP, PairHamiltonian, PairSpace, stable_rhf
from PyGeminal.apsg import default_subspaces
from PyGeminal.gvb import normalize_gvb_subspaces
from PyGeminal.core.rdm import energy_from_pair_density, pair_density


def _random_problem(norb, npair, seed=0):
    rng = np.random.default_rng(seed)
    hdiag = rng.normal(scale=0.5, size=norb)
    J = rng.normal(scale=0.1, size=(norb, norb))
    J = 0.5 * (J + J.T)
    K = rng.normal(scale=0.1, size=(norb, norb))
    K = 0.5 * (K + K.T)
    return PairHamiltonian(
        norb=norb, npair=npair, hdiag=hdiag, J=J, K=K, ecore=0.1
    )


class TestGVBPPCore(unittest.TestCase):
    def test_subspace_validation(self):
        self.assertEqual(
            normalize_gvb_subspaces(4, 2, [(0, 2), (1, 3)]), ((0, 2), (1, 3))
        )
        self.assertEqual(normalize_gvb_subspaces(3, 2), ((0, 2), (1,)))
        with self.assertRaises(ValueError):
            normalize_gvb_subspaces(4, 2, [(0, 1, 2), (3,)])
        with self.assertRaises(ValueError):
            normalize_gvb_subspaces(5, 2)
        problem = _random_problem(3, 2, seed=0)
        with self.assertRaises(ValueError):
            GVBPP(problem, subspaces=((0, 1, 2),))  # wrong block count / too large

    def test_gvb_equals_apsg_same_subspaces(self):
        problem = _random_problem(4, 2, seed=1)
        subs = ((0, 2), (1, 3))
        gvb = GVBPP(problem, subspaces=subs, verbose=False).run()
        apsg = APSG(problem, subspaces=subs, verbose=False).run()
        self.assertAlmostEqual(gvb.e_tot, apsg.e_tot, places=9)
        np.testing.assert_allclose(gvb.density.n, apsg.density.n, atol=1e-10)
        np.testing.assert_allclose(gvb.density.nn, apsg.density.nn, atol=1e-10)
        np.testing.assert_allclose(gvb.density.M, apsg.density.M, atol=1e-10)

    def test_closed_shell_limit(self):
        problem = _random_problem(2, 2, seed=2)
        gvb = GVBPP(problem, subspaces=((0,), (1,)), verbose=False).run()
        space = PairSpace(2, 2)
        e_ref = float(problem.dense(space)[0, 0] + problem.ecore)
        self.assertAlmostEqual(gvb.e_tot, e_ref, places=10)
        self.assertLessEqual(gvb.optimality, 1e-12)

    def test_p1_equals_doci(self):
        problem = _random_problem(2, 1, seed=3)
        gvb = GVBPP(problem, subspaces=((0, 1),), verbose=False).run()
        space = PairSpace(2, 1)
        e_ref = float(np.linalg.eigvalsh(problem.dense(space))[0] + problem.ecore)
        self.assertAlmostEqual(gvb.e_tot, e_ref, places=9)
        self.assertLessEqual(gvb.optimality, 1e-9)

    def test_density_energy_matches_full_vector(self):
        problem = _random_problem(4, 2, seed=4)
        subs = ((0, 2), (1, 3))
        gvb = GVBPP(problem, subspaces=subs, verbose=False).run()
        vec = gvb.make_vec()
        space = PairSpace(4, 2)
        self.assertAlmostEqual(
            gvb.e_tot,
            float(vec @ problem.matvec(space, vec)) + problem.ecore,
            places=9,
        )
        dens_ref = pair_density(space, vec)
        np.testing.assert_allclose(gvb.density.n, dens_ref.n, atol=1e-10)
        np.testing.assert_allclose(gvb.density.nn, dens_ref.nn, atol=1e-10)
        np.testing.assert_allclose(gvb.density.M, dens_ref.M, atol=1e-10)
        self.assertAlmostEqual(
            gvb.e_tot,
            energy_from_pair_density(problem, gvb.density) + problem.ecore,
            places=10,
        )

    def test_pair_analysis(self):
        problem = _random_problem(3, 2, seed=5)
        gvb = GVBPP(problem, verbose=False).run()  # default: ((0, 2), (1,))
        self.assertEqual(gvb.subspaces, ((0, 2), (1,)))
        info = gvb.analyze(verbose=False)
        pairs = info["pairs"]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["type"], "correlated_pair")
        self.assertEqual(pairs[1]["type"], "closed_shell")
        for p in pairs:
            self.assertAlmostEqual(float(np.sum(p["natural_occupations"])), 2.0, places=10)
            self.assertEqual(len(p["natural_occupations"]), len(p["orbitals"]))
        np.testing.assert_allclose(pairs[1]["natural_occupations"], [2.0], atol=1e-12)


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_gvb molecular tests")
class TestGVBPPPySCF(unittest.TestCase):
    def test_h2_sto3g_gvb_matches_fci(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        gvb = GVBPP.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        self.assertEqual(gvb.subspaces, ((0, 1),))
        e_fci, _ = fci.FCI(mf).kernel()
        self.assertAlmostEqual(gvb.e_tot, float(e_fci), places=7)
        print("\n[H2/STO-3G GVB-pp] E_RHF=%.10f  E_GVB=%.10f" % (mf.e_tot, gvb.e_tot))

    def test_h4_gvb_matches_apsg(self):
        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = ((0, 2), (1, 3))
        gvb = GVBPP.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
        apsg = APSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
        self.assertAlmostEqual(gvb.e_tot, apsg.e_tot, places=6)
        self.assertLessEqual(gvb.e_tot, float(mf.e_tot) + 1e-6)
        print(
            "\n[H4/STO-3G square GVB-pp] E_RHF=%.10f  E_GVB=%.10f  E_APSG=%.10f"
            % (mf.e_tot, gvb.e_tot, apsg.e_tot)
        )

    def test_h2o_gvb_bounds_and_mcscf(self):
        from PyGeminal.mcscf import GVBPP_CASCI, GVBPP_CASSCF

        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = default_subspaces(7, 5)
        gvb = GVBPP.from_mf(mf, ncas=7, nelecas=10, verbose=False).run()
        self.assertEqual(gvb.subspaces, subs)
        self.assertTrue(all(len(block) <= 2 for block in gvb.subspaces))
        apsg = APSG.from_mf(mf, ncas=7, nelecas=10, verbose=False).run()
        self.assertAlmostEqual(gvb.e_tot, apsg.e_tot, places=6)
        self.assertLessEqual(gvb.e_tot, float(mf.e_tot) + 1e-6)

        mc_ci = GVBPP_CASCI(
            mf, 7, 10, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc_ci.canonicalization = False
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, gvb.e_tot, places=6)

        # Boys-localized active orbitals avoid the near-RHF local stationary
        # points that the canonical RHF start can fall into for H2O/STO-3G.
        from pyscf import lo

        mf_loc = mf.copy()
        mf_loc.mo_coeff = lo.Boys(mol, mf.mo_coeff).kernel()

        mc = GVBPP_CASSCF(
            mf_loc, 7, 10, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc.max_cycle_macro = 300
        mc.conv_tol = 1e-7
        mc.canonicalization = False
        e_mc = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertLess(e_mc, e_ci)
        self.assertLessEqual(e_mc, float(mf.e_tot) + 1e-6)
        print(
            "\n[H2O/STO-3G GVB-pp] E_RHF=%.10f  E_GVB-pp(fixed MOs)=%.10f  E_GVB-pp=%.10f  lowering=%.3e"
            % (mf.e_tot, e_ci, e_mc, e_ci - e_mc)
        )

        # For 1/2-orbital blocks GVB-pp and APSG share the same variational
        # space, so their orbital-optimized energies must agree once both
        # macro iterations are converged.
        from PyGeminal.mcscf import APSG_CASSCF

        mc_apsg = APSG_CASSCF(
            mf_loc, 7, 10, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc_apsg.max_cycle_macro = 300
        mc_apsg.conv_tol = 1e-7
        mc_apsg.canonicalization = False
        e_apsg_mc = mc_apsg.kernel()[0]
        self.assertTrue(mc_apsg.converged)
        self.assertAlmostEqual(e_mc, e_apsg_mc, places=6)

    def test_h2_dissociation_curve(self):
        out = []
        for r in (0.8, 1.4, 2.5):
            mol = gto.M(atom="H 0 0 0; H 0 0 %g" % r, basis="sto-3g", verbose=0)
            mf = stable_rhf(mol)
            gvb = GVBPP.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
            self.assertLessEqual(gvb.e_tot, float(mf.e_tot) + 1e-6)
            out.append((r, mf.e_tot, gvb.e_tot))
        print(
            "\n[H2/STO-3G GVB-pp curve] "
            + "  ".join("R=%.1f: %.6f/%.6f" % (r, er, eg) for r, er, eg in out)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
