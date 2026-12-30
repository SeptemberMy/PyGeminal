"""Tests for APSG (geminal SCF + PySCF mcscf wrappers).

Run from the project root after ``pip install -e .``:

    python tests/test_apsg.py -v

The core tests use only NumPy.  Molecular tests require PySCF.
"""

import unittest

import numpy as np

try:
    from pyscf import fci, gto

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from PyGeminal import APIG, APSG, PairHamiltonian, PairSpace, pairci, stable_rhf
from PyGeminal.apsg import default_subspaces, normalize_subspaces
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


class TestAPSGCore(unittest.TestCase):
    def test_default_subspaces_and_validation(self):
        self.assertEqual(default_subspaces(4, 2), ((0, 2), (1, 3)))
        self.assertEqual(default_subspaces(7, 5), ((0, 5), (1, 6), (2,), (3,), (4,)))
        self.assertEqual(normalize_subspaces(4, 2, [(0, 2), (1, 3)]), ((0, 2), (1, 3)))
        with self.assertRaises(ValueError):
            normalize_subspaces(4, 2, [(0, 1)])
        with self.assertRaises(ValueError):
            normalize_subspaces(4, 2, [(0, 1), (1, 2)])
        with self.assertRaises(ValueError):
            normalize_subspaces(4, 2, [(0, 1), (2, 3, 4)])

    def test_p1_equals_doci(self):
        problem = _random_problem(3, 1, seed=1)
        solver = APSG(problem, subspaces=((0, 1, 2),), verbose=False).run()
        space = PairSpace(3, 1)
        e_ref = float(np.linalg.eigvalsh(problem.dense(space))[0] + problem.ecore)
        self.assertTrue(solver.converged)
        self.assertAlmostEqual(solver.e_tot, e_ref, places=8)
        self.assertLessEqual(solver.optimality, 1e-8)

    def test_density_energy_matches_full_vector(self):
        problem = _random_problem(4, 2, seed=2)
        subs = ((0, 2), (1, 3))
        solver = APSG(problem, subspaces=subs, verbose=False).run()
        vec = solver.make_vec()
        space = PairSpace(4, 2)
        self.assertAlmostEqual(
            solver.e_tot,
            float(vec @ problem.matvec(space, vec)) + problem.ecore,
            places=9,
        )
        dens_ref = pair_density(space, vec)
        np.testing.assert_allclose(solver.density.n, dens_ref.n, atol=1e-10)
        np.testing.assert_allclose(solver.density.nn, dens_ref.nn, atol=1e-10)
        np.testing.assert_allclose(solver.density.M, dens_ref.M, atol=1e-10)

    def test_variational_bound_against_apig(self):
        problem = _random_problem(4, 2, seed=3)
        subs = ((0, 2), (1, 3))
        apsg = APSG(problem, subspaces=subs, verbose=False).run()
        # APIG is unconstrained in C; using the APSG C as one start, the
        # optimization must not end above the APSG energy.
        apig = APIG(
            problem, c0=apsg.coeffs, nstarts=1, seed=3, maxiter=1000, verbose=False
        ).run()
        self.assertLessEqual(apig.e_tot, apsg.e_tot + 1e-7)
        # APSG is a subset of the seniority-zero space, hence bounded by DOCI.
        space = PairSpace(4, 2)
        e_doci = float(np.linalg.eigvalsh(problem.dense(space))[0] + problem.ecore)
        self.assertGreaterEqual(apsg.e_tot, e_doci - 1e-8)
        self.assertAlmostEqual(
            apsg.e_tot,
            float(energy_from_pair_density(problem, apsg.density) + problem.ecore),
            places=10,
        )

    def test_size_consistency_block_diagonal(self):
        pa = _random_problem(2, 1, seed=4)
        pb = _random_problem(2, 1, seed=5)
        ea = APSG(pa, subspaces=((0, 1),), verbose=False).run().e_tot
        eb = APSG(pb, subspaces=((0, 1),), verbose=False).run().e_tot
        hdiag = np.concatenate([pa.hdiag, pb.hdiag])
        J = np.zeros((4, 4))
        J[:2, :2] = pa.J
        J[2:, 2:] = pb.J
        K = np.zeros((4, 4))
        K[:2, :2] = pa.K
        K[2:, 2:] = pb.K
        pab = PairHamiltonian(
            norb=4, npair=2, hdiag=hdiag, J=J, K=K, ecore=pa.ecore + pb.ecore
        )
        eab = APSG(pab, subspaces=((0, 1), (2, 3)), verbose=False).run().e_tot
        self.assertAlmostEqual(eab, ea + eb, places=8)

    def test_c0_is_projected_onto_subspaces(self):
        problem = _random_problem(4, 2, seed=6)
        subs = ((0, 2), (1, 3))
        c0 = np.array([[1.0, 0.0], [0.0, 1.0], [0.2, -0.3], [0.4, 0.5]])
        solver = APSG(problem, subspaces=subs, c0=c0, verbose=False).run()
        self.assertEqual(solver.coeffs.shape, (4, 2))
        self.assertTrue(np.all(solver.coeffs[~np.array(
            [[True, False], [False, True], [True, False], [False, True]]
        )] == 0.0))
        self.assertTrue(solver.converged)


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_apsg molecular tests")
class TestAPSGPySCF(unittest.TestCase):
    def test_h2_sto3g_apsg_matches_fci(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        apsg = APSG.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        e_fci, _ = fci.FCI(mf).kernel()
        self.assertAlmostEqual(apsg.e_tot, float(e_fci), places=7)
        e_doci, _, conv = pairci.solve(apsg.problem)
        self.assertTrue(conv)
        self.assertAlmostEqual(apsg.e_tot, e_doci, places=7)

    def test_h4_apsg_bounds(self):
        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = ((0, 2), (1, 3))
        apsg = APSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
        apig = APIG.from_mf(
            mf, ncas=4, nelecas=4, nstarts=4, seed=11, maxiter=1000, verbose=False
        ).run()
        e_doci, _, conv = pairci.solve(apsg.problem)
        self.assertTrue(conv)
        self.assertGreaterEqual(apsg.e_tot, e_doci - 1e-8)
        self.assertGreaterEqual(apsg.e_tot, apig.e_tot - 1e-6)
        self.assertLessEqual(apsg.e_tot, float(mf.e_tot) + 1e-6)
        print(
            "\n[H4/STO-3G square] E_RHF=%.10f  E_APIG=%.10f  E_APSG=%.10f  E_DOCI=%.10f"
            % (mf.e_tot, apig.e_tot, apsg.e_tot, e_doci)
        )

    def test_h2o_apsg_bounds(self):
        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        apsg = APSG.from_mf(mf, ncas=7, nelecas=10, verbose=False).run()
        self.assertEqual(apsg.subspaces, default_subspaces(7, 5))
        e_doci, _, conv = pairci.solve(apsg.problem)
        self.assertTrue(conv)
        self.assertGreaterEqual(apsg.e_tot, e_doci - 1e-8)
        self.assertLessEqual(apsg.e_tot, float(mf.e_tot) + 1e-6)
        print(
            "\n[H2O/STO-3G] E_RHF=%.10f  E_APSG=%.10f  E_DOCI=%.10f"
            % (mf.e_tot, apsg.e_tot, e_doci)
        )

    def test_h4_apsg_mcscf(self):
        from PyGeminal.mcscf import APSG_CASCI, APSG_CASSCF

        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = ((0, 2), (1, 3))
        fixed = APSG.from_mf(
            mf, ncas=4, nelecas=4, subspaces=subs, verbose=False
        ).run()

        mc_ci = APSG_CASCI(
            mf, 4, 4, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc_ci.canonicalization = False
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, fixed.e_tot, places=6)

        mc = APSG_CASSCF(
            mf, 4, 4, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        mc.canonicalization = False
        e_mc = mc.kernel()[0]
        self.assertLessEqual(e_mc, e_ci + 1e-6)
        self.assertLessEqual(e_mc, float(mf.e_tot) + 1e-6)
        print(
            "\n[H4/STO-3G square APSG] E_RHF=%.10f  E_APSG(fixed MOs)=%.10f  E_APSG=%.10f  lowering=%.3e"
            % (mf.e_tot, e_ci, e_mc, e_ci - e_mc)
        )

    def test_h2o_apsg_mcscf(self):
        from PyGeminal.mcscf import APSG_CASCI, APSG_CASSCF

        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        self.assertTrue(mf.converged)
        subspaces = default_subspaces(7, 5)
        fixed = APSG.from_mf(
            mf, ncas=7, nelecas=10, subspaces=subspaces, verbose=False
        ).run()

        mc_ci = APSG_CASCI(
            mf, 7, 10, subspaces=subspaces, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc_ci.canonicalization = False
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, fixed.e_tot, places=6)

        # Start orbital optimization from Boys-localized active orbitals: the
        # canonical RHF start has several near-RHF local stationary points for
        # H2O/STO-3G and can converge to a higher one depending on the path.
        from pyscf import lo

        mf_loc = mf.copy()
        mf_loc.mo_coeff = lo.Boys(mol, mf.mo_coeff).kernel()
        mc = APSG_CASSCF(
            mf_loc, 7, 10, subspaces=subspaces, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc.max_cycle_macro = 300
        mc.conv_tol = 1e-7
        mc.canonicalization = False
        e_mc = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertLess(e_mc, e_ci)
        self.assertLessEqual(e_mc, float(mf.e_tot) + 1e-6)
        print(
            "\n[H2O/STO-3G APSG] E_RHF=%.10f  E_APSG(fixed MOs)=%.10f  E_APSG=%.10f  lowering=%.3e  converged=%s"
            % (mf.e_tot, e_ci, e_mc, e_ci - e_mc, mc.converged)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
