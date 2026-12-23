"""PySCF integration tests for pygeminal.APIG (small molecules).

Run from the project root after ``pip install -e .``:

    python tests/test_pyscf_apig.py -v

These tests validate the PySCF integral interface, the seniority-zero
Hamiltonian against PySCF FCI for H2/STO-3G, and APIG against exact
diagonalization in the seniority-zero (DOCI) space.
"""

import unittest

import numpy as np

try:
    from pyscf import gto
    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from pygeminal import APIG, PairHamiltonian, PairSpace, pairci, stable_rhf


def exact_pair_ground_state(problem, space=None):
    e_tot, _, converged = pairci.solve(problem, space=space)
    if not converged:
        raise RuntimeError("pairci Davidson solver did not converge")
    return e_tot


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_pyscf_apig")
class TestPySCFAPIG(unittest.TestCase):
    def test_pairci_davidson_matches_dense_synthetic(self):
        rng = np.random.default_rng(123)
        norb, npair = 4, 2
        hdiag = rng.normal(size=norb)
        J = rng.normal(size=(norb, norb))
        J = 0.5 * (J + J.T)
        K = rng.normal(size=(norb, norb))
        K = 0.5 * (K + K.T)
        problem = PairHamiltonian(
            norb=norb, npair=npair, hdiag=hdiag, J=J, K=K, ecore=0.3
        )
        space = PairSpace(norb, npair)
        e_ref = float(np.linalg.eigvalsh(problem.dense(space))[0] + problem.ecore)
        e_dav, vec, converged = pairci.solve(problem, space=space, tol=1e-11)
        self.assertTrue(converged)
        self.assertAlmostEqual(e_dav, e_ref, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=12)

    def test_h2_sto3g_matches_fci(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        apig = APIG.from_mf(mf, ncas=2, nelecas=2, nstarts=2, seed=7, verbose=False).run()
        exact_doci = exact_pair_ground_state(apig.problem)
        self.assertAlmostEqual(apig.e_tot, exact_doci, places=8)
        # For H2/STO-3G the ground state is in the seniority-zero sector, so it
        # must agree with PySCF FCI.
        from pyscf import fci

        e_fci, _ = fci.FCI(mf).kernel()
        self.assertAlmostEqual(apig.e_tot, float(e_fci), places=7)
        self.assertLess(apig.e_tot, float(mf.e_tot))

    def test_h4_sto3g_variational_bounds(self):
        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        apig = APIG.from_mf(
            mf, ncas=4, nelecas=4, nstarts=4, seed=11, maxiter=1000, verbose=False
        ).run()
        exact_doci = exact_pair_ground_state(apig.problem)
        self.assertGreaterEqual(apig.e_tot, exact_doci - 1e-8)
        self.assertLessEqual(apig.e_tot, float(mf.e_tot) + 1e-6)
        self.assertAlmostEqual(
            apig.e_tot,
            float(apig.vec @ apig.problem.matvec(apig.space, apig.vec)) + apig.problem.ecore,
            places=10,
        )
        print(
            "\n[H4/STO-3G square] E_RHF=%.10f  E_APIG=%.10f  E_DOCI=%.10f  gap=%.3e Ha"
            % (mf.e_tot, apig.e_tot, exact_doci, apig.e_tot - exact_doci)
        )

    def test_h2o_sto3g_variational_bounds(self):
        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        # Full valence space: 7 spatial orbitals, 10 electrons (5 pairs).
        apig = APIG.from_mf(
            mf, ncas=7, nelecas=10, nstarts=2, seed=5, maxiter=600, verbose=False
        ).run()
        exact_doci = exact_pair_ground_state(apig.problem)
        self.assertGreaterEqual(apig.e_tot, exact_doci - 1e-8)
        self.assertLessEqual(apig.e_tot, float(mf.e_tot) + 1e-6)
        info = apig.analyze(verbose=False)
        self.assertEqual(len(info["n_occupation"]), 7)
        print(
            "\n[H2O/STO-3G] E_RHF=%.10f  E_APIG=%.10f  E_DOCI=%.10f  gap=%.3e Ha"
            % (mf.e_tot, apig.e_tot, exact_doci, apig.e_tot - exact_doci)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
