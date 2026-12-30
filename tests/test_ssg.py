"""Tests for RSSG (strongly orthogonal geminals with variational subspaces).

Run from the project root after ``pip install -e .``:

    python tests/test_ssg.py -v

Core tests use only NumPy; molecular tests require PySCF.
"""

import unittest

import numpy as np

try:
    from pyscf import fci, gto, lo

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from PyGeminal import APIG, APSG, SSG, PairHamiltonian, PairSpace, stable_rhf
from PyGeminal.apsg import default_subspaces
from PyGeminal.ssg import (
    iter_single_orbital_moves,
    normalize_ssg_subspaces,
    partition_key,
)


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


def _all_partition_keys(norb, npair):
    """All set partitions of range(norb) into npair non-empty blocks (canonical keys)."""
    keys = set()

    def rec(i, blocks):
        if i == norb:
            if len(blocks) == npair:
                keys.add(partition_key(blocks))
            return
        for b in range(len(blocks)):
            blocks[b].append(i)
            rec(i + 1, blocks)
            blocks[b].pop()
        if len(blocks) < npair:
            blocks.append([i])
            rec(i + 1, blocks)
            blocks.pop()

    rec(0, [])
    return keys


class TestSSGCore(unittest.TestCase):
    def test_partition_helpers(self):
        self.assertEqual(
            normalize_ssg_subspaces(4, 2, ((0, 2), (1, 3))), ((0, 2), (1, 3))
        )
        self.assertEqual(
            normalize_ssg_subspaces(3, 2), ((0, 2), (1,))
        )
        with self.assertRaises(ValueError):
            normalize_ssg_subspaces(4, 2, ((0, 1), (2, 3), (4,)))
        with self.assertRaises(ValueError):
            normalize_ssg_subspaces(4, 2, ((0, 1), (1, 2, 3)))
        with self.assertRaises(ValueError):
            normalize_ssg_subspaces(4, 2, ((0, 1), (2,)))
        self.assertEqual(
            partition_key(((0, 2), (1, 3))), partition_key(((3, 1), (2, 0)))
        )
        moves = list(iter_single_orbital_moves(((0, 2), (1, 3))))
        self.assertEqual(len(moves), 4)
        for new_subs, (src, dst, p) in moves:
            self.assertEqual(sorted(q for block in new_subs for q in block), [0, 1, 2, 3])
            self.assertTrue(all(len(block) >= 1 for block in new_subs))
            self.assertNotIn(p, new_subs[src])
            self.assertIn(p, new_subs[dst])

    def test_fixed_partition_equals_apsg(self):
        problem = _random_problem(4, 2, seed=3)
        subs = ((0, 2), (1, 3))
        apsg = APSG(problem, subspaces=subs, verbose=False).run()
        ssg_off = SSG(
            problem, subspaces=subs, optimize_subspaces=False, verbose=False
        ).run()
        self.assertAlmostEqual(ssg_off.e_tot, apsg.e_tot, places=10)
        np.testing.assert_allclose(ssg_off.density.n, apsg.density.n, atol=1e-12)
        np.testing.assert_allclose(ssg_off.density.nn, apsg.density.nn, atol=1e-12)
        np.testing.assert_allclose(ssg_off.density.M, apsg.density.M, atol=1e-12)
        ssg = SSG(problem, subspaces=subs, verbose=False).run()
        self.assertLessEqual(ssg.e_tot, apsg.e_tot + 1e-10)

    def test_subspace_move_lowers_energy_and_respects_global_bound(self):
        problem = _random_problem(5, 2, seed=0)
        subs = ((0, 1), (2, 3, 4))
        apsg = APSG(problem, subspaces=subs, verbose=False).run()
        ssg = SSG(problem, subspaces=subs, verbose=False).run()
        self.assertTrue(ssg.converged)
        self.assertTrue(ssg.subspace_converged)
        self.assertGreaterEqual(len(ssg.move_history), 1)
        self.assertLess(ssg.e_tot, apsg.e_tot - 1e-4)

        # The SSG energy must be one of the partition energies, hence not
        # below the global minimum over all partitions of the same problem.
        e_min = None
        for key in _all_partition_keys(5, 2):
            e = APSG(problem, subspaces=key, verbose=False).run().e_tot
            e_min = e if e_min is None or e < e_min else e_min
        self.assertGreaterEqual(ssg.e_tot, e_min - 1e-8)
        self.assertLessEqual(ssg.e_tot, apsg.e_tot + 1e-10)

    def test_apig_bound(self):
        problem = _random_problem(4, 2, seed=7)
        subs = ((0, 2), (1, 3))
        ssg = SSG(problem, subspaces=subs, verbose=False).run()
        apsg = APSG(problem, subspaces=subs, verbose=False).run()
        apig = APIG(
            problem, nstarts=4, seed=7, maxiter=1000, verbose=False
        ).run()
        self.assertLessEqual(apig.e_tot, ssg.e_tot + 1e-6)
        self.assertLessEqual(ssg.e_tot, apsg.e_tot + 1e-10)

    def test_size_consistency_two_fragments(self):
        pa = _random_problem(2, 1, seed=11)
        pb = _random_problem(2, 1, seed=12)
        ea = SSG(pa, verbose=False).run().e_tot
        eb = SSG(pb, verbose=False).run().e_tot

        h = np.concatenate([pa.hdiag, pb.hdiag])
        J = np.zeros((4, 4))
        J[:2, :2] = pa.J
        J[2:, 2:] = pb.J
        K = np.zeros((4, 4))
        K[:2, :2] = pa.K
        K[2:, 2:] = pb.K
        prob = PairHamiltonian(
            4, 2, h, J, K, ecore=pa.ecore + pb.ecore
        )
        # Start from a partition that crosses the two noninteracting fragments.
        ssg = SSG(prob, subspaces=((0, 2), (1, 3)), verbose=False).run()
        self.assertTrue(ssg.subspace_converged)
        self.assertAlmostEqual(ssg.e_tot, ea + eb, places=8)
        self.assertEqual(
            partition_key(ssg.subspaces), partition_key(((0, 1), (2, 3)))
        )


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_ssg molecular tests")
class TestSSGPySCF(unittest.TestCase):
    def test_h2_sto3g_ssg_matches_fci(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        ssg = SSG.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        self.assertEqual(ssg.subspaces, ((0, 1),))
        e_fci, _ = fci.FCI(mf).kernel()
        self.assertAlmostEqual(ssg.e_tot, float(e_fci), places=7)
        print("\n[H2/STO-3G SSG] E_RHF=%.10f  E_SSG=%.10f" % (mf.e_tot, ssg.e_tot))

    def test_h4_sto3g_ssg_fixed_and_wrapper(self):
        from PyGeminal.mcscf import SSG_CASCI

        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = default_subspaces(4, 2)
        apsg = APSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
        ssg = SSG.from_mf(mf, ncas=4, nelecas=4, subspaces=subs, verbose=False).run()
        self.assertTrue(ssg.converged)
        self.assertTrue(ssg.subspace_converged)
        self.assertGreaterEqual(len(ssg.move_history), 1)
        self.assertLess(ssg.e_tot, apsg.e_tot - 1e-2)
        self.assertEqual(
            partition_key(ssg.subspaces), partition_key(((0, 3), (1, 2)))
        )
        mc_ci = SSG_CASCI(
            mf, 4, 4, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, ssg.e_tot, places=6)
        print(
            "\n[H4/STO-3G square SSG] E_RHF=%.10f  E_APSG(fixed MOs)=%.10f  "
            "E_SSG(fixed MOs)=%.10f  E_SSG(fixed MOs, wrapper)=%.10f  moves=%d"
            % (mf.e_tot, apsg.e_tot, ssg.e_tot, e_ci, len(ssg.move_history))
        )

    def test_h4_ssg_orbital_optimization(self):
        from PyGeminal.mcscf import SSG_CASSCF

        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = default_subspaces(4, 2)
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
        e = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertTrue(mc.subspace_converged)
        self.assertGreaterEqual(len(mc.subspace_history), 1)
        self.assertEqual(
            partition_key(mc.fcisolver.subspaces),
            partition_key(((0, 3), (1, 2))),
        )
        print(
            "\n[H4/STO-3G square] SSG: E=%.10f  converged=%s  subspace_moves=%d"
            % (e, mc.converged, len(mc.subspace_history))
        )

    def test_h2o_sto3g_ssg_fixed_and_wrapper(self):
        from PyGeminal.mcscf import SSG_CASCI

        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = default_subspaces(7, 5)
        apsg = APSG.from_mf(mf, ncas=7, nelecas=10, subspaces=subs, verbose=False).run()
        ssg = SSG.from_mf(mf, ncas=7, nelecas=10, subspaces=subs, verbose=False).run()
        self.assertTrue(ssg.converged)
        self.assertTrue(ssg.subspace_converged)
        self.assertGreaterEqual(len(ssg.move_history), 1)
        self.assertLess(ssg.e_tot, apsg.e_tot - 1e-3)
        self.assertEqual(sorted(len(block) for block in ssg.subspaces), [1, 1, 1, 2, 2])
        mc_ci = SSG_CASCI(
            mf, 7, 10, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        e_ci = mc_ci.kernel()[0]
        self.assertAlmostEqual(e_ci, ssg.e_tot, places=6)
        self.assertEqual(
            partition_key(mc_ci.fcisolver.subspaces), partition_key(ssg.subspaces)
        )
        print(
            "\n[H2O/STO-3G SSG] E_RHF=%.10f  E_APSG(fixed MOs)=%.10f  "
            "E_SSG(fixed MOs)=%.10f  E_SSG(fixed MOs, wrapper)=%.10f  moves=%d"
            % (mf.e_tot, apsg.e_tot, ssg.e_tot, e_ci, len(ssg.move_history))
        )

    def test_h2o_ssg_orbital_optimization(self):
        from PyGeminal.mcscf import APSG_CASSCF, SSG_CASSCF

        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        subs = default_subspaces(7, 5)
        mf_loc = mf.copy()
        mf_loc.mo_coeff = lo.Boys(mol, mf.mo_coeff).kernel()

        mc_apsg = APSG_CASSCF(
            mf_loc, 7, 10, subspaces=subs, tol=1e-10, max_cycle=200, apsg_verbose=False
        )
        mc_apsg.max_cycle_macro = 300
        mc_apsg.conv_tol = 1e-7
        mc_apsg.canonicalization = False
        e_apsg = mc_apsg.kernel()[0]
        self.assertTrue(mc_apsg.converged)

        mc = SSG_CASSCF(
            mf_loc,
            7,
            10,
            subspaces=subs,
            tol=1e-10,
            max_cycle=200,
            apsg_verbose=False,
            max_subspace_cycle=10,
            ssg_verbose=False,
        )
        mc.max_cycle_macro = 300
        mc.conv_tol = 1e-7
        e_ssg = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertTrue(mc.subspace_converged)
        self.assertLessEqual(e_ssg, e_apsg + 1e-6)
        print(
            "\n[H2O/STO-3G] APSG=%.10f  SSG=%.10f  lowering=%.3e  subspace_moves=%d"
            % (e_apsg, e_ssg, e_apsg - e_ssg, len(mc.subspace_history))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
