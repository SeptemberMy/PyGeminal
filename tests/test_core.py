"""Unit tests for the PyGeminal core and APIG (pure NumPy/SciPy; no PySCF).

Run from the project root after ``pip install -e .``:

    python tests/test_core.py -v
"""

import itertools
import unittest

import numpy as np

from PyGeminal import APIG, PairHamiltonian, PairSpace, apig, apig_vector
from PyGeminal.core.rdm import (
    energy_from_pair_density,
    pair_density,
    rdm12_from_pair_density,
    rdm1_from_pair_density,
)


def random_eri(norb, seed=0):
    """Random real two-electron integrals with full permutation symmetry."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(norb,) * 4)
    eri = np.zeros_like(raw)
    perms = list(itertools.permutations(range(4)))
    for perm in perms:
        eri += raw.transpose(perm)
    eri /= len(perms)
    return eri


def random_problem(norb, npair, seed=0, physical=True):
    """Random seniority-zero PairHamiltonian."""
    rng = np.random.default_rng(seed)
    if physical:
        # Make a positive-definite-ish physical problem with nontrivial J, K.
        eri = random_eri(norb, seed) * 0.5
        h1e = rng.normal(size=(norb, norb))
        h1e = 0.5 * (h1e + h1e.T)
        h1e += np.diag(np.linspace(-1.5, 1.0, norb))
        problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=0.25)
    else:
        hdiag = rng.normal(size=norb)
        J = rng.normal(size=(norb, norb))
        J = 0.5 * (J + J.T)
        K = rng.normal(size=(norb, norb))
        K = 0.5 * (K + K.T)
        problem = PairHamiltonian(
            norb=norb, npair=npair, hdiag=hdiag, J=J, K=K, ecore=0.25
        )
    return problem


def states_from_masks(masks):
    return [tuple(p for p in range(63) if (int(m) >> p) & 1) for m in masks]


def manual_dense_hamiltonian(problem):
    """Independent dense Hamiltonian in the pair basis (explicit loops)."""
    space = PairSpace(problem.norb, problem.npair)
    states = states_from_masks(space.masks)
    dim = space.dim
    H = np.zeros((dim, dim), dtype=np.float64)
    for a, S in enumerate(states):
        e = sum(2.0 * problem.hdiag[p] + problem.J[p, p] for p in S)
        for i, p in enumerate(S):
            for q in S[i + 1 :]:
                e += 4.0 * problem.J[p, q] - 2.0 * problem.K[p, q]
        H[a, a] = e
        for b, T in enumerate(states):
            if b == a:
                continue
            diff_removed = set(S) - set(T)
            diff_added = set(T) - set(S)
            if len(diff_removed) == 1 and len(diff_added) == 1:
                q = next(iter(diff_removed))
                p = next(iter(diff_added))
                H[b, a] = problem.K[p, q]
            # States differing by more than one pair are not coupled.
    return H


class TestPairSpaceAndHamiltonian(unittest.TestCase):
    def test_hamiltonian_matches_manual(self):
        for norb, npair, seed in [(3, 1, 0), (3, 2, 1), (4, 2, 2), (5, 2, 3)]:
            problem = random_problem(norb, npair, seed=seed, physical=True)
            space = PairSpace(norb, npair)
            H_manual = manual_dense_hamiltonian(problem)
            H = problem.dense(space)
            np.testing.assert_allclose(H, H_manual, atol=1e-12)
            # Diagonal vector
            np.testing.assert_allclose(problem.diag(space), np.diag(H_manual), atol=1e-12)
            # Matvec
            rng = np.random.default_rng(seed + 100)
            v = rng.normal(size=space.dim)
            np.testing.assert_allclose(problem.matvec(space, v), H_manual @ v, atol=1e-12)

    def test_from_eri_integrals(self):
        norb = 4
        eri = random_eri(norb, seed=5)
        rng = np.random.default_rng(5)
        h1e = rng.normal(size=(norb, norb))
        h1e = 0.5 * (h1e + h1e.T)
        problem = PairHamiltonian.from_eri(h1e, eri, npair=2, ecore=0.3)
        self.assertAlmostEqual(problem.ecore, 0.3)
        np.testing.assert_allclose(problem.hdiag, np.diag(h1e))
        for p in range(norb):
            for q in range(norb):
                self.assertAlmostEqual(problem.J[p, q], eri[p, p, q, q], places=12)
                self.assertAlmostEqual(problem.K[p, q], eri[p, q, q, p], places=12)
        # K is the pair-hopping integral (pq|pq) for real orbitals.
        np.testing.assert_allclose(
            problem.K, np.einsum("pqpq->pq", eri), atol=1e-10
        )

    def test_space_dimension_and_occupations(self):
        space = PairSpace(4, 2)
        self.assertEqual(space.dim, 6)
        self.assertEqual(space.occ.shape, (6, 4))
        self.assertTrue(np.all(space.occ.sum(axis=1) == 2))
        # every occupation vector is unique
        self.assertEqual(len({tuple(r) for r in space.occ}), 6)


class TestAPIGVectorAndDensities(unittest.TestCase):
    def test_vector_matches_permanent(self):
        norb, npair = 4, 2
        rng = np.random.default_rng(3)
        C = rng.normal(size=(norb, npair))
        vec, spaces = apig_vector(norb, npair, C)
        space = spaces[-1]
        for mask in space.masks:
            occ = [p for p in range(norb) if (int(mask) >> p) & 1]
            perm = 0.0
            for perm_idx in itertools.permutations(range(npair)):
                term = 1.0
                for row, col in zip(occ, perm_idx):
                    term *= C[row, col]
                perm += term
            self.assertAlmostEqual(vec[space.index_of(int(mask))], perm, places=12)

    def test_densities_and_energy_consistency(self):
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=11, physical=True)
        rng = np.random.default_rng(12)
        C = rng.normal(size=(norb, npair))
        vec, spaces = apig_vector(norb, npair, C)
        space = spaces[-1]
        vec = vec / np.linalg.norm(vec)
        dens = pair_density(space, vec)
        e_direct = float(np.dot(vec, problem.matvec(space, vec)))
        e_dens = energy_from_pair_density(problem, dens)
        self.assertAlmostEqual(e_direct, e_dens, places=11)
        # Basic density identities
        np.testing.assert_allclose(np.diag(dens.nn), dens.n, atol=1e-12)
        np.testing.assert_allclose(np.diag(dens.M), dens.n, atol=1e-12)
        np.testing.assert_allclose(dens.M, dens.M.T, atol=1e-12)
        np.testing.assert_allclose(dens.nn, dens.nn.T, atol=1e-12)
        dm1 = rdm1_from_pair_density(dens)
        self.assertAlmostEqual(float(np.trace(dm1)), 2.0 * npair, places=12)
        np.testing.assert_allclose(np.diag(dm1), 2.0 * dens.n, atol=1e-13)

    def test_gauge_invariance_column_scaling(self):
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=13, physical=True)
        rng = np.random.default_rng(14)
        C = rng.normal(size=(norb, npair))
        scales = np.array([2.0, -0.5])
        e1, _, _, _ = APIG(problem, verbose=False)._energy_grad_coeffs(C)
        e2, _, _, _ = APIG(problem, verbose=False)._energy_grad_coeffs(C * scales[None, :])
        self.assertAlmostEqual(e1, e2, places=12)


class TestAPIGGradient(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        for norb, npair, seed in [(4, 2, 21), (5, 2, 22)]:
            problem = random_problem(norb, npair, seed=seed, physical=True)
            solver = APIG(problem, verbose=False)
            rng = np.random.default_rng(seed + 1)
            C = rng.normal(size=(norb, npair))
            e0, grad, _, _ = solver._energy_grad_coeffs(C)
            eps = 1e-6
            num = np.zeros_like(C)
            for p in range(norb):
                for g in range(npair):
                    Cp = C.copy()
                    Cp[p, g] += eps
                    Cm = C.copy()
                    Cm[p, g] -= eps
                    ep = solver._energy_grad_coeffs(Cp)[0]
                    em = solver._energy_grad_coeffs(Cm)[0]
                    num[p, g] = (ep - em) / (2.0 * eps)
            err = np.max(np.abs(num - grad))
            scale = max(1.0, float(np.max(np.abs(num))))
            self.assertLess(err / scale, 1e-6, msg="gradient mismatch: %g" % (err / scale))

    def test_penalty_free_stationarity_condition(self):
        # Independent column scaling invariance implies diag(C^T grad_C) = 0.
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=31, physical=True)
        solver = APIG(problem, verbose=False)
        rng = np.random.default_rng(32)
        C = rng.normal(size=(norb, npair))
        _, grad, _, _ = solver._energy_grad_coeffs(C)
        diag = np.diag(C.T @ grad)
        np.testing.assert_allclose(diag, np.zeros(npair), atol=1e-10)


class TestAPIGOptimization(unittest.TestCase):
    def test_kp_limit_single_determinant(self):
        # K = P: only one seniority-zero state exists.
        problem = random_problem(3, 3, seed=41, physical=True)
        solver = APIG(problem, nstarts=2, seed=1, verbose=False).run()
        space = PairSpace(3, 3)
        exact = float(problem.diag(space)[0] + problem.ecore)
        self.assertAlmostEqual(solver.e_tot, exact, places=10)
        self.assertEqual(solver.vec.shape, (1,))

    def test_p1_equals_exact_pair_ci(self):
        # P = 1: APIG parameterizes the whole seniority-zero space.
        norb, npair = 4, 1
        problem = random_problem(norb, npair, seed=42, physical=True)
        space = PairSpace(norb, npair)
        H = problem.dense(space)
        exact = float(np.linalg.eigvalsh(H)[0] + problem.ecore)
        solver = APIG(problem, nstarts=3, seed=2, maxiter=1000, verbose=False).run()
        self.assertAlmostEqual(solver.e_tot, exact, places=7)

    def test_k3_p2_equals_exact_pair_ci(self):
        # K=3, P=2: the APIG manifold covers all seniority-zero states.
        norb, npair = 3, 2
        problem = random_problem(norb, npair, seed=43, physical=True)
        space = PairSpace(norb, npair)
        H = problem.dense(space)
        exact = float(np.linalg.eigvalsh(H)[0] + problem.ecore)
        solver = APIG(
            problem, nstarts=6, seed=3, maxiter=2000, gtol=1e-10, verbose=False
        ).run()
        self.assertAlmostEqual(solver.e_tot, exact, places=6)
        self.assertGreaterEqual(solver.e_tot, exact - 1e-9)

    def test_k4_p2_variational_bounds(self):
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=44, physical=True)
        space = PairSpace(norb, npair)
        H = problem.dense(space)
        exact = float(np.linalg.eigvalsh(H)[0] + problem.ecore)
        solver = APIG(problem, nstarts=3, seed=4, maxiter=1000, verbose=False).run()
        # Variational bound
        self.assertGreaterEqual(solver.e_tot, exact - 1e-8)
        # APIG must be at least as good as the determinant with the first P orbitals
        C0 = np.zeros((norb, npair))
        C0[np.arange(npair), np.arange(npair)] = 1.0
        v0, _ = apig_vector(norb, npair, C0)
        e0 = float(v0 @ H @ v0 / np.dot(v0, v0)) + problem.ecore
        self.assertLessEqual(solver.e_tot, e0 + 1e-8)
        # Multi-start energy should not be worse than the first start.
        self.assertLessEqual(solver.e_tot, solver.start_results[0]["e_tot"] + 1e-8)

    def test_reproducible_and_state_consistency(self):
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=45, physical=True)
        s1 = APIG(problem, nstarts=2, seed=5, maxiter=500, verbose=False).run()
        s2 = APIG(problem, nstarts=2, seed=5, maxiter=500, verbose=False).run()
        self.assertAlmostEqual(s1.e_tot, s2.e_tot, places=10)
        np.testing.assert_allclose(s1.coeffs, s2.coeffs, atol=1e-7)
        # Column norms fixed to one
        np.testing.assert_allclose(np.linalg.norm(s1.coeffs, axis=0), np.ones(npair), atol=1e-8)
        # Stored vector reproduces stored energy
        e_check = float(s1.vec @ problem.matvec(s1.space, s1.vec)) + problem.ecore
        self.assertAlmostEqual(e_check, s1.e_tot, places=10)
        # Densities reproduce the energy
        e_dens = energy_from_pair_density(problem, s1.density) + problem.ecore
        self.assertAlmostEqual(e_dens, s1.e_tot, places=10)

    def test_low_level_kernel_and_rdm1(self):
        norb, npair = 4, 2
        eri = random_eri(norb, seed=51)
        rng = np.random.default_rng(51)
        h1e = rng.normal(size=(norb, norb))
        h1e = 0.5 * (h1e + h1e.T)
        solver = apig.kernel(
            h1e, eri, norb, 2 * npair, ecore=0.1, nstarts=3, seed=6, maxiter=800, verbose=False
        )
        problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=0.1)
        ref = APIG(problem, nstarts=3, seed=6, maxiter=800, verbose=False).run()
        self.assertAlmostEqual(solver.e_tot, ref.e_tot, places=8)
        dm1 = solver.make_rdm1()
        self.assertEqual(dm1.shape, (norb, norb))
        self.assertAlmostEqual(float(np.trace(dm1)), 2.0 * npair, places=8)
        info = solver.analyze(verbose=False)
        self.assertIn("geminal_coeffs", info)
        self.assertIn("n_occupation", info)


class TestRDM2(unittest.TestCase):
    def test_rdm12_energy_contraction(self):
        # Check the spin-traced 1-/2-RDM convention via the energy expression
        # E = sum_pq h_pq dm1_qp + 1/2 sum_pqrs (pq|rs) dm2_pqrs.
        for norb, npair, seed in [(4, 2, 61), (5, 2, 62), (4, 1, 63)]:
            eri = random_eri(norb, seed)
            rng = np.random.default_rng(seed)
            h1e = rng.normal(size=(norb, norb))
            h1e = 0.5 * (h1e + h1e.T)
            problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=0.3)
            C = rng.normal(size=(norb, npair))
            vec, spaces = apig_vector(norb, npair, C)
            space = spaces[-1]
            vec = vec / np.linalg.norm(vec)
            dens = pair_density(space, vec)
            dm1, dm2 = rdm12_from_pair_density(dens)
            e_dm = float(
                np.einsum("pq,qp", h1e, dm1)
                + 0.5 * np.einsum("pqrs,pqrs", eri, dm2)
                + problem.ecore
            )
            e_direct = float(np.dot(vec, problem.matvec(space, vec)) + problem.ecore)
            self.assertAlmostEqual(e_dm, e_direct, places=10)
            self.assertEqual(dm2.shape, (norb,) * 4)
            self.assertAlmostEqual(float(np.trace(dm1)), 2.0 * npair, places=12)

    def test_make_rdm12_method(self):
        norb, npair = 4, 2
        problem = random_problem(norb, npair, seed=64, physical=True)
        solver = APIG(problem, nstarts=2, seed=3, maxiter=500, verbose=False).run()
        dm1, dm2 = solver.make_rdm12()
        self.assertEqual(dm1.shape, (norb, norb))
        self.assertEqual(dm2.shape, (norb,) * 4)
        np.testing.assert_allclose(dm1, solver.make_rdm1(), atol=1e-12)
        np.testing.assert_allclose(dm2, solver.make_rdm2(), atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
