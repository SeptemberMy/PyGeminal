"""Tests for pCCD / AP1roG (PyGeminal.pccd) and its variational variant VpCCD.

Run from the project root after ``pip install -e .``:

    python tests/test_pccd.py -v

The pure NumPy tests check the projected residual, energy, Jacobian, lambda
equations and effective density matrices without PySCF.  The PySCF tests use
small STO-3G molecules for fixed-orbital and orbital-optimized pCCD/VpCCD.
"""

import unittest

import numpy as np
from scipy.linalg import expm

try:
    from pyscf import fci, gto

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

from PyGeminal import APIG, PCCD, VPCCD, PairSpace, stable_rhf
from PyGeminal.apig import apig_vector
from PyGeminal.core.hamiltonian import PairHamiltonian
from PyGeminal.core.pairspace import swap_transitions
from PyGeminal.pccd import (
    amplitudes_to_coeffs,
    dense_jacobian,
    effective_densities,
    energy,
    jacobian_action,
    jacobian_transpose_action,
    lagrangian_density_coefficients,
    normalize_orbitals,
    reference_energy,
    residual,
    solve_lambda,
)


def _random_problem(norb, npair, seed=0, strong_gap=True):
    """Random PairHamiltonian; optionally put virtuals clearly above occupied."""
    rng = np.random.default_rng(seed)
    hdiag = rng.normal(size=norb) * 0.2
    if strong_gap:
        hdiag = hdiag + np.arange(norb) * 0.8
    A = rng.normal(size=(norb, norb))
    J = 0.05 * (A + A.T)
    B = rng.normal(size=(norb, norb))
    K = 0.05 * (B + B.T)
    J = 0.5 * (J + J.T)
    K = 0.5 * (K + K.T)
    return PairHamiltonian(
        norb=norb, npair=npair, hdiag=hdiag, J=J, K=K, ecore=0.1
    )


def _reference_matrix(problem, occ_orbitals=None):
    """Dense matrix exponential reference for residual and energy checks."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    K = problem.norb
    P = problem.npair
    space = PairSpace(K, P)
    H = problem.dense(space)
    ref_idx = space.index_of(sum(1 << int(p) for p in occ))
    e_ref = np.zeros(space.dim)
    e_ref[ref_idx] = 1.0
    return occ, virt, space, H, ref_idx, e_ref


def _T_matrix(t, space, occ, virt):
    T = np.zeros((space.dim, space.dim))
    for ig, i in enumerate(occ):
        for ia, a in enumerate(virt):
            M = np.zeros((space.dim, space.dim))
            src, dst = swap_transitions(space, int(a), int(i))
            M[dst, src] = 1.0
            T += t[ia, ig] * M
    return T


class TestPCCDCore(unittest.TestCase):
    def test_residual_energy_and_wavefunction_formulas(self):
        for norb, npair, occ_orbitals in [
            (4, 2, None),
            (5, 2, None),
            (6, 2, [1, 4]),
        ]:
            problem = _random_problem(norb, npair, seed=10 + norb)
            occ, virt, space, H, ref_idx, e_ref_vec = _reference_matrix(
                problem, occ_orbitals
            )
            rng = np.random.default_rng(norb * 3 + npair)
            t = rng.normal(size=(virt.size, npair)) * 0.15
            T = _T_matrix(t, space, occ, virt)
            eT = expm(T)
            emT = expm(-T)
            psi = eT @ e_ref_vec
            Heff = emT @ H @ eT
            R_ref = np.empty_like(t)
            for ig, i in enumerate(occ):
                for ia, a in enumerate(virt):
                    phi = np.zeros(space.dim)
                    src, dst = swap_transitions(space, int(a), int(i))
                    # |Phi_i^a> = P_a^dag P_i |Phi0>
                    mask_ref = sum(1 << int(p) for p in occ)
                    mask_ex = (mask_ref ^ (1 << int(i))) | (1 << int(a))
                    phi[space.index_of(mask_ex)] = 1.0
                    R_ref[ia, ig] = float(phi @ (Heff @ e_ref_vec))
            np.testing.assert_allclose(
                residual(problem, t, occ_orbitals), R_ref, atol=1e-12
            )
            e_ref = float(Heff[ref_idx, ref_idx]) + problem.ecore
            self.assertAlmostEqual(energy(problem, t, occ_orbitals), e_ref, places=12)
            # exp(T)|Phi0> == geminal product == apig_vector(C)
            C = amplitudes_to_coeffs(t, norb, npair, occ_orbitals)
            vec_apig, _ = apig_vector(norb, npair, C)
            np.testing.assert_allclose(vec_apig, psi, atol=1e-12)

    def test_jacobian_lambda_and_custom_orbitals(self):
        problem = _random_problem(6, 2, seed=21)
        for occ_orbitals in [None, [1, 4]]:
            occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
            rng = np.random.default_rng(22)
            t = rng.normal(size=(virt.size, problem.npair)) * 0.1
            dt = rng.normal(size=t.shape) * 1e-5
            Jdt = jacobian_action(problem, t, dt, occ_orbitals)
            eps = 1e-6
            fd = (
                residual(problem, t + eps * dt, occ_orbitals)
                - residual(problem, t - eps * dt, occ_orbitals)
            ) / (2 * eps)
            np.testing.assert_allclose(Jdt, fd, atol=1e-8)
            w = rng.normal(size=t.shape)
            lhs = float(np.sum(w * Jdt))
            rhs = float(
                np.sum(jacobian_transpose_action(problem, t, w, occ_orbitals) * dt)
            )
            self.assertAlmostEqual(lhs, rhs, places=10)
            Jd = dense_jacobian(problem, t, occ_orbitals)
            np.testing.assert_allclose(
                Jd @ dt.ravel(), Jdt.ravel(), atol=1e-12
            )
            lam, lres = solve_lambda(problem, t, occ_orbitals)
            self.assertLess(lres, 1e-9)
            # stationarity of L: dE/dt + (dR/dt)^T lambda = 0
            grad_e = problem.K[
                np.ix_(virt, occ)
            ]
            stat = grad_e + jacobian_transpose_action(problem, t, lam, occ_orbitals)
            np.testing.assert_allclose(stat, 0.0, atol=1e-8)

    def test_lagrangian_coefficients_and_effective_density(self):
        problem = _random_problem(6, 2, seed=31)
        occ, virt = normalize_orbitals(problem.norb, problem.npair, [1, 4])
        rng = np.random.default_rng(32)
        t = rng.normal(size=(virt.size, problem.npair)) * 0.1
        lam = rng.normal(size=t.shape) * 0.1
        ch, cJ, cK = lagrangian_density_coefficients(
            problem, t, lam, occ_orbitals=[1, 4]
        )
        # finite-difference check of the Lagrangian w.r.t. hdiag, J, K
        def L_val(hdiag=None, J=None, K=None):
            prob = PairHamiltonian(
                norb=problem.norb,
                npair=problem.npair,
                hdiag=problem.hdiag if hdiag is None else hdiag,
                J=problem.J if J is None else J,
                K=problem.K if K is None else K,
                ecore=0.0,
            )
            return energy(prob, t, [1, 4]) + float(
                np.sum(lam * residual(prob, t, [1, 4]))
            )

        h = 1e-6
        for p in range(problem.norb):
            hp = problem.hdiag.copy()
            hp[p] += h
            hm = problem.hdiag.copy()
            hm[p] -= h
            fd = (L_val(hdiag=hp) - L_val(hdiag=hm)) / (2 * h)
            self.assertAlmostEqual(fd, ch[p], places=6)
        for p in range(problem.norb):
            for q in range(problem.norb):
                Jp = problem.J.copy()
                Jm = problem.J.copy()
                Kp = problem.K.copy()
                Km = problem.K.copy()
                Jp[p, q] += h
                Jm[p, q] -= h
                Kp[p, q] += h
                Km[p, q] -= h
                if p != q:
                    Jp[q, p] += h
                    Jm[q, p] -= h
                    Kp[q, p] += h
                    Km[q, p] -= h
                dJ = (L_val(J=Jp) - L_val(J=Jm)) / (2 * h)
                dK = (L_val(K=Kp) - L_val(K=Km)) / (2 * h)
                if p == q:
                    self.assertAlmostEqual(dJ, cJ[p, p], places=6)
                else:
                    self.assertAlmostEqual(dJ, cJ[p, q] + cJ[q, p], places=6)
                    self.assertAlmostEqual(dK, cK[p, q] + cK[q, p], places=6)
        # contraction identity with a random real-orbital ERI tensor
        eri0 = rng.normal(size=(problem.norb,) * 4)

        def sym8(e):
            perms = [
                (0, 1, 2, 3),
                (1, 0, 2, 3),
                (0, 1, 3, 2),
                (1, 0, 3, 2),
                (2, 3, 0, 1),
                (3, 2, 0, 1),
                (2, 3, 1, 0),
                (3, 2, 1, 0),
            ]
            out = np.zeros_like(e)
            for perm in perms:
                out += np.transpose(e, perm)
            return out / 8.0

        eri = sym8(eri0)
        J_e = np.einsum("ppqq->pq", eri)
        K_e = np.einsum("pqqp->pq", eri)
        dm1, dm2 = effective_densities(problem, t, lam, occ_orbitals=[1, 4])
        val_dm = np.sum(np.diag(problem.hdiag) * dm1) + 0.5 * np.einsum(
            "pqrs,pqrs->", eri, dm2
        )
        val_coeff = (
            np.sum(ch * problem.hdiag) + np.sum(cJ * J_e) + np.sum(cK * K_e)
        )
        self.assertAlmostEqual(val_dm, val_coeff, places=10)
        self.assertAlmostEqual(float(np.trace(dm1)), 2.0 * problem.npair, places=10)

    def test_solvers_limits_and_methods(self):
        # physical-like Hamiltonian: DIIS and Newton agree on the ground root
        problem = _random_problem(4, 2, seed=41, strong_gap=True)
        s_diis = PCCD(problem, solver="diis", tol=1e-11, verbose=False).run()
        s_newton = PCCD(problem, solver="newton", tol=1e-11, verbose=False).run()
        self.assertTrue(s_diis.converged)
        self.assertTrue(s_newton.converged)
        self.assertLess(s_diis.optimality, 1e-10)
        self.assertLess(s_newton.optimality, 1e-10)
        self.assertAlmostEqual(s_diis.e_tot, s_newton.e_tot, places=10)
        np.testing.assert_allclose(s_diis.t, s_newton.t, atol=1e-8)
        self.assertAlmostEqual(float(np.trace(s_diis.dm1)), 4.0, places=9)
        self.assertLess(s_diis.lambda_residual, 1e-9)
        # P = 1: pCCD is exact in the seniority-zero space
        problem1 = _random_problem(4, 1, seed=42)
        space1 = PairSpace(4, 1)
        exact1 = float(np.linalg.eigvalsh(problem1.dense(space1))[0]) + problem1.ecore
        s1 = PCCD(problem1, tol=1e-11, verbose=False).run()
        self.assertTrue(s1.converged)
        self.assertAlmostEqual(s1.e_tot, exact1, places=9)
        # custom reference orbital
        s1c = PCCD(
            problem1, occ_orbitals=[2], tol=1e-11, verbose=False
        ).run()
        self.assertTrue(s1c.converged)
        self.assertAlmostEqual(s1c.e_tot, exact1, places=8)
        # K = P: no virtual orbitals, reference energy only
        problem_rhf = PairHamiltonian(
            norb=2,
            npair=2,
            hdiag=np.array([0.1, 0.2]),
            J=np.array([[1.0, 0.3], [0.3, 0.8]]),
            K=np.array([[1.0, 0.2], [0.2, 0.8]]),
            ecore=0.05,
        )
        s_rhf = PCCD(problem_rhf, verbose=False).run()
        self.assertTrue(s_rhf.converged)
        self.assertAlmostEqual(
            s_rhf.e_tot,
            problem_rhf.ecore + reference_energy(problem_rhf),
            places=12,
        )
        # custom occ orbitals on a many-pair problem
        problem_c = _random_problem(6, 2, seed=43, strong_gap=True)
        sc = PCCD(problem_c, occ_orbitals=[3, 4], verbose=False).run()
        self.assertTrue(sc.converged)
        self.assertLess(sc.optimality, 1e-9)

    def test_vpccd_gradient_and_energy_bound(self):
        problem = _random_problem(4, 2, seed=51, strong_gap=True)
        rng = np.random.default_rng(52)
        vpccd = VPCCD(problem, verbose=False)
        x0 = rng.normal(size=vpccd.V * vpccd.P) * 0.05
        e0, g0 = vpccd._objective(x0)
        eps = 1e-6
        fd = np.empty_like(x0)
        for k in range(x0.size):
            xp = x0.copy()
            xm = x0.copy()
            xp[k] += eps
            xm[k] -= eps
            fd[k] = (vpccd._objective(xp)[0] - vpccd._objective(xm)[0]) / (2 * eps)
        np.testing.assert_allclose(g0, fd, atol=1e-6)

        vpccd.run()
        self.assertTrue(vpccd.converged)
        self.assertLess(vpccd.optimality, 1e-6)
        space = PairSpace(4, 2)
        exact = float(np.linalg.eigvalsh(problem.dense(space))[0]) + problem.ecore
        # variational upper bound
        self.assertGreaterEqual(vpccd.e_tot, exact - 1e-10)
        vec = vpccd.make_vec()
        self.assertAlmostEqual(float(np.dot(vec, vec)), 1.0, places=10)
        dm1 = vpccd.make_rdm1()
        self.assertAlmostEqual(float(np.trace(dm1)), 4.0, places=9)


@unittest.skipUnless(HAS_PYSCF, "PySCF is required for tests.test_pccd")
class TestPCCDPySCF(unittest.TestCase):
    def test_h2_sto3g_fixed_and_orbital_optimization(self):
        from PyGeminal.mcscf import PCCD_CASSCF, VPCCD_CASSCF

        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        e_fci = float(fci.FCI(mf).kernel()[0])

        pccd = PCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        self.assertTrue(pccd.converged)
        self.assertLess(pccd.optimality, 1e-9)
        self.assertAlmostEqual(pccd.e_tot, e_fci, places=8)
        self.assertAlmostEqual(float(np.trace(pccd.dm1)), 2.0, places=9)

        vpccd = VPCCD.from_mf(mf, ncas=2, nelecas=2, verbose=False).run()
        self.assertTrue(vpccd.converged)
        self.assertAlmostEqual(vpccd.e_tot, e_fci, places=7)

        mc = PCCD_CASSCF(mf, 2, 2, pccd_verbose=False)
        mc.verbose = 0
        mc.max_cycle_macro = 50
        mc.conv_tol = 1e-7
        e_mc = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e_mc, e_fci, places=7)

        mc_v = VPCCD_CASSCF(mf, 2, 2, vpccd_verbose=False)
        mc_v.verbose = 0
        mc_v.max_cycle_macro = 50
        mc_v.conv_tol = 1e-7
        e_mc_v = mc_v.kernel()[0]
        self.assertTrue(mc_v.converged)
        self.assertAlmostEqual(e_mc_v, e_fci, places=7)
        print(
            "\n[H2/STO-3G] E_FCI=%.10f  pCCD(fixed MOs)=%.10f  "
            "VpCCD(fixed MOs)=%.10f  OO-pCCD=%.10f  OO-VpCCD=%.10f"
            % (e_fci, pccd.e_tot, vpccd.e_tot, e_mc, e_mc_v)
        )

    def test_h2_custom_reference_orbital(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", verbose=0)
        mf = stable_rhf(mol)
        e_fci = float(fci.FCI(mf).kernel()[0])
        pccd = PCCD.from_mf(
            mf, ncas=2, nelecas=2, occ_orbitals=[1], verbose=False
        ).run()
        self.assertTrue(pccd.converged)
        self.assertAlmostEqual(pccd.e_tot, e_fci, places=7)

    def test_h4_sto3g_orbital_optimization_comparison(self):
        from PyGeminal import pairci
        from PyGeminal.mcscf import PCCD_CASSCF, VPCCD_CASSCF

        mol = gto.M(
            atom="H 0 0 0; H 1.5 0 0; H 0 1.5 0; H 1.5 1.5 0",
            basis="sto-3g",
            verbose=0,
        )
        mf = stable_rhf(mol)
        pccd = PCCD.from_mf(mf, ncas=4, nelecas=4, verbose=False).run()
        vpccd = VPCCD.from_mf(mf, ncas=4, nelecas=4, verbose=False).run()
        self.assertTrue(pccd.converged)
        self.assertTrue(vpccd.converged)
        self.assertLess(pccd.optimality, 1e-8)
        self.assertLess(vpccd.optimality, 1e-5)
        e_doci, _, conv_doci = pairci.solve(pccd.problem, tol=1e-10)
        self.assertTrue(conv_doci)
        self.assertLess(abs(pccd.e_tot - e_doci), 0.05)
        self.assertLess(abs(vpccd.e_tot - e_doci), 0.05)

        mc = PCCD_CASSCF(mf, 4, 4, pccd_verbose=False)
        mc.verbose = 0
        mc.max_cycle_macro = 100
        mc.conv_tol = 1e-7
        e_mc = mc.kernel()[0]
        self.assertTrue(mc.converged)
        self.assertLessEqual(e_mc, pccd.e_tot + 1e-5)

        mc_v = VPCCD_CASSCF(mf, 4, 4, vpccd_verbose=False)
        mc_v.verbose = 0
        mc_v.max_cycle_macro = 100
        mc_v.conv_tol = 1e-7
        e_mc_v = mc_v.kernel()[0]
        self.assertTrue(mc_v.converged)
        self.assertLessEqual(e_mc_v, vpccd.e_tot + 1e-5)
        print(
            "\n[H4/STO-3G square] RHF=%.10f  DOCI=%.10f  pCCD(fixed MOs)=%.10f  "
            "VpCCD(fixed MOs)=%.10f  OO-pCCD=%.10f  OO-VpCCD=%.10f"
            % (mf.e_tot, e_doci, pccd.e_tot, vpccd.e_tot, e_mc, e_mc_v)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
