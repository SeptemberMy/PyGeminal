"""Unit tests for determinant-string CI tools (``pygeminal.detsrtingci``).

Run from the project root after ``pip install -e .``:

    python tests/test_detci.py -v
"""

import itertools
import unittest
from pathlib import Path

import numpy as np

from pygeminal import (
    ab_to_det_string,
    build_fci_matrices,
    ci_from_det_strings,
    det_address,
    det_string_to_ab,
    determinant_energy,
    load_det_strings,
)
from pygeminal.detsrtingci import occ_string_to_det, spin_adapted_csfs
from pygeminal.integrals import mo_space_integrals

try:
    from pyscf import fci, gto, scf

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False


def random_integrals(norb, seed=0):
    """Random symmetric one- and two-electron integrals (chemists' notation)."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(norb,) * 4)
    eri = np.zeros_like(raw)
    for perm in itertools.permutations(range(4)):
        eri += raw.transpose(perm)
    eri /= 24.0
    h1 = rng.normal(size=(norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    return h1, eri


def all_det_strings(norb, nelec):
    """All determinant strings for ``nelec = (n_alpha, n_beta)``."""
    out = []
    for alpha in itertools.combinations(range(norb), nelec[0]):
        A = sum(1 << i for i in alpha)
        for beta in itertools.combinations(range(norb), nelec[1]):
            B = sum(1 << i for i in beta)
            out.append(ab_to_det_string(A, B, norb))
    return out


class TestDetStrings(unittest.TestCase):
    def test_roundtrip_and_address(self):
        norb = 3
        A, B = 0b101, 0b011
        s = ab_to_det_string(A, B, norb)
        self.assertEqual(s, "110110")
        self.assertEqual(det_string_to_ab(s, norb), (A, B))
        if HAS_PYSCF:
            from pyscf.fci import cistring

            idx = det_address(A, B, norb, (2, 2))
            nb = cistring.num_strings(norb, 2)
            self.assertEqual(
                idx,
                cistring.str2addr(norb, 2, A) * nb + cistring.str2addr(norb, 2, B),
            )

    def test_load_det_strings_data_file(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "data"
            / "h2dimer_101_dets.txt"
        )
        dets = load_det_strings(path, 6)
        self.assertEqual(len(dets), 101)
        self.assertTrue(all(len(d) == 12 for d in dets))

    def test_occ_string_to_det_and_phase(self):
        A, B, ph = occ_string_to_det("1a 1b", 2)
        self.assertEqual((A, B, ph), (0b01, 0b01, 1.0))
        A, B, ph = occ_string_to_det("1b 1a", 2)
        self.assertEqual((A, B, ph), (0b01, 0b01, -1.0))
        A, B, ph = occ_string_to_det("2a 1b", 3)
        self.assertEqual((A, B, ph), (0b010, 0b001, 1.0))


class TestDetCI(unittest.TestCase):
    @unittest.skipUnless(HAS_PYSCF, "PySCF is required")
    def test_determinant_energy_matches_dense_diagonal(self):
        norb, nelec, ecore = 3, (2, 1), 0.5
        h1, eri = random_integrals(norb, seed=7)
        H, S2, na, nb = build_fci_matrices(h1, eri, ecore, norb, nelec)
        self.assertEqual(H.shape, (na * nb, na * nb))
        np.testing.assert_allclose(H, H.T, atol=1e-12)
        np.testing.assert_allclose(S2, S2.T, atol=1e-12)

        dets = all_det_strings(norb, nelec)
        for s in dets[:5]:
            idx = det_address(*det_string_to_ab(s, norb), norb, nelec)
            self.assertAlmostEqual(
                determinant_energy(s, h1, eri, ecore, norb, nelec),
                H[idx, idx],
                places=10,
            )

    @unittest.skipUnless(HAS_PYSCF, "PySCF is required")
    def test_det_ci_matches_dense_eigenvalues(self):
        norb, nelec, ecore = 3, (2, 1), 0.2
        h1, eri = random_integrals(norb, seed=11)
        H, S2, na, nb = build_fci_matrices(h1, eri, ecore, norb, nelec)
        dets = all_det_strings(norb, nelec)
        res = ci_from_det_strings(
            h1, eri, ecore, norb, nelec, dets, spin_adapted=False,
            mats=(H, S2, na, nb),
        )
        np.testing.assert_allclose(res["E_det"], np.linalg.eigvalsh(H), atol=1e-10)

    @unittest.skipUnless(HAS_PYSCF, "PySCF is required")
    def test_h2_sto3g_ci_matches_fci(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        h1, h2, ecore = mo_space_integrals(mol, mf.mo_coeff)
        norb, nelec = 2, (1, 1)
        dets = all_det_strings(norb, nelec)
        self.assertEqual(len(dets), 4)

        e_fci = fci.direct_spin1.FCI().kernel(h1, h2, norb, nelec)[0] + ecore
        res = ci_from_det_strings(
            h1, h2, ecore, norb, nelec, dets, spin_adapted=True
        )
        self.assertAlmostEqual(res["E_det"][0], e_fci, places=9)
        self.assertAlmostEqual(res["E_csf"][0], e_fci, places=9)
        V = res["V"]
        self.assertEqual(V.shape[1], 3)  # three singlets, one triplet
        self.assertLess(np.abs(V.T @ res["S2"] @ V).max(), 1e-8)
        np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-8)

    @unittest.skipUnless(HAS_PYSCF, "PySCF is required")
    def test_spin_adapted_csfs_singlet_subspace(self):
        norb, nelec, ecore = 2, (1, 1), 0.0
        h1, eri = random_integrals(norb, seed=3)
        H, S2, na, nb = build_fci_matrices(h1, eri, ecore, norb, nelec)
        dets = all_det_strings(norb, nelec)
        res = ci_from_det_strings(
            h1, eri, ecore, norb, nelec, dets, spin_adapted=False,
            mats=(H, S2, na, nb),
        )
        V, labels = spin_adapted_csfs(dets, res["S2"], norb)
        self.assertEqual(V.shape[1], 3)
        self.assertLess(np.abs(V.T @ res["S2"] @ V).max(), 1e-8)
        self.assertTrue(all(label.startswith(("det", "dets")) for label in labels))


if __name__ == "__main__":
    unittest.main(verbosity=2)
