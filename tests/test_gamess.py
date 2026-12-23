"""Unit tests for GAMESS punch-file readers (``pygeminal.read_gamess_data``).

Run from the project root after ``pip install -e .``:

    python tests/test_gamess.py -v
"""

import unittest
from pathlib import Path

import numpy as np

from pygeminal.read_gamess_data import (
    load_gamess_system,
    read_gamess_dat,
    read_gamess_vec,
)

try:
    from pyscf import fci

    HAS_PYSCF = True
except Exception:  # pragma: no cover
    HAS_PYSCF = False

FIXTURE = Path(__file__).resolve().parent / "data" / "gamess_h2_sto3g.dat"


class TestGamessReaders(unittest.TestCase):
    def test_read_gamess_vec(self):
        C = read_gamess_vec(FIXTURE)
        self.assertEqual(C.shape, (2, 2))
        np.testing.assert_allclose(C[0], [0.54884228, 1.21245192], atol=1e-8)
        np.testing.assert_allclose(C[1], [0.54884228, -1.21245192], atol=1e-8)

    def test_read_gamess_dat(self):
        dat = read_gamess_dat(FIXTURE)
        self.assertEqual(dat["geom"], [
            ("H", (0.0, 0.0, 0.0)),
            ("H", (0.0, 0.0, 0.74)),
        ])
        self.assertIn("H", dat["basis"])
        shells = dat["basis"]["H"]
        self.assertEqual(len(shells), 1)
        self.assertEqual(shells[0][0], 0)
        self.assertEqual(len(shells[0]) - 1, 3)
        self.assertEqual(dat["mo"].shape, (2, 2))

    @unittest.skipUnless(HAS_PYSCF, "PySCF is required")
    def test_load_gamess_system_and_ci(self):
        from pygeminal import (
            ab_to_det_string,
            ci_from_det_strings,
        )
        from pygeminal.integrals import mo_space_integrals

        mol, mo = load_gamess_system(FIXTURE, unit="Angstrom")
        self.assertEqual(mol.nao_nr(), 2)
        self.assertEqual(mol.nelectron, 2)
        h1, h2, ecore = mo_space_integrals(mol, mo)
        norb, nelec = 2, (1, 1)
        dets = [
            ab_to_det_string(1, 1, norb),
            ab_to_det_string(1, 2, norb),
            ab_to_det_string(2, 1, norb),
            ab_to_det_string(2, 2, norb),
        ]
        res = ci_from_det_strings(
            h1, h2, ecore, norb, nelec, dets, spin_adapted=True
        )
        e_fci = fci.direct_spin1.FCI().kernel(h1, h2, norb, nelec)[0] + ecore
        self.assertAlmostEqual(res["E_det"][0], e_fci, places=9)
        self.assertAlmostEqual(res["E_csf"][0], e_fci, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
