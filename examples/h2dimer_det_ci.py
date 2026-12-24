"""Example: determinant-string CI for the H2 dimer (PySCF orbitals, cc-pVDZ).

The 101 determinant strings of the benchmark are stored in
``examples/data/h2dimer_101_dets.txt``.

Run from the project root after ``pip install -e .``:

    python examples/h2dimer_det_ci.py
"""

from pathlib import Path

import numpy as np
from pyscf import gto

from pygeminal import (
    ab_to_det_string,
    build_fci_matrices,
    ci_from_det_strings,
    determinant_energy,
    load_det_strings,
    stable_rhf,
)
from pygeminal.detsrtingci import report_ci
from pygeminal.integrals import mo_space_integrals
from pygeminal.runtime import Timer, configure_runtime

# Geometry in Angstrom.
H2_DIMER_GEOM = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.741)),
    ("H", (0.0, 1000.0, 0.0)),
    ("H", (0.0, 1000.0, 0.741)),
]


def main():
    total = Timer().start()
    data = Path(__file__).resolve().parent / "data" / "h2dimer_101_dets.txt"
    norb = 6
    nelec = (2, 2)

    mol = gto.M(atom=H2_DIMER_GEOM, basis="cc-pvdz", unit="Angstrom", verbose=0)
    configure_runtime(mol)
    with Timer() as t_rhf:
        mf = stable_rhf(mol)
        mo = mf.mo_coeff[:, :norb]

    with Timer() as t_int:
        h1, h2, ecore = mo_space_integrals(mol, mo)
    det_strings = load_det_strings(data, norb)

    with Timer() as t_ci:
        H, S2, na, nb = build_fci_matrices(h1, h2, ecore, norb, nelec)
        res = ci_from_det_strings(
            h1,
            h2,
            ecore,
            norb,
            nelec,
            det_strings,
            spin_adapted=True,
            mats=(H, S2, na, nb),
        )

    hf_det = ab_to_det_string(0b11, 0b11, norb)
    e_hf_det = determinant_energy(hf_det, h1, h2, ecore, norb, nelec)

    print("[pyscf] E_SCF       = %.12f  (RHF %.3f s)" % (mf.e_tot, t_rhf.elapsed))
    print("[pyscf] E(HF det)   = %.12f  (%s)" % (e_hf_det, hf_det))
    print("[pyscf] CASCI       = %.12f  (integrals %.3f s, CI %.3f s)"
          % (np.linalg.eigvalsh(H)[0], t_int.elapsed, t_ci.elapsed))
    print("[pyscf] Enuc+core   = %.12f" % ecore)
    report_ci(res, title="PySCF cc-pVDZ")
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
