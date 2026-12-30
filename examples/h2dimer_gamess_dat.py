"""Example: read a GAMESS punch (``.dat``) file and run determinant-string CI.

The GAMESS-US punch file must contain the ``$DATA`` (geometry + basis) and
``$VEC`` (MO coefficients) blocks.

Defaults adapt to the system read from the file: the active space uses
``min(6, nmo)`` orbitals and the electron numbers come from the molecule;
use ``--norb/--nalpha/--nbeta`` to override.  If ``--dets`` is omitted all
determinant strings of the active space are enumerated; pass e.g.
``--dets examples/data/h2dimer_101_dets.txt`` to restrict the CI to the 101
determinant strings of the H2 dimer benchmark.

Run from the project root after ``pip install -e .``:

    python examples/h2dimer_gamess_dat.py path/to/h2dimer.dat
"""

import argparse
from pathlib import Path

import numpy as np

from PyGeminal import (
    ab_to_det_string,
    build_fci_matrices,
    ci_from_det_strings,
    determinant_energy,
    enumerate_det_strings,
    load_det_strings,
    load_gamess_system,
    read_gamess_dat,
)
from PyGeminal.detsrtingci import report_ci
from PyGeminal.integrals import mo_space_integrals
from PyGeminal.runtime import Timer, configure_runtime


def main(argv=None):
    ap = argparse.ArgumentParser(description="determinant-string CI from GAMESS .dat")
    ap.add_argument("dat", help="GAMESS punch (.dat) file")
    ap.add_argument("--basis", default=None, help="override basis (default: $DATA basis)")
    ap.add_argument(
        "--norb",
        type=int,
        default=None,
        help="number of active orbitals (default: min(6, nmo))",
    )
    ap.add_argument("--nalpha", type=int, default=None, help="alpha electrons (default: molecule)")
    ap.add_argument("--nbeta", type=int, default=None, help="beta electrons (default: molecule)")
    ap.add_argument(
        "--dets",
        default=None,
        help="determinant-string file (default: enumerate all for active space)",
    )
    args = ap.parse_args(argv)
    total = Timer().start()

    dat = read_gamess_dat(args.dat)
    print("[gamess] $DATA geometry atoms: %s" % len(dat["geom"] or []))
    print("[gamess] $DATA basis elements: %s" % sorted((dat["basis"] or {}).keys()))
    print(
        "[gamess] $VEC MO shape: %s"
        % str(None if dat["mo"] is None else dat["mo"].shape)
    )

    with Timer() as t_load:
        mol, mo_all = load_gamess_system(args.dat, basis=args.basis)
    if mo_all is None:
        raise ValueError("$VEC block not found in %s" % args.dat)
    configure_runtime(mol)

    norb = int(args.norb) if args.norb is not None else min(6, mo_all.shape[1])
    nalpha = int(args.nalpha) if args.nalpha is not None else int(mol.nelec[0])
    nbeta = int(args.nbeta) if args.nbeta is not None else int(mol.nelec[1])
    nelec = (nalpha, nbeta)
    if nalpha > norb or nbeta > norb:
        raise ValueError(
            "electron counts %s do not fit in norb=%d active orbitals; "
            "pass --norb/--nalpha/--nbeta" % (nelec, norb)
        )
    mo = mo_all[:, :norb]

    with Timer() as t_int:
        h1, h2, ecore = mo_space_integrals(mol, mo)
    if args.dets:
        det_strings = load_det_strings(args.dets, norb)
    else:
        det_strings = enumerate_det_strings(norb, nelec)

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

    hf_det = ab_to_det_string(
        (1 << nelec[0]) - 1, (1 << nelec[1]) - 1, norb
    )
    print("[gamess] norb=%d nelec=%s dets=%d" % (norb, nelec, len(det_strings)))
    print(
        "[gamess] E(HF det)   = %.12f"
        % determinant_energy(hf_det, h1, h2, ecore, norb, nelec)
    )
    print("[gamess] E_CI(dets)  = %.12f  (integrals %.3f s, CI %.3f s)"
          % (np.linalg.eigvalsh(H)[0], t_int.elapsed, t_ci.elapsed))
    print("[gamess] Enuc+core   = %.12f" % ecore)
    report_ci(res, title="GAMESS %s" % args.dat)
    print("[gamess] load time: %.3f s" % t_load.elapsed)
    print("Total wall time: %.3f s" % total.stop())


if __name__ == "__main__":
    main()
