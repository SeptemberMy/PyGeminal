"""PySCF interface: active-space integrals and stable RHF helper."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .core.hamiltonian import PairHamiltonian


def stable_rhf(mol, conv_tol: float = 1e-10, max_cycle: int = 200, max_stab_cycle: int = 5):
    """Run RHF and re-optimize if internal SCF stability analysis finds instability.

    PySCF's ``scf.RHF(mol).run()`` can converge to different SCF stationary
    points for strongly correlated / symmetry-degenerate systems (e.g. square
    H4/STO-3G).  This helper checks the internal stability of the converged
    solution with ``mf.stability(return_status=True)`` and, when unstable,
    restarts RHF from the stability-analysis orbitals.  It is intended for
    reproducible test/example setups; the returned object is a normal
    ``scf.RHF`` instance.
    """
    from pyscf import scf

    def _new_mf():
        obj = scf.RHF(mol)
        obj.conv_tol = float(conv_tol)
        obj.max_cycle = int(max_cycle)
        return obj

    mf = _new_mf().run()
    for _ in range(int(max_stab_cycle)):
        mo_i, mo_e, stable_i, stable_e = mf.stability(return_status=True)
        if stable_i:
            break
        dm0 = mf.make_rdm1(mo_i, mf.mo_occ)
        mf = _new_mf()
        mf.kernel(dm0=dm0)
    return mf


def mo_space_integrals(mol, mo, ncore: int = 0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Transform AO integrals into an arbitrary MO basis and fold a closed-shell core.

    Unlike :func:`active_space_integrals` (which starts from a PySCF mean-field
    object), this accepts any MO coefficient matrix, e.g. orbitals read from a
    GAMESS ``$VEC`` block via
    :func:`pygeminal.read_gamess_data.load_gamess_system`.  It delegates the
    transformation and core folding to PySCF's
    ``mcscf.casci.CASCI.get_h1eff`` / ``get_h2eff`` (the same route used by
    :func:`active_space_integrals`).

    Args:
        mol: PySCF Mole object.
        mo: MO coefficients of shape ``(nao, ncore + norb)``, ordered as
            ``[core | active]``.
        ncore: number of doubly occupied core orbitals folded into ``h1eff``
            and ``ecore`` (default 0: everything active).

    Returns:
        ``(h1eff, h2eff, ecore)``: effective one-electron integrals
        ``(norb, norb)``, active-space ERIs ``(norb, norb, norb, norb)`` in
        chemists' notation ``(pq|rs)``, and the scalar core + nuclear
        repulsion energy.
    """
    from pyscf import ao2mo
    from pyscf.mcscf import casci as pyscf_casci

    mo = np.asarray(mo, dtype=np.float64)
    ncore = int(ncore)
    norb = mo.shape[1] - ncore
    if ncore < 0 or norb <= 0:
        raise ValueError("invalid ncore=%d for %d MOs" % (ncore, mo.shape[1]))
    nelecas = int(mol.nelectron) - 2 * ncore
    if nelecas < 0 or nelecas > 2 * norb:
        raise ValueError(
            "cannot place %d electrons in %d active orbitals (ncore=%d)"
            % (nelecas, norb, ncore)
        )

    mc = pyscf_casci.CASCI(mol, norb, nelecas, ncore=ncore)
    mc.verbose = 0
    h1eff, ecore = mc.get_h1eff(mo)
    eri = mc.get_h2eff(mo)
    eri = np.asarray(ao2mo.restore(1, eri, norb), dtype=np.float64)
    return np.asarray(h1eff, dtype=np.float64), eri, float(ecore)


def active_space_integrals(
    mf,
    ncas: int,
    nelecas: int,
    ncore=None,
    mo_coeff=None,
) -> Tuple[PairHamiltonian, dict]:
    """Build a PairHamiltonian in a CAS active space from a PySCF RHF object.

    Reuses ``pyscf.mcscf.casci.CASCI.get_h1eff`` / ``get_h2eff`` for the core
    energy, effective one-electron Hamiltonian and active-space two-electron
    integrals (including PySCF's ``mf._eri`` / ``max_memory`` handling).

    Args:
        mf: a converged RHF object (or any mean-field object with mo_coeff).
        ncas: number of active spatial orbitals.
        nelecas: number of active electrons (must be even).
        ncore: number of doubly occupied core orbitals; default
            (mol.nelectron - nelecas) // 2.
        mo_coeff: optional MO coefficients (nao, nmo); default mf.mo_coeff.

    Returns:
        (problem, meta): PairHamiltonian and a dictionary with ncore, ncas,
        nelecas, npair and the MO coefficients used.
    """
    if nelecas % 2 != 0:
        raise NotImplementedError("pygeminal currently requires an even active electron count")
    if int(ncas) <= 0:
        raise ValueError("ncas must be positive")
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if isinstance(mo_coeff, (tuple, list)):
        raise NotImplementedError("only spin-restricted (RHF) orbitals are supported")
    mo_coeff = np.asarray(mo_coeff, dtype=np.float64)
    nmo = mo_coeff.shape[1]
    ncas = int(ncas)
    nelecas = int(nelecas)
    if ncore is None:
        ncore = (mf.mol.nelectron - nelecas) // 2
    ncore = int(ncore)
    if ncore < 0 or ncore + ncas > nmo:
        raise ValueError(
            "inconsistent core/active space: ncore=%d ncas=%d nmo=%d" % (ncore, ncas, nmo)
        )
    npair = nelecas // 2
    if npair > ncas:
        raise ValueError("number of electron pairs exceeds number of active orbitals")

    from pyscf import ao2mo
    from pyscf.mcscf import casci as pyscf_casci

    mc = pyscf_casci.CASCI(mf, ncas, nelecas, ncore=ncore)
    mc.verbose = 0
    h1eff, ecore = mc.get_h1eff(mo_coeff)
    eri = mc.get_h2eff(mo_coeff)
    eri = np.asarray(ao2mo.restore(1, eri, ncas), dtype=np.float64)
    problem = PairHamiltonian.from_eri(
        np.asarray(h1eff, dtype=np.float64), eri, npair=npair, ecore=float(ecore)
    )
    meta = {
        "ncore": ncore,
        "ncas": ncas,
        "nelecas": nelecas,
        "npair": npair,
        "mo_coeff": mo_coeff,
    }
    return problem, meta
