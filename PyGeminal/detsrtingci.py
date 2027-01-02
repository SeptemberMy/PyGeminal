"""Determinant-string CI tools (interleaved alpha/beta convention).

Conventions
-----------
* Determinant string: length ``2*norb``.  Character ``2*i`` is the alpha
  occupation of spatial orbital ``i`` and ``2*i+1`` the beta occupation
  (0-based ``i``).  This is the layout used by the GAMESS/Fortran side.
* FCI determinant address (PySCF ordering)::

      addr = str2addr(norb, n_alpha, A) * C(norb, n_beta)
           + str2addr(norb, n_beta,  B)

* Occupation string for hand-written CSFs: tokens like ``"1a 2b 3a 4b"``
  (1-based orbital, ``a`` = alpha, ``b`` = beta), given in the order in
  which the creation operators act.  A parity factor maps the determinant
  onto the canonical ordering (alpha ascending, then beta ascending) used by
  PySCF's FCI string basis.

PySCF is imported lazily inside the routines that need it, so importing this
module does not require PySCF.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

__all__ = [
    "det_string_to_ab",
    "ab_to_det_string",
    "det_address",
    "enumerate_det_strings",
    "load_det_strings",
    "determinant_energy",
    "build_fci_matrices",
    "det_strings_subspace",
    "spin_adapted_csfs",
    "ci_from_det_strings",
    "occ_string_to_det",
    "build_csf_vector",
    "ci_from_csf_defs",
    "solve_generalized_ci",
    "report_ci",
]


# =====================================================================
# 1.  Determinant string helpers
# =====================================================================

def det_string_to_ab(s, norb):
    """Interleaved determinant string -> ``(A, B)`` integer bitmasks.

    ``s[2*i]`` is the alpha occupation of orbital ``i`` and ``s[2*i+1]`` the
    beta occupation (0-based orbital index).
    """
    s = s.strip()
    A = B = 0
    for k, ch in enumerate(s[: 2 * norb]):
        if ch == "1":
            if k % 2 == 0:
                A |= 1 << (k // 2)
            else:
                B |= 1 << (k // 2)
    return A, B


def ab_to_det_string(A, B, norb):
    """Inverse of :func:`det_string_to_ab`."""
    out = []
    for i in range(norb):
        out.append("1" if (A >> i) & 1 else "0")
        out.append("1" if (B >> i) & 1 else "0")
    return "".join(out)


def det_address(A, B, norb, nelec):
    """Index of determinant ``(A, B)`` in the PySCF FCI ordering."""
    from pyscf.fci import cistring

    nelec = tuple(int(x) for x in nelec)
    nb = cistring.num_strings(norb, nelec[1])
    return cistring.str2addr(norb, nelec[0], A) * nb + cistring.str2addr(
        norb, nelec[1], B
    )


def enumerate_det_strings(norb, nelec):
    """Enumerate all determinant strings for ``(norb, (n_alpha, n_beta))``.

    Uses ``pyscf.fci.cistring.make_strings`` for the alpha/beta string lists;
    strings are ordered by alpha-string combinations, then beta-string
    combinations (not necessarily the PySCF FCI address order; use
    :func:`det_address` for that).
    """
    from pyscf.fci import cistring

    nelec = tuple(int(x) for x in nelec)
    norb = int(norb)
    strsa = cistring.make_strings(range(norb), nelec[0])
    strsb = cistring.make_strings(range(norb), nelec[1])
    return [ab_to_det_string(int(A), int(B), norb) for A in strsa for B in strsb]


def load_det_strings(path, norb):
    """Read determinant strings from a text file.

    One string per line; blank lines and ``#`` comments are ignored; an
    optional ``<index>:`` prefix (as printed by GAMESS/Fortran) is stripped.
    """
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.split("#")[0].strip()
            if not s:
                continue
            if ":" in s:
                s = s.split(":")[-1]
            s = "".join(ch for ch in s if ch in "01")
            if len(s) >= 2 * norb:
                out.append(s[: 2 * norb])
    return out


# =====================================================================
# 2.  Dense FCI-space matrices and single-determinant energy
# =====================================================================

def build_fci_matrices(h1eff, h2eff, ecore, norb, nelec):
    """Dense Hamiltonian and S^2 matrices over the full determinant space.

    Intended for small active spaces (the H2 dimer benchmark uses
    ``norb=6``, ``ndet=225``).

    Args:
        h1eff, h2eff, ecore: active-space integrals (chemists' notation ERIs,
            see :func:`PyGeminal.integrals.mo_space_integrals`).
        norb: number of active orbitals.
        nelec: ``(n_alpha, n_beta)``.

    Returns:
        ``(H, S2, na, nb)`` with dense ``(ndet, ndet)`` matrices and the
        numbers of alpha/beta strings.
    """
    from pyscf.fci import cistring, direct_spin1, spin_op

    nelec = tuple(int(x) for x in nelec)
    na = cistring.num_strings(norb, nelec[0])
    nb = cistring.num_strings(norb, nelec[1])
    ndet = na * nb

    h2abs = direct_spin1.absorb_h1e(h1eff, h2eff, norb, nelec, 0.5)

    H = np.zeros((ndet, ndet))
    for jc in range(ndet):
        c0 = np.zeros(ndet)
        c0[jc] = 1.0
        col = direct_spin1.contract_2e(h2abs, c0.reshape(na, nb), norb, nelec)
        H[:, jc] = np.asarray(col, dtype=float).ravel() + ecore * c0
    H = 0.5 * (H + H.T)

    S2 = np.zeros((ndet, ndet))
    for j in range(ndet):
        v = np.zeros(ndet)
        v[j] = 1.0
        c = spin_op.contract_ss(v.reshape(na, nb), norb, nelec)
        S2[:, j] = np.asarray(c, dtype=float).ravel()
    S2 = 0.5 * (S2 + S2.T)

    return H, S2, na, nb


def determinant_energy(det_string, h1eff, h2eff, ecore, norb, nelec):
    """Energy ``<det|H|det>`` of one determinant string.

    The matrix element is taken from PySCF's determinant diagonal builder
    ``pyscf.fci.direct_spin1.make_hdiag``; no custom contraction code is used.

    Args:
        det_string: determinant string (interleaved alpha/beta, length 2*norb).
        h1eff, h2eff, ecore: active-space integrals.
        norb: number of active orbitals.
        nelec: ``(n_alpha, n_beta)``.

    Returns:
        Diagonal energy in Hartree, including ``ecore``.
    """
    from pyscf.fci import direct_spin1

    nelec = tuple(int(x) for x in nelec)
    norb = int(norb)
    A, B = det_string_to_ab(det_string, norb)
    idx = det_address(A, B, norb, nelec)
    hdiag = direct_spin1.make_hdiag(h1eff, h2eff, norb, nelec)
    return float(hdiag[idx] + ecore)


def det_strings_subspace(H, S2, norb, nelec, det_strings):
    """Extract ``(Hsub, S2sub, idx)`` for a list of determinant strings."""
    idx = [
        det_address(*det_string_to_ab(s, norb), norb, nelec)
        for s in det_strings
    ]
    idx = np.asarray(idx, dtype=int)
    Hsub = H[np.ix_(idx, idx)]
    S2sub = S2[np.ix_(idx, idx)]
    return 0.5 * (Hsub + Hsub.T), 0.5 * (S2sub + S2sub.T), idx


# =====================================================================
# 3.  Spin-adapted CSFs built from configuration blocks
# =====================================================================

def spin_adapted_csfs(det_strings, S2sub, norb, tol=1e-8):
    """Orthonormal S = 0 CSFs obtained from blocks of ``S2sub``.

    ``S^2`` preserves the spatial occupancy pattern (it only flips the spin
    of singly occupied orbitals).  The determinant set therefore splits into
    blocks keyed by ``(A | B, A & B)`` -- spatial configuration and set of
    doubly occupied orbitals -- and ``S^2`` is block diagonal.  Inside each
    block every eigenvector with eigenvalue 0 is a singlet CSF.

    Returns:
        ``(V, labels)``: ``V`` is ``(ndet, ncsf)`` with orthonormal columns;
        ``labels[k]`` lists the 1-based indices of the determinants in the
        CSF support.
    """
    dets = [det_string_to_ab(s, norb) for s in det_strings]
    blocks = {}
    for k, (A, B) in enumerate(dets):
        blocks.setdefault((A | B, A & B), []).append(k)

    cols, labels = [], []
    for key in sorted(blocks, key=lambda k: min(blocks[k])):
        rows = blocks[key]
        if len(rows) == 1:
            if abs(S2sub[rows[0], rows[0]]) < tol:
                v = np.zeros(len(det_strings))
                v[rows[0]] = 1.0
                cols.append(v)
                labels.append("det %d" % (rows[0] + 1))
            continue

        blk = S2sub[np.ix_(rows, rows)]
        blk = 0.5 * (blk + blk.T)
        w, u = eigh(blk)
        for c in range(len(rows)):
            if abs(w[c]) > tol:
                continue
            v = np.zeros(len(det_strings))
            v[rows] = u[:, c]
            nz = np.flatnonzero(np.abs(v) > 1e-10)
            if v[nz[0]] < 0:
                v = -v
            cols.append(v / np.linalg.norm(v))
            labels.append("dets " + ",".join("%d" % (k + 1) for k in rows))

    if cols:
        V = np.array(cols, dtype=float).T
    else:
        V = np.zeros((len(det_strings), 0))
    return V, labels


# =====================================================================
# 4.  Generalised diagonalisation
# =====================================================================

def solve_generalized_ci(H, S=None, tol=1e-8):
    """Diagonalise ``H`` in an orthogonal or non-orthogonal basis.

    If ``S`` is None a plain symmetric diagonalisation is performed with
    ``scipy.linalg.eigh``; otherwise the generalised problem
    ``H c = E S c`` is delegated to ``pyscf.lib.linalg_helper.safe_eigh``
    (which discards overlap eigenvalues below ``tol``).

    Returns:
        ``(E, C)``: ascending eigenvalues and eigenvectors expressed in the
        input basis.
    """
    H = np.asarray(H, dtype=float)
    H = 0.5 * (H + H.T)

    if S is None:
        return eigh(H)

    from pyscf.lib import linalg_helper

    S = np.asarray(S, dtype=float)
    S = 0.5 * (S + S.T)
    E, C, _ = linalg_helper.safe_eigh(H, S, lindep=tol)
    return E, C


# =====================================================================
# 5.  CI drivers
# =====================================================================

def ci_from_det_strings(
    h1eff,
    h2eff,
    ecore,
    norb,
    nelec,
    det_strings,
    spin_adapted=True,
    tol=1e-8,
    mats=None,
):
    """CI in the subspace spanned by a list of determinant strings.

    Args:
        h1eff, h2eff, ecore: active-space integrals (see
            :func:`PyGeminal.integrals.mo_space_integrals`).  Ignored when
            ``mats`` is given.
        norb, nelec: active orbitals and ``(n_alpha, n_beta)``.
        det_strings: iterable of determinant strings (see module docstring).
        spin_adapted: if True, additionally build singlet CSFs and
            diagonalise in that basis.
        tol: threshold used when identifying zero eigenvalues of ``S^2``.
        mats: optional pre-computed ``(H, S2, na, nb)`` from
            :func:`build_fci_matrices` (avoids rebuilding for several det
            lists).

    Returns:
        dict with keys
          ``'H'``, ``'S2'`` : sub-matrices in the determinant basis;
          ``'idx'``         : full-space determinant indices;
          ``'diag'``        : diagonal of ``H`` (determinant energies);
          ``'E_det'``       : eigenvalues of ``H`` in the determinant subspace;
          ``'V'``, ``'labels'``, ``'H_csf'``, ``'E_csf'`` (if spin_adapted).
    """
    H, S2, na, nb = (
        mats
        if mats is not None
        else build_fci_matrices(h1eff, h2eff, ecore, norb, nelec)
    )
    Hsub, S2sub, idx = det_strings_subspace(H, S2, norb, nelec, det_strings)

    out = {
        "H": Hsub,
        "S2": S2sub,
        "idx": idx,
        "diag": np.diag(Hsub).copy(),
        "E_det": np.linalg.eigvalsh(Hsub),
    }

    if spin_adapted:
        V, labels = spin_adapted_csfs(det_strings, S2sub, norb, tol=tol)
        Hcsf = V.T @ Hsub @ V
        Hcsf = 0.5 * (Hcsf + Hcsf.T)
        out["V"] = V
        out["labels"] = labels
        out["H_csf"] = Hcsf
        out["E_csf"] = np.linalg.eigvalsh(Hcsf)
    return out


def occ_string_to_det(occ_str, norb):
    """Occupation string -> ``(A, B, phase)``.

    ``occ_str`` uses tokens like ``'1a 2b 3a 4b'`` (1-based orbital, ``a``
    alpha, ``b`` beta) written in the operator order.  ``phase`` is the
    permutation parity needed to reach the canonical ordering (alpha
    ascending, then beta ascending) used by PySCF's FCI basis.
    """
    items = []
    for tok in occ_str.split():
        t = tok.strip()
        orb = int(t[:-1]) - 1
        spin = 0 if t[-1].lower() == "a" else 1
        items.append((spin, orb))

    order = sorted(range(len(items)), key=lambda i: items[i])
    inv = 0
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            if order[a] > order[b]:
                inv += 1
    phase = -1.0 if inv % 2 else 1.0

    A = B = 0
    for spin, orb in items:
        if spin == 0:
            A |= 1 << orb
        else:
            B |= 1 << orb
    return A, B, phase


def build_csf_vector(terms, norb, nelec, na=None, nb=None):
    """Determinant-space vector of a CSF written as occupation terms.

    ``terms`` is an iterable of ``(coefficient, occ_string)`` pairs, e.g.::

        [(+1.0, '1a 1b 2a 3b'), (-1.0, '1a 1b 2b 3a')]

    Returns:
        ``(vector, norm)``.
    """
    from pyscf.fci import cistring

    nelec = tuple(int(x) for x in nelec)
    if na is None:
        na = cistring.num_strings(norb, nelec[0])
        nb = cistring.num_strings(norb, nelec[1])
    v = np.zeros(na * nb)
    for coef, occ in terms:
        A, B, ph = occ_string_to_det(occ, norb)
        v[det_address(A, B, norb, nelec)] += coef * ph
    return v, float(np.linalg.norm(v))


def ci_from_csf_defs(H, S2, norb, nelec, csf_defs, tol=1e-8):
    """CI with hand-written CSFs given as occupation-string term lists.

    Args:
        H, S2: full-space matrices from :func:`build_fci_matrices`.
        norb, nelec: active orbitals and ``(n_alpha, n_beta)``.
        csf_defs: sequence of CSF definitions; each is a sequence of
            ``(coefficient, occ_string)`` pairs (the CSF is used as written,
            including its overall normalisation).
        tol: threshold for discarding null overlap directions.

    Returns:
        dict with ``V`` (determinant-space coefficient matrix), ``S``
        (overlap of the CSF basis), ``H`` (CSF-basis Hamiltonian), ``norms``,
        ``S_eig`` (overlap eigenvalues), ``E`` (generalised eigenvalues,
        dropping the null directions) and ``s2`` (``<S^2>`` matrix).
    """
    from pyscf.fci import cistring

    nelec = tuple(int(x) for x in nelec)
    na = cistring.num_strings(norb, nelec[0])
    nb = cistring.num_strings(norb, nelec[1])
    ndet = na * nb

    cols = []
    for terms in csf_defs:
        v = np.zeros(ndet)
        for coef, occ in terms:
            A, B, ph = occ_string_to_det(occ, norb)
            v[det_address(A, B, norb, nelec)] += coef * ph
        cols.append(v)
    V = np.array(cols, dtype=float).T

    S = V.T @ V
    Hc = V.T @ H @ V
    S = 0.5 * (S + S.T)
    Hc = 0.5 * (Hc + Hc.T)
    E, _ = solve_generalized_ci(Hc, S, tol=tol)

    return {
        "V": V,
        "S": S,
        "H": Hc,
        "norms": np.sqrt(np.diag(S)),
        "S_eig": np.linalg.eigvalsh(S),
        "E": E,
        "s2": V.T @ S2 @ V,
    }


# =====================================================================
# 6.  Reporting
# =====================================================================

def report_ci(res, title="CI"):
    """Print a short summary of a :func:`ci_from_det_strings` result."""
    Hc = res["H_csf"]
    V = res["V"]
    print("\n" + "=" * 74)
    print(
        "[%s] determinant strings: %d   CSFs: %d"
        % (title, res["H"].shape[0], V.shape[1])
    )
    print("=" * 74)
    print("  max|<CSF|S^2|CSF>|   = %.3e" % np.abs(V.T @ res["S2"] @ V).max())
    print(
        "  ||V^T V - I||_max    = %.3e"
        % np.abs(V.T @ V - np.eye(V.shape[1])).max()
    )
    print("  lowest determinant   = %.12f" % res["diag"].min())
    print("\n  CSF diagonal energies:")
    for k in range(V.shape[1]):
        print("   %3d  %-26s  %16.10f" % (k + 1, res["labels"][k][:26], Hc[k, k]))
    print("\n  CSF-basis eigenvalues:")
    for k, e in enumerate(res["E_csf"]):
        print("   %3d  %16.10f" % (k + 1, e))
    print("\n  lowest = %.12f" % res["E_csf"][0])
