"""Generalized valence bond with perfect pairing (GVB-pp), seniority-zero.

GVB-pp is the special case of APSG in which every geminal subspace contains
one or two orbitals::

    |Psi> = prod_{gamma=1}^{P} ( sum_{p in A_gamma} C[p, gamma] P_p^dagger ) |0>,
    1 <= |A_gamma| <= 2,  A_gamma disjoint,  union_gamma A_gamma = range(K).

A two-orbital block is a correlated GVB electron pair; a one-orbital block is
a closed-shell (doubly occupied) pair.  The geminal SCF equations reduce to
independent 2x2 (or 1x1) effective eigenproblems and are solved by the APSG
engine; orbital optimization reuses the PySCF mcscf adapter.
"""

from __future__ import annotations

import numpy as np
from .apsg import APSG, normalize_subspaces
from .core.hamiltonian import PairHamiltonian


def normalize_gvb_subspaces(norb: int, npair: int, subspaces=None):
    """Validate a GVB-pp subspace partition (each block has size 1 or 2)."""
    norb = int(norb)
    npair = int(npair)
    if npair < 1:
        raise ValueError("GVB-pp requires npair >= 1")
    if norb > 2 * npair:
        raise ValueError(
            "GVB-pp requires each geminal to hold at most two orbitals: "
            "norb=%d > 2*npair=%d" % (norb, 2 * npair)
        )
    subs = normalize_subspaces(norb, npair, subspaces)
    for g, block in enumerate(subs):
        if len(block) > 2:
            raise ValueError(
                "GVB-pp geminal %d has %d orbitals; only 1 or 2 are allowed"
                % (g, len(block))
            )
    return subs


class GVBPP(APSG):
    """Perfect-pairing GVB (GVB-pp) in the seniority-zero space.

    All numerical machinery is inherited from :class:`PyGeminal.APSG`;
    this class restricts the geminal subspaces to sizes 1 or 2 and provides
    GVB-specific pair analysis.
    """

    name = "GVB-pp"

    def __init__(self, problem: PairHamiltonian, subspaces=None, **kwargs):
        if not isinstance(problem, PairHamiltonian):
            raise TypeError("problem must be a PairHamiltonian")
        subs = normalize_gvb_subspaces(problem.norb, problem.npair, subspaces)
        super().__init__(problem, subspaces=subs, **kwargs)

    def pair_analysis(self):
        """Return per-pair GVB information as a list of dictionaries."""
        if self.coeffs is None:
            raise RuntimeError("call kernel() first")
        pairs = []
        for g, block in enumerate(self.subspaces):
            idx = list(block)
            coeffs = np.array(self.coeffs[idx, g], dtype=np.float64)
            occ = 2.0 * coeffs * coeffs
            pairs.append(
                {
                    "pair": g,
                    "type": "closed_shell" if len(idx) == 1 else "correlated_pair",
                    "orbitals": idx,
                    "coeffs": coeffs,
                    "natural_occupations": occ,
                }
            )
        return pairs

    def analyze(self, verbose: bool = True) -> dict:
        info = APSG.analyze(self, verbose=False)
        pairs = self.pair_analysis()
        info["pairs"] = pairs
        if verbose:
            print("[PyGeminal] %s" % self.name)
            print(
                "  norb=%d  npair=%d  e_tot=%.12f  (ecore=%.12f)"
                % (self.problem.norb, self.problem.npair, self.e_tot, self.problem.ecore)
            )
            print(
                "  converged = %s  cycles=%d  |res|=%.3e"
                % (self.converged, self.n_cycle, self.optimality)
            )
            for p in pairs:
                print(
                    "  pair %d (%s): orbitals %s  coeffs %s  occupations %s"
                    % (
                        p["pair"],
                        p["type"],
                        str(p["orbitals"]),
                        np.array2string(p["coeffs"], precision=6),
                        np.array2string(p["natural_occupations"], precision=6),
                    )
                )
        return info


def kernel(
    h1e,
    eri,
    norb: int,
    nelec,
    subspaces=None,
    ecore: float = 0.0,
    **kwargs,
):
    """Low-level GVB-pp entry point (same integral convention as apig.kernel)."""
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError("PyGeminal GVB-pp supports closed-shell singlets only")
        nelec = na + nb
    nelec = int(nelec)
    if nelec % 2 != 0:
        raise NotImplementedError("odd electron numbers are not supported")
    norb = int(norb)
    npair = nelec // 2
    if npair > norb:
        raise ValueError("npair > norb")
    if np.asarray(h1e).shape != (norb, norb):
        raise ValueError("h1e must have shape (norb, norb)")
    problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=ecore)
    solver = GVBPP(problem, subspaces=subspaces, **kwargs)
    solver.kernel()
    return solver
