"""Seniority-zero pair Hamiltonian.

For real spatial orbitals the seniority-zero Hamiltonian reads

    H = sum_p (2 h_pp + J_pp) n_p
        + sum_{p<q} (4 J_pq - 2 K_pq) n_p n_q
        + sum_{p != q} K_pq P_p^dagger P_q,

with n_p = P_p^dagger P_p and

    J_pq = (pp|qq),        K_pq = (pq|qp) = (pq|pq)   (real orbitals).

Only h_pp, J and K are required; the full four-index integral tensor is never
touched by the solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .pairspace import PairSpace, swap_transitions


@dataclass
class PairHamiltonian:
    """Hamiltonian parameters in the seniority-zero space.

    Attributes:
        norb: number of active spatial orbitals K.
        npair: number of electron pairs P (= nelec / 2).
        hdiag: diagonal one-electron integrals h_pp of shape (K,).
        J: Coulomb integrals J_pq = (pp|qq) of shape (K, K).
        K: exchange / pair-hopping integrals K_pq = (pq|qp) of shape (K, K).
        ecore: core (nuclear repulsion + frozen-core) energy.
        h1e: optional full one-electron matrix (K, K).
    """

    norb: int
    npair: int
    hdiag: np.ndarray
    J: np.ndarray
    K: np.ndarray
    ecore: float = 0.0
    h1e: Optional[np.ndarray] = None

    def __post_init__(self):
        self.norb = int(self.norb)
        self.npair = int(self.npair)
        if not (0 <= self.npair <= self.norb):
            raise ValueError("require 0 <= npair <= norb")
        self.hdiag = np.asarray(self.hdiag, dtype=np.float64).reshape(-1)
        if self.hdiag.size != self.norb:
            raise ValueError("hdiag must have length norb")
        J = np.asarray(self.J, dtype=np.float64)
        K = np.asarray(self.K, dtype=np.float64)
        if J.shape != (self.norb, self.norb) or K.shape != (self.norb, self.norb):
            raise ValueError("J and K must have shape (norb, norb)")
        self.J = 0.5 * (J + J.T)
        self.K = 0.5 * (K + K.T)
        self.ecore = float(self.ecore)
        if self.h1e is not None:
            self.h1e = np.asarray(self.h1e, dtype=np.float64)
            if self.h1e.shape != (self.norb, self.norb):
                raise ValueError("h1e must have shape (norb, norb)")

        # Precompute diagonal pieces.
        self._diag1 = 2.0 * self.hdiag + np.diag(self.J).copy()
        W = 4.0 * self.J - 2.0 * self.K
        np.fill_diagonal(W, 0.0)
        self._W_off = W

    @classmethod
    def from_eri(cls, h1e, eri, npair: int, ecore: float = 0.0, check: bool = True):
        """Build a PairHamiltonian from one- and two-electron integrals.

        Args:
            h1e: one-electron integrals in the active MO basis, shape (K, K).
            eri: two-electron integrals in chemists' notation (pq|rs) with shape
                (K, K, K, K), or a compact 4-index/8-index array restorable with
                pyscf.ao2mo.restore.  The convention is eri[p,q,r,s] = (pq|rs).
            npair: number of electron pairs P.
            ecore: core energy.
            check: verify that (pq|pq) equals (pq|qp) (real-orbital symmetry).
        """
        h1e = np.asarray(h1e, dtype=np.float64)
        if h1e.ndim != 2 or h1e.shape[0] != h1e.shape[1]:
            raise ValueError("h1e must be a square matrix")
        norb = h1e.shape[0]
        eri = np.asarray(eri)
        if eri.ndim != 4:
            if eri.size == norb ** 4:
                eri = eri.reshape(norb, norb, norb, norb)
            else:
                try:
                    from pyscf.ao2mo import restore
                except Exception as exc:  # pragma: no cover - optional dependency
                    raise ValueError(
                        "eri must be a 4-index array (pq|rs) when pyscf is unavailable"
                    ) from exc
                eri = restore(1, eri, norb)
        eri = np.asarray(eri, dtype=np.float64).reshape(norb, norb, norb, norb)
        J = np.einsum("ppqq->pq", eri)
        K = np.einsum("pqqp->pq", eri)
        if check:
            Kpair = np.einsum("pqpq->pq", eri)
            scale = max(1.0, float(np.max(np.abs(K))))
            if float(np.max(np.abs(Kpair - K))) > 1e-8 * scale:
                raise ValueError(
                    "eri does not satisfy real-orbital symmetry (pq|pq) = (pq|qp); "
                    "complex or non-standard integral order is not supported yet"
                )
        return cls(
            norb=norb,
            npair=npair,
            hdiag=np.diag(h1e).copy(),
            J=J,
            K=K,
            ecore=ecore,
            h1e=h1e.copy(),
        )

    def diag(self, space: PairSpace) -> np.ndarray:
        """Diagonal elements of H in the given pair space, shape (dim,)."""
        if space.norb != self.norb or space.npair != self.npair:
            raise ValueError("space dimension does not match the Hamiltonian")
        occ = space.occ.astype(np.float64, copy=False)
        e = occ @ self._diag1
        e += 0.5 * np.sum((occ @ self._W_off) * occ, axis=1)
        return e

    def matvec(self, space: PairSpace, vec: np.ndarray) -> np.ndarray:
        """Apply H (without ecore) to a vector in the seniority-zero space."""
        vec = np.asarray(vec)
        if vec.shape != (space.dim,):
            raise ValueError("vector shape %s does not match space dim %d" % (vec.shape, space.dim))
        out = self.diag(space) * vec
        for p in range(self.norb):
            for q in range(p + 1, self.norb):
                w = self.K[p, q]
                if w == 0.0:
                    continue
                src, dst = swap_transitions(space, p, q)  # add p, remove q
                if src.size:
                    out[dst] += w * vec[src]
                src, dst = swap_transitions(space, q, p)  # add q, remove p
                if src.size:
                    out[dst] += w * vec[src]
        return out

    def dense(self, space: PairSpace) -> np.ndarray:
        """Dense matrix of H (without ecore) in the given pair space (small dim only)."""
        dim = space.dim
        H = np.empty((dim, dim), dtype=np.float64)
        for j in range(dim):
            e = np.zeros(dim)
            e[j] = 1.0
            H[:, j] = self.matvec(space, e)
        return H
