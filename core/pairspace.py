"""Seniority-zero pair space: basis, pair-operator transitions and caches.

The seniority-zero (all electrons paired in closed-shell fashion) basis state
for a subset S of spatial orbitals is
``|S> = prod_{p in S} P_p^dagger |0>``, where
``P_p^dagger = a_{p,alpha}^dagger a_{p,beta}^dagger``.

Pair operators commute, so no fermionic signs occur in this space.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, Tuple

import numpy as np

# Module-level caches of transition tables.  They depend only on the pair
# space dimensions, not on the Hamiltonian, so they can be shared safely.
_ADD_CACHE: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
_SWAP_CACHE: Dict[Tuple[int, int, int, int], Tuple[np.ndarray, np.ndarray]] = {}


def clear_caches() -> None:
    """Clear all cached transition tables."""
    _ADD_CACHE.clear()
    _SWAP_CACHE.clear()


class PairSpace:
    """Basis of seniority-zero states with ``npair`` occupied spatial orbitals.

    Attributes:
        norb: number of spatial orbitals K.
        npair: number of electron pairs P.
        dim: dimension C(K, P).
        masks: integer bit masks (int64) of the basis states.
    """

    max_norb_direct = 62

    def __init__(self, norb: int, npair: int):
        norb = int(norb)
        npair = int(npair)
        if npair < 0 or npair > norb:
            raise ValueError("require 0 <= npair <= norb, got (%d, %d)" % (npair, norb))
        if norb > self.max_norb_direct:
            raise NotImplementedError(
                "bit-mask basis supports norb <= %d, got %d" % (self.max_norb_direct, norb)
            )
        self.norb = norb
        self.npair = npair
        self.dim = math.comb(norb, npair)
        masks = np.empty(self.dim, dtype=np.int64)
        for idx, comb in enumerate(itertools.combinations(range(norb), npair)):
            mask = 0
            for p in comb:
                mask |= 1 << p
            masks[idx] = mask
        self.masks = masks
        self._index_map = None
        self._occ = None

    @property
    def index_map(self):
        """Dict mapping bit mask -> basis index (built lazily)."""
        if self._index_map is None:
            self._index_map = {int(m): i for i, m in enumerate(self.masks)}
        return self._index_map

    @property
    def occ(self):
        """Occupation matrix of shape (dim, norb) with entries 0 or 1."""
        if self._occ is None:
            shifts = np.arange(self.norb, dtype=np.int64)
            self._occ = ((self.masks[:, None] >> shifts[None, :]) & 1).astype(np.int8)
        return self._occ

    def index_of(self, mask: int) -> int:
        """Return the basis index of a bit mask."""
        return self.index_map[int(mask)]

    def __repr__(self) -> str:
        return "PairSpace(norb=%d, npair=%d, dim=%d)" % (
            self.norb,
            self.npair,
            self.dim,
        )


def add_transitions(
    space_prev: PairSpace, space_cur: PairSpace, p: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Mapping for P_p^dagger acting from ``space_prev`` to ``space_cur``.

    Returns:
        (src, dst): basis indices with p empty in src; dst corresponds to
        src | {p}.  The matrix element ``<dst|P_p^dagger|src>`` is +1.
    """
    if space_cur.norb != space_prev.norb or space_cur.npair != space_prev.npair + 1:
        raise ValueError("space_cur must add exactly one pair to space_prev")
    p = int(p)
    key = (space_prev.norb, space_prev.npair, p)
    cached = _ADD_CACHE.get(key)
    if cached is not None:
        return cached
    bit = np.int64(1) << p
    sel = (space_prev.masks & bit) == 0
    src = np.nonzero(sel)[0].astype(np.int64)
    dst_masks = space_prev.masks[src] | bit
    index = space_cur.index_map
    dst = np.fromiter(
        (index[int(m)] for m in dst_masks), dtype=np.int64, count=src.size
    )
    _ADD_CACHE[key] = (src, dst)
    return src, dst


def swap_transitions(space: PairSpace, p: int, q: int) -> Tuple[np.ndarray, np.ndarray]:
    """Mapping for P_p^dagger P_q acting within one pair space (p != q).

    Transitions are those states with q occupied and p empty (src); dst is
    obtained by removing q and adding p.  The matrix element is +1.
    """
    p = int(p)
    q = int(q)
    if p == q:
        raise ValueError("swap_transitions requires p != q")
    if not (0 <= p < space.norb and 0 <= q < space.norb):
        raise ValueError("orbital index out of range")
    key = (space.norb, space.npair, p, q)
    cached = _SWAP_CACHE.get(key)
    if cached is not None:
        return cached
    bitp = np.int64(1) << p
    bitq = np.int64(1) << q
    sel = ((space.masks & bitq) != 0) & ((space.masks & bitp) == 0)
    src = np.nonzero(sel)[0].astype(np.int64)
    dst_masks = space.masks[src] ^ (bitp | bitq)
    index = space.index_map
    dst = np.fromiter(
        (index[int(m)] for m in dst_masks), dtype=np.int64, count=src.size
    )
    _SWAP_CACHE[key] = (src, dst)
    return src, dst
