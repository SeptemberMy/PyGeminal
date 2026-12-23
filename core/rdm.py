"""Compact seniority-zero density matrices.

The expectation values of all seniority-zero operators are determined by

    n_p      = <n_p>
    nn_pq    = <n_p n_q>
    M_pq     = <P_p^dagger P_q>   (M_pp = n_p).

From these the spin-summed one-particle RDM is diagonal, gamma_pq = 2 n_p
delta_pq.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hamiltonian import PairHamiltonian
from .pairspace import PairSpace, swap_transitions


@dataclass
class PairDensity:
    """Compact seniority-zero densities (all matrices are K x K)."""

    n: np.ndarray
    nn: np.ndarray
    M: np.ndarray


def pair_density(space: PairSpace, vec: np.ndarray) -> PairDensity:
    """Compute (n, nn, M) from a (not necessarily normalized) state vector."""
    vec = np.asarray(vec)
    if vec.shape != (space.dim,):
        raise ValueError("vector shape does not match pair space")
    prob = np.abs(vec) ** 2
    occ = space.occ.astype(np.float64, copy=False)
    n = occ.T @ prob
    nn = (occ * prob[:, None]).T @ occ
    dtype = np.result_type(vec.dtype, np.float64)
    M = np.zeros((space.norb, space.norb), dtype=dtype)
    for p in range(space.norb):
        M[p, p] = n[p]
    for p in range(space.norb):
        for q in range(space.norb):
            if p == q:
                continue
            src, dst = swap_transitions(space, p, q)  # q occupied -> p occupied
            if src.size:
                M[p, q] = np.vdot(vec[dst], vec[src])
    return PairDensity(n=n, nn=nn, M=M)


def rdm1_from_pair_density(dens: PairDensity) -> np.ndarray:
    """Spin-summed one-particle RDM (diagonal in the present orbital basis)."""
    return np.diag(2.0 * np.real(dens.n))


def rdm2_from_pair_density(dens: PairDensity) -> np.ndarray:
    """Spin-traced two-particle RDM in the PySCF mcscf convention.

    Returns dm2[p,q,r,s] = <p_a^+ r_a^+ s_a q_a> + spin-mixed terms, i.e. the
    convention of pyscf.fci.direct_spin1.make_rdm12(..., reorder=True), for
    which

        E2 = 0.5 * sum_{pqrs} (pq|rs) dm2[p,q,r,s].

    Derived from the compact seniority-zero densities (n, nn, M).  Only the
    following blocks are nonzero:

        dm2[p,p,p,p] = 2 n_p
        dm2[p,p,q,q] = 4 <n_p n_q>        (p != q)
        dm2[p,q,q,p] = -2 <n_p n_q>       (p != q)
        dm2[p,q,p,q] = 2 <P_p^+ P_q>      (p != q)
    """
    n = np.real(dens.n)
    nn = np.real(dens.nn)
    M = np.real(dens.M)
    norb = n.size
    dm2 = np.zeros((norb, norb, norb, norb), dtype=np.float64)
    idx = np.arange(norb)
    dm2[idx, idx, idx, idx] = 2.0 * n
    for p in range(norb):
        for q in range(norb):
            if p == q:
                continue
            dm2[p, p, q, q] = 4.0 * nn[p, q]
            dm2[p, q, q, p] = -2.0 * nn[p, q]
            dm2[p, q, p, q] = 2.0 * M[p, q]
    return dm2


def rdm12_from_pair_density(dens: PairDensity):
    """Return (dm1, dm2), both in the PySCF mcscf RDM convention."""
    return rdm1_from_pair_density(dens), rdm2_from_pair_density(dens)


def energy_from_pair_density(problem: PairHamiltonian, dens: PairDensity) -> float:
    """Expectation value of H (without ecore) from compact densities."""
    n = np.real(dens.n)
    nn = np.real(dens.nn)
    M = np.real(dens.M)
    e = float(np.dot(problem._diag1, n))
    e += 0.5 * float(np.sum(problem._W_off * nn))
    e_off = 0.0
    for p in range(problem.norb):
        for q in range(problem.norb):
            if p != q:
                e_off += problem.K[p, q] * M[p, q]
    return e + e_off
