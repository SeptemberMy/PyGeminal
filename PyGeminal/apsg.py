"""Antisymmetrized product of strongly orthogonal geminals (APSG).

The active orbitals are partitioned into ``npair`` disjoint non-empty
subspaces A_gamma.  Each geminal is expanded only inside its own subspace::

    |Psi> = prod_gamma ( sum_{p in A_gamma} C[p, gamma] P_p^dagger ) |0>

with the pair operators P_p^dagger = a_{p,alpha}^dagger a_{p,beta}^dagger.
The wavefunction is normalized by requiring every column of C to have unit
norm within its subspace.

For fixed subspaces, minimizing the seniority-zero energy with respect to C
leads to a geminal SCF problem: each geminal satisfies a 2-electron
eigenproblem in its subspace with the mean field of all other geminals::

    H_gamma[p, q] = (diag1[p] + v_gamma[p]) delta_pq
                    + (1 - delta_pq) K_pq,

    v_gamma[p] = sum_{q not in A_gamma} W_pq * n_q,
    n_q = C[q, gamma(q)]^2,
    W_pq = 4 J_pq - 2 K_pq.

All state vectors/densities use the same PairDensity convention as APIG, so
RDM1/RDM2 and the PySCF mcscf adapter are shared with the rest of the package.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .core.hamiltonian import PairHamiltonian
from .core.model import GeminalMethod
from .core.rdm import PairDensity, energy_from_pair_density

Subspaces = Tuple[Tuple[int, ...], ...]


def default_subspaces(norb: int, npair: int) -> Subspaces:
    """Default partition of active orbitals into ``npair`` geminal subspaces.

    Assumes the first ``npair`` active orbitals are the RHF-occupied orbitals
    (the usual convention for canonical RHF active spaces) so that the
    reference closed-shell determinant is contained in the APSG space.  The
    remaining (virtual) orbitals are distributed round-robin over the geminals.
    """
    norb = int(norb)
    npair = int(npair)
    if npair < 1 or npair > norb:
        raise ValueError("require 1 <= npair <= norb, got (%d, %d)" % (npair, norb))
    blocks = [[g] for g in range(npair)]
    for offset, p in enumerate(range(npair, norb)):
        blocks[offset % npair].append(p)
    return tuple(tuple(block) for block in blocks)


def normalize_subspaces(norb: int, npair: int, subspaces=None) -> Subspaces:
    """Validate/convert a geminal subspace partition.

    Args:
        norb, npair: number of spatial orbitals and electron pairs.
        subspaces: optional iterable of ``npair`` non-empty disjoint index
            groups whose union is ``range(norb)``.  If None, use
            :func:`default_subspaces`.
    """
    norb = int(norb)
    npair = int(npair)
    if subspaces is None:
        return default_subspaces(norb, npair)
    blocks = tuple(tuple(int(p) for p in block) for block in subspaces)
    if len(blocks) != npair:
        raise ValueError(
            "expected %d subspaces for %d electron pairs, got %d"
            % (npair, npair, len(blocks))
        )
    flat = []
    for block in blocks:
        if len(block) == 0:
            raise ValueError("geminal subspaces must be non-empty")
        flat.extend(block)
    if len(flat) != norb or sorted(flat) != list(range(norb)):
        raise ValueError(
            "geminal subspaces must be a disjoint partition of range(%d)" % norb
        )
    return blocks


def _coeff_mask(subspaces: Subspaces, norb: int, npair: int) -> np.ndarray:
    mask = np.zeros((norb, npair), dtype=bool)
    for g, block in enumerate(subspaces):
        mask[list(block), g] = True
    return mask


def density_from_coeffs(subspaces: Subspaces, coeffs) -> PairDensity:
    """Compact seniority-zero density of an APSG coefficient matrix.

    The coefficient matrix is block-sparse with respect to ``subspaces``.
    Columns are normalized in their subspace before forming the density.
    """
    coeffs_arr = np.asarray(coeffs)
    if np.iscomplexobj(coeffs_arr):
        raise NotImplementedError("APSG currently supports real orbitals only")
    C = np.asarray(coeffs_arr, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError("coeffs must be a 2D matrix (norb, npair)")
    norb, npair = C.shape
    subspaces = normalize_subspaces(norb, npair, subspaces)
    mask = _coeff_mask(subspaces, norb, npair)
    if np.any(np.abs(C[~mask]) > 1e-12):
        raise ValueError("coeffs has nonzero entries outside the given subspaces")
    C = np.where(mask, C, 0.0)
    norms = np.linalg.norm(C, axis=0)
    if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("each geminal coefficient column must have nonzero norm")
    C = C / norms

    n = np.sum(C * C, axis=1)
    M = C @ C.T
    same_block = np.zeros((norb, norb), dtype=bool)
    for block in subspaces:
        idx = list(block)
        same_block[np.ix_(idx, idx)] = True
    nn = np.outer(n, n)
    nn[same_block] = 0.0
    np.fill_diagonal(nn, n)
    return PairDensity(n=n, nn=nn, M=M)


class APSG(GeminalMethod):
    """Variational APSG (seniority-zero, real orbitals, closed-shell singlets).

    Args:
        problem: :class:`PairHamiltonian`.
        subspaces: optional partition of ``range(norb)`` into ``npair``
            non-empty groups.  Defaults to :func:`default_subspaces`.
        c0: optional initial coefficient matrix, shape (norb, npair);
            entries outside the subspaces are projected out and columns are
            normalized.
        max_cycle, tol: geminal SCF iteration controls.
        damping: optional mixing factor in (0, 1]; 1.0 means plain update.
        verbose: print convergence summary.
    """

    name = "APSG"

    def __init__(
        self,
        problem: PairHamiltonian,
        subspaces=None,
        c0=None,
        max_cycle: int = 200,
        tol: float = 1e-10,
        damping: float = 1.0,
        verbose: bool = True,
    ):
        if not isinstance(problem, PairHamiltonian):
            raise TypeError("problem must be a PairHamiltonian")
        if problem.npair < 1:
            raise ValueError("APSG requires npair >= 1")
        if not (0.0 < float(damping) <= 1.0):
            raise ValueError("damping must be in (0, 1]")

        # Do not call GeminalMethod.__init__: it would build the full
        # seniority-zero pair space (dimension C(norb, npair)), while APSG is
        # designed to work with the much smaller geminal coefficient matrix.
        self.problem = problem
        self.converged = False
        self.e_tot = None
        self.vec = None
        self.density = None
        self.subspaces = normalize_subspaces(problem.norb, problem.npair, subspaces)
        self.c0 = c0
        self.max_cycle = int(max_cycle)
        self.tol = float(tol)
        self.damping = float(damping)
        self.verbose = bool(verbose)

        self.coeffs: Optional[np.ndarray] = None
        self.optimality: Optional[float] = None
        self.n_cycle: int = 0
        self.energy_history = []

    @classmethod
    def from_mf(
        cls,
        mf,
        ncas: int,
        nelecas: int,
        ncore=None,
        mo_coeff=None,
        subspaces=None,
        **kwargs,
    ):
        """Build an APSG solver from a PySCF mean-field object and active space."""
        from .integrals import active_space_integrals

        problem, meta = active_space_integrals(
            mf, ncas=ncas, nelecas=nelecas, ncore=ncore, mo_coeff=mo_coeff
        )
        obj = cls(problem, subspaces=subspaces, **kwargs)
        obj.mf = mf
        obj.mol = mf.mol
        obj.meta = meta
        return obj

    # ------------------------------------------------------------------
    # APSG helpers
    # ------------------------------------------------------------------
    def _initial_coeffs(self) -> np.ndarray:
        norb, npair = self.problem.norb, self.problem.npair
        mask = _coeff_mask(self.subspaces, norb, npair)
        if self.c0 is None:
            C = np.zeros((norb, npair), dtype=np.float64)
            for g, block in enumerate(self.subspaces):
                C[list(block), g] = 1.0
        else:
            C = np.asarray(self.c0, dtype=np.float64)
            if C.shape != (norb, npair):
                raise ValueError(
                    "c0 must have shape (norb, npair) = (%d, %d), got %s"
                    % (norb, npair, C.shape)
                )
            C = np.where(mask, C, 0.0)
        for g, block in enumerate(self.subspaces):
            idx = list(block)
            seg = C[idx, g]
            norm = float(np.linalg.norm(seg))
            if norm == 0.0 or not np.isfinite(norm):
                raise ValueError(
                    "initial geminal %d has zero contribution in its subspace" % g
                )
            C[idx, g] = seg / norm
        return C

    def _block_hamiltonian(self, g: int, n: np.ndarray) -> np.ndarray:
        """Effective 2-electron matrix for geminal g at occupations n."""
        idx = list(self.subspaces[g])
        W = self.problem._W_off
        v = W[idx, :] @ n - W[np.ix_(idx, idx)] @ n[idx]
        H = self.problem.K[np.ix_(idx, idx)].copy()
        np.fill_diagonal(H, 0.0)
        H[np.diag_indices_from(H)] = self.problem._diag1[idx] + v
        return H

    def _residual(self, C: np.ndarray) -> float:
        n = np.sum(C * C, axis=1)
        res = 0.0
        for g, block in enumerate(self.subspaces):
            idx = list(block)
            H = self._block_hamiltonian(g, n)
            c = C[idx, g]
            e_g = float(c @ H @ c)
            res = max(res, float(np.linalg.norm(H @ c - e_g * c)))
        return res

    def _energy_from_coeffs(self, C: np.ndarray) -> Tuple[float, PairDensity]:
        dens = density_from_coeffs(self.subspaces, C)
        e = energy_from_pair_density(self.problem, dens) + self.problem.ecore
        return float(e), dens

    # ------------------------------------------------------------------
    # geminal SCF
    # ------------------------------------------------------------------
    def kernel(self):
        C = self._initial_coeffs()
        self.energy_history = []
        e_prev = None
        converged = False
        self.n_cycle = 0

        for cycle in range(1, self.max_cycle + 1):
            n = np.sum(C * C, axis=1)
            C_new = np.zeros_like(C)
            for g, block in enumerate(self.subspaces):
                idx = list(block)
                H = self._block_hamiltonian(g, n)
                _, evecs = np.linalg.eigh(H)
                new = evecs[:, 0]
                old = C[idx, g]
                if float(np.dot(new, old)) < 0.0:
                    new = -new
                if self.damping < 1.0:
                    new = self.damping * new + (1.0 - self.damping) * old
                    new = new / np.linalg.norm(new)
                C_new[idx, g] = new

            e_new, dens = self._energy_from_coeffs(C_new)
            delta = float(np.max(np.abs(C_new - C)))
            d_e = abs(e_new - e_prev) if e_prev is not None else np.inf
            self.energy_history.append(e_new)
            self.n_cycle = cycle
            C = C_new
            e_prev = e_new
            if delta < self.tol and d_e < self.tol:
                converged = True
                break

        self.coeffs = C
        self.density = density_from_coeffs(self.subspaces, C)
        self.e_tot = float(
            energy_from_pair_density(self.problem, self.density)
            + self.problem.ecore
        )
        self.optimality = self._residual(C)
        self.converged = converged
        self.vec = None
        if self.verbose:
            print(
                "[PyGeminal] %s converged=%s  e=%0.12f  |res|=%.2e  cycles=%d"
                % (self.name, self.converged, self.e_tot, self.optimality, self.n_cycle)
            )
        return self

    def make_vec(self) -> np.ndarray:
        """Expand the final APSG state in the full seniority-zero basis.

        Requires O(C(norb, npair)) memory; intended for small-system checks.
        """
        if self.coeffs is None:
            raise RuntimeError("call kernel() first")
        from .apig import apig_vector

        vec, _ = apig_vector(self.problem.norb, self.problem.npair, self.coeffs)
        return vec

    def analyze(self, verbose: bool = True) -> dict:
        if self.density is None:
            raise RuntimeError("call kernel() first")
        n = np.real(self.density.n)
        info = {
            "method": self.name,
            "e_tot": self.e_tot,
            "ecore": self.problem.ecore,
            "norb": self.problem.norb,
            "npair": self.problem.npair,
            "subspaces": [list(block) for block in self.subspaces],
            "geminal_coeffs": self.coeffs,
            "n_occupation": n,
            "natural_orbital_occupation": 2.0 * n,
            "optimality": self.optimality,
            "n_cycle": self.n_cycle,
            "converged": self.converged,
        }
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
            for g, block in enumerate(self.subspaces):
                idx = list(block)
                print(
                    "  geminal %d: orbitals %s  coeffs %s"
                    % (
                        g,
                        str(idx),
                        np.array2string(self.coeffs[idx, g], precision=6),
                    )
                )
            print(
                "  active orbital occupations (2 n_p): %s"
                % np.array2string(2.0 * n, precision=6)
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
    """Low-level APSG entry point (same integral convention as apig.kernel)."""
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError("PyGeminal APSG currently supports closed-shell singlets only")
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
    solver = APSG(problem, subspaces=subspaces, **kwargs)
    solver.kernel()
    return solver
