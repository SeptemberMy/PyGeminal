"""Strongly orthogonal geminals (SSG / RSSG) with variational subspaces.

For closed-shell singlets, the spin-restricted SSG (RSSG) wavefunction has
the same product form as APSG::

    |Psi> = prod_gamma ( sum_{p in A_gamma} C[p, gamma] P_p^dagger ) |0>,

where {A_gamma} is a partition of the active orbitals into ``npair`` non-empty
disjoint subspaces.  The difference from APSG is that the Arai subspaces
A_gamma themselves (the assignment of orbitals to geminals and their
dimensions) are optimized variationally.  For fixed orbitals and a fixed
partition, the geminal coefficient equations are identical to APSG; the SSG
specific step is the discrete search over single-orbital moves p: A -> B
(keeping every geminal non-empty) that lower the energy.

References:
    V. A. Rassolov, J. Chem. Phys. 117, 5978 (2002), DOI: 10.1063/1.1503773.
    P. R. Surjan et al., J. Math. Chem. 50, 534 (2012), DOI: 10.1007/s10910-011-9849-9.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np

from .apsg import APSG, normalize_subspaces
from .core.hamiltonian import PairHamiltonian

Subspaces = Tuple[Tuple[int, ...], ...]


def normalize_ssg_subspaces(norb: int, npair: int, subspaces=None) -> Subspaces:
    """Validate an SSG subspace partition (non-empty disjoint blocks covering all orbitals)."""
    return normalize_subspaces(norb, npair, subspaces)


def partition_key(subspaces) -> Tuple[Tuple[int, ...], ...]:
    """Canonical key for a geminal partition, ignoring block order and intra-block order."""
    return tuple(sorted(tuple(sorted(int(p) for p in block)) for block in subspaces))


def iter_single_orbital_moves(subspaces) -> Iterator[Tuple[Subspaces, Tuple[int, int, int]]]:
    """Yield all allowed single-orbital moves between geminal subspaces.

    Yields:
        (new_subspaces, (source_block, target_block, orbital)).
        The source block must contain at least two orbitals so that it stays
        non-empty after the move.
    """
    blocks = [list(block) for block in subspaces]
    nblocks = len(blocks)
    for a, source in enumerate(blocks):
        if len(source) <= 1:
            continue
        for p in list(source):
            for b in range(nblocks):
                if b == a:
                    continue
                new_blocks = [list(block) for block in blocks]
                new_blocks[a].remove(p)
                new_blocks[b].append(p)
                yield tuple(tuple(block) for block in new_blocks), (a, b, int(p))


class SSG(APSG):
    """Spin-restricted strongly orthogonal geminals with variational subspaces.

    Inherits the geminal SCF solver, density/RDM construction, ``from_mf`` and
    ``make_vec`` from :class:`PyGeminal.APSG`.  The SSG-specific part is the
    greedy optimization of the subspace partition (single-orbital moves) at
    fixed orbitals.

    Args:
        problem: :class:`PairHamiltonian`.
        subspaces: optional initial partition of ``range(norb)`` into
            ``npair`` non-empty blocks.
        c0: optional initial geminal coefficient matrix.
        max_cycle, tol, damping: geminal SCF controls (forwarded to APSG).
        optimize_subspaces: if True (default), search over single-orbital
            moves that lower the energy; if False, SSG reduces to APSG with
            the given fixed partition.
        move_tol: energy threshold for accepting a subspace move.
        max_move_cycle: maximum number of accepted subspace moves.
        verbose: print convergence summary.
    """

    name = "SSG"

    def __init__(
        self,
        problem: PairHamiltonian,
        subspaces=None,
        c0=None,
        max_cycle: int = 200,
        tol: float = 1e-10,
        damping: float = 1.0,
        verbose: bool = True,
        optimize_subspaces: bool = True,
        move_tol: float = 1e-8,
        max_move_cycle: int = 100,
    ):
        subs = normalize_ssg_subspaces(problem.norb, problem.npair, subspaces)
        super().__init__(
            problem,
            subspaces=subs,
            c0=c0,
            max_cycle=max_cycle,
            tol=tol,
            damping=damping,
            verbose=verbose,
        )
        self.optimize_subspaces = bool(optimize_subspaces)
        self.move_tol = float(move_tol)
        self.max_move_cycle = int(max_move_cycle)
        self.n_move_cycle = 0
        self.move_history = []
        self.subspace_converged = False

    def _solve_fixed(self, subspaces, c0) -> APSG:
        """Solve the fixed-partition APSG problem (internal helper)."""
        subs = normalize_subspaces(self.problem.norb, self.problem.npair, subspaces)
        try:
            solver = APSG(
                self.problem,
                subspaces=subs,
                c0=c0,
                max_cycle=self.max_cycle,
                tol=self.tol,
                damping=self.damping,
                verbose=False,
            )
            solver.kernel()
        except ValueError:
            # A warm start may have zero weight on a block after a move;
            # fall back to the default block-wise initial guess.
            if c0 is None:
                raise
            solver = APSG(
                self.problem,
                subspaces=subs,
                c0=None,
                max_cycle=self.max_cycle,
                tol=self.tol,
                damping=self.damping,
                verbose=False,
            )
            solver.kernel()
        return solver

    def kernel(self):
        subs = normalize_ssg_subspaces(self.problem.norb, self.problem.npair, self.subspaces)
        current = self._solve_fixed(subs, self.c0)
        self.move_history = []
        self.n_move_cycle = 0
        self.subspace_converged = not self.optimize_subspaces

        if self.optimize_subspaces:
            visited = {partition_key(subs)}
            for cycle in range(1, self.max_move_cycle + 1):
                best = None
                for new_subs, move in iter_single_orbital_moves(subs):
                    key = partition_key(new_subs)
                    if key in visited:
                        continue
                    visited.add(key)
                    try:
                        cand = self._solve_fixed(new_subs, current.coeffs)
                    except ValueError:
                        cand = self._solve_fixed(new_subs, None)
                    if not cand.converged:
                        continue
                    if cand.e_tot < current.e_tot - self.move_tol:
                        if best is None or cand.e_tot < best[0].e_tot:
                            best = (cand, new_subs, move)
                if best is None:
                    self.subspace_converged = True
                    break
                cand, new_subs, move = best
                self.move_history.append(
                    {
                        "cycle": cycle,
                        "move": move,
                        "from_subspaces": subs,
                        "to_subspaces": new_subs,
                        "e_before": current.e_tot,
                        "e_after": cand.e_tot,
                    }
                )
                current = cand
                subs = new_subs
                self.n_move_cycle = cycle

        self.subspaces = subs
        self.coeffs = current.coeffs
        self.density = current.density
        self.e_tot = current.e_tot
        self.optimality = current.optimality
        self.n_cycle = current.n_cycle
        self.energy_history = list(current.energy_history)
        self.converged = current.converged
        self.vec = None
        if self.verbose:
            print(
                "[PyGeminal] %s converged=%s  e=%0.12f  |res|=%.2e  scf_cycles=%d  subspace_moves=%d"
                % (
                    self.name,
                    self.converged,
                    self.e_tot,
                    self.optimality,
                    self.n_cycle,
                    len(self.move_history),
                )
            )
        return self

    def analyze(self, verbose: bool = True) -> dict:
        info = super().analyze(verbose=verbose)
        info["block_sizes"] = tuple(len(block) for block in self.subspaces)
        info["n_move_cycle"] = self.n_move_cycle
        info["subspace_converged"] = self.subspace_converged
        info["move_history"] = list(self.move_history)
        if verbose:
            print("  block sizes: %s" % (info["block_sizes"],))
            if self.move_history:
                print(
                    "  subspace moves: %d (last move: orbital %d from block %d to block %d)"
                    % (
                        len(self.move_history),
                        self.move_history[-1]["move"][2],
                        self.move_history[-1]["move"][0],
                        self.move_history[-1]["move"][1],
                    )
                )
            else:
                print("  subspace moves: 0")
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
    """Low-level SSG entry point (same integral convention as apig/apsg kernel)."""
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError("PyGeminal RSSG supports closed-shell singlets only")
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
    solver = SSG(problem, subspaces=subspaces, **kwargs)
    solver.kernel()
    return solver
