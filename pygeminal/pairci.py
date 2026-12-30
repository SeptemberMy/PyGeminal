"""Exact seniority-zero CI (DOCI) via PySCF's Davidson eigensolver.

Only the matrix-vector action of the Hamiltonian (``PairHamiltonian.matvec``)
and its diagonal (``PairHamiltonian.diag``) are supplied here; the iterative
eigenvalue solver, subspace orthogonalization and diagonal preconditioner are
taken from ``pyscf.lib.linalg_helper``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .core.hamiltonian import PairHamiltonian
from .core.pairspace import PairSpace


def solve(
    problem: PairHamiltonian,
    space: Optional[PairSpace] = None,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_cycle: int = 200,
    max_space: int = 12,
    tol_residual: Optional[float] = None,
    verbose: int = 0,
) -> Tuple[float, np.ndarray, bool]:
    """Lowest eigenpair of the seniority-zero Hamiltonian.

    Args:
        problem: a :class:`PairHamiltonian`.
        space: optional :class:`PairSpace` (defaults to the problem's space).
        x0: optional initial guess vector.
        tol, max_cycle, max_space: Davidson convergence controls.
        tol_residual: residual threshold passed to PySCF's Davidson
            (default: PySCF's own ``sqrt(tol)``).
        verbose: logger verbosity passed to PySCF.

    Returns:
        (e_tot, vec, converged): eigenvalue including ``problem.ecore``,
        normalized eigenvector in the pair-space basis, and PySCF's Davidson
        convergence flag.
    """
    from pyscf.lib import linalg_helper

    if space is None:
        space = PairSpace(problem.norb, problem.npair)
    diag = problem.diag(space)
    if space.dim == 1:
        return float(diag[0] + problem.ecore), np.ones(1, dtype=np.float64), True

    if x0 is None:
        x0 = np.zeros(space.dim, dtype=np.float64)
        x0[int(np.argmin(diag))] = 1.0
    else:
        x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        if x0.shape != (space.dim,):
            raise ValueError(
                "x0 shape %s does not match pair-space dim %d" % (x0.shape, space.dim)
            )

    aop = lambda xs: [problem.matvec(space, x) for x in xs]
    precond = linalg_helper.make_diag_precond(diag)
    conv, e_roots, vecs = linalg_helper.davidson1(
        aop,
        x0,
        precond,
        tol=tol,
        max_cycle=int(max_cycle),
        max_space=int(max_space),
        nroots=1,
        verbose=verbose,
        tol_residual=tol_residual,
    )
    converged = bool(np.asarray(conv).reshape(-1)[0])
    e_val = float(np.asarray(e_roots).reshape(-1)[0])
    vec = np.asarray(vecs[0], dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0.0:
        raise FloatingPointError("Davidson returned a zero or non-finite vector")
    vec = vec / norm
    return e_val + problem.ecore, vec, converged


def kernel(h1e, eri, norb: int, nelec, ecore: float = 0.0, **kwargs):
    """DOCI-like entry point returning ``(e_tot, vec)`` in the pair-space basis.

    Integrals use the same chemists'-notation convention as
    :func:`PyGeminal.apig.kernel`.
    """
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError("pairci currently supports closed-shell singlets only")
        nelec = na + nb
    nelec = int(nelec)
    if nelec % 2 != 0:
        raise NotImplementedError("odd electron numbers are not supported")
    norb = int(norb)
    npair = nelec // 2
    if npair > norb:
        raise ValueError("npair > norb")
    problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=ecore)
    e_tot, vec, _ = solve(problem, **kwargs)
    return e_tot, vec
