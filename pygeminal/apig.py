"""Antisymmetrized product of interacting geminals (APIG), seniority-zero.

Wavefunction (P = nelec / 2)::

    |Psi(C)> = prod_{gamma=1}^{P} ( sum_{p=1}^{K} C[p, gamma] P_p^dagger ) |0>

with ``P_p^dagger = a_{p,alpha}^dagger a_{p,beta}^dagger``.  The coefficient
of ``|S>`` is the permanent of the P x P submatrix ``C[S, :]``.

Parameter redundancy: an independent rescaling of each column gamma leaves the
normalized state invariant.  We therefore pin every column norm to one with a
soft penalty during optimization.  Unlike APSG-type products, general GL(P)
mixing of columns does NOT leave the product invariant, because the pair
creation operators commute and (Gamma^dagger)^2 != 0.

Energy gradients are computed by reverse-mode differentiation of the
sequential application of geminal creation operators.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .core.hamiltonian import PairHamiltonian
from .core.model import GeminalMethod
from .core.optimize import lbfgs_minimize
from .core.pairspace import PairSpace, add_transitions


def _expand_geminals(C: np.ndarray, spaces):
    """Apply the P geminal-creation factors sequentially.

    Returns the final vector and the intermediate vectors vs[0..P], where
    vs[m] lives in spaces[m] (m pairs).  Shared by ``apig_vector`` and
    ``APIG`` (forward pass and reverse-mode gradient).
    """
    norb = spaces[0].norb
    npair = len(spaces) - 1
    vs = [None] * (npair + 1)
    v = np.ones(1, dtype=np.float64)
    vs[0] = v
    for m in range(1, npair + 1):
        col = C[:, m - 1]
        v_new = np.zeros(spaces[m].dim, dtype=np.float64)
        for p in range(norb):
            c = col[p]
            if c == 0.0:
                continue
            src, dst = add_transitions(spaces[m - 1], spaces[m], p)
            v_new[dst] += c * v[src]
        vs[m] = v_new
        v = v_new
    return v, vs


def apig_vector(norb: int, npair: int, C: np.ndarray) -> Tuple[np.ndarray, List[PairSpace]]:
    """Expand an APIG state in the seniority-zero determinant basis.

    Args:
        norb: number of spatial orbitals K.
        npair: number of pairs P.
        C: geminal coefficient matrix, shape (K, P).

    Returns:
        (vec, spaces): state vector in the P-pair space and the list of pair
        spaces [0, 1, ..., P].
    """
    C = np.asarray(C, dtype=np.float64)
    if C.shape != (norb, npair):
        raise ValueError("C must have shape (norb, npair)")
    spaces = [PairSpace(norb, m) for m in range(npair + 1)]
    v, _ = _expand_geminals(C, spaces)
    return v, spaces


class APIG(GeminalMethod):
    """Variational APIG solver in the seniority-zero space (real orbitals).

    The cost scales as O(C(K, P)); this implementation targets small active
    spaces where exact APIG is affordable and serves as a benchmark for APSG,
    SSG and GVB-pp.
    """

    name = "APIG"

    def __init__(
        self,
        problem: PairHamiltonian,
        c0=None,
        nstarts: int = 1,
        seed: int = 0,
        maxiter: int = 500,
        gtol: float = 1e-8,
        ftol: float = 1e-14,
        penalty: float = 10.0,
        verbose: bool = True,
    ):
        super().__init__(problem)
        if problem.npair < 1:
            raise ValueError("APIG requires npair >= 1")
        self.c0 = c0
        self.nstarts = max(1, int(nstarts))
        self.seed = int(seed)
        self.maxiter = int(maxiter)
        self.gtol = float(gtol)
        self.ftol = float(ftol)
        self.penalty = float(penalty)
        self.verbose = bool(verbose)

        self.coeffs: Optional[np.ndarray] = None
        self.optimality: Optional[float] = None
        self.opt_result = None
        self.start_results: List[dict] = []

    @classmethod
    def from_mf(cls, mf, ncas: int, nelecas: int, ncore=None, mo_coeff=None, **kwargs):
        """Build an APIG solver from a PySCF mean-field object and active space."""
        from .integrals import active_space_integrals

        problem, meta = active_space_integrals(
            mf, ncas=ncas, nelecas=nelecas, ncore=ncore, mo_coeff=mo_coeff
        )
        obj = cls(problem, **kwargs)
        obj.mf = mf
        obj.mol = mf.mol
        obj.meta = meta
        return obj

    # ------------------------------------------------------------------
    # wavefunction construction and reverse-mode gradient
    # ------------------------------------------------------------------
    def _build_vector(self, C: np.ndarray):
        return _expand_geminals(C, self.spaces)

    def _reverse_grad(self, C: np.ndarray, adjoint: np.ndarray, vs) -> np.ndarray:
        """Reverse-mode derivative of a scalar functional of |Psi(C)>."""
        norb = self.problem.norb
        npair = self.problem.npair
        gradC = np.zeros_like(C)
        a = adjoint
        for m in range(npair, 0, -1):
            col = C[:, m - 1]
            v_prev = vs[m - 1]
            sp = self.spaces[m - 1]
            sc = self.spaces[m]
            gcol = np.zeros(norb, dtype=np.float64)
            a_prev = np.zeros(sp.dim, dtype=np.float64)
            for p in range(norb):
                src, dst = add_transitions(sp, sc, p)
                if src.size == 0:
                    continue
                gcol[p] = np.dot(a[dst], v_prev[src])
                if col[p] != 0.0:
                    a_prev[src] += col[p] * a[dst]
            gradC[:, m - 1] = gcol
            a = a_prev
        return gradC

    def _energy_grad_coeffs(self, C: np.ndarray):
        """Return (e_tot, grad_C, vec, vs) for the total energy including ecore."""
        vec, vs = self._build_vector(C)
        norm2 = float(np.dot(vec, vec))
        if not np.isfinite(norm2) or norm2 < 1e-300:
            raise FloatingPointError("APIG state vector has zero norm")
        Hv = self.problem.matvec(self.space, vec)
        e0 = float(np.dot(vec, Hv)) / norm2
        adjoint = (2.0 / norm2) * (Hv - e0 * vec)
        gradC = self._reverse_grad(C, adjoint, vs)
        return self.problem.ecore + e0, gradC, vec, vs

    # ------------------------------------------------------------------
    # optimization
    # ------------------------------------------------------------------
    def _zero_column_penalty(self, C: np.ndarray):
        nrm2 = np.sum(C * C, axis=0)
        val = 0.25 * self.penalty * float(np.sum((nrm2 - 1.0) ** 2))
        grad = self.penalty * (nrm2 - 1.0)[None, :] * C
        return val, grad

    def _objective(self, x: np.ndarray):
        norb = self.problem.norb
        npair = self.problem.npair
        C = np.asarray(x, dtype=np.float64).reshape(norb, npair)
        pen_val, pen_grad = self._zero_column_penalty(C)
        try:
            e_tot, gradC, _, _ = self._energy_grad_coeffs(C)
        except FloatingPointError:
            return 1e30, pen_grad.ravel()
        val = e_tot + pen_val
        grad = gradC + pen_grad
        return float(val), grad.ravel()

    def _initial_guesses(self) -> List[np.ndarray]:
        norb = self.problem.norb
        npair = self.problem.npair
        starts: List[np.ndarray] = []

        def as_matrix(mat):
            arr = np.asarray(mat, dtype=np.float64)
            if arr.shape != (norb, npair):
                raise ValueError("initial C must have shape (norb, npair)")
            return arr.copy()

        c0 = self.c0
        if c0 is not None:
            if isinstance(c0, (list, tuple)):
                for mat in c0:
                    starts.append(as_matrix(mat))
            else:
                starts.append(as_matrix(c0))
        if not starts:
            C0 = np.zeros((norb, npair), dtype=np.float64)
            C0[np.arange(npair), np.arange(npair)] = 1.0
            starts.append(C0)

        rng = np.random.default_rng(self.seed)
        while len(starts) < self.nstarts:
            C = rng.normal(size=(norb, npair))
            norms = np.linalg.norm(C, axis=0)
            norms[norms == 0.0] = 1.0
            C = C / norms
            starts.append(C)
        return starts[: max(self.nstarts, len(starts) if c0 is not None else 1)]

    def kernel(self):
        norb = self.problem.norb
        npair = self.problem.npair
        starts = self._initial_guesses()
        self.start_results = []

        best = None
        for idx, C0 in enumerate(starts):
            # Normalize columns; the energy does not depend on column scales.
            norms = np.linalg.norm(C0, axis=0)
            if np.any(norms == 0.0):
                raise ValueError("initial geminal column is zero")
            x0 = (C0 / norms).ravel()
            res = lbfgs_minimize(
                self._objective,
                x0,
                gtol=self.gtol,
                ftol=self.ftol,
                maxiter=self.maxiter,
            )
            Copt = res.x.reshape(norb, npair)
            # Normalize columns and evaluate the unbiased energy.
            norms = np.linalg.norm(Copt, axis=0)
            if np.any(norms == 0.0):
                e_val = np.inf
                grad_norm = np.inf
            else:
                Copt = Copt / norms
                e_val, gradC, vec, vs = self._energy_grad_coeffs(Copt)
                grad_norm = float(np.linalg.norm(gradC))
            record = {
                "start": idx,
                "e_tot": float(e_val),
                "nfev": int(res.nfev),
                "nit": int(res.nit),
                "success": bool(res.success),
                "message": str(res.message),
                "grad_norm": grad_norm,
                "coeffs": Copt,
                "vec": vec if norms.all() else None,
            }
            self.start_results.append(record)
            if best is None or record["e_tot"] < best["e_tot"]:
                best = record

        self.coeffs = best["coeffs"]
        vec = best["vec"]
        final_e, final_grad, _, _ = self._energy_grad_coeffs(self.coeffs)
        self.optimality = float(np.linalg.norm(final_grad))
        self.opt_result = best
        self.converged = bool(best["success"]) and self.optimality <= max(self.gtol * 10.0, 1e-6)
        self._set_state(vec, final_e)

        if self.verbose:
            label = "APIG"
            print(
                "[pygeminal] %s converged=%s  e=%0.12f  |grad|=%.2e  nfev=%d"
                % (label, self.converged, self.e_tot, self.optimality, best["nfev"])
            )
        return self

    def analyze(self, verbose: bool = True) -> dict:
        info = super().analyze(verbose=False)
        info.update(
            {
                "geminal_coeffs": self.coeffs,
                "optimality": self.optimality,
                "start_results": [
                    {k: v for k, v in rec.items() if k not in ("coeffs", "vec")}
                    for rec in self.start_results
                ],
            }
        )
        if verbose:
            # Print base summary plus APIG-specific diagnostics.
            super().analyze(verbose=True)
            print("  |grad_C| = %.3e" % self.optimality)
            if self.coeffs is not None:
                sv = np.linalg.svd(self.coeffs, compute_uv=False)
                print("  singular values of C: %s" %
                      np.array2string(sv, precision=6))
            if len(self.start_results) > 1:
                print("  multi-start energies:")
                for rec in self.start_results:
                    print("    start %d: %.12f (nit=%d, |grad|=%.2e, %s)" % (
                        rec["start"], rec["e_tot"], rec["nit"],
                        rec["grad_norm"], "ok" if rec["success"] else "not converged"))
        return info


def kernel(
    h1e,
    eri,
    norb: int,
    nelec,
    ecore: float = 0.0,
    C0=None,
    **kwargs,
):
    """Low-level convenience wrapper (DOCI-like calling convention).

    Args:
        h1e: one-electron integrals (norb, norb).
        eri: two-electron integrals (norb, norb, norb, norb), chemists' order.
        norb: number of spatial orbitals.
        nelec: number of electrons (int) or (na, nb) with na == nb.
        ecore: core energy.
        C0: optional initial geminal coefficient matrix.
        **kwargs: passed to APIG.

    Returns:
        APIG object with ``e_tot``, ``coeffs`` and densities.
    """
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError("pygeminal APIG currently supports closed-shell singlets only")
        nelec = na + nb
    nelec = int(nelec)
    if nelec % 2 != 0:
        raise NotImplementedError("odd electron numbers are not supported")
    npair = nelec // 2
    if npair > norb:
        raise ValueError("npair > norb")
    if np.asarray(h1e).shape != (norb, norb):
        raise ValueError("h1e must have shape (norb, norb)")
    problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=ecore)
    solver = APIG(problem, c0=C0, **kwargs)
    solver.kernel()
    return solver
