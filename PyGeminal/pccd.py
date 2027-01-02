"""Pair coupled cluster doubles (pCCD) / AP1roG in the seniority-zero space.

The pCCD wavefunction (also known as the antisymmetric product of
1-reference-orbital geminals, AP1roG) is

    Psi = exp(T) Phi_0
        = prod_{i in occ} ( P_i^dagger + sum_{a in virt} t_i^a P_a^dagger ) vacuum,

with T = sum_{i,a} t_i^a P_a^dagger P_i and the closed-shell reference
Phi_0 = prod_{i in occ} P_i^dagger vacuum.  The two formulations are
equivalent because all pair-hopping operators in T commute and square to
zero.  The geminal coefficient matrix is C = [I_occ; T] (K x P), i.e. each
geminal carries exactly one reference orbital and all geminals share the
same virtual orbitals.

The amplitudes are determined by the projected Schroedinger equation

    R_i^a = <Phi_i^a exp(-T) H exp(T) Phi_0> = 0,

where Phi_i^a = P_a^dagger P_i Phi_0.  The pCCD energy

    E = E_core + H_diag(Phi_0) + sum_{i,a} t_i^a K_{a i}

is therefore not variational with respect to the amplitudes (the same as
in coupled-cluster theory).  The variational alternative, VpCCD (variational
pCCD; A. Marie, F. Kossoski, P.-F. Loos, J. Chem. Phys. 155, 104105 (2021),
DOI: 10.1063/5.0060698), minimizes the Rayleigh quotient of the same
wavefunction with respect to the amplitudes and is provided by :class:`VPCCD`
for comparison.  In that paper the projected variant is called traditional
pCCD (TpCCD).

For orbital optimization of the standard projected pCCD (vOO-pCCD) the
amplitude response is removed with Lagrange multipliers lambda_i^a.  The
resulting Lagrangian L = E + sum_{i,a} lambda_i^a R_i^a is stationary with
respect to T, which yields a linear equation for lambda (same dimension as
the amplitudes).  Derivatives of L with respect to the one- and two-electron
integrals define effective (relaxed) one- and two-particle density matrices;
they supply the exact orbital gradient through the same PySCF CASSCF
interface used by the other methods in this package.

References:
    P. A. Limacher et al., J. Chem. Theory Comput. 9, 1394 (2013),
    DOI: 10.1021/ct300902c.
    T. Stein, T. M. Henderson, G. E. Scuseria, J. Chem. Phys. 140, 214113
    (2014), DOI: 10.1063/1.4880819.
    K. Boguslawski et al., J. Chem. Theory Comput. 10, 4873 (2014),
    DOI: 10.1021/ct500759q (nonvariational orbital optimization of AP1roG).
    A. Marie, F. Kossoski, P.-F. Loos, J. Chem. Phys. 155, 104105 (2021),
    DOI: 10.1063/5.0060698 (variational pCCD, VpCCD, vs traditional pCCD).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .apig import APIG, _expand_geminals, apig_vector
from .core.hamiltonian import PairHamiltonian
from .core.model import GeminalMethod
from .core.optimize import lbfgs_minimize
from .core.pairspace import PairSpace
from .core.rdm import pair_density, rdm12_from_pair_density

Orbitals = Tuple[np.ndarray, np.ndarray]


# ----------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------
def normalize_orbitals(norb: int, npair: int, occ_orbitals=None) -> Orbitals:
    """Return (occ, virt) index arrays for a pCCD reference determinant.

    Args:
        norb: number of active spatial orbitals K.
        npair: number of electron pairs P.
        occ_orbitals: optional iterable of P distinct active-orbital indices
            used as reference (occupied) orbitals; defaults to range(P).
            The remaining K-P orbitals are virtual orbitals.
    """
    norb = int(norb)
    npair = int(npair)
    if npair < 0 or npair > norb:
        raise ValueError("require 0 <= npair <= norb, got (%d, %d)" % (npair, norb))
    if occ_orbitals is None:
        occ = np.arange(npair, dtype=int)
    else:
        occ = np.array(sorted(int(p) for p in occ_orbitals), dtype=int)
        if occ.size != npair:
            raise ValueError(
                "occ_orbitals must contain %d orbitals, got %d" % (npair, occ.size)
            )
        if np.unique(occ).size != npair:
            raise ValueError("occ_orbitals must contain distinct indices")
        if occ.size and (occ[0] < 0 or occ[-1] >= norb):
            raise ValueError("occ_orbitals index out of range for norb=%d" % norb)
    virt = np.setdiff1d(np.arange(norb, dtype=int), occ)
    return occ, virt


def reference_energy(problem: PairHamiltonian, occ=None) -> float:
    """Diagonal energy of the reference determinant (electronic part)."""
    if occ is None:
        occ = np.arange(problem.npair, dtype=int)
    occ = np.asarray(occ, dtype=int)
    d = problem._diag1
    W = problem._W_off
    e = float(np.sum(d[occ]))
    for a in range(len(occ)):
        for b in range(a + 1, len(occ)):
            e += float(W[occ[a], occ[b]])
    return e


def _delta_matrix(problem: PairHamiltonian, occ: np.ndarray, virt: np.ndarray) -> np.ndarray:
    """Excitation energy differences Delta_i^a, shape (V, P)."""
    d = problem._diag1
    W = problem._W_off
    rowsumW = W[:, occ].sum(axis=1)
    return (
        d[virt][:, None]
        - d[occ][None, :]
        + rowsumW[virt][:, None]
        - rowsumW[occ][None, :]
        - W[np.ix_(virt, occ)]
    )


def _hopping_matrix(problem: PairHamiltonian) -> np.ndarray:
    """K_pq matrix with zero diagonal (only off-diagonal pair hops)."""
    Kk = np.array(problem.K, dtype=np.float64, copy=True)
    np.fill_diagonal(Kk, 0.0)
    return Kk


def energy(problem: PairHamiltonian, amplitudes: np.ndarray, occ_orbitals=None) -> float:
    """Total pCCD energy (including ecore) for given amplitudes."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    Kk = _hopping_matrix(problem)
    K_vo = Kk[np.ix_(virt, occ)]
    return problem.ecore + reference_energy(problem, occ) + float(np.sum(t * K_vo))


def residual(problem: PairHamiltonian, amplitudes: np.ndarray, occ_orbitals=None) -> np.ndarray:
    """pCCD projected residual R_i^a, shape (V, P), for given amplitudes."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    if V == 0 or P == 0:
        return np.zeros((V, P), dtype=np.float64)
    Kk = _hopping_matrix(problem)
    W = problem._W_off
    K_vo = Kk[np.ix_(virt, occ)]
    K_vv = Kk[np.ix_(virt, virt)]
    K_oo = Kk[np.ix_(occ, occ)]
    delta = _delta_matrix(problem, occ, virt)
    u = (K_vo * t).sum(axis=0)
    v = (K_vo * t).sum(axis=1)
    return (
        K_vo
        + t * delta
        + K_vv @ t
        + t @ K_oo
        - 2.0 * t * (u[None, :] + v[:, None])
        + 2.0 * K_vo * t * t
        + t @ K_vo.T @ t
    )


def jacobian_action(
    problem: PairHamiltonian,
    amplitudes: np.ndarray,
    dt: np.ndarray,
    occ_orbitals=None,
) -> np.ndarray:
    """Apply dR/dt to an amplitude perturbation dt (same shape as amplitudes)."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    dt = np.asarray(dt, dtype=np.float64).reshape(V, P)
    if V == 0 or P == 0:
        return np.zeros((V, P), dtype=np.float64)
    Kk = _hopping_matrix(problem)
    W = problem._W_off
    K_vo = Kk[np.ix_(virt, occ)]
    K_vv = Kk[np.ix_(virt, virt)]
    K_oo = Kk[np.ix_(occ, occ)]
    delta = _delta_matrix(problem, occ, virt)
    u = (K_vo * t).sum(axis=0)
    v = (K_vo * t).sum(axis=1)
    du = (K_vo * dt).sum(axis=0)
    dv = (K_vo * dt).sum(axis=1)
    return (
        dt * delta
        + K_vv @ dt
        + dt @ K_oo
        - 2.0 * (dt * (u[None, :] + v[:, None]) + t * (du[None, :] + dv[:, None]))
        + 4.0 * K_vo * t * dt
        + dt @ K_vo.T @ t
        + t @ K_vo.T @ dt
    )


def jacobian_transpose_action(
    problem: PairHamiltonian,
    amplitudes: np.ndarray,
    w: np.ndarray,
    occ_orbitals=None,
) -> np.ndarray:
    """Apply (dR/dt)^T to w (same shape as amplitudes)."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    w = np.asarray(w, dtype=np.float64).reshape(V, P)
    if V == 0 or P == 0:
        return np.zeros((V, P), dtype=np.float64)
    Kk = _hopping_matrix(problem)
    W = problem._W_off
    K_vo = Kk[np.ix_(virt, occ)]
    K_vv = Kk[np.ix_(virt, virt)]
    K_oo = Kk[np.ix_(occ, occ)]
    delta = _delta_matrix(problem, occ, virt)
    u = (K_vo * t).sum(axis=0)
    v = (K_vo * t).sum(axis=1)
    g = (w * t).sum(axis=0)
    h = (w * t).sum(axis=1)
    return (
        w * delta
        + K_vv @ w
        + w @ K_oo
        - 2.0 * w * (u[None, :] + v[:, None])
        - 2.0 * K_vo * g[None, :]
        - 2.0 * K_vo * h[:, None]
        + 4.0 * K_vo * t * w
        + w @ t.T @ K_vo
        + K_vo @ t.T @ w
    )


def dense_jacobian(problem: PairHamiltonian, amplitudes: np.ndarray, occ_orbitals=None) -> np.ndarray:
    """Dense (V*P) x (V*P) Jacobian dR/dt (intended for small active spaces)."""
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    dim = V * P
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    J = np.empty((dim, dim), dtype=np.float64)
    for k in range(dim):
        e = np.zeros(dim, dtype=np.float64)
        e[k] = 1.0
        J[:, k] = jacobian_action(problem, t, e.reshape(V, P), occ_orbitals).ravel()
    return J


def _perturbative_initial_guess(
    problem: PairHamiltonian, occ: np.ndarray, virt: np.ndarray
) -> np.ndarray:
    """Second-order-like initial amplitudes t_i^a = -K_ai / Delta_i^a.

    Near-zero denominators (for example symmetry-enforced degeneracies
    between an occupied and a virtual orbital) are replaced by a unit scale
    so that the guess stays finite.  This provides an alternative starting
    point when the zero-amplitude guess lies at or near a singular point of
    the projected pCCD equations.
    """
    Kk = _hopping_matrix(problem)
    K_vo = Kk[np.ix_(virt, occ)]
    delta = _delta_matrix(problem, occ, virt)
    safe = np.where(
        np.abs(delta) > 1e-8,
        delta,
        np.where(delta < 0.0, -1.0, 1.0),
    )
    return -K_vo / safe


def _p1_initial_guess(problem: PairHamiltonian, occ: np.ndarray, virt: np.ndarray):
    """Exact ground-state amplitudes for one electron pair (npair == 1).

    For P = 1 the pCCD manifold spans the full one-pair space, so the
    lowest eigenvector of the pair Hamiltonian provides the physical
    (ground-state) CC solution as an initial guess.  Returns None when the
    reference coefficient vanishes or the guess is not applicable.
    """
    if problem.npair != 1 or occ.size != 1 or virt.size == 0:
        return None
    space = PairSpace(problem.norb, 1)
    H = problem.dense(space)
    evals, evecs = np.linalg.eigh(H)
    c = evecs[:, 0]
    ref_idx = space.index_of(1 << int(occ[0]))
    c_ref = float(c[ref_idx])
    if abs(c_ref) < 1e-12:
        return None
    t = np.array(
        [[c[space.index_of(1 << int(a))] / c_ref] for a in virt],
        dtype=np.float64,
    )
    return t


def amplitudes_to_coeffs(
    amplitudes: np.ndarray,
    norb: int,
    npair: int,
    occ_orbitals=None,
) -> np.ndarray:
    """Build the geminal coefficient matrix C = [I_occ; T] of shape (K, P)."""
    occ, virt = normalize_orbitals(norb, npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    C = np.zeros((norb, npair), dtype=np.float64)
    for g, i in enumerate(occ):
        C[i, g] = 1.0
    C[np.ix_(virt, np.arange(npair))] = t
    return C


def solve_lambda(
    problem: PairHamiltonian,
    amplitudes: np.ndarray,
    occ_orbitals=None,
    tol: float = 1e-10,
    dense_limit: int = 400,
    maxiter: Optional[int] = None,
):
    """Solve (dR/dt)^T lambda = -dE/dt for the Lagrange multipliers.

    Returns (lambda, residual_norm), where lambda has the same shape as the
    amplitude matrix (V, P).
    """
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    if V == 0 or P == 0:
        return np.zeros((V, P), dtype=np.float64), 0.0
    Kk = _hopping_matrix(problem)
    grad_e = Kk[np.ix_(virt, occ)]  # dE/dt
    rhs = -grad_e.ravel()
    dim = V * P
    if dim <= dense_limit:
        J = dense_jacobian(problem, t, occ_orbitals)
        JT = J.T
        try:
            lam_flat = np.linalg.solve(JT, rhs)
        except np.linalg.LinAlgError:
            lam_flat = np.linalg.lstsq(JT, rhs, rcond=None)[0]
    else:
        maxiter = 200 if maxiter is None else int(maxiter)
        JT_op = LinearOperator(
            (dim, dim),
            matvec=lambda x: jacobian_transpose_action(
                problem, t, x.reshape(V, P), occ_orbitals
            ).ravel(),
            dtype=np.float64,
        )
        lam_flat, info = gmres(JT_op, rhs, rtol=tol, atol=0.0, maxiter=maxiter)
        if info != 0:
            lam_flat = np.asarray(lam_flat, dtype=np.float64)
    lam = np.asarray(lam_flat, dtype=np.float64).reshape(V, P)
    jt_lam = jacobian_transpose_action(problem, t, lam, occ_orbitals).ravel()
    res = float(np.linalg.norm(jt_lam - rhs))
    return lam, res


def lagrangian_density_coefficients(
    problem: PairHamiltonian,
    amplitudes: np.ndarray,
    lam: np.ndarray,
    occ_orbitals=None,
):
    """Coefficients (ch, cJ, cK) of the Lagrangian as linear functional of
    (h_pp, J_pq, K_pq).

    The Lagrangian (without ecore) is

        L = sum_p ch[p] h_pp + sum_{p,q} cJ[p,q] J_pq
            + sum_{p,q} cK[p,q] K_pq,

    with symmetric cJ and symmetric cK (zero diagonal).
    """
    occ, virt = normalize_orbitals(problem.norb, problem.npair, occ_orbitals)
    V, P = virt.size, occ.size
    t = np.asarray(amplitudes, dtype=np.float64).reshape(V, P)
    lam = np.asarray(lam, dtype=np.float64).reshape(V, P)
    K = problem.norb
    ch = np.zeros(K, dtype=np.float64)
    cJ = np.zeros((K, K), dtype=np.float64)
    cK = np.zeros((K, K), dtype=np.float64)

    def add_h(p, c):
        ch[p] += c

    def add_J(p, q, c):
        if p == q:
            cJ[p, p] += c
        else:
            cJ[p, q] += 0.5 * c
            cJ[q, p] += 0.5 * c

    def add_K(p, q, c):
        if p == q:
            raise ValueError("diagonal K coefficients should not appear")
        cK[p, q] += 0.5 * c
        cK[q, p] += 0.5 * c

    # reference determinant energy
    for ig, i in enumerate(occ):
        add_h(i, 2.0)
        add_J(i, i, 1.0)
    for ig in range(P):
        for jg in range(ig + 1, P):
            add_J(occ[ig], occ[jg], 4.0)
            add_K(occ[ig], occ[jg], -2.0)

    # energy term sum t K_ai
    for ig, i in enumerate(occ):
        for ia, a in enumerate(virt):
            add_K(a, i, t[ia, ig])

    # lambda * residual
    for ig, i in enumerate(occ):
        for ia, a in enumerate(virt):
            l = lam[ia, ig]
            tv = t[ia, ig]
            # K_ai
            add_K(a, i, l)
            # t_i^a Delta_i^a
            tl = l * tv
            add_h(a, 2.0 * tl)
            add_h(i, -2.0 * tl)
            add_J(a, a, tl)
            add_J(i, i, -tl)
            for jg, j in enumerate(occ):
                if jg == ig:
                    continue
                add_J(a, j, 4.0 * tl)
                add_K(a, j, -2.0 * tl)
                add_J(i, j, -4.0 * tl)
                add_K(i, j, 2.0 * tl)
            # t_i^a sum_{b != a} K_ab t_i^b
            for ib, b in enumerate(virt):
                if ib == ia:
                    continue
                add_K(a, b, l * t[ib, ig])
            # t_i^a sum_{j != i} K_ij t_j^a
            for jg, j in enumerate(occ):
                if jg == ig:
                    continue
                add_K(i, j, l * t[ia, jg])
            # sum_{j != i, b != a} K_bj (t_i^a t_j^b + t_i^b t_j^a)
            for jg, j in enumerate(occ):
                if jg == ig:
                    continue
                for ib, b in enumerate(virt):
                    if ib == ia:
                        continue
                    add_K(b, j, l * (tv * t[ib, jg] + t[ib, ig] * t[ia, jg]))
            # - t_i^a sum_{j,b} K_bj t_j^b
            for jg, j in enumerate(occ):
                for ib, b in enumerate(virt):
                    add_K(b, j, -l * tv * t[ib, jg])
    return ch, cJ, cK


def effective_densities(
    problem: PairHamiltonian,
    amplitudes: np.ndarray,
    lam: np.ndarray,
    occ_orbitals=None,
):
    """Effective (relaxed) one- and two-particle density matrices.

    Returns (dm1, dm2) in the PySCF mcscf convention::

        L = const + sum_{pq} h1e[p,q] dm1[p,q]
            + 0.5 * sum_{pqrs} eri[p,q,r,s] dm2[p,q,r,s].
    """
    ch, cJ, cK = lagrangian_density_coefficients(
        problem, amplitudes, lam, occ_orbitals
    )
    K = problem.norb
    dm1 = np.diag(ch)
    dm2 = np.zeros((K, K, K, K), dtype=np.float64)
    for p in range(K):
        dm2[p, p, p, p] = 2.0 * cJ[p, p]
        for q in range(K):
            if p == q:
                continue
            dm2[p, p, q, q] = 2.0 * cJ[p, q]
            # exchange block in the usual spin-traced 2-RDM layout
            # (contracts with real-orbital ERIs to sum_{p!=q} cK[p,q] K_pq)
            dm2[p, q, p, q] = 2.0 * cK[p, q]
    return dm1, dm2


# ----------------------------------------------------------------------
# amplitude solver helpers
# ----------------------------------------------------------------------
def _diis_extrapolate(vectors, errors, reg: float = 1e-12) -> np.ndarray:
    """Pulay DIIS extrapolation of a list of vectors and error vectors."""
    n = len(vectors)
    if n == 1:
        return vectors[0].copy()
    B = np.empty((n + 1, n + 1), dtype=np.float64)
    B[n, :] = 1.0
    B[:, n] = 1.0
    B[n, n] = 0.0
    for i in range(n):
        ei = errors[i]
        for j in range(i, n):
            val = float(np.dot(ei, errors[j]))
            B[i, j] = val
            B[j, i] = val
    scale = max(1.0, float(np.max(np.abs(B[:n, :n]))))
    B[:n, :n] += reg * scale * np.eye(n)
    rhs = np.zeros(n + 1, dtype=np.float64)
    rhs[n] = 1.0
    try:
        coeff = np.linalg.solve(B, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(B, rhs, rcond=None)[0]
    out = np.zeros_like(vectors[0])
    for c, v in zip(coeff[:n], vectors):
        out += c * v
    return out


def _initial_amplitudes(c0, V: int, P: int, K: int, occ, virt) -> np.ndarray:
    if c0 is None:
        return np.zeros((V, P), dtype=np.float64)
    arr = np.asarray(c0, dtype=np.float64)
    if arr.shape == (V, P):
        return arr.copy()
    if arr.shape == (K, P):
        return arr[np.ix_(virt, occ)].copy()
    if arr.size == V * P:
        return arr.reshape(V, P).copy()
    raise ValueError(
        "initial amplitudes must have shape (%d, %d) or coefficient matrix (%d, %d), got %s"
        % (V, P, K, P, arr.shape)
    )


# ----------------------------------------------------------------------
# projected pCCD/AP1roG solver (fixed orbitals)
# ----------------------------------------------------------------------
class PCCD:
    """Projected pCCD / AP1roG solver for fixed orbitals.

    Args:
        problem: :class:`PairHamiltonian`.
        occ_orbitals: optional indices of the P reference (occupied) orbitals
            in the active space; defaults to range(P).
        c0: optional initial amplitudes (V, P) or geminal coefficient matrix
            (K, P).
        tol: convergence threshold on max abs(R_i^a).
        max_cycle: maximum number of amplitude iterations.
        diis_space: DIIS subspace size (1 disables DIIS extrapolation).
        diis_start: iteration at which DIIS extrapolation starts.
        damping: scaling of the diagonal-Newton step (0 < damping <= 1).
        solver: "diis" (default) or "newton" (dense Jacobian).
        newton_fallback: if True, run Newton from the last iterate when the
            default solver does not converge and V*P <= 300.
        solve_lambda: whether to solve for the Lagrange multipliers and build
            the effective density matrices after convergence.
        lambda_tol: tolerance for the iterative lambda equation (large V*P).
        verbose: print a convergence summary.
    """

    name = "pCCD"

    def __init__(
        self,
        problem: PairHamiltonian,
        occ_orbitals=None,
        c0=None,
        tol: float = 1e-10,
        max_cycle: int = 200,
        diis_space: int = 8,
        diis_start: int = 1,
        damping: float = 1.0,
        solver: str = "diis",
        newton_fallback: bool = True,
        solve_lambda: bool = True,
        lambda_tol: float = 1e-10,
        verbose: bool = True,
    ):
        if not isinstance(problem, PairHamiltonian):
            raise TypeError("problem must be a PairHamiltonian")
        self.problem = problem
        self.occ, self.virt = normalize_orbitals(
            problem.norb, problem.npair, occ_orbitals
        )
        self.norb = problem.norb
        self.npair = problem.npair
        self.V = int(self.virt.size)
        self.P = int(self.occ.size)
        self.occ_orbitals = None if occ_orbitals is None else tuple(int(p) for p in occ_orbitals)
        self.c0 = c0
        self.tol = float(tol)
        self.max_cycle = int(max_cycle)
        self.diis_space = int(diis_space)
        self.diis_start = int(diis_start)
        self.damping = float(damping)
        if not (0.0 < self.damping <= 1.0):
            raise ValueError("damping must be in (0, 1]")
        self.solver = str(solver).lower()
        if self.solver not in ("diis", "newton"):
            raise ValueError("solver must be 'diis' or 'newton'")
        self.newton_fallback = bool(newton_fallback)
        self.solve_lambda = bool(solve_lambda)
        self.lambda_tol = float(lambda_tol)
        self.verbose = bool(verbose)

        self.t: Optional[np.ndarray] = None
        self.lam: Optional[np.ndarray] = None
        self.coeffs: Optional[np.ndarray] = None
        self.e_tot: Optional[float] = None
        self.dm1: Optional[np.ndarray] = None
        self.dm2: Optional[np.ndarray] = None
        self.converged = False
        self.optimality: Optional[float] = None
        self.lambda_residual: Optional[float] = None
        self.n_cycle = 0
        self.energy_history = []
        self.residual_history = []

    @classmethod
    def from_mf(
        cls,
        mf,
        ncas: int,
        nelecas: int,
        ncore=None,
        mo_coeff=None,
        occ_orbitals=None,
        **kwargs,
    ):
        """Build a pCCD solver from a PySCF mean-field object and active space."""
        from .integrals import active_space_integrals

        problem, meta = active_space_integrals(
            mf, ncas=ncas, nelecas=nelecas, ncore=ncore, mo_coeff=mo_coeff
        )
        obj = cls(problem, occ_orbitals=occ_orbitals, **kwargs)
        obj.mf = mf
        obj.mol = mf.mol
        obj.meta = meta
        return obj

    def run(self):
        self.kernel()
        return self

    @staticmethod
    def _preconditioner(delta: np.ndarray) -> np.ndarray:
        safe = np.where(np.abs(delta) > 1e-10, delta, -1.0)
        return safe

    def _newton(self, t: np.ndarray):
        """Dense Newton iterations from t; returns (t, converged, n_iter, history)."""
        V, P = t.shape
        dim = V * P
        if dim == 0:
            return t, True, 0, []
        hist = []
        converged = False
        n_it = 0
        for cycle in range(1, self.max_cycle + 1):
            R = residual(self.problem, t, self.occ_orbitals)
            rnorm = float(np.max(np.abs(R))) if R.size else 0.0
            hist.append(rnorm)
            n_it = cycle
            if rnorm <= self.tol:
                converged = True
                break
            J = dense_jacobian(self.problem, t, self.occ_orbitals)
            try:
                dt = np.linalg.solve(J, -R.ravel())
            except np.linalg.LinAlgError:
                dt = np.linalg.lstsq(J, -R.ravel(), rcond=None)[0]
            t_new = t + self.damping * dt.reshape(V, P)
            # simple backtracking to avoid divergence in strong correlation
            step = 1.0
            r_new = residual(self.problem, t_new, self.occ_orbitals)
            norm_new = float(np.max(np.abs(r_new)))
            while (not np.isfinite(norm_new) or norm_new > rnorm) and step > 1.0 / 64.0:
                step *= 0.5
                t_new = t + self.damping * step * dt.reshape(V, P)
                r_new = residual(self.problem, t_new, self.occ_orbitals)
                norm_new = float(np.max(np.abs(r_new)))
            t = t_new
        return t, converged, n_it, hist

    def _diis(self, t: np.ndarray):
        V, P = t.shape
        delta = self._preconditioner(_delta_matrix(self.problem, self.occ, self.virt))
        converged = False
        n_it = 0
        ts = []
        es = []
        for cycle in range(1, self.max_cycle + 1):
            R = residual(self.problem, t, self.occ_orbitals)
            rnorm = float(np.max(np.abs(R))) if R.size else 0.0
            self.residual_history.append(rnorm)
            e_val = energy(self.problem, t, self.occ_orbitals)
            self.energy_history.append(e_val)
            n_it = cycle
            if rnorm <= self.tol:
                converged = True
                break
            dt = -R / delta
            t_new = t + self.damping * dt
            err = (t_new - t).ravel()
            x = t_new.ravel()
            if self.diis_space > 1 and cycle >= self.diis_start:
                ts.append(x)
                es.append(err)
                if len(ts) > self.diis_space:
                    ts.pop(0)
                    es.pop(0)
                if len(ts) >= 2:
                    x = _diis_extrapolate(ts, es)
                t = x.reshape(V, P)
            else:
                t = t_new
            if not np.all(np.isfinite(t)):
                t = np.zeros((V, P), dtype=np.float64)
                ts.clear()
                es.clear()
        return t, converged, n_it, self.residual_history

    def _solve(self, t: np.ndarray, method: str):
        """Run one amplitude solver from t; returns (t, converged, n_iter)."""
        if method == "newton":
            t_out, converged, n_it, hist = self._newton(t)
            self.residual_history = list(hist)
            return t_out, converged, n_it
        t_out, converged, n_it, _ = self._diis(t)
        return t_out, converged, n_it

    def kernel(self):
        problem = self.problem
        V, P = self.V, self.P
        self.energy_history = []
        self.residual_history = []
        t = _initial_amplitudes(self.c0, V, P, self.norb, self.occ, self.virt)
        if self.c0 is None and V > 0 and P == 1:
            guess = _p1_initial_guess(problem, self.occ, self.virt)
            if guess is not None:
                t = guess
        converged = True
        n_it = 0
        if V > 0 and P > 0:
            # Starting points: the requested initial guess first; when no
            # guess was supplied and the default start fails, retry from the
            # perturbative estimate (the zero-amplitude point can be singular,
            # e.g. for symmetry-degenerate occupied and virtual orbitals).
            attempts = [(t, self.solver)]
            if self.newton_fallback and V * P <= 300 and self.solver != "newton":
                attempts.append((t, "newton"))
            if self.c0 is None and P > 1:
                t_alt = _perturbative_initial_guess(problem, self.occ, self.virt)
                if np.all(np.isfinite(t_alt)) and not np.allclose(t_alt, t):
                    attempts.append((t_alt, self.solver))
                    if self.newton_fallback and V * P <= 300 and self.solver != "newton":
                        attempts.append((t_alt, "newton"))
            if self.c0 is None and self.newton_fallback and V * P <= 300:
                # Deterministic multistart safety net for strongly correlated
                # or symmetry-degenerate cases where the equations have
                # several roots and the zero/perturbative starts fail.
                rng = np.random.default_rng(0)
                for scale in (0.1, 0.5, 1.0, 2.0):
                    attempts.append((rng.normal(size=(V, P)) * scale, "newton"))
            best = None
            n_total = 0
            for t_start, method in attempts:
                t_try, conv_try, n_try = self._solve(t_start, method)
                n_total += n_try
                R_try = residual(problem, t_try, self.occ_orbitals)
                opt_try = float(np.max(np.abs(R_try))) if R_try.size else 0.0
                ok_try = bool(conv_try and opt_try <= self.tol)
                e_try = float(energy(problem, t_try, self.occ_orbitals))
                cand = (not ok_try, opt_try, e_try, t_try)
                if best is None or cand[:3] < best[:3]:
                    best = cand
                    t = t_try
                    converged = ok_try
                if ok_try:
                    t = t_try
                    converged = True
                    break
            if not converged:
                t = best[3]
            n_it = n_total
        self.t = t
        self.coeffs = amplitudes_to_coeffs(t, self.norb, self.npair, self.occ_orbitals)
        R = residual(problem, t, self.occ_orbitals)
        self.optimality = float(np.max(np.abs(R))) if R.size else 0.0
        self.e_tot = float(energy(problem, t, self.occ_orbitals))
        self.converged = bool(converged and self.optimality <= self.tol)
        self.n_cycle = int(n_it)

        # Lagrange multipliers and effective density matrices
        self.lam = None
        self.dm1 = None
        self.dm2 = None
        self.lambda_residual = None
        if self.solve_lambda:
            lam, lres = solve_lambda(
                problem, t, self.occ_orbitals, tol=self.lambda_tol
            )
            self.lam = lam
            self.lambda_residual = lres
            self.dm1, self.dm2 = effective_densities(
                problem, t, lam, self.occ_orbitals
            )

        if self.verbose:
            print(
                "[PyGeminal] %s converged=%s  e=%0.12f  |R|=%.2e  cycles=%d"
                % (self.name, self.converged, self.e_tot, self.optimality, self.n_cycle)
            )
        return self

    # ------------------------------------------------------------------
    # densities and wavefunction diagnostics
    # ------------------------------------------------------------------
    def make_rdm1(self):
        """Effective (relaxed) 1-RDM in the PySCF convention."""
        if self.dm1 is None:
            raise RuntimeError("effective density matrices are not available")
        return self.dm1.copy()

    def make_rdm2(self):
        """Effective (relaxed) 2-RDM in the PySCF convention."""
        if self.dm2 is None:
            raise RuntimeError("effective density matrices are not available")
        return self.dm2.copy()

    def make_rdm12(self):
        """Return (effective dm1, effective dm2)."""
        return self.make_rdm1(), self.make_rdm2()

    def make_vec(self) -> np.ndarray:
        """Expand the pCCD state in the seniority-zero basis (small K only).

        Note: the cost is O(C(K, P)); intended for checks on small systems.
        """
        if self.coeffs is None:
            raise RuntimeError("call kernel() first")
        vec, _ = apig_vector(self.norb, self.npair, self.coeffs)
        return vec

    def make_physical_rdm12(self):
        """Physical expectation-value RDMs of the expanded state (small K)."""
        vec = self.make_vec()
        norm = float(np.dot(vec, vec))
        if norm == 0.0:
            raise FloatingPointError("pCCD state has zero norm")
        space = PairSpace(self.norb, self.npair)
        return rdm12_from_pair_density(pair_density(space, vec / np.sqrt(norm)))

    def analyze(self, verbose: bool = True) -> dict:
        if self.t is None:
            raise RuntimeError("call kernel() first")
        info = {
            "method": self.name,
            "e_tot": self.e_tot,
            "ecore": self.problem.ecore,
            "norb": self.norb,
            "npair": self.npair,
            "occ_orbitals": self.occ,
            "virt_orbitals": self.virt,
            "amplitudes": self.t,
            "geminal_coeffs": self.coeffs,
            "optimality": self.optimality,
            "lambda_residual": self.lambda_residual,
            "converged": self.converged,
            "n_cycle": self.n_cycle,
        }
        if self.dm1 is not None:
            info["trace_rdm1"] = float(np.trace(self.dm1))
        if verbose:
            print("[PyGeminal] %s" % self.name)
            print(
                "  norb=%d  npair=%d  e_tot=%.12f  (ecore=%.12f)"
                % (self.norb, self.npair, self.e_tot, self.problem.ecore)
            )
            print(
                "  occ=%s  virt=%s"
                % (self.occ.tolist(), self.virt.tolist())
            )
            print(
                "  converged=%s  cycles=%d  max|R|=%.3e"
                % (self.converged, self.n_cycle, self.optimality)
            )
            if self.lambda_residual is not None:
                print("  lambda equation residual=%.3e" % self.lambda_residual)
            if self.dm1 is not None:
                print("  trace(effective 1-RDM)=%.6f" % float(np.trace(self.dm1)))
        return info


# ----------------------------------------------------------------------
# variational pCCD (VpCCD) for comparison
# ----------------------------------------------------------------------
class VPCCD(GeminalMethod):
    """Variational pCCD (VpCCD).

    VpCCD minimizes the Rayleigh quotient <Psi H Psi>/<Psi Psi> of the
    AP1roG wavefunction with respect to the amplitudes (A. Marie,
    F. Kossoski, P.-F. Loos, J. Chem. Phys. 155, 104105 (2021),
    DOI: 10.1063/5.0060698).  This differs from the standard projected pCCD
    of :class:`PCCD`: the amplitudes are variational and the density matrices
    are physical RDMs.  Because the full seniority-zero vector is expanded,
    intended for small active spaces only.
    """

    name = "VpCCD"

    def __init__(
        self,
        problem: PairHamiltonian,
        occ_orbitals=None,
        c0=None,
        maxiter: int = 500,
        gtol: float = 1e-8,
        ftol: float = 1e-14,
        verbose: bool = True,
    ):
        if not isinstance(problem, PairHamiltonian):
            raise TypeError("problem must be a PairHamiltonian")
        if problem.npair < 1:
            raise ValueError("VPCCD requires npair >= 1")
        super().__init__(problem)
        self.occ, self.virt = normalize_orbitals(
            problem.norb, problem.npair, occ_orbitals
        )
        self.V = int(self.virt.size)
        self.P = int(self.occ.size)
        self.occ_orbitals = None if occ_orbitals is None else tuple(int(p) for p in occ_orbitals)
        self.norb = problem.norb
        self.npair = problem.npair
        self.c0 = c0
        self.maxiter = int(maxiter)
        self.gtol = float(gtol)
        self.ftol = float(ftol)
        self.verbose = bool(verbose)
        self.t: Optional[np.ndarray] = None
        self.coeffs: Optional[np.ndarray] = None
        self.optimality: Optional[float] = None
        self.n_cycle = 0
        self.energy_history = []

    @classmethod
    def from_mf(
        cls,
        mf,
        ncas: int,
        nelecas: int,
        ncore=None,
        mo_coeff=None,
        occ_orbitals=None,
        **kwargs,
    ):
        from .integrals import active_space_integrals

        problem, meta = active_space_integrals(
            mf, ncas=ncas, nelecas=nelecas, ncore=ncore, mo_coeff=mo_coeff
        )
        obj = cls(problem, occ_orbitals=occ_orbitals, **kwargs)
        obj.mf = mf
        obj.mol = mf.mol
        obj.meta = meta
        return obj

    def run(self):
        self.kernel()
        return self

    def make_vec(self) -> np.ndarray:
        """Return the normalized seniority-zero state vector (small K only)."""
        if self.vec is None:
            raise RuntimeError("call kernel() first")
        return self.vec.copy()

    def _build_coeffs(self, t: np.ndarray) -> np.ndarray:
        return amplitudes_to_coeffs(t, self.norb, self.npair, self.occ_orbitals)

    def _energy_grad_coeffs(self, C: np.ndarray):
        vec, vs = _expand_geminals(C, self.spaces)
        norm2 = float(np.dot(vec, vec))
        if not np.isfinite(norm2) or norm2 < 1e-300:
            raise FloatingPointError("VPCCD state vector has zero norm")
        Hv = self.problem.matvec(self.space, vec)
        e0 = float(np.dot(vec, Hv)) / norm2
        adjoint = (2.0 / norm2) * (Hv - e0 * vec)
        gradC = APIG._reverse_grad(self, C, adjoint, vs)
        return self.problem.ecore + e0, gradC, vec

    def _objective(self, x: np.ndarray):
        t = np.asarray(x, dtype=np.float64).reshape(self.V, self.P)
        C = self._build_coeffs(t)
        try:
            e_tot, gradC, _ = self._energy_grad_coeffs(C)
        except FloatingPointError:
            return 1e30, np.zeros_like(x)
        grad_t = gradC[np.ix_(self.virt, np.arange(self.P))]
        return float(e_tot), grad_t.ravel()

    def kernel(self):
        V, P = self.V, self.P
        t0 = _initial_amplitudes(self.c0, V, P, self.norb, self.occ, self.virt)
        if self.c0 is None and V > 0 and P == 1:
            guess = _p1_initial_guess(self.problem, self.occ, self.virt)
            if guess is not None:
                t0 = guess
        if V == 0 or P == 0:
            t = t0
            res = None
            self.energy_history = []
        else:
            res = lbfgs_minimize(
                self._objective,
                t0.ravel(),
                gtol=self.gtol,
                ftol=self.ftol,
                maxiter=self.maxiter,
            )
            t = np.asarray(res.x, dtype=np.float64).reshape(V, P)
            self.energy_history = [float(getattr(res, "fun", np.nan))]
        C = self._build_coeffs(t)
        e_tot, gradC, vec = self._energy_grad_coeffs(C)
        grad_t = gradC[np.ix_(self.virt, np.arange(P))] if V and P else np.zeros((V, P))
        self.t = t
        self.coeffs = C
        self.optimality = float(np.linalg.norm(grad_t))
        self.n_cycle = int(getattr(res, "nit", 0)) if res is not None else 0
        self.converged = (res is None or bool(res.success)) and (
            self.optimality <= max(self.gtol * 10.0, 1e-6)
        )
        self._set_state(vec, float(e_tot))
        if self.verbose:
            print(
                "[PyGeminal] %s converged=%s  e=%0.12f  |grad|=%.2e  nfev=%s"
                % (
                    self.name,
                    self.converged,
                    self.e_tot,
                    self.optimality,
                    getattr(res, "nfev", 0),
                )
            )
        return self

    def analyze(self, verbose: bool = True) -> dict:
        info = super().analyze(verbose=False)
        info.update(
            {
                "occ_orbitals": self.occ,
                "virt_orbitals": self.virt,
                "amplitudes": self.t,
                "geminal_coeffs": self.coeffs,
                "optimality": self.optimality,
                "n_cycle": self.n_cycle,
            }
        )
        if verbose:
            super().analyze(verbose=True)
            print("  occ=%s  virt=%s" % (self.occ.tolist(), self.virt.tolist()))
            print("  |grad_t| = %.3e" % self.optimality)
        return info


# ----------------------------------------------------------------------
# low-level entry points
# ----------------------------------------------------------------------
def _parse_nelec(nelec, cls_name: str = "pCCD"):
    if isinstance(nelec, (tuple, list)):
        na, nb = nelec
        if na != nb:
            raise NotImplementedError(
                "%s currently supports closed-shell singlets only" % cls_name
            )
        nelec = na + nb
    nelec = int(nelec)
    if nelec % 2 != 0:
        raise NotImplementedError("odd electron numbers are not supported")
    return nelec // 2


def kernel(
    h1e,
    eri,
    norb: int,
    nelec,
    ecore: float = 0.0,
    occ_orbitals=None,
    amplitudes0=None,
    **kwargs,
):
    """Low-level projected pCCD entry point (same integral convention as APIG)."""
    npair = _parse_nelec(nelec, "pCCD")
    norb = int(norb)
    if npair > norb:
        raise ValueError("npair > norb")
    if np.asarray(h1e).shape != (norb, norb):
        raise ValueError("h1e must have shape (norb, norb)")
    problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=ecore)
    solver = PCCD(problem, occ_orbitals=occ_orbitals, c0=amplitudes0, **kwargs)
    solver.kernel()
    return solver


def vpccd_kernel(
    h1e,
    eri,
    norb: int,
    nelec,
    ecore: float = 0.0,
    occ_orbitals=None,
    amplitudes0=None,
    **kwargs,
):
    """Low-level variational pCCD entry point."""
    npair = _parse_nelec(nelec, "VpCCD")
    norb = int(norb)
    if npair > norb:
        raise ValueError("npair > norb")
    if np.asarray(h1e).shape != (norb, norb):
        raise ValueError("h1e must have shape (norb, norb)")
    problem = PairHamiltonian.from_eri(h1e, eri, npair=npair, ecore=ecore)
    solver = VPCCD(problem, occ_orbitals=occ_orbitals, c0=amplitudes0, **kwargs)
    solver.kernel()
    return solver
