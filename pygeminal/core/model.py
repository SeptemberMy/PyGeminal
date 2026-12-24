"""Abstract base class for seniority-zero geminal models."""

from __future__ import annotations

import numpy as np

from .hamiltonian import PairHamiltonian
from .pairspace import PairSpace
from .rdm import (
    PairDensity,
    pair_density,
    rdm12_from_pair_density,
    rdm1_from_pair_density,
    rdm2_from_pair_density,
)


class GeminalMethod:
    """Common interface for seniority-zero geminal wavefunction methods.

    Subclasses (APIG, and later APSG, SSG, GVB-pp, ...) live on top of a
    ``PairHamiltonian`` and fill ``self.vec`` (state vector in the pair space)
    and ``self.density`` in ``kernel()``.
    """

    name = "geminal"

    def __init__(self, problem: PairHamiltonian):
        if not isinstance(problem, PairHamiltonian):
            raise TypeError("problem must be a PairHamiltonian")
        self.problem = problem
        self.converged = False
        self.e_tot = None
        self.vec = None
        self.density = None
        self.spaces = [PairSpace(problem.norb, m) for m in range(problem.npair + 1)]

    @property
    def space(self) -> PairSpace:
        return self.spaces[-1]

    def kernel(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def run(self):
        """Alias for kernel() returning self."""
        self.kernel()
        return self

    def _set_state(self, vec: np.ndarray, e_tot: float) -> None:
        vec = np.asarray(vec, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("state vector has zero or non-finite norm")
        self.vec = vec / norm
        self.e_tot = float(e_tot)
        self.density = pair_density(self.space, self.vec)

    def make_rdm1(self) -> np.ndarray:
        """Spin-summed one-particle RDM in the active MO basis."""
        if self.density is None:
            raise RuntimeError("call kernel() first")
        return rdm1_from_pair_density(self.density)

    def make_rdm2(self) -> np.ndarray:
        """Spin-traced two-particle RDM (PySCF mcscf convention)."""
        if self.density is None:
            raise RuntimeError("call kernel() first")
        return rdm2_from_pair_density(self.density)

    def make_rdm12(self):
        """Return (dm1, dm2) in the PySCF mcscf convention."""
        if self.density is None:
            raise RuntimeError("call kernel() first")
        return rdm12_from_pair_density(self.density)

    def analyze(self, verbose: bool = True) -> dict:
        """Return and optionally print a compact analysis dictionary."""
        if self.density is None:
            raise RuntimeError("call kernel() first")
        n = np.real(self.density.n)
        info = {
            "method": self.name,
            "e_tot": self.e_tot,
            "ecore": self.problem.ecore,
            "norb": self.problem.norb,
            "npair": self.problem.npair,
            "n_occupation": n,
            "natural_orbital_occupation": 2.0 * n,
            "converged": self.converged,
        }
        if verbose:
            print("[pygeminal] %s" % self.name)
            print("  norb=%d  npair=%d  dim=%d" % (self.problem.norb, self.problem.npair, self.space.dim))
            print("  e_tot = %.12f  (ecore = %.12f)" % (self.e_tot, self.problem.ecore))
            print("  converged = %s" % self.converged)
            print("  natural orbital occupations (active):")
            print("   ", np.array2string(2.0 * n, precision=6, suppress_small=False))
        return info
