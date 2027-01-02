"""Orbital optimization for the geminal/pCCD/DOCI solvers via PySCF drivers.

The class names ``*_CASCI`` and ``*_CASSCF`` follow PySCF's driver naming
(``casci.CASCI`` / ``mc1step.CASSCF``), not conventional CASCI/CASSCF
wavefunctions: the active-space CI solver is replaced by the named method
(APIG, DOCI, APSG, GVB-pp, SSG/RSSG, pCCD/AP1roG, VpCCD).  ``*_CASCI``
performs a fixed-orbital calculation (no orbital optimization) while
``*_CASSCF`` optimizes the orbitals.  For APSG, GVB-pp and SSG/RSSG, whose
literature definition includes orbital optimization, the optimized result is
labelled with the bare method name; for APIG, DOCI, pCCD/AP1roG and VpCCD it
is labelled ``OO-<method>``.  All orbital-optimization machinery
(gradients, approximate Hessian, micro/macro iterations, canonicalization,
chkfile) is PySCF's; this module only adapts the solvers to the minimal
fcisolver interface expected by mcscf::

    kernel(h1e, eri, norb, nelecas, ci0=None, ecore=0, **kwargs) -> (e, ci)
    make_rdm12(civec, norb, nelecas) -> (dm1, dm2)
    make_rdm1(civec, norb, nelecas) -> dm1
    make_rdm2(civec, norb, nelecas) -> dm2
    spin_square(civec, norb, nelecas) -> (0.0, 0.0)

The "ci vector" returned here is the normalized seniority-zero state vector
(of length binom(norb, npair)).  During the orbital-optimization micro iterations (PySCF CASSCF driver) the
previously converged geminal coefficient matrix is reused as a warm start and
only one start is used.
"""

from __future__ import annotations

import sys

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.mcscf import casci, mc1step

from .apig import APIG
from .apsg import APSG, density_from_coeffs, normalize_subspaces
from .gvb import GVBPP, normalize_gvb_subspaces
from .pairci import solve as solve_pairci
from .pccd import PCCD, VPCCD, effective_densities, normalize_orbitals
from .ssg import SSG, partition_key
from .core.hamiltonian import PairHamiltonian
from .core.pairspace import PairSpace
from .core.rdm import (
    pair_density,
    rdm12_from_pair_density,
    rdm1_from_pair_density,
    rdm2_from_pair_density,
)


def _npair_from_nelecas(nelecas) -> int:
    """Number of electron pairs from PySCF-style nelecas (int or (na, nb))."""
    if isinstance(nelecas, (int, np.integer)):
        nelec = int(nelecas)
    else:
        na, nb = int(nelecas[0]), int(nelecas[1])
        if na != nb:
            raise NotImplementedError(
                "APIG supports closed-shell singlets only (na == nb), got (%d, %d)"
                % (na, nb)
            )
        nelec = na + nb
    if nelec % 2 != 0:
        raise NotImplementedError("APIG requires an even electron number, got %d" % nelec)
    return nelec // 2


class APIGFCISolver:
    """FCI-like adapter of :class:`PyGeminal.APIG` for PySCF mcscf.

    Extra keyword arguments are forwarded to :class:`PyGeminal.APIG` (e.g.
    ``nstarts``, ``seed``, ``maxiter``, ``gtol``, ``c0``, ``apig_verbose``).
    """

    def __init__(self, mf_or_mol=None, **apig_kwargs):
        mol = getattr(mf_or_mol, "mol", None)
        if mol is None and hasattr(mf_or_mol, "nelectron"):
            mol = mf_or_mol
        self.mol = mol
        self.verbose = int(getattr(mf_or_mol, "verbose", getattr(mol, "verbose", 0)))
        self.stdout = getattr(mf_or_mol, "stdout", getattr(mol, "stdout", sys.stdout))

        # Attributes read/overwritten by PySCF mcscf.
        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.lindep = 1e-12
        self.nroots = 1
        self.converged = False

        self.apig_kwargs = dict(apig_kwargs)
        self.e_tot = None
        self.ci = None
        self.coeffs = None
        self.last_solver = None
        self._last_coeffs = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("APIG FCISolver: %s", self.apig_kwargs)

    def kernel(self, h1e, eri, norb, nelecas, ci0=None, ecore=0.0, verbose=None, **kwargs):
        """Solve the APIG problem for the active-space integrals h1e, eri."""
        norb = int(norb)
        npair = _npair_from_nelecas(nelecas)
        problem = PairHamiltonian.from_eri(
            np.asarray(h1e, dtype=np.float64), eri, npair=npair, ecore=float(ecore), check=False
        )

        opts = dict(self.apig_kwargs)
        inner_verbose = opts.pop("apig_verbose", False)
        opts.setdefault("verbose", inner_verbose)
        # Warm start from the previous geminal coefficients (the active MO basis
        # changes only slightly between mcscf micro iterations).
        if self._last_coeffs is not None and self._last_coeffs.shape == (norb, npair):
            opts["c0"] = self._last_coeffs
            opts["nstarts"] = 1

        solver = APIG(problem, **opts)
        solver.kernel()
        self.last_solver = solver
        self.coeffs = solver.coeffs
        self._last_coeffs = None if solver.coeffs is None else solver.coeffs.copy()
        self.e_tot = float(solver.e_tot)
        self.ci = solver.vec
        self.converged = bool(solver.converged)
        # Note: kwargs from mcscf (tol, max_memory, max_cycle, ...) are ignored
        # on purpose: max_cycle=ci_response_space must not shorten the APIG solve.
        return self.e_tot, self.ci

    def _density(self, civec, norb, nelecas):
        npair = _npair_from_nelecas(nelecas)
        space = PairSpace(int(norb), npair)
        vec = np.asarray(civec, dtype=np.float64).reshape(-1)
        return pair_density(space, vec)

    def make_rdm12(self, civec, norb, nelecas, reorder=True):
        """Spin-summed (dm1, dm2) in the convention expected by PySCF mcscf.

        ``reorder`` is accepted for API compatibility; the returned dm2 already
        corresponds to PySCF's reordered (energy-contraction) convention.
        """
        return rdm12_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm1(self, civec, norb, nelecas, reorder=True):
        return rdm1_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm2(self, civec, norb, nelecas, reorder=True):
        return rdm2_from_pair_density(self._density(civec, norb, nelecas))

    def spin_square(self, civec, norb, nelecas):
        # Seniority-zero closed-shell singlets have S = 0 exactly.
        return 0.0, 0.0


class CASCI(casci.CASCI):
    """Fixed-orbital APIG evaluated through PySCF's CASCI driver (wavefunction is APIG, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, **apig_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = APIGFCISolver(mf_or_mol, **apig_kwargs)


class CASSCF(mc1step.CASSCF):
    """Orbital-optimized APIG using PySCF's 1-step CASSCF driver (wavefunction is APIG, not a CASSCF wavefunction)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, frozen=None, **apig_kwargs):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = APIGFCISolver(mf_or_mol, **apig_kwargs)
        self.internal_rotation = True


class DOCIFCISolver:
    """FCI-like adapter of exact seniority-zero DOCI (``PyGeminal.pairci``).

    The CI object is the DOCI state vector in the pair-space basis of
    dimension ``C(norb, npair)``.  The eigenproblem is solved by
    :func:`PyGeminal.pairci.solve` (PySCF's Davidson solver); the previous
    eigenvector is reused as the Davidson initial guess between mcscf micro
    iterations.  Extra keyword arguments are forwarded to
    :func:`PyGeminal.pairci.solve` (e.g. ``tol``, ``max_cycle``,
    ``max_space``, ``tol_residual``).
    """

    def __init__(self, mf_or_mol=None, **pairci_kwargs):
        mol = getattr(mf_or_mol, "mol", None)
        if mol is None and hasattr(mf_or_mol, "nelectron"):
            mol = mf_or_mol
        self.mol = mol
        self.verbose = int(getattr(mf_or_mol, "verbose", getattr(mol, "verbose", 0)))
        self.stdout = getattr(mf_or_mol, "stdout", getattr(mol, "stdout", sys.stdout))

        # Attributes read/overwritten by PySCF mcscf.
        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.lindep = 1e-12
        self.nroots = 1
        self.converged = False

        self.pairci_kwargs = dict(pairci_kwargs)
        self.e_tot = None
        self.ci = None
        self.last_solver = None
        self._last_vec = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("DOCI FCISolver: %s", self.pairci_kwargs)

    def kernel(self, h1e, eri, norb, nelecas, ci0=None, ecore=0.0, verbose=None, **kwargs):
        """Solve the exact DOCI problem for the active-space integrals h1e, eri."""
        norb = int(norb)
        npair = _npair_from_nelecas(nelecas)
        problem = PairHamiltonian.from_eri(
            np.asarray(h1e, dtype=np.float64), eri, npair=npair, ecore=float(ecore), check=False
        )
        space = PairSpace(norb, npair)

        opts = dict(self.pairci_kwargs)
        inner_verbose = opts.pop("doci_verbose", opts.pop("pairci_verbose", False))
        opts.setdefault("verbose", int(bool(inner_verbose)))

        x0 = None
        if ci0 is not None:
            cand = np.asarray(ci0, dtype=np.float64).reshape(-1)
            if cand.shape == (space.dim,):
                x0 = cand
        if x0 is None and self._last_vec is not None and self._last_vec.shape == (space.dim,):
            x0 = self._last_vec
        opts.pop("x0", None)

        e_tot, vec, conv = solve_pairci(problem, space=space, x0=x0, **opts)
        self.last_solver = None
        self.e_tot = float(e_tot)
        self.ci = np.asarray(vec, dtype=np.float64).reshape(-1)
        self._last_vec = self.ci.copy()
        self.converged = bool(conv)
        return self.e_tot, self.ci

    def _density(self, civec, norb, nelecas):
        npair = _npair_from_nelecas(nelecas)
        space = PairSpace(int(norb), npair)
        vec = np.asarray(civec, dtype=np.float64).reshape(-1)
        return pair_density(space, vec)

    def make_rdm12(self, civec, norb, nelecas, reorder=True):
        return rdm12_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm1(self, civec, norb, nelecas, reorder=True):
        return rdm1_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm2(self, civec, norb, nelecas, reorder=True):
        return rdm2_from_pair_density(self._density(civec, norb, nelecas))

    def spin_square(self, civec, norb, nelecas):
        return 0.0, 0.0


class DOCI_CASCI(casci.CASCI):
    """Fixed-orbital DOCI evaluated through PySCF's CASCI driver (wavefunction is seniority-zero DOCI, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, **pairci_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = DOCIFCISolver(mf_or_mol, **pairci_kwargs)


class DOCI_CASSCF(mc1step.CASSCF):
    """Orbital-optimized DOCI using PySCF's 1-step CASSCF driver (wavefunction is seniority-zero DOCI, not CASSCF)."""

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        **pairci_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = DOCIFCISolver(mf_or_mol, **pairci_kwargs)
        self.internal_rotation = True


class APSGFCISolver:
    """FCI-like adapter of :class:`PyGeminal.APSG` for PySCF mcscf.

    The opaque CI object passed around by PySCF is the APSG coefficient
    matrix C of shape (norb, npair) (block-sparse with respect to the fixed
    geminal subspace partition).
    """

    _solver_cls = APSG
    _normalize_subspaces = staticmethod(normalize_subspaces)

    def __init__(self, mf_or_mol=None, subspaces=None, **apsg_kwargs):
        mol = getattr(mf_or_mol, "mol", None)
        if mol is None and hasattr(mf_or_mol, "nelectron"):
            mol = mf_or_mol
        self.mol = mol
        self.verbose = int(getattr(mf_or_mol, "verbose", getattr(mol, "verbose", 0)))
        self.stdout = getattr(mf_or_mol, "stdout", getattr(mol, "stdout", sys.stdout))

        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.lindep = 1e-12
        self.nroots = 1
        self.converged = False

        self.subspaces_arg = subspaces
        self.subspaces = None
        self.apsg_kwargs = dict(apsg_kwargs)
        self.e_tot = None
        self.ci = None
        self.coeffs = None
        self.last_solver = None
        self._last_coeffs = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("%s: %s", self.__class__.__name__, self.apsg_kwargs)

    def kernel(self, h1e, eri, norb, nelecas, ci0=None, ecore=0.0, verbose=None, **kwargs):
        """Solve the geminal problem for the active-space integrals h1e, eri."""
        norb = int(norb)
        npair = _npair_from_nelecas(nelecas)
        problem = PairHamiltonian.from_eri(
            np.asarray(h1e, dtype=np.float64), eri, npair=npair, ecore=float(ecore), check=False
        )
        subspaces = self._normalize_subspaces(norb, npair, self.subspaces_arg)

        opts = dict(self.apsg_kwargs)
        inner_verbose = opts.pop("apsg_verbose", False)
        opts.setdefault("verbose", inner_verbose)
        # Warm start from the previous geminal coefficients in the current
        # (possibly slightly rotated) active MO basis.
        if self._last_coeffs is not None and self._last_coeffs.shape == (norb, npair):
            opts["c0"] = self._last_coeffs

        solver = self._solver_cls(problem, subspaces=subspaces, **opts)
        solver.kernel()
        self.last_solver = solver
        self.subspaces = solver.subspaces
        self.coeffs = solver.coeffs.copy()
        self._last_coeffs = solver.coeffs.copy()
        self.e_tot = float(solver.e_tot)
        self.ci = solver.coeffs.copy()
        self.converged = bool(solver.converged)
        return self.e_tot, self.ci

    def _density(self, civec, norb, nelecas):
        npair = _npair_from_nelecas(nelecas)
        C = np.asarray(civec, dtype=np.float64).reshape(int(norb), npair)
        subspaces = self.subspaces
        if subspaces is None:
            subspaces = self._normalize_subspaces(int(norb), npair, self.subspaces_arg)
        return density_from_coeffs(subspaces, C)

    def make_rdm12(self, civec, norb, nelecas, reorder=True):
        return rdm12_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm1(self, civec, norb, nelecas, reorder=True):
        return rdm1_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm2(self, civec, norb, nelecas, reorder=True):
        return rdm2_from_pair_density(self._density(civec, norb, nelecas))

    def spin_square(self, civec, norb, nelecas):
        return 0.0, 0.0


class APSG_CASCI(casci.CASCI):
    """Fixed-orbital APSG evaluated through PySCF's CASCI driver (wavefunction is APSG, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, subspaces=None, **apsg_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = APSGFCISolver(mf_or_mol, subspaces=subspaces, **apsg_kwargs)


class APSG_CASSCF(mc1step.CASSCF):
    """Orbital-optimized APSG using PySCF's 1-step CASSCF driver (wavefunction is APSG, not a CASSCF wavefunction)."""

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        subspaces=None,
        **apsg_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = APSGFCISolver(mf_or_mol, subspaces=subspaces, **apsg_kwargs)
        self.internal_rotation = True


class GVBPPFCISolver(APSGFCISolver):
    """FCI-like adapter of :class:`PyGeminal.GVBPP` for PySCF mcscf."""

    _solver_cls = GVBPP
    _normalize_subspaces = staticmethod(normalize_gvb_subspaces)


class GVBPP_CASCI(casci.CASCI):
    """Fixed-orbital GVB-pp evaluated through PySCF's CASCI driver (wavefunction is GVB-pp, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, subspaces=None, **gvb_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = GVBPPFCISolver(mf_or_mol, subspaces=subspaces, **gvb_kwargs)


class GVBPP_CASSCF(mc1step.CASSCF):
    """Orbital-optimized GVB-pp using PySCF's 1-step CASSCF driver (wavefunction is GVB-pp, not a CASSCF wavefunction)."""

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        subspaces=None,
        **gvb_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = GVBPPFCISolver(mf_or_mol, subspaces=subspaces, **gvb_kwargs)
        self.internal_rotation = True


class SSGFCISolver(APSGFCISolver):
    """FCI-like adapter of :class:`PyGeminal.SSG` for PySCF mcscf/CASCI."""

    _solver_cls = SSG
    _normalize_subspaces = staticmethod(normalize_subspaces)


class SSG_CASCI(casci.CASCI):
    """Fixed-orbital RSSG/SSG evaluated through PySCF's CASCI driver (wavefunction is RSSG/SSG, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, subspaces=None, **ssg_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = SSGFCISolver(mf_or_mol, subspaces=subspaces, **ssg_kwargs)
        self.canonicalization = False


class SSG_CASSCF(mc1step.CASSCF):
    """Orbital-optimized RSSG/SSG using PySCF's 1-step CASSCF driver and subspace moves.

    The wavefunction is RSSG/SSG, not a CASSCF wavefunction.  The inner PySCF
    1-step CASSCF driver optimizes the orbitals for a fixed geminal subspace
    partition (using ``SSGFCISolver`` with ``optimize_subspaces=False``).
    After each orbital-optimization run, a fixed-orbital SSG subspace search
    at the optimized MOs tries single-orbital moves between geminals; if a
    move lowers the energy, the partition is updated and the orbital
    optimization is restarted from the previous MOs until no subspace move
    improves the energy.
    """

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        subspaces=None,
        max_subspace_cycle: int = 20,
        move_tol: float = 1e-8,
        ssg_verbose: bool = False,
        **ssg_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        inner_kwargs = dict(ssg_kwargs)
        inner_kwargs["optimize_subspaces"] = False
        self.fcisolver = SSGFCISolver(mf_or_mol, subspaces=subspaces, **inner_kwargs)
        self.internal_rotation = True
        self.canonicalization = False
        self.max_subspace_cycle = int(max_subspace_cycle)
        self.move_tol = float(move_tol)
        self.ssg_verbose = bool(ssg_verbose)
        self.subspace_history = []
        self.subspace_converged = False

    def kernel(self, mo_coeff=None, ci0=None, callback=None):
        self.subspace_history = []
        self.subspace_converged = False
        result = mc1step.CASSCF.kernel(self, mo_coeff=mo_coeff, ci0=ci0, callback=callback)
        if self.max_subspace_cycle <= 0:
            self.subspace_converged = True
            return result

        from .integrals import active_space_integrals

        outer_kwargs = {}
        for key in ("max_cycle", "tol", "damping"):
            if key in self.fcisolver.apsg_kwargs:
                outer_kwargs[key] = self.fcisolver.apsg_kwargs[key]

        for cycle in range(1, self.max_subspace_cycle + 1):
            cur_subs = self.fcisolver.subspaces
            if cur_subs is None:
                cur_subs = normalize_subspaces(
                    self.ncas,
                    _npair_from_nelecas(self.nelecas),
                    self.fcisolver.subspaces_arg,
                )
            npair = _npair_from_nelecas(self.nelecas)
            problem, _ = active_space_integrals(
                self._scf,
                ncas=self.ncas,
                nelecas=2 * npair,
                ncore=self.ncore,
                mo_coeff=self.mo_coeff,
            )
            ssg = SSG(
                problem,
                subspaces=cur_subs,
                c0=self.ci,
                optimize_subspaces=True,
                move_tol=self.move_tol,
                verbose=self.ssg_verbose,
                **outer_kwargs,
            )
            ssg.kernel()
            new_subs = ssg.subspaces
            if (
                partition_key(new_subs) == partition_key(cur_subs)
                or ssg.e_tot >= self.e_tot - self.move_tol
            ):
                self.subspace_converged = True
                break

            self.subspace_history.append(
                {
                    "cycle": cycle,
                    "from_subspaces": cur_subs,
                    "to_subspaces": new_subs,
                    "e_casscf_before": float(self.e_tot),
                    "e_fixed_after": float(ssg.e_tot),
                    "moves": list(ssg.move_history),
                }
            )
            self.fcisolver.subspaces_arg = new_subs
            self.fcisolver.subspaces = new_subs
            self.fcisolver._last_coeffs = ssg.coeffs.copy()
            self.ci = ssg.coeffs.copy()
            result = mc1step.CASSCF.kernel(
                self,
                mo_coeff=self.mo_coeff,
                ci0=ssg.coeffs.copy(),
                callback=callback,
            )
        return result


class PCCDFCISolver:
    """FCI-like adapter of projected pCCD (:class:`PyGeminal.pccd.PCCD`).

    The CI vector stores the amplitudes and the Lagrange multipliers as a
    flattened array [t.ravel(), lambda.ravel()].  ``make_rdm12`` returns the
    effective (relaxed) density matrices of the pCCD Lagrangian, which give
    the exact orbital gradient for the vOO-pCCD orbital optimization when
    the solver is used inside :class:`PCCD_CASSCF`.
    """

    def __init__(self, mf_or_mol=None, occ_orbitals=None, **pccd_kwargs):
        mol = getattr(mf_or_mol, "mol", None)
        if mol is None and hasattr(mf_or_mol, "nelectron"):
            mol = mf_or_mol
        self.mol = mol
        self.verbose = int(getattr(mf_or_mol, "verbose", getattr(mol, "verbose", 0)))
        self.stdout = getattr(mf_or_mol, "stdout", getattr(mol, "stdout", sys.stdout))

        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.lindep = 1e-12
        self.nroots = 1
        self.converged = False

        self.occ_orbitals = occ_orbitals
        self.pccd_kwargs = dict(pccd_kwargs)
        self.e_tot = None
        self.ci = None
        self.last_solver = None
        self._last_t = None
        self._dm1 = None
        self._dm2 = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("pCCD FCISolver: %s", self.pccd_kwargs)

    def _n_pairs(self, norb, nelecas):
        return _npair_from_nelecas(nelecas)

    def _t_from_ci(self, ci0, norb, npair):
        if ci0 is None:
            return None
        arr = np.asarray(ci0, dtype=np.float64)
        V = int(norb) - npair
        dim = V * npair
        if dim == 0:
            return np.zeros((0, npair), dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape == (V, npair):
                return arr.copy()
            if arr.shape == (int(norb), npair):
                occ, virt = normalize_orbitals(int(norb), npair, self.occ_orbitals)
                return arr[np.ix_(virt, occ)].copy()
        flat = arr.reshape(-1)
        if flat.size >= dim and flat.size in (dim, 2 * dim):
            return flat[:dim].reshape(V, npair).copy()
        if flat.size == dim:
            return flat.reshape(V, npair).copy()
        return None

    def _unpack_ci(self, civec, norb, nelecas):
        npair = self._n_pairs(norb, nelecas)
        V = int(norb) - npair
        dim = V * npair
        if civec is not None:
            arr = np.asarray(civec, dtype=np.float64).reshape(-1)
            if arr.size == 2 * dim:
                return (
                    arr[:dim].reshape(V, npair).copy(),
                    arr[dim:].reshape(V, npair).copy(),
                )
        solver = self.last_solver
        if solver is None:
            raise RuntimeError("call kernel() before requesting density matrices")
        t = solver.t if solver.t is not None else np.zeros((V, npair))
        lam = solver.lam if solver.lam is not None else np.zeros((V, npair))
        return t.copy(), lam.copy()

    def kernel(self, h1e, eri, norb, nelecas, ci0=None, ecore=0.0, verbose=None, **kwargs):
        """Solve pCCD and its lambda equations for the active-space integrals."""
        norb = int(norb)
        npair = self._n_pairs(norb, nelecas)
        problem = PairHamiltonian.from_eri(
            np.asarray(h1e, dtype=np.float64), eri, npair=npair,
            ecore=float(ecore), check=False,
        )
        opts = dict(self.pccd_kwargs)
        inner_verbose = opts.pop("pccd_verbose", False)
        opts.setdefault("verbose", inner_verbose)
        # effective (relaxed) densities need the Lagrange multipliers
        opts["solve_lambda"] = True
        t0 = self._t_from_ci(ci0, norb, npair)
        if t0 is None and self._last_t is not None:
            V = norb - npair
            if np.shape(self._last_t) == (V, npair):
                t0 = self._last_t.copy()
        if t0 is not None:
            opts["c0"] = t0
        solver = PCCD(problem, occ_orbitals=self.occ_orbitals, **opts)
        solver.kernel()
        self.last_solver = solver
        self._last_t = None if solver.t is None else solver.t.copy()
        self.e_tot = float(solver.e_tot)
        V = norb - npair
        t = solver.t if solver.t is not None else np.zeros((V, npair))
        lam = solver.lam if solver.lam is not None else np.zeros_like(t)
        self.ci = np.concatenate([t.ravel(), lam.ravel()])
        self._dm1 = None if solver.dm1 is None else solver.dm1.copy()
        self._dm2 = None if solver.dm2 is None else solver.dm2.copy()
        self.converged = bool(solver.converged)
        if self._dm1 is None:
            self._dm1, self._dm2 = effective_densities(
                solver.problem, t, lam, self.occ_orbitals
            )
        return self.e_tot, self.ci

    def make_rdm12(self, civec, norb, nelecas, reorder=True):
        """Return the effective (relaxed) density matrices (dm1, dm2)."""
        solver = self.last_solver
        if solver is None:
            raise RuntimeError("call kernel() before make_rdm12()")
        if civec is not None and self.ci is not None:
            arr = np.asarray(civec, dtype=np.float64).reshape(-1)
            if arr.size == self.ci.size and np.array_equal(arr, self.ci):
                if self._dm1 is not None and self._dm2 is not None:
                    return self._dm1.copy(), self._dm2.copy()
        t, lam = self._unpack_ci(civec, norb, nelecas)
        return effective_densities(solver.problem, t, lam, self.occ_orbitals)

    def make_rdm1(self, civec, norb, nelecas, reorder=True):
        return self.make_rdm12(civec, norb, nelecas, reorder=reorder)[0]

    def make_rdm2(self, civec, norb, nelecas, reorder=True):
        return self.make_rdm12(civec, norb, nelecas, reorder=reorder)[1]

    def spin_square(self, civec, norb, nelecas):
        return 0.0, 0.0


class PCCD_CASCI(casci.CASCI):
    """Fixed-orbital projected pCCD evaluated through PySCF's CASCI driver (wavefunction is pCCD/AP1roG, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, occ_orbitals=None, **pccd_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = PCCDFCISolver(
            mf_or_mol, occ_orbitals=occ_orbitals, **pccd_kwargs
        )
        self.canonicalization = False


class PCCD_CASSCF(mc1step.CASSCF):
    """Variational orbital-optimized projected pCCD (vOO-pCCD).

    The wavefunction is projected pCCD/AP1roG, not a CASSCF wavefunction.
    The orbital rotations are optimized with PySCF's 1-step CASSCF driver
    machinery using the effective (relaxed) pCCD densities from
    :class:`PCCDFCISolver`.
    """

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        occ_orbitals=None,
        **pccd_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = PCCDFCISolver(
            mf_or_mol, occ_orbitals=occ_orbitals, **pccd_kwargs
        )
        self.internal_rotation = True
        self.canonicalization = False


class VPCCDFCISolver:
    """FCI-like adapter of variational pCCD (:class:`PyGeminal.pccd.VPCCD`).

    The CI object is the normalized seniority-zero state vector in the pair
    space (as for APIG); ``make_rdm12`` returns the physical RDMs of this
    wavefunction.  Intended for small active spaces.
    """

    def __init__(self, mf_or_mol=None, occ_orbitals=None, **vpccd_kwargs):
        mol = getattr(mf_or_mol, "mol", None)
        if mol is None and hasattr(mf_or_mol, "nelectron"):
            mol = mf_or_mol
        self.mol = mol
        self.verbose = int(getattr(mf_or_mol, "verbose", getattr(mol, "verbose", 0)))
        self.stdout = getattr(mf_or_mol, "stdout", getattr(mol, "stdout", sys.stdout))

        self.max_cycle = 50
        self.conv_tol = 1e-8
        self.lindep = 1e-12
        self.nroots = 1
        self.converged = False

        self.occ_orbitals = occ_orbitals
        self.vpccd_kwargs = dict(vpccd_kwargs)
        self.e_tot = None
        self.ci = None
        self.last_solver = None
        self._last_t = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("VpCCD FCISolver: %s", self.vpccd_kwargs)

    def kernel(self, h1e, eri, norb, nelecas, ci0=None, ecore=0.0, verbose=None, **kwargs):
        norb = int(norb)
        npair = _npair_from_nelecas(nelecas)
        problem = PairHamiltonian.from_eri(
            np.asarray(h1e, dtype=np.float64), eri, npair=npair,
            ecore=float(ecore), check=False,
        )
        opts = dict(self.vpccd_kwargs)
        inner_verbose = opts.pop("vpccd_verbose", opts.pop("pccd_verbose", False))
        opts.setdefault("verbose", inner_verbose)
        V = norb - npair
        if self._last_t is not None and np.shape(self._last_t) == (V, npair):
            opts["c0"] = self._last_t.copy()
        solver = VPCCD(problem, occ_orbitals=self.occ_orbitals, **opts)
        solver.kernel()
        self.last_solver = solver
        self._last_t = None if solver.t is None else solver.t.copy()
        self.e_tot = float(solver.e_tot)
        self.ci = solver.vec.copy()
        self.converged = bool(solver.converged)
        return self.e_tot, self.ci

    def _density(self, civec, norb, nelecas):
        npair = _npair_from_nelecas(nelecas)
        space = PairSpace(int(norb), npair)
        vec = None
        if civec is not None:
            cand = np.asarray(civec, dtype=np.float64).reshape(-1)
            if cand.size == space.dim:
                vec = cand
        if vec is None:
            if self.last_solver is None:
                raise RuntimeError("call kernel() before make_rdm12()")
            vec = self.last_solver.vec
        return pair_density(space, vec)

    def make_rdm12(self, civec, norb, nelecas, reorder=True):
        return rdm12_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm1(self, civec, norb, nelecas, reorder=True):
        return rdm1_from_pair_density(self._density(civec, norb, nelecas))

    def make_rdm2(self, civec, norb, nelecas, reorder=True):
        return rdm2_from_pair_density(self._density(civec, norb, nelecas))

    def spin_square(self, civec, norb, nelecas):
        return 0.0, 0.0


class VPCCD_CASCI(casci.CASCI):
    """Fixed-orbital variational pCCD evaluated through PySCF's CASCI driver (wavefunction is VpCCD, not full CASCI)."""

    def __init__(self, mf_or_mol, ncas, nelecas, ncore=None, occ_orbitals=None, **vpccd_kwargs):
        casci.CASCI.__init__(self, mf_or_mol, ncas, nelecas, ncore)
        self.fcisolver = VPCCDFCISolver(
            mf_or_mol, occ_orbitals=occ_orbitals, **vpccd_kwargs
        )
        self.canonicalization = False


class VPCCD_CASSCF(mc1step.CASSCF):
    """Orbital-optimized VpCCD using PySCF's 1-step CASSCF driver (wavefunction is VpCCD, not CASSCF)."""

    def __init__(
        self,
        mf_or_mol,
        ncas,
        nelecas,
        ncore=None,
        frozen=None,
        occ_orbitals=None,
        **vpccd_kwargs,
    ):
        mc1step.CASSCF.__init__(self, mf_or_mol, ncas, nelecas, ncore, frozen)
        self.fcisolver = VPCCDFCISolver(
            mf_or_mol, occ_orbitals=occ_orbitals, **vpccd_kwargs
        )
        self.internal_rotation = True
        self.canonicalization = False
