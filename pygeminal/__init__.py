"""pygeminal: geminal-based electronic structure methods on top of PySCF."""

from .core import (
    PairDensity,
    PairHamiltonian,
    PairSpace,
    add_transitions,
    clear_caches,
    energy_from_pair_density,
    pair_density,
    rdm12_from_pair_density,
    rdm1_from_pair_density,
    rdm2_from_pair_density,
    swap_transitions,
)
from .apig import APIG, apig_vector
from .apsg import APSG
from .gvb import GVBPP
from .ssg import SSG
from .integrals import stable_rhf
from .runtime import Timer, configure_runtime
from . import detsrtingci, pairci, pccd, read_gamess_data
from .pccd import PCCD, VPCCD
from .detsrtingci import (
    ab_to_det_string,
    build_fci_matrices,
    ci_from_det_strings,
    det_address,
    det_string_to_ab,
    determinant_energy,
    enumerate_det_strings,
    load_det_strings,
)
from .read_gamess_data import load_gamess_system, read_gamess_dat, read_gamess_vec

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "APIG",
    "APSG",
    "GVBPP",
    "SSG",
    "PCCD",
    "VPCCD",
    "apig_vector",
    "stable_rhf",
    "Timer",
    "configure_runtime",
    "pairci",
    "pccd",
    "detsrtingci",
    "read_gamess_data",
    "ab_to_det_string",
    "build_fci_matrices",
    "ci_from_det_strings",
    "det_address",
    "det_string_to_ab",
    "determinant_energy",
    "enumerate_det_strings",
    "load_det_strings",
    "load_gamess_system",
    "read_gamess_dat",
    "read_gamess_vec",
    "PairHamiltonian",
    "PairSpace",
    "PairDensity",
    "add_transitions",
    "swap_transitions",
    "clear_caches",
    "pair_density",
    "rdm1_from_pair_density",
    "rdm2_from_pair_density",
    "rdm12_from_pair_density",
    "energy_from_pair_density",
]


def __getattr__(name):
    # Lazy exports for the PySCF-backed mcscf wrappers so that importing the
    # pure NumPy/SciPy core does not require PySCF.
    if name in (
        "APIGFCISolver",
        "CASCI",
        "CASSCF",
        "DOCIFCISolver",
        "DOCI_CASCI",
        "DOCI_CASSCF",
        "APSGFCISolver",
        "APSG_CASCI",
        "APSG_CASSCF",
        "GVBPPFCISolver",
        "GVBPP_CASCI",
        "GVBPP_CASSCF",
        "SSGFCISolver",
        "SSG_CASCI",
        "SSG_CASSCF",
        "PCCDFCISolver",
        "PCCD_CASCI",
        "PCCD_CASSCF",
        "VPCCDFCISolver",
        "VPCCD_CASCI",
        "VPCCD_CASSCF",
        "mcscf",
    ):
        import importlib

        mod = importlib.import_module(".mcscf", __name__)
        return mod if name == "mcscf" else getattr(mod, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
