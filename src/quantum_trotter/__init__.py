"""Trotterised simulation of the transverse-field Ising model."""

from .exact import exact_evolve, exact_propagator
from .hamiltonian import ising_terms, tfim_hamiltonian
from .metrics import fidelity, norm_deviation, operator_error, phase_aligned_error, state_error
from .trotter import trotter_evolve, trotter_propagator

__all__ = [
    "exact_evolve",
    "exact_propagator",
    "fidelity",
    "ising_terms",
    "norm_deviation",
    "operator_error",
    "phase_aligned_error",
    "state_error",
    "tfim_hamiltonian",
    "trotter_evolve",
    "trotter_propagator",
]

__version__ = "0.1.0"
