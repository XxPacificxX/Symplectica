"""Symplectica: a research testbed for N-body integrators (import name: nbody)."""

from .integrators import INTEGRATORS, ORDER, SYMPLECTIC
from .physics import accelerations, angular_momentum, linear_momentum, total_energy
from .scenarios import System
from .simulate import Result, run

__all__ = ["INTEGRATORS", "ORDER", "SYMPLECTIC", "accelerations", "angular_momentum",
           "linear_momentum", "total_energy", "System", "Result", "run"]
__version__ = "0.4.1"
