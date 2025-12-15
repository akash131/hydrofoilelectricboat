"""
Hydrofoil Electric Boat Simulator

A comprehensive simulation package for hydrofoil electric boats including
physics modeling, electric propulsion, and flight control systems.
"""

from hydrofoil.boat import HydrofoilBoat
from hydrofoil.simulation import Simulation, SimulationResults
from hydrofoil.config import Config

__version__ = "0.1.0"
__all__ = ["HydrofoilBoat", "Simulation", "SimulationResults", "Config"]
