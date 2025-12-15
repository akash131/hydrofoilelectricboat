"""Control systems for hydrofoil boats."""

from hydrofoil.control.pid import PIDController
from hydrofoil.control.flight import FlightController, FlightControllerConfig

__all__ = ["PIDController", "FlightController", "FlightControllerConfig"]
