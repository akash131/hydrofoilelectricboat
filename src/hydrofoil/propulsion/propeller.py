"""
Marine propeller model.

This module implements propeller thrust and torque characteristics
using standard propeller theory.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class PropellerConfig:
    """Propeller configuration."""

    diameter: float  # Propeller diameter [m]
    pitch: float  # Propeller pitch [m]
    num_blades: int = 3  # Number of blades
    blade_area_ratio: float = 0.5  # Expanded blade area ratio
    hub_diameter_ratio: float = 0.2  # Hub diameter / propeller diameter

    @property
    def pitch_ratio(self) -> float:
        """Pitch to diameter ratio."""
        return self.pitch / self.diameter


@dataclass
class PropellerState:
    """Current propeller state."""

    thrust: float  # Thrust force [N]
    torque: float  # Required torque [N·m]
    power: float  # Power absorbed [W]
    rpm: float  # Rotational speed [RPM]
    advance_ratio: float  # Advance ratio J
    efficiency: float  # Propulsive efficiency


class Propeller:
    """
    Marine propeller model.

    Uses Wageningen B-series approximations for thrust and torque
    coefficients.
    """

    RHO_WATER = 1025.0  # Water density [kg/m³]

    def __init__(self, config: PropellerConfig):
        """
        Initialize propeller model.

        Args:
            config: Propeller configuration parameters
        """
        self.config = config

        # Pre-compute coefficients for B-series approximation
        self._compute_coefficients()

    def _compute_coefficients(self) -> None:
        """Compute thrust and torque coefficient polynomials."""
        # Simplified Wageningen B-series coefficients
        # These are approximations for typical marine propellers
        P_D = self.config.pitch_ratio
        AE_A0 = self.config.blade_area_ratio
        Z = self.config.num_blades

        # Thrust coefficient: Kt = a0 + a1*J + a2*J²
        self._kt_coeffs = np.array([
            0.4 * AE_A0 * (0.7 + 0.3 * P_D),  # a0
            -0.3 * AE_A0,  # a1
            -0.15 * AE_A0,  # a2
        ])

        # Torque coefficient: Kq = b0 + b1*J + b2*J²
        self._kq_coeffs = np.array([
            0.05 * AE_A0 * (0.8 + 0.2 * P_D),  # b0
            -0.02 * AE_A0,  # b1
            -0.01 * AE_A0,  # b2
        ])

    def thrust_coefficient(self, J: float) -> float:
        """
        Calculate thrust coefficient Kt.

        Args:
            J: Advance ratio

        Returns:
            Thrust coefficient Kt
        """
        J = max(J, 0)
        Kt = self._kt_coeffs[0] + self._kt_coeffs[1] * J + self._kt_coeffs[2] * J**2
        return max(Kt, 0.0)

    def torque_coefficient(self, J: float) -> float:
        """
        Calculate torque coefficient Kq.

        Args:
            J: Advance ratio

        Returns:
            Torque coefficient Kq
        """
        J = max(J, 0)
        Kq = self._kq_coeffs[0] + self._kq_coeffs[1] * J + self._kq_coeffs[2] * J**2
        return max(Kq, 0.001)

    def calculate_performance(
        self,
        rpm: float,
        boat_speed: float,
        density: float = RHO_WATER,
    ) -> PropellerState:
        """
        Calculate propeller thrust and torque.

        Args:
            rpm: Propeller rotational speed [RPM]
            boat_speed: Boat forward speed [m/s]
            density: Water density [kg/m³]

        Returns:
            PropellerState object
        """
        D = self.config.diameter
        n = rpm / 60  # Revolutions per second

        if n < 0.1:
            return PropellerState(
                thrust=0.0,
                torque=0.0,
                power=0.0,
                rpm=rpm,
                advance_ratio=0.0,
                efficiency=0.0,
            )

        # Advance ratio
        J = boat_speed / (n * D) if n > 0 else 0.0
        J = max(J, 0.0)

        # Coefficients
        Kt = self.thrust_coefficient(J)
        Kq = self.torque_coefficient(J)

        # Thrust and torque
        thrust = Kt * density * n**2 * D**4
        torque = Kq * density * n**2 * D**5

        # Power absorbed
        omega = n * 2 * np.pi
        power = torque * omega

        # Open water efficiency
        if J > 0 and Kq > 0:
            efficiency = J * Kt / (2 * np.pi * Kq)
        else:
            efficiency = 0.0

        efficiency = min(efficiency, 0.8)  # Cap at realistic maximum

        return PropellerState(
            thrust=thrust,
            torque=torque,
            power=power,
            rpm=rpm,
            advance_ratio=J,
            efficiency=efficiency,
        )

    def required_rpm_for_thrust(
        self,
        thrust: float,
        boat_speed: float,
        density: float = RHO_WATER,
    ) -> float:
        """
        Calculate required RPM to achieve target thrust.

        Args:
            thrust: Desired thrust [N]
            boat_speed: Boat speed [m/s]
            density: Water density [kg/m³]

        Returns:
            Required RPM
        """
        D = self.config.diameter

        # Iterative solution
        rpm = 500  # Initial guess

        for _ in range(20):
            n = rpm / 60
            if n < 0.1:
                n = 0.1

            J = boat_speed / (n * D)
            Kt = self.thrust_coefficient(J)

            # Required n for this Kt
            if Kt > 0:
                n_required = np.sqrt(thrust / (Kt * density * D**4))
                rpm = n_required * 60
            else:
                rpm *= 1.5

            # Check convergence
            state = self.calculate_performance(rpm, boat_speed, density)
            if abs(state.thrust - thrust) < 0.01 * thrust:
                break

        return rpm

    def cavitation_check(
        self,
        rpm: float,
        boat_speed: float,
        depth: float,
        density: float = RHO_WATER,
    ) -> Tuple[bool, float]:
        """
        Check for propeller cavitation.

        Args:
            rpm: Propeller RPM
            boat_speed: Boat speed [m/s]
            depth: Propeller depth below surface [m]
            density: Water density [kg/m³]

        Returns:
            Tuple of (is_cavitating, cavitation_margin)
        """
        D = self.config.diameter
        n = rpm / 60

        # Tip speed
        tip_speed = np.pi * D * n

        # Local pressure at propeller
        P_atm = 101325  # Pa
        P_vapor = 2338  # Pa at 20°C
        g = 9.81

        P_local = P_atm + density * g * depth

        # Cavitation number
        sigma = (P_local - P_vapor) / (0.5 * density * tip_speed**2)

        # Critical cavitation number (empirical)
        sigma_crit = 0.5 + 0.3 * self.config.blade_area_ratio

        is_cavitating = sigma < sigma_crit
        margin = (sigma - sigma_crit) / sigma_crit

        return is_cavitating, margin


class SurfacePiercingPropeller(Propeller):
    """
    Surface-piercing propeller model.

    Modified characteristics for partially submerged operation,
    common in high-speed hydrofoil boats.
    """

    def __init__(self, config: PropellerConfig, immersion_ratio: float = 0.5):
        """
        Initialize surface-piercing propeller.

        Args:
            config: Propeller configuration
            immersion_ratio: Fraction of diameter submerged [0-1]
        """
        super().__init__(config)
        self.immersion_ratio = immersion_ratio

    def calculate_performance(
        self,
        rpm: float,
        boat_speed: float,
        density: float = Propeller.RHO_WATER,
    ) -> PropellerState:
        """Calculate performance with immersion correction."""
        # Get base performance
        state = super().calculate_performance(rpm, boat_speed, density)

        # Apply immersion correction
        # Thrust and torque reduce with partial immersion
        immersion_factor = self.immersion_ratio ** 0.7

        return PropellerState(
            thrust=state.thrust * immersion_factor,
            torque=state.torque * immersion_factor,
            power=state.power * immersion_factor,
            rpm=state.rpm,
            advance_ratio=state.advance_ratio,
            efficiency=state.efficiency * (0.8 + 0.2 * self.immersion_ratio),
        )
