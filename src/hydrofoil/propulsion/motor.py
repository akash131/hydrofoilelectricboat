"""
Electric motor model for marine propulsion.

This module implements a permanent magnet synchronous motor (PMSM)
model including:
- Torque-speed characteristics
- Efficiency mapping
- Thermal limits
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class MotorConfig:
    """Electric motor configuration."""

    max_power: float  # Maximum power [W]
    max_torque: float  # Maximum torque [N·m]
    max_rpm: float  # Maximum speed [RPM]
    nominal_voltage: float  # Nominal voltage [V]
    peak_efficiency: float = 0.95  # Peak efficiency
    torque_constant: float = 0.5  # Torque constant Kt [N·m/A]
    resistance: float = 0.1  # Winding resistance [Ω]
    inductance: float = 0.001  # Winding inductance [H]
    inertia: float = 0.01  # Rotor inertia [kg·m²]
    thermal_time_constant: float = 300.0  # Thermal time constant [s]
    max_temperature: float = 120.0  # Maximum winding temperature [°C]


@dataclass
class MotorState:
    """Current motor state."""

    rpm: float  # Rotational speed [RPM]
    torque: float  # Output torque [N·m]
    power_mechanical: float  # Mechanical power output [W]
    power_electrical: float  # Electrical power input [W]
    efficiency: float  # Current efficiency
    current: float  # Motor current [A]
    temperature: float  # Winding temperature [°C]


class ElectricMotor:
    """
    Permanent magnet synchronous motor model.

    Models motor torque-speed characteristics and efficiency
    for marine electric propulsion.
    """

    def __init__(self, config: MotorConfig):
        """
        Initialize motor model.

        Args:
            config: Motor configuration parameters
        """
        self.config = config

        # Derived parameters
        self.max_angular_velocity = config.max_rpm * 2 * np.pi / 60  # rad/s
        self.kv = 60 / (2 * np.pi * config.torque_constant)  # Motor velocity constant

        # State
        self._rpm = 0.0
        self._temperature = 25.0

        # Build efficiency map
        self._build_efficiency_map()

    def _build_efficiency_map(self) -> None:
        """Build motor efficiency map for interpolation."""
        # Create grid of operating points
        rpm_points = np.linspace(0, self.config.max_rpm, 20)
        torque_points = np.linspace(0, self.config.max_torque, 20)

        self._rpm_grid = rpm_points
        self._torque_grid = torque_points
        self._efficiency_map = np.zeros((len(rpm_points), len(torque_points)))

        for i, rpm in enumerate(rpm_points):
            for j, torque in enumerate(torque_points):
                self._efficiency_map[i, j] = self._calculate_efficiency(rpm, torque)

    def _calculate_efficiency(self, rpm: float, torque: float) -> float:
        """
        Calculate motor efficiency at operating point.

        Based on loss model: copper losses, iron losses, mechanical losses.
        """
        if rpm < 1 or torque < 0.01:
            return 0.0

        omega = rpm * 2 * np.pi / 60
        power_out = torque * omega

        if power_out <= 0:
            return 0.0

        # Current for this torque
        current = torque / self.config.torque_constant

        # Copper losses (I²R)
        copper_loss = current**2 * self.config.resistance

        # Iron losses (proportional to speed squared)
        iron_loss = 0.01 * self.config.max_power * (rpm / self.config.max_rpm) ** 2

        # Mechanical losses (friction, windage)
        mech_loss = 0.005 * self.config.max_power * (rpm / self.config.max_rpm)

        # Total losses
        total_loss = copper_loss + iron_loss + mech_loss

        # Efficiency
        power_in = power_out + total_loss
        efficiency = power_out / power_in if power_in > 0 else 0.0

        return min(efficiency, self.config.peak_efficiency)

    def get_efficiency(self, rpm: float, torque: float) -> float:
        """
        Get motor efficiency at operating point.

        Args:
            rpm: Motor speed [RPM]
            torque: Output torque [N·m]

        Returns:
            Efficiency [0-1]
        """
        # Interpolate from efficiency map
        rpm_idx = np.interp(rpm, self._rpm_grid, np.arange(len(self._rpm_grid)))
        torque_idx = np.interp(torque, self._torque_grid, np.arange(len(self._torque_grid)))

        # Bilinear interpolation
        i0, i1 = int(rpm_idx), min(int(rpm_idx) + 1, len(self._rpm_grid) - 1)
        j0, j1 = int(torque_idx), min(int(torque_idx) + 1, len(self._torque_grid) - 1)

        # Interpolation weights
        wi = rpm_idx - i0
        wj = torque_idx - j0

        # Interpolate
        eff = (
            (1 - wi) * (1 - wj) * self._efficiency_map[i0, j0]
            + wi * (1 - wj) * self._efficiency_map[i1, j0]
            + (1 - wi) * wj * self._efficiency_map[i0, j1]
            + wi * wj * self._efficiency_map[i1, j1]
        )

        return max(eff, 0.0)

    def compute_torque(
        self, throttle: float, rpm: float, voltage: float
    ) -> MotorState:
        """
        Compute motor output for given throttle command.

        Args:
            throttle: Throttle command [0-1]
            rpm: Current motor speed [RPM]
            voltage: Available battery voltage [V]

        Returns:
            MotorState object
        """
        throttle = np.clip(throttle, 0.0, 1.0)
        rpm = max(rpm, 0)

        # Back-EMF
        omega = rpm * 2 * np.pi / 60
        back_emf = omega / self.kv * 60 / (2 * np.pi)

        # Available voltage for torque production
        v_available = throttle * voltage - back_emf

        if v_available <= 0:
            # Motor at or above no-load speed
            return MotorState(
                rpm=rpm,
                torque=0.0,
                power_mechanical=0.0,
                power_electrical=0.0,
                efficiency=0.0,
                current=0.0,
                temperature=self._temperature,
            )

        # Current (simplified model)
        current = v_available / self.config.resistance
        current = min(current, self.config.max_power / voltage)  # Power limit

        # Torque
        torque = current * self.config.torque_constant
        torque = min(torque, self.config.max_torque)

        # Power
        power_mechanical = torque * omega
        efficiency = self.get_efficiency(rpm, torque)
        power_electrical = power_mechanical / efficiency if efficiency > 0 else 0

        return MotorState(
            rpm=rpm,
            torque=torque,
            power_mechanical=power_mechanical,
            power_electrical=power_electrical,
            efficiency=efficiency,
            current=current,
            temperature=self._temperature,
        )

    def max_torque_at_speed(self, rpm: float, voltage: float) -> float:
        """
        Get maximum available torque at given speed.

        Args:
            rpm: Motor speed [RPM]
            voltage: Battery voltage [V]

        Returns:
            Maximum torque [N·m]
        """
        omega = rpm * 2 * np.pi / 60

        # Voltage limit (back-EMF constraint)
        back_emf = omega / self.kv * 60 / (2 * np.pi)
        v_available = voltage - back_emf

        if v_available <= 0:
            return 0.0

        # Current-limited torque
        i_max = v_available / self.config.resistance
        torque_voltage_limited = i_max * self.config.torque_constant

        # Power-limited torque
        if omega > 0:
            torque_power_limited = self.config.max_power / omega
        else:
            torque_power_limited = self.config.max_torque

        return min(torque_voltage_limited, torque_power_limited, self.config.max_torque)

    def update_temperature(self, current: float, dt: float, ambient: float = 25.0) -> None:
        """
        Update motor temperature.

        Args:
            current: Motor current [A]
            dt: Time step [s]
            ambient: Ambient temperature [°C]
        """
        # Heat generated (simplified)
        heat_rate = current**2 * self.config.resistance

        # Thermal model (first-order)
        tau = self.config.thermal_time_constant
        t_steady = ambient + heat_rate * tau / 100  # Simplified steady-state

        self._temperature += (t_steady - self._temperature) * dt / tau

    @property
    def temperature(self) -> float:
        """Current winding temperature [°C]."""
        return self._temperature

    @property
    def is_overheating(self) -> bool:
        """Check if motor is overheating."""
        return self._temperature > self.config.max_temperature
