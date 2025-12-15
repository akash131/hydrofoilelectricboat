"""
Battery model for electric boat propulsion.

This module implements a lithium-ion battery pack model including:
- State of charge tracking
- Voltage-current characteristics
- Temperature effects
- Internal resistance and voltage sag
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class BatteryConfig:
    """Battery pack configuration."""

    capacity_ah: float  # Nominal capacity [Ah]
    nominal_voltage: float  # Nominal voltage [V]
    cells_series: int  # Number of cells in series
    cells_parallel: int  # Number of cells in parallel
    internal_resistance: float = 0.05  # Internal resistance [Ω]
    max_discharge_rate: float = 3.0  # Maximum C-rate
    max_charge_rate: float = 1.0  # Maximum charge C-rate
    min_voltage_per_cell: float = 3.0  # Minimum cell voltage [V]
    max_voltage_per_cell: float = 4.2  # Maximum cell voltage [V]
    thermal_mass: float = 5000.0  # Thermal mass [J/K]
    thermal_resistance: float = 0.5  # Thermal resistance to ambient [K/W]


@dataclass
class BatteryState:
    """Current battery state."""

    soc: float  # State of charge [0-1]
    voltage: float  # Terminal voltage [V]
    current: float  # Discharge current [A] (positive = discharge)
    temperature: float  # Battery temperature [°C]
    power: float  # Power output [W]
    energy_remaining: float  # Remaining energy [Wh]


class Battery:
    """
    Lithium-ion battery pack model.

    Models battery voltage, current, and thermal behavior
    for electric boat propulsion systems.
    """

    def __init__(self, config: BatteryConfig):
        """
        Initialize battery model.

        Args:
            config: Battery configuration parameters
        """
        self.config = config

        # Derived parameters
        self.energy_capacity = config.capacity_ah * config.nominal_voltage  # Wh
        self.max_current = config.capacity_ah * config.max_discharge_rate

        # State variables
        self._soc = 1.0  # Start fully charged
        self._temperature = 25.0  # Ambient temperature

        # OCV-SOC lookup (typical Li-ion)
        self._soc_points = np.array([0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
        self._ocv_points = np.array([3.0, 3.3, 3.5, 3.65, 3.75, 3.9, 4.05, 4.2])

    def get_state(self, current: float = 0.0) -> BatteryState:
        """
        Get current battery state.

        Args:
            current: Requested discharge current [A]

        Returns:
            BatteryState object
        """
        voltage = self.terminal_voltage(current)
        power = voltage * current
        energy_remaining = self._soc * self.energy_capacity

        return BatteryState(
            soc=self._soc,
            voltage=voltage,
            current=current,
            temperature=self._temperature,
            power=power,
            energy_remaining=energy_remaining,
        )

    def open_circuit_voltage(self) -> float:
        """
        Calculate open circuit voltage based on SOC.

        Returns:
            Open circuit voltage [V]
        """
        # Interpolate OCV from SOC
        ocv_per_cell = np.interp(self._soc, self._soc_points, self._ocv_points)
        return ocv_per_cell * self.config.cells_series

    def terminal_voltage(self, current: float) -> float:
        """
        Calculate terminal voltage under load.

        Args:
            current: Discharge current [A] (positive = discharge)

        Returns:
            Terminal voltage [V]
        """
        ocv = self.open_circuit_voltage()

        # Temperature-dependent internal resistance
        temp_factor = 1.0 + 0.01 * (25 - self._temperature)  # Higher R when cold
        r_int = self.config.internal_resistance * temp_factor

        # Voltage drop due to internal resistance
        voltage = ocv - current * r_int

        # Limit to min/max cell voltages
        min_voltage = self.config.min_voltage_per_cell * self.config.cells_series
        max_voltage = self.config.max_voltage_per_cell * self.config.cells_series

        return np.clip(voltage, min_voltage, max_voltage)

    def max_power(self) -> float:
        """
        Calculate maximum available power.

        Returns:
            Maximum power [W]
        """
        # Maximum power occurs at V = OCV/2, but limited by max current
        ocv = self.open_circuit_voltage()
        r_int = self.config.internal_resistance

        # Theoretical max power
        p_max_theoretical = ocv**2 / (4 * r_int)

        # Current-limited power
        p_max_current = ocv * self.max_current - r_int * self.max_current**2

        # SOC-limited power (derate at low SOC)
        soc_factor = 1.0 if self._soc > 0.2 else self._soc / 0.2

        return min(p_max_theoretical, p_max_current) * soc_factor

    def update(self, current: float, dt: float, ambient_temp: float = 25.0) -> None:
        """
        Update battery state for a time step.

        Args:
            current: Discharge current [A]
            dt: Time step [s]
            ambient_temp: Ambient temperature [°C]
        """
        # Limit current
        current = np.clip(current, -self.config.capacity_ah * self.config.max_charge_rate,
                          self.max_current)

        # Update SOC
        charge_consumed = current * dt / 3600  # Ah
        self._soc -= charge_consumed / self.config.capacity_ah
        self._soc = np.clip(self._soc, 0.0, 1.0)

        # Thermal model
        # Heat generated = I²R
        r_int = self.config.internal_resistance
        heat_generated = current**2 * r_int  # W

        # Heat transfer to ambient
        heat_loss = (self._temperature - ambient_temp) / self.config.thermal_resistance

        # Temperature update
        d_temp = (heat_generated - heat_loss) * dt / self.config.thermal_mass
        self._temperature += d_temp

    def set_soc(self, soc: float) -> None:
        """Set state of charge [0-1]."""
        self._soc = np.clip(soc, 0.0, 1.0)

    def set_temperature(self, temperature: float) -> None:
        """Set battery temperature [°C]."""
        self._temperature = temperature

    @property
    def soc(self) -> float:
        """Current state of charge [0-1]."""
        return self._soc

    @property
    def temperature(self) -> float:
        """Current temperature [°C]."""
        return self._temperature

    @property
    def is_depleted(self) -> bool:
        """Check if battery is depleted."""
        return self._soc < 0.05

    def range_estimate(self, power: float) -> float:
        """
        Estimate remaining range at given power consumption.

        Args:
            power: Average power consumption [W]

        Returns:
            Estimated remaining time [s]
        """
        if power <= 0:
            return float("inf")

        energy_remaining = self._soc * self.energy_capacity * 3600  # J
        return energy_remaining / power
