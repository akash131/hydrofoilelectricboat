"""
Energy management system.

This module provides intelligent energy management for optimal
performance and range.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Callable
from enum import Enum, auto
import numpy as np


class PowerMode(Enum):
    """Power consumption modes."""

    ECO = auto()  # Maximum efficiency
    NORMAL = auto()  # Balanced performance
    SPORT = auto()  # Maximum performance
    RACE = auto()  # No limits
    LIMP = auto()  # Emergency low power
    DOCKING = auto()  # Precision low speed


@dataclass
class EnergyManagerConfig:
    """Energy manager configuration."""

    # Battery thresholds
    low_battery_threshold: float = 0.2  # Switch to eco mode
    critical_battery_threshold: float = 0.1  # Emergency return
    reserve_capacity: float = 0.05  # Untouchable reserve

    # Power limits by mode [W]
    power_limits: Dict[PowerMode, float] = field(default_factory=lambda: {
        PowerMode.ECO: 3000,
        PowerMode.NORMAL: 6000,
        PowerMode.SPORT: 10000,
        PowerMode.RACE: 15000,
        PowerMode.LIMP: 1500,
        PowerMode.DOCKING: 2000,
    })

    # Speed limits by mode [m/s]
    speed_limits: Dict[PowerMode, float] = field(default_factory=lambda: {
        PowerMode.ECO: 8.0,
        PowerMode.NORMAL: 12.0,
        PowerMode.SPORT: 18.0,
        PowerMode.RACE: 25.0,
        PowerMode.LIMP: 5.0,
        PowerMode.DOCKING: 3.0,
    })

    # Thermal limits
    motor_temp_warning: float = 80.0  # °C
    motor_temp_critical: float = 100.0  # °C
    battery_temp_warning: float = 40.0  # °C
    battery_temp_critical: float = 50.0  # °C

    # Range safety
    min_return_reserve: float = 0.15  # Battery reserve for return


@dataclass
class EnergyState:
    """Current energy system state."""

    battery_soc: float  # State of charge [0-1]
    battery_voltage: float  # Battery voltage [V]
    battery_current: float  # Battery current [A]
    battery_power: float  # Battery power [W]
    battery_temp: float  # Battery temperature [°C]

    motor_power: float  # Motor power [W]
    motor_temp: float  # Motor temperature [°C]

    power_mode: PowerMode  # Current power mode
    power_limit: float  # Current power limit [W]
    speed_limit: float  # Current speed limit [m/s]

    energy_used: float  # Total energy used [Wh]
    energy_remaining: float  # Remaining energy [Wh]
    estimated_range: float  # Estimated range [m]
    return_possible: bool  # Can return to home

    warnings: List[str]  # Active warnings
    faults: List[str]  # Active faults


class EnergyManager:
    """
    Intelligent energy management system.

    Monitors energy consumption, manages power modes, and
    ensures safe operation within energy constraints.
    """

    def __init__(
        self,
        config: Optional[EnergyManagerConfig] = None,
        battery_capacity_wh: float = 5000.0,
    ):
        """
        Initialize energy manager.

        Args:
            config: Energy manager configuration
            battery_capacity_wh: Battery capacity [Wh]
        """
        self.config = config or EnergyManagerConfig()
        self.battery_capacity = battery_capacity_wh

        # State
        self._mode = PowerMode.NORMAL
        self._energy_used = 0.0
        self._distance_home = 0.0
        self._efficiency_history: List[float] = []

        # Callbacks
        self._mode_change_callbacks: List[Callable[[PowerMode], None]] = []
        self._warning_callbacks: List[Callable[[str], None]] = []

    @property
    def power_mode(self) -> PowerMode:
        """Get current power mode."""
        return self._mode

    @property
    def power_limit(self) -> float:
        """Get current power limit [W]."""
        return self.config.power_limits[self._mode]

    @property
    def speed_limit(self) -> float:
        """Get current speed limit [m/s]."""
        return self.config.speed_limits[self._mode]

    def set_mode(self, mode: PowerMode) -> None:
        """Set power mode."""
        if mode != self._mode:
            old_mode = self._mode
            self._mode = mode
            for callback in self._mode_change_callbacks:
                callback(mode)

    def update(
        self,
        battery_soc: float,
        battery_voltage: float,
        battery_current: float,
        battery_temp: float,
        motor_power: float,
        motor_temp: float,
        speed: float,
        distance_home: float,
        dt: float,
    ) -> EnergyState:
        """
        Update energy management state.

        Args:
            battery_soc: Battery state of charge [0-1]
            battery_voltage: Battery voltage [V]
            battery_current: Battery current [A]
            battery_temp: Battery temperature [°C]
            motor_power: Motor power output [W]
            motor_temp: Motor temperature [°C]
            speed: Current speed [m/s]
            distance_home: Distance to home [m]
            dt: Time step [s]

        Returns:
            Current EnergyState
        """
        self._distance_home = distance_home

        # Calculate energy
        battery_power = battery_voltage * battery_current
        self._energy_used += battery_power * dt / 3600  # Wh

        energy_remaining = battery_soc * self.battery_capacity
        usable_energy = max(0, energy_remaining - self.config.reserve_capacity * self.battery_capacity)

        # Track efficiency
        if speed > 1.0 and battery_power > 0:
            efficiency = speed / (battery_power / 1000)  # m/s per kW
            self._efficiency_history.append(efficiency)
            if len(self._efficiency_history) > 100:
                self._efficiency_history.pop(0)

        # Estimate range
        estimated_range = self._estimate_range(usable_energy, speed)

        # Check if return is possible
        return_energy_needed = self._estimate_return_energy(distance_home)
        return_possible = energy_remaining > return_energy_needed * 1.2

        # Check for automatic mode changes
        warnings, faults = self._check_limits(
            battery_soc, battery_temp, motor_temp, return_possible
        )

        return EnergyState(
            battery_soc=battery_soc,
            battery_voltage=battery_voltage,
            battery_current=battery_current,
            battery_power=battery_power,
            battery_temp=battery_temp,
            motor_power=motor_power,
            motor_temp=motor_temp,
            power_mode=self._mode,
            power_limit=self.power_limit,
            speed_limit=self.speed_limit,
            energy_used=self._energy_used,
            energy_remaining=energy_remaining,
            estimated_range=estimated_range,
            return_possible=return_possible,
            warnings=warnings,
            faults=faults,
        )

    def _estimate_range(self, energy: float, current_speed: float) -> float:
        """Estimate remaining range [m]."""
        if not self._efficiency_history:
            # Default efficiency estimate
            efficiency = 5.0  # m/s per kW (rough estimate)
        else:
            efficiency = np.mean(self._efficiency_history)

        if efficiency <= 0:
            return 0.0

        # Range = energy * efficiency
        # efficiency is in m/s per kW, energy is in Wh
        # Convert: kW*h * (m/s per kW) = m/s * h
        power_kw = energy / 1000  # kWh
        time_hours = power_kw / (current_speed / efficiency) if current_speed > 0.1 else 1.0
        range_m = current_speed * time_hours * 3600

        return range_m

    def _estimate_return_energy(self, distance: float) -> float:
        """Estimate energy needed to return home [Wh]."""
        if not self._efficiency_history or distance <= 0:
            return 0.0

        # Average efficiency
        efficiency = np.mean(self._efficiency_history)

        # Estimate average return speed (conservative)
        return_speed = self.config.speed_limits[PowerMode.ECO] * 0.8

        # Time to return
        time_hours = distance / (return_speed * 3600)

        # Power required
        power_kw = return_speed / efficiency

        return power_kw * 1000 * time_hours

    def _check_limits(
        self,
        battery_soc: float,
        battery_temp: float,
        motor_temp: float,
        return_possible: bool,
    ) -> tuple[List[str], List[str]]:
        """Check limits and issue warnings/faults."""
        warnings = []
        faults = []

        # Battery SOC
        if battery_soc < self.config.critical_battery_threshold:
            faults.append("CRITICAL_BATTERY")
            self.set_mode(PowerMode.LIMP)
        elif battery_soc < self.config.low_battery_threshold:
            warnings.append("LOW_BATTERY")
            if self._mode in (PowerMode.SPORT, PowerMode.RACE):
                self.set_mode(PowerMode.ECO)

        # Battery temperature
        if battery_temp > self.config.battery_temp_critical:
            faults.append("BATTERY_OVERHEAT")
            self.set_mode(PowerMode.LIMP)
        elif battery_temp > self.config.battery_temp_warning:
            warnings.append("BATTERY_TEMP_HIGH")

        # Motor temperature
        if motor_temp > self.config.motor_temp_critical:
            faults.append("MOTOR_OVERHEAT")
            self.set_mode(PowerMode.LIMP)
        elif motor_temp > self.config.motor_temp_warning:
            warnings.append("MOTOR_TEMP_HIGH")
            if self._mode == PowerMode.RACE:
                self.set_mode(PowerMode.SPORT)

        # Return capability
        if not return_possible:
            warnings.append("RETURN_NOT_POSSIBLE")
            if self._mode not in (PowerMode.ECO, PowerMode.LIMP):
                self.set_mode(PowerMode.ECO)

        # Trigger callbacks
        for warning in warnings:
            for callback in self._warning_callbacks:
                callback(warning)

        return warnings, faults

    def apply_throttle_limit(self, requested_throttle: float) -> float:
        """
        Apply power mode limits to throttle request.

        Args:
            requested_throttle: Requested throttle [0-1]

        Returns:
            Limited throttle [0-1]
        """
        # Simple proportional limit based on power mode
        mode_limits = {
            PowerMode.ECO: 0.5,
            PowerMode.NORMAL: 0.7,
            PowerMode.SPORT: 0.9,
            PowerMode.RACE: 1.0,
            PowerMode.LIMP: 0.3,
            PowerMode.DOCKING: 0.4,
        }

        max_throttle = mode_limits.get(self._mode, 0.7)
        return min(requested_throttle, max_throttle)

    def get_optimal_speed(self, target_range: float) -> float:
        """
        Calculate optimal speed to achieve target range.

        Args:
            target_range: Desired range [m]

        Returns:
            Optimal speed [m/s]
        """
        if not self._efficiency_history:
            return self.config.speed_limits[PowerMode.ECO]

        # Binary search for optimal speed
        low_speed = 3.0
        high_speed = self.speed_limit

        for _ in range(10):
            mid_speed = (low_speed + high_speed) / 2

            # Estimate range at this speed
            efficiency = np.mean(self._efficiency_history)
            usable_energy = self.battery_capacity * 0.8  # Conservative
            estimated = self._estimate_range(usable_energy, mid_speed)

            if estimated > target_range:
                low_speed = mid_speed
            else:
                high_speed = mid_speed

        return (low_speed + high_speed) / 2

    def add_mode_change_callback(self, callback: Callable[[PowerMode], None]) -> None:
        """Add callback for mode changes."""
        self._mode_change_callbacks.append(callback)

    def add_warning_callback(self, callback: Callable[[str], None]) -> None:
        """Add callback for warnings."""
        self._warning_callbacks.append(callback)

    def reset(self) -> None:
        """Reset energy manager state."""
        self._mode = PowerMode.NORMAL
        self._energy_used = 0.0
        self._efficiency_history.clear()
