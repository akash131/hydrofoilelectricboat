"""
Regenerative braking system.

This module implements regenerative braking for energy recovery
during deceleration and descent.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
from enum import Enum, auto
import numpy as np


class RegenMode(Enum):
    """Regeneration modes."""

    OFF = auto()  # No regeneration
    LOW = auto()  # Light regeneration
    MEDIUM = auto()  # Moderate regeneration
    HIGH = auto()  # Strong regeneration
    AUTO = auto()  # Automatic based on conditions


@dataclass
class RegenConfig:
    """Regenerative braking configuration."""

    # Regen strength by mode
    regen_factors: dict = None  # Initialized in __post_init__

    # Thresholds
    min_speed_for_regen: float = 3.0  # Minimum speed for regen [m/s]
    max_regen_current: float = 50.0  # Maximum regen current [A]
    max_regen_power: float = 5000.0  # Maximum regen power [W]

    # Auto mode settings
    auto_regen_on_decel: bool = True  # Regen when decelerating
    auto_regen_on_descent: bool = True  # Regen when descending
    decel_threshold: float = -0.5  # Deceleration to trigger regen [m/s²]

    # Battery limits
    max_soc_for_regen: float = 0.95  # Stop regen above this SOC
    battery_temp_limit: float = 45.0  # Reduce regen above this temp [°C]

    def __post_init__(self):
        if self.regen_factors is None:
            self.regen_factors = {
                RegenMode.OFF: 0.0,
                RegenMode.LOW: 0.3,
                RegenMode.MEDIUM: 0.6,
                RegenMode.HIGH: 1.0,
            }


@dataclass
class RegenState:
    """Regenerative braking state."""

    mode: RegenMode
    active: bool  # Currently regenerating
    power: float  # Regeneration power [W]
    current: float  # Regeneration current [A]
    energy_recovered: float  # Total energy recovered [Wh]
    efficiency: float  # Current regen efficiency


class RegenerativeBraking:
    """
    Regenerative braking controller.

    Manages energy recovery during deceleration by using the
    motor as a generator.
    """

    def __init__(self, config: Optional[RegenConfig] = None):
        """
        Initialize regenerative braking.

        Args:
            config: Regeneration configuration
        """
        self.config = config or RegenConfig()

        # State
        self._mode = RegenMode.AUTO
        self._active = False
        self._regen_power = 0.0
        self._energy_recovered = 0.0

        # History for auto mode
        self._prev_speed = 0.0
        self._prev_height = 0.0

    @property
    def mode(self) -> RegenMode:
        """Get current regen mode."""
        return self._mode

    def set_mode(self, mode: RegenMode) -> None:
        """Set regeneration mode."""
        self._mode = mode

    def compute(
        self,
        speed: float,
        acceleration: float,
        height: float,
        height_rate: float,
        motor_rpm: float,
        battery_soc: float,
        battery_temp: float,
        battery_voltage: float,
        throttle: float,
        dt: float,
    ) -> Tuple[float, RegenState]:
        """
        Compute regeneration command.

        Args:
            speed: Current speed [m/s]
            acceleration: Current acceleration [m/s²]
            height: Current ride height [m]
            height_rate: Rate of height change [m/s]
            motor_rpm: Current motor RPM
            battery_soc: Battery state of charge [0-1]
            battery_temp: Battery temperature [°C]
            battery_voltage: Battery voltage [V]
            throttle: Throttle input [0-1]
            dt: Time step [s]

        Returns:
            Tuple of (regen_torque_factor, RegenState)
        """
        # Check if regen should be active
        should_regen = self._should_regenerate(
            speed, acceleration, height_rate, throttle,
            battery_soc, battery_temp
        )

        if not should_regen:
            self._active = False
            self._regen_power = 0.0
            return 0.0, self._get_state()

        # Calculate regen strength
        regen_factor = self._calculate_regen_factor(
            speed, acceleration, height_rate, battery_soc, battery_temp
        )

        # Calculate regeneration power
        # P = k * rpm * factor
        base_power = 0.1 * motor_rpm * speed  # Simplified model
        self._regen_power = min(
            base_power * regen_factor,
            self.config.max_regen_power
        )

        # Limit by battery
        max_current = self.config.max_regen_current
        if battery_temp > self.config.battery_temp_limit:
            # Derate for temperature
            temp_factor = 1.0 - (battery_temp - self.config.battery_temp_limit) / 20.0
            max_current *= max(0.2, temp_factor)

        max_power = max_current * battery_voltage
        self._regen_power = min(self._regen_power, max_power)

        # Update energy recovered
        if self._regen_power > 0:
            self._active = True
            self._energy_recovered += self._regen_power * dt / 3600

        # Calculate torque factor for motor control
        regen_torque_factor = self._regen_power / max(base_power, 1.0)
        regen_torque_factor = min(regen_torque_factor, 1.0)

        return regen_torque_factor, self._get_state()

    def _should_regenerate(
        self,
        speed: float,
        acceleration: float,
        height_rate: float,
        throttle: float,
        battery_soc: float,
        battery_temp: float,
    ) -> bool:
        """Determine if regeneration should be active."""
        # Mode check
        if self._mode == RegenMode.OFF:
            return False

        # Speed check
        if speed < self.config.min_speed_for_regen:
            return False

        # Battery full check
        if battery_soc > self.config.max_soc_for_regen:
            return False

        # Throttle applied - no regen
        if throttle > 0.1:
            return False

        # Auto mode logic
        if self._mode == RegenMode.AUTO:
            # Regen on deceleration
            if self.config.auto_regen_on_decel and acceleration < self.config.decel_threshold:
                return True

            # Regen on descent
            if self.config.auto_regen_on_descent and height_rate < -0.1:
                return True

            return False

        # Manual modes always active when conditions allow
        return True

    def _calculate_regen_factor(
        self,
        speed: float,
        acceleration: float,
        height_rate: float,
        battery_soc: float,
        battery_temp: float,
    ) -> float:
        """Calculate regeneration strength factor."""
        if self._mode == RegenMode.AUTO:
            # Base factor from deceleration
            decel_factor = min(1.0, abs(acceleration) / 2.0)

            # Add descent contribution
            descent_factor = min(0.5, abs(height_rate) / 0.5) if height_rate < 0 else 0.0

            base_factor = max(decel_factor, descent_factor)
        else:
            base_factor = self.config.regen_factors.get(self._mode, 0.0)

        # Reduce at high SOC (to prevent overcharging)
        if battery_soc > 0.9:
            soc_factor = (self.config.max_soc_for_regen - battery_soc) / 0.05
            base_factor *= max(0.1, soc_factor)

        # Reduce at high temperature
        if battery_temp > self.config.battery_temp_limit:
            temp_factor = 1.0 - (battery_temp - self.config.battery_temp_limit) / 15.0
            base_factor *= max(0.2, temp_factor)

        return base_factor

    def _get_state(self) -> RegenState:
        """Get current regeneration state."""
        current = self._regen_power / 48.0  # Assume nominal voltage

        return RegenState(
            mode=self._mode,
            active=self._active,
            power=self._regen_power,
            current=current,
            energy_recovered=self._energy_recovered,
            efficiency=0.85 if self._active else 0.0,  # Typical regen efficiency
        )

    def reset(self) -> None:
        """Reset regeneration state."""
        self._active = False
        self._regen_power = 0.0
        self._energy_recovered = 0.0
        self._prev_speed = 0.0
        self._prev_height = 0.0


class CoastingController:
    """
    Intelligent coasting controller.

    Optimizes when to coast vs regenerate for maximum efficiency.
    """

    def __init__(
        self,
        regen_system: RegenerativeBraking,
        drag_coefficient: float = 0.01,
    ):
        """
        Initialize coasting controller.

        Args:
            regen_system: Regenerative braking system
            drag_coefficient: Boat drag coefficient
        """
        self.regen = regen_system
        self.cd = drag_coefficient

    def should_coast(
        self,
        current_speed: float,
        target_speed: float,
        distance_to_target: float,
        regen_efficiency: float = 0.85,
    ) -> bool:
        """
        Determine if coasting is more efficient than active regen.

        Args:
            current_speed: Current speed [m/s]
            target_speed: Target speed [m/s]
            distance_to_target: Distance to where target speed needed [m]
            regen_efficiency: Regeneration efficiency

        Returns:
            True if coasting is preferred
        """
        if current_speed <= target_speed:
            return False

        # Calculate natural deceleration from drag
        # a = -cd * v²
        avg_speed = (current_speed + target_speed) / 2
        natural_decel = self.cd * avg_speed**2

        # Time and distance to reach target speed naturally
        delta_v = current_speed - target_speed
        coast_time = delta_v / natural_decel if natural_decel > 0 else float('inf')
        coast_distance = avg_speed * coast_time

        # If we can coast to target, do it
        if coast_distance <= distance_to_target:
            return True

        # Otherwise, need active braking
        return False

    def compute_optimal_decel(
        self,
        current_speed: float,
        target_speed: float,
        distance_to_target: float,
    ) -> float:
        """
        Compute optimal deceleration rate.

        Args:
            current_speed: Current speed [m/s]
            target_speed: Target speed [m/s]
            distance_to_target: Distance to target [m]

        Returns:
            Required deceleration [m/s²] (positive = slowing)
        """
        if current_speed <= target_speed:
            return 0.0

        # v² = v0² - 2*a*d
        # a = (v0² - v²) / (2*d)
        if distance_to_target <= 0:
            return 5.0  # Emergency stop

        required_decel = (current_speed**2 - target_speed**2) / (2 * distance_to_target)
        return max(0, required_decel)
