"""
Simulation runner for hydrofoil boats.

This module provides the main simulation loop and data recording
functionality.
"""

from dataclasses import dataclass, field
from typing import Optional, Callable, List, Dict, Any
import numpy as np

from hydrofoil.boat import HydrofoilBoat, BoatState
from hydrofoil.config import Config


@dataclass
class SimulationConfig:
    """Simulation configuration."""

    duration: float = 60.0  # Simulation duration [s]
    dt: float = 0.01  # Time step [s]
    record_interval: int = 10  # Record state every N steps
    initial_velocity: float = 0.0  # Initial forward velocity [m/s]
    throttle_profile: Optional[Callable[[float], float]] = None  # Throttle vs time
    steering_profile: Optional[Callable[[float], float]] = None  # Steering vs time


@dataclass
class SimulationResults:
    """Simulation results container."""

    time: np.ndarray = field(default_factory=lambda: np.array([]))
    position: np.ndarray = field(default_factory=lambda: np.array([]))
    attitude: np.ndarray = field(default_factory=lambda: np.array([]))
    velocity: np.ndarray = field(default_factory=lambda: np.array([]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.array([]))
    speed: np.ndarray = field(default_factory=lambda: np.array([]))
    height: np.ndarray = field(default_factory=lambda: np.array([]))
    throttle: np.ndarray = field(default_factory=lambda: np.array([]))

    # Optional detailed data
    battery_soc: np.ndarray = field(default_factory=lambda: np.array([]))
    power_consumption: np.ndarray = field(default_factory=lambda: np.array([]))
    front_foil_lift: np.ndarray = field(default_factory=lambda: np.array([]))
    rear_foil_lift: np.ndarray = field(default_factory=lambda: np.array([]))
    is_foiling: np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self):
        """Initialize storage lists."""
        self._time_list: List[float] = []
        self._position_list: List[np.ndarray] = []
        self._attitude_list: List[np.ndarray] = []
        self._velocity_list: List[np.ndarray] = []
        self._angular_velocity_list: List[np.ndarray] = []
        self._speed_list: List[float] = []
        self._height_list: List[float] = []
        self._throttle_list: List[float] = []
        self._battery_soc_list: List[float] = []
        self._power_list: List[float] = []
        self._front_lift_list: List[float] = []
        self._rear_lift_list: List[float] = []
        self._is_foiling_list: List[bool] = []

    def record(self, state: BoatState) -> None:
        """Record a state snapshot."""
        self._time_list.append(state.time)
        self._position_list.append(state.position.copy())
        self._attitude_list.append(state.attitude.copy())
        self._velocity_list.append(state.velocity.copy())
        self._angular_velocity_list.append(state.angular_velocity.copy())
        self._speed_list.append(state.speed)
        self._height_list.append(state.height)
        self._throttle_list.append(state.throttle)

        if state.propulsion:
            self._battery_soc_list.append(state.propulsion.battery.soc)
            self._power_list.append(state.propulsion.power_consumption)
        else:
            self._battery_soc_list.append(0.0)
            self._power_list.append(0.0)

        if state.front_foil:
            self._front_lift_list.append(state.front_foil.lift)
        else:
            self._front_lift_list.append(0.0)

        if state.rear_foil:
            self._rear_lift_list.append(state.rear_foil.lift)
        else:
            self._rear_lift_list.append(0.0)

        if state.flight_control:
            self._is_foiling_list.append(state.flight_control.is_foiling)
        else:
            self._is_foiling_list.append(False)

    def finalize(self) -> None:
        """Convert lists to numpy arrays."""
        self.time = np.array(self._time_list)
        self.position = np.array(self._position_list)
        self.attitude = np.array(self._attitude_list)
        self.velocity = np.array(self._velocity_list)
        self.angular_velocity = np.array(self._angular_velocity_list)
        self.speed = np.array(self._speed_list)
        self.height = np.array(self._height_list)
        self.throttle = np.array(self._throttle_list)
        self.battery_soc = np.array(self._battery_soc_list)
        self.power_consumption = np.array(self._power_list)
        self.front_foil_lift = np.array(self._front_lift_list)
        self.rear_foil_lift = np.array(self._rear_lift_list)
        self.is_foiling = np.array(self._is_foiling_list)

    def plot(self, save_path: Optional[str] = None) -> None:
        """
        Plot simulation results.

        Args:
            save_path: Optional path to save the figure
        """
        from hydrofoil.visualization import plot_simulation_results

        plot_simulation_results(self, save_path)

    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "time": self.time.tolist(),
            "position": self.position.tolist(),
            "attitude": self.attitude.tolist(),
            "velocity": self.velocity.tolist(),
            "speed": self.speed.tolist(),
            "height": self.height.tolist(),
            "throttle": self.throttle.tolist(),
            "battery_soc": self.battery_soc.tolist(),
            "power_consumption": self.power_consumption.tolist(),
            "is_foiling": self.is_foiling.tolist(),
        }

    def summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        return {
            "duration": self.time[-1] if len(self.time) > 0 else 0.0,
            "max_speed": float(np.max(self.speed)) if len(self.speed) > 0 else 0.0,
            "avg_speed": float(np.mean(self.speed)) if len(self.speed) > 0 else 0.0,
            "max_height": float(np.max(self.height)) if len(self.height) > 0 else 0.0,
            "distance": float(np.sum(self.speed * np.gradient(self.time)))
            if len(self.time) > 1
            else 0.0,
            "energy_used": float(
                np.trapz(self.power_consumption, self.time) / 3600
            )  # Wh
            if len(self.time) > 1
            else 0.0,
            "foiling_time": float(np.sum(self.is_foiling) * (self.time[1] - self.time[0]))
            if len(self.time) > 1
            else 0.0,
        }


class Simulation:
    """
    Main simulation runner.

    Handles the simulation loop, timing, and data recording.
    """

    def __init__(
        self,
        boat: HydrofoilBoat,
        config: Optional[SimulationConfig] = None,
    ):
        """
        Initialize simulation.

        Args:
            boat: HydrofoilBoat instance
            config: Simulation configuration
        """
        self.boat = boat
        self.config = config or SimulationConfig()

        # Results storage
        self.results = SimulationResults()

        # Callbacks
        self._step_callbacks: List[Callable[[BoatState], None]] = []
        self._progress_callback: Optional[Callable[[float], None]] = None

    def run(
        self,
        throttle: Optional[float] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> SimulationResults:
        """
        Run the simulation.

        Args:
            throttle: Constant throttle value (overrides profile)
            progress_callback: Function called with progress [0-1]

        Returns:
            SimulationResults object
        """
        self._progress_callback = progress_callback

        # Reset
        self.boat.reset()
        self.results = SimulationResults()

        # Set initial conditions
        self.boat.set_velocity(np.array([self.config.initial_velocity, 0.0, 0.0]))

        # Simulation loop
        num_steps = int(self.config.duration / self.config.dt)
        record_counter = 0

        for step in range(num_steps):
            time = step * self.config.dt

            # Get control inputs
            if throttle is not None:
                current_throttle = throttle
            elif self.config.throttle_profile:
                current_throttle = self.config.throttle_profile(time)
            else:
                current_throttle = 0.5  # Default

            if self.config.steering_profile:
                current_steering = self.config.steering_profile(time)
            else:
                current_steering = 0.0

            # Apply controls
            self.boat.set_throttle(current_throttle)
            self.boat.set_steering(current_steering)

            # Step simulation
            state = self.boat.step(self.config.dt)

            # Record data
            record_counter += 1
            if record_counter >= self.config.record_interval:
                self.results.record(state)
                record_counter = 0

                # Execute callbacks
                for callback in self._step_callbacks:
                    callback(state)

            # Progress update
            if self._progress_callback and step % 100 == 0:
                self._progress_callback(step / num_steps)

        # Finalize results
        self.results.finalize()

        if self._progress_callback:
            self._progress_callback(1.0)

        return self.results

    def run_acceleration_test(
        self,
        target_speed: float = 15.0,
        max_time: float = 120.0,
    ) -> SimulationResults:
        """
        Run acceleration test to target speed.

        Args:
            target_speed: Target speed [m/s]
            max_time: Maximum test duration [s]

        Returns:
            SimulationResults
        """
        self.boat.reset()
        self.results = SimulationResults()

        time = 0.0
        dt = self.config.dt
        self.boat.set_throttle(1.0)  # Full throttle

        while time < max_time:
            state = self.boat.step(dt)
            time += dt

            if int(time / dt) % self.config.record_interval == 0:
                self.results.record(state)

            if state.speed >= target_speed:
                break

        self.results.finalize()
        return self.results

    def run_range_test(self, cruise_speed: float = 10.0) -> SimulationResults:
        """
        Run range test until battery depleted.

        Args:
            cruise_speed: Target cruise speed [m/s]

        Returns:
            SimulationResults
        """
        self.boat.reset()
        self.results = SimulationResults()

        dt = self.config.dt
        time = 0.0

        # Simple speed controller
        throttle = 0.5
        kp = 0.1

        while True:
            # Speed control
            state = self.boat.state
            speed_error = cruise_speed - state.speed
            throttle = np.clip(throttle + kp * speed_error * dt, 0.0, 1.0)

            self.boat.set_throttle(throttle)
            state = self.boat.step(dt)
            time += dt

            if int(time / dt) % self.config.record_interval == 0:
                self.results.record(state)

            # Check battery
            if self.boat.propulsion and self.boat.propulsion.battery.is_depleted:
                break

            # Safety limit
            if time > 3600 * 5:  # 5 hour max
                break

        self.results.finalize()
        return self.results

    def add_step_callback(self, callback: Callable[[BoatState], None]) -> None:
        """Add a callback function to be called each recorded step."""
        self._step_callbacks.append(callback)

    def clear_callbacks(self) -> None:
        """Clear all callbacks."""
        self._step_callbacks.clear()


def create_throttle_profile(
    ramp_time: float = 10.0,
    cruise_throttle: float = 0.7,
    stop_time: Optional[float] = None,
) -> Callable[[float], float]:
    """
    Create a throttle profile function.

    Args:
        ramp_time: Time to ramp up to cruise throttle [s]
        cruise_throttle: Cruise throttle value [0-1]
        stop_time: Time to start reducing throttle [s] (None = never)

    Returns:
        Throttle profile function
    """

    def profile(t: float) -> float:
        if t < ramp_time:
            return cruise_throttle * t / ramp_time
        elif stop_time and t > stop_time:
            return max(0, cruise_throttle * (1 - (t - stop_time) / ramp_time))
        else:
            return cruise_throttle

    return profile


def create_steering_profile(
    turn_time: float,
    turn_duration: float,
    turn_amount: float = 0.3,
) -> Callable[[float], float]:
    """
    Create a steering profile for a turn maneuver.

    Args:
        turn_time: Time to start turn [s]
        turn_duration: Duration of turn [s]
        turn_amount: Steering magnitude [-1, 1]

    Returns:
        Steering profile function
    """

    def profile(t: float) -> float:
        if turn_time <= t < turn_time + turn_duration:
            return turn_amount
        else:
            return 0.0

    return profile
