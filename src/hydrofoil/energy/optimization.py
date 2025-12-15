"""
Energy optimization algorithms.

This module provides algorithms for optimizing energy consumption
and maximizing range.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable
import numpy as np


@dataclass
class SpeedProfile:
    """Speed profile for a route segment."""

    distances: np.ndarray  # Distance points [m]
    speeds: np.ndarray  # Speed at each point [m/s]
    energies: np.ndarray  # Cumulative energy [Wh]

    @property
    def total_distance(self) -> float:
        """Total distance [m]."""
        return self.distances[-1] if len(self.distances) > 0 else 0.0

    @property
    def total_energy(self) -> float:
        """Total energy consumption [Wh]."""
        return self.energies[-1] if len(self.energies) > 0 else 0.0

    @property
    def total_time(self) -> float:
        """Total time [s]."""
        if len(self.distances) < 2:
            return 0.0

        time = 0.0
        for i in range(len(self.distances) - 1):
            d = self.distances[i + 1] - self.distances[i]
            v = (self.speeds[i] + self.speeds[i + 1]) / 2
            if v > 0:
                time += d / v

        return time

    def get_speed_at_distance(self, distance: float) -> float:
        """Get speed at given distance [m/s]."""
        return np.interp(distance, self.distances, self.speeds)


class EnergyOptimizer:
    """
    Energy consumption optimizer.

    Computes optimal speed profiles for minimum energy consumption
    while meeting time constraints.
    """

    def __init__(
        self,
        power_speed_curve: Optional[Callable[[float], float]] = None,
        min_speed: float = 3.0,
        max_speed: float = 20.0,
    ):
        """
        Initialize optimizer.

        Args:
            power_speed_curve: Function mapping speed to power [W]
            min_speed: Minimum allowable speed [m/s]
            max_speed: Maximum allowable speed [m/s]
        """
        self.min_speed = min_speed
        self.max_speed = max_speed

        if power_speed_curve is None:
            # Default power-speed relationship (simplified)
            # P = a*v + b*v² + c*v³
            self.power_speed_curve = lambda v: 500 + 50 * v + 10 * v**2 + 0.5 * v**3
        else:
            self.power_speed_curve = power_speed_curve

    def optimize_constant_speed(
        self,
        distance: float,
        available_energy: float,
    ) -> float:
        """
        Find optimal constant speed for given energy budget.

        Args:
            distance: Route distance [m]
            available_energy: Available energy [Wh]

        Returns:
            Optimal constant speed [m/s]
        """
        # Binary search for speed that uses available energy
        low = self.min_speed
        high = self.max_speed

        for _ in range(20):
            mid = (low + high) / 2

            # Energy at this speed
            power = self.power_speed_curve(mid)
            time = distance / mid
            energy = power * time / 3600  # Wh

            if energy > available_energy:
                high = mid  # Too fast
            else:
                low = mid  # Can go faster

        return (low + high) / 2

    def optimize_for_time(
        self,
        distance: float,
        time_limit: float,
        available_energy: float,
    ) -> Optional[SpeedProfile]:
        """
        Optimize speed profile to meet time constraint.

        Args:
            distance: Route distance [m]
            time_limit: Maximum time [s]
            available_energy: Available energy [Wh]

        Returns:
            Optimal SpeedProfile or None if impossible
        """
        # Minimum time at max speed
        min_time = distance / self.max_speed

        if time_limit < min_time:
            return None  # Impossible

        # Check if constant speed works
        required_speed = distance / time_limit

        if required_speed < self.min_speed:
            required_speed = self.min_speed

        if required_speed > self.max_speed:
            return None

        # Check energy feasibility
        power = self.power_speed_curve(required_speed)
        energy_needed = power * time_limit / 3600

        if energy_needed > available_energy:
            return None

        # For now, return constant speed profile
        num_points = 100
        distances = np.linspace(0, distance, num_points)
        speeds = np.full(num_points, required_speed)
        energies = np.linspace(0, energy_needed, num_points)

        return SpeedProfile(distances=distances, speeds=speeds, energies=energies)

    def optimize_variable_speed(
        self,
        distance: float,
        waypoints: List[Tuple[float, float]],  # (distance, required_speed)
        available_energy: float,
    ) -> SpeedProfile:
        """
        Optimize speed profile with waypoint speed constraints.

        Args:
            distance: Total distance [m]
            waypoints: List of (distance, required_speed) tuples
            available_energy: Available energy [Wh]

        Returns:
            Optimal SpeedProfile
        """
        # Sort waypoints by distance
        waypoints = sorted(waypoints, key=lambda x: x[0])

        # Add start and end if not present
        if len(waypoints) == 0 or waypoints[0][0] > 0:
            waypoints.insert(0, (0, self.min_speed))
        if waypoints[-1][0] < distance:
            waypoints.append((distance, self.min_speed))

        # Build segments
        segments_distances = []
        segments_speeds = []
        segments_energies = []

        total_energy = 0.0

        for i in range(len(waypoints) - 1):
            d0, v0 = waypoints[i]
            d1, v1 = waypoints[i + 1]

            segment_dist = d1 - d0
            num_points = max(10, int(segment_dist / 10))

            # Linear speed transition
            d_points = np.linspace(d0, d1, num_points)
            v_points = np.linspace(v0, v1, num_points)

            # Calculate energy for segment
            for j in range(len(d_points) - 1):
                dd = d_points[j + 1] - d_points[j]
                avg_v = (v_points[j] + v_points[j + 1]) / 2
                power = self.power_speed_curve(avg_v)
                time = dd / avg_v if avg_v > 0 else 0
                total_energy += power * time / 3600

            e_points = np.linspace(
                segments_energies[-1] if segments_energies else 0,
                total_energy,
                num_points
            )

            segments_distances.extend(d_points[1:] if i > 0 else d_points)
            segments_speeds.extend(v_points[1:] if i > 0 else v_points)
            segments_energies.extend(e_points[1:] if i > 0 else e_points)

        return SpeedProfile(
            distances=np.array(segments_distances),
            speeds=np.array(segments_speeds),
            energies=np.array(segments_energies),
        )

    def efficiency_at_speed(self, speed: float) -> float:
        """
        Calculate efficiency at given speed.

        Returns energy per distance [Wh/m].
        """
        if speed <= 0:
            return float('inf')

        power = self.power_speed_curve(speed)
        return power / speed / 3600  # Wh/m

    def find_max_efficiency_speed(self) -> Tuple[float, float]:
        """
        Find speed with maximum efficiency.

        Returns:
            Tuple of (optimal_speed, efficiency_wh_per_m)
        """
        speeds = np.linspace(self.min_speed, self.max_speed, 100)
        efficiencies = [self.efficiency_at_speed(v) for v in speeds]

        best_idx = np.argmin(efficiencies)
        return speeds[best_idx], efficiencies[best_idx]


class RangeEstimator:
    """
    Accurate range estimation.

    Estimates remaining range based on current conditions
    and historical data.
    """

    def __init__(
        self,
        battery_capacity_wh: float,
        base_consumption_wh_per_m: float = 0.01,
    ):
        """
        Initialize range estimator.

        Args:
            battery_capacity_wh: Battery capacity [Wh]
            base_consumption_wh_per_m: Base energy consumption [Wh/m]
        """
        self.battery_capacity = battery_capacity_wh
        self.base_consumption = base_consumption_wh_per_m

        # Historical data
        self._consumption_history: List[float] = []
        self._speed_history: List[float] = []
        self._conditions_factor = 1.0

    def update(
        self,
        distance_traveled: float,
        energy_used: float,
        speed: float,
        wind_factor: float = 1.0,
        wave_factor: float = 1.0,
    ) -> None:
        """
        Update estimator with new data.

        Args:
            distance_traveled: Distance in this update [m]
            energy_used: Energy used in this update [Wh]
            speed: Current speed [m/s]
            wind_factor: Wind impact factor
            wave_factor: Wave impact factor
        """
        if distance_traveled > 0:
            consumption = energy_used / distance_traveled
            self._consumption_history.append(consumption)
            self._speed_history.append(speed)

            # Keep last 100 samples
            if len(self._consumption_history) > 100:
                self._consumption_history.pop(0)
                self._speed_history.pop(0)

        # Update conditions factor
        self._conditions_factor = wind_factor * wave_factor

    def estimate_range(
        self,
        current_soc: float,
        current_speed: float,
        reserve_soc: float = 0.1,
    ) -> float:
        """
        Estimate remaining range.

        Args:
            current_soc: Current state of charge [0-1]
            current_speed: Current speed [m/s]
            reserve_soc: Reserve SOC to keep

        Returns:
            Estimated range [m]
        """
        usable_energy = (current_soc - reserve_soc) * self.battery_capacity

        if usable_energy <= 0:
            return 0.0

        # Get consumption estimate
        if self._consumption_history:
            # Use recent history, weighted by speed similarity
            weights = []
            for i, hist_speed in enumerate(self._speed_history):
                speed_diff = abs(hist_speed - current_speed)
                weight = 1.0 / (1.0 + speed_diff)
                weights.append(weight)

            total_weight = sum(weights)
            if total_weight > 0:
                consumption = sum(
                    c * w for c, w in zip(self._consumption_history, weights)
                ) / total_weight
            else:
                consumption = self.base_consumption
        else:
            consumption = self.base_consumption

        # Apply conditions factor
        consumption *= self._conditions_factor

        if consumption <= 0:
            return float('inf')

        return usable_energy / consumption

    def estimate_range_at_speed(
        self,
        current_soc: float,
        target_speed: float,
        optimizer: EnergyOptimizer,
        reserve_soc: float = 0.1,
    ) -> float:
        """
        Estimate range at a specific speed.

        Args:
            current_soc: Current SOC [0-1]
            target_speed: Target speed [m/s]
            optimizer: Energy optimizer with power curve
            reserve_soc: Reserve SOC

        Returns:
            Estimated range [m]
        """
        usable_energy = (current_soc - reserve_soc) * self.battery_capacity

        if usable_energy <= 0:
            return 0.0

        # Get efficiency at target speed
        consumption = optimizer.efficiency_at_speed(target_speed)
        consumption *= self._conditions_factor

        if consumption <= 0:
            return float('inf')

        return usable_energy / consumption

    def estimate_time_to_destination(
        self,
        distance: float,
        current_soc: float,
        target_speed: float,
        optimizer: EnergyOptimizer,
    ) -> Optional[float]:
        """
        Estimate time to reach destination.

        Args:
            distance: Distance to destination [m]
            current_soc: Current SOC [0-1]
            target_speed: Target speed [m/s]
            optimizer: Energy optimizer

        Returns:
            Estimated time [s] or None if not reachable
        """
        # Check if destination is reachable
        range_available = self.estimate_range_at_speed(
            current_soc, target_speed, optimizer
        )

        if range_available < distance:
            return None

        # Simple time estimate
        return distance / target_speed if target_speed > 0 else None

    def get_statistics(self) -> dict:
        """Get consumption statistics."""
        if not self._consumption_history:
            return {
                "samples": 0,
                "avg_consumption": self.base_consumption,
                "min_consumption": self.base_consumption,
                "max_consumption": self.base_consumption,
                "avg_speed": 0.0,
            }

        return {
            "samples": len(self._consumption_history),
            "avg_consumption": np.mean(self._consumption_history),
            "min_consumption": np.min(self._consumption_history),
            "max_consumption": np.max(self._consumption_history),
            "avg_speed": np.mean(self._speed_history),
        }
