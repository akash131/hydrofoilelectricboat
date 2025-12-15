"""
Multi-boat simulation.

This module provides simulation of multiple boats for
racing scenarios and fleet dynamics.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
import numpy as np

from hydrofoil.boat import HydrofoilBoat, BoatState
from hydrofoil.config import Config
from hydrofoil.navigation.waypoint import Route
from hydrofoil.physics.water import WaveModel, WaveSpectrum


@dataclass
class BoatEntry:
    """Entry for a boat in multi-boat simulation."""

    boat: HydrofoilBoat
    name: str
    color: str = "blue"
    is_player: bool = False
    controller: Optional[Callable[[BoatState, float], tuple]] = None

    # Race state
    current_lap: int = 0
    waypoint_index: int = 0
    finished: bool = False
    finish_time: float = 0.0
    distance_traveled: float = 0.0


@dataclass
class RaceConfig:
    """Racing simulation configuration."""

    # Course
    route: Optional[Route] = None
    num_laps: int = 1
    staggered_start: bool = False
    start_interval: float = 5.0  # Seconds between starts

    # Simulation
    duration: float = 600.0  # Max race duration [s]
    dt: float = 0.01
    collision_enabled: bool = True
    collision_radius: float = 2.0  # meters

    # Environment
    wave_height: float = 0.0
    wave_period: float = 5.0
    wind_speed: float = 0.0
    wind_direction: float = 0.0


@dataclass
class MultiBoatState:
    """State of all boats at a time instant."""

    time: float
    boats: Dict[str, BoatState]
    positions: Dict[str, int]  # Race positions
    gaps: Dict[str, float]  # Time gaps to leader
    collisions: List[tuple]  # Collision events


class MultiBoatSimulation:
    """
    Multi-boat racing simulation.

    Simulates multiple boats simultaneously with collision
    detection and race management.
    """

    def __init__(self, config: RaceConfig):
        """
        Initialize multi-boat simulation.

        Args:
            config: Race configuration
        """
        self.config = config
        self.boats: List[BoatEntry] = []
        self.waves: Optional[WaveModel] = None
        self._time = 0.0
        self._race_started = False
        self._race_finished = False

        # Setup waves if specified
        if config.wave_height > 0:
            spectrum = WaveSpectrum(
                significant_height=config.wave_height,
                peak_period=config.wave_period,
            )
            self.waves = WaveModel(spectrum)

    def add_boat(
        self,
        boat: HydrofoilBoat,
        name: str,
        color: str = "blue",
        is_player: bool = False,
        controller: Optional[Callable] = None,
    ) -> None:
        """
        Add a boat to the simulation.

        Args:
            boat: HydrofoilBoat instance
            name: Boat name
            color: Display color
            is_player: Whether this is the player's boat
            controller: Optional AI controller function
        """
        entry = BoatEntry(
            boat=boat,
            name=name,
            color=color,
            is_player=is_player,
            controller=controller,
        )

        # Set wave model
        if self.waves:
            boat.waves = self.waves

        self.boats.append(entry)

    def setup_start_positions(self) -> None:
        """Set up boats at start line."""
        if not self.boats:
            return

        # Line up boats perpendicular to course direction
        num_boats = len(self.boats)
        spacing = 5.0  # meters

        start_y = -(num_boats - 1) * spacing / 2

        for i, entry in enumerate(self.boats):
            y_pos = start_y + i * spacing

            entry.boat.set_position(np.array([0, y_pos, 0]))
            entry.boat.set_velocity(np.array([0, 0, 0]))
            entry.boat.set_attitude(np.array([0, 0, 0]))

    def step(self, player_controls: Optional[Dict[str, float]] = None) -> MultiBoatState:
        """
        Advance simulation by one time step.

        Args:
            player_controls: Optional dict with 'throttle' and 'steering' for player boat

        Returns:
            Current multi-boat state
        """
        dt = self.config.dt
        self._time += dt

        boat_states = {}
        collisions = []

        # Get AI controls and step each boat
        for entry in self.boats:
            # Get controls
            if entry.is_player and player_controls:
                throttle = player_controls.get("throttle", 0.0)
                steering = player_controls.get("steering", 0.0)
            elif entry.controller:
                state = entry.boat.state
                throttle, steering = entry.controller(state, self._time)
            else:
                throttle = 0.5
                steering = 0.0

            # Apply controls
            entry.boat.set_throttle(throttle)
            entry.boat.set_steering(steering)

            # Step simulation
            state = entry.boat.step(dt)
            boat_states[entry.name] = state

            # Track distance
            entry.distance_traveled += state.speed * dt

        # Check collisions
        if self.config.collision_enabled:
            collisions = self._check_collisions()
            self._apply_collision_responses(collisions)

        # Update race positions
        positions = self._calculate_positions()
        gaps = self._calculate_gaps(positions)

        # Check for finishes
        self._check_finishes()

        return MultiBoatState(
            time=self._time,
            boats=boat_states,
            positions=positions,
            gaps=gaps,
            collisions=collisions,
        )

    def _check_collisions(self) -> List[tuple]:
        """Check for collisions between boats."""
        collisions = []
        radius = self.config.collision_radius

        for i, boat1 in enumerate(self.boats):
            for j, boat2 in enumerate(self.boats[i + 1:], i + 1):
                pos1 = boat1.boat.state.position
                pos2 = boat2.boat.state.position

                dx = pos2[0] - pos1[0]
                dy = pos2[1] - pos1[1]
                distance = np.sqrt(dx**2 + dy**2)

                if distance < radius * 2:
                    collisions.append((boat1.name, boat2.name, distance))

        return collisions

    def _apply_collision_responses(self, collisions: List[tuple]) -> None:
        """Apply collision responses."""
        for name1, name2, distance in collisions:
            boat1 = next(b for b in self.boats if b.name == name1)
            boat2 = next(b for b in self.boats if b.name == name2)

            # Simple elastic collision response
            pos1 = boat1.boat.state.position
            pos2 = boat2.boat.state.position
            vel1 = boat1.boat.state.velocity
            vel2 = boat2.boat.state.velocity

            # Normal vector
            normal = pos2 - pos1
            normal /= np.linalg.norm(normal) + 1e-6

            # Relative velocity
            rel_vel = vel1 - vel2

            # Impulse
            impulse = np.dot(rel_vel, normal)

            if impulse > 0:  # Approaching
                # Apply impulse (simplified)
                boat1.boat._velocity -= 0.5 * impulse * normal
                boat2.boat._velocity += 0.5 * impulse * normal

    def _calculate_positions(self) -> Dict[str, int]:
        """Calculate race positions based on progress."""
        # Score by laps completed + waypoint progress + distance
        scores = []

        for entry in self.boats:
            if entry.finished:
                score = float("inf")  # Finished boats at top
            else:
                score = (
                    entry.current_lap * 1000000 +
                    entry.waypoint_index * 1000 +
                    entry.distance_traveled
                )
            scores.append((entry.name, score))

        # Sort by score descending
        scores.sort(key=lambda x: -x[1])

        return {name: pos + 1 for pos, (name, _) in enumerate(scores)}

    def _calculate_gaps(self, positions: Dict[str, int]) -> Dict[str, float]:
        """Calculate time gaps to leader."""
        gaps = {}

        if not self.boats:
            return gaps

        # Find leader
        leader = min(positions.keys(), key=lambda x: positions[x])
        leader_entry = next(b for b in self.boats if b.name == leader)

        for entry in self.boats:
            if entry.name == leader:
                gaps[entry.name] = 0.0
            else:
                # Estimate gap from distance difference
                dist_diff = leader_entry.distance_traveled - entry.distance_traveled
                avg_speed = max(entry.boat.state.speed, 1.0)
                gaps[entry.name] = dist_diff / avg_speed

        return gaps

    def _check_finishes(self) -> None:
        """Check if boats have finished the race."""
        if not self.config.route:
            return

        route_length = self.config.route.total_distance

        for entry in self.boats:
            if entry.finished:
                continue

            # Check if completed required laps
            laps_completed = entry.distance_traveled / route_length

            if laps_completed >= self.config.num_laps:
                entry.finished = True
                entry.finish_time = self._time
                entry.current_lap = self.config.num_laps

    def run(
        self,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> List[MultiBoatState]:
        """
        Run complete simulation.

        Args:
            progress_callback: Optional progress callback

        Returns:
            List of all states
        """
        self.setup_start_positions()
        states = []

        num_steps = int(self.config.duration / self.config.dt)

        for step in range(num_steps):
            state = self.step()
            states.append(state)

            # Progress
            if progress_callback and step % 100 == 0:
                progress_callback(step / num_steps)

            # Check if all finished
            if all(b.finished for b in self.boats):
                break

        return states

    def get_results(self) -> List[Dict[str, Any]]:
        """Get race results."""
        results = []

        for entry in self.boats:
            results.append({
                "name": entry.name,
                "finished": entry.finished,
                "finish_time": entry.finish_time if entry.finished else None,
                "distance": entry.distance_traveled,
                "laps": entry.current_lap,
            })

        # Sort by finish time (unfinished last)
        results.sort(key=lambda x: x["finish_time"] if x["finish_time"] else float("inf"))

        # Add positions
        for i, result in enumerate(results):
            result["position"] = i + 1

        return results

    def reset(self) -> None:
        """Reset simulation."""
        self._time = 0.0
        self._race_started = False
        self._race_finished = False

        for entry in self.boats:
            entry.boat.reset()
            entry.current_lap = 0
            entry.waypoint_index = 0
            entry.finished = False
            entry.finish_time = 0.0
            entry.distance_traveled = 0.0


def create_race_fleet(
    num_boats: int,
    boat_config: Config,
    skill_variance: float = 0.1,
) -> List[HydrofoilBoat]:
    """
    Create a fleet of boats with slight variations.

    Args:
        num_boats: Number of boats to create
        boat_config: Base boat configuration
        skill_variance: Variation in boat performance

    Returns:
        List of HydrofoilBoat instances
    """
    boats = []
    rng = np.random.default_rng()

    for i in range(num_boats):
        # Create config copy with small variations
        config = Config.from_dict(boat_config.to_dict())

        # Vary mass slightly
        config.mass *= 1 + rng.uniform(-skill_variance, skill_variance)

        # Vary motor power
        if config.motor:
            config.motor.max_power *= 1 + rng.uniform(-skill_variance, skill_variance)

        boats.append(HydrofoilBoat(config))

    return boats
