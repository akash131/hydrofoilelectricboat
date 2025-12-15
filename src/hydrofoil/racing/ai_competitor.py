"""
AI competitor for racing.

This module provides AI-controlled boats for racing scenarios
with configurable skill levels and strategies.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
from enum import Enum, auto
import numpy as np

from hydrofoil.boat import BoatState
from hydrofoil.navigation.waypoint import Waypoint, Route


class AIStrategy(Enum):
    """AI racing strategies."""

    CONSERVATIVE = auto()  # Safe, consistent
    AGGRESSIVE = auto()  # Risk-taking, fast
    DEFENSIVE = auto()  # Block competitors
    DRAFT = auto()  # Follow leader for efficiency
    ADAPTIVE = auto()  # Change based on position


@dataclass
class AIConfig:
    """AI competitor configuration."""

    skill_level: float = 0.8  # 0-1, affects performance
    reaction_time: float = 0.2  # seconds
    aggression: float = 0.5  # 0-1
    consistency: float = 0.9  # 0-1, how consistent inputs are
    strategy: AIStrategy = AIStrategy.ADAPTIVE


class AICompetitor:
    """
    AI-controlled race competitor.

    Provides autonomous control for racing with configurable
    skill and strategy.
    """

    def __init__(
        self,
        config: AIConfig,
        route: Optional[Route] = None,
    ):
        """
        Initialize AI competitor.

        Args:
            config: AI configuration
            route: Race route
        """
        self.config = config
        self.route = route

        # State
        self._current_waypoint = 0
        self._target_speed = 10.0
        self._last_position = np.zeros(2)
        self._rng = np.random.default_rng()

        # PID-like control state
        self._heading_integral = 0.0
        self._speed_integral = 0.0
        self._prev_heading_error = 0.0

    def compute_control(
        self,
        state: BoatState,
        time: float,
        competitors: Optional[List[BoatState]] = None,
    ) -> Tuple[float, float]:
        """
        Compute control inputs.

        Args:
            state: Current boat state
            time: Current time [s]
            competitors: Optional list of competitor states

        Returns:
            Tuple of (throttle, steering)
        """
        if self.route is None or len(self.route) == 0:
            return 0.5, 0.0

        # Get target waypoint
        target_wp = self._get_target_waypoint(state)

        # Calculate desired heading
        dx = target_wp.x - state.position[0]
        dy = target_wp.y - state.position[1]
        desired_heading = np.arctan2(dy, dx)

        # Heading control
        heading_error = self._normalize_angle(desired_heading - state.heading)

        # Add skill-based noise
        heading_error += self._rng.normal(0, 0.05 * (1 - self.config.skill_level))

        # PID steering
        steering = self._compute_steering(heading_error)

        # Speed control
        throttle = self._compute_throttle(state, target_wp, competitors)

        # Add consistency noise
        consistency_noise = self._rng.normal(0, 0.05 * (1 - self.config.consistency))
        throttle = np.clip(throttle + consistency_noise, 0, 1)
        steering = np.clip(steering + consistency_noise * 0.5, -1, 1)

        return throttle, steering

    def _get_target_waypoint(self, state: BoatState) -> Waypoint:
        """Get current target waypoint."""
        if self._current_waypoint >= len(self.route):
            self._current_waypoint = 0

        wp = self.route[self._current_waypoint]

        # Check if reached waypoint
        dx = wp.x - state.position[0]
        dy = wp.y - state.position[1]
        distance = np.sqrt(dx**2 + dy**2)

        if distance < wp.acceptance_radius:
            self._current_waypoint += 1
            if self._current_waypoint >= len(self.route):
                if self.route.is_loop:
                    self._current_waypoint = 0
            return self._get_target_waypoint(state)

        return wp

    def _compute_steering(self, heading_error: float) -> float:
        """Compute steering from heading error."""
        # PD control
        kp = 2.0 * self.config.skill_level
        kd = 0.5 * self.config.skill_level

        derivative = heading_error - self._prev_heading_error
        self._prev_heading_error = heading_error

        steering = kp * heading_error + kd * derivative

        # Clamp
        return np.clip(steering, -1, 1)

    def _compute_throttle(
        self,
        state: BoatState,
        target_wp: Waypoint,
        competitors: Optional[List[BoatState]],
    ) -> float:
        """Compute throttle based on strategy."""
        base_throttle = 0.7 * self.config.skill_level

        # Target speed from waypoint or default
        target_speed = target_wp.target_speed or self._target_speed

        # Speed error
        speed_error = target_speed - state.speed

        # Adjust throttle
        throttle = base_throttle + 0.1 * speed_error

        # Strategy adjustments
        if self.config.strategy == AIStrategy.AGGRESSIVE:
            throttle *= 1.2
        elif self.config.strategy == AIStrategy.CONSERVATIVE:
            throttle *= 0.9

        # React to competitors if present
        if competitors and self.config.strategy == AIStrategy.ADAPTIVE:
            throttle = self._adapt_to_competitors(throttle, state, competitors)

        # Slow for tight turns
        heading_error = abs(self._prev_heading_error)
        if heading_error > 0.5:
            throttle *= (1 - 0.3 * heading_error)

        return np.clip(throttle, 0, 1)

    def _adapt_to_competitors(
        self,
        base_throttle: float,
        state: BoatState,
        competitors: List[BoatState],
    ) -> float:
        """Adapt throttle based on competitor positions."""
        my_pos = state.position[:2]

        # Find closest competitor ahead and behind
        ahead_distance = float("inf")
        behind_distance = float("inf")

        for comp in competitors:
            comp_pos = comp.position[:2]

            # Distance
            dist = np.linalg.norm(comp_pos - my_pos)

            # Direction relative to heading
            to_comp = comp_pos - my_pos
            angle = np.arctan2(to_comp[1], to_comp[0]) - state.heading
            angle = self._normalize_angle(angle)

            if abs(angle) < np.pi / 3:  # Ahead
                ahead_distance = min(ahead_distance, dist)
            elif abs(angle) > 2 * np.pi / 3:  # Behind
                behind_distance = min(behind_distance, dist)

        # Adjust throttle
        if ahead_distance < 20:
            # Close to boat ahead - draft or prepare to pass
            if self.config.aggression > 0.5:
                base_throttle *= 1.1  # Try to pass
            else:
                base_throttle *= 0.95  # Draft
        elif behind_distance < 20:
            # Being chased
            base_throttle *= 1.05  # Defend position

        return base_throttle

    def set_route(self, route: Route) -> None:
        """Set the race route."""
        self.route = route
        self._current_waypoint = 0

    def set_target_speed(self, speed: float) -> None:
        """Set target speed."""
        self._target_speed = speed

    def reset(self) -> None:
        """Reset AI state."""
        self._current_waypoint = 0
        self._heading_integral = 0.0
        self._speed_integral = 0.0
        self._prev_heading_error = 0.0

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


def create_ai_fleet(
    num_boats: int,
    route: Route,
    skill_range: Tuple[float, float] = (0.6, 0.95),
) -> List[AICompetitor]:
    """
    Create a fleet of AI competitors with varying skill.

    Args:
        num_boats: Number of AI boats
        route: Race route
        skill_range: Range of skill levels

    Returns:
        List of AICompetitor instances
    """
    competitors = []
    rng = np.random.default_rng()

    strategies = list(AIStrategy)

    for i in range(num_boats):
        skill = rng.uniform(skill_range[0], skill_range[1])
        strategy = rng.choice(strategies)

        config = AIConfig(
            skill_level=skill,
            reaction_time=0.1 + 0.2 * (1 - skill),
            aggression=rng.uniform(0.3, 0.8),
            consistency=skill * 0.9 + 0.1,
            strategy=strategy,
        )

        competitor = AICompetitor(config, route)
        competitors.append(competitor)

    return competitors
