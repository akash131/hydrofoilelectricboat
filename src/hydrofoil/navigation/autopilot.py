"""
Autopilot system for autonomous navigation.

This module provides high-level autonomous navigation capabilities
including waypoint following, speed control, and path tracking.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Callable
from enum import Enum, auto
import numpy as np

from hydrofoil.control.pid import PIDController, PIDGains
from hydrofoil.control.flight import FlightController, FlightControlOutput
from hydrofoil.navigation.waypoint import Waypoint, Route, RouteManager


class AutopilotMode(Enum):
    """Autopilot operating modes."""

    STANDBY = auto()  # Autopilot disengaged
    HEADING_HOLD = auto()  # Maintain heading
    SPEED_HOLD = auto()  # Maintain speed
    WAYPOINT = auto()  # Navigate to waypoint
    ROUTE = auto()  # Follow route
    LOITER = auto()  # Circle at position
    RETURN_HOME = auto()  # Return to home position
    DOCKING = auto()  # Precision docking


@dataclass
class AutopilotConfig:
    """Autopilot configuration."""

    # Heading control
    heading_gains: PIDGains = field(
        default_factory=lambda: PIDGains(kp=2.0, ki=0.1, kd=0.5)
    )
    max_roll_command: float = 0.5  # Maximum roll angle for turning [rad]

    # Speed control
    speed_gains: PIDGains = field(
        default_factory=lambda: PIDGains(kp=0.1, ki=0.02, kd=0.01)
    )

    # Cross-track control
    cross_track_gains: PIDGains = field(
        default_factory=lambda: PIDGains(kp=0.05, ki=0.005, kd=0.01)
    )
    max_cross_track_correction: float = 0.3  # Max heading correction [rad]

    # Waypoint tracking
    waypoint_acceptance_multiplier: float = 1.0
    anticipation_distance: float = 50.0  # Start turn before waypoint [m]

    # Speed limits
    min_speed: float = 2.0  # Minimum speed [m/s]
    max_speed: float = 20.0  # Maximum speed [m/s]

    # Loiter
    loiter_radius: float = 50.0  # Default loiter radius [m]
    loiter_direction: int = 1  # 1 = clockwise, -1 = counter-clockwise


@dataclass
class AutopilotState:
    """Current autopilot state."""

    mode: AutopilotMode
    target_heading: float  # Target heading [rad]
    target_speed: float  # Target speed [m/s]
    heading_error: float  # Current heading error [rad]
    speed_error: float  # Current speed error [m/s]
    cross_track_error: float  # Distance from track [m]
    distance_to_waypoint: float  # Distance to current waypoint [m]
    waypoint_name: str  # Current waypoint name
    route_progress: float  # Route completion [0-1]
    engaged: bool  # Whether autopilot is engaged


class Autopilot:
    """
    Full-featured autopilot for hydrofoil boats.

    Provides autonomous navigation capabilities including
    heading hold, speed control, waypoint navigation,
    route following, and loitering.
    """

    def __init__(
        self,
        flight_controller: FlightController,
        config: Optional[AutopilotConfig] = None,
    ):
        """
        Initialize autopilot.

        Args:
            flight_controller: Low-level flight controller
            config: Autopilot configuration
        """
        self.flight_controller = flight_controller
        self.config = config or AutopilotConfig()

        # Controllers
        self._heading_controller = PIDController(
            self.config.heading_gains,
            output_limits=(-self.config.max_roll_command, self.config.max_roll_command),
        )
        self._speed_controller = PIDController(
            self.config.speed_gains,
            output_limits=(0.0, 1.0),
        )
        self._cross_track_controller = PIDController(
            self.config.cross_track_gains,
            output_limits=(
                -self.config.max_cross_track_correction,
                self.config.max_cross_track_correction,
            ),
        )

        # State
        self._mode = AutopilotMode.STANDBY
        self._target_heading = 0.0
        self._target_speed = 10.0
        self._route_manager: Optional[RouteManager] = None
        self._home_position: Optional[np.ndarray] = None
        self._loiter_center: Optional[np.ndarray] = None

        # Docking
        self._dock_position: Optional[np.ndarray] = None
        self._dock_heading: Optional[float] = None

    @property
    def mode(self) -> AutopilotMode:
        """Get current autopilot mode."""
        return self._mode

    @property
    def is_engaged(self) -> bool:
        """Check if autopilot is engaged."""
        return self._mode != AutopilotMode.STANDBY

    def engage(self, mode: AutopilotMode = AutopilotMode.HEADING_HOLD) -> None:
        """Engage autopilot in specified mode."""
        self._mode = mode
        self._reset_controllers()

    def disengage(self) -> None:
        """Disengage autopilot."""
        self._mode = AutopilotMode.STANDBY
        self._reset_controllers()

    def set_heading(self, heading: float) -> None:
        """Set target heading [rad]."""
        self._target_heading = self._normalize_angle(heading)

    def set_speed(self, speed: float) -> None:
        """Set target speed [m/s]."""
        self._target_speed = np.clip(
            speed, self.config.min_speed, self.config.max_speed
        )

    def set_waypoint(self, waypoint: Waypoint) -> None:
        """Set single waypoint target."""
        self._route_manager = RouteManager(
            Route(name="SingleWP", waypoints=[waypoint])
        )
        self._mode = AutopilotMode.WAYPOINT

    def set_route(self, route: Route) -> None:
        """Set navigation route."""
        self._route_manager = RouteManager(route)
        self._mode = AutopilotMode.ROUTE

    def set_home(self, position: np.ndarray) -> None:
        """Set home position for return-to-home."""
        self._home_position = position.copy()

    def return_home(self) -> None:
        """Engage return-to-home mode."""
        if self._home_position is not None:
            home_wp = Waypoint.from_local(
                self._home_position[0],
                self._home_position[1],
                name="Home",
                acceptance_radius=20.0,
            )
            self.set_waypoint(home_wp)
            self._mode = AutopilotMode.RETURN_HOME

    def loiter_here(self) -> None:
        """Start loitering at current position."""
        self._mode = AutopilotMode.LOITER

    def set_loiter_position(self, position: np.ndarray) -> None:
        """Set loiter center position."""
        self._loiter_center = position.copy()

    def start_docking(
        self,
        dock_position: np.ndarray,
        dock_heading: float,
    ) -> None:
        """
        Start precision docking approach.

        Args:
            dock_position: Dock position [x, y] [m]
            dock_heading: Required approach heading [rad]
        """
        self._dock_position = dock_position.copy()
        self._dock_heading = dock_heading
        self._mode = AutopilotMode.DOCKING

    def compute(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        attitude: np.ndarray,
        height: float,
        time: float,
        dt: float,
    ) -> Tuple[FlightControlOutput, float]:
        """
        Compute autopilot outputs.

        Args:
            position: Current position [x, y, z] [m]
            velocity: Current velocity [vx, vy, vz] [m/s]
            heading: Current heading [rad]
            attitude: Current attitude [roll, pitch, yaw] [rad]
            height: Current ride height [m]
            time: Current time [s]
            dt: Time step [s]

        Returns:
            Tuple of (FlightControlOutput, throttle)
        """
        speed = np.linalg.norm(velocity[:2])

        if self._mode == AutopilotMode.STANDBY:
            # Passthrough - no autopilot control
            return self._compute_flight_control(
                attitude, height, speed, 0.0, dt
            ), 0.0

        # Calculate guidance commands based on mode
        target_heading, target_speed = self._compute_guidance(
            position, velocity, heading, time, dt
        )

        # Heading control
        heading_error = self._normalize_angle(target_heading - heading)
        roll_command = self._heading_controller.compute(heading_error, dt)

        # Speed control
        speed_error = target_speed - speed
        throttle = self._speed_controller.compute(speed_error, dt)

        # Apply roll command to flight controller
        self.flight_controller.set_target_roll(roll_command)

        # Get flight control outputs
        flight_output = self._compute_flight_control(
            attitude, height, speed, roll_command, dt
        )

        return flight_output, throttle

    def _compute_guidance(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        time: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Compute guidance commands based on mode."""
        if self._mode == AutopilotMode.HEADING_HOLD:
            return self._target_heading, self._target_speed

        elif self._mode == AutopilotMode.SPEED_HOLD:
            return heading, self._target_speed

        elif self._mode in (AutopilotMode.WAYPOINT, AutopilotMode.ROUTE, AutopilotMode.RETURN_HOME):
            return self._compute_waypoint_guidance(position, heading, time, dt)

        elif self._mode == AutopilotMode.LOITER:
            return self._compute_loiter_guidance(position, heading)

        elif self._mode == AutopilotMode.DOCKING:
            return self._compute_docking_guidance(position, heading, dt)

        return heading, self._target_speed

    def _compute_waypoint_guidance(
        self,
        position: np.ndarray,
        heading: float,
        time: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Compute guidance for waypoint navigation."""
        if self._route_manager is None:
            return heading, self._target_speed

        # Update route progress
        self._route_manager.update(position[:2], heading, time)

        current_wp = self._route_manager.current_waypoint
        if current_wp is None:
            return heading, 0.0  # Route complete

        # Calculate bearing to waypoint
        dx = current_wp.x - position[0]
        dy = current_wp.y - position[1]
        distance = np.sqrt(dx**2 + dy**2)
        bearing = np.arctan2(dy, dx)

        # Cross-track error correction
        cte = self._route_manager.get_cross_track_error(position[:2])
        cte_correction = self._cross_track_controller.compute(cte, dt)

        # Target heading with CTE correction
        target_heading = bearing - cte_correction

        # Target speed (from waypoint or default)
        target_speed = current_wp.target_speed or self._route_manager.route.default_speed

        # Slow down approaching waypoint
        if distance < self.config.anticipation_distance:
            slowdown = distance / self.config.anticipation_distance
            target_speed *= (0.5 + 0.5 * slowdown)

        return self._normalize_angle(target_heading), target_speed

    def _compute_loiter_guidance(
        self,
        position: np.ndarray,
        heading: float,
    ) -> Tuple[float, float]:
        """Compute guidance for loitering."""
        if self._loiter_center is None:
            self._loiter_center = position[:2].copy()

        center = self._loiter_center
        radius = self.config.loiter_radius
        direction = self.config.loiter_direction

        # Vector from center to position
        dx = position[0] - center[0]
        dy = position[1] - center[1]
        distance = np.sqrt(dx**2 + dy**2)

        # Angle from center
        angle = np.arctan2(dy, dx)

        # Target is tangent to circle
        if distance > radius * 1.2:
            # Too far - head toward circle
            target_heading = angle + np.pi
        elif distance < radius * 0.8:
            # Too close - head away from center
            target_heading = angle
        else:
            # On circle - follow tangent
            target_heading = angle + direction * np.pi / 2

        return self._normalize_angle(target_heading), self._target_speed * 0.5

    def _compute_docking_guidance(
        self,
        position: np.ndarray,
        heading: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Compute guidance for precision docking."""
        if self._dock_position is None or self._dock_heading is None:
            return heading, 0.0

        dx = self._dock_position[0] - position[0]
        dy = self._dock_position[1] - position[1]
        distance = np.sqrt(dx**2 + dy**2)

        # Approach phases
        if distance > 100:
            # Long approach - head toward dock
            target_heading = np.arctan2(dy, dx)
            target_speed = self._target_speed * 0.5
        elif distance > 20:
            # Short approach - align with dock heading
            bearing = np.arctan2(dy, dx)
            heading_error = self._normalize_angle(self._dock_heading - bearing)

            if abs(heading_error) > np.radians(30):
                # Not aligned - circle to align
                target_heading = bearing
            else:
                target_heading = self._dock_heading

            target_speed = 3.0
        else:
            # Final approach - slow and precise
            target_heading = self._dock_heading
            target_speed = max(1.0, distance * 0.1)

        return self._normalize_angle(target_heading), target_speed

    def _compute_flight_control(
        self,
        attitude: np.ndarray,
        height: float,
        speed: float,
        roll_command: float,
        dt: float,
    ) -> FlightControlOutput:
        """Get flight control output."""
        roll, pitch, yaw = attitude

        self.flight_controller.set_target_roll(roll_command)

        return self.flight_controller.compute(
            height=height,
            pitch=pitch,
            roll=roll,
            speed=speed,
            dt=dt,
        )

    def _reset_controllers(self) -> None:
        """Reset all controllers."""
        self._heading_controller.reset()
        self._speed_controller.reset()
        self._cross_track_controller.reset()

    def get_state(
        self,
        position: np.ndarray,
        heading: float,
        speed: float,
    ) -> AutopilotState:
        """Get current autopilot state."""
        wp_name = ""
        wp_distance = 0.0
        route_progress = 0.0
        cte = 0.0

        if self._route_manager:
            current_wp = self._route_manager.current_waypoint
            if current_wp:
                wp_name = current_wp.name
                dx = current_wp.x - position[0]
                dy = current_wp.y - position[1]
                wp_distance = np.sqrt(dx**2 + dy**2)
            route_progress = self._route_manager.progress
            cte = self._route_manager.get_cross_track_error(position[:2])

        return AutopilotState(
            mode=self._mode,
            target_heading=self._target_heading,
            target_speed=self._target_speed,
            heading_error=self._normalize_angle(self._target_heading - heading),
            speed_error=self._target_speed - speed,
            cross_track_error=cte,
            distance_to_waypoint=wp_distance,
            waypoint_name=wp_name,
            route_progress=route_progress,
            engaged=self.is_engaged,
        )

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
