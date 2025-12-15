"""
Waypoint and route management.

This module provides waypoint definition and route management
for autonomous navigation.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Iterator, Dict, Any
from enum import Enum
import numpy as np
import json
from pathlib import Path


class WaypointType(Enum):
    """Types of waypoints."""

    STANDARD = "standard"  # Normal navigation waypoint
    GATE = "gate"  # Racing gate to pass through
    MARK = "mark"  # Racing mark to round
    DOCK = "dock"  # Docking waypoint
    ANCHOR = "anchor"  # Anchoring position
    LOITER = "loiter"  # Loiter/hold position
    SPEED_ZONE = "speed_zone"  # Speed change zone


@dataclass
class Waypoint:
    """Navigation waypoint."""

    latitude: float  # Latitude [deg]
    longitude: float  # Longitude [deg]
    name: str = ""
    waypoint_type: WaypointType = WaypointType.STANDARD
    target_speed: Optional[float] = None  # Target speed at waypoint [m/s]
    acceptance_radius: float = 10.0  # Waypoint capture radius [m]
    altitude: float = 0.0  # Target ride height [m] (for foiling)
    heading: Optional[float] = None  # Required exit heading [rad]
    loiter_time: float = 0.0  # Time to loiter at waypoint [s]
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Local coordinates (computed)
    x: float = field(default=0.0, repr=False)
    y: float = field(default=0.0, repr=False)

    def __post_init__(self):
        """Convert type string to enum if needed."""
        if isinstance(self.waypoint_type, str):
            self.waypoint_type = WaypointType(self.waypoint_type)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "name": self.name,
            "type": self.waypoint_type.value,
            "target_speed": self.target_speed,
            "acceptance_radius": self.acceptance_radius,
            "altitude": self.altitude,
            "heading": self.heading,
            "loiter_time": self.loiter_time,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Waypoint":
        """Create from dictionary."""
        return cls(
            latitude=data["latitude"],
            longitude=data["longitude"],
            name=data.get("name", ""),
            waypoint_type=WaypointType(data.get("type", "standard")),
            target_speed=data.get("target_speed"),
            acceptance_radius=data.get("acceptance_radius", 10.0),
            altitude=data.get("altitude", 0.0),
            heading=data.get("heading"),
            loiter_time=data.get("loiter_time", 0.0),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_local(
        cls,
        x: float,
        y: float,
        name: str = "",
        **kwargs,
    ) -> "Waypoint":
        """Create waypoint from local coordinates."""
        wp = cls(latitude=0.0, longitude=0.0, name=name, **kwargs)
        wp.x = x
        wp.y = y
        return wp

    def distance_to(self, other: "Waypoint") -> float:
        """Calculate distance to another waypoint [m]."""
        dx = other.x - self.x
        dy = other.y - self.y
        return np.sqrt(dx**2 + dy**2)

    def bearing_to(self, other: "Waypoint") -> float:
        """Calculate bearing to another waypoint [rad]."""
        dx = other.x - self.x
        dy = other.y - self.y
        return np.arctan2(dy, dx)


@dataclass
class Route:
    """Navigation route (sequence of waypoints)."""

    name: str
    waypoints: List[Waypoint]
    is_loop: bool = False  # Whether route loops back to start
    default_speed: float = 10.0  # Default target speed [m/s]

    def __len__(self) -> int:
        return len(self.waypoints)

    def __getitem__(self, index: int) -> Waypoint:
        return self.waypoints[index]

    def __iter__(self) -> Iterator[Waypoint]:
        return iter(self.waypoints)

    @property
    def total_distance(self) -> float:
        """Calculate total route distance [m]."""
        if len(self.waypoints) < 2:
            return 0.0

        distance = sum(
            self.waypoints[i].distance_to(self.waypoints[i + 1])
            for i in range(len(self.waypoints) - 1)
        )

        if self.is_loop:
            distance += self.waypoints[-1].distance_to(self.waypoints[0])

        return distance

    @property
    def estimated_time(self) -> float:
        """Estimate route completion time [s]."""
        if self.default_speed <= 0:
            return float("inf")

        time = 0.0
        for i in range(len(self.waypoints) - 1):
            wp = self.waypoints[i]
            next_wp = self.waypoints[i + 1]

            speed = wp.target_speed or self.default_speed
            distance = wp.distance_to(next_wp)
            time += distance / speed
            time += wp.loiter_time

        return time

    def add_waypoint(self, waypoint: Waypoint) -> None:
        """Add waypoint to route."""
        self.waypoints.append(waypoint)

    def insert_waypoint(self, index: int, waypoint: Waypoint) -> None:
        """Insert waypoint at index."""
        self.waypoints.insert(index, waypoint)

    def remove_waypoint(self, index: int) -> Waypoint:
        """Remove waypoint at index."""
        return self.waypoints.pop(index)

    def reverse(self) -> "Route":
        """Create reversed route."""
        return Route(
            name=f"{self.name}_reversed",
            waypoints=list(reversed(self.waypoints)),
            is_loop=self.is_loop,
            default_speed=self.default_speed,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "waypoints": [wp.to_dict() for wp in self.waypoints],
            "is_loop": self.is_loop,
            "default_speed": self.default_speed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Route":
        """Create from dictionary."""
        waypoints = [Waypoint.from_dict(wp) for wp in data["waypoints"]]
        return cls(
            name=data["name"],
            waypoints=waypoints,
            is_loop=data.get("is_loop", False),
            default_speed=data.get("default_speed", 10.0),
        )

    def save(self, path: str) -> None:
        """Save route to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Route":
        """Load route from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


class RouteManager:
    """
    Manages navigation along a route.

    Handles waypoint sequencing, progress tracking, and
    route state management.
    """

    def __init__(self, route: Route):
        """
        Initialize route manager.

        Args:
            route: Navigation route
        """
        self.route = route
        self.current_index = 0
        self.loiter_start_time: Optional[float] = None
        self.completed = False

    @property
    def current_waypoint(self) -> Optional[Waypoint]:
        """Get current target waypoint."""
        if self.completed or self.current_index >= len(self.route):
            return None
        return self.route[self.current_index]

    @property
    def next_waypoint(self) -> Optional[Waypoint]:
        """Get next waypoint after current."""
        next_idx = self.current_index + 1
        if next_idx >= len(self.route):
            if self.route.is_loop:
                return self.route[0]
            return None
        return self.route[next_idx]

    @property
    def previous_waypoint(self) -> Optional[Waypoint]:
        """Get previous waypoint."""
        if self.current_index == 0:
            if self.route.is_loop:
                return self.route[-1]
            return None
        return self.route[self.current_index - 1]

    @property
    def progress(self) -> float:
        """Get route progress [0-1]."""
        if len(self.route) == 0:
            return 1.0
        return self.current_index / len(self.route)

    @property
    def remaining_distance(self) -> float:
        """Get remaining distance to complete route [m]."""
        if self.completed:
            return 0.0

        distance = 0.0
        for i in range(self.current_index, len(self.route) - 1):
            distance += self.route[i].distance_to(self.route[i + 1])

        return distance

    def update(
        self,
        position: np.ndarray,
        heading: float,
        time: float,
    ) -> bool:
        """
        Update route progress.

        Args:
            position: Current position [x, y] [m]
            heading: Current heading [rad]
            time: Current time [s]

        Returns:
            True if waypoint was reached
        """
        if self.completed:
            return False

        current = self.current_waypoint
        if current is None:
            return False

        # Check if within acceptance radius
        dx = current.x - position[0]
        dy = current.y - position[1]
        distance = np.sqrt(dx**2 + dy**2)

        if distance < current.acceptance_radius:
            # Check heading requirement
            if current.heading is not None:
                heading_error = abs(self._normalize_angle(heading - current.heading))
                if heading_error > np.radians(30):
                    return False

            # Handle loiter
            if current.loiter_time > 0:
                if self.loiter_start_time is None:
                    self.loiter_start_time = time
                    return False

                if time - self.loiter_start_time < current.loiter_time:
                    return False

            # Waypoint reached - advance
            self.loiter_start_time = None
            return self._advance_waypoint()

        return False

    def _advance_waypoint(self) -> bool:
        """Advance to next waypoint."""
        self.current_index += 1

        if self.current_index >= len(self.route):
            if self.route.is_loop:
                self.current_index = 0
            else:
                self.completed = True
                return True

        return True

    def skip_waypoint(self) -> None:
        """Skip current waypoint."""
        self._advance_waypoint()

    def go_to_waypoint(self, index: int) -> None:
        """Jump to specific waypoint."""
        if 0 <= index < len(self.route):
            self.current_index = index
            self.loiter_start_time = None
            self.completed = False

    def restart(self) -> None:
        """Restart route from beginning."""
        self.current_index = 0
        self.loiter_start_time = None
        self.completed = False

    def get_cross_track_error(self, position: np.ndarray) -> float:
        """
        Calculate cross-track error (distance from ideal path).

        Args:
            position: Current position [x, y] [m]

        Returns:
            Cross-track error [m] (positive = right of track)
        """
        prev = self.previous_waypoint
        curr = self.current_waypoint

        if prev is None or curr is None:
            return 0.0

        # Vector from previous to current waypoint
        track_x = curr.x - prev.x
        track_y = curr.y - prev.y
        track_len = np.sqrt(track_x**2 + track_y**2)

        if track_len < 1e-6:
            return 0.0

        # Vector from previous waypoint to position
        pos_x = position[0] - prev.x
        pos_y = position[1] - prev.y

        # Cross-track error (cross product)
        cte = (track_x * pos_y - track_y * pos_x) / track_len

        return cte

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


def create_simple_route(
    waypoints: List[tuple],
    name: str = "SimpleRoute",
    **kwargs,
) -> Route:
    """
    Create a simple route from coordinate tuples.

    Args:
        waypoints: List of (x, y) tuples
        name: Route name
        **kwargs: Additional Route arguments

    Returns:
        Route object
    """
    wps = [
        Waypoint.from_local(x, y, name=f"WP{i}")
        for i, (x, y) in enumerate(waypoints)
    ]
    return Route(name=name, waypoints=wps, **kwargs)


def create_race_course(
    start: tuple,
    marks: List[tuple],
    finish: Optional[tuple] = None,
    gate_width: float = 50.0,
) -> Route:
    """
    Create a racing course with marks.

    Args:
        start: Start position (x, y)
        marks: List of mark positions
        finish: Finish position (or return to start)
        gate_width: Width of start/finish gate [m]

    Returns:
        Racing route
    """
    waypoints = []

    # Start waypoint
    waypoints.append(Waypoint.from_local(
        start[0], start[1],
        name="Start",
        waypoint_type=WaypointType.GATE,
        acceptance_radius=gate_width / 2,
    ))

    # Racing marks
    for i, mark in enumerate(marks):
        waypoints.append(Waypoint.from_local(
            mark[0], mark[1],
            name=f"Mark{i + 1}",
            waypoint_type=WaypointType.MARK,
            acceptance_radius=20.0,
        ))

    # Finish
    if finish:
        waypoints.append(Waypoint.from_local(
            finish[0], finish[1],
            name="Finish",
            waypoint_type=WaypointType.GATE,
            acceptance_radius=gate_width / 2,
        ))
    else:
        # Return to start
        waypoints.append(Waypoint.from_local(
            start[0], start[1],
            name="Finish",
            waypoint_type=WaypointType.GATE,
            acceptance_radius=gate_width / 2,
        ))

    return Route(name="RaceCourse", waypoints=waypoints)
