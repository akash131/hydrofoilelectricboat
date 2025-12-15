"""Navigation and autopilot systems."""

from hydrofoil.navigation.waypoint import Waypoint, Route, RouteManager
from hydrofoil.navigation.autopilot import Autopilot, AutopilotMode, AutopilotConfig
from hydrofoil.navigation.path_planning import PathPlanner, ObstacleAvoidance

__all__ = [
    "Waypoint",
    "Route",
    "RouteManager",
    "Autopilot",
    "AutopilotMode",
    "AutopilotConfig",
    "PathPlanner",
    "ObstacleAvoidance",
]
