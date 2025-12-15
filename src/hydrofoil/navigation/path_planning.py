"""
Path planning and obstacle avoidance.

This module provides path planning algorithms and obstacle
avoidance capabilities for safe autonomous navigation.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Set
from enum import Enum
import numpy as np
from heapq import heappush, heappop

from hydrofoil.navigation.waypoint import Waypoint, Route


@dataclass
class Obstacle:
    """Obstacle definition."""

    x: float  # Center x position [m]
    y: float  # Center y position [m]
    radius: float  # Obstacle radius [m]
    name: str = ""
    is_static: bool = True
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def distance_to(self, x: float, y: float) -> float:
        """Distance from point to obstacle edge."""
        dx = x - self.x
        dy = y - self.y
        return np.sqrt(dx**2 + dy**2) - self.radius

    def contains(self, x: float, y: float) -> bool:
        """Check if point is inside obstacle."""
        return self.distance_to(x, y) < 0

    def predict_position(self, dt: float) -> Tuple[float, float]:
        """Predict position after time dt."""
        return (
            self.x + self.velocity[0] * dt,
            self.y + self.velocity[1] * dt,
        )


@dataclass
class NavigationArea:
    """Define navigable area boundaries."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    obstacles: List[Obstacle] = field(default_factory=list)

    def is_in_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Check if point is within bounds."""
        return (
            self.min_x + margin <= x <= self.max_x - margin
            and self.min_y + margin <= y <= self.max_y - margin
        )

    def is_clear(self, x: float, y: float, safety_margin: float = 5.0) -> bool:
        """Check if point is clear of obstacles."""
        if not self.is_in_bounds(x, y, safety_margin):
            return False

        for obs in self.obstacles:
            if obs.distance_to(x, y) < safety_margin:
                return False

        return True

    def get_clearance(self, x: float, y: float) -> float:
        """Get minimum clearance to any obstacle."""
        if not self.is_in_bounds(x, y):
            return -1.0

        min_clearance = min(
            x - self.min_x,
            self.max_x - x,
            y - self.min_y,
            self.max_y - y,
        )

        for obs in self.obstacles:
            min_clearance = min(min_clearance, obs.distance_to(x, y))

        return min_clearance


class PathPlanner:
    """
    Path planning using A* algorithm.

    Plans optimal paths through environments with obstacles.
    """

    def __init__(
        self,
        area: NavigationArea,
        grid_resolution: float = 10.0,
        safety_margin: float = 10.0,
    ):
        """
        Initialize path planner.

        Args:
            area: Navigation area definition
            grid_resolution: Planning grid resolution [m]
            safety_margin: Minimum clearance from obstacles [m]
        """
        self.area = area
        self.resolution = grid_resolution
        self.safety_margin = safety_margin

        # Create occupancy grid
        self._create_grid()

    def _create_grid(self) -> None:
        """Create occupancy grid for planning."""
        self.nx = int((self.area.max_x - self.area.min_x) / self.resolution) + 1
        self.ny = int((self.area.max_y - self.area.min_y) / self.resolution) + 1

        self.grid = np.zeros((self.nx, self.ny), dtype=bool)

        # Mark obstacles
        for i in range(self.nx):
            for j in range(self.ny):
                x = self.area.min_x + i * self.resolution
                y = self.area.min_y + j * self.resolution

                if not self.area.is_clear(x, y, self.safety_margin):
                    self.grid[i, j] = True

    def _to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        i = int((x - self.area.min_x) / self.resolution)
        j = int((y - self.area.min_y) / self.resolution)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1)

    def _to_world(self, i: int, j: int) -> Tuple[float, float]:
        """Convert grid indices to world coordinates."""
        x = self.area.min_x + i * self.resolution
        y = self.area.min_y + j * self.resolution
        return x, y

    def plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Plan path from start to goal using A*.

        Args:
            start: Start position (x, y) [m]
            goal: Goal position (x, y) [m]

        Returns:
            List of waypoints or None if no path found
        """
        start_grid = self._to_grid(start[0], start[1])
        goal_grid = self._to_grid(goal[0], goal[1])

        # Check if start/goal are valid
        if self.grid[start_grid[0], start_grid[1]]:
            return None  # Start in obstacle
        if self.grid[goal_grid[0], goal_grid[1]]:
            return None  # Goal in obstacle

        # A* search
        open_set = []
        heappush(open_set, (0, start_grid))

        came_from = {}
        g_score = {start_grid: 0}
        f_score = {start_grid: self._heuristic(start_grid, goal_grid)}

        closed_set: Set[Tuple[int, int]] = set()

        while open_set:
            _, current = heappop(open_set)

            if current == goal_grid:
                return self._reconstruct_path(came_from, current)

            if current in closed_set:
                continue
            closed_set.add(current)

            for neighbor in self._get_neighbors(current):
                if neighbor in closed_set:
                    continue
                if self.grid[neighbor[0], neighbor[1]]:
                    continue

                tentative_g = g_score[current] + self._distance(current, neighbor)

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal_grid)
                    heappush(open_set, (f_score[neighbor], neighbor))

        return None  # No path found

    def _get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get valid neighboring grid cells."""
        i, j = node
        neighbors = []

        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue

                ni, nj = i + di, j + dj

                if 0 <= ni < self.nx and 0 <= nj < self.ny:
                    neighbors.append((ni, nj))

        return neighbors

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Euclidean distance heuristic."""
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2) * self.resolution

    def _distance(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Distance between adjacent cells."""
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2) * self.resolution

    def _reconstruct_path(
        self,
        came_from: dict,
        current: Tuple[int, int],
    ) -> List[Tuple[float, float]]:
        """Reconstruct path from A* result."""
        path_grid = [current]
        while current in came_from:
            current = came_from[current]
            path_grid.append(current)

        path_grid.reverse()

        # Convert to world coordinates
        path = [self._to_world(i, j) for i, j in path_grid]

        # Simplify path
        return self._simplify_path(path)

    def _simplify_path(
        self,
        path: List[Tuple[float, float]],
        tolerance: float = 5.0,
    ) -> List[Tuple[float, float]]:
        """Simplify path using Douglas-Peucker algorithm."""
        if len(path) < 3:
            return path

        # Find point with maximum distance from line
        start = np.array(path[0])
        end = np.array(path[-1])

        max_dist = 0
        max_idx = 0

        for i in range(1, len(path) - 1):
            point = np.array(path[i])
            dist = self._point_line_distance(point, start, end)

            if dist > max_dist:
                max_dist = dist
                max_idx = i

        if max_dist > tolerance:
            # Recursively simplify
            left = self._simplify_path(path[: max_idx + 1], tolerance)
            right = self._simplify_path(path[max_idx:], tolerance)
            return left[:-1] + right
        else:
            return [path[0], path[-1]]

    @staticmethod
    def _point_line_distance(
        point: np.ndarray,
        line_start: np.ndarray,
        line_end: np.ndarray,
    ) -> float:
        """Calculate perpendicular distance from point to line."""
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)

        if line_len < 1e-6:
            return np.linalg.norm(point - line_start)

        line_unit = line_vec / line_len
        point_vec = point - line_start

        # Project point onto line
        proj_length = np.dot(point_vec, line_unit)
        proj_length = np.clip(proj_length, 0, line_len)

        closest = line_start + proj_length * line_unit
        return np.linalg.norm(point - closest)

    def plan_route(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        intermediate_waypoints: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Route]:
        """
        Plan a complete route with optional intermediate waypoints.

        Args:
            start: Start position
            goal: Goal position
            intermediate_waypoints: Optional intermediate points

        Returns:
            Route object or None if planning fails
        """
        all_points = [start]
        if intermediate_waypoints:
            all_points.extend(intermediate_waypoints)
        all_points.append(goal)

        full_path = []

        for i in range(len(all_points) - 1):
            segment = self.plan(all_points[i], all_points[i + 1])
            if segment is None:
                return None

            if full_path:
                segment = segment[1:]  # Avoid duplicating waypoints
            full_path.extend(segment)

        # Convert to waypoints
        waypoints = [
            Waypoint.from_local(x, y, name=f"WP{i}")
            for i, (x, y) in enumerate(full_path)
        ]

        return Route(name="PlannedRoute", waypoints=waypoints)


class ObstacleAvoidance:
    """
    Real-time obstacle avoidance.

    Provides reactive obstacle avoidance for detected obstacles.
    """

    def __init__(
        self,
        detection_range: float = 100.0,
        safety_distance: float = 20.0,
        avoidance_gain: float = 1.0,
    ):
        """
        Initialize obstacle avoidance.

        Args:
            detection_range: Maximum detection range [m]
            safety_distance: Minimum safe distance [m]
            avoidance_gain: Avoidance response gain
        """
        self.detection_range = detection_range
        self.safety_distance = safety_distance
        self.avoidance_gain = avoidance_gain

        self.detected_obstacles: List[Obstacle] = []

    def update_obstacles(self, obstacles: List[Obstacle]) -> None:
        """Update detected obstacles."""
        self.detected_obstacles = obstacles

    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Add detected obstacle."""
        self.detected_obstacles.append(obstacle)

    def clear_obstacles(self) -> None:
        """Clear all detected obstacles."""
        self.detected_obstacles.clear()

    def compute_avoidance(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        desired_heading: float,
    ) -> Tuple[float, float]:
        """
        Compute avoidance heading and speed adjustments.

        Uses artificial potential field method.

        Args:
            position: Current position [x, y] [m]
            velocity: Current velocity [vx, vy] [m/s]
            desired_heading: Desired heading without obstacles [rad]

        Returns:
            Tuple of (adjusted heading, speed factor)
        """
        if not self.detected_obstacles:
            return desired_heading, 1.0

        # Calculate repulsive force from obstacles
        repulsive_force = np.zeros(2)
        min_distance = float("inf")

        for obs in self.detected_obstacles:
            dx = position[0] - obs.x
            dy = position[1] - obs.y
            distance = np.sqrt(dx**2 + dy**2) - obs.radius

            if distance < self.detection_range:
                min_distance = min(min_distance, distance)

                if distance < self.safety_distance:
                    # Repulsive force inversely proportional to distance
                    if distance < 0.1:
                        distance = 0.1

                    force_magnitude = self.avoidance_gain * (
                        1.0 / distance - 1.0 / self.safety_distance
                    )

                    # Direction away from obstacle
                    direction = np.array([dx, dy])
                    direction /= np.linalg.norm(direction)

                    repulsive_force += force_magnitude * direction

        # Combine with desired direction
        desired_direction = np.array([
            np.cos(desired_heading),
            np.sin(desired_heading),
        ])

        combined = desired_direction + repulsive_force

        # Calculate adjusted heading
        adjusted_heading = np.arctan2(combined[1], combined[0])

        # Calculate speed factor (slow down near obstacles)
        if min_distance < self.safety_distance:
            speed_factor = max(0.2, min_distance / self.safety_distance)
        else:
            speed_factor = 1.0

        return adjusted_heading, speed_factor

    def is_path_clear(
        self,
        start: np.ndarray,
        end: np.ndarray,
        check_interval: float = 5.0,
    ) -> bool:
        """
        Check if path between two points is clear.

        Args:
            start: Start position [x, y] [m]
            end: End position [x, y] [m]
            check_interval: Distance between checks [m]

        Returns:
            True if path is clear
        """
        direction = end - start
        distance = np.linalg.norm(direction)

        if distance < 0.1:
            return True

        direction /= distance
        num_checks = int(distance / check_interval) + 1

        for i in range(num_checks):
            point = start + direction * (i * check_interval)

            for obs in self.detected_obstacles:
                if obs.distance_to(point[0], point[1]) < self.safety_distance:
                    return False

        return True

    def get_closest_obstacle(
        self,
        position: np.ndarray,
    ) -> Optional[Tuple[Obstacle, float]]:
        """
        Get closest obstacle and distance.

        Args:
            position: Current position [x, y] [m]

        Returns:
            Tuple of (obstacle, distance) or None
        """
        if not self.detected_obstacles:
            return None

        closest = None
        min_dist = float("inf")

        for obs in self.detected_obstacles:
            dist = obs.distance_to(position[0], position[1])
            if dist < min_dist:
                min_dist = dist
                closest = obs

        if closest:
            return closest, min_dist
        return None


class CollisionPrediction:
    """
    Predict potential collisions with moving obstacles.
    """

    def __init__(
        self,
        prediction_horizon: float = 30.0,
        time_step: float = 1.0,
    ):
        """
        Initialize collision prediction.

        Args:
            prediction_horizon: How far ahead to predict [s]
            time_step: Prediction time step [s]
        """
        self.horizon = prediction_horizon
        self.dt = time_step

    def predict_collision(
        self,
        boat_position: np.ndarray,
        boat_velocity: np.ndarray,
        obstacle: Obstacle,
        safety_margin: float = 10.0,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """
        Predict collision with moving obstacle.

        Args:
            boat_position: Boat position [x, y] [m]
            boat_velocity: Boat velocity [vx, vy] [m/s]
            obstacle: Moving obstacle
            safety_margin: Additional safety margin [m]

        Returns:
            Tuple of (time to collision, collision point) or None
        """
        for t in np.arange(0, self.horizon, self.dt):
            # Predicted positions
            boat_pred = boat_position + boat_velocity * t
            obs_pred = np.array(obstacle.predict_position(t))

            # Check distance
            distance = np.linalg.norm(boat_pred - obs_pred)

            if distance < obstacle.radius + safety_margin:
                return t, boat_pred

        return None

    def find_safe_velocity(
        self,
        boat_position: np.ndarray,
        desired_velocity: np.ndarray,
        obstacles: List[Obstacle],
        safety_margin: float = 10.0,
    ) -> np.ndarray:
        """
        Find safe velocity that avoids collisions.

        Uses velocity obstacles method.

        Args:
            boat_position: Current position [m]
            desired_velocity: Desired velocity [m/s]
            obstacles: List of moving obstacles
            safety_margin: Safety margin [m]

        Returns:
            Safe velocity [m/s]
        """
        safe_velocity = desired_velocity.copy()

        for obs in obstacles:
            collision = self.predict_collision(
                boat_position, safe_velocity, obs, safety_margin
            )

            if collision is not None:
                ttc, collision_point = collision

                # Adjust velocity to avoid
                relative_pos = np.array([obs.x, obs.y]) - boat_position
                relative_vel = obs.velocity - safe_velocity

                # Perpendicular direction
                perp = np.array([-relative_pos[1], relative_pos[0]])
                perp /= np.linalg.norm(perp) + 1e-6

                # Adjust velocity
                adjustment = perp * (safety_margin / ttc)
                safe_velocity = safe_velocity + adjustment

        return safe_velocity
