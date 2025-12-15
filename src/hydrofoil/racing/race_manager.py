"""
Race management system.

This module provides race organization, timing, and results
management for competitive scenarios.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum, auto
import json
from pathlib import Path


class RaceStatus(Enum):
    """Race status states."""

    SCHEDULED = auto()
    STARTING = auto()
    IN_PROGRESS = auto()
    FINISHED = auto()
    CANCELLED = auto()


@dataclass
class RaceResult:
    """Individual race result."""

    boat_name: str
    position: int
    finish_time: Optional[float]  # seconds
    laps_completed: int
    total_distance: float  # meters
    avg_speed: float  # m/s
    max_speed: float  # m/s
    energy_used: float  # Wh
    dnf: bool = False  # Did Not Finish
    dsq: bool = False  # Disqualified
    penalty_time: float = 0.0  # seconds


@dataclass
class RaceInfo:
    """Race information."""

    race_id: str
    name: str
    description: str = ""
    course_name: str = ""
    num_laps: int = 1
    scheduled_start: Optional[datetime] = None
    actual_start: Optional[datetime] = None
    status: RaceStatus = RaceStatus.SCHEDULED
    results: List[RaceResult] = field(default_factory=list)
    weather_conditions: Dict[str, Any] = field(default_factory=dict)


class RaceManager:
    """
    Manages race events and results.

    Handles timing, penalties, and results tracking.
    """

    def __init__(self):
        """Initialize race manager."""
        self.races: Dict[str, RaceInfo] = {}
        self._current_race: Optional[str] = None
        self._lap_times: Dict[str, List[float]] = {}  # boat_name -> lap times
        self._split_times: Dict[str, Dict[int, float]] = {}  # boat -> {waypoint: time}

    def create_race(
        self,
        race_id: str,
        name: str,
        course_name: str = "",
        num_laps: int = 1,
        description: str = "",
    ) -> RaceInfo:
        """
        Create a new race.

        Args:
            race_id: Unique race identifier
            name: Race name
            course_name: Course name
            num_laps: Number of laps
            description: Race description

        Returns:
            RaceInfo object
        """
        race = RaceInfo(
            race_id=race_id,
            name=name,
            course_name=course_name,
            num_laps=num_laps,
            description=description,
        )
        self.races[race_id] = race
        return race

    def start_race(self, race_id: str) -> None:
        """Start a race."""
        if race_id not in self.races:
            raise ValueError(f"Race {race_id} not found")

        race = self.races[race_id]
        race.status = RaceStatus.IN_PROGRESS
        race.actual_start = datetime.now()
        self._current_race = race_id
        self._lap_times.clear()
        self._split_times.clear()

    def record_lap(self, boat_name: str, lap_time: float) -> None:
        """Record a lap time."""
        if boat_name not in self._lap_times:
            self._lap_times[boat_name] = []
        self._lap_times[boat_name].append(lap_time)

    def record_split(self, boat_name: str, waypoint: int, time: float) -> None:
        """Record a split time at waypoint."""
        if boat_name not in self._split_times:
            self._split_times[boat_name] = {}
        self._split_times[boat_name][waypoint] = time

    def record_finish(
        self,
        boat_name: str,
        finish_time: float,
        laps: int,
        distance: float,
        avg_speed: float,
        max_speed: float,
        energy: float,
    ) -> RaceResult:
        """
        Record a boat finishing.

        Args:
            boat_name: Boat name
            finish_time: Finish time [s]
            laps: Laps completed
            distance: Total distance [m]
            avg_speed: Average speed [m/s]
            max_speed: Maximum speed [m/s]
            energy: Energy used [Wh]

        Returns:
            RaceResult object
        """
        if not self._current_race:
            raise ValueError("No active race")

        race = self.races[self._current_race]

        # Calculate position
        position = len(race.results) + 1

        result = RaceResult(
            boat_name=boat_name,
            position=position,
            finish_time=finish_time,
            laps_completed=laps,
            total_distance=distance,
            avg_speed=avg_speed,
            max_speed=max_speed,
            energy_used=energy,
        )

        race.results.append(result)
        return result

    def record_dnf(self, boat_name: str, reason: str = "") -> RaceResult:
        """Record a Did Not Finish."""
        if not self._current_race:
            raise ValueError("No active race")

        race = self.races[self._current_race]

        result = RaceResult(
            boat_name=boat_name,
            position=0,
            finish_time=None,
            laps_completed=0,
            total_distance=0,
            avg_speed=0,
            max_speed=0,
            energy_used=0,
            dnf=True,
        )

        race.results.append(result)
        return result

    def apply_penalty(self, boat_name: str, penalty_seconds: float) -> None:
        """Apply a time penalty to a boat."""
        if not self._current_race:
            return

        race = self.races[self._current_race]

        for result in race.results:
            if result.boat_name == boat_name:
                result.penalty_time += penalty_seconds
                break

    def disqualify(self, boat_name: str) -> None:
        """Disqualify a boat."""
        if not self._current_race:
            return

        race = self.races[self._current_race]

        for result in race.results:
            if result.boat_name == boat_name:
                result.dsq = True
                result.position = 0
                break

    def finish_race(self) -> RaceInfo:
        """End the current race and finalize results."""
        if not self._current_race:
            raise ValueError("No active race")

        race = self.races[self._current_race]
        race.status = RaceStatus.FINISHED

        # Recalculate positions with penalties
        self._recalculate_positions(race)

        self._current_race = None
        return race

    def _recalculate_positions(self, race: RaceInfo) -> None:
        """Recalculate positions after penalties."""
        # Separate finished, DNF, and DSQ
        finished = [r for r in race.results if not r.dnf and not r.dsq]
        dnf = [r for r in race.results if r.dnf]
        dsq = [r for r in race.results if r.dsq]

        # Sort finished by adjusted time
        finished.sort(key=lambda r: r.finish_time + r.penalty_time)

        # Assign positions
        for i, result in enumerate(finished):
            result.position = i + 1

        # DNF boats get position after last finisher
        next_pos = len(finished) + 1
        for result in dnf:
            result.position = next_pos
            next_pos += 1

        # DSQ boats at the end
        for result in dsq:
            result.position = next_pos
            next_pos += 1

    def get_standings(self, race_id: str) -> List[Dict[str, Any]]:
        """Get race standings."""
        if race_id not in self.races:
            return []

        race = self.races[race_id]
        standings = []

        for result in sorted(race.results, key=lambda r: r.position):
            standing = {
                "position": result.position,
                "boat_name": result.boat_name,
                "finish_time": result.finish_time,
                "penalty_time": result.penalty_time,
                "adjusted_time": result.finish_time + result.penalty_time if result.finish_time else None,
                "laps": result.laps_completed,
                "avg_speed_kts": result.avg_speed * 1.944,
                "max_speed_kts": result.max_speed * 1.944,
                "dnf": result.dnf,
                "dsq": result.dsq,
            }
            standings.append(standing)

        return standings

    def get_lap_times(self, boat_name: str) -> List[float]:
        """Get lap times for a boat."""
        return self._lap_times.get(boat_name, [])

    def get_fastest_lap(self, race_id: str) -> Optional[Dict[str, Any]]:
        """Get fastest lap in a race."""
        fastest = None
        fastest_time = float("inf")
        fastest_boat = ""

        for boat_name, laps in self._lap_times.items():
            for i, lap_time in enumerate(laps):
                if lap_time < fastest_time:
                    fastest_time = lap_time
                    fastest_boat = boat_name
                    fastest = {"lap": i + 1, "time": lap_time}

        if fastest:
            fastest["boat_name"] = fastest_boat

        return fastest

    def save_results(self, race_id: str, filepath: str) -> None:
        """Save race results to file."""
        if race_id not in self.races:
            return

        race = self.races[race_id]

        data = {
            "race_id": race.race_id,
            "name": race.name,
            "course": race.course_name,
            "num_laps": race.num_laps,
            "status": race.status.name,
            "start_time": race.actual_start.isoformat() if race.actual_start else None,
            "standings": self.get_standings(race_id),
            "fastest_lap": self.get_fastest_lap(race_id),
            "weather": race.weather_conditions,
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load_results(self, filepath: str) -> RaceInfo:
        """Load race results from file."""
        with open(filepath, "r") as f:
            data = json.load(f)

        race = RaceInfo(
            race_id=data["race_id"],
            name=data["name"],
            course_name=data["course"],
            num_laps=data["num_laps"],
            status=RaceStatus[data["status"]],
        )

        self.races[race.race_id] = race
        return race


class Championship:
    """
    Championship series manager.

    Tracks points across multiple races.
    """

    def __init__(
        self,
        name: str,
        points_system: Optional[List[int]] = None,
    ):
        """
        Initialize championship.

        Args:
            name: Championship name
            points_system: Points for each position (1st, 2nd, etc.)
        """
        self.name = name
        self.points_system = points_system or [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
        self.races: List[str] = []
        self.points: Dict[str, int] = {}

    def add_race_results(self, race_manager: RaceManager, race_id: str) -> None:
        """Add race results to championship."""
        standings = race_manager.get_standings(race_id)

        for result in standings:
            boat = result["boat_name"]
            pos = result["position"]

            if boat not in self.points:
                self.points[boat] = 0

            if not result["dsq"] and not result["dnf"]:
                if pos <= len(self.points_system):
                    self.points[boat] += self.points_system[pos - 1]

        self.races.append(race_id)

    def get_championship_standings(self) -> List[Dict[str, Any]]:
        """Get championship standings."""
        standings = [
            {"boat_name": boat, "points": pts}
            for boat, pts in self.points.items()
        ]
        standings.sort(key=lambda x: -x["points"])

        for i, standing in enumerate(standings):
            standing["position"] = i + 1

        return standings
