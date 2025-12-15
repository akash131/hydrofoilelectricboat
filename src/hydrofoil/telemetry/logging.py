"""
Data logging system.

This module provides comprehensive data logging for simulation
sessions including CSV, JSON, and binary formats.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List, IO
from pathlib import Path
from datetime import datetime
import json
import csv
import struct
import gzip
import numpy as np


@dataclass
class LogConfig:
    """Data logging configuration."""

    # Output settings
    output_dir: str = "./logs"
    session_name: str = ""
    compress: bool = False

    # Logging frequency
    log_rate_hz: float = 10.0  # Logs per second

    # What to log
    log_position: bool = True
    log_velocity: bool = True
    log_attitude: bool = True
    log_propulsion: bool = True
    log_foils: bool = True
    log_control: bool = True
    log_energy: bool = True
    log_navigation: bool = True

    # Format
    format: str = "csv"  # csv, json, binary

    # Metadata
    boat_name: str = ""
    description: str = ""


@dataclass
class LogEntry:
    """Single log entry with all telemetry data."""

    timestamp: float  # Simulation time [s]

    # Position and attitude
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    # Velocity
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    speed: float = 0.0

    # Angular velocity
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0

    # Control inputs
    throttle: float = 0.0
    steering: float = 0.0

    # Propulsion
    motor_rpm: float = 0.0
    motor_power: float = 0.0
    motor_temp: float = 0.0
    thrust: float = 0.0

    # Battery
    battery_soc: float = 0.0
    battery_voltage: float = 0.0
    battery_current: float = 0.0
    battery_power: float = 0.0
    battery_temp: float = 0.0

    # Foils
    front_foil_lift: float = 0.0
    front_foil_drag: float = 0.0
    front_foil_angle: float = 0.0
    rear_foil_lift: float = 0.0
    rear_foil_drag: float = 0.0
    rear_foil_angle: float = 0.0

    # Flight control
    ride_height: float = 0.0
    is_foiling: bool = False
    flight_mode: str = ""

    # Energy
    energy_used: float = 0.0
    power_mode: str = ""
    estimated_range: float = 0.0

    # Navigation
    distance_to_waypoint: float = 0.0
    cross_track_error: float = 0.0
    heading_error: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_csv_row(self) -> List[Any]:
        """Convert to CSV row."""
        return list(asdict(self).values())

    @classmethod
    def csv_header(cls) -> List[str]:
        """Get CSV header."""
        return list(cls.__dataclass_fields__.keys())


class DataLogger:
    """
    Comprehensive data logger for simulation sessions.

    Supports multiple output formats and compression.
    """

    def __init__(self, config: Optional[LogConfig] = None):
        """
        Initialize data logger.

        Args:
            config: Logging configuration
        """
        self.config = config or LogConfig()

        # State
        self._entries: List[LogEntry] = []
        self._file: Optional[IO] = None
        self._csv_writer = None
        self._session_start: Optional[datetime] = None
        self._last_log_time = 0.0
        self._log_interval = 1.0 / self.config.log_rate_hz

        # Statistics
        self._num_entries = 0
        self._bytes_written = 0

    def start_session(self, session_name: Optional[str] = None) -> str:
        """
        Start a new logging session.

        Args:
            session_name: Optional session name

        Returns:
            Path to log file
        """
        self._session_start = datetime.now()

        if session_name:
            self.config.session_name = session_name
        elif not self.config.session_name:
            self.config.session_name = self._session_start.strftime("%Y%m%d_%H%M%S")

        # Create output directory
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create file
        extension = self.config.format
        if self.config.compress:
            extension += ".gz"

        filename = f"{self.config.session_name}.{extension}"
        filepath = output_dir / filename

        # Open file
        if self.config.compress:
            self._file = gzip.open(filepath, "wt")
        else:
            self._file = open(filepath, "w", newline="")

        # Initialize based on format
        if self.config.format == "csv":
            self._csv_writer = csv.writer(self._file)
            self._csv_writer.writerow(LogEntry.csv_header())
        elif self.config.format == "json":
            self._file.write("[\n")

        self._entries = []
        self._num_entries = 0
        self._last_log_time = 0.0

        return str(filepath)

    def log(self, entry: LogEntry) -> bool:
        """
        Log a telemetry entry.

        Args:
            entry: Log entry

        Returns:
            True if entry was logged
        """
        # Check rate limiting
        if entry.timestamp - self._last_log_time < self._log_interval:
            return False

        self._last_log_time = entry.timestamp
        self._entries.append(entry)
        self._num_entries += 1

        # Write to file
        if self._file:
            if self.config.format == "csv":
                self._csv_writer.writerow(entry.to_csv_row())
            elif self.config.format == "json":
                if self._num_entries > 1:
                    self._file.write(",\n")
                json.dump(entry.to_dict(), self._file)

        return True

    def log_from_state(
        self,
        time: float,
        position: np.ndarray,
        attitude: np.ndarray,
        velocity: np.ndarray,
        angular_velocity: np.ndarray,
        **kwargs,
    ) -> bool:
        """
        Create and log entry from state components.

        Args:
            time: Simulation time [s]
            position: Position [x, y, z]
            attitude: Attitude [roll, pitch, yaw]
            velocity: Velocity [vx, vy, vz]
            angular_velocity: Angular velocity [p, q, r]
            **kwargs: Additional fields

        Returns:
            True if logged
        """
        entry = LogEntry(
            timestamp=time,
            x=position[0],
            y=position[1],
            z=position[2],
            roll=attitude[0],
            pitch=attitude[1],
            yaw=attitude[2],
            vx=velocity[0],
            vy=velocity[1],
            vz=velocity[2],
            speed=np.linalg.norm(velocity[:2]),
            roll_rate=angular_velocity[0],
            pitch_rate=angular_velocity[1],
            yaw_rate=angular_velocity[2],
            **kwargs,
        )
        return self.log(entry)

    def end_session(self) -> Dict[str, Any]:
        """
        End logging session and return summary.

        Returns:
            Session summary statistics
        """
        if self._file:
            if self.config.format == "json":
                self._file.write("\n]")
            self._file.close()
            self._file = None

        # Calculate statistics
        summary = self._calculate_summary()

        # Save metadata
        self._save_metadata(summary)

        return summary

    def _calculate_summary(self) -> Dict[str, Any]:
        """Calculate session summary statistics."""
        if not self._entries:
            return {"num_entries": 0}

        entries = self._entries

        # Time span
        duration = entries[-1].timestamp - entries[0].timestamp

        # Distance
        distance = 0.0
        for i in range(1, len(entries)):
            dx = entries[i].x - entries[i - 1].x
            dy = entries[i].y - entries[i - 1].y
            distance += np.sqrt(dx**2 + dy**2)

        # Speed statistics
        speeds = [e.speed for e in entries]
        max_speed = max(speeds)
        avg_speed = np.mean(speeds)

        # Energy
        energy_used = entries[-1].energy_used

        # Foiling time
        foiling_entries = sum(1 for e in entries if e.is_foiling)
        foiling_fraction = foiling_entries / len(entries)

        return {
            "session_name": self.config.session_name,
            "start_time": self._session_start.isoformat() if self._session_start else "",
            "duration_s": duration,
            "num_entries": len(entries),
            "distance_m": distance,
            "max_speed_ms": max_speed,
            "avg_speed_ms": avg_speed,
            "energy_used_wh": energy_used,
            "foiling_fraction": foiling_fraction,
            "efficiency_wh_per_km": energy_used / (distance / 1000) if distance > 0 else 0,
        }

    def _save_metadata(self, summary: Dict[str, Any]) -> None:
        """Save session metadata."""
        output_dir = Path(self.config.output_dir)
        metadata_file = output_dir / f"{self.config.session_name}_metadata.json"

        metadata = {
            "config": {
                "boat_name": self.config.boat_name,
                "description": self.config.description,
                "log_rate_hz": self.config.log_rate_hz,
            },
            "summary": summary,
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

    def get_entries(self) -> List[LogEntry]:
        """Get all logged entries."""
        return self._entries

    def get_dataframe(self):
        """
        Get entries as pandas DataFrame.

        Returns:
            pandas DataFrame
        """
        try:
            import pandas as pd
            return pd.DataFrame([e.to_dict() for e in self._entries])
        except ImportError:
            raise ImportError("pandas is required for DataFrame export")

    @classmethod
    def load_session(cls, filepath: str) -> List[LogEntry]:
        """
        Load entries from a log file.

        Args:
            filepath: Path to log file

        Returns:
            List of LogEntry objects
        """
        filepath = Path(filepath)

        # Determine format and compression
        is_compressed = filepath.suffix == ".gz"
        if is_compressed:
            open_func = gzip.open
            format_suffix = filepath.stem.split(".")[-1]
        else:
            open_func = open
            format_suffix = filepath.suffix[1:]

        entries = []

        with open_func(filepath, "rt") as f:
            if format_suffix == "csv":
                reader = csv.DictReader(f)
                for row in reader:
                    # Convert types
                    entry_dict = {}
                    for key, value in row.items():
                        if key == "is_foiling":
                            entry_dict[key] = value.lower() == "true"
                        elif key in ("flight_mode", "power_mode"):
                            entry_dict[key] = value
                        else:
                            try:
                                entry_dict[key] = float(value)
                            except ValueError:
                                entry_dict[key] = value

                    entries.append(LogEntry(**entry_dict))

            elif format_suffix == "json":
                data = json.load(f)
                for item in data:
                    entries.append(LogEntry(**item))

        return entries


class CircularBuffer:
    """
    Circular buffer for real-time telemetry display.
    """

    def __init__(self, capacity: int = 1000):
        """
        Initialize circular buffer.

        Args:
            capacity: Maximum number of entries
        """
        self.capacity = capacity
        self._buffer: List[LogEntry] = []
        self._index = 0

    def append(self, entry: LogEntry) -> None:
        """Add entry to buffer."""
        if len(self._buffer) < self.capacity:
            self._buffer.append(entry)
        else:
            self._buffer[self._index] = entry
            self._index = (self._index + 1) % self.capacity

    def get_latest(self, n: int = 100) -> List[LogEntry]:
        """Get latest n entries in chronological order."""
        if len(self._buffer) < self.capacity:
            return self._buffer[-n:]

        # Buffer is full - need to unwrap
        result = []
        for i in range(n):
            idx = (self._index - n + i) % self.capacity
            result.append(self._buffer[idx])

        return result

    def get_field_history(self, field: str, n: int = 100) -> np.ndarray:
        """Get history of a specific field."""
        entries = self.get_latest(n)
        return np.array([getattr(e, field) for e in entries])

    def clear(self) -> None:
        """Clear buffer."""
        self._buffer.clear()
        self._index = 0
