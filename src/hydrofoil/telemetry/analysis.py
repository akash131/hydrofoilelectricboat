"""
Telemetry analysis tools.

This module provides analysis and reporting tools for
logged telemetry data.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import numpy as np

from hydrofoil.telemetry.logging import LogEntry, DataLogger


@dataclass
class SessionReport:
    """Comprehensive session analysis report."""

    # Session info
    session_name: str
    duration: float  # seconds
    num_entries: int

    # Distance and speed
    total_distance: float  # meters
    max_speed: float  # m/s
    avg_speed: float  # m/s
    speed_std: float  # m/s

    # Foiling
    foiling_time: float  # seconds
    foiling_percentage: float  # 0-100
    avg_foiling_height: float  # meters
    max_foiling_height: float  # meters

    # Energy
    total_energy_used: float  # Wh
    avg_power: float  # W
    max_power: float  # W
    efficiency: float  # Wh/km
    final_soc: float  # 0-1

    # Control performance
    avg_cross_track_error: float  # meters
    max_cross_track_error: float  # meters
    avg_heading_error: float  # radians

    # Environmental
    avg_roll: float  # radians
    max_roll: float  # radians
    avg_pitch: float  # radians
    max_pitch: float  # radians

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "session_name": self.session_name,
            "duration_s": self.duration,
            "num_entries": self.num_entries,
            "total_distance_m": self.total_distance,
            "max_speed_ms": self.max_speed,
            "avg_speed_ms": self.avg_speed,
            "foiling_time_s": self.foiling_time,
            "foiling_percentage": self.foiling_percentage,
            "total_energy_wh": self.total_energy_used,
            "efficiency_wh_per_km": self.efficiency,
            "final_soc": self.final_soc,
        }

    def to_markdown(self) -> str:
        """Generate markdown report."""
        return f"""# Session Report: {self.session_name}

## Summary
- **Duration:** {self.duration:.1f} s ({self.duration/60:.1f} min)
- **Distance:** {self.total_distance:.0f} m ({self.total_distance/1000:.2f} km)
- **Entries:** {self.num_entries}

## Speed Performance
| Metric | Value |
|--------|-------|
| Max Speed | {self.max_speed:.2f} m/s ({self.max_speed * 1.944:.1f} knots) |
| Avg Speed | {self.avg_speed:.2f} m/s ({self.avg_speed * 1.944:.1f} knots) |
| Speed Std | {self.speed_std:.2f} m/s |

## Foiling Performance
| Metric | Value |
|--------|-------|
| Foiling Time | {self.foiling_time:.1f} s |
| Foiling % | {self.foiling_percentage:.1f}% |
| Avg Height | {self.avg_foiling_height*100:.1f} cm |
| Max Height | {self.max_foiling_height*100:.1f} cm |

## Energy
| Metric | Value |
|--------|-------|
| Energy Used | {self.total_energy_used:.1f} Wh |
| Avg Power | {self.avg_power:.0f} W |
| Max Power | {self.max_power:.0f} W |
| Efficiency | {self.efficiency:.1f} Wh/km |
| Final SOC | {self.final_soc*100:.1f}% |

## Attitude
| Metric | Average | Maximum |
|--------|---------|---------|
| Roll | {np.degrees(self.avg_roll):.1f}° | {np.degrees(self.max_roll):.1f}° |
| Pitch | {np.degrees(self.avg_pitch):.1f}° | {np.degrees(self.max_pitch):.1f}° |
"""


class TelemetryAnalyzer:
    """
    Analyzer for telemetry data.

    Provides statistical analysis, pattern detection,
    and report generation.
    """

    def __init__(self, entries: Optional[List[LogEntry]] = None):
        """
        Initialize analyzer.

        Args:
            entries: List of log entries to analyze
        """
        self.entries = entries or []

    def load_session(self, filepath: str) -> None:
        """Load session from file."""
        self.entries = DataLogger.load_session(filepath)

    def generate_report(self, session_name: str = "") -> SessionReport:
        """
        Generate comprehensive session report.

        Args:
            session_name: Name for the report

        Returns:
            SessionReport object
        """
        if not self.entries:
            raise ValueError("No entries to analyze")

        # Duration
        duration = self.entries[-1].timestamp - self.entries[0].timestamp

        # Distance
        distance = self._calculate_distance()

        # Speed
        speeds = np.array([e.speed for e in self.entries])
        max_speed = np.max(speeds)
        avg_speed = np.mean(speeds)
        speed_std = np.std(speeds)

        # Foiling
        foiling_entries = [e for e in self.entries if e.is_foiling]
        foiling_time = len(foiling_entries) * (duration / len(self.entries))
        foiling_percentage = len(foiling_entries) / len(self.entries) * 100

        heights = np.array([e.ride_height for e in foiling_entries]) if foiling_entries else np.array([0])
        avg_height = np.mean(heights)
        max_height = np.max(heights)

        # Energy
        energy_used = self.entries[-1].energy_used
        powers = np.array([e.battery_power for e in self.entries])
        avg_power = np.mean(powers)
        max_power = np.max(powers)
        efficiency = energy_used / (distance / 1000) if distance > 0 else 0
        final_soc = self.entries[-1].battery_soc

        # Navigation
        cte = np.array([abs(e.cross_track_error) for e in self.entries])
        heading_error = np.array([abs(e.heading_error) for e in self.entries])

        # Attitude
        rolls = np.array([abs(e.roll) for e in self.entries])
        pitches = np.array([abs(e.pitch) for e in self.entries])

        return SessionReport(
            session_name=session_name,
            duration=duration,
            num_entries=len(self.entries),
            total_distance=distance,
            max_speed=max_speed,
            avg_speed=avg_speed,
            speed_std=speed_std,
            foiling_time=foiling_time,
            foiling_percentage=foiling_percentage,
            avg_foiling_height=avg_height,
            max_foiling_height=max_height,
            total_energy_used=energy_used,
            avg_power=avg_power,
            max_power=max_power,
            efficiency=efficiency,
            final_soc=final_soc,
            avg_cross_track_error=np.mean(cte),
            max_cross_track_error=np.max(cte),
            avg_heading_error=np.mean(heading_error),
            avg_roll=np.mean(rolls),
            max_roll=np.max(rolls),
            avg_pitch=np.mean(pitches),
            max_pitch=np.max(pitches),
        )

    def _calculate_distance(self) -> float:
        """Calculate total distance traveled."""
        distance = 0.0
        for i in range(1, len(self.entries)):
            dx = self.entries[i].x - self.entries[i - 1].x
            dy = self.entries[i].y - self.entries[i - 1].y
            distance += np.sqrt(dx**2 + dy**2)
        return distance

    def get_time_series(self, field: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get time series for a field.

        Args:
            field: Field name

        Returns:
            Tuple of (timestamps, values)
        """
        times = np.array([e.timestamp for e in self.entries])
        values = np.array([getattr(e, field) for e in self.entries])
        return times, values

    def find_events(
        self,
        field: str,
        threshold: float,
        event_type: str = "above",
    ) -> List[Dict[str, Any]]:
        """
        Find events where field crosses threshold.

        Args:
            field: Field name
            threshold: Threshold value
            event_type: "above" or "below"

        Returns:
            List of event dictionaries
        """
        events = []
        in_event = False
        event_start = None

        for entry in self.entries:
            value = getattr(entry, field)

            if event_type == "above":
                condition = value > threshold
            else:
                condition = value < threshold

            if condition and not in_event:
                in_event = True
                event_start = entry.timestamp
            elif not condition and in_event:
                in_event = False
                events.append({
                    "field": field,
                    "type": event_type,
                    "threshold": threshold,
                    "start_time": event_start,
                    "end_time": entry.timestamp,
                    "duration": entry.timestamp - event_start,
                })

        return events

    def detect_anomalies(
        self,
        field: str,
        sigma_threshold: float = 3.0,
    ) -> List[Dict[str, Any]]:
        """
        Detect anomalies using statistical methods.

        Args:
            field: Field name
            sigma_threshold: Number of standard deviations for anomaly

        Returns:
            List of anomaly dictionaries
        """
        values = np.array([getattr(e, field) for e in self.entries])
        mean = np.mean(values)
        std = np.std(values)

        anomalies = []
        for i, entry in enumerate(self.entries):
            value = getattr(entry, field)
            z_score = abs(value - mean) / std if std > 0 else 0

            if z_score > sigma_threshold:
                anomalies.append({
                    "timestamp": entry.timestamp,
                    "field": field,
                    "value": value,
                    "z_score": z_score,
                    "mean": mean,
                    "std": std,
                })

        return anomalies

    def calculate_correlation(self, field1: str, field2: str) -> float:
        """
        Calculate correlation between two fields.

        Args:
            field1: First field name
            field2: Second field name

        Returns:
            Correlation coefficient
        """
        values1 = np.array([getattr(e, field1) for e in self.entries])
        values2 = np.array([getattr(e, field2) for e in self.entries])

        return np.corrcoef(values1, values2)[0, 1]

    def resample(self, target_rate_hz: float) -> List[LogEntry]:
        """
        Resample entries to target rate.

        Args:
            target_rate_hz: Target sample rate

        Returns:
            Resampled entries
        """
        if not self.entries:
            return []

        interval = 1.0 / target_rate_hz
        resampled = []

        target_time = self.entries[0].timestamp
        end_time = self.entries[-1].timestamp

        while target_time <= end_time:
            # Find surrounding entries
            entry = self._interpolate_at_time(target_time)
            if entry:
                resampled.append(entry)
            target_time += interval

        return resampled

    def _interpolate_at_time(self, time: float) -> Optional[LogEntry]:
        """Interpolate entry at specific time."""
        # Find surrounding entries
        before = None
        after = None

        for entry in self.entries:
            if entry.timestamp <= time:
                before = entry
            elif entry.timestamp > time and after is None:
                after = entry
                break

        if before is None:
            return None
        if after is None:
            return before

        # Linear interpolation
        t = (time - before.timestamp) / (after.timestamp - before.timestamp)

        # Interpolate numeric fields
        entry_dict = {}
        for field_name in LogEntry.__dataclass_fields__:
            before_val = getattr(before, field_name)
            after_val = getattr(after, field_name)

            if isinstance(before_val, (int, float)):
                entry_dict[field_name] = before_val + t * (after_val - before_val)
            elif isinstance(before_val, bool):
                entry_dict[field_name] = after_val if t > 0.5 else before_val
            else:
                entry_dict[field_name] = before_val

        entry_dict["timestamp"] = time
        return LogEntry(**entry_dict)

    def export_summary(self, filepath: str) -> None:
        """
        Export analysis summary to JSON.

        Args:
            filepath: Output file path
        """
        report = self.generate_report()

        with open(filepath, "w") as f:
            json.dump(report.to_dict(), f, indent=2)

    def compare_sessions(
        self,
        other: "TelemetryAnalyzer",
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare two sessions.

        Args:
            other: Another TelemetryAnalyzer

        Returns:
            Comparison dictionary
        """
        report1 = self.generate_report("Session 1")
        report2 = other.generate_report("Session 2")

        comparison = {}

        fields = [
            "max_speed", "avg_speed", "total_distance",
            "foiling_percentage", "efficiency", "total_energy_used"
        ]

        for field in fields:
            val1 = getattr(report1, field)
            val2 = getattr(report2, field)
            diff = val2 - val1
            pct_diff = (diff / val1 * 100) if val1 != 0 else 0

            comparison[field] = {
                "session1": val1,
                "session2": val2,
                "difference": diff,
                "percent_change": pct_diff,
            }

        return comparison
