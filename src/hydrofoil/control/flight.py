"""
Flight control system for hydrofoil boats.

This module implements the flight controller that maintains
stable foiling operation by controlling:
- Ride height (altitude above water)
- Pitch attitude
- Roll attitude
"""

from dataclasses import dataclass, field
from typing import Optional, Dict
import numpy as np

from hydrofoil.control.pid import PIDController, PIDGains


@dataclass
class FlightControllerConfig:
    """Flight controller configuration."""

    # Target setpoints
    target_height: float = 0.5  # Target ride height [m]
    target_pitch: float = 0.0  # Target pitch angle [rad]
    target_roll: float = 0.0  # Target roll angle [rad]

    # Height control gains
    height_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=5.0, ki=1.0, kd=2.0))

    # Pitch control gains
    pitch_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=10.0, ki=2.0, kd=3.0))

    # Roll control gains
    roll_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=8.0, ki=1.5, kd=2.5))

    # Control limits
    max_front_foil_angle: float = 0.26  # Maximum front foil deflection [rad] (~15 deg)
    max_rear_foil_angle: float = 0.26  # Maximum rear foil deflection [rad]
    max_aileron_angle: float = 0.17  # Maximum aileron deflection [rad] (~10 deg)

    # Speed thresholds
    takeoff_speed: float = 5.0  # Speed to initiate foiling [m/s]
    landing_speed: float = 4.0  # Speed to end foiling [m/s]

    @classmethod
    def from_dict(cls, d: dict) -> "FlightControllerConfig":
        """Create configuration from dictionary."""
        config = cls()

        if "target_height" in d:
            config.target_height = d["target_height"]
        if "target_pitch" in d:
            config.target_pitch = d["target_pitch"]
        if "target_roll" in d:
            config.target_roll = d["target_roll"]
        if "height_gains" in d:
            config.height_gains = PIDGains.from_dict(d["height_gains"])
        if "pitch_gains" in d:
            config.pitch_gains = PIDGains.from_dict(d["pitch_gains"])
        if "roll_gains" in d:
            config.roll_gains = PIDGains.from_dict(d["roll_gains"])
        if "max_front_foil_angle" in d:
            config.max_front_foil_angle = d["max_front_foil_angle"]
        if "max_rear_foil_angle" in d:
            config.max_rear_foil_angle = d["max_rear_foil_angle"]
        if "max_aileron_angle" in d:
            config.max_aileron_angle = d["max_aileron_angle"]
        if "takeoff_speed" in d:
            config.takeoff_speed = d["takeoff_speed"]
        if "landing_speed" in d:
            config.landing_speed = d["landing_speed"]

        return config


@dataclass
class FlightControlOutput:
    """Flight controller outputs."""

    front_foil_angle: float  # Front foil flap angle [rad]
    rear_foil_angle: float  # Rear foil flap angle [rad]
    left_aileron: float  # Left aileron angle [rad]
    right_aileron: float  # Right aileron angle [rad]
    is_foiling: bool  # Currently in foiling mode
    mode: str  # Control mode ("displacement", "transition", "foiling")


class FlightController:
    """
    Hydrofoil flight control system.

    Controls foil angles to maintain stable ride height, pitch, and roll
    during foiling operation.
    """

    def __init__(self, config: FlightControllerConfig):
        """
        Initialize flight controller.

        Args:
            config: Controller configuration
        """
        self.config = config

        # Height controller (controls front foil for altitude)
        self._height_controller = PIDController(
            config.height_gains,
            output_limits=(-config.max_front_foil_angle, config.max_front_foil_angle),
            integral_limits=(-0.5, 0.5),
            derivative_filter_tau=0.1,
        )

        # Pitch controller (controls rear foil for pitch stability)
        self._pitch_controller = PIDController(
            config.pitch_gains,
            output_limits=(-config.max_rear_foil_angle, config.max_rear_foil_angle),
            integral_limits=(-0.3, 0.3),
            derivative_filter_tau=0.05,
        )

        # Roll controller (controls differential aileron)
        self._roll_controller = PIDController(
            config.roll_gains,
            output_limits=(-config.max_aileron_angle, config.max_aileron_angle),
            integral_limits=(-0.2, 0.2),
            derivative_filter_tau=0.05,
        )

        # State
        self._is_foiling = False
        self._mode = "displacement"
        self._transition_progress = 0.0

    def compute(
        self,
        height: float,
        pitch: float,
        roll: float,
        speed: float,
        height_rate: float = 0.0,
        pitch_rate: float = 0.0,
        roll_rate: float = 0.0,
        dt: float = 0.01,
    ) -> FlightControlOutput:
        """
        Compute control outputs.

        Args:
            height: Current ride height above water [m]
            pitch: Current pitch angle [rad]
            roll: Current roll angle [rad]
            speed: Forward speed [m/s]
            height_rate: Vertical velocity [m/s]
            pitch_rate: Pitch rate [rad/s]
            roll_rate: Roll rate [rad/s]
            dt: Time step [s]

        Returns:
            FlightControlOutput with foil angles
        """
        # Update flight mode based on speed
        self._update_mode(speed, height)

        if self._mode == "displacement":
            # Hull in water - minimal foil control
            return FlightControlOutput(
                front_foil_angle=0.0,
                rear_foil_angle=0.0,
                left_aileron=0.0,
                right_aileron=0.0,
                is_foiling=False,
                mode=self._mode,
            )

        elif self._mode == "transition":
            # Transitioning to/from foiling
            return self._compute_transition_control(
                height, pitch, roll, speed, dt
            )

        else:
            # Full foiling mode
            return self._compute_foiling_control(
                height, pitch, roll, height_rate, pitch_rate, roll_rate, dt
            )

    def _update_mode(self, speed: float, height: float) -> None:
        """Update flight mode based on conditions."""
        if self._mode == "displacement":
            if speed > self.config.takeoff_speed:
                self._mode = "transition"
                self._transition_progress = 0.0

        elif self._mode == "transition":
            # Progress through transition
            self._transition_progress += 0.02  # ~50 steps to full foiling

            if self._transition_progress >= 1.0:
                self._mode = "foiling"
                self._is_foiling = True
            elif speed < self.config.landing_speed:
                self._mode = "displacement"
                self._is_foiling = False

        elif self._mode == "foiling":
            if speed < self.config.landing_speed or height < 0.05:
                self._mode = "transition"
                self._transition_progress = 1.0
                self._is_foiling = False

    def _compute_transition_control(
        self,
        height: float,
        pitch: float,
        roll: float,
        speed: float,
        dt: float,
    ) -> FlightControlOutput:
        """Compute control during takeoff/landing transition."""
        # Gradually increase foil lift during transition
        progress = self._transition_progress

        # Front foil: pitch up to initiate lift
        target_front_angle = progress * np.radians(5)  # Gradual pitch up

        # Rear foil: slight nose-up trim
        target_rear_angle = progress * np.radians(2)

        # Basic roll correction
        roll_error = self.config.target_roll - roll
        aileron = self._roll_controller.compute(roll_error, dt) * progress

        return FlightControlOutput(
            front_foil_angle=target_front_angle,
            rear_foil_angle=target_rear_angle,
            left_aileron=aileron,
            right_aileron=-aileron,
            is_foiling=False,
            mode=self._mode,
        )

    def _compute_foiling_control(
        self,
        height: float,
        pitch: float,
        roll: float,
        height_rate: float,
        pitch_rate: float,
        roll_rate: float,
        dt: float,
    ) -> FlightControlOutput:
        """Compute control during stable foiling."""
        # Height control
        height_error = self.config.target_height - height
        # Add rate feedback for damping
        height_error_with_rate = height_error - 0.5 * height_rate
        front_foil = self._height_controller.compute(height_error_with_rate, dt)

        # Pitch control
        pitch_error = self.config.target_pitch - pitch
        # Add rate feedback
        pitch_error_with_rate = pitch_error - 0.3 * pitch_rate
        rear_foil = self._pitch_controller.compute(pitch_error_with_rate, dt)

        # Roll control
        roll_error = self.config.target_roll - roll
        # Add rate feedback
        roll_error_with_rate = roll_error - 0.3 * roll_rate
        aileron_cmd = self._roll_controller.compute(roll_error_with_rate, dt)

        # Cross-coupling compensation
        # Pitch changes affect height, so add feed-forward
        front_foil += 0.2 * pitch

        return FlightControlOutput(
            front_foil_angle=front_foil,
            rear_foil_angle=rear_foil,
            left_aileron=aileron_cmd,
            right_aileron=-aileron_cmd,  # Differential
            is_foiling=True,
            mode=self._mode,
        )

    def set_target_height(self, height: float) -> None:
        """Set target ride height [m]."""
        self.config.target_height = max(height, 0.1)

    def set_target_pitch(self, pitch: float) -> None:
        """Set target pitch angle [rad]."""
        self.config.target_pitch = np.clip(pitch, -0.1, 0.1)

    def set_target_roll(self, roll: float) -> None:
        """Set target roll angle [rad]."""
        self.config.target_roll = np.clip(roll, -0.3, 0.3)

    def reset(self) -> None:
        """Reset controller state."""
        self._height_controller.reset()
        self._pitch_controller.reset()
        self._roll_controller.reset()
        self._is_foiling = False
        self._mode = "displacement"
        self._transition_progress = 0.0

    @property
    def is_foiling(self) -> bool:
        """Check if currently in foiling mode."""
        return self._is_foiling

    @property
    def mode(self) -> str:
        """Current flight mode."""
        return self._mode


class AutopilotController:
    """
    High-level autopilot for hydrofoil boats.

    Provides waypoint following and speed control on top of
    the basic flight controller.
    """

    def __init__(
        self,
        flight_controller: FlightController,
        heading_gains: PIDGains = PIDGains(kp=2.0, ki=0.1, kd=0.5),
        speed_gains: PIDGains = PIDGains(kp=0.1, ki=0.01, kd=0.02),
    ):
        """
        Initialize autopilot.

        Args:
            flight_controller: Low-level flight controller
            heading_gains: Heading control PID gains
            speed_gains: Speed control PID gains
        """
        self.flight_controller = flight_controller

        self._heading_controller = PIDController(
            heading_gains,
            output_limits=(-0.5, 0.5),  # Max roll command
        )

        self._speed_controller = PIDController(
            speed_gains,
            output_limits=(0.0, 1.0),  # Throttle command
        )

        # Targets
        self.target_heading = 0.0  # rad
        self.target_speed = 10.0  # m/s

    def compute(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        heading: float,
        attitude: np.ndarray,
        height: float,
        dt: float,
    ) -> tuple[FlightControlOutput, float]:
        """
        Compute autopilot outputs.

        Args:
            position: Current position [x, y, z] [m]
            velocity: Velocity [vx, vy, vz] [m/s]
            heading: Current heading [rad]
            attitude: Euler angles [roll, pitch, yaw] [rad]
            height: Ride height [m]
            dt: Time step [s]

        Returns:
            Tuple of (FlightControlOutput, throttle)
        """
        speed = np.linalg.norm(velocity[:2])
        roll, pitch, yaw = attitude

        # Heading control -> roll command
        heading_error = self._normalize_angle(self.target_heading - heading)
        roll_cmd = self._heading_controller.compute(heading_error, dt)

        # Speed control -> throttle
        speed_error = self.target_speed - speed
        throttle = self._speed_controller.compute(speed_error, dt)

        # Set roll target for flight controller
        self.flight_controller.set_target_roll(roll_cmd)

        # Get flight control outputs
        flight_output = self.flight_controller.compute(
            height=height,
            pitch=pitch,
            roll=roll,
            speed=speed,
            dt=dt,
        )

        return flight_output, throttle

    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def set_target_heading(self, heading: float) -> None:
        """Set target heading [rad]."""
        self.target_heading = heading

    def set_target_speed(self, speed: float) -> None:
        """Set target speed [m/s]."""
        self.target_speed = max(speed, 0.0)

    def reset(self) -> None:
        """Reset autopilot state."""
        self._heading_controller.reset()
        self._speed_controller.reset()
        self.flight_controller.reset()
