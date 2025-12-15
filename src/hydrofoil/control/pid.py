"""
PID controller implementation.

This module provides a general-purpose PID controller with
anti-windup and derivative filtering.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class PIDGains:
    """PID controller gains."""

    kp: float  # Proportional gain
    ki: float  # Integral gain
    kd: float  # Derivative gain

    @classmethod
    def from_dict(cls, d: dict) -> "PIDGains":
        """Create from dictionary."""
        return cls(kp=d.get("kp", 0), ki=d.get("ki", 0), kd=d.get("kd", 0))


class PIDController:
    """
    PID controller with anti-windup and derivative filtering.

    Implements a discrete PID controller with:
    - Proportional, integral, and derivative terms
    - Integral anti-windup via clamping
    - Derivative filtering to reduce noise
    - Output saturation
    """

    def __init__(
        self,
        gains: PIDGains,
        output_limits: tuple[float, float] = (-float("inf"), float("inf")),
        integral_limits: tuple[float, float] = (-float("inf"), float("inf")),
        derivative_filter_tau: float = 0.0,
    ):
        """
        Initialize PID controller.

        Args:
            gains: PID gains (Kp, Ki, Kd)
            output_limits: Output saturation limits (min, max)
            integral_limits: Integral term limits for anti-windup
            derivative_filter_tau: Derivative low-pass filter time constant [s]
        """
        self.gains = gains
        self.output_limits = output_limits
        self.integral_limits = integral_limits
        self.derivative_filter_tau = derivative_filter_tau

        # Internal state
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0
        self._prev_time = None

    def compute(self, error: float, dt: float) -> float:
        """
        Compute PID control output.

        Args:
            error: Current error (setpoint - measurement)
            dt: Time step [s]

        Returns:
            Control output
        """
        if dt <= 0:
            return 0.0

        # Proportional term
        p_term = self.gains.kp * error

        # Integral term with anti-windup
        self._integral += error * dt
        self._integral = np.clip(
            self._integral, self.integral_limits[0], self.integral_limits[1]
        )
        i_term = self.gains.ki * self._integral

        # Derivative term with optional filtering
        if dt > 0:
            derivative = (error - self._prev_error) / dt
        else:
            derivative = 0.0

        # Low-pass filter on derivative
        if self.derivative_filter_tau > 0:
            alpha = dt / (self.derivative_filter_tau + dt)
            derivative = alpha * derivative + (1 - alpha) * self._prev_derivative
            self._prev_derivative = derivative

        d_term = self.gains.kd * derivative

        # Total output
        output = p_term + i_term + d_term

        # Output saturation
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        # Anti-windup: back-calculate integral if output is saturated
        if output == self.output_limits[0] or output == self.output_limits[1]:
            # Reduce integral to prevent further windup
            if self.gains.ki != 0:
                self._integral = (output - p_term - d_term) / self.gains.ki

        # Store for next iteration
        self._prev_error = error

        return output

    def reset(self) -> None:
        """Reset controller state."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0

    def set_gains(self, gains: PIDGains) -> None:
        """Update controller gains."""
        self.gains = gains

    def set_integral(self, value: float) -> None:
        """Manually set integral term."""
        self._integral = np.clip(value, self.integral_limits[0], self.integral_limits[1])

    @property
    def integral(self) -> float:
        """Current integral term value."""
        return self._integral


class CascadePIDController:
    """
    Cascade PID controller.

    Two-loop controller with an outer loop generating setpoints
    for an inner loop.
    """

    def __init__(
        self,
        outer_gains: PIDGains,
        inner_gains: PIDGains,
        outer_limits: tuple[float, float] = (-float("inf"), float("inf")),
        inner_limits: tuple[float, float] = (-float("inf"), float("inf")),
    ):
        """
        Initialize cascade controller.

        Args:
            outer_gains: Outer loop PID gains
            inner_gains: Inner loop PID gains
            outer_limits: Outer loop output limits (becomes inner setpoint)
            inner_limits: Inner loop output limits
        """
        self.outer = PIDController(outer_gains, output_limits=outer_limits)
        self.inner = PIDController(inner_gains, output_limits=inner_limits)

    def compute(
        self,
        outer_error: float,
        inner_measurement: float,
        dt: float,
    ) -> float:
        """
        Compute cascade control output.

        Args:
            outer_error: Outer loop error
            inner_measurement: Inner loop measurement
            dt: Time step [s]

        Returns:
            Control output from inner loop
        """
        # Outer loop generates setpoint for inner loop
        inner_setpoint = self.outer.compute(outer_error, dt)

        # Inner loop error
        inner_error = inner_setpoint - inner_measurement

        # Inner loop output
        return self.inner.compute(inner_error, dt)

    def reset(self) -> None:
        """Reset both controllers."""
        self.outer.reset()
        self.inner.reset()


class RateLimitedPIDController(PIDController):
    """
    PID controller with rate limiting.

    Limits the rate of change of the output to prevent
    sudden actuator movements.
    """

    def __init__(
        self,
        gains: PIDGains,
        max_rate: float,
        output_limits: tuple[float, float] = (-float("inf"), float("inf")),
        **kwargs,
    ):
        """
        Initialize rate-limited PID controller.

        Args:
            gains: PID gains
            max_rate: Maximum output rate of change [units/s]
            output_limits: Output saturation limits
            **kwargs: Additional PIDController arguments
        """
        super().__init__(gains, output_limits, **kwargs)
        self.max_rate = max_rate
        self._prev_output = 0.0

    def compute(self, error: float, dt: float) -> float:
        """Compute output with rate limiting."""
        # Get unconstrained output
        raw_output = super().compute(error, dt)

        # Apply rate limit
        if dt > 0:
            max_change = self.max_rate * dt
            change = raw_output - self._prev_output
            change = np.clip(change, -max_change, max_change)
            output = self._prev_output + change
        else:
            output = raw_output

        self._prev_output = output
        return output

    def reset(self) -> None:
        """Reset controller including rate limiter."""
        super().reset()
        self._prev_output = 0.0
