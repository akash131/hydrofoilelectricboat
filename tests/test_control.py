"""Tests for control systems."""

import numpy as np
import pytest

from hydrofoil.control.pid import PIDController, PIDGains, CascadePIDController
from hydrofoil.control.flight import FlightController, FlightControllerConfig


class TestPIDController:
    """Tests for PID controller."""

    def test_proportional_only(self):
        """Test proportional-only control."""
        gains = PIDGains(kp=1.0, ki=0.0, kd=0.0)
        pid = PIDController(gains)

        output = pid.compute(error=10.0, dt=0.01)

        assert output == pytest.approx(10.0)

    def test_integral_accumulation(self):
        """Test integral term accumulates."""
        gains = PIDGains(kp=0.0, ki=1.0, kd=0.0)
        pid = PIDController(gains)

        # Apply constant error for 1 second
        for _ in range(100):
            output = pid.compute(error=1.0, dt=0.01)

        # Integral should have accumulated
        assert output == pytest.approx(1.0, rel=0.01)

    def test_derivative_response(self):
        """Test derivative responds to error change."""
        gains = PIDGains(kp=0.0, ki=0.0, kd=1.0)
        pid = PIDController(gains)

        # First call
        pid.compute(error=0.0, dt=0.01)

        # Sudden error change
        output = pid.compute(error=1.0, dt=0.01)

        # Derivative should respond to change
        assert output > 0

    def test_output_limits(self):
        """Test output saturation."""
        gains = PIDGains(kp=10.0, ki=0.0, kd=0.0)
        pid = PIDController(gains, output_limits=(-5, 5))

        output = pid.compute(error=10.0, dt=0.01)

        assert output == 5.0

    def test_integral_anti_windup(self):
        """Test integral anti-windup."""
        gains = PIDGains(kp=0.0, ki=10.0, kd=0.0)
        pid = PIDController(
            gains,
            output_limits=(-5, 5),
            integral_limits=(-1, 1),
        )

        # Apply large error that would cause windup
        for _ in range(100):
            pid.compute(error=10.0, dt=0.01)

        # Integral should be limited
        assert pid.integral <= 1.0

    def test_reset(self):
        """Test controller reset."""
        gains = PIDGains(kp=1.0, ki=1.0, kd=1.0)
        pid = PIDController(gains)

        # Accumulate some state
        for _ in range(10):
            pid.compute(error=1.0, dt=0.01)

        pid.reset()

        assert pid.integral == 0.0


class TestCascadePIDController:
    """Tests for cascade PID controller."""

    def test_cascade_control(self):
        """Test cascade controller basic operation."""
        outer_gains = PIDGains(kp=1.0, ki=0.0, kd=0.0)
        inner_gains = PIDGains(kp=2.0, ki=0.0, kd=0.0)

        cascade = CascadePIDController(outer_gains, inner_gains)

        output = cascade.compute(
            outer_error=1.0,
            inner_measurement=0.0,
            dt=0.01,
        )

        # Outer produces setpoint 1.0, inner tries to achieve it
        assert output > 0


class TestFlightController:
    """Tests for flight controller."""

    @pytest.fixture
    def controller(self):
        """Create a test flight controller."""
        config = FlightControllerConfig(
            target_height=0.5,
            takeoff_speed=5.0,
            landing_speed=4.0,
        )
        return FlightController(config)

    def test_displacement_mode_at_low_speed(self, controller):
        """Test displacement mode at low speed."""
        output = controller.compute(
            height=0.0,
            pitch=0.0,
            roll=0.0,
            speed=2.0,
            dt=0.01,
        )

        assert output.mode == "displacement"
        assert not output.is_foiling

    def test_transition_at_takeoff_speed(self, controller):
        """Test transition to foiling at takeoff speed."""
        # Start in displacement
        controller.compute(height=0.0, pitch=0.0, roll=0.0, speed=2.0, dt=0.01)

        # Exceed takeoff speed
        output = controller.compute(
            height=0.0,
            pitch=0.0,
            roll=0.0,
            speed=6.0,
            dt=0.01,
        )

        assert output.mode == "transition"

    def test_foiling_mode(self, controller):
        """Test full foiling mode."""
        # Go through transition
        for _ in range(100):
            controller.compute(height=0.3, pitch=0.0, roll=0.0, speed=8.0, dt=0.01)

        output = controller.compute(
            height=0.5,
            pitch=0.0,
            roll=0.0,
            speed=10.0,
            dt=0.01,
        )

        assert output.mode == "foiling"
        assert output.is_foiling

    def test_height_control(self, controller):
        """Test height control adjusts foil angle."""
        # Go to foiling mode
        for _ in range(100):
            controller.compute(height=0.5, pitch=0.0, roll=0.0, speed=10.0, dt=0.01)

        # Height too low - should pitch up front foil
        output_low = controller.compute(
            height=0.3,
            pitch=0.0,
            roll=0.0,
            speed=10.0,
            dt=0.01,
        )

        # Reset and test high
        controller.reset()
        for _ in range(100):
            controller.compute(height=0.5, pitch=0.0, roll=0.0, speed=10.0, dt=0.01)

        output_high = controller.compute(
            height=0.7,
            pitch=0.0,
            roll=0.0,
            speed=10.0,
            dt=0.01,
        )

        # Should have different front foil angles
        assert output_low.front_foil_angle != output_high.front_foil_angle

    def test_roll_control(self, controller):
        """Test roll control produces differential aileron."""
        # Go to foiling
        for _ in range(100):
            controller.compute(height=0.5, pitch=0.0, roll=0.0, speed=10.0, dt=0.01)

        # Apply roll disturbance
        output = controller.compute(
            height=0.5,
            pitch=0.0,
            roll=0.1,  # Rolling to right
            speed=10.0,
            dt=0.01,
        )

        # Ailerons should be differential
        assert output.left_aileron == pytest.approx(-output.right_aileron)

    def test_target_height_setter(self, controller):
        """Test target height can be changed."""
        controller.set_target_height(0.8)

        assert controller.config.target_height == 0.8

    def test_reset(self, controller):
        """Test controller reset."""
        # Go to foiling
        for _ in range(100):
            controller.compute(height=0.5, pitch=0.0, roll=0.0, speed=10.0, dt=0.01)

        controller.reset()

        assert controller.mode == "displacement"
        assert not controller.is_foiling
