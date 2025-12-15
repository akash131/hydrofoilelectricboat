"""Tests for propulsion system models."""

import numpy as np
import pytest

from hydrofoil.propulsion.battery import Battery, BatteryConfig
from hydrofoil.propulsion.motor import ElectricMotor, MotorConfig
from hydrofoil.propulsion.propeller import Propeller, PropellerConfig
from hydrofoil.propulsion.system import PropulsionSystem, create_propulsion_system


class TestBattery:
    """Tests for Battery class."""

    @pytest.fixture
    def battery(self):
        """Create a test battery."""
        config = BatteryConfig(
            capacity_ah=100.0,
            nominal_voltage=48.0,
            cells_series=13,
            cells_parallel=1,
        )
        return Battery(config)

    def test_initial_soc(self, battery):
        """Test battery starts fully charged."""
        assert battery.soc == 1.0

    def test_open_circuit_voltage(self, battery):
        """Test OCV is reasonable."""
        ocv = battery.open_circuit_voltage()
        # Should be around nominal voltage
        assert 40 < ocv < 60

    def test_voltage_sag_under_load(self, battery):
        """Test voltage drops under load."""
        ocv = battery.open_circuit_voltage()
        loaded_v = battery.terminal_voltage(current=50.0)

        assert loaded_v < ocv

    def test_soc_decreases_with_discharge(self, battery):
        """Test SOC decreases when discharging."""
        initial_soc = battery.soc

        # Discharge for 1 hour at 10A
        for _ in range(3600):
            battery.update(current=10.0, dt=1.0)

        assert battery.soc < initial_soc

    def test_max_power(self, battery):
        """Test max power calculation."""
        max_power = battery.max_power()

        # Should be positive and reasonable
        assert max_power > 0
        assert max_power < 50000  # Less than 50 kW for this battery

    def test_depleted_detection(self, battery):
        """Test battery depletion detection."""
        assert not battery.is_depleted

        battery.set_soc(0.03)
        assert battery.is_depleted


class TestElectricMotor:
    """Tests for ElectricMotor class."""

    @pytest.fixture
    def motor(self):
        """Create a test motor."""
        config = MotorConfig(
            max_power=10000,
            max_torque=50,
            max_rpm=4000,
            nominal_voltage=48,
        )
        return ElectricMotor(config)

    def test_zero_throttle_zero_torque(self, motor):
        """Test zero throttle produces zero torque."""
        state = motor.compute_torque(throttle=0.0, rpm=1000, voltage=48)

        assert state.torque == 0.0

    def test_torque_increases_with_throttle(self, motor):
        """Test torque increases with throttle."""
        state_low = motor.compute_torque(throttle=0.3, rpm=1000, voltage=48)
        state_high = motor.compute_torque(throttle=0.8, rpm=1000, voltage=48)

        assert state_high.torque > state_low.torque

    def test_efficiency_map(self, motor):
        """Test efficiency is reasonable."""
        eff = motor.get_efficiency(rpm=2000, torque=20)

        assert 0 < eff <= 1.0

    def test_max_torque_at_speed(self, motor):
        """Test max torque calculation."""
        max_torque = motor.max_torque_at_speed(rpm=2000, voltage=48)

        assert max_torque > 0
        assert max_torque <= motor.config.max_torque


class TestPropeller:
    """Tests for Propeller class."""

    @pytest.fixture
    def propeller(self):
        """Create a test propeller."""
        config = PropellerConfig(
            diameter=0.3,
            pitch=0.36,
            num_blades=3,
        )
        return Propeller(config)

    def test_zero_rpm_zero_thrust(self, propeller):
        """Test zero RPM produces zero thrust."""
        state = propeller.calculate_performance(rpm=0, boat_speed=0)

        assert state.thrust == 0.0

    def test_thrust_increases_with_rpm(self, propeller):
        """Test thrust increases with RPM."""
        state_low = propeller.calculate_performance(rpm=1000, boat_speed=5)
        state_high = propeller.calculate_performance(rpm=2000, boat_speed=5)

        assert state_high.thrust > state_low.thrust

    def test_thrust_coefficient(self, propeller):
        """Test thrust coefficient is reasonable."""
        Kt = propeller.thrust_coefficient(J=0.5)

        assert Kt > 0
        assert Kt < 1.0

    def test_efficiency(self, propeller):
        """Test propeller efficiency is reasonable."""
        state = propeller.calculate_performance(rpm=2000, boat_speed=10)

        assert 0 < state.efficiency < 1.0


class TestPropulsionSystem:
    """Tests for integrated PropulsionSystem."""

    @pytest.fixture
    def system(self):
        """Create a test propulsion system."""
        return create_propulsion_system(
            battery_capacity_ah=100.0,
            battery_voltage=48.0,
            motor_power_kw=10.0,
            propeller_diameter_m=0.3,
        )

    def test_system_creation(self, system):
        """Test propulsion system is created correctly."""
        assert system.battery is not None
        assert system.motor is not None
        assert system.propeller is not None

    def test_thrust_generation(self, system):
        """Test thrust is generated at throttle."""
        state = system.compute_thrust(throttle=0.5, boat_speed=5.0, dt=0.01)

        assert state.thrust > 0

    def test_power_consumption(self, system):
        """Test power is consumed when generating thrust."""
        state = system.compute_thrust(throttle=0.7, boat_speed=5.0, dt=0.01)

        assert state.power_consumption > 0

    def test_battery_discharge(self, system):
        """Test battery discharges during operation."""
        initial_soc = system.battery.soc

        for _ in range(1000):
            system.compute_thrust(throttle=0.5, boat_speed=5.0, dt=0.01)

        assert system.battery.soc < initial_soc

    def test_max_thrust(self, system):
        """Test max thrust calculation."""
        max_thrust = system.max_thrust(boat_speed=5.0)

        assert max_thrust > 0
