"""
Integrated propulsion system.

This module combines battery, motor, and propeller models into
a complete electric propulsion system.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from hydrofoil.propulsion.battery import Battery, BatteryConfig, BatteryState
from hydrofoil.propulsion.motor import ElectricMotor, MotorConfig, MotorState
from hydrofoil.propulsion.propeller import Propeller, PropellerConfig, PropellerState


@dataclass
class PropulsionState:
    """Complete propulsion system state."""

    battery: BatteryState
    motor: MotorState
    propeller: PropellerState
    thrust: float  # Net thrust [N]
    power_consumption: float  # Power from battery [W]
    range_remaining: float  # Estimated range [s]


class PropulsionSystem:
    """
    Integrated electric propulsion system.

    Combines battery, motor controller, and propeller into a
    complete system with coordinated control.
    """

    def __init__(
        self,
        battery: Battery,
        motor: ElectricMotor,
        propeller: Propeller,
        gear_ratio: float = 1.0,
        drivetrain_efficiency: float = 0.98,
    ):
        """
        Initialize propulsion system.

        Args:
            battery: Battery model
            motor: Electric motor model
            propeller: Propeller model
            gear_ratio: Gear ratio (motor:propeller)
            drivetrain_efficiency: Mechanical drivetrain efficiency
        """
        self.battery = battery
        self.motor = motor
        self.propeller = propeller
        self.gear_ratio = gear_ratio
        self.drivetrain_efficiency = drivetrain_efficiency

        # State
        self._motor_rpm = 0.0
        self._throttle = 0.0

    def compute_thrust(
        self,
        throttle: float,
        boat_speed: float,
        dt: float,
        water_density: float = 1025.0,
    ) -> PropulsionState:
        """
        Compute thrust output for given throttle command.

        Args:
            throttle: Throttle command [0-1]
            boat_speed: Current boat speed [m/s]
            dt: Time step [s]
            water_density: Water density [kg/m³]

        Returns:
            PropulsionState with all subsystem states
        """
        self._throttle = np.clip(throttle, 0.0, 1.0)

        # Get battery voltage
        battery_state = self.battery.get_state()
        voltage = battery_state.voltage

        # Motor operating point
        motor_state = self.motor.compute_torque(
            self._throttle, self._motor_rpm, voltage
        )

        # Propeller RPM (through gearbox)
        prop_rpm = self._motor_rpm / self.gear_ratio

        # Propeller performance
        prop_state = self.propeller.calculate_performance(
            prop_rpm, boat_speed, water_density
        )

        # Torque balance for RPM update
        motor_torque_at_prop = motor_state.torque * self.gear_ratio * self.drivetrain_efficiency
        prop_torque = prop_state.torque

        # Motor inertia reflected to propeller
        inertia = self.motor.config.inertia * self.gear_ratio**2

        # Angular acceleration
        torque_net = motor_torque_at_prop - prop_torque
        alpha = torque_net / (inertia + 0.01)  # Add small value to avoid division issues

        # Update motor RPM
        omega = self._motor_rpm * 2 * np.pi / 60
        omega += alpha * dt
        omega = max(omega, 0)
        self._motor_rpm = omega * 60 / (2 * np.pi)

        # Limit to motor max RPM
        self._motor_rpm = min(self._motor_rpm, self.motor.config.max_rpm)

        # Power consumption
        power_consumption = motor_state.power_electrical

        # Update battery state
        if voltage > 0:
            current = power_consumption / voltage
        else:
            current = 0
        self.battery.update(current, dt)

        # Update motor temperature
        self.motor.update_temperature(motor_state.current, dt)

        # Range estimate
        range_remaining = self.battery.range_estimate(power_consumption)

        # Updated battery state after consumption
        battery_state = self.battery.get_state(current)

        return PropulsionState(
            battery=battery_state,
            motor=motor_state,
            propeller=prop_state,
            thrust=prop_state.thrust,
            power_consumption=power_consumption,
            range_remaining=range_remaining,
        )

    def max_thrust(self, boat_speed: float, water_density: float = 1025.0) -> float:
        """
        Calculate maximum available thrust.

        Args:
            boat_speed: Current boat speed [m/s]
            water_density: Water density [kg/m³]

        Returns:
            Maximum thrust [N]
        """
        # Get max motor torque at current RPM
        voltage = self.battery.open_circuit_voltage()
        max_torque = self.motor.max_torque_at_speed(self._motor_rpm, voltage)

        # Estimate max propeller RPM
        max_motor_rpm = self.motor.config.max_rpm
        max_prop_rpm = max_motor_rpm / self.gear_ratio

        # Get propeller thrust at max RPM
        prop_state = self.propeller.calculate_performance(
            max_prop_rpm, boat_speed, water_density
        )

        return prop_state.thrust

    def set_throttle(self, throttle: float) -> None:
        """Set throttle command [0-1]."""
        self._throttle = np.clip(throttle, 0.0, 1.0)

    @property
    def throttle(self) -> float:
        """Current throttle setting."""
        return self._throttle

    @property
    def motor_rpm(self) -> float:
        """Current motor RPM."""
        return self._motor_rpm

    @property
    def is_battery_low(self) -> bool:
        """Check if battery is low."""
        return self.battery.soc < 0.2

    @property
    def is_overheating(self) -> bool:
        """Check if motor is overheating."""
        return self.motor.is_overheating

    def reset(self) -> None:
        """Reset propulsion system state."""
        self._motor_rpm = 0.0
        self._throttle = 0.0
        self.battery.set_soc(1.0)
        self.battery.set_temperature(25.0)


def create_propulsion_system(
    battery_capacity_ah: float = 100.0,
    battery_voltage: float = 48.0,
    motor_power_kw: float = 10.0,
    propeller_diameter_m: float = 0.3,
) -> PropulsionSystem:
    """
    Create a propulsion system with default parameters.

    Args:
        battery_capacity_ah: Battery capacity [Ah]
        battery_voltage: Nominal battery voltage [V]
        motor_power_kw: Motor power [kW]
        propeller_diameter_m: Propeller diameter [m]

    Returns:
        Configured PropulsionSystem
    """
    # Battery configuration
    cells_series = int(battery_voltage / 3.7)  # Assuming Li-ion cells
    battery_config = BatteryConfig(
        capacity_ah=battery_capacity_ah,
        nominal_voltage=battery_voltage,
        cells_series=cells_series,
        cells_parallel=1,
    )
    battery = Battery(battery_config)

    # Motor configuration
    motor_power = motor_power_kw * 1000
    motor_config = MotorConfig(
        max_power=motor_power,
        max_torque=motor_power / (2000 * 2 * np.pi / 60),  # At 2000 RPM
        max_rpm=4000,
        nominal_voltage=battery_voltage,
    )
    motor = ElectricMotor(motor_config)

    # Propeller configuration
    prop_config = PropellerConfig(
        diameter=propeller_diameter_m,
        pitch=propeller_diameter_m * 1.2,  # P/D = 1.2
        num_blades=3,
    )
    propeller = Propeller(prop_config)

    return PropulsionSystem(
        battery=battery,
        motor=motor,
        propeller=propeller,
        gear_ratio=2.0,  # 2:1 reduction
    )
