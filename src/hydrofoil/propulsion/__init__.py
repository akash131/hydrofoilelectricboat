"""Electric propulsion system models."""

from hydrofoil.propulsion.battery import Battery, BatteryState
from hydrofoil.propulsion.motor import ElectricMotor, MotorState
from hydrofoil.propulsion.propeller import Propeller, PropellerState
from hydrofoil.propulsion.system import PropulsionSystem

__all__ = [
    "Battery",
    "BatteryState",
    "ElectricMotor",
    "MotorState",
    "Propeller",
    "PropellerState",
    "PropulsionSystem",
]
