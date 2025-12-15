"""
Configuration handling for hydrofoil boats.

This module provides configuration loading and validation for
all boat subsystems.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path
import yaml
import numpy as np

from hydrofoil.physics.hydrofoil import FoilGeometry
from hydrofoil.physics.hull import HullGeometry
from hydrofoil.propulsion.battery import BatteryConfig
from hydrofoil.propulsion.motor import MotorConfig
from hydrofoil.propulsion.propeller import PropellerConfig
from hydrofoil.control.flight import FlightControllerConfig
from hydrofoil.control.pid import PIDGains


@dataclass
class FoilConfig:
    """Configuration for a single foil."""

    geometry: FoilGeometry
    position: np.ndarray  # [x, y, z] position relative to CG
    type: str = "standard"  # "standard", "t-foil", "surface-piercing"
    cl_alpha: float = 2 * np.pi
    cd0: float = 0.008
    cl_max: float = 1.2


@dataclass
class Config:
    """Complete hydrofoil boat configuration."""

    # Boat name/identifier
    name: str = "HydrofoilBoat"

    # Mass properties
    mass: float = 500.0  # Total mass [kg]
    cg_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    inertia: np.ndarray = field(
        default_factory=lambda: np.array([100.0, 500.0, 500.0])
    )  # [Ixx, Iyy, Izz]

    # Hull configuration
    hull: HullGeometry = field(
        default_factory=lambda: HullGeometry(
            length=5.0,
            beam=1.5,
            draft=0.3,
            displacement=0.5,
            wetted_area=8.0,
        )
    )

    # Foil configurations
    front_foil: Optional[FoilConfig] = None
    rear_foil: Optional[FoilConfig] = None

    # Propulsion
    battery: Optional[BatteryConfig] = None
    motor: Optional[MotorConfig] = None
    propeller: Optional[PropellerConfig] = None
    gear_ratio: float = 2.0

    # Control
    flight_control: Optional[FlightControllerConfig] = None

    # Environment
    water_density: float = 1025.0
    water_temperature: float = 15.0

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """
        Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file

        Returns:
            Config object
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """
        Create configuration from dictionary.

        Args:
            data: Configuration dictionary

        Returns:
            Config object
        """
        config = cls()

        # Basic properties
        config.name = data.get("name", "HydrofoilBoat")
        config.mass = data.get("mass", 500.0)

        if "cg_position" in data:
            config.cg_position = np.array(data["cg_position"])

        if "inertia" in data:
            config.inertia = np.array(data["inertia"])

        # Hull
        if "hull" in data:
            h = data["hull"]
            config.hull = HullGeometry(
                length=h.get("length", 5.0),
                beam=h.get("beam", 1.5),
                draft=h.get("draft", 0.3),
                displacement=h.get("displacement", 0.5),
                wetted_area=h.get("wetted_area", 8.0),
                lcb=h.get("lcb", 0.0),
                deadrise_angle=h.get("deadrise_angle", 20.0),
            )

        # Foils
        if "front_foil" in data:
            config.front_foil = cls._parse_foil_config(data["front_foil"])

        if "rear_foil" in data:
            config.rear_foil = cls._parse_foil_config(data["rear_foil"])

        # Propulsion
        if "battery" in data:
            b = data["battery"]
            config.battery = BatteryConfig(
                capacity_ah=b.get("capacity_ah", 100.0),
                nominal_voltage=b.get("nominal_voltage", 48.0),
                cells_series=b.get("cells_series", 13),
                cells_parallel=b.get("cells_parallel", 1),
                internal_resistance=b.get("internal_resistance", 0.05),
                max_discharge_rate=b.get("max_discharge_rate", 3.0),
            )

        if "motor" in data:
            m = data["motor"]
            config.motor = MotorConfig(
                max_power=m.get("max_power", 10000),
                max_torque=m.get("max_torque", 50),
                max_rpm=m.get("max_rpm", 4000),
                nominal_voltage=m.get("nominal_voltage", 48),
                peak_efficiency=m.get("peak_efficiency", 0.95),
            )

        if "propeller" in data:
            p = data["propeller"]
            config.propeller = PropellerConfig(
                diameter=p.get("diameter", 0.3),
                pitch=p.get("pitch", 0.36),
                num_blades=p.get("num_blades", 3),
                blade_area_ratio=p.get("blade_area_ratio", 0.5),
            )

        config.gear_ratio = data.get("gear_ratio", 2.0)

        # Flight control
        if "flight_control" in data:
            config.flight_control = FlightControllerConfig.from_dict(data["flight_control"])

        # Environment
        config.water_density = data.get("water_density", 1025.0)
        config.water_temperature = data.get("water_temperature", 15.0)

        return config

    @staticmethod
    def _parse_foil_config(data: Dict[str, Any]) -> FoilConfig:
        """Parse foil configuration from dictionary."""
        geom = data.get("geometry", {})
        geometry = FoilGeometry(
            span=geom.get("span", 1.0),
            chord=geom.get("chord", 0.2),
            thickness_ratio=geom.get("thickness_ratio", 0.12),
            camber=geom.get("camber", 0.02),
            sweep_angle=geom.get("sweep_angle", 0.0),
        )

        position = np.array(data.get("position", [0.0, 0.0, -0.5]))

        return FoilConfig(
            geometry=geometry,
            position=position,
            type=data.get("type", "standard"),
            cl_alpha=data.get("cl_alpha", 2 * np.pi),
            cd0=data.get("cd0", 0.008),
            cl_max=data.get("cl_max", 1.2),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        data = {
            "name": self.name,
            "mass": self.mass,
            "cg_position": self.cg_position.tolist(),
            "inertia": self.inertia.tolist(),
            "hull": {
                "length": self.hull.length,
                "beam": self.hull.beam,
                "draft": self.hull.draft,
                "displacement": self.hull.displacement,
                "wetted_area": self.hull.wetted_area,
                "lcb": self.hull.lcb,
                "deadrise_angle": self.hull.deadrise_angle,
            },
            "water_density": self.water_density,
            "water_temperature": self.water_temperature,
            "gear_ratio": self.gear_ratio,
        }

        if self.front_foil:
            data["front_foil"] = self._foil_to_dict(self.front_foil)

        if self.rear_foil:
            data["rear_foil"] = self._foil_to_dict(self.rear_foil)

        if self.battery:
            data["battery"] = {
                "capacity_ah": self.battery.capacity_ah,
                "nominal_voltage": self.battery.nominal_voltage,
                "cells_series": self.battery.cells_series,
                "cells_parallel": self.battery.cells_parallel,
            }

        if self.motor:
            data["motor"] = {
                "max_power": self.motor.max_power,
                "max_torque": self.motor.max_torque,
                "max_rpm": self.motor.max_rpm,
                "nominal_voltage": self.motor.nominal_voltage,
            }

        if self.propeller:
            data["propeller"] = {
                "diameter": self.propeller.diameter,
                "pitch": self.propeller.pitch,
                "num_blades": self.propeller.num_blades,
            }

        return data

    @staticmethod
    def _foil_to_dict(foil: FoilConfig) -> Dict[str, Any]:
        """Convert foil configuration to dictionary."""
        return {
            "geometry": {
                "span": foil.geometry.span,
                "chord": foil.geometry.chord,
                "thickness_ratio": foil.geometry.thickness_ratio,
                "camber": foil.geometry.camber,
                "sweep_angle": foil.geometry.sweep_angle,
            },
            "position": foil.position.tolist(),
            "type": foil.type,
            "cl_alpha": foil.cl_alpha,
            "cd0": foil.cd0,
            "cl_max": foil.cl_max,
        }

    def to_yaml(self, path: str) -> None:
        """
        Save configuration to YAML file.

        Args:
            path: Output file path
        """
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    @classmethod
    def default(cls) -> "Config":
        """Create a default configuration for a small hydrofoil boat."""
        config = cls()
        config.name = "DefaultHydrofoil"
        config.mass = 300.0
        config.cg_position = np.array([0.0, 0.0, 0.1])
        config.inertia = np.array([50.0, 200.0, 200.0])

        # Hull
        config.hull = HullGeometry(
            length=4.0,
            beam=1.2,
            draft=0.25,
            displacement=0.3,
            wetted_area=6.0,
            deadrise_angle=22.0,
        )

        # Front foil
        config.front_foil = FoilConfig(
            geometry=FoilGeometry(span=1.0, chord=0.15, camber=0.02),
            position=np.array([1.5, 0.0, -0.4]),
            type="t-foil",
        )

        # Rear foil
        config.rear_foil = FoilConfig(
            geometry=FoilGeometry(span=0.8, chord=0.12, camber=0.015),
            position=np.array([-1.5, 0.0, -0.35]),
            type="t-foil",
        )

        # Battery
        config.battery = BatteryConfig(
            capacity_ah=80.0,
            nominal_voltage=48.0,
            cells_series=13,
            cells_parallel=1,
        )

        # Motor
        config.motor = MotorConfig(
            max_power=8000,
            max_torque=40,
            max_rpm=4000,
            nominal_voltage=48,
        )

        # Propeller
        config.propeller = PropellerConfig(
            diameter=0.25,
            pitch=0.3,
            num_blades=3,
        )

        # Flight control
        config.flight_control = FlightControllerConfig()

        return config
