"""
Main hydrofoil boat model.

This module integrates all subsystems into a complete hydrofoil boat
model with 6-DOF dynamics.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np

from hydrofoil.config import Config, FoilConfig
from hydrofoil.physics.hydrofoil import Hydrofoil, TFoil, FoilGeometry, FoilForces
from hydrofoil.physics.hull import Hull, HullGeometry, HullForces
from hydrofoil.physics.water import WaterProperties, WaveModel, WaveSpectrum
from hydrofoil.propulsion.system import PropulsionSystem, PropulsionState
from hydrofoil.propulsion.battery import Battery, BatteryConfig
from hydrofoil.propulsion.motor import ElectricMotor, MotorConfig
from hydrofoil.propulsion.propeller import Propeller, PropellerConfig
from hydrofoil.control.flight import FlightController, FlightControllerConfig, FlightControlOutput


@dataclass
class BoatState:
    """Complete boat state at a point in time."""

    # Time
    time: float

    # Position and orientation (inertial frame)
    position: np.ndarray  # [x, y, z] [m]
    attitude: np.ndarray  # [roll, pitch, yaw] [rad]

    # Velocities (body frame)
    velocity: np.ndarray  # [u, v, w] [m/s]
    angular_velocity: np.ndarray  # [p, q, r] [rad/s]

    # Derived quantities
    speed: float  # Forward speed [m/s]
    heading: float  # Heading [rad]
    height: float  # Ride height above water [m]

    # Subsystem states
    propulsion: Optional[PropulsionState] = None
    front_foil: Optional[FoilForces] = None
    rear_foil: Optional[FoilForces] = None
    hull: Optional[HullForces] = None
    flight_control: Optional[FlightControlOutput] = None

    # Control inputs
    throttle: float = 0.0
    steering: float = 0.0


class HydrofoilBoat:
    """
    Complete hydrofoil electric boat model.

    Integrates hull, foils, propulsion, and control systems into
    a unified 6-DOF simulation model.
    """

    GRAVITY = 9.81

    def __init__(self, config: Config):
        """
        Initialize hydrofoil boat.

        Args:
            config: Boat configuration
        """
        self.config = config

        # Mass properties
        self.mass = config.mass
        self.cg = config.cg_position.copy()
        self.inertia = np.diag(config.inertia)  # Inertia tensor

        # Initialize hull
        self.hull = Hull(config.hull, config.mass, config.cg_position)

        # Initialize foils
        self.front_foil = self._create_foil(config.front_foil) if config.front_foil else None
        self.rear_foil = self._create_foil(config.rear_foil) if config.rear_foil else None

        # Initialize propulsion
        self.propulsion = self._create_propulsion(config)

        # Initialize flight controller
        self.flight_controller = FlightController(
            config.flight_control or FlightControllerConfig()
        )

        # Water properties
        self.water = WaterProperties(
            density=config.water_density, temperature=config.water_temperature
        )
        self.waves: Optional[WaveModel] = None

        # State variables
        self._position = np.zeros(3)  # [x, y, z] in inertial frame
        self._attitude = np.zeros(3)  # [roll, pitch, yaw]
        self._velocity = np.zeros(3)  # [u, v, w] in body frame
        self._angular_velocity = np.zeros(3)  # [p, q, r] in body frame
        self._time = 0.0

        # Control inputs
        self._throttle = 0.0
        self._steering = 0.0

    def _create_foil(self, foil_config: FoilConfig) -> Hydrofoil:
        """Create a foil from configuration."""
        if foil_config.type == "t-foil":
            strut_geometry = FoilGeometry(
                span=0.5,  # Default strut length
                chord=foil_config.geometry.chord * 0.8,
            )
            return TFoil(
                foil_geometry=foil_config.geometry,
                strut_geometry=strut_geometry,
                position=foil_config.position,
                cl_alpha=foil_config.cl_alpha,
                cd0=foil_config.cd0,
                cl_max=foil_config.cl_max,
            )
        else:
            return Hydrofoil(
                geometry=foil_config.geometry,
                position=foil_config.position,
                cl_alpha=foil_config.cl_alpha,
                cd0=foil_config.cd0,
                cl_max=foil_config.cl_max,
            )

    def _create_propulsion(self, config: Config) -> Optional[PropulsionSystem]:
        """Create propulsion system from configuration."""
        if not (config.battery and config.motor and config.propeller):
            return None

        battery = Battery(config.battery)
        motor = ElectricMotor(config.motor)
        propeller = Propeller(config.propeller)

        return PropulsionSystem(
            battery=battery,
            motor=motor,
            propeller=propeller,
            gear_ratio=config.gear_ratio,
        )

    def set_waves(self, significant_height: float, peak_period: float) -> None:
        """
        Set wave conditions.

        Args:
            significant_height: Significant wave height [m]
            peak_period: Peak wave period [s]
        """
        spectrum = WaveSpectrum(
            significant_height=significant_height, peak_period=peak_period
        )
        self.waves = WaveModel(spectrum)

    def step(self, dt: float) -> BoatState:
        """
        Advance simulation by one time step.

        Args:
            dt: Time step [s]

        Returns:
            Updated BoatState
        """
        # Current state
        pos = self._position
        att = self._attitude
        vel = self._velocity
        omega = self._angular_velocity

        speed = np.linalg.norm(vel[:2])

        # Calculate ride height (vertical distance from water surface)
        water_elevation = 0.0
        if self.waves:
            water_elevation = self.waves.elevation(pos[0], pos[1], self._time)

        height = -pos[2] - water_elevation  # z is negative below water surface

        # Flight control
        flight_output = self.flight_controller.compute(
            height=height,
            pitch=att[1],
            roll=att[0],
            speed=speed,
            height_rate=-vel[2],
            pitch_rate=omega[1],
            roll_rate=omega[0],
            dt=dt,
        )

        # Apply control to foils
        if self.front_foil:
            self.front_foil.set_flap_angle(flight_output.front_foil_angle)

        if self.rear_foil:
            self.rear_foil.set_flap_angle(flight_output.rear_foil_angle)

        # Calculate forces and moments
        forces = np.zeros(3)  # [Fx, Fy, Fz] in body frame
        moments = np.zeros(3)  # [Mx, My, Mz] in body frame

        # Gravity (transformed to body frame)
        gravity_body = self._rotate_to_body(np.array([0, 0, self.mass * self.GRAVITY]))
        forces += gravity_body

        # Propulsion
        propulsion_state = None
        if self.propulsion:
            propulsion_state = self.propulsion.compute_thrust(
                self._throttle, speed, dt, self.water.density
            )
            forces[0] += propulsion_state.thrust

        # Hull forces
        hull_immersion = max(-pos[2] - self.config.hull.draft / 2, 0)
        hull_forces = self.hull.calculate_forces(
            vel, att, omega, hull_immersion, self.water.density
        )

        forces[0] -= hull_forces.drag
        forces[1] += hull_forces.side_force
        forces[2] -= hull_forces.lift  # Lift is upward, z is down

        moments[0] += hull_forces.roll_moment
        moments[1] += hull_forces.pitch_moment
        moments[2] += hull_forces.yaw_moment

        # Buoyancy
        buoyancy = self.hull.buoyancy_force(hull_immersion, self.water.density)
        forces[2] -= buoyancy  # Buoyancy is upward

        # Front foil forces
        front_foil_forces = None
        if self.front_foil and self.config.front_foil:
            foil_pos = self.config.front_foil.position
            foil_depth = -pos[2] - foil_pos[2]

            if foil_depth > 0:
                front_foil_forces = self.front_foil.calculate_forces(
                    vel, foil_depth, self.water.density
                )

                forces[0] -= front_foil_forces.drag
                forces[2] -= front_foil_forces.lift

                # Moments from foil forces
                moments[1] += front_foil_forces.lift * foil_pos[0]  # Pitch from lift
                moments[1] += front_foil_forces.moment  # Foil pitching moment

        # Rear foil forces
        rear_foil_forces = None
        if self.rear_foil and self.config.rear_foil:
            foil_pos = self.config.rear_foil.position
            foil_depth = -pos[2] - foil_pos[2]

            if foil_depth > 0:
                rear_foil_forces = self.rear_foil.calculate_forces(
                    vel, foil_depth, self.water.density
                )

                forces[0] -= rear_foil_forces.drag
                forces[2] -= rear_foil_forces.lift

                # Moments from foil forces
                moments[1] += rear_foil_forces.lift * foil_pos[0]
                moments[1] += rear_foil_forces.moment

        # Steering (simple yaw moment)
        steering_moment = self._steering * speed * 100  # Simplified steering model
        moments[2] += steering_moment

        # Equations of motion
        # Linear acceleration in body frame
        accel = forces / self.mass

        # Add Coriolis terms for rotating frame
        accel -= np.cross(omega, vel)

        # Angular acceleration
        # M = I * alpha + omega x (I * omega)
        I_omega = self.inertia @ omega
        angular_accel = np.linalg.solve(
            self.inertia, moments - np.cross(omega, I_omega)
        )

        # Integration (semi-implicit Euler)
        vel_new = vel + accel * dt
        omega_new = omega + angular_accel * dt

        # Update attitude
        att_new = att + self._attitude_rate(att, omega_new) * dt

        # Transform velocity to inertial frame for position update
        vel_inertial = self._rotate_to_inertial(vel_new, att_new)

        # Update position
        pos_new = pos + vel_inertial * dt

        # Limit attitude angles
        att_new[0] = np.clip(att_new[0], -np.pi / 4, np.pi / 4)  # Roll
        att_new[1] = np.clip(att_new[1], -np.pi / 6, np.pi / 6)  # Pitch
        att_new[2] = self._normalize_angle(att_new[2])  # Yaw

        # Water surface constraint (can't go below water when in contact)
        if hull_immersion > 0 and pos_new[2] > 0:
            pos_new[2] = 0

        # Update state
        self._position = pos_new
        self._attitude = att_new
        self._velocity = vel_new
        self._angular_velocity = omega_new
        self._time += dt

        # Build state object
        return BoatState(
            time=self._time,
            position=self._position.copy(),
            attitude=self._attitude.copy(),
            velocity=self._velocity.copy(),
            angular_velocity=self._angular_velocity.copy(),
            speed=np.linalg.norm(self._velocity[:2]),
            heading=self._attitude[2],
            height=max(-self._position[2], 0),
            propulsion=propulsion_state,
            front_foil=front_foil_forces,
            rear_foil=rear_foil_forces,
            hull=hull_forces,
            flight_control=flight_output,
            throttle=self._throttle,
            steering=self._steering,
        )

    def _rotate_to_body(self, v_inertial: np.ndarray) -> np.ndarray:
        """Rotate vector from inertial to body frame."""
        roll, pitch, yaw = self._attitude
        return self._rotation_matrix(roll, pitch, yaw).T @ v_inertial

    def _rotate_to_inertial(
        self, v_body: np.ndarray, attitude: np.ndarray
    ) -> np.ndarray:
        """Rotate vector from body to inertial frame."""
        roll, pitch, yaw = attitude
        return self._rotation_matrix(roll, pitch, yaw) @ v_body

    @staticmethod
    def _rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """Create rotation matrix from Euler angles (ZYX convention)."""
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @staticmethod
    def _attitude_rate(attitude: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Calculate attitude rate from angular velocity."""
        roll, pitch, _ = attitude
        p, q, r = omega

        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)

        if abs(cp) < 1e-6:
            cp = 1e-6  # Avoid singularity

        roll_rate = p + sr * sp / cp * q + cr * sp / cp * r
        pitch_rate = cr * q - sr * r
        yaw_rate = sr / cp * q + cr / cp * r

        return np.array([roll_rate, pitch_rate, yaw_rate])

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def set_throttle(self, throttle: float) -> None:
        """Set throttle [0-1]."""
        self._throttle = np.clip(throttle, 0.0, 1.0)

    def set_steering(self, steering: float) -> None:
        """Set steering [-1, 1]."""
        self._steering = np.clip(steering, -1.0, 1.0)

    def set_position(self, position: np.ndarray) -> None:
        """Set position [x, y, z]."""
        self._position = np.array(position, dtype=float)

    def set_velocity(self, velocity: np.ndarray) -> None:
        """Set velocity [u, v, w]."""
        self._velocity = np.array(velocity, dtype=float)

    def set_attitude(self, attitude: np.ndarray) -> None:
        """Set attitude [roll, pitch, yaw]."""
        self._attitude = np.array(attitude, dtype=float)

    def reset(self) -> None:
        """Reset boat to initial state."""
        self._position = np.zeros(3)
        self._attitude = np.zeros(3)
        self._velocity = np.zeros(3)
        self._angular_velocity = np.zeros(3)
        self._time = 0.0
        self._throttle = 0.0
        self._steering = 0.0

        if self.propulsion:
            self.propulsion.reset()

        self.flight_controller.reset()

    @property
    def state(self) -> BoatState:
        """Get current boat state."""
        speed = np.linalg.norm(self._velocity[:2])
        height = max(-self._position[2], 0)

        return BoatState(
            time=self._time,
            position=self._position.copy(),
            attitude=self._attitude.copy(),
            velocity=self._velocity.copy(),
            angular_velocity=self._angular_velocity.copy(),
            speed=speed,
            heading=self._attitude[2],
            height=height,
            throttle=self._throttle,
            steering=self._steering,
        )

    @property
    def is_foiling(self) -> bool:
        """Check if boat is in foiling mode."""
        return self.flight_controller.is_foiling
