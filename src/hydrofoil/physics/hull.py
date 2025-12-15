"""
Hull hydrodynamics model.

This module implements hull resistance and hydrodynamic forces for
the boat hull, including both displacement and planing modes.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class HullGeometry:
    """Hull geometric parameters."""

    length: float  # Length overall [m]
    beam: float  # Maximum beam [m]
    draft: float  # Design draft [m]
    displacement: float  # Displacement volume [m³]
    wetted_area: float  # Wetted surface area [m²]
    lcb: float = 0.0  # Longitudinal center of buoyancy from midship [m]
    deadrise_angle: float = 20.0  # Deadrise angle at transom [deg]

    @property
    def length_beam_ratio(self) -> float:
        """Length to beam ratio."""
        return self.length / self.beam

    @property
    def block_coefficient(self) -> float:
        """Block coefficient Cb."""
        return self.displacement / (self.length * self.beam * self.draft)


@dataclass
class HullForces:
    """Forces and moments acting on the hull."""

    drag: float  # Total drag force [N]
    side_force: float  # Lateral force [N]
    lift: float  # Hydrodynamic lift [N]
    roll_moment: float  # Roll moment [N·m]
    pitch_moment: float  # Pitch moment [N·m]
    yaw_moment: float  # Yaw moment [N·m]


class Hull:
    """
    Hull hydrodynamics model.

    Models hull resistance in both displacement and planing regimes,
    including friction, wave-making, and spray drag.
    """

    GRAVITY = 9.81  # Gravitational acceleration [m/s²]
    RHO_WATER = 1025.0  # Seawater density [kg/m³]

    def __init__(
        self,
        geometry: HullGeometry,
        mass: float,
        cg_position: np.ndarray,
    ):
        """
        Initialize hull model.

        Args:
            geometry: Hull geometric parameters
            mass: Total boat mass [kg]
            cg_position: Center of gravity position [x, y, z] [m]
        """
        self.geometry = geometry
        self.mass = mass
        self.cg_position = np.array(cg_position, dtype=float)

        # Derived properties
        self.weight = mass * self.GRAVITY

    def calculate_forces(
        self,
        velocity: np.ndarray,
        attitude: np.ndarray,
        angular_velocity: np.ndarray,
        immersion_depth: float,
        density: float = RHO_WATER,
    ) -> HullForces:
        """
        Calculate hull hydrodynamic forces.

        Args:
            velocity: Velocity in body frame [u, v, w] [m/s]
            attitude: Euler angles [roll, pitch, yaw] [rad]
            angular_velocity: Angular velocity [p, q, r] [rad/s]
            immersion_depth: Hull immersion depth [m]
            density: Water density [kg/m³]

        Returns:
            HullForces object with forces and moments
        """
        speed = np.linalg.norm(velocity[:2])  # Horizontal speed
        u, v, w = velocity
        roll, pitch, yaw = attitude

        # Froude number
        fn = speed / np.sqrt(self.GRAVITY * self.geometry.length)

        # Calculate drag components
        if immersion_depth > 0:
            drag = self._calculate_drag(speed, fn, immersion_depth, density)
            lift = self._calculate_lift(speed, pitch, immersion_depth, density)
            side_force = self._calculate_side_force(v, speed, density)
        else:
            # Hull out of water (foiling)
            drag = self._calculate_air_drag(speed)
            lift = 0.0
            side_force = 0.0

        # Moments
        roll_moment = self._calculate_roll_moment(roll, v, angular_velocity[0], density)
        pitch_moment = self._calculate_pitch_moment(pitch, speed, angular_velocity[1], density)
        yaw_moment = self._calculate_yaw_moment(v, angular_velocity[2], density)

        return HullForces(
            drag=drag,
            side_force=side_force,
            lift=lift,
            roll_moment=roll_moment,
            pitch_moment=pitch_moment,
            yaw_moment=yaw_moment,
        )

    def _calculate_drag(
        self, speed: float, fn: float, immersion: float, density: float
    ) -> float:
        """
        Calculate total hull drag.

        Combines friction, wave-making, and spray drag.
        """
        if speed < 0.1:
            return 0.0

        # Wetted area (varies with immersion)
        wetted_fraction = min(immersion / self.geometry.draft, 1.0)
        wetted_area = self.geometry.wetted_area * wetted_fraction

        # Reynolds number
        Re = speed * self.geometry.length / 1.19e-6

        # Friction drag (ITTC-57 correlation)
        Cf = 0.075 / (np.log10(Re) - 2) ** 2
        friction_drag = 0.5 * density * speed**2 * wetted_area * Cf

        # Wave-making drag (empirical)
        if fn < 0.4:
            Cw = 0.001 * fn**2
        elif fn < 0.55:
            Cw = 0.002 * fn**4
        else:
            # Planing regime - wave drag decreases
            Cw = 0.003 * (0.55 / fn) ** 2

        wave_drag = 0.5 * density * speed**2 * wetted_area * Cw

        # Spray drag (significant at high speeds)
        spray_drag = 0.0
        if fn > 0.5:
            Cs = 0.002 * (fn - 0.5) ** 2
            spray_drag = 0.5 * density * speed**2 * wetted_area * Cs

        return friction_drag + wave_drag + spray_drag

    def _calculate_air_drag(self, speed: float) -> float:
        """Calculate aerodynamic drag when hull is airborne."""
        # Approximate frontal area
        frontal_area = self.geometry.beam * 0.5  # Rough estimate
        Cd = 0.8  # Bluff body
        rho_air = 1.225

        return 0.5 * rho_air * speed**2 * frontal_area * Cd

    def _calculate_lift(
        self, speed: float, pitch: float, immersion: float, density: float
    ) -> float:
        """
        Calculate hull hydrodynamic lift.

        Significant in planing regime.
        """
        if speed < 1.0:
            return 0.0

        fn = speed / np.sqrt(self.GRAVITY * self.geometry.length)

        if fn < 0.4:
            # Displacement mode - minimal dynamic lift
            return 0.0

        # Planing lift
        deadrise = np.radians(self.geometry.deadrise_angle)
        beam = self.geometry.beam

        # Savitsky planing equations (simplified)
        wetted_length = self.geometry.length * min(immersion / self.geometry.draft, 1.0)
        lambda_w = wetted_length / beam  # Wetted length-beam ratio

        # Lift coefficient
        Cv = speed / np.sqrt(self.GRAVITY * beam)  # Speed coefficient
        tau = abs(pitch)  # Trim angle

        # Empirical lift coefficient
        Cl = tau * 0.012 * lambda_w**0.5 / (Cv**0.5)
        Cl = min(Cl, 0.3)  # Limit

        lift = 0.5 * density * speed**2 * beam**2 * Cl

        return lift

    def _calculate_side_force(self, v: float, speed: float, density: float) -> float:
        """Calculate lateral force from sideslip."""
        if speed < 0.1:
            return 0.0

        # Sideslip angle
        beta = np.arctan2(v, speed)

        # Lateral area (approximate)
        lateral_area = self.geometry.length * self.geometry.draft * 0.5

        # Side force coefficient (linear for small angles)
        Cy = -1.5 * beta

        return 0.5 * density * speed**2 * lateral_area * Cy

    def _calculate_roll_moment(
        self, roll: float, v: float, p: float, density: float
    ) -> float:
        """Calculate roll moment."""
        # Hydrostatic restoring moment
        GM = 0.3 * self.geometry.beam  # Approximate metacentric height
        restoring = -self.weight * GM * np.sin(roll)

        # Roll damping
        damping_coeff = 0.1 * density * self.geometry.length * self.geometry.beam**3
        damping = -damping_coeff * p

        return restoring + damping

    def _calculate_pitch_moment(
        self, pitch: float, speed: float, q: float, density: float
    ) -> float:
        """Calculate pitch moment."""
        # Hydrostatic restoring moment
        GML = 0.5 * self.geometry.length  # Approximate longitudinal metacentric height
        restoring = -self.weight * GML * np.sin(pitch) * 0.1

        # Pitch damping
        damping_coeff = 0.05 * density * self.geometry.length**3 * self.geometry.beam
        damping = -damping_coeff * q

        return restoring + damping

    def _calculate_yaw_moment(self, v: float, r: float, density: float) -> float:
        """Calculate yaw moment."""
        # Yaw damping
        damping_coeff = 0.02 * self.RHO_WATER * self.geometry.length**3 * self.geometry.draft
        damping = -damping_coeff * r

        return damping

    def buoyancy_force(self, immersion_depth: float, density: float = RHO_WATER) -> float:
        """
        Calculate buoyancy force.

        Args:
            immersion_depth: Hull immersion depth [m]
            density: Water density [kg/m³]

        Returns:
            Buoyancy force [N] (positive upward)
        """
        if immersion_depth <= 0:
            return 0.0

        # Approximate submerged volume
        fraction = min(immersion_depth / self.geometry.draft, 1.0)
        submerged_volume = self.geometry.displacement * fraction

        return density * self.GRAVITY * submerged_volume
