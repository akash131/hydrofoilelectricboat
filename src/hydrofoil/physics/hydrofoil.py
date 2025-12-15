"""
Hydrofoil physics model.

This module implements the aerodynamic/hydrodynamic forces on submerged hydrofoils,
including lift, drag, and moment calculations with corrections for:
- Finite aspect ratio
- Free surface effects
- Cavitation
- Ventilation
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class FoilGeometry:
    """Hydrofoil geometric parameters."""

    span: float  # Span length [m]
    chord: float  # Chord length [m]
    thickness_ratio: float = 0.12  # t/c ratio
    camber: float = 0.02  # Maximum camber as fraction of chord
    sweep_angle: float = 0.0  # Sweep angle [rad]

    @property
    def area(self) -> float:
        """Planform area [m²]."""
        return self.span * self.chord

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio."""
        return self.span / self.chord


@dataclass
class FoilForces:
    """Forces and moments acting on a hydrofoil."""

    lift: float  # Lift force [N]
    drag: float  # Drag force [N]
    moment: float  # Pitching moment [N·m]
    cavitation_number: float  # Cavitation number [-]
    is_cavitating: bool  # Cavitation flag
    is_ventilated: bool  # Ventilation flag


class Hydrofoil:
    """
    Hydrofoil physics model.

    Models a submerged hydrofoil with lift, drag, and moment calculations.
    Includes corrections for finite aspect ratio, free surface proximity,
    cavitation, and ventilation.
    """

    # Physical constants
    RHO_WATER = 1025.0  # Seawater density [kg/m³]
    P_ATM = 101325.0  # Atmospheric pressure [Pa]
    P_VAPOR = 2338.0  # Water vapor pressure at 20°C [Pa]
    GRAVITY = 9.81  # Gravitational acceleration [m/s²]

    def __init__(
        self,
        geometry: FoilGeometry,
        position: np.ndarray,
        cl_alpha: float = 2 * np.pi,
        cd0: float = 0.008,
        cl_max: float = 1.2,
        efficiency: float = 0.95,
    ):
        """
        Initialize hydrofoil.

        Args:
            geometry: Foil geometric parameters
            position: Position relative to boat CG [x, y, z] in body frame [m]
            cl_alpha: Lift curve slope [1/rad]
            cd0: Zero-lift drag coefficient
            cl_max: Maximum lift coefficient before stall
            efficiency: Span efficiency factor for induced drag
        """
        self.geometry = geometry
        self.position = np.array(position, dtype=float)
        self.cl_alpha = cl_alpha
        self.cd0 = cd0
        self.cl_max = cl_max
        self.efficiency = efficiency

        # State
        self.angle_of_attack = 0.0  # Current AoA [rad]
        self.flap_angle = 0.0  # Control flap deflection [rad]

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = RHO_WATER,
    ) -> FoilForces:
        """
        Calculate hydrodynamic forces on the foil.

        Args:
            velocity: Flow velocity relative to foil [u, v, w] [m/s]
            depth: Submergence depth below water surface [m]
            density: Water density [kg/m³]

        Returns:
            FoilForces object with lift, drag, moment, and cavitation info
        """
        # Flow speed and direction
        speed = np.linalg.norm(velocity)
        if speed < 0.1:
            return FoilForces(
                lift=0.0,
                drag=0.0,
                moment=0.0,
                cavitation_number=float("inf"),
                is_cavitating=False,
                is_ventilated=False,
            )

        # Calculate angle of attack from velocity components
        # Assuming velocity is in foil reference frame: [forward, lateral, downward]
        alpha = np.arctan2(velocity[2], velocity[0]) + self.angle_of_attack + self.flap_angle

        # Dynamic pressure
        q = 0.5 * density * speed**2

        # Calculate lift coefficient
        cl = self._calculate_cl(alpha, depth)

        # Calculate drag coefficient
        cd = self._calculate_cd(cl)

        # Apply free surface correction
        surface_factor = self._free_surface_correction(depth, speed)
        cl *= surface_factor
        cd *= (1 + 0.1 * (1 - surface_factor))  # Slight drag increase near surface

        # Calculate forces
        lift = cl * q * self.geometry.area
        drag = cd * q * self.geometry.area

        # Pitching moment (about quarter chord)
        cm = self._calculate_cm(alpha)
        moment = cm * q * self.geometry.area * self.geometry.chord

        # Cavitation check
        cavitation_number = self._cavitation_number(speed, depth, density)
        is_cavitating = cavitation_number < 0.5  # Typical cavitation inception

        # Ventilation check (air entrainment from surface)
        is_ventilated = depth < 0.5 * self.geometry.chord and speed > 5.0

        # Reduce lift if cavitating or ventilated
        if is_cavitating:
            lift *= 0.7
        if is_ventilated:
            lift *= 0.3
            drag *= 1.5

        return FoilForces(
            lift=lift,
            drag=drag,
            moment=moment,
            cavitation_number=cavitation_number,
            is_cavitating=is_cavitating,
            is_ventilated=is_ventilated,
        )

    def _calculate_cl(self, alpha: float, depth: float) -> float:
        """
        Calculate lift coefficient.

        Uses thin airfoil theory with finite aspect ratio correction.
        """
        # Aspect ratio correction (Prandtl lifting line)
        ar = self.geometry.aspect_ratio
        cl_alpha_corrected = self.cl_alpha / (1 + self.cl_alpha / (np.pi * ar * self.efficiency))

        # Basic lift coefficient
        cl = cl_alpha_corrected * alpha

        # Add camber contribution
        cl += 2 * np.pi * self.geometry.camber

        # Limit to max lift (soft stall model)
        if abs(cl) > self.cl_max:
            stall_factor = self.cl_max / abs(cl)
            cl = np.sign(cl) * self.cl_max * (1 - 0.3 * (1 - stall_factor))

        return cl

    def _calculate_cd(self, cl: float) -> float:
        """
        Calculate drag coefficient.

        Includes profile drag and induced drag.
        """
        # Profile drag (increases with lift due to pressure distribution)
        cd_profile = self.cd0 * (1 + 0.1 * cl**2)

        # Induced drag
        ar = self.geometry.aspect_ratio
        cd_induced = cl**2 / (np.pi * ar * self.efficiency)

        return cd_profile + cd_induced

    def _calculate_cm(self, alpha: float) -> float:
        """
        Calculate pitching moment coefficient about quarter chord.

        For symmetric foils, Cm_ac ≈ 0. Camber shifts the zero-lift moment.
        """
        # Moment due to camber (negative for positive camber)
        cm_0 = -np.pi * self.geometry.camber / 2

        # Add small alpha dependence
        cm = cm_0 - 0.05 * alpha

        return cm

    def _free_surface_correction(self, depth: float, speed: float) -> float:
        """
        Calculate free surface effect on lift.

        Near the surface, the lift is reduced due to wave-making and
        pressure relief. Based on Froude depth number.
        """
        if depth <= 0:
            return 0.0

        # Froude depth number
        fn_depth = speed / np.sqrt(self.GRAVITY * depth)

        # At high Froude numbers (shallow/fast), lift is reduced
        # At low Froude numbers (deep/slow), full lift is developed
        if fn_depth < 1.0:
            return 1.0 - 0.3 * fn_depth**2
        else:
            return 0.7 / fn_depth

    def _cavitation_number(
        self, speed: float, depth: float, density: float
    ) -> float:
        """
        Calculate cavitation number.

        σ = (P_local - P_vapor) / (0.5 * ρ * V²)
        """
        # Local pressure (atmospheric + hydrostatic)
        p_local = self.P_ATM + density * self.GRAVITY * max(depth, 0)

        # Dynamic pressure
        q = 0.5 * density * speed**2

        if q < 1.0:
            return float("inf")

        return (p_local - self.P_VAPOR) / q

    def set_angle_of_attack(self, angle: float) -> None:
        """Set the foil's base angle of attack [rad]."""
        self.angle_of_attack = angle

    def set_flap_angle(self, angle: float) -> None:
        """Set the control flap deflection [rad]."""
        self.flap_angle = np.clip(angle, -np.radians(15), np.radians(15))


class TFoil(Hydrofoil):
    """
    T-foil configuration with vertical strut.

    Common configuration with a horizontal lifting surface
    at the bottom of a vertical strut.
    """

    def __init__(
        self,
        foil_geometry: FoilGeometry,
        strut_geometry: FoilGeometry,
        position: np.ndarray,
        **kwargs,
    ):
        """
        Initialize T-foil.

        Args:
            foil_geometry: Geometry of horizontal lifting foil
            strut_geometry: Geometry of vertical strut
            position: Position relative to boat CG
            **kwargs: Additional arguments for Hydrofoil
        """
        super().__init__(foil_geometry, position, **kwargs)
        self.strut_geometry = strut_geometry
        self.strut = Hydrofoil(strut_geometry, position, cl_alpha=0, cd0=0.01)

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = Hydrofoil.RHO_WATER,
    ) -> FoilForces:
        """Calculate combined forces from foil and strut."""
        # Main foil forces
        foil_forces = super().calculate_forces(velocity, depth, density)

        # Strut drag (no lift from symmetric strut)
        speed = np.linalg.norm(velocity)
        q = 0.5 * density * speed**2
        strut_wetted_length = min(depth, self.strut_geometry.span)
        strut_area = strut_wetted_length * self.strut_geometry.chord
        strut_drag = 0.01 * q * strut_area

        return FoilForces(
            lift=foil_forces.lift,
            drag=foil_forces.drag + strut_drag,
            moment=foil_forces.moment,
            cavitation_number=foil_forces.cavitation_number,
            is_cavitating=foil_forces.is_cavitating,
            is_ventilated=foil_forces.is_ventilated,
        )
