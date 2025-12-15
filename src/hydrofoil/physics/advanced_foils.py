"""
Advanced foil configurations.

This module provides various hydrofoil configurations used in modern
foiling boats including V-foils, L-foils, and surface-piercing designs.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from hydrofoil.physics.hydrofoil import Hydrofoil, FoilGeometry, FoilForces


@dataclass
class VFoilGeometry:
    """V-foil geometric parameters."""

    span: float  # Total span (tip to tip) [m]
    chord: float  # Chord length [m]
    dihedral_angle: float  # Dihedral angle [rad]
    thickness_ratio: float = 0.12
    camber: float = 0.02

    @property
    def half_span(self) -> float:
        """Half span [m]."""
        return self.span / 2

    @property
    def vertical_projection(self) -> float:
        """Vertical projection of one wing [m]."""
        return self.half_span * np.sin(self.dihedral_angle)

    @property
    def horizontal_projection(self) -> float:
        """Horizontal projection of one wing [m]."""
        return self.half_span * np.cos(self.dihedral_angle)


class VFoil(Hydrofoil):
    """
    V-foil configuration.

    V-foils provide natural height stability - as the boat rises,
    less foil is submerged reducing lift; as it drops, more foil
    enters the water increasing lift.
    """

    def __init__(
        self,
        geometry: VFoilGeometry,
        position: np.ndarray,
        **kwargs,
    ):
        """
        Initialize V-foil.

        Args:
            geometry: V-foil geometric parameters
            position: Position relative to boat CG [m]
            **kwargs: Additional Hydrofoil arguments
        """
        # Create equivalent flat foil geometry for base calculations
        flat_geom = FoilGeometry(
            span=geometry.span,
            chord=geometry.chord,
            thickness_ratio=geometry.thickness_ratio,
            camber=geometry.camber,
        )
        super().__init__(flat_geom, position, **kwargs)

        self.v_geometry = geometry
        self.dihedral = geometry.dihedral_angle

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = 1025.0,
    ) -> FoilForces:
        """
        Calculate V-foil forces with depth-dependent lift.

        The effective span changes with depth due to the dihedral angle,
        providing natural height stability.
        """
        # Calculate submerged span based on depth
        vertical_proj = self.v_geometry.vertical_projection

        if depth <= 0:
            return FoilForces(0, 0, 0, float("inf"), False, False)

        if depth >= vertical_proj:
            # Fully submerged
            submerged_fraction = 1.0
        else:
            # Partially submerged - linear approximation
            submerged_fraction = depth / vertical_proj

        # Effective area scales with submerged fraction
        effective_area = self.geometry.area * submerged_fraction

        # Get base forces
        base_forces = super().calculate_forces(velocity, depth, density)

        # Scale by effective area ratio
        area_ratio = effective_area / self.geometry.area

        # Decompose lift into vertical and lateral components
        cos_dihedral = np.cos(self.dihedral)
        sin_dihedral = np.sin(self.dihedral)

        vertical_lift = base_forces.lift * area_ratio * cos_dihedral
        # Lateral forces cancel for symmetric V-foil

        return FoilForces(
            lift=vertical_lift,
            drag=base_forces.drag * area_ratio,
            moment=base_forces.moment * area_ratio,
            cavitation_number=base_forces.cavitation_number,
            is_cavitating=base_forces.is_cavitating,
            is_ventilated=base_forces.is_ventilated,
        )

    def get_stability_derivative(self, depth: float, speed: float) -> float:
        """
        Calculate height stability derivative dL/dz.

        Negative value indicates stable (lift decreases with height).

        Args:
            depth: Current depth [m]
            speed: Forward speed [m/s]

        Returns:
            Stability derivative [N/m]
        """
        delta = 0.01  # Small perturbation
        velocity = np.array([speed, 0, 0])

        forces_low = self.calculate_forces(velocity, depth - delta)
        forces_high = self.calculate_forces(velocity, depth + delta)

        return (forces_high.lift - forces_low.lift) / (2 * delta)


@dataclass
class LFoilGeometry:
    """L-foil geometric parameters."""

    horizontal_span: float  # Horizontal wing span [m]
    horizontal_chord: float  # Horizontal wing chord [m]
    vertical_span: float  # Vertical strut length [m]
    vertical_chord: float  # Vertical strut chord [m]
    winglet_span: float = 0.0  # Optional winglet [m]
    winglet_angle: float = 0.0  # Winglet cant angle [rad]


class LFoil(Hydrofoil):
    """
    L-foil (or J-foil) configuration.

    Common in modern racing boats, combines a vertical strut
    with a horizontal lifting surface and optional winglet.
    """

    def __init__(
        self,
        geometry: LFoilGeometry,
        position: np.ndarray,
        **kwargs,
    ):
        """
        Initialize L-foil.

        Args:
            geometry: L-foil geometric parameters
            position: Position relative to boat CG [m]
            **kwargs: Additional Hydrofoil arguments
        """
        # Main horizontal foil
        main_geom = FoilGeometry(
            span=geometry.horizontal_span,
            chord=geometry.horizontal_chord,
        )
        super().__init__(main_geom, position, **kwargs)

        self.l_geometry = geometry

        # Strut (vertical, no lift)
        self.strut_geometry = FoilGeometry(
            span=geometry.vertical_span,
            chord=geometry.vertical_chord,
        )

        # Winglet if present
        self.has_winglet = geometry.winglet_span > 0
        if self.has_winglet:
            self.winglet_geometry = FoilGeometry(
                span=geometry.winglet_span,
                chord=geometry.horizontal_chord * 0.8,
            )
            self.winglet_angle = geometry.winglet_angle

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = 1025.0,
    ) -> FoilForces:
        """Calculate L-foil forces including strut drag and winglet effects."""
        speed = np.linalg.norm(velocity)

        if speed < 0.1 or depth <= 0:
            return FoilForces(0, 0, 0, float("inf"), False, False)

        # Main foil forces
        main_depth = depth - self.l_geometry.vertical_span
        if main_depth > 0:
            main_forces = super().calculate_forces(velocity, main_depth, density)
        else:
            main_forces = FoilForces(0, 0, 0, float("inf"), False, False)

        # Strut drag
        q = 0.5 * density * speed**2
        strut_wetted = min(depth, self.l_geometry.vertical_span)
        strut_area = strut_wetted * self.strut_geometry.chord
        strut_cd = 0.01  # Symmetric strut
        strut_drag = strut_cd * q * strut_area

        # Winglet contribution
        winglet_lift = 0.0
        winglet_drag = 0.0

        if self.has_winglet and main_depth > 0:
            # Winglet provides additional lift and induced drag reduction
            winglet_area = self.winglet_geometry.span * self.winglet_geometry.chord
            winglet_cl = 0.5  # Approximate
            winglet_lift = winglet_cl * q * winglet_area * np.cos(self.winglet_angle)
            winglet_drag = 0.02 * q * winglet_area

            # Induced drag reduction from winglet (approximate)
            induced_drag_reduction = 0.1 * main_forces.drag

        total_lift = main_forces.lift + winglet_lift
        total_drag = main_forces.drag + strut_drag + winglet_drag

        if self.has_winglet:
            total_drag -= induced_drag_reduction

        return FoilForces(
            lift=total_lift,
            drag=total_drag,
            moment=main_forces.moment,
            cavitation_number=main_forces.cavitation_number,
            is_cavitating=main_forces.is_cavitating,
            is_ventilated=main_forces.is_ventilated,
        )


class SurfacePiercingFoil(Hydrofoil):
    """
    Surface-piercing hydrofoil.

    Foil that operates partially above the water surface,
    providing natural height regulation through varying
    submerged area.
    """

    def __init__(
        self,
        geometry: FoilGeometry,
        position: np.ndarray,
        pierce_angle: float = 0.5,  # Angle from horizontal [rad]
        **kwargs,
    ):
        """
        Initialize surface-piercing foil.

        Args:
            geometry: Foil geometry
            position: Position relative to boat CG [m]
            pierce_angle: Angle of foil from horizontal [rad]
            **kwargs: Additional Hydrofoil arguments
        """
        super().__init__(geometry, position, **kwargs)
        self.pierce_angle = pierce_angle

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = 1025.0,
    ) -> FoilForces:
        """Calculate forces with surface-piercing effects."""
        speed = np.linalg.norm(velocity)

        if speed < 0.1:
            return FoilForces(0, 0, 0, float("inf"), False, False)

        # Calculate submerged span
        max_depth = self.geometry.span * np.sin(self.pierce_angle)

        if depth <= 0:
            submerged_fraction = 0.0
        elif depth >= max_depth:
            submerged_fraction = 1.0
        else:
            submerged_fraction = depth / max_depth

        # Effective area
        effective_span = self.geometry.span * submerged_fraction
        effective_area = effective_span * self.geometry.chord

        # Base forces with full foil
        base_forces = super().calculate_forces(velocity, depth, density)

        # Scale by submerged fraction
        area_ratio = effective_area / self.geometry.area

        # Additional spray drag at surface
        spray_drag = 0.0
        if 0 < submerged_fraction < 1.0:
            q = 0.5 * density * speed**2
            spray_cd = 0.05 * (1 - submerged_fraction)  # More spray near surface
            spray_drag = spray_cd * q * self.geometry.chord * speed * 0.1

        # Ventilation effects near surface
        ventilation_factor = 1.0
        if depth < 0.5 * self.geometry.chord:
            ventilation_factor = 0.5 + 0.5 * (depth / (0.5 * self.geometry.chord))

        return FoilForces(
            lift=base_forces.lift * area_ratio * ventilation_factor,
            drag=base_forces.drag * area_ratio + spray_drag,
            moment=base_forces.moment * area_ratio,
            cavitation_number=base_forces.cavitation_number,
            is_cavitating=base_forces.is_cavitating,
            is_ventilated=depth < 0.3 * self.geometry.chord,
        )


class WandControlledFoil(Hydrofoil):
    """
    Wand-controlled hydrofoil system.

    Uses a mechanical wand (surface sensor) to automatically
    adjust foil angle based on ride height - common in Moth
    sailing dinghies.
    """

    def __init__(
        self,
        geometry: FoilGeometry,
        position: np.ndarray,
        wand_length: float = 0.8,
        wand_gain: float = 2.0,  # Degrees per cm of wand movement
        **kwargs,
    ):
        """
        Initialize wand-controlled foil.

        Args:
            geometry: Foil geometry
            position: Position relative to boat CG [m]
            wand_length: Length of sensing wand [m]
            wand_gain: Control gain [deg/cm]
            **kwargs: Additional Hydrofoil arguments
        """
        super().__init__(geometry, position, **kwargs)
        self.wand_length = wand_length
        self.wand_gain = wand_gain
        self.target_height = 0.4  # Default target ride height [m]

    def update_from_wand(self, ride_height: float) -> None:
        """
        Update foil angle based on wand position.

        Args:
            ride_height: Current ride height [m]
        """
        # Height error
        height_error = ride_height - self.target_height

        # Convert to wand deflection
        wand_deflection = height_error * 100  # Convert to cm

        # Calculate required flap angle
        flap_angle = -self.wand_gain * wand_deflection * np.pi / 180

        # Apply limits
        self.set_flap_angle(flap_angle)

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = 1025.0,
        ride_height: float = 0.0,
    ) -> FoilForces:
        """Calculate forces with automatic wand adjustment."""
        # Update flap angle from wand
        self.update_from_wand(ride_height)

        # Calculate forces with updated angle
        return super().calculate_forces(velocity, depth, density)


class FlapSystem:
    """
    Multi-segment flap system for fine control.

    Allows independent control of multiple flap segments
    across the foil span.
    """

    def __init__(
        self,
        base_foil: Hydrofoil,
        num_segments: int = 3,
        flap_chord_ratio: float = 0.3,
    ):
        """
        Initialize flap system.

        Args:
            base_foil: Base hydrofoil
            num_segments: Number of flap segments
            flap_chord_ratio: Flap chord / total chord
        """
        self.base_foil = base_foil
        self.num_segments = num_segments
        self.flap_chord_ratio = flap_chord_ratio

        # Individual flap angles
        self.flap_angles = np.zeros(num_segments)

        # Segment boundaries (spanwise)
        self.segment_bounds = np.linspace(0, 1, num_segments + 1)

    def set_flap_angles(self, angles: np.ndarray) -> None:
        """Set individual flap segment angles [rad]."""
        self.flap_angles = np.clip(angles, -np.radians(20), np.radians(20))

    def set_uniform_flap(self, angle: float) -> None:
        """Set all flaps to the same angle [rad]."""
        self.flap_angles = np.full(self.num_segments, angle)
        self.flap_angles = np.clip(self.flap_angles, -np.radians(20), np.radians(20))

    def set_differential_flap(self, mean: float, twist: float) -> None:
        """
        Set flaps with linear twist distribution.

        Args:
            mean: Mean flap angle [rad]
            twist: Twist from root to tip [rad]
        """
        positions = (self.segment_bounds[:-1] + self.segment_bounds[1:]) / 2
        self.flap_angles = mean + twist * (positions - 0.5)
        self.flap_angles = np.clip(self.flap_angles, -np.radians(20), np.radians(20))

    def calculate_forces(
        self,
        velocity: np.ndarray,
        depth: float,
        density: float = 1025.0,
    ) -> FoilForces:
        """Calculate forces with segmented flap effects."""
        # Calculate effective flap angle (area-weighted average)
        effective_angle = np.mean(self.flap_angles)
        self.base_foil.set_flap_angle(effective_angle)

        # Get base forces
        forces = self.base_foil.calculate_forces(velocity, depth, density)

        # Add roll moment from differential flaps
        span = self.base_foil.geometry.span
        speed = np.linalg.norm(velocity)
        q = 0.5 * density * speed**2

        roll_moment = 0.0
        segment_span = span / self.num_segments

        for i, angle in enumerate(self.flap_angles):
            # Position of segment center from centerline
            y_pos = (i + 0.5) * segment_span - span / 2

            # Local lift increment from flap
            delta_cl = 2 * np.pi * angle * self.flap_chord_ratio
            segment_area = segment_span * self.base_foil.geometry.chord
            delta_lift = delta_cl * q * segment_area

            # Contribution to roll moment
            roll_moment += delta_lift * y_pos

        return FoilForces(
            lift=forces.lift,
            drag=forces.drag,
            moment=forces.moment,  # Pitch moment
            cavitation_number=forces.cavitation_number,
            is_cavitating=forces.is_cavitating,
            is_ventilated=forces.is_ventilated,
        ), roll_moment


def create_americas_cup_foil(position: np.ndarray) -> LFoil:
    """Create an America's Cup style L-foil."""
    geometry = LFoilGeometry(
        horizontal_span=2.0,
        horizontal_chord=0.25,
        vertical_span=2.5,
        vertical_chord=0.20,
        winglet_span=0.4,
        winglet_angle=np.radians(15),
    )
    return LFoil(geometry, position, cl_alpha=6.0, cd0=0.006)


def create_moth_foil(position: np.ndarray) -> WandControlledFoil:
    """Create a Moth-style wand-controlled foil."""
    geometry = FoilGeometry(
        span=1.1,
        chord=0.11,
        thickness_ratio=0.09,
        camber=0.02,
    )
    return WandControlledFoil(
        geometry,
        position,
        wand_length=0.8,
        wand_gain=2.5,
        cl_alpha=6.28,
        cd0=0.007,
    )
