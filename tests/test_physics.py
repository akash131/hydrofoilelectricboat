"""Tests for physics models."""

import numpy as np
import pytest

from hydrofoil.physics.hydrofoil import Hydrofoil, FoilGeometry, TFoil
from hydrofoil.physics.hull import Hull, HullGeometry
from hydrofoil.physics.water import WaterProperties, WaveModel, WaveSpectrum


class TestHydrofoil:
    """Tests for Hydrofoil class."""

    @pytest.fixture
    def foil(self):
        """Create a test foil."""
        geometry = FoilGeometry(span=1.0, chord=0.15, camber=0.02)
        return Hydrofoil(geometry, position=np.array([0, 0, -0.5]))

    def test_geometry_properties(self, foil):
        """Test foil geometry calculations."""
        assert foil.geometry.area == pytest.approx(0.15, rel=1e-6)
        assert foil.geometry.aspect_ratio == pytest.approx(1.0 / 0.15, rel=1e-6)

    def test_zero_velocity_forces(self, foil):
        """Test that zero velocity produces zero forces."""
        forces = foil.calculate_forces(
            velocity=np.array([0, 0, 0]),
            depth=0.5,
        )
        assert forces.lift == 0.0
        assert forces.drag == 0.0

    def test_lift_generation(self, foil):
        """Test that lift is generated at speed."""
        forces = foil.calculate_forces(
            velocity=np.array([10, 0, 0]),
            depth=0.5,
        )
        # Should generate positive lift
        assert forces.lift > 0

    def test_lift_increases_with_speed(self, foil):
        """Test that lift increases with speed squared."""
        forces_5 = foil.calculate_forces(np.array([5, 0, 0]), depth=0.5)
        forces_10 = foil.calculate_forces(np.array([10, 0, 0]), depth=0.5)

        # Lift should scale approximately with v²
        ratio = forces_10.lift / forces_5.lift
        assert ratio == pytest.approx(4.0, rel=0.2)

    def test_angle_of_attack_effect(self, foil):
        """Test that angle of attack increases lift."""
        foil.set_angle_of_attack(0.0)
        forces_0 = foil.calculate_forces(np.array([10, 0, 0]), depth=0.5)

        foil.set_angle_of_attack(np.radians(5))
        forces_5 = foil.calculate_forces(np.array([10, 0, 0]), depth=0.5)

        assert forces_5.lift > forces_0.lift

    def test_shallow_depth_reduces_lift(self, foil):
        """Test that shallow depth reduces lift (free surface effect)."""
        forces_deep = foil.calculate_forces(np.array([10, 0, 0]), depth=1.0)
        forces_shallow = foil.calculate_forces(np.array([10, 0, 0]), depth=0.1)

        assert forces_shallow.lift < forces_deep.lift

    def test_cavitation_number(self, foil):
        """Test cavitation number calculation."""
        forces = foil.calculate_forces(np.array([20, 0, 0]), depth=0.5)

        # Should have a finite positive cavitation number
        assert forces.cavitation_number > 0
        assert forces.cavitation_number < 100


class TestTFoil:
    """Tests for T-foil configuration."""

    def test_strut_drag(self):
        """Test that strut adds drag."""
        foil_geom = FoilGeometry(span=1.0, chord=0.15)
        strut_geom = FoilGeometry(span=0.5, chord=0.12)

        tfoil = TFoil(foil_geom, strut_geom, position=np.array([0, 0, -0.5]))
        simple_foil = Hydrofoil(foil_geom, position=np.array([0, 0, -0.5]))

        forces_t = tfoil.calculate_forces(np.array([10, 0, 0]), depth=0.5)
        forces_simple = simple_foil.calculate_forces(np.array([10, 0, 0]), depth=0.5)

        # T-foil should have more drag due to strut
        assert forces_t.drag > forces_simple.drag


class TestHull:
    """Tests for Hull class."""

    @pytest.fixture
    def hull(self):
        """Create a test hull."""
        geometry = HullGeometry(
            length=4.0,
            beam=1.2,
            draft=0.25,
            displacement=0.3,
            wetted_area=6.0,
        )
        return Hull(geometry, mass=300.0, cg_position=np.array([0, 0, 0]))

    def test_buoyancy_force(self, hull):
        """Test buoyancy calculation."""
        buoyancy = hull.buoyancy_force(immersion_depth=0.25)

        # Should support the boat weight at design draft
        weight = 300 * 9.81
        assert buoyancy == pytest.approx(weight, rel=0.3)

    def test_no_buoyancy_above_water(self, hull):
        """Test no buoyancy when hull is out of water."""
        buoyancy = hull.buoyancy_force(immersion_depth=0)
        assert buoyancy == 0.0

    def test_drag_increases_with_speed(self, hull):
        """Test hull drag increases with speed."""
        forces_slow = hull.calculate_forces(
            velocity=np.array([2, 0, 0]),
            attitude=np.zeros(3),
            angular_velocity=np.zeros(3),
            immersion_depth=0.25,
        )

        forces_fast = hull.calculate_forces(
            velocity=np.array([10, 0, 0]),
            attitude=np.zeros(3),
            angular_velocity=np.zeros(3),
            immersion_depth=0.25,
        )

        assert forces_fast.drag > forces_slow.drag


class TestWaveModel:
    """Tests for wave modeling."""

    def test_calm_water(self):
        """Test calm water has zero elevation."""
        waves = WaveModel(spectrum=None)

        assert waves.elevation(0, 0, 0) == 0.0
        np.testing.assert_array_equal(waves.velocity(0, 0, -1, 0), np.zeros(3))

    def test_wave_elevation(self):
        """Test wave elevation is bounded."""
        spectrum = WaveSpectrum(significant_height=1.0, peak_period=5.0)
        waves = WaveModel(spectrum, seed=42)

        # Sample many points
        elevations = [waves.elevation(x, 0, t) for x in range(100) for t in range(10)]

        # Most elevations should be within ±2*Hs
        assert max(elevations) < 4.0
        assert min(elevations) > -4.0

    def test_wave_orbital_velocity(self):
        """Test wave orbital velocities decay with depth."""
        spectrum = WaveSpectrum(significant_height=1.0, peak_period=5.0)
        waves = WaveModel(spectrum, seed=42)

        vel_surface = np.linalg.norm(waves.velocity(0, 0, 0, 0))
        vel_deep = np.linalg.norm(waves.velocity(0, 0, -10, 0))

        # Velocity should decay with depth
        assert vel_deep < vel_surface


class TestWaterProperties:
    """Tests for water properties."""

    def test_seawater_density(self):
        """Test seawater has higher density than freshwater."""
        sea = WaterProperties.seawater()
        fresh = WaterProperties.freshwater()

        assert sea.density > fresh.density

    def test_temperature_effect(self):
        """Test temperature affects density."""
        cold = WaterProperties.freshwater(temperature=5.0)
        warm = WaterProperties.freshwater(temperature=25.0)

        # Water is densest around 4°C
        assert cold.density > warm.density
