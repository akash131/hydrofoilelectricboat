"""Tests for simulation system."""

import numpy as np
import pytest

from hydrofoil.config import Config
from hydrofoil.boat import HydrofoilBoat
from hydrofoil.simulation import (
    Simulation,
    SimulationConfig,
    SimulationResults,
    create_throttle_profile,
)


class TestHydrofoilBoat:
    """Tests for HydrofoilBoat class."""

    @pytest.fixture
    def boat(self):
        """Create a test boat."""
        config = Config.default()
        return HydrofoilBoat(config)

    def test_initial_state(self, boat):
        """Test boat starts at origin."""
        state = boat.state

        np.testing.assert_array_equal(state.position, np.zeros(3))
        np.testing.assert_array_equal(state.velocity, np.zeros(3))
        assert state.speed == 0.0

    def test_throttle_setting(self, boat):
        """Test throttle can be set."""
        boat.set_throttle(0.5)

        assert boat._throttle == 0.5

    def test_throttle_clamping(self, boat):
        """Test throttle is clamped to [0, 1]."""
        boat.set_throttle(1.5)
        assert boat._throttle == 1.0

        boat.set_throttle(-0.5)
        assert boat._throttle == 0.0

    def test_step_advances_time(self, boat):
        """Test that step advances simulation time."""
        initial_time = boat._time

        boat.step(dt=0.01)

        assert boat._time == pytest.approx(initial_time + 0.01)

    def test_thrust_accelerates_boat(self, boat):
        """Test that thrust accelerates the boat."""
        boat.set_throttle(1.0)

        for _ in range(100):
            state = boat.step(dt=0.01)

        assert state.speed > 0

    def test_reset(self, boat):
        """Test boat reset."""
        boat.set_throttle(1.0)
        for _ in range(100):
            boat.step(dt=0.01)

        boat.reset()
        state = boat.state

        assert state.speed == 0.0
        np.testing.assert_array_equal(state.position, np.zeros(3))

    def test_foiling_at_speed(self, boat):
        """Test boat enters foiling mode at sufficient speed."""
        boat.set_throttle(1.0)
        boat.set_velocity(np.array([10.0, 0.0, 0.0]))

        for _ in range(200):
            state = boat.step(dt=0.01)

        # Should be in foiling mode
        assert boat.is_foiling or state.height > 0.1


class TestSimulation:
    """Tests for Simulation class."""

    @pytest.fixture
    def simulation(self):
        """Create a test simulation."""
        config = Config.default()
        boat = HydrofoilBoat(config)
        sim_config = SimulationConfig(duration=10.0, dt=0.01)
        return Simulation(boat, sim_config)

    def test_simulation_runs(self, simulation):
        """Test simulation runs to completion."""
        results = simulation.run(throttle=0.5)

        assert len(results.time) > 0
        assert results.time[-1] == pytest.approx(10.0, rel=0.1)

    def test_results_recording(self, simulation):
        """Test results are recorded."""
        results = simulation.run(throttle=0.5)

        assert len(results.speed) == len(results.time)
        assert len(results.position) == len(results.time)

    def test_throttle_profile(self):
        """Test throttle profile is applied."""
        config = Config.default()
        boat = HydrofoilBoat(config)
        sim_config = SimulationConfig(
            duration=5.0,
            dt=0.01,
            throttle_profile=create_throttle_profile(ramp_time=2.0, cruise_throttle=0.8),
        )
        sim = Simulation(boat, sim_config)

        results = sim.run()

        # Throttle should ramp up
        assert results.throttle[0] < results.throttle[-1]

    def test_summary_statistics(self, simulation):
        """Test summary statistics are calculated."""
        results = simulation.run(throttle=0.7)
        summary = results.summary()

        assert "max_speed" in summary
        assert "avg_speed" in summary
        assert "distance" in summary
        assert summary["max_speed"] >= 0
        assert summary["distance"] >= 0


class TestSimulationResults:
    """Tests for SimulationResults class."""

    def test_finalize(self):
        """Test results finalization."""
        results = SimulationResults()

        # Add some data
        from hydrofoil.boat import BoatState

        for i in range(10):
            state = BoatState(
                time=i * 0.1,
                position=np.array([i, 0, 0]),
                attitude=np.zeros(3),
                velocity=np.array([5, 0, 0]),
                angular_velocity=np.zeros(3),
                speed=5.0,
                heading=0.0,
                height=0.5,
            )
            results.record(state)

        results.finalize()

        assert len(results.time) == 10
        assert results.time[0] == 0.0
        assert results.time[-1] == pytest.approx(0.9)

    def test_to_dict(self):
        """Test conversion to dictionary."""
        results = SimulationResults()
        results._time_list = [0.0, 0.1, 0.2]
        results._speed_list = [0.0, 5.0, 10.0]
        results._position_list = [np.zeros(3)] * 3
        results._attitude_list = [np.zeros(3)] * 3
        results._velocity_list = [np.zeros(3)] * 3
        results._angular_velocity_list = [np.zeros(3)] * 3
        results._height_list = [0.0, 0.1, 0.2]
        results._throttle_list = [0.5] * 3
        results._battery_soc_list = [1.0] * 3
        results._power_list = [1000.0] * 3
        results._front_lift_list = [0.0] * 3
        results._rear_lift_list = [0.0] * 3
        results._is_foiling_list = [False] * 3
        results.finalize()

        data = results.to_dict()

        assert "time" in data
        assert "speed" in data
        assert len(data["time"]) == 3


class TestThrottleProfile:
    """Tests for throttle profile creation."""

    def test_ramp_up(self):
        """Test throttle ramps up."""
        profile = create_throttle_profile(ramp_time=10.0, cruise_throttle=0.8)

        assert profile(0) == pytest.approx(0.0)
        assert profile(5) == pytest.approx(0.4)
        assert profile(10) == pytest.approx(0.8)
        assert profile(20) == pytest.approx(0.8)

    def test_with_stop(self):
        """Test throttle with stop time."""
        profile = create_throttle_profile(
            ramp_time=5.0, cruise_throttle=1.0, stop_time=20.0
        )

        assert profile(10) == pytest.approx(1.0)
        assert profile(25) == pytest.approx(0.0)
