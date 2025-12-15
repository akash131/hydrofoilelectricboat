#!/usr/bin/env python3
"""
Range test example.

This script tests the range of a hydrofoil boat at various cruise speeds,
demonstrating the tradeoff between speed and range.
"""

import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hydrofoil import HydrofoilBoat, Config
from hydrofoil.simulation import Simulation, SimulationConfig


def test_range_at_speed(cruise_speed: float, max_time: float = 3600.0) -> dict:
    """
    Test range at a specific cruise speed.

    Args:
        cruise_speed: Target cruise speed [m/s]
        max_time: Maximum test duration [s]

    Returns:
        Dictionary with test results
    """
    config = Config.default()
    boat = HydrofoilBoat(config)

    sim_config = SimulationConfig(
        duration=max_time,
        dt=0.01,
        record_interval=100,  # Less frequent recording for long test
    )
    sim = Simulation(boat, sim_config)

    # Simple speed controller
    dt = sim_config.dt
    throttle = 0.5
    kp = 0.1

    boat.set_throttle(throttle)
    boat.set_velocity(np.array([cruise_speed, 0, 0]))  # Start at speed

    time = 0.0
    distance = 0.0
    energy_used = 0.0

    results_time = []
    results_speed = []
    results_soc = []
    results_distance = []

    while time < max_time:
        state = boat.step(dt)

        # Simple speed control
        speed_error = cruise_speed - state.speed
        throttle = np.clip(throttle + kp * speed_error * dt, 0.0, 1.0)
        boat.set_throttle(throttle)

        # Accumulate distance
        distance += state.speed * dt

        # Track energy
        if state.propulsion:
            energy_used += state.propulsion.power_consumption * dt / 3600  # Wh

        time += dt

        # Record periodically
        if int(time / dt) % sim_config.record_interval == 0:
            results_time.append(time)
            results_speed.append(state.speed)
            results_soc.append(state.propulsion.battery.soc if state.propulsion else 1.0)
            results_distance.append(distance)

        # Check battery
        if boat.propulsion and boat.propulsion.battery.is_depleted:
            break

    # Calculate efficiency
    efficiency = energy_used / (distance / 1000) if distance > 0 else float('inf')

    return {
        'cruise_speed': cruise_speed,
        'duration': time,
        'distance': distance,
        'energy_used': energy_used,
        'efficiency': efficiency,
        'time': np.array(results_time),
        'speed': np.array(results_speed),
        'soc': np.array(results_soc),
        'cumulative_distance': np.array(results_distance),
    }


def main():
    """Run range tests at multiple speeds."""
    print("Hydrofoil Electric Boat - Range Test")
    print("=" * 50)

    # Test speeds (m/s)
    test_speeds = [6, 8, 10, 12, 14]

    results = []

    for speed in test_speeds:
        print(f"\nTesting at {speed} m/s ({speed * 1.944:.1f} knots)...")
        result = test_range_at_speed(speed, max_time=7200)  # 2 hour max
        results.append(result)

        print(f"  Duration: {result['duration'] / 60:.1f} min")
        print(f"  Distance: {result['distance'] / 1000:.1f} km")
        print(f"  Energy: {result['energy_used']:.0f} Wh")
        print(f"  Efficiency: {result['efficiency']:.1f} Wh/km")

    # Summary table
    print("\n" + "=" * 60)
    print("RANGE TEST SUMMARY")
    print("=" * 60)
    print(f"{'Speed':>10} {'Duration':>12} {'Range':>10} {'Efficiency':>12}")
    print(f"{'[m/s]':>10} {'[min]':>12} {'[km]':>10} {'[Wh/km]':>12}")
    print("-" * 60)

    for r in results:
        print(f"{r['cruise_speed']:>10.0f} {r['duration']/60:>12.1f} "
              f"{r['distance']/1000:>10.1f} {r['efficiency']:>12.1f}")

    # Find optimal speed for range
    distances = [r['distance'] for r in results]
    best_idx = np.argmax(distances)
    print("-" * 60)
    print(f"Maximum range at {results[best_idx]['cruise_speed']} m/s: "
          f"{results[best_idx]['distance']/1000:.1f} km")

    # Plot if available
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Range Test Results', fontsize=14)

        # Range vs speed
        ax = axes[0, 0]
        speeds = [r['cruise_speed'] for r in results]
        ranges = [r['distance'] / 1000 for r in results]
        ax.bar(speeds, ranges, width=1.5, color='steelblue')
        ax.set_xlabel('Cruise Speed [m/s]')
        ax.set_ylabel('Range [km]')
        ax.set_title('Range vs Speed')
        ax.grid(True, alpha=0.3, axis='y')

        # Efficiency vs speed
        ax = axes[0, 1]
        efficiencies = [r['efficiency'] for r in results]
        ax.bar(speeds, efficiencies, width=1.5, color='coral')
        ax.set_xlabel('Cruise Speed [m/s]')
        ax.set_ylabel('Efficiency [Wh/km]')
        ax.set_title('Energy Efficiency vs Speed')
        ax.grid(True, alpha=0.3, axis='y')

        # SOC vs distance for each speed
        ax = axes[1, 0]
        for r in results:
            ax.plot(r['cumulative_distance'] / 1000, r['soc'] * 100,
                    label=f"{r['cruise_speed']} m/s")
        ax.set_xlabel('Distance [km]')
        ax.set_ylabel('Battery SOC [%]')
        ax.set_title('Battery Discharge')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Duration vs speed
        ax = axes[1, 1]
        durations = [r['duration'] / 60 for r in results]
        ax.bar(speeds, durations, width=1.5, color='green')
        ax.set_xlabel('Cruise Speed [m/s]')
        ax.set_ylabel('Duration [min]')
        ax.set_title('Endurance vs Speed')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.show()

    except ImportError:
        print("\nmatplotlib not available - skipping plots")


if __name__ == "__main__":
    main()
