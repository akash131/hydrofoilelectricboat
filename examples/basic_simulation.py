#!/usr/bin/env python3
"""
Basic simulation example.

This script demonstrates how to set up and run a basic hydrofoil
boat simulation.
"""

import numpy as np
from pathlib import Path

# Add src to path for development
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hydrofoil import HydrofoilBoat, Simulation, Config
from hydrofoil.simulation import SimulationConfig, create_throttle_profile


def main():
    """Run basic simulation example."""
    print("Hydrofoil Electric Boat - Basic Simulation")
    print("=" * 50)

    # Create default boat configuration
    config = Config.default()
    print(f"Boat: {config.name}")
    print(f"Mass: {config.mass} kg")
    print(f"Battery: {config.battery.capacity_ah} Ah @ {config.battery.nominal_voltage} V")
    print()

    # Create boat
    boat = HydrofoilBoat(config)

    # Set up simulation
    sim_config = SimulationConfig(
        duration=60.0,  # 60 second simulation
        dt=0.01,  # 10 ms time step
        record_interval=10,  # Record every 10 steps
        throttle_profile=create_throttle_profile(
            ramp_time=10.0,  # 10 second ramp up
            cruise_throttle=0.7,  # 70% throttle
        ),
    )

    sim = Simulation(boat, sim_config)

    # Run simulation
    print("Running simulation...")
    results = sim.run()
    print("Done!")
    print()

    # Print results summary
    summary = results.summary()
    print("Results Summary:")
    print("-" * 30)
    print(f"  Duration: {summary['duration']:.1f} s")
    print(f"  Max Speed: {summary['max_speed']:.2f} m/s ({summary['max_speed'] * 1.944:.1f} knots)")
    print(f"  Avg Speed: {summary['avg_speed']:.2f} m/s")
    print(f"  Max Height: {summary['max_height']:.3f} m")
    print(f"  Distance: {summary['distance']:.0f} m ({summary['distance'] / 1000:.2f} km)")
    print(f"  Energy Used: {summary['energy_used']:.1f} Wh")
    print(f"  Foiling Time: {summary['foiling_time']:.1f} s")

    if summary['distance'] > 0:
        efficiency = summary['energy_used'] / (summary['distance'] / 1000)
        print(f"  Efficiency: {efficiency:.1f} Wh/km")

    # Final battery state
    final_soc = results.battery_soc[-1] * 100
    print(f"  Final Battery: {final_soc:.1f}%")

    # Plot results if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        print("\nGenerating plots...")
        results.plot(show=True)
    except ImportError:
        print("\nmatplotlib not available - skipping plots")


if __name__ == "__main__":
    main()
