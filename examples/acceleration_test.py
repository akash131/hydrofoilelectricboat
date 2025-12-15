#!/usr/bin/env python3
"""
Acceleration test example.

This script measures the acceleration performance of a hydrofoil boat,
testing how quickly it can reach foiling speed and its maximum speed.
"""

import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hydrofoil import HydrofoilBoat, Simulation, Config
from hydrofoil.simulation import SimulationConfig


def main():
    """Run acceleration test."""
    print("Hydrofoil Electric Boat - Acceleration Test")
    print("=" * 50)

    # Create boat
    config = Config.default()
    boat = HydrofoilBoat(config)

    # Simulation setup
    sim_config = SimulationConfig(
        duration=120.0,
        dt=0.01,
        record_interval=5,
    )
    sim = Simulation(boat, sim_config)

    # Run acceleration test
    print("Running full-throttle acceleration test...")
    results = sim.run_acceleration_test(target_speed=15.0, max_time=60.0)
    print("Done!")
    print()

    # Find key metrics
    time = results.time
    speed = results.speed
    height = results.height

    # Time to takeoff (first time height > 0.1m)
    foiling_idx = np.where(height > 0.1)[0]
    if len(foiling_idx) > 0:
        takeoff_time = time[foiling_idx[0]]
        takeoff_speed = speed[foiling_idx[0]]
        print(f"Takeoff Time: {takeoff_time:.1f} s")
        print(f"Takeoff Speed: {takeoff_speed:.1f} m/s ({takeoff_speed * 1.944:.1f} knots)")
    else:
        print("Did not achieve foiling")

    # Time to various speeds
    for target in [5, 10, 15]:
        idx = np.where(speed >= target)[0]
        if len(idx) > 0:
            t = time[idx[0]]
            print(f"Time to {target} m/s: {t:.1f} s")

    # Maximum speed achieved
    max_speed = np.max(speed)
    max_speed_time = time[np.argmax(speed)]
    print(f"\nMaximum Speed: {max_speed:.2f} m/s ({max_speed * 1.944:.1f} knots)")
    print(f"Achieved at: {max_speed_time:.1f} s")

    # Plot if available
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Speed plot
        ax = axes[0]
        ax.plot(time, speed, 'b-', linewidth=2)
        ax.axhline(y=config.flight_control.takeoff_speed, color='g', linestyle='--',
                   label='Takeoff speed')
        ax.set_ylabel('Speed [m/s]')
        ax.set_title('Acceleration Test Results')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Height plot
        ax = axes[1]
        ax.plot(time, height, 'g-', linewidth=2)
        ax.axhline(y=0, color='b', linestyle='-', alpha=0.5)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Height [m]')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    except ImportError:
        print("\nmatplotlib not available - skipping plots")


if __name__ == "__main__":
    main()
