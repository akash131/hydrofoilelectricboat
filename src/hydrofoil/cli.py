"""
Command-line interface for hydrofoil simulation.

This module provides the CLI entry point for running simulations
from the command line.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from hydrofoil.config import Config
from hydrofoil.boat import HydrofoilBoat
from hydrofoil.simulation import (
    Simulation,
    SimulationConfig,
    create_throttle_profile,
)


def main(argv: Optional[list] = None) -> int:
    """
    Main CLI entry point.

    Args:
        argv: Command line arguments (defaults to sys.argv)

    Returns:
        Exit code
    """
    parser = argparse.ArgumentParser(
        description="Hydrofoil Electric Boat Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  hydrofoil-sim run --config config/default_boat.yaml --duration 60
  hydrofoil-sim run --config config/default_boat.yaml --plot
  hydrofoil-sim info --config config/default_boat.yaml
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run simulation command
    run_parser = subparsers.add_parser("run", help="Run a simulation")
    run_parser.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to boat configuration YAML file",
    )
    run_parser.add_argument(
        "--duration",
        "-d",
        type=float,
        default=60.0,
        help="Simulation duration in seconds (default: 60)",
    )
    run_parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="Time step in seconds (default: 0.01)",
    )
    run_parser.add_argument(
        "--throttle",
        "-t",
        type=float,
        default=0.7,
        help="Throttle setting 0-1 (default: 0.7)",
    )
    run_parser.add_argument(
        "--ramp-time",
        type=float,
        default=10.0,
        help="Throttle ramp-up time in seconds (default: 10)",
    )
    run_parser.add_argument(
        "--plot",
        "-p",
        action="store_true",
        help="Plot results after simulation",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Output file path for results (JSON)",
    )
    run_parser.add_argument(
        "--save-plot",
        type=str,
        help="Save plot to file instead of displaying",
    )
    run_parser.add_argument(
        "--waves",
        type=float,
        nargs=2,
        metavar=("HEIGHT", "PERIOD"),
        help="Wave conditions: significant height [m] and peak period [s]",
    )

    # Info command
    info_parser = subparsers.add_parser("info", help="Show configuration info")
    info_parser.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to boat configuration YAML file",
    )

    # Generate config command
    gen_parser = subparsers.add_parser("generate-config", help="Generate example configuration")
    gen_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="boat_config.yaml",
        help="Output file path (default: boat_config.yaml)",
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "run":
        return run_simulation(args)
    elif args.command == "info":
        return show_info(args)
    elif args.command == "generate-config":
        return generate_config(args)

    return 0


def run_simulation(args) -> int:
    """Run a simulation."""
    print("Hydrofoil Electric Boat Simulator")
    print("=" * 40)

    # Load configuration
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config = Config.from_yaml(args.config)
    else:
        print("Using default configuration")
        config = Config.default()

    print(f"Boat: {config.name}")
    print(f"Mass: {config.mass} kg")

    # Create boat
    boat = HydrofoilBoat(config)

    # Set waves if specified
    if args.waves:
        height, period = args.waves
        print(f"Wave conditions: Hs={height}m, Tp={period}s")
        boat.set_waves(height, period)

    # Create simulation config
    sim_config = SimulationConfig(
        duration=args.duration,
        dt=args.dt,
        throttle_profile=create_throttle_profile(
            ramp_time=args.ramp_time,
            cruise_throttle=args.throttle,
        ),
    )

    print(f"Duration: {args.duration}s, dt: {args.dt}s")
    print(f"Throttle: {args.throttle * 100:.0f}%")
    print()

    # Run simulation
    sim = Simulation(boat, sim_config)

    print("Running simulation...")

    def progress_callback(progress: float):
        bar_length = 30
        filled = int(bar_length * progress)
        bar = "=" * filled + "-" * (bar_length - filled)
        print(f"\r[{bar}] {progress * 100:.0f}%", end="", flush=True)

    results = sim.run(progress_callback=progress_callback)
    print()  # New line after progress bar

    # Print summary
    summary = results.summary()
    print()
    print("Results Summary:")
    print("-" * 30)
    print(f"  Max Speed: {summary['max_speed']:.2f} m/s ({summary['max_speed'] * 1.944:.1f} knots)")
    print(f"  Avg Speed: {summary['avg_speed']:.2f} m/s")
    print(f"  Max Height: {summary['max_height']:.3f} m")
    print(f"  Distance: {summary['distance'] / 1000:.2f} km")
    print(f"  Energy Used: {summary['energy_used']:.1f} Wh")
    print(f"  Foiling Time: {summary['foiling_time']:.1f} s")

    if summary["distance"] > 0:
        efficiency = summary["energy_used"] / (summary["distance"] / 1000)
        print(f"  Efficiency: {efficiency:.1f} Wh/km")

    # Save results
    if args.output:
        import json

        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(results.to_dict(), f, indent=2)
        print(f"\nResults saved to: {output_path}")

    # Plot
    if args.plot or args.save_plot:
        try:
            from hydrofoil.visualization import plot_simulation_results

            plot_simulation_results(
                results,
                save_path=args.save_plot,
                show=args.plot and not args.save_plot,
            )
            if args.save_plot:
                print(f"Plot saved to: {args.save_plot}")
        except ImportError:
            print("Warning: matplotlib not available for plotting")

    return 0


def show_info(args) -> int:
    """Show configuration information."""
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        config = Config.default()

    print("Hydrofoil Boat Configuration")
    print("=" * 40)
    print(f"Name: {config.name}")
    print()

    print("Mass Properties:")
    print(f"  Total Mass: {config.mass} kg")
    print(f"  CG Position: {config.cg_position}")
    print(f"  Inertia: {config.inertia}")
    print()

    print("Hull:")
    print(f"  Length: {config.hull.length} m")
    print(f"  Beam: {config.hull.beam} m")
    print(f"  Draft: {config.hull.draft} m")
    print(f"  Displacement: {config.hull.displacement} m³")
    print()

    if config.front_foil:
        print("Front Foil:")
        print(f"  Span: {config.front_foil.geometry.span} m")
        print(f"  Chord: {config.front_foil.geometry.chord} m")
        print(f"  Position: {config.front_foil.position}")
        print()

    if config.rear_foil:
        print("Rear Foil:")
        print(f"  Span: {config.rear_foil.geometry.span} m")
        print(f"  Chord: {config.rear_foil.geometry.chord} m")
        print(f"  Position: {config.rear_foil.position}")
        print()

    if config.battery:
        print("Battery:")
        print(f"  Capacity: {config.battery.capacity_ah} Ah")
        print(f"  Voltage: {config.battery.nominal_voltage} V")
        energy = config.battery.capacity_ah * config.battery.nominal_voltage
        print(f"  Energy: {energy} Wh ({energy / 1000:.1f} kWh)")
        print()

    if config.motor:
        print("Motor:")
        print(f"  Max Power: {config.motor.max_power / 1000} kW")
        print(f"  Max Torque: {config.motor.max_torque} N·m")
        print(f"  Max RPM: {config.motor.max_rpm}")
        print()

    if config.propeller:
        print("Propeller:")
        print(f"  Diameter: {config.propeller.diameter * 1000} mm")
        print(f"  Pitch: {config.propeller.pitch * 1000} mm")
        print(f"  Blades: {config.propeller.num_blades}")
        print()

    return 0


def generate_config(args) -> int:
    """Generate example configuration file."""
    config = Config.default()
    config.to_yaml(args.output)
    print(f"Configuration file generated: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
