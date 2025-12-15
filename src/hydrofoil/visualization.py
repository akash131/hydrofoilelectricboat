"""
Visualization tools for hydrofoil simulation.

This module provides plotting functions for simulation results
and real-time visualization.
"""

from typing import Optional, List
import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_simulation_results(
    results: "SimulationResults",
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional["Figure"]:
    """
    Plot comprehensive simulation results.

    Args:
        results: SimulationResults object
        save_path: Path to save figure
        show: Whether to display the plot

    Returns:
        matplotlib Figure or None if matplotlib not available
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available for plotting")
        return None

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("Hydrofoil Boat Simulation Results", fontsize=14)

    # Speed
    ax = axes[0, 0]
    ax.plot(results.time, results.speed, "b-", linewidth=1.5)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Speed [m/s]")
    ax.set_title("Forward Speed")
    ax.grid(True, alpha=0.3)

    # Add foiling indicator
    if len(results.is_foiling) > 0:
        foiling_mask = results.is_foiling.astype(bool)
        if np.any(foiling_mask):
            ax.fill_between(
                results.time,
                0,
                results.speed,
                where=foiling_mask,
                alpha=0.3,
                color="green",
                label="Foiling",
            )
            ax.legend(loc="lower right")

    # Height
    ax = axes[0, 1]
    ax.plot(results.time, results.height, "g-", linewidth=1.5)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Height [m]")
    ax.set_title("Ride Height Above Water")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="b", linestyle="--", alpha=0.5, label="Water surface")
    ax.legend(loc="upper right")

    # Attitude
    ax = axes[1, 0]
    if len(results.attitude) > 0:
        ax.plot(
            results.time,
            np.degrees(results.attitude[:, 0]),
            "r-",
            label="Roll",
            linewidth=1.5,
        )
        ax.plot(
            results.time,
            np.degrees(results.attitude[:, 1]),
            "g-",
            label="Pitch",
            linewidth=1.5,
        )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Angle [deg]")
    ax.set_title("Attitude")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Power and throttle
    ax = axes[1, 1]
    ax2 = ax.twinx()

    ln1 = ax.plot(
        results.time,
        results.power_consumption / 1000,
        "b-",
        label="Power [kW]",
        linewidth=1.5,
    )
    ln2 = ax2.plot(
        results.time,
        results.throttle * 100,
        "r--",
        label="Throttle [%]",
        linewidth=1.5,
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Power [kW]", color="b")
    ax2.set_ylabel("Throttle [%]", color="r")
    ax.set_title("Power and Throttle")
    ax.grid(True, alpha=0.3)

    lns = ln1 + ln2
    labs = [ln.get_label() for ln in lns]
    ax.legend(lns, labs, loc="upper right")

    # Battery SOC
    ax = axes[2, 0]
    ax.plot(results.time, results.battery_soc * 100, "orange", linewidth=1.5)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("State of Charge [%]")
    ax.set_title("Battery State of Charge")
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])

    # Foil lift
    ax = axes[2, 1]
    ax.plot(results.time, results.front_foil_lift, "b-", label="Front", linewidth=1.5)
    ax.plot(results.time, results.rear_foil_lift, "r-", label="Rear", linewidth=1.5)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Lift Force [N]")
    ax.set_title("Foil Lift Forces")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_trajectory(
    results: "SimulationResults",
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional["Figure"]:
    """
    Plot boat trajectory in plan view.

    Args:
        results: SimulationResults object
        save_path: Path to save figure
        show: Whether to display the plot

    Returns:
        matplotlib Figure or None
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available for plotting")
        return None

    fig, ax = plt.subplots(figsize=(10, 8))

    if len(results.position) > 0:
        x = results.position[:, 0]
        y = results.position[:, 1]

        # Color by speed
        scatter = ax.scatter(
            x, y, c=results.speed, cmap="viridis", s=2, label="Trajectory"
        )
        plt.colorbar(scatter, ax=ax, label="Speed [m/s]")

        # Start and end markers
        ax.plot(x[0], y[0], "go", markersize=10, label="Start")
        ax.plot(x[-1], y[-1], "ro", markersize=10, label="End")

    ax.set_xlabel("X Position [m]")
    ax.set_ylabel("Y Position [m]")
    ax.set_title("Boat Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_energy_analysis(
    results: "SimulationResults",
    save_path: Optional[str] = None,
    show: bool = True,
) -> Optional["Figure"]:
    """
    Plot energy consumption analysis.

    Args:
        results: SimulationResults object
        save_path: Path to save figure
        show: Whether to display the plot

    Returns:
        matplotlib Figure or None
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available for plotting")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Energy Analysis", fontsize=14)

    # Power vs Speed
    ax = axes[0, 0]
    ax.scatter(results.speed, results.power_consumption / 1000, alpha=0.5, s=5)
    ax.set_xlabel("Speed [m/s]")
    ax.set_ylabel("Power [kW]")
    ax.set_title("Power vs Speed")
    ax.grid(True, alpha=0.3)

    # Energy efficiency (Wh/km)
    ax = axes[0, 1]
    if len(results.time) > 1:
        # Calculate energy per distance
        dt = np.diff(results.time)
        distance = results.speed[:-1] * dt
        energy = results.power_consumption[:-1] * dt / 3600  # Wh

        # Cumulative
        cum_distance = np.cumsum(distance) / 1000  # km
        cum_energy = np.cumsum(energy)

        ax.plot(cum_distance, cum_energy, "b-", linewidth=1.5)
        ax.set_xlabel("Distance [km]")
        ax.set_ylabel("Energy Used [Wh]")
        ax.set_title("Energy vs Distance")
        ax.grid(True, alpha=0.3)

        # Add efficiency line
        if cum_distance[-1] > 0:
            efficiency = cum_energy[-1] / cum_distance[-1]
            ax.text(
                0.05,
                0.95,
                f"Avg: {efficiency:.1f} Wh/km",
                transform=ax.transAxes,
                verticalalignment="top",
            )

    # SOC vs Distance
    ax = axes[1, 0]
    if len(results.time) > 1:
        ax.plot(cum_distance, results.battery_soc[:-1] * 100, "orange", linewidth=1.5)
        ax.set_xlabel("Distance [km]")
        ax.set_ylabel("Battery SOC [%]")
        ax.set_title("Battery vs Distance")
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])

    # Range estimate
    ax = axes[1, 1]
    if len(results.time) > 1 and cum_distance[-1] > 0:
        # Project remaining range based on current efficiency
        efficiency = cum_energy[-1] / cum_distance[-1]  # Wh/km
        remaining_energy = results.battery_soc * results.battery_soc[0] * cum_energy[-1]

        projected_range = remaining_energy / efficiency if efficiency > 0 else 0

        ax.plot(results.time[:-1], projected_range[:-1], "g-", linewidth=1.5)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Projected Range [km]")
        ax.set_title("Remaining Range Estimate")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def create_animation(
    results: "SimulationResults",
    save_path: str,
    fps: int = 30,
    speedup: float = 1.0,
) -> None:
    """
    Create animation of the simulation.

    Args:
        results: SimulationResults object
        save_path: Path to save animation (mp4 or gif)
        fps: Frames per second
        speedup: Playback speed multiplier
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available for animation")
        return

    try:
        from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    except ImportError:
        print("Animation support not available")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Trajectory plot
    ax_traj = axes[0]
    ax_traj.set_xlabel("X [m]")
    ax_traj.set_ylabel("Y [m]")
    ax_traj.set_title("Trajectory")
    ax_traj.grid(True, alpha=0.3)

    if len(results.position) > 0:
        x_range = results.position[:, 0].max() - results.position[:, 0].min()
        y_range = results.position[:, 1].max() - results.position[:, 1].min()
        margin = max(x_range, y_range) * 0.1

        ax_traj.set_xlim(
            [results.position[:, 0].min() - margin, results.position[:, 0].max() + margin]
        )
        ax_traj.set_ylim(
            [results.position[:, 1].min() - margin, results.position[:, 1].max() + margin]
        )

    (traj_line,) = ax_traj.plot([], [], "b-", linewidth=1)
    (boat_marker,) = ax_traj.plot([], [], "ro", markersize=8)

    # Side view
    ax_side = axes[1]
    ax_side.set_xlabel("X [m]")
    ax_side.set_ylabel("Z [m]")
    ax_side.set_title("Side View")
    ax_side.grid(True, alpha=0.3)
    ax_side.axhline(y=0, color="b", linestyle="-", linewidth=2, label="Water")
    ax_side.set_ylim([-1, 2])

    (side_line,) = ax_side.plot([], [], "g-", linewidth=1)
    (side_marker,) = ax_side.plot([], [], "ro", markersize=8)

    time_text = fig.text(0.02, 0.98, "", transform=fig.transFigure, fontsize=10)

    def init():
        traj_line.set_data([], [])
        boat_marker.set_data([], [])
        side_line.set_data([], [])
        side_marker.set_data([], [])
        time_text.set_text("")
        return traj_line, boat_marker, side_line, side_marker, time_text

    def animate(i):
        if len(results.position) == 0:
            return traj_line, boat_marker, side_line, side_marker, time_text

        # Trajectory
        traj_line.set_data(results.position[: i + 1, 0], results.position[: i + 1, 1])
        boat_marker.set_data([results.position[i, 0]], [results.position[i, 1]])

        # Side view
        side_line.set_data(results.position[: i + 1, 0], results.height[: i + 1])
        side_marker.set_data([results.position[i, 0]], [results.height[i]])

        # Update time
        time_text.set_text(
            f"Time: {results.time[i]:.1f}s  Speed: {results.speed[i]:.1f} m/s"
        )

        return traj_line, boat_marker, side_line, side_marker, time_text

    # Calculate frame interval
    sim_dt = results.time[1] - results.time[0] if len(results.time) > 1 else 0.1
    interval = (sim_dt / speedup) * 1000  # ms

    frames = len(results.time)
    anim = FuncAnimation(fig, animate, init_func=init, frames=frames, interval=interval, blit=True)

    # Save
    if save_path.endswith(".gif"):
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps)

    anim.save(save_path, writer=writer)
    plt.close(fig)
    print(f"Animation saved to {save_path}")


# Import SimulationResults for type hints
if __name__ != "__main__":
    from hydrofoil.simulation import SimulationResults
