"""
REST API server for hydrofoil simulation.

This module provides a Flask-based REST API for controlling
and monitoring hydrofoil simulations.
"""

from typing import Optional, Dict, Any
from pathlib import Path
import json
import threading
import time

# Optional Flask import
try:
    from flask import Flask, jsonify, request, send_from_directory
    from flask_cors import CORS
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
    Flask = None

from hydrofoil.config import Config
from hydrofoil.boat import HydrofoilBoat, BoatState
from hydrofoil.simulation import Simulation, SimulationConfig, SimulationResults
from hydrofoil.telemetry.logging import DataLogger, LogConfig


class SimulationManager:
    """Manages simulation instances for the API."""

    def __init__(self):
        self.simulations: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_simulation(
        self,
        sim_id: str,
        config: Config,
        sim_config: SimulationConfig,
    ) -> None:
        """Create a new simulation."""
        with self._lock:
            boat = HydrofoilBoat(config)
            sim = Simulation(boat, sim_config)
            logger = DataLogger(LogConfig(session_name=sim_id))

            self.simulations[sim_id] = {
                "boat": boat,
                "simulation": sim,
                "logger": logger,
                "running": False,
                "thread": None,
                "results": None,
            }

    def get_simulation(self, sim_id: str) -> Optional[Dict[str, Any]]:
        """Get simulation by ID."""
        return self.simulations.get(sim_id)

    def list_simulations(self) -> list:
        """List all simulations."""
        return list(self.simulations.keys())

    def start_simulation(self, sim_id: str, throttle: float = 0.7) -> bool:
        """Start a simulation in background."""
        sim_data = self.get_simulation(sim_id)
        if not sim_data or sim_data["running"]:
            return False

        def run_sim():
            sim_data["running"] = True
            try:
                results = sim_data["simulation"].run(throttle=throttle)
                sim_data["results"] = results
            finally:
                sim_data["running"] = False

        thread = threading.Thread(target=run_sim, daemon=True)
        sim_data["thread"] = thread
        thread.start()
        return True

    def stop_simulation(self, sim_id: str) -> bool:
        """Stop a simulation."""
        sim_data = self.get_simulation(sim_id)
        if not sim_data:
            return False
        sim_data["running"] = False
        return True

    def delete_simulation(self, sim_id: str) -> bool:
        """Delete a simulation."""
        with self._lock:
            if sim_id in self.simulations:
                self.stop_simulation(sim_id)
                del self.simulations[sim_id]
                return True
        return False


def create_app(
    static_folder: Optional[str] = None,
) -> "Flask":
    """
    Create Flask application.

    Args:
        static_folder: Path to static files for web dashboard

    Returns:
        Flask application
    """
    if not HAS_FLASK:
        raise ImportError("Flask is required for API server. Install with: pip install flask flask-cors")

    app = Flask(__name__, static_folder=static_folder)
    CORS(app)

    # Simulation manager
    manager = SimulationManager()

    # API Routes

    @app.route("/api/health")
    def health():
        """Health check endpoint."""
        return jsonify({"status": "ok", "version": "0.1.0"})

    @app.route("/api/simulations", methods=["GET"])
    def list_simulations():
        """List all simulations."""
        return jsonify({"simulations": manager.list_simulations()})

    @app.route("/api/simulations", methods=["POST"])
    def create_simulation():
        """Create a new simulation."""
        data = request.get_json()

        sim_id = data.get("id", f"sim_{int(time.time())}")
        config_data = data.get("config")

        if config_data:
            config = Config.from_dict(config_data)
        else:
            config = Config.default()

        sim_config = SimulationConfig(
            duration=data.get("duration", 60.0),
            dt=data.get("dt", 0.01),
        )

        manager.create_simulation(sim_id, config, sim_config)

        return jsonify({"id": sim_id, "status": "created"})

    @app.route("/api/simulations/<sim_id>", methods=["GET"])
    def get_simulation(sim_id):
        """Get simulation status."""
        sim_data = manager.get_simulation(sim_id)
        if not sim_data:
            return jsonify({"error": "Simulation not found"}), 404

        state = sim_data["boat"].state

        response = {
            "id": sim_id,
            "running": sim_data["running"],
            "state": {
                "time": state.time,
                "position": state.position.tolist(),
                "velocity": state.velocity.tolist(),
                "attitude": state.attitude.tolist(),
                "speed": state.speed,
                "height": state.height,
            },
        }

        if sim_data["results"]:
            summary = sim_data["results"].summary()
            response["results"] = summary

        return jsonify(response)

    @app.route("/api/simulations/<sim_id>/start", methods=["POST"])
    def start_simulation(sim_id):
        """Start a simulation."""
        data = request.get_json() or {}
        throttle = data.get("throttle", 0.7)

        if manager.start_simulation(sim_id, throttle):
            return jsonify({"status": "started"})
        return jsonify({"error": "Could not start simulation"}), 400

    @app.route("/api/simulations/<sim_id>/stop", methods=["POST"])
    def stop_simulation(sim_id):
        """Stop a simulation."""
        if manager.stop_simulation(sim_id):
            return jsonify({"status": "stopped"})
        return jsonify({"error": "Simulation not found"}), 404

    @app.route("/api/simulations/<sim_id>/control", methods=["POST"])
    def control_simulation(sim_id):
        """Send control inputs to simulation."""
        sim_data = manager.get_simulation(sim_id)
        if not sim_data:
            return jsonify({"error": "Simulation not found"}), 404

        data = request.get_json()
        boat = sim_data["boat"]

        if "throttle" in data:
            boat.set_throttle(data["throttle"])
        if "steering" in data:
            boat.set_steering(data["steering"])

        return jsonify({"status": "ok"})

    @app.route("/api/simulations/<sim_id>/step", methods=["POST"])
    def step_simulation(sim_id):
        """Step simulation manually."""
        sim_data = manager.get_simulation(sim_id)
        if not sim_data:
            return jsonify({"error": "Simulation not found"}), 404

        data = request.get_json() or {}
        dt = data.get("dt", 0.01)

        state = sim_data["boat"].step(dt)

        return jsonify({
            "time": state.time,
            "position": state.position.tolist(),
            "velocity": state.velocity.tolist(),
            "attitude": state.attitude.tolist(),
            "speed": state.speed,
            "height": state.height,
            "is_foiling": state.flight_control.is_foiling if state.flight_control else False,
        })

    @app.route("/api/simulations/<sim_id>", methods=["DELETE"])
    def delete_simulation(sim_id):
        """Delete a simulation."""
        if manager.delete_simulation(sim_id):
            return jsonify({"status": "deleted"})
        return jsonify({"error": "Simulation not found"}), 404

    @app.route("/api/simulations/<sim_id>/results", methods=["GET"])
    def get_results(sim_id):
        """Get simulation results."""
        sim_data = manager.get_simulation(sim_id)
        if not sim_data or not sim_data["results"]:
            return jsonify({"error": "No results available"}), 404

        return jsonify(sim_data["results"].to_dict())

    @app.route("/api/configs/default", methods=["GET"])
    def get_default_config():
        """Get default boat configuration."""
        config = Config.default()
        return jsonify(config.to_dict())

    # Serve web dashboard
    @app.route("/")
    def index():
        if static_folder:
            return send_from_directory(static_folder, "index.html")
        return jsonify({"message": "Hydrofoil API Server", "docs": "/api/health"})

    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 5000,
    debug: bool = False,
    static_folder: Optional[str] = None,
) -> None:
    """
    Run the API server.

    Args:
        host: Server host
        port: Server port
        debug: Enable debug mode
        static_folder: Path to static files
    """
    app = create_app(static_folder)
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run_server(debug=True)
