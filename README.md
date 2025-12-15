# Hydrofoil Electric Boat Simulator

A comprehensive simulation and control system for hydrofoil electric boats. This project models the physics of hydrofoil flight, electric propulsion systems, and implements control algorithms for stable foiling operation.

## Features

- **Hydrofoil Physics**: Accurate lift, drag, and cavitation modeling for hydrofoils
- **Electric Propulsion**: Battery, motor controller, and propeller modeling
- **Flight Control**: PID-based altitude and attitude control for stable foiling
- **Hull Dynamics**: Complete 6-DOF boat dynamics with wave interaction
- **Visualization**: Real-time plotting of simulation results

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd hydrofoilelectricboat

# Install in development mode
pip install -e ".[dev]"
```

## Quick Start

```python
from hydrofoil import HydrofoilBoat, Simulation, Config

# Load configuration
config = Config.from_yaml("config/default_boat.yaml")

# Create boat instance
boat = HydrofoilBoat(config)

# Run simulation
sim = Simulation(boat, duration=60.0, dt=0.01)
results = sim.run()

# Plot results
results.plot()
```

## Command Line Interface

```bash
# Run a simulation with default configuration
hydrofoil-sim run --config config/default_boat.yaml --duration 60

# Run with visualization
hydrofoil-sim run --config config/default_boat.yaml --plot
```

## Project Structure

```
hydrofoilelectricboat/
├── src/hydrofoil/
│   ├── physics/           # Physics models
│   │   ├── hydrofoil.py   # Foil lift/drag calculations
│   │   ├── hull.py        # Hull hydrodynamics
│   │   └── water.py       # Water properties and waves
│   ├── propulsion/        # Electric propulsion system
│   │   ├── battery.py     # Battery model
│   │   ├── motor.py       # Electric motor model
│   │   └── propeller.py   # Propeller characteristics
│   ├── control/           # Control systems
│   │   ├── pid.py         # PID controller
│   │   └── flight.py      # Flight control system
│   ├── boat.py            # Main boat class
│   ├── simulation.py      # Simulation runner
│   └── visualization.py   # Plotting utilities
├── config/                # Configuration files
├── tests/                 # Unit tests
└── examples/              # Example scripts
```

## Configuration

Boats are configured via YAML files. See `config/default_boat.yaml` for a complete example.

Key parameters include:
- Hull dimensions and mass properties
- Foil geometry and positions
- Battery capacity and motor specifications
- Control system gains

## Physics Model

### Hydrofoil Lift and Drag

The hydrofoil lift coefficient is calculated using thin airfoil theory with corrections:

```
C_L = 2π * sin(α) * η_AR * η_surface
```

Where:
- α = angle of attack
- η_AR = aspect ratio correction
- η_surface = free surface correction factor

### Electric Propulsion

The propulsion system models:
- Battery state of charge and voltage sag
- Motor efficiency map
- Propeller thrust and torque curves

## License

MIT License - see LICENSE file for details.
