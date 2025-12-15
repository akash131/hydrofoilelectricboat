"""Energy management and optimization systems."""

from hydrofoil.energy.management import (
    EnergyManager,
    EnergyManagerConfig,
    EnergyState,
    PowerMode,
)
from hydrofoil.energy.regeneration import RegenerativeBraking, RegenConfig
from hydrofoil.energy.optimization import (
    EnergyOptimizer,
    SpeedProfile,
    RangeEstimator,
)

__all__ = [
    "EnergyManager",
    "EnergyManagerConfig",
    "EnergyState",
    "PowerMode",
    "RegenerativeBraking",
    "RegenConfig",
    "EnergyOptimizer",
    "SpeedProfile",
    "RangeEstimator",
]
