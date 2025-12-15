"""Multi-boat racing simulation."""

from hydrofoil.racing.multi_boat import MultiBoatSimulation, RaceConfig
from hydrofoil.racing.race_manager import RaceManager, RaceResult
from hydrofoil.racing.ai_competitor import AICompetitor, AIStrategy

__all__ = [
    "MultiBoatSimulation",
    "RaceConfig",
    "RaceManager",
    "RaceResult",
    "AICompetitor",
    "AIStrategy",
]
