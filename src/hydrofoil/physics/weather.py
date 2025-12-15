"""
Wind and weather effects model.

This module provides atmospheric and weather modeling for
realistic hydrofoil simulation including wind, gusts, and
environmental conditions.
"""

from dataclasses import dataclass, field
from typing import Optional, Callable, Tuple
import numpy as np


@dataclass
class WindConditions:
    """Wind conditions specification."""

    speed: float  # Mean wind speed [m/s]
    direction: float  # Wind direction (from) [rad] - 0 = North
    gust_factor: float = 1.3  # Gust speed / mean speed
    gust_frequency: float = 0.1  # Gust frequency [Hz]
    turbulence_intensity: float = 0.1  # σ_u / U_mean


@dataclass
class AtmosphericConditions:
    """Atmospheric conditions."""

    temperature: float = 20.0  # Air temperature [°C]
    pressure: float = 101325.0  # Atmospheric pressure [Pa]
    humidity: float = 0.5  # Relative humidity [0-1]

    @property
    def air_density(self) -> float:
        """Calculate air density [kg/m³]."""
        # Ideal gas law with humidity correction
        R_d = 287.05  # Dry air gas constant
        R_v = 461.5  # Water vapor gas constant

        T_kelvin = self.temperature + 273.15

        # Saturation vapor pressure (Tetens formula)
        e_s = 610.78 * np.exp(17.27 * self.temperature / (self.temperature + 237.3))
        e = self.humidity * e_s

        # Virtual temperature
        T_v = T_kelvin / (1 - (e / self.pressure) * (1 - R_d / R_v))

        return self.pressure / (R_d * T_v)


class WindModel:
    """
    Wind model with turbulence and gusts.

    Provides realistic wind velocity fields for aerodynamic
    force calculations.
    """

    def __init__(
        self,
        conditions: WindConditions,
        seed: Optional[int] = None,
    ):
        """
        Initialize wind model.

        Args:
            conditions: Wind conditions specification
            seed: Random seed for reproducibility
        """
        self.conditions = conditions
        self.rng = np.random.default_rng(seed)

        # Pre-generate turbulence spectrum
        self._init_turbulence()

    def _init_turbulence(self, num_components: int = 50) -> None:
        """Initialize turbulence model using von Karman spectrum."""
        # Frequency range
        f_min = 0.01
        f_max = 2.0
        self._frequencies = np.linspace(f_min, f_max, num_components)

        # Von Karman spectrum parameters
        L_u = 100.0  # Turbulence length scale [m]
        sigma_u = self.conditions.turbulence_intensity * self.conditions.speed

        # Spectral density
        f = self._frequencies
        S_u = (4 * sigma_u**2 * L_u / self.conditions.speed) / \
              (1 + 70.8 * (f * L_u / self.conditions.speed)**2)**(5/6)

        # Amplitudes
        df = f[1] - f[0]
        self._amplitudes = np.sqrt(2 * S_u * df)

        # Random phases
        self._phases = self.rng.uniform(0, 2 * np.pi, num_components)

    def get_wind_velocity(
        self,
        position: np.ndarray,
        time: float,
        height: float = 10.0,
    ) -> np.ndarray:
        """
        Get wind velocity at a point.

        Args:
            position: Position [x, y, z] [m]
            time: Current time [s]
            height: Height above water surface [m]

        Returns:
            Wind velocity [Vx, Vy, Vz] [m/s] in inertial frame
        """
        # Mean wind (with height profile)
        mean_speed = self._wind_profile(height)

        # Direction components
        wind_dir = self.conditions.direction
        mean_vx = -mean_speed * np.sin(wind_dir)
        mean_vy = -mean_speed * np.cos(wind_dir)

        # Turbulent fluctuations
        turb_u = self._turbulence_component(time, 0)
        turb_v = self._turbulence_component(time, 1)

        # Gust component
        gust = self._gust_component(time)

        # Total velocity
        vx = mean_vx + turb_u * np.cos(wind_dir) + gust * np.sin(wind_dir)
        vy = mean_vy + turb_v * np.sin(wind_dir) + gust * np.cos(wind_dir)
        vz = 0.0  # Assume horizontal wind

        return np.array([vx, vy, vz])

    def _wind_profile(self, height: float) -> float:
        """
        Calculate wind speed at height using log-law profile.

        Args:
            height: Height above surface [m]

        Returns:
            Wind speed [m/s]
        """
        z_0 = 0.001  # Roughness length for water [m]
        z_ref = 10.0  # Reference height [m]

        if height < 0.1:
            height = 0.1

        # Logarithmic wind profile
        speed = self.conditions.speed * np.log(height / z_0) / np.log(z_ref / z_0)

        return max(speed, 0.0)

    def _turbulence_component(self, time: float, component: int) -> float:
        """Calculate turbulent velocity fluctuation."""
        phase_offset = component * np.pi / 2
        fluctuation = np.sum(
            self._amplitudes * np.cos(
                2 * np.pi * self._frequencies * time + self._phases + phase_offset
            )
        )
        return fluctuation

    def _gust_component(self, time: float) -> float:
        """Calculate gust velocity component."""
        gust_period = 1.0 / self.conditions.gust_frequency
        gust_amplitude = self.conditions.speed * (self.conditions.gust_factor - 1)

        # Sinusoidal gust with random phase variations
        gust = gust_amplitude * np.sin(2 * np.pi * time / gust_period)

        # Add some randomness
        gust *= (0.5 + 0.5 * np.sin(0.3 * time))

        return max(gust, 0)

    def get_apparent_wind(
        self,
        boat_velocity: np.ndarray,
        position: np.ndarray,
        time: float,
        height: float = 2.0,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Calculate apparent wind relative to moving boat.

        Args:
            boat_velocity: Boat velocity in inertial frame [m/s]
            position: Boat position [m]
            time: Current time [s]
            height: Measurement height [m]

        Returns:
            Tuple of (apparent wind vector, apparent wind speed, apparent wind angle)
        """
        true_wind = self.get_wind_velocity(position, time, height)
        apparent_wind = true_wind - boat_velocity

        speed = np.linalg.norm(apparent_wind[:2])
        angle = np.arctan2(apparent_wind[1], apparent_wind[0])

        return apparent_wind, speed, angle


class WeatherSystem:
    """
    Complete weather system combining wind, waves, and atmosphere.
    """

    def __init__(
        self,
        wind: Optional[WindModel] = None,
        atmosphere: Optional[AtmosphericConditions] = None,
    ):
        """
        Initialize weather system.

        Args:
            wind: Wind model
            atmosphere: Atmospheric conditions
        """
        self.wind = wind
        self.atmosphere = atmosphere or AtmosphericConditions()

    @classmethod
    def calm(cls) -> "WeatherSystem":
        """Create calm weather conditions."""
        return cls(
            wind=WindModel(WindConditions(speed=0.0, direction=0.0)),
            atmosphere=AtmosphericConditions(temperature=20.0),
        )

    @classmethod
    def light_breeze(cls, direction: float = 0.0) -> "WeatherSystem":
        """Create light breeze conditions (Beaufort 2)."""
        return cls(
            wind=WindModel(WindConditions(
                speed=3.0,
                direction=direction,
                gust_factor=1.2,
                turbulence_intensity=0.08,
            )),
            atmosphere=AtmosphericConditions(temperature=22.0),
        )

    @classmethod
    def moderate_wind(cls, direction: float = 0.0) -> "WeatherSystem":
        """Create moderate wind conditions (Beaufort 4)."""
        return cls(
            wind=WindModel(WindConditions(
                speed=7.0,
                direction=direction,
                gust_factor=1.4,
                turbulence_intensity=0.12,
            )),
            atmosphere=AtmosphericConditions(temperature=18.0),
        )

    @classmethod
    def strong_wind(cls, direction: float = 0.0) -> "WeatherSystem":
        """Create strong wind conditions (Beaufort 6)."""
        return cls(
            wind=WindModel(WindConditions(
                speed=12.0,
                direction=direction,
                gust_factor=1.5,
                turbulence_intensity=0.15,
            )),
            atmosphere=AtmosphericConditions(temperature=15.0),
        )


class AerodynamicModel:
    """
    Aerodynamic forces on the boat above water.

    Models drag and lift from boat superstructure and crew.
    """

    def __init__(
        self,
        frontal_area: float = 1.0,
        side_area: float = 2.0,
        cd_frontal: float = 0.8,
        cd_side: float = 1.2,
        cl_side: float = 0.3,
    ):
        """
        Initialize aerodynamic model.

        Args:
            frontal_area: Frontal projected area [m²]
            side_area: Side projected area [m²]
            cd_frontal: Frontal drag coefficient
            cd_side: Side drag coefficient
            cl_side: Side lift coefficient (heeling moment)
        """
        self.frontal_area = frontal_area
        self.side_area = side_area
        self.cd_frontal = cd_frontal
        self.cd_side = cd_side
        self.cl_side = cl_side

    def calculate_forces(
        self,
        apparent_wind: np.ndarray,
        heading: float,
        air_density: float = 1.225,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate aerodynamic forces and moments.

        Args:
            apparent_wind: Apparent wind velocity [m/s]
            heading: Boat heading [rad]
            air_density: Air density [kg/m³]

        Returns:
            Tuple of (forces [Fx, Fy, Fz], moments [Mx, My, Mz])
        """
        wind_speed = np.linalg.norm(apparent_wind[:2])

        if wind_speed < 0.1:
            return np.zeros(3), np.zeros(3)

        # Wind angle relative to boat
        wind_angle = np.arctan2(apparent_wind[1], apparent_wind[0])
        relative_angle = wind_angle - heading

        # Dynamic pressure
        q = 0.5 * air_density * wind_speed**2

        # Decompose into frontal and side components
        cos_rel = np.cos(relative_angle)
        sin_rel = np.sin(relative_angle)

        # Drag forces
        frontal_drag = self.cd_frontal * q * self.frontal_area * abs(cos_rel) * cos_rel
        side_drag = self.cd_side * q * self.side_area * abs(sin_rel) * sin_rel

        # Total drag in boat frame
        drag_x = -frontal_drag
        drag_y = -side_drag

        # Side lift (heeling force)
        side_lift = self.cl_side * q * self.side_area * sin_rel

        forces = np.array([drag_x, drag_y, 0.0])

        # Moments (assuming forces act at center of effort)
        # Heeling moment from side force
        coe_height = 1.5  # Height of center of effort above waterline [m]
        heel_moment = side_lift * coe_height

        moments = np.array([heel_moment, 0.0, 0.0])

        return forces, moments


@dataclass
class VisibilityConditions:
    """Visibility and lighting conditions."""

    visibility: float = 10000.0  # Visibility distance [m]
    precipitation: str = "none"  # none, rain, fog, mist
    cloud_cover: float = 0.0  # Cloud cover fraction [0-1]
    sun_elevation: float = 45.0  # Sun elevation angle [deg]

    @property
    def light_level(self) -> float:
        """Estimate light level [0-1]."""
        sun_factor = max(0, np.sin(np.radians(self.sun_elevation)))
        cloud_factor = 1 - 0.7 * self.cloud_cover
        return sun_factor * cloud_factor


def create_race_conditions() -> WeatherSystem:
    """Create typical racing conditions."""
    return WeatherSystem.moderate_wind(direction=np.radians(45))


def create_challenging_conditions() -> WeatherSystem:
    """Create challenging but safe conditions."""
    return WeatherSystem.strong_wind(direction=np.radians(90))
