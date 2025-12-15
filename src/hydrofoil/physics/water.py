"""
Water properties and wave modeling.

This module provides water physical properties and wave models
for hydrofoil simulation.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class WaterProperties:
    """Physical properties of water."""

    density: float = 1025.0  # Density [kg/m³] (seawater default)
    kinematic_viscosity: float = 1.19e-6  # Kinematic viscosity [m²/s]
    temperature: float = 15.0  # Temperature [°C]
    salinity: float = 35.0  # Salinity [ppt]

    @classmethod
    def freshwater(cls, temperature: float = 20.0) -> "WaterProperties":
        """Create freshwater properties."""
        # Density varies with temperature
        rho = 1000.0 * (1 - 0.0002 * (temperature - 4) ** 2)
        nu = 1.0e-6 * (1 + 0.02 * (20 - temperature))
        return cls(density=rho, kinematic_viscosity=nu, temperature=temperature, salinity=0.0)

    @classmethod
    def seawater(cls, temperature: float = 15.0, salinity: float = 35.0) -> "WaterProperties":
        """Create seawater properties."""
        # Approximate density equation
        rho = 1000.0 + 0.8 * salinity - 0.0002 * (temperature - 4) ** 2
        nu = 1.19e-6 * (1 + 0.02 * (15 - temperature))
        return cls(density=rho, kinematic_viscosity=nu, temperature=temperature, salinity=salinity)


@dataclass
class WaveSpectrum:
    """Parameters for a wave energy spectrum."""

    significant_height: float  # Significant wave height Hs [m]
    peak_period: float  # Peak period Tp [s]
    direction: float = 0.0  # Mean wave direction [rad]
    spreading: float = 20.0  # Directional spreading [deg]

    @property
    def peak_frequency(self) -> float:
        """Peak frequency [Hz]."""
        return 1.0 / self.peak_period


class WaveModel:
    """
    Ocean wave model for hydrofoil simulation.

    Implements irregular sea states using superposition of regular waves
    from a Bretschneider spectrum.
    """

    GRAVITY = 9.81  # Gravitational acceleration [m/s²]

    def __init__(
        self,
        spectrum: Optional[WaveSpectrum] = None,
        num_components: int = 50,
        seed: Optional[int] = None,
    ):
        """
        Initialize wave model.

        Args:
            spectrum: Wave spectrum parameters (None for calm water)
            num_components: Number of wave components for irregular seas
            seed: Random seed for reproducibility
        """
        self.spectrum = spectrum
        self.num_components = num_components
        self.rng = np.random.default_rng(seed)

        # Pre-compute wave components if spectrum provided
        if spectrum is not None:
            self._initialize_components()
        else:
            self._amplitudes = np.array([])
            self._frequencies = np.array([])
            self._phases = np.array([])
            self._directions = np.array([])

    def _initialize_components(self) -> None:
        """Initialize wave component parameters from spectrum."""
        # Frequency range (0.5 to 2.5 times peak frequency)
        fp = self.spectrum.peak_frequency
        f_min = 0.3 * fp
        f_max = 3.0 * fp

        # Discretize frequency range
        self._frequencies = np.linspace(f_min, f_max, self.num_components)
        df = self._frequencies[1] - self._frequencies[0]

        # Calculate amplitudes from Bretschneider spectrum
        S = self._bretschneider_spectrum(self._frequencies)
        self._amplitudes = np.sqrt(2 * S * df)

        # Random phases
        self._phases = self.rng.uniform(0, 2 * np.pi, self.num_components)

        # Directional spreading
        spread_rad = np.radians(self.spectrum.spreading)
        self._directions = self.rng.normal(
            self.spectrum.direction, spread_rad, self.num_components
        )

    def _bretschneider_spectrum(self, f: np.ndarray) -> np.ndarray:
        """
        Calculate Bretschneider wave spectrum.

        S(f) = (5/16) * Hs² * fp⁴ * f⁻⁵ * exp(-5/4 * (fp/f)⁴)

        Args:
            f: Frequencies [Hz]

        Returns:
            Spectral density [m²/Hz]
        """
        Hs = self.spectrum.significant_height
        fp = self.spectrum.peak_frequency

        # Avoid division by zero
        f = np.maximum(f, 1e-6)

        S = (5 / 16) * Hs**2 * fp**4 * f ** (-5) * np.exp(-1.25 * (fp / f) ** 4)
        return S

    def elevation(self, x: float, y: float, t: float) -> float:
        """
        Calculate wave surface elevation at a point.

        Args:
            x: x-coordinate [m]
            y: y-coordinate [m]
            t: Time [s]

        Returns:
            Surface elevation [m]
        """
        if len(self._amplitudes) == 0:
            return 0.0

        # Wave numbers from dispersion relation
        omega = 2 * np.pi * self._frequencies
        k = omega**2 / self.GRAVITY  # Deep water approximation

        # Wave components
        kx = k * np.cos(self._directions)
        ky = k * np.sin(self._directions)

        # Superposition of wave components
        eta = np.sum(
            self._amplitudes * np.cos(kx * x + ky * y - omega * t + self._phases)
        )

        return eta

    def velocity(self, x: float, y: float, z: float, t: float) -> np.ndarray:
        """
        Calculate wave orbital velocity at a point.

        Args:
            x: x-coordinate [m]
            y: y-coordinate [m]
            z: z-coordinate (negative below surface) [m]
            t: Time [s]

        Returns:
            Velocity vector [u, v, w] [m/s]
        """
        if len(self._amplitudes) == 0:
            return np.zeros(3)

        # Wave numbers and angular frequencies
        omega = 2 * np.pi * self._frequencies
        k = omega**2 / self.GRAVITY

        # Direction components
        cos_dir = np.cos(self._directions)
        sin_dir = np.sin(self._directions)

        # Wave components
        kx = k * cos_dir
        ky = k * sin_dir

        # Phase at this location and time
        phase = kx * x + ky * y - omega * t + self._phases

        # Depth attenuation (deep water)
        attenuation = np.exp(k * z)  # z is negative below surface

        # Orbital velocities
        u = np.sum(omega * self._amplitudes * attenuation * cos_dir * np.cos(phase))
        v = np.sum(omega * self._amplitudes * attenuation * sin_dir * np.cos(phase))
        w = np.sum(omega * self._amplitudes * attenuation * np.sin(phase))

        return np.array([u, v, w])

    def slope(self, x: float, y: float, t: float) -> tuple[float, float]:
        """
        Calculate wave surface slope.

        Args:
            x: x-coordinate [m]
            y: y-coordinate [m]
            t: Time [s]

        Returns:
            Tuple of (dη/dx, dη/dy)
        """
        if len(self._amplitudes) == 0:
            return 0.0, 0.0

        omega = 2 * np.pi * self._frequencies
        k = omega**2 / self.GRAVITY

        kx = k * np.cos(self._directions)
        ky = k * np.sin(self._directions)

        phase = kx * x + ky * y - omega * t + self._phases

        deta_dx = -np.sum(self._amplitudes * kx * np.sin(phase))
        deta_dy = -np.sum(self._amplitudes * ky * np.sin(phase))

        return deta_dx, deta_dy


class CurrentModel:
    """
    Ocean current model.

    Simple model for steady or time-varying currents.
    """

    def __init__(
        self,
        surface_velocity: np.ndarray = np.zeros(2),
        depth_profile: str = "uniform",
        reference_depth: float = 10.0,
    ):
        """
        Initialize current model.

        Args:
            surface_velocity: Surface current [Vx, Vy] [m/s]
            depth_profile: Profile type ("uniform", "logarithmic", "power")
            reference_depth: Reference depth for profile [m]
        """
        self.surface_velocity = np.array(surface_velocity)
        self.depth_profile = depth_profile
        self.reference_depth = reference_depth

    def velocity(self, z: float) -> np.ndarray:
        """
        Get current velocity at depth z.

        Args:
            z: Depth (negative below surface) [m]

        Returns:
            Current velocity [Vx, Vy, 0] [m/s]
        """
        depth = -z  # Convert to positive depth

        if self.depth_profile == "uniform":
            factor = 1.0
        elif self.depth_profile == "logarithmic":
            # Logarithmic profile (rough approximation)
            z0 = 0.01  # Roughness length
            factor = np.log((self.reference_depth - depth + z0) / z0) / np.log(
                self.reference_depth / z0
            )
            factor = np.clip(factor, 0, 1)
        elif self.depth_profile == "power":
            # Power law profile
            factor = ((self.reference_depth - depth) / self.reference_depth) ** (1 / 7)
            factor = np.clip(factor, 0, 1)
        else:
            factor = 1.0

        return np.array([self.surface_velocity[0] * factor, self.surface_velocity[1] * factor, 0.0])
