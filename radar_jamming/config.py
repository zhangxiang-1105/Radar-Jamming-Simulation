"""Configuration objects and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


SPEED_OF_LIGHT = 299_792_458.0


@dataclass
class RadarConfig:
    carrier_hz: float = 10.0e9
    bandwidth_hz: float = 10.0e6
    pulse_width_s: float = 10.0e-6
    sampling_rate_hz: float = 20.0e6
    prf_hz: float = 5.0e3
    pulses: int = 64
    range_window: str = "hann"
    doppler_window: str = "hann"

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.carrier_hz

    @property
    def chirp_rate_hz_s(self) -> float:
        return self.bandwidth_hz / self.pulse_width_s

    @property
    def samples_per_pri(self) -> int:
        return int(round(self.sampling_rate_hz / self.prf_hz))

    @property
    def pulse_samples(self) -> int:
        return int(round(self.pulse_width_s * self.sampling_rate_hz))

    @property
    def range_resolution_m(self) -> float:
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth_hz)

    @property
    def max_unambiguous_range_m(self) -> float:
        return SPEED_OF_LIGHT / (2.0 * self.prf_hz)

    @property
    def max_unambiguous_velocity_m_s(self) -> float:
        return self.wavelength_m * self.prf_hz / 4.0

    def validate(self) -> None:
        if self.carrier_hz <= 0 or self.bandwidth_hz <= 0:
            raise ValueError("Carrier frequency and bandwidth must be positive")
        if self.pulse_width_s <= 0 or self.sampling_rate_hz <= 0 or self.prf_hz <= 0:
            raise ValueError("Pulse width, sampling rate, and PRF must be positive")
        if self.sampling_rate_hz < self.bandwidth_hz:
            raise ValueError("Sampling rate must be at least the complex-baseband bandwidth")
        if self.pulse_width_s >= 1.0 / self.prf_hz:
            raise ValueError("Pulse width must be shorter than one PRI")
        if self.pulses < 2:
            raise ValueError("At least two pulses are required for Doppler processing")


@dataclass
class TargetConfig:
    range_m: float = 8_000.0
    velocity_m_s: float = 15.0
    amplitude: float = 1.0


@dataclass
class NoiseConfig:
    snr_db: float = 20.0


@dataclass
class PlotConfig:
    range_min_m: float = 0.0
    range_max_m: float = 15_000.0
    db_min: float = -60.0
    db_max: float = 20.0
    show: bool = False
    dpi: int = 150
    rd_3d_max_range_bins: int = 480
    rd_3d_elevation_deg: float = 32.0
    rd_3d_azimuth_deg: float = -125.0
    rd_zoom_range_half_width_m: float = 750.0
    rd_zoom_velocity_half_width_m_s: float = 6.0


@dataclass
class SimulationConfig:
    radar: RadarConfig = field(default_factory=RadarConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    jammers: dict[str, dict[str, Any]] = field(default_factory=dict)
    seed: int = 20260621
    output_dir: str = "outputs"

    def validate(self) -> None:
        self.radar.validate()
        if not 0.0 <= self.target.range_m < self.radar.max_unambiguous_range_m:
            raise ValueError("Target range is outside the unambiguous range")
        if abs(self.target.velocity_m_s) >= self.radar.max_unambiguous_velocity_m_s:
            raise ValueError("Target velocity is outside the unambiguous velocity interval")
        if self.target.amplitude <= 0:
            raise ValueError("Target amplitude must be positive")
        if self.plot.range_max_m <= self.plot.range_min_m:
            raise ValueError("Plot range_max_m must exceed range_min_m")
        if self.plot.rd_3d_max_range_bins < 20:
            raise ValueError("Plot rd_3d_max_range_bins must be at least 20")
        if self.plot.rd_zoom_range_half_width_m <= 0.0 or self.plot.rd_zoom_velocity_half_width_m_s <= 0.0:
            raise ValueError("Range-Doppler zoom half widths must be positive")
        missing = set(SCENARIOS[1:]) - set(self.jammers)
        if missing:
            raise ValueError(f"Missing jammer configuration: {sorted(missing)}")


SCENARIOS = (
    "baseline",
    "am_noise",
    "fm_noise",
    "comb_spectrum",
    "frequency_shift",
    "isrj",
    "cosine_phase",
)


def _construct(data: dict[str, Any]) -> SimulationConfig:
    def typed_values(cls: type[Any], values: dict[str, Any]) -> dict[str, Any]:
        defaults = cls()
        converted: dict[str, Any] = {}
        for key, value in values.items():
            if not hasattr(defaults, key):
                raise ValueError(f"Unknown {cls.__name__} option: {key}")
            default = getattr(defaults, key)
            if isinstance(default, bool):
                if isinstance(value, str):
                    converted[key] = value.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    converted[key] = bool(value)
            elif isinstance(default, int):
                converted[key] = int(value)
            elif isinstance(default, float):
                converted[key] = float(value)
            else:
                converted[key] = value
        return converted

    def numeric_jammer_values(values: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        converted: dict[str, dict[str, Any]] = {}
        for scenario, parameters in values.items():
            converted[scenario] = {}
            for key, value in parameters.items():
                if isinstance(value, str):
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                converted[scenario][key] = value
        return converted

    config = SimulationConfig(
        radar=RadarConfig(**typed_values(RadarConfig, data.get("radar", {}))),
        target=TargetConfig(**typed_values(TargetConfig, data.get("target", {}))),
        noise=NoiseConfig(**typed_values(NoiseConfig, data.get("noise", {}))),
        plot=PlotConfig(**typed_values(PlotConfig, data.get("plot", {}))),
        jammers=numeric_jammer_values(data.get("jammers", {})),
        seed=int(data.get("seed", 20260621)),
        output_dir=str(data.get("output_dir", "outputs")),
    )
    config.validate()
    return config


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a simulation configuration from YAML."""
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("The YAML root must be a mapping")
    return _construct(data)
